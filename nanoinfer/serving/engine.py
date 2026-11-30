"""The engine: one thread, one loop, one forward pass per iteration.

Everything upstream of this module is a decision. This module is the decision
*executor*: it owns the model, drives the scheduler, samples tokens, enforces
stop conditions, updates metrics, and pushes events to whoever is listening.

Why a thread instead of ``asyncio``? NumPy releases the GIL inside BLAS for the
big matmuls, so the forward pass genuinely runs in parallel with the event loop
that is serialising SSE responses. A dedicated engine thread also matches how
real servers are built (a single "engine core" process/thread that owns the KV
cache and model, with stateless frontends around it) and it keeps the scheduling
loop free of ``await`` points, so a step can never be interrupted halfway through
mutating KV state.

Interface note: the engine knows nothing about HTTP or tokenizers. It consumes
token ids and emits :class:`~nanoinfer.serving.request.TokenEvent` /
``FinishEvent`` objects through a caller-supplied ``sink`` callable. That is what
lets ``bench/`` drive it directly at full speed, with no server in the way.
"""

from __future__ import annotations

import logging
import math
import queue
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path

import numpy as np

from ..blas import (
    BlasThreadLimiter,
    default_blas_threads,
    default_prefill_blas_threads,
)
from ..cache.blocks import BlockAllocator
from ..cache.kv_cache import KVCache
from ..config import EngineConfig, ModelConfig
from ..metrics import EngineMetrics
from ..nn.model import LlamaModel
from .request import ErrorEvent, FinishEvent, FinishReason, OutputEvent, Request, TokenEvent
from .sampler import Sampler, SamplingParams
from .scheduler import Scheduler

logger = logging.getLogger(__name__)

_DEFAULT_ENGINE_CONFIG = EngineConfig()


class EngineError(RuntimeError):
    """Raised by the synchronous helper API when a request fails.

    ``error_type`` mirrors ``ErrorEvent.error_type`` so the API can map failures
    onto the right status code: client errors are 400, server-capacity failures are
    retryable 503, and anything else is 500.
    """

    def __init__(self, message: str, *, error_type: str = "server_error") -> None:
        super().__init__(message)
        self.error_type = error_type


class EngineOverloaded(EngineError):
    """Raised when the admission queue is full; the client should retry later.

    This is deliberately an exception rather than a silently-failed request: the
    API layer turns it into a 429 with ``Retry-After``, so a client can back off
    instead of receiving a request id that will never make progress.
    """

    def __init__(self, message: str, *, retry_after: float = 1.0) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class Engine:
    """Owns the model, KV cache, scheduler and sampling loop."""

    def __init__(
        self,
        model: LlamaModel,
        config: EngineConfig | None = None,
        *,
        model_name: str = "",
        seed: int | None = None,
        metrics: EngineMetrics | None = None,
    ) -> None:
        self.model = model
        self.config = config or _DEFAULT_ENGINE_CONFIG
        self.model_name = model_name or "nanoinfer"
        self.metrics = metrics or EngineMetrics()

        self.allocator = BlockAllocator(
            num_blocks=self.config.num_kv_blocks,
            block_size=self.config.block_size,
            enable_prefix_caching=self.config.enable_prefix_caching,
        )
        self.scheduler = Scheduler(self.config, self.allocator)
        self.sampler = Sampler(model.config.vocab_size, seed=seed if seed is not None else self.config.seed)
        self.eos_token_ids: frozenset[int] = frozenset(model.config.eos_token_ids)

        self._lock = threading.Lock()
        self._wakeup = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._blas_threads = (
            self.config.blas_threads if self.config.blas_threads else default_blas_threads()
        )
        self._prefill_blas_threads = (
            self.config.prefill_blas_threads
            if self.config.prefill_blas_threads
            else default_prefill_blas_threads()
        )
        self._blas_limiter: BlasThreadLimiter | None = None
        self._active_blas_threads: int | None = None
        self._blas_thread_switches = 0
        self._requests: dict[str, Request] = {}
        self._rngs: dict[str, np.random.Generator] = {}
        self._last_itl: dict[str, float] = {}
        self._reported_preemptions = 0
        self._reported_cache_hits = 0
        self._reported_cache_tokens = 0
        self._num_steps = 0
        self._num_forward_tokens = 0
        # Exponential moving average of forward-pass time, used to estimate how long
        # a queued request would wait. None until the first step has been measured.
        self._step_ewma: float | None = None
        self._step_ewma_alpha = 0.2
        # Exceptions swallowed by the loop below are counted rather than hidden:
        # a spinning engine with no health signal is worse than a loud failure.
        self._scheduler_errors = 0
        self._last_scheduler_error: str | None = None
        self._num_rejected = 0
        self._started_at = time.time()

        self.model.kv_cache.reset()

    # -- construction ---------------------------------------------------------
    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        config: EngineConfig | None = None,
        *,
        dtype: str = "float32",
        seed: int | None = None,
        verbose: bool = True,
        metrics: EngineMetrics | None = None,
    ) -> Engine:
        """Load a Hugging Face checkpoint directory into a ready engine."""
        from ..tokenizer.bpe import Tokenizer
        from ..weights import load_weights

        model_dir = Path(model_dir)
        model_config = ModelConfig.from_json(model_dir)
        engine_config = config or EngineConfig()
        weights = load_weights(
            model_dir,
            model_config,
            dtype=dtype,
            verbose=verbose,
            fuse_mlp=engine_config.fuse_mlp,
        )
        tensors = getattr(weights, "tensors", weights)
        if not isinstance(tensors, Mapping):  # pragma: no cover - defensive
            raise TypeError("load_weights must return a mapping of tensor name -> ndarray")

        kv_cache = KVCache.from_config(
            engine_config,
            num_kv_heads=model_config.num_key_value_heads,
            head_dim=model_config.resolved_head_dim,
            num_layers=model_config.num_hidden_layers,
        )
        model = LlamaModel(model_config, tensors, kv_cache)
        if verbose:
            seen: set[int] = set()
            weight_bytes = 0
            for array in tensors.values():
                if id(array) not in seen:
                    seen.add(id(array))
                    weight_bytes += int(array.nbytes)
            logger.info(
                "loaded %s: %.1fM params, %.1f MiB weights, %.1f MiB KV cache",
                model_dir.name,
                model.num_params / 1e6,
                weight_bytes / 2**20,
                kv_cache.nbytes / 2**20,
            )
        tokenizer = Tokenizer.from_file(model_dir)
        engine = cls(
            model,
            engine_config,
            model_name=model_dir.name,
            seed=seed,
            metrics=metrics,
        )
        engine.tokenizer = tokenizer  # type: ignore[attr-defined]
        return engine

    # -- lifecycle ------------------------------------------------------------
    def start(self) -> Engine:
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop.clear()
        # BLAS thread count is chosen per forward pass, not for the process
        # lifetime: decode-sized matmuls want few threads, prefill-sized ones want
        # more. See nanoinfer/blas.py for the measurements.
        self._active_blas_threads = None
        self._thread = threading.Thread(target=self._run, name="nanoinfer-engine", daemon=True)
        self._thread.start()
        return self

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        self._wakeup.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None
        self._release_blas_limiter()

    def __enter__(self) -> Engine:
        return self.start()

    def __exit__(self, *exc_info: object) -> None:
        self.stop()

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # -- BLAS threading -------------------------------------------------------
    def threads_for_tokens(self, num_new_tokens: int) -> int:
        """Thread count for a forward pass carrying ``num_new_tokens`` new tokens.

        Decode-sized batches (a few rows) use the decode count; prefill-sized ones
        cross into the regime where parallel matmuls pay off. The threshold is a
        config field rather than a hard constant because it is machine-dependent.
        """
        if num_new_tokens >= self.config.blas_prefill_min_tokens:
            return self._prefill_blas_threads
        return self._blas_threads

    def _set_blas_threads(self, threads: int) -> None:
        """Apply a BLAS thread count, paying the switch cost only on phase changes."""
        if threads == self._active_blas_threads:
            return
        self._release_blas_limiter()
        limiter = BlasThreadLimiter(threads)
        limiter.__enter__()
        self._blas_limiter = limiter
        self._active_blas_threads = limiter.requested
        self._blas_thread_switches += 1

    def _release_blas_limiter(self) -> None:
        if self._blas_limiter is not None:
            self._blas_limiter.__exit__(None, None, None)
            self._blas_limiter = None
        self._active_blas_threads = None

    # -- queue wait estimation ------------------------------------------------
    def estimated_queue_wait_s(self) -> float | None:
        """Rough wait estimate for a newly queued request, from recent step time.

        A queue of ``waiting`` requests needs at least ``ceil(waiting /
        max_num_seqs)`` steps to be admitted; multiplying by the recent step time
        gives a coarse lower bound. The request's own prefill/decode time is not
        included, so this is an early-warning signal used for shedding, not a
        promise. Returns ``None`` until the engine has measured a step.
        """
        if self._step_ewma is None:
            return None
        waiting = len(self.scheduler.waiting)
        if waiting == 0:
            return 0.0
        slots = max(1, int(self.config.max_num_seqs))
        return math.ceil(waiting / slots) * self._step_ewma

    def _record_step_time(self, seconds: float) -> None:
        alpha = self._step_ewma_alpha
        if self._step_ewma is None:
            self._step_ewma = seconds
        else:
            self._step_ewma = (1.0 - alpha) * self._step_ewma + alpha * seconds

    def configure_blas_threads(
        self,
        *,
        decode: int | None = None,
        prefill: int | None = None,
        prefill_min_tokens: int | None = None,
    ) -> None:
        """Change the per-phase BLAS policy at runtime (used by diagnostics/tests)."""
        if decode is not None:
            self._blas_threads = max(1, int(decode))
        if prefill is not None:
            self._prefill_blas_threads = max(1, int(prefill))
        if prefill_min_tokens is not None:
            self.config.blas_prefill_min_tokens = int(prefill_min_tokens)
        # Force the next forward pass to re-apply, so a benchmark measuring the
        # new policy does not inherit the previous one.
        self._release_blas_limiter()

    # -- request API ----------------------------------------------------------
    def add_request(
        self,
        prompt_token_ids: list[int],
        sampling_params: SamplingParams | None = None,
        *,
        request_id: str | None = None,
        sink: Callable[[OutputEvent], None] | None = None,
    ) -> Request:
        params = sampling_params or SamplingParams()
        request = Request.create(
            prompt_token_ids,
            params,
            model=self.model_name,
            request_id=request_id,
            sink=sink,
        )
        if not prompt_token_ids:
            # Tokenising to nothing is a client error, not an engine state.
            request.fail("prompt produced zero tokens", "invalid_request_error")
            return request
        with self._lock:
            limit = self.config.max_waiting_requests
            waiting = len(self.scheduler.waiting)
            if limit > 0 and waiting >= limit:
                # Load shedding: a server that accepts an unbounded queue is not
                # tolerating overload, it is deferring the failure -- and every
                # queued request holds a client connection while it waits.
                self._num_rejected += 1
                self.metrics.record_rejection("queue_full")
                raise EngineOverloaded(
                    f"server at capacity: {waiting} request(s) waiting "
                    f"(max_waiting_requests={limit}); retry after "
                    f"{self.config.overload_retry_after_s:g}s",
                    retry_after=self.config.overload_retry_after_s,
                )
            deadline = self.config.max_queue_wait_s
            if deadline > 0:
                # A depth bound is machine- and model-dependent; the deadline is
                # the client-facing statement ("you would wait longer than this"),
                # estimated from the engine's own recent step time.
                estimate = self.estimated_queue_wait_s()
                if estimate is not None and estimate > deadline:
                    self._num_rejected += 1
                    self.metrics.record_rejection("queue_wait")
                    raise EngineOverloaded(
                        f"server at capacity: estimated queue wait {estimate:.1f}s "
                        f"exceeds max_queue_wait_s={deadline:g}s "
                        f"({waiting} waiting); retry after "
                        f"{self.config.overload_retry_after_s:g}s",
                        retry_after=self.config.overload_retry_after_s,
                    )
            self._requests[request.request_id] = request
            self._rngs[request.request_id] = self.sampler.make_rng(params)
            self.scheduler.add(request)
        self._wakeup.set()
        return request

    def abort(self, request_id: str) -> bool:
        """Cancel a request. Safe to call after it finished (returns False)."""
        with self._lock:
            request = self._requests.get(request_id)
            if request is None or request.is_finished:
                return False
            removed = self.scheduler.abort(request_id)
            self._rngs.pop(request_id, None)
            if removed is not None:
                removed.finish(FinishReason.ABORT)
                self.metrics.record_finish(
                    finish_reason=FinishReason.ABORT.value,
                    num_prompt_tokens=removed.num_prompt_tokens,
                    num_generated_tokens=removed.num_output_tokens,
                    ttft=None,
                    total_time=time.perf_counter() - removed.arrival_time,
                )
                return True
        return False

    def get_request(self, request_id: str) -> Request | None:
        return self._requests.get(request_id)

    # -- execution ------------------------------------------------------------
    def step(self) -> bool:
        """Run one scheduler iteration. Returns True if work was done."""
        with self._lock:
            scheduled = self.scheduler.schedule()
        if scheduled is None:
            return False

        self._set_blas_threads(self.threads_for_tokens(int(scheduled.batch.input_ids.shape[0])))
        started = time.perf_counter()
        try:
            logits = self.model.forward(scheduled.batch)
        except Exception as exc:  # pragma: no cover - catastrophic path
            logger.exception("forward pass failed; failing %d request(s)", len(scheduled.requests))
            with self._lock:
                for request in scheduled.requests:
                    if request in self.scheduler.running:
                        self.scheduler.running.remove(request)
                    request.fail(f"inference failed: {exc}")
            return False
        forward_seconds = time.perf_counter() - started
        self._num_steps += 1
        self._num_forward_tokens += scheduled.batch.num_new_tokens
        self._record_step_time(forward_seconds)
        self.metrics.record_forward(forward_seconds, scheduled.batch.num_new_tokens)

        with self._lock:
            for row, request in enumerate(scheduled.requests):
                self._advance(request, int(scheduled.num_new_tokens[row]), logits[row])
        return True

    def _advance(self, request: Request, num_new_tokens: int, logits: np.ndarray) -> None:
        """Account for computed tokens, and sample if the prefill is complete."""
        if request.is_finished:
            # Aborted by the API layer while this step's forward pass was running.
            return
        table = request.block_table
        if table is None:  # pragma: no cover - invariant
            return
        table.num_computed_tokens += num_new_tokens
        # Now that this row's K/V is in the pool, its completed blocks are safe to
        # share with other requests (see BlockTable.append_tokens).
        table.publish_computed_blocks()
        if request.num_computed_tokens < request.num_tokens:
            # Mid-prefill: this row only appended KV, nothing to sample yet.
            return

        params = request.sampling_params
        rng = self._rngs.get(request.request_id)
        token_id = self.sampler.sample(
            logits, params, request.output_token_ids, rng if rng is not None else np.random.default_rng()
        )
        try:
            request.record_token(token_id)
        except Exception as exc:  # OutOfMemory from block growth
            self.scheduler.running.remove(request)
            self._rngs.pop(request.request_id, None)
            self._last_itl.pop(request.request_id, None)
            # Post-admission capacity failure: the client should retry later, not
            # treat this as a bad request. The API maps this to 503 + Retry-After.
            request.fail(
                f"could not grow KV cache for generated token: {exc}",
                "server_overloaded",
            )
            return

        now = time.perf_counter()
        if request.num_output_tokens == 1:
            if request.first_token_time is not None:
                self._last_itl[request.request_id] = now
        else:
            previous = self._last_itl.get(request.request_id)
            if previous is not None:
                self.metrics.record_itl(now - previous)
                self._last_itl[request.request_id] = now

        reason = self._finish_reason(request, token_id)
        if reason is not None:
            self.scheduler.running.remove(request)
            self._rngs.pop(request.request_id, None)
            self._last_itl.pop(request.request_id, None)
            request.finish(reason)
            self.scheduler.num_finished += 1
            self.metrics.record_finish(
                finish_reason=reason.value,
                num_prompt_tokens=request.num_prompt_tokens,
                num_generated_tokens=request.num_output_tokens,
                ttft=(
                    None
                    if request.first_token_time is None
                    else request.first_token_time - request.arrival_time
                ),
                total_time=now - request.arrival_time,
            )

    def _finish_reason(self, request: Request, token_id: int) -> FinishReason | None:
        params = request.sampling_params
        if token_id in self.eos_token_ids and not params.ignore_eos:
            return FinishReason.STOP
        if token_id in params.stop_token_ids:
            return FinishReason.STOP
        if request.num_output_tokens >= params.max_tokens:
            return FinishReason.LENGTH
        return None

    def _run(self) -> None:
        """Engine thread: step forever, sleeping only when there is no work."""
        last_gauge_update = 0.0
        while not self._stop.is_set():
            try:
                busy = self.step()
            except Exception as exc:  # pragma: no cover - keep the loop alive
                self._scheduler_errors += 1
                self._last_scheduler_error = f"{type(exc).__name__}: {exc}"
                self.metrics.record_scheduler_error()
                logger.exception("scheduler step failed")
                # Back off instead of retrying the same broken state at 100% CPU.
                # The error is counted, exposed via /stats and /healthz, and
                # alertable through nanoinfer_scheduler_errors_total.
                self._stop.wait(0.01)
                busy = False
            if busy:
                self._publish_deltas()
                if self._num_steps % 8 == 0:
                    self._publish_gauges()
                continue
            self._publish_gauges()
            self._wakeup.wait(timeout=0.002)
            self._wakeup.clear()
            last_gauge_update = time.perf_counter()
        del last_gauge_update

    def _publish_gauges(self) -> None:
        stats = self.scheduler.stats()
        self.metrics.set_gauges(
            num_running=int(stats["num_running"]),
            num_waiting=int(stats["num_waiting"]),
            kv_usage=self.allocator.usage,
        )

    def _publish_deltas(self) -> None:
        """Forward cumulative counters that live in the allocator into Prometheus."""
        preemptions = self.scheduler.num_preemptions
        self.metrics.record_preemptions(preemptions - self._reported_preemptions)
        self._reported_preemptions = preemptions
        hits = self.scheduler.num_prefix_cache_hits
        saved = self.scheduler.prefix_cache_tokens_saved
        self.metrics.record_prefix_cache(hits - self._reported_cache_hits, saved - self._reported_cache_tokens)
        self._reported_cache_hits = hits
        self._reported_cache_tokens = saved

    # -- synchronous convenience API -----------------------------------------
    def generate(
        self,
        prompt_token_ids: list[int],
        sampling_params: SamplingParams | None = None,
        *,
        request_id: str | None = None,
    ) -> Iterator[int]:
        """Blocking token generator for CLIs and benchmarks. Engine must be started."""
        events: queue.Queue[OutputEvent] = queue.Queue()
        self.add_request(
            prompt_token_ids, sampling_params, request_id=request_id, sink=events.put
        )
        while True:
            event = events.get()
            if isinstance(event, TokenEvent):
                yield event.token_id
            elif isinstance(event, FinishEvent):
                return
            elif isinstance(event, ErrorEvent):
                raise EngineError(event.message, error_type=event.error_type)

    def generate_text_result(
        self, prompt_token_ids: list[int], sampling_params: SamplingParams | None = None
    ) -> tuple[list[int], FinishReason, float | None]:
        """Run one request to completion; returns (tokens, finish reason, ttft)."""
        events: queue.Queue[OutputEvent] = queue.Queue()
        self.add_request(prompt_token_ids, sampling_params, sink=events.put)
        while True:
            event = events.get()
            if isinstance(event, FinishEvent):
                return list(event.output_token_ids), FinishReason(event.finish_reason), event.time_to_first_token
            if isinstance(event, ErrorEvent):
                raise EngineError(event.message, error_type=event.error_type)

    # -- diagnostics ----------------------------------------------------------
    def stats(self) -> dict[str, object]:
        scheduler_stats = self.scheduler.stats()
        return {
            "model": self.model_name,
            "num_params": self.model.num_params,
            "uptime_seconds": round(time.time() - self._started_at, 3),
            "num_steps": self._num_steps,
            "num_forward_tokens": self._num_forward_tokens,
            "scheduler_errors": self._scheduler_errors,
            "scheduler_last_error": self._last_scheduler_error,
            "kv_cache_bytes": self.model.kv_cache.nbytes,
            "kv_cache_blocks": self.model.kv_cache.num_blocks,
            "block_size": self.model.kv_cache.block_size,
            "blas_threads": self._blas_threads,
            "blas_threads_decode": self._blas_threads,
            "blas_threads_prefill": self._prefill_blas_threads,
            "blas_threads_active": self._active_blas_threads,
            "blas_prefill_min_tokens": self.config.blas_prefill_min_tokens,
            "blas_thread_switches": self._blas_thread_switches,
            "max_waiting_requests": self.config.max_waiting_requests,
            "max_queue_wait_s": self.config.max_queue_wait_s,
            "estimated_queue_wait_s": self.estimated_queue_wait_s(),
            "step_ewma_ms": None if self._step_ewma is None else round(1000 * self._step_ewma, 2),
            "num_rejected": self._num_rejected,
            "max_model_len": self.config.max_model_len,
            **scheduler_stats,
        }
