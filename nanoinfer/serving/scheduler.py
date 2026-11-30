"""Continuous batching scheduler.

**The problem.** A naive server runs one request at a time, or runs a fixed batch
to completion before starting the next one ("static batching"). Both waste the
GPU/CPU: in a chat workload, sequences finish at wildly different times, and a
static batch runs at the speed of its slowest member while the completed slots sit
idle. The decode phase is also *bandwidth*-bound — generating one token costs one
full read of the model weights — so running 8 sequences at once costs barely more
than running 1. Batching is therefore close to free throughput.

**The answer: iteration-level scheduling.** Instead of batching requests, batch
*steps*. After every single forward pass, finished sequences leave the batch and
waiting requests join it. The batch composition changes every iteration, which is
why this is also called *continuous* batching (Yu et al., 2022, Orca).

**Chunked prefill.** A 4,000-token prompt would otherwise monopolise one step and
stall every decode in the batch (head-of-line blocking). Splitting the prompt into
chunks lets the scheduler put, say, 512 prompt tokens and 16 decode tokens in the
same step. Decode tokens then keep their inter-token latency while the long prompt
is absorbed over several steps.

**Admission control.** A request is only admitted if the scheduler can guarantee
it will not deadlock: the pool must be able to hold its prompt, and the token
budget must allow at least one token. When the pool fills, the scheduler
*preempts*: it free's the newest running sequence's blocks and returns it to the
front of the waiting queue. It keeps the token ids, so resumption is a recompute
(cheap, and the prefix cache usually gives it a head start) rather than a swap
(which needs disk/CPU space and doubles the memory footprint).

This module contains no NumPy model code: it decides *what* to run and hands back
a :class:`ForwardBatch` for the engine to execute.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from ..cache.blocks import BlockAllocator, BlockTable, OutOfMemory
from ..config import EngineConfig
from ..nn.model import ForwardBatch
from .request import Request, RequestStatus


@dataclass
class ScheduledBatch:
    """What the engine should execute this iteration."""

    requests: list[Request]
    batch: ForwardBatch
    num_new_tokens: list[int]
    """Tokens to compute per row. ``> 1`` means prefill (or a prefill chunk)."""

    @property
    def num_prefill_tokens(self) -> int:
        return int(sum(n for n in self.num_new_tokens if n > 1))

    @property
    def num_decode_tokens(self) -> int:
        return int(sum(n for n in self.num_new_tokens if n == 1))

    @property
    def num_prompt_rows(self) -> int:
        return int(sum(1 for n in self.num_new_tokens if n > 1))


class Scheduler:
    """Decides the batch composition for every forward pass."""

    def __init__(
        self,
        config: EngineConfig,
        allocator: BlockAllocator,
    ) -> None:
        self.config = config
        self.allocator = allocator
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []

        # Diagnostics surfaced through /metrics and /stats.
        self.num_admitted = 0
        self.num_preemptions = 0
        self.num_finished = 0
        self.num_prefix_cache_hits = 0
        self.prefix_cache_tokens_saved = 0

    # -- queue management -----------------------------------------------------
    def add(self, request: Request) -> None:
        self.waiting.append(request)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def abort(self, request_id: str) -> Request | None:
        """Remove and release a request wherever it currently lives."""
        for queue in (self.waiting, self.running):
            for request in list(queue):
                if request.request_id == request_id:
                    if isinstance(queue, deque):
                        queue.remove(request)
                    else:
                        queue.remove(request)
                    if request.block_table is not None:
                        request.block_table.release()
                        request.block_table = None
                    request.status = RequestStatus.ABORTED
                    return request
        return None

    # -- scheduling -----------------------------------------------------------
    def schedule(self) -> ScheduledBatch | None:
        """Choose the next batch, or return None when there is nothing to run."""
        if not self.has_work():
            return None

        scheduled: list[tuple[Request, int]] = []
        budget = self.config.max_num_batched_tokens
        chunk = (
            self.config.prefill_chunk_size if self.config.enable_chunked_prefill else budget
        )

        # Drop anything that finished between steps (e.g. aborted by the API).
        self.running = [r for r in self.running if not r.is_finished]
        while self.waiting and self.waiting[0].is_finished:
            self.waiting.popleft()

        # ---- 1. running sequences: continue decode, or the next prefill chunk --
        for request in list(self.running):
            if len(scheduled) >= self.config.max_num_seqs or budget <= 0:
                break
            table = request.block_table
            assert table is not None, "invariant: running requests hold a block table"

            want = request.num_tokens - request.num_computed_tokens
            if want <= 0:
                # A running sequence must either have uncomputed tokens or have
                # just been sampled (which appends one, so want becomes 1). Zero
                # here means the engine lost a token: fail loudly instead of
                # asking the model to compute a position that does not exist.
                self.running.remove(request)
                if request.block_table is not None:
                    request.block_table.release()
                    request.block_table = None
                request.fail(
                    "internal state error: running sequence has no tokens to compute",
                    error_type="server_error",
                )
                continue
            n = min(want, budget, chunk)
            # Reserve one block of headroom for the token we are about to sample,
            # so appending it after the forward pass cannot fail mid-step.
            if not self._try_reserve(request, request.num_tokens + 1, scheduled):
                continue  # request was preempted; try again next iteration
            scheduled.append((request, n))
            budget -= n

        # ---- 2. admit waiting sequences ---------------------------------------
        while (
            self.waiting
            and budget > 0
            and len(scheduled) < self.config.max_num_seqs
        ):
            request = self.waiting[0]
            if request.is_finished:
                self.waiting.popleft()
                continue

            max_len = self.config.max_model_len
            if request.num_prompt_tokens + request.sampling_params.max_tokens > max_len:
                self.waiting.popleft()
                request.fail(
                    f"prompt ({request.num_prompt_tokens} tokens) + max_tokens "
                    f"({request.sampling_params.max_tokens}) exceeds max_model_len ({max_len})",
                    error_type="invalid_request_error",
                )
                continue

            if request.block_table is None:
                # Rebuild from *all* known tokens, not just the prompt: a sequence
                # that was preempted after generating tokens must resume with its
                # generated prefix too, otherwise num_tokens exceeds the table's
                # token count and every later step fails.
                table = BlockTable(
                    self.allocator,
                    list(request.all_token_ids()),
                    enable_prefix_caching=self.config.enable_prefix_caching,
                )
                request.block_table = table
                matched = table.register_prefix()
                if matched:
                    self.num_prefix_cache_hits += 1
                    self.prefix_cache_tokens_saved += matched
            elif request.num_blocks_allocated == 0:
                # Preempted sequence coming back: it kept its token ids but lost
                # its blocks. Try to re-adopt its own (still cached) prefix before
                # paying for a full recompute.
                matched = request.block_table.register_prefix()
                if matched:
                    self.num_prefix_cache_hits += 1
                    self.prefix_cache_tokens_saved += matched

            table = request.block_table
            assert table is not None
            try:
                # Reserve prompt (or prompt+generated, for a preempted sequence)
                # *plus one token*: the moment prefill completes we append a
                # sampled token, and crossing a block boundary at that point would
                # otherwise fail inside the engine with the pool already full.
                table.ensure_capacity(request.num_tokens + 1)
            except OutOfMemory:
                # Cannot hold this sequence at all. If nothing else is running, no
                # amount of waiting will help, so fail it with a clear message
                # instead of leaving it stuck in the queue forever.
                table.release()
                request.block_table = None
                if not self.running:
                    self.waiting.popleft()
                    request.fail(
                        f"sequence needs {table.blocks_needed} KV blocks but the pool has "
                        f"{self.allocator.num_blocks}; raise --num-kv-blocks or --block-size",
                        error_type="invalid_request_error",
                    )
                    continue
                break

            start = request.num_computed_tokens
            want = request.num_tokens - start
            n = min(want, budget, chunk)
            if n <= 0:
                # The prefix cache should never leave a sequence with nothing to
                # compute (it backs off one block). If it does, the request would
                # sit here forever, so surface it instead of spinning.
                self.waiting.popleft()
                request.block_table.release()
                request.block_table = None
                request.fail(
                    "internal scheduling error: request has no uncomputed tokens "
                    "but has not been sampled",
                    error_type="server_error",
                )
                continue

            self.waiting.popleft()
            request.status = RequestStatus.RUNNING
            self.running.append(request)
            self.num_admitted += 1
            scheduled.append((request, n))
            budget -= n

        if not scheduled:
            # Safety net: a non-empty queue, no running sequences and no token
            # budget consumed means nothing can ever progress. Failing loudly is
            # better than leaving the engine idle with a stuck request.
            if self.waiting and not self.running:
                stuck = self.waiting.popleft()
                if stuck.block_table is not None:
                    stuck.block_table.release()
                    stuck.block_table = None
                stuck.fail(
                    "request could not be admitted: KV cache too small for its prompt",
                    error_type="invalid_request_error",
                )
            return None
        return self._build_batch(scheduled)

    # -- memory management ----------------------------------------------------
    def _try_reserve(
        self, request: Request, needed_tokens: int, scheduled: list[tuple[Request, int]]
    ) -> bool:
        """Grow ``request``'s block table, preempting others if the pool is full.

        Policy: preempt the *newest* running sequence that is not already part of
        this batch (least work lost, most recently admitted), then retry. If that
        is not enough, preempt the requesting sequence itself — it goes back to the
        waiting queue and is re-admitted once memory frees up.
        """
        table = request.block_table
        assert table is not None
        try:
            table.ensure_capacity(needed_tokens)
            return True
        except OutOfMemory:
            pass

        in_batch = {id(req) for req, _ in scheduled}
        # Snapshot before preempting: _preempt mutates self.running, and iterating
        # a list while removing from it lets a victim be selected twice (which
        # duplicates it in the waiting queue and corrupts the running set).
        candidates = [
            r for r in reversed(self.running)
            if r is not request and id(r) not in in_batch and not r.is_finished
        ]
        for victim in candidates:
            if victim not in self.running:
                continue
            self._preempt(victim)
            try:
                table.ensure_capacity(needed_tokens)
                return True
            except OutOfMemory:
                continue

        # Still cannot grow: give this sequence's memory back and requeue it.
        self._preempt(request)
        return False

    def _preempt(self, request: Request) -> None:
        """Free a running request's blocks and put it back at the front of the queue."""
        if request in self.waiting:
            # Already requeued (defensive): requeueing twice would put the same
            # request in the waiting queue twice and then run it twice.
            return
        if request.block_table is not None:
            request.block_table.reset_for_recompute()
        if request in self.running:
            self.running.remove(request)
        request.status = RequestStatus.WAITING
        request.num_preemptions += 1
        self.num_preemptions += 1
        # Front of the queue: it has already waited once and owns the oldest
        # arrival time, so it should be the first to be re-admitted.
        self.waiting.appendleft(request)

    # -- batch construction ---------------------------------------------------
    def _build_batch(self, scheduled: list[tuple[Request, int]]) -> ScheduledBatch:
        input_ids: list[int] = []
        positions: list[int] = []
        new_slots: list[int] = []
        cu_seqlens = [0]
        seq_lens: list[int] = []
        slot_rows: list[np.ndarray] = []

        for request, n in scheduled:
            table = request.block_table
            assert table is not None
            start = request.num_computed_tokens
            end = start + n
            chunk_ids = table.token_ids[start:end]
            if len(chunk_ids) != n:
                raise RuntimeError(
                    f"request {request.request_id} wants {n} tokens from [{start}:{end}] "
                    f"but only {len(chunk_ids)} are known"
                )
            input_ids.extend(chunk_ids)
            positions.extend(range(start, end))
            new_slots.extend(table.slots_between(start, end).tolist())
            cu_seqlens.append(len(input_ids))
            seq_lens.append(end)
            slot_rows.append(table.slot_ids()[:end])

        width = max(row.shape[0] for row in slot_rows)
        slot_index = np.full((len(slot_rows), width), -1, dtype=np.int32)
        for row_idx, row in enumerate(slot_rows):
            slot_index[row_idx, : row.shape[0]] = row

        batch = ForwardBatch(
            input_ids=np.asarray(input_ids, dtype=np.int32),
            positions=np.asarray(positions, dtype=np.int32),
            cu_seqlens=np.asarray(cu_seqlens, dtype=np.int32),
            seq_lens=np.asarray(seq_lens, dtype=np.int32),
            slot_index=slot_index,
            new_token_slots=np.asarray(new_slots, dtype=np.int32),
        )
        return ScheduledBatch(
            requests=[req for req, _ in scheduled],
            batch=batch,
            num_new_tokens=[n for _, n in scheduled],
        )

    # -- diagnostics ----------------------------------------------------------
    def stats(self) -> dict[str, float | int]:
        return {
            "num_waiting": len(self.waiting),
            "num_running": len(self.running),
            "num_admitted": self.num_admitted,
            "num_preemptions": self.num_preemptions,
            "num_prefix_cache_hits": self.num_prefix_cache_hits,
            "prefix_cache_tokens_saved": self.prefix_cache_tokens_saved,
            "kv_cache": self.allocator.stats(),
        }
