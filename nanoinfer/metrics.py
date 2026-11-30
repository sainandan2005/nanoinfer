"""Prometheus metrics.

A serving system without metrics is a black box, and "how do you know it works?"
is the first question in any systems interview. These are the signals that
actually diagnose an inference server:

* **TTFT** (time to first token) — dominated by prefill. Users feel this as
  "latency to start answering". A rising p99 means long prompts are queuing.
* **ITL** (inter-token latency) — dominated by decode bandwidth. Users feel this
  as "how fast the words appear". Rising ITL with a flat batch size means the
  batch is growing or the KV cache is thrashing.
* **tokens/s** — throughput, the thing batching improves.
* **KV cache usage** — the leading indicator of preemption. If this pins at 1.0,
  the scheduler is about to start evicting work and TTFT will cliff.
* **preemptions** — the smoking gun for an undersized cache.

The registry is per-instance rather than the global default, so tests can create
several engines (or several metrics objects) without duplicate-registration
errors.
"""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest


class EngineMetrics:
    """Per-engine Prometheus registry."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.registry = CollectorRegistry()

        self.requests_total = Counter(
            "nanoinfer_requests_total",
            "Requests finished, by finish reason",
            ["finish_reason"],
            registry=self.registry,
        )
        self.prompt_tokens_total = Counter(
            "nanoinfer_prompt_tokens_total",
            "Prompt tokens processed",
            registry=self.registry,
        )
        self.generation_tokens_total = Counter(
            "nanoinfer_generation_tokens_total",
            "Tokens generated",
            registry=self.registry,
        )
        # Buckets are chosen around the latencies this engine actually produces on
        # a CPU: TTFT tens of ms to a few seconds, ITL tens of ms to a second.
        self.ttft_seconds = Histogram(
            "nanoinfer_ttft_seconds",
            "Time from request arrival to first token",
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
            registry=self.registry,
        )
        self.itl_seconds = Histogram(
            "nanoinfer_itl_seconds",
            "Inter-token latency",
            buckets=(0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56),
            registry=self.registry,
        )
        self.e2e_seconds = Histogram(
            "nanoinfer_e2e_latency_seconds",
            "End-to-end request latency",
            buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
            registry=self.registry,
        )
        self.forward_seconds = Histogram(
            "nanoinfer_forward_seconds",
            "Wall time of one model forward pass",
            buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
            registry=self.registry,
        )
        self.batch_tokens = Histogram(
            "nanoinfer_batch_tokens",
            "Tokens per forward pass",
            buckets=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048),
            registry=self.registry,
        )
        self.kv_cache_usage = Gauge(
            "nanoinfer_kv_cache_usage_ratio",
            "Fraction of KV cache blocks in use",
            registry=self.registry,
        )
        self.num_running = Gauge(
            "nanoinfer_num_running", "Sequences currently in the batch", registry=self.registry
        )
        self.num_waiting = Gauge(
            "nanoinfer_num_waiting", "Sequences waiting for admission", registry=self.registry
        )
        self.preemptions_total = Counter(
            "nanoinfer_preemptions_total",
            "Sequences preempted due to KV cache pressure",
            registry=self.registry,
        )
        self.prefix_cache_hits_total = Counter(
            "nanoinfer_prefix_cache_hits_total",
            "Requests that reused a cached prompt prefix",
            registry=self.registry,
        )
        self.prefix_cache_tokens_saved_total = Counter(
            "nanoinfer_prefix_cache_tokens_saved_total",
            "Prefill tokens skipped thanks to prefix caching",
            registry=self.registry,
        )
        # A scheduler/forward bug must be visible, not silent: one counter that
        # turns from 0 to non-zero is the difference between "the server is fine"
        # and "the server is spinning on a broken request and lying about it".
        self.scheduler_errors_total = Counter(
            "nanoinfer_scheduler_errors_total",
            "Exceptions raised inside the engine step loop (should stay at 0)",
            registry=self.registry,
        )
        self.rejected_requests_total = Counter(
            "nanoinfer_rejected_requests_total",
            "Requests rejected before admission, by reason (load shedding)",
            ["reason"],
            registry=self.registry,
        )

    # -- recording ------------------------------------------------------------
    def record_finish(
        self,
        *,
        finish_reason: str,
        num_prompt_tokens: int,
        num_generated_tokens: int,
        ttft: float | None,
        total_time: float,
    ) -> None:
        self.requests_total.labels(finish_reason=finish_reason).inc()
        self.prompt_tokens_total.inc(num_prompt_tokens)
        self.generation_tokens_total.inc(num_generated_tokens)
        self.e2e_seconds.observe(total_time)
        if ttft is not None:
            self.ttft_seconds.observe(ttft)

    def record_itl(self, seconds: float) -> None:
        self.itl_seconds.observe(seconds)

    def record_forward(self, seconds: float, num_tokens: int) -> None:
        self.forward_seconds.observe(seconds)
        self.batch_tokens.observe(num_tokens)

    def set_gauges(self, num_running: int, num_waiting: int, kv_usage: float) -> None:
        self.num_running.set(num_running)
        self.num_waiting.set(num_waiting)
        self.kv_cache_usage.set(kv_usage)

    def record_preemptions(self, delta: int) -> None:
        if delta > 0:
            self.preemptions_total.inc(delta)

    def record_prefix_cache(self, hits: int, tokens_saved: int) -> None:
        if hits:
            self.prefix_cache_hits_total.inc(hits)
        if tokens_saved:
            self.prefix_cache_tokens_saved_total.inc(tokens_saved)

    def record_scheduler_error(self) -> None:
        self.scheduler_errors_total.inc()

    def record_rejection(self, reason: str) -> None:
        self.rejected_requests_total.labels(reason=reason).inc()

    # -- exposition -----------------------------------------------------------
    def render(self) -> bytes:
        return generate_latest(self.registry)
