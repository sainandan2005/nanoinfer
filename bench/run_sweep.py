"""Benchmark harness: does continuous batching actually help, and by how much?

This drives the engine *directly* (no HTTP, no tokenizer) so that what is measured
is the inference runtime, not FastAPI. Timestamps come from the engine thread's
own token callbacks, so TTFT and ITL exclude client-side noise.

The experiments answer the questions a reviewer will actually ask:

1. **Throughput vs concurrency.** Decode is memory-bandwidth-bound: one step must
   read every weight in the model, and that cost barely changes with batch size.
   So aggregate tokens/second should scale nearly linearly until the matmuls
   become compute-bound. This sweep finds the knee on this machine.
2. **Continuous batching vs one-at-a-time.** Same workload, same hardware: the
   end-to-end wall time with N requests in flight vs served serially. This is the
   headline number — it is what "continuous batching" buys in practice.
3. **Prefill cost vs prompt length.** TTFT is dominated by prefill, which *is*
   compute-bound (O(prompt_len) work for one token out). Linear TTFT growth means
   the engine is doing honest work rather than hiding a quadratic bug.
4. **Prefix caching.** Eight requests sharing a 512-token preamble, with the
   cache on and off. This is the single biggest win in real chat workloads, where
   every request carries the same system prompt.

Usage:
    python bench/run_sweep.py --model-dir models/smollm2-135m
    python bench/run_sweep.py --model-dir models/smollm2-135m --quick
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import queue
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nanoinfer.config import EngineConfig  # noqa: E402
from nanoinfer.serving.engine import Engine  # noqa: E402
from nanoinfer.serving.request import ErrorEvent, FinishEvent, TokenEvent  # noqa: E402
from nanoinfer.serving.sampler import SamplingParams  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent / "results"
PLOTS_DIR = Path(__file__).resolve().parent / "plots"


@dataclass
class RunResult:
    """One measured workload."""

    name: str
    concurrency: int
    prompt_tokens: int
    output_tokens_per_request: int
    num_requests: int
    wall_seconds: float
    ttfts: list[float] = field(default_factory=list)
    itls: list[float] = field(default_factory=list)
    request_seconds: list[float] = field(default_factory=list)
    peak_kv_blocks: int = 0
    total_kv_blocks: int = 0
    # Proof that a measured arm really started cold: a repeat that silently
    # adopted a prefix cached by the previous repetition would look 20x faster
    # (see the cold-cache helper in main). Non-zero on the cold arms means the
    # harness is lying, so the numbers are recorded next to the timing.
    prefix_cache_hits: int = 0
    prefix_cache_tokens_saved: int = 0

    @property
    def total_output_tokens(self) -> int:
        return self.output_tokens_per_request * self.num_requests

    @property
    def throughput(self) -> float:
        return self.total_output_tokens / self.wall_seconds if self.wall_seconds else 0.0

    @staticmethod
    def _p(values: list[float], q: float) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        index = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
        return ordered[index]

    @property
    def ttft_mean(self) -> float:
        return statistics.fmean(self.ttfts) if self.ttfts else 0.0

    @property
    def ttft_p95(self) -> float:
        return self._p(self.ttfts, 0.95)

    @property
    def itl_mean(self) -> float:
        return statistics.fmean(self.itls) if self.itls else 0.0

    @property
    def itl_p95(self) -> float:
        return self._p(self.itls, 0.95)

    @property
    def decode_throughput(self) -> float:
        """Steady-state decode rate implied by mean ITL: one token per ITL per stream.

        ``throughput`` above is end-to-end and therefore includes prefill. For a
        single stream this is ``1 / itl_mean``; each concurrently decoding stream
        contributes one token per ITL, so the aggregate is
        ``concurrency / itl_mean``. (Deliberately not ``num_requests``: the serial
        arm serves eight requests one after another, and that is concurrency 1.)
        """
        return self.concurrency / self.itl_mean if self.itl_mean else 0.0

    def as_row(self) -> dict[str, float | int | str]:
        return {
            "name": self.name,
            "concurrency": self.concurrency,
            "num_requests": self.num_requests,
            "prompt_tokens": self.prompt_tokens,
            "output_tokens_per_request": self.output_tokens_per_request,
            "total_output_tokens": self.total_output_tokens,
            "wall_seconds": round(self.wall_seconds, 3),
            "throughput_tok_s": round(self.throughput, 2),
            "decode_tok_s": round(self.decode_throughput, 2),
            "ttft_mean_ms": round(1000 * self.ttft_mean, 1),
            "ttft_p95_ms": round(1000 * self.ttft_p95, 1),
            "itl_mean_ms": round(1000 * self.itl_mean, 1),
            "itl_p95_ms": round(1000 * self.itl_p95, 1),
            "request_mean_ms": round(1000 * statistics.fmean(self.request_seconds), 1)
            if self.request_seconds
            else 0.0,
            "kv_peak_blocks": self.peak_kv_blocks,
            "kv_total_blocks": self.total_kv_blocks,
            "prefix_cache_hits": self.prefix_cache_hits,
            "prefix_cache_saved_tokens": self.prefix_cache_tokens_saved,
        }


@dataclass
class Measurement:
    """A median run plus the spread of the repeats behind it.

    A single number from a shared machine is not a measurement, it is an anecdote:
    the same configuration here has varied by 40% between minutes. Every reported
    point therefore carries the run count and the min/max of its repeats, so the
    reader can see how much of an observed difference is just noise.
    """

    run: RunResult
    runs: int
    throughput_min: float
    throughput_max: float
    ttft_mean_min_ms: float
    ttft_mean_max_ms: float

    @property
    def spread(self) -> dict[str, float | int]:
        return {
            "runs": self.runs,
            "throughput_min_tok_s": round(self.throughput_min, 2),
            "throughput_max_tok_s": round(self.throughput_max, 2),
            "ttft_mean_min_ms": round(self.ttft_mean_min_ms, 1),
            "ttft_mean_max_ms": round(self.ttft_mean_max_ms, 1),
        }

    def as_row(self) -> dict[str, float | int | str]:
        return {**self.run.as_row(), **self.spread}


@dataclass
class PairedMeasurement:
    """Two arms measured back-to-back, with the ratio computed per repetition.

    Comparing arms measured minutes apart is how a 1.9x-faster baseline appears
    out of drift rather than out of batching. Each repetition here runs the two
    arms adjacently (and alternates their order), then the ratio is taken *within*
    the repetition; the reported ratio is the median of those paired ratios.
    """

    baseline: Measurement
    improved: Measurement
    ratio_median: float
    ratio_min: float
    ratio_max: float
    pairs: int


class Collector:
    """Consumes engine events and records per-request timing."""

    def __init__(self, num_requests: int) -> None:
        self.events: queue.Queue = queue.Queue()
        self.num_pending = num_requests
        self.submit_times: dict[int, float] = {}
        self.first_token: dict[int, float] = {}
        self.token_times: dict[int, list[float]] = {}
        self.finish_times: dict[int, float] = {}
        self.errors: list[str] = []

    def sink(self, request_id: int):
        def receive(event: object) -> None:
            self.events.put((request_id, time.perf_counter(), event))

        return receive

    def note_submit(self, request_id: int) -> None:
        self.submit_times[request_id] = time.perf_counter()

    def drain(self, timeout: float = 600.0) -> None:
        deadline = time.perf_counter() + timeout
        while self.num_pending > 0:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise TimeoutError(f"{self.num_pending} request(s) never completed")
            try:
                request_id, now, event = self.events.get(timeout=remaining)
            except queue.Empty as exc:  # pragma: no cover - defensive
                raise TimeoutError("timed out waiting for engine events") from exc
            if isinstance(event, TokenEvent):
                self.token_times.setdefault(request_id, []).append(now)
                self.first_token.setdefault(request_id, now)
            elif isinstance(event, FinishEvent):
                self.finish_times[request_id] = now
                self.num_pending -= 1
            elif isinstance(event, ErrorEvent):
                self.errors.append(event.message)
                self.num_pending -= 1

    def build_result(
        self,
        name: str,
        *,
        concurrency: int,
        prompt_tokens: int,
        output_tokens: int,
        num_requests: int,
        start: float,
        engine: Engine,
    ) -> RunResult:
        if self.errors:
            raise RuntimeError(f"benchmark requests failed: {self.errors[:3]}")
        ttfts = [
            self.first_token[rid] - self.submit_times[rid]
            for rid in self.finish_times
            if rid in self.first_token
        ]
        itls: list[float] = []
        for times in self.token_times.values():
            itls.extend(b - a for a, b in zip(times, times[1:], strict=False))
        request_seconds = [
            self.finish_times[rid] - self.submit_times[rid]
            for rid in self.finish_times
            if rid in self.submit_times
        ]
        stats = engine.scheduler.stats()["kv_cache"]
        return RunResult(
            name=name,
            concurrency=concurrency,
            prompt_tokens=prompt_tokens,
            output_tokens_per_request=output_tokens,
            num_requests=num_requests,
            wall_seconds=time.perf_counter() - start,
            ttfts=ttfts,
            itls=itls,
            request_seconds=request_seconds,
            peak_kv_blocks=int(stats["peak_allocated"]),
            total_kv_blocks=int(stats["num_blocks"]),
        )


def make_prompt(length: int, *, prefix: list[int] | None = None, seed: int = 0, vocab: int = 1000) -> list[int]:
    rng = np.random.default_rng(seed)
    if prefix is not None:
        tail = max(0, length - len(prefix))
        return list(prefix) + list(rng.integers(1, vocab, size=tail))
    return list(rng.integers(1, vocab, size=length))


def run_concurrent(
    engine: Engine,
    name: str,
    prompts: list[list[int]],
    max_tokens: int,
    *,
    temperature: float = 0.0,
) -> RunResult:
    # peak_allocated is a lifetime high-water mark; reset it so each row reports
    # this run's peak rather than a value inherited from earlier experiments.
    engine.allocator.peak_allocated = engine.allocator.num_used_blocks
    hits_before = engine.scheduler.num_prefix_cache_hits
    saved_before = engine.scheduler.prefix_cache_tokens_saved
    collector = Collector(len(prompts))
    params = SamplingParams(temperature=temperature, max_tokens=max_tokens, ignore_eos=True)
    start = time.perf_counter()
    for index, prompt in enumerate(prompts):
        collector.note_submit(index)
        engine.add_request(prompt, params, request_id=f"{name}-{index}", sink=collector.sink(index))
    collector.drain()
    result = collector.build_result(
        name,
        concurrency=len(prompts),
        prompt_tokens=len(prompts[0]),
        output_tokens=max_tokens,
        num_requests=len(prompts),
        start=start,
        engine=engine,
    )
    result.prefix_cache_hits = engine.scheduler.num_prefix_cache_hits - hits_before
    result.prefix_cache_tokens_saved = engine.scheduler.prefix_cache_tokens_saved - saved_before
    return result


def run_sequential(
    engine: Engine, name: str, prompts: list[list[int]], max_tokens: int
) -> RunResult:
    """Serve one request at a time — the naive server baseline."""
    engine.allocator.peak_allocated = engine.allocator.num_used_blocks
    hits_before = engine.scheduler.num_prefix_cache_hits
    saved_before = engine.scheduler.prefix_cache_tokens_saved
    params = SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True)
    ttfts: list[float] = []
    itls: list[float] = []
    request_seconds: list[float] = []
    start = time.perf_counter()
    for index, prompt in enumerate(prompts):
        collector = Collector(1)
        collector.note_submit(0)
        engine.add_request(prompt, params, request_id=f"{name}-{index}", sink=collector.sink(0))
        collector.drain()
        result = collector.build_result(
            name,
            concurrency=1,
            prompt_tokens=len(prompt),
            output_tokens=max_tokens,
            num_requests=1,
            start=time.perf_counter(),
            engine=engine,
        )
        ttfts.extend(result.ttfts)
        itls.extend(result.itls)
        request_seconds.extend(result.request_seconds)
    stats = engine.scheduler.stats()["kv_cache"]
    return RunResult(
        name=name,
        concurrency=1,
        prompt_tokens=len(prompts[0]),
        output_tokens_per_request=max_tokens,
        num_requests=len(prompts),
        wall_seconds=time.perf_counter() - start,
        ttfts=ttfts,
        itls=itls,
        request_seconds=request_seconds,
        peak_kv_blocks=int(stats["peak_allocated"]),
        total_kv_blocks=int(stats["num_blocks"]),
        prefix_cache_hits=engine.scheduler.num_prefix_cache_hits - hits_before,
        prefix_cache_tokens_saved=engine.scheduler.prefix_cache_tokens_saved - saved_before,
    )


def environment_report(engine: Engine, model_dir: str) -> dict[str, object]:
    import nanoinfer

    seen: set[int] = set()
    weight_bytes = 0
    for array in engine.model.weights.values():
        if id(array) not in seen:
            seen.add(id(array))
            weight_bytes += int(array.nbytes)
    return {
        "model_dir": str(model_dir),
        "model_params": engine.model.num_params,
        "numpy_version": np.__version__,
        "nanoinfer_version": nanoinfer.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "kv_cache_bytes": engine.model.kv_cache.nbytes,
        "kv_cache_blocks": engine.model.kv_cache.num_blocks,
        "block_size": engine.model.kv_cache.block_size,
        "weights_bytes": weight_bytes,
    }


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = __import__("csv").DictWriter(handle, fieldnames=columns, restval="", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def print_table(rows: list[dict], title: str) -> None:
    print(f"\n{title}")
    if not rows:
        return
    columns = ["concurrency", "throughput_tok_s", "ttft_mean_ms", "itl_mean_ms", "wall_seconds"]
    header = "  ".join(f"{c:>16s}" for c in columns)
    print(header)
    print("-" * len(header))
    for row in rows:
        print("  ".join(f"{row[c]:>16.2f}" if isinstance(row[c], float) else f"{row[c]:>16}" for c in columns))


def repeat(factory, repeats: int, *, key=lambda result: result.throughput) -> Measurement:
    """Run a workload several times and keep the median run, with its spread.

    This machine is a shared VM: the same configuration has varied by up to 40%
    between runs (concurrency 8 measured 38.1 and 54.3 tok/s minutes apart), so
    publishing one sample would be dishonest. The median is reported together with
    the min/max of the repeats -- a difference smaller than that band is noise.
    """
    results = [factory() for _ in range(max(1, repeats))]
    ordered = sorted(results, key=key)
    return Measurement(
        run=ordered[len(ordered) // 2],
        runs=len(results),
        throughput_min=min(result.throughput for result in results),
        throughput_max=max(result.throughput for result in results),
        ttft_mean_min_ms=1000 * min(result.ttft_mean for result in results),
        ttft_mean_max_ms=1000 * max(result.ttft_mean for result in results),
    )


def paired_repeat(
    baseline_factory,
    improved_factory,
    repeats: int,
    *,
    metric,
) -> PairedMeasurement:
    """Measure two arms back-to-back and take the ratio within each repetition.

    Running the serial arm and the batched arm minutes apart lets machine drift
    masquerade as a batching win. Here the arms are adjacent in time and their
    order alternates per repetition, so drift hits both arms equally and the
    reported ratio is the median of the per-repetition ratios.
    """
    baseline_runs: list[RunResult] = []
    improved_runs: list[RunResult] = []
    ratios: list[float] = []
    for index in range(max(1, repeats)):
        if index % 2 == 0:
            baseline = baseline_factory()
            improved = improved_factory()
        else:
            improved = improved_factory()
            baseline = baseline_factory()
        baseline_runs.append(baseline)
        improved_runs.append(improved)
        denominator = metric(improved)
        if denominator:
            ratios.append(metric(baseline) / denominator)

    def summarise(runs: list[RunResult], key) -> Measurement:
        ordered = sorted(runs, key=key)
        return Measurement(
            run=ordered[len(ordered) // 2],
            runs=len(runs),
            throughput_min=min(result.throughput for result in runs),
            throughput_max=max(result.throughput for result in runs),
            ttft_mean_min_ms=1000 * min(result.ttft_mean for result in runs),
            ttft_mean_max_ms=1000 * max(result.ttft_mean for result in runs),
        )

    return PairedMeasurement(
        baseline=summarise(baseline_runs, metric),
        improved=summarise(improved_runs, metric),
        ratio_median=statistics.median(ratios) if ratios else 0.0,
        ratio_min=min(ratios) if ratios else 0.0,
        ratio_max=max(ratios) if ratios else 0.0,
        pairs=len(ratios),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="nanoinfer benchmark sweep")
    parser.add_argument("--model-dir", default="models/smollm2-135m")
    parser.add_argument("--quick", action="store_true", help="shorter workload for a smoke run")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--repeat", type=int, default=3, help="runs per configuration (median kept)")
    parser.add_argument("--out", default=str(RESULTS_DIR))
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine_config = EngineConfig(
        block_size=16,
        num_kv_blocks=1024,
        max_num_seqs=32,
        max_num_batched_tokens=4096,
        max_model_len=4096,
        prefill_chunk_size=512,
        enable_prefix_caching=True,
    )
    print(f"loading {args.model_dir} ...")
    load_start = time.perf_counter()
    engine = Engine.from_pretrained(args.model_dir, engine_config, verbose=True)
    print(f"loaded in {time.perf_counter() - load_start:.2f}s")
    engine.start()

    def cold_concurrent(name: str, prompts: list[list[int]], tokens: int) -> RunResult:
        """Measure from a cold prefix cache.

        Repeating a point with prefix caching enabled silently measures a
        *warm-cache* run: the first repetition pays the prefill, the second adopts
        it and looks an order of magnitude faster, and the median then reports the
        warm number. Clearing the cache before every measured arm keeps repeats
        comparable (``prefix_cache_saved_tokens`` in the CSV proves it was 0).
        """
        engine.allocator.clear_cache()
        if engine.allocator.num_used_blocks:
            raise RuntimeError(
                f"{engine.allocator.num_used_blocks} KV block(s) still live before a "
                "measured arm; the previous run leaked"
            )
        return run_concurrent(engine, name, prompts, tokens)

    def cold_sequential(name: str, prompts: list[list[int]], tokens: int) -> RunResult:
        engine.allocator.clear_cache()
        if engine.allocator.num_used_blocks:
            raise RuntimeError(
                f"{engine.allocator.num_used_blocks} KV block(s) still live before a "
                "measured arm; the previous run leaked"
            )
        return run_sequential(engine, name, prompts, tokens)

    max_tokens = 24 if args.quick else args.max_tokens
    concurrency_levels = [1, 2, 4] if args.quick else [1, 2, 4, 8, 16]
    repeats = 1 if args.quick else max(1, args.repeat)

    all_rows: dict[str, list[dict]] = {}
    try:
        # Warm up: first forward pass pays page faults and BLAS thread spin-up.
        run_concurrent(engine, "warmup", [make_prompt(32, seed=99)], 8)

        # ---- 1. throughput vs concurrency -----------------------------------
        engine.config.max_num_seqs = 32
        rows = []
        for concurrency in concurrency_levels:
            prompts = [make_prompt(32, seed=seed) for seed in range(concurrency)]
            measurement = repeat(
                lambda c=concurrency, p=prompts: cold_concurrent(
                    f"concurrency-{c}", p, max_tokens
                ),
                repeats,
            )
            rows.append(measurement.as_row())
            run = measurement.run
            print(
                f"  concurrency {concurrency:2d}: {run.throughput:6.1f} tok/s "
                f"[{measurement.throughput_min:.1f}-{measurement.throughput_max:.1f}] "
                f"(ttft {1000 * run.ttft_mean:6.0f} ms, itl {1000 * run.itl_mean:5.0f} ms)"
            )
        all_rows["throughput_vs_concurrency"] = rows
        print_table(rows, f"Throughput vs concurrency (median of {repeats}, spread in CSV)")

        # ---- 2. continuous batching vs serial ---------------------------------
        num_requests = 3 if args.quick else 8
        prompts = [make_prompt(32, seed=seed) for seed in range(num_requests)]
        paired = paired_repeat(
            lambda: cold_sequential("serial", prompts, max_tokens),
            lambda: cold_concurrent("batched", prompts, max_tokens),
            repeats,
            metric=lambda result: result.wall_seconds,
        )
        serial, batched = paired.baseline, paired.improved
        print(
            f"\nSerial:  {serial.run.wall_seconds:6.2f}s ({serial.run.throughput:6.1f} tok/s)\n"
            f"Batched: {batched.run.wall_seconds:6.2f}s ({batched.run.throughput:6.1f} tok/s)\n"
            f"Speedup: {paired.ratio_median:.2f}x "
            f"[{paired.ratio_min:.2f}-{paired.ratio_max:.2f}] "
            f"at concurrency {num_requests} ({paired.pairs} paired runs)"
        )
        all_rows["serial_vs_batched"] = [
            {**serial.as_row(), "mode": "serial"},
            {
                **batched.as_row(),
                "mode": "continuous_batching",
                "speedup_median": round(paired.ratio_median, 2),
                "speedup_min": round(paired.ratio_min, 2),
                "speedup_max": round(paired.ratio_max, 2),
                "pairs": paired.pairs,
            },
        ]

        # ---- 3. TTFT vs prompt length ----------------------------------------
        engine.config.max_num_seqs = 1
        rows = []
        prompt_lengths = [16, 64, 256] if args.quick else [16, 64, 256, 1024]
        for length in prompt_lengths:
            measurement = repeat(
                lambda length=length: cold_concurrent(
                    f"prefill-{length}", [make_prompt(length, seed=length)], 8
                ),
                repeats,
                key=lambda result: result.ttft_mean,
            )
            row = measurement.as_row()
            # Prefill throughput: prompt tokens processed per second of TTFT.
            ttft = measurement.run.ttft_mean
            row["prefill_tok_s"] = round(length / ttft, 1) if ttft else 0.0
            row["prefill_tok_s_min"] = (
                round(length / (measurement.ttft_mean_max_ms / 1000), 1)
                if measurement.ttft_mean_max_ms
                else 0.0
            )
            row["prefill_tok_s_max"] = (
                round(length / (measurement.ttft_mean_min_ms / 1000), 1)
                if measurement.ttft_mean_min_ms
                else 0.0
            )
            rows.append(row)
            print(
                f"  prompt {length:5d} tokens: ttft {1000 * ttft:7.1f} ms "
                f"({row['prefill_tok_s']:7.1f} prefill tok/s, 8 output tokens, "
                f"{measurement.runs} runs)"
            )
        all_rows["ttft_vs_prompt_length"] = rows
        print_table(rows, "TTFT vs prompt length (concurrency 1)")

        # ---- 4. prefix caching -----------------------------------------------
        # Both arms run the same eight prompts; the paired repetitions alternate
        # arms so the ratio is not contaminated by machine drift. The ON arm warms
        # the cache with one request first, which models a shared system prompt
        # that is already resident -- the seven other requests then adopt it.
        engine.config.max_num_seqs = 8
        shared = make_prompt(512, seed=7)
        prompts = [make_prompt(512, prefix=shared, seed=100 + index) for index in range(8)]

        def cache_off_run() -> RunResult:
            engine.allocator.clear_cache()
            engine.config.enable_prefix_caching = False
            engine.allocator.enable_prefix_caching = False
            return run_concurrent(engine, "prefix-off", prompts, 16)

        def cache_on_run() -> RunResult:
            engine.allocator.clear_cache()
            engine.config.enable_prefix_caching = True
            engine.allocator.enable_prefix_caching = True
            run_concurrent(engine, "prefix-warm", [shared], 8)
            return run_concurrent(engine, "prefix-on", prompts, 16)

        paired = paired_repeat(
            cache_off_run, cache_on_run, repeats, metric=lambda result: result.ttft_mean
        )
        without_cache, with_cache = paired.baseline, paired.improved
        print(
            f"\nprefix cache ON : ttft {1000 * with_cache.run.ttft_mean:7.1f} ms, "
            f"{with_cache.run.throughput:6.1f} tok/s\n"
            f"prefix cache OFF: ttft {1000 * without_cache.run.ttft_mean:7.1f} ms, "
            f"{without_cache.run.throughput:6.1f} tok/s\n"
            f"TTFT improvement: {paired.ratio_median:.2f}x "
            f"[{paired.ratio_min:.2f}-{paired.ratio_max:.2f}] over {paired.pairs} paired runs"
        )
        all_rows["prefix_cache"] = [
            {**without_cache.as_row(), "mode": "disabled"},
            {
                **with_cache.as_row(),
                "mode": "enabled",
                "ttft_speedup_median": round(paired.ratio_median, 2),
                "ttft_speedup_min": round(paired.ratio_min, 2),
                "ttft_speedup_max": round(paired.ratio_max, 2),
                "pairs": paired.pairs,
            },
        ]

        environment = environment_report(engine, args.model_dir)
    finally:
        engine.stop()

    for name, rows in all_rows.items():
        write_csv(rows, out_dir / f"{name}.csv")
    (out_dir / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8", newline="\n")
    print(f"\nwrote CSV + environment.json to {out_dir}")

    if not args.no_plots:
        try:
            import plot

            plot.make_all_plots(out_dir, out_dir.parent / "plots")
        except ImportError as exc:  # pragma: no cover
            print(f"skipping plots: {exc}")

    print("\nmodel:", environment["model_dir"])
    print("params:", f"{environment['model_params'] / 1e6:.1f}M")
    print("cpu:", environment["processor"], f"({environment['cpu_count']} threads)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
