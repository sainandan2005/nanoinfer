"""Ablation: what the GEMV/GEMM dispatch threshold costs at 8 concurrent sequences.

ADR-14 claims the old threshold of 8 sent 8-concurrent decode down a slower path,
and that correcting it to 4 moved throughput from about 65 to 96 tok/s and the
serial-vs-batched win from about 1.71x to 2.54x. Those before/after numbers came
from sweep runs that were later overwritten by the tuned configuration, so they
had no committed artifact behind them. This script produces one: it runs the same
8-request workload at both thresholds, paired and repeated, with a cold prefix
cache, and writes `bench/results/dispatch_ablation.csv`.

    python bench/diagnostics/dispatch_ablation.py --model-dir models/smollm2-135m
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import run_sweep  # noqa: E402

import nanoinfer.nn.ops as ops  # noqa: E402
from nanoinfer.config import EngineConfig  # noqa: E402
from nanoinfer.serving.engine import Engine  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"


def _cold(engine: Engine) -> None:
    engine.allocator.clear_cache()
    if engine.allocator.num_used_blocks:
        raise RuntimeError("KV blocks still live before a measured arm")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", default="models/smollm2-135m")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--requests", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--out", default=str(RESULTS / "dispatch_ablation.csv"))
    args = parser.parse_args(argv)

    engine_config = EngineConfig(
        block_size=16,
        num_kv_blocks=1024,
        max_num_seqs=32,
        max_num_batched_tokens=4096,
        max_model_len=4096,
        prefill_chunk_size=512,
        enable_prefix_caching=True,
    )
    engine = Engine.from_pretrained(args.model_dir, engine_config, verbose=False).start()
    prompts = [run_sweep.make_prompt(32, seed=seed) for seed in range(args.requests)]
    shipped = ops._GEMV_ROW_THRESHOLD
    rows: list[dict[str, object]] = []

    try:
        run_sweep.run_concurrent(engine, "warmup", [run_sweep.make_prompt(32, seed=99)], 8)
        for repetition in range(args.repeat):
            for threshold in (8, 4):
                ops._GEMV_ROW_THRESHOLD = threshold
                # Alternate which arm runs first, as the sweep harness does, so
                # drift cannot favour one arm.
                serial_first = repetition % 2 == 0

                def measure_serial() -> run_sweep.RunResult:
                    _cold(engine)
                    return run_sweep.run_sequential(engine, "serial", prompts, args.max_tokens)

                def measure_batched() -> run_sweep.RunResult:
                    _cold(engine)
                    return run_sweep.run_concurrent(engine, "batched", prompts, args.max_tokens)

                if serial_first:
                    serial = measure_serial()
                    batched = measure_batched()
                else:
                    batched = measure_batched()
                    serial = measure_serial()

                speedup = serial.wall_seconds / batched.wall_seconds if batched.wall_seconds else 0.0
                for mode, result, ratio in (
                    ("serial", serial, 0.0),
                    ("continuous_batching", batched, speedup),
                ):
                    rows.append(
                        {
                            "threshold": threshold,
                            "repetition": repetition,
                            "mode": mode,
                            "requests": args.requests,
                            "output_tokens_per_request": args.max_tokens,
                            "wall_seconds": round(result.wall_seconds, 3),
                            "throughput_tok_s": round(result.throughput, 2),
                            "ttft_mean_ms": round(1000 * result.ttft_mean, 1),
                            "itl_mean_ms": round(1000 * result.itl_mean, 1),
                            "serial_vs_batched": round(ratio, 3) if ratio else "",
                        }
                    )
    finally:
        ops._GEMV_ROW_THRESHOLD = shipped
        engine.stop()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'threshold':>10s} {'batched tok/s':>14s} {'range':>16s} {'serial/batched':>16s}")
    for threshold in (8, 4):
        batched = [row for row in rows if row["threshold"] == threshold and row["mode"] != "serial"]
        ratios = [float(row["serial_vs_batched"]) for row in batched if row["serial_vs_batched"]]
        throughputs = [float(row["throughput_tok_s"]) for row in batched]
        print(
            f"{threshold:10d} {np.median(throughputs):14.1f} "
            f"{min(throughputs):7.1f}-{max(throughputs):<8.1f} "
            f"{np.median(ratios):16.2f}x"
        )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
