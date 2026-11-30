"""A/B: per-phase BLAS thread policy vs one fixed thread count.

Decode-sized matmuls (a few rows) are faster with ~2 BLAS threads; prefill-sized
matmuls (hundreds of rows) are faster with more. The engine now switches per
forward pass (`nanoinfer/blas.py`, `bench/results/microbench_blas.csv`). This
script measures whether that actually helps end to end, on the same machine:

* fixed 2 threads for everything (the previous behaviour);
* per-phase with 4, 8 or 12 prefill threads.

Workloads: TTFT for 256- and 1024-token prompts (prefill-dominated) and
single-stream decode throughput (must not regress). Every arm starts with a cold
prefix cache; variants alternate order each repetition.

    python bench/diagnostics/blas_policy.py --model-dir models/smollm2-135m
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

from nanoinfer.config import EngineConfig  # noqa: E402
from nanoinfer.serving.engine import Engine  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"

VARIANTS: list[tuple[str, int, int]] = [
    ("fixed-2", 2, 2),
    ("per-phase-4", 2, 4),
    ("per-phase-8", 2, 8),
    ("per-phase-12", 2, 12),
]

WORKLOADS: list[tuple[str, int, int]] = [
    ("prefill-256", 256, 8),
    ("prefill-1024", 1024, 8),
    ("decode", 32, 32),
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", default="models/smollm2-135m")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--out", default=str(RESULTS / "blas_policy.csv"))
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
    prompts = {name: run_sweep.make_prompt(length, seed=length) for name, length, _ in WORKLOADS}
    rows: list[dict[str, object]] = []

    try:
        run_sweep.run_concurrent(engine, "warmup", [run_sweep.make_prompt(32, seed=99)], 8)
        for repetition in range(args.repeat):
            order = VARIANTS if repetition % 2 == 0 else list(reversed(VARIANTS))
            for name, decode_threads, prefill_threads in order:
                engine.configure_blas_threads(
                    decode=decode_threads, prefill=prefill_threads, prefill_min_tokens=128
                )
                for workload, prompt_tokens, max_tokens in WORKLOADS:
                    engine.allocator.clear_cache()
                    result = run_sweep.run_concurrent(
                        engine, f"{name}-{workload}", [prompts[workload]], max_tokens
                    )
                    rows.append(
                        {
                            "variant": name,
                            "decode_threads": decode_threads,
                            "prefill_threads": prefill_threads,
                            "workload": workload,
                            "prompt_tokens": prompt_tokens,
                            "output_tokens": max_tokens,
                            "repetition": repetition,
                            "wall_seconds": round(result.wall_seconds, 3),
                            "ttft_mean_ms": round(1000 * result.ttft_mean, 1),
                            "throughput_tok_s": round(result.throughput, 2),
                            "switch_count": engine.stats()["blas_thread_switches"],
                        }
                    )
    finally:
        engine.stop()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'variant':<14s} {'prefill-256 TTFT':>17s} {'prefill-1024 TTFT':>19s} {'decode tok/s':>14s}")
    for name, _, _ in VARIANTS:
        cells = []
        for workload, _, _ in WORKLOADS:
            values = [
                row
                for row in rows
                if row["variant"] == name and row["workload"] == workload
            ]
            if workload == "decode":
                metric = [float(row["throughput_tok_s"]) for row in values]
            else:
                metric = [float(row["ttft_mean_ms"]) for row in values]
            cells.append(np.median(metric))
        print(f"{name:<14s} {cells[0]:16.1f}ms {cells[1]:18.1f}ms {cells[2]:13.1f}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
