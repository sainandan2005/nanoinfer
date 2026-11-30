"""A/B: fused gate/up FFN projection vs the classic two-matmul layout.

The FFN holds two-thirds of SmolLM2's parameters, and its gate and up projections
read the *same* input; they are two (1536, 576) matmuls per layer that can be one
(3072, 576) matmul followed by a split. That removes ~30 BLAS calls per decode step
and halves the FFN weight-read passes for the pair (one larger read instead of two
smaller ones).

This script loads the real checkpoint in both layouts and measures single-stream
decode and 8-request batched throughput, alternating modes each repetition so
machine drift does not favour one layout. Raw output:
``bench/results/mlp_fusion.csv``.

    python bench/diagnostics/mlp_fusion.py --model-dir models/smollm2-135m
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


def _engine_config(fuse_mlp: bool) -> EngineConfig:
    return EngineConfig(
        block_size=16,
        num_kv_blocks=1024,
        max_num_seqs=32,
        max_num_batched_tokens=4096,
        max_model_len=4096,
        prefill_chunk_size=512,
        enable_prefix_caching=True,
        fuse_mlp=fuse_mlp,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", default="models/smollm2-135m")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--out", default=str(RESULTS / "mlp_fusion.csv"))
    args = parser.parse_args(argv)

    workloads = [("single-stream", 1, 32), ("batched-8", 8, 32)]
    rows: list[dict[str, object]] = []
    params_by_mode: dict[bool, int] = {}

    for repetition in range(args.repeat):
        modes = [False, True] if repetition % 2 == 0 else [True, False]
        for fused in modes:
            engine = Engine.from_pretrained(
                args.model_dir, _engine_config(fused), verbose=False
            ).start()
            try:
                params_by_mode[fused] = engine.model.num_params
                run_sweep.run_concurrent(engine, "warmup", [run_sweep.make_prompt(32, seed=99)], 8)
                for name, concurrency, _ in workloads:
                    engine.allocator.clear_cache()
                    if engine.allocator.num_used_blocks:
                        raise RuntimeError("KV blocks leaked between measured arms")
                    prompts = [
                        run_sweep.make_prompt(32, seed=100 + index)
                        for index in range(concurrency)
                    ]
                    result = run_sweep.run_concurrent(
                        engine, f"{name}-{'fused' if fused else 'split'}", prompts, args.max_tokens
                    )
                    rows.append(
                        {
                            "fused_mlp": fused,
                            "repetition": repetition,
                            "workload": name,
                            "concurrency": concurrency,
                            "output_tokens": args.max_tokens,
                            "wall_seconds": round(result.wall_seconds, 3),
                            "throughput_tok_s": round(result.throughput, 2),
                            "ttft_mean_ms": round(1000 * result.ttft_mean, 1),
                            "itl_mean_ms": round(1000 * result.itl_mean, 1),
                            "model_params": engine.model.num_params,
                            "ffn_gate_up_matmul_calls_per_layer": 1 if fused else 2,
                        }
                    )
            finally:
                engine.stop()

    if params_by_mode.get(False) != params_by_mode.get(True):
        raise SystemExit(
            f"fusion changed the parameter count: split={params_by_mode.get(False)} "
            f"fused={params_by_mode.get(True)} (it must be transparent)"
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    print(
        f"{'workload':<14s} {'split tok/s':>12s} {'fused tok/s':>12s} "
        f"{'paired change':>14s} {'range':>14s}"
    )
    for name, _, _ in workloads:
        split_rows = {
            int(row["repetition"]): float(row["throughput_tok_s"])
            for row in rows
            if row["workload"] == name and not row["fused_mlp"]
        }
        fused_rows = {
            int(row["repetition"]): float(row["throughput_tok_s"])
            for row in rows
            if row["workload"] == name and row["fused_mlp"]
        }
        # Compare within a repetition: absolute throughput drifts between them, so
        # the ratio of the two arms measured back-to-back is the stable statistic.
        ratios = [
            fused_rows[rep] / split_rows[rep]
            for rep in split_rows
            if rep in fused_rows and split_rows[rep]
        ]
        median_ratio = float(np.median(ratios)) if ratios else 1.0
        split_tp = float(np.median(list(split_rows.values())))
        fused_tp = float(np.median(list(fused_rows.values())))
        span = f"{min(ratios):.2f}-{max(ratios):.2f}x" if ratios else "n/a"
        print(
            f"{name:<14s} {split_tp:12.1f} {fused_tp:12.1f} "
            f"{100.0 * (median_ratio - 1.0):+13.1f}% {span:>14s}"
        )
    print(f"params identical in both layouts: {params_by_mode.get(True)}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
