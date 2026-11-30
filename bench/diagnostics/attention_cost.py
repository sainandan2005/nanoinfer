"""Measure the cost of paged attention as context grows (the ADR-7 latency bill).

ADR-7 in `docs/design-decisions.md` justifies chunked-softmax attention by its
*bounded memory*: peak memory is O(query chunk), not O(context). What it used to
omit is the other half of the trade-off -- the per-layer gather through the block
table and the softmax passes are O(context) in *time*, so a long-context decode
step pays for every cached token even though only one new token is computed.

This diagnostic measures that cost directly, with the same one-layer pool layout
the model uses, and writes `bench/results/attention_vs_context.csv`:

    python bench/diagnostics/attention_cost.py
    python bench/diagnostics/attention_cost.py --model-dir models/smollm2-135m

Numbers are medians of `--repeat` runs after warmup, and min/max are kept so the
spread is visible. Offline: no checkpoint needed unless `--model-dir` is given.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

RESULTS = Path(__file__).resolve().parents[1] / "results"


def _median_ms(fn, repeats: int = 7, warmup: int = 2) -> tuple[float, float, float]:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    ordered = sorted(samples)
    return (
        1000 * ordered[len(ordered) // 2],
        1000 * ordered[0],
        1000 * ordered[-1],
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", default=None, help="read head counts from a checkpoint")
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--out", default=str(RESULTS / "attention_vs_context.csv"))
    parser.add_argument(
        "--contexts", default="64,256,1024,2048,4096,8192", help="comma-separated context lengths"
    )
    args = parser.parse_args(argv)

    # Dimensions: prefer the real checkpoint so the numbers apply to the model the
    # docs attribute them to; fall back to SmolLM2-135M's shape.
    num_heads, num_kv_heads, head_dim = 9, 3, 64
    if args.model_dir:
        from nanoinfer.config import ModelConfig

        config = ModelConfig.from_json(Path(args.model_dir))
        num_heads = config.num_attention_heads
        num_kv_heads = config.num_key_value_heads
        head_dim = config.resolved_head_dim

    from nanoinfer.cache.kv_cache import KVCache
    from nanoinfer.nn.attention import paged_attention

    contexts = [int(value) for value in args.contexts.split(",")]
    block_size = 16
    num_blocks = max(64, int(np.ceil(max(contexts) / block_size)) + 8)
    cache = KVCache(num_blocks=num_blocks, block_size=block_size, num_kv_heads=num_kv_heads, head_dim=head_dim)
    rng = np.random.default_rng(0)
    cache.k[:] = rng.standard_normal(cache.k.shape).astype(np.float32)
    cache.v[:] = rng.standard_normal(cache.v.shape).astype(np.float32)
    scale = 1.0 / float(np.sqrt(head_dim))

    rows: list[dict[str, object]] = []
    print(f"{'context':>8s} {'q_len':>6s} {'attention ms':>14s} {'gather ms':>11s} {'per-layer x layers':>18s}")
    for q_len in (1, 32):
        for context in contexts:
            if context < q_len:
                continue
            slots = np.arange(context, dtype=np.int32)
            slot_index = slots[None, :]
            seq_lens = np.asarray([context], dtype=np.int32)
            cu_seqlens = np.asarray([0, q_len], dtype=np.int32)
            q = rng.standard_normal((q_len, num_heads, head_dim)).astype(np.float32)
            k_pool, v_pool = cache.k[0], cache.v[0]

            def gather(_pool=k_pool, _slots=slots) -> None:
                _pool[_slots]

            def attend(
                _q=q,
                _k=k_pool,
                _v=v_pool,
                _slot_index=slot_index,
                _seq_lens=seq_lens,
                _cu_seqlens=cu_seqlens,
            ) -> None:
                paged_attention(
                    _q,
                    _k,
                    _v,
                    _slot_index,
                    _seq_lens,
                    _cu_seqlens,
                    num_heads,
                    num_kv_heads,
                    scale,
                )

            gather_ms, _, _ = _median_ms(gather, args.repeat)
            attention_ms, attention_min, attention_max = _median_ms(attend, args.repeat)
            rows.append(
                {
                    "context_tokens": context,
                    "q_len": q_len,
                    "attention_ms_median": round(attention_ms, 3),
                    "attention_ms_min": round(attention_min, 3),
                    "attention_ms_max": round(attention_max, 3),
                    "gather_ms_median": round(gather_ms, 3),
                    "attention_minus_gather_ms": round(attention_ms - gather_ms, 3),
                    "runs": args.repeat,
                    "num_attention_heads": num_heads,
                    "num_kv_heads": num_kv_heads,
                    "head_dim": head_dim,
                    "block_size": block_size,
                }
            )
            print(
                f"{context:8d} {q_len:6d} {attention_ms:14.3f} {gather_ms:11.3f} "
                f"{attention_ms * 30:18.1f}"
            )

    # Compare against one full decode step (30 layers) so the reader can see the
    # fraction of a token's latency that long-context attention accounts for.
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {out}")
    decode_rows = [row for row in rows if row["q_len"] == 1]
    if decode_rows:
        worst = max(decode_rows, key=lambda row: row["context_tokens"])
        print(
            f"decode at {worst['context_tokens']} tokens: {worst['attention_ms_median']:.2f} ms/layer "
            f"= {worst['attention_ms_median'] * 30:.0f} ms/token over 30 layers"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
