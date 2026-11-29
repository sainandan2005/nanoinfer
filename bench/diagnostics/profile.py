"""Reproduce the micro-benchmarks behind docs/performance.md.

`bench/run_sweep.py` measures the *server*. This script measures the *engine
internals* that explain those server numbers:

  1. ``blas``   — cost of one small GEMM vs BLAS thread count. Justifies
                  nanoinfer/blas.py and the "cap the threads" decision.
  2. ``gemv``   — whole-model decode cost, per-row GEMV vs single GEMM. Justifies
                  ``_GEMV_ROW_THRESHOLD`` in nanoinfer/nn/ops.py.
  3. ``phases`` — where a forward pass spends its time (MLP vs attention vs LM head).

Usage:
    python bench/diagnostics/profile.py --model-dir models/smollm2-135m
    python bench/diagnostics/profile.py --model-dir models/smollm2-135m --only blas
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402

import nanoinfer.nn.ops as ops
from nanoinfer.blas import BlasThreadLimiter
from nanoinfer.cache.kv_cache import KVCache
from nanoinfer.config import EngineConfig, ModelConfig
from nanoinfer.nn.attention import paged_attention
from nanoinfer.nn.model import ForwardBatch, LlamaModel
from nanoinfer.nn.ops import RotaryEmbedding, linear, rms_norm, silu
from nanoinfer.weights import load_weights

WARMUP = 3


def median_seconds(fn: Callable[[], object], repeats: int = 7) -> float:
    for _ in range(WARMUP):
        fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    return sorted(samples)[len(samples) // 2]


# -- 1. BLAS threading -------------------------------------------------------
def bench_blas(thread_options: tuple[int, ...] = (1, 2, 4, 6, 12)) -> None:
    rng = np.random.default_rng(0)
    row_counts = (1, 4, 32, 1024)
    cases = {
        rows: (
            rng.standard_normal((rows, 576)).astype(np.float32),
            rng.standard_normal((1536, 576)).astype(np.float32),
        )
        for rows in row_counts
    }
    print(f"{'threads':>8s} " + " ".join(f"{f'({r},576)':>11s}" for r in row_counts))
    for threads in thread_options:
        cells = []
        with BlasThreadLimiter(threads):
            for rows in row_counts:
                x, w = cases[rows]
                cells.append(median_seconds(lambda x=x, w=w: x @ w.T) * 1000)
        print(f"{threads:8d} " + " ".join(f"{cell:11.3f}" for cell in cells))
    print("(ms per matmul against a (576,1536) weight; a decode step issues ~210)")


# -- 2. GEMV vs GEMM on the whole model -------------------------------------
def decode_batch(history: int, batch: int) -> ForwardBatch:
    """Build the forward batch for `batch` sequences each appending one token."""
    ids, positions, new_slots, cu_seqlens, seq_lens, rows = [], [], [], [0], [], []
    cursor = 0
    width = history + 1
    for index in range(batch):
        ids.append(100 + index)
        positions.append(history)
        new_slots.append(cursor + history)
        cu_seqlens.append(len(ids))
        seq_lens.append(history + 1)
        rows.append(np.arange(index * width, (index + 1) * width, dtype=np.int32))
        cursor += width
    padded = np.full((len(rows), width), -1, dtype=np.int32)
    for index, row in enumerate(rows):
        padded[index, : row.shape[0]] = row
    return ForwardBatch(
        input_ids=np.asarray(ids, np.int32),
        positions=np.asarray(positions, np.int32),
        cu_seqlens=np.asarray(cu_seqlens, np.int32),
        seq_lens=np.asarray(seq_lens, np.int32),
        slot_index=padded,
        new_token_slots=np.asarray(new_slots, np.int32),
    )


def bench_gemv(model: LlamaModel, threads: int = 2) -> None:
    print(f"{'batch':>6s} {'GEMV ms':>9s} {'GEMM ms':>9s} {'GEMV tok/s':>11s} {'GEMM tok/s':>11s}")
    for batch in (1, 2, 4, 8, 12, 16, 32):
        batch_obj = decode_batch(64, batch)
        with BlasThreadLimiter(threads):
            ops._GEMV_ROW_THRESHOLD = 8
            gemv = median_seconds(lambda b=batch_obj: model.forward(b)) * 1000
            ops._GEMV_ROW_THRESHOLD = 0
            gemm = median_seconds(lambda b=batch_obj: model.forward(b)) * 1000
        ops._GEMV_ROW_THRESHOLD = 8
        print(f"{batch:6d} {gemv:9.1f} {gemm:9.1f} {batch / gemv * 1000:11.1f} {batch / gemm * 1000:11.1f}")


# -- 3. forward-pass phase breakdown ----------------------------------------
def bench_phases(model: LlamaModel, threads: int = 2) -> None:
    config = model.config
    head_dim = config.resolved_head_dim
    n_heads, n_kv = config.num_attention_heads, config.num_key_value_heads
    q_cols = n_heads * head_dim
    kv_cols = n_kv * head_dim
    weights = model.weights
    kv = model.kv_cache
    rope = RotaryEmbedding(head_dim, config.max_position_embeddings, config.rope_theta)

    for label, q_len in (("decode (1 new token)", 1), ("prefill (32 tokens)", 32),
                         ("prefill (256 tokens)", 256)):
        total = q_len
        ids = np.arange(100, 100 + total, dtype=np.int32)
        positions = np.arange(total, dtype=np.int32)
        slots = np.arange(total, dtype=np.int32)
        seq_lens = np.asarray([total], np.int32)
        cu_seqlens = np.asarray([0, total], np.int32)
        slot_index = np.arange(total, dtype=np.int32)[None, :]
        batch = ForwardBatch(ids, positions, cu_seqlens, seq_lens, slot_index, slots)

        with BlasThreadLimiter(threads):
            for _ in range(WARMUP):
                model.forward(batch)
            phases: dict[str, float] = {}

            @contextmanager
            def timed(name: str, _phases: dict[str, float] = phases) -> Iterator[None]:
                start = time.perf_counter()
                try:
                    yield
                finally:
                    _phases[name] = _phases.get(name, 0.0) + (time.perf_counter() - start)

            with timed("embed"):
                x = weights["embed_tokens.weight"][ids]
            cos, sin = rope.cos_sin(positions)
            for layer in range(config.num_hidden_layers):
                prefix = f"layers.{layer}"
                with timed("rmsnorm"):
                    h = rms_norm(x, weights[f"{prefix}.attn_norm.weight"], config.rms_norm_eps)
                with timed("qkv"):
                    qkv = linear(h, weights[f"{prefix}.attn.qkv.weight"])
                q = np.ascontiguousarray(qkv[:, :q_cols].reshape(-1, n_heads, head_dim))
                k = np.ascontiguousarray(qkv[:, q_cols:q_cols + kv_cols].reshape(-1, n_kv, head_dim))
                v = qkv[:, q_cols + kv_cols:].reshape(-1, n_kv, head_dim)
                with timed("rope"):
                    q = RotaryEmbedding.apply(q, cos, sin)
                    k = RotaryEmbedding.apply(k, cos, sin)
                kv.write(layer, slots, k, v)
                with timed("attention"):
                    attention = paged_attention(
                        q, kv.k[layer], kv.v[layer], slot_index, seq_lens, cu_seqlens,
                        n_heads, n_kv, 1.0 / np.sqrt(head_dim))
                with timed("o_proj"):
                    x = x + linear(attention.reshape(-1, q_cols), weights[f"{prefix}.attn.o.weight"])
                with timed("rmsnorm"):
                    h2 = rms_norm(x, weights[f"{prefix}.ffn_norm.weight"], config.rms_norm_eps)
                with timed("ffn_gate_up"):
                    gate = linear(h2, weights[f"{prefix}.ffn.gate.weight"])
                    up = linear(h2, weights[f"{prefix}.ffn.up.weight"])
                with timed("ffn_down"):
                    x = x + linear(silu(gate) * up, weights[f"{prefix}.ffn.down.weight"])
            with timed("lm_head"):
                linear(x[[total - 1]], weights["lm_head.weight"])

        grand = sum(phases.values())
        print(f"\n{label}: {grand * 1000:.1f} ms")
        for name in sorted(phases, key=lambda key: -phases[key]):
            if phases[name] / grand > 0.01:
                print(f"   {name:12s} {phases[name] * 1000:8.2f} ms  {100 * phases[name] / grand:5.1f}%")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="engine internals profiling")
    parser.add_argument("--model-dir", default="models/smollm2-135m")
    parser.add_argument("--only", choices=["blas", "gemv", "phases"], default=None)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)

    if args.only in (None, "blas"):
        print("== 1. small-GEMM cost vs BLAS threads ==")
        bench_blas()

    if args.only in ("gemv", "phases"):
        model_dir = Path(args.model_dir)
        if not (model_dir / "config.json").exists():
            print(f"\n(skipping: no checkpoint at {model_dir})")
            return 0
        config = ModelConfig.from_json(model_dir)
        engine_config = EngineConfig(block_size=16, num_kv_blocks=256, max_num_seqs=32,
                                     max_num_batched_tokens=4096, max_model_len=4096,
                                     prefill_chunk_size=512)
        kv_cache = KVCache.from_config(engine_config, config.num_key_value_heads,
                                       config.resolved_head_dim, config.num_hidden_layers)
        model = LlamaModel(config, load_weights(model_dir, config, dtype="float32").tensors,
                           kv_cache)
        if args.only in (None, "gemv"):
            print(f"\n== 2. whole-model decode: GEMV vs GEMM ({model.num_params / 1e6:.1f}M params) ==")
            bench_gemv(model, args.threads)
        if args.only in (None, "phases"):
            print("\n== 3. forward-pass phase breakdown ==")
            bench_phases(model, args.threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
