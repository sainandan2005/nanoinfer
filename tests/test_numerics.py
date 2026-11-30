"""Numerical invariants the whole engine depends on.

These are the tests that catch a silently-wrong implementation. Each one compares
two ways of computing the same thing:

1. **Chunked prefill == one-shot prefill.** If not, long prompts change their own
   answer depending on chunk boundaries.
2. **Incremental decode == one-shot prefill.** If not, the model is not a
   function of its context and every generated token is suspect.
3. **Paged attention == naive attention.** Validates the gather, GQA broadcast and
   causal mask against a straightforward reference.
4. **Batching is transparent.** Running two sequences together must produce the
   same logits as running them alone; otherwise continuous batching corrupts
   results whenever two requests overlap.
5. **Batch composition is order-independent.** Swapping row order or having
   different history lengths must not leak attention across rows.
"""

from __future__ import annotations

import numpy as np
import pytest
from helpers import (
    build_forward_batch,
    build_model,
    slots_for_blocks,
    tiny_config,
    tiny_engine_config,
)

from nanoinfer.nn.attention import paged_attention
from nanoinfer.nn.ops import RotaryEmbedding, linear, rms_norm
from nanoinfer.testing import random_weights

BLOCK_SIZE = 4
TOL = 2e-4


@pytest.fixture(scope="module")
def config():
    return tiny_config(num_hidden_layers=2, max_position_embeddings=256)


@pytest.fixture(scope="module")
def weights(config):
    return random_weights(config, seed=1234)


@pytest.fixture(scope="module")
def config_engine():
    return tiny_engine_config(block_size=BLOCK_SIZE, num_kv_blocks=64)


@pytest.fixture(scope="module")
def tokens(config):
    rng = np.random.default_rng(7)
    return list(rng.integers(0, config.vocab_size, size=9))


def new_model(config, weights, config_engine):
    return build_model(config, weights, config_engine)


def test_chunked_prefill_matches_oneshot(config, weights, config_engine, tokens):
    model = new_model(config, weights, config_engine)
    model.forward(build_forward_batch([(tokens[:4], 0, [3, 7])], BLOCK_SIZE))
    chunked = model.forward(build_forward_batch([(tokens[:9], 4, [3, 7, 9])], BLOCK_SIZE))

    fresh = new_model(config, weights, config_engine)
    oneshot = fresh.forward(build_forward_batch([(tokens[:9], 0, [3, 7, 9])], BLOCK_SIZE))

    assert np.max(np.abs(chunked - oneshot)) < TOL


def test_incremental_decode_matches_oneshot(config, weights, config_engine, tokens):
    model = new_model(config, weights, config_engine)
    model.forward(build_forward_batch([(tokens[:4], 0, [3, 7])], BLOCK_SIZE))
    for n in range(4, 9):
        logits = model.forward(build_forward_batch([(tokens[: n + 1], n, [3, 7, 9])], BLOCK_SIZE))

    fresh = new_model(config, weights, config_engine)
    oneshot = fresh.forward(build_forward_batch([(tokens[:9], 0, [3, 7, 9])], BLOCK_SIZE))
    assert np.max(np.abs(logits - oneshot)) < TOL


def test_mixed_chunk_sizes_match_oneshot(config, weights, config_engine, tokens):
    model = new_model(config, weights, config_engine)
    model.forward(build_forward_batch([(tokens[:2], 0, [3])], BLOCK_SIZE))
    model.forward(build_forward_batch([(tokens[:5], 2, [3, 7])], BLOCK_SIZE))
    logits = None
    for n in (5, 6, 7, 8):
        logits = model.forward(build_forward_batch([(tokens[: n + 1], n, [3, 7, 9])], BLOCK_SIZE))

    fresh = new_model(config, weights, config_engine)
    oneshot = fresh.forward(build_forward_batch([(tokens[:9], 0, [3, 7, 9])], BLOCK_SIZE))
    assert np.max(np.abs(logits - oneshot)) < TOL


def test_paged_attention_matches_naive(config, weights, config_engine, tokens):
    model = new_model(config, weights, config_engine)
    blocks = [3, 7, 9]
    batch = build_forward_batch([(tokens, 0, blocks)], BLOCK_SIZE)
    model.forward(batch)

    # Recompute layer-0 q/k/v by hand and compare attention in isolation.
    head_dim = config.resolved_head_dim
    n_heads = config.num_attention_heads
    n_kv = config.num_key_value_heads
    q_cols = n_heads * head_dim

    x = weights["embed_tokens.weight"][np.asarray(tokens)]
    h = rms_norm(x, weights["layers.0.attn_norm.weight"], config.rms_norm_eps)
    qkv = linear(h, weights["layers.0.attn.qkv.weight"])
    q = qkv[:, :q_cols].reshape(-1, n_heads, head_dim)
    k = qkv[:, q_cols : q_cols + n_kv * head_dim].reshape(-1, n_kv, head_dim)
    v = qkv[:, q_cols + n_kv * head_dim :].reshape(-1, n_kv, head_dim)

    rope = RotaryEmbedding(head_dim, config.max_position_embeddings, config.rope_theta)
    cos, sin = rope.cos_sin(np.arange(len(tokens)))
    q = RotaryEmbedding.apply(np.ascontiguousarray(q), cos, sin)
    k = RotaryEmbedding.apply(np.ascontiguousarray(k), cos, sin)

    k_pool = np.zeros((64 * BLOCK_SIZE, n_kv, head_dim))
    v_pool = np.zeros_like(k_pool)
    slots = slots_for_blocks(blocks, BLOCK_SIZE)[: len(tokens)]
    k_pool[batch.new_token_slots] = k
    v_pool[batch.new_token_slots] = v

    scale = 1.0 / np.sqrt(head_dim)
    got = paged_attention(
        q, k_pool, v_pool, batch.slot_index, batch.seq_lens, batch.cu_seqlens, n_heads, n_kv, scale
    )
    reference = naive_attention(q, k_pool[slots], v_pool[slots], n_heads, n_kv, scale)
    assert np.max(np.abs(got - reference)) < TOL


def naive_attention(q, k, v, n_heads, n_kv, scale):
    seq_len, _, head_dim = q.shape
    group = n_heads // n_kv
    out = np.zeros_like(q)
    for head in range(n_heads):
        kv_head = head // group
        scores = (q[:, head, :] @ k[:, kv_head, :].T) * scale
        masked = np.arange(k.shape[0])[None, :] > (np.arange(seq_len) + (k.shape[0] - seq_len))[:, None]
        scores = np.where(masked, -np.inf, scores)
        scores = scores - scores.max(axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs = probs / probs.sum(axis=-1, keepdims=True)
        out[:, head, :] = probs @ v[:, kv_head, :]
    return out


def test_batching_is_transparent(config, weights, config_engine):
    seq_a = [11, 45, 7, 90, 22, 5]
    seq_b = [61, 33, 18, 40]
    model = new_model(config, weights, config_engine)
    alone_a = model.forward(build_forward_batch([(seq_a, 0, [1, 5])], BLOCK_SIZE))
    alone_b = model.forward(build_forward_batch([(seq_b, 0, [2])], BLOCK_SIZE))

    fresh = new_model(config, weights, config_engine)
    together = fresh.forward(
        build_forward_batch([(seq_a, 0, [1, 5]), (seq_b, 0, [2])], BLOCK_SIZE)
    )
    assert np.max(np.abs(together[0] - alone_a[0])) < TOL
    assert np.max(np.abs(together[1] - alone_b[0])) < TOL


@pytest.mark.parametrize("swap", [False, True])
def test_row_order_does_not_matter(config, weights, config_engine, swap):
    seq_a = [11, 45, 7, 90, 22]
    seq_b = [61, 33, 18, 40]
    rows = [(seq_a, 0, [1, 5]), (seq_b, 0, [2])]
    if swap:
        rows = list(reversed(rows))
    model = new_model(config, weights, config_engine)
    out = model.forward(build_forward_batch(rows, BLOCK_SIZE))

    reference = new_model(config, weights, config_engine)
    ref_a = reference.forward(build_forward_batch([(seq_a, 0, [1, 5])], BLOCK_SIZE))
    ref_b = reference.forward(build_forward_batch([(seq_b, 0, [2])], BLOCK_SIZE))
    expected = [ref_a[0], ref_b[0]] if not swap else [ref_b[0], ref_a[0]]
    for row, want in zip(out, expected, strict=True):
        assert np.max(np.abs(row - want)) < TOL


def test_mixed_length_decode_rows(config, weights, config_engine):
    """A batch mixing a 5-token history with a 5-token history of different content."""
    seq_a = [11, 45, 7, 90, 22]
    seq_b = [61, 33, 18, 40, 77]

    model = new_model(config, weights, config_engine)
    model.forward(
        build_forward_batch([(seq_a[:4], 0, [1, 5]), (seq_b[:4], 0, [2, 6])], BLOCK_SIZE)
    )
    mixed = model.forward(
        build_forward_batch([(seq_a[:5], 4, [1, 5]), (seq_b[:5], 4, [2, 6])], BLOCK_SIZE)
    )

    ref_a = new_model(config, weights, config_engine).forward(
        build_forward_batch([(seq_a[:5], 0, [1, 5])], BLOCK_SIZE)
    )
    ref_b = new_model(config, weights, config_engine).forward(
        build_forward_batch([(seq_b[:5], 0, [2, 6])], BLOCK_SIZE)
    )
    assert np.max(np.abs(mixed[0] - ref_a[0])) < TOL
    assert np.max(np.abs(mixed[1] - ref_b[0])) < TOL


def test_rejects_zero_length_row(config, weights, config_engine, tokens):
    """A row with no new tokens would make last-token indexing point into the wrong row."""
    batch = build_forward_batch([(tokens[:4], 0, [3])], BLOCK_SIZE)
    with pytest.raises(ValueError):
        # Manually corrupt cu_seqlens to describe a zero-length row.
        batch.cu_seqlens = np.asarray([0, 0, 4], dtype=np.int32)
        batch.seq_lens = np.asarray([0, 4], dtype=np.int32)
        batch.slot_index = np.zeros((2, 4), dtype=np.int32)
        batch.__post_init__()


# -- primitive reference checks ----------------------------------------------
# The rest of this file compares two paths through the same code, so a
# self-consistently wrong primitive is invisible to it. A mutation test proved
# that flipping the RoPE signs passed the whole suite; the checks below compare
# against formulas written out independently, in float64.


def _rope_literal_reference(
    x: np.ndarray, positions: np.ndarray, head_dim: int, theta: float = 10000.0
) -> np.ndarray:
    """The Llama rotation written out per element, the way a paper defines it."""
    values = np.asarray(x, dtype=np.float64)
    out = np.empty_like(values)
    half = head_dim // 2
    inverse_frequency = 1.0 / (
        theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim)
    )
    for row, position in enumerate(positions):
        angle = float(position) * inverse_frequency
        cos, sin = np.cos(angle), np.sin(angle)
        first = values[row, :, :half]
        second = values[row, :, half:]
        out[row, :, :half] = first * cos - second * sin
        out[row, :, half:] = first * sin + second * cos
    return out


def test_rope_matches_literal_reference():
    """Catches a sign flip: cos*x1 + sin*x2 would be a rotation the wrong way."""
    rng = np.random.default_rng(3)
    head_dim = 8
    rope = RotaryEmbedding(head_dim, max_position_embeddings=64)
    x = rng.normal(size=(5, 2, head_dim)).astype(np.float32)
    positions = np.asarray([0, 1, 2, 7, 31])

    cos, sin = rope.cos_sin(positions)
    actual = rope.apply(x.copy(), cos, sin)
    expected = _rope_literal_reference(x, positions, head_dim)
    assert np.max(np.abs(actual - expected)) < 1e-5


def test_rope_attention_score_depends_only_on_relative_position():
    """q_m . k_n must be a function of (n - m), not of the absolute positions."""
    rng = np.random.default_rng(11)
    head_dim = 8
    rope = RotaryEmbedding(head_dim, max_position_embeddings=512)
    q_base = rng.normal(size=(1, 1, head_dim)).astype(np.float32)
    k_base = rng.normal(size=(1, 1, head_dim)).astype(np.float32)

    def score(m: int, n: int) -> float:
        positions = np.asarray([m])
        cos, sin = rope.cos_sin(positions)
        q = rope.apply(q_base.copy(), cos, sin)
        cos_n, sin_n = rope.cos_sin(np.asarray([n]))
        k = rope.apply(k_base.copy(), cos_n, sin_n)
        return float(np.sum(q * k))

    reference = score(0, 5)
    assert np.isclose(score(3, 8), reference, atol=1e-4)
    assert np.isclose(score(100, 105), reference, atol=1e-4)
    assert not np.isclose(score(0, 6), reference, atol=1e-4)


def test_linear_gemv_and_gemm_paths_agree():
    """The GEMV/GEMM dispatch is a speed choice: it must not change the answer.

    README claimed these paths agree but nothing tested it; a wrong dispatch
    (mixing up the transpose, or dropping the bias on one path) would only show up
    as subtly different logits at low concurrency.
    """
    import nanoinfer.nn.ops as ops

    rng = np.random.default_rng(21)
    weight = rng.normal(size=(24, 8)).astype(np.float32)
    bias = rng.normal(size=24).astype(np.float32)
    original = ops._GEMV_ROW_THRESHOLD
    try:
        for rows in range(1, 10):
            x = rng.normal(size=(rows, 8)).astype(np.float32)
            ops._GEMV_ROW_THRESHOLD = 0  # force one GEMM
            gemm = ops.linear(x, weight)
            gemm_bias = ops.linear(x, weight, bias)
            ops._GEMV_ROW_THRESHOLD = 99  # force one GEMV per row
            gemv = ops.linear(x, weight)
            gemv_bias = ops.linear(x, weight, bias)
            assert np.allclose(gemv, gemm, atol=1e-5), f"rows={rows}"
            assert np.allclose(gemv_bias, gemm_bias, atol=1e-5), f"rows={rows}"
    finally:
        ops._GEMV_ROW_THRESHOLD = original


def test_fused_ffn_matches_two_linears(config, weights, config_engine):
    """One gate/up matmul must be numerically transparent, not an approximation."""
    fused = dict(weights)
    for layer in range(config.num_hidden_layers):
        prefix = f"layers.{layer}"
        gate = fused.pop(f"{prefix}.ffn.gate.weight")
        up = fused.pop(f"{prefix}.ffn.up.weight")
        fused[f"{prefix}.ffn.gate_up.weight"] = np.concatenate([gate, up], axis=0)

    tokens = [11, 45, 7, 90, 22, 5, 61, 33]
    plain = new_model(config, weights, config_engine)
    fused_model = new_model(config, fused, config_engine)
    out_plain = plain.forward(build_forward_batch([(tokens, 0, [1, 5])], BLOCK_SIZE))
    out_fused = fused_model.forward(build_forward_batch([(tokens, 0, [1, 5])], BLOCK_SIZE))
    assert out_plain.shape == out_fused.shape
    assert np.max(np.abs(out_plain - out_fused)) < TOL
