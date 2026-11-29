"""Attention over a paged KV cache, with grouped-query heads and chunked keys.

Two things make this function different from the textbook
``softmax(QK^T / sqrt(d)) V``:

**Grouped-query attention (GQA).** Query heads outnumber KV heads (9:3 for
SmolLM2, 14:2 for Qwen2.5-0.5B). Rather than materialising a repeated K/V per
query head — which would defeat the memory saving — the query tensor is reshaped
to ``(num_kv_heads, group_size, q_len, head_dim)`` and broadcast against
``(num_kv_heads, 1, key_len, head_dim)``. NumPy's batched matmul then does the
right thing with no copies, and the KV cache stays small. GQA exists precisely
because decode is bandwidth-bound (Lane, 2023): at batch 1 the cache is the
traffic, so shrinking it 3–7x is a direct speedup.

**Chunked keys with online softmax.** A naive implementation builds the full
``(q_len, key_len)`` score matrix. For a 32k-context Qwen2.5 prompt that is
3 × 3 × 512 × 32768 × 4 bytes = 600 MB *per layer*, which is how you OOM a
laptop. Instead keys are walked in chunks and the softmax is accumulated with the
running-max trick (Milakov & Gimelshein, 2018) — the same algebra that Flash
Attention uses. Peak memory becomes ``q_len × chunk`` instead of ``q_len ×
key_len``, at the cost of keeping a rescaled output accumulator.

The trade-off is that peak attention memory is bounded by
``max_keys_per_chunk``, not by context length. That is what lets this engine
serve 8k–32k contexts in a few hundred MB of scratch.
"""

from __future__ import annotations

import numpy as np

_NEG_INF = np.float32(-np.inf)
# Sentinel for "no keys seen yet". Must be finite so that the first
# ``exp(m - m_new)`` is 1 rather than NaN (NaN would contaminate the accumulator).
_M_INIT = np.float32(-1e30)


def paged_attention(
    q: np.ndarray,
    k_pool: np.ndarray,
    v_pool: np.ndarray,
    slot_index: np.ndarray,
    seq_lens: np.ndarray,
    cu_seqlens: np.ndarray,
    num_attention_heads: int,
    num_kv_heads: int,
    scale: float | None = None,
    max_keys_per_chunk: int = 1024,
) -> np.ndarray:
    """Compute attention output for a ragged batch of sequences.

    Args:
        q: ``(total_new_tokens, num_attention_heads, head_dim)`` queries. Row ``r``
            of the batch owns ``q[cu_seqlens[r]:cu_seqlens[r + 1]]``, which are its
            newly appended tokens (a whole prompt on prefill, one token on decode).
        k_pool: ``(num_slots, num_kv_heads, head_dim)`` flat KV key pool.
        v_pool: same shape, values.
        slot_index: ``(batch, max_slots)`` physical slot ids; row ``r``'s first
            ``seq_lens[r]`` entries are valid, the rest is padding.
        seq_lens: ``(batch,)`` total key length per sequence *including* the new
            tokens (they were already written to the pool by the caller).
        cu_seqlens: ``(batch + 1,)`` offsets into ``q``.
        num_attention_heads: query head count.
        num_kv_heads: KV head count; must divide ``num_attention_heads``.
        scale: softmax scale; defaults to ``1 / sqrt(head_dim)``.
        max_keys_per_chunk: keys processed per online-softmax iteration.

    Returns:
        ``(total_new_tokens, num_attention_heads, head_dim)`` attention output.
    """
    batch = seq_lens.shape[0]
    head_dim = q.shape[-1]
    group_size = num_attention_heads // num_kv_heads
    scale = float(scale if scale is not None else 1.0 / np.sqrt(head_dim))

    out = np.empty_like(q)
    chunk = max(1, int(max_keys_per_chunk))

    for row in range(batch):
        q_start = int(cu_seqlens[row])
        q_end = int(cu_seqlens[row + 1])
        q_len = q_end - q_start
        if q_len == 0:
            continue
        key_len = int(seq_lens[row])
        if key_len <= 0:
            out[q_start:q_end] = 0.0
            continue

        slots = slot_index[row, :key_len]

        # (q_len, H, D) -> (Hkv, G, q_len, D): one reshape, no data copy.
        q_row = q[q_start:q_end].reshape(q_len, num_kv_heads, group_size, head_dim)
        q_row = np.ascontiguousarray(q_row.transpose(1, 2, 0, 3))

        acc = np.zeros((num_kv_heads, group_size, q_len, head_dim), dtype=np.float32)
        running_max = np.full((num_kv_heads, group_size, q_len, 1), _M_INIT, dtype=np.float32)
        running_sum = np.zeros((num_kv_heads, group_size, q_len, 1), dtype=np.float32)

        # Absolute key position of query token j is (key_len - q_len + j): the new
        # tokens sit at the end of the sequence, so causality is a simple triangle.
        query_pos = (
            (key_len - q_len + np.arange(q_len))[:, None] if q_len > 1 else None
        )

        for chunk_start in range(0, key_len, chunk):
            chunk_end = min(chunk_start + chunk, key_len)
            k_blk = k_pool[slots[chunk_start:chunk_end]]  # (kc, Hkv, D)
            v_blk = v_pool[slots[chunk_start:chunk_end]]

            # (Hkv, D, kc) and (Hkv, kc, D), contiguous for BLAS.
            k_t = np.ascontiguousarray(k_blk.transpose(1, 2, 0))
            v_t = np.ascontiguousarray(v_blk.transpose(1, 0, 2))

            # (Hkv, 1, D, kc) broadcasts over the group axis -> (Hkv, G, q_len, kc)
            scores = np.matmul(q_row, k_t[:, None, :, :])
            scores *= scale

            if query_pos is not None:
                key_pos = chunk_start + np.arange(chunk_end - chunk_start)
                causal_mask = key_pos[None, :] > query_pos  # (q_len, kc)
                scores = np.where(causal_mask[None, None, :, :], _NEG_INF, scores)

            chunk_max = scores.max(axis=-1, keepdims=True)
            new_max = np.maximum(running_max, chunk_max)
            alpha = np.exp(running_max - new_max)  # 1.0 on the first chunk
            p = np.exp(scores - new_max)  # masked entries are exp(-inf) == 0

            running_sum = running_sum * alpha + p.sum(axis=-1, keepdims=True)
            acc = acc * alpha + np.matmul(p, v_t[:, None, :, :])
            running_max = new_max

        out_row = acc / np.maximum(running_sum, 1e-30)
        out[q_start:q_end] = out_row.transpose(2, 0, 1, 3).reshape(q_len, num_attention_heads, head_dim)

    return out
