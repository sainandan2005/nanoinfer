"""The decoder-only transformer, written as a single readable forward pass.

This is a Llama-family model (Llama 2/3, SmolLM2, Qwen2/2.5, Mistral, TinyLlama
all share it):

    x = embed(ids)
    for each layer:
        x = x + attn(rmsnorm(x))          # GQA + RoPE + KV cache
        x = x + mlp(rmsnorm(x))           # SwiGLU
    logits = rmsnorm(x) @ lm_head.T

Two implementation choices are worth calling out because they are where naive
NumPy ports lose all their speed:

**Everything is one flat batch.** The batch is ``total_new_tokens`` tokens laid
out end to end (a "ragged" batch), with ``cu_seqlens`` marking each sequence's
slice. Every matmul in the network therefore runs once over the whole batch
instead of once per sequence. On CPU this is the difference between ~5 and ~40
tokens/second, because BLAS wants big matrices and Python wants few calls.

**The LM head only runs on the last token of each sequence.** The vocabulary
projection is ``hidden x vocab`` — for Qwen2.5 that is 896 x 152k, which is more
arithmetic than several transformer layers combined. During a prefill step we
only need logits for the final token, so only those rows are projected.

Prefill and decode use the *same* code path: a decode step is just a batch where
every sequence contributes one token. That is what makes continuous batching
possible later — the engine does not care whether a row is a 900-token prompt or
a single appended token.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from ..cache.kv_cache import KVCache
from ..config import ModelConfig
from .attention import paged_attention
from .ops import RotaryEmbedding, linear, rms_norm, silu


@dataclass
class ForwardBatch:
    """A ragged batch of sequences sharing one forward pass.

    Attributes:
        input_ids: ``(total_new_tokens,)`` concatenated new token ids.
        positions: ``(total_new_tokens,)`` absolute position of each token.
        cu_seqlens: ``(batch + 1,)`` offsets into ``input_ids``. Sequence ``r``
            owns ``input_ids[cu_seqlens[r]:cu_seqlens[r + 1]]``.
        seq_lens: ``(batch,)`` total sequence length *after* this step, i.e.
            including the new tokens (which the caller has already written to
            the KV cache... except the ones computed in this very pass).
        slot_index: ``(batch, max_slots)`` flat KV slot ids per sequence, padded
            with ``-1``.
        new_token_slots: ``(total_new_tokens,)`` flat KV slot where each new
            token's K/V must be written.
    """

    input_ids: np.ndarray
    positions: np.ndarray
    cu_seqlens: np.ndarray
    seq_lens: np.ndarray
    slot_index: np.ndarray
    new_token_slots: np.ndarray

    def __post_init__(self) -> None:
        n_tokens = int(self.input_ids.shape[0])
        if self.positions.shape[0] != n_tokens:
            raise ValueError("positions must align with input_ids")
        if self.new_token_slots.shape[0] != n_tokens:
            raise ValueError("new_token_slots must align with input_ids")
        if int(self.cu_seqlens[0]) != 0 or int(self.cu_seqlens[-1]) != n_tokens:
            raise ValueError("cu_seqlens must start at 0 and end at total_new_tokens")
        if self.cu_seqlens.shape[0] != self.seq_lens.shape[0] + 1:
            raise ValueError("cu_seqlens must have batch + 1 entries")
        if self.slot_index.shape[0] != self.seq_lens.shape[0]:
            raise ValueError("slot_index must have one row per sequence")
        # A zero-token row would make ``last_token_indices`` point into the
        # previous sequence's tokens, silently returning the wrong logits. The
        # scheduler never produces one, so treat it as a programming error.
        if np.any(np.diff(self.cu_seqlens) <= 0):
            raise ValueError("every sequence in a batch must contribute at least one new token")

    @property
    def batch_size(self) -> int:
        return int(self.seq_lens.shape[0])

    @property
    def num_new_tokens(self) -> int:
        return int(self.input_ids.shape[0])

    @property
    def num_decode_rows(self) -> int:
        """How many sequences are in single-token (decode) mode."""
        return int(np.sum(np.diff(self.cu_seqlens) == 1))

    @property
    def last_token_indices(self) -> np.ndarray:
        """Index into the flat token axis of each sequence's final token."""
        return np.asarray(self.cu_seqlens[1:] - 1, dtype=np.int64)


class LlamaModel:
    """Weights + forward pass. Stateless apart from the KV cache it writes into."""

    def __init__(
        self,
        config: ModelConfig,
        weights: Mapping[str, np.ndarray],
        kv_cache: KVCache,
    ) -> None:
        self.config = config
        self.weights = weights
        self.kv_cache = kv_cache

        cfg = config
        if kv_cache.num_kv_heads != cfg.num_key_value_heads:
            raise ValueError(
                f"KV cache has {kv_cache.num_kv_heads} heads but model needs "
                f"{cfg.num_key_value_heads}"
            )
        if kv_cache.head_dim != cfg.resolved_head_dim:
            raise ValueError("KV cache head_dim does not match model config")

        rope_scaling = cfg.extra.get("rope_scaling")
        self.rope = RotaryEmbedding(
            head_dim=cfg.resolved_head_dim,
            max_position_embeddings=cfg.max_position_embeddings,
            rope_theta=cfg.rope_theta,
            rope_scaling=rope_scaling if isinstance(rope_scaling, dict) else None,
        )
        self.scale = 1.0 / float(np.sqrt(cfg.resolved_head_dim))

        # Fail fast with a readable message rather than a KeyError 30 layers deep.
        # The FFN may be loaded as gate+up or as one fused gate_up tensor.
        self._fused_mlp = "layers.0.ffn.gate_up.weight" in weights
        ffn_suffixes = (
            ("ffn.gate_up.weight",) if self._fused_mlp else ("ffn.gate.weight", "ffn.up.weight")
        )
        required = [
            "embed_tokens.weight",
            "final_norm.weight",
            "lm_head.weight",
            *(
                f"layers.{i}.{suffix}"
                for i in range(cfg.num_hidden_layers)
                for suffix in (
                    "attn_norm.weight",
                    "attn.qkv.weight",
                    "attn.o.weight",
                    "ffn_norm.weight",
                    "ffn.down.weight",
                    *ffn_suffixes,
                )
            ),
        ]
        missing = [name for name in required if name not in weights]
        if missing:
            preview = ", ".join(missing[:6])
            raise KeyError(
                f"checkpoint is missing {len(missing)} tensor(s) required by this "
                f"architecture: {preview}{' ...' if len(missing) > 6 else ''}"
            )

    # -- introspection --------------------------------------------------------
    @property
    def num_params(self) -> int:
        seen: set[int] = set()
        total = 0
        for array in self.weights.values():
            if id(array) not in seen:
                seen.add(id(array))
                total += int(array.size)
        return total

    @property
    def max_position_embeddings(self) -> int:
        return self.rope.max_position_embeddings

    # -- forward pass ---------------------------------------------------------
    def forward(self, batch: ForwardBatch, *, logits_last_token: bool = True) -> np.ndarray:
        """Run the network over a ragged batch.

        Args:
            batch: the tokens to process. K/V for every new token is written into
                ``self.kv_cache`` as a side effect.
            logits_last_token: if True (the serving path), return ``(batch, vocab)``
                logits for each sequence's final token. If False, return the full
                hidden state ``(total_new_tokens, hidden)``, which the tests and
                the Opus-style debugging in ``bench/`` use.

        Returns:
            ``(batch, vocab_size)`` logits, or ``(total_new_tokens, hidden_size)``.
        """
        cfg = self.config
        n_heads, n_kv, head_dim = (
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.resolved_head_dim,
        )
        q_cols = n_heads * head_dim
        kv_cols = n_kv * head_dim
        embed = self.weights["embed_tokens.weight"]

        x = embed[batch.input_ids]  # (T, hidden)
        cos, sin = self.rope.cos_sin(batch.positions)
        scale = self.scale

        for layer in range(cfg.num_hidden_layers):
            prefix = f"layers.{layer}"
            attn_norm = self.weights[f"{prefix}.attn_norm.weight"]
            qkv_w = self.weights[f"{prefix}.attn.qkv.weight"]
            qkv_b = self.weights.get(f"{prefix}.attn.qkv.bias")
            o_w = self.weights[f"{prefix}.attn.o.weight"]

            h = rms_norm(x, attn_norm, cfg.rms_norm_eps)
            qkv = linear(h, qkv_w, qkv_b)

            q = qkv[:, :q_cols].reshape(-1, n_heads, head_dim)
            k = qkv[:, q_cols : q_cols + kv_cols].reshape(-1, n_kv, head_dim)
            v = qkv[:, q_cols + kv_cols :].reshape(-1, n_kv, head_dim)

            q = RotaryEmbedding.apply(np.ascontiguousarray(q), cos, sin)
            k = RotaryEmbedding.apply(np.ascontiguousarray(k), cos, sin)

            # Publish this layer's K/V before attending: attention for a token
            # must see its own key (the causal mask keeps it from seeing *later*
            # keys, which are not written yet). Each layer owns its own slice.
            self.kv_cache.write(layer, batch.new_token_slots, k, v)

            attn = paged_attention(
                q,
                self.kv_cache.k[layer],
                self.kv_cache.v[layer],
                batch.slot_index,
                batch.seq_lens,
                batch.cu_seqlens,
                n_heads,
                n_kv,
                scale,
            )
            x = x + linear(attn.reshape(-1, q_cols), o_w)

            ffn_norm = self.weights[f"{prefix}.ffn_norm.weight"]
            h = rms_norm(x, ffn_norm, cfg.rms_norm_eps)
            if self._fused_mlp:
                fused = linear(h, self.weights[f"{prefix}.ffn.gate_up.weight"])
                half = fused.shape[-1] // 2
                gate = fused[..., :half]
                up = fused[..., half:]
            else:
                gate = linear(h, self.weights[f"{prefix}.ffn.gate.weight"])
                up = linear(h, self.weights[f"{prefix}.ffn.up.weight"])
            x = x + linear(silu(gate) * up, self.weights[f"{prefix}.ffn.down.weight"])

        x = rms_norm(x, self.weights["final_norm.weight"], cfg.rms_norm_eps)
        if not logits_last_token:
            return x
        return linear(x[batch.last_token_indices], self.weights["lm_head.weight"])
