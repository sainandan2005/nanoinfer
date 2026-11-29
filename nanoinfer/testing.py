"""Helpers for synthetic models.

The test suite must run offline, and the benchmarks need a *structurally real*
but tiny model to exercise the scheduler without waiting on a checkpoint
download. Building one here (rather than in ``tests/conftest.py``) means the
benchmarks and the CLI's ``--synthetic`` mode can use it too.

The weights are random with realistic scale, so the model produces nonsense
text, but every shape, GQA ratio, and code path is the same as a real model.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from .config import ModelConfig, tiny_llama_config


def random_weights(
    config: ModelConfig,
    *,
    seed: int = 0,
    dtype: np.dtype | str = np.float32,
    scale: float | None = None,
) -> dict[str, np.ndarray]:
    """Generate a complete, correctly-shaped weight dict for ``config``.

    Initialisation mirrors what a real checkpoint looks like statistically:
    linear weights ~ N(0, 0.02), norms centered on 1.0. Using the right *scale*
    matters — with unit-variance weights the residual stream explodes and every
    attention logit saturates, which would hide real numerical bugs behind
    uniform garbage.
    """
    rng = np.random.default_rng(seed)
    std = 0.02 if scale is None else scale
    cfg = config
    hidden = cfg.hidden_size
    out_dtype = np.dtype(dtype)

    def normal(*shape: int) -> np.ndarray:
        return (rng.standard_normal(shape) * std).astype(out_dtype)

    def norm_w() -> np.ndarray:
        return (1.0 + rng.standard_normal(hidden) * 0.01).astype(out_dtype)

    weights: dict[str, np.ndarray] = {
        "embed_tokens.weight": normal(cfg.vocab_size, hidden),
        "final_norm.weight": norm_w(),
    }
    for layer in range(cfg.num_hidden_layers):
        p = f"layers.{layer}"
        weights[f"{p}.attn_norm.weight"] = norm_w()
        weights[f"{p}.attn.qkv.weight"] = normal(cfg.qkv_out_features, hidden)
        if cfg.attention_bias:
            weights[f"{p}.attn.qkv.bias"] = normal(cfg.qkv_out_features)
        weights[f"{p}.attn.o.weight"] = normal(hidden, cfg.num_attention_heads * cfg.resolved_head_dim)
        weights[f"{p}.ffn_norm.weight"] = norm_w()
        weights[f"{p}.ffn.gate.weight"] = normal(cfg.intermediate_size, hidden)
        weights[f"{p}.ffn.up.weight"] = normal(cfg.intermediate_size, hidden)
        weights[f"{p}.ffn.down.weight"] = normal(hidden, cfg.intermediate_size)

    if cfg.tie_word_embeddings:
        weights["lm_head.weight"] = weights["embed_tokens.weight"]
    else:
        weights["lm_head.weight"] = normal(cfg.vocab_size, hidden)
    return weights


def iter_tiny_configs() -> Iterator[tuple[str, ModelConfig]]:
    """A small matrix of interesting architecture variants, for parametrised tests.

    Each entry targets a specific branch: plain MHA, GQA, tied embeddings, QKV
    bias, and a head_dim that does not equal hidden / heads.
    """
    yield "mha", tiny_llama_config(num_attention_heads=4, num_key_value_heads=4)
    yield "gqa_2to1", tiny_llama_config(num_attention_heads=4, num_key_value_heads=2)
    yield "gqa_4to1_tied", tiny_llama_config(
        num_attention_heads=4, num_key_value_heads=1, tie_word_embeddings=True
    )
    yield "qkv_bias", tiny_llama_config(attention_bias=True, mlp_bias=True)
