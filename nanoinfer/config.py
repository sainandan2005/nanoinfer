"""Configuration objects: what the model is, and how the engine should run it.

`ModelConfig` mirrors the subset of a Hugging Face ``config.json`` that actually
changes the computation graph for Llama/Qwen2-family decoder-only transformers.
Everything the forward pass needs to know about tensor shapes lives here, so the
model code contains no magic numbers and no shape guessing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ModelConfig:
    """Static shape/metadata of a decoder-only transformer.

    Only Llama-family features are modelled (RMSNorm, RoPE, SwiGLU, GQA,
    optional QKV/MLP bias, optional tied embeddings). That covers Llama 2/3,
    SmolLM2, Qwen2/2.5, Mistral and TinyLlama, which is enough to be useful
    without turning into a general-purpose model loader.
    """

    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    vocab_size: int
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    max_position_embeddings: int = 2048
    head_dim: int | None = None
    tie_word_embeddings: bool = False
    attention_bias: bool = False
    mlp_bias: bool = False
    hidden_act: str = "silu"
    eos_token_ids: tuple[int, ...] = (2,)
    bos_token_id: int | None = 1
    dtype: str = "float32"
    """Storage dtype for weights. ``float32`` is the default because BLAS fp32
    matmul is the only path that is actually vectorised on CPU."""

    # Anything else from config.json we do not interpret but want to keep around
    # (architectures, model_type, ...) for logging and debugging.
    extra: dict[str, Any] = field(default_factory=dict, compare=False)

    # -- derived shapes -------------------------------------------------------
    @property
    def resolved_head_dim(self) -> int:
        return self.head_dim or (self.hidden_size // self.num_attention_heads)

    @property
    def num_query_groups(self) -> int:
        """Query heads per KV head (GQA ratio). 1 means plain multi-head attention."""
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def qkv_out_features(self) -> int:
        return (self.num_attention_heads + 2 * self.num_key_value_heads) * self.resolved_head_dim

    # -- construction ---------------------------------------------------------
    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ModelConfig:
        """Build from an HF ``config.json`` payload, tolerating vendor quirks."""

        def pick(*names: str, default: Any = None) -> Any:
            for name in names:
                if name in raw and raw[name] is not None:
                    return raw[name]
            return default

        n_heads = int(pick("num_attention_heads"))
        n_kv = int(pick("num_key_value_heads", default=n_heads))
        hidden = int(pick("hidden_size", "n_embd"))
        head_dim = pick("head_dim")
        if head_dim is None:
            # Older configs omit head_dim; Qwen2 uses hidden//heads, but a few
            # models carry a head_dim that does not divide hidden_size.
            head_dim = hidden // n_heads

        eos = pick("eos_token_id", default=2)
        eos_ids = tuple(int(e) for e in (eos if isinstance(eos, (list, tuple)) else [eos]))

        known = {
            "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
            "num_key_value_heads", "vocab_size", "rms_norm_eps", "rope_theta",
            "max_position_embeddings", "head_dim", "tie_word_embeddings", "attention_bias",
            "mlp_bias", "hidden_act", "eos_token_id", "bos_token_id", "dtype",
            "torch_dtype", "architectures", "model_type", "transformers_version",
        }
        return cls(
            hidden_size=hidden,
            intermediate_size=int(pick("intermediate_size", "n_inner", default=4 * hidden)),
            num_hidden_layers=int(pick("num_hidden_layers", "n_layer")),
            num_attention_heads=n_heads,
            num_key_value_heads=n_kv,
            vocab_size=int(pick("vocab_size")),
            rms_norm_eps=float(pick("rms_norm_eps", "layer_norm_eps", default=1e-5)),
            rope_theta=float(pick("rope_theta", default=10000.0)),
            max_position_embeddings=int(pick("max_position_embeddings", default=2048)),
            head_dim=int(head_dim),
            tie_word_embeddings=bool(pick("tie_word_embeddings", default=False)),
            attention_bias=bool(pick("attention_bias", default=False)),
            mlp_bias=bool(pick("mlp_bias", default=False)),
            hidden_act=str(pick("hidden_act", default="silu")),
            eos_token_ids=eos_ids,
            bos_token_id=pick("bos_token_id"),
            dtype=str(pick("dtype", "torch_dtype", default="float32")).replace("torch.", ""),
            extra={k: v for k, v in raw.items() if k not in known},
        )

    @classmethod
    def from_json(cls, path: str | Path) -> ModelConfig:
        path = Path(path)
        if path.is_dir():
            path = path / "config.json"
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def to_dict(self) -> dict[str, Any]:
        out = {
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "vocab_size": self.vocab_size,
            "rms_norm_eps": self.rms_norm_eps,
            "rope_theta": self.rope_theta,
            "max_position_embeddings": self.max_position_embeddings,
            "head_dim": self.resolved_head_dim,
            "tie_word_embeddings": self.tie_word_embeddings,
            "attention_bias": self.attention_bias,
            "mlp_bias": self.mlp_bias,
            "hidden_act": self.hidden_act,
            "eos_token_id": list(self.eos_token_ids),
            "bos_token_id": self.bos_token_id,
            "dtype": self.dtype,
        }
        return out

    @property
    def num_params_nominal(self) -> int:
        """Exact parameter count implied by this config (incl. tied/untied head)."""
        h, i, v = self.hidden_size, self.intermediate_size, self.vocab_size
        head_dim, n_kv, n_q = self.resolved_head_dim, self.num_key_value_heads, self.num_attention_heads
        # qkv output is (n_q + 2*n_kv) * head_dim; o_proj is (h, n_q*head_dim).
        per_layer_attn = h * head_dim * (2 * n_q + 2 * n_kv)
        per_layer_mlp = 3 * h * i
        per_layer_norm = 2 * h
        per_layer_bias = head_dim * (n_q + 2 * n_kv) if self.attention_bias else 0
        embed = v * h
        head = embed if self.tie_word_embeddings else 2 * embed
        return (
            self.num_hidden_layers * (per_layer_attn + per_layer_mlp + per_layer_norm + per_layer_bias)
            + head
            + h  # final norm
        )


@dataclass
class EngineConfig:
    """Runtime knobs for the serving engine (scheduling + KV memory).

    The defaults are sized for a CPU box running a ~135M model. They are
    deliberately conservative: the block allocator will refuse requests rather
    than silently swap, and the scheduler will not admit a sequence it cannot
    schedule to completion.
    """

    block_size: int = 16
    """Tokens per KV cache block. 16 is the vLLM default and a good compromise
    between allocator overhead and internal fragmentation."""

    num_kv_blocks: int = 512
    """Size of the paged KV pool. Memory per block is
    ``2 (K,V) * num_layers * block_size * num_kv_heads * head_dim * 4 bytes``.
    At SmolLM2-135M (30 layers, 3 KV heads, head_dim 64, block_size 16) one
    block is 720 KiB, so 512 blocks is ~360 MiB of KV cache — sized to fit
    comfortably next to ~500 MiB of fp32 weights on a 16 GB laptop."""

    max_num_seqs: int = 32
    """Hard cap on concurrently running sequences (a batch-size cap)."""

    max_num_batched_tokens: int = 2048
    """Token budget per scheduler step. Prefill is chunked to respect it."""

    max_model_len: int = 4096
    """Longest single sequence we will serve (prompt + generation)."""

    prefill_chunk_size: int = 512
    """Maximum prefill tokens per sequence per step, for chunked prefill."""

    enable_prefix_caching: bool = True
    """Share KV blocks between sequences whose prompt prefixes hash alike."""

    enable_chunked_prefill: bool = True
    """Interleave prefill and decode in one batch so decode latency does not
    stall behind a long prompt (the "head-of-line blocking" problem)."""

    seed: int | None = None
    """Seed for the engine-level RNG; per-request sampling still derives its own
    stream so results are reproducible regardless of arrival order."""

    blas_threads: int | None = None
    """Threads each BLAS call may use during *decode*. ``None`` picks a measured
    conservative default (see :mod:`nanoinfer.blas`).

    Small GEMMs are *slower* with many BLAS threads: on a 12-vCPU machine a
    (4,576)x(576,1536) matmul takes 0.29 ms with 2 threads and 2.37 ms with 12,
    and a decode step issues ~210 of them. Prefill-sized matmuls are the mirror
    image (see ``prefill_blas_threads``), which is why the engine switches thread
    count per phase. Raw data in ``bench/results/microbench_blas.csv``."""

    prefill_blas_threads: int | None = None
    """Threads for prefill-sized forward passes. ``None`` picks the measured
    default (up to 8). Decode keeps using ``blas_threads``; the switch happens
    when a forward pass carries at least ``blas_prefill_min_tokens`` new tokens.
    """

    blas_prefill_min_tokens: int = 128
    """New tokens in one forward pass at which the engine uses prefill threads.

    Below this the matmuls are decode-sized where thread barriers dominate; at
    128 rows the measurement flips in favour of more threads (see
    ``bench/results/microbench_blas.csv``)."""

    max_waiting_requests: int = 64
    """Bounded admission queue. ``Engine.add_request`` rejects with 429 once this
    many requests are waiting, so an overloaded server sheds load instead of
    accepting an unbounded queue and failing requests later. ``0`` disables the
    bound (the old behaviour)."""

    overload_retry_after_s: float = 1.0
    """``Retry-After`` value returned with 429 responses when the queue is full."""

    fuse_mlp: bool = True
    """Fuse each layer's gate/up FFN projections into one matmul at load time.

    The FFN holds two-thirds of the parameters, and its gate/up pair is two matmuls
    over the same input. One (2*intermediate, hidden) matmul replaces them, so a
    decode step issues ~30 fewer BLAS calls. The forward pass splits the result back
    into gate/up halves, so the arithmetic is unchanged (regression-tested); measured
    speedup in ``bench/results/mlp_fusion.csv``. Set False to load the classic
    layout (useful for A/B benchmarks and for callers that inspect weights).
    """

    max_queue_wait_s: float = 30.0
    """Estimated queue wait above which a new request is rejected with 429.

    A depth bound is machine- and model-size dependent; this is the client-facing
    statement instead: "you would wait longer than this". The estimate comes from
    the engine's recent step time and the number of queued requests, so it is a
    coarse signal. ``0`` disables the wait-based check (the depth bound still
    applies).
    """

    def __post_init__(self) -> None:
        if self.block_size <= 0:
            raise ValueError("block_size must be positive")
        if self.max_num_seqs <= 0:
            raise ValueError("max_num_seqs must be positive")
        if self.num_kv_blocks <= 0:
            raise ValueError("num_kv_blocks must be positive")
        if self.max_model_len <= self.block_size:
            raise ValueError("max_model_len must exceed block_size")
        if self.max_waiting_requests < 0:
            raise ValueError("max_waiting_requests must be >= 0 (0 disables the bound)")
        if self.overload_retry_after_s <= 0:
            raise ValueError("overload_retry_after_s must be positive")
        if self.max_queue_wait_s < 0:
            raise ValueError("max_queue_wait_s must be >= 0 (0 disables the check)")


def tiny_llama_config(**overrides: Any) -> ModelConfig:
    """A deliberately tiny Llama config used by the test suite.

    Small enough that a full forward pass runs in milliseconds, but structurally
    complete: GQA (4 query heads, 2 KV heads), odd head_dim (8), and a vocab that
    is not a power of two.
    """
    base: dict[str, Any] = {
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "vocab_size": 96,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "max_position_embeddings": 128,
        "tie_word_embeddings": False,
        "attention_bias": False,
        "mlp_bias": False,
        "eos_token_ids": (2,),
        "bos_token_id": 1,
    }
    base.update(overrides)
    return ModelConfig(**base)


def default_dtype_for(config: ModelConfig) -> np.dtype:
    return np.dtype(config.dtype if config.dtype in {"float32", "float16"} else "float32")
