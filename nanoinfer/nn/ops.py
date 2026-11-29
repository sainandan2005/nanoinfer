"""Numerical primitives for a Llama-family decoder.

Everything is float32 in, float32 out. The design goal is *legibility over
micro-optimisation*: each function is one line of maths that maps to something
you could write on a whiteboard. The performance work lives in the batching
strategy (see ``serving/``), not in hand-unrolled loops, because on CPU the
bottleneck is memory bandwidth, not instruction count.
"""

from __future__ import annotations

import numpy as np

_F32 = np.float32

#: Below this many rows, calling GEMV per row beats one skinny GEMM.
#:
#: Measured on a 12-vCPU box with 2 BLAS threads, a raw (rows, 576) @ (576, 1536):
#:     2 rows: 0.394 ms as one GEMM vs 0.150 ms as two GEMVs
#:     8 rows: 0.345 ms vs 0.643 ms   <- raw-matmul crossover
#:    32 rows: 0.667 ms vs 3.097 ms
#:
#: Whole-model decode favours the GEMV path for longer than the raw matmul does,
#: because a GEMM amortises a single weight read across all rows while the GEMV
#: loop re-reads the weights per row. Measured whole-model (SmolLM2-135M, 64-token
#: history, ms per step for the whole batch):
#:
#:     batch:      1     2     3     4     6     8    12    16    32
#:     GEMV:    26.8  47.8  65.4 103.6 154.2 130.5 199.8 179.0 285.4
#:     GEMM:    26.6  83.8 130.7 135.4 170.7 143.1 174.4 192.9 260.9
#:
#: so the dispatch threshold is 8, not 6: below it the per-row path is worth up to
#: 1.75x at low concurrency; above it the shared weight read wins.
_GEMV_ROW_THRESHOLD = 8


def linear(x: np.ndarray, weight: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
    """``x @ weight.T (+ bias)`` for an HF-style ``(out_features, in_features)`` weight.

    HF checkpoints store linear weights as ``(out, in)`` because that is what
    ``torch.nn.Linear`` uses. A transposed view of a C-contiguous array is
    F-contiguous, and BLAS handles that natively via its transpose flag, so
    ``x @ weight.T`` does **not** copy. This is why the model never materialises
    transposed copies of the weights.

    For very small row counts the product is dispatched as one GEMV per row: BLAS
    has a highly tuned matrix-vector path, but its small-GEMM path pays for
    blocking and thread barriers that a handful of rows cannot amortise. See
    ``_GEMV_ROW_THRESHOLD`` for the measurements.
    """
    rows = int(x.shape[0])
    if x.ndim == 2 and 0 < rows <= _GEMV_ROW_THRESHOLD:
        out = np.empty((rows, weight.shape[0]), dtype=np.result_type(x, weight))
        for index in range(rows):
            np.matmul(x[index], weight.T, out=out[index])
        if bias is not None:
            out += bias
        return out
    out = x @ weight.T
    if bias is not None:
        out = out + bias
    return out


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Root-mean-square normalisation (Zhang & Sennrich, 2019).

    ``y = x / sqrt(mean(x^2) + eps) * weight``

    Unlike LayerNorm there is no mean subtraction and no bias: one statistic
    instead of two, which is why it is cheaper in a bandwidth-bound decode loop.
    The upcast to float32 before squaring matters — squaring in fp16 can
    overflow for activations above ~256.
    """
    xf = np.asarray(x, dtype=np.float32)
    variance = np.mean(xf * xf, axis=-1, keepdims=True)
    return (xf / np.sqrt(variance + _F32(eps))) * weight


def silu(x: np.ndarray) -> np.ndarray:
    """SiLU / swish: ``x * sigmoid(x)``.

    Written as ``x / (1 + exp(-x))`` to avoid an extra multiply and a
    division-free sigmoid; ``np.exp`` saturates to 0 / 1 at the tails, which is
    exactly the behaviour we want.
    """
    return x / (1.0 + np.exp(-x))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax (subtract the row max before exponentiating)."""
    shifted = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(shifted)
    return e / np.sum(e, axis=axis, keepdims=True)


class RotaryEmbedding:
    """Rotary position embeddings (RoPE), the "rotate-half" / GPT-NeoX layout.

    Llama rotates *pairs* of dimensions that are 0 and d/2 apart rather than
    adjacent pairs, so the cos/sin tables have shape ``(positions, head_dim/2)``
    and are broadcast across the two halves.

    The table is precomputed once for ``max_position_embeddings`` and indexed by
    position id. Building it up front costs a few hundred KB and removes a
    ``cos``/``sin`` pair from every layer of every decode step.
    """

    def __init__(
        self,
        head_dim: int,
        max_position_embeddings: int,
        rope_theta: float = 10000.0,
        rope_scaling: dict | None = None,
    ) -> None:
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
        self.head_dim = head_dim
        self.half = head_dim // 2
        self.max_position_embeddings = max_position_embeddings

        inverse_frequency = 1.0 / (rope_theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))

        # "linear" scaling divides the frequency by a factor, which is equivalent
        # to stretching positions. Llama 3's "llama3" scaling is not implemented:
        # it changes the per-dimension frequencies and needs its own tests.
        if rope_scaling:
            kind = str(rope_scaling.get("rope_type", rope_scaling.get("type", ""))).lower()
            if kind == "linear":
                factor = float(rope_scaling["factor"])
                inverse_frequency = inverse_frequency / factor
            elif kind not in ("", "default"):
                raise ValueError(f"unsupported rope_scaling type: {kind!r}")

        positions = np.arange(max_position_embeddings, dtype=np.float32)
        angles = np.outer(positions, inverse_frequency)  # (max_pos, head_dim/2)
        # Precompute cos/sin as contiguous fp32 tables indexed by position.
        self._cos = np.cos(angles).astype(np.float32, copy=False)
        self._sin = np.sin(angles).astype(np.float32, copy=False)

    def cos_sin(self, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(cos, sin)`` of shape ``(num_tokens, head_dim/2)``."""
        positions = np.asarray(positions)
        if positions.size and int(positions.max()) >= self.max_position_embeddings:
            raise ValueError(
                f"position {int(positions.max())} exceeds RoPE table "
                f"(max_position_embeddings={self.max_position_embeddings})"
            )
        return self._cos[positions], self._sin[positions]

    @staticmethod
    def apply(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
        """Rotate ``x`` of shape ``(num_tokens, heads, head_dim)`` in place-safe fashion.

        ``cos``/``sin`` are ``(num_tokens, head_dim/2)`` and broadcast over heads.
        Allocating two half-views and concatenating is ~3x faster than building a
        full interleaved table, and reads better than index gymnastics.
        """
        cos_b = cos[:, None, :]
        sin_b = sin[:, None, :]
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        rotated = np.empty_like(x)
        np.multiply(x1, cos_b, out=rotated[..., : rotated.shape[-1] // 2])
        np.subtract(rotated[..., : rotated.shape[-1] // 2], x2 * sin_b, out=rotated[..., : rotated.shape[-1] // 2])
        np.multiply(x1, sin_b, out=rotated[..., rotated.shape[-1] // 2 :])
        np.add(rotated[..., rotated.shape[-1] // 2 :], x2 * cos_b, out=rotated[..., rotated.shape[-1] // 2 :])
        return rotated
