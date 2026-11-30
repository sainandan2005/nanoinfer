"""Weight-only int8 quantization: a reference implementation with honest limits.

This is the simplest useful member of the quantization family that LLM inference
engines actually ship (LLM.int8, GPTQ and AWQ all start from the same idea): keep
the weights in 8 bits and multiply each output channel by one floating-point
scale, so the linear layers need roughly a quarter of the memory.

Per-output-channel symmetric quantization, for a weight ``W`` of shape
``(out_features, in_features)``::

    scale[o]     = max_i |W[o, i]| / 127
    q[o, i]      = clip(round(W[o, i] / scale[o]), -127, 127)
    W_hat[o, i]  = q[o, i] * scale[o]          # dequantized, float32

Why symmetric and per row: the int8 range is used fully in both directions
without a zero point (symmetric), which keeps the dequantization to one multiply,
and one scale per *output* channel matches how a matmul error propagates -- every
row contributes to a different output logit, so a row with small values keeps its
own resolution instead of being crushed by a global maximum. It is still a
deliberately naive scheme: no per-group scales, no activation quantization, no
calibration pass, no outlier handling. That is enough to measure the accuracy
delta honestly, and it is not pretending to be a production kernel.

**The CPU speed caveat, stated plainly.** This module is an *accuracy* reference;
it does not make the CPU path faster, and the accompanying diagnostic
(``bench/diagnostics/quantization.py``) measures that rather than asserting it:

* NumPy has no tuned integer GEMM. ``np.matmul`` on int8 weights and float32
  activations is a type promotion followed by a generic (non-BLAS) loop, and even
  a pure int8 ``np.matmul`` is much slower than float32 BLAS.
* The forward pass needs float32 activations, so a weight-only int8 model must
  dequantize its weights before every matmul: that is a full read of the float32
  buffer plus a multiply, i.e. strictly *more* work than the float32 matmul it
  replaces.
* The memory saving only materialises if the weights stay int8 and the
  dequantization happens inside the matmul kernel -- a GPU W8A16 or INT8 tensor
  core kernel, which is where weight-only quantization earns its keep.

So on CPU this trades a small amount of accuracy for the *promise* of 4x less
weight memory; the decode loop gets similar or slower. Storing int8 and then
dequantizing to float32 (as :func:`quantize_weights` does, so the existing
``forward`` pass runs unchanged) is an accuracy experiment, not an optimization.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

__all__ = [
    "dequantize_int8",
    "quantization_error",
    "quantize_int8",
    "quantize_weights",
    "should_quantize",
]

#: Symmetric int8 uses the range ``[-127, 127]``; ``-128`` is left unused so that
#: negating a quantized value stays in range.
INT8_MAX = 127

#: Scale used for an all-zero output row. Any positive value dequantizes the row
#: back to zeros; 1.0 keeps the scale finite and avoids a 0/0 in the divide.
_ZERO_ROW_SCALE = np.float32(1.0)


def quantize_int8(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize a 2-D weight to symmetric per-output-channel int8.

    Args:
        weight: ``(out_features, in_features)`` floating-point matrix, normally a
            Hugging Face ``(out, in)`` linear weight.

    Returns:
        ``(q, scales)`` where ``q`` is ``int8`` with the same shape as ``weight``
        and ``scales`` is ``float32`` of shape ``(out_features,)``. Row ``o`` of
        ``q`` multiplied by ``scales[o]`` approximates row ``o`` of ``weight`` to
        within ``max|weight[o]| / 127`` (half that in practice, since rounding
        error is at most half a step).

    Raises:
        ValueError: ``weight`` is not 2-D, has no columns or no rows, contains
            NaN/Inf, or is not floating point. NaN/Inf are rejected rather than
            propagated: an infinite scale would produce an all-zero int8 row and
            silently destroy the tensor.
    """
    values = np.asarray(weight)
    if values.ndim != 2:
        raise ValueError(
            f"quantize_int8 expects a 2-D (out_features, in_features) weight, got shape "
            f"{values.shape} with {values.ndim} dimension(s)"
        )
    if values.dtype.kind != "f":
        raise ValueError(f"quantize_int8 expects a floating-point weight, got dtype {values.dtype}")
    if values.shape[0] == 0:
        return np.empty(values.shape, dtype=np.int8), np.empty((0,), dtype=np.float32)
    if values.shape[1] == 0:
        raise ValueError(
            f"quantize_int8 cannot quantize a weight with zero columns (shape {values.shape})"
        )

    data = values.astype(np.float32, copy=False)
    non_finite = int(np.size(data) - np.count_nonzero(np.isfinite(data)))
    if non_finite:
        raise ValueError(
            f"quantize_int8 refuses a weight with {non_finite} non-finite value(s) "
            "(NaN/Inf): a NaN abs-max becomes a NaN scale and poisons the whole row. "
            "Fix the checkpoint or the load path instead of quantizing through it."
        )

    abs_max = np.max(np.abs(data), axis=1)
    scales = (abs_max / np.float32(INT8_MAX)).astype(np.float32)
    # An all-zero row has no meaningful scale. Give it 1.0 so the division is
    # well-defined and every value rounds to 0; dequantization restores zeros.
    scales = np.where(abs_max > 0.0, scales, _ZERO_ROW_SCALE).astype(np.float32)

    # Rounding to nearest keeps the error symmetric; the clip only matters for the
    # row maximum when float32 rounding pushes |w| / scale a hair above 127.
    quantized = np.rint(data / scales[:, None])
    np.clip(quantized, -INT8_MAX, INT8_MAX, out=quantized)
    return quantized.astype(np.int8), scales


def dequantize_int8(q: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Restore a float32 weight from int8 data and per-output-channel scales.

    Args:
        q: ``(out_features, in_features)`` integer matrix from :func:`quantize_int8`.
        scales: ``(out_features,)`` float32 scales.

    Returns:
        ``float32`` array of the same shape as ``q``: ``q * scales[:, None]``.

    Raises:
        ValueError: ``q`` is not 2-D integer data, or ``scales`` does not have one
            scale per output row.
    """
    quantized = np.asarray(q)
    row_scales = np.asarray(scales)
    if quantized.ndim != 2:
        raise ValueError(f"dequantize_int8 expects 2-D int8 data, got shape {quantized.shape}")
    if quantized.dtype.kind not in "iu":
        raise ValueError(
            f"dequantize_int8 expects integer quantized data, got dtype {quantized.dtype}"
        )
    if row_scales.ndim != 1:
        raise ValueError(
            f"dequantize_int8 expects a 1-D scale per output row, got shape {row_scales.shape}"
        )
    if row_scales.shape[0] != quantized.shape[0]:
        raise ValueError(
            f"dequantize_int8 needs one scale per output row: {row_scales.shape[0]} scale(s) "
            f"for {quantized.shape[0]} row(s)"
        )
    return quantized.astype(np.float32) * row_scales.astype(np.float32)[:, None]


def quantization_error(weight: np.ndarray) -> dict[str, float]:
    """Measure what one round trip through int8 costs for ``weight``.

    Returns:
        A dict with:

        * ``max_abs_error`` -- largest single-element ``|W - W_hat|``.
        * ``mean_abs_error`` -- mean of ``|W - W_hat|`` over all elements.
        * ``relative_error`` -- ``||W - W_hat||_F / ||W||_F``, i.e. one number for
          the tensor as a whole. An all-zero tensor reports ``0.0`` instead of a
          0/0 NaN.

    Raises:
        ValueError: as :func:`quantize_int8` (the weight must be quantizable).
    """
    quantized, scales = quantize_int8(weight)
    restored = dequantize_int8(quantized, scales)
    values = np.asarray(weight, dtype=np.float32)

    abs_error = np.abs(values - restored)
    error_norm = float(np.linalg.norm(abs_error))
    value_norm = float(np.linalg.norm(values))
    relative = error_norm / value_norm if value_norm > 0.0 else 0.0
    return {
        "max_abs_error": float(abs_error.max()) if abs_error.size else 0.0,
        "mean_abs_error": float(abs_error.mean()) if abs_error.size else 0.0,
        "relative_error": relative,
    }


def _is_skipped(name: str, skip: Sequence[str]) -> bool:
    """Match a tensor name against ``skip`` entries (exact name or dotted prefix)."""
    for entry in skip:
        if name == entry:
            return True
        prefix = entry.rstrip(".") + "."
        if name.startswith(prefix):
            return True
    return False


def should_quantize(
    name: str,
    weight: np.ndarray,
    *,
    skip: Sequence[str] = (),
    min_numel: int = 0,
) -> bool:
    """Whether :func:`quantize_weights` quantizes this tensor.

    A tensor is quantized only if it is 2-D, has at least ``min_numel`` elements,
    and is not excluded by ``skip``. 1-D tensors (RMSNorm scales, QKV biases) are
    never quantized: a per-output-channel scheme would reduce to one scale for the
    whole vector, and the norm weights are already tiny.

    ``skip`` entries are either an exact key (``"embed_tokens.weight"``) or a
    dotted prefix (``"layers.0."`` skips every tensor of layer 0). Skipping the
    token embedding is the usual choice: it is an index lookup rather than a
    matmul, its rows are read one at a time, and quantizing it hurts quality for
    no bandwidth win in the decode loop.
    """
    values = np.asarray(weight)
    if values.ndim != 2:
        return False
    if int(values.size) < min_numel:
        return False
    return not _is_skipped(name, skip)


def quantize_weights(
    weights: Mapping[str, np.ndarray],
    *,
    skip: Sequence[str] = (),
    min_numel: int = 0,
) -> dict[str, np.ndarray]:
    """Quantize every eligible tensor and return fp32 *dequantized* weights.

    The returned tensors are float32 and keep the original shapes, so the existing
    forward pass runs unchanged: this models "int8 storage, dequantize before the
    matmul" without touching ``nanoinfer/nn/``. It is therefore not a memory
    optimization at runtime -- callers that want the 4x smaller buffer should keep
    ``quantize_int8``'s ``(q, scales)`` pair instead.

    Args:
        weights: ``{name: array}`` in nanoinfer's flat layout (see
            :mod:`nanoinfer.weights`).
        skip: tensor names or dotted prefixes to leave at full precision. The
            embedding table is normally passed here; tied models then reproduce
            the original asymmetry (exact input embedding, quantized output head).
        min_numel: skip 2-D tensors with fewer than this many elements. Small
            matrices lose proportionally more to quantization and save little
            memory.

    Returns:
        A new dict with the same keys in the same order, every array float32 and
        the same shape as its input. Quantized entries are
        ``dequantize_int8(*quantize_int8(w))``; skipped entries are returned as
        float32 views of the input. Input arrays are never mutated.

    Raises:
        ValueError: a tensor selected for quantization is malformed (non-finite,
            zero columns). The error names the offending tensor.
    """
    quantized: dict[str, np.ndarray] = {}
    for name, array in weights.items():
        values = np.asarray(array)
        if not should_quantize(name, values, skip=skip, min_numel=min_numel):
            quantized[name] = values.astype(np.float32, copy=False)
            continue
        try:
            q, scales = quantize_int8(values)
        except ValueError as exc:
            raise ValueError(f"cannot quantize tensor {name!r}: {exc}") from exc
        quantized[name] = dequantize_int8(q, scales)
    return quantized
