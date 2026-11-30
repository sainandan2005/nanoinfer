"""Offline tests for int8 weight-only quantization.

These tests pin the *contract* of the reference implementation, not a quality
number: the round-trip error must respect the per-row bound that the scheme
advertises, the awkward inputs (all-zero rows, vectors, NaNs) must be handled
explicitly, and a real forward pass must still run on the dequantized weights.
The measured quality delta on a real checkpoint lives in
``bench/results/quantization.csv`` and needs a download, so it cannot run here.
"""

from __future__ import annotations

import numpy as np
import pytest
from helpers import build_forward_batch, build_model, tiny_config, tiny_engine_config

from nanoinfer.quantization import (
    INT8_MAX,
    dequantize_int8,
    quantization_error,
    quantize_int8,
    quantize_weights,
    should_quantize,
)
from nanoinfer.testing import random_weights

BLOCK_SIZE = 4
#: The quantized tiny model must track the float32 one closely. Measured deltas on
#: the random tiny models below are ~2e-3 against logits of order 0.3, so 1e-2 is
#: a regression budget rather than a tightness race with float noise.
FORWARD_ATOL = 1e-2


def random_matrix(rows: int = 16, cols: int = 24, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((rows, cols)) * 0.5).astype(np.float32)


# -- primitives -------------------------------------------------------------
def test_round_trip_respects_per_row_bound():
    weight = random_matrix()
    quantized, scales = quantize_int8(weight)

    assert quantized.dtype == np.int8
    assert quantized.shape == weight.shape
    assert scales.dtype == np.float32
    assert scales.shape == (weight.shape[0],)
    assert int(np.min(quantized)) >= -INT8_MAX
    assert int(np.max(quantized)) <= INT8_MAX

    restored = dequantize_int8(quantized, scales)
    assert restored.dtype == np.float32
    assert restored.shape == weight.shape

    # The advertised bound: one quantisation step per output row.
    bound = np.max(np.abs(weight), axis=1) / INT8_MAX
    error = np.max(np.abs(restored - weight), axis=1)
    assert np.all(error <= bound + 1e-12), (error, bound)
    # Rounding to nearest should do much better than the bound in practice.
    assert np.max(error) <= 0.6 * np.max(bound) + 1e-6


def test_scale_shape_is_per_output_row():
    for rows, cols in ((1, 8), (5, 3), (64, 128)):
        weight = random_matrix(rows, cols, seed=rows)
        _, scales = quantize_int8(weight)
        assert scales.shape == (rows,), f"one scale per output row for {(rows, cols)}"


def test_zero_rows_stay_zero_and_finite():
    weight = random_matrix(rows=8, cols=12, seed=3)
    weight[0] = 0.0
    weight[5] = 0.0
    quantized, scales = quantize_int8(weight)

    assert np.all(quantized[[0, 5]] == 0)
    assert np.all(np.isfinite(scales))
    assert np.all(scales > 0.0), "a zero row needs a positive placeholder scale"
    restored = dequantize_int8(quantized, scales)
    assert np.all(restored[[0, 5]] == 0.0)
    assert np.all(np.isfinite(restored))


def test_all_zero_weight_round_trips():
    weight = np.zeros((4, 6), dtype=np.float32)
    quantized, scales = quantize_int8(weight)
    assert np.all(quantized == 0)
    assert np.all(scales == 1.0)
    assert np.all(dequantize_int8(quantized, scales) == 0.0)


def test_rejects_non_2d_weights():
    with pytest.raises(ValueError, match="2-D"):
        quantize_int8(np.zeros(8, dtype=np.float32))
    with pytest.raises(ValueError, match="2-D"):
        quantize_int8(np.zeros((2, 3, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="2-D"):
        quantization_error(np.zeros(8, dtype=np.float32))


def test_rejects_non_finite_and_bad_dtype():
    nan_weight = random_matrix()
    nan_weight[2, 3] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        quantize_int8(nan_weight)

    inf_weight = random_matrix()
    inf_weight[1, 1] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        quantize_int8(inf_weight)

    with pytest.raises(ValueError, match="floating-point"):
        quantize_int8(np.zeros((4, 4), dtype=np.int32))


def test_rejects_zero_columns():
    with pytest.raises(ValueError, match="zero columns"):
        quantize_int8(np.zeros((4, 0), dtype=np.float32))


def test_dequantize_validates_shapes():
    quantized, scales = quantize_int8(random_matrix(4, 6))
    with pytest.raises(ValueError, match="one scale per output row"):
        dequantize_int8(quantized, scales[:3])
    with pytest.raises(ValueError, match="integer"):
        dequantize_int8(quantized.astype(np.float32), scales)
    with pytest.raises(ValueError, match="2-D"):
        dequantize_int8(quantized[0], scales[:1])


# -- error metrics ----------------------------------------------------------
def test_quantization_error_metrics():
    weight = random_matrix(rows=10, cols=30, seed=9)
    metrics = quantization_error(weight)
    assert set(metrics) == {"max_abs_error", "mean_abs_error", "relative_error"}
    assert all(isinstance(value, float) for value in metrics.values())

    bound = float(np.max(np.abs(weight))) / INT8_MAX
    assert 0.0 < metrics["max_abs_error"] <= bound + 1e-12
    assert 0.0 < metrics["mean_abs_error"] <= metrics["max_abs_error"]
    assert 0.0 < metrics["relative_error"] < 0.05

    # Metrics must agree with an independent round trip.
    quantized, scales = quantize_int8(weight)
    restored = dequantize_int8(quantized, scales)
    assert metrics["max_abs_error"] == pytest.approx(float(np.max(np.abs(restored - weight))))
    assert metrics["relative_error"] == pytest.approx(
        float(np.linalg.norm(restored - weight) / np.linalg.norm(weight))
    )


def test_error_metrics_of_exact_zero_weight():
    metrics = quantization_error(np.zeros((3, 5), dtype=np.float32))
    assert metrics == {"max_abs_error": 0.0, "mean_abs_error": 0.0, "relative_error": 0.0}


# -- quantize_weights -------------------------------------------------------
def test_quantize_weights_preserves_keys_shapes_and_dtypes():
    rng = np.random.default_rng(5)
    weights = {
        "embed_tokens.weight": rng.standard_normal((32, 16)).astype(np.float32) * 0.02,
        "layers.0.attn.qkv.weight": rng.standard_normal((24, 16)).astype(np.float32) * 0.02,
        "layers.0.attn_norm.weight": (1.0 + rng.standard_normal(16) * 0.01).astype(np.float32),
        "lm_head.weight": rng.standard_normal((32, 16)).astype(np.float32) * 0.02,
    }
    originals = {name: array.copy() for name, array in weights.items()}

    quantized = quantize_weights(weights, skip=("embed_tokens.weight",))

    assert list(quantized) == list(weights), "key order and names must survive"
    for name, array in weights.items():
        assert quantized[name].shape == array.shape
        assert quantized[name].dtype == np.float32
        assert np.array_equal(weights[name], originals[name]), "input must not be mutated"

    # Skipped tensor and 1-D norms are bit-exact: full precision, not a red herring.
    assert np.array_equal(quantized["embed_tokens.weight"], originals["embed_tokens.weight"])
    assert np.array_equal(
        quantized["layers.0.attn_norm.weight"], originals["layers.0.attn_norm.weight"]
    )

    # Quantized tensors are close, but not equal: the round trip really happened.
    for name in ("layers.0.attn.qkv.weight", "lm_head.weight"):
        original = originals[name]
        restored = quantized[name]
        assert not np.array_equal(restored, original)
        bound = np.max(np.abs(original), axis=1) / INT8_MAX
        assert np.all(np.max(np.abs(restored - original), axis=1) <= bound + 1e-12)


def test_quantize_weights_skip_rules():
    rng = np.random.default_rng(11)
    weights = {
        "layers.0.attn.qkv.weight": rng.standard_normal((8, 4)).astype(np.float32),
        "layers.1.attn.qkv.weight": rng.standard_normal((8, 4)).astype(np.float32),
        "layers.0.ffn.gate.weight": rng.standard_normal((16, 8)).astype(np.float32),
        "final_norm.weight": np.ones(4, dtype=np.float32),
    }
    # Dotted prefix skips exactly one layer's tensors.
    quantized = quantize_weights(weights, skip=("layers.0.",))
    assert np.array_equal(
        quantized["layers.0.attn.qkv.weight"], weights["layers.0.attn.qkv.weight"]
    )
    assert np.array_equal(
        quantized["layers.0.ffn.gate.weight"], weights["layers.0.ffn.gate.weight"]
    )
    assert not np.array_equal(
        quantized["layers.1.attn.qkv.weight"], weights["layers.1.attn.qkv.weight"]
    )
    assert np.array_equal(quantized["final_norm.weight"], weights["final_norm.weight"])

    # min_numel floors out small matrices, which save little memory anyway.
    quantized = quantize_weights(weights, min_numel=100)
    assert np.array_equal(
        quantized["layers.0.attn.qkv.weight"], weights["layers.0.attn.qkv.weight"]
    )
    assert not np.array_equal(
        quantized["layers.0.ffn.gate.weight"], weights["layers.0.ffn.gate.weight"]
    )


def test_should_quantize_predicate():
    matrix = np.zeros((4, 8), dtype=np.float32)
    assert should_quantize("layers.0.attn.qkv.weight", matrix)
    assert not should_quantize("layers.0.attn_norm.weight", np.ones(8, dtype=np.float32))
    assert not should_quantize("layers.0.attn.qkv.weight", matrix, skip=("layers.0.",))
    assert should_quantize("layers.0.attn.qkv.weight", matrix, skip=("embed_tokens.weight",))
    assert not should_quantize("embed_tokens.weight", matrix, skip=("embed_tokens.weight",))
    assert not should_quantize("embed_tokens.weight", matrix, skip=("embed_tokens",))
    assert not should_quantize("layers.0.attn.qkv.weight", matrix, min_numel=33)
    assert should_quantize("layers.0.attn.qkv.weight", matrix, min_numel=32)


def test_quantize_weights_reports_offending_tensor():
    bad = np.zeros((4, 4), dtype=np.float32)
    bad[0, 0] = np.inf
    with pytest.raises(ValueError, match="layers.0.attn.qkv.weight"):
        quantize_weights({"layers.0.attn.qkv.weight": bad})


# -- end to end: the existing forward pass must run unchanged ---------------
def test_tiny_model_forward_runs_on_quantized_weights():
    config = tiny_config(num_hidden_layers=2)
    engine_config = tiny_engine_config(block_size=BLOCK_SIZE, num_kv_blocks=64)
    weights = random_weights(config, seed=5)
    quantized = quantize_weights(weights, skip=("embed_tokens.weight",))

    tokens = [11, 45, 7, 90, 22, 61, 33]
    batch = build_forward_batch([(tokens, 0, [1, 5])], BLOCK_SIZE)

    reference = build_model(config, weights, engine_config).forward(batch)
    actual = build_model(config, quantized, engine_config).forward(batch)

    assert actual.shape == (1, config.vocab_size)
    assert np.all(np.isfinite(actual))
    assert np.max(np.abs(actual - reference)) < FORWARD_ATOL


def test_quantized_forward_agrees_on_second_layer_stack():
    """Longer forward pass: error must not compound into a different prediction."""
    config = tiny_config(num_hidden_layers=2)
    engine_config = tiny_engine_config(block_size=BLOCK_SIZE, num_kv_blocks=64)
    weights = random_weights(config, seed=1234)
    quantized = quantize_weights(weights, skip=("embed_tokens.weight",))

    tokens = [3, 17, 42, 88, 5, 61, 90, 12]
    batch = build_forward_batch([(tokens, 0, [2, 6])], BLOCK_SIZE)

    reference = build_model(config, weights, engine_config).forward(batch)
    actual = build_model(config, quantized, engine_config).forward(batch)

    assert np.max(np.abs(actual - reference)) < FORWARD_ATOL
    assert int(np.argmax(actual)) == int(np.argmax(reference))
