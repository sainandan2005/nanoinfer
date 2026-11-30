"""Tests for the Hugging Face -> nanoinfer weight mapper.

Checkpoints are synthesised as real ``.safetensors`` files with HF names, so the
tests exercise the same path a downloaded Llama/SmolLM2/Qwen checkpoint would.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from nanoinfer.config import ModelConfig, tiny_llama_config
from nanoinfer.testing import iter_tiny_configs, random_weights
from nanoinfer.weights import ModelWeights, WeightsError, load_weights, map_hf_tensors

_DTYPE_CODES = {
    np.dtype(np.float32): "F32",
    np.dtype(np.float16): "F16",
    np.dtype(np.uint16): "BF16",
    np.dtype(np.int8): "I8",
}


# -- synthetic checkpoint helpers ---------------------------------------------
def _write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    header: dict[str, dict[str, object]] = {}
    payload = bytearray()
    for name, array in tensors.items():
        data = np.ascontiguousarray(array).tobytes()
        start = len(payload)
        payload += data
        header[name] = {
            "dtype": _DTYPE_CODES[array.dtype],
            "shape": list(array.shape),
            "data_offsets": [start, start + len(data)],
        }
    raw = json.dumps(header).encode("utf-8")
    raw += b" " * (-len(raw) % 8)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(payload))


def _write_model_dir(path: Path, tensors: dict[str, np.ndarray], *, shards: int = 1) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    if shards == 1:
        _write_safetensors(path / "model.safetensors", tensors)
        return path
    names = list(tensors)
    per_shard = -(-len(names) // shards)
    weight_map: dict[str, str] = {}
    for index in range(shards):
        chunk = names[index * per_shard : (index + 1) * per_shard]
        if not chunk:
            continue
        filename = f"model-{index + 1:05d}-of-{shards:05d}.safetensors"
        _write_safetensors(path / filename, {name: tensors[name] for name in chunk})
        weight_map.update({name: filename for name in chunk})
    index_payload = {"metadata": {"total_size": 0}, "weight_map": weight_map}
    (path / "model.safetensors.index.json").write_text(json.dumps(index_payload), encoding="utf-8")
    return path


def _make_state_dict(
    config: ModelConfig,
    *,
    prefix: str = "model.",
    lm_head: bool = True,
    attention_bias: bool | None = None,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """A full HF-named checkpoint for ``config`` with random values."""
    rng = np.random.default_rng(seed)
    hidden = config.hidden_size
    intermediate = config.intermediate_size
    vocab = config.vocab_size
    head_dim = config.resolved_head_dim
    n_heads = config.num_attention_heads
    n_kv_heads = config.num_key_value_heads
    has_bias = config.attention_bias if attention_bias is None else attention_bias

    def rand(*shape: int) -> np.ndarray:
        return rng.standard_normal(shape).astype(np.float32)

    tensors: dict[str, np.ndarray] = {prefix + "embed_tokens.weight": rand(vocab, hidden)}
    for layer in range(config.num_hidden_layers):
        stem = prefix + f"layers.{layer}."
        tensors[stem + "input_layernorm.weight"] = rand(hidden)
        tensors[stem + "post_attention_layernorm.weight"] = rand(hidden)
        tensors[stem + "self_attn.q_proj.weight"] = rand(n_heads * head_dim, hidden)
        tensors[stem + "self_attn.k_proj.weight"] = rand(n_kv_heads * head_dim, hidden)
        tensors[stem + "self_attn.v_proj.weight"] = rand(n_kv_heads * head_dim, hidden)
        tensors[stem + "self_attn.o_proj.weight"] = rand(hidden, n_heads * head_dim)
        if has_bias:
            tensors[stem + "self_attn.q_proj.bias"] = rand(n_heads * head_dim)
            tensors[stem + "self_attn.k_proj.bias"] = rand(n_kv_heads * head_dim)
            tensors[stem + "self_attn.v_proj.bias"] = rand(n_kv_heads * head_dim)
        tensors[stem + "mlp.gate_proj.weight"] = rand(intermediate, hidden)
        tensors[stem + "mlp.up_proj.weight"] = rand(intermediate, hidden)
        tensors[stem + "mlp.down_proj.weight"] = rand(hidden, intermediate)
    tensors[prefix + "norm.weight"] = rand(hidden)
    if lm_head:
        tensors["lm_head.weight"] = rand(vocab, hidden)
    return tensors


def _expected_shapes(config: ModelConfig) -> dict[str, tuple[int, ...]]:
    """Independent statement of the internal tensor contract."""
    hidden = config.hidden_size
    intermediate = config.intermediate_size
    vocab = config.vocab_size
    head_dim = config.resolved_head_dim
    q_width = config.num_attention_heads * head_dim
    shapes: dict[str, tuple[int, ...]] = {
        "embed_tokens.weight": (vocab, hidden),
        "final_norm.weight": (hidden,),
        "lm_head.weight": (vocab, hidden),
    }
    for layer in range(config.num_hidden_layers):
        stem = f"layers.{layer}."
        shapes[stem + "attn_norm.weight"] = (hidden,)
        shapes[stem + "attn.qkv.weight"] = (config.qkv_out_features, hidden)
        shapes[stem + "attn.o.weight"] = (hidden, q_width)
        shapes[stem + "ffn_norm.weight"] = (hidden,)
        shapes[stem + "ffn.gate.weight"] = (intermediate, hidden)
        shapes[stem + "ffn.up.weight"] = (intermediate, hidden)
        shapes[stem + "ffn.down.weight"] = (hidden, intermediate)
        if config.attention_bias:
            shapes[stem + "attn.qkv.bias"] = (config.qkv_out_features,)
    return shapes


# -- layout --------------------------------------------------------------------
def test_exact_internal_layout_and_shapes() -> None:
    config = tiny_llama_config()
    mapped = map_hf_tensors(_make_state_dict(config), config)
    expected = _expected_shapes(config)
    assert set(mapped) == set(expected)
    assert not any(name.startswith(("model.", "transformer.")) for name in mapped)
    for name, shape in expected.items():
        assert mapped[name].shape == shape, name


def test_prefixless_checkpoint_maps_identically() -> None:
    config = tiny_llama_config()
    mapped = map_hf_tensors(_make_state_dict(config, prefix=""), config)
    assert set(mapped) == set(_expected_shapes(config))


def test_unrecognised_extra_tensors_are_ignored() -> None:
    config = tiny_llama_config()
    raw = _make_state_dict(config)
    raw["model.rotary_emb.inv_freq"] = np.ones(4, dtype=np.float32)
    raw["model.layers.0.self_attn.rotary_emb.inv_freq"] = np.ones(4, dtype=np.float32)
    mapped = map_hf_tensors(raw, config)
    assert set(mapped) == set(_expected_shapes(config))


# -- QKV fusion ----------------------------------------------------------------
def test_qkv_fusion_preserves_q_k_v_row_order() -> None:
    config = tiny_llama_config()
    raw = _make_state_dict(config)
    q_width = config.num_attention_heads * config.resolved_head_dim
    kv_width = config.num_key_value_heads * config.resolved_head_dim
    for layer in range(config.num_hidden_layers):
        stem = f"model.layers.{layer}.self_attn."
        raw[stem + "q_proj.weight"] = np.full((q_width, config.hidden_size), 1.0, np.float32)
        raw[stem + "k_proj.weight"] = np.full((kv_width, config.hidden_size), 2.0, np.float32)
        raw[stem + "v_proj.weight"] = np.full((kv_width, config.hidden_size), 3.0, np.float32)

    mapped = map_hf_tensors(raw, config)
    for layer in range(config.num_hidden_layers):
        fused = mapped[f"layers.{layer}.attn.qkv.weight"]
        assert fused.shape == (config.qkv_out_features, config.hidden_size)
        np.testing.assert_array_equal(fused[:q_width], 1.0)
        np.testing.assert_array_equal(fused[q_width : q_width + kv_width], 2.0)
        np.testing.assert_array_equal(fused[q_width + kv_width :], 3.0)


def test_qkv_bias_fused_only_when_configured() -> None:
    config = tiny_llama_config(attention_bias=True)
    raw = _make_state_dict(config)
    q_width = config.num_attention_heads * config.resolved_head_dim
    kv_width = config.num_key_value_heads * config.resolved_head_dim
    stem = "model.layers.0.self_attn."
    raw[stem + "q_proj.bias"] = np.full((q_width,), 4.0, np.float32)
    raw[stem + "k_proj.bias"] = np.full((kv_width,), 5.0, np.float32)
    raw[stem + "v_proj.bias"] = np.full((kv_width,), 6.0, np.float32)

    mapped = map_hf_tensors(raw, config)
    bias = mapped["layers.0.attn.qkv.bias"]
    assert bias.shape == (config.qkv_out_features,)
    np.testing.assert_array_equal(bias[:q_width], 4.0)
    np.testing.assert_array_equal(bias[q_width : q_width + kv_width], 5.0)
    np.testing.assert_array_equal(bias[q_width + kv_width :], 6.0)

    # Bias fusion is driven by the checkpoint, not by config.json: HF stores
    # architecture defaults in the Python config class (Qwen2 defaults
    # attention_bias=True without writing it to config.json), so a config-gated
    # check would silently drop the biases and corrupt every Qwen2 checkpoint.
    assert mapped["layers.0.attn.qkv.bias"].shape == (config.qkv_out_features,)


def test_attention_bias_missing_from_checkpoint_is_not_an_error() -> None:
    """A bias-free checkpoint is valid even if the config declares biases."""
    config = tiny_llama_config(attention_bias=True)
    raw = _make_state_dict(config, attention_bias=False)
    mapped = map_hf_tensors(raw, config)
    assert "layers.0.attn.qkv.bias" not in mapped


def test_partial_qkv_bias_is_an_error() -> None:
    """Two of three bias vectors present means the checkpoint is damaged."""
    config = tiny_llama_config()
    raw = _make_state_dict(config)
    stem = "model.layers.0.self_attn."
    raw[stem + "q_proj.bias"] = np.zeros(config.num_attention_heads * config.resolved_head_dim, np.float32)
    raw[stem + "k_proj.bias"] = np.zeros(config.num_key_value_heads * config.resolved_head_dim, np.float32)
    with pytest.raises(WeightsError, match=r"bias"):
        map_hf_tensors(raw, config)


# -- tied embeddings -----------------------------------------------------------
def test_tied_embeddings_share_one_buffer(tmp_path: Path) -> None:
    tied = tiny_llama_config(tie_word_embeddings=True)
    untied = tiny_llama_config()
    raw_tied = _make_state_dict(tied, lm_head=False)

    mapped = map_hf_tensors(raw_tied, tied)
    assert mapped["lm_head.weight"] is mapped["embed_tokens.weight"]

    tied_weights = load_weights(_write_model_dir(tmp_path / "tied", raw_tied), tied)
    assert tied_weights["lm_head.weight"] is tied_weights["embed_tokens.weight"]

    raw_untied = _make_state_dict(untied)
    untied_weights = load_weights(_write_model_dir(tmp_path / "untied", raw_untied), untied)
    embedding_params = tied.vocab_size * tied.hidden_size
    assert tied_weights.n_params == untied_weights.n_params - embedding_params
    assert tied_weights.n_bytes == tied_weights.n_params * 4


def test_tied_embeddings_shape_mismatch_is_an_error() -> None:
    config = tiny_llama_config(tie_word_embeddings=True)
    raw = _make_state_dict(config)
    raw["lm_head.weight"] = np.zeros((config.vocab_size + 1, config.hidden_size), np.float32)
    with pytest.raises(WeightsError, match="tie_word_embeddings"):
        map_hf_tensors(raw, config)


def test_missing_lm_head_without_tie_is_an_error() -> None:
    config = tiny_llama_config()
    raw = _make_state_dict(config, lm_head=False)
    with pytest.raises(WeightsError, match="lm_head"):
        map_hf_tensors(raw, config)


# -- error paths ---------------------------------------------------------------
def test_missing_layer_tensor_is_an_error() -> None:
    config = tiny_llama_config()
    raw = _make_state_dict(config)
    del raw["model.layers.1.mlp.down_proj.weight"]
    with pytest.raises(WeightsError, match=r"layer 1.*down_proj"):
        map_hf_tensors(raw, config)


def test_unknown_architecture_is_an_error() -> None:
    config = tiny_llama_config()
    raw = {
        "transformer.wte.weight": np.zeros((10, 8), np.float32),
        "transformer.h.0.attn.c_attn.weight": np.zeros((24, 8), np.float32),
    }
    with pytest.raises(WeightsError, match="GPT-2"):
        map_hf_tensors(raw, config)


def test_more_layers_than_config_is_an_error() -> None:
    config = tiny_llama_config()
    bigger = tiny_llama_config(num_hidden_layers=3)
    with pytest.raises(WeightsError, match="num_hidden_layers"):
        map_hf_tensors(_make_state_dict(bigger), config)


def test_qkv_width_mismatch_is_an_error() -> None:
    config = tiny_llama_config()
    raw = _make_state_dict(config)
    q_width = config.num_attention_heads * config.resolved_head_dim
    raw["model.layers.0.self_attn.q_proj.weight"] = np.zeros(
        (2 * q_width, config.hidden_size), np.float32
    )
    with pytest.raises(WeightsError, match="num_attention_heads"):
        map_hf_tensors(raw, config)


def test_o_proj_input_width_mismatch_is_an_error() -> None:
    config = tiny_llama_config(head_dim=12)  # q width 48 != hidden size 32
    raw = _make_state_dict(config)
    raw["model.layers.0.self_attn.o_proj.weight"] = np.zeros(
        (config.hidden_size, config.hidden_size), np.float32
    )
    with pytest.raises(WeightsError, match="input width"):
        map_hf_tensors(raw, config)


def test_mlp_bias_is_rejected() -> None:
    config = tiny_llama_config(mlp_bias=True)
    with pytest.raises(WeightsError, match="mlp_bias"):
        map_hf_tensors(_make_state_dict(config), config)


# -- loader --------------------------------------------------------------------
def test_load_weights_from_directory(tmp_path: Path) -> None:
    config = tiny_llama_config()
    raw = _make_state_dict(config)
    weights = load_weights(_write_model_dir(tmp_path / "model", raw), config)

    assert isinstance(weights, ModelWeights)
    assert weights.dtype == np.dtype("float32")
    assert set(weights.tensors) == set(_expected_shapes(config))
    mapped = map_hf_tensors(raw, config)
    for name, expected in mapped.items():
        np.testing.assert_array_equal(weights[name], expected)
        assert weights[name].flags.c_contiguous

    unique = {id(array): array for array in weights.tensors.values()}
    assert weights.n_params == sum(array.size for array in unique.values())
    assert weights.n_bytes == weights.n_params * 4


def test_load_weights_from_sharded_directory(tmp_path: Path) -> None:
    config = tiny_llama_config()
    raw = _make_state_dict(config)
    single = load_weights(_write_model_dir(tmp_path / "single", raw), config)
    sharded = load_weights(_write_model_dir(tmp_path / "sharded", raw, shards=2), config)
    assert set(sharded.tensors) == set(single.tensors)
    for name in single.tensors:
        np.testing.assert_array_equal(sharded[name], single[name])
    assert sharded.n_params == single.n_params


def test_load_weights_accepts_a_single_safetensors_file(tmp_path: Path) -> None:
    config = tiny_llama_config()
    path = tmp_path / "model.safetensors"
    _write_safetensors(path, _make_state_dict(config))
    weights = load_weights(path, config)
    assert "embed_tokens.weight" in weights


def test_load_weights_cast_to_float16(tmp_path: Path) -> None:
    config = tiny_llama_config()
    raw = _make_state_dict(config)
    weights = load_weights(_write_model_dir(tmp_path / "model", raw), config, dtype="float16")
    assert weights.dtype == np.dtype("float16")
    assert all(array.dtype == np.float16 for array in weights.tensors.values())
    assert all(array.flags.c_contiguous for array in weights.tensors.values())
    assert weights.n_bytes == weights.n_params * 2
    np.testing.assert_array_equal(
        weights["embed_tokens.weight"],
        raw["model.embed_tokens.weight"].astype(np.float16),
    )


def test_bf16_checkpoint_is_widened_exactly(tmp_path: Path) -> None:
    config = tiny_llama_config()
    raw = _make_state_dict(config)
    bf16_bits = {
        name: (array.view(np.uint32) >> 16).astype(np.uint16) for name, array in raw.items()
    }
    weights = load_weights(_write_model_dir(tmp_path / "bf16", bf16_bits), config)
    expected = (bf16_bits["model.embed_tokens.weight"].astype(np.uint32) << 16).view(np.float32)
    np.testing.assert_array_equal(weights["embed_tokens.weight"], expected)
    assert all(array.dtype == np.float32 for array in weights.tensors.values())


def test_quantized_checkpoint_is_rejected(tmp_path: Path) -> None:
    config = tiny_llama_config()
    raw = _make_state_dict(config)
    raw["model.embed_tokens.weight"] = np.zeros((config.vocab_size, config.hidden_size), np.int8)
    model_dir = _write_model_dir(tmp_path / "quantized", raw)
    with pytest.raises(WeightsError, match="unquantized"):
        load_weights(model_dir, config)


def test_verbose_summary(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = tiny_llama_config()
    model_dir = _write_model_dir(tmp_path / "model", _make_state_dict(config))
    load_weights(model_dir, config, verbose=True)
    out = capsys.readouterr().out
    assert "layer 0" in out
    assert "params" in out
    assert "float32" in out
    assert "MiB" in out


def test_unknown_weights_path_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(WeightsError, match="does not exist"):
        load_weights(tmp_path / "missing", tiny_llama_config())


def test_non_float_target_dtype_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(WeightsError, match="not floating"):
        load_weights(tmp_path / "missing", tiny_llama_config(), dtype="int8")


def test_unknown_target_dtype_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(WeightsError, match="unknown target dtype"):
        load_weights(tmp_path / "missing", tiny_llama_config(), dtype="not-a-dtype")


# -- container -----------------------------------------------------------------
def test_modelweights_container_behaviour() -> None:
    array = np.zeros(3, dtype=np.float32)
    weights = ModelWeights(tensors={"a": array}, dtype=np.dtype("float32"), n_params=3, n_bytes=12)
    assert weights["a"] is array
    assert "a" in weights
    assert "b" not in weights
    assert len(weights) == 1
    assert weights.get("b") is None
    default = np.ones(1, dtype=np.float32)
    assert weights.get("b", default) is default
    assert "ModelWeights" in repr(weights)
    with pytest.raises(KeyError, match="unknown weight"):
        weights["nope"]


# -- config arithmetic ---------------------------------------------------------
@pytest.mark.parametrize(
    "name,config",
    [(name, config) for name, config in iter_tiny_configs() if not config.mlp_bias],
)
def test_nominal_param_count_matches_weight_tensors(name: str, config: ModelConfig) -> None:
    """`cli info` sizes memory from the config alone, so the formula must be exact.

    It used to omit the o_proj matrices and the final norm, reporting 124.6M for a
    model whose actual tensors sum to 134.5M -- a small lie in the tool that tells
    you whether the model fits in RAM.
    """
    weights = random_weights(config, seed=3)
    seen: set[int] = set()
    total = 0
    for array in weights.values():
        if id(array) in seen:
            continue
        seen.add(id(array))
        total += int(array.size)
    assert config.num_params_nominal == total, name


def test_map_hf_tensors_can_fuse_gate_up() -> None:
    """Fusion is a layout change only: the fused tensor is gate stacked on up."""
    config = tiny_llama_config()
    raw = _make_state_dict(config)
    plain = map_hf_tensors(raw, config)
    fused = map_hf_tensors(raw, config, fuse_mlp=True)

    expected = np.concatenate(
        (plain["layers.0.ffn.gate.weight"], plain["layers.0.ffn.up.weight"]), axis=0
    )
    assert fused["layers.0.ffn.gate_up.weight"].shape == (
        2 * config.intermediate_size,
        config.hidden_size,
    )
    np.testing.assert_array_equal(fused["layers.0.ffn.gate_up.weight"], expected)
    assert "layers.0.ffn.gate.weight" not in fused
    assert "layers.0.ffn.up.weight" not in fused
    # Nothing else about the mapping changes.
    for key, array in plain.items():
        if key.endswith(("ffn.gate.weight", "ffn.up.weight")):
            continue
        np.testing.assert_array_equal(fused[key], array)
