"""Map Hugging Face Llama-family checkpoints onto nanoinfer's tensor layout.

A checkpoint downloaded from the Hub is organised for *frameworks*, not for an
inference loop: names carry redundant prefixes (``model.``), attention is split
into three separate projections, and tensor order/dtype follow whatever the
saving framework felt like. The engine wants the opposite: flat, predictable
names and a single fused QKV matrix so the forward pass is one matmul instead of
three.

This module is the only place that knows about Hugging Face naming. The internal
contract is a flat, fixed key vocabulary, so model code never guesses::

    embed_tokens.weight                    (vocab, hidden)
    layers.{i}.attn_norm.weight            (hidden,)
    layers.{i}.attn.qkv.weight             (qkv_out, hidden)   fused Q | K | V rows
    layers.{i}.attn.qkv.bias               (qkv_out,)          only if attention_bias
    layers.{i}.attn.o.weight               (hidden, num_attention_heads * head_dim)
    layers.{i}.ffn_norm.weight             (hidden,)
    layers.{i}.ffn.gate.weight             (intermediate, hidden)
    layers.{i}.ffn.up.weight               (intermediate, hidden)
    layers.{i}.ffn.down.weight             (hidden, intermediate)
    final_norm.weight                      (hidden,)
    lm_head.weight                         (vocab, hidden)     may alias embed_tokens

Two details that matter for correctness:

* QKV fusion preserves head order: query rows first, then key rows, then value
  rows. The model reshapes rows as ``(num_attention_heads, head_dim)`` for Q and
  ``(num_key_value_heads, head_dim)`` for K/V, so the concatenation order *is*
  part of the ABI between this module and the attention kernel.
* Tied embeddings are represented by the *same array object* under both names.
  Two names, one buffer: mutating ``embed_tokens.weight`` also changes what the
  LM head sees, which is exactly the semantics of a tied model. Never write to
  weights in place.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import ModelConfig
from .safetensors import load_safetensors_dir, read_safetensors

__all__ = ["ModelWeights", "WeightsError", "load_weights", "map_hf_tensors"]

_MODEL_PREFIXES = ("model.", "")
"""HF wraps Llama decoder stacks as ``model.*`` (LlamaForCausalLM); a bare
state dict from a smaller wrapper drops the prefix. Try ``model.`` first."""

_QKV_PROJECTIONS = ("q_proj", "k_proj", "v_proj")


class WeightsError(ValueError):
    """Raised when a checkpoint cannot be mapped onto ``ModelConfig``."""


def _preview(names: Iterable[str], limit: int = 6) -> str:
    """Render a short, deterministic sample of tensor names for error messages."""
    ordered = sorted(names)
    shown = ", ".join(ordered[:limit])
    if len(ordered) > limit:
        shown += f", ... (+{len(ordered) - limit} more)"
    return shown


def _unknown_architecture_message(keys: set[str]) -> str:
    """Explain why a checkpoint is not a supported decoder-only Llama family."""
    prefixes = sorted({key.split(".", 1)[0] for key in keys})
    hint = ""
    if any("wte" in key or "c_attn" in key or key.startswith("transformer.h.") for key in keys):
        hint = " The keys look like a GPT-2 checkpoint, which nanoinfer does not implement."
    return (
        "checkpoint does not contain a Llama/Qwen-family token embedding: expected a tensor "
        "named 'model.embed_tokens.weight' or 'embed_tokens.weight'. "
        f"Top-level prefixes found: {', '.join(prefixes[:8]) or '<none>'}. "
        f"Sample keys: {_preview(keys, limit=5) or '<none>'}.{hint} "
        "nanoinfer supports Llama 2/3, SmolLM2, Qwen2/2.5, Mistral and TinyLlama checkpoints."
    )


class _HFCheckpoint:
    """Lookup helper over a raw HF state dict, with friendlier errors."""

    def __init__(self, raw: Mapping[str, np.ndarray]) -> None:
        self._raw = raw
        self._keys = set(raw)
        self.prefix = self._detect_prefix()
        marker = self.prefix + "layers."
        self.layer_indices: set[int] = set()
        for key in raw:
            if key.startswith(marker):
                head = key[len(marker) :].split(".", 1)[0]
                if head.isdigit():
                    self.layer_indices.add(int(head))

    def _detect_prefix(self) -> str:
        for prefix in _MODEL_PREFIXES:
            if prefix + "embed_tokens.weight" in self._keys:
                return prefix
        raise WeightsError(_unknown_architecture_message(self._keys))

    def _candidates(self, relative: str) -> list[str]:
        if relative == "lm_head.weight":
            # LlamaForCausalLM keeps the head outside the ``model.`` stack; some
            # wrappers keep it inside, so accept both spellings.
            return ["lm_head.weight", "model.lm_head.weight"]
        return [self.prefix + relative]

    def key_for(self, relative: str) -> str | None:
        """Actual checkpoint key for a model-relative name, if present."""
        for candidate in self._candidates(relative):
            if candidate in self._keys:
                return candidate
        return None

    def has(self, relative: str) -> bool:
        return self.key_for(relative) is not None

    def array(self, relative: str) -> np.ndarray:
        key = self.key_for(relative)
        if key is None:  # pragma: no cover - callers check presence first
            raise WeightsError(f"checkpoint is missing tensor {relative!r}")
        return np.asarray(self._raw[key])

    def take(
        self,
        relative: str,
        expected_shape: tuple[int, ...],
        what: str,
        hint: str = "",
    ) -> np.ndarray:
        """Fetch a tensor and assert it matches the shape ``config`` implies."""
        key = self.key_for(relative)
        if key is None:  # pragma: no cover - ``require`` normally catches this
            raise WeightsError(
                f"checkpoint is missing the {what}: expected {self.prefix + relative!r}"
            )
        array = np.asarray(self._raw[key])
        if array.shape != expected_shape:
            message = (
                f"{key}: expected shape {expected_shape} for the {what} implied by config.json, "
                f"found {array.shape}."
            )
            if hint:
                message += f" {hint}"
            raise WeightsError(message)
        return array

    def _scope_preview(self, layer: int | None) -> str:
        if layer is None:
            return _preview(self._keys) or "none"
        needle = f"layers.{layer}."
        matches = {key for key in self._keys if needle in key}
        return _preview(matches) if matches else "none"

    def require(self, relatives: list[str], what: str, *, layer: int | None = None) -> None:
        """Fail once, with every missing tensor listed, instead of tensor by tensor."""
        missing = [self.prefix + name for name in relatives if not self.has(name)]
        if not missing:
            return
        raise WeightsError(
            f"checkpoint is missing {len(missing)} tensor(s) for {what}: {', '.join(missing)}. "
            f"Expected a complete Llama/Qwen-family layer. Tensors found for this scope: "
            f"{self._scope_preview(layer)}. This usually means a partial download or a "
            "checkpoint saved with a non-standard layout."
        )


def map_hf_tensors(
    raw: Mapping[str, np.ndarray], config: ModelConfig, *, fuse_mlp: bool = False
) -> dict[str, np.ndarray]:
    """Translate a raw HF state dict into nanoinfer's internal names.

    The returned dict follows the exact layout documented at the top of this
    module. Source dtypes are preserved; casting happens in :func:`load_weights`,
    which can share one cast across tied tensors.

    Args:
        raw: ``{hf_tensor_name: array}`` as read from ``.safetensors``.
        config: Architecture metadata; every shape is validated against it.

    Raises:
        WeightsError: a tensor is missing, has the wrong shape, the checkpoint is
            not a Llama-family model, or the config disagrees with the checkpoint.
    """
    if config.mlp_bias:
        raise WeightsError(
            "mlp_bias=True is not supported: nanoinfer's FFN layout is bias-free "
            "('ffn.gate.weight', 'ffn.up.weight', 'ffn.down.weight'). Drop the FFN biases or "
            "use a model whose config.json has mlp_bias=false."
        )

    source = _HFCheckpoint(raw)
    hidden = config.hidden_size
    intermediate = config.intermediate_size
    vocab = config.vocab_size
    head_dim = config.resolved_head_dim
    n_heads = config.num_attention_heads
    n_kv_heads = config.num_key_value_heads
    q_width = n_heads * head_dim
    kv_width = n_kv_heads * head_dim

    highest_layer = max(source.layer_indices) if source.layer_indices else -1
    if highest_layer >= config.num_hidden_layers:
        raise WeightsError(
            f"checkpoint contains transformer layer {highest_layer}, but "
            f"config.num_hidden_layers is {config.num_hidden_layers}: the checkpoint has more "
            "layers than config.json describes. This is what happens when config.json is "
            "copied from a differently sized model."
        )

    embed_hint = (
        f"the token embedding must be vocab_size({vocab}) x hidden_size({hidden}); a mismatch "
        "means config.json and the checkpoint come from different models."
    )
    qkv_hint = (
        f"config.json implies num_attention_heads={n_heads}, "
        f"num_key_value_heads={n_kv_heads}, head_dim={head_dim}, so Q/K/V rows are "
        f"{q_width}/{kv_width}/{kv_width} and the fused width is {config.qkv_out_features}. "
        "A mismatch almost always means config.json was copied from a different checkpoint."
    )
    o_hint = (
        f"o_proj consumes num_attention_heads({n_heads}) * head_dim({head_dim}) = {q_width} "
        "columns; a different input width means the GQA head metadata in config.json is wrong."
    )

    tensors: dict[str, np.ndarray] = {
        "embed_tokens.weight": source.take(
            "embed_tokens.weight", (vocab, hidden), "token embedding", embed_hint
        )
    }

    for layer in range(config.num_hidden_layers):
        layer_path = f"layers.{layer}."
        attn_path = layer_path + "self_attn."
        # QKV bias presence is decided by the *checkpoint*, not by config.json.
        # HF keeps architecture defaults in the Python config class, and Qwen2's
        # `Qwen2Config` defaults `attention_bias=True` without writing it to
        # config.json — so a config-driven check would silently drop 72 bias
        # tensors and produce fluent-looking garbage. The checkpoint is the ground
        # truth for which tensors exist; the config is only used for shapes.
        bias_keys = [attn_path + f"{name}.bias" for name in _QKV_PROJECTIONS]
        has_any_bias = any(source.has(key) for key in bias_keys)
        if has_any_bias:
            source.require(bias_keys, f"QKV biases of layer {layer}", layer=layer)
        required = [
            layer_path + "input_layernorm.weight",
            layer_path + "post_attention_layernorm.weight",
            attn_path + "q_proj.weight",
            attn_path + "k_proj.weight",
            attn_path + "v_proj.weight",
            attn_path + "o_proj.weight",
            layer_path + "mlp.gate_proj.weight",
            layer_path + "mlp.up_proj.weight",
            layer_path + "mlp.down_proj.weight",
        ]
        source.require(required, f"layer {layer}", layer=layer)

        query = source.take(
            attn_path + "q_proj.weight", (q_width, hidden), "query projection", qkv_hint
        )
        key = source.take(
            attn_path + "k_proj.weight", (kv_width, hidden), "key projection", qkv_hint
        )
        value = source.take(
            attn_path + "v_proj.weight", (kv_width, hidden), "value projection", qkv_hint
        )
        fused = np.concatenate((query, key, value), axis=0)
        if fused.shape[0] != config.qkv_out_features:
            raise WeightsError(
                f"fused QKV for layer {layer} has {fused.shape[0]} rows but "
                f"config.qkv_out_features is {config.qkv_out_features}; checkpoint and "
                "config.json disagree."
            )
        tensors[layer_path + "attn.qkv.weight"] = fused

        if has_any_bias:
            query_bias = source.take(
                attn_path + "q_proj.bias", (q_width,), "query projection bias", qkv_hint
            )
            key_bias = source.take(
                attn_path + "k_proj.bias", (kv_width,), "key projection bias", qkv_hint
            )
            value_bias = source.take(
                attn_path + "v_proj.bias", (kv_width,), "value projection bias", qkv_hint
            )
            tensors[layer_path + "attn.qkv.bias"] = np.concatenate(
                (query_bias, key_bias, value_bias), axis=0
            )

        tensors[layer_path + "attn.o.weight"] = source.take(
            attn_path + "o_proj.weight", (hidden, q_width), "output projection", o_hint
        )
        tensors[layer_path + "attn_norm.weight"] = source.take(
            layer_path + "input_layernorm.weight", (hidden,), "attention RMSNorm"
        )
        tensors[layer_path + "ffn_norm.weight"] = source.take(
            layer_path + "post_attention_layernorm.weight", (hidden,), "FFN RMSNorm"
        )
        gate = source.take(
            layer_path + "mlp.gate_proj.weight", (intermediate, hidden), "FFN gate projection"
        )
        up = source.take(
            layer_path + "mlp.up_proj.weight", (intermediate, hidden), "FFN up projection"
        )
        if fuse_mlp:
            # One (2*intermediate, hidden) matmul instead of two per layer. The
            # forward pass splits the result back into gate/up halves; measured in
            # bench/results/mlp_fusion.csv.
            tensors[layer_path + "ffn.gate_up.weight"] = np.concatenate((gate, up), axis=0)
        else:
            tensors[layer_path + "ffn.gate.weight"] = gate
            tensors[layer_path + "ffn.up.weight"] = up
        tensors[layer_path + "ffn.down.weight"] = source.take(
            layer_path + "mlp.down_proj.weight", (hidden, intermediate), "FFN down projection"
        )

    tensors["final_norm.weight"] = source.take("norm.weight", (hidden,), "final RMSNorm")

    embedding = tensors["embed_tokens.weight"]
    if source.has("lm_head.weight"):
        head = source.array("lm_head.weight")
        if config.tie_word_embeddings and head.shape != embedding.shape:
            raise WeightsError(
                f"{source.key_for('lm_head.weight')}: shape {head.shape} disagrees with the "
                f"token embedding shape {embedding.shape}, but config.tie_word_embeddings is "
                "True. A tied model stores one matrix under both names; either the checkpoint "
                "is corrupted or tie_word_embeddings in config.json is wrong."
            )
        if head.shape != (vocab, hidden):
            raise WeightsError(
                f"{source.key_for('lm_head.weight')}: expected shape {(vocab, hidden)} for the "
                f"LM head implied by config.json, found {head.shape}. A mismatch means "
                "config.vocab_size/hidden_size disagree with the checkpoint."
            )
        # Present and consistent: keep the checkpoint's own buffer. Aliasing here
        # would silently swap a fine-tuned head for the input embedding.
        tensors["lm_head.weight"] = head
    elif config.tie_word_embeddings:
        # One buffer, two names -- the defining property of a tied model.
        tensors["lm_head.weight"] = embedding
    else:
        raise WeightsError(
            "checkpoint has no 'lm_head.weight' and config.tie_word_embeddings is False, so the "
            f"model has no output projection. Expected an lm_head.weight of shape "
            f"{(vocab, hidden)}, or tie_word_embeddings=true in config.json."
        )
    return tensors


@dataclass
class ModelWeights:
    """Engine-ready weights keyed by nanoinfer's flat internal names.

    ``n_params``/``n_bytes`` count unique buffers: tied embeddings appear twice in
    ``tensors`` but once in the totals, because they are the same memory.

    Note:
        Tied tensors are the same ``np.ndarray`` object under both names. Any code
        that mutates weights in place would change both views at once, so weights
        are treated as immutable after loading.
    """

    tensors: dict[str, np.ndarray]
    dtype: np.dtype[Any]
    n_params: int
    n_bytes: int

    def __getitem__(self, key: str) -> np.ndarray:
        try:
            return self.tensors[key]
        except KeyError:
            raise KeyError(
                f"unknown weight tensor {key!r}; available: {_preview(self.tensors, limit=8)}"
            ) from None

    def get(self, key: str, default: np.ndarray | None = None) -> np.ndarray | None:
        return self.tensors.get(key, default)

    def __contains__(self, key: object) -> bool:
        return key in self.tensors

    def __len__(self) -> int:
        return len(self.tensors)

    def __repr__(self) -> str:
        return (
            f"ModelWeights(tensors={len(self.tensors)}, dtype={self.dtype}, "
            f"n_params={self.n_params:,}, n_bytes={self.n_bytes})"
        )


def _check_floating(tensors: Mapping[str, np.ndarray]) -> None:
    for key, array in tensors.items():
        if array.dtype.kind != "f":
            raise WeightsError(
                f"{key}: checkpoint tensor has dtype {array.dtype}, but nanoinfer only supports "
                "unquantized floating-point checkpoints (float32/float16/bfloat16). Dequantize "
                "the checkpoint before loading it."
            )


def _cast(tensors: Mapping[str, np.ndarray], target: np.dtype[Any]) -> dict[str, np.ndarray]:
    """Cast each unique buffer once, preserving aliases and C-contiguity.

    Casting per key would duplicate tied embeddings (breaking ``is`` identity and
    doubling memory), so the cache is keyed by ``id(array)``.
    """
    converted: dict[str, np.ndarray] = {}
    cache: dict[int, np.ndarray] = {}
    for key, array in tensors.items():
        fresh = cache.get(id(array))
        if fresh is None:
            if array.dtype == target and array.flags.c_contiguous:
                fresh = array
            else:
                fresh = np.ascontiguousarray(array, dtype=target)
            cache[id(array)] = fresh
        converted[key] = fresh
    return converted


def _mib(nbytes: int) -> str:
    return f"{nbytes / (1024 * 1024):.2f} MiB"


def _print_summary(weights: ModelWeights, config: ModelConfig) -> None:
    unique = {id(array): array for array in weights.tensors.values()}
    print(
        f"nanoinfer {config.num_hidden_layers}-layer model: {len(weights.tensors)} tensors "
        f"({len(unique)} unique buffers), {weights.n_params:,} params, "
        f"dtype={weights.dtype}, {_mib(weights.n_bytes)}"
    )
    layer_zero = {
        key: array for key, array in weights.tensors.items() if key.startswith("layers.0.")
    }
    if layer_zero:
        print("  layer 0 breakdown:")
        for key in sorted(layer_zero):
            array = layer_zero[key]
            print(f"    {key:<32} {str(array.shape):<16} {_mib(array.nbytes):>10}")


def load_weights(
    model_dir: str | Path,
    config: ModelConfig,
    dtype: str | np.dtype[Any] = "float32",
    *,
    verbose: bool = False,
    fuse_mlp: bool = False,
) -> ModelWeights:
    """Load a checkpoint directory (or single ``.safetensors`` file) into engine form.

    Args:
        model_dir: Directory containing ``model.safetensors`` or a sharded index
            (also accepts one ``.safetensors`` file for convenience).
        config: Architecture metadata; shapes are validated against it, so a
            config copied from another model fails loudly instead of producing
            silently wrong logits.
        dtype: Target storage dtype. ``float32`` is the default because CPU BLAS
            only vectorises fp32/fp64 matmuls; bf16/f16 checkpoints are widened on
            load. Widening a bf16 checkpoint to fp32 doubles its memory footprint
            (e.g. SmolLM2-135M: ~270 MB of weights instead of ~135 MB).
        verbose: Print a one-screen summary with a per-component breakdown of
            layer 0, which is usually enough to eyeball a wrong checkpoint.

    Raises:
        WeightsError: the path does not exist, the checkpoint is quantized, or the
            checkpoint cannot be mapped onto ``config``.
        SafetensorsError: the files themselves are malformed.
    """
    try:
        target = np.dtype(dtype)
    except TypeError as exc:
        raise WeightsError(
            f"unknown target dtype {dtype!r}; expected a NumPy floating-point dtype"
        ) from exc
    if target.kind != "f":
        raise WeightsError(
            f"target dtype {target} is not floating point; weights must be float16/float32/float64"
        )

    path = Path(model_dir)
    if path.is_dir():
        raw = load_safetensors_dir(path)
    elif path.is_file():
        raw = read_safetensors(path)
    else:
        raise WeightsError(
            f"weights path {str(path)!r} does not exist; pass a model directory or a "
            ".safetensors file"
        )

    mapped = map_hf_tensors(raw, config, fuse_mlp=fuse_mlp)
    _check_floating(mapped)
    tensors = _cast(mapped, target)
    unique = {id(array): array for array in tensors.values()}
    weights = ModelWeights(
        tensors=tensors,
        dtype=target,
        n_params=sum(array.size for array in unique.values()),
        n_bytes=sum(array.nbytes for array in unique.values()),
    )
    if verbose:
        _print_summary(weights, config)
    return weights
