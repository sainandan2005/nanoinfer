"""Shared test helpers: synthetic models, a byte-level fake tokenizer, batch builders."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from nanoinfer.cache.kv_cache import KVCache
from nanoinfer.config import EngineConfig, ModelConfig, tiny_llama_config
from nanoinfer.metrics import EngineMetrics
from nanoinfer.nn.model import ForwardBatch, LlamaModel
from nanoinfer.serving.engine import Engine
from nanoinfer.serving.sampler import SamplingParams
from nanoinfer.testing import random_weights

#: A byte-level stand-in for a real tokenizer: id i (0..255) is byte i, plus one
#: special id. This keeps API tests independent of any downloaded vocabulary while
#: still exercising the real IncrementalDetokenizer code path.
SPECIAL_ID = 256


class FakeTokenizer:
    vocab_size = 257
    eos_token_ids = {SPECIAL_ID}
    bos_token_id = None
    pad_token_id = None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = list(text.encode("utf-8"))
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        data = bytes(int(i) for i in ids if 0 <= int(i) < 256)
        return data.decode("utf-8", errors="replace")

    def is_special_token(self, token_id: int) -> bool:
        return int(token_id) >= 256

    def added_token_content(self, token_id: int) -> str | None:
        return None

    def token_to_bytes(self, token_id: int) -> bytes:
        if token_id >= 256:
            raise KeyError(token_id)
        return bytes([token_id])

    def apply_chat_template(
        self,
        messages: Sequence[dict[str, str]],
        add_generation_prompt: bool = True,
        **kwargs: object,
    ) -> str:
        rendered = "".join(f"<|{m['role']}|>{m['content']}<|end|>" for m in messages)
        return rendered + ("<|assistant|>" if add_generation_prompt else "")

    def token_to_text(self, token_id: int) -> str:
        try:
            return self.token_to_bytes(token_id).decode("utf-8", errors="replace")
        except KeyError:
            return ""


def tiny_config(**overrides: object) -> ModelConfig:
    """Tiny but structurally complete config; no EOS by default so tests can count tokens."""
    base = dict(
        num_hidden_layers=2,
        max_position_embeddings=256,
        eos_token_ids=(),
        vocab_size=257,
    )
    base.update(overrides)
    return tiny_llama_config(**base)  # type: ignore[arg-type]


def tiny_engine_config(**overrides: object) -> EngineConfig:
    base = dict(
        block_size=4,
        num_kv_blocks=64,
        max_num_seqs=8,
        max_num_batched_tokens=256,
        max_model_len=256,
        prefill_chunk_size=64,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
    )
    base.update(overrides)
    return EngineConfig(**base)  # type: ignore[arg-type]


def build_model(config: ModelConfig, weights: dict[str, np.ndarray], engine_config: EngineConfig) -> LlamaModel:
    kv = KVCache.from_config(
        engine_config,
        num_kv_heads=config.num_key_value_heads,
        head_dim=config.resolved_head_dim,
        num_layers=config.num_hidden_layers,
    )
    return LlamaModel(config, weights, kv)


def make_engine(
    *,
    config: ModelConfig | None = None,
    engine_config: EngineConfig | None = None,
    seed: int = 0,
    start: bool = False,
) -> Engine:
    config = config or tiny_config()
    engine_config = engine_config or tiny_engine_config()
    model = build_model(config, random_weights(config, seed=seed), engine_config)
    engine = Engine(model, engine_config, seed=seed, metrics=EngineMetrics())
    return engine.start() if start else engine


# -- ForwardBatch construction for unit tests --------------------------------
def slots_for_blocks(block_ids: Sequence[int], block_size: int) -> np.ndarray:
    return np.concatenate(
        [np.arange(b * block_size, b * block_size + block_size, dtype=np.int64) for b in block_ids]
    ).astype(np.int32)


def build_forward_batch(
    rows: Sequence[tuple[Sequence[int], int, Sequence[int]]],
    block_size: int,
) -> ForwardBatch:
    """Build a batch from ``(all_tokens, num_previously_computed, block_ids)`` rows.

    The first ``num_previously_computed`` tokens are assumed to already be in the
    KV cache at the slots implied by ``block_ids``; the rest are this step's work.
    """
    ids: list[int] = []
    positions: list[int] = []
    new_slots: list[int] = []
    cu_seqlens = [0]
    seq_lens: list[int] = []
    slot_rows: list[np.ndarray] = []

    for tokens, n_prev, block_ids in rows:
        slots = slots_for_blocks(block_ids, block_size)[: len(tokens)]
        ids.extend(tokens[n_prev:])
        positions.extend(range(n_prev, len(tokens)))
        new_slots.extend(slots[n_prev:].tolist())
        cu_seqlens.append(len(ids))
        seq_lens.append(len(tokens))
        slot_rows.append(slots)

    width = max(row.shape[0] for row in slot_rows)
    slot_index = np.full((len(slot_rows), width), -1, dtype=np.int32)
    for index, row in enumerate(slot_rows):
        slot_index[index, : row.shape[0]] = row

    return ForwardBatch(
        input_ids=np.asarray(ids, dtype=np.int32),
        positions=np.asarray(positions, dtype=np.int32),
        cu_seqlens=np.asarray(cu_seqlens, dtype=np.int32),
        seq_lens=np.asarray(seq_lens, dtype=np.int32),
        slot_index=slot_index,
        new_token_slots=np.asarray(new_slots, dtype=np.int32),
    )


def greedy_params(max_tokens: int = 8) -> SamplingParams:
    return SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True)
