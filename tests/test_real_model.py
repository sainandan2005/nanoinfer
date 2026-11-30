"""End-to-end smoke test against a real, downloaded checkpoint.

Everything else in the suite runs on a tiny randomly-initialised model, which
proves the arithmetic but says nothing about whether the safetensors loader, the
real BPE vocabulary and the generation loop agree with each other. This test
loads SmolLM2-135M-Instruct for real and generates a short greedy continuation.

It is marked ``real_model`` and skipped unless a checkpoint is present, so the
offline suite stays green with no download::

    python -m nanoinfer.cli download smollm2-135m --out models
    NANOINFER_MODEL_DIR=models/smollm2-135m pytest -q -m real_model
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from nanoinfer.config import EngineConfig
from nanoinfer.serving.engine import Engine
from nanoinfer.serving.sampler import SamplingParams

pytestmark = pytest.mark.real_model

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_MODEL_DIR = _REPO_ROOT / "models" / "smollm2-135m"
_MODEL_DIR = Path(os.environ.get("NANOINFER_MODEL_DIR", _DEFAULT_MODEL_DIR))
_REQUIRED_FILES = ("config.json", "model.safetensors", "tokenizer.json")

#: Small enough to load and run in seconds on a CPU CI runner, large enough to
#: exercise block allocation (prompt + 8 generated tokens spans >1 block).
ENGINE_CONFIG = EngineConfig(
    block_size=16,
    num_kv_blocks=64,
    max_model_len=256,
    max_num_seqs=4,
)

PROMPT = "The capital of France is"
MAX_TOKENS = 8


def test_real_checkpoint_generates_and_roundtrips_tokens():
    missing = [name for name in _REQUIRED_FILES if not (_MODEL_DIR / name).is_file()]
    if missing:
        pytest.skip(
            f"no checkpoint at {_MODEL_DIR} (missing {', '.join(missing)}); download it with "
            "'python -m nanoinfer.cli download smollm2-135m --out models', "
            "or point NANOINFER_MODEL_DIR at an existing checkpoint"
        )

    engine = Engine.from_pretrained(_MODEL_DIR, ENGINE_CONFIG, verbose=False)
    try:
        tokenizer = engine.tokenizer
        prompt_ids = tokenizer.encode(PROMPT, add_special_tokens=False)
        assert prompt_ids, "the real tokenizer encoded the prompt to nothing"

        phrase = "The quick brown fox jumps over the lazy dog, 3 times!"
        phrase_ids = tokenizer.encode(phrase, add_special_tokens=False)
        assert tokenizer.decode(phrase_ids) == phrase

        engine.start()
        # Greedy + ignore_eos makes the token count deterministic even if the
        # model would rather stop: this asserts the loop, not the model's taste.
        params = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True)
        tokens = list(engine.generate(prompt_ids, params))
        text = tokenizer.decode(tokens)
        print(f"real-model generated {len(tokens)} tokens: {text!r}")

        assert len(tokens) == MAX_TOKENS
        assert text, "decoded output was empty"

        stats = engine.stats()
        assert int(stats["kv_cache_bytes"]) > 0
        assert int(stats["kv_cache_blocks"]) == ENGINE_CONFIG.num_kv_blocks
        assert int(stats["num_steps"]) > 0
    finally:
        engine.stop()
