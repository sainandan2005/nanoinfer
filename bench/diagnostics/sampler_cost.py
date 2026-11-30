"""Measure what one sampled token costs: optimised path vs the literal algorithm.

ADR-12 claims the sampler was reworked from ~3 ms to ~0.55 ms per token at a 49k
vocabulary. The old number was measured once during the change and cited in the
docs without a committed artifact, so this script replaces it with something a
reviewer can run:

    python bench/diagnostics/sampler_cost.py --model-dir models/smollm2-135m

It takes real model logits (one forward pass), then times, for each sampling
configuration:

* ``engine``    -- ``Sampler.sample`` (argpartition over the bounded candidate set,
                   inverse-CDF draw, exactness fallback); and
* ``reference`` -- the literal implementation: full softmax over the vocabulary,
                   ``argsort`` to build the nucleus, ``rng.choice(p=...)`` to draw.

Both receive the same logits; only the algorithm differs. Medians of
``--repeat`` runs after warmup, min/max kept, written to
``bench/results/sampler_cost.csv``. Exactness is not measured here -- the test
suite compares full probability vectors (see ``tests/test_sampler.py``).
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from nanoinfer.config import EngineConfig  # noqa: E402
from nanoinfer.serving.sampler import Sampler, SamplingParams  # noqa: E402


def reference_sample(scores: np.ndarray, params: SamplingParams, rng: np.random.Generator) -> int:
    """The obvious implementation, written the way a paper describes it."""
    vocab = scores.shape[0]
    shifted = scores - scores.max()
    probs = np.exp(shifted)
    probs /= probs.sum()

    if params.min_p > 0.0:
        cutoff = np.float32(params.min_p) * probs.max()
        probs = np.where(probs < cutoff, 0.0, probs)

    if params.top_k != -1:
        order = np.argsort(-probs)
        keep = order[: params.top_k]
        masked = np.zeros(vocab, dtype=np.float32)
        masked[keep] = probs[keep]
        probs = masked / masked.sum()
    if params.top_p < 1.0:
        order = np.argsort(-probs)
        ordered = probs[order]
        cumulative = np.cumsum(ordered)
        cutoff = cumulative - ordered < params.top_p
        cutoff[0] = True
        masked = np.zeros(vocab, dtype=np.float32)
        masked[order[cutoff]] = ordered[cutoff]
        probs = masked / masked.sum()

    return int(rng.choice(vocab, p=probs))


def median_ms(fn, repeats: int, warmup: int = 3) -> tuple[float, float, float]:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    ordered = sorted(samples)
    return 1000 * ordered[len(ordered) // 2], 1000 * ordered[0], 1000 * ordered[-1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", default="models/smollm2-135m")
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parents[1] / "results" / "sampler_cost.csv"),
    )
    args = parser.parse_args(argv)

    model_dir = Path(args.model_dir)
    if not (model_dir / "config.json").exists():
        print(f"skip: no checkpoint at {model_dir}")
        return 2

    from nanoinfer.cache.kv_cache import KVCache
    from nanoinfer.config import ModelConfig
    from nanoinfer.nn.model import ForwardBatch, LlamaModel
    from nanoinfer.weights import load_weights

    config = ModelConfig.from_json(model_dir)
    engine_config = EngineConfig(block_size=16, num_kv_blocks=64, max_num_seqs=4, max_model_len=256)
    kv_cache = KVCache.from_config(
        engine_config, config.num_key_value_heads, config.resolved_head_dim, config.num_hidden_layers
    )
    model = LlamaModel(config, load_weights(model_dir, config, dtype="float32").tensors, kv_cache)

    prompt_text = "List three benefits of continuous batching in LLM serving."
    from nanoinfer.tokenizer.bpe import Tokenizer

    tokenizer = Tokenizer.from_file(model_dir)
    prompt = tokenizer.encode(prompt_text)[:20]
    if len(prompt) < 4:
        prompt = [1, 2, 3, 4]
    print(f"prompt: {prompt_text!r} -> {len(prompt)} tokens")
    batch = ForwardBatch(
        input_ids=np.asarray(prompt, dtype=np.int32),
        positions=np.arange(len(prompt), dtype=np.int32),
        cu_seqlens=np.asarray([0, len(prompt)], dtype=np.int32),
        seq_lens=np.asarray([len(prompt)], dtype=np.int32),
        slot_index=np.arange(len(prompt), dtype=np.int32)[None, :],
        new_token_slots=np.arange(len(prompt), dtype=np.int32),
    )
    logits = np.asarray(model.forward(batch)[0], dtype=np.float32)
    vocab = logits.shape[0]
    print(f"{model_dir.name}: vocab {vocab}, {args.repeat} timed draws after warmup")

    configs = {
        "greedy (temperature=0)": SamplingParams(temperature=0.0),
        "temperature=1.0, no truncation": SamplingParams(temperature=1.0),
        "temperature=0.7, top_p=0.95": SamplingParams(temperature=0.7, top_p=0.95),
        "temperature=0.9, top_p=0.95": SamplingParams(temperature=0.9, top_p=0.95),
        "temperature=1.0, top_k=50": SamplingParams(temperature=1.0, top_k=50),
    }

    rows: list[dict[str, object]] = []
    print(f"{'configuration':<32s} {'engine ms':>10s} {'reference ms':>13s} {'speedup':>8s}")
    sampler = Sampler(vocab, seed=7)
    for label, params in configs.items():
        if params.is_greedy:
            # The old implementation for greedy was a bare argmax; comparing it
            # against a full softmax would flatter the optimised path.
            def reference(p=params) -> int:
                return int(np.argmax(logits))

        else:
            scores = logits / np.float32(params.temperature)
            reference_rng = sampler.make_rng(params)

            def reference(p=params, s=scores, r=reference_rng) -> int:
                return reference_sample(s, p, r)

        def engine_draw(p=params) -> int:
            return sampler.sample(logits, p, None, sampler.make_rng(p))

        engine_ms, engine_low, engine_high = median_ms(engine_draw, args.repeat)
        reference_ms, reference_low, reference_high = median_ms(reference, args.repeat)
        speedup = reference_ms / engine_ms if engine_ms else 0.0
        print(
            f"{label:<32s} {engine_ms:10.3f} {reference_ms:13.3f} {speedup:7.1f}x"
        )
        rows.append(
            {
                "configuration": label,
                "vocab_size": vocab,
                "engine_median_ms": round(engine_ms, 4),
                "engine_min_ms": round(engine_low, 4),
                "engine_max_ms": round(engine_high, 4),
                "reference_median_ms": round(reference_ms, 4),
                "reference_min_ms": round(reference_low, 4),
                "reference_max_ms": round(reference_high, 4),
                "speedup": round(speedup, 2),
                "repeats": args.repeat,
                "model": model_dir.name,
            }
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
