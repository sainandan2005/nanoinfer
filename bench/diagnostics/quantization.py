"""Measure what int8 weight-only quantization actually buys -- and what it does not.

    python bench/diagnostics/quantization.py --model-dir models/smollm2-135m

Quantization is the most-asked-about inference optimization, so this script
answers it with measurements instead of adjectives, on the real SmolLM2-135M
checkpoint:

1. **Weight error** by tensor class (attention, FFN, lm_head): max/mean absolute
   error and relative Frobenius error of the int8 round trip, plus the storage
   those tensors would need at int8 and fp32.
2. **Quality**: for a fixed list of natural-text passages, the next-token
   cross-entropy under fp32 and under int8-dequantized weights, the top-1
   agreement, and greedy-generation agreement over 16 tokens for two prompts.
3. **Speed**: median decode tok/s for fp32 vs int8-dequantized weights.

The speed result is the point: it is measured, not assumed. On CPU the two
numbers are the same within noise, because ``quantize_weights`` hands the forward
pass float32 arrays -- the matmul is the identical fp32 BLAS GEMM, and a real
int8 model would add a dequantize-on-read pass on top. Weight-only quantization
saves memory and needs a GPU int8/W8A16 kernel before it can save time; the
diagnostic prints that plainly instead of faking a speedup.

A precision caveat worth stating: ``models/smollm2-135m`` is stored as bf16 and
widened to fp32 at load (see ``bench/results/environment.json``), so the "fp32"
reference really has bf16's ~8-bit mantissa. That does not weaken the comparison
-- both paths still execute fp32 BLAS, so the measured delta is exactly what
weight-only int8 costs on top of the checkpoint -- but it means int8 here is
roughly the same *precision class* as a Q8_0 GGUF, not a 4x compression of a true
fp32 model.

Results go to ``bench/results/quantization.csv`` in long form: one row per
measurement, with ``note`` explaining what the row means.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from nanoinfer.blas import BlasThreadLimiter  # noqa: E402
from nanoinfer.cache.kv_cache import KVCache  # noqa: E402
from nanoinfer.config import EngineConfig, ModelConfig  # noqa: E402
from nanoinfer.nn.model import ForwardBatch, LlamaModel  # noqa: E402
from nanoinfer.quantization import (  # noqa: E402
    dequantize_int8,
    quantize_int8,
    quantize_weights,
    should_quantize,
)
from nanoinfer.tokenizer.bpe import Tokenizer  # noqa: E402
from nanoinfer.weights import load_weights  # noqa: E402

#: Natural-text prefixes. The next-token target is the token that follows the
#: prefix in the original text, so the cross-entropy is a real language-modelling
#: loss on text the model has no special preparation for.
QUALITY_PROMPTS: tuple[str, ...] = (
    "The capital of France is Paris, a city known for the Eiffel Tower and the Louvre.",
    "In computer science, an algorithm is a finite sequence of well-defined instructions.",
    "Water boils at one hundred degrees Celsius at standard atmospheric pressure.",
    "The quick brown fox jumps over the lazy dog while the sun sets behind the hills.",
    "Machine learning models learn patterns from data rather than following explicit rules.",
    "Photosynthesis converts light energy into chemical energy inside the chloroplasts.",
)

#: Two of the prompts above, used for 16-token greedy generation agreement. The
#: prompts are long enough that the first tokens generated exercise the model
#: rather than a trailing punctuation artefact.
GENERATION_PROMPTS: tuple[str, ...] = (QUALITY_PROMPTS[0], QUALITY_PROMPTS[4])

#: Token embedding stays fp32: it is an index lookup, not a matmul, and its rows
#: are read one at a time. norm weights and biases are 1-D and never quantized.
SKIP = ("embed_tokens.weight",)

BLOCK_SIZE = 16
DECODE_HISTORY = 64

#: Columns are fixed so every measurement row has the same shape; a row leaves the
#: fields that do not apply to it empty.
FIELDS = [
    "measurement",
    "scope",
    "tensors",
    "params",
    "max_abs_error",
    "mean_abs_error",
    "relative_error",
    "fp32_bytes",
    "int8_bytes",
    "compression",
    "cross_entropy_fp32",
    "cross_entropy_int8",
    "cross_entropy_delta",
    "top1_agreement",
    "tokens_matched",
    "tokens_compared",
    "token_agreement",
    "decode_step_ms_fp32",
    "decode_step_ms_int8",
    "tok_per_sec_fp32",
    "tok_per_sec_int8",
    "speed_ratio",
    "note",
    "model",
]


# -- model plumbing ----------------------------------------------------------
def make_kv_cache(config: ModelConfig) -> KVCache:
    """A small KV pool: the diagnostic needs ~one prompt plus 16 generated tokens."""
    engine_config = EngineConfig(
        block_size=BLOCK_SIZE,
        num_kv_blocks=8,
        max_num_seqs=1,
        max_model_len=256,
        prefill_chunk_size=256,
    )
    return KVCache.from_config(
        engine_config,
        config.num_key_value_heads,
        config.resolved_head_dim,
        config.num_hidden_layers,
    )


def prefill_batch(tokens: list[int]) -> ForwardBatch:
    """One sequence whose whole prompt is new work in this step."""
    n = len(tokens)
    slots = np.arange(n, dtype=np.int32)
    return ForwardBatch(
        input_ids=np.asarray(tokens, dtype=np.int32),
        positions=np.arange(n, dtype=np.int32),
        cu_seqlens=np.asarray([0, n], dtype=np.int32),
        seq_lens=np.asarray([n], dtype=np.int32),
        slot_index=slots[None, :],
        new_token_slots=slots,
    )


def single_token_batch(token_id: int, position: int) -> ForwardBatch:
    """One sequence appending one token; ``slot_index`` covers its whole history."""
    length = position + 1
    slots = np.arange(length, dtype=np.int32)
    return ForwardBatch(
        input_ids=np.asarray([token_id], dtype=np.int32),
        positions=np.asarray([position], dtype=np.int32),
        cu_seqlens=np.asarray([0, 1], dtype=np.int32),
        seq_lens=np.asarray([length], dtype=np.int32),
        slot_index=slots[None, :],
        new_token_slots=np.asarray([position], dtype=np.int32),
    )


def decode_batch(history: int) -> ForwardBatch:
    """One sequence appending one token after ``history`` tokens of history.

    Used for timing only: the KV slots are whatever a previous forward left there,
    which does not change the cost of the step.
    """
    slots = np.arange(history + 1, dtype=np.int32)
    return ForwardBatch(
        input_ids=np.asarray([100], dtype=np.int32),
        positions=np.asarray([history], dtype=np.int32),
        cu_seqlens=np.asarray([0, 1], dtype=np.int32),
        seq_lens=np.asarray([history + 1], dtype=np.int32),
        slot_index=slots[None, :],
        new_token_slots=np.asarray([history], dtype=np.int32),
    )


# -- 1. weight error ---------------------------------------------------------
def tensor_class(name: str) -> str:
    """Coarse grouping used in the report: attn / ffn / lm_head / other."""
    if name == "lm_head.weight" or name.endswith(".lm_head.weight"):
        return "lm_head"
    if ".attn." in name:
        return "attn"
    if ".ffn." in name:
        return "ffn"
    return "other"


def weight_error_rows(
    weights: dict[str, np.ndarray], *, skip: tuple[str, ...], model_name: str
) -> list[dict[str, object]]:
    """Quantize every eligible tensor and aggregate the error by tensor class."""
    totals: dict[str, dict[str, float]] = {}

    for name, array in weights.items():
        if not should_quantize(name, array, skip=skip):
            continue
        kind = tensor_class(name)
        acc = totals.setdefault(
            kind,
            {
                "tensors": 0,
                "params": 0,
                "sse": 0.0,
                "sq": 0.0,
                "abs": 0.0,
                "max": 0.0,
                "fp32_bytes": 0,
                "int8_bytes": 0,
            },
        )
        quantized, scales = quantize_int8(array)
        restored = dequantize_int8(quantized, scales)
        error = restored - array
        acc["tensors"] += 1
        acc["params"] += int(array.size)
        acc["sse"] += float(np.sum(error * error, dtype=np.float64))
        acc["sq"] += float(np.sum(array.astype(np.float64) ** 2))
        acc["abs"] += float(np.sum(np.abs(error), dtype=np.float64))
        acc["max"] = max(acc["max"], float(np.max(np.abs(error))))
        acc["fp32_bytes"] += int(array.nbytes)
        acc["int8_bytes"] += int(array.size + array.shape[0] * 4)

    rows: list[dict[str, object]] = []
    for kind in ("attn", "ffn", "lm_head", "other"):
        if kind not in totals:
            continue
        acc = totals[kind]
        rows.append(
            {
                "measurement": "weight_error",
                "scope": kind,
                "tensors": acc["tensors"],
                "params": acc["params"],
                "max_abs_error": round(acc["max"], 6),
                "mean_abs_error": round(acc["abs"] / acc["params"], 6),
                "relative_error": round(float(np.sqrt(acc["sse"] / acc["sq"])), 6),
                "fp32_bytes": acc["fp32_bytes"],
                "int8_bytes": acc["int8_bytes"],
                "compression": round(acc["fp32_bytes"] / acc["int8_bytes"], 2),
                "note": "per-output-channel symmetric int8; int8_bytes = 1 byte/weight "
                "+ 4-byte scale per output row",
                "model": model_name,
            }
        )

    total = {
        key: sum(acc[key] for acc in totals.values())
        for key in ("tensors", "params", "sse", "sq", "abs", "fp32_bytes", "int8_bytes")
    }
    total["max"] = max((acc["max"] for acc in totals.values()), default=0.0)
    if total["params"]:
        rows.append(
            {
                "measurement": "weight_error",
                "scope": "all_quantized",
                "tensors": total["tensors"],
                "params": total["params"],
                "max_abs_error": round(total["max"], 6),
                "mean_abs_error": round(total["abs"] / total["params"], 6),
                "relative_error": round(float(np.sqrt(total["sse"] / total["sq"])), 6),
                "fp32_bytes": total["fp32_bytes"],
                "int8_bytes": total["int8_bytes"],
                "compression": round(total["fp32_bytes"] / total["int8_bytes"], 2),
                "note": "embedding table and 1-D norms/biases excluded; storage all-in for "
                "the quantized tensors only. Reference values are the bf16 checkpoint "
                "widened to fp32",
                "model": model_name,
            }
        )
    return rows


# -- 2. quality --------------------------------------------------------------
def next_token_cross_entropy(logits: np.ndarray, target: int) -> float:
    """``-log softmax(logits)[target]`` computed in float64 for stability."""
    values = np.asarray(logits, dtype=np.float64)
    top = float(values.max())
    log_sum_exp = top + float(np.log(np.sum(np.exp(values - top))))
    return log_sum_exp - float(values[target])


def greedy_generate(model: LlamaModel, prompt: list[int], steps: int) -> list[int]:
    """Greedy decode ``steps`` tokens, prefill first, then one token at a time."""
    tokens = list(prompt)
    logits = model.forward(prefill_batch(tokens))[0]
    generated: list[int] = []
    for _ in range(steps):
        token = int(np.argmax(logits))
        generated.append(token)
        tokens.append(token)
        if len(generated) == steps:
            break
        logits = model.forward(single_token_batch(token, len(tokens) - 1))[0]
    return generated


def quality_rows(
    fp32_model: LlamaModel,
    int8_model: LlamaModel,
    tokenizer: Tokenizer,
    *,
    prompt_tokens: int,
    generation_steps: int,
    model_name: str,
) -> list[dict[str, object]]:
    """Next-token CE / top-1 agreement per prompt, then greedy agreement."""
    rows: list[dict[str, object]] = []
    ce_fp32: list[float] = []
    ce_int8: list[float] = []
    top1_hits = 0
    considered = 0

    for index, text in enumerate(QUALITY_PROMPTS):
        tokens = tokenizer.encode(text)
        cut = min(prompt_tokens, len(tokens) - 1)
        if cut < 4:
            print(f"skip prompt {index}: only {len(tokens)} token(s)")
            continue
        prompt, target = tokens[:cut], tokens[cut]
        logits_fp32 = fp32_model.forward(prefill_batch(prompt))[0]
        logits_int8 = int8_model.forward(prefill_batch(prompt))[0]

        fp32_ce = next_token_cross_entropy(logits_fp32, target)
        int8_ce = next_token_cross_entropy(logits_int8, target)
        agree = int(np.argmax(logits_fp32) == np.argmax(logits_int8))
        ce_fp32.append(fp32_ce)
        ce_int8.append(int8_ce)
        top1_hits += agree
        considered += 1
        rows.append(
            {
                "measurement": "quality",
                "scope": f"prompt_{index}",
                "cross_entropy_fp32": round(fp32_ce, 6),
                "cross_entropy_int8": round(int8_ce, 6),
                "cross_entropy_delta": round(int8_ce - fp32_ce, 6),
                "top1_agreement": agree,
                "note": f"next-token CE after {cut} prompt token(s); prompt={text[:48]!r}",
                "model": model_name,
            }
        )

    if considered:
        rows.append(
            {
                "measurement": "quality_summary",
                "scope": "all_prompts",
                "cross_entropy_fp32": round(float(np.mean(ce_fp32)), 6),
                "cross_entropy_int8": round(float(np.mean(ce_int8)), 6),
                "cross_entropy_delta": round(float(np.mean(ce_int8) - np.mean(ce_fp32)), 6),
                "top1_agreement": round(top1_hits / considered, 3),
                "note": f"mean over {considered} prompts; top1_agreement is the fraction "
                "of prompts whose argmax token is unchanged",
                "model": model_name,
            }
        )

    matched_total = 0
    compared_total = 0
    for index, text in enumerate(GENERATION_PROMPTS):
        tokens = tokenizer.encode(text)
        cut = min(prompt_tokens, len(tokens) - 1)
        if cut < 4:
            continue
        prompt = tokens[:cut]
        generated_fp32 = greedy_generate(fp32_model, prompt, generation_steps)
        generated_int8 = greedy_generate(int8_model, prompt, generation_steps)
        matched = sum(a == b for a, b in zip(generated_fp32, generated_int8, strict=True))
        matched_total += matched
        compared_total += generation_steps
        rows.append(
            {
                "measurement": "generation",
                "scope": f"prompt_{index}",
                "tokens_matched": matched,
                "tokens_compared": generation_steps,
                "token_agreement": round(matched / generation_steps, 3),
                "note": f"greedy (temperature=0), {cut} prompt tokens; first divergence at "
                f"position {_first_divergence(generated_fp32, generated_int8)}. Greedy is "
                "brittle: one near-tie flips a token and the continuations diverge from "
                "there, so this is stricter than next-token agreement",
                "model": model_name,
            }
        )

    if compared_total:
        rows.append(
            {
                "measurement": "generation_summary",
                "scope": "all_prompts",
                "tokens_matched": matched_total,
                "tokens_compared": compared_total,
                "token_agreement": round(matched_total / compared_total, 3),
                "note": "greedy-generation agreement over the prompts above",
                "model": model_name,
            }
        )
    return rows


def _first_divergence(left: list[int], right: list[int]) -> int:
    """Index of the first differing token, or -1 when the sequences agree."""
    for index, (a, b) in enumerate(zip(left, right, strict=True)):
        if a != b:
            return index
    return -1


# -- 3. speed ----------------------------------------------------------------
def decode_tokens_per_second(
    model: LlamaModel, *, history: int, steps: int, threads: int | None
) -> tuple[float, float]:
    """Median decode tok/s (and median step latency in ms) for one sequence."""
    batch = decode_batch(history)
    with BlasThreadLimiter(threads):
        for _ in range(3):  # warmup: BLAS page-in, thread-pool setup
            model.forward(batch)
        samples: list[float] = []
        for _ in range(steps):
            start = time.perf_counter()
            model.forward(batch)
            samples.append(time.perf_counter() - start)
    median = sorted(samples)[len(samples) // 2]
    return 1.0 / median, 1000.0 * median


def speed_rows(
    fp32_model: LlamaModel,
    int8_model: LlamaModel,
    *,
    steps: int,
    threads: int | None,
    model_name: str,
) -> list[dict[str, object]]:
    fp32_tok_s, fp32_ms = decode_tokens_per_second(
        fp32_model, history=DECODE_HISTORY, steps=steps, threads=threads
    )
    int8_tok_s, int8_ms = decode_tokens_per_second(
        int8_model, history=DECODE_HISTORY, steps=steps, threads=threads
    )
    ratio = int8_tok_s / fp32_tok_s if fp32_tok_s else 0.0
    note = (
        "int8-dequantized weights are fp32 arrays, so both paths run the identical "
        "fp32 BLAS GEMM: no CPU speedup is expected or observed. Speed needs an int8 "
        "kernel on GPU; this row documents the honest CPU result."
    )
    return [
        {
            "measurement": "decode_speed",
            "scope": f"batch_1_history_{DECODE_HISTORY}",
            "decode_step_ms_fp32": round(fp32_ms, 3),
            "decode_step_ms_int8": round(int8_ms, 3),
            "tok_per_sec_fp32": round(fp32_tok_s, 2),
            "tok_per_sec_int8": round(int8_tok_s, 2),
            "speed_ratio": round(ratio, 3),
            "note": note,
            "model": model_name,
        }
    ]


# -- output ------------------------------------------------------------------
def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def print_summary(rows: list[dict[str, object]]) -> None:
    print("\n-- weight error (int8 round trip, per tensor class) --")
    print(
        f"{'class':<12s} {'tensors':>7s} {'params':>12s} {'max abs':>10s} "
        f"{'mean abs':>10s} {'relative':>9s} {'compression':>11s}"
    )
    for row in rows:
        if row["measurement"] != "weight_error":
            continue
        print(
            f"{row['scope']:<12s} {row['tensors']:>7d} {row['params']:>12,d} "
            f"{row['max_abs_error']:>10.6f} {row['mean_abs_error']:>10.6f} "
            f"{row['relative_error']:>9.5f} {row['compression']:>10.2f}x"
        )

    print("\n-- quality: next-token cross-entropy --")
    print(f"{'prompt':<14s} {'CE fp32':>9s} {'CE int8':>9s} {'delta':>9s} {'top1':>6s}")
    for row in rows:
        if row["measurement"] != "quality":
            continue
        print(
            f"{row['scope']:<14s} {row['cross_entropy_fp32']:>9.4f} "
            f"{row['cross_entropy_int8']:>9.4f} {row['cross_entropy_delta']:>+9.4f} "
            f"{row['top1_agreement']:>6d}"
        )
    for row in rows:
        if row["measurement"] != "quality_summary":
            continue
        print(
            f"{'mean':<14s} {row['cross_entropy_fp32']:>9.4f} "
            f"{row['cross_entropy_int8']:>9.4f} {row['cross_entropy_delta']:>+9.4f} "
            f"{row['top1_agreement']:>6.3f}"
        )

    print("\n-- quality: greedy generation agreement --")
    for row in rows:
        if row["measurement"] not in ("generation", "generation_summary"):
            continue
        print(
            f"{row['scope']:<14s} {row['tokens_matched']:>3d}/{row['tokens_compared']:<3d} "
            f"tokens identical ({row['token_agreement']:.3f})"
        )

    print("\n-- decode speed (one sequence, 64-token history) --")
    for row in rows:
        if row["measurement"] != "decode_speed":
            continue
        print(
            f"fp32 {row['tok_per_sec_fp32']:>7.2f} tok/s   "
            f"int8 {row['tok_per_sec_int8']:>7.2f} tok/s   "
            f"ratio {row['speed_ratio']:.3f}x"
        )
        print(
            f"  {row['decode_step_ms_fp32']:.1f} ms vs {row['decode_step_ms_int8']:.1f} ms per step"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="int8 weight-only quantization: accuracy and speed"
    )
    parser.add_argument("--model-dir", default="models/smollm2-135m")
    parser.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parents[1] / "results" / "quantization.csv"),
    )
    parser.add_argument("--prompt-tokens", type=int, default=24)
    parser.add_argument("--generation-tokens", type=int, default=16)
    parser.add_argument("--repeat", type=int, default=10, help="timed decode steps per model")
    parser.add_argument(
        "--threads", type=int, default=None, help="BLAS threads for timing (default: engine pick)"
    )
    args = parser.parse_args(argv)

    model_dir = Path(args.model_dir)
    if not (model_dir / "config.json").exists():
        print(f"skip: no checkpoint at {model_dir}")
        return 2

    config = ModelConfig.from_json(model_dir)
    tokenizer = Tokenizer.from_file(model_dir)
    fp32_weights = load_weights(model_dir, config, dtype="float32").tensors
    print(
        f"{model_dir.name}: {config.num_hidden_layers} layers, hidden {config.hidden_size}, "
        f"vocab {config.vocab_size}"
    )

    int8_weights = quantize_weights(fp32_weights, skip=SKIP)
    quantized_names = [
        name for name in fp32_weights if should_quantize(name, fp32_weights[name], skip=SKIP)
    ]
    print(f"quantized {len(quantized_names)} of {len(fp32_weights)} tensors (2-D linear weights)")

    fp32_model = LlamaModel(config, fp32_weights, make_kv_cache(config))
    int8_model = LlamaModel(config, int8_weights, make_kv_cache(config))

    rows: list[dict[str, object]] = []
    rows.extend(weight_error_rows(fp32_weights, skip=SKIP, model_name=model_dir.name))
    rows.extend(
        quality_rows(
            fp32_model,
            int8_model,
            tokenizer,
            prompt_tokens=args.prompt_tokens,
            generation_steps=args.generation_tokens,
            model_name=model_dir.name,
        )
    )
    rows.extend(
        speed_rows(
            fp32_model,
            int8_model,
            steps=args.repeat,
            threads=args.threads,
            model_name=model_dir.name,
        )
    )

    write_rows(Path(args.out), rows)
    print_summary(rows)
    print(
        "\nverdict: int8 weight-only quantization keeps quality close, stores the quantized "
        "tensors ~4x smaller, and does NOT speed up the CPU path -- the forward pass still "
        "runs fp32 BLAS. A GPU int8/W8A16 kernel is what turns the memory saving into speed."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
