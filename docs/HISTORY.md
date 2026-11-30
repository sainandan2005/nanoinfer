# History: how this repo was built, reviewed, and corrected

The git history of this repository is compressed: the engine and a subsequent
remediation pass were both developed in a small number of working sessions, so
`git log` shows one burst of commits rather than the months of iteration a project
like this usually implies. That is worth stating plainly, because the repo's value
depends on its claims being checkable — and "trust the commit dates" is not one of
the checks. This document is the missing narration.

## 1. Build

The engine was written from scratch against the format and algorithm specs, with no
inference framework as a dependency:

* `safetensors.py` — mmap reader, bf16→fp32, sharded checkpoints, header validation.
* `tokenizer/` — byte-level BPE parsed from `tokenizer.json`, added/special tokens,
  ByteLevel decoding, ChatML rendering, an incremental detokenizer that holds back
  partial UTF-8.
* `nn/` — RMSNorm, RoPE, GQA, SwiGLU, paged attention with chunked online softmax,
  and the Llama-family forward pass (Llama/Qwen2 layouts).
* `cache/` — flat slot pool, refcounted block allocator, content-hashed prefix
  cache with parent-chain hashing and LRU-ish eviction.
* `serving/` — request state machine, continuous-batching scheduler with chunked
  prefill, admission control and recompute preemption, samplers, one engine thread.
* `api/` — OpenAI-compatible chat/completions endpoints with SSE streaming,
  cancellation, stop-string hold-back, Prometheus metrics, `/healthz` and `/stats`.
* `bench/` — sweep harness, plotting, and diagnostics; `tests/` — 257 offline tests.

The first benchmark sweep produced numbers that were later withdrawn (see §3). Two
models were validated end to end: SmolLM2-135M-Instruct and Qwen2.5-0.5B-Instruct.

## 2. Adversarial review

The project was then reviewed by three independent reviewers with different lenses,
each given repo access and instructions to verify rather than trust:

1. **Correctness and test quality**, using mutation testing (inject realistic bugs,
   see which tests fail). It found two blockers, three mutation gaps, and that the
   numeric suite was largely self-referential.
2. **Claim and measurement audit.** It recomputed every headline number from the
   committed CSVs and found: a TTFT claim that was the wrong prompt-length row,
   "median of N" claims that were single runs, a 1.9x-drifted batching baseline,
   and a stale ADR figure contradicted by the repo's own CSV.
3. **Hiring-manager triage.** It confirmed the "from scratch" claim survives a
   dependency grep, and found residual documentation defects that undermined the
   repo's core pitch: every number is supposed to be checkable.

## 3. Remediation

**Serving blockers (commit `f540fb3`).**

* *Publish-before-compute.* A sampled token is appended to the sequence one step
  before its K/V is written. The prefix cache published blocks by token-id count,
  so a request that finished on a block boundary shared a block whose last slot was
  still zeros; adopters skipped that recompute and sampled from corrupted logits.
  Publishing is now driven by `num_computed_tokens` after the forward pass. The
  regression fails on the old code (4 cached blocks instead of 3; adopted-prefix
  tokens `[45,111,91,164]` vs cold-engine `[222,43,215,222]`).
* *Admission-OOM token loss.* A preempted request was rebuilt from
  `prompt_token_ids` only, so `num_tokens` exceeded the table's token count and
  every step raised `wants 10 tokens from [0:10] but only 8 are known` — forever,
  because the engine loop swallowed the exception. Rebuild now uses
  `all_token_ids()`; step-loop exceptions are counted, exposed via `/stats`,
  `/healthz` (`degraded`) and `nanoinfer_scheduler_errors_total`, and the loop
  backs off instead of spinning.

**Measurement methodology (commit `5915e47`).** Every point is now a median of 3
runs with min/max committed; compared arms run paired in time with alternating
order; every measured arm clears the prefix cache first; throughput distinguishes
end-to-end from decode. The old numbers were additionally measured while six stray
Python processes from earlier experiments were spinning (~4.5 of 12 threads), which
is why they were 1.2–2.2x low; they were withdrawn rather than rescaled.

**Claims made checkable.**

* The tokenizer parity claim now has a committed 464-text fixture and a CI job:
  SmolLM2 464/464 exact, Qwen2.5 460/464 (four documented Unicode-numeric cases).
* The GEMV/GEMM dispatch threshold was re-measured with both paths forced, and
  corrected from 8 to 4; a paired ablation artifact backs the before/after.
* ADR-7 now states the long-context latency bill (0.036 ms/layer at 64 tokens →
  7.74 ms/layer at 8k), not just the memory savings it buys.
* The phantom `torch` extra and an unused `matplotlib` dev dependency were removed.
* `docs/performance.md` links every table to its CSV; `architecture.md` §7 maps
  each real bug to the test that now catches it.

**Mutation gaps (commit `f540fb3`, `5915e47`).** A RoPE sign flip used to pass the
whole suite; it is now checked against a literal formula. The scheduler's `+1`
headroom and `ignore_eos` each have a test that fails when the line is deleted.
Prefix adoption is compared token-for-token against a cold engine.

## 4. Independent audit

A later audit re-verified the repo from scratch (257 tests in 2.3 s, ruff clean,
every README table matched its CSV) and found remaining defects: one stale sampler
claim, before/after numbers without a committed artifact, `nanoinfer info`
under-reporting model size, stale numbers in code docstrings, and two filler test
assertions. Those were fixed in `7e0ccc9`, including a new
`bench/diagnostics/dispatch_ablation.py` whose CSV now backs the threshold story.

## 5. What is still open

Stated so that this document does not become another claim to audit:

* **No external baseline.** There is no head-to-head against HF/PyTorch or
  llama.cpp on the same box, so all speed comparisons are against this engine.
* **CPU-only, fp32-only.** No GPU path, no quantization, no distributed serving.
* **One BLAS thread policy for decode and prefill**; the measured trade-off is
  documented but not implemented.
* **No real-checkpoint test in CI.** The suite uses a randomly initialised tiny
  model; real-model generation is a manual verification.
* **No production traffic story.** The load test exists (`examples/http_loadtest.py`)
  but capacity exhaustion and queue-depth shedding are not implemented.
* **Commit history is compressed**, for the reason at the top of this file.

## 6. How to verify any claim here

```bash
pytest -q                        # 257 offline tests
ruff check .                     # clean
python bench/run_sweep.py --model-dir models/smollm2-135m --repeat 3
python bench/diagnostics/profile.py --model-dir models/smollm2-135m
python bench/diagnostics/dispatch_ablation.py --model-dir models/smollm2-135m
python bench/diagnostics/attention_cost.py --model-dir models/smollm2-135m
python bench/diagnostics/sampler_cost.py --model-dir models/smollm2-135m
python bench/diagnostics/tokenizer_parity.py --tokenizer-json <tokenizer.json>
```

Every table in `docs/performance.md` names the CSV it came from. If a number here
cannot be reproduced by one of those commands, treat it as a bug in this document.
