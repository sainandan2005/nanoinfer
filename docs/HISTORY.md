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
* `bench/` — sweep harness, plotting, and diagnostics; `tests/` — 277 offline tests.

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

A later audit re-verified the repo from scratch (the full suite, ruff clean,
every README table matched its CSV) and found remaining defects: one stale sampler
claim, before/after numbers without a committed artifact, `nanoinfer info`
under-reporting model size, stale numbers in code docstrings, and two filler test
assertions. Those were fixed in `7e0ccc9`, including a new
`bench/diagnostics/dispatch_ablation.py` whose CSV now backs the threshold story.

## 5. Post-publication hardening

After the repository went public with green CI, three follow-ups that had been
listed as open were closed, each with its own committed artifact:

* **Per-phase BLAS threading (ADR-10).** Decode-sized matmuls want 2 threads,
  prefill-sized ones want more; the engine now chooses per forward pass. A paired
  A/B measured 1,024-token-prompt TTFT 3,984 → 3,411 ms (-14%) with no decode
  regression (`bench/results/blas_policy.csv`).
* **Load shedding (ADR-15).** The admission queue is bounded; a full server now
  answers 429 + `Retry-After` instead of accepting unbounded work. The new
  open-loop harness showed the unbounded server accepted all 24 offered requests
  and had p95 TTFT 4.5 s, while the bounded one shed 6 explicitly and had p95 TTFT
  1.9 s (`bench/results/loadtest_*.json`, `docs/postmortem-overload.md`).
* **External baseline.** llama.cpp on the same box and prompt is 2.33x faster at
  matched f16 precision and 3.44x at Q8_0 single-stream; over the HTTP servers it is
  2.6–3.9x faster at 1–8 concurrent clients, and cold prefill TTFT is 2.0–2.6x
  better (`bench/external/`). These are the first numbers in the repo that do not
  come from the repo.
* **Quantization reference (ADR-16).** Per-output-channel int8 measured on real
  weights: 3.98x smaller, +0.23% cross-entropy, and **no CPU speedup** — the
  honest result that motivates a GPU W8A16 kernel.
* **FFN fusion (ADR-17).** Gate/up projections fused into one matmul at load
  time: paired A/B shows +5.4% single-stream decode and +7.9% at 8 concurrent, with
  byte-identical generation and an identical parameter count
  (`bench/results/mlp_fusion.csv`).
* **Ops polish (ADR-15).** Retryable 503 for post-admission capacity failures,
  wait-time-based shedding (`max_queue_wait_s`) on top of the depth bound, an
  opt-in per-client token bucket, and Prometheus alert rules
  (`deploy/prometheus/nanoinfer-alerts.yml`). All regression-tested.
* **GPU experiment scaffold.** A self-contained W8A16 Triton notebook for a free
  T4 (kernel, correctness check against the int8 reference, benchmark) was
  committed unexecuted; it was then run — see phase 6.
* **Real-model CI.** A marked test loads SmolLM2-135M, round-trips the tokenizer
  and generates 8 greedy tokens; the new CI job caches the ~270 MB checkpoint and
  runs it on every push (~2 s of test after the download/cache). The offline suite
  still skips it cleanly when no checkpoint is present.

## 6. GPU experiment: correct kernel, negative speed result

The W8A16 Triton notebook was executed on a free Colab Tesla T4 (Python 3.13,
torch 2.14.1+cu130, Triton 3.8.0) against the real SmolLM2 weights. The kernel is
**numerically correct** — 12/12 checks versus `torch.matmul(x, (q*scale).t())`,
worst absolute error 2.3e-5 (1.4e-6 of the output peak) — and the weights stay
3.97x smaller. It is also **1.7–9x slower than cuBLAS fp32** (0.11–0.60x
speedup), reaching 4.5–20.7 GB/s where the fp32 path reaches 63–248 GB/s. The only
DRAM-bound shape (`lm_head`, 108 MiB fp32 vs 27.2 MiB int8) shows the mechanism:
fp32 already runs at 247.8 GB/s (near the T4's ~320 GB/s peak) while the kernel
reaches 20.7 GB/s, so the byte saving is lost to kernel inefficiency (16-row tile
padding at decode batch sizes, launch-dominated tiny shapes, and no TF32 or mixed
int8×fp32 tensor-core path on Turing).

This is committed as a negative result rather than hidden:
`bench/external/w8a16_triton.json` and `w8a16_triton_result.md`. The repo still
makes **no W8A16 speed claim**; the open work is kernel engineering (GEMV-style
vectorised loads, W8A8 + INT8 tensor cores, or CUTLASS), not scheduling.

A second notebook, `notebooks/w8a16_triton_v2_t4.ipynb`, tried two of those in one
run. Both failed to produce a speedup: the improved W8A16 kernel (wider tiles,
coalescing hints, 8 warps) stayed at 0.10–0.60x (achieved bandwidth ~20.5 GB/s on
`lm_head`, so the gap is the kernel formulation, not tile sizes), and the W8A8
kernel that was meant to use Turing's INT8 tensor cores **failed to compile** on
Triton 3.8/sm_75 (`PassManager::run failed`), so it has no correctness or timing
data. Neither is a speed claim; the next candidate was an fp16-tensor-core kernel
(int8 weights dequantized to fp16 in-kernel, fp16 activations, fp32 accumulate).
Both results are committed: `bench/external/w8a16_v2_triton.json` and
`w8a16_v2_triton_result.md`.

A third notebook, `notebooks/w8a16_triton_v3_t4.ipynb`, tried the remaining Turing
hardware path: int8 weights dequantized to **fp16 in the kernel**, fp16
activations, fp32 accumulation (fp16 tensor cores), with cuBLAS fp16 as the
hardware ceiling and the fp16 accuracy cost measured against fp32. It is correct
(15/15; fp16-vs-fp32 error 0.8–1.7%) but still slower: 0.09–0.60x cuBLAS fp32 and
0.13–0.24x cuBLAS fp16. The informative part is the ceiling: cuBLAS fp16 on fp16
weights runs 0.24 ms vs fp32's 0.46 ms on `lm_head`, so the hardware path is real
and the naive Triton kernel is what is missing. The naive-kernel route is closed;
a competitive path needs CUTLASS/fused-kernel engineering or an Ampere+ GPU. Raw
result: `bench/external/w8a16_v3_triton.json`.

## 7. What is still open

Stated so that this document does not become another claim to audit:

* **The GPU kernel does not beat cuBLAS yet.** The W8A16 attempt is measured and
  correct but 1.7–9x slower; making it faster is kernel engineering (vectorised
  GEMV-style loads, W8A8 for INT8 tensor cores, or CUTLASS). There is still no
  torch/CUDA backend and no distributed serving.
* **The external baseline does not cover mixed-length continuous batching** or
  models larger than 135M; it is one model on one hybrid laptop CPU, and each
  engine runs at its own tuned settings.
* **Overload handling is in-process and coarse.** Shedding uses depth and an
  estimated-wait bound with a fixed `Retry-After`; per-client limiting is an opt-in
  in-memory IP-keyed bucket with no identity/quota; the streaming path reports
  post-admission failures as an error frame (its status is already sent).
* **Absolute performance drifts 20–40% between sessions** on this 15 W hybrid CPU;
  the committed ratios are the stable quantities.
* **Commit history is compressed**, for the reason at the top of this file.

## 8. How to verify any claim here

```bash
pytest -q                        # the offline suite (real-model test skips)
NANOINFER_MODEL_DIR=models/smollm2-135m pytest -q -m real_model   # end to end
ruff check .                     # clean
python bench/run_sweep.py --model-dir models/smollm2-135m --repeat 3
python bench/diagnostics/profile.py --model-dir models/smollm2-135m
python bench/diagnostics/blas_policy.py --model-dir models/smollm2-135m
python bench/diagnostics/dispatch_ablation.py --model-dir models/smollm2-135m
python bench/diagnostics/attention_cost.py --model-dir models/smollm2-135m
python bench/diagnostics/sampler_cost.py --model-dir models/smollm2-135m
python bench/diagnostics/quantization.py --model-dir models/smollm2-135m
python bench/loadtest_openloop.py --base-url http://127.0.0.1:8000/v1 --rate 4 --duration 8
python bench/diagnostics/tokenizer_parity.py --tokenizer-json <tokenizer.json>
```

Every table in `docs/performance.md` names the CSV it came from. If a number here
cannot be reproduced by one of those commands, treat it as a bug in this document.
