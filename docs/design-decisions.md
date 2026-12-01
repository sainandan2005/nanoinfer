# Design decisions (ADRs)

Each record states the context, the decision, what it costs, and what was rejected.
These are the conversations a reviewer actually wants to have.

---

## ADR-1: Implement the engine in NumPy instead of wrapping PyTorch/vLLM

**Context.** The obvious portfolio project is "FastAPI in front of vLLM". That
demonstrates an API, not an inference runtime. The development machine is also
CPU-only, so a GPU-first stack would be unverifiable in the repo.

**Decision.** Implement weights loading, tokenization, the transformer, KV caching,
allocation, scheduling, sampling and serving from scratch in NumPy, with no
`torch`, no `transformers`, no `tokenizers`, no `safetensors`.

**Consequences.**
* Every layer is inspectable and explainable; nothing is a library call.
* Inference runs anywhere Python runs, including the reviewer's laptop, with no
  GPU and no 2 GB wheel download.
* fp32 CPU is the only viable numeric path (BLAS vectorises fp32), so a 135M model
  is the practical ceiling for interactive use.
* Adding a CUDA backend later means implementing two methods
  (`paged_attention`, the layer forward), not rewriting the serving stack.

**Rejected.** *PyTorch + custom scheduler* — reduces "from scratch" to batching
logic and inherits torch's 2.5 GB install; measured no faster on CPU, because
decode is bandwidth-bound. *Pure Python scalar loops* — orders of magnitude too
slow to demonstrate batching. *C++/AVX kernels* — a different project about SIMD,
and unbuildable without a C++ toolchain on the target machine.

---

## ADR-2: A paged block pool rather than per-sequence contiguous KV

**Context.** The simplest KV cache is `(max_seqs, max_len, heads, dim)` per slot.
It is also the reason naive servers fall over: a 40-token chat reserves 4,096
tokens of memory, and requests cannot share history.

**Decision.** `(num_layers, num_slots, num_kv_heads, head_dim)` with
`slot = block_id * block_size + offset`, a free list, refcounts, and per-sequence
block tables.

**Consequences.**
* Waste is bounded by the tail of one block (≤ 15 tokens).
* Freed memory is reusable immediately, which makes preemption cheap.
* Full blocks can be content-addressed and shared.
* Cost: attention must gather K/V through the block table. On a GPU that is free
  (the kernel walks the table); in NumPy it is a real copy, which is the honest
  price paid here on long contexts.

---

## ADR-3: Content-hashed prefix caching with a parent chain

**Context.** Chat traffic repeats a system prompt on every request. Recomputing an
800-token preamble per request wastes prefill bandwidth and inflates TTFT.

**Decision.** Hash each *full* block as `chain_hash(parent_hash, tokens)`; on
admission, adopt blocks whose hashes match, and start prefill at the first miss.

**Consequences.**
* Measured on 8 requests sharing a 512-token preamble, 3 paired repetitions with
  the cache warmed by one request first: TTFT 10.72 s → 0.545 s (**19.1x**, range
  18.79–19.69x) on SmolLM2-135M, and 20.93 s → 0.90 s (**23.2x**, range
  21.78–24.52x) on Qwen2.5-0.5B — see `bench/results/prefix_cache.csv` and
  `bench/results-qwen/prefix_cache.csv`. The ratio moved between sessions (an
  earlier run measured 24.6x on a faster one) because both arms pay the same
  machine-level slowdown; the committed CSV is the source of truth.
* The chain is required for correctness: hashing a block's own tokens would let
  two different prefixes with a common suffix share KV, silently corrupting
  attention (`test_prefix_requires_matching_parent_chain`).
* Only *full blocks whose K/V has actually been computed* are shared. A sampled
  token exists one step before its K/V does, so publishing is driven by
  `num_computed_tokens` after a forward pass, never by the token count. Getting
  this wrong shipped once: the last slot of the published block was still zeros
  and adopting requests sampled from corrupted logits.
* A sequence is never given its entire prompt from cache — the KV cache has no
  hidden states, so it would have no logits to sample from. One block is
  recomputed instead.
* Cached blocks stay resident until evicted (refcount 1 for the cache), which is
  why "free blocks" does not equal "pool size" after requests finish. That is the
  cache doing its job, not a leak.

---

## ADR-4: Continuous batching with chunked prefill

**Context.** Static batching runs a batch to completion, so it proceeds at the pace
of its slowest member and leaves finished slots idle. A 4,000-token prompt would
also monopolise a step, stalling every in-flight decode (head-of-line blocking).

**Decision.** Re-decide the batch every iteration (Orca-style), and split prompts
into chunks so prefill and decode share a step.

**Consequences.**
* Throughput scales with concurrency until memory-bandwidth-bound; measured on
  this CPU, 8 requests × 32 tokens take 8.42 s serially versus 3.23 s with
  continuous batching (**2.61x**, paired repetitions, range 2.48–2.65x) — see
  `bench/results/serial_vs_batched.csv`. Single-stream throughput grows from 33.7
  to 118.7 tok/s between 1 and 16 concurrent sequences.
* Decode latency stays flat while a long prompt is absorbed.
* Cost: a more complex scheduler, plus the invariants in
  `docs/architecture.md` §4 that the test suite pins down.

---

## ADR-5: Recompute on preemption instead of swapping

**Context.** When the KV pool is full, something must give. Options: swap blocks to
host memory, or drop them and recompute later.

**Decision.** Recompute. Preemption releases the blocks and requeues the sequence
with its token ids intact.

**Consequences.**
* No swap buffer, so peak memory stays flat and predictable.
* Resume cost is one prefill of the prompt, which the prefix cache often reduces
  (the sequence's own blocks may still be cached).
* Bad case: thrashing under sustained overload, where sequences repeatedly lose
  their work. This is handled by admission control (don't admit what cannot fit)
  and by failing requests with a clear message instead of livelocking.

---

## ADR-6: One flat ragged batch with `cu_seqlens`

**Context.** Batched inference needs to run different-length sequences together.

**Decision.** Concatenate all new tokens into one vector and describe ownership
with `cu_seqlens`, mirroring the varlen layout used by GPU kernels.

**Consequences.**
* One GEMM per projection instead of one per sequence — the single largest speed
  win on CPU.
* Attention is still a per-row loop (NumPy has no varlen attention), bounded by
  batch size.
* Rows must contribute ≥ 1 token; zero-length rows would make last-token indexing
  point into the previous sequence, so `ForwardBatch` rejects them.

---

## ADR-7: Chunked online-softmax attention

**Context.** Materialising a full `(q_len, key_len)` score matrix for a 32k prompt
costs ~600 MB *per layer* at the tiny sizes here.

**Decision.** Walk keys in chunks and accumulate the softmax with a running max
and rescaled accumulator (the FlashAttention algebra, without the fusion).

**Consequences.**
* Peak attention memory is `q_len × chunk`, independent of context length, so 8k+
  contexts fit in a laptop's RAM.
* **The time cost is O(context) per layer and was originally omitted here.** The
  block-table gather plus the softmax passes scale with cached tokens, so long
  context is memory-cheap and latency-expensive. Measured on one layer with
  SmolLM2's geometry (`bench/diagnostics/attention_cost.py`, CSV committed):
  0.036 ms/layer at 64 tokens, 0.96 ms at 1k, 3.65 ms at 4k and 7.74 ms at 8k —
  i.e. ~232 ms per token over 30 layers at 8k, about 10x a whole short-context
  decode step. Serving 8k contexts is possible; serving them fast is not.
* Reference-checked against a naive full-softmax implementation to within
  `2e-4` (`test_paged_attention_matches_naive`).

---

## ADR-8: Decide QKV-bias presence from the checkpoint, not config.json

**Context.** Qwen2.5-0.5B ships `q_proj.bias`/`k_proj.bias`/`v_proj.bias` on all 24
layers, but its `config.json` has no `attention_bias` key — HF keeps that as a
*class* default (`Qwen2Config.attention_bias = True`) rather than a JSON field. An
initial config-driven loader dropped all 72 bias tensors and produced fluent
gibberish with plausible token statistics.

**Decision.** Fuse QKV biases whenever they exist in the checkpoint; require all
three if any one is present; ignore the config flag for this.

**Consequences.**
* Qwen2.5 answers `The capital of France is Paris.` instead of noise.
* A config/checkpoint disagreement on bias cannot silently degrade a model.
* The same reasoning applies to any "optional" tensor that HF encodes as an
  architecture-class default.

---

## ADR-9: Windowed, LRU-ish prefix-cache eviction

**Context.** The prefix cache competes with live requests for the same pool.

**Decision.** Keep an insertion-ordered dict of hash → block. On allocation
pressure, evict the oldest entry whose refcount is exactly 1 (cache-only).

**Consequences.**
* Live sequences are never stolen from, so eviction cannot corrupt generation.
* If every cached block is still referenced, allocation fails with `OutOfMemory`
  and the scheduler preempts — a clear failure path rather than a silent stall.
* Eviction is not truly LRU across all blocks (it advances from the oldest
  insertion), which is a deliberate simplicity trade: the hit-rate difference on
  chat workloads did not justify a per-block LRU counter.

---

## ADR-10: Choose BLAS thread count per inference phase

**Context.** On a 12-vCPU machine, OpenBLAS used 12 threads for every matmul. A
decode step issues ~210 small products, and at 12 threads each
`(4,576)@(576,1536)` product took 2.37 ms instead of 0.29 ms — a thread barrier a
few hundred FLOPs cannot amortise. The same measurement on *large* matmuls tells
the opposite story: `(1024,576)@(576,1536)` is 1.3x faster with 12 threads than
with 2, and `(128,576)` is 1.6x faster. One number cannot be right for both.

**Decision.** Pick the BLAS thread count **per forward pass**: decode-sized
batches use `blas_threads` (default 2), prefill-sized batches (≥
`blas_prefill_min_tokens`, default 128 new tokens) use
`prefill_blas_threads` (default `min(cpu_count, 8)`). The switch happens only on
phase changes, so the threadpool-limit cost is not paid every step.

**Consequences.**
* Decode keeps the low-thread win: measured 8.3x faster per call at 4 rows, and
  end-to-end ~2x decode throughput versus the 12-thread default.
* Long prefill gets its parallelism back. Paired A/B against the old fixed-2
  policy (median of 3, cold cache, `bench/diagnostics/blas_policy.py`):
  1024-token-prompt TTFT **3,984 → 3,411 ms (-14%)**, 256-token TTFT neutral
  (671 → 679 ms), single-stream decode unchanged (31.5 → 32.0 tok/s).
* Twelve prefill threads is *worse* than eight on this box (1024-prompt TTFT
  3,494 ms; 256-prompt 876 ms; decode 26.5 tok/s), which is why the default caps
  at 8 rather than at the CPU count.
* **Cost, stated plainly:** the policy adds a small amount of state (switch
  tracking) and one config knob that must be re-tuned per machine. Both counts
  remain overridable; raw data in `bench/results/microbench_blas.csv` and
  `bench/results/blas_policy.csv`.

**Rejected.** Leaving it to `OMP_NUM_THREADS` — that requires an environment
variable *before* numpy is imported, which a library cannot guarantee. Also
rejected: fusing `gate`/`up` projections into one matmul to halve call count —
worthwhile (would cut another ~30 calls/step) and left as future work because the
phase policy already recovered most of the prefill cost.

---

## ADR-11: Ship a hand-written byte-level BPE rather than depend on `tokenizers`

**Context.** `tokenizers` (Rust) is fast and correct; writing BPE is work.

**Decision.** Implement it: parse `tokenizer.json`, apply the byte↔unicode table,
respect merge ranks, handle added/special tokens atomically, render ChatML, and
stream-detokenize without splitting UTF-8.

**Consequences.**
* Validated against the reference library on a committed 464-text fixture
  (`bench/diagnostics/parity_texts.json`): SmolLM2-Instruct ids are
  **464/464 byte-identical**; Qwen2.5-Instruct **460/464** (four misses, all the
  same cause: non-ASCII numeric characters such as `½`/`⅓`, from the documented
  `\p{N} ≈ \d` approximation in `nanoinfer/tokenizer/bpe.py`). Runnable with
  `make parity` or `bench/diagnostics/tokenizer_parity.py`, and enforced in CI
  (SmolLM2 must be exact, Qwen may miss at most 4). The previous claim of
  "337/337 and 227/228" had no script, fixture, or CI job behind it.
* Encoding is pure Python and therefore slower than Rust; a per-pretoken LRU cache
  keeps 1k-character prompts in the low milliseconds.
* No Jinja engine: Qwen's shipped template has tool/elif branches, so the caller
  falls back to the built-in ChatML renderer. Recognising "this is ChatML" is a
  much smaller problem than implementing a template language.

---

## ADR-12: Sample from a bounded candidate set, with an exactness fallback

**Context.** After the forward pass, the sampler picks one token from a 49,152-way
(135M model) or 151,936-way (Qwen2.5) distribution. The obvious implementation —
softmax over the vocabulary, `argsort` to build the nucleus, `rng.choice(p=probs)` to
draw — is what the engine now times as its "literal reference" path.

**Decision.** Compute probabilities with the *global* softmax, keep the top
`_CANDIDATE_LIMIT = 512` with `argpartition`, and draw by inverse-CDF with
`searchsorted`. If the top-p nucleus reaches the edge of the candidate set, fall
back to the full-vocabulary path.

**Consequences.**
* `bench/diagnostics/sampler_cost.py` times both algorithms on real SmolLM2 logits
  from a natural-language prompt (median of 20 draws; CSV committed):
  `top_p=0.95` **0.31–0.33 ms vs 1.62–1.65 ms (5.0–5.3x)**; `top_k=50`
  0.32 ms vs 1.26 ms (3.9x); untruncated 0.36 vs 0.41 ms; greedy 0.017 vs 0.005 ms
  — greedy is *slower* than a bare `argmax` because `sample()` defensively copies
  the logits to float32, which is irrelevant next to a 24 ms decode step but is
  stated rather than hidden.
* At 0.31 ms per draw, sampling is ~1.3% of a 24 ms single-stream decode step
  (was ~10% before this change) and ~3% of a batch-8 step.
* The fast path is *exact*, not approximate, and that is not hand-waving: because the
  normaliser is global, min-p and top-p make the same decisions as the reference;
  top-k renormalises exactly as the reference's masked softmax does. The only way it
  can differ is if the nucleus needs a token outside the candidates, and that case is
  detected and deferred. A test compares the two paths' full probability vectors for
  four truncation settings, plus three tests that spy on the fallback.
* 512 candidates is far more than needed in practice: on real SmolLM2 logits the
  95%-nucleus is a handful of tokens, because a trained model is sharply peaked.
  On a **random-token prompt** the distribution is flat and the fallback fires — the
  diagnostic uses natural text for that reason.

**Rejected.** Approximating top-p over a fixed candidate set without the fallback —
it silently changes the distribution for flat logits, which is exactly when sampling
quality matters most. Also rejected: `rng.choice(p=...)` and full `argsort` over the
vocabulary for the truncated paths.

---

## ADR-13: Fail loudly under impossible conditions

**Context.** A serving system that hangs is worse than one that errors.

**Decision.** Every "this cannot happen" path either raises with a diagnostic or
fails the request with an actionable message: a prompt larger than the KV pool
says which flags to raise; `n > 1` says to issue separate requests; a zero-length
batch row raises; an internal scheduler inconsistency fails that one request
instead of spinning the engine thread.

**Consequences.**
* One request's problem never takes down the server or silently blocks the queue.
* Error messages are part of the API: OpenAI-shaped `{"error": {...}}` with a
  `type` and a message that names the offending parameter.

---

## ADR-14: Dispatch GEMV vs GEMM by measured crossover, and re-measure it

**Context.** `linear()` can either call BLAS once for the whole `(rows, in)` batch or
loop one GEMV per row. The right choice depends on row count: per-row GEMV avoids a
skinny GEMM's blocking overhead at low concurrency, while one GEMM amortises the
weight read across rows and wins at higher concurrency. The threshold shipped as 8,
justified by a table whose batch-8 row was *faster* than its batch-6 row — a
non-monotonic result that came from single-run samples on a machine with stray
processes on it.

**Decision.** Re-measure both paths explicitly (force one GEMV per row, then force
one GEMM, median of 7 runs, min/max recorded) and set
`_GEMV_ROW_THRESHOLD = 4` in `nanoinfer/nn/ops.py`.

**Consequences.**
* Forced-path whole-model decode (SmolLM2-135M, ms/step): GEMV wins 1.45x at 2 rows
  and 1.18x at 3, ties at 4, and loses from 6 up (137 vs 84 ms at 8 rows). Threshold
  = 4.
* The old threshold of 8 sent 8-concurrent decode down the 1.63x-slower path. A
  paired A/B at the two thresholds (`bench/diagnostics/dispatch_ablation.py`, CSV
  committed) moved 8-concurrent throughput from 59.4 to 86.8 tok/s and the
  serial-vs-batched win from 1.64x to 2.40x across three paired repetitions; the
  standalone sweep reached 89.7 tok/s at threshold 4.
* The comparison is a script (`bench/diagnostics/profile.py --only gemv`), not a
  paragraph: raw data in `bench/results/microbench_gemv.csv` and
  `bench/results/dispatch_ablation.csv`. Re-run it after touching the threshold or
  the weight layout.
* A unit test forces both paths at every row count 1–9 and asserts they agree
  numerically, so dispatch can never silently change results (it previously claimed
  that in the README without a test).

**Rejected.** Keeping a single hard-coded constant with no reproducible artifact —
that is exactly how the wrong value survived a review.

---

## ADR-15: Shed load at admission (429 + Retry-After) instead of queueing forever

**Context.** `Engine.add_request` accepted every request into an unbounded waiting
queue. Capacity was enforced later by the scheduler, so an overloaded server kept
taking work, pushed latency up without limit, and failed requests after the client
had already spent a timeout budget. Clients saw "slow", not "overloaded", so no
backoff could trigger. A closed-loop benchmark cannot see this: fewer clients just
means fewer requests.

**Decision.** Three layers, in order of when they can act:

1. **Bound the waiting queue** (`max_waiting_requests`, default 64; `0` disables)
   and reject at admission with `EngineOverloaded`, which the API maps to **429 +
   `Retry-After`**.
2. **Bound the estimated wait** (`max_queue_wait_s`, default 30 s; `0` disables):
   when the engine's recent step time and queue depth imply a longer wait, reject
   with 429. A depth bound is machine- and model-size-dependent; the wait is the
   client-facing statement.
3. **Make post-admission capacity failures retryable.** A request that is admitted
   and then cannot grow its KV cache fails with `error_type="server_overloaded"`,
   which the API maps to **503 + `Retry-After`** instead of a 400/500.

An opt-in per-client token bucket (`--rate-limit-rps`, IP-keyed, in-memory)
covers the abusive-client case. Rejections are counted by reason in
`nanoinfer_rejected_requests_total`, exposed in `/stats`, and covered by
`deploy/prometheus/nanoinfer-alerts.yml`. Measure with the open-loop,
fixed-offered-rate harness (`bench/loadtest_openloop.py`).

**Consequences.**
* On a deliberately undersized server (8 KV blocks, 24-token outputs, 4 req/s
  offered for 8 s), the bounded queue shed 6 of 24 requests explicitly and roughly
  halved what the kept requests waited: p95 latency 6,392 → 4,089 ms, TTFT p95
  4,504 → 1,926 ms; max queue depth 10 → 5. Unbounded accepted all 24 and was
  worse on every latency metric. Raw JSON in `bench/results/loadtest_*.json` and
  `docs/postmortem-overload.md`.
* Accepted work gets a fairer share of the machine, and clients get a signal they
  can act on instead of a variable latency.
* The wait deadline fires before the depth bound when the engine is slow: with a
  100 ms measured step and 8 slots, the estimate crosses 1 s at 81 queued requests
  (regression test `test_wait_time_shedding_rejects_before_the_depth_bound`).
* The queue bound is global; per-client limiting is opt-in and IP-keyed (no
  identity or quota), in-memory per process, and a fixed `Retry-After` is still an
  estimate rather than the actual queue wait. These are the remaining caveats.
* **Cost:** a client that would have eventually been served now gets a 429. That
  is the point — but it is a behaviour change, so default config and CLI flag are
  documented.

**Rejected.** Unbounded queueing (the status quo, and the bug). A 503-only
response for admission — 429 + `Retry-After` is the conventional overload signal
and carries the backoff hint (503 is used only for the post-admission capacity
case, where the client already has a 200-class stream in flight). A *required*
per-client quota system: the global bounds close the failure mode with far less
machinery, so the token bucket is opt-in rather than the default.

---

## ADR-16: Ship an int8 weight-only reference, but claim no CPU speedup

**Context.** Quantization (int8/FP8/AWQ/GPTQ) is one of the most-asked inference
interview topics and the repo could say nothing measured about it. A GPU kernel is
the honest place to get the 4x weight-memory win, but there is no GPU in this
project's CI or development machine. The temptation is to wire int8 into the engine
and call it "quantized inference"; that would be slower on CPU and would mislead.

**Decision.** Implement per-output-channel symmetric int8 quantization as a
reference module (`nanoinfer/quantization.py`), measure its accuracy and speed
honestly on SmolLM2-135M, and state that a CPU speed win needs a W8A16/int8 GPU
kernel. Do **not** expose it as an engine mode.

**Consequences.**
* Storage: 537.9 MB fp32 → 135.3 MB int8 + scales = **3.98x** smaller for the
  quantized tensors (embedding and 1-D norms excluded, as they are not matmul
  weights).
* Accuracy (bf16 checkpoint widened to fp32, per-output-channel scales):
  weight relative error 0.90%, next-token cross-entropy 1.9744 → 1.9789
  (**+0.0045, +0.23%**), top-1 agreement 6/6 prompts, greedy 16-token agreement
  21/32 across two prompts (one divergence at a near-tie).
* Speed on CPU: ratio **1.001x / 0.996x / 1.010x** for int8-dequantized vs fp32 —
  no win, as predicted: the dequantized weights are fp32, so both paths run the
  same BLAS GEMM. This is the number that justifies "a kernel is needed", not an
  assertion about one.
* Gives a concrete interview answer and a pre-computed accuracy baseline, and the
  GPU half was tested: a naive Triton W8A16 kernel on a Tesla T4 is *correct*
  (12/12 checks, worst error 2.3e-5) and keeps the 3.97x smaller weights, but it
  is **0.11–0.60x the speed of cuBLAS fp32** — 4.5–20.7 GB/s versus 63–248 GB/s.
  The byte saving does not convert to time with a naive kernel: rows 1–8 are padded
  to a 16-row MMA tile, and Turing has no TF32 or mixed int8×fp32 tensor-core path.
  Result and analysis: `bench/external/w8a16_triton_result.md`. **No speed claim is
  made.** A second iteration tried wider/coalesced tiles (no improvement; the gap is
  the kernel formulation, not tile sizes) and W8A8 for Turing's INT8 tensor cores
  (Triton 3.8 cannot compile the int8 `tl.dot` on sm_75, so there is no W8A8 result
  either) — `bench/external/w8a16_v2_triton_result.md`. The remaining hardware path
  is fp16 tensor cores (int8 weights dequantized to fp16 inside the kernel), which
  is proposed rather than measured. A third attempt did measure the fp16-tensor-core
  variant on a Kaggle T4: correct (15/15) but still 0.09–0.60x cuBLAS fp32 and
  0.13–0.24x cuBLAS fp16 (`bench/external/w8a16_v3_triton_result.md`). The naive
  Triton route is therefore closed: the hardware headroom is real (cuBLAS fp16 is
  2x fp32 on `lm_head`), but capturing it needs CUTLASS/fused-kernel engineering,
  not a one-screen tiled GEMM. Raw CPU CSV in `bench/results/quantization.csv`.
* **Cost:** the module is not a production quantizer — no per-group scales, no
  activation quantization, no calibration, no outlier handling (LLM.int8-style).
  It is deliberately the simplest scheme that can be measured.

**Rejected.** Wiring int8 storage into the decode loop (strictly slower on CPU,
and would make the "quantized" label dishonest). Implementing GPTQ/AWQ calibration
without GPU infrastructure or a perplexity harness to justify it — a larger
project that needs the kernel first.

---

## ADR-17: Fuse the FFN gate/up projections at load time

**Context.** Every layer's SwiGLU FFN reads the same normalised hidden state twice:
once for `gate_proj` (1536×576) and once for `up_proj` (1536×576). The FFN holds
two-thirds of the parameters, and a decode step issues ~210 BLAS calls, of which
60 are these pairs across 30 layers. On CPU those are small matmuls where call
overhead matters.

**Decision.** When loading a checkpoint, stack `gate` and `up` into one
`(2*intermediate, hidden)` tensor (`ffn.gate_up.weight`) and call `linear` once per
layer, splitting the result back into gate/up halves. `EngineConfig.fuse_mlp`
defaults to True; `--no-fuse-mlp` keeps the classic layout for A/B benchmarks and
for callers that inspect raw weights.

**Consequences.**
* Paired A/B on the real SmolLM2 checkpoint (5 repetitions, modes alternating,
  cold cache per arm; `bench/diagnostics/mlp_fusion.py`): **single-stream decode
  +5.4% median** (per-repetition ratios 1.01–1.52x) and **8-request batching +7.9%**
  (0.98–1.14x). ITL drops correspondingly; TTFT is unchanged because prefill was
  not the target. Raw CSV: `bench/results/mlp_fusion.csv`.
* The arithmetic is transparent, not approximated: a unit test builds both layouts
  from the same weights and compares logits, and a full-model greedy generation is
  byte-identical between layouts. The parameter count is checked to be identical.
* **Cost:** the internal weight layout differs from the classic HF-derived one, so
  code that inspects `ffn.gate.weight` must use `fuse_mlp=False` (or `--no-fuse-mlp`).
  The fused tensor also duplicates nothing: it is the same bytes concatenated.
* This is a CPU-side BLAS-call win; on a GPU path with fused SwiGLU kernels the
  benefit would move into the kernel instead.

**Rejected.** Concatenating the two weights at every forward pass (an extra copy
per step, defeating the purpose). Fusing `qkv` further (they are already one
tensor) or `down` into the gate (different shapes and a non-linearity between
them). Making the classic layout the default: the fusion is measured, tested and
byte-identical in output, so opt-out is the right polarity.

