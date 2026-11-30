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
* Measured on 8 requests sharing a 512-token preamble: TTFT 14.5 s → 1.25 s
  (11.6x) — see `bench/results/prefix_cache.csv`.
* The chain is required for correctness: hashing a block's own tokens would let
  two different prefixes with a common suffix share KV, silently corrupting
  attention (`test_prefix_requires_matching_parent_chain`).
* Only *full* blocks are shared, so a partially-written block is never handed to
  another sequence.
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
* Throughput scales with concurrency until compute-bound; measured 1 request
  alone vs 8 concurrent in `bench/results/serial_vs_batched.csv`.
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
* Slightly more arithmetic than a single matmul; on CPU the extra passes are cheap
  relative to the memory saved.
* Reference-checked against a naive full-softmax implementation to exactly 0.0
  difference (`test_paged_attention_matches_naive`).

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

## ADR-10: Cap BLAS threads below the CPU count

**Context.** On a 12-vCPU machine, OpenBLAS used 12 threads for every matmul. A
`(4,576)@(576,1536)` product then took 3.81 ms instead of 0.47 ms, because a decode
step issues ~210 such calls and each paid a thread barrier.

**Decision.** Pin BLAS to a small number of threads (default 2, overridable) via
`threadpoolctl`, and treat the *batch* as the unit of parallelism.

**Consequences.**
* 2.3x throughput and 8x better TTFT on the development machine (15.9 → 37.2 tok/s,
  1246 → 152 ms).
* The optimum is machine-dependent; the override exists because a large P-core
  server with big prefills may legitimately want more.
* Measured trade-off table lives in `docs/performance.md`.

**Rejected.** Leaving it to `OMP_NUM_THREADS` — that requires an environment
variable *before* numpy is imported, which a library cannot guarantee. Also
rejected: fusing `gate`/`up` projections into one matmul to halve call count —
worthwhile (would cut another ~30 calls/step) and left as future work because the
thread cap already removed most of the overhead.

---

## ADR-11: Ship a hand-written byte-level BPE rather than depend on `tokenizers`

**Context.** `tokenizers` (Rust) is fast and correct; writing BPE is work.

**Decision.** Implement it: parse `tokenizer.json`, apply the byte↔unicode table,
respect merge ranks, handle added/special tokens atomically, render ChatML, and
stream-detokenize without splitting UTF-8.

**Consequences.**
* Validated against the reference library: SmolLM2-Instruct ids match on 337/337
  sample texts; Qwen2.5-Instruct on 227/228 (one miss from a Unicode numeric-class
  approximation, documented in `nanoinfer/tokenizer/bpe.py`).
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
draw — measured **2.7–3.0 ms per sampled token** on real model logits. For context,
a single-stream decode step is ~29 ms, and at batch 8 the sampler runs eight times
per step, so sampling was ~10% of end-to-end latency for any non-greedy request.

**Decision.** Compute probabilities with the *global* softmax (0.14 ms), keep the top
`_CANDIDATE_LIMIT = 512` with `argpartition` (0.07 ms instead of 1.2 ms for a full
`argsort`), and draw by inverse-CDF with `searchsorted` (0.02 ms instead of 0.35 ms for
`rng.choice`). If the top-p nucleus reaches the edge of the candidate set, fall back to
the full-vocabulary path.

**Consequences.**
* Measured on real logits: `top_p=0.95` 2.99 ms → **0.55 ms (5.5x)**; `top_k=50`
  1.14 ms → 0.63 ms; greedy and untruncated paths unchanged.
* The fast path is *exact*, not approximate, and that is not hand-waving: because the
  normaliser is global, min-p and top-p make the same decisions as the reference;
  top-k renormalises exactly as the reference's masked softmax does. The only way it
  can differ is if the nucleus needs a token outside the candidates, and that case is
  detected and deferred. A test compares the two paths' full probability vectors for
  four truncation settings, plus three tests that spy on the fallback.
* 512 candidates is far more than needed in practice: on real SmolLM2 logits the
  95%-nucleus is 1–3 tokens, because a trained model is sharply peaked.

**Rejected.** Approximating top-p over a fixed candidate set without the fallback —
it silently changes the distribution for flat logits, which is exactly when sampling
quality matters most. Also rejected: `rng.choice(p=...)` (0.35 ms) and full `argsort`
(1.2 ms) for a 49k vocabulary.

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
