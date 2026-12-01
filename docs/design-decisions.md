# Design decisions (ADRs)

These are the design decisions behind nanoinfer: the choices with a real
tradeoff, recorded as what was chosen, the evidence behind it, and what it
costs. Numbers come from committed benchmarks under `bench/`; ADR numbers are
referenced from code and docs, so they are stable.

## ADR-1: Implement the engine in NumPy instead of wrapping PyTorch/vLLM

**Decision.** From-scratch NumPy: weight loading, tokenization, transformer, KV
cache, scheduler, sampler and server; no `torch`, `transformers`, `tokenizers`
or `safetensors`.

**Why.** CPU-only dev machine, so a GPU-first stack would be unverifiable here;
PyTorch measured no faster on CPU because decode is bandwidth-bound. fp32 CPU
caps interactive use at a 135M model.

**Cost.** No GPU path; CUDA later means `paged_attention` plus one layer forward.

## ADR-2: A paged block pool rather than per-sequence contiguous KV

**Decision.** `(num_layers, num_slots, num_kv_heads, head_dim)` with
`slot = block_id * block_size + offset`, a free list, refcounts and per-sequence
block tables.

**Why.** Waste is bounded by one block's tail (≤ 15 tokens), freed memory is
reusable immediately so preemption is cheap, and full blocks can be
content-addressed. Contiguous KV reserves 4,096 tokens for a 40-token chat.

**Cost.** Attention gathers K/V through the block table: free on GPU, a copy in
NumPy.

## ADR-3: Content-hashed prefix caching with a parent chain

**Decision.** Hash each *full* block as `chain_hash(parent_hash, tokens)`; adopt
matching blocks at admission and prefill from the first miss.

**Why.** 8 requests on a 512-token preamble: TTFT 10.72 s → 0.545 s (19.1x) on
SmolLM2-135M and 20.93 s → 0.90 s (23.2x) on Qwen2.5-0.5B
(`bench/results/prefix_cache.csv`). The parent chain is correctness: own-token
hashes let two prefixes share KV and corrupt attention. Publishing follows
`num_computed_tokens`, never token count.

**Cost.** Cached blocks stay resident until evicted (refcount 1), so free blocks
do not equal pool size.

## ADR-4: Continuous batching with chunked prefill

**Decision.** Re-decide the batch every iteration (Orca-style) and chunk prompts
so prefill and decode share a step.

**Why.** 8 requests × 32 tokens: 8.42 s serial versus 3.23 s batched (2.61x,
`bench/results/serial_vs_batched.csv`); single-stream throughput grows from 33.7
to 118.7 tok/s between 1 and 16 concurrent sequences. Decode latency stays flat
while a long prompt is absorbed.

**Cost.** A more complex scheduler, with invariants in `docs/architecture.md` §4.

## ADR-5: Recompute on preemption instead of swapping

**Decision.** Preemption releases blocks and requeues the sequence with token ids
intact.

**Why.** No swap buffer, so peak memory stays flat; resume costs one prefill,
often cut by the prefix cache.

**Cost.** Thrashing under overload, handled by admission control (ADR-15).

## ADR-6: One flat ragged batch with `cu_seqlens`

**Decision.** Concatenate all new tokens into one vector and describe ownership
with `cu_seqlens`, mirroring the varlen layout of GPU kernels.

**Why.** One GEMM per projection instead of one per sequence is the largest CPU
speed win; attention stays a per-row loop. Rows must carry ≥ 1 token or
last-token indexing points at the previous sequence, so `ForwardBatch` rejects
zero-length rows.

## ADR-7: Chunked online-softmax attention

**Decision.** Walk keys in chunks, accumulating the softmax with a running max
and rescaled accumulator: FlashAttention algebra without the fusion.

**Why.** Peak memory is `q_len × chunk`, independent of context. Time is
O(context) per layer: 0.036 / 0.96 / 3.65 / 7.74 ms at 64 / 1k / 4k / 8k tokens
— ~232 ms per token over 30 layers at 8k, about 10x a short-context step
(`bench/diagnostics/attention_cost.py`). Matches naive softmax within `2e-4`.

**Cost.** Long context is memory-cheap and latency-expensive: 8k is possible,
not fast.

## ADR-8: Decide QKV-bias presence from the checkpoint, not config.json

**Decision.** Fuse QKV biases when the checkpoint has them, require all three if
any one is present, and ignore the config flag.

**Why.** Qwen2.5-0.5B ships all three on all 24 layers while its `config.json`
omits `attention_bias` (an HF `Qwen2Config` class default); a config-driven
loader dropped all 72 tensors and produced fluent gibberish with plausible
statistics.

## ADR-9: Windowed, LRU-ish prefix-cache eviction

**Decision.** Insertion-ordered dict of hash → block; on allocation pressure,
evict the oldest entry with refcount exactly 1 (cache-only).

**Why.** Live sequences are never stolen from, and a full cache raises
`OutOfMemory` so the scheduler preempts instead of stalling.

**Cost.** Not true LRU; a per-block counter did not pay for itself.

## ADR-10: Choose BLAS thread count per inference phase

**Decision.** Per forward pass: decode-sized batches use `blas_threads` (default
2), prefill (≥ `blas_prefill_min_tokens`, default 128 new tokens) uses
`prefill_blas_threads` (default `min(cpu_count, 8)`); switching only on phase
changes.

**Why.** At 12 threads each `(4,576)@(576,1536)` decode product took 2.37 ms
instead of 0.29 ms; measured 8.3x faster per call at 4 rows and ~2x end-to-end
decode. Paired A/B against fixed-2: 1024-token TTFT 3,984 → 3,411 ms (-14%),
256-token neutral (671 → 679 ms), decode unchanged (31.5 → 32.0 tok/s). Twelve
prefill threads is *worse* than eight here (3,494 ms), hence the cap at 8.

**Cost.** Switch-tracking state and a knob to re-tune per machine.

## ADR-11: Ship a hand-written byte-level BPE rather than depend on `tokenizers`

**Decision.** Parse `tokenizer.json`, apply the byte↔unicode table, respect merge
ranks, handle added/special tokens, render ChatML, and stream-detokenize without
splitting UTF-8.

**Why.** On a committed 464-text fixture: SmolLM2-Instruct 464/464
byte-identical, Qwen2.5-Instruct 460/464 — four misses, all non-ASCII numerics
(`½`/`⅓`) from the documented `\p{N} ≈ \d` approximation — enforced in CI via
`make parity`.

**Cost.** Slower than Rust; a per-pretoken LRU keeps 1k-character prompts in low
milliseconds.

## ADR-12: Sample from a bounded candidate set, with an exactness fallback

**Decision.** Global softmax, top `_CANDIDATE_LIMIT = 512` by `argpartition`,
inverse-CDF draw by `searchsorted`; full-vocabulary fallback when the top-p
nucleus reaches the candidate edge.

**Why.** On real SmolLM2 logits, median of 20 draws
(`bench/diagnostics/sampler_cost.py`): `top_p=0.95` 0.31–0.33 versus 1.62–1.65 ms
(5.0–5.3x), `top_k=50` 0.32 versus 1.26 ms (3.9x), greedy 0.017 versus 0.005 ms
— ~1.3% of a 24 ms decode step. The path is exact: the normaliser is global, so
min-p and top-p decide identically and top-k renormalises like the reference.

## ADR-13: Fail loudly under impossible conditions

**Decision.** Every "cannot happen" path raises or fails the request with an
actionable message: an oversized prompt names the flags to raise, `n > 1` says to
split requests, a zero-length row raises, scheduler inconsistency fails one
request.

**Why.** A hanging server is worse than an erroring one, and one request's
problem never takes down the engine. Errors are API: OpenAI-shaped
`{"error": {...}}` with a `type` and a message naming the parameter.

## ADR-14: Dispatch GEMV vs GEMM by measured crossover, and re-measure it

**Decision.** Force one GEMV per row, then one GEMM, measure both (median of 7
runs) and set `_GEMV_ROW_THRESHOLD = 4` in `nanoinfer/nn/ops.py`.

**Why.** Forced-path decode (SmolLM2-135M, ms/step): GEMV wins 1.45x at 2 rows,
1.18x at 3, ties at 4, loses from 6 up (137 versus 84 ms at 8 rows). Threshold 8
sent 8-concurrent decode down the 1.63x-slower path; a paired A/B moved
8-concurrent throughput 59.4 → 86.8 tok/s and the serial-vs-batched win
1.64x → 2.40x, with the standalone sweep at 89.7 tok/s for threshold 4.

**Cost.** A machine-specific constant that must be re-measured, not assumed.

## ADR-15: Shed load at admission (429 + Retry-After) instead of queueing forever

**Decision.** Three layers. A bounded waiting queue (`max_waiting_requests`,
default 64) rejects with `EngineOverloaded` → **429 + `Retry-After`**; a bounded
estimated wait (`max_queue_wait_s`, default 30 s) → 429; post-admission capacity
failures become retryable (`error_type="server_overloaded"` → **503 +
`Retry-After`**). Rejections are counted by reason and alerted via
`deploy/prometheus/nanoinfer-alerts.yml`.

**Why.** On an undersized server (8 KV blocks, 4 req/s for 8 s) the bounded queue
shed 6 of 24 requests and roughly halved kept-request waits: p95 latency
6,392 → 4,089 ms, TTFT p95 4,504 → 1,926 ms; unbounded accepted all 24 and was
worse on every latency metric (`bench/results/loadtest_*.json`).

**Cost.** A client that would have been served gets a 429; the bound is global.

## ADR-16: Ship an int8 weight-only reference, but claim no CPU speedup

**Decision.** Per-output-channel symmetric int8 as a reference module
(`nanoinfer/quantization.py`), measured on SmolLM2-135M, not an engine mode.

**Why.** Storage 537.9 MB fp32 → 135.3 MB int8 + scales = 3.98x smaller for
matmul tensors (embedding and 1-D norms excluded); weight relative error 0.90%,
cross-entropy 1.9744 → 1.9789 (+0.0045, +0.23%), greedy agreement 21/32. CPU
speed 1.001x / 0.996x / 1.010x — no win: dequantized weights are fp32, so both
paths run the same BLAS GEMM. A naive Triton W8A16 kernel on a T4 is correct
(12/12, worst error 2.3e-5) with 3.97x smaller weights but 0.11–0.60x cuBLAS
fp32: rows 1–8 pad to a 16-row MMA tile and Turing has no TF32 or mixed int8
tensor-core path. An fp16 tensor-core variant was correct (15/15) but
0.09–0.60x fp32 and 0.13–0.24x cuBLAS fp16
(`bench/external/gpu-experiments.md`).

**Cost.** Not production: no per-group scales, activation quantization,
calibration.

## ADR-17: Fuse the FFN gate/up projections at load time

**Decision.** Stack `gate`/`up` into one `(2*intermediate, hidden)` tensor at
load (`ffn.gate_up.weight`); `fuse_mlp` defaults True, `--no-fuse-mlp` opts out.

**Why.** The FFN holds two-thirds of the parameters and a decode step issues ~210
BLAS calls, 60 of them gate/up pairs across 30 layers. Paired A/B (5 repetitions,
cold cache): single-stream decode +5.4% median (ratios 1.01–1.52x), 8-request
batching +7.9% (0.98–1.14x); TTFT unchanged. Outputs are byte-identical across
layouts (`bench/results/mlp_fusion.csv`).

**Cost.** The layout differs from HF's, so `ffn.gate.weight` needs
`fuse_mlp=False`.
