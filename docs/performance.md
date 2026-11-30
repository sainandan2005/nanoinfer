# Performance

All numbers below were produced by `bench/run_sweep.py` on the machine described
under *Environment*. Every figure is reproducible with one command, and the raw
CSV is committed next to it. Numbers are medians of repeated runs, because this
development machine is a shared VM where a single run of the same configuration
varied by up to 40%.

**Read this first:** these are **CPU-only, pure-NumPy** figures for a 135M model.
They are not comparable to vLLM on a GPU, and they are not intended to be. What
they demonstrate is the *serving behaviour* — batching, prefill scaling, prefix
caching, KV pressure — with every layer of the stack visible and measured.

## Environment

| | |
|---|---|
| CPU | Intel64 Family 6 Model 186, 12 threads |
| RAM budget used | ~0.5 GiB weights (fp32) + 0.72 GiB KV pool |
| OS / Python | Windows 10 26300 / CPython 3.11.9 |
| NumPy | 2.4.6 (OpenBLAS 0.3.31, 2 threads) |
| Model | SmolLM2-135M-Instruct, 30 layers, 9 query / 3 KV heads, head_dim 64, 49k vocab |
| Weights | 538 MB fp32 (widened from the bf16 checkpoint) |
| KV pool | 1024 blocks × 16 tokens = 754 MB fp32 |

## Headline results

| Metric | Value |
|---|---|
| Single-stream decode | **32.5 tok/s**, ITL 29 ms |
| 16 concurrent sequences | **73.6 tok/s** aggregate (2.3x), ITL 183 ms |
| 8 requests: serial vs continuous batching | 11.14 s → 6.77 s = **1.65x** |
| Time to first token, 16-token prompt | **77 ms** |
| Prefill throughput | 110–220 tokens/s |
| Prefix caching, 8 requests sharing a 512-token prompt | TTFT 18.0 s → 0.97 s = **18.6x** |

![Throughput vs concurrency](../bench/plots/throughput_vs_concurrency.svg)

![Serial vs continuous batching](../bench/plots/serial_vs_batched.svg)

## Throughput vs concurrency

| Concurrent | Throughput (tok/s) | TTFT (ms) | ITL (ms) | Wall (s) |
|---:|---:|---:|---:|---:|
| 1 | 32.5 | 77 | 29 | 0.99 |
| 2 | 28.1 | 212 | 67 | 2.28 |
| 4 | 33.5 | 365 | 112 | 3.82 |
| 8 | 38.4 | 589 | 196 | 6.67 |
| 16 | **73.6** | 1270 | 183 | 6.96 |

Two things in that table need explaining rather than hiding, because they are the
most interesting result in the project.

**Why is concurrency 2 slower than concurrency 1?** Because at small batch sizes
this engine deliberately stops using GEMM. A decode step issues ~210 small matrix
products. For one row, NumPy's GEMV path reads the weights once and runs at
~19 GB/s; for two rows, a single GEMM is *slower* than two GEMVs (0.394 ms vs
0.150 ms for `(2,576)@(576,1536)`), so `linear()` dispatches per-row GEMV below
8 rows. That path re-reads the weights once per row, so two rows cost almost
exactly twice one row — aggregate throughput gains only arrive once a single GEMM
can serve all rows, which is why the curve jumps at 16.

**Why is the gain only 2.3x at 16 concurrent, when GPUs get 10-20x?** Because on
CPU, decode is bound by *reading the 538 MB of weights*, and a GEMM only amortises
that read once per step. The per-step cost is roughly
`weights_bytes / bandwidth + rows × arithmetic`. A GPU hides this with thousands of
cores and 10x the bandwidth; a 12-thread CPU with a NumPy GEMM running at
~10-30 GFLOPS cannot. Batching is still the right answer — it is what takes 23
tok/s to 38 tok/s on identical work — but the ceiling is hardware.

Whole-model decode cost per step, measured in isolation (`bench/diagnostics/profile.py`, same
machine), shows the crossover and the limit:

| Batch | GEMV loop (ms) | Single GEMM (ms) | Winner |
|---:|---:|---:|---|
| 1 | 26.8 | 26.6 | — |
| 2 | 47.8 | 83.8 | GEMV |
| 4 | 103.6 | 135.4 | GEMV |
| 8 | 130.5 | 143.1 | GEMV |
| 12 | 199.8 | 174.4 | GEMM |
| 32 | 285.4 | 260.9 | GEMM |

That table is why `nanoinfer/nn/ops.py` has a `_GEMV_ROW_THRESHOLD = 8`.

## Prefill and TTFT

![TTFT vs prompt length](../bench/plots/ttft_vs_prompt_length.svg)

| Prompt tokens | TTFT (ms) | Prefill (tok/s) |
|---:|---:|---:|
| 16 | 143 | 112 |
| 64 | 348 | 184 |
| 256 | 1258 | 204 |
| 1024 | 6411 | 160 |

TTFT grows linearly with prompt length, which is what it should do: prefill is
`O(prompt_tokens)` work producing one token. The throughput *rate* is roughly
constant (110–220 tok/s), so the apparent decline in tokens/s at 1024 is the
fixed per-step overhead (30 layers × ~7 matmuls, each with BLAS overhead) being
amortised differently.

A 1024-token prompt taking 6.4 s is the honest cost of a NumPy engine on 12
threads. On GPU this same prefill is ~20 ms. This is exactly the gap the project
is honest about, and exactly why chunked prefill matters: without it, those 6.4 s
would block every other decode in the queue.

## Prefix caching

![Prefix caching](../bench/plots/prefix_cache.svg)

| | TTFT (ms) | Throughput (tok/s) | Wall (s) |
|---|---:|---:|---:|
| cache disabled | 18038 | 5.8 | 22.2 |
| cache enabled | **970** | 24.9 | 5.1 |

Eight requests sharing an identical 512-token preamble. With the cache on, the
first request computes the preamble and the other seven adopt its blocks, so
7 × 496 ≈ 3.5k prefill tokens are skipped. This is the single largest serving win
in the project, and it is why the block hash chains the parent block's hash
(see ADR-3): content-only hashing would let different prefixes share a suffix and
corrupt attention.

## Sampling: the part that is not the model

Sampling one token from a 49,152-way distribution was the second-largest cost in a
non-greedy request, and it is pure overhead: the model has already produced the
logits. Measured on real SmolLM2 logits:

| Configuration | Before | After | |
|---|---:|---:|---:|
| greedy (`temperature=0`) | 0.029 ms | 0.029 ms | unchanged |
| `temperature=1.0`, no truncation | 0.644 ms | 0.644 ms | unchanged |
| `temperature=0.7, top_p=0.95` | 2.713 ms | **0.565 ms** | 4.8x |
| `temperature=0.9, top_p=0.95` | 2.994 ms | **0.546 ms** | 5.5x |
| `temperature=1.0, top_k=50` | 1.141 ms | 0.634 ms | 1.8x |

Where the time went: `argsort` over 49,152 probabilities (1.2 ms), `rng.choice(p=...)`
(0.35 ms), and a full softmax (0.14 ms). The replacement uses `argpartition` to take the
top 512 (0.07 ms), sorts only those, and draws by inverse-CDF with `searchsorted`
(0.02 ms). The nucleus has to fit inside the candidate set for this to be exact — on
real logits it is 1–3 tokens — and when it does not, the sampler falls back to the
full-vocabulary path, so the distribution is never approximated (ADR-12).

This matters because it is ~10% of a decode step: at batch 8 the sampler runs eight
times per step, i.e. ~24 ms of a ~220 ms step before the change.

## Where the time goes (decode, single stream)

Per forward pass of 30 layers, from a phase-level profile:

| Phase | Share |
|---|---|
| `ffn.gate` + `ffn.up` (2 × 576×1536) | ~34% |
| `ffn.down` | ~18% |
| `qkv` (576×960) | ~13% |
| `lm_head` (576×49k) | ~11% |
| attention (GQA, chunked softmax) | ~6% |
| norms, RoPE, o_proj, cache write | remainder |

The MLP dominates because it holds two-thirds of the parameters. Attention is
cheap at short context because the KV cache is small: 45 KiB per token across 30
layers (3 KV heads × 64 dims × 2 × 4 bytes × 30).

## BLAS threading: a 2-7x measurement, not a guess

The default OpenBLAS thread count on this machine equals the CPU count (12), and
that is pathological for small GEMMs:

| BLAS threads | (4,576)@(576,1536) | (32,576)@(576,1536) | End-to-end, 48 tokens |
|---:|---:|---:|---:|
| 1 | 0.47 ms | 0.90 ms | 30.7 tok/s, TTFT 199 ms |
| 2 | 0.34 ms | 0.83 ms | **37.2 tok/s, TTFT 152 ms** |
| 6 | — | 0.67 ms | 30.7 tok/s, TTFT 178 ms |
| 12 | **3.81 ms** | **4.95 ms** | 15.9 tok/s, TTFT 1246 ms |

Twelve threads made each small GEMM 4-8x slower by adding barriers that a few
hundred FLOPs cannot amortise; with 210 such calls per decode step, that turned
into 2.3x worse throughput and 8x worse TTFT. `nanoinfer/blas.py` caps threads and
the engine enters the limiter for its lifetime.

The general lesson — for CPU inference, the *request batch* is the unit of
parallelism, and per-call BLAS fan-out mostly adds synchronisation — is the sort
of thing that only shows up when you measure rather than assume.

## Second model: Qwen2.5-0.5B

The engine is model-agnostic, so the same sweep runs on a very different
architecture: 494M params, **7:1 GQA** (14 query / 2 KV heads), **QKV bias**,
152k vocabulary, 32k context. Raw CSV in `bench/results-qwen/`.

| Concurrent | Throughput (tok/s) | TTFT (ms) | ITL (ms) |
|---:|---:|---:|---:|
| 1 | 7.6 | 367 | 121 |
| 2 | 8.4 | 617 | 222 |
| 4 | 9.3 | 1137 | 402 |
| 8 | 10.0 | 2039 | 746 |
| 16 | **24.3** | 3464 | 535 |

| | SmolLM2-135M | Qwen2.5-0.5B | ratio |
|---|---:|---:|---:|
| Params (fp32 weights) | 135M (538 MB) | 494M (1885 MB) | 3.6x |
| Single-stream decode | 32.5 tok/s | 7.6 tok/s | 4.3x slower |
| Prefill throughput | 110–220 tok/s | 36–75 tok/s | ~3x slower |
| Prefix-cache TTFT win | 18.6x | 21.3x | similar |

Two observations that justify the engine's design:

* **Decode scales with weight bytes, not parameter count.** 3.6x the weights gives
  4.3x slower decode: Qwen is slightly *worse* than linear because its 152k-vocab
  output head (`896 × 151936` = 136M params, 545 MB) is read every step for a
  single token.
* **The 8 → 16 concurrency jump appears on both models** (9 → 24 tok/s here,
  38 → 74 on SmolLM2). That is the GEMV/GEMM dispatch crossover described under
  *Throughput vs concurrency*: below 8 rows the engine re-reads weights per row, so
  batching only starts paying when one GEMM serves the whole batch.

Serial vs batched on Qwen: 24.20 s → 19.78 s (1.22x) for 8 requests × 24 tokens —
smaller than SmolLM2's 1.65x, because per-token work here is dominated by streaming
1.9 GB of weights rather than by per-row compute.

## What this does not do

Stated plainly, because a reviewer will find out anyway:

* **No quantization.** Weights are fp32 because CPU BLAS only vectorises fp32/fp64
  matmuls. Int8 weight-only quantization would cut decode traffic ~4x and is the
  single biggest available speedup; NumPy lacks a fast int8 GEMM, so it would need
  a C kernel (or a different backend).
* **No SIMD kernels.** Everything goes through NumPy/OpenBLAS. A hand-written AVX2
  GEMV for the decode path would plausibly double throughput.
* **No GPU path.** Designed for it (see *What changes on a GPU* in
  [architecture.md](architecture.md)) but not implemented.
* **fp32 attention at long context.** Paged attention gathers through the block
  table; on CPU that gather is a real copy, which is why 8k contexts are served but
  not fast.
* **No continuous-batching benchmark against a reference implementation.** The
  serial-vs-batched comparison is against this engine with `max_num_seqs=1`, which
  isolates batching from implementation quality.

## Reproducing

```bash
pip install -e ".[dev]"
python -m nanoinfer.cli download smollm2-135m --out models
python bench/run_sweep.py --model-dir models/smollm2-135m --repeat 3   # writes CSV + SVG
```

The benchmark drives the engine directly (no HTTP), so the numbers measure the
runtime rather than FastAPI.
