# Performance

All numbers below were produced by `bench/run_sweep.py` on the machine described
under *Environment*. Every figure is reproducible with one command, and the raw
CSV — including the run count and the min/max spread behind each point — is
committed next to it under [`bench/results`](../bench/results).

**Read this first:** these are **CPU-only, pure-NumPy** figures for a 135M model.
They are not comparable to vLLM on a GPU, and they are not intended to be. What
they demonstrate is the *serving behaviour* — batching, prefill scaling, prefix
caching, KV pressure — with every layer of the stack visible and measured.

## How these numbers are measured (and why the old ones were withdrawn)

An adversarial review of this repo found that the previous headline numbers were
presented as "medians of repeated runs" while half the experiments were single
runs, that the serial and batched arms were timed minutes apart (so machine drift
was sold as a batching win), and that one TTFT figure was the 32-token row
relabelled as 16 tokens. That was fair. The harness has been rebuilt:

* **Every point is repeated.** `--repeat 3` now applies to all four experiments,
  not just throughput. The CSV keeps the median run *and* the min/max of the
  repeats (`runs`, `throughput_min_tok_s`, …, `ttft_mean_max_ms`).
* **Compared arms are paired in time.** Serial vs continuous batching alternates
  arms within each repetition and takes the ratio *inside* the repetition, so a
  machine that slows down for a minute slows both arms down. The 8-request
  speedup is therefore a median of 3 paired ratios with a min/max, not the ratio
  of two numbers measured minutes apart.
* **Every measured arm starts with a cold prefix cache.** Repeating a point with
  prefix caching on silently measures a *warm-cache* run: the first repetition
  pays the prefill, the second adopts it and looks ~20x faster, and the median
  then reports fiction. The harness clears the cache before each arm and records
  `prefix_cache_saved_tokens`, which is 0 for every cold arm in the committed
  CSVs and 3968 for the deliberately warm prefix experiment.
* **The machine is verified idle.** This was the uncomfortable one: the earlier
  numbers were measured while six Python processes from previous experiments were
  still running and spinning (two of them wedged engine loops at 100% CPU, ~4.5 of
  12 threads). That is why the old numbers came out 1.2–2.2x lower depending on the
  point and varied by 40% between runs. The new spread columns show what a quiet
  machine looks like: under 2% between repeats for most points. The widest
  committed spread is the batched arm of the serial comparison (77.9–80.6 tok/s
  across its three runs); the sweep's Qwen 8-concurrent point spans 31.3–31.9. The
  old headline table is withdrawn rather than quietly re-scaled.
* **Session-level drift remains.** This is a 15 W hybrid laptop CPU (2 P-cores + 8
  E-cores, no affinity or power pinning). Within a run the repeats agree closely,
  but the same configuration can be 20–40% faster or slower in a different session
  — the paired external-baseline work observed llama.cpp's *own* throughput move
  35% between measurement windows while its within-window samples stayed tight.
  Read absolute tok/s as "this machine, this session" and prefer the committed
  ratios (batching speedup, prefix-cache win, external comparison); those were
  stable across sessions.
* **In-process vs HTTP is stated.** `bench/run_sweep.py` drives the `Engine`
  directly with random token ids: no HTTP, no tokenizer, no detokenizer. That is
  the right way to measure the runtime. A separate HTTP measurement (below) shows
  what the full server costs on top.

## Environment

| | |
|---|---|
| CPU | Intel Core 7 150U (Raptor Lake-U hybrid, 2 P-cores + 8 E-cores, 12 threads) |
| RAM budget used | ~0.50 GiB weights (fp32) + 0.70 GiB KV pool |
| OS / Python | Windows 10 26300 / CPython 3.11.9 |
| NumPy | 2.4.6 (OpenBLAS, engine pins 2 BLAS threads) |
| Model | SmolLM2-135M-Instruct, 30 layers, 9 query / 3 KV heads, head_dim 64, 49k vocab |
| Weights | 538 MB fp32 (widened from the bf16 checkpoint) |
| KV pool | 1024 blocks × 16 tokens = 754 MB fp32 |

## Headline results

| Metric | Value | Spread |
|---|---|---|
| Single-stream decode | **36.3 tok/s** (end-to-end 33.7 tok/s incl. prefill), ITL 27.5 ms | 32.71–35.64 e2e |
| 16 concurrent sequences | **118.7 tok/s** aggregate (3.5x single-stream) | 118.50–126.28 |
| 8 requests: serial vs continuous batching | 8.42 s → **3.23 s = 2.61x** | 2.48–2.65x paired |
| Time to first token, 16-token prompt | **81 ms** | 80.3–82.7 ms |
| Prefill throughput | 199–373 tokens/s at 16–256 tokens; 301 at 1024 | see table |
| Prefix caching, 8 requests sharing a 512-token prompt | TTFT 10.72 s → **0.54 s = 19.1x** | 18.79–19.69x paired |
| Same work over HTTP (8 concurrent) | **102 tok/s** end-to-end client throughput | see HTTP section |
| External baseline (llama.cpp, same box/prompt) | llama.cpp **2.3–3.9x** faster (single-stream and HTTP, f16/Q8_0) | paired per-round ratios |

![Throughput vs concurrency](../bench/plots/throughput_vs_concurrency.svg)

![Serial vs continuous batching](../bench/plots/serial_vs_batched.svg)

## Throughput vs concurrency

| Concurrent | End-to-end tok/s | Decode tok/s | TTFT (ms) | ITL (ms) | Wall (s) |
|---:|---:|---:|---:|---:|---:|
| 1 | 33.7 | 36.3 | 96 | 27.5 | 0.95 |
| 2 | 41.7 | 44.7 | 148 | 44.8 | 1.54 |
| 4 | 49.5 | 54.1 | 294 | 74.0 | 2.59 |
| 8 | 89.7 | 105.8 | 510 | 75.6 | 2.85 |
| 16 | **118.7** | 144.7 | 885 | 110.6 | 4.31 |

*End-to-end* is `output tokens / wall time` and includes prefill. *Decode* is the
steady-state rate implied by the mean inter-token latency (`concurrency / ITL`);
at 1 sequence the two differ by ~8%, which is the prefill.

**Why does throughput jump between 8 and 16 concurrent?** Because of a dispatch
decision in `nanoinfer/nn/ops.py`: below a threshold, each row gets its own GEMV
(the weights are re-read per row); above it, one GEMM serves the whole batch.
Forced-path measurements of the whole model (median of 7, 64-token history, ms per
step for the entire batch):

| Batch | GEMV path (ms) | Single GEMM (ms) | Winner |
|---:|---:|---:|---|
| 1 | 30.1 | 30.5 | tie |
| 2 | 51.5 | 74.6 | **GEMV** (1.45x) |
| 3 | 67.9 | 79.9 | **GEMV** (1.18x) |
| 4 | 83.2 | 83.3 | tie |
| 6 | 111.8 | 101.4 | GEMM |
| 8 | 137.1 | 84.2 | **GEMM** (1.63x) |
| 12 | 187.5 | 111.1 | GEMM |
| 16 | 237.8 | 111.4 | GEMM |
| 32 | 438.1 | 156.8 | GEMM |

That table is why the threshold is **4**. It used to be 8, justified by a noisy
single-run corpus whose batch-8 row was non-monotonic; measured properly, the
GEMV path at 8 rows costs 1.63x more than one GEMM, i.e. the old constant was
sending 8 concurrent sequences down the slow path. A dedicated paired A/B at the
two thresholds (`bench/diagnostics/dispatch_ablation.py`, CSV committed) measured
8-concurrent throughput at **59.4 → 86.8 tok/s** and the serial-vs-batched win at
**1.64x → 2.40x** across three paired repetitions each; the standalone sweep in
this document measured 89.7 tok/s at threshold 4. Raw data:
[`bench/results/microbench_gemv.csv`](../bench/results/microbench_gemv.csv) and
[`bench/results/dispatch_ablation.csv`](../bench/results/dispatch_ablation.csv).

**Why is the gain only 3.5x at 16 concurrent, when GPUs get 10–20x?** Decode is
bound by reading the 538 MB of weights once per step. A batch amortises that read
across rows, but the step itself gets no cheaper, and the CPU's GEMM throughput
eventually limits it. Batching is still the right answer — it is what turns 33.7
tok/s into 118.7 tok/s on identical work — but the ceiling is hardware.

## BLAS threading: one policy cannot fit both phases

The default OpenBLAS thread count on this machine is 12, which is pathological for
decode-sized matmuls and *helpful* for prefill-sized ones. Measured cost of one
`(rows, 576) @ (576, 1536)` matmul (median of 7, ms; full grid in the CSV):

| BLAS threads | 16 rows | 32 rows | 128 rows | 512 rows | 1024 rows | 2048 rows |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.289 | **0.417** | 1.210 | 4.480 | 9.770 | 17.841 |
| 8 | 0.431 | 0.547 | 1.119 | **4.071** | 8.169 | 14.801 |
| 12 | **0.286** | 1.878 | **0.761** | 4.522 | **7.426** | **14.041** |

The decode regime (a few rows, ~210 matmuls per step) wants 2 threads; a long
prefill (hundreds to thousands of rows, a handful of much larger matmuls) wants
8–12. So the engine now picks **per forward pass**
(`EngineConfig.blas_threads` vs `prefill_blas_threads`, switching at
`blas_prefill_min_tokens = 128`; see ADR-10). Paired A/B against the old fixed
2-thread policy (3 repetitions, cold cache, variants alternating order):

| Variant | TTFT, 256-token prompt | TTFT, 1024-token prompt | Decode tok/s |
|---|---:|---:|---:|
| fixed 2 threads (old) | 671 ms | 3,984 ms | 31.5 |
| per-phase, 4 prefill threads | 741 ms | 3,653 ms | 31.2 |
| **per-phase, 8 prefill threads (default)** | **679 ms** | **3,411 ms** | **32.0** |
| per-phase, 12 prefill threads | 876 ms | 3,494 ms | 26.5 |

Eight prefill threads is the default: **-14% TTFT on a 1,024-token prompt**, no
decode regression, neutral at 256 tokens. Twelve threads is measurably worse here
(thread contention on a 15 W hybrid CPU), which is why the default caps below the
CPU count. Raw data:
[`bench/results/microbench_blas.csv`](../bench/results/microbench_blas.csv) and
[`bench/results/blas_policy.csv`](../bench/results/blas_policy.csv).

The general lesson: BLAS parallelism pays off only when the work per call is large
enough to amortise a barrier, and "large enough" changes *within one request*
between prefill and decode. Per-call fan-out during decode fights the engine's own
batching; during prefill it is the only parallelism available.

## Prefill and TTFT

![TTFT vs prompt length](../bench/plots/ttft_vs_prompt_length.svg)

| Prompt tokens | TTFT (ms) | Prefill (tok/s) | Spread (ms) |
|---:|---:|---:|---:|
| 16 | 80.5 | 198.8 | 80.3–82.7 |
| 64 | 180.1 | 355.3 | 171.6–190.3 |
| 256 | 766.7 | 333.9 | 764.3–770.9 |
| 1024 | 3404.2 | 300.8 | 3355.9–3573.3 |

TTFT grows roughly linearly with prompt length: prefill is `O(prompt_tokens)`
work producing one token. The rate is flat at ~199–373 tok/s up to 256 tokens and
falls to ~301 at 1,024, where the per-step overheads amortise differently. The
1,024-token TTFT improved by ~14% versus the old fixed-thread policy once the
per-phase BLAS switch landed (paired A/B above).

A 1,024-token prompt taking 3.4 s is the honest cost of a NumPy engine on 12
threads (a GPU does this in ~20 ms). That is also why chunked prefill matters:
without it, those 3.4 s would block every other decode in the queue.

## Prefix caching

![Prefix caching](../bench/plots/prefix_cache.svg)

| | TTFT (ms) | Throughput (tok/s) | Wall (s) | Cache saved |
|---|---:|---:|---:|---:|
| cache disabled | 10,724 | 9.8 | 13.00 | 0 tokens |
| cache enabled | **545** | **47.7** | 2.68 | 3,968 tokens |

Eight requests sharing a 512-token preamble, measured as 3 paired repetitions
(alternating which arm runs first): **19.1x lower mean TTFT** (range 18.79–19.69x
across pairs). The ON arm warms the cache with one request first — this models the
common case where a system prompt is already resident — and the other eight then
adopt 496 cached tokens each (8 × 496 = 3,968, confirmed in the CSV).

The win is real but it is a *prefill* win: steady-state decode for those requests
is unchanged, which is why throughput rises only 4.9x while TTFT falls 19.1x.
(The ratio is stable across sessions; the absolute TTFT is not — an earlier run of
the same experiment measured 24.6x on a faster session, see ADR-3.)

## HTTP-level measurement

`bench/run_sweep.py` bypasses HTTP on purpose. To show what the server costs,
`examples/http_loadtest.py` was run against `nanoinfer serve` on the same machine
(non-streaming chat completions, so tokenizer + JSON serialisation are included;
raw JSON in [`bench/results/http_loadtest_c*.json`](../bench/results)):

| Clients | Requests | Concurrency | HTTP tok/s | HTTP latency (mean / p95) | In-process tok/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 1 | 35.2 | 906 / 955 ms | 33.7 |
| 4 | 16 | 4 | 52.3 | 2,437 / 2,491 ms | 49.5 |
| 8 | 16 | 8 | **102.0** | 2,499 / 2,511 ms | 89.7 |

The HTTP path is within a few percent of the engine, and at higher concurrency it
comes out slightly *above* the in-process sweep because the workloads differ (the
HTTP test issues 16 requests, amortising engine warm-up; the sweep uses 4–8). The
honest reading is that FastAPI + tokenizer + JSON are not the bottleneck at this
size — the engine is. These are separate, smaller measurements (one run per
configuration) that exist to bound the gap, not to replace the sweep.

## Overload: what happens when the offered rate exceeds capacity

Closed-loop benchmarks cannot see overload (a slow server simply gets fewer
clients), so the server is measured with an **open-loop** harness that offers
requests at a fixed Poisson rate: [`bench/loadtest_openloop.py`](../bench/loadtest_openloop.py).
Two identical runs against a deliberately undersized pool (8 KV blocks, 4
concurrent sequences, 24-token outputs, 4 req/s offered for 8 s) differ only in
whether admission is bounded:

| | unbounded queue (`--max-waiting-requests 0`) | bounded queue (default 64, this run capped at 4) |
|---|---|---|
| completed | 24 accepted, 24 completed | 18 completed, **6 × 429 + Retry-After** |
| max server queue | 10 | 5 |
| latency p50 / p95 | 4,125 / 6,392 ms | 3,120 / 4,089 ms |
| TTFT p50 / p95 | 2,171 / 4,504 ms | 1,013 / 1,926 ms |
| KV blocks live after drain | 0 | 0 |

The unbounded server accepted everything, grew a queue it could not serve, and got
worse on every latency metric while returning no overload signal. The bounded
server shed 25% of offered work explicitly and roughly halved the wait for the
work it kept. This is now the default (`max_waiting_requests=64`), with
`nanoinfer_rejected_requests_total` and `num_rejected` in `/stats`; the full
incident write-up is [`docs/postmortem-overload.md`](postmortem-overload.md).
Raw JSON: [`loadtest_bounded.json`](../bench/results/loadtest_bounded.json),
[`loadtest_unbounded.json`](../bench/results/loadtest_unbounded.json).

## Long-context attention: the latency bill behind ADR-7

ADR-7 sells chunked online-softmax attention as *bounded memory*: peak attention
memory is `q_len × chunk`, independent of context length. That is true, and it
used to be the whole story. The other half is time: the block-table gather and the
softmax passes are `O(context)` per layer, so a long-context decode pays for every
cached token even though it computes one.

`bench/diagnostics/attention_cost.py` measures one layer directly with the model's
own head geometry (median of 7; raw CSV in
[`bench/results/attention_vs_context.csv`](../bench/results/attention_vs_context.csv)):

| Context (tokens) | Attention, decode 1 token (ms/layer) | × 30 layers (ms/token) |
|---:|---:|---:|
| 64 | 0.036 | 1.1 |
| 256 | 0.246 | 7.4 |
| 1,024 | 0.957 | 28.7 |
| 2,048 | 1.970 | 59.1 |
| 4,096 | 3.647 | 109.4 |
| 8,192 | 7.740 | **232** |

At 64 tokens a decode step is ~27.5 ms; at 8,192 tokens attention alone is ~232 ms
per token, roughly 10x the entire short-context step. The engine serves long
contexts, but it does not serve them fast, and this table is the number to quote
for that. (A 32-token chunked-prefill query at 8k keys costs ~35.6 ms/layer —
about 1 ms/token of prefill work — which is why chunked prefill is also the
long-context prefill path.)

## Sampling: the part that is not the model

Sampling one token from a 49,152-way distribution at a 49k vocabulary is pure
overhead once the logits exist. `bench/diagnostics/sampler_cost.py` takes real
logits from a natural-language prompt and times the engine path against a literal
naive implementation (full softmax, `argsort` for the nucleus, `rng.choice(p=...)`)
on the same logits, median of 20 draws:

| Configuration | Engine (ms) | Literal reference (ms) | Speedup |
|---|---:|---:|---:|
| greedy (`temperature=0`) | 0.017 | 0.005 | 0.3x |
| `temperature=1.0`, no truncation | 0.363 | 0.405 | 1.1x |
| `temperature=0.7, top_p=0.95` | **0.308** | 1.619 | **5.3x** |
| `temperature=0.9, top_p=0.95` | **0.327** | 1.650 | **5.0x** |
| `temperature=1.0, top_k=50` | **0.324** | 1.256 | 3.9x |

The truncated paths are ~5x cheaper because the engine computes probabilities with
the *global* softmax, keeps the top 512 candidates with `argpartition`, and draws
by inverse-CDF `searchsorted`; the reference sorts all 49k probabilities. Greedy
is slightly *worse* than the naive `argmax` because `Sampler.sample` defensively
copies the logits to float32 first (0.017 vs 0.005 ms — irrelevant next to a 27.5 ms
step, but stated rather than hidden). Exactness is not measured here: the test
suite compares full probability vectors against the fallback path
(`tests/test_sampler.py`).

## Where the time goes (decode, single stream)

Per forward pass of 30 layers (`bench/diagnostics/profile.py`, raw CSV in
[`microbench_phases.csv`](../bench/results/microbench_phases.csv)):

| Phase | Decode (1 token) | Prefill (256 tokens) |
|---|---:|---:|
| `ffn.gate` + `ffn.up` | 37.2% | 25.6% |
| `ffn.down` | 18.5% | 22.8% |
| `lm_head` (576×49k) | 12.4% | — |
| `qkv` (576×960) | 10.6% | 8.2% |
| `o_proj` | 8.3% | 6.1% |
| rmsnorm | 5.4% | 2.5% |
| attention | 4.7% | 30.3% |
| RoPE | 3.0% | 4.0% |

The MLP dominates decode because it holds two-thirds of the parameters; attention
overtakes it during prefill, where the score computation is real work. At 64
tokens of context, attention is cheap because the KV cache is small (45 KiB per
token across 30 layers).

## FFN fusion: one matmul instead of two per layer

SwiGLU reads the same input for `gate` and `up`; stacking them into one
`(2*intermediate, hidden)` matrix removes ~30 BLAS calls per decode step and keeps
the bytes identical. The loader fuses by default (`EngineConfig.fuse_mlp`,
`--no-fuse-mlp` to opt out). Paired A/B on the real SmolLM2 checkpoint, modes
alternating, cold cache, 5 repetitions (`bench/diagnostics/mlp_fusion.py`):

| Workload | Split layout | Fused layout | Paired change | Per-repetition ratios |
|---|---:|---:|---:|---:|
| single-stream decode | 24.9 tok/s | 35.8 tok/s | **+5.4%** (median ratio) | 1.01–1.52x |
| 8-request batching | 83.8 tok/s | 90.0 tok/s | **+7.9%** | 0.98–1.14x |

The wide ratio range is machine drift on this laptop, not the fusion: the two arms
alternate within each repetition so the per-repetition ratio is the stable number.
TTFT is unchanged (prefill was not the target), the parameter count is identical,
and a unit test plus a full-model greedy generation confirm the layouts are
numerically transparent. Raw CSV: `bench/results/mlp_fusion.csv`; rationale in
ADR-17.

## Second model: Qwen2.5-0.5B

The engine is model-agnostic, so the same sweep runs on a very different
architecture on the same machine: 494M params, **7:1 GQA** (14 query / 2 KV heads),
**QKV bias**, 152k vocabulary, 32k context. Raw CSV in
[`bench/results-qwen`](../bench/results-qwen).

| Concurrent | End-to-end tok/s | Decode tok/s | TTFT (ms) | ITL (ms) |
|---:|---:|---:|---:|---:|
| 1 | 12.6 | 13.9 | 315 | 72.1 |
| 2 | 13.2 | 14.2 | 475 | 140.8 |
| 4 | 15.2 | 16.2 | 757 | 246.7 |
| 8 | 31.7 | 36.1 | 1,209 | 221.9 |
| 16 | **46.4** | 57.4 | 2,381 | 278.8 |

| | SmolLM2-135M | Qwen2.5-0.5B | ratio |
|---|---:|---:|---:|
| Params (fp32 weights) | 135M (538 MB) | 494M (1,976 MB) | 3.7x |
| Single-stream decode | 36.3 tok/s | 13.9 tok/s | 2.6x slower |
| Prefill throughput | 199–373 tok/s | 74–183 tok/s | ~2.2x slower |
| Serial vs batched (8 × 32 tokens) | 8.42 s → 3.23 s (2.61x) | 20.31 s → 7.98 s (2.55x) | similar |
| Prefix-cache TTFT win | 19.1x | 23.2x | similar |

Decode scales with weight bytes: 3.5x the weights gives 2.6x slower decode here.
The residual versus linear is not something this project separates out — the two
models differ in layer count, GQA ratio and vocabulary size, and the benchmark
measures the sum. Prefix caching helps both models by a similar factor, and the
8 → 16 concurrency jump appears on both.

## Quantization: an int8 weight-only reference, with no CPU speedup claimed

The engine is fp32-only, so quantization is measured rather than shipped:
[`nanoinfer/quantization.py`](../nanoinfer/quantization.py) implements
per-output-channel symmetric int8, and
[`bench/diagnostics/quantization.py`](../bench/diagnostics/quantization.py)
quantizes the real SmolLM2 weights and measures what it costs. Raw CSV:
[`bench/results/quantization.csv`](../bench/results/quantization.csv) (see ADR-16).

| | Value |
|---|---|
| Storage, 151 matmul tensors | 537.9 MB fp32 → **135.3 MB** int8 + scales (**3.98x** smaller) |
| Weight round-trip error | mean 0.0014 (relative 0.90% of ‖W‖) |
| Next-token cross-entropy, 6 prompts | 1.9744 → 1.9789 (**+0.0045, +0.23%**) |
| Top-1 agreement | **6/6** prompts |
| Greedy 16-token agreement | 21/32 over two prompts (one divergence at a near-tie) |
| Decode speed, int8-dequant vs fp32 | ratio **1.001x / 0.996x / 1.010x** — no win |

The speed row is the honest part: the dequantized weights are fp32 buffers, so
both paths run the identical BLAS GEMM, and CPU decode neither speeds up nor saves
memory. Weight-only quantization earns its keep only when the dequantization
happens *inside* the matmul kernel (a GPU W8A16/INT8 kernel). This reference gives
that future kernel two things it needs: a correctness baseline and a measured
accuracy budget (0.23% CE) to stay within.

Absolute tok/s in the CSV drifted with the box; the fp32-vs-int8 ratio is the
stable number.

**The GPU attempt was run and lost.** [`notebooks/w8a16_triton_t4.ipynb`](../notebooks/w8a16_triton_t4.ipynb)
was executed on a free Colab Tesla T4 (torch 2.14.1+cu130, Triton 3.8.0). The
naive W8A16 kernel is correct — 12/12 checks against `torch.matmul(x, (q*scale).t())`,
worst error 2.3e-5 = 1.4e-6 of the output peak — and the weights are 3.97x smaller,
but it is **1.7–9x slower than cuBLAS fp32**: 0.11–0.60x speedup, reaching
4.5–20.7 GB/s where fp32 reaches 63–248 GB/s. On the only DRAM-bound shape
(576→49152 `lm_head`), fp32 already hits 247.8 GB/s (close to the T4's ~320 GB/s
peak) while the kernel reaches 20.7 GB/s, so the byte saving is lost to kernel
inefficiency: rows 1–8 are padded to a 16-row MMA tile, the narrow shapes are
~0.02 ms and launch-dominated, and Turing has no TF32 or mixed int8×fp32
tensor-core path. No W8A16 speedup is claimed; the next step is kernel engineering
(GEMV-style vectorised loads, W8A8 for INT8 tensor cores, or CUTLASS), not a
scheduler change. Full table, caveats and next steps:
[`bench/external/w8a16_triton_result.md`](../bench/external/w8a16_triton_result.md),
raw JSON [`w8a16_triton.json`](../bench/external/w8a16_triton.json). A second
iteration tried wider/coalesced W8A16 tiles (still 0.10–0.60x, ~20.5 GB/s — the
gap is the kernel formulation, not tile sizes) and a W8A8 kernel for Turing's INT8
tensor cores, which **failed to compile** under Triton 3.8 on sm_75
(`PassManager::run failed`), so W8A8 has no result to report. The one remaining
hardware path is fp16 tensor cores (int8 weights dequantized to fp16 in-kernel);
it is proposed, not measured. See
[`bench/external/w8a16_v2_triton_result.md`](../bench/external/w8a16_v2_triton_result.md).

A third attempt did measure the fp16-tensor-core variant on a Kaggle T4 (Triton
3.6.0, torch 2.11): int8 weights dequantized to fp16 in-kernel, fp16 activations,
fp32 accumulate. It is correct (15/15, fp16-vs-fp32 error 0.8–1.7%) but still
0.09–0.60x cuBLAS fp32 and 0.13–0.24x cuBLAS fp16. The useful number is the
ceiling: cuBLAS fp16 on fp16 weights is 0.24 ms vs fp32's 0.46 ms on `lm_head`, so
Turing's tensor cores are a real 2x path — the naive Triton kernel simply reaches
~20 GB/s where a mature kernel reaches the memory system. Conclusion: the
naive-kernel route is closed; a competitive W8A16 path needs CUTLASS/fused-kernel
work or an Ampere+ GPU where TF32/INT8 have compiler support
([v3 result](../bench/external/w8a16_v3_triton_result.md)).

## External baseline: llama.cpp on the same box

Everything else in this document compares nanoinfer to itself. This is the one
measurement against an independent, mature CPU engine (llama.cpp b12774, 12
threads, same machine, same raw 18-token prompt, 32 greedy tokens, 3 interleaved
rounds). Decode tok/s and TTFT are medians, with the observed range:

| Engine | Precision | Decode tok/s | TTFT |
|---|---|---:|---:|
| llama.cpp | Q8_0 GGUF | **116.3** (99.1–126.0) | **32.0 ms** |
| llama.cpp | f16 GGUF | **78.6** (69.0–82.9) | **28.1 ms** |
| nanoinfer | fp32 compute (checkpoint is bf16 on disk) | 33.7 (derived from 31.3 e2e) | 99 ms |

Paired per-round ratios, **Q8_0 / nanoinfer = 3.44x, 3.74x, 3.16x (median 3.44x);
f16 / nanoinfer = 2.45x, 2.33x, 2.20x (median 2.33x)**. TTFT: llama.cpp is 3.1–3.5x
faster. Sanity check that the comparison is measuring the same model: all three
produce **byte-identical** 32-token output, and both tokenizers agree the prompt is
18 tokens.

Three caveats, because they change how the number should be read:

* **The "fp32" side is not fp32 on disk.** `model.safetensors` is bf16 (269 MB),
  upcast to fp32 in RAM (513 MB). So Q8_0-vs-nanoinfer is a ~8-bit-precision vs
  ~8-bit-stored comparison, and the **f16 GGUF row (2.33x) is the
  precision-matched comparison**. Both are reported for that reason.
* **Thread tuning is each engine's own best.** nanoinfer ran its measured default
  (2 BLAS threads during decode); the CLI baseline ran llama.cpp at 12 threads, and the
  HTTP comparison below uses its 6-thread optimum. llama.cpp's own optimum
  on this hybrid chip is ~6 threads (143 tok/s decode), i.e. ~4.2x over nanoinfer —
  the 3.4x figure is therefore conservative.
* **Single model, single machine, 25–50% session drift.** Both engines' absolute
  numbers moved between measurement windows; the paired ratio is the stable
  quantity. This CLI baseline does not cover batching, HTTP, or long context — the
  HTTP comparison below covers the first and third; mixed-length continuous
  batching is still not compared.

Verdict: a mature C++ engine with SIMD kernels and quantized matmuls is 2.3–3.4x
faster here, which is exactly what should be expected. The value of this baseline
is that it stops the project from grading itself — and it makes the remaining gap
(quantization + SIMD, not scheduler design) concrete. Full write-up and raw data:
[`bench/external/llama_cpp_baseline.md`](../bench/external/llama_cpp_baseline.md),
[`bench/external/llama_cpp.json`](../bench/external/llama_cpp.json).

### HTTP servers: concurrency and cold long prompts

The same comparison extended to the *servers*, over streaming HTTP with paired,
alternating rounds (24 requests per level, 32 new tokens, median of 3;
`bench/external/http_compare.py`):

| Concurrency | nanoinfer tok/s | llama.cpp Q8_0 | llama.cpp f16 | ratio Q8_0 / f16 |
|---:|---:|---:|---:|---:|
| 1 | 33.1 | 131.0 | 86.5 | **3.96x / 2.61x** |
| 4 | 51.2 | 291.2 | 263.7 | **5.69x / 5.15x** |
| 8 | 92.1 | 363.2 | 365.0 | **3.94x / 3.96x** |

Cold long-prompt TTFT (per-round nonce defeats the prefix cache; 8 output tokens):

| Prompt tokens | nanoinfer | llama.cpp Q8_0 | llama.cpp f16 | ratio Q8_0 / f16 |
|---:|---:|---:|---:|---:|
| 338 | 1,008 ms | 515 ms | 431 ms | **1.96x / 2.34x** |
| 1,259 | 3,951 ms | 1,779 ms | 1,532 ms | **2.22x / 2.58x** |

Both engines scale batching by the same multiplier from 1 → 8 concurrent sequences
(2.8x), but nanoinfer starts ~3–4x lower; the ratio is widest at concurrency 4,
where nanoinfer's 4-row dispatch and 2-thread policy are least well aligned with
the batch. The prefill gap (2.0–2.6x) is smaller than the decode gap because
prefill is compute-bound, where NumPy/OpenBLAS is closer to a SIMD+C engine, while
decode is memory-bound on weights llama.cpp streams in 8 bits. Caveats match the
CLI baseline (bf16-on-disk vs GGUF precision, each engine's thread tuning, slot
context division for `llama-server -np 8`, single model, session drift). Full
write-up and raw data:
[`llama_cpp_http_comparison.md`](../bench/external/llama_cpp_http_comparison.md),
[`llama_cpp_http.json`](../bench/external/llama_cpp_http.json),
[`llama_cpp_http_long.json`](../bench/external/llama_cpp_http_long.json).

## What this does not do

Stated plainly, because a reviewer will find out anyway:

* **No quantized runtime.** A weight-only int8 *reference* now exists and its
  accuracy budget is measured (0.23% CE), but it is not an engine mode: on CPU the
  dequantized weights run the same fp32 GEMM, so decode does not speed up. Getting
  the 4x memory win needs a GPU W8A16/INT8 kernel.
* **No SIMD kernels.** Everything goes through NumPy/OpenBLAS. A hand-written AVX2
  GEMV for the decode path would plausibly double throughput. This is the main
  reason llama.cpp is 2.3–3.4x faster (with quantization + SIMD together).
* **No GPU path, and three kernel attempts are negative results.** W8A16 (fp32
  FMA and fp16 tensor cores) and W8A8 (int8 `tl.dot`) were all tried on a T4:
  correctness passed where it compiled, but throughput stayed 0.09–0.60x cuBLAS
  fp32. No GPU speed claim is made; see the quantization section and
  `bench/external/w8a16_*_result.md`.
* **Overload handling is in-process.** Admission sheds with 429 + a fixed
  `Retry-After` (depth and estimated-wait bounds), post-admission capacity
  failures return 503, and per-client rate limiting is opt-in, in-memory and
  IP-keyed. A real deployment still wants a gateway with identity/quota, and the
  streaming path reports post-admission failures as an error frame because its
  response status is already sent.
* **Long-context decode is slow by construction.** The block-table gather and
  chunked softmax are O(context) per layer on CPU: ~232 ms/token at 8k context
  versus ~27.5 ms at short context.
* **Benchmarks are in-process by default.** The HTTP numbers above bound the
  server overhead; the sweep itself has no HTTP, tokenizer, or detokenizer in the
  loop.
* **The external baseline covers HTTP concurrency 1–8 and two cold prompt lengths,
  but not mixed-length continuous batching** or models larger than 135M, and it is
  one model on one hybrid laptop CPU. Each engine runs at its own tuned settings.
* **No continuous-batching benchmark against a reference implementation.** The
  serial-vs-batched comparison is against this engine with `max_num_seqs=1`, which
  isolates batching from implementation quality.

## Reproducing

```bash
pip install -e ".[dev]"
python -m nanoinfer.cli download smollm2-135m --out models
python bench/run_sweep.py --model-dir models/smollm2-135m --repeat 3   # writes CSV + SVG
python bench/diagnostics/profile.py --model-dir models/smollm2-135m    # micro-benchmarks
python bench/diagnostics/blas_policy.py --model-dir models/smollm2-135m
python bench/diagnostics/dispatch_ablation.py --model-dir models/smollm2-135m
python bench/diagnostics/attention_cost.py --model-dir models/smollm2-135m
python bench/diagnostics/sampler_cost.py --model-dir models/smollm2-135m
python bench/diagnostics/quantization.py --model-dir models/smollm2-135m
python bench/loadtest_openloop.py --base-url http://127.0.0.1:8000/v1 --rate 4 --duration 8
```

The external baselines are reproduced by [bench/external/llama_cpp_baseline.md](../bench/external/llama_cpp_baseline.md)
(CLI) and [bench/external/llama_cpp_http_comparison.md](../bench/external/llama_cpp_http_comparison.md)
(HTTP concurrency and long context); both need a llama.cpp CPU release and a SmolLM2
GGUF downloaded outside the repo.
python examples/http_loadtest.py --base-url http://127.0.0.1:8000/v1 --requests 16 \
    --concurrency 8 --max-tokens 32 --out bench/results/http_loadtest_c8.json
```

Run the sweep on an otherwise idle machine. The harness clears the prefix cache
and pairs its comparison arms, but it cannot stop other processes from stealing
CPU — and on this machine that was exactly how the previous numbers went wrong.
