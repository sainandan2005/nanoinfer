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
  committed spread is the batched arm of the serial comparison (79.3–97.5 tok/s
  across its three runs); the sweep's Qwen 8-concurrent point spans 24.4–28.5. The
  old headline table is withdrawn rather than quietly re-scaled.
* **In-process vs HTTP is stated.** `bench/run_sweep.py` drives the `Engine`
  directly with random token ids: no HTTP, no tokenizer, no detokenizer. That is
  the right way to measure the runtime. A separate HTTP measurement (below) shows
  what the full server costs on top.

## Environment

| | |
|---|---|
| CPU | Intel64 Family 6 Model 186, 12 threads |
| RAM budget used | ~0.50 GiB weights (fp32) + 0.70 GiB KV pool |
| OS / Python | Windows 10 26300 / CPython 3.11.9 |
| NumPy | 2.4.6 (OpenBLAS, engine pins 2 BLAS threads) |
| Model | SmolLM2-135M-Instruct, 30 layers, 9 query / 3 KV heads, head_dim 64, 49k vocab |
| Weights | 538 MB fp32 (widened from the bf16 checkpoint) |
| KV pool | 1024 blocks × 16 tokens = 754 MB fp32 |

## Headline results

| Metric | Value | Spread |
|---|---|---|
| Single-stream decode | **41.4 tok/s** (end-to-end 38.3 tok/s incl. prefill), ITL 24 ms | 38.29–38.51 e2e |
| 16 concurrent sequences | **136.5 tok/s** aggregate (3.6x single-stream) | 136.18–137.57 |
| 8 requests: serial vs continuous batching | 6.76 s → **2.65 s = 2.54x** | 2.12–2.58x paired |
| Time to first token, 16-token prompt | **64 ms** | 62.6–64.8 ms |
| Prefill throughput | 249–426 tokens/s at 16–256 tokens; 303 at 1024 | see table |
| Prefix caching, 8 requests sharing a 512-token prompt | TTFT 10.98 s → **0.45 s = 24.6x** | 24.58–24.67x paired |
| Same work over HTTP (8 concurrent) | **92.2 tok/s** end-to-end client throughput | see HTTP section |

![Throughput vs concurrency](../bench/plots/throughput_vs_concurrency.svg)

![Serial vs continuous batching](../bench/plots/serial_vs_batched.svg)

## Throughput vs concurrency

| Concurrent | End-to-end tok/s | Decode tok/s | TTFT (ms) | ITL (ms) | Wall (s) |
|---:|---:|---:|---:|---:|---:|
| 1 | 38.3 | 41.4 | 86 | 24.2 | 0.84 |
| 2 | 45.1 | 48.8 | 147 | 41.0 | 1.42 |
| 4 | 56.2 | 60.8 | 238 | 65.8 | 2.28 |
| 8 | 95.8 | 114.5 | 507 | 69.9 | 2.67 |
| 16 | **136.5** | 176.5 | 941 | 90.7 | 3.75 |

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
this document measured 95.8 tok/s at threshold 4. Raw data:
[`bench/results/microbench_gemv.csv`](../bench/results/microbench_gemv.csv) and
[`bench/results/dispatch_ablation.csv`](../bench/results/dispatch_ablation.csv).

**Why is the gain only 3.6x at 16 concurrent, when GPUs get 10–20x?** Decode is
bound by reading the 538 MB of weights once per step. A batch amortises that read
across rows, but the step itself gets no cheaper, and the CPU's GEMM throughput
eventually limits it. Batching is still the right answer — it is what turns 38
tok/s into 136 tok/s on identical work — but the ceiling is hardware.

## BLAS threading: a real trade-off, not a one-way win

The default OpenBLAS thread count on this machine is 12, which is pathological for
decode-sized matmuls; `nanoinfer/blas.py` pins 2 instead. Measured cost of one
`(rows, 576) @ (576, 1536)` matmul (median of 7, ms):

| BLAS threads | 1 row | 4 rows | 32 rows | 1024 rows |
|---:|---:|---:|---:|---:|
| 1 | 0.057 | 0.395 | 0.709 | 17.10 |
| 2 | 0.078 | **0.286** | **0.486** | 10.92 |
| 4 | 0.057 | 0.308 | 0.711 | 8.85 |
| 6 | 0.069 | 0.339 | 0.676 | 9.33 |
| 12 | 0.090 | 2.373 | 0.702 | **6.19** |

Two things follow, and the second one is a limitation rather than a win:

* For the small matmuls a decode step issues (~210 of them), 12 threads is 8x
  slower than 2 (`0.286` → `2.373` ms). Capping threads is worth roughly 2x
  decode throughput.
* For *large* matmuls — exactly what a long prefill issues — 12 threads is 1.8x
  faster than 2 (`10.92` → `6.19` ms). The engine uses one thread policy for
  both, so it leaves prefill performance on the table. A per-phase policy
  (2 threads during decode, more during prefill) is the obvious next experiment
  and is listed in the roadmap.

Raw data: [`bench/results/microbench_blas.csv`](../bench/results/microbench_blas.csv).

## Prefill and TTFT

![TTFT vs prompt length](../bench/plots/ttft_vs_prompt_length.svg)

| Prompt tokens | TTFT (ms) | Prefill (tok/s) | Spread (ms) |
|---:|---:|---:|---:|
| 16 | 64.1 | 249.5 | 62.6–64.8 |
| 64 | 151.4 | 422.8 | 142.5–162.1 |
| 256 | 601.3 | 425.8 | 597.9–605.9 |
| 1024 | 3379.5 | 303.0 | 3368.5–3390.9 |

TTFT grows roughly linearly with prompt length: prefill is `O(prompt_tokens)`
work producing one token. The rate is flat at ~250–426 tok/s up to 256 tokens and
falls to ~303 at 1,024, where the per-step overheads amortise differently.

A 1,024-token prompt taking 3.4 s is the honest cost of a NumPy engine on 12
threads (a GPU does this in ~20 ms). That is also why chunked prefill matters:
without it, those 3.4 s would block every other decode in the queue.

## Prefix caching

![Prefix caching](../bench/plots/prefix_cache.svg)

| | TTFT (ms) | Throughput (tok/s) | Wall (s) | Cache saved |
|---|---:|---:|---:|---:|
| cache disabled | 10,983 | 9.9 | 12.97 | 0 tokens |
| cache enabled | **447** | **54.5** | 2.35 | 3,968 tokens |

Eight requests sharing a 512-token preamble, measured as 3 paired repetitions
(alternating which arm runs first): **24.6x lower mean TTFT** (range 24.58–24.67x
across pairs). The ON arm warms the cache with one request first — this models the
common case where a system prompt is already resident — and the other eight then
adopt 496 cached tokens each (8 × 496 = 3,968, confirmed in the CSV).

The win is real but it is a *prefill* win: steady-state decode for those requests
is unchanged, which is why throughput rises only 5.5x while TTFT falls 24.6x.

## HTTP-level measurement

`bench/run_sweep.py` bypasses HTTP on purpose. To show what the server costs,
`examples/http_loadtest.py` was run against `nanoinfer serve` on the same machine
(non-streaming chat completions, so tokenizer + JSON serialisation are included;
raw JSON in [`bench/results/http_loadtest_c*.json`](../bench/results)):

| Clients | Requests | Concurrency | HTTP tok/s | HTTP latency (mean / p95) | In-process tok/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 1 | 31.1 | 1,025 / 1,083 ms | 38.3 |
| 4 | 16 | 4 | 47.0 | 2,711 / 2,741 ms | 56.2 |
| 8 | 16 | 8 | **92.2** | 2,764 / 2,779 ms | 95.8 |

So the full server costs ~4% over the engine at 8 concurrent clients and ~16–19%
at low concurrency, where the per-request tokenizer/JSON overhead is not
amortised. The HTTP numbers are a separate, smaller measurement (16 requests per
configuration, one run) — they exist to bound the gap, not to replace the sweep.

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

At 64 tokens a decode step is ~24 ms; at 8,192 tokens attention alone is ~232 ms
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
copies the logits to float32 first (0.017 vs 0.005 ms — irrelevant next to a 24 ms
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

## Second model: Qwen2.5-0.5B

The engine is model-agnostic, so the same sweep runs on a very different
architecture on the same machine: 494M params, **7:1 GQA** (14 query / 2 KV heads),
**QKV bias**, 152k vocabulary, 32k context. Raw CSV in
[`bench/results-qwen`](../bench/results-qwen).

| Concurrent | End-to-end tok/s | Decode tok/s | TTFT (ms) | ITL (ms) |
|---:|---:|---:|---:|---:|
| 1 | 13.7 | 15.2 | 293 | 65.9 |
| 2 | 14.4 | 15.5 | 464 | 128.8 |
| 4 | 14.9 | 16.1 | 870 | 248.3 |
| 8 | 26.8 | 31.3 | 1,641 | 255.7 |
| 16 | **40.1** | 51.0 | 3,048 | 314.0 |

| | SmolLM2-135M | Qwen2.5-0.5B | ratio |
|---|---:|---:|---:|
| Params (fp32 weights) | 135M (538 MB) | 494M (1,976 MB) | 3.7x |
| Single-stream decode | 41.4 tok/s | 15.2 tok/s | 2.7x slower |
| Prefill throughput | 249–426 tok/s | 67–150 tok/s | ~2.9x slower |
| Serial vs batched (8 × 32 tokens) | 6.76 s → 2.65 s (2.54x) | 23.04 s → 9.16 s (2.51x) | similar |
| Prefix-cache TTFT win | 24.6x | 22.4x | similar |

Decode scales with weight bytes: 3.5x the weights gives 2.7x slower decode here.
The residual versus linear is not something this project separates out — the two
models differ in layer count, GQA ratio and vocabulary size, and the benchmark
measures the sum. Prefix caching helps both models by a similar factor, and the
8 → 16 concurrency jump appears on both.

## What this does not do

Stated plainly, because a reviewer will find out anyway:

* **No quantization.** Weights are fp32 because CPU BLAS only vectorises
  fp32/fp64. Int8 weight-only quantization would cut decode traffic ~4x and is the
  single biggest available speedup; NumPy lacks a fast int8 GEMM, so it needs a C
  kernel (or a different backend).
* **No SIMD kernels.** Everything goes through NumPy/OpenBLAS. A hand-written AVX2
  GEMV for the decode path would plausibly double throughput.
* **No GPU path.** Designed for it (see *What changes on a GPU* in
  [architecture.md](architecture.md)) but not implemented.
* **One BLAS thread policy for all phases.** Decode-sized matmuls want 2 threads,
  prefill-sized matmuls want ~1 per core; the engine uses 2 for both, so long
  prefills are ~1.8x slower than they could be on this box (see the BLAS table).
* **Long-context decode is slow by construction.** The block-table gather and
  chunked softmax are O(context) per layer on CPU: ~232 ms/token at 8k context
  versus ~24 ms at short context.
* **Benchmarks are in-process by default.** The HTTP numbers above bound the
  server overhead; the sweep itself has no HTTP, tokenizer, or detokenizer in the
  loop.
* **No continuous-batching benchmark against a reference implementation.** The
  serial-vs-batched comparison is against this engine with `max_num_seqs=1`, which
  isolates batching from implementation quality.

## Reproducing

```bash
pip install -e ".[dev]"
python -m nanoinfer.cli download smollm2-135m --out models
python bench/run_sweep.py --model-dir models/smollm2-135m --repeat 3   # writes CSV + SVG
python bench/diagnostics/profile.py --model-dir models/smollm2-135m    # micro-benchmarks
python bench/diagnostics/dispatch_ablation.py --model-dir models/smollm2-135m
python bench/diagnostics/attention_cost.py --model-dir models/smollm2-135m
python bench/diagnostics/sampler_cost.py --model-dir models/smollm2-135m
python examples/http_loadtest.py --base-url http://127.0.0.1:8000/v1 --requests 16 \
    --concurrency 8 --max-tokens 32 --out bench/results/http_loadtest_c8.json
```

Run the sweep on an otherwise idle machine. The harness clears the prefix cache
and pairs its comparison arms, but it cannot stop other processes from stealing
CPU — and on this machine that was exactly how the previous numbers went wrong.
