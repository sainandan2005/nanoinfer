# HTTP server comparison: nanoinfer vs llama.cpp (concurrency and long-context)

This extends the CLI-based baseline in
[`llama_cpp_baseline.md`](llama_cpp_baseline.md) to the *servers*, over HTTP with
streaming responses, on the same machine, model, and prompts:

* aggregate throughput and per-request latency at concurrency 1, 4 and 8;
* time-to-first-token for cold long prompts (~338 and ~1,259 tokens);
* paired, alternating rounds so machine drift affects both engines.

Raw data: [`llama_cpp_http.json`](llama_cpp_http.json) (concurrency),
[`llama_cpp_http_long.json`](llama_cpp_http_long.json) (long context). Harness:
[`http_compare.py`](http_compare.py) — only the standard library, talks to
already-running servers.

## Setup

| | nanoinfer | llama.cpp |
|---|---|---|
| Version | working tree at `215be85` + this harness | b12774 (`1.1.0-dev`, CPU AVX2) |
| Model | `models/smollm2-135m` (bf16 on disk, upcast to fp32) | `SmolLM2-135M-Instruct-Q8_0.gguf` and `-f16.gguf` |
| Threads | default (2 BLAS threads + engine thread) | `-t 6`, its measured optimum on this hybrid CPU |
| HTTP | `nanoinfer serve --port 8020` | `llama-server -c 4096 -np 8` (concurrency) / `-np 1` (long context) |
| Client | streaming chat completions, greedy, 32 new tokens | same |

Both servers report the same prompt token count (42 for the chat prompt), and in
the CLI baseline the generated text was byte-identical, so the workload is the
same model and template.

## Concurrency (24 requests per level, median of 3 rounds)

The prompt is identical for every request, so after the first request both
servers serve the prompt from their prompt cache. That is deliberate: it measures
steady-state serving rather than one cold prefill.

| Concurrency | nanoinfer tok/s | llama.cpp Q8_0 tok/s | llama.cpp f16 tok/s | ratio Q8_0 | ratio f16 |
|---:|---:|---:|---:|---:|---:|
| 1 | 33.1 | 131.0 | 86.5 | **3.96x** | **2.61x** |
| 4 | 51.2 | 291.2 | 263.7 | **5.69x** | **5.15x** |
| 8 | 92.1 | 363.2 | 365.0 | **3.94x** | **3.96x** |

Latency and TTFT (median of rounds):

| Concurrency | nanoinfer latency p95 / TTFT p50 | llama Q8_0 latency p95 / TTFT p50 | llama f16 latency p95 / TTFT p50 |
|---:|---:|---:|---:|
| 1 | 990 ms / 93 ms | 258 ms / 21 ms | 389 ms / 23 ms |
| 4 | 2,616 ms / 196 ms | 472 ms / 22 ms | 504 ms / 29 ms |
| 8 | 2,812 ms / 276 ms | 727 ms / 39 ms | 719 ms / 35 ms |

Both engines scale batching by about the same multiplier from 1 → 8 concurrent
sequences (nanoinfer 2.8x, llama.cpp 2.8x), but nanoinfer starts ~3–4x lower.
The ratio is largest at concurrency 4: that is where nanoinfer's dispatch
(per-row GEMV below 4 rows, one GEMM above) and 2-thread BLAS policy are least
well aligned with a 4-row batch, while llama.cpp keeps its 6 threads busy.

## Long context (cold prefix, one request per round, median of 3)

Each round prepends a unique nonce to the prompt so the prefix cache cannot serve
the prefill; the prompt lengths below are the token counts reported by the
servers for the unmodified text.

| Prompt tokens | nanoinfer TTFT | llama Q8_0 TTFT | llama f16 TTFT | ratio Q8_0 | ratio f16 |
|---:|---:|---:|---:|---:|---:|
| 338 | 1,008 ms | 515 ms | 431 ms | **1.96x** | **2.34x** |
| 1,259 | 3,951 ms | 1,779 ms | 1,532 ms | **2.22x** | **2.58x** |

The prefill gap (2.0–2.6x) is smaller than the decode gap (2.6–5.7x), which is the
expected shape: prefill is compute-bound, where NumPy/OpenBLAS is closer to a
SIMD+C++ implementation, while decode is memory-bound on weights that llama.cpp
streams in 8-bit.

## Caveats (read before quoting a ratio)

* **Precision.** llama.cpp ran GGUF Q8_0 and f16; nanoinfer's checkpoint is bf16
  on disk, widened to fp32 in RAM. The **f16 row is the precision-matched
  comparison**; Q8_0 is the configuration a llama.cpp user would actually run.
* **Each engine runs at its own tuned setting.** llama.cpp used its measured
  optimum on this chip (6 threads); nanoinfer used its default (2 BLAS threads,
  per-phase prefill policy). Re-running either at a different thread count changes
  the absolute numbers.
* **Context/slots.** `llama-server -np 8` divides the 4,096-token context across
  8 slots, so the long-context runs used a separate `-np 1` server; the
  concurrency runs used `-np 8`.
* **Single model, single machine, 25–50% session drift.** All numbers are medians
  of three paired rounds on the same day; the ratios are the stable quantity.
* **Not measured:** continuous batching under mixed prompt lengths, HTTP keep-alive
  effects, GPU, or models larger than 135M.

## Verdict

A mature C++ server with SIMD kernels and quantized weights is **2.6–3.9x faster
per request** and **3.9x faster in aggregate at 8 concurrent clients**, and its
cold prefill TTFT is **2.0–2.6x faster**. nanoinfer's batching multiplier is
comparable, so the gap is in the kernels and weight precision — not in the
scheduler or the serving loop. That is consistent with the single-stream baseline
and is exactly the gap the roadmap's W8A16 kernel is meant to attack.
