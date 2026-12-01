# nanoinfer

**An LLM inference engine and OpenAI-compatible server written from scratch in pure NumPy.**
No `torch`, no `transformers`, no `vLLM`, no `tokenizers`, no safetensors library.

Byte-level BPE → transformer forward pass → paged KV cache → continuous batching →
streaming HTTP API, with every layer inspectable and benchmarked on CPU.

[![CI](https://github.com/sainandan2005/nanoinfer/actions/workflows/ci.yml/badge.svg)](https://github.com/sainandan2005/nanoinfer/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy only](https://img.shields.io/badge/engine-NumPy-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![Tests](https://img.shields.io/badge/tests-284-brightgreen)](tests)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow)](LICENSE)

[Architecture](docs/architecture.md) · [Design notes](docs/design-decisions.md) · [Performance](docs/performance.md) · [Benchmarks](bench/results)

---

SmolLM2-135M, end to end on a 12-thread laptop CPU:

| | |
|---|---|
| Single-stream throughput | **33.7 tok/s** end-to-end (36 tok/s pure decode) |
| 16 concurrent requests | **119 tok/s** |
| Continuous batching | **2.6x** throughput vs one-at-a-time |
| Prefix caching | **19.1x** lower TTFT on a cached prefix |
| Per-phase BLAS threads | **-14%** TTFT at 1,024-token prompts, no decode regression |
| External CPU baseline | llama.cpp is **2.3–3.4x** faster single-stream, **2.6–3.9x** over HTTP |
| Quantization | int8 weights are **3.98x** smaller for **+0.23%** cross-entropy, **no CPU speedup** |

Every number regenerates from committed CSVs in [bench/results](bench/results). 284
tests pin the numerical invariants; 283 run offline, and one loads the real
checkpoint in CI from a cache. See [Limits](#limits) for what this is not.

```console
$ nanoinfer generate --model-dir models/smollm2-135m \
    --prompt "List three benefits of continuous batching in LLM serving."

Here are three benefits of continuous batching in a layman's terms:
1. **Improved Efficiency**: Continuous batches allow for more efficient allocation ...
...
--- 103 tokens in 3.03s (34.0 tok/s, ttft 143 ms) ---
```

## Quickstart

```bash
git clone https://github.com/sainandan2005/nanoinfer && cd nanoinfer
pip install -e ".[dev]"

# ~270 MB: config.json + tokenizer.json + model.safetensors
python -m nanoinfer.cli download smollm2-135m --out models

# OpenAI-compatible server on :8000
python -m nanoinfer.cli serve --model-dir models/smollm2-135m
```

```bash
curl -s localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"smollm2-135m","messages":[{"role":"user","content":"What is a KV cache?"}],"max_tokens":80}' \
  | jq -r '.choices[0].message.content'
```

Any OpenAI client works unchanged:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")
for chunk in client.chat.completions.create(
    model="smollm2-135m",
    messages=[{"role": "user", "content": "Explain paged attention in one paragraph."}],
    stream=True,
):
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

As a library:

```python
from nanoinfer.serving.engine import Engine
from nanoinfer.serving.sampler import SamplingParams

engine = Engine.from_pretrained("models/smollm2-135m").start()
tokens = engine.generate(
    engine.tokenizer.encode("The capital of France is"),
    SamplingParams(temperature=0.0, max_tokens=16),
)
print(engine.tokenizer.decode(list(tokens)))
engine.stop()
```

More in [examples/](examples/): a dependency-free streaming chat client, an
HTTP-level load test, and `curl` recipes.
[notebooks/colab_cpu_demo.ipynb](notebooks/colab_cpu_demo.ipynb) runs it on a free
Colab CPU runtime.

## What is implemented

| Layer | What's here |
|---|---|
| **Weights** | safetensors reader from the format spec: mmap, bf16→fp32, sharded checkpoints; Llama/Qwen2-family mapping, tied embeddings, QKV bias |
| **Tokenizer** | byte-level BPE, ChatML templates, UTF-8-safe incremental detokenization; parity-tested against `tokenizers` in CI |
| **Model** | RMSNorm, RoPE (including scaling variants), GQA, SwiGLU with fused gate/up, paged attention with chunked online softmax |
| **KV cache** | block pool with refcounts, content-hashed prefix cache with a parent chain, preemption by recompute |
| **Scheduling** | continuous batching, chunked prefill, token budget per step |
| **Sampling** | greedy, temperature, top-k, top-p, min-p, repetition penalty, seeded per-request RNG; bounded-candidate top-p with exact fallback |
| **Serving** | `/v1/chat/completions`, `/v1/completions`, SSE streaming, cancellation, stop strings, usage accounting, Prometheus metrics |
| **Overload** | bounded admission (429 + `Retry-After`), wait-time shedding, retryable 503 after admission, optional per-client rate limiting, alert rules |
| **Ops** | `download`, `generate`, `serve`, `info`, `parity`, diagnostics, benchmark sweeps |
| **CI** | lint, tests on Ubuntu/Windows (py3.10/3.12), tokenizer parity, wheel build, real-checkpoint generation |

## Architecture

```
HTTP/SSE ──► api/app.py ──► serving/engine.py ──► serving/scheduler.py
                                  │                      │
                                  ▼                      ▼
                          nn/model.py (NumPy)      cache/ (KV pool,
                                  │                 prefix cache)
                                  ▼
                          nn/attention.py (paged attention)
```

One thread owns the model, KV cache and scheduler and loops
schedule → forward → sample → emit. NumPy releases the GIL inside BLAS, so HTTP
and SSE handling overlaps the forward pass. A request is admitted only if the queue
has room and its estimated wait is acceptable; otherwise it gets a retryable 429.
Details: [docs/architecture.md](docs/architecture.md).

## Project layout

```
nanoinfer/
├── nanoinfer/
│   ├── safetensors.py     # format reader (mmap, bf16)
│   ├── weights.py         # HF checkpoint → engine tensors (fused QKV, tying, FFN fusion)
│   ├── config.py          # ModelConfig / EngineConfig
│   ├── blas.py            # per-phase BLAS thread policy
│   ├── quantization.py    # int8 weight-only reference (+accuracy, no CPU win)
│   ├── tokenizer/         # byte-level BPE, ChatML, incremental detokenizer
│   ├── nn/                # ops, paged attention, LlamaModel
│   ├── cache/             # KV pool, block allocator, prefix cache
│   ├── serving/           # sampler, request, scheduler, engine
│   ├── api/               # OpenAI-compatible FastAPI app
│   └── cli.py             # serve / generate / download / info
├── bench/
│   ├── run_sweep.py       # benchmark harness behind the numbers
│   ├── loadtest_openloop.py # offered-rate load test
│   ├── diagnostics/       # profile, dispatch/BLAS ablations, attention, sampler, quantization
│   ├── external/          # llama.cpp comparison + W8A16 GPU experiments (raw JSON)
│   ├── results/           # committed CSV + environment
│   └── plots/             # committed SVG
├── examples/              # chat CLI, HTTP load test, curl recipes
├── notebooks/             # Colab CPU demo, W8A16 T4 experiment
├── docs/                  # architecture, design notes, performance, postmortem
├── deploy/                # Prometheus alert rules
└── tests/                 # 284 tests (one real-checkpoint)
```

## Limits

* **fp32 only.** CPU BLAS vectorises fp32, so bf16 checkpoints are widened and
  decode is bandwidth-bound on ~538 MB per step. int8 is a measured reference,
  not an engine mode; on CPU it runs the same GEMM and is not faster.
* **Not competitive with a mature CPU engine.** llama.cpp is 2.3–3.4x faster
  single-stream and 2.6–3.9x over HTTP, with 2.0–2.6x better cold prefill TTFT.
  The gap is SIMD kernels and quantized matmuls, not the scheduler.
* **No GPU backend, and the GPU kernel attempts were negative.** W8A16 kernels
  (fp32 FMA, fp16 tensor cores) and an int8 `tl.dot` variant were measured on a T4:
  correctness passed where they compiled, throughput stayed 0.09–0.60x cuBLAS
  fp32. The hardware path exists (cuBLAS fp16 is 2x fp32 on `lm_head`), but
  capturing it needs CUTLASS-level kernel engineering or an Ampere+ GPU.
  Write-up: [bench/external/gpu-experiments.md](bench/external/gpu-experiments.md).
* **Long-context decode is slow by construction.** The block-table gather and
  chunked softmax are O(context) per layer on CPU (~232 ms/token at 8k vs ~24 ms
  at short context). Memory use scales well; latency is measured and disclosed.
* **Overload handling is in-process.** 429 shedding, retryable 503 and opt-in
  per-client limiting are per-process; there is no gateway, identity, or quota.
* **Benchmarks are in-process by default**, and absolute numbers drift 20–40%
  between sessions on this 15 W hybrid CPU. The paired ratios are the stable part.
* **No TLS or auth beyond an optional bearer token.** This is an engine reference,
  not a production gateway.
* **Sampling correctness is tested structurally**, not token-for-token against a
  reference implementation (there is no torch here). The tokenizer *is* compared
  against the reference library on a committed fixture.

## Next steps

1. **Kernel engineering for W8A16**, or an Ampere+ GPU where TF32/INT8 have
   compiler support — the current Triton attempts are measured and documented.
2. **Torch/CUDA backend** behind the same scheduler, paged KV and API.
3. **Speculative decoding**, which the batch/scheduler design already accommodates.

## License

MIT — see [LICENSE](LICENSE). Model weights are downloaded at runtime and remain
under their own licenses (SmolLM2 and Qwen2.5 are Apache-2.0).
