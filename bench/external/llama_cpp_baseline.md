# External CPU baseline: llama.cpp vs nanoinfer on SmolLM2-135M-Instruct

**What this is.** An independent, committed throughput comparison for the same work on the same
box: `llama.cpp` (the de-facto CPU reference) versus this repo's pure-NumPy engine. Until now every
number in `bench/` was first-party; this file is the external anchor (independent-audit gap #5).

**Measured:** 2026-11-30, ~21:30-21:55 IST, on the development laptop.
**Machine-readable twin:** [`llama_cpp.json`](llama_cpp.json) (every per-run sample, median, command,
version, file size, caveat and the raw generated text).

---

## TL;DR

| | llama.cpp Q8_0 | llama.cpp f16 | nanoinfer (HEAD `0c67fa3`) |
|---|---:|---:|---:|
| Decode (tok/s, median of 3) | **116.3** (99.1-126.0) | **78.5** (69.0-82.9) | **33.7** (31.4-33.8) |
| Time to first token (ms, median) | **32.0** | **28.1** | **99** |
| llama.cpp speedup vs nanoinfer | **3.44x decode / 3.1x TTFT** | **2.33x decode / 3.5x TTFT** | 1.0x |
| Weights resident | 143 MB (Q8_0) | 269 MB (f16) | 513 MB (fp32 compute on a BF16 checkpoint) |

The Q8_0 row is llama.cpp as people actually run it on CPU; the f16 row is the **closest
precision match** to nanoinfer and is the more charitable comparison (see
[the precision caveat](#caveat-1---precision-the-checkpoint-is-not-fp32-on-disk)).

**The short version: llama.cpp is ~3.4x faster decoding and ~3.1x faster to the first token at
Q8_0; even with quantization taken away (f16), it is still ~2.3x faster decoding. nanoinfer never
wins a throughput metric here, and the gap is the expected price of a NumPy-only, unquantized
engine with no SIMD kernels.**

---

## 1. The comparison that matters: identical work, interleaved rounds

Same prompt, raw completion (no chat template), greedy, exactly 32 output tokens, llama.cpp at
`-t 12`. Three rounds were run **strictly interleaved** (llama.cpp Q8_0 -> nanoinfer -> llama.cpp
f16 -> ...) so that drift affects both engines equally; the ratio is therefore the robust
statistic. Decode tok/s for llama.cpp is its `eval time` over **31 decode steps**; nanoinfer's is
derived as `31 / (wall - TTFT)` from its own printed summary, because its printed tok/s includes
the TTFT (it is `32 / wall`).

| Round | llama.cpp Q8_0 decode (tok/s) | llama.cpp f16 decode (tok/s) | nanoinfer decode (tok/s) | ratio Q8_0 / nanoinfer | ratio f16 / nanoinfer |
|---:|---:|---:|---:|---:|---:|
| 1 | 116.32 | 82.86 | 33.84 | 3.44x | 2.45x |
| 2 | 125.96 | 78.55 | 33.66 | 3.74x | 2.33x |
| 3 | 99.11 | 69.02 | 31.38 | 3.16x | 2.20x |
| **median** | **116.32** | **78.55** | **33.66** | **3.44x** | **2.33x** |

| TTFT | round 1 | round 2 | round 3 | median |
|---|---:|---:|---:|---:|
| llama.cpp Q8_0 | 32.02 ms | 34.80 ms | 26.23 ms | **32.02 ms** |
| llama.cpp f16 | 31.87 ms | 27.11 ms | 28.09 ms | **28.09 ms** |
| nanoinfer | 104 ms | 99 ms | 92 ms | **99 ms** |

nanoinfer's **printed** summary line (which is end-to-end and therefore includes TTFT) read
31.4 / 31.3 / 29.7 tok/s, median **31.3 tok/s**; its TTFT median was **99 ms**.

An earlier, separately-run paired batch (on the repo working tree rather than pristine HEAD, see
[deviations](#7-deviations-from-the-suggested-method)) reproduced the same ratios: Q8_0 98.6 tok/s,
f16 75.7 tok/s, nanoinfer 32.7 tok/s -> **3.09x** and **2.31x**. The absolute llama.cpp numbers
moved ~18% between the two batches; the ratios moved 10% and 1%.

### Sanity check: both engines emit the same tokens

The 32 greedy tokens are **byte-identical** across llama.cpp Q8_0, llama.cpp f16 and nanoinfer:

> `. The robot was very good at painting, but it had a problem - it could only paint in a specific color. The color was blue, but the robot`

Prompt tokenization also agrees (18 tokens for both tokenizers), so the engines are doing
genuinely the same work rather than comparing different prefill/decode splits. (Divergence is what
you would expect later in a sequence if numerics really differed; it did not occur within 32
tokens.)

---

## 2. `llama-bench` canonical numbers, and the drift problem

`llama-bench -p 32 -n 32 -t 12 -r 3` as specified, run twice on the same day. Note that
`llama-bench` uses its **own synthetic 32-token prompt**, not the natural 18-token prompt above, so
these are the canonical architecture-level pp/tg cross-checks, not the same-work comparison.

| Run window | Model | pp32 tok/s (median; samples) | tg32 tok/s (median; samples) |
|---|---|---:|---:|
| quiet window (0.51 / 12 cores busy) | Q8_0 | **687.9** (774.4 / 687.9 / 666.0) | **100.7** (106.1 / 88.2 / 100.7) |
| quiet window | f16 | **767.9** (858.5 / 767.9 / 556.7) | **80.8** (69.3 / 80.8 / 95.4) |
| first pass (load not sampled) | Q8_0 | 944.2 (598.2 / 951.9 / 944.2) | 136.0 (136.0 / 131.8 / 136.3) |
| first pass | f16 | 624.6 (624.6 / 578.8 / 662.6) | 55.2 (50.3 / 56.4 / 55.2) |

**Honest drift statement.** Identical configuration produced tg32 medians of **100.7** and
**136.0 tok/s** for Q8_0 (and 80.8 vs 55.2 for f16) across two windows on the same day, while the
in-process repeat spread inside one `llama-bench` invocation was small (stddev 2.5-13 tok/s). The
drift is **inter-process**, not measurement noise inside a run: this is a hybrid 2P+8E
`Core 7 150U` with no thread affinity and a 15 W power budget, so thread placement and turbo state
move between process launches. That is why the interleaved ratio in section 1, not the absolute
tok/s, is the number to trust; treat absolute medians as having a **~25-50% error bar** on this box.
The background-load check for the quiet window was 10.3 CPU-seconds over 20.1 wall-seconds, i.e.
**0.51 of 12 cores busy**.

---

## 3. Thread-count sensitivity (both engines are mis-tuned by "all threads")

`llama-bench`, same Q8_0 model and config, varying `-t`:

| threads | pp32 tok/s (median) | tg32 tok/s (median) |
|---:|---:|---:|
| 2 | 534.5 | 127.2 |
| 4 | 477.4 | 131.0 |
| 6 | **629.9** | **143.1** |
| 12 (as specified) | 645.9 | 96.3 |

So on this hybrid chip **llama.cpp's own decode optimum is ~6 threads (143.1 tok/s), and the
specified `-t 12` handicaps llama.cpp, not nanoinfer**: 12 threads is 1.49x *slower* on decode than
6. Meanwhile nanoinfer's tuned default is 2 OpenBLAS threads, and forcing it to 12 makes it
**2.5x slower end-to-end** and 11.7x worse to first token:

| nanoinfer configuration (HEAD) | decode tok/s (derived) | printed end-to-end tok/s | TTFT |
|---|---:|---:|---:|
| default (2 BLAS threads) | 33.7 | 31.3 | 99 ms |
| `--blas-threads 12` | 22.1 | 12.5 | 1159 ms |

(On the derived decode-only rate the forced-12 penalty is 1.5x; end-to-end it looks like 2.5x
because the 1.16 s TTFT dominates the 2.56 s wall time.)

The 12-thread nanoinfer result independently reproduces the pathology documented in
[`nanoinfer/blas.py`](../../nanoinfer/blas.py) and `bench/diagnostics/blas_policy.py`, which is a
useful cross-check that the measurement harness is sound.

**Consequence for fairness:** the section-1 comparison gives each engine its own best-known
configuration (llama.cpp 12 threads as requested, nanoinfer 2 BLAS threads as tuned). Had llama.cpp
been given its own optimum of 6 threads, the same-prompt decode gap would be roughly
`143/33.7 = 4.2x`, not 3.4x. The reported 3.4x is therefore a **conservative** gap: at its own best
thread count llama.cpp would look ~25% faster still.

---

## 4. Model formats and sizes

| Engine | On-disk checkpoint | Weights resident | Notes |
|---|---:|---:|---|
| nanoinfer (`models/smollm2-135m`) | 269,060,552 B (256.6 MiB) `model.safetensors` | 538,060,032 B (513.1 MiB) fp32 | stored **BF16** (272 tensors), upcast to fp32 at load; 134,515,008 params |
| llama.cpp Q8_0 | 144,811,360 B (138.1 MiB) GGUF | 143,025,408 B reported by `llama-bench` | 8-bit block-quantized; 134,515,008 params |
| llama.cpp f16 | 270,885,952 B (258.3 MiB) GGUF | 269,100,288 B reported | half precision, closest match to the BF16 checkpoint |

---

## 5. Exact commands

All binaries and GGUFs live **outside the repo** in `C:\Users\saina\Dev\github\.tmp-dsh-tools\`.
In the snippets below `$T` is that directory:

```powershell
$T = "C:\Users\saina\Dev\github\.tmp-dsh-tools"
```

### Downloads (HTTP through Python's OpenSSL; PowerShell/curl TLS is sandbox-blocked here)

```powershell
# llama.cpp: resolved from https://api.github.com/repos/ggml-org/llama.cpp/releases/latest (v1.1.0, nightly b12774)
# NOTE: the suggested bin-win-avx2-x64 asset does not exist in b12774; the consolidated CPU build is:
#   https://github.com/ggml-org/llama.cpp/releases/download/b12774/llama-b12774-bin-win-cpu-x64.zip
python -c "import urllib.request; urllib.request.urlretrieve('https://github.com/ggml-org/llama.cpp/releases/download/b12774/llama-b12774-bin-win-cpu-x64.zip', r'C:\Users\saina\Dev\github\.tmp-dsh-tools\llamacpp\llama-b12774-bin-win-cpu-x64.zip')"
# then: Expand-Archive -Path <zip> -DestinationPath C:\Users\saina\Dev\github\.tmp-dsh-tools\llamacpp -Force

# GGUFs: resolved via https://huggingface.co/api/models/bartowski/SmolLM2-135M-Instruct-GGUF
#   (HuggingFaceTB/SmolLM2-135M-Instruct-GGUF returned HTTP 401)
#   https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q8_0.gguf
#   https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-f16.gguf
```

### llama-bench (canonical pp/tg)

```powershell
& "$T\llamacpp\llama-bench.exe" -m "$T\gguf\SmolLM2-135M-Instruct-Q8_0.gguf" -p 32 -n 32 -t 12 -r 3 -o json
& "$T\llamacpp\llama-bench.exe" -m "$T\gguf\SmolLM2-135M-Instruct-f16.gguf"   -p 32 -n 32 -t 12 -r 3 -o json
& "$T\llamacpp\llama-bench.exe" -m "$T\gguf\SmolLM2-135M-Instruct-Q8_0.gguf"   -p 32 -n 32 -t 2,4,6,12 -r 3 -o json
```

### llama.cpp, same prompt / same work (raw completion, greedy)

`llama-cli` enables conversation mode (chat template) by default, so the raw-completion tool
`llama-completion -no-cnv` was used:

```powershell
& "$T\llamacpp\llama-completion.exe" -m "$T\gguf\SmolLM2-135M-Instruct-Q8_0.gguf" `
  -p "Once upon a time, there was a curious little robot who wanted to learn how to paint" `
  -n 32 -t 12 -no-cnv --temp 0 --top-k 1 --top-p 1.0 --min-p 0 --repeat-penalty 1.0 `
  --ignore-eos --seed 1234 --no-display-prompt
# identical command with the f16 GGUF
```

### nanoinfer, same prompt / same work

Measured from a **pristine `git archive HEAD`** extraction (the checked-out tree had another
agent's uncommitted WIP at the time), with the repo's model directory referenced by absolute path:

```powershell
git -C C:\Users\saina\Dev\github\nanoinfer archive --format=tar -o "$T\nanoinfer-head.tar" HEAD
tar -xf "$T\nanoinfer-head.tar" -C "$T\nanoinfer-head"
cd "$T\nanoinfer-head"
python -m nanoinfer.cli generate `
  --model-dir C:\Users\saina\Dev\github\nanoinfer\models\smollm2-135m `
  --prompt "Once upon a time, there was a curious little robot who wanted to learn how to paint" `
  --max-tokens 32 --temperature 0 --top-p 1.0 --top-k -1 --repetition_penalty 1.0 --no-chat --seed 0
# thread sensitivity:
#   ... same flags ... --blas-threads 12 --no-stream
```

The CLI's printed summary is `--- 32 tokens in X.XXs (Y tok/s, ttft Z ms) ---`; `Y` includes TTFT,
so decode-only is derived as `31 / (X - Z/1000)`.

---

## 6. Environment and versions

| Item | Value |
|---|---|
| CPU | Intel **Core 7 150U** (Raptor Lake-U hybrid, 2 P-cores + 8 E-cores, 12 threads) |
| RAM | 15.7 GiB |
| OS | Windows 10.0.26300 (`platform` = `Windows-10-10.0.26300-SP0`) |
| Python / NumPy | 3.11.9 / 2.4.6, BLAS = **scipy-openblas 0.3.31.188.0** |
| llama.cpp | **b12774**, version **1.1.0-dev**, commit `171527522`, Clang 22.1.8 x86_64 |
| llama.cpp build | `llama-b12774-bin-win-cpu-x64.zip` (25,288,075 B), CPU backend `ggml-cpu-alderlake.dll`, `n_gpu_layers=-1`, KV cache f16 |
| nanoinfer | **0.1.0** at commit **`0c67fa3545c14c73b8118085fb0e3da121957df4`** (`0c67fa3`), measured from `git archive HEAD` |
| nanoinfer threading | default BLAS policy: 2 threads (decode and prefill at this commit) |
| GPU | none used (no discrete GPU; CPU-only comparison) |

---

## 7. Deviations from the suggested method

1. **No `bin-win-avx2-x64` asset exists in b12774.** The release now ships a single consolidated
   `llama-b12774-bin-win-cpu-x64.zip` that dispatches to per-microarchitecture DLLs at runtime; it
   loaded `ggml-cpu-alderlake.dll` on this box. Version/build are recorded above.
2. **GGUF source:** `HuggingFaceTB/SmolLM2-135M-Instruct-GGUF` returned **HTTP 401**, so
   `bartowski/SmolLM2-135M-Instruct-GGUF` was used (Q8_0 and f16 resolved through the HF API).
3. **`llama-cli` was replaced by `llama-completion -no-cnv`** for the same-prompt run, because
   `llama-cli` defaults to conversation mode and would have applied the chat template. The
   `llama-bench` path requested in the brief was also run in full and is reported separately.
4. **nanoinfer flags added for genuine greedy parity:** `--top-p 1.0 --top-k -1
   --repetition_penalty 1.0 --seed 0`. The CLI defaults are `temperature 0.7` and
   `repetition_penalty 1.1`; without `--repetition_penalty 1.0` the sampling is *not* equivalent to
   llama.cpp's `--repeat-penalty 1.0`. `--temperature 0` was passed explicitly as required.
5. **nanoinfer measured from pristine HEAD**, not the dirty working tree (another agent had
   uncommitted edits to `blas.py`/`engine.py`). Both were measured; ratios agreed (3.44x/2.33x vs
   3.09x/2.31x).
6. **Several measurement windows were needed** because the box was noisy; both are reported rather
   than cherry-picking. The quiet-window and pristine-HEAD batches are the primary evidence.
7. Downloads went through Python's `urllib` because child-process TLS (Schannel) is blocked by this
   sandbox; `curl` fails with `AcquireCredentialsHandle failed: SEC_E_NO_CREDENTIALS`.
8. The repo's full 20-minute sweep was **not** run, as instructed.

---

## 8. Caveats

### Caveat 1 - Precision: the checkpoint is *not* fp32 on disk

`models/smollm2-135m/model.safetensors` is **BF16** (272 tensors, 269 MB), upcast to fp32 for
compute (513 MB resident, matching `bench/results/environment.json`'s `weights_bytes`). So this is
**BF16-stored / fp32-computed vs block-quantized int8 (Q8_0)**, not "fp32 vs int8". BF16 and Q8_0
are both roughly 8-bit precision classes, but they are different numerics and different kernels:
llama.cpp's Q8_0 path also pays dequantization cost, and on AVX2 that shows up in prefill (Q8_0
pp32 was *slower* than f16 in the quiet window). The **f16 GGUF row is the precision-matched
comparison** and should be quoted whenever the claim is "at equal precision".

### Caveat 2 - Inter-process drift on this hybrid CPU

Absolute tok/s varied 25-50% between process launches for identical llama.cpp work (tg32 observed
88-143 tok/s across windows and thread counts). Medians from 3 repeats, interleaved with the
competitor, are the right unit; single absolute numbers are not.

### Caveat 3 - Thread counts are not symmetric

`llama.cpp -t 12` (as specified) versus nanoinfer's tuned 2 BLAS threads. These knobs are not
semantically identical (worker threads for the whole forward pass vs OpenBLAS threads per matmul).
Each engine is at its own best configuration; the measured optima are in section 3.

### Caveat 4 - TTFT definitions differ slightly

llama.cpp's `prompt eval time` is prefill only. nanoinfer's printed TTFT includes prefill plus the
first sampled token plus scheduler overhead. Both are "time to first token" in practice; the
comparison is directionally fair but not byte-identical.

### Caveat 5 - nanoinfer's printed timer includes shutdown

`nanoinfer/cli.py` computes elapsed **after** `engine.stop()` in its `finally` block, so the printed
wall time (and hence the derived decode rate) includes teardown, deflating nanoinfer's tok/s
slightly (milliseconds; small relative to 1.06 s).

### Caveat 6 - Prompt length

The natural prompt is **18 tokens**, not 32. `llama-bench`'s pp32 numbers use its own synthetic
32-token prompt and are therefore architecture-level cross-checks, not the identical-work path.

### Caveat 7 - Warmup asymmetry

`llama-completion` runs llama.cpp's built-in warmup by default; nanoinfer's CLI has no warmup. The
3-repeat medians absorb most of this, but the first nanoinfer run per process is the coldest.

### Caveat 8 - One model, one size

All conclusions are for a 135M-parameter model in fp32/BF16 compute. The gap could narrow or widen
at larger hidden sizes (bigger GEMMs suit BLAS better) and would widen further for Q4_K quantized
GGUFs, which were not downloaded.

---

## 9. What could not be verified

- nanoinfer **model-load** time or process start-to-ready time (only generation timings captured).
- **Server-mode / continuous batching** throughput for either engine (`llama-server` not exercised;
  nanoinfer's HTTP load tests were not re-run).
- Any **GPU** baseline (no discrete GPU used).
- **Non-greedy** sampling parity, long-context behaviour, or speculative decoding.
- Whether the other agent's WIP phase-policy would materially change published numbers if merged
  (an 18-token prompt is too short to exercise prefill threading; the cross-check suggests no).
- A guaranteed-quiet box for `llama-bench`'s pp32 (a ~40 ms measurement is extremely sensitive to a
  single scheduling hiccup; the first-pass samples ranged 598-952 tok/s).

---

## 10. Verdict

llama.cpp is **unequivocally faster on every metric measured here**: ~3.4x on greedy decode,
~3.1x to first token against Q8_0, and still ~2.3x on decode when its quantization advantage is
removed by comparing at f16 (the precision-matched row). That is the expected result and the honest
headline: this repo is a from-scratch pure-NumPy engine with no SIMD kernels, no quantized kernels,
and a 2-thread OpenBLAS policy, competing against hand-written AVX2/repack kernels and int8 block
quantization in a mature C++ runtime, so a 2-3.5x gap on a 135M model should be quoted as the
*calibration point*, not spun as parity. The one place nanoinfer legitimately "wins" is
reproducibility: its decode rate stayed within 31.4-33.8 tok/s across all runs (a ~7% spread, driven
by a 2-thread occupancy that is insensitive to hybrid-core scheduling), whereas llama.cpp swung
88-136 tok/s for identical work, and nanoinfer's greedy output was byte-identical to llama.cpp's -
evidence that the comparison is apples-to-apples and that the remaining gap is kernel efficiency,
not a tokenizer or sampler artefact. The defensible framing for the README is: *"within ~3x of
llama.cpp on CPU decode for a 135M instruct model, with byte-identical greedy output, pure-Python
portability and far more stable latency - at the cost of roughly 3x lower decode throughput and
~3.5x more resident weight memory than the Q8_0 build.*" Anything stronger than that would not
survive this baseline.

---

## 11. Fairness confidence: **medium**

**Why medium, not high:** same machine, same day, same prompt, same 32 greedy tokens, interleaved
A/B rounds, identical output text, and a verified quiet window (0.51/12 cores busy). Against that:
(a) the checkpoint is BF16-on-disk vs Q8_0, so "equal precision" only holds for the f16 row;
(b) thread configurations are each engine's own optimum rather than identical; (c) absolute tok/s
carries a 25-50% inter-process error bar on this hybrid 15 W CPU; (d) TTFT definitions differ
slightly; (e) one model size only.

**Why not low:** the per-round ratios were stable across two independent batches (3.16-3.74x Q8_0,
2.20-2.45x f16), the engines produced identical tokens, and the direction of the result is large
enough (2.3-3.4x) to survive the measured drift.

**Claims this artifact supports:** "llama.cpp Q8_0 is ~3.4x faster than published-HEAD nanoinfer on
greedy 32-token decode and ~3.1x faster to first token for an 18-token prompt on this box; ~2.3x at
matched precision."
**Claims it does not support:** any throughput claim at other model sizes, contexts, sampling
settings, GPU backends, or batching levels; any claim that nanoinfer is competitive with llama.cpp
on speed.
