# W8A16/W8A8 Triton v2 on a Tesla T4: tiling did not help, int8 dot did not compile

Second iteration after v1 ([`w8a16_triton_result.md`](w8a16_triton_result.md)). Raw
payload: [`w8a16_v2_triton.json`](w8a16_v2_triton.json). Both experiments were
independent; A ran, B failed at kernel compile time.

**Verdict: neither attempt produced a speedup. A (wider W8A16 tiles) is still
0.10–0.60x cuBLAS fp32 and did not beat v1; B (W8A8 with INT8 tensor cores) could
not be compiled by Triton 3.8 on sm_75, so it has no result to report.**

## Environment

Tesla T4 (sm_75, 40 SMs, 14,913 MiB), Python 3.13.16, torch 2.14.1+cu130, Triton
3.8.0, driver 580.82.07. Same real SmolLM2-135M-Instruct tensors and
per-output-channel int8 scheme as v1; 15 correctness checks (3 tensors × 5 row
counts).

## A — W8A16 with wider tiles: correct, still slower

Changes from v1: `BLOCK_N` 128 (was 64), 8 warps (was 4), 3 stages, weight tile
loaded as `(K, N)` with `tl.max_contiguous` hints. Correctness: 15/15, max
absolute error 2.29e-5 (same as v1 — the arithmetic did not change).

| Tensor | rows | fp32 ms | A ms | A speedup | A GB/s | v1 GB/s |
|---|---:|---:|---:|---:|---:|---:|
| gate (576→1536) | 1 | 0.0202 | 0.2055 | **0.10x** | 4.3 | 4.9 |
| gate | 8 | 0.0525 | 0.2080 | **0.25x** | 4.3 | 4.9 |
| up (576→1536) | 8 | 0.0400 | 0.1566 | **0.26x** | 5.7 | 7.8 |
| lm_head (576→49152) | 1 | 0.4560 | 1.6715 | **0.27x** | 17.1 | 20.7 |
| lm_head | 4 | 0.7936 | 1.3914 | **0.57x** | 20.5 | 20.6 |
| lm_head | 8 | 0.8296 | 1.3894 | **0.60x** | 20.5 | 20.5 |

The wider tiles did not raise achieved bandwidth: lm_head stays at ~20.5 GB/s
versus fp32's 247.8 GB/s, and the narrow shapes are slightly slower than v1. So
this is not a tiling-parameter problem — the naive Triton tiled-GEMM formulation is
the wrong shape for decode (rows 1–16), and a decode-specific kernel (vectorised
GEMV, or a fused layer kernel) would be the next real step. The experimental
question "is the v1 gap just bad tile sizes?" is answered: no.

## B — W8A8 with INT8 tensor cores: compile failure, no result

The intent was the one hardware path with a reason to win on a T4: per-row int8
activations, `tl.dot(int8, int8, out_dtype=int32)` (IMMA), then dequantize by both
scales. Triton 3.8.0 fails at compile time on sm_75:

```
File ".../triton/runtime/jit.py", line 902, in _do_compile
    ...
RuntimeError: PassManager::run failed
```

This happens before the kernel produces any output, so there is **no correctness
or timing data for W8A8** and no claim can be made about it. It is a toolchain
limitation (the int8-dot lowering for Turing in this Triton version), not evidence
that INT8 tensor cores would lose. Plausible next routes: an fp16-tensor-core
kernel (int8 weights dequantized to fp16 inside the kernel, fp16 activations, fp32
accumulate — still 4x fewer weight bytes, and Turing's fp16 tensor cores are ~8x
fp32 FMA), inline PTX IMMA, or a Triton version that lowers int8 dot for sm_75.

## What this means for the repo

* No W8A16/W8A8 speed claim is made. The accuracy side (3.98x smaller weights,
  +0.23% CE on CPU) stands as before.
* Two GPU attempts are now documented, both negative for different reasons
  (bandwidth-starved kernel; unsupported int8-dot lowering), each with raw data or
  the exact failure — which is more useful than an unearned speedup claim.
* The remaining candidate with a real chance on a T4 is the fp16-tensor-core
  variant described above, or moving to a GPU with TF32/INT8 support
  (Ampere+) where the hardware path exists.
