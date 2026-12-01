# W8A16 with fp16 tensor cores on a Tesla T4 (v3): correct, still slower

Third and final naive-Triton attempt. Raw payload:
[`w8a16_v3_triton.json`](w8a16_v3_triton.json). Earlier attempts:
[v1 W8A16](w8a16_triton_result.md), [v2 wider tiles + W8A8](w8a16_v2_triton_result.md).

**Verdict: kernel C is numerically correct (15/15) but slower than cuBLAS for both
comparisons — 0.09–0.60x of cuBLAS fp32, and 0.13–0.24x of cuBLAS fp16.** The
interesting number is the last one: cuBLAS fp16 on *fp16 weights* is 0.24–0.30 ms
on `lm_head`, i.e. **2x faster than cuBLAS fp32** — so Turing's fp16 tensor cores
are a real path; this kernel just does not use them efficiently.

## Environment and method

Kaggle Tesla T4 (sm_75, 40 SMs), Python 3.13.16, torch 2.11.0+cu130, Triton 3.6.0,
driver 580.178.04, numpy 2.1.3. Real SmolLM2-135M-Instruct tensors. Kernel C: int8
weights dequantized to fp16 inside the K loop, fp32 activations cast to fp16
in-kernel, `tl.dot(fp16, fp16, out_dtype=fp32)` (BLOCK_M 16, BLOCK_N 128, BLOCK_K
64, 8 warps, 3 stages). Correctness vs the equivalent torch fp16-operand matmul:
15/15, worst absolute error 7.8e-3 (tolerance 2e-3·peak + 1e-3). Accuracy cost of
the fp16 path vs fp32: **0.8% relative Frobenius on the FFN tensors, up to 1.7% on
`lm_head`**.

## Results (selected; full 15 rows in the JSON)

| Tensor | rows | fp32 ms | kernel ms | cuBLAS fp16 ms | vs fp32 | vs fp16 |
|---|---:|---:|---:|---:|---:|---:|
| gate (576→1536) | 1 | 0.0192 | 0.2038 | 0.0328 | **0.09x** | 0.16x |
| gate | 8 | 0.0505 | 0.2040 | 0.0338 | **0.25x** | 0.17x |
| up (576→1536) | 8 | 0.0362 | 0.1435 | 0.0340 | **0.25x** | 0.24x |
| lm_head (576→49152) | 1 | 0.4580 | 1.8593 | 0.2415 | **0.25x** | 0.13x |
| lm_head | 8 | 0.8370 | 1.4046 | 0.2929 | **0.60x** | 0.21x |
| lm_head | 16 | 0.7040 | 1.4229 | 0.3023 | **0.49x** | 0.21x |

The kernel's achieved int8-weight bandwidth is 4.4–6.2 GB/s on the narrow shapes
and 15.3–20.9 GB/s on `lm_head`, i.e. the same ~20 GB/s ceiling as v1 and v2. The
fp16 tensor-core change did not move it: the bottleneck is the kernel's
occupancy/coalescing and the padded 16-row tile, not the arithmetic path.

## What the three attempts establish

| Attempt | Arithmetic | Result |
|---|---|---|
| v1 | int8 weights → fp32 dequant → fp32 FMA | correct; 0.33–0.60x fp32; ~20 GB/s ceiling |
| v2 A | same, wider tiles + hints | correct; 0.10–0.60x fp32; no bandwidth gain → tiling was not the issue |
| v2 B | W8A8, int8 `tl.dot` (IMMA) | **did not compile** on Triton 3.8/sm_75 (`PassManager::run failed`) |
| v3 C | int8 weights → fp16 → fp16 tensor cores | correct; 0.09–0.60x fp32, 0.13–0.24x fp16 |

A naive Triton tiled GEMM does not compete with cuBLAS for decode-sized matmuls on
this GPU, in any of the three arithmetic variants. The hardware headroom is real
(cuBLAS fp16: 0.24 ms vs fp32 0.46 ms on `lm_head`), but capturing it requires a
properly engineered kernel — CUTLASS/CuTe, a fused layer kernel, persistent
scheduling, vectorised int8/`cp.async` staging, or simply an Ampere+ GPU where TF32
and INT8 tensor cores have first-class compiler support.

## What this means for the repo

* **No W8A16/W8A8 speed claim is made.** The int8 accuracy result (+0.23% CE,
  3.98x smaller) stands; the GPU half is closed as a measured negative result with
  three attempts and a clear reason for each.
* The repo keeps the honest answer: weight-only quantization on CPU is a reference
  (no speed win), and the GPU kernel is an engineering project, not something a
  one-screen Triton kernel wins on a T4. That is a useful thing to be able to state
  with data instead of assuming.
