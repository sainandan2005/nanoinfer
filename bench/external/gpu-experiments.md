# GPU experiments: W8A16 on a Tesla T4 (negative result)

The engine is fp32 CPU-only. Weight-only int8 cuts the model 3.98x in memory, so the
obvious question is whether keeping weights int8 in GPU memory and dequantizing
inside the matmul turns that saving into speed. Three kernels were written and
measured on a Tesla T4 (sm_75) against the real SmolLM2-135M tensors, with cuBLAS
as the baseline. **None of them beat cuBLAS; no W8A16 speedup is claimed.**

The kernel-only timings below come from committed runs (`w8a16_triton.json`,
`w8a16_v2_triton.json`, `w8a16_v3_triton.json`); cuBLAS baselines use the same
inputs, median of 7×20 launches, cold cache. Common setup: per-output-channel
symmetric int8 weights (fp32 scale per row), decode shapes 576→960 / 576→1536 /
576→49152, rows 1–16.

## Results

| Attempt | Arithmetic | Environment | Correctness | Speed vs cuBLAS fp32 |
|---|---|---|---|---|
| v1 | int8 → fp32 dequant, fp32 FMA, BLOCK_N 64 | Colab, Triton 3.8, torch 2.14 | 12/12 | **0.33–0.60x** (`lm_head`), ~20.7 GB/s |
| v2a | wider tiles (BLOCK_N 128, 8 warps, hints) | same | 15/15 | **0.10–0.60x**, ~20.5 GB/s — no better |
| v2b | W8A8, int8 `tl.dot` (IMMA) | same | — | did not compile (`PassManager::run failed`) |
| v3 | int8 → fp16 dequant, fp16 tensor cores | Kaggle, Triton 3.6, torch 2.11 | 15/15 | **0.09–0.60x** fp32, 0.13–0.24x cuBLAS fp16 |

The clearest numbers, v3 on the only DRAM-bound shape (`lm_head`, 108 MiB fp32 vs
27.2 MiB int8), rows=8: fp32 0.837 ms, kernel 1.405 ms, cuBLAS fp16 0.293 ms. The
kernel reaches ~20 GB/s of weight bandwidth; a mature kernel reaches the memory
system.

## Why they lost

* **It is bandwidth, not arithmetic.** v1, v2a and v3 all plateau at ~20 GB/s on
  `lm_head`; fp32 cuBLAS already runs at 247.8 GB/s (near the T4's ~320 GB/s peak).
  A naive tiled GEMM does not stream the weights efficiently at decode batch sizes.
* **The tiles waste most of the machine.** `tl.dot` needs BLOCK_M ≥ 16, so rows
  1–8 leave 50–94% of the tile's lanes idle, and the narrow shapes (<0.1 ms) are
  launch- and tile-overhead dominated.
* **Turing has no free lunch.** No TF32. No mixed int8×fp32 tensor-core
  instruction, and Triton 3.8 could not lower the int8 variant on sm_75. The fp16
  tensor-core path works but a naive kernel still saturates at ~20 GB/s.
* **The hardware path is real.** cuBLAS fp16 on fp16 weights is 0.24 ms vs fp32's
  0.46 ms on `lm_head` — 2x. Capturing that needs a properly engineered kernel
  (CUTLASS/CuTe, fused layer kernel, vectorised staging), not a one-screen Triton
  matmul; an Ampere+ GPU with TF32/INT8 compiler support is the easier route.

## Accuracy side (unchanged, measured on CPU)

Int8 weights are 3.98x smaller for the 151 matmul tensors, with +0.23% next-token
cross-entropy (top-1 unchanged on 6/6 prompts, greedy token agreement 21/32 on two
prompts). The v3 fp16 compute path costs an additional 0.8–1.7% relative
Frobenius error versus fp32. Raw CPU CSV: `bench/results/quantization.csv`.

## Artifacts

| File | What |
|---|---|
| `w8a16_triton.json` | first W8A16 kernel and its measured result |
| `w8a16_v2_triton.json` | wider tiles + W8A8 compile failure |
| `w8a16_v3_triton.json` | fp16 tensor-core kernel, Kaggle run |
| `notebooks/w8a16_triton_t4.ipynb` | reproducible v1 kernel/benchmark recipe |
