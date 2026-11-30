# W8A16 Triton kernel on a Tesla T4: correct, but slower than cuBLAS (negative result)

The notebook [`notebooks/w8a16_triton_t4.ipynb`](../../notebooks/w8a16_triton_t4.ipynb)
was run on a free Colab Tesla T4 to test the missing half of ADR-16's quantization
argument: keep the weights in int8 *in memory*, dequantize them *inside* the
matmul, and turn the 4x weight-memory saving into time. This is the committed
outcome, raw JSON in [`w8a16_triton.json`](w8a16_triton.json).

**Verdict: the kernel is numerically correct, and it is 1.7–9x slower than the
cuBLAS fp32 matmul it was meant to replace. No W8A16 speedup is claimed.**

## Environment and method

| | |
|---|---|
| GPU | Tesla T4 (Turing, sm_75, 40 SMs, 14,913 MiB, ~320 GB/s peak) |
| Stack | Python 3.13.16, torch 2.14.1+cu130, Triton 3.8.0, driver 580.82.07 |
| Weights | real SmolLM2-135M-Instruct tensors, per-output-channel symmetric int8 via `nanoinfer.quantization.quantize_int8` (no synthetic fallback) |
| Kernel | one program per output tile; BLOCK_M 16 / BLOCK_N 64 / BLOCK_K 64; int8 dequant inside the K loop; fp32 FMA (Turing has no TF32); fp32 accumulation |
| Timing | 10 warmup launches, 7 trials × 20 launches, one `cuda.synchronize()` per trial, median of per-trial means; launch overhead included |
| Correctness | 12/12 checks against `torch.matmul(x, (q.float()*scales).t())`; worst absolute error **2.29e-5**, i.e. **1.4e-6 of the output peak** (tolerance 1e-4·max|y| + 1e-6) |

## Results

`fp32_ms` is `torch.matmul(x, w.t())` (cuBLAS); `w8a16_ms` is the Triton kernel.
Compression is 3.97x for every shape (int8 bytes + one fp32 scale per output row).

| in → out | rows | fp32 ms | W8A16 ms | speedup | fp32 GB/s | W8A16 GB/s |
|---|---:|---:|---:|---:|---:|---:|
| 576→960 | 1 | 0.0213 | 0.1128 | **0.19x** | 103.7 | 4.9 |
| 576→960 | 8 | 0.0348 | 0.1134 | **0.31x** | 63.5 | 4.9 |
| 576→1536 | 1 | 0.0220 | 0.1963 | **0.11x** | 160.9 | 4.5 |
| 576→1536 | 8 | 0.0306 | 0.1143 | **0.27x** | 115.7 | 7.8 |
| 576→49152 | 1 | 0.4570 | 1.3800 | **0.33x** | 247.8 | 20.7 |
| 576→49152 | 8 | 0.8316 | 1.3886 | **0.60x** | 136.2 | 20.5 |

The wide `lm_head` row is the only DRAM-bound shape (108 MiB fp32 vs 27.2 MiB
int8). cuBLAS fp32 already reaches **247.8 GB/s** there — most of the T4's
bandwidth — while the W8A16 kernel reaches **20.7 GB/s**. The 4x fewer bytes are
lost to roughly an order of magnitude lower achieved bandwidth.

## Why it lost (evidence, not excuses)

1. **The kernel is bandwidth-inefficient, not compute-bound.** The achieved
   `w8a16_GB/s` column is the tell: 4.5–20.7 GB/s versus cuBLAS's 63–248 GB/s. The
   saving in bytes only pays off if the kernel approaches the memory system's
   throughput; this one does not.
2. **Rows 1–8 are padded to a 16-row tile** (`BLOCK_M=16` is Triton's minimum for
   `tl.dot`), so 50–94% of the tile's FMA lanes are idle at decode batch sizes.
3. **The narrow shapes are tiny in absolute terms** (fp32 matmul 0.02 ms), so
   launch and tile overhead dominate; a per-matmul kernel cannot amortise them the
   way a fused layer kernel could.
4. **Turing has no shortcut**: no TF32, and no mixed int8×fp32 tensor-core
   instruction. W8A16 must dequantize to fp32 and use FMA, so all the work is in
   the copy/dequant/load path — exactly where a naive Triton kernel is weakest.
5. The comparison is fair to cuBLAS: an fp32 matmul on a bandwidth-bound shape
   with a tuned vendor kernel is a strong baseline, and it won.

## What would change the result

* **A GEMV-style kernel for decode rows**, with vectorised int8 loads, larger
  output tiles, and no padded 16-row MMA tile — this is the shape where the byte
  saving should pay.
* **W8A8 instead of W8A16** to use Turing's INT8 tensor cores (130 TOPS), at the
  cost of activation quantization and an accuracy budget to measure.
* **CUTLASS/cuBLASLt** or a fused layer kernel (dequant + matmul + bias) instead of
  a bare Triton matmul, to amortise launch overhead across a layer.
* **CUDA graphs** to remove per-launch overhead from the 0.02 ms shapes.

None of that is claimed here. The committed fact is the one above: the accuracy
half of ADR-16 is measured (3.98x smaller, +0.23% CE), and the speed half remains
open — this kernel does not deliver it on a T4.
