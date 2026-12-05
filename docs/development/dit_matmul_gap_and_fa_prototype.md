# DiT MUL_MAT gap check and FlashAttention prototype

Chinese original: [DiT MUL_MAT gap check and FlashAttention prototype (Chinese)](./dit_matmul_gap_and_fa_prototype.zh.md)

This document summarizes the Phase 5 diagnostic work and the standalone CPU FlashAttention prototype. It is an experiment note, not evidence that a new kernel is ready to merge.

## MUL_MAT gap check

Temporary instrumentation grouped DiT MUL_MAT nodes by `(src0 type, ne00, ne01, ne11)` and also recorded activation quantization time. The main finding was that the apparent multi-second activation-quantization cost was a measurement error.

### Important correction

The previously reported `quant_us=11.59 s` (PE16) and `9.35 s` (P8) were **CPU-seconds accumulated by all worker threads**, not wall-clock time.

Corrected wall-clock estimates:

| topology | raw thread-sum | corrected wall-clock |
|---|---:|---:|
| PE16 | 11.59 s | about 0.72 s |
| P8 | 9.35 s | about 1.17 s |

A standalone `quantize_row_q8_K` microbenchmark over about 0.419 GB of FP32 input measured:

| topology | min time | bandwidth |
|---|---:|---:|
| P8 | 20.7 ms | 20.3 GB/s |
| PE16 | 15.6 ms | 27.0 GB/s |

For the 160 Q5_K nodes, about 13.31 GB of FP32 activations are read, implying roughly 0.5-0.7 s of real wall-clock quantization. Therefore, there is no multi-second lossless optimization opportunity here.

Other observations:

- No suspicious FP16/BF16 heavy layers were found. Of 162 instrumented MUL_MAT nodes, 160 were Q5_K x F32 and only two were tiny non-Q5_K layers.
- F32 -> Q8_K quantization happens once per MUL_MAT node, not inside the chunk loop.
- The x86 `quantize_row_q8_K()` wrapper in `arch/x86/quants.c` calls the scalar reference implementation; it is not an AVX2 vector quantizer.
- P/E imbalance and barrier waiting are secondary effects; the dominant explanation for the earlier ~19 s gap is sustained-load frequency drop plus measurement attribution.

## Standalone FlashAttention prototype

A standalone harness `test/fa_cpu_v1.cpp` in the experiment tree reproduced the ggml tiled path and implemented a naive AVX2/FMA v1 prototype:

- tasks are `(head, q_tile)` pairs with `std::atomic` work claiming;
- K/V are unpacked once per task into F32 buffers;
- QK^T and PV use ggml's `simd_gemm` 6x16 microkernel;
- online softmax uses FP32 scalar exp in the first prototype.

Small-shape numerical validation was good (`rel_l2 ~ 2e-7`, `cos ~ 1.0`). Large-shape v1 met the numerical target but was slower than native ggml:

| L | topology | ggml native min | fa_v1 min | speedup |
|---:|---|---:|---:|---:|
| 4032 | PE16 | 422 ms | 657 ms | 0.64x |
| 4064 | PE16 | 431 ms | 990 ms | 0.62x |

Reasons include repeated K/V unpack and transpose, intermediate buffers, and thread-pool creation overhead. The optional VNNI INT8-QK variant was not implemented because v1 had not yet matched the optimized native kernel.

## Recommendation

- Do not treat activation quantization as a multi-second optimization target.
- If FlashAttention work continues, first match ggml's tiled data layout, use a persistent worker pool, and keep K/V converted per head; only then consider VNNI-QK.
- Algorithm-level options such as fewer sampling steps or caching remain outside this low-level prototype.
