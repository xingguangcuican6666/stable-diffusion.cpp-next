# CPU conv2d optimization notes

Chinese original: [CPU conv2d optimization notes (Chinese)](./cpu_conv2d_optimization.zh.md)

This document summarizes the optional CPU convolution path added in this fork. It is intended as an experiment and engineering note, not as a change of the default inference route.

## Scope

- Target: VAE decoder convolution on x86 CPUs with AVX2/FMA.
- Trigger: `--conv-direct vae=on`.
- Default: automatic CPU conv-direct remains disabled. Native ggml convolution is still used unless the option is explicitly enabled.
- Final code checkpoint in the experiment: `95d9437`, based on v1 checkpoint `f039ca5`.
- `ggml/` submodule was not modified by this work.

## Dispatcher

`src/core/cpu/conv2d.cpp` uses three mutually exclusive routes:

1. **Winograd F(2x2, 3x3)** for suitable 3x3, stride=1, pad=1 convolutions with F16 weights and F32 activations. Large IC/OC and spatial sizes are required.
2. **AVX2 6x16 implicit GEMM** for other large convolutions, including up.0 and selected small-output convolutions.
3. **Native ggml convolution** as fallback for conv_in, 1x1 layers, and shapes outside the optimized gates.

The implementation uses a shared `WeightCache` LRU with a 300 MiB budget and a `pack_kind` field so implicit-GEMM and Winograd packs do not collide. Parallelism uses ggml's native CPU thread pool through `ggml_ext_cpu_parallel_v1` plus atomic dynamic task claiming; nested OpenMP is avoided.

Debug switches:

- `SD_CONV2D_DISABLE=1`: disable all direct convolution extensions.
- `SD_CONV2D_NO_WINOGRAD=1`: disable Winograd, falling back to v1 implicit GEMM where available.
- `SD_CONV2D_TRACE=1`: print route decisions.

## Measured results

Representative E2E measurements from the original experiment (896x1152, 1 step, i7-14650HX):

| Scenario | Original | v1 | v2 / final | Speedup vs original |
|---|---:|---:|---:|---:|
| Full P8, no tiling | 110.08 s | 36.68 s | **27.54 s** | 4.00x |
| Full P16, no tiling | 120.10 s | 36.13 s | **25.16 s** | 4.77x |
| Tiled P8 | 149.09 s | 124.32 s | **96.87 s** | 1.54x |
| Tiled DEF16 | 145.19 s | 109.35 s | **88.82 s** | 1.63x |

The v2 Winograd route provides the final improvement over v1 for the large 3x3 decoder convolutions. The experimental AVX-VNNI W8A8 INT8 variant was evaluated separately and was not merged because it did not meet the required speed threshold.

## Stability and caveats

- CPU conv-direct auto remains off.
- The extension is opt-in via `--conv-direct vae=on`.
- Do not assume the microkernel gains transfer to every model; routing is shape-dependent.
- The measurements above are for the original experimental setup and hardware. Always re-run A/B tests on a new machine or model.

See the Chinese original for the full historical report, including the complete phase logs and validation details.
