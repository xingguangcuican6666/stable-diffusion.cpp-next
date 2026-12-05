# DiT profiling, REPACK, and FlashAttention probes

Chinese original: [DiT profiling, REPACK, and FlashAttention probes (Chinese)](./dit_profiling_repack_flash_attn.zh.md)

This document summarizes the Phase 4 measurement work: unified build verification, Q5_K CPU profiling, explicit REPACK benchmarking, and CPU FlashAttention A/B tests.

## Build

A unified build directory was created with both CUDA and llamafile enabled:

```bash
cmake -S <repo> -B <repo>/build-unified \
  -DCMAKE_BUILD_TYPE=Release \
  -DSD_CUDA=ON \
  -DGGML_LLAMAFILE=ON \
  -DCMAKE_CUDA_ARCHITECTURES=native \
  -DGGML_NATIVE=ON \
  -DGGML_CPU_REPACK=ON
cmake --build <repo>/build-unified -j16 --target sd-cli
```

The build compiled `llamafile/sgemm.cpp` and CUDA kernels. `__AVX2__`, `__FMA__`, `__F16C__`, and `__AVXVNNI__` were confirmed with `-march=native`. CPU 1-step and GPU 8-step both worked and did not regress against the earlier binaries.

## Q5_K profiling

For Q5_K, 896x1152, 1 step, PE16:

| op | Share of DiT graph time |
|---|---:|
| MUL_MAT | 69.22% |
| FLASH_ATTN_EXT | 27.05% |
| everything else | <4% |

Compared with the earlier Q5_0 profile, MUL_MAT became relatively cheaper and FlashAttention became the second major CPU hotspot.

## REPACK conclusion

A standalone microbenchmark compared plain CPU buffers with `ggml_backend_cpu_repack_buffer_type()`:

- Q5_K on x86 has no repack traits; putting it into a repack buffer gives no benefit.
- Q4_K has repack traits, but the normal SIMD path is already faster; repack measured 0.82x-0.96x.
- Q4_0 repack measured 1.76x-2.23x but requires extra buffer space.

Conclusion: do not add REPACK to the CPU loading path for the current Q5_K main model.

## CPU FlashAttention

Runtime probe showed the main DiT attention parameters:

- L = 4032 or 4064;
- 30 heads, 30 KV heads;
- head_dim = 128;
- Q = F32, K/V = F16;
- no causal mask;
- tiled path with 64x64 tiles and `simd_gemm`.

`--flash-attn on` was faster than `off`:

| topology | on | off |
|---|---:|---:|
| PE16 | 81.45 s | 90.27 s |
| ALL24 | 83.30 s | 88.76 s |

The off path is not "no attention"; it falls back to two MUL_MAT operators plus softmax and materializes a large score tensor.

See the Chinese original for detailed tables and raw data paths.
