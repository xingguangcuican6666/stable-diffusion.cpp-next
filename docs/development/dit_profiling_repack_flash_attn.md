# DiT Phase 4 摸底报告 — 统一构建、Q5_K op 画像、REPACK 与 CPU FlashAttention 探针

日期：2026-12-05
硬件：i7-14650HX（8P+8E，AVX2/FMA/F16C/AVX-VNNI）+ RTX 5060 Laptop（7742 MiB）
纪律：本阶段**只做测量与探针**；主仓 HEAD = `95d9437`，`ggml/` = `a30080c0`，工作树均干净；未改 `perf_event_paranoid`、governor、CPU `conv-direct auto`；未覆盖原 `meowarch_zimage_pack/`，未删除 `tempt/` 文件。按用户裁决，**像素级 PSNR/SSIM 不作为 DiT 量化门禁**，本报告中的图像相似度仅作观测。

模型：
- 主力：`/run/media/xingguangcuican/Project/tempt/z_image_turbo_meowv2_fp16-q5_K.gguf`
- 备选：`/run/media/xingguangcuican/Project/tempt/z_image_turbo_meowv2_fp16-q4_K.gguf`
- LLM/VAE 沿用 pack：`meowarch_zimage_pack/text_encoders/Qwen3-4B-Instruct-2507-Q4_K_M.gguf`、`meowarch_zimage_pack/vae/ae.safetensors`
- 统一 prompt：`meowarch_ceo, a cute illustrated character portrait, detailed face, soft lighting`，seed 42，CFG 1.0，896×1152。
- 线程掩码：PE16 = `0,2,4,6,8,10,12,14,16-23` + `-t 16`；ALL24 = `0-23` + `-t 24`。

---

## 0. 结论速览

| 项 | 结果 |
|---|---|
| FP16 safetensors 体积 | “9.9 GB、比 BF16 小 2.4 GB”与实际 stat 不符：BF16 与 FP16 均 **12,309,866,400 / 12,309,870,080 B（约 12.31 GB）**，只差 3,680 B header。真正缩小的是量化 GGUF（Q5_K 4.23 GB、Q4_K 3.47 GB）。 |
| FP16 是否漏层/误截断 | 453/453 key、shape、data_offsets 完全一致；原 453×BF16 → **150 个 `layers.*` F16 + 303 个非目标张量仍 BF16**；每个元素仍 2 字节，未截断。 |
| Unified build | 新建 `build-unified/`，`SD_CUDA=ON + GGML_LLAMAFILE=ON + GGML_CPU_REPACK=ON + GGML_NATIVE=ON` 成功；CPU1-step 与 GPU8-step 均出图且相对旧 build 不退化。 |
| Q5_K 83 s/step 画像 | PE16，1-step sampling 80.94 s（插桩版）；DiT graph 聚合 **MUL_MAT 69.2%、FLASH_ATTN_EXT 27.1%**，其余 op 合计 <4%。瓶颈已从 Phase1 Q5_0 的“MUL_MAT 86% + FA 9%”转为 **GEMM 仍是主项，但 FA 权重显著上升**。 |
| REPACK 探针 | Q5_K 在 x86 上**没有 repack traits**（`w->extra == nullptr`），放 repack buffer 无收益；Q4_K 虽有 traits，但 plain 已走高效 SIMD，repack 反而 0.82–0.96×；仅 Q4_0 命中 8×8 repack，1.76–2.23× 但增加 7–18.8 MiB/权重。**不建议为主力 Q5_K 路线接入 E2E repack**。 |
| CPU FlashAttention | Z-Image DiT 主体：`q [128,4032/4064,30,1] F32`、`k/v [128,4032/4064,30,1] F16`，head_dim=128、30 heads；`use_split_kv=0`，`use_tiled=1`，落点 `ggml_compute_forward_flash_attn_ext_tiled()` 内 `simd_gemm`。on/off A/B：PE16 81.45 s vs 90.27 s（on 快 9.7%），ALL24 83.30 s vs 88.76 s（on 快 6.2%）。 |
| 下一步建议 | 若继续底层优化：优先 **CPU FlashAttention**（已占 ~27% 且有明确 F16→F32 tile 转换/64×64 GEMM 空间）；REPACK 对 Q5_K 无意义；算法层（步数/TeaCache）收益上限更高但属于模型级方案，需另行授权。 |

---

## 1. 纪律与状态

- 主仓：`git -C /home/xingguangcuican/下载/stable-diffusion.cpp status --short` 为空；HEAD `95d9437`。
- 子模块：`git -C .../ggml status --short` 为空；HEAD `a30080c0`。
- 临时插桩：
  - `ggml/src/ggml-cpu/ggml-cpu.c`（op timing，约 106 行）采完已 `git checkout --` 还原；随后重建 `build-unified` 为干净二进制。
  - `src/core/ggml_extend.cpp`、`ggml/src/ggml-cpu/ops.cpp`（FlashAttention 参数探针）由 `test/run_p4_fa_probe.sh` 自动插入、运行后 trap 还原并重建。
- 新二进制/测试产物只在 `build-unified/` 与 `test/`；未改两个旧 build 的缓存。
- 未改系统参数；未改 conv-direct auto；未覆盖/删除 pack 与 tempt 保护文件。

## 2. FP16 safetensors 体积与完整性核查

Python 读取 safetensors header（无大 tensor 载入）：

| 文件 | 大小 (B) | header (B) | tensor 数 | dtype 分布 | data 区 (B) |
|---|---:|---:|---:|---|---:|
| `z_image_turbo_bf16.safetensors` | 12,309,866,400 | 48,920 | 453 | 453 BF16 | 12,309,817,472 |
| `z_image_turbo_meowv2_bf16.safetensors` | 12,309,866,400 | 48,920 | 453 | 453 BF16 | 12,309,817,472 |
| `z_image_turbo_meowv2_fp16.safetensors` | 12,309,870,080 | 52,600 | 453 | 303 BF16 + 150 F16 | 12,309,817,472 |

关键结论：
1. 三者 key 集合相同；FP16 文件与 BF16 文件逐 key 的 `shape`、`data_offsets` **0 差异**；offset 错误 0。
2. FP16 仅把 150 个 `layers.*` 合并权重从 BF16 标为 F16，全部非 `layers.*` 张量仍 BF16；BF16/F16 都是 2 字节/元素，safetensors 大小不会缩小。
3. 文件大小仅多 3,680 B，来自 dtype 字符串由 `BF16`（4 字符）变 `F16`（3 字符）但 JSON header 中多处字段/填充变化的净结果。
4. 用户记忆中的“9.9 GB”更可能是 GGUF/磁盘显示的混记；实际 FP16 safetensors 是 12.31 GB，变小的是量化后的 GGUF（Phase3 已记录 Q5_K 4.23 GB / Q4_K 3.47 GB）。

## 3. 统一构建（CUDA + LLAMAFILE）与不退化验证

### 3.1 配置与编译证据

```bash
ROOT=/home/xingguangcuican/下载/stable-diffusion.cpp
cmake -S "$ROOT" -B "$ROOT/build-unified" -G "Unix Makefiles" \
  -DCMAKE_BUILD_TYPE=Release -DSD_CUDA=ON -DGGML_LLAMAFILE=ON \
  -DCMAKE_CUDA_ARCHITECTURES=native -DGGML_NATIVE=ON \
  -DGGML_CPU_REPACK=ON -DSD_BUILD_EXAMPLES=ON
cmake --build "$ROOT/build-unified" -j16 --target sd-cli
```

- CMakeCache：Release、`SD_CUDA=ON`、`GGML_LLAMAFILE=ON`、`GGML_NATIVE=ON`、`GGML_CPU_REPACK=ON`、`CMAKE_CUDA_ARCHITECTURES=native`（configure 解析为 `120a-real`）。顶层 `SD_CUDA=ON` 内部传递 `GGML_CUDA=ON`，故 cache 中没有独立 `GGML_CUDA:BOOL` 行；运行日志 `ggml_cuda_init: found 1 CUDA devices` 与 `libggml-cuda.a` 构建成功是实际证据。
- `ggml-cpu` flags：`-DGGML_USE_CPU_REPACK -DGGML_USE_LLAMAFILE -DGGML_USE_OPENMP`。
- `compile_commands.json` 中 `llamafile/sgemm.cpp` 出现 3 次；构建日志含 `[33%] Building CXX object ... /ggml-cpu/llamafile/sgemm.cpp.o`。
- 预处理确认：`__AVX2__=1`、`__FMA__=1`、`__F16C__=1`、`__AVXVNNI__=1`（`GGML_NATIVE=ON → -march=native`）。
- 未设显式 `GGML_AVX_VNNI=ON`：与两个旧 build 保持同一 ISA 基线，VNNI 靠 native 宏在 llamafile sgemm 内命中。

### 3.2 CPU/GPU A/B

命令统一：`--diffusion-model <Q5_K/Q4_K> --llm <pack LLM> --vae <pack VAE> --backend cpu|diffusion=cuda0 -t 16|24 -W 896 -H 1152 --steps 1|8 --cfg-scale 1.0 --seed 42 --conv-direct vae=on --flash-attn on -p <PROMPT>`；静态模型不传 LoRA。RSS 由 `test/run_p4_with_rss.sh` 轮询 `/proc/$pid/status` 取得。

| 组 | 二进制 | 1-step/8-step sampling | 峰值 RSS | 备注 |
|---|---|---:|---:|---|
| Q5_K 1-step PE16 | `build-unified` | **79.53 s** | 5,239,228 KB | 主力配置 |
| Q5_K 1-step PE16 | `build-llamafile` | 83.25 s | 4,855,612 KB | 对照，+4.7% 慢 |
| Q5_K 1-step ALL24 | `build-unified` | 83.48 s | 5,247,280 KB | |
| Q5_K 1-step ALL24 | `build-llamafile` | 82.95 s | 4,866,272 KB | 对照，+0.6% 慢 |
| Q5_K 8-step GPU | `build-unified` | 14.42 s | 1,628,324 KB | 主力配置 |
| Q5_K 8-step GPU | `build` | 14.26 s | 1,652,348 KB | 对照，+1.1% 慢 |
| Q4_K 1-step PE16 | `build-unified` | 81.84 s | 4,488,148 KB | 备选快检 |

- 功能：7 组全部 exit 0、出图、无 OOM/fallback。
- 画质观测（非门禁）：unified vs 对照同图 PSNR = 99.00 dB / SSIM = 1.000000（完全一致），证明编译配置改变没有改变数值路径。
- 判定：CPU PE16 +4.7%（在 5% 门内），ALL24 +0.6%；GPU +1.1%；统一二进制**通过不退化验证**。RSS 差异来自构建/后端注册与一次性内存布局，未影响功能。

## 4. Q5_K 单步 op 耗时画像

### 4.1 方法

临时改 `ggml/src/ggml-cpu/ggml-cpu.c` 的 `ggml_graph_compute_thread()`：
- `SD_DIT_PROFILE=1` 时启用；只在 `state->ith == 0` 用 `ggml_time_us()` 包裹 `ggml_cpu_try_fuse_ops()` / `ggml_compute_forward()`，计时延续到该节点后的 `ggml_barrier()`，避免跨 op 归属；
- 每个 graph 输出 `[SDPROFILE_GRAPH] nodes/us/fa/max_mulmat_m`，并打印该 graph 的 `[SDPROFILE_OP]` 聚合；用 `max_mulmat_m >= 3000` 筛出 DiT 大 graph，排除 TE/VAE 段；
- `FLASH_ATTN_EXT` 节点另打印 Q/K/V 的 `ne/type/nb/dst_ne`；
- 采完立即 `git checkout -- ggml/src/ggml-cpu/ggml-cpu.c` 并重建干净二进制，双 `git status` 确认空。

采集：PE16、Q5_K、896×1152、1-step、`--backend cpu --conv-direct vae=on --flash-attn on`、`SD_DIT_PROFILE=1`；日志 `test/logs/p4_profile_q5k_pe16.log`。

### 4.2 结果

- 未插桩同类运行 sampling 80.94 s（本次插桩版日志），插桩版 graph 聚合 79.02 s；与 Phase3 无插桩 83.14 s 同一量级。
- 101 个 profile graph，其中 98 个判定为 DiT graph（MUL_MAT 最大 M≈4032）。DiT graph 总耗时 76.86 s。

| op | DiT 聚合耗时 | 占 DiT graph | 节点数 |
|---|---:|---:|---:|
| **MUL_MAT** | **53.204 s** | **69.22%** | 201 |
| **FLASH_ATTN_EXT** | **20.787 s** | **27.05%** | 33 |
| SCALE | 0.885 s | 1.15% | 233 |
| RMS_NORM | 0.510 s | 0.66% | 132 |
| GLU | 0.469 s | 0.61% | 33 |
| ADD | 0.362 s | 0.47% | 103 |
| CPY | 0.233 s | 0.30% | 66 |
| CONT | 0.171 s | 0.22% | 170 |
| MUL | 0.165 s | 0.22% | 64 |
| 其他 | <0.03 s | <0.05% | — |

- 与 Phase1 Q5_0 对比：MUL_MAT 从 ~86% 降到 ~69%（Q5_K SIMD 加速），FLASH_ATTN_EXT 从 ~9.4% 升到 ~27%，**Attention 已成为第二大且唯一值得单独优化的 CPU op**。
- 全图（含 TE/VAE）聚合为 MUL_MAT 67.6%、FLASH_ATTN 28.5%；VAE 段的 FA（L=16128、head_dim=512）只用 1 个节点，耗时 1.74 s，不主导 DiT 结论。
- 注意：插桩的 thread-0 自用时间含 barrier 等待，绝对值仅作排序；占比与 Phase1 同口径可比。

## 5. 探针 A：CPU REPACK 微基准

### 5.1 实现

- 新文件 `test/bench_dit_repack.cpp`，CMake 目标 `bench_dit_repack`，`target_compile_definitions(... GGML_MAX_NAME=160)` 与 ggml 库 ABI 对齐（首次运行因 ABI 不匹配导致 `tensor->extra` 读错、traits 全 0，已修正后重跑）。
- 普通组：权重张量由普通 CPU buffer 分配；repack 组：`ggml_backend_cpu_repack_buffer_type()` + 显式 `ggml_backend_buft_alloc_buffer()` + `ggml_backend_tensor_alloc()`；Q4_0 按 8×8 repack 块放大 1.89× 手动多分配，避免越界。
- x/out 留在普通 ggml context；权重数据先 `ggml_quantize_chunk()` 到临时缓冲，再按 `w->extra` 是否为 traits 决定走 `ggml_backend_tensor_set()`（触发 repack）还是直接 `memcpy`。
- 输出包含 `buft_name`、`traits`、`min_ms`、`gflops`、`buf_size - nbytes`、`rss_kb`；日志同时有 `repack: repack tensor ... with q4_K_8x8 / q4_0_8x8` 证明命中。
- 平台：`avx2=1 avx_vnni=1`；统一 build 链接库。

### 5.2 结果（5 次取 min）

| topology | shape | type | traits | plain ms | repack ms | speedup | 额外 buffer |
|---|---|---|---:|---:|---:|---:|---:|
| PE16 | 3840×10240 | Q5_K | 0 | 250.67 | 248.16 | 1.01× | ~0 |
| PE16 | 3840×10240 | Q4_K | 1 | 249.38 | 272.69 | **0.92×** | ~0 |
| PE16 | 3840×10240 | Q4_0 | 1 | 508.81 | 274.11 | **1.86×** | 18.8 MiB |
| PE16 | 3840×3840 (QKV) | Q5_K | 0 | 95.23 | 95.99 | 0.99× | ~0 |
| PE16 | 3840×3840 (QKV) | Q4_K | 1 | 94.64 | 105.49 | **0.90×** | ~0 |
| PE16 | 3840×3840 (QKV) | Q4_0 | 1 | 201.78 | 107.01 | **1.89×** | 7.0 MiB |
| PE16 | 10240×3840 | Q5_K | 0 | 256.01 | 286.89 | 0.89× | ~0 |
| PE16 | 10240×3840 | Q4_K | 1 | 255.98 | 281.06 | **0.91×** | ~0 |
| PE16 | 10240×3840 | Q4_0 | 1 | 716.02 | 406.20 | **1.76×** | 18.8 MiB |
| ALL24 | 3840×10240 | Q5_K | 0 | 263.16 | 251.22 | 1.05× | ~0 |
| ALL24 | 3840×10240 | Q4_K | 1 | 253.33 | 282.62 | **0.90×** | ~0 |
| ALL24 | 3840×10240 | Q4_0 | 1 | 749.35 | 336.48 | **2.23×** | 18.8 MiB |
| ALL24 | 3840×3840 (QKV) | Q5_K | 0 | 102.63 | 94.93 | 1.08× | ~0 |
| ALL24 | 3840×3840 (QKV) | Q4_K | 1 | 100.14 | 104.56 | 0.96× | ~0 |
| ALL24 | 3840×3840 (QKV) | Q4_0 | 1 | 277.33 | 143.84 | **1.93×** | 7.0 MiB |
| ALL24 | 10240×3840 | Q5_K | 0 | 305.42 | 307.99 | 0.99× | ~0 |
| ALL24 | 10240×3840 | Q4_K | 1 | 255.78 | 310.44 | **0.82×** | ~0 |
| ALL24 | 10240×3840 | Q4_0 | 1 | 709.85 | 398.23 | **1.78×** | 18.8 MiB |

完整数据：`test/results/p4_repack_{pe16,all24}.txt`。

### 5.3 判定

1. **Q5_K 在 x86 AVX2 下没有 repack traits**：`ggml_repack_get_optimal_repack_type()` 对 Q5_K 只有 NEON 分支（`repack.cpp:5055-5065`），因此放 repack buffer 后 `w->extra == nullptr`，仍走普通 `ggml_vec_dot_q5_K_q8_K`，无收益。这也解释了 Phase2 中“E2E Q5_K 已很快但不是 repack 功劳”。
2. **Q4_K 的 repack 反而变慢**：普通 Q4_K 已是 ~1000–1250 GFLOPS 的 SIMD 路径，repack 8×8 未带来收益，PE16 0.90–0.92×、ALL24 0.82–0.96×。
3. **Q4_0 的 repack 确有收益**（1.76–2.23×），但代价是每份权重额外 7–18.8 MiB，且 Q4_0 原始精度/基线速度都不适合作为当前主力。
4. 结论：**不值得为 Q5_K 主力模型在 stable-diffusion.cpp CPU 加载路径接入 `ggml_backend_cpu_repack_buffer_type()`**。若未来改用 Q4_0，再单独评估 E2E 改造（落点 `src/model_manager.cpp:1671 params_buffer_type_for()`，本阶段未改）。
5. 注意：这是人工构造的 repack 微基准，证明的是 kernel 上限；E2E 当前不会自动走 repack（Phase2 已证实）。

## 6. 探针 B：CPU FLASH_ATTN_EXT 参数、落点与 on/off A/B

### 6.1 静态调用链与参数

- Z-Image 配置：`hidden_size=3840`、`head_dim=128`、`num_heads=num_kv_heads=30`、`patch_size=2`；`qkv` 权重 `[3840,11520] = (30+30+30)*128`。
- 调用链：`z_image.hpp:247` → `rope.hpp:1099 Rope::attention()` → `ggml_ext_attention_ext()`（`src/core/ggml_extend.cpp:624`）→ `build_kqv()` 在 `:721` 构造 `ggml_flash_attn_ext()`。
- 应用层强制：`q=F32`，`k/v` 与 `mask` 转 `F16`；输出 `GGML_PREC_F32`；off 时走 `MUL_MAT(k,q)+SOFT_MAX+MUL_MAT(v,kq)` fallback。
- CPU 底层：`ggml-cpu.c:2039` → `ops.cpp:9476 ggml_compute_forward_flash_attn_ext()` → `:9336 _f16()`；`use_split_kv=0`（neq1≫1），`use_tiled=1`（q F32、k/v F16、neq1≥64），落点 `:8968 _tiled()`，两次 `simd_gemm()` 在 `:9161 / :9224`，tile 为 Q=64、KV=64（`common.h:9-10`）；每 tile 有 K/V F16→F32 重排（`:9148-9158 / :9211-9217`）。

### 6.2 运行时探针

`test/run_p4_fa_probe.sh` 临时插桩 `ggml_extend.cpp` 和 `ops.cpp`，采后 trap 自动还原并重建；日志 `test/logs/p4_fa_probe.log`。

| 场景 | L_q/L_k | heads / kv_heads | d_head | Q/K/V dtype | scale | CPU path |
|---|---:|---:|---:|---|---:|---|
| DiT 主体 | 4032 / 4064 | 30 / 30 | 128 | F32 / F16 / F16 | 11.313708 | `neq1=4032/4064, neq2=30, neq3=1, split=0, ref=0, tiled=1` |
| DiT refiner | 32 / 32 | 30 / 30 | 128 | F32 / F16 / F16 | 11.313708 | split=0, tiled=0（短序列走 one_chunk） |
| VAE attention | 16128 | 1 | 512 | F32 / F16 / F16 | 0.044194 | split=0, tiled=1（head_dim=512） |
| Text/refiner | 25 / 25 | 32 / 8 | 128 | F32 / F16 / F16 | 0.088388 | GQA 8 kv heads，mask=1 |

主体不含 split-KV；GQA 比为 1（30/30），没有 KV 压缩收益；head 数 30 非 8 倍数，线程按 `nr=neq1*neq2` 分块。

### 6.3 on/off A/B

同二进制、同 Q5_K、同 prompt/seed、CPU 1-step，各跑 PE16 与 ALL24：

| topology | `--flash-attn on` | `--flash-attn off` | on 相对 off | 峰值 RSS on/off |
|---|---:|---:|---:|---:|
| PE16 | **81.45 s** | 90.27 s | 快 9.7% | 5,238,904 / 7,154,600 KB |
| ALL24 | **83.30 s** | 88.76 s | 快 6.2% | 5,248,744 / 7,161,836 KB |

- off 路径不是“没有 attention”，而是退化为两个大 MUL_MAT + SOFT_MAX，且额外物化 `[N*heads,L_q,L_k]` scores，峰值 RSS 高约 1.9 GB。
- 图像观测（非门禁）：on vs off PE16 PSNR 26.65 dB / SSIM 0.979；ALL24 26.65 dB / 0.979，说明累加顺序/数值路径不同但不空白、不 NaN。
- 优化判据：on 比 off 快，且 DiT FA 已占 27%，**CPU FlashAttention 有继续优化价值**；收益上限来自 FA 自身：若把 20.8 s 的 FA 降一半，单步理论省 ~10 s（约 12%）。

## 7. 待审核决策

请在审核后拍板下一步方向：

1. **先重写 CPU FlashAttention**（当前数据最支持）：针对 tiled 路径的 K/V F16→F32 tile 重排与 64×64 `simd_gemm`，目标把 20.8 s 的 FA 时间压缩；收益上限约单步 10–15%。
2. **先做算法层加速**（步数减少 / TeaCache）：不属底层 kernel，但可能带来更大单图收益；需要单独授权与画质人工验收流程。
3. **REPACK 接入**：本报告数据显示对主力 Q5_K 无收益，不建议作为下一步。

## 8. 复现与数据索引

- safetensors header 核查：本文件 §2 表格（Python 只读 header）。
- Unified build：`build-unified/CMakeCache.txt`、`build-unified/ggml/src/CMakeFiles/ggml-cpu.dir/flags.make`、`build-unified/compile_commands.json`。
- E2E 日志/图：`test/logs/p4_u_q5k_{uni,llama,base}_{pe16,all24,gpu8}*.log/.png`、`test/logs/p4_u_q4k_uni_pe16.*`。
- op 画像：`test/logs/p4_profile_q5k_pe16.log`；插桩已还原。
- repack 探针：`test/bench_dit_repack.cpp`、`test/build-unified/bench_dit_repack`、`test/results/p4_repack_{pe16,all24}.txt`。
- FA 探针脚本与日志：`test/run_p4_fa_probe.sh`、`test/logs/p4_fa_probe.log`、`test/logs/p4_fa_{on,off}_{pe16,all24}.log/.png`。
- RSS 辅助：`test/run_p4_with_rss.sh`。
