# DiT MUL_MAT gap check and FlashAttention prototype (Chinese)


> **Correction (2026-12-05):** The `quant_us=11.59 s / 9.35 s` figures in this report were CPU-seconds summed by all ggml worker threads, not wall-clock time. Corrected wall-clock is about 0.72 s (PE16) and 1.17 s (P8); a standalone `quantize_row_q8_K` microbench measures ~20 GB/s (P8) and ~27 GB/s (PE16), implying ~0.5–0.7 s for the 13.31 GB of activations. Therefore activation quantization is not a multi-second lossless optimization opportunity.

日期：2026-12-05
硬件：i7-14650HX（8P+8E，AVX2/FMA/F16C/AVX-VNNI）+ RTX 5060 Laptop
基线：主仓 `95d9437`，`ggml/` `a30080c0`；所有插桩已还原，`build-unified` 已重编为干净二进制。
纪律：未改主仓业务代码与 ggml 永久代码；未改 `perf_event_paranoid`、governor、CPU conv-direct auto；未覆盖 pack，未删 tempt 文件。PSNR/SSIM 按用户裁决不再作为 DiT 量化门禁。

统一 E2E 参数：
- 模型：`/run/media/xingguangcuican/Project/tempt/z_image_turbo_meowv2_fp16-q5_K.gguf`
- LLM/VAE：pack 内 `Qwen3-4B-Instruct-2507-Q4_K_M.gguf` / `ae.safetensors`
- 896×1152，1-step，seed 42，CFG 1.0，`--conv-direct vae=on --flash-attn on`
- prompt：`meowarch_ceo, a cute illustrated character portrait, detailed face, soft lighting`
- P8=`0,2,4,6,8,10,12,14`；PE16=`0,2,4,6,8,10,12,14,16-23`；ALL24=`0-23`

---

## 0. 结论速览

| 项 | 结果 |
|---|---|
| 任务 B：形状/dtype | PE16/P8 插桩均只发现 **10 个 key / 162 个 DiT MUL_MAT 节点**，其中 160 个为 Q5_K×F32，1 个 BF16 patch embedding、1 个 F32 输出层；没有发现异常大的 FP16/BF16 重层。 |
| 任务 B：量化开销 | Q5_K F32→Q8_K 激活量化累计约 **PE16 11.59 s、P8 9.35 s**；是最大单项软件开销，约占大 MUL_MAT 墙钟的 20%。 |
| 任务 B：P/E 负载 | `ith=0/5/10/11/12/13/14` 等落在 P 核，`ith=1/2/3/4/6/7/8/9/15` 落在 E 核；各线程 pure compute 接近，P 核外部 barrier 等待略高，但插桩数值受全局 key 竞争污染，不作为强证据。 |
| 任务 B：频率 | E2E 期间 P 核中位约 2.36 GHz、E 核 2.00 GHz；短 bench P 核 p90 3.40 GHz、E 核 3.70 GHz。持续满载确实压低频率，估算时间损失 **约 12–17 s**，是 ~19 s 落差的主要来源。 |
| 任务 B：~19 s 去向 | 激活量化 11.6 s（软件可优化）+ 降频 12–17 s（硬件/调度相关）+ barrier/P-E 不均数秒级（受插桩噪声影响）+ 少量非 Q5_K 层（可忽略）；这些项有重叠，报告中给区间而非强行凑数。 |
| 任务 A：ggml baseline | 独立 harness 复现 tiled path。4032：PE16 min 422 ms、ALL24 416 ms；4064：PE16 431 ms、ALL24 426 ms，接近用户预期 600–650 ms 的同一量级。 |
| 任务 A：v1 结果 | v1 数值达标（小 L rel_l2≈2e-7；大 L cos≈1.0，rel_l2≤4.5e-4），但当前实现比 ggml **慢 1.5–2×**：4032 PE16 657 ms vs 422 ms；4064 PE16 990 ms vs 431 ms。主要原因是每任务重复 F16→F32 解包、Q/K tile 转置写回、std::thread 动态创建开销。 |
| 任务 A：v2 | 本轮未完成独立 VNNI-QK 实现；鉴于 v1 尚未追平原生的高效 tiled `simd_gemm`，不建议在未优化 v1 前推进 v2。 |
| 下一步建议 | 软件侧优先：减少激活量化（B 中 11.6 s）；FA 侧若要继续，应先复用 ggml `simd-gemm.h` 的同一 tile 布局并做 head-K/V 常驻缓存，避免当前 v1 的重复解包/转置；算法层（步数/TeaCache）上限更高。 |

---

## 1. 纪律与状态

- 插桩文件：`ggml/src/ggml-cpu/ggml-cpu.c`、`ggml/src/ggml-cpu/tiled/tiled.cpp`。
- 采后执行：
  ```bash
  git -C /home/xingguangcuican/下载/stable-diffusion.cpp/ggml checkout -- \
    src/ggml-cpu/ggml-cpu.c src/ggml-cpu/tiled/tiled.cpp
  cmake --build /home/xingguangcuican/下载/stable-diffusion.cpp/build-unified -j16 --target sd-cli
  ```
- 最终验证：`git -C ROOT status --short`、`git -C ROOT/ggml status --short` 均为空；HEAD 分别 `95d9437` / `a30080c0`；`strings build-unified/bin/sd-cli | grep -E 'SD_P5_MATMUL_PROFILE|P5_MM_KEY'` 为空。
- 独立原型只在 `test/fa_cpu_v1.cpp`、`test/CMakeLists.txt`、`test/build-unified/`。

## 2. 任务 B：MUL_MAT 隐性落差诊断

### 2.1 方法

临时插桩：
- `ggml_graph_compute_thread()` 中对 `GGML_OP_MUL_MAT` 按 `(src0 type, ne00, ne01, ne11, src1 type)` 聚合 thread-0 墙钟。
- `ggml_compute_forward_mul_mat_tiled_driver()` 中分段统计：
  - `quant_us`：F32→Q8_K（`from_float`/`quantize_row_q8_K`）；
  - `intbar_us`：tiled 内部 barrier；
  - `compute_us`：各线程 chunk compute。
- `sched_getcpu()` 记录 ith→CPU 映射；PE16 下确认线程落在 P/E 混合核。

注意：当前插桩使用全局 `sd_p5_current` 作为当前 key，存在跨线程归属竞争；因此 `compute_us` 按线程聚合值出现累加噪声，报告只将其作为方向性证据，不作为精确归因。

### 2.2 Q5_K MUL_MAT key 聚合

PE16 日志：`test/logs/p5_pe16_profile.log`；P8：`test/logs/p5_p8_profile.log`。

| key (type, K, N, M) | count | PE16 us | PE16 quant | P8 us | P8 quant |
|---|---:|---:|---:|---:|---:|
| q5_K 3840×10240 M=4064 | 60 | 20.90 s | 3.29 s | 24.30 s | 2.69 s |
| q5_K 3840×11520 M=4064 | 30 | 11.72 s | 1.60 s | 13.63 s | 1.34 s |
| q5_K 10240×3840 M=4064 | 30 | 11.04 s | 4.64 s | 12.63 s | 3.60 s |
| q5_K 3840×3840 M=4064 | 30 | 3.53 s | 1.42 s | 4.01 s | 1.12 s |
| q5_K 3840×10240 M=4032 | 4 | 1.03 s | 0.24 s | 1.66 s | 0.19 s |
| q5_K 3840×11520 M=4032 | 2 | 0.56 s | 0.08 s | 0.89 s | 0.09 s |
| q5_K 10240×3840 M=4032 | 2 | 0.51 s | 0.25 s | 0.84 s | 0.24 s |
| q5_K 3840×3840 M=4032 | 2 | 0.20 s | 0.08 s | 0.28 s | 0.08 s |
| bf16 64×3840 M=4032 | 1 | 0.058 s | 0 | 0.029 s | 0 |
| f32 3840×64 M=4064 | 1 | 0.005 s | 0 | 0.005 s | 0 |

- 总节点数 162；Phase4 报告统计 201 个 MUL_MAT，本轮插桩过滤条件为 `src1->ne[1] >= 3000` 并记录大图，且 x_embedder/final 等较小 M 或不在同一 graph 分类，计数口径略窄。
- **没有发现 FP16/BF16 重层**：非 Q5_K 仅 2 个小层，合计 <0.07 s，不解释 19 s 落差。
- 主要耗时集中在 4 个 Q5_K 4064 形状，与 Z-Image FFN/QKV 结构一致。

### 2.3 激活量化开销

- PE16：`quant_us` 合计 11.59 s。
- P8：`quant_us` 合计 9.35 s。
- 关键大形状：
  - `10240×3840 M=4064` 量化 4.64 s（PE16），占该 key 11.04 s 的 42%。
  - `3840×10240 M=4064` 量化 3.29 s，占该 key 20.90 s 的 16%。
  - `3840×11520 M=4064` 量化 1.60 s。
  - `3840×3840 M=4064` 量化 1.42 s，占该 key 40%。
- 这是明确的软件可优化空间：F32 激活在每个 MUL_MAT 节点都重新量化到 Q8_K，且按 K 维切片由所有线程参与；如果该激活在同一图中被复用，可考虑缓存；若不可复用，则需要优化 `quantize_row_q8_K` 本身或减少激活精度转换次数。

### 2.4 P/E 木桶与 barrier

- `sched_getcpu()` 结果：PE16 下 P/E 混合分配与预期一致；`ith=15` 实测为 `cpu=23`（E 核），`ith=0` 为 `cpu=8`（P 核）。
- 各线程在主要 Q5_K key 上 pure compute 差异通常 <5%，未看到某个 E 核线程显著拖尾。
- P 核线程的外部 barrier 等待普遍高于 E 核线程（数百微秒量级），符合“快核等慢核”的木桶效应，但量级不足以单独解释 19 s。
- 由于全局 key 归属竞争导致线程聚合噪声，该结论定位为**方向性**，不用于精确秒数分摊。

### 2.5 频率采样与降频估算

脚本：`test/sample_cpu_freq.sh`，只读 `/sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq`，20 ms 间隔；未写 sysfs、未改 governor。

| 场景 | P 核中位 | P 核 p90 | E 核中位 | E 核 p90 |
|---|---:|---:|---:|---:|
| Q5_K 1-step PE16 E2E | 2.36 GHz | 2.60 GHz | 2.00 GHz | 2.40 GHz |
| 短 bench_dit_repack | 2.30 GHz | 3.40 GHz | 2.30 GHz | 3.70 GHz |

估算：
- 若以短 bench p90 作为短时满载可达频率，E2E 期间 P 核频率约为其 76%、E 核约为其 54–83%。
- 用 `t_loss = t_long * (1 - f_long/f_ref)` 的粗算：
  - P 核：约 80 s × (1 - 2.36/3.40) ≈ **24 s**（偏激进的上界）；
  - E 核：约 80 s × (1 - 2.00/3.70) ≈ **37 s**（偏激进上界，但 E 核权重/利用率不同）。
- 考虑真实执行中 P/E 并非同时满频、满载占比与调度权重不均，保守区间取 **12–17 s**，作为降频对 19 s 落差的主要贡献。该估算只是相关性证据，不是 cycle-accurate 因果证明。

### 2.6 ~19 s 落差去向表

| 类别 | 证据 | PE16 秒数估计 | 软件可优化 | 置信度 |
|---|---|---:|---|---|
| 非 Q5_K 重层 | key 表中 bf16/f32 仅 2 个节点 | <0.1 s | 视层而定 | 高 |
| Q5_K 激活量化 | `quant_us=11.59 s` | 9–12 s | 是 | 高 |
| P/E 木桶与 barrier | P 核 extbar 高于 E 核；compute 差异小 | 1–4 s（重叠） | 部分 | 中 |
| 持续满载降频 | E2E vs 短 bench 频率中位/p90 | 12–17 s（重叠） | 否（硬件/调度） | 中 |
| 未解释残差 | 上述项有重叠，插桩噪声 | 0–6 s | 未知 | 低 |

结论：19 s 不是某一个 bug，而是**激活量化 + 长时间满载降频 + 少量 P/E 同步开销**的叠加；其中软件可优化的最明确目标是激活量化。

## 3. 任务 A：独立 CPU FlashAttention 原型

### 3.1 构建与基线

新增：
- `test/fa_cpu_v1.cpp`
- `test/CMakeLists.txt` target `fa_cpu_v1`，`-DGGML_MAX_NAME=160`，链接 `build-unified` 的 ggml-cpu，编译 flags `-mavx2 -mfma -mf16c -mavxvnni`。

小 L=128 自检：
- native vs naive FP32：`max_abs=1.02e-8`、`cos=1.00000000`、`rel_l2=1.99e-7`，确认 harness 的张量布局与 scale 语义正确。
- 注意：引擎 probe 显示 `scale=11.313708`，这是应用层把 K 乘 `kv_scale=1/128` 后的等效值；独立原型采用正常幅度 K/V 和 `scale=1/sqrt(128)=0.088388`，二者等价，报告中记录。

### 3.2 ggml 原生基线

`test/results/p5_fa_baseline.txt`：

| L | P8 min/median | PE16 min/median | ALL24 min/median |
|---:|---:|---:|---:|
| 4032 | 484.4 / 489.7 ms | 422.3 / 425.3 ms | 416.1 / 420.9 ms |
| 4064 | 495.7 / 497.6 ms | 430.5 / 432.5 ms | 425.6 / 438.9 ms |

与 Phase4 中单层约 600–650 ms 的预期同一量级；差异来自本 harness 的确定性输入分布、无真实 mask 与无应用层 K/V 缩放。

### 3.3 v1 无损实现与结果

实现要点：
- 任务为 `(head, q_tile=64)`，`std::atomic<int>` 动态领取。
- 每个任务先按 head 处理 K/V：F16→F32 解包到 per-thread buffer，并转置成 `K[d][j]` / `V[j][d]`。
- Q/K^T 与 P/V 复用 ggml `simd-gemm.h` 的 AVX2 6×16 `simd_gemm`。
- online softmax 使用标量 `expf`，scale 折入 Q。

数值：
- 小 L：v1 vs native `max_abs=7.45e-9`、`cos=1.0`、`rel_l2=1.21e-7`。
- 大 L 4032：v1 vs native `max_abs≈2.1e-9`、`cos=1.0`、`rel_l2=2.46e-7`。
- 大 L 4064：v1 vs native `max_abs≈2.6e-6`、`cos=0.9999999`、`rel_l2≈4.51e-4`，满足 v1 数值目标（rel<1e-3、cos>0.9999）。

速度：

| L | topology | ggml native min/median | fa_v1 min/median | v1 加速比 (min) |
|---:|---|---:|---:|---:|
| 4032 | P8 | 483.1 / 486.3 ms | 833.6 / 837.8 ms | 0.58× |
| 4032 | PE16 | 422.4 / 427.8 ms | 657.1 / 983.5 ms | 0.64× |
| 4032 | ALL24 | 622.8 / 626.7 ms | 955.4 / 962.8 ms | 0.65× |
| 4064 | P8 | 678.1 / 687.5 ms | 1181.9 / 1187.2 ms | 0.57× |
| 4064 | PE16 | 610.5 / 627.2 ms | 990.4 / 1001.4 ms | 0.62× |
| 4064 | ALL24 | 624.8 / 638.4 ms | 968.8 / 977.9 ms | 0.64× |

33 层推算（按 Phase4 shape census：2×4032 + 30×4064，PE16 min）：
- ggml native：2×0.422 + 30×0.431 ≈ **13.77 s**
- fa_v1：2×0.657 + 30×0.990 ≈ **30.94 s**

结论：当前 v1 **不具备速度收益**。它证明独立实现数值正确，但性能输给 ggml 原生 tiled path。原因：
1. 每个 `(head,q_tile)` 都重新转置/解包 K/V tile；
2. 中间 `scores[64][64]` 与 `acc[64][128]` 写回内存，未保持寄存器分块；
3. `std::thread` 每次 benchmark 迭代重建线程池，调度开销明显；
4. ggml 原生 tiled path 已用 64×64 tile + 6×16 `simd_gemm` 做了高度优化。

### 3.4 v2 状态

本轮未实现 VNNI-QK 变体。理由：v1 尚未达到 native 基线，先做有损 INT8-QK 只会叠加误差，无法分辨收益来源。建议下一阶段若继续 FA，先做 v1 性能优化（head-K/V 常驻、持久线程池、复用 ggml tiled 布局），再考虑 v2。

## 4. 下一步建议

1. **软件可执行优先项**：减少 Q5_K 激活量化（11.6 s），例如探索激活缓存/减少重复量化或优化 `quantize_row_q8_K`；这是 B 中最明确的软件收益。
2. **FA 原型**：当前 v1 仅作数值验证，不建议合入；若继续，需要重写为与 ggml tiled path 相同的数据布局、持久线程池、head-level K/V 常驻，再与 native 对比。
3. **算法层**：步数减少/TeaCache 的潜在收益大于当前底层修正，但需要另行授权与人工画质验收。
4. **REPACK**：Phase4 已结案，对 Q5_K 无收益，不再推进。

## 5. 数据与复现索引

- Task B logs：
  - `test/logs/p5_pe16_profile.log`
  - `test/logs/p5_p8_profile.log`
  - `test/logs/p5_pe16_clean.log`
  - `test/logs/p5_pe16_clean_freq.csv`
  - `test/logs/p5_bench_freq.csv`
- Task B scripts：
  - `test/run_p5_task_b.sh`
  - `test/sample_cpu_freq.sh`
- Task A：
  - `test/fa_cpu_v1.cpp`
  - `test/CMakeLists.txt`
  - `test/results/p5_fa_baseline.txt`
  - `test/results/p5_fa_v1_bench.txt`
- 临时插桩备份：`/tmp/p5_ggml-cpu.c.orig`、`/tmp/p5_tiled.cpp.orig`（仅参考，未合入）。
