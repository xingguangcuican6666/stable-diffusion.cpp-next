# DiT quantization and static LoRA merge notes (Chinese)


> **Fork status note:** This is a historical experiment report. The later user review accepted the FP16 static-merge Q5_K model and explicitly removed pixel-level PSNR/SSIM as a DiT quantization gate. See [DiT profiling, REPACK, and FlashAttention probes](./dit_profiling_repack_flash_attn.md) for the accepted setup.

日期：2026-12-05　硬件：i7-14650HX + RTX 5060 Laptop（7.7 GB）
工作目录：`/run/media/xingguangcuican/Project/tempt/`
纪律：`src/core/`、`ggml/` 保持 `95d9437` 干净；未改 `perf_event_paranoid` / governor；未覆盖原 pack 文件。

---

## 0. 结论速览

| 项 | 结果 |
|---|---|
| BF16 底模 | 下载完成，SHA256 = `2407613050b809ffdff18a4ac99af83ea6b95443ecebdf80e064a79c825574a6`（与官方完全一致） |
| LoRA 静态合并 | **150/150 模块、450/450 张量严格命中**；FP32 累加合并成功（耗时 367 s，输出 12.31 GB BF16） |
| 两份 GGUF | q5_K 4.23 GB（69 s）、q4_K 3.47 GB（70 s）；张量名修正为 `layers.*` 后加载正常 |
| CPU 1-step DiT（PE16） | Q5_0 基线 171.13 s → Q5_K **83.14 s（2.06×）** / Q4_K **81.42 s（2.10×）** |
| CPU 1-step DiT（ALL24） | Q5_0 基线 160.40 s → Q5_K **83.30 s（1.93×）** / Q4_K **83.00 s（1.93×）** |
| GPU 8-step 显存 | Q5_0 4332 MiB → Q5_K 4043 MiB → Q4_K 3309 MiB |
| GPU 8-step 速度 | Q5_0 18.67 s → Q5_K 15.25 s → Q4_K 14.66 s |
| **画质 PSNR/SSIM** | **未达门禁**：静态合并 vs 动态 LoRA 基线 12.46–12.99 dB / 0.64–0.67；静态 q5_K vs q4_K 仅 13.44 dB / 0.71。角色特征肉眼一致但像素级差异大，**需人工审核决定是否接受**（见 §4） |

---

## 1. 前置检查与下载

- 目标盘 `/run/media/xingguangcuican/Project/`：247 GB 总量，62 GB 可用（≥ 35 GB 要求）。
- 下载 `Comfy-Org/Z-Image-Turbo/split_files/diffusion_models/z_image_turbo_bf16.safetensors`（12.31 GB）。
  - HF xet 通道下载 6 GB 后停滞，改用 aria2c 多线程 + `--checksum=sha-256=2407...` 下载，最终 SHA256 完全匹配。
- 严禁从 Q5_0 反量化，已遵守。

## 2. 静态合并 LoRA

- LoRA：`meowarch_ceo_xiaolai_v2.safetensors`（553 MB，450 张量，150 模块；alpha/rank 全为 48/48 或 144/144，即 scale=1.0）。
- 合并方式：流式 safetensors 读写，逐张量 BF16→FP32→加 `up@down * alpha/rank`→舍回 BF16；避免 15 GB RAM 同时载入两份 12 GB 张量。
- 严格校验：150/150 模块命中，450/450 LoRA 张量全部消费，未匹配键 0；输出 453 张量、12.31 GB。
- 关键 bug 修复：safetensors `data_offsets` 是 `[start, end]` 而非 `[start, length]`；张量在 header 中的顺序与数据区顺序不同，按 offset 排序处理。
- 数值抽查：`layers.0.attention.out.weight` 合并后实际 diff norm 0.168 vs 理论 delta norm 0.224，cos 0.585 —— BF16 舍入吃掉约 25% 的 LoRA delta（因该层权重 ~0.1 量级、delta ~3e-5，处于 BF16 ULP 边缘）。这是画质差异的可能来源之一。

## 3. 量化导出

- CLI：`sd-cli -M convert -m <merged_bf16> --type q5_K|q4_K -o <out>`（`--type` 大小写敏感，接受 `q5_K`/`q4_K`，不接受 `q5_k_m`）。
- 关键坑：使用 `--diffusion-model` 输入会自动加 `model.diffusion_model.` 前缀，导致运行时大量权重加载错位、画质严重异常；改用 `-m` 无前缀输入后张量名为 `layers.*`，加载正常。
- 最终文件：
  - `z_image_turbo_meowv2-q5_K.gguf`：4,234,839,456 B（69 s）
  - `z_image_turbo_meowv2-q4_K.gguf`：3,465,790,816 B（70 s）

## 4. E2E A/B 结果

### 4.1 CPU 1-step DiT（PE16 / ALL24）

统一命令：`build-llamafile/bin/sd-cli --backend cpu -t 16|24 -W 896 -H 1152 --steps 1 --cfg-scale 1.0 --seed 42 --conv-direct vae=on --flash-attn on`

| 线程 | 模型 | DiT 1-step | 加速 vs Q5_0 | Diffusion 权重 |
|---|---|---|---|---|
| PE16 | Q5_0（动态 LoRA） | 171.13 s | — | 4332.08 MiB |
| PE16 | Q5_K（静态合并） | **83.14 s** | **2.06×** | 4042.75 MiB |
| PE16 | Q4_K（静态合并） | **81.42 s** | **2.10×** | 3309.39 MiB |
| ALL24 | Q5_0（动态 LoRA） | 160.40 s | — | 4332.08 MiB |
| ALL24 | Q5_K（静态合并） | **83.30 s** | **1.93×** | 4042.75 MiB |
| ALL24 | Q4_K（静态合并） | **83.00 s** | **1.93×** | 3309.39 MiB |

所有 1-step E2E 均正常出图、无 OOM 回退。

### 4.2 GPU 8-step 画质与文字验收

使用 `build/bin/sd-cli --backend diffusion=cuda0`（`build-llamafile` 无 CUDA 后端），8 steps，seed 42，同 prompt。静态组不再传 `--lora-model-dir`、prompt 不含 `<lora:...>`。

| 场景 | 模型 | 8-step 耗时 | 显存 |
|---|---|---|---|
| 角色插画 | Q5_0 + 动态 LoRA | 18.48 s | 4332.08 MiB |
| 角色插画 | Q5_K 静态 | 13.60 s | 4042.75 MiB |
| 角色插画 | Q4_K 静态 | 13.69 s | 3309.39 MiB |
| 中文气泡 | Q5_0 + 动态 LoRA | 19.00 s | 4332.08 MiB |
| 中文气泡 | Q5_K 静态 | 14.62 s | 4042.75 MiB |
| 中文气泡 | Q4_K 静态 | 14.84 s | 3309.39 MiB |

成图路径：`test/logs/p3_gpu_{base,q5k,q4k}_{char,text}.png`（供肉眼核对汉字笔画）。

**PSNR / SSIM（同图同 prompt 对比）：**

| 对比 | PSNR | SSIM | mean_abs |
|---|---|---|---|
| base_char vs q5k_char | 12.46 dB | 0.640 | 45.6 |
| base_char vs q4k_char | 12.99 dB | 0.663 | 40.3 |
| q5k_char vs q4k_char | 13.44 dB | 0.715 | 36.8 |
| base_text vs q5k_text | 11.23 dB | — | 32.2 |
| base_text vs q4k_text | 8.37 dB | — | 57.5 |
| q5k_text vs q4k_text | 7.91 dB | — | 63.8 |

**未达“静态合并无数值漂移”的像素级门槛。** 肉眼检查 `base_char` 与 `q5k_char`：角色主体（白熊、蓝衣、姿态）一致，但背景/细节/构图有显著差异；中文气泡图三组之间差异更大。

**可能原因（需进一步隔离）：**
1. 合并后的 BF16 与 Q5_0 GGUF 的原始底模并非同一 revision（Q5_0 来自 meowarch pack，BF16 来自 Comfy-Org 仓库），基础权重本身可能不同。
2. BF16 舍入丢失约 25% LoRA delta（见 §2），静态合并强度弱于运行时 FP32 累加。
3. Z-Image 为 flow-matching DiT，8 步生成对初值扰动敏感（chaotic dynamics），微小权重差异会放大为像素级差异。
4. 张量名前缀问题已排除（已用 `-m` 修正并复测）。

**建议审核决策：** 速度收益明确（2× CPU / 1.3× GPU），但画质门禁未过；在确认底底模同源性前，不建议将静态合并模型作为生产替换。

## 5. 状态与纪律

- 下载与合并产物全部在 `/run/media/xingguangcuican/Project/tempt/`，原 `meowarch_zimage_pack/` 未改动。
- 中间 BF16 合并文件（12.31 GB）暂保留（盘余 32 GB）；原版 BF16 底模保留备用。
- 新增脚本/结果仅在 `test/`（本文件、`DIT_PHASE3_REPORT.md`、`results/` 日志）——未提交。
- `src/core/`、`ggml/` 保持 `95d9437` 干净；perf/governor 未改。

## 6. 复现命令

```bash
T=/run/media/xingguangcuican/Project/tempt
python3 $T/merge_lora_stream.py $T/z_image_turbo_bf16.safetensors \
  /home/xingguangcuican/下载/img_dataset/meowarch_zimage_pack/loras/meowarch_ceo_xiaolai_v2.safetensors \
  $T/z_image_turbo_meowv2_bf16.safetensors 1.0
bash $T/convert_bf16_to_gguf.sh   # -M convert -m ... --type q5_K|q4_K
bash /tmp/phase3_e2e.sh           # CPU 1-step A/B
bash /tmp/phase3_gpu.sh           # GPU 8-step 画质
```

---

# 追加：合并 bug 排查与 FP16 重做（用户审核后追加）

日期：2026-12-05（同日后续）

## A. 排查结论

1. **合并方向/缩放/键名映射均正确**：核对 `src/model/adapter/lora_ops.cpp:164` 的 `ggml_ext_merge_lora()` 与 `lora.hpp:320` 的 `scale = alpha/rank`：
   - `delta = up @ down`，主干权重为 `[in, out]` 布局，QKV/FFN 的 rank=144 融合层形状 down=(144,3840)、up=(11520,144) 直接相乘即可，无切片/转置错误。
   - alpha/rank 全部为 48/48 或 144/144，scale = 1.0，无符号/缩放错误。
   - 键名映射 `diffusion_model.layers.*` → `layers.*` 150/150 命中。
2. **根本原因确认：低精度尾数吞掉微小 LoRA delta**：
   - 主干权重 ~0.1 量级，LoRA delta 均值仅 ~3.7e-5；
   - BF16 ULP ≈ 1e-3 → 合并后 delta 实际只保留 ~25%（cos 0.585，norm 0.168 vs 理论 0.224）；静态合并≈未加 LoRA 的底模 → 角色退化成真猫。
   - FP16 理论 cos 上限仅 ~0.87（随机符号 delta 模拟），实测小 delta 层 cos 0.92–0.95、大 delta 层 0.98–0.99，已是 FP16 可达到的最好结果；但视觉上比 BF16 显著改善。
3. **底模 revision 差异是画面对比的另一大来源**：同底模控制实验中，A) raw-Q5_K + 动态 LoRA vs B) FP16 静态合并 Q5_K 的 PSNR 为 **22.58 dB / SSIM 0.813**（vs 旧包 Q5_0 对比仅 12–13 dB）。更重要的是标准中文 prompt 下 `orig（原 pack Q5_0+动态LoRA）vs raw（同 LoRA、不同底模）` 也仅 **18.88 dB (char) / 16.22 dB (text)** —— 即使两边都走动态 LoRA，仅换底模就产生这么大差异，证明 Comfy-Org BF16 底模与 meowarch pack 的 Q5_0 不是同一 revision/权重。

## B. FP16 重做产物

- `z_image_turbo_meowv2_fp16.safetensors`：453 张量、150 层合并、9.9 GB，写出前校验 max|W| < 65504；5 层 cosine 校验结果：
  - layers.0.attention.out.weight: 0.946（小 delta 层，FP16 极限）
  - layers.0.attention.qkv.weight: 0.922（rank=144 融合层）
  - layers.5.feed_forward.w1.weight: 0.994
  - layers.9.attention.qkv.weight: 0.980
  - layers.9.feed_forward.w2.weight: 0.979
- `z_image_turbo_raw-q5_K.gguf`（未合并纯底模，4.0 GB，72 s）与 `z_image_turbo_meowv2_fp16-q5_K.gguf`（4.0 GB，79 s）、`z_image_turbo_meowv2_fp16-q4_K.gguf`（3.5 GB，76 s）。
- 导出使用 `-m`（非 `--diffusion-model`）以保留 `layers.*` 张量名。

## C. 同底模控制实验（Step 2）

| 组 | 模型 | 8-step | PSNR vs A |
|---|---|---|---|
| A | raw-Q5_K + 动态 LoRA | 19.03 s | — |
| B | FP16 静态合并 Q5_K | 13.89 s | **22.58 dB / SSIM 0.813** |

角色主体、发色瞳色、画风高度一致，未再出现“少女变真猫”。像素级差异（22.58 dB）主要来自动态 vs 静态 LoRA 的 FP32/FP16 路径差异与生成动力学敏感性。

## D. 标准中文 Prompt 四方对照（Step 3）

成图路径：`test/logs/p3_cn_{orig,raw,static_q5k,static_q4k}_{char,text}.png`（8 张，供肉眼复核）。

| 模型 | 角色图 8-step | 文字图 8-step |
|---|---|---|
| 原 pack Q5_0 + 动态 LoRA | 28.98 s | 28.33 s |
| raw-Q5_K + 动态 LoRA | 21.97 s | 21.21 s |
| FP16 静态合并 Q5_K | **17.04 s** | **16.00 s** |
| FP16 静态合并 Q4_K | **16.01 s** | **16.07 s** |

PSNR（同 prompt 对比）：

| 对比 | 角色图 | 文字图 |
|---|---|---|
| orig vs raw | 18.88 dB | 16.22 dB |
| orig vs static_q5K | 18.88 dB | 16.34 dB |
| orig vs static_q4K | 16.28 dB | 15.23 dB |
| static_q5K vs static_q4K | 16.82 dB | 23.30 dB（文字图） |

肉眼复核结论（我方观察）：
- FP16 静态版角色图已恢复标准特征：银发蓝瞳猫耳少女、黑色小猫发夹、窗边书桌构图均正确；
- 文字图气泡中文“你好，我是 MeowArch！”与“今日值日”清晰保留；
- 与原 pack 的差异主要来自底模 revision 不同，而非合并失效。

**最终判定仍需你肉眼复核四方成图**：速度收益明确（静态 Q5_K 比原 pack 快 1.7×），但像素级 PSNR 门禁仍未达（底模不同源是主因）。
