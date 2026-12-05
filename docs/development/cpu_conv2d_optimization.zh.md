# CPU conv2d optimization notes (Chinese)


日期：2026-12-05　硬件：i7-14650HX（8P+8E，AVX2/FMA/AVX-VNNI，无 AVX-512）

## 最终成果

| 项目 | 结果 |
|---|---|
| 最终里程碑 commit | **`95d9437`**（分支 `feat/cpu-conv2d-winograd-v2`，基于 `f039ca5`） |
| v1 检查点 | `f039ca5`（AVX2 6×16 implicit GEMM） |
| 合入文件 | `src/core/cpu/conv2d.cpp`（+ `registration.{h,cpp}` 在 v1 检查点） |
| `ggml/` 子模块 | 干净，零改动 |
| CPU conv-direct auto | 关闭，仅 `--conv-direct vae=on` 显式触发 |
| perf_event_paranoid / governor | 未改动 |

## 三层互斥分派（`conv2d_route()`）

1. **v2 Winograd F(2×2,3×3)**：3×3、stride=1、pad=1、dilation=1、F16w+F32x、IC/OC≥256、spatial≥32² → up.3/up.2/up.1（含 full 原生回退部分）
2. **v1 AVX2 6×16 implicit GEMM**：up.0（oc=128、spatial≥128²）和 conv_out（oc≤16、spatial≥64²）
3. **原生 ggml**：conv_in、1×1 小层等

共享 `WeightCache` LRU（300 MiB 预算，key 含 pack_kind），调度走 `ggml_ext_cpu_parallel_v1` + `std::atomic` 动态领任务，无嵌套 OpenMP。

## 关键 E2E 数字（896×1152，1 step）

| 场景 | 原版 | v1 | v2（最终） | v2 加速 |
|---|---|---|---|---|
| Full P8（无 tiling） | 110.08 s | 36.68 s | **27.54 s** | 4.00× vs 原版 |
| Full P16（无 tiling） | 120.10 s | 36.13 s | **25.16 s** | 4.77× vs 原版 |
| Tiled P8 | 149.09 s | 124.32 s | **96.87 s** | 1.54× vs 原版 |
| Tiled DEF16 | 145.19 s | 109.35 s | **88.82 s** | 1.63× vs 原版 |
| 真实 8 步（用户实测） | VAE 160.38 s | — | **VAE 24.23 s** | **6.62×** |

画质门禁（同图同路径）：tiled 66.44 dB / 0.999923，full 91.74 dB / 1.000000，全 PASS。所有 full 运行无 OOM 回退。

## v4 INT8（调研归档，不合入）

`test/conv_v4_vnni.cpp` + `test/results/V4_VNNI_REPORT.md` 保留在 `test/` 归档。数值 PASS（SQNR 39–42 dB），权重内存 7.18× 缩小，但流式 strip 量化使 up.0 只达 1.12–1.39×（<1.8× 目标）；决定止损，不合入。

## 收尾的小验证（已 revert）

试探「超大空间 up.0 放行 Winograd」：full P16 **25.81 s**（比当前 25.16 s 慢 0.65 s），未达净快 ≥1.5 s 门槛，已 `git checkout` 撤销，`95d9437` 保持底层最终里程碑。

## 复现命令

```bash
cd /home/xingguangcuican/下载/stable-diffusion.cpp
git checkout feat/cpu-conv2d-winograd-v2   # HEAD = 95d9437
cmake --build build -j16
cd /home/xingguangcuican/下载/img_dataset/test
PACK=/home/xingguangcuican/下载/img_dataset/meowarch_zimage_pack
taskset -c 0-15 /home/xingguangcuican/下载/stable-diffusion.cpp/build/bin/sd-cli \
  --diffusion-model "$PACK/diffusion_models/z_image_turbo-Q5_0.gguf" \
  --llm "$PACK/text_encoders/Qwen3-4B-Instruct-2507-Q4_K_M.gguf" \
  --vae "$PACK/vae/ae.safetensors" --backend vae=cpu -t 16 \
  -W 896 -H 1152 --steps 1 --cfg-scale 1.0 --seed 42 \
  --conv-direct vae=on -p test -o logs/final_full_p16.png
python3 compare_img.py logs/p5_full_native_p8.png logs/final_full_p16.png
```

调试开关：`SD_CONV2D_DISABLE=1`（全关）、`SD_CONV2D_NO_WINOGRAD=1`（仅 v1）、`SD_CONV2D_TRACE=1`（路由 trace）。

## 下一步

底层阶段收尾完成，准备切入模型/系统级优化。
