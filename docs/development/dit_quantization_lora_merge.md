# DiT quantization and static LoRA merge notes

Chinese original: [DiT quantization and static LoRA merge notes (Chinese)](./dit_quantization_lora_merge.zh.md)

This document records the Z-Image-Turbo DiT experiment on static LoRA merging and requantization. It is a historical experiment note. The accepted model setup in the later review used the FP16 static-merge Q5_K GGUF, and pixel-level PSNR/SSIM was explicitly removed as a quantization gate by the user.

## Summary

| Item | Result |
|---|---|
| Source BF16 model | Comfy-Org Z-Image-Turbo BF16, SHA256 verified |
| LoRA | `meowarch_ceo_xiaolai_v2.safetensors`, 150 modules / 450 tensors |
| Static merge | 150/150 modules and 450/450 tensors matched |
| Quantization | `sd-cli -M convert -m <safetensors> --type q5_K|q4_K` |
| CPU 1-step PE16 | Q5_0 + dynamic LoRA 171.13 s -> static Q5_K 83.14 s, static Q4_K 81.42 s |
| CPU 1-step ALL24 | Q5_0 160.40 s -> static Q5_K 83.30 s, static Q4_K 83.00 s |
| GPU 8-step | Q5_0 18.67 s -> Q5_K 15.25 s -> Q4_K 14.66 s |
| Accepted main model | FP16 static merge Q5_K |
| Backup model | FP16 static merge Q4_K |

Important: use `-m`, not `--diffusion-model`, when converting the merged safetensors. `--diffusion-model` adds a `model.diffusion_model.` prefix and breaks Z-Image weight loading.

## Static merge details

The merge follows stable-diffusion.cpp's LoRA direction:

```text
delta = up @ down * (alpha / rank) * multiplier
W_out = W_base + delta
```

For this LoRA, alpha/rank is 1.0. The BF16 attempt lost too much delta because the base weights are around 0.1 while the LoRA delta is around 3e-5; BF16 ULP is too coarse. FP32 accumulation followed by FP16 storage restored the character features. The final FP16 safetensors contains 150 converted `layers.*` tensors and 303 unchanged BF16 tensors.

## Image gate decision

Early pixel-level PSNR/SSIM comparisons were low, but later investigation showed that:

- the merge direction/scale/key mapping was correct;
- BF16 precision loss was the main cause of the initial character degradation;
- the BF16 source model and the original pack Q5_0 were not the same revision, so even dynamic-LoRA controls differed substantially.

The user reviewed the standard Chinese-prompt four-way comparison and accepted the FP16 static-merge Q5_K model. PSNR/SSIM is no longer used as a DiT quantization gate.

See the Chinese original for the complete tables and image paths.
