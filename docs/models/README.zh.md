# Model and component guides（中文版导航）

> 英文原文：[README.md](./README.md)
>
> 本文保留英文原文作为默认技术内容，并在本页提供中文导航与传统中文术语提示。
> 如需完整中文翻译版本，请按原文结构与术语表阅读；本仓库默认展示英文文档。

# 模型与组件指南

Each guide covers weights, setup, and runnable examples for a model or component.
For shared generation options, device configuration, and troubleshooting, see the
[documentation index](../README.md).

When adding model support, follow the
[model documentation requirements](../../CONTRIBUTING.md#model-documentation)
for guide structure, examples, and index updates.

## Example conventions

Standalone [DGL versions of the documentation examples](../dgl/README.md)
are grouped by model under `docs/dgl/`. Edit each script's
`var` block and run it with `sd-cli -M dgl --script FILE.dgl`. Features currently
available only through DGL are marked in their guides; use the server's DGL
editor for those workflows rather than a native recipe.

Run the executable examples from the CMake build directory, for example after
`cd build` from the repository root. Each guide gives both command forms:

| Platform | CLI path from the build directory | Server path |
| --- | --- | --- |
| Windows, Visual Studio Release | `.\bin\Release\sd-cli.exe` | `.\bin\Release\sd-server.exe` |
| Linux/macOS | `./bin/sd-cli` | `./bin/sd-server` |

Windows examples use PowerShell backticks for line continuation. Linux/macOS
examples use POSIX shell backslashes. Backend-specific examples identify their
requirements; Metal examples apply to macOS only. A different CMake generator,
build configuration, or extracted release archive can use another executable
location; substitute that path while keeping the arguments.

Keep weights under the repository's `models/` directory, organized into the
categories described in the server guide. From the build directory these paths
start with `../models/` on Linux/macOS and `..\models\` on Windows.

Provide input images, masks, audio, or frame directories at the example paths,
or change the corresponding arguments. Paths under `../inputs/` refer to local
inputs you supply. Filenames in commands identify the example weights; adjust
paths to match your downloads. Conversion and preprocessing scripts identify
when they must be run from the source repository root instead.

The [server Web UI guide](../../examples/server/README.md#web-ui) covers file
placement, server startup, model loading, inputs, and generation. Each model
guide lists its compatible recipes and components. Choose files from the same
variant; a VAE or TAE selection must match that model.

## Image generation

- [Anima](anima.md)
- [Anima（中文）](anima.zh.md)
- [Boogu Image](boogu_image.md)
- [Boogu Image（中文）](boogu_image.zh.md)
- [Chroma](chroma.md)
- [Chroma（中文）](chroma.zh.md)
- [Chroma1-Radiance](chroma_radiance.md)
- [Chroma1-Radiance（中文）](chroma_radiance.zh.md)
- [Distilled SD and SDXL models](distilled_sd.md)
- [Distilled SD and SDXL models（中文）](distilled_sd.zh.md)
- [ERNIE-Image](ernie_image.md)
- [ERNIE-Image（中文）](ernie_image.zh.md)
- [Fibo 2.0](fibo2.md)
- [Fibo 2.0（中文）](fibo2.zh.md)
- [FLUX.1](flux.md)
- [FLUX.1（中文）](flux.zh.md)
- [FLUX.2](flux2.md)
- [FLUX.2（中文）](flux2.zh.md)
- [FLUX.3 Image](flux3.md)
- [FLUX.3 Image（中文）](flux3.zh.md)
- [HiDream-O1-Image](hidream_o1_image.md)
- [HiDream-O1-Image（中文）](hidream_o1_image.zh.md)
- [Ideogram4](ideogram4.md)
- [Ideogram4（中文）](ideogram4.zh.md)
- [Iris-3B](iris.md)
- [Iris-3B（中文）](iris.zh.md)
- [Krea2](krea2.md)
- [Krea2（中文）](krea2.zh.md)
- [Lens](lens.md)
- [Lens（中文）](lens.zh.md)
- [LLaDA-Image](llada_image.md)
- [LLaDA-Image（中文）](llada_image.zh.md)
- [LongCat Image](longcat_image.md)
- [LongCat Image（中文）](longcat_image.zh.md)
- [Mage-Flow](mage_flow.md)
- [Mage-Flow（中文）](mage_flow.zh.md)
- [Ming-Image Design](ming_image.md)
- [Ming-Image Design（中文）](ming_image.zh.md)
- [MiniMax-H3-Image](minimax_h3_image.md)
- [MiniMax-H3-Image（中文）](minimax_h3_image.zh.md)
- [MiniT2I](minit2i.md)
- [MiniT2I（中文）](minit2i.zh.md)
- [MOSS-Image](moss_image.md)
- [MOSS-Image（中文）](moss_image.zh.md)
- [Nucleus-Image](nucleus_image.md)
- [Nucleus-Image（中文）](nucleus_image.zh.md)
- [Ovis-Image](ovis_image.md)
- [Ovis-Image（中文）](ovis_image.zh.md)
- [P-H3-Image](p_h3_image.md)
- [P-H3-Image（中文）](p_h3_image.zh.md)
- [PiD](pid.md)
- [PiD（中文）](pid.zh.md)
- [PixArt](pixart.md)
- [PixArt（中文）](pixart.zh.md)
- [Qwen Image](qwen_image.md)
- [Qwen Image（中文）](qwen_image.zh.md)
- [Qwen Image 2.1](qwen_image_2.1.md)
- [Qwen Image 2.1（中文）](qwen_image_2.1.zh.md)
- [SeFi-Image](sefi_image.md)
- [SeFi-Image（中文）](sefi_image.zh.md)
- [SenseNova U1.5](sensenova_u1.md)
- [SenseNova U1.5（中文）](sensenova_u1.zh.md)
- [Stable Diffusion 1.x, 2.x, and SDXL, including Turbo variants](sd.md)
- [Stable Diffusion 1.x, 2.x, and SDXL, including Turbo variants（中文）](sd.zh.md)
- [Stable Diffusion 3 / 3.5](sd3.md)
- [Stable Diffusion 3 / 3.5（中文）](sd3.zh.md)
- [Z-Image](z_image.md), including [DGL ControlNet](z_image.md#controlnet)
- [Z-Image（中文）](z_image.zh.md)
- [Z-Image L2P](z_image_l2p.md)
- [Z-Image L2P（中文）](z_image_l2p.zh.md)

## Image editing

See the [image editing guide](../guides/edit.md) for shared reference-image options
and model presets. Models that support both generation and editing use the same
model guide.

- [Boogu Image Edit](boogu_image.md#boogu-image-edit)
- [Boogu Image Edit（中文）](boogu_image.zh.md#boogu-image-edit)
- [Fibo 2.0 Dev / Edit Turbo](fibo2.md#fibo-20-edit-turbo)
- [Fibo 2.0 Dev / Edit Turbo（中文）](fibo2.zh.md#fibo-20-edit-turbo)
- [FLUX.1-Kontext-dev](kontext.md)
- [FLUX.1-Kontext-dev（中文）](kontext.zh.md)
- [FLUX.2](flux2.md)
- [FLUX.2（中文）](flux2.zh.md)
- [FLUX.3 Image](flux3.md)
- [FLUX.3 Image（中文）](flux3.zh.md)
- [LLaDA-Image editing](llada_image.md#image-editing)
- [LLaDA-Image editing（中文）](llada_image.zh.md#image-editing)
- [LongCat Image Edit](longcat_image.md)
- [LongCat Image Edit（中文）](longcat_image.zh.md)
- [Mage-Flow-Edit](mage_flow.md#image-editing)
- [Mage-Flow-Edit（中文）](mage_flow.zh.md#image-editing)
- [MiniMax-H3-Image reference-image editing](minimax_h3_image.md#reference-image-editing)
- [MiniMax-H3-Image reference-image editing（中文）](minimax_h3_image.zh.md#reference-image-editing)
- [Qwen Image 2.1 editing](qwen_image_2.1.md#image-editing)
- [Qwen Image 2.1 editing（中文）](qwen_image_2.1.zh.md#image-editing)
- [Qwen Image Edit series](qwen_image_edit.md)
- [Qwen Image Edit series（中文）](qwen_image_edit.zh.md)

## Video generation

- [HunyuanVideo 1.5](hunyuan_video.md)
- [HunyuanVideo 1.5（中文）](hunyuan_video.zh.md)
- [LingBot-Video](lingbot_video.md)
- [LingBot-Video（中文）](lingbot_video.zh.md)
- [LTX-2.3 / LTX-2.5](ltx2.md)
- [LTX-2.3 / LTX-2.5（中文）](ltx2.zh.md)
- [MiniMax-H3](minimax_h3.md)
- [MiniMax-H3（中文）](minimax_h3.zh.md)
- [Wan2.1 / Wan2.2](wan.md)
- [Wan2.1 / Wan2.2（中文）](wan.zh.md)

## Image and video super-resolution

- [ESRGAN and MoSR](esrgan.md)
- [ESRGAN and MoSR（中文）](esrgan.zh.md)
- [Kandinsky ImageSR 2.0](kandinsky_imagesr.md)
- [Kandinsky ImageSR 2.0（中文）](kandinsky_imagesr.zh.md)
- [RelayVSR](relay_vsr.md)
- [RelayVSR（中文）](relay_vsr.zh.md)
- [SeedVR2](seedvr2.md)
- [SeedVR2（中文）](seedvr2.zh.md)

## LoRAs, adapters, and auxiliary models

- [ADetailer](adetailer.md)
- [ADetailer（中文）](adetailer.zh.md)
- [AnimateDiff](animatediff.md)
- [AnimateDiff（中文）](animatediff.zh.md)
- [IP-Adapter](ip_adapter.md)
- [IP-Adapter（中文）](ip_adapter.zh.md)
- [LCM / LCM-LoRA](lcm.md)
- [LCM / LCM-LoRA（中文）](lcm.zh.md)
- [LoRA](lora.md)
- [LoRA（中文）](lora.zh.md)
- [PhotoMaker](photo_maker.md)
- [PhotoMaker（中文）](photo_maker.zh.md)
- [PuLID-Flux](pulid.md)
- [PuLID-Flux（中文）](pulid.zh.md)
- [TAESD and related tiny autoencoders](taesd.md)
- [TAESD and related tiny autoencoders（中文）](taesd.zh.md)
