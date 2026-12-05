<p align="center">
  <img src="./assets/logo.png" width="360x">
</p>

# stable-diffusion.cpp（中文说明）

<div align="center">
<a href="https://trendshift.io/repositories/9714" target="_blank"><img src="https://trendshift.io/api/badge/repositories/9714" alt="leejet%2Fstable-diffusion.cpp | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
</div>

扩散模型（SD、Flux、Wan 等）的纯 C/C++ 推理实现。

[English](./README.md)

***注意：本项目仍在活跃开发中。API 和命令行选项可能频繁变化。***

## 🔥 重要新闻

* **2026/11/11** 🚀 stable-diffusion.cpp 新增 **MiniMax-H3-Image Day-0 支持**
* **2026/10/16** 🚀 stable-diffusion.cpp 新增 **MOSS-Image-Base / MOSS-Image-SFT Day-0 支持**
* **2026/10/16** 🚀 stable-diffusion.cpp 新增 **FLUX.3 Image Klein / Klein Base Day-0 支持**
* **2026/09/20** 🚀 stable-diffusion.cpp 新增 **Qwen-Image-2.1 Day-0 支持**
* **2026/08/20** 🚀 stable-diffusion.cpp 支持 **LTX-2.5**
* **2026/08/04** 🚀 stable-diffusion.cpp 新增 **MiniMax-H3 Day-1 支持**
* **2026/06/25** 🚀 stable-diffusion.cpp 支持 **Krea2**
* **2026/06/04** 🚀 stable-diffusion.cpp 支持 **Ideogram4**
* **2026/05/31** 🚀 stable-diffusion.cpp 支持 **PiD**
* **2026/05/27** 🚀 stable-diffusion.cpp 支持 **Lens**
* **2026/05/17** 🚀 stable-diffusion.cpp 支持 **LTX-2.3**
* **2026/04/11** 🚀 stable-diffusion.cpp 使用全新内置 Web UI。  
* **2026/01/18** 🚀 stable-diffusion.cpp 支持 **FLUX.2-klein**  
* **2025/12/01** 🚀 stable-diffusion.cpp 支持 **Z-Image**  
* **2025/11/30** 🚀 stable-diffusion.cpp 支持 **FLUX.2-dev**  
* **2025/10/13** 🚀 stable-diffusion.cpp 支持 **Qwen-Image-Edit / Qwen-Image-Edit 2509**  
* **2025/10/12** 🚀 stable-diffusion.cpp 支持 **Qwen-Image**  
* **2025/09/14** 🚀 stable-diffusion.cpp 支持 **Wan2.1 Vace**  
* **2025/09/06** 🚀 stable-diffusion.cpp 支持 **Wan2.1 / Wan2.2**  

## 功能特性

- Plain C/C++ implementation based on [ggml](https://github.com/ggml-org/ggml), working in the same way as [llama.cpp](https://github.com/ggml-org/llama.cpp)
- Super lightweight and without external dependencies
- Built-in [Web UI](./examples/server/README.md) for image and video generation
- Supported models
  - Image Models
    - [SD1.x, SD2.x, SD-Turbo](./docs/models/sd.md)
    - [SDXL, SDXL-Turbo](./docs/models/sd.md)
    - [Some SD1.x and SDXL distilled models](./docs/models/distilled_sd.md)
    - [SD3/SD3.5](./docs/models/sd3.md)
    - [FLUX.1-dev/FLUX.1-schnell](./docs/models/flux.md)
    - [FLUX.2-dev/FLUX.2-klein](./docs/models/flux2.md)
    - [FLUX.3 Image Klein / Klein Base](./docs/models/flux3.md)
    - [MOSS-Image-Base / MOSS-Image-SFT](./docs/models/moss_image.md)
    - [Fibo 2.0 Dev](./docs/models/fibo2.md)
    - [Lens](./docs/models/lens.md)
    - [Chroma](./docs/models/chroma.md)
    - [Chroma1-Radiance](./docs/models/chroma_radiance.md)
    - [Qwen Image](./docs/models/qwen_image.md)
    - [Qwen Image 2.1](./docs/models/qwen_image_2.1.md)
    - [PiD](./docs/models/pid.md)
    - [LongCat Image](./docs/models/longcat_image.md)
    - [Z-Image](./docs/models/z_image.md), including [DGL ControlNet](./docs/models/z_image.md#controlnet)
    - [Z-Image L2P](./docs/models/z_image_l2p.md)
    - [MiniT2I](./docs/models/minit2i.md)
    - [P-H3-Image](./docs/models/p_h3_image.md)
    - [MiniMax-H3-Image](./docs/models/minimax_h3_image.md)
    - [SenseNova U1.5](./docs/models/sensenova_u1.md)
    - [Ovis-Image](./docs/models/ovis_image.md)
    - [Anima](./docs/models/anima.md)
    - [ERNIE-Image](./docs/models/ernie_image.md)
    - [Boogu Image](./docs/models/boogu_image.md)
    - [Krea2](./docs/models/krea2.md)
    - [Mage-Flow](./docs/models/mage_flow.md)
    - [SeFi-Image](./docs/models/sefi_image.md)
    - [HiDream-O1-Image](./docs/models/hidream_o1_image.md)
    - [Ideogram4](./docs/models/ideogram4.md)
    - [LLaDA-Image](./docs/models/llada_image.md)
    - [Ming-Image Design](./docs/models/ming_image.md)
    - [PixArt](./docs/models/pixart.md)
    - [Iris-3B](./docs/models/iris.md)
    - [Nucleus-Image](./docs/models/nucleus_image.md)
  - [Image Edit Models](./docs/guides/edit.md)
    - [FLUX.1-Kontext-dev](./docs/models/kontext.md)
    - [Qwen Image Edit series](./docs/models/qwen_image_edit.md)
    - [LongCat Image Edit](./docs/models/longcat_image.md)
    - [Boogu Image Edit](./docs/models/boogu_image.md)
    - [Mage-Flow-Edit](./docs/models/mage_flow.md#image-editing)
    - [LLaDA-Image Edit](./docs/models/llada_image.md#image-editing)
    - [Fibo 2.0 Dev / Edit Turbo](./docs/models/fibo2.md#fibo-20-edit-turbo)
    - [MOSS-Image Edit](./docs/models/moss_image.md#moss-image-edit)
  - Video Models
    - [Wan2.1/Wan2.2](./docs/models/wan.md)
    - [MiniMax-H3](./docs/models/minimax_h3.md)
    - [LTX-2.3/LTX-2.5](./docs/models/ltx2.md)
    - [HunyuanVideo 1.5](./docs/models/hunyuan_video.md)
    - [LingBot-Video](./docs/models/lingbot_video.md)
  - Video Upscale Models
    - [RelayVSR](./docs/models/relay_vsr.md)
    - [SeedVR2](./docs/models/seedvr2.md)
  - [PhotoMaker](./docs/models/photo_maker.md) support.
  - [IP-Adapter](./docs/models/ip_adapter.md) support (SD 1.5 and SDXL, including Plus)
  - Control Net support with SD 1.5
  - [ADetailer](./docs/models/adetailer.md)
  - LoRA support, same as [stable-diffusion-webui](https://github.com/AUTOMATIC1111/stable-diffusion-webui/wiki/Features#lora)
  - [Textual inversion embeddings](./docs/embeddings.md) for SD 1.x/2.x/SDXL via `--embd-dir` and `<embedding:...>` tags
  - Latent Consistency Models support (LCM/LCM-LoRA)
  - Faster and memory efficient latent decoding with [TAESD](./docs/models/taesd.md)
  - Upscale images with [ESRGAN or MoSR](./docs/models/esrgan.md) and [Kandinsky ImageSR 2.0](./docs/models/kandinsky_imagesr.md)
- Supported backends
  - CPU (AVX, AVX2 and AVX512 support for x86 architectures)
  - CUDA
  - Vulkan
  - Metal
  - OpenCL
  - SYCL
- Supported weight formats
  - Pytorch checkpoint (`.ckpt` or `.pth` or `.pt`)
  - Safetensors (`.safetensors`)
  - GGUF (`.gguf`)
- Convert mode supports converting model weights to `.gguf` or `.safetensors`
- Supported platforms
    - Linux
    - Mac OS
    - Windows
    - Android (via Termux, [Local Diffusion](https://github.com/rmatif/Local-Diffusion))
- Flash Attention for memory usage optimization
- Negative prompt
- [stable-diffusion-webui](https://github.com/AUTOMATIC1111/stable-diffusion-webui) style tokenizer (not all the features, only token weighting for now)
- VAE tiling processing for reduce memory usage
- Support for a wide range of [sampling methods and schedulers](./docs/guides/sampling.md)
- Cross-platform reproducibility
    - `--rng cuda`, default, consistent with the `stable-diffusion-webui GPU RNG`
    - `--rng cpu`, consistent with the `comfyui RNG`
- Embedds generation parameters into png output as webui-compatible text string

## 快速开始

### Get the executables

- Download and extract pre-built binaries from the [releases page](https://github.com/leejet/stable-diffusion.cpp/releases)
- Or build from source by following the [build guide](./docs/build.md)

The executable examples below run from the build directory (`cd build` from
the repository root). Windows examples use the Visual Studio Release path;
adjust the executable path for other build configurations or extracted archives.
Model files stay under the repository's `models/` directory.

### Download model weights

Choose a model from the [model guides](./docs/models/README.md) and download its
weights and required components. For a simple example, save Stable Diffusion 1.5
under `models/checkpoints/`:

**Windows (PowerShell)**

```powershell
New-Item -ItemType Directory -Force ..\models\checkpoints | Out-Null
curl.exe -L -o ..\models\checkpoints\v1-5-pruned-emaonly.safetensors https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/main/v1-5-pruned-emaonly.safetensors
```

**Linux/macOS**

```sh
mkdir -p ../models/checkpoints
curl -L -o ../models/checkpoints/v1-5-pruned-emaonly.safetensors https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/main/v1-5-pruned-emaonly.safetensors
```

### Option 1: Web UI

Start the server:

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-server.exe --model-dir ..\models
```

**Linux/macOS**

```sh
./bin/sd-server --model-dir ../models
```

Open <http://127.0.0.1:1234/>, choose **SD 1.x** in **Recipe**, select the
checkpoint, and click **Load models**. Enter a prompt and click **Generate**.
See the [Web UI guide](./examples/server/README.md#web-ui) for the full workflow.

### Option 2: CLI

Generate an image with one command:

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe -m ..\models\checkpoints\v1-5-pruned-emaonly.safetensors -p "a lovely cat"
```

**Linux/macOS**

```sh
./bin/sd-cli -m ../models/checkpoints/v1-5-pruned-emaonly.safetensors -p "a lovely cat"
```

Run `.\bin\Release\sd-cli.exe --help` on Windows or `./bin/sd-cli --help` on
Linux/macOS for all command-line options. See the
[CLI guide](./examples/cli/README.md) for additional usage notes.

## 性能

If you want to improve performance or reduce VRAM/RAM usage, please refer to [performance guide](./docs/guides/performance.md).
For runtime and parameter backend placement, see the [backend selection guide](./docs/guides/backend.md).

### CPU optimization notes from this fork

This fork carries an optional AVX2 CPU convolution path for the VAE decoder. It is enabled explicitly with `--conv-direct vae=on`; the automatic CPU route remains unchanged. The implementation uses a three-way mutually exclusive dispatcher:

- Winograd `F(2x2, 3x3)` for suitable 3x3 convolutions;
- an AVX2 6x16 implicit-GEMM path for other large convolutions;
- native ggml convolution as the fallback.

More details, measurements, and caveats are documented in [CPU conv2d optimization](./docs/development/cpu_conv2d_optimization.md).

Additional DiT-side studies in this fork cover static LoRA merge plus Q5_K/Q4_K requantization, CPU profiling, REPACK experiments, FlashAttention probing, and a standalone FlashAttention prototype. See:

- [DiT quantization and static LoRA merge](./docs/development/dit_quantization_lora_merge.md)
- [DiT profiling, REPACK, and FlashAttention probes](./docs/development/dit_profiling_repack_flash_attn.md)
- [DiT MUL_MAT gap check and FA prototype](./docs/development/dit_matmul_gap_and_fa_prototype.md)

These documents are experiment and measurement notes; they do not imply that every prototype is enabled by default in the engine.

## 文档

浏览[文档索引（英文）](./docs/README.md)或[中文文档索引](./docs/README.zh.md)，也可直接跳转：

- [Getting started: build, Docker, CLI, and server](./docs/README.md#get-started)
- [Models and components](./docs/models/README.md)
- [Generation and inputs](./docs/README.md#generation-and-inputs)
- [DGL generation scripts](./docs/dgl.md)
- [Devices and performance](./docs/README.md#devices-and-performance)
- [Weights and quantization](./docs/README.md#weights-and-quantization)
- [Troubleshooting](./docs/troubleshooting.md)
- [Development and contributing](./docs/README.md#development)

## 贡献者

感谢所有为 stable-diffusion.cpp 做出贡献的开发者！

本 fork 另外感谢 **xingguangcuican6666** 在开发文档中记录的 CPU 卷积与 DiT 性能分析/优化研究。

[![Contributors](https://contrib.rocks/image?repo=leejet/stable-diffusion.cpp)](https://github.com/leejet/stable-diffusion.cpp/graphs/contributors)
