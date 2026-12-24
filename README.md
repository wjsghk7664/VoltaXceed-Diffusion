# VoltaXceed-Diffusion (`vxd`)

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="#4-v100-sxm2-16gb-nvlink-execution-plans"><img src="https://img.shields.io/badge/Target-NVIDIA%20Volta%20sm__70-76B900.svg" alt="Target: NVIDIA Volta sm_70" /></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/CUDA-12.8%20%7C%2012.9%20%28sm__70%29-blue.svg" alt="CUDA 12.8 | 12.9" /></a>
  <a href="include/vxd/c_api.h"><img src="https://img.shields.io/badge/ABI-Pure%20C99%2FC11-0D9488.svg" alt="Pure C99/C11 ABI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT" /></a>
</p>

**VoltaXceed-Diffusion (`vxd`)** is a clean-room C++20/CUDA video diffusion engine for **`1–4× NVIDIA Volta (sm_70: Tesla V100 16/32 GB, Titan V)`**.

Runs **`Wan 2.1 / 2.2`** (`T2V-1.3B`, `TI2V-5B`, `I2V/T2V-14B`, `S2V-14B`, 4-step DMD / Self-Forcing causal streaming) with zero `BF16` bottlenecks or Python/PyTorch overhead.

Ships as `vxd_core` (zero-dep static lib) and a **pure C99/C11 ABI** ([`include/vxd/c_api.h`](include/vxd/c_api.h), `libvxd.so` / `vxd_shared.dll`) for C/C++, Rust, Python `ctypes`, or C#/.NET.

**Jump to:** [Quick Start](#quick-start) · [C99/C11 Embedding](#4-embed-via-pure-c99c11-stable-abi) · [Architecture (`v0.3.0`)](#core-architecture--v030-innovations) · [Benchmarks & `kcheck`](#verified-v030-benchmarks--numerical-gates) · [4× V100 Plans](#4-v100-sxm2-16gb-nvlink-execution-plans) · [Changelog](CHANGELOG.md)

<p align="center">
  <img src="assets/wan22_14b_vtq5_hd_768x1024.webp" width="384" alt="Real Wan 2.2 14B Hybrid VTQ_T5 768x1024 HD Causal Streaming Output" />
  <br />
  <sub><b>Real <code>14B</code> Hybrid <code>VTQ_T5</code> (<code>5.125 bpw</code>, <code>10.98 GiB</code>) + 194-Tensor Tensor-Core <code>Wan 2.1</code> 3D-VAE + Fused GPU <code>2×</code> SR (<code>384×512</code> &rarr; <code>768×1024</code> HD, 4-Step Shifted DMD, <code>0.00</code> contrast flicker).</b></sub>
</p>

---

## Quick Start

### 1. Build & Run Verification Gates

> [!NOTE]
> For physical Volta (`sm_70`) servers, use **CUDA 12.8 or 12.9** with `-DVXD_CUDA_ARCH=70-real` *(NVIDIA dropped `sm_70` in CUDA 13.x)*.
>
> On CUDA 13.x workstations (`sm_80+`), `CMakeLists.txt` auto-falls back to `86-real`; pass `-DVXD_CUDA=OFF` for GPU-less host builds.

#### Linux (`x86_64`, CUDA 12.8 / 12.9)

```bash
cmake -S . -B build-volta -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DVXD_CUDA_ARCH=70-real \
  -DVXD_BUILD_SHARED=ON -DVXD_WERROR=ON
cmake --build build-volta -j
ctest --test-dir build-volta --output-on-failure

./build-volta/vxd --version
./build-volta/vxd probe
./build-volta/vxd kcheck
./build-volta/vxd plan --preset s2v-14b --topo 4x16g --res 384x512 --block-frames 1
```

#### Windows (`x64`, MSVC 2022 + Ninja + CUDA)

```powershell
cmake -S . -B build-cuda -G Ninja `
  -DCMAKE_BUILD_TYPE=Release -DVXD_BUILD_SHARED=ON -DVXD_WERROR=ON
cmake --build build-cuda --parallel 8
ctest --test-dir build-cuda --output-on-failure
.\build-cuda\vxd.exe kcheck
```

### 2. Convert `Wan 2.1 / 2.2` Checkpoints (+ 4-Step DMD LoRA) to `VTQ_T5` GGUF v3

```bash
# Run offline converter self-test
python3 tools/convert_wan_vtq.py --self-test

# 1. Convert Wan 2.1 Causal 3D-VAE (194 tensors) to 64B-aligned FP16/FP32 GGUF v3
python3 tools/convert_wan_vtq.py \
  --vae-url https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors \
  --out ./models/Wan2.1-VAE-FP16.gguf

# 2. Stream-convert Wan 2.2 14B (< 12 GiB disk headroom) + offline FP32 DMD LoRA fusion + VTQ_T5
python3 tools/convert_wan_vtq.py \
  --hf-repo Wan-AI/Wan2.2-S2V-14B \
  --lora /path/to/dmd_4step_lora.safetensors \
  --lora-rank 128 --lora-alpha 64.0 \
  --tier 5.1bpw --out ./models/Wan2.2-S2V-14B-DMD-VTQ5.gguf
```

### 3. Run Real `14B` HD Video Generation & 3D-VAE Diagnostics

```bash
# Verify 3D-VAE PSNR, temporal stability, and Fused GPU 2x Detail SR
./build-volta/vxd vae-test \
  --vae ./models/Wan2.1-VAE-FP16.gguf \
  --in ref_384x512.ppm --out rec_384x512.ppm --repeat-lat 4

# Generate 768x1024 HD causal streaming video (384x512 DiT + TeaCache + Fused 2x SR)
./build-volta/vxd run \
  --model ./models/Wan2.2-S2V-14B-DMD-VTQ5.gguf \
  --vae ./models/Wan2.1-VAE-FP16.gguf \
  --ref-ppm ref_384x512.ppm \
  --preset s2v-14b --res 384x512 --block-frames 1 --blocks 6 --steps 4 \
  --teacache 0.20 --sr-2x --mode tp --out-dir ./out_hd
```

> On `< 12 GiB` single GPUs or shared workstations, add `--staged-vae` or `--max-gpu-layers 0 --staged-vae` for Sub-1GB VRAM staged execution.

### 4. Embed via Pure C99/C11 Stable ABI

Embed `libvxd.so` / `vxd_shared.dll` with one header ([`include/vxd/c_api.h`](include/vxd/c_api.h)) and zero C++ STL dependencies:

<details>
<summary><b>Show Minimal C99/C11 Embedding Example</b></summary>

```c
#include "vxd/c_api.h"

vxd_config_t cfg;
vxd_config_init_default(&cfg, VXD_PRESET_WAN22_S2V_14B, 384, 512, 1);
cfg.enable_teacache = 1;
cfg.teacache_thresh = 0.20f;
cfg.enable_sr_2x    = 1;     /* 384x512 DiT -> 768x1024 HD RGB24 in a single GPU pass */
cfg.sr_sharpen      = 0.25f;

vxd_engine_t* eng = vxd_engine_create();
int32_t gpus[4] = {0, 1, 2, 3};
vxd_engine_load_archive(eng, "Wan2.2-S2V-14B-DMD-VTQ5.gguf", &cfg, VXD_PARALLEL_TP_SP, gpus, 4);
vxd_engine_attach_vae_archive(eng, "Wan2.1-VAE-FP16.gguf");

float ref_latent[16 * (512 / 8) * (384 / 8)];
vxd_engine_encode_reference_rgb24(eng, ref_rgb24_ptr, 512, 384, ref_latent, sizeof(ref_latent) / sizeof(float));
vxd_engine_prefill_context(eng, ref_latent, prompt_emb_ptr, prompt_len);

size_t rgb_bytes = vxd_engine_rgb_bytes_per_block(eng);  /* 4 * 1024 * 768 * 3 bytes */
vxd_block_stats_t stats;
vxd_engine_generate_block(
    eng,
    seq_cond_ptr /* pass NULL for pure T2V/I2V or silent steady-state */,
    NULL,
    42u,
    out_rgb24,
    rgb_bytes,
    &stats);

vxd_engine_destroy(eng);
```

</details>

---

## Core Architecture & `v0.3.0` Innovations

### 1. Offline `FP32` DMD LoRA Pre-Merge + Hybrid `VTQ_T5` (`5.125 bpw`)

- **Zero-Cost LoRA**: Fuses all `448/448` Rank-128 (`alpha=64.0`) 4-step DMD LoRAs into `FP32` masters offline (**`0.00 ms`** runtime LoRA cost).
- **Hybrid Compression (`10.98 GiB`, `2.80×` smaller)**:
  - Encodes `448` DiT/injector Linears via CUDA [VTQ 1.0](https://github.com/wjsghk7664/VTQ) (`9.35 GiB`, **`28.37 dB` SQNR**).
  - Keeps `812` sensitive tensors (`AdaLN`, `RMSNorm`, `FramePack`, `Patch/Head`) in exact `FP16`/`FP32`.
- **Zero-Copy `mmap` Loader**: Indexes `10.98 GiB` in **`0.43 s`** (`0 B` copy), 8-thread `[8×128]` Quadpair swizzle, and host-cached Cross-Attn `K/V` (**`-1.34 GiB`** VRAM).

### 2. Complete 194-Tensor Tensor-Core `Wan 2.1` Causal 3D-VAE

- Clean-room CUDA `Encoder3d` + `Decoder3d` (`242.10 MiB`, `194` tensors) with register-fused `im2col -> VtqFp16Act128` eliminating `~480 GB` intermediate HBM traffic per block.
- Compact `FP16` `CACHE_T=2` streaming caches + `19`-frame steady-state warmup deliver **`32.19 dB` PSNR** (`384×512`) with **`0.00`** frame-to-frame contrast drift.

### 3. Warp-Tiled `VTQ` GEMM & Zero-Copy Dual-Segment Flash/SageAttention

- **Tensor-Core GEMM (`BM=64 × BN=64 × BK=128`)**:
  - `VtqSmemLut` + `0x6000` direct `FP16` reconstruction (`0%` bank conflicts), shared `QKV R_64`, and fused `GELU-tanh+R_64`.
  - Hits **`94.1–99.1%`** of raw `FP16` throughput at **`3.12×`** less weight traffic.
  - Per-128 dynamic scaling guards `> 65,504` `BF16` outliers (**`80.51 dB`** at `85,000`).
- **Dual-Segment Attention**:
  - Zero-copy persistent `Sink` (`ref + 1×/2×/4× FramePack`) + per-step circular `FP16` rolling KV (`s=0..3`).
  - Exact `FlowMatchEulerDiscreteScheduler(shift=3.0)` ensures **`0 B` VRAM drift** and zero block flicker.

### 4. Real-Time HD Stack & Multi/Single-GPU Scaling

- **`Block=1` + `TeaCache` (`--teacache`) + Static Background Reuse (`--motion-skip`)**: Skips deep layers / reuses background FFN patches on smooth steps.
- **Fused GPU `2×` Detail SR (`--sr-2x`)**: Catmull-Rom Bicubic + smooth sub-pixel CAS (`384×512` → **`768×1024` HD RGB24** in `< 0.5 ms` / 4 frames, `0 B` intermediate float buffer).
- **Multi-GPU HBM2 & `< 12 GiB` Async Streaming**:
  - **100% HBM2 on `4× V100`**: Supports `4-Card TPP` and `TP-4 + Ulysses SP-4` over NVLink.
  - **Single GPU (`< 12 GiB`)**: 256B double-buffered PCIe slab streaming and Sub-1GB VRAM staging.

---

## Verified `v0.3.0` Benchmarks & Numerical Gates

### 1. End-to-End Real `14B` (`VTQ_T5`) & `Wan 2.1` 3D-VAE Verification

| Benchmark / Gate | Configuration | Measured Result | Notes |
| :--- | :--- | :---: | :--- |
| **`14B` Hybrid `VTQ_T5` Conversion** | `1,260` tensors (`448` `VTQ_T5` + `812` `FP16/FP32`, LoRA fused) | **`10.98 GiB` · `28.37 dB`** | **2.80× compression** vs `30.8 GiB` `BF16` (**3.12×** Linears) |
| **Zero-Copy `mmap` Archive Open** | `Wan2.2-S2V-14B-DMD-VTQ5.gguf` (`vxd inspect`) | **`0.430 s`** | **165× faster** than buffered reads (`71 s`), `0 B` copy |
| **`Wan 2.1` 3D-VAE Round-Trip (`384×512`)** | `194` tensors, TC `im2col`, `19`-frame warmup | **`PSNR = 32.19 dB`** | `0.00` contrast drift (`std = 65.54 == 65.54`) |
| **`Wan 2.1` 3D-VAE + Fused `2×` SR** | `384×512` &rarr; **`768×1024` HD RGB24** (`--sr-2x`) | **`835.8 ms/frame`** *(28-SM)* | `0.0 ms` overhead vs native `384×512` (`836.9 ms/f`) |
| **Real `14B` Multi-Block `768×1024` HD** | `40L` (`11` VRAM + `29` PCIe streamed) + `2×` SR | **`7.42 Eff. DiT TFLOPS`** | `16` continuous HD frames (`mad_prev = 1.06`) |

### 2. 8-Suite GPU Kernel Verification (`vxd kcheck`, vs FP64 CPU Ref)

| Kernel Suite | Verification Target | `rel_rmse` | `SQNR` | Status |
| :--- | :--- | :---: | :---: | :---: |
| `sm70_vtq_gemm [VTQ_T5 5.125 bpw]` | 2D Warp-Tiled `VtqSmemLut` + `0x6000` TC GEMM | `2.07e-4` | **`73.68 dB`** | **PASS** |
| `sm70_vtq_gemm [VTQ_T4 4.125 bpw]` | 2D Warp-Tiled `VtqSmemLut` + `0x6000` TC GEMM | `2.07e-4` | **`73.70 dB`** | **PASS** |
| `sm70_vtq_gemm_fused [GELU+R64+VTQ_T5]` | Register-Fused `GELU-tanh + R_64` Down-Proj | `2.11e-4` | **`73.51 dB`** | **PASS** |
| `sm70_fp16_gemm [BF16 85,000x Outlier]` | Dynamic Exponent-Scaled TC GEMM (`> 65,504`) | `9.43e-5` | **`80.51 dB`** | **PASS** |
| `sm70_dual_flash_sage_attn [QK+PV TC]` | Zero-Copy `Sink+Ring` + K-Mean + TC `QK/PV` | `3.29e-4` | **`69.66 dB`** | **PASS** |
| `sm70_layernorm_adaln [Per-Frame FP32]` | 6-Way LayerNorm + Per-Frame `FP32` AdaLN | `8.14e-8` | **`141.79 dB`** | **PASS** |
| `sm70_rope_3d [Wan 44+42+42 SMEM Freq]` | Shared-Memory Frequency Table 3D RoPE | `1.03e-7` | **`139.78 dB`** | **PASS** |
| `sm70_causal_conv3d [Tiled CACHE_T=2]` | Tiled Streaming vs Full-Clip 3D-VAE Invariance | `3.61e-7` | **`128.86 dB`** | **PASS** |

---

## `4× V100-SXM2-16GB NVLink` Execution Plans

Roofline plans (`500 TFLOPS` HMMA, `vxd plan`):

| Model Preset | DiT &rarr; Output | Parallel Mode & Dtype | VRAM / GPU | Headroom | First-Block (TTFF) | Sustained FPS | Verdict |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Wan2.2-TI2V-5B`** | `512×768` &rarr; `1024×1536` | `TP-4 + SP-4` (`VTQ_T5`, `B=1`) | **`1.56 GiB`** | `+14.44 GiB` | **`61.5 ms`** | **`65.0 FPS`** | **PASS** |
| **`Wan2.2-TI2V-5B`** | `512×768` &rarr; `1024×1536` | `4-Card TPP` (`VTQ_T5`, `B=1`) | **`4.18 GiB`** | `+11.82 GiB` | `165.5 ms` | **`105.9 FPS`** | **PASS** |
| **`Wan2.2-S2V-14B`** | `384×512` &rarr; `768×1024` | `TP-4 + SP-4` (`VTQ_T5`, `B=1`) | **`3.93 GiB`** | `+12.07 GiB` | **`280.6 ms`** *(~180 w/ TC)* | **`14.3 FPS`** *(22+ w/ TC)* | **PASS** |
| **`Wan2.2-S2V-14B`** | `384×512` &rarr; `768×1024` | `4-Card TPP` (`VTQ_T5`, `B=1`) | **`13.15 GiB`** | `+2.85 GiB` | `956.8 ms` | **`16.8 FPS`** *(24+ w/ TC)* | **PASS** |
| **`Wan2.2-I2V-14B`** | `512×768` &rarr; `1024×1536` | `4-Card TPP` (`VTQ_T5`, `B=3`) | **`12.99 GiB`** | `+3.01 GiB` | `5.82 s` | **`8.3 FPS`** *(12+ w/ TC)* | **PASS** |
| *Baseline (`14B` Raw)* | `384×512` | *`4-Card TPP` (`FP16`)* | *`32.53 GiB`* | *`-16.53 GiB`* | — | — | **OOM** |

---

## License

MIT License — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
