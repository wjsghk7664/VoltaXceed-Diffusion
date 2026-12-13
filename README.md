# VoltaXceed-Diffusion (`vxd`)

**English** · [한국어](README.ko.md) · [Changelog](CHANGELOG.md) · [Third-Party Notices](THIRD_PARTY_NOTICES.md) · [C99/C11 ABI (`include/vxd/c_api.h`)](include/vxd/c_api.h)

[![Target: NVIDIA Volta sm_70](https://img.shields.io/badge/Target-NVIDIA%20Volta%20sm__70-76B900.svg)](#3-4-v100-sxm2-16gb-nvlink-execution-plans-vxd-plan)
[![CUDA: 12.8 | 12.9 (sm_70) & 12.x/13.x (sm_80+)](https://img.shields.io/badge/CUDA-12.8%20%7C%2012.9%20%28sm__70%29-blue.svg)](#4-quickstart-build-convert-run--embed)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**VoltaXceed-Diffusion (`vxd`)** is a standalone, clean-room C++20/CUDA video diffusion inference engine built from first principles to run the **`Wan 2.1 / 2.2`** family (`T2V-1.3B`, `TI2V-5B`, `I2V/T2V-14B`, `S2V-14B`, and 4-step DMD / Self-Forcing causal block-streaming pipelines) on **`1–4× NVIDIA Volta (sm_70: Tesla V100-SXM2/PCIe 16/32 GB, Titan V)` NVLink nodes** and single-GPU workstations—with zero `BF16` hardware bottlenecks and zero Python/PyTorch runtime overhead.

It provides both a zero-dependency static library (`vxd_core`) and a **pure C99/C11 stable shared-library ABI (`include/vxd/c_api.h`, `libvxd.so` / `vxd_shared.dll`)** so external applications (C, C++, Rust, Python `ctypes`, C#/.NET, game/media engines) can embed the diffusion engine strictly through raw tensor and RGB24 frame buffers.

<p align="center">
  <img src="assets/wan22_14b_vtq5_hd_768x1024.webp" width="384" alt="Real Wan 2.2 14B Hybrid VTQ_T5 768x1024 HD Causal Streaming Output" />
  <br/>
  <sub><b>Real <code>14B</code> Hybrid <code>VTQ_T5</code> (<code>5.125 bpw</code>, <code>10.98 GiB</code>) + 194-Tensor Tensor-Core <code>Wan 2.1</code> 3D-VAE + Fused GPU <code>2×</code> Detail SR (<code>384×512</code> DiT &rarr; <code>768×1024</code> HD RGB24, 4-Step Shifted Flow-Matching DMD, multi-block causal streaming with <code>0.00</code> contrast flicker).</b></sub>
</p>

---

## 1. Core Architecture & `v0.3.0` Innovations

1. **Real `14B` Offline `FP32` DMD LoRA Pre-Merge + Hybrid `VTQ_T5` (`5.125 bpw`, `28.37 dB` Mean SQNR)**
   - Fuses all `448/448` Rank-128 (`alpha = 64.0`) 4-step DMD / Self-Forcing LoRA adapters into `FP32` master weights at conversion time (**`0.00 ms` runtime LoRA cost**).
   - Encodes the `448` core DiT and sequence-injector Linear matrices via native CUDA `VTQ 1.0` (`R_64` orthogonal rotation + LDLQ feedback, [wjsghk7664/VTQ](https://github.com/wjsghk7664/VTQ)) into **`9.35 GiB` (`28.37 dB` Mean SQNR)** while preserving all `812` sensitive tensors (`6-way AdaLN modulation`, `RMSNorm`, `Time/Text/Condition MLPs`, `FramePack` 3D projections, `Patch/Head`) in exact `FP16`/`FP32` (`10.98 GiB` single-file 64B-aligned GGUF v3, **2.80× smaller** than the `30.8 GiB` `BF16` checkpoint).
   - **Zero-Copy OS Memory Mapping (`mmap` / `MapViewOfFile`) + 8-Thread Parallel `[8×128]` Volta Quadpair Swizzling**: indexes `10.98 GiB` archives in **`0.43 s`** with **`0 B` private heap duplication** and pre-caches prompt Cross-Attention `K/V` projections from host memory to save **`1.34 GiB` of permanent GPU VRAM**.

2. **Complete 194-Tensor Hardware Tensor-Core `Wan 2.1` Causal 3D-VAE (`Encoder3d` + `Decoder3d`)**
   - Clean-room CUDA implementation of the entire `Wan2.1-VAE-FP16.gguf` (`194` tensors, `242.10 MiB`): `Encoder3d`, `conv1`, `conv2`, and `Decoder3d` (`ResidualBlock`, 1-head spatial `AttentionBlock`, `upsample3d`/`upsample2d`, `downsample3d`/`downsample2d`).
   - **Register-Fused `im2col -> VtqFp16Act128` Kernel**: eliminates `~480 GB` of intermediate `FP32` `im2col` HBM traffic per decode block and executes every 3D and 2D convolution on **Hardware Tensor Cores**.
   - **Compact `FP16` `CACHE_T = 2` Streaming Caches + Exact `19`-Frame (`lat_motion_frames = 19`) Steady-State Warmup**: reaches **`32.19 dB` autoencoder round-trip PSNR** at `384×512` with **`0.00` frame-to-frame contrast drift** from Frame 0 onward.

3. **2D Warp-Tiled (`BM=64 × BN=64 × BK=128`) Tensor-Core GEMM & Zero-Copy Dual-Segment Flash/SageAttention**
   - `VtqSmemLut` + `0x6000` direct `FP16` reconstruction in 68-column skew-padded shared memory (`0%` bank conflicts), shared `QKV` `R_64` pre-rotation, and register-fused `GELU-tanh + R_64` FFN down-projection deliver **`94.1%–99.1%` of raw uncompressed `FP16` Tensor-Core GEMM throughput** while cutting weight traffic by **3.12×**, with per-128-element dynamic exponent scaling preventing `BF16` (`> 65,504`) outlier overflows (`SQNR = 80.51 dB` at `85,000` outliers).
   - **Zero-Copy Dual-Segment (`Sink + Per-Step Circular FP16 Rolling KV`) Flash/SageAttention**: attends across persistent reference & multi-scale `FramePack` (`1×/2×/4×`, `rope_t = -1, -3, -19..-4`, `ref rope_t = +30`) sink tokens plus per-step independent circular `FP16` rolling KV windows (`s = 0..3`), paired with exact shifted `FlowMatchEulerDiscreteScheduler(shift = 3.0)` (`[1000.00, 857.69, 602.15, 8.93]`) and post-FFN `AdaLayerNorm` sequence conditioning—guaranteeing **`0 B` VRAM drift** and **zero block-boundary flicker** over infinite causal streaming.

4. **Ultra-Low-Latency Real-Time HD Stack (`Block = 1` + `TeaCache` + Motion Token Reuse + Fused GPU `2×` Detail SR)**
   - **`Block = 1` Micro-Block + `TeaCache / Delta-DiT` (`--teacache`)**: evaluates Block 0's modulated relative L1 delta on GPU to reuse the 39-layer deep-stack residual on smooth intermediate steps.
   - **Static Background Token Reuse (`--motion-skip`)**: detects static spatial patches across blocks and blends intermediate-step FFN representations.
   - **Fused In-Engine GPU `2×` Catmull-Rom Bicubic + Smooth Sub-Pixel CAS Detail Super-Resolution (`--sr-2x`)**: keeps DiT compute at `384×512` while emitting crisp **`768×1024` HD RGB24** frames in a single HBM pass (`< 0.5 ms` per 4 HD frames, `0 B` intermediate HD float allocation).

5. **`100%` VRAM-Resident on `4× V100-16GB NVLink` + Contiguous-Slab Async Streaming on `< 12 GiB` Single GPUs**
   - Runs 100% HBM2-resident on `4× V100-SXM2-16GB NVLink` (`64 GB`) in both **`4-Card TPP`** (communication-free temporal step pipeline) and **`TP-4 + Ulysses SP-4`** (minimum first-frame latency).
   - Automatically streams overflow layers via **256B-aligned single-DMA double-buffered slabs (`prefetch_stream` + CUDA events)** and optional Sub-1GB low-VRAM staging (`--max-gpu-layers`, `--staged-vae`) on `< 12 GiB` single GPUs.

---

## 2. Verified `v0.3.0` Benchmarks & Numerical Gates

### 2.1 End-to-End Real `14B` (`VTQ_T5`) & `Wan 2.1` 3D-VAE Verification

| Benchmark / Gate | Configuration | Measured Result | Notes |
| :--- | :--- | :---: | :--- |
| **`14B` Hybrid `VTQ_T5` Conversion** | `1,260` tensors (`448` `VTQ_T5` + `812` `FP16/FP32`, `448` DMD LoRA fused) | **`10.98 GiB` · `28.37 dB` SQNR** | **2.80× archive compression** vs `30.8 GiB` `BF16` (**3.12×** on Linears) |
| **Zero-Copy `mmap` Archive Open** | `Wan2.2-S2V-14B-DMD-VTQ5.gguf` (`vxd inspect`) | **`0.430 s`** | **165× faster** than buffered file reads (`71 s`), `0 B` private heap copy |
| **`Wan 2.1` 3D-VAE Round-Trip (`384×512`)** | `194` tensors, Tensor-Core `im2col`, `19`-frame causal steady warmup | **`PSNR = 32.19 dB`** | `0.00` contrast drift across consecutive latent frames (`std = 65.54 == 65.54`) |
| **`Wan 2.1` 3D-VAE + Fused `2×` Detail SR** | `384×512` latent decode &rarr; **`768×1024` HD RGB24** (`--sr-2x`) | **`835.8 ms/frame` (28-SM GPU)** | `0.0 ms` measurable overhead vs native `384×512` decode (`836.9 ms/frame`) |
| **Real `14B` Multi-Block `768×1024` HD Run** | `40L` (`11` VRAM + `29` async PCIe streamed), `384×512` DiT &rarr; `768×1024` HD | **`7.42 Effective DiT TFLOPS`** | `16` continuous `768×1024` HD frames (`mad_prev = 1.06` across block boundary) |

### 2.2 8-Suite GPU Kernel Numerical, Fusion & Outlier Verification (`vxd kcheck`, vs FP64-Accumulated CPU Ref)

| Kernel Suite | Verification Target | `rel_rmse` | `SQNR` | Status |
| :--- | :--- | :---: | :---: | :---: |
| `sm70_vtq_gemm [VTQ_T5 5.125 bpw]` | 2D Warp-Tiled `VtqSmemLut` + `0x6000` Tensor-Core GEMM | `2.07e-4` | **`73.68 dB`** | **PASS** |
| `sm70_vtq_gemm [VTQ_T4 4.125 bpw]` | 2D Warp-Tiled `VtqSmemLut` + `0x6000` Tensor-Core GEMM | `2.07e-4` | **`73.70 dB`** | **PASS** |
| `sm70_vtq_gemm_fused [GELU+R64+VTQ_T5]` | Register-Fused `GELU-tanh + R_64` FFN Down-Projection | `2.11e-4` | **`73.51 dB`** | **PASS** |
| `sm70_fp16_gemm [BF16 85,000x Outlier]` | Dynamic Exponent-Scaled Tensor-Core GEMM (`> 65,504` outliers) | `9.43e-5` | **`80.51 dB`** | **PASS** |
| `sm70_dual_flash_sage_attn [QK+PV TC]` | Zero-Copy `Sink+Ring` + K-Mean Smoothing + Tensor-Core `QK/PV` | `3.29e-4` | **`69.66 dB`** | **PASS** |
| `sm70_layernorm_adaln [Per-Frame FP32]` | 6-Way LayerNorm + Per-Frame `FP32` AdaLN Modulation | `8.14e-8` | **`141.79 dB`** | **PASS** |
| `sm70_rope_3d [Wan 44+42+42 SMEM Freq]` | Shared-Memory Frequency Table 3D Multimodal RoPE | `1.03e-7` | **`139.78 dB`** | **PASS** |
| `sm70_causal_conv3d [Tiled CACHE_T=2]` | Shared-Memory Filter-Tiled Streaming vs Full-Clip 3D-VAE Invariance | `3.61e-7` | **`128.86 dB`** | **PASS** |

---

## 3. `4× V100-SXM2-16GB NVLink` (`500 TFLOPS` HMMA) Execution Plans (`vxd plan`)

| Model Preset | DiT &rarr; Output Resolution | Parallel Mode & Dtype | VRAM / GPU (`/ 16.0 GiB`) | Headroom / GPU | First-Block Latency (TTFF) | Sustained Throughput | Verdict |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Wan2.2-TI2V-5B`** | `512×768` &rarr; **`1024×1536`** | **`TP-4 + SP-4` (`VTQ_T5`, `Block=1`)** | **`1.56 GiB`** | `+14.44 GiB` | **`61.5 ms`** | **`65.0 FPS`** | **PASS** |
| **`Wan2.2-TI2V-5B`** | `512×768` &rarr; **`1024×1536`** | **`4-Card TPP` (`VTQ_T5`, `Block=1`)** | **`4.18 GiB`** | `+11.82 GiB` | `165.5 ms` | **`105.9 FPS`** | **PASS** |
| **`Wan2.2-S2V-14B`** | `384×512` &rarr; **`768×1024` HD** | **`TP-4 + SP-4` (`VTQ_T5`, `Block=1`)** | **`3.93 GiB`** | `+12.07 GiB` | **`280.6 ms`** (`~180 ms` w/ TeaCache) | **`14.3 FPS`** (`22+ FPS` w/ TeaCache) | **PASS** |
| **`Wan2.2-S2V-14B`** | `384×512` &rarr; **`768×1024` HD** | **`4-Card TPP` (`VTQ_T5`, `Block=1`)** | **`13.15 GiB`** | `+2.85 GiB` | `956.8 ms` | **`16.8 FPS`** (`24+ FPS` w/ TeaCache) | **PASS** |
| **`Wan2.2-I2V-14B`** | `512×768` &rarr; **`1024×1536`** | **`4-Card TPP` (`VTQ_T5`, `Block=3`)** | **`12.99 GiB`** | `+3.01 GiB` | `5.82 s` | **`8.3 FPS`** (`12+ FPS` w/ TeaCache) | **PASS** |
| *Baseline (`14B` Raw)* | `384×512` | *`4-Card TPP` (`FP16`)* | *`32.53 GiB`* | *`-16.53 GiB`* | — | — | **OOM** |

---

## 4. Quickstart: Build, Convert, Run & Embed

### 4.1 Build & Run Verification Gates (`Linux 4× V100 CUDA 12.8/12.9` or `Windows MSVC + CUDA`)

> **Note for Physical Volta (`sm_70`) Nodes**: Use **CUDA 12.8 or 12.9** with `-DVXD_CUDA_ARCH=70-real` (NVIDIA removed `sm_70` from CUDA 13.x). On CUDA 13.x workstations (`sm_80+`), `CMakeLists.txt` automatically falls back to `86-real` for local development and verification.

```bash
cmake -S . -B build-volta -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DVXD_CUDA_ARCH=70-real \
  -DVXD_BUILD_SHARED=ON \
  -DVXD_WERROR=ON
cmake --build build-volta -j
ctest --test-dir build-volta --output-on-failure

./build-volta/vxd --version
./build-volta/vxd probe
./build-volta/vxd kcheck
./build-volta/vxd plan --preset s2v-14b --topo 4x16g --res 384x512 --block-frames 1
```
*(No GPU? Pass `-DVXD_CUDA=OFF` to build the host-only library, C ABI shared library, `ctest` suite, `vxd inspect`, and `vxd plan`.)*

### 4.2 Convert `Wan 2.1 / 2.2` Checkpoints (+ Optional 4-Step DMD LoRA) to Hybrid `VTQ_T5` GGUF v3

```bash
# Run offline converter self-test
python3 tools/convert_wan_vtq.py --self-test

# 1) Convert Wan 2.1 Causal 3D-VAE (194 tensors) to 64B-aligned FP16/FP32 GGUF v3
python3 tools/convert_wan_vtq.py \
  --vae-url https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors \
  --out ./models/Wan2.1-VAE-FP16.gguf

# 2) Stream-convert Wan 2.2 14B shards (< 12 GiB disk headroom) + offline FP32 DMD LoRA fusion + Hybrid VTQ_T5
python3 tools/convert_wan_vtq.py \
  --hf-repo Wan-AI/Wan2.2-S2V-14B \
  --lora /path/to/dmd_4step_lora.safetensors \
  --lora-rank 128 --lora-alpha 64.0 \
  --tier 5.1bpw \
  --out ./models/Wan2.2-S2V-14B-DMD-VTQ5.gguf
```

### 4.3 Run Real `14B` HD Video Generation & 3D-VAE Diagnostics

```bash
# Verify 3D-VAE autoencoder PSNR, multi-frame temporal stability, and Fused GPU 2x Detail SR
./build-volta/vxd vae-test \
  --vae ./models/Wan2.1-VAE-FP16.gguf \
  --in ref_384x512.ppm --out rec_384x512.ppm --repeat-lat 4

# Generate 768x1024 HD causal streaming video (384x512 DiT + TeaCache + Fused 2x Detail SR)
./build-volta/vxd run \
  --model ./models/Wan2.2-S2V-14B-DMD-VTQ5.gguf \
  --vae ./models/Wan2.1-VAE-FP16.gguf \
  --ref-ppm ref_384x512.ppm \
  --preset s2v-14b --res 384x512 --block-frames 1 --blocks 6 --steps 4 \
  --teacache 0.20 --sr-2x --mode tp --out-dir ./out_hd
```
*(On single `< 12 GiB` GPUs or shared GPU workstations, add `--staged-vae` or `--max-gpu-layers 0 --staged-vae` for Sub-1GB VRAM staged execution.)*

### 4.4 Embed via Pure C99/C11 Stable ABI (`include/vxd/c_api.h`)

Downstream applications can embed `libvxd.so` / `vxd_shared.dll` with a single C header and zero C++ STL dependencies:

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

---

## License

MIT License — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
