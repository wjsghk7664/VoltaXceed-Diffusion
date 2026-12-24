# VoltaXceed-Diffusion (`vxd`)

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="#4-v100-sxm2-16gb-nvlink-执行计划"><img src="https://img.shields.io/badge/Target-NVIDIA%20Volta%20sm__70-76B900.svg" alt="目标架构：NVIDIA Volta sm_70" /></a>
  <a href="#快速开始"><img src="https://img.shields.io/badge/CUDA-12.8%20%7C%2012.9%20%28sm__70%29-blue.svg" alt="CUDA 12.8 | 12.9" /></a>
  <a href="include/vxd/c_api.h"><img src="https://img.shields.io/badge/ABI-Pure%20C99%2FC11-0D9488.svg" alt="纯 C99/C11 ABI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="许可证：MIT" /></a>
</p>

**VoltaXceed-Diffusion (`vxd`)** 是一款面向 **`1–4× NVIDIA Volta (sm_70: Tesla V100 16/32 GB, Titan V)`** 从零构建（clean-room）的 C++20/CUDA 视频扩散推理引擎。

零 `BF16` 瓶颈、零 Python/PyTorch 开销运行 **`Wan 2.1 / 2.2`**（`T2V-1.3B`、`TI2V-5B`、`I2V/T2V-14B`、`S2V-14B`、4-step DMD / Self-Forcing 因果流式生成）。

提供 `vxd_core`（零依赖静态库）与**纯 C99/C11 ABI**（[`include/vxd/c_api.h`](include/vxd/c_api.h)、`libvxd.so` / `vxd_shared.dll`），便于直接嵌入 C/C++、Rust、Python `ctypes` 或 C#/.NET 应用。

**快速跳转：** [快速开始](#快速开始) · [C99/C11 嵌入](#4-通过纯-c99c11-稳定-abi-嵌入) · [核心架构（`v0.3.0`）](#核心架构与-v030-创新) · [基准测试与 `kcheck`](#已验证的-v030-基准测试与数值门控) · [4× V100 执行计划](#4-v100-sxm2-16gb-nvlink-执行计划) · [更新日志](CHANGELOG.md)

<p align="center">
  <img src="assets/wan22_14b_vtq5_hd_768x1024.webp" width="384" alt="真实 Wan 2.2 14B 混合 VTQ_T5 768x1024 高清因果流式输出" />
  <br />
  <sub><b>真实 <code>14B</code> 混合 <code>VTQ_T5</code>（<code>5.125 bpw</code>，<code>10.98 GiB</code>）+ 194 张量 Tensor Core <code>Wan 2.1</code> 3D-VAE + 融合 GPU <code>2×</code> 超分（<code>384×512</code> &rarr; <code>768×1024</code> HD，4-Step Shifted DMD，<code>0.00</code> 对比度闪烁）。</b></sub>
</p>

---

## 快速开始

### 1. 构建并运行验证门控

> [!NOTE]
> 对于物理 Volta（`sm_70`）服务器，请使用 **CUDA 12.8 或 12.9** 并指定 `-DVXD_CUDA_ARCH=70-real` *（NVIDIA 在 CUDA 13.x 中移除了 `sm_70` 支持）*。
>
> 在 CUDA 13.x 工作站（`sm_80+`）上，`CMakeLists.txt` 会自动回退至 `86-real`；无 GPU 主机构建请传入 `-DVXD_CUDA=OFF`。

#### Linux（`x86_64`，CUDA 12.8 / 12.9）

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

#### Windows（`x64`，MSVC 2022 + Ninja + CUDA）

```powershell
cmake -S . -B build-cuda -G Ninja `
  -DCMAKE_BUILD_TYPE=Release -DVXD_BUILD_SHARED=ON -DVXD_WERROR=ON
cmake --build build-cuda --parallel 8
ctest --test-dir build-cuda --output-on-failure
.\build-cuda\vxd.exe kcheck
```

### 2. 将 `Wan 2.1 / 2.2` 权重（+ 4-Step DMD LoRA）转换为 `VTQ_T5` GGUF v3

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

### 3. 运行真实 `14B` 高清视频生成与 3D-VAE 诊断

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

> 在 `< 12 GiB` 单卡或共享工作站上，可添加 `--staged-vae` 或 `--max-gpu-layers 0 --staged-vae` 以启用低于 1GB 显存的分阶段执行模式。

### 4. 通过纯 C99/C11 稳定 ABI 嵌入

仅需一个头文件（[`include/vxd/c_api.h`](include/vxd/c_api.h)）即可零 C++ STL 依赖嵌入 `libvxd.so` / `vxd_shared.dll`：

<details>
<summary><b>展开最小 C99/C11 嵌入示例</b></summary>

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

## 核心架构与 `v0.3.0` 创新

### 1. 离线 `FP32` DMD LoRA 预融合 + 混合 `VTQ_T5`（`5.125 bpw`）

- **零开销 LoRA**：离线将全部 `448/448` 个 Rank-128（`alpha=64.0`）4-step DMD LoRA 融合至 `FP32` 主权重（运行时 LoRA 开销 **`0.00 ms`**）。
- **混合压缩（`10.98 GiB`，体积缩小 `2.80×`）**：
  - 使用 CUDA [VTQ 1.0](https://github.com/wjsghk7664/VTQ) 编码 `448` 个 DiT/注入器 Linear 层（`9.35 GiB`，**`28.37 dB` SQNR**）。
  - 将 `812` 个敏感张量（`AdaLN`、`RMSNorm`、`FramePack`、`Patch/Head`）保留为精确 `FP16`/`FP32`。
- **零拷贝 `mmap` 加载器**：**`0.43 s`** 完成 `10.98 GiB` 索引（`0 B` 拷贝），支持 8 线程 `[8×128]` Quadpair 重排，并将 Cross-Attn `K/V` 缓存于主机内存（节省 **`-1.34 GiB`** 显存）。

### 2. 完整 194 张量 Tensor Core `Wan 2.1` 因果 3D-VAE

- 从零实现的 CUDA `Encoder3d` + `Decoder3d`（`242.10 MiB`，`194` 个张量），通过寄存器融合 `im2col -> VtqFp16Act128` 每块消除 `~480 GB` 中间 HBM 访存流量。
- 紧凑型 `FP16` `CACHE_T=2` 流式缓存配合 `19` 帧稳态预热，在 `384×512` 分辨率下实现 **`32.19 dB` PSNR** 且帧间对比度漂移为 **`0.00`**。

### 3. Warp 分块 `VTQ` GEMM 与零拷贝双段 Flash/SageAttention

- **Tensor Core GEMM（`BM=64 × BN=64 × BK=128`）**：
  - `VtqSmemLut` + `0x6000` 直接 `FP16` 重建（`0%` bank 冲突）、共享 `QKV R_64`，以及融合 `GELU-tanh+R_64`。
  - 在权重带宽降低 **`3.12×`** 的同时，达到原生 `FP16` 吞吐量的 **`94.1–99.1%`**。
  - Per-128 动态缩放保护 `> 65,504` 的 `BF16` 离群值（在 `85,000` 幅值下达 **`80.51 dB`**）。
- **双段注意力（Dual-Segment Attention）**：
  - 零拷贝常驻 `Sink`（`ref + 1×/2×/4× FramePack`）+ 逐时间步环形 `FP16` 滚动 KV（`s=0..3`）。
  - 精确对齐 `FlowMatchEulerDiscreteScheduler(shift=3.0)`，确保 **`0 B` 显存漂移**与零块间闪烁。

### 4. 实时高清管线与多卡/单卡扩展

- **`Block=1` + `TeaCache`（`--teacache`）+ 静态背景复用（`--motion-skip`）**：在平滑去噪步跳过深层计算并复用背景 FFN patch。
- **融合 GPU `2×` 细节超分（`--sr-2x`）**：Catmull-Rom 双三次插值 + 平滑亚像素 CAS（`384×512` → **`768×1024` HD RGB24**，4 帧耗时 `< 0.5 ms`，`0 B` 中间浮点缓冲区）。
- **多卡 HBM2 与 `< 12 GiB` 异步流式传输**：
  - **`4× V100` 100% HBM2 常驻**：支持基于 NVLink 的 `4-Card TPP` 以及 `TP-4 + Ulysses SP-4`。
  - **单卡（`< 12 GiB`）**：支持 256B 双缓冲 PCIe Slab 流式加载与低于 1GB 显存的分阶段执行。

---

## 已验证的 `v0.3.0` 基准测试与数值门控

### 1. 端到端真实 `14B`（`VTQ_T5`）与 `Wan 2.1` 3D-VAE 验证

| 基准 / 门控项 | 配置 | 实测结果 | 说明 |
| :--- | :--- | :---: | :--- |
| **`14B` 混合 `VTQ_T5` 转换** | `1,260` 张量（`448` `VTQ_T5` + `812` `FP16/FP32`，已融合 LoRA） | **`10.98 GiB` · `28.37 dB`** | 相对 `30.8 GiB` `BF16` **压缩 2.80×**（Linear 层 **3.12×**） |
| **零拷贝 `mmap` 归档打开** | `Wan2.2-S2V-14B-DMD-VTQ5.gguf`（`vxd inspect`） | **`0.430 s`** | 较缓冲读取（`71 s`）**提速 165×**，`0 B` 拷贝 |
| **`Wan 2.1` 3D-VAE 编解码往返（`384×512`）** | `194` 张量，TC `im2col`，`19` 帧预热 | **`PSNR = 32.19 dB`** | `0.00` 对比度漂移（`std = 65.54 == 65.54`） |
| **`Wan 2.1` 3D-VAE + 融合 `2×` 超分** | `384×512` &rarr; **`768×1024` HD RGB24**（`--sr-2x`） | **`835.8 ms/帧`** *（28-SM）* | 相对原生 `384×512`（`836.9 ms/帧`）开销 `0.0 ms` |
| **真实 `14B` 多块 `768×1024` HD** | `40L`（`11` 层显存 + `29` 层 PCIe 流式）+ `2×` SR | **`7.42 Eff. DiT TFLOPS`** | `16` 帧连续高清输出（`mad_prev = 1.06`） |

### 2. 8 套件 GPU 内核验证（`vxd kcheck`，对比 FP64 CPU 参考实现）

| 内核套件 | 验证目标 | `rel_rmse` | `SQNR` | 状态 |
| :--- | :--- | :---: | :---: | :---: |
| `sm70_vtq_gemm [VTQ_T5 5.125 bpw]` | 2D Warp 分块 `VtqSmemLut` + `0x6000` TC GEMM | `2.07e-4` | **`73.68 dB`** | **PASS** |
| `sm70_vtq_gemm [VTQ_T4 4.125 bpw]` | 2D Warp 分块 `VtqSmemLut` + `0x6000` TC GEMM | `2.07e-4` | **`73.70 dB`** | **PASS** |
| `sm70_vtq_gemm_fused [GELU+R64+VTQ_T5]` | 寄存器融合 `GELU-tanh + R_64` Down-Proj | `2.11e-4` | **`73.51 dB`** | **PASS** |
| `sm70_fp16_gemm [BF16 85,000x Outlier]` | 动态指数缩放 TC GEMM（`> 65,504`） | `9.43e-5` | **`80.51 dB`** | **PASS** |
| `sm70_dual_flash_sage_attn [QK+PV TC]` | 零拷贝 `Sink+Ring` + K-Mean + TC `QK/PV` | `3.29e-4` | **`69.66 dB`** | **PASS** |
| `sm70_layernorm_adaln [Per-Frame FP32]` | 6 路 LayerNorm + 逐帧 `FP32` AdaLN | `8.14e-8` | **`141.79 dB`** | **PASS** |
| `sm70_rope_3d [Wan 44+42+42 SMEM Freq]` | 共享内存频率表 3D RoPE | `1.03e-7` | **`139.78 dB`** | **PASS** |
| `sm70_causal_conv3d [Tiled CACHE_T=2]` | 分块流式 vs 全片段 3D-VAE 不变性 | `3.61e-7` | **`128.86 dB`** | **PASS** |

---

## `4× V100-SXM2-16GB NVLink` 执行计划

Roofline 理论执行计划（`500 TFLOPS` HMMA，`vxd plan`）：

| 模型预设 | DiT &rarr; 输出 | 并行模式与数据类型 | 单卡显存 | 剩余余量 | 首块延迟（TTFF） | 持续帧率（FPS） | 判定 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Wan2.2-TI2V-5B`** | `512×768` &rarr; `1024×1536` | `TP-4 + SP-4`（`VTQ_T5`，`B=1`） | **`1.56 GiB`** | `+14.44 GiB` | **`61.5 ms`** | **`65.0 FPS`** | **PASS** |
| **`Wan2.2-TI2V-5B`** | `512×768` &rarr; `1024×1536` | `4-Card TPP`（`VTQ_T5`，`B=1`） | **`4.18 GiB`** | `+11.82 GiB` | `165.5 ms` | **`105.9 FPS`** | **PASS** |
| **`Wan2.2-S2V-14B`** | `384×512` &rarr; `768×1024` | `TP-4 + SP-4`（`VTQ_T5`，`B=1`） | **`3.93 GiB`** | `+12.07 GiB` | **`280.6 ms`** *（开启 TC ~180）* | **`14.3 FPS`** *（开启 TC 22+）* | **PASS** |
| **`Wan2.2-S2V-14B`** | `384×512` &rarr; `768×1024` | `4-Card TPP`（`VTQ_T5`，`B=1`） | **`13.15 GiB`** | `+2.85 GiB` | `956.8 ms` | **`16.8 FPS`** *（开启 TC 24+）* | **PASS** |
| **`Wan2.2-I2V-14B`** | `512×768` &rarr; `1024×1536` | `4-Card TPP`（`VTQ_T5`，`B=3`） | **`12.99 GiB`** | `+3.01 GiB` | `5.82 s` | **`8.3 FPS`** *（开启 TC 12+）* | **PASS** |
| *基线（`14B` 原生）* | `384×512` | *`4-Card TPP`（`FP16`）* | *`32.53 GiB`* | *`-16.53 GiB`* | — | — | **OOM** |

---

## 许可证

MIT 许可证 — 详见 [LICENSE](LICENSE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
