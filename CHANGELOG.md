# Changelog

All notable changes to `VoltaXceed-Diffusion` (`vxd`) are documented in this file.

## [0.3.0] - 2026-12-14

### Added

- **Real `Wan 2.2` `14B` Offline `FP32` DMD LoRA Pre-Merge + Hybrid `VTQ_T5` (`5.125 bpw`) Pipeline (`tools/convert_wan_vtq.py`)**:
  - Shard-by-shard streaming Hugging Face `.safetensors` downloader & converter requiring `< 12 GiB` temporary disk headroom.
  - Exact offline `FP32` fusion of Rank-128 (`alpha = 64.0`) 4-step DMD LoRA pairs (`0.00 ms` runtime overhead).
  - Compresses `448` core DiT & sequence-injector Linear matrices to `9.35 GiB` (`28.37 dB` Mean SQNR).
  - Preserves `812` sensitive AdaLN, RMSNorm, time/text/condition MLP, and patch/head tensors in `FP16`/`FP32` (`10.98 GiB` single-file GGUF v3).
  - Zero-copy OS memory mapping (`MapViewOfFile` / `mmap`, `0.43 s` archive open, `0 B` private heap duplication) with 8-thread parallel `[8×128]` Volta Quadpair swizzling.

- **Complete 194-Tensor Hardware Tensor-Core `Wan 2.1` Causal 3D-VAE (`src/engine/wan_vae3d.cu`)**:
  - Full native CUDA `Encoder3d`, `conv1`, `conv2`, and `Decoder3d` (`ResidualBlock`, 1-head spatial `AttentionBlock`, `upsample3d`/`upsample2d`, `downsample3d`/`downsample2d`).
  - Register-fused `im2col -> VtqFp16Act128` kernel eliminating `~480 GB` of intermediate `FP32` `im2col` HBM traffic per block and running every 3D/2D convolution on Hardware Tensor Cores.
  - Compact `FP16` `CACHE_T = 2` streaming temporal caches paired with exact `19`-frame (`lat_motion_frames = 19`) causal motion-prefix steady-state warmup.
  - Achieves `32.19 dB` round-trip PSNR at `384×512` with `0.00` frame-to-frame contrast oscillation.

- **Ultra-Low-Latency Real-Time HD Acceleration Stack**:
  - Exact shifted `FlowMatchEulerDiscreteScheduler(shift = 3.0)` (`[1000.00, 857.69, 602.15, 8.93]` at 4 steps).
  - Multi-scale `FramePack` (`1× / 2× / 4×`, `rope_t = -1, -3, -19..-4`) + `rope_t = +30` reference sink tokens.
  - Per-step independent Circular `FP16` Rolling KV caches (`0 B` VRAM drift over unbounded streaming, zero block-boundary flicker).
  - Post-FFN `AdaLayerNorm` sequence conditioning cross-attention injector + automatic steady-state null conditioning token precomputation.
  - Step-to-step `TeaCache / Delta-DiT` deep-stack residual reuse (`--teacache`) and static background patch token blending (`--motion-skip`).
  - In-engine fused GPU `2×` Catmull-Rom Bicubic + smooth sub-pixel Contrast-Adaptive Detail Super-Resolution (`--sr-2x`):
    - Runs in `< 0.5 ms` per 4 HD frames with `0 B` intermediate HD float buffer.
  - Sub-1GB low-VRAM staging controls (`--max-gpu-layers`, `--staged-vae`) for single `< 12 GiB` GPUs.
  - `100%` VRAM-resident `4-Card TPP` and `TP-4 + Ulysses SP-4` execution plans for `4× Tesla V100-SXM2-16GB NVLink`.

- **Pure C99/C11 Stable Embedding ABI (`include/vxd/c_api.h`, `vxd_shared.dll` / `libvxd.so`)**:
  - Zero-STL C ABI for archive loading, 3D-VAE reference encoding, context prefill, causal block generation, TeaCache, and `2×` Detail SR for clean downstream embedding.
