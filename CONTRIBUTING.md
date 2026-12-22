# Contributing to VoltaXceed-Diffusion

Thank you for your interest in contributing to `VoltaXceed-Diffusion` (`vxd`).

## Scope & Design Principles

1. **General-Purpose Video Diffusion Engine:**
   - Keep `vxd_core`, `vxd_shared` (`include/vxd/c_api.h`), and the `vxd` CLI strictly decoupled from downstream end-user applications.
   - All conditioning inputs and frame outputs cross the engine boundary as raw tensor/pixel buffers.

2. **Volta `sm_70` First-Class Citizens:**
   - Keep first-class `mma.sync.aligned.m8n8k4` Volta Tensor-Core execution on every hot GEMM, attention, and 3D convolution kernel.
   - Target `CUDA 12.8 / 12.9` (`-DVXD_CUDA_ARCH=70-real`), alongside `sm_80+` (`mma.m16n8k16`) compatibility for workstation verification and future Ampere tuning.

3. **Zero Warnings & Deterministic Verification:**
   - Host-only build (`-DVXD_CUDA=OFF -DVXD_WERROR=ON`) and `ctest --output-on-failure` must pass with `0` warnings and `0` leaks under ASan + UBSan.
   - GPU changes must pass `vxd kcheck` (all 8 numerical, fusion, and `> 65,504` BF16 outlier-overflow suites) and `python3 tools/convert_wan_vtq.py --self-test`.
