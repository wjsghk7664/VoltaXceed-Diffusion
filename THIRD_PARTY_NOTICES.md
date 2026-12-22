# Third-Party Notices

`VoltaXceed-Diffusion` (`vxd`) is licensed under the MIT License (see `LICENSE`). It includes or references the following third-party specifications and open-source components.

## 1. VTQ 1.0 (Volta Tensor-Core Lattice Quantization)

`include/vxd/vtq.h` and `tools/vtq_codec.py` are the clean-room `VTQ 1.0` host, CUDA `sm_70`, and Python reference codec components.

- **Upstream:** https://github.com/wjsghk7664/VTQ
- **License:** Distributed under the Apache License, Version 2.0:

```text
Copyright 2026 VTQ Contributors
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

## 2. GGUF v3 Container Specification

`src/core/model_loader.cpp` and `tools/convert_wan_vtq.py` read and write 64-byte-aligned GGUF v3 tensor archives following the public GGUF v3 binary specification.

- **Specification source:** `ggml` project (https://github.com/ggml-org/ggml, MIT License).
- **Clean-room status:** No upstream `ggml` source code is copied.

## 3. Model & Scheduler Architectural Specifications (Clean-Room C++20/CUDA)

- **Wan 2.1 / Wan 2.2 DiT & Causal 3D-VAE Architecture:**
  - Clean-room C++20/CUDA implementation across `src/engine/streaming_engine.cu`, `src/engine/wan_vae3d.cu`, and `src/kern/*.cu`.
  - Interoperable with publicly released `Wan-AI` model checkpoints (`Wan 2.1` / `Wan 2.2`, Apache-2.0 License).
  - No upstream Python/PyTorch source code is copied into the engine.
- **Flow-Matching Euler Discrete Timestep Schedule:**
  - `src/core/scheduler.cpp` implements the shifted Euler discrete flow-matching schedule (`sigma' = shift * sigma / (1 + (shift - 1) * sigma)`).
  - Compatible with Hugging Face `diffusers` `FlowMatchEulerDiscreteScheduler` (Apache-2.0 License).
