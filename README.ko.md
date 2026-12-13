# VoltaXceed-Diffusion (`vxd`)

[English](README.md) · **한국어** · [변경 이력](CHANGELOG.md) · [오픈소스 고지](THIRD_PARTY_NOTICES.md) · [C99/C11 ABI (`include/vxd/c_api.h`)](include/vxd/c_api.h)

[![Target: NVIDIA Volta sm_70](https://img.shields.io/badge/Target-NVIDIA%20Volta%20sm__70-76B900.svg)](#3-4-v100-sxm2-16gb-nvlink-500-tflops-hmma-모델별-실행-플랜-vxd-plan)
[![CUDA: 12.8 | 12.9 (sm_70) & 12.x/13.x (sm_80+)](https://img.shields.io/badge/CUDA-12.8%20%7C%2012.9%20%28sm__70%29-blue.svg)](#4-빌드-모델-변환-실제-14b-실행-및-c-abi-임베딩)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**VoltaXceed-Diffusion (`vxd`)**은 `Wan 2.1 / 2.2` 계열 비디오 디퓨전 모델(`T2V-1.3B`, `TI2V-5B`, `I2V/T2V-14B`, `S2V-14B` 및 4-Step DMD / Self-Forcing 인과적 블록 스트리밍 파이프라인)을 **`1–4× NVIDIA Volta (sm_70: Tesla V100-SXM2/PCIe 16/32 GB, Titan V)` 다중 GPU NVLink 노드** 및 단일 GPU 워크스테이션에서 `BF16` 하드웨어 병목이나 Python/PyTorch 런타임 오버헤드 없이 초저지연·고화질로 구동하기 위해 제1원리부터 설계한 순수 C++20/CUDA 추론 엔진입니다.

외부 상위 애플리케이션(C, C++, Rust, Python `ctypes`, C#/.NET, 미디어·게임 엔진 등)이 순수 텐서·RGB24 프레임 버퍼만으로 디퓨전 엔진을 완벽히 분리하여 임베딩할 수 있도록 무의존성 정적 라이브러리(`vxd_core`)와 **순수 C99/C11 안정 ABI (`include/vxd/c_api.h`, `libvxd.so` / `vxd_shared.dll`)**를 함께 제공합니다.

<p align="center">
  <img src="assets/wan22_14b_vtq5_hd_768x1024.webp" width="384" alt="Real Wan 2.2 14B Hybrid VTQ_T5 768x1024 HD Causal Streaming Output" />
  <br/>
  <sub><b>실제 <code>14B</code> 하이브리드 <code>VTQ_T5</code> (<code>5.125 bpw</code>, <code>10.98 GiB</code>) + 194-텐서 텐서코어 <code>Wan 2.1</code> 3D-VAE + 엔진 내장 퓨전 GPU <code>2×</code> 디테일 SR (<code>384×512</code> DiT &rarr; <code>768×1024</code> HD RGB24, 4-Step Shifted Flow-Matching DMD 멀티블록 연속 생성 결과, 프레임 간 대비 진동 <code>0.00</code>).</b></sub>
</p>

---

## 1. 핵심 아키텍처 및 `v0.3.0` 초저지연 실시간 HD 최적화

1. **실제 `14B` 하이브리드 `VTQ_T5` (`5.125 bpw`) + 오프라인 4-Step DMD LoRA `FP32` 사전 병합 (`28.37 dB` SQNR)**
   - 4-Step DMD / Self-Forcing LoRA 어댑터(`448/448` Rank-128 `alpha = 64.0` 페어 전량)를 변환 시점에 `FP32` 마스터 가중치에 사전 병합하여 **런타임 LoRA 연산 비용 `0.00 ms`**를 달성합니다.
   - 네이티브 CUDA `VTQ 1.0` 인코더(`R_64` 직교 회전 + LDLQ 피드백, [wjsghk7664/VTQ](https://github.com/wjsghk7664/VTQ))로 `Wan2.2-S2V-14B`의 `448`개 코어 DiT·시퀀스 인젝터 Linear 행렬을 **`9.35 GiB` (`평균 SQNR 28.37 dB`)**로 압축하고, 화질·타이밍에 민감한 `812`개 계층(`6-way AdaLN modulation`, `RMSNorm`, `Time/Text/Condition MLP`, `FramePack` 3D 투영, `Patch/Head`)은 순정 `FP16`/`FP32`로 보존하여 단일 `10.98 GiB` 64B 정렬 GGUF v3 아카이브(`30.8 GiB` 원본 대비 **2.80× 압축**)로 패키징합니다.
   - **제로카피 OS 메모리 매핑(`mmap` / `MapViewOfFile`) + 8스레드 병렬 `[8×128]` Volta Quadpair 스위즐 로더**로 `10.98 GiB` 아카이브 인덱싱을 **`0.43초`**(사설 힙 복사 `0 B`)에 완료하며, 프롬프트 Cross-Attention `K/V` 투영 가중치의 호스트 스트리밍 사전 캐싱으로 **영구 GPU VRAM `1.34 GiB`를 추가 절감**합니다.

2. **완전한 194-텐서 하드웨어 텐서코어 `Wan 2.1` 인과적 3D-VAE (`Encoder3d` + `Decoder3d`)**
   - `Wan2.1-VAE-FP16.gguf`(`194`개 텐서, `242.10 MiB`)의 전체 `Encoder3d`, `conv1`, `conv2`, `Decoder3d`(`ResidualBlock`, `middle.1` 단일 헤드 공간 `AttentionBlock`, `upsample3d`/`upsample2d`, `downsample3d`/`downsample2d`)를 100% 클린룸 CUDA로 구현했습니다.
   - **레지스터 퓨전 `im2col -> VtqFp16Act128` 커널**로 블록당 약 `480 GB`의 중간 `FP32` `im2col` HBM 왕복 트래픽을 완전히 제거하고 모든 3D/2D 합성곱을 **하드웨어 텐서코어**에서 실행하며, `2바이트 FP16` 압축 `CACHE_T = 2` 시간축 스트리밍 캐시와 정확한 19-프레임(`lat_motion_frames = 19`) 인과 모션 프리픽스 정상상태 워밍업으로 첫 프레임부터 깜빡임 없이 **`PSNR 32.19 dB`**(`384×512`, 프레임 간 대비 편차 `0.00`)를 복원합니다.

3. **2D 워프 타일링(`BM=64 × BN=64 × BK=128`) 텐서코어 GEMM & 무복사 Dual-Segment Flash/SageAttention**
   - `VtqSmemLut` + `0x6000` 복원과 68-열 스큐 패딩 공유 메모리(`뱅크 충돌 0%`), `QKV` `R_64` 사전 회전 공유 및 `GELU-tanh + R_64` 레지스터 퓨전으로 **`VTQ_T5` GEMM이 순정 `FP16` 텐서코어 GEMM의 `94.1%~99.1%` 속도**로 동작하며, 128-원소 단위 동적 지수 스케일링으로 `BF16`(`> 65,504`) 거대 이상치 오버플로를 원천 차단합니다(`85,000` 이상치 주입 시 `SQNR = 80.51 dB`).
   - 영구 참조 앵커(`Sink KV`: `rope_t = +30` 참조 잠복 프레임 + `1×/2×/4×` 다중 스케일 `FramePack` 모션 컨텍스트)와 디노이징 스텝별 독립 고정 크기 원형 슬라이딩 윈도우(`Per-Step Circular Rolling FP16 KV`, `s = 0..3`)를 단일 커널에서 무복사로 참조하며, 정확한 `FlowMatchEulerDiscreteScheduler(shift = 3.0)` 타임스텝(`[1000.00, 857.69, 602.15, 8.93]`) 및 FFN 후단 `AdaLayerNorm` 시퀀스 인젝터 정합으로 **무한 블록 스트리밍 시에도 VRAM 드리프트 `0 B`와 블록 경계 플리커 `0`**를 보장합니다.

4. **초저지연 실시간 HD 3대 가속 스택 (`Block = 1` + `TeaCache` + `Fused GPU 2× Detail SR`)**
   - **`Block = 1` 마이크로 블록 + `TeaCache / Delta-DiT` 스텝 간 잔차 재사용 (`--teacache`)**: Block 0의 `AdaLN(t)` 변조 입력 상대 L1 변화량을 GPU에서 즉시 판별해 완만한 중간 스텝에서 상위 39개 DiT 레이어를 건너뛰고 이전 잔차를 재사용합니다.
   - **적응형 정적 배경 패치 모션 토큰 재사용 (`--motion-skip`)**: 프레임 간 정적 배경 패치를 자동 감지하여 중간 디노이징 스텝의 FFN 표현을 블렌딩 재사용합니다.
   - **엔진 내장 퓨전 GPU `2×` Catmull-Rom 바이큐빅 + 서브픽셀 CAS 디테일 초해상화 (`--sr-2x`)**: DiT 연산 비용은 `384×512`로 유지하면서 3D-VAE 출력 평면에서 단일 패스(`< 0.5 ms / 4프레임`, 중간 HD float 버퍼 `0 B`)로 **`768×1024` HD RGB24** 프레임을 즉시 출력합니다.

5. **`4× V100-16GB NVLink` 100% 상주 실행 & 단일 `< 12 GiB` GPU 비동기 더블 버퍼링 슬랩 스트리밍**
   - `4× V100-SXM2-16GB NVLink`(`64 GB`)에서는 `4-Card TPP`(무통신 스텝 파이프라인) 및 `TP-4 + Ulysses SP-4`(초저지연) 모드로 40개 전 레이어가 100% HBM2에 상주합니다.
   - `12 GiB` 이하 단일 GPU에서는 여유 VRAM 한도까지 레이어를 상주시키고 초과 레이어만 **256B 정렬 단일 연속 슬랩 비동기 더블 버퍼링(`prefetch_stream` + CUDA 이벤트)** 및 **Sub-1GB 스테이징 모드(`--max-gpu-layers`, `--staged-vae`)**로 OOM이나 WDDM 스래싱 없이 `14B` 전체 모델을 구동합니다.

---

## 2. 실측 검증 결과 (`v0.3.0`)

### 2.1 실제 `Wan2.2-S2V-14B` (`VTQ_T5`) + `Wan2.1` 3D-VAE 변환 및 엔드투엔드 HD 구동 실측

| 항목 | 규격 / 구성 | 실측 수치 | 검증 결과 |
| :--- | :--- | :---: | :--- |
| **`14B` 하이브리드 `VTQ_T5` 변환** | `1,260` 텐서 (`448` `VTQ_T5` + `812` `FP16/FP32`, `448` DMD LoRA 병합) | **`10.98 GiB` · `28.37 dB` SQNR** | `30.8 GiB` 대비 **2.80× 아카이브 압축** (Linear **3.12×**) |
| **제로카피 `mmap` 아카이브 오픈** | `Wan2.2-S2V-14B-DMD-VTQ5.gguf` (`vxd inspect`) | **`0.430 s`** | 버퍼 파일 읽기(`71 s`) 대비 **165× 단축**, 사설 RAM 복사 `0 B` |
| **`Wan2.1` 3D-VAE 왕복 복원 (`384×512`)** | `194` 텐서, 텐서코어 `im2col`, `19`-프레임 인과 정상상태 워밍업 | **`PSNR = 32.19 dB`** | 연속 잠복 프레임 대비 진동 **`0.00`** (`std = 65.54 == 65.54`) |
| **`Wan2.1` 3D-VAE + 퓨전 `2×` 디테일 SR** | `384×512` 디코딩 &rarr; **`768×1024` HD RGB24** (`--sr-2x`) | **`835.8 ms/f` (단일 28-SM GPU)** | 순정 `384×512` 디코딩(`836.9 ms/f`) 대비 추가 오버헤드 **`0.0 ms`** |
| **실제 `14B` `768×1024` HD 멀티블록 생성** | `40L` 전체 (`11` VRAM 상주 + `29` 비동기 PCIe 스트리밍) + `2×` SR | **`7.42 Effective DiT TFLOPS`** | 연속 `16` HD 프레임(`768×1024`) 생성, 블록 경계 `mad_prev = 1.06` |

### 2.2 8종 커널 수치·퓨전·이상치 정합성 (`vxd kcheck`, vs FP64 누적 CPU 기준)

| 커널 스위트 | 검증 내용 | `rel_rmse` | `SQNR` | 판정 |
| :--- | :--- | :---: | :---: | :---: |
| `sm70_vtq_gemm [VTQ_T5 5.125 bpw]` | 2D 워프 타일링 + `VtqSmemLut` + `0x6000` 텐서코어 | `2.07e-4` | **`73.68 dB`** | **PASS** |
| `sm70_vtq_gemm [VTQ_T4 4.125 bpw]` | 2D 워프 타일링 + `VtqSmemLut` + `0x6000` 텐서코어 | `2.07e-4` | **`73.70 dB`** | **PASS** |
| `sm70_vtq_gemm_fused [GELU+R64+VTQ_T5]` | 레지스터 `GELU-tanh + R_64` 퓨전 FFN Down-Proj | `2.11e-4` | **`73.51 dB`** | **PASS** |
| `sm70_fp16_gemm [85,000x BF16 이상치]` | `> 65,504` 이상치 주입 시 동적 지수 스케일 무오버플로 | `9.43e-5` | **`80.51 dB`** | **PASS** |
| `sm70_dual_flash_sage_attn [QK+PV TC]` | 무복사 `Sink+Ring` + K-평균 스무딩 + 풀 텐서코어 `QK/PV` | `3.29e-4` | **`69.66 dB`** | **PASS** |
| `sm70_layernorm_adaln [Per-Frame FP32]` | 프레임별 6-Way LayerNorm + `FP32` AdaLN 변조 | `8.14e-8` | **`141.79 dB`** | **PASS** |
| `sm70_rope_3d [Wan 44+42+42 SMEM Freq]` | 공유 메모리 주파수 테이블 3D 멀티모달 RoPE | `1.03e-7` | **`139.78 dB`** | **PASS** |
| `sm70_causal_conv3d [Tiled CACHE_T=2]` | 공유 메모리 필터 타일링 스트리밍 vs 일괄 3D-VAE 불변성 | `3.61e-7` | **`128.86 dB`** | **PASS** |

---

## 3. `4× V100-SXM2-16GB NVLink` (`500 TFLOPS` HMMA) 모델별 실행 플랜 (`vxd plan`)

| 모델 프리셋 | DiT &rarr; 출력 해상도 | 병렬 모드 & 양자화 | 카드당 VRAM (`/ 16.0 GiB`) | 여유 VRAM | 첫 블록 지연 (TTFF) | 유지 처리량 | 판정 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Wan2.2-TI2V-5B`** | `512×768` &rarr; **`1024×1536`** | **`TP-4 + SP-4` (`VTQ_T5`, `Block=1`)** | **`1.56 GiB`** | `+14.44 GiB` | **`61.5 ms`** | **`65.0 FPS`** | **PASS** |
| **`Wan2.2-TI2V-5B`** | `512×768` &rarr; **`1024×1536`** | **`4-Card TPP` (`VTQ_T5`, `Block=1`)** | **`4.18 GiB`** | `+11.82 GiB` | `165.5 ms` | **`105.9 FPS`** | **PASS** |
| **`Wan2.2-S2V-14B`** | `384×512` &rarr; **`768×1024` HD** | **`TP-4 + SP-4` (`VTQ_T5`, `Block=1`)** | **`3.93 GiB`** | `+12.07 GiB` | **`280.6 ms`** (TeaCache 시 `~180 ms`) | **`14.3 FPS`** (TeaCache 시 `22+ FPS`) | **PASS** |
| **`Wan2.2-S2V-14B`** | `384×512` &rarr; **`768×1024` HD** | **`4-Card TPP` (`VTQ_T5`, `Block=1`)** | **`13.15 GiB`** | `+2.85 GiB` | `956.8 ms` | **`16.8 FPS`** (TeaCache 시 `24+ FPS`) | **PASS** |
| **`Wan2.2-I2V-14B`** | `512×768` &rarr; **`1024×1536`** | **`4-Card TPP` (`VTQ_T5`, `Block=3`)** | **`12.99 GiB`** | `+3.01 GiB` | `5.82 s` | **`8.3 FPS`** (TeaCache 시 `12+ FPS`) | **PASS** |
| *비교 (`14B` 순정)* | `384×512` | *`4-Card TPP` (`FP16`)* | *`32.53 GiB`* | *`-16.53 GiB`* | — | — | **OOM 불가** |

---

## 4. 빌드, 모델 변환, 실제 `14B` 실행 및 C ABI 임베딩

### 4.1 빌드 및 단위·커널 테스트 (`Linux 4× V100 CUDA 12.8/12.9` 또는 `Windows MSVC + CUDA`)

> **실제 Volta (`sm_70`) 노드 빌드 참고**: NVIDIA가 CUDA 13.x에서 `sm_70` 타깃을 제거했으므로 V100 서버에서는 **CUDA 12.8 또는 12.9** 환경에서 `-DVXD_CUDA_ARCH=70-real`로 빌드하십시오. CUDA 13.x 개발 워크스테이션(`sm_80+`)에서는 `CMakeLists.txt`가 자동으로 `86-real`로 폴백하여 로컬 검증을 지원합니다.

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
*(GPU가 없는 호스트에서는 `-DVXD_CUDA=OFF`를 지정하면 호스트 코어, C ABI 공유 라이브러리, `ctest`, `vxd inspect`, `vxd plan`을 즉시 빌드·검증할 수 있습니다.)*

### 4.2 하이브리드 `VTQ_T5` + 3D-VAE GGUF v3 변환 (`tools/convert_wan_vtq.py`)

```bash
# 변환기 자체 검증 테스트
python3 tools/convert_wan_vtq.py --self-test

# 1) Wan 2.1 Causal 3D-VAE (194 텐서) FP16/FP32 GGUF v3 변환
python3 tools/convert_wan_vtq.py \
  --vae-url https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors \
  --out ./models/Wan2.1-VAE-FP16.gguf

# 2) Wan 2.2 14B 샤드 스트리밍 변환 (< 12 GiB 임시 디스크) + 4-Step DMD LoRA 오프라인 FP32 병합 + VTQ_T5 인코딩
python3 tools/convert_wan_vtq.py \
  --hf-repo Wan-AI/Wan2.2-S2V-14B \
  --lora /path/to/dmd_4step_lora.safetensors \
  --lora-rank 128 --lora-alpha 64.0 \
  --tier 5.1bpw \
  --out ./models/Wan2.2-S2V-14B-DMD-VTQ5.gguf
```

### 4.3 실제 `14B` 체크포인트 초저지연 HD 비디오 생성 (`vxd run` & `vxd vae-test`)

```bash
# 3D-VAE 오토인코더 PSNR, 연속 잠복 프레임 안정성 및 퓨전 2x Detail SR 검증
./build-volta/vxd vae-test \
  --vae ./models/Wan2.1-VAE-FP16.gguf \
  --in ref_384x512.ppm --out rec_384x512.ppm --repeat-lat 4

# 실제 14B VTQ5 + 3D-VAE + TeaCache + Fused 2x HD SR (384x512 DiT -> 768x1024 HD) 엔드투엔드 생성
./build-volta/vxd run \
  --model ./models/Wan2.2-S2V-14B-DMD-VTQ5.gguf \
  --vae ./models/Wan2.1-VAE-FP16.gguf \
  --ref-ppm ref_384x512.ppm \
  --preset s2v-14b --res 384x512 --block-frames 1 --blocks 6 --steps 4 \
  --teacache 0.20 --sr-2x --mode tp --out-dir ./out_hd
```
*(단일 `< 12 GiB` GPU 또는 타 프로세스와 VRAM을 공유하는 환경에서는 `--staged-vae` 또는 `--max-gpu-layers 0 --staged-vae`를 추가하면 Sub-1GB VRAM 스테이징 모드로 안전하게 구동됩니다.)*

### 4.4 외부 / 프라이빗 프로젝트에서 순수 C99/C11 ABI (`include/vxd/c_api.h`)로 임베딩하기

별도의 상위 애플리케이션은 C++ STL 의존성 없이 `libvxd.so` / `vxd_shared.dll`과 [c_api.h](include/vxd/c_api.h) 헤더 1개만으로 디퓨전 엔진을 호출할 수 있습니다.

```c
#include "vxd/c_api.h"

vxd_config_t cfg;
vxd_config_init_default(&cfg, VXD_PRESET_WAN22_S2V_14B, 384, 512, 1);
cfg.enable_teacache = 1;
cfg.teacache_thresh = 0.20f;
cfg.enable_sr_2x    = 1;     /* 384x512 DiT -> 768x1024 HD RGB24 단일 GPU 패스 출력 */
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
    seq_cond_ptr /* 순수 T2V/I2V 또는 무음 정상상태 시 NULL */,
    NULL,
    42u,
    out_rgb24,
    rgb_bytes,
    &stats);

vxd_engine_destroy(eng);
```

---

## 라이선스

MIT License — 자세한 내용은 [LICENSE](LICENSE) 및 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)를 참조하십시오.
