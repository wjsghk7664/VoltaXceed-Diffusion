# VoltaXceed-Diffusion (`vxd`)

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="#4-v100-sxm2-16gb-nvlink-모델별-실행-플랜"><img src="https://img.shields.io/badge/Target-NVIDIA%20Volta%20sm__70-76B900.svg" alt="Target: NVIDIA Volta sm_70" /></a>
  <a href="#빠른-시작"><img src="https://img.shields.io/badge/CUDA-12.8%20%7C%2012.9%20%28sm__70%29-blue.svg" alt="CUDA 12.8 | 12.9" /></a>
  <a href="include/vxd/c_api.h"><img src="https://img.shields.io/badge/ABI-Pure%20C99%2FC11-0D9488.svg" alt="Pure C99/C11 ABI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT" /></a>
</p>

**VoltaXceed-Diffusion (`vxd`)**은 **`1–4× NVIDIA Volta (sm_70: Tesla V100 16/32 GB, Titan V)`**용 클린룸 C++20/CUDA 비디오 디퓨전 엔진입니다.

**`Wan 2.1 / 2.2`**(`T2V-1.3B`, `TI2V-5B`, `I2V/T2V-14B`, `S2V-14B`, 4-Step DMD / Self-Forcing 인과 스트리밍)를 `BF16` 병목과 Python/PyTorch 오버헤드 없이 구동합니다.

무의존성 정적 라이브러리(`vxd_core`)와 **순수 C99/C11 공유 ABI**([`include/vxd/c_api.h`](include/vxd/c_api.h), `libvxd.so` / `vxd_shared.dll`)로 C/C++, Rust, Python `ctypes`, C#/.NET 앱에 바로 임베딩할 수 있습니다.

**빠른 이동:** [빠른 시작](#빠른-시작) · [C99/C11 임베딩](#4-순수-c99c11-안정-abi-임베딩) · [핵심 아키텍처 (`v0.3.0`)](#핵심-아키텍처-및-v030-혁신) · [실측 검증 · `kcheck`](#실측-검증-결과-v030) · [4× V100 실행 플랜](#4-v100-sxm2-16gb-nvlink-모델별-실행-플랜) · [변경 이력](CHANGELOG.md)

<p align="center">
  <img src="assets/wan22_14b_vtq5_hd_768x1024.webp" width="384" alt="Real Wan 2.2 14B Hybrid VTQ_T5 768x1024 HD Causal Streaming Output" />
  <br />
  <sub><b>실제 <code>14B</code> 하이브리드 <code>VTQ_T5</code> (<code>5.125 bpw</code>, <code>10.98 GiB</code>) + 194-텐서 텐서코어 <code>Wan 2.1</code> 3D-VAE + 퓨전 GPU <code>2×</code> SR (<code>384×512</code> &rarr; <code>768×1024</code> HD, 4-Step Shifted DMD, 대비 진동 <code>0.00</code>).</b></sub>
</p>

---

## 빠른 시작

### 1. 빌드 및 검증 게이트 실행

> [!NOTE]
> 실제 Volta (`sm_70`) 서버에서는 **CUDA 12.8 또는 12.9**에서 `-DVXD_CUDA_ARCH=70-real`로 빌드하세요 *(CUDA 13.x에서 `sm_70` 제거)*.
>
> CUDA 13.x 워크스테이션(`sm_80+`)에서는 `CMakeLists.txt`가 자동으로 `86-real`로 폴백하며, GPU가 없으면 `-DVXD_CUDA=OFF`를 지정하세요.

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

### 2. `Wan 2.1 / 2.2` 체크포인트 (+ 4-Step DMD LoRA) → `VTQ_T5` GGUF v3 변환

```bash
# 변환기 자체 검증 테스트
python3 tools/convert_wan_vtq.py --self-test

# 1. Wan 2.1 Causal 3D-VAE (194 텐서) FP16/FP32 GGUF v3 변환
python3 tools/convert_wan_vtq.py \
  --vae-url https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors \
  --out ./models/Wan2.1-VAE-FP16.gguf

# 2. Wan 2.2 14B 스트리밍 변환 (< 12 GiB 임시 디스크) + 오프라인 FP32 DMD LoRA 병합 + VTQ_T5
python3 tools/convert_wan_vtq.py \
  --hf-repo Wan-AI/Wan2.2-S2V-14B \
  --lora /path/to/dmd_4step_lora.safetensors \
  --lora-rank 128 --lora-alpha 64.0 \
  --tier 5.1bpw --out ./models/Wan2.2-S2V-14B-DMD-VTQ5.gguf
```

### 3. 실제 `14B` HD 비디오 생성 및 3D-VAE 진단 실행

```bash
# 3D-VAE PSNR, 연속 잠복 프레임 안정성 및 퓨전 2x Detail SR 검증
./build-volta/vxd vae-test \
  --vae ./models/Wan2.1-VAE-FP16.gguf \
  --in ref_384x512.ppm --out rec_384x512.ppm --repeat-lat 4

# 768x1024 HD 인과 스트리밍 생성 (384x512 DiT + TeaCache + Fused 2x SR)
./build-volta/vxd run \
  --model ./models/Wan2.2-S2V-14B-DMD-VTQ5.gguf \
  --vae ./models/Wan2.1-VAE-FP16.gguf \
  --ref-ppm ref_384x512.ppm \
  --preset s2v-14b --res 384x512 --block-frames 1 --blocks 6 --steps 4 \
  --teacache 0.20 --sr-2x --mode tp --out-dir ./out_hd
```

> `< 12 GiB` 단일 GPU나 공용 워크스테이션에서는 `--staged-vae` 또는 `--max-gpu-layers 0 --staged-vae`를 추가해 Sub-1GB VRAM 모드로 실행할 수 있습니다.

### 4. 순수 C99/C11 안정 ABI 임베딩

C++ STL 의존성 없이 `libvxd.so` / `vxd_shared.dll`과 헤더 1개([`include/vxd/c_api.h`](include/vxd/c_api.h))만으로 임베딩할 수 있습니다.

<details>
<summary><b>최소 C99/C11 임베딩 코드 예시 보기</b></summary>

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

</details>

---

## 핵심 아키텍처 및 `v0.3.0` 혁신

### 1. 오프라인 `FP32` DMD LoRA 병합 + 하이브리드 `VTQ_T5` (`5.125 bpw`)

- **무비용 LoRA**: `448/448` Rank-128(`alpha=64.0`) 4-Step DMD LoRA를 변환 시점에 `FP32` 마스터에 병합(**런타임 비용 `0.00 ms`**).
- **하이브리드 압축 (`10.98 GiB`, `2.80×` 축소)**:
  - `448`개 핵심 Linear 행렬을 CUDA [VTQ 1.0](https://github.com/wjsghk7664/VTQ)으로 압축(`9.35 GiB`, **`28.37 dB` SQNR**).
  - 민감한 `812`개 계층(`AdaLN`, `RMSNorm`, `FramePack`, `Patch/Head`)은 `FP16`/`FP32` 원형 보존.
- **제로카피 `mmap` 로더**: `10.98 GiB`를 **`0.43초`**(`0 B` 힙 복사)에 인덱싱하고 8스레드 `[8×128]` Quadpair 스위즐 + 호스트 Cross-Attn `K/V` 캐시로 **VRAM `1.34 GiB` 절감**.

### 2. 완전한 194-텐서 텐서코어 `Wan 2.1` 인과적 3D-VAE

- `Wan2.1-VAE-FP16.gguf`(`242.10 MiB`, `194` 텐서)의 `Encoder3d` + `Decoder3d`를 100% 클린룸 CUDA로 구현하고, 레지스터 퓨전 `im2col -> VtqFp16Act128`로 블록당 `~480 GB` 중간 HBM 트래픽 제거.
- `FP16` `CACHE_T=2` 캐시 + `19`-프레임 정상상태 워밍업으로 **`PSNR 32.19 dB`**(`384×512`)과 **`0.00`** 프레임 간 대비 편차 달성.

### 3. 2D 워프 타일 `VTQ` GEMM & 무복사 Dual-Segment Flash/SageAttention

- **텐서코어 GEMM (`BM=64 × BN=64 × BK=128`)**:
  - `VtqSmemLut` + `0x6000` 복원(`뱅크 충돌 0%`), `QKV R_64` 공유, `GELU-tanh+R_64` 퓨전 적용.
  - **순정 `FP16`의 `94.1–99.1%`** 속도를 **`3.12×`** 적은 대역폭으로 달성.
  - 128단위 동적 스케일링으로 `> 65,504` `BF16` 이상치 방어(`85,000`에서 **`SQNR 80.51 dB`**).
- **Dual-Segment 어텐션**:
  - 영구 `Sink`(`ref + 1×/2×/4× FramePack`) + 스텝별 독립 원형 `FP16` 롤링 KV(`s=0..3`).
  - `FlowMatchEulerDiscreteScheduler(shift=3.0)`로 무한 스트리밍 시 **VRAM 드리프트 `0 B`·플리커 `0`** 보장.

### 4. 실시간 HD 3대 가속 스택 & 멀티/단일 GPU 확장

- **`Block=1` + `TeaCache` (`--teacache`) + 정적 배경 재사용 (`--motion-skip`)**: 완만한 스텝에서 상위 레이어 및 정적 배경 FFN 연산 스킵.
- **퓨전 GPU `2×` 디테일 SR (`--sr-2x`)**: Catmull-Rom 바이큐빅 + 서브픽셀 CAS(`384×512` → **`768×1024` HD RGB24**, `< 0.5 ms` / 4프레임, 중간 HD float 버퍼 `0 B`).
- **멀티 GPU HBM2 상주 & `< 12 GiB` 비동기 스트리밍**:
  - **`4× V100` 100% HBM2**: NVLink에서 `4-Card TPP` 및 `TP-4 + Ulysses SP-4` 지원.
  - **단일 GPU (`< 12 GiB`)**: 256B 더블버퍼 PCIe 슬랩 스트리밍 및 Sub-1GB 스테이징 자동 지원.

---

## 실측 검증 결과 (`v0.3.0`)

### 1. 실제 `14B` (`VTQ_T5`) + `Wan 2.1` 3D-VAE 엔드투엔드 실측

| 항목 | 규격 / 구성 | 실측 수치 | 검증 결과 |
| :--- | :--- | :---: | :--- |
| **`14B` 하이브리드 `VTQ_T5` 변환** | `1,260` 텐서 (`448` `VTQ_T5` + `812` `FP16/FP32`, LoRA 병합) | **`10.98 GiB` · `28.37 dB`** | `30.8 GiB` 대비 **2.80× 압축** (Linear **3.12×**) |
| **제로카피 `mmap` 아카이브 오픈** | `Wan2.2-S2V-14B-DMD-VTQ5.gguf` (`vxd inspect`) | **`0.430 s`** | 버퍼 읽기(`71 s`) 대비 **165× 단축**, 복사 `0 B` |
| **`Wan 2.1` 3D-VAE 왕복 복원 (`384×512`)** | `194` 텐서, TC `im2col`, `19`-프레임 워밍업 | **`PSNR = 32.19 dB`** | 대비 진동 **`0.00`** (`std = 65.54 == 65.54`) |
| **`Wan 2.1` 3D-VAE + 퓨전 `2×` SR** | `384×512` &rarr; **`768×1024` HD RGB24** (`--sr-2x`) | **`835.8 ms/f`** *(28-SM)* | 순정 `384×512`(`836.9 ms/f`) 대비 오버헤드 **`0.0 ms`** |
| **실제 `14B` `768×1024` HD 멀티블록** | `40L` (`11` VRAM + `29` PCIe 스트리밍) + `2×` SR | **`7.42 Eff. DiT TFLOPS`** | 연속 `16` HD 프레임 (`mad_prev = 1.06`) |

### 2. 8종 커널 수치 정합성 (`vxd kcheck`, vs FP64 CPU 기준)

| 커널 스위트 | 검증 내용 | `rel_rmse` | `SQNR` | 판정 |
| :--- | :--- | :---: | :---: | :---: |
| `sm70_vtq_gemm [VTQ_T5 5.125 bpw]` | 2D 워프 타일링 + `VtqSmemLut` + `0x6000` TC | `2.07e-4` | **`73.68 dB`** | **PASS** |
| `sm70_vtq_gemm [VTQ_T4 4.125 bpw]` | 2D 워프 타일링 + `VtqSmemLut` + `0x6000` TC | `2.07e-4` | **`73.70 dB`** | **PASS** |
| `sm70_vtq_gemm_fused [GELU+R64+VTQ_T5]` | 레지스터 `GELU-tanh + R_64` 퓨전 Down-Proj | `2.11e-4` | **`73.51 dB`** | **PASS** |
| `sm70_fp16_gemm [85,000x BF16 이상치]` | `> 65,504` 이상치 동적 지수 스케일 무오버플로 | `9.43e-5` | **`80.51 dB`** | **PASS** |
| `sm70_dual_flash_sage_attn [QK+PV TC]` | 무복사 `Sink+Ring` + K-평균 + TC `QK/PV` | `3.29e-4` | **`69.66 dB`** | **PASS** |
| `sm70_layernorm_adaln [Per-Frame FP32]` | 6-Way LayerNorm + 프레임별 `FP32` AdaLN | `8.14e-8` | **`141.79 dB`** | **PASS** |
| `sm70_rope_3d [Wan 44+42+42 SMEM Freq]` | 공유 메모리 주파수 테이블 3D RoPE | `1.03e-7` | **`139.78 dB`** | **PASS** |
| `sm70_causal_conv3d [Tiled CACHE_T=2]` | 타일 스트리밍 vs 일괄 3D-VAE 불변성 | `3.61e-7` | **`128.86 dB`** | **PASS** |

---

## `4× V100-SXM2-16GB NVLink` 모델별 실행 플랜

루프라인 실행 계획(`500 TFLOPS` HMMA, `vxd plan`):

| 모델 프리셋 | DiT &rarr; 출력 | 병렬 모드 & 양자화 | 카드당 VRAM | 여유 VRAM | 첫 블록 (TTFF) | 유지 처리량 | 판정 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Wan2.2-TI2V-5B`** | `512×768` &rarr; `1024×1536` | `TP-4 + SP-4` (`VTQ_T5`, `B=1`) | **`1.56 GiB`** | `+14.44 GiB` | **`61.5 ms`** | **`65.0 FPS`** | **PASS** |
| **`Wan2.2-TI2V-5B`** | `512×768` &rarr; `1024×1536` | `4-Card TPP` (`VTQ_T5`, `B=1`) | **`4.18 GiB`** | `+11.82 GiB` | `165.5 ms` | **`105.9 FPS`** | **PASS** |
| **`Wan2.2-S2V-14B`** | `384×512` &rarr; `768×1024` | `TP-4 + SP-4` (`VTQ_T5`, `B=1`) | **`3.93 GiB`** | `+12.07 GiB` | **`280.6 ms`** *(TC ~180)* | **`14.3 FPS`** *(TC 22+)* | **PASS** |
| **`Wan2.2-S2V-14B`** | `384×512` &rarr; `768×1024` | `4-Card TPP` (`VTQ_T5`, `B=1`) | **`13.15 GiB`** | `+2.85 GiB` | `956.8 ms` | **`16.8 FPS`** *(TC 24+)* | **PASS** |
| **`Wan2.2-I2V-14B`** | `512×768` &rarr; `1024×1536` | `4-Card TPP` (`VTQ_T5`, `B=3`) | **`12.99 GiB`** | `+3.01 GiB` | `5.82 s` | **`8.3 FPS`** *(TC 12+)* | **PASS** |
| *비교 (`14B` 순정)* | `384×512` | *`4-Card TPP` (`FP16`)* | *`32.53 GiB`* | *`-16.53 GiB`* | — | — | **OOM** |

---

## 라이선스

MIT License — [LICENSE](LICENSE) 및 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 참고.
