# VoltaXceed-Diffusion (`vxd`)

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <strong>日本語</strong>
</p>

<p align="center">
  <a href="#4-v100-sxm2-16gb-nvlink-実行プラン"><img src="https://img.shields.io/badge/Target-NVIDIA%20Volta%20sm__70-76B900.svg" alt="ターゲット: NVIDIA Volta sm_70" /></a>
  <a href="#クイックスタート"><img src="https://img.shields.io/badge/CUDA-12.8%20%7C%2012.9%20%28sm__70%29-blue.svg" alt="CUDA 12.8 | 12.9" /></a>
  <a href="include/vxd/c_api.h"><img src="https://img.shields.io/badge/ABI-Pure%20C99%2FC11-0D9488.svg" alt="純粋な C99/C11 ABI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="ライセンス: MIT" /></a>
</p>

**VoltaXceed-Diffusion (`vxd`)** は、**`1–4× NVIDIA Volta (sm_70: Tesla V100 16/32 GB, Titan V)`** 向けにクリーンルーム実装された C++20/CUDA 動画拡散エンジンです。

`BF16` ボトルネックや Python/PyTorch オーバーヘッドを一切排除し、**`Wan 2.1 / 2.2`**（`T2V-1.3B`、`TI2V-5B`、`I2V/T2V-14B`、`S2V-14B`、4 ステップ DMD / Self-Forcing 因果ストリーミング）を実行します。

依存関係ゼロの静的ライブラリ `vxd_core`、および C/C++、Rust、Python `ctypes`、C#/.NET から呼び出せる**純粋な C99/C11 ABI**（[`include/vxd/c_api.h`](include/vxd/c_api.h)、`libvxd.so` / `vxd_shared.dll`）として提供されます。

**目次:** [クイックスタート](#クイックスタート) · [C99/C11 組み込み](#4-純粋な-c99c11-安定-abi-による組み込み) · [アーキテクチャ (`v0.3.0`)](#コアアーキテクチャと-v030-の革新技術) · [ベンチマークと `kcheck`](#検証済み-v030-ベンチマークと数値ゲート) · [4× V100 実行プラン](#4-v100-sxm2-16gb-nvlink-実行プラン) · [変更履歴](CHANGELOG.md)

<p align="center">
  <img src="assets/wan22_14b_vtq5_hd_768x1024.webp" width="384" alt="実モデル Wan 2.2 14B ハイブリッド VTQ_T5 768x1024 HD 因果ストリーミング出力" />
  <br />
  <sub><b>実モデル <code>14B</code> ハイブリッド <code>VTQ_T5</code>（<code>5.125 bpw</code>、<code>10.98 GiB</code>）+ 194 テンソル Tensor-Core <code>Wan 2.1</code> 3D-VAE + 融合 GPU <code>2×</code> SR（<code>384×512</code> &rarr; <code>768×1024</code> HD、4 ステップ Shifted DMD、コントラストちらつき <code>0.00</code>）</b></sub>
</p>

---

## クイックスタート

### 1. ビルドと検証ゲートの実行

> [!NOTE]
> 実機の Volta（`sm_70`）サーバーでは、**CUDA 12.8 または 12.9** を使用し、`-DVXD_CUDA_ARCH=70-real` を指定してください（*NVIDIA は CUDA 13.x で `sm_70` サポートを廃止しました*）。
>
> CUDA 13.x ワークステーション（`sm_80+`）では、`CMakeLists.txt` が自動的に `86-real` へフォールバックします。GPU 非搭載のホストビルドを行う場合は `-DVXD_CUDA=OFF` を指定してください。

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

### 2. `Wan 2.1 / 2.2` チェックポイント（+ 4 ステップ DMD LoRA）の `VTQ_T5` GGUF v3 への変換

```bash
# オフライン変換ツールのセルフテストを実行
python3 tools/convert_wan_vtq.py --self-test

# 1. Wan 2.1 因果 3D-VAE（194 テンソル）を 64B アライン FP16/FP32 GGUF v3 に変換
python3 tools/convert_wan_vtq.py \
  --vae-url https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors \
  --out ./models/Wan2.1-VAE-FP16.gguf

# 2. Wan 2.2 14B をストリーミング変換（ディスク空き容量 < 12 GiB）+ オフライン FP32 DMD LoRA 融合 + VTQ_T5
python3 tools/convert_wan_vtq.py \
  --hf-repo Wan-AI/Wan2.2-S2V-14B \
  --lora /path/to/dmd_4step_lora.safetensors \
  --lora-rank 128 --lora-alpha 64.0 \
  --tier 5.1bpw --out ./models/Wan2.2-S2V-14B-DMD-VTQ5.gguf
```

### 3. 実モデル `14B` HD 動画生成と 3D-VAE 診断の実行

```bash
# 3D-VAE の PSNR、時間的安定性、および融合 GPU 2x Detail SR を検証
./build-volta/vxd vae-test \
  --vae ./models/Wan2.1-VAE-FP16.gguf \
  --in ref_384x512.ppm --out rec_384x512.ppm --repeat-lat 4

# 768x1024 HD 因果ストリーミング動画を生成（384x512 DiT + TeaCache + 融合 2x SR）
./build-volta/vxd run \
  --model ./models/Wan2.2-S2V-14B-DMD-VTQ5.gguf \
  --vae ./models/Wan2.1-VAE-FP16.gguf \
  --ref-ppm ref_384x512.ppm \
  --preset s2v-14b --res 384x512 --block-frames 1 --blocks 6 --steps 4 \
  --teacache 0.20 --sr-2x --mode tp --out-dir ./out_hd
```

> VRAM `< 12 GiB` のシングル GPU や共有ワークステーションでは、`--staged-vae` または `--max-gpu-layers 0 --staged-vae` を追加することで 1 GB 未満 VRAM でのステージ実行が可能です。

### 4. 純粋な C99/C11 安定 ABI による組み込み

C++ STL 依存なしで、単一のヘッダー（[`include/vxd/c_api.h`](include/vxd/c_api.h)）だけで `libvxd.so` / `vxd_shared.dll` を組み込めます。

<details>
<summary><b>最小構成の C99/C11 組み込み例を表示</b></summary>

```c
#include "vxd/c_api.h"

vxd_config_t cfg;
vxd_config_init_default(&cfg, VXD_PRESET_WAN22_S2V_14B, 384, 512, 1);
cfg.enable_teacache = 1;
cfg.teacache_thresh = 0.20f;
cfg.enable_sr_2x    = 1;     /* 単一 GPU パスで 384x512 DiT -> 768x1024 HD RGB24 へ出力 */
cfg.sr_sharpen      = 0.25f;

vxd_engine_t* eng = vxd_engine_create();
int32_t gpus[4] = {0, 1, 2, 3};
vxd_engine_load_archive(eng, "Wan2.2-S2V-14B-DMD-VTQ5.gguf", &cfg, VXD_PARALLEL_TP_SP, gpus, 4);
vxd_engine_attach_vae_archive(eng, "Wan2.1-VAE-FP16.gguf");

float ref_latent[16 * (512 / 8) * (384 / 8)];
vxd_engine_encode_reference_rgb24(eng, ref_rgb24_ptr, 512, 384, ref_latent, sizeof(ref_latent) / sizeof(float));
vxd_engine_prefill_context(eng, ref_latent, prompt_emb_ptr, prompt_len);

size_t rgb_bytes = vxd_engine_rgb_bytes_per_block(eng);  /* 4 * 1024 * 768 * 3 バイト */
vxd_block_stats_t stats;
vxd_engine_generate_block(
    eng,
    seq_cond_ptr /* 純粋な T2V/I2V または無音定常状態では NULL を指定 */,
    NULL,
    42u,
    out_rgb24,
    rgb_bytes,
    &stats);

vxd_engine_destroy(eng);
```

</details>

---

## コアアーキテクチャと `v0.3.0` の革新技術

### 1. オフライン `FP32` DMD LoRA 事前マージ + ハイブリッド `VTQ_T5`（`5.125 bpw`）

- **ゼロコスト LoRA**: 全 `448/448` の Rank-128（`alpha=64.0`）4 ステップ DMD LoRA をオフラインで `FP32` マスター重みへ事前融合（実行時 LoRA コスト **`0.00 ms`**）。
- **ハイブリッド圧縮（`10.98 GiB`、`2.80×` 軽量化）**:
  - `448` 個の DiT/injector 線形層（Linear）を CUDA [VTQ 1.0](https://github.com/wjsghk7664/VTQ) でエンコード（`9.35 GiB`、**`28.37 dB` SQNR**）。
  - 精度感度の高い `812` テンソル（`AdaLN`、`RMSNorm`、`FramePack`、`Patch/Head`）は厳密な `FP16`/`FP32` のまま保持。
- **ゼロコピー `mmap` ローダー**: `10.98 GiB` を **`0.43 s`** でインデックス化（コピー量 `0 B`）、8 スレッド `[8×128]` Quadpair スウィズル、およびホストキャッシュ Cross-Attn `K/V` による VRAM 削減（**`-1.34 GiB`** VRAM）。

### 2. 完全 194 テンソル Tensor-Core `Wan 2.1` 因果 3D-VAE

- クリーンルーム実装の CUDA `Encoder3d` + `Decoder3d`（`242.10 MiB`、`194` テンソル）。レジスタ融合 `im2col -> VtqFp16Act128` により、ブロックあたり `~480 GB` の中間 HBM トラフィックを排除。
- コンパクトな `FP16` `CACHE_T=2` ストリーミングキャッシュと `19` フレーム定常状態ウォームアップにより、フレーム間コントラストドリフト **`0.00`** で **`32.19 dB` PSNR**（`384×512`）を達成。

### 3. ワープタイル `VTQ` GEMM とゼロコピー・デュアルセグメント Flash/SageAttention

- **Tensor-Core GEMM（`BM=64 × BN=64 × BK=128`）**:
  - `VtqSmemLut` + `0x6000` 直接 `FP16` 復元（バンクコンフリクト `0%`）、共有 `QKV R_64`、および融合 `GELU-tanh+R_64`。
  - 重みメモリトラフィックを **`3.12×`** 削減しながら、ネイティブ `FP16` スループットの **`94.1–99.1%`** を達成。
  - 128 要素ごとの動的スケーリングにより `> 65,504` の `BF16` 外れ値を保護（`85,000` 入力時に **`80.51 dB`**）。
- **デュアルセグメント Attention**:
  - ゼロコピー常駐 `Sink`（`ref + 1×/2×/4× FramePack`）+ ステップごとの循環 `FP16` ローリング KV（`s=0..3`）。
  - 厳密な `FlowMatchEulerDiscreteScheduler(shift=3.0)` により、**`0 B` VRAM ドリフト**とブロック間ちらつきゼロを保証。

### 4. リアルタイム HD スタックとマルチ／シングル GPU スケーリング

- **`Block=1` + `TeaCache`（`--teacache`）+ 静的背景再利用（`--motion-skip`）**: 変化の少ないステップで深い層をスキップし、背景 FFN パッチを再利用。
- **融合 GPU `2×` Detail SR（`--sr-2x`）**: Catmull-Rom Bicubic + スムーズなサブピクセル CAS により、`384×512` → **`768×1024` HD RGB24** を `< 0.5 ms` / 4 フレームで生成（中間浮動小数点バッファ `0 B`）。
- **マルチ GPU HBM2 と `< 12 GiB` 非同期ストリーミング**:
  - **`4× V100` での 100% HBM2 常駐**: NVLink 経由の `4-Card TPP` および `TP-4 + Ulysses SP-4` に対応。
  - **シングル GPU（`< 12 GiB`）**: 256B ダブルバッファ PCIe スラブストリーミングおよび 1 GB 未満 VRAM ステージングに対応。

---

## 検証済み `v0.3.0` ベンチマークと数値ゲート

### 1. エンドツーエンド実モデル `14B`（`VTQ_T5`）および `Wan 2.1` 3D-VAE 検証

| ベンチマーク / 検証ゲート | 構成 | 実測結果 | 備考 |
| :--- | :--- | :---: | :--- |
| **`14B` ハイブリッド `VTQ_T5` 変換** | `1,260` テンソル（`448` `VTQ_T5` + `812` `FP16/FP32`、LoRA 融合済み） | **`10.98 GiB` · `28.37 dB`** | `30.8 GiB` `BF16` 比で **2.80× 圧縮**（線形層 **3.12×**） |
| **ゼロコピー `mmap` アーカイブ読込** | `Wan2.2-S2V-14B-DMD-VTQ5.gguf`（`vxd inspect`） | **`0.430 s`** | バッファ読込（`71 s`）比で **165× 高速**、コピー量 `0 B` |
| **`Wan 2.1` 3D-VAE ラウンドトリップ（`384×512`）** | `194` テンソル、TC `im2col`、`19` フレームウォームアップ | **`PSNR = 32.19 dB`** | コントラストドリフト `0.00`（`std = 65.54 == 65.54`） |
| **`Wan 2.1` 3D-VAE + 融合 `2×` SR** | `384×512` &rarr; **`768×1024` HD RGB24**（`--sr-2x`） | **`835.8 ms/frame`** *(28-SM)* | ネイティブ `384×512`（`836.9 ms/f`）比でオーバーヘッド `0.0 ms` |
| **実モデル `14B` マルチブロック `768×1024` HD** | `40L`（`11` VRAM + `29` PCIe ストリーミング）+ `2×` SR | **`7.42 Eff. DiT TFLOPS`** | 連続 `16` HD フレーム（`mad_prev = 1.06`） |

### 2. 8 スイート GPU カーネル検証（`vxd kcheck`、FP64 CPU リファレンス比較）

| カーネルスイート | 検証対象 | `rel_rmse` | `SQNR` | 判定 |
| :--- | :--- | :---: | :---: | :---: |
| `sm70_vtq_gemm [VTQ_T5 5.125 bpw]` | 2D ワープタイル `VtqSmemLut` + `0x6000` TC GEMM | `2.07e-4` | **`73.68 dB`** | **PASS** |
| `sm70_vtq_gemm [VTQ_T4 4.125 bpw]` | 2D ワープタイル `VtqSmemLut` + `0x6000` TC GEMM | `2.07e-4` | **`73.70 dB`** | **PASS** |
| `sm70_vtq_gemm_fused [GELU+R64+VTQ_T5]` | レジスタ融合 `GELU-tanh + R_64` Down-Proj | `2.11e-4` | **`73.51 dB`** | **PASS** |
| `sm70_fp16_gemm [BF16 85,000x Outlier]` | 動的指数スケーリング TC GEMM（`> 65,504`） | `9.43e-5` | **`80.51 dB`** | **PASS** |
| `sm70_dual_flash_sage_attn [QK+PV TC]` | ゼロコピー `Sink+Ring` + K-Mean + TC `QK/PV` | `3.29e-4` | **`69.66 dB`** | **PASS** |
| `sm70_layernorm_adaln [Per-Frame FP32]` | 6-Way LayerNorm + フレーム単位 `FP32` AdaLN | `8.14e-8` | **`141.79 dB`** | **PASS** |
| `sm70_rope_3d [Wan 44+42+42 SMEM Freq]` | 共有メモリ周波数テーブル 3D RoPE | `1.03e-7` | **`139.78 dB`** | **PASS** |
| `sm70_causal_conv3d [Tiled CACHE_T=2]` | タイルストリーミング vs フルクリップ 3D-VAE 不変性 | `3.61e-7` | **`128.86 dB`** | **PASS** |

---

## `4× V100-SXM2-16GB NVLink` 実行プラン

ルーフライン実行プラン（`500 TFLOPS` HMMA、`vxd plan`）:

| モデルプリセット | DiT &rarr; 出力 | 並列モード・データ型 | VRAM / GPU | 空き容量 | 初回ブロック (TTFF) | 持続 FPS | 判定 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Wan2.2-TI2V-5B`** | `512×768` &rarr; `1024×1536` | `TP-4 + SP-4` (`VTQ_T5`, `B=1`) | **`1.56 GiB`** | `+14.44 GiB` | **`61.5 ms`** | **`65.0 FPS`** | **PASS** |
| **`Wan2.2-TI2V-5B`** | `512×768` &rarr; `1024×1536` | `4-Card TPP` (`VTQ_T5`, `B=1`) | **`4.18 GiB`** | `+11.82 GiB` | `165.5 ms` | **`105.9 FPS`** | **PASS** |
| **`Wan2.2-S2V-14B`** | `384×512` &rarr; `768×1024` | `TP-4 + SP-4` (`VTQ_T5`, `B=1`) | **`3.93 GiB`** | `+12.07 GiB` | **`280.6 ms`** *(TC 有効時 ~180)* | **`14.3 FPS`** *(TC 有効時 22+)* | **PASS** |
| **`Wan2.2-S2V-14B`** | `384×512` &rarr; `768×1024` | `4-Card TPP` (`VTQ_T5`, `B=1`) | **`13.15 GiB`** | `+2.85 GiB` | `956.8 ms` | **`16.8 FPS`** *(TC 有効時 24+)* | **PASS** |
| **`Wan2.2-I2V-14B`** | `512×768` &rarr; `1024×1536` | `4-Card TPP` (`VTQ_T5`, `B=3`) | **`12.99 GiB`** | `+3.01 GiB` | `5.82 s` | **`8.3 FPS`** *(TC 有効時 12+)* | **PASS** |
| *ベースライン (`14B` Raw)* | `384×512` | *`4-Card TPP` (`FP16`)* | *`32.53 GiB`* | *`-16.53 GiB`* | — | — | **OOM** |

---

## ライセンス

MIT ライセンスです。詳細は [LICENSE](LICENSE) および [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) をご覧ください。
