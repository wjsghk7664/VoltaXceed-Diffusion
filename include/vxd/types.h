#pragma once
// VoltaXceed-Diffusion (vxd) — Core Tensor Types & Wan 2.1 / 2.2 Video Diffusion Model Configuration
// Target: 1-4x NVIDIA Tesla V100-SXM2-16GB/32GB NVLink (sm_70) High-Throughput Diffusion Inference Engine
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "vxd/vtq.h"

namespace vxd {

// Canonical GGUF v3 tensor data types supported by VoltaXceed-Diffusion
enum class DType : int32_t {
  F32      = 0,
  F16      = 1,
  Q8_0     = 8,
  BF16     = 30,
  VTQ_T2   = vx::quant::vtq::kVTQ_T2,    // 64: 2.125 bpw (34 B / 128)
  VTQ_T2P5 = vx::quant::vtq::kVTQ_T2P5,  // 65: 2.625 bpw (42 B / 128)
  VTQ_T3   = vx::quant::vtq::kVTQ_T3,    // 66: 3.125 bpw (50 B / 128)
  VTQ_T3P5 = vx::quant::vtq::kVTQ_T3P5,  // 67: 3.625 bpw (58 B / 128)
  VTQ_T4   = vx::quant::vtq::kVTQ_T4,    // 68: 4.125 bpw (66 B / 128)
  VTQ_T5   = vx::quant::vtq::kVTQ_T5,    // 69: 5.125 bpw (82 B / 128) — Primary Lossless-Grade Tier
};

inline constexpr bool is_vtq_dtype(DType dt) {
  return vx::quant::vtq::is_vtq(static_cast<int>(dt));
}

inline const char* dtype_name(DType dt) {
  switch (dt) {
    case DType::F32:      return "F32";
    case DType::F16:      return "F16";
    case DType::Q8_0:     return "Q8_0";
    case DType::BF16:     return "BF16";
    case DType::VTQ_T2:   return "VTQ_T2";
    case DType::VTQ_T2P5: return "VTQ_T2P5";
    case DType::VTQ_T3:   return "VTQ_T3";
    case DType::VTQ_T3P5: return "VTQ_T3P5";
    case DType::VTQ_T4:   return "VTQ_T4";
    case DType::VTQ_T5:   return "VTQ_T5";
    default:              return "UNKNOWN";
  }
}

inline double dtype_bpw(DType dt) {
  switch (dt) {
    case DType::F32:      return 32.0;
    case DType::F16:      return 16.0;
    case DType::BF16:     return 16.0;
    case DType::Q8_0:     return 8.5;
    case DType::VTQ_T2:   return 2.125;
    case DType::VTQ_T2P5: return 2.625;
    case DType::VTQ_T3:   return 3.125;
    case DType::VTQ_T3P5: return 3.625;
    case DType::VTQ_T4:   return 4.125;
    case DType::VTQ_T5:   return 5.125;
    default:              return 0.0;
  }
}

inline size_t dtype_row_bytes(DType dt, int64_t cols) {
  switch (dt) {
    case DType::F32:  return static_cast<size_t>(cols) * 4u;
    case DType::F16:
    case DType::BF16: return static_cast<size_t>(cols) * 2u;
    case DType::Q8_0: return static_cast<size_t>(cols / 32) * 34u;
    default:
      if (is_vtq_dtype(dt)) {
        return static_cast<size_t>(cols / 128) *
               static_cast<size_t>(vx::quant::vtq::block_bytes(static_cast<int>(dt)));
      }
      return 0u;
  }
}

// Multi-GPU NVLink execution strategies for 1-4x V100-SXM2-16GB/32GB NVLink
enum class ParallelMode : int {
  SingleGPU = 0,  // 1x GPU execution with VTQ_T4/T5 or FP16
  TP_SP     = 1,  // Tensor Parallel + Ulysses Sequence Parallel (TP-2 / TP-4: minimizes first-block TTFF latency)
  TPP       = 2,  // Timestep-forcing Pipeline Parallelism (TPP-2 / TPP-4: GPU i runs Step i, zero AllReduce, max sustained FPS)
};

// General-purpose architecture & causal block-streaming configuration for Wan 2.1 / 2.2 DiT models
// Covers T2V, I2V, TI2V-5B, S2V-14B, and 4-step DMD / Self-Forcing distilled causal video diffusion pipelines.
struct WanModelConfig {
  std::string model_family = "wan2.2-s2v-14b";
  int32_t dim              = 5120;   // 40 * 128
  int32_t ffn_dim          = 13824;  // 108 * 128 (TP-4 shard = 3456 = 27 * 128)
  int32_t num_heads        = 40;     // head_dim = 128 (TP-4 shard = 10 heads/GPU)
  int32_t head_dim         = 128;    // 3D MM-RoPE split: T=44, H=42, W=42
  int32_t num_layers       = 40;
  int32_t in_dim           = 16;     // Causal 3D-VAE latent channels (16 for Wan2.1 VAE, 48 for Wan2.2-TI2V-5B VAE)
  int32_t cond_dim         = 16;     // Optional pose / spatial condition latent channels
  int32_t out_dim          = 16;
  int32_t freq_dim         = 256;    // Sinusoidal timestep embedding dim
  int32_t text_dim         = 4096;   // UMT5-XXL hidden size
  int32_t text_len         = 512;
  int32_t cond_seq_dim     = 1024;   // Optional sequence conditioner input width (e.g. wav2vec2 1024 for S2V)
  int32_t cond_tokens_per_frame = 5; // Optional per-frame sequence conditioning tokens (4 local + 1 global for S2V; 0 for T2V/I2V)
  float   eps              = 1e-6f;
  float   rope_theta       = 10000.0f;

  // Patch size (T, H, W) = (1, 2, 2); combined with 4x8x8 3D-VAE -> 4x16x16 pixels per DiT token
  std::array<int32_t, 3> patch_size = {1, 2, 2};
  int32_t vae_temporal_ratio = 4;
  int32_t vae_spatial_ratio  = 8;

  // Optional sequence/audio cross-attention + AdaIN injection layer indices (empty {} for standard T2V / I2V / TI2V)
  std::vector<int32_t> audio_inject_layers = {0, 4, 8, 12, 16, 20, 24, 27, 30, 33, 36, 39};
  bool enable_adain     = true;
  bool enable_framepack = true;
  bool zero_timestep    = true;

  // Block-causal streaming & generation parameters
  int32_t width                 = 512;
  int32_t height                = 768;
  int32_t fps                   = 24;
  int32_t num_frames_per_block  = 3;            // 3 latent frames = 12 RGB frames per causal block
  int32_t rolling_window_frames = 3;            // Circular Rolling KV capacity in latent frames
  int32_t sink_frames           = 1;            // Permanent reference anchor frame(s) (RSFM)
  DType   kv_cache_dtype        = DType::Q8_0;  // 8.5-bpw Q8_0 symmetric Rolling KV (>42 dB SQNR; configurable to F16)
  int32_t denoising_steps       = 4;            // 4-step DMD / Self-Forcing schedule (configurable to 4..50)
  float   flow_shift            = 3.0f;         // FlowMatchEulerDiscreteScheduler shift

  // Real-time ultra-low-latency & HD acceleration features
  bool    enable_teacache       = false;        // Step-to-step modulated deep-block residual caching (TeaCache / Delta-DiT)
  float   teacache_thresh       = 0.15f;        // Relative L1 modulated input delta threshold for intermediate step reuse
  float   motion_token_thresh   = 0.0f;         // Adaptive static background token FFN reuse threshold (0.0f = lossless off)
  bool    enable_sr_2x          = false;        // Fused in-engine GPU 2x Edge-Directed Catmull-Rom + CAS Detail Super-Resolution
  float   sr_sharpen            = 0.45f;        // Contrast-Adaptive Sharpening strength when enable_sr_2x == true
  int32_t max_resident_layers   = -1;           // -1 = auto-fill VRAM; >= 0 = cap VRAM-resident DiT layers (0 = Sub-1GB mode)

  int32_t output_width() const { return enable_sr_2x ? (width * 2) : width; }
  int32_t output_height() const { return enable_sr_2x ? (height * 2) : height; }
  int32_t latent_h() const { return height / vae_spatial_ratio; }
  int32_t latent_w() const { return width / vae_spatial_ratio; }
  int32_t patch_h() const { return latent_h() / patch_size[1]; }
  int32_t patch_w() const { return latent_w() / patch_size[2]; }
  int32_t frame_seqlen() const { return patch_h() * patch_w(); }
  int32_t block_tokens() const { return num_frames_per_block * frame_seqlen(); }
  int32_t sink_tokens() const { return sink_frames * frame_seqlen(); }
  int32_t framepack_motion_tokens() const {
    if (!enable_framepack) return 0;
    const int32_t hp = patch_h();
    const int32_t wp = patch_w();
    if ((hp % 4) != 0 || (wp % 4) != 0) return 0;
    return (hp * wp) + ((hp / 2) * (wp / 2)) + (4 * (hp / 4) * (wp / 4));
  }
  int32_t rolling_kv_tokens() const { return rolling_window_frames * frame_seqlen(); }

  int32_t injector_index_for_layer(int32_t layer_idx) const {
    for (size_t i = 0; i < audio_inject_layers.size(); ++i) {
      if (audio_inject_layers[i] == layer_idx) return static_cast<int32_t>(i);
    }
    return -1;
  }

  // Preset 1: Wan2.2-S2V-14B (40 layers, dim=5120, ffn=13824, 12 sequence/audio injection layers)
  static WanModelConfig preset_wan22_s2v_14b(int32_t w = 512, int32_t h = 768, int32_t blk_lat_frames = 3) {
    WanModelConfig c;
    c.model_family = "wan2.2-s2v-14b";
    c.width = w;
    c.height = h;
    c.num_frames_per_block = blk_lat_frames;
    return c;
  }

  // Preset 2: Wan2.2-I2V/T2V-14B (40 layers, dim=5120, ffn=13824, pure visual/text DiT without audio injector)
  static WanModelConfig preset_wan22_i2v_14b(int32_t w = 512, int32_t h = 768, int32_t blk_lat_frames = 3) {
    WanModelConfig c;
    c.model_family = "wan2.2-i2v-14b";
    c.audio_inject_layers.clear();
    c.enable_adain = false;
    c.cond_tokens_per_frame = 0;
    c.width = w;
    c.height = h;
    c.num_frames_per_block = blk_lat_frames;
    return c;
  }

  // Preset 3: Wan2.2-TI2V-5B (30 layers, dim=3072, ffn=14336, heads=24, high-compression 4x16x16 3D-VAE)
  static WanModelConfig preset_wan22_ti2v_5b(int32_t w = 512, int32_t h = 768, int32_t blk_lat_frames = 3) {
    WanModelConfig c;
    c.model_family = "wan2.2-ti2v-5b";
    c.dim = 3072;
    c.ffn_dim = 14336;
    c.num_heads = 24;
    c.head_dim = 128;
    c.num_layers = 30;
    c.in_dim = 48;
    c.out_dim = 48;
    c.vae_spatial_ratio = 16;
    c.patch_size = {1, 2, 2};
    c.audio_inject_layers.clear();
    c.enable_adain = false;
    c.cond_tokens_per_frame = 0;
    c.width = w;
    c.height = h;
    c.num_frames_per_block = blk_lat_frames;
    return c;
  }

  // Preset 4: Wan2.1-T2V-1.3B (30 layers, dim=1536, ffn=8960, heads=12, lightweight single-V100 model)
  static WanModelConfig preset_wan21_t2v_1_3b(int32_t w = 512, int32_t h = 512, int32_t blk_lat_frames = 3) {
    WanModelConfig c;
    c.model_family = "wan2.1-t2v-1.3b";
    c.dim = 1536;
    c.ffn_dim = 8960;
    c.num_heads = 12;
    c.head_dim = 128;
    c.num_layers = 30;
    c.audio_inject_layers.clear();
    c.enable_adain = false;
    c.cond_tokens_per_frame = 0;
    c.width = w;
    c.height = h;
    c.num_frames_per_block = blk_lat_frames;
    return c;
  }
};

}  // namespace vxd
