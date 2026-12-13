#pragma once
// VoltaXceed-Diffusion (vxd) — Wan 2.1 / 2.2 Causal & Full-Clip Video Diffusion Inference Engine
// Supports 1x GPU, 2-4x V100 NVLink TP+Ulysses SP (low TTFF), and 4x V100 NVLink TPP-4 (max sustained FPS).
// General-purpose diffusion backend: handles T2V, I2V, TI2V-5B, and conditioned S2V-14B without downstream app coupling.
// SPDX-License-Identifier: Apache-2.0

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "vxd/model_format.h"
#include "vxd/planner.h"
#include "vxd/scheduler.h"
#include "vxd/types.h"

namespace vxd {

struct HardwareDeviceInfo {
  int         device_id = 0;
  std::string name;
  int         sm_major  = 0;
  int         sm_minor  = 0;
  int         sm_count  = 0;
  size_t      total_vram_bytes = 0;
  size_t      free_vram_bytes  = 0;
  std::vector<bool> peer_access_to;
};

struct SystemProbeReport {
  int cuda_runtime_version = 0;
  std::vector<HardwareDeviceInfo> gpus;
  bool all_nvlink_p2p_capable = false;
  std::string format_summary() const;
};

SystemProbeReport probe_system_gpus();

struct DiffusionBlockStats {
  int32_t block_index            = 0;
  int32_t latent_frames          = 0;
  int32_t output_rgb_frames      = 0;
  int32_t output_width           = 0;
  int32_t output_height          = 0;
  int32_t teacache_skipped_steps = 0;
  int32_t motion_reused_tokens   = 0;
  double  dit_denoise_ms         = 0.0;
  double  vae_decode_ms          = 0.0;
  double  total_block_ms         = 0.0;
  double  instantaneous_fps      = 0.0;
  double  effective_tflops       = 0.0;
  int32_t rolling_kv_occupied    = 0;
};

// Pure Video Diffusion Execution Engine (`Wan 2.1 / 2.2` T2V, I2V, TI2V, S2V, and 4-step DMD Causal Streaming)
class WanDiffusionEngine {
 public:
  WanDiffusionEngine();
  ~WanDiffusionEngine();

  // Initialize multi-GPU NVLink session (TP-4 / TPP-4 / SingleGPU) with synthetic weights for Roofline benchmarking
  bool init_synthetic_benchmark(
      const WanModelConfig& cfg,
      ParallelMode mode,
      DType core_dtype,
      const std::vector<int>& gpu_ids,
      std::string* err = nullptr);

  // Initialize multi-GPU NVLink session from a Hybrid VTQ GGUF v3 or Safetensors checkpoint
  bool init_from_archive(
      const std::string& model_path,
      const WanModelConfig& cfg,
      ParallelMode mode,
      const std::vector<int>& gpu_ids,
      std::string* err = nullptr);

  // Attach a real-weight Wan 2.1 / 2.2 Causal 3D-VAE GGUF/Safetensors archive (`Wan2.1-VAE-FP16.gguf`)
  bool attach_vae_archive(
      const std::string& vae_path,
      std::string* err = nullptr);

  // Encode an RGB24 reference image (`[H, W, 3]` uint8) on GPU into `[16, 1, H/8, W/8]` Wan2.1 normalized latents
  bool encode_reference_image_rgb24(
      const uint8_t* h_rgb24,
      int32_t H,
      int32_t W,
      std::vector<float>* out_ref_latent,
      std::string* err = nullptr);

  int32_t resident_gpu_layers() const;
  int32_t streamed_host_layers() const;

  // Prepare reference anchor latent (`ref_latent` [in_dim, 1, H/8, W/8], pass nullptr for pure T2V)
  // and pre-cache prompt Cross-Attention KV (`K_ctx`/`V_ctx`) across all DiT layers.
  void set_steady_motion_latent(const float* steady_z2, size_t count);
  bool prefill_reference_context(
      const float* ref_latent,
      const float* text_context,
      int32_t actual_text_tokens,
      std::string* err = nullptr);

  // Reset temporal rollout offset, Circular Rolling KV cursor, and 3D-VAE CACHE_T=2 state without reloading weights
  void reset_stream_state();

  // Execute one causal video diffusion block (`num_frames_per_block` latent frames -> `num_frames_per_block * 4` RGB frames):
  //   - `cond_seq_tokens`: optional [num_frames_per_block, cond_tokens_per_frame, dim] conditioning (pass nullptr for T2V/I2V)
  //   - `cond_global_tokens`: optional [num_frames_per_block, dim] AdaIN global vector (pass nullptr for T2V/I2V)
  //   - `out_rgb24_buf`: optional caller-owned buffer (>= rgb_frame_bytes_per_block()) for zero-alloc output; pass nullptr to skip D2H copy
  bool generate_block_into(
      const float* cond_seq_tokens,
      const float* cond_global_tokens,
      uint32_t rng_seed,
      uint8_t* out_rgb24_buf,
      size_t out_rgb24_cap,
      DiffusionBlockStats* out_stats,
      std::string* err = nullptr);

  bool generate_block(
      const float* cond_seq_tokens,
      const float* cond_global_tokens,
      uint32_t rng_seed,
      std::vector<uint8_t>* out_rgb_frames,
      DiffusionBlockStats* out_stats,
      std::string* err = nullptr);

  // Copy the most recently denoised clean latent block `[in_dim, num_frames_per_block, H/8, W/8]` to host
  bool copy_last_clean_latent(std::vector<float>* out_latent) const;

  size_t rgb_frame_bytes_per_block() const;
  const WanModelConfig& config() const;
  ParallelMode parallel_mode() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace vxd
