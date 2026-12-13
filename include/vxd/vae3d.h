#pragma once
// VoltaXceed-Diffusion (vxd) — Complete Real-Weight Wan 2.1 / 2.2 Causal 3D-VAE Encoder & Streaming Decoder
// Implements 100% of `WanVAE_` (`Encoder3d` + `conv1` + `conv2` + `Decoder3d`, 194 tensors) on Hardware Tensor Cores
// with persistent `CACHE_T = 2` temporal streaming caches and optional Fused GPU 2x Detail Super-Resolution (CAS+Bicubic).
// SPDX-License-Identifier: Apache-2.0

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vxd {

class WanVae3d {
 public:
  WanVae3d();
  ~WanVae3d();
  WanVae3d(WanVae3d&&) noexcept;
  WanVae3d& operator=(WanVae3d&&) noexcept;

  // Load converted `Wan2.1-VAE-FP16.gguf` (or any GGUF/Safetensors archive containing `decoder.*` & `conv2.*`)
  bool load_from_archive(const std::string& vae_archive_path, int device_id, std::string* err = nullptr);
  void release_workspaces();
  void unload();

  bool is_loaded() const;
  bool has_encoder() const;

  // Reset all 28 streaming `CACHE_T = 2` CausalConv3d feature caches
  void reset_temporal_cache(void* cuda_stream = nullptr);

  // Warm up Decoder3d `CACHE_T = 2` streaming state using a `[16, 1, H_lat, W_lat]` reference anchor latent
  // so subsequent `decode_streaming_block` calls output exact `F_lat * 4` seamless RGB frames from Block 0.
  bool warmup_decoder_with_ref_latent(
      const float* h_or_d_ref_latent,
      bool is_device_ptr,
      int H_lat,
      int W_lat,
      void* cuda_stream = nullptr,
      std::string* err = nullptr);

  // Encode a single RGB24 reference image (`[H, W, 3]` uint8, H and W multiples of 8) on GPU into
  // normalized Wan2.1 latent space `[16, 1, H/8, W/8]` (`z = (mu - mean) / std`).
  bool encode_reference_rgb24(
      const uint8_t* h_rgb24,
      int H,
      int W,
      std::vector<float>* out_ref_latent,
      void* cuda_stream = nullptr,
      std::string* err = nullptr);

  // Steady-state (`i >= 2`, `z_2`) and causal prefix (`idx = 0, 1, 2`) latents from `encode_reference_rgb24`
  const std::vector<float>& cached_steady_latent() const;
  const std::vector<float>& cached_motion_latent(int pass_idx) const;
  void set_cached_motion_latents(
      int H_lat,
      int W_lat,
      const std::vector<float>& z0,
      const std::vector<float>& z1,
      const std::vector<float>& z2);

  // Decode `[16, F_lat, H_lat, W_lat]` device latents into `[F_lat * 4, H_out, W_out, 3]` device `uint8_t` RGB24 frames!
  //   - When `enable_sr_2x == false`: `H_out = H_lat * 8`, `W_out = W_lat * 8`
  //   - When `enable_sr_2x == true` : `H_out = H_lat * 16`, `W_out = W_lat * 16` via Fused GPU 2x Edge-Directed Detail SR!
  bool decode_streaming_block_to_rgb24(
      const float* d_z_lat,
      int F_lat,
      int H_lat,
      int W_lat,
      uint8_t* d_out_rgb24,
      bool enable_sr_2x,
      float sr_sharpen_strength,
      void* cuda_stream = nullptr,
      std::string* err = nullptr);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

namespace cuda_kern {

// Standalone Fused Planar Float32 RGB (`[-1, 1]`, `[3, T_rgb, H_src, W_src]`) -> Interleaved `uint8_t` RGB24
// with optional 2x Catmull-Rom Bicubic + Contrast-Adaptive Detail Super-Resolution (`[T_rgb, H_dst, W_dst, 3]`).
void launch_sm70_pack_or_sr2x_rgb24(
    const float* d_rgb_planar,
    uint8_t* d_out_rgb24,
    int T_rgb,
    int H_src,
    int W_src,
    int H_dst,
    int W_dst,
    bool apply_tanh_clamp,
    float cas_sharpen,
    void* cuda_stream = nullptr);

}  // namespace cuda_kern

}  // namespace vxd
