#pragma once
// VoltaXceed-Diffusion (vxd) — Volta sm_70 Native Kernel Dispatch, Microbenchmarks & Reference Interface
// SPDX-License-Identifier: Apache-2.0

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "vxd/types.h"

namespace vxd {

// ============================================================================================================
// 1. CPU Exact FP32 Reference Implementations (src/ref/cpu_ref.cpp) — Gold Invariance Baseline
// ============================================================================================================
namespace ref {

void linear_f32_ref(
    const float* x,           // [M, K]
    const uint8_t* w_bytes,   // [N, K] in canonical or QP-swizzled VTQ / F16 / F32
    DType w_dtype,
    bool w_is_qp_swizzled,
    const float* bias,        // [N] or nullptr
    float* y,                 // [M, N]
    int M, int N, int K);

void rmsnorm_f32_ref(const float* x, const float* weight, float* y, int rows, int dim, float eps);

void layernorm_adaln_f32_ref(
    const float* x,           // [M, dim]
    const float* ln_weight,   // [dim] or nullptr
    const float* ln_bias,     // [dim] or nullptr
    const float* shift,       // [num_frames, dim]
    const float* scale,       // [num_frames, dim]
    float* y,                 // [M, dim]
    int num_frames, int frame_seqlen, int dim, float eps);

void rope_3d_f32_ref(
    const float* q_or_k_in,
    float* q_or_k_out,
    int num_frames, int patch_h, int patch_w,
    int num_heads, int head_dim,
    int t_offset, float theta = 10000.0f);

void dual_segment_attention_f32_ref(
    const float* q,           // [Lq, H, D]
    const float* sink_k,      // [Lsink, H, D]
    const float* sink_v,      // [Lsink, H, D]
    int Lsink,
    const float* ring_k,      // [ring_cap, H, D]
    const float* ring_v,      // [ring_cap, H, D]
    int ring_valid,
    float* out,               // [Lq, H, D]
    int Lq, int H, int D);

void causal_conv3d_f32_ref(
    const float* x,           // [C_in, T, H, W]
    const float* cache_t,     // [C_in, T_cache, H, W] or nullptr (T_cache <= kt - 1)
    const float* weight,      // [C_out, C_in, kt, kh, kw]
    const float* bias,        // [C_out] or nullptr
    float* y,                 // [C_out, T_out, H_out, W_out]
    int C_in, int C_out,
    int T, int H, int W,
    int kt, int kh, int kw,
    int stride_t, int stride_h, int stride_w,
    int pad_t_causal, int pad_h, int pad_w,
    int T_cache);

}  // namespace ref

// ============================================================================================================
// 2. Volta sm_70 GPU Kernel Suite, Self-Verification (`vxd kcheck`) & Hardware TFLOPS Microbench
// ============================================================================================================
struct KCheckResult {
  std::string kernel_name;
  bool        passed = false;
  double      max_abs_err = 0.0;
  double      rel_rmse    = 0.0;
  double      sqnr_db     = 0.0;
  double      elapsed_ms  = 0.0;
  std::string detail;
};

struct GemmPerfMetrics {
  std::string label;
  DType       dtype       = DType::VTQ_T5;
  int         M           = 0;
  int         N           = 0;
  int         K           = 0;
  double      best_ms     = 0.0;
  double      tflops      = 0.0;
  double      eff_bw_gbs  = 0.0;
};

#if VXD_HAS_CUDA

namespace cuda_kern {

// Byte size of one pre-rotated, power-of-two scaled FP16 activation block (128 elements -> 272 bytes)
size_t vtq_prepped_act_bytes(int M, int K);

// Step 1 (Explicit Reusable Activation Preparation):
// Prepares X [M, K] into pre-rotated (`apply_r64_rot = true` for VTQ, `false` for FP16), power-of-two exponent-scaled
// FP16 blocks in `d_act_buf` (with optional fused `GELU-tanh` activation before rotation so FFN.2 requires ZERO
// intermediate GELU HBM2 round-trip!). Reusing `d_act_buf` across Q, K, V cuts activation prep by 3x!
void launch_sm70_prep_vtq_act(
    const float* d_x,
    void* d_act_buf,
    int M, int K,
    bool apply_r64_rot,
    bool fuse_gelu_tanh = false,
    void* cuda_stream = nullptr);

// Step 2 (Cooperative Shared-Memory Tiled Tensor-Core GEMM on Pre-Prepared Activations):
void launch_sm70_vtq_gemm_prepped(
    const void* d_act_buf,
    const uint8_t* d_w_qp,
    DType w_dtype,
    const float* d_bias,
    float* d_y,
    int M, int N, int K,
    void* cuda_stream = nullptr);

// Convenience all-in-one VTQ / Overflow-Free FP16 GEMM (prep + Tensor-Core GEMM):
void launch_sm70_vtq_gemm(
    const float* d_x,
    const uint8_t* d_w_qp,
    DType w_dtype,
    const float* d_bias,
    float* d_y,
    int M, int N, int K,
    void* cuda_stream = nullptr,
    bool fuse_gelu_tanh = false);

// Volta sm_70 `head_dim=128` Full Tensor-Core (`Q*K^T` + `P*V`) Tiled Flash/SageAttention
// Supports both FP32 KV (`d_sink_k/v`, `d_ring_k/v` as `float*`) and 2x-compact FP16 KV (`const void*` = `__half*`)!
void launch_sm70_dual_flash_sage_attn(
    const float* d_q,           // [Lq, H, 128]
    const float* d_sink_k,      // [Lsink, H, 128]
    const float* d_sink_v,      // [Lsink, H, 128]
    int Lsink,
    const float* d_ring_k,      // [ring_cap, H, 128]
    const float* d_ring_v,      // [ring_cap, H, 128]
    int ring_valid,
    float* d_out,               // [Lq, H, 128]
    int Lq, int H,
    bool enable_k_smoothing = true,
    void* cuda_stream = nullptr);

void launch_sm70_dual_flash_sage_attn_f16kv(
    const float* d_q,           // [Lq, H, 128] FP32
    const void* d_sink_k_f16,   // [Lsink, H, 128] FP16
    const void* d_sink_v_f16,   // [Lsink, H, 128] FP16
    int Lsink,
    const void* d_ring_k_f16,   // [ring_cap, H, 128] FP16
    const void* d_ring_v_f16,   // [ring_cap, H, 128] FP16
    int ring_valid,
    float* d_out,               // [Lq, H, 128] FP32
    int Lq, int H,
    bool enable_k_smoothing = true,
    void* cuda_stream = nullptr);

// Fused DiT Operators & On-GPU PRNG / Ring-KV Updaters:
void launch_sm70_rmsnorm(
    const float* d_x, const float* d_weight, float* d_y,
    int rows, int dim, float eps, void* cuda_stream = nullptr);

void launch_sm70_layernorm_adaln(
    const float* d_x, const float* d_ln_w, const float* d_ln_b,
    const float* d_shift, const float* d_scale, float* d_y,
    int num_frames, int frame_seqlen, int dim, float eps, void* cuda_stream = nullptr);

void launch_sm70_rope_3d(
    const float* d_in, float* d_out,
    int num_frames, int patch_h, int patch_w,
    int num_heads, int head_dim, int t_offset, float theta,
    void* cuda_stream = nullptr);

void launch_sm70_gated_residual_add(
    float* d_x, const float* d_y, const float* d_gate,
    int num_frames, int frame_seqlen, int dim, void* cuda_stream = nullptr);

void launch_sm70_gelu_tanh(
    const float* d_in, float* d_out, size_t n, void* cuda_stream = nullptr);

// Zero-CPU-overhead Philox-4x32-10 Box-Muller Gaussian Latent Initialization (`N(0, sigma^2)` directly in VRAM!)
void launch_sm70_philox_gaussian(
    float* d_out, size_t n, float sigma, uint64_t seed, uint64_t subsequence, void* cuda_stream = nullptr);

// Zero-driver-call On-GPU Circular Rolling KV Ring Write (FP32 and fused FP32->FP16 variants)
void launch_sm70_write_ring_kv(
    const float* d_k, const float* d_v,
    float* d_ring_k, float* d_ring_v,
    int M_blk, int local_dim, int ring_cap, int write_cursor,
    void* cuda_stream = nullptr);

void launch_sm70_write_ring_kv_f16(
    const float* d_k, const float* d_v,
    void* d_ring_k_f16, void* d_ring_v_f16,
    int M_blk, int local_dim, int ring_cap, int write_cursor,
    void* cuda_stream = nullptr);

void launch_sm70_cast_f32_to_f16(
    const float* d_src, void* d_dst_f16, size_t n, void* cuda_stream = nullptr);

// Shared-Memory Tiled Streaming CausalConv3d (`CACHE_T=2` temporal cache) & Channel RMS_norm for Wan2.1/2.2 3D-VAE
void launch_sm70_causal_conv3d(
    const float* d_x, const float* d_cache_t,
    const float* d_weight, const float* d_bias, float* d_y,
    int C_in, int C_out, int T, int H, int W,
    int kt, int kh, int kw,
    int stride_t, int stride_h, int stride_w,
    int pad_t_causal, int pad_h, int pad_w,
    int T_cache, void* cuda_stream = nullptr);

void launch_sm70_vae_channel_rmsnorm_silu(
    const float* d_x, const float* d_gamma, float* d_y,
    int C, int spatial_t_h_w, bool apply_silu, void* cuda_stream = nullptr);

}  // namespace cuda_kern

#endif  // VXD_HAS_CUDA

std::vector<KCheckResult> run_gpu_kcheck(int device_id = 0, bool verbose = true);
std::vector<GemmPerfMetrics> run_gpu_gemm_microbench(int device_id = 0, int M = 2048, int N = 5120, int K = 5120, int reps = 5);

}  // namespace vxd
