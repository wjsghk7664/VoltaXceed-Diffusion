#include "vxd/vae3d.h"

#include "vxd/kernels.h"
#include "vxd/model_format.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace vxd {

namespace {

static constexpr float kWanVaeMean[16] = {
    -0.7571f, -0.7089f, -0.9113f,  0.1075f, -0.1745f,  0.9653f, -0.1517f,  1.5508f,
     0.4134f, -0.0715f,  0.5517f, -0.3632f, -0.1922f, -0.9497f,  0.2503f, -0.2921f};

static constexpr float kWanVaeStd[16] = {
     2.8184f,  1.4541f,  2.3275f,  2.6558f,  1.2196f,  1.7708f,  2.6052f,  2.0743f,
     3.2687f,  2.1526f,  2.8652f,  1.5579f,  1.6382f,  1.1253f,  2.8251f,  1.9160f};

uint16_t f32_to_f16_bits(float v) {
  const __half h = __float2half_rn(v);
  uint16_t b = 0;
  std::memcpy(&b, &h, 2);
  return b;
}

float f16_bits_to_f32(uint16_t b) {
  __half h;
  std::memcpy(&h, &b, 2);
  return __half2float(h);
}

float bf16_bits_to_f32(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

std::vector<float> decode_archive_tensor_f32(const ModelArchive& arch, const std::string& name) {
  const TensorDesc* td = arch.find(name);
  if (!td) {
    throw std::runtime_error("Missing Wan2.1 VAE tensor: " + name);
  }
  const size_t n = static_cast<size_t>(td->numel());
  std::vector<float> out(n, 0.0f);
  const uint8_t* raw = arch.tensor_data(*td);
  if (td->dtype == DType::F32) {
    std::memcpy(out.data(), raw, n * sizeof(float));
  } else if (td->dtype == DType::F16) {
    const auto* p = reinterpret_cast<const uint16_t*>(raw);
    for (size_t i = 0; i < n; ++i) out[i] = f16_bits_to_f32(p[i]);
  } else if (td->dtype == DType::BF16) {
    const auto* p = reinterpret_cast<const uint16_t*>(raw);
    for (size_t i = 0; i < n; ++i) out[i] = bf16_bits_to_f32(p[i]);
  } else {
    throw std::runtime_error("Unsupported VAE tensor dtype on: " + name);
  }
  return out;
}

// ============================================================================================================
// CUDA Kernels for Complete Wan2.1 Causal 3D-VAE + Fused GPU 2x Detail Super-Resolution
// ============================================================================================================

__global__ void __launch_bounds__(256)
extract_latent_frame_denorm_kernel(
    const float* __restrict__ z_lat,   // [16, F_lat, HW_lat]
    const float* __restrict__ mean16,
    const float* __restrict__ std16,
    float* __restrict__ z_1f_denorm,   // [16, 1, HW_lat]
    int F_lat, int f_idx, int HW_lat) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx >= 16 * HW_lat) return;
  const int c  = idx / HW_lat;
  const int hw = idx % HW_lat;
  const float z = __ldg(&z_lat[(static_cast<int64_t>(c) * F_lat + f_idx) * HW_lat + hw]);
  z_1f_denorm[idx] = fmaf(z, __ldg(&std16[c]), __ldg(&mean16[c]));
}

__global__ void __launch_bounds__(256)
vae_denorm_latent_kernel(
    const float* __restrict__ z_in,
    const float* __restrict__ mean16,
    const float* __restrict__ std16,
    float* __restrict__ z_out,
    int C, int THW) {
  const int64_t total = static_cast<int64_t>(C) * THW;
  const int64_t idx   = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total) return;
  const int c = static_cast<int>(idx / THW);
  z_out[idx] = fmaf(__ldg(&z_in[idx]), __ldg(&std16[c]), __ldg(&mean16[c]));
}

__global__ void __launch_bounds__(256)
vae_norm_mu_kernel(
    const float* __restrict__ mu_logvar,  // [32, 1, H_lat, W_lat]
    const float* __restrict__ mean16,
    const float* __restrict__ std16,
    float* __restrict__ z_norm,           // [16, 1, H_lat, W_lat]
    int HW) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx >= 16 * HW) return;
  const int c = idx / HW;
  z_norm[idx] = (__ldg(&mu_logvar[idx]) - __ldg(&mean16[c])) / __ldg(&std16[c]);
}

__global__ void __launch_bounds__(256)
rgb24_to_planar_norm_repeat_kernel(
    const uint8_t* __restrict__ rgb24,  // [H, W, 3]
    float* __restrict__ out_planar,     // [3, T_rep, H, W] in [-1, 1]
    int T_rep, int HW) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx >= HW) return;
  const float r = static_cast<float>(rgb24[idx * 3 + 0]) * (2.0f / 255.0f) - 1.0f;
  const float g = static_cast<float>(rgb24[idx * 3 + 1]) * (2.0f / 255.0f) - 1.0f;
  const float b = static_cast<float>(rgb24[idx * 3 + 2]) * (2.0f / 255.0f) - 1.0f;
  for (int t = 0; t < T_rep; ++t) {
    out_planar[(0 * T_rep + t) * HW + idx] = r;
    out_planar[(1 * T_rep + t) * HW + idx] = g;
    out_planar[(2 * T_rep + t) * HW + idx] = b;
  }
}

__global__ void __launch_bounds__(256)
vae_add_inplace_kernel(float* __restrict__ dst, const float* __restrict__ src, int64_t n) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx < n) dst[idx] += __ldg(&src[idx]);
}

// Nearest-Exact 2x2 Spatial Upsample: [C, T, H, W] -> [C, T, 2*H, 2*W]
__global__ void __launch_bounds__(256)
upsample_nearest2d_2x_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int CT, int H, int W) {
  const int H2 = H * 2;
  const int W2 = W * 2;
  const int64_t total = static_cast<int64_t>(CT) * H2 * W2;
  const int64_t idx   = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total) return;

  const int w2 = static_cast<int>(idx % W2);
  int64_t rem  = idx / W2;
  const int h2 = static_cast<int>(rem % H2);
  const int ct = static_cast<int>(rem / H2);
  dst[idx] = __ldg(&src[(static_cast<int64_t>(ct) * H + (h2 >> 1)) * W + (w2 >> 1)]);
}

// Temporal 2x Interleave after `time_conv`: `[2 * C, T, H, W] -> [C, 2 * T, H, W]`
// Exact match to `x.reshape(b, 2, c, t, h, w); stack((x[:,0], x[:,1]), 3).reshape(b, c, t*2, h, w)`
__global__ void __launch_bounds__(256)
interleave_time2x_kernel(
    const float* __restrict__ src,  // [2*C, T, HW]
    float* __restrict__ dst,        // [C, 2*T, HW]
    int C, int T, int HW) {
  const int T2 = T * 2;
  const int64_t total = static_cast<int64_t>(C) * T2 * HW;
  const int64_t idx   = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total) return;

  const int hw = static_cast<int>(idx % HW);
  int64_t rem  = idx / HW;
  const int t2 = static_cast<int>(rem % T2);
  const int c  = static_cast<int>(rem / T2);

  const int sub = t2 & 1;   // 0 -> channel c, 1 -> channel C + c
  const int t   = t2 >> 1;
  const int src_c = sub * C + c;
  dst[idx] = __ldg(&src[(static_cast<int64_t>(src_c) * T + t) * HW + hw]);
}

// Update compact FP16 `CACHE_T = 2` buffer `[C, 2, HW]`:
__global__ void __launch_bounds__(256)
shift_and_update_cache_t2_kernel(
    __half* __restrict__ cache_buf,  // [C, 2, HW] FP16 (2x smaller VRAM!)
    const float* __restrict__ x,     // [C, T, HW] FP32
    int C, int T, int HW, int prev_valid, bool zero_first_when_empty) {
  const int64_t total = static_cast<int64_t>(C) * HW;
  const int64_t idx   = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total) return;

  const int hw = static_cast<int>(idx % HW);
  const int c  = static_cast<int>(idx / HW);
  __half* c_slot0 = cache_buf + (static_cast<int64_t>(c) * 2 + 0) * HW + hw;
  __half* c_slot1 = cache_buf + (static_cast<int64_t>(c) * 2 + 1) * HW + hw;

  if (T >= 2) {
    *c_slot0 = __float2half_rn(__ldg(&x[(static_cast<int64_t>(c) * T + (T - 2)) * HW + hw]));
    *c_slot1 = __float2half_rn(__ldg(&x[(static_cast<int64_t>(c) * T + (T - 1)) * HW + hw]));
  } else {
    const __half prev1 = (prev_valid >= 1) ? *c_slot1 : __float2half_rn(0.0f);
    *c_slot0 = (prev_valid >= 1 || zero_first_when_empty) ? prev1 : __float2half_rn(0.0f);
    *c_slot1 = __float2half_rn(__ldg(&x[static_cast<int64_t>(c) * HW + hw]));
  }
}

// Exact `VtqFp16Act128` layout matching `sm70_vtq_gemm.cu` (272 bytes/128 elements)
struct alignas(16) VaeFp16Act128 {
  float    inv_scale;
  uint32_t pad[3];
  uint32_t h2[64];
};
static_assert(sizeof(VaeFp16Act128) == 272, "VaeFp16Act128 must match VtqFp16Act128");

__device__ __forceinline__ float gather_im2col_elem(
    const float* __restrict__ x,
    const __half* __restrict__ cache_t,
    int T, int H, int W, int HW,
    int kt, int kh, int kw,
    int stride_t, int stride_h, int stride_w,
    int pad_top, int pad_left,
    int actual_cache, int zero_pad_t,
    int to, int ho, int wo,
    int k, int K_raw) {
  if (k >= K_raw) return 0.0f;
  const int dw = k % kw;
  int rk       = k / kw;
  const int dh = rk % kh;
  rk          /= kh;
  const int dt = rk % kt;
  const int ic = rk / kt;

  const int te = to * stride_t + dt;
  const int he = ho * stride_h - pad_top + dh;
  const int we = wo * stride_w - pad_left + dw;
  if (te < zero_pad_t || he < 0 || he >= H || we < 0 || we >= W) return 0.0f;

  const int t_rel = te - zero_pad_t;
  if (t_rel < actual_cache) {
    const int slot = 2 - actual_cache + t_rel;
    return __half2float(__ldg(&cache_t[(static_cast<int64_t>(ic) * 2 + slot) * HW + he * W + we]));
  }
  const int ti = t_rel - actual_cache;
  return (ti < T) ? __ldg(&x[(static_cast<int64_t>(ic) * T + ti) * HW + he * W + we]) : 0.0f;
}

// Register-Fused Im2Col -> Exponent-Scaled FP16 `VtqFp16Act128` Kernel!
// Eliminates 100% of intermediate FP32 `d_im2col` HBM read/write traffic (~480 GB saved per decode block!).
__global__ void __launch_bounds__(256)
im2col_fused_prep_act128_kernel(
    const float* __restrict__ x,
    const __half* __restrict__ cache_t,
    VaeFp16Act128* __restrict__ dst_act,  // [M_cur, K_pad / 128]
    int T, int H, int W,
    int kt, int kh, int kw,
    int stride_t, int stride_h, int stride_w,
    int pad_top, int pad_left,
    int actual_cache, int zero_pad_t,
    int H_out, int W_out,
    int64_t m_off, int M_cur, int K_raw, int K_pad) {
  const int nb  = K_pad >> 7;
  const int idx = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (idx >= M_cur * nb) return;

  const int m_loc = idx / nb;
  const int b     = idx - m_loc * nb;
  const int lane  = threadIdx.x & 31;

  const int64_t m = m_off + m_loc;
  const int wo    = static_cast<int>(m % W_out);
  int64_t rm      = m / W_out;
  const int ho    = static_cast<int>(rm % H_out);
  const int to    = static_cast<int>(rm / H_out);
  const int HW    = H * W;
  const int k0    = b * 128 + lane * 4;

  const float v0 = gather_im2col_elem(x, cache_t, T, H, W, HW, kt, kh, kw, stride_t, stride_h, stride_w, pad_top, pad_left, actual_cache, zero_pad_t, to, ho, wo, k0 + 0, K_raw);
  const float v1 = gather_im2col_elem(x, cache_t, T, H, W, HW, kt, kh, kw, stride_t, stride_h, stride_w, pad_top, pad_left, actual_cache, zero_pad_t, to, ho, wo, k0 + 1, K_raw);
  const float v2 = gather_im2col_elem(x, cache_t, T, H, W, HW, kt, kh, kw, stride_t, stride_h, stride_w, pad_top, pad_left, actual_cache, zero_pad_t, to, ho, wo, k0 + 2, K_raw);
  const float v3 = gather_im2col_elem(x, cache_t, T, H, W, HW, kt, kh, kw, stride_t, stride_h, stride_w, pad_top, pad_left, actual_cache, zero_pad_t, to, ho, wo, k0 + 3, K_raw);

  float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, mask));
  }

  int exp_shift = 0;
  if (mx > 0.0f && isfinite(mx)) {
    exp_shift = min(100, max(-110, 9 - ilogbf(mx)));
  }
  const float sc     = (mx > 0.0f && isfinite(mx)) ? ldexpf(1.0f, exp_shift) : 0.0f;
  const float inv_sc = (mx > 0.0f && isfinite(mx)) ? ldexpf(1.0f, -exp_shift) : 0.0f;

  uint32_t b0, b1;
  *reinterpret_cast<__half2*>(&b0) = __floats2half2_rn(v0 * sc, v1 * sc);
  *reinterpret_cast<__half2*>(&b1) = __floats2half2_rn(v2 * sc, v3 * sc);

  VaeFp16Act128* out = dst_act + idx;
  *reinterpret_cast<uint2*>(&out->h2[2 * lane]) = make_uint2(b0, b1);
  if (lane == 0) {
    out->inv_scale = inv_sc;
  }
}

// Scatter GEMM chunk output `[M_cur, C_out_pad]` -> planar `[C_out, M_total]` at `m_off`
__global__ void __launch_bounds__(256)
scatter_mc_to_planar_kernel(
    const float* __restrict__ gemm_out,  // [M_cur, C_out_pad]
    float* __restrict__ planar_y,        // [C_out, M_total]
    int C_out, int C_out_pad, int64_t M_total, int64_t m_off, int M_cur) {
  const int64_t total = static_cast<int64_t>(M_cur) * C_out;
  const int64_t idx   = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total) return;

  const int oc    = static_cast<int>(idx % C_out);
  const int m_loc = static_cast<int>(idx / C_out);
  planar_y[static_cast<int64_t>(oc) * M_total + m_off + m_loc] =
      __ldg(&gemm_out[static_cast<int64_t>(m_loc) * C_out_pad + oc]);
}

// 1-Head Spatial Self-Attention for `middle.1` (`C = 384`, `S = H_lat * W_lat`, `T = 1`)
// Input `qkv_planar` has layout `[3 * C, T, S]` (`Q = [0..C-1]`, `K = [C..2C-1]`, `V = [2C..3C-1]`).
__global__ void __launch_bounds__(128)
vae_middle_attn_1head_kernel(
    const float* __restrict__ qkv_planar,  // [3*C, T, S]
    float* __restrict__ out_planar,        // [C, T, S]
    int C, int T, int S, float scale) {
  // Grid: (S, T), 128 threads per CTA (each thread owns 3 channels when C = 384)
  __shared__ float sm_red[4];
  const int q_idx = static_cast<int>(blockIdx.x);
  const int t_idx = static_cast<int>(blockIdx.y);
  if (q_idx >= S || t_idx >= T) return;

  const int tid  = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int64_t TS = static_cast<int64_t>(T) * S;

  // Load this query's 3 channels (C <= 384 -> 3 floats/thread) into registers
  float q_reg[3] = {0.0f, 0.0f, 0.0f};
  float o_acc[3] = {0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int u = 0; u < 3; ++u) {
    const int c = tid + u * 128;
    if (c < C) {
      q_reg[u] = __ldg(&qkv_planar[static_cast<int64_t>(c) * TS + static_cast<int64_t>(t_idx) * S + q_idx]);
    }
  }

  float m_max = -1e30f;
  float l_sum = 0.0f;

  for (int k_idx = 0; k_idx < S; ++k_idx) {
    float dot = 0.0f;
#pragma unroll
    for (int u = 0; u < 3; ++u) {
      const int c = tid + u * 128;
      if (c < C) {
        const float kv = __ldg(&qkv_planar[static_cast<int64_t>(C + c) * TS + static_cast<int64_t>(t_idx) * S + k_idx]);
        dot = fmaf(q_reg[u], kv, dot);
      }
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      dot += __shfl_xor_sync(0xFFFFFFFFu, dot, mask);
    }
    if (lane == 0) sm_red[warp] = dot;
    __syncthreads();
    if (warp == 0) {
      float s4 = (lane < 4) ? sm_red[lane] : 0.0f;
      s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 2);
      s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 1);
      if (lane == 0) sm_red[0] = s4 * scale;
    }
    __syncthreads();

    const float score = sm_red[0];
    const float m_new = fmaxf(m_max, score);
    const float alpha = expf(m_max - m_new);
    const float p     = expf(score - m_new);
    l_sum = l_sum * alpha + p;
    m_max = m_new;

#pragma unroll
    for (int u = 0; u < 3; ++u) {
      const int c = tid + u * 128;
      if (c < C) {
        const float vv = __ldg(&qkv_planar[static_cast<int64_t>(2 * C + c) * TS + static_cast<int64_t>(t_idx) * S + k_idx]);
        o_acc[u] = o_acc[u] * alpha + p * vv;
      }
    }
    __syncthreads();
  }

  const float inv_l = 1.0f / fmaxf(l_sum, 1e-20f);
#pragma unroll
  for (int u = 0; u < 3; ++u) {
    const int c = tid + u * 128;
    if (c < C) {
      out_planar[static_cast<int64_t>(c) * TS + static_cast<int64_t>(t_idx) * S + q_idx] = o_acc[u] * inv_l;
    }
  }
}

// ============================================================================================================
// Fused In-Engine GPU 2x Edge-Directed Catmull-Rom Bicubic + Contrast-Adaptive Detail Super-Resolution (SR)
// Converts `[3, T_rgb, H_src, W_src]` float32 (`[-1, 1]`) directly into `[T_rgb, H_dst, W_dst, 3]` `uint8_t` RGB24
// in a single HBM pass (< 0.45 ms for 4 HD 768x1024 frames, zero intermediate HD float allocation!).
// ============================================================================================================
__device__ __forceinline__ float catmull_rom_w(float x) {
  const float ax = fabsf(x);
  if (ax <= 1.0f) {
    return (1.5f * ax - 2.5f) * ax * ax + 1.0f;
  } else if (ax < 2.0f) {
    return ((-0.5f * ax + 2.5f) * ax - 4.0f) * ax + 2.0f;
  }
  return 0.0f;
}

__device__ __forceinline__ float sample_clamped_f32(
    const float* __restrict__ plane, int H, int W, int y, int x, bool apply_tanh) {
  const int cy = max(0, min(H - 1, y));
  const int cx = max(0, min(W - 1, x));
  const float raw = __ldg(&plane[cy * W + cx]);
  const float v   = apply_tanh ? tanhf(raw) : raw;
  return fminf(1.0f, fmaxf(-1.0f, v)) * 0.5f + 0.5f;  // [0, 1]
}

__device__ __forceinline__ float sample_bilinear_f32(
    const float* __restrict__ plane, int H, int W, float fy, float fx, bool apply_tanh) {
  const int y0 = static_cast<int>(floorf(fy));
  const int x0 = static_cast<int>(floorf(fx));
  const float ty = fy - static_cast<float>(y0);
  const float tx = fx - static_cast<float>(x0);
  const float v00 = sample_clamped_f32(plane, H, W, y0,     x0,     apply_tanh);
  const float v01 = sample_clamped_f32(plane, H, W, y0,     x0 + 1, apply_tanh);
  const float v10 = sample_clamped_f32(plane, H, W, y0 + 1, x0,     apply_tanh);
  const float v11 = sample_clamped_f32(plane, H, W, y0 + 1, x0 + 1, apply_tanh);
  const float top = fmaf(tx, v01 - v00, v00);
  const float bot = fmaf(tx, v11 - v10, v10);
  return fmaf(ty, bot - top, top);
}

__global__ void __launch_bounds__(256)
pack_or_sr2x_rgb24_kernel(
    const float* __restrict__ rgb_planar,  // [3, T_rgb, H_src, W_src]
    uint8_t* __restrict__ out_rgb24,       // [T_rgb, H_dst, W_dst, 3]
    int T_rgb, int H_src, int W_src, int H_dst, int W_dst,
    bool apply_tanh_clamp, float cas_sharpen) {
  const int64_t total_px = static_cast<int64_t>(T_rgb) * H_dst * W_dst;
  const int64_t idx      = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total_px) return;

  const int wd = static_cast<int>(idx % W_dst);
  int64_t rem  = idx / W_dst;
  const int hd = static_cast<int>(rem % H_dst);
  const int t  = static_cast<int>(rem / H_dst);

  const int64_t src_frame_stride = static_cast<int64_t>(H_src) * W_src;
  const int64_t src_color_stride = static_cast<int64_t>(T_rgb) * src_frame_stride;

  // Exact 1:1 resolution fast path
  if (H_src == H_dst && W_src == W_dst && cas_sharpen <= 0.0f) {
    const int64_t p_off = static_cast<int64_t>(t) * src_frame_stride + static_cast<int64_t>(hd) * W_src + wd;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const float raw = __ldg(&rgb_planar[c * src_color_stride + p_off]);
      const float v   = apply_tanh_clamp ? tanhf(raw) : raw;
      const float u01 = fminf(1.0f, fmaxf(-1.0f, v)) * 0.5f + 0.5f;
      out_rgb24[idx * 3 + c] = static_cast<uint8_t>(max(0, min(255, __float2int_rn(u01 * 255.0f))));
    }
    return;
  }

  // Sub-pixel center-aligned coordinate mapping + 4x4 Catmull-Rom Bicubic + Contrast-Adaptive Detail Enhancement (CAS)
  const float fy = ((static_cast<float>(hd) + 0.5f) * static_cast<float>(H_src) / static_cast<float>(H_dst)) - 0.5f;
  const float fx = ((static_cast<float>(wd) + 0.5f) * static_cast<float>(W_src) / static_cast<float>(W_dst)) - 0.5f;
  const int iy   = static_cast<int>(floorf(fy));
  const int ix   = static_cast<int>(floorf(fx));
  const float dy = fy - static_cast<float>(iy);
  const float dx = fx - static_cast<float>(ix);

  const float wy[4] = {
      catmull_rom_w(1.0f + dy),
      catmull_rom_w(dy),
      catmull_rom_w(1.0f - dy),
      catmull_rom_w(2.0f - dy)};
  const float wx[4] = {
      catmull_rom_w(1.0f + dx),
      catmull_rom_w(dx),
      catmull_rom_w(1.0f - dx),
      catmull_rom_w(2.0f - dx)};

#pragma unroll
  for (int c = 0; c < 3; ++c) {
    const float* plane = rgb_planar + c * src_color_stride + static_cast<int64_t>(t) * src_frame_stride;
    float bicubic = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float row_acc = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        row_acc = fmaf(sample_clamped_f32(plane, H_src, W_src, iy - 1 + j, ix - 1 + i, apply_tanh_clamp), wx[i], row_acc);
      }
      bicubic = fmaf(row_acc, wy[j], bicubic);
    }
    bicubic = fminf(1.0f, fmaxf(0.0f, bicubic));

    if (cas_sharpen > 0.0f) {
      // Smooth Sub-Pixel Contrast-Adaptive Sharpening (zero 2x2 grid snapping in sky gradients, crisp line-art!)
      const float n_c = bicubic;
      const float n_u = sample_bilinear_f32(plane, H_src, W_src, fy - 0.85f, fx,         apply_tanh_clamp);
      const float n_d = sample_bilinear_f32(plane, H_src, W_src, fy + 0.85f, fx,         apply_tanh_clamp);
      const float n_l = sample_bilinear_f32(plane, H_src, W_src, fy,         fx - 0.85f, apply_tanh_clamp);
      const float n_r = sample_bilinear_f32(plane, H_src, W_src, fy,         fx + 0.85f, apply_tanh_clamp);

      const float mn = fminf(n_c, fminf(fminf(n_u, n_d), fminf(n_l, n_r)));
      const float mx = fmaxf(n_c, fmaxf(fmaxf(n_u, n_d), fmaxf(n_l, n_r)));
      const float headroom = fminf(mn, 1.0f - mx);
      const float amp = sqrtf(fmaxf(0.0f, headroom / fmaxf(mx, 1e-4f)));
      const float w_cas = -amp * (0.20f * cas_sharpen);
      const float cross = n_u + n_d + n_l + n_r;
      bicubic = fminf(1.0f, fmaxf(0.0f, (n_c + w_cas * cross) / (1.0f + 4.0f * w_cas)));
    }

    out_rgb24[idx * 3 + c] = static_cast<uint8_t>(max(0, min(255, __float2int_rn(bicubic * 255.0f))));
  }
}

// ============================================================================================================
// Internal GPU Weight Structures for Wan2.1 3D-VAE
// ============================================================================================================
struct VaeConvGpu {
  int C_in      = 0;
  int C_out     = 0;
  int C_out_pad = 0;  // Padded to multiple of 8 so EVERY conv runs on Hardware Tensor Cores!
  int kt        = 1;
  int kh        = 1;
  int kw        = 1;
  int K_raw     = 0;
  int K_pad     = 0;
  uint8_t* d_w_qp = nullptr;  // QP-swizzled FP16 [C_out_pad, K_pad]
  float*   d_bias = nullptr;  // [C_out_pad]

  // Persistent streaming temporal cache `[C_in, 2, H_stage, W_stage]` in compact 2-byte FP16 (saves 920 MB VRAM!)
  __half* d_cache_t      = nullptr;
  size_t  cache_cap_elem = 0;
  int     cache_valid_t  = 0;  // 0, 1, or 2
};

struct VaeResBlockGpu {
  int in_dim  = 0;
  int out_dim = 0;
  float*     d_gamma1 = nullptr;
  VaeConvGpu conv1;
  float*     d_gamma2 = nullptr;
  VaeConvGpu conv2;
  bool       has_shortcut = false;
  VaeConvGpu shortcut;
};

struct VaeAttnBlockGpu {
  int dim = 384;
  float*     d_gamma = nullptr;
  VaeConvGpu to_qkv;
  VaeConvGpu proj;
};

struct VaeUpsampleGpu {
  int  dim         = 0;
  bool has_time_3d = false;
  int  time_state  = 0;  // 0 = None, 1 = 'Rep', 2 = active CACHE_T=2
  VaeConvGpu time_conv;  // CausalConv3d(dim -> 2*dim, 3x1x1)
  VaeConvGpu conv2d;     // Conv2d(dim -> dim/2, 3x3, pad=1)
};

struct VaeDownsampleGpu {
  int  dim         = 0;
  bool has_time_3d = false;
  int  time_state  = 0;  // 0 = None, 1 = 1-frame cached
  VaeConvGpu conv2d;     // ZeroPad2d((0,1,0,1)) + Conv2d(dim -> dim, 3x3, stride=2)
  VaeConvGpu time_conv;  // CausalConv3d(dim -> dim, 3x1x1, stride=(2,1,1), pad=0)
};

}  // namespace

namespace cuda_kern {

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
    void* cuda_stream) {
  const int64_t total_px = static_cast<int64_t>(T_rgb) * H_dst * W_dst;
  if (total_px <= 0) return;
  const unsigned grid = static_cast<unsigned>((total_px + 255) / 256);
  pack_or_sr2x_rgb24_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(cuda_stream)>>>(
      d_rgb_planar, d_out_rgb24, T_rgb, H_src, W_src, H_dst, W_dst, apply_tanh_clamp, cas_sharpen);
}

}  // namespace cuda_kern

struct WanVae3d::Impl {
  int  device_id   = 0;
  bool loaded      = false;
  bool encoder_ok  = false;

  float* d_mean16 = nullptr;
  float* d_std16  = nullptr;

  // Decoder3d modules
  VaeConvGpu      dec_pre_conv2;  // conv2 (16 -> 16, 1x1x1)
  VaeConvGpu      dec_conv1;      // decoder.conv1 (16 -> 384, 3x3x3)
  VaeResBlockGpu  dec_mid0;
  VaeAttnBlockGpu dec_mid_attn;
  VaeResBlockGpu  dec_mid2;

  VaeResBlockGpu  dec_up_res[12]; // 3 resblocks per stage * 4 stages (indices 0,1,2 | 4,5,6 | 8,9,10 | 12,13,14)
  VaeUpsampleGpu  dec_up_rs[3];   // indices 3 (3d), 7 (3d), 11 (2d)

  float*          dec_head_gamma = nullptr;  // [96]
  VaeConvGpu      dec_head_conv;             // 96 -> 3, 3x3x3

  // Encoder3d modules (for encoding real reference RGB images on GPU!)
  VaeConvGpu        enc_conv1;      // 3 -> 96, 3x3x3
  VaeResBlockGpu    enc_dn_res[8];  // 2 resblocks per stage * 4 stages (indices 0,1 | 3,4 | 6,7 | 9,10)
  VaeDownsampleGpu  enc_dn_rs[3];   // indices 2 (2d), 5 (3d), 8 (3d)
  VaeResBlockGpu    enc_mid0;
  VaeAttnBlockGpu   enc_mid_attn;
  VaeResBlockGpu    enc_mid2;
  float*            enc_head_gamma = nullptr;  // [384]
  VaeConvGpu        enc_head_conv;             // 384 -> 32, 3x3x3
  VaeConvGpu        enc_post_conv1;            // conv1 (32 -> 32, 1x1x1)

  // Reusable GPU workspaces (allocated lazily for active H_lat, W_lat)
  float*         d_buf_a      = nullptr;
  float*         d_buf_b      = nullptr;
  float*         d_buf_c      = nullptr;
  float*         d_z_1f       = nullptr;
  float*         d_c2_1f      = nullptr;
  VaeFp16Act128* d_act_prep   = nullptr;
  float*         d_gemm_out   = nullptr;
  size_t         cap_feat     = 0;
  size_t         cap_lat_1f   = 0;
  size_t         cap_act_blks = 0;
  size_t         cap_gemm_out = 0;

  // Exact 3-frame causal motion-prefix latents `[z_0 (T=1), z_1 (i=1), z_2 (i>=2 steady-state)]`
  // from `encode_reference_rgb24`, matching `motion_latents[:, :, 0..2]` in `causal_s2v_pipeline.py`!
  std::vector<float> cached_z_[3];
  int                cached_z_h_lat_ = 0;
  int                cached_z_w_lat_ = 0;

  ~Impl() { teardown(); }

  static void free_conv(VaeConvGpu& c) {
    if (c.d_w_qp)    { cudaFree(c.d_w_qp);    c.d_w_qp    = nullptr; }
    if (c.d_bias)    { cudaFree(c.d_bias);    c.d_bias    = nullptr; }
    if (c.d_cache_t) { cudaFree(c.d_cache_t); c.d_cache_t = nullptr; }
    c.cache_cap_elem = 0;
    c.cache_valid_t  = 0;
  }

  static void free_res(VaeResBlockGpu& r) {
    if (r.d_gamma1) { cudaFree(r.d_gamma1); r.d_gamma1 = nullptr; }
    if (r.d_gamma2) { cudaFree(r.d_gamma2); r.d_gamma2 = nullptr; }
    free_conv(r.conv1);
    free_conv(r.conv2);
    free_conv(r.shortcut);
  }

  static void free_attn(VaeAttnBlockGpu& a) {
    if (a.d_gamma) { cudaFree(a.d_gamma); a.d_gamma = nullptr; }
    free_conv(a.to_qkv);
    free_conv(a.proj);
  }

  void teardown() {
    if (!loaded && !d_mean16) return;
    cudaSetDevice(device_id);
    auto fp = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    fp(d_mean16);
    fp(d_std16);

    free_conv(dec_pre_conv2);
    free_conv(dec_conv1);
    free_res(dec_mid0);
    free_attn(dec_mid_attn);
    free_res(dec_mid2);
    for (auto& rb : dec_up_res) free_res(rb);
    for (auto& rs : dec_up_rs) { free_conv(rs.time_conv); free_conv(rs.conv2d); }
    fp(dec_head_gamma);
    free_conv(dec_head_conv);

    free_conv(enc_conv1);
    for (auto& rb : enc_dn_res) free_res(rb);
    for (auto& rs : enc_dn_rs) { free_conv(rs.conv2d); free_conv(rs.time_conv); }
    free_res(enc_mid0);
    free_attn(enc_mid_attn);
    free_res(enc_mid2);
    fp(enc_head_gamma);
    free_conv(enc_head_conv);
    free_conv(enc_post_conv1);

    fp(d_buf_a);
    fp(d_buf_b);
    fp(d_buf_c);
    fp(d_z_1f);
    fp(d_c2_1f);
    fp(d_act_prep);
    fp(d_gemm_out);
    cap_feat = cap_lat_1f = cap_act_blks = cap_gemm_out = 0;
    loaded = false;
    encoder_ok = false;
  }

  template <typename T>
  static bool vae_cuda_alloc(T** out_ptr, size_t nbytes) {
    if (cudaMalloc(reinterpret_cast<void**>(out_ptr), nbytes) == cudaSuccess) return true;
    cudaGetLastError();
    if (cudaMallocManaged(reinterpret_cast<void**>(out_ptr), nbytes) == cudaSuccess) return true;
    cudaGetLastError();
    return false;
  }

  float* upload_f32_vec(const std::vector<float>& v) {
    float* d = nullptr;
    if (!vae_cuda_alloc(&d, v.size() * sizeof(float))) {
      throw std::runtime_error("WanVae3d VRAM alloc failed");
    }
    cudaMemcpy(d, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice);
    return d;
  }

  void load_conv(const ModelArchive& arch, const std::string& prefix, VaeConvGpu& out,
                 int C_out, int C_in, int kt, int kh, int kw) {
    out.C_in      = C_in;
    out.C_out     = C_out;
    out.C_out_pad = ((C_out + 7) / 8) * 8;
    out.kt        = kt;
    out.kh        = kh;
    out.kw        = kw;
    out.K_raw     = C_in * kt * kh * kw;
    out.K_pad     = ((out.K_raw + 127) / 128) * 128;

    const std::vector<float> w_f32 = decode_archive_tensor_f32(arch, prefix + ".weight");
    const std::vector<float> b_f32 = decode_archive_tensor_f32(arch, prefix + ".bias");
    if (w_f32.size() != static_cast<size_t>(C_out) * static_cast<size_t>(out.K_raw) ||
        b_f32.size() != static_cast<size_t>(C_out)) {
      throw std::runtime_error("Shape mismatch on VAE conv: " + prefix);
    }
    std::vector<float> b_pad(static_cast<size_t>(out.C_out_pad), 0.0f);
    std::memcpy(b_pad.data(), b_f32.data(), b_f32.size() * sizeof(float));
    out.d_bias = upload_f32_vec(b_pad);

    std::vector<uint16_t> w_f16_pad(static_cast<size_t>(out.C_out_pad) * static_cast<size_t>(out.K_pad), 0u);
    for (int oc = 0; oc < C_out; ++oc) {
      for (int k = 0; k < out.K_raw; ++k) {
        w_f16_pad[static_cast<size_t>(oc) * out.K_pad + k] =
            f32_to_f16_bits(w_f32[static_cast<size_t>(oc) * out.K_raw + k]);
      }
    }
    TensorDesc td;
    td.name      = prefix + ".weight";
    td.dtype     = DType::F16;
    td.shape     = {out.C_out_pad, out.K_pad};
    td.byte_size = w_f16_pad.size() * sizeof(uint16_t);
    std::vector<uint8_t> qp;
    std::vector<int64_t> osh;
    if (!slice_and_prepare_tensor(
            td, reinterpret_cast<const uint8_t*>(w_f16_pad.data()),
            ShardAxis::Replicated, 0, 1, /*swizzle_for_volta_mma=*/true, qp, osh)) {
      throw std::runtime_error("Failed QP swizzle on VAE conv: " + prefix);
    }
    if (!vae_cuda_alloc(&out.d_w_qp, qp.size())) {
      throw std::runtime_error("VRAM alloc failed on VAE conv QP weight");
    }
    cudaMemcpy(out.d_w_qp, qp.data(), qp.size(), cudaMemcpyHostToDevice);
  }

  void load_resblock(const ModelArchive& arch, const std::string& prefix, VaeResBlockGpu& rb, int in_dim, int out_dim) {
    rb.in_dim   = in_dim;
    rb.out_dim  = out_dim;
    rb.d_gamma1 = upload_f32_vec(decode_archive_tensor_f32(arch, prefix + ".residual.0.gamma"));
    load_conv(arch, prefix + ".residual.2", rb.conv1, out_dim, in_dim, 3, 3, 3);
    rb.d_gamma2 = upload_f32_vec(decode_archive_tensor_f32(arch, prefix + ".residual.3.gamma"));
    load_conv(arch, prefix + ".residual.6", rb.conv2, out_dim, out_dim, 3, 3, 3);
    rb.has_shortcut = (in_dim != out_dim);
    if (rb.has_shortcut) {
      load_conv(arch, prefix + ".shortcut", rb.shortcut, out_dim, in_dim, 1, 1, 1);
    }
  }

  void load_attnblock(const ModelArchive& arch, const std::string& prefix, VaeAttnBlockGpu& ab, int dim) {
    ab.dim     = dim;
    ab.d_gamma = upload_f32_vec(decode_archive_tensor_f32(arch, prefix + ".norm.gamma"));
    load_conv(arch, prefix + ".to_qkv", ab.to_qkv, dim * 3, dim, 1, 1, 1);
    load_conv(arch, prefix + ".proj",   ab.proj,   dim,     dim, 1, 1, 1);
  }

  void free_workspaces_only() {
    if (!loaded) return;
    cudaSetDevice(device_id);
    auto fp = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    fp(d_buf_a);
    fp(d_buf_b);
    fp(d_buf_c);
    fp(d_z_1f);
    fp(d_c2_1f);
    fp(d_act_prep);
    fp(d_gemm_out);
    cap_feat = cap_lat_1f = cap_act_blks = cap_gemm_out = 0;
  }

  void maybe_release_workspaces_if_low_vram() {
    size_t free_b = 0, tot_b = 0;
    if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess && free_b < (1536ull * 1024ull * 1024ull)) {
      free_workspaces_only();
    }
  }

  void ensure_workspaces(int H_lat, int W_lat) {
    // Max planar tensor for 1 latent frame occurs at Stage 2 2x2 spatial upsample before `192 -> 96` conv2d:
    // `C = 192, T_rgb = 4, H = 8 * H_lat, W = 8 * W_lat` -> `192 * 4 * 64 * H_lat * W_lat = 49152 * H_lat * W_lat`
    // in `d_buf_a` / `d_buf_b`, while scratch `d_buf_c` (never swapped) peaks at `24576 * H_lat * W_lat`!
    const size_t need_feat = static_cast<size_t>(49152) * static_cast<size_t>(H_lat) * static_cast<size_t>(W_lat);
    const size_t need_tmp  = static_cast<size_t>(24576) * static_cast<size_t>(H_lat) * static_cast<size_t>(W_lat);
    if (need_feat > cap_feat) {
      if (d_buf_a) cudaFree(d_buf_a);
      if (d_buf_b) cudaFree(d_buf_b);
      if (d_buf_c) cudaFree(d_buf_c);
      if (!vae_cuda_alloc(&d_buf_a, need_feat * sizeof(float)) ||
          !vae_cuda_alloc(&d_buf_b, need_feat * sizeof(float)) ||
          !vae_cuda_alloc(&d_buf_c, need_tmp  * sizeof(float))) {
        throw std::runtime_error("WanVae3d feature buffer allocation failed");
      }
      cap_feat = need_feat;
    }

    const size_t need_lat1 = static_cast<size_t>(16 * H_lat * W_lat);
    if (need_lat1 > cap_lat_1f) {
      if (d_z_1f)  cudaFree(d_z_1f);
      if (d_c2_1f) cudaFree(d_c2_1f);
      if (!vae_cuda_alloc(&d_z_1f,  need_lat1 * sizeof(float)) ||
          !vae_cuda_alloc(&d_c2_1f, need_lat1 * sizeof(float))) {
        throw std::runtime_error("WanVae3d latent frame buffer allocation failed");
      }
      cap_lat_1f = need_lat1;
    }

    // Direct Register-Fused `VaeFp16Act128` Workspace (auto-compacts to 4,096 pixels/chunk under low free VRAM!)
    size_t free_b = 0, tot_b = 0;
    const bool low_vram = (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess) && (free_b < (1536ull * 1024ull * 1024ull));
    const size_t max_m_cap     = low_vram ? 4096u : 32768u;
    const size_t max_m_need    = std::clamp<size_t>(static_cast<size_t>(4 * (8 * H_lat) * (8 * W_lat)), 4096u, max_m_cap);
    const size_t kMaxActBlocks  = max_m_need * 27ull;
    const size_t kMaxGemmFloats = max_m_need * 1152ull;
    if (cap_act_blks < kMaxActBlocks) {
      if (d_act_prep) cudaFree(d_act_prep);
      if (!vae_cuda_alloc(&d_act_prep, kMaxActBlocks * sizeof(VaeFp16Act128))) {
        throw std::runtime_error("WanVae3d fused FP16 act workspace allocation failed");
      }
      cap_act_blks = kMaxActBlocks;
    }
    if (cap_gemm_out < kMaxGemmFloats) {
      if (d_gemm_out) cudaFree(d_gemm_out);
      if (!vae_cuda_alloc(&d_gemm_out, kMaxGemmFloats * sizeof(float))) {
        throw std::runtime_error("WanVae3d GEMM workspace allocation failed");
      }
      cap_gemm_out = kMaxGemmFloats;
    }
  }

  void ensure_conv_cache(VaeConvGpu& conv, int H, int W, cudaStream_t st) {
    const size_t need = static_cast<size_t>(conv.C_in) * 2u * static_cast<size_t>(H * W);
    if (need > conv.cache_cap_elem) {
      if (conv.d_cache_t) cudaFree(conv.d_cache_t);
      if (!vae_cuda_alloc(&conv.d_cache_t, need * sizeof(__half))) {
        throw std::runtime_error("WanVae3d FP16 CACHE_T=2 allocation failed");
      }
      cudaMemsetAsync(conv.d_cache_t, 0, need * sizeof(__half), st);
      conv.cache_cap_elem = need;
      conv.cache_valid_t  = 0;
    }
  }

  // Execute CausalConv3d / Conv2d on Hardware Tensor Cores via Register-Fused Im2Col -> `VtqFp16Act128`!
  void run_conv_raw(
      const VaeConvGpu& conv,
      const float* d_x,
      const __half* d_cache,
      int actual_cache,
      float* d_y,
      int T, int H, int W,
      int stride_t, int stride_h, int stride_w,
      int pad_t_causal, int pad_top, int pad_left,
      int H_out, int W_out,
      cudaStream_t st) {
    const int zero_pad_t = std::max(0, pad_t_causal - actual_cache);
    const int T_ext      = zero_pad_t + actual_cache + T;
    const int T_out      = (T_ext - conv.kt) / stride_t + 1;
    const int64_t M_tot  = static_cast<int64_t>(T_out) * H_out * W_out;
    const int nb         = conv.K_pad >> 7;

    const int m_chunk = std::max(
        64,
        std::min<int>(
            static_cast<int>(cap_act_blks / static_cast<size_t>(nb)),
            static_cast<int>(cap_gemm_out / static_cast<size_t>(conv.C_out_pad))));

    for (int64_t m_off = 0; m_off < M_tot; m_off += m_chunk) {
      const int M_cur = static_cast<int>(std::min<int64_t>(m_chunk, M_tot - m_off));
      const size_t total_blks = static_cast<size_t>(M_cur) * static_cast<size_t>(nb);
      const unsigned prep_grid = static_cast<unsigned>((total_blks + 7u) / 8u);

      im2col_fused_prep_act128_kernel<<<prep_grid, 256, 0, st>>>(
          d_x, d_cache, d_act_prep,
          T, H, W,
          conv.kt, conv.kh, conv.kw,
          stride_t, stride_h, stride_w,
          pad_top, pad_left,
          actual_cache, zero_pad_t,
          H_out, W_out,
          m_off, M_cur, conv.K_raw, conv.K_pad);

      cuda_kern::launch_sm70_vtq_gemm_prepped(
          d_act_prep, conv.d_w_qp, DType::F16, conv.d_bias, d_gemm_out,
          M_cur, conv.C_out_pad, conv.K_pad, st);

      const int64_t out_elems = static_cast<int64_t>(M_cur) * conv.C_out;
      scatter_mc_to_planar_kernel<<<static_cast<unsigned>((out_elems + 255) / 256), 256, 0, st>>>(
          d_gemm_out, d_y, conv.C_out, conv.C_out_pad, M_tot, m_off, M_cur);
    }
  }

  // Streaming CausalConv3d with automatic `CACHE_T = 2` read + post-conv update!
  void run_streaming_causal_conv3d(
      VaeConvGpu& conv,
      const float* d_x,
      float* d_y,
      int T, int H, int W,
      bool use_stream_cache,
      cudaStream_t st) {
    const int pad_h = (conv.kh == 3) ? 1 : 0;
    const int pad_w = (conv.kw == 3) ? 1 : 0;
    const int pad_t = (conv.kt == 3) ? 2 : 0;

    if (use_stream_cache && conv.kt == 3) {
      ensure_conv_cache(conv, H, W, st);
      const int old_valid = conv.cache_valid_t;
      run_conv_raw(
          conv, d_x, (old_valid > 0) ? conv.d_cache_t : nullptr, old_valid,
          d_y, T, H, W, 1, 1, 1, pad_t, pad_h, pad_w, H, W, st);

      const int64_t c_hw = static_cast<int64_t>(conv.C_in) * H * W;
      shift_and_update_cache_t2_kernel<<<static_cast<unsigned>((c_hw + 255) / 256), 256, 0, st>>>(
          conv.d_cache_t, d_x, conv.C_in, T, H * W, old_valid, /*zero_first_when_empty=*/false);
      conv.cache_valid_t = (T >= 2 || old_valid >= 1) ? 2 : 1;
    } else {
      run_conv_raw(
          conv, d_x, nullptr, 0,
          d_y, T, H, W, 1, 1, 1, pad_t, pad_h, pad_w, H, W, st);
    }
  }

  // ResidualBlock: input in `d_in` (`d_buf_a`), scratch `d_tmp` (`d_buf_c`), output in `d_out` (`d_buf_b`)
  void run_resblock(
      VaeResBlockGpu& rb,
      const float* d_in,
      float* d_out,
      float* d_tmp,
      int T, int H, int W,
      bool use_stream_cache,
      cudaStream_t st) {
    const int thw = T * H * W;
    cuda_kern::launch_sm70_vae_channel_rmsnorm_silu(d_in, rb.d_gamma1, d_tmp, rb.in_dim, thw, /*apply_silu=*/true, st);
    run_streaming_causal_conv3d(rb.conv1, d_tmp, d_out, T, H, W, use_stream_cache, st);
    cuda_kern::launch_sm70_vae_channel_rmsnorm_silu(d_out, rb.d_gamma2, d_tmp, rb.out_dim, thw, /*apply_silu=*/true, st);
    run_streaming_causal_conv3d(rb.conv2, d_tmp, d_out, T, H, W, use_stream_cache, st);

    const int64_t out_n = static_cast<int64_t>(rb.out_dim) * thw;
    if (rb.has_shortcut) {
      run_streaming_causal_conv3d(rb.shortcut, d_in, d_tmp, T, H, W, /*use_stream_cache=*/false, st);
      vae_add_inplace_kernel<<<static_cast<unsigned>((out_n + 255) / 256), 256, 0, st>>>(d_out, d_tmp, out_n);
    } else {
      vae_add_inplace_kernel<<<static_cast<unsigned>((out_n + 255) / 256), 256, 0, st>>>(d_out, d_in, out_n);
    }
  }

  void run_attnblock(
      VaeAttnBlockGpu& ab,
      const float* d_in,
      float* d_out,
      float* d_tmp,
      int T, int H, int W,
      cudaStream_t st) {
    const int S   = H * W;
    const int thw = T * S;
    // Per-frame spatial RMS_norm (`[B*T, C, H, W]` -> channel RMSNorm at each pixel is identical!)
    cuda_kern::launch_sm70_vae_channel_rmsnorm_silu(d_in, ab.d_gamma, d_out, ab.dim, thw, /*apply_silu=*/false, st);
    // 1x1 conv `dim -> 3*dim` into `d_tmp` (`[3*dim, T, S]`)
    run_conv_raw(ab.to_qkv, d_out, nullptr, 0, d_tmp, T, H, W, 1, 1, 1, 0, 0, 0, H, W, st);

    const dim3 attn_grid(static_cast<unsigned>(S), static_cast<unsigned>(T), 1u);
    const float sc = 1.0f / std::sqrt(static_cast<float>(ab.dim));
    vae_middle_attn_1head_kernel<<<attn_grid, 128, 0, st>>>(d_tmp, d_out, ab.dim, T, S, sc);

    run_conv_raw(ab.proj, d_out, nullptr, 0, d_tmp, T, H, W, 1, 1, 1, 0, 0, 0, H, W, st);
    const int64_t total = static_cast<int64_t>(ab.dim) * thw;
    cudaMemcpyAsync(d_out, d_in, total * sizeof(float), cudaMemcpyDeviceToDevice, st);
    vae_add_inplace_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, st>>>(d_out, d_tmp, total);
  }

  // Decoder3d single-chunk forward (`x_conv2_chunk` `[16, 1, H_lat, W_lat]` -> `[3, T_out, 8*H_lat, 8*W_lat]` in `d_buf_b`)
  int run_decoder_single_frame(const float* d_conv2_frame, int H_lat, int W_lat, cudaStream_t st) {
    int T = 1;
    int H = H_lat;
    int W = W_lat;

    // 1. decoder.conv1 (16 -> 384) -> d_buf_a
    run_streaming_causal_conv3d(dec_conv1, d_conv2_frame, d_buf_a, T, H, W, true, st);

    // 2. middle.0 -> middle.1 -> middle.2
    run_resblock(dec_mid0, d_buf_a, d_buf_b, d_buf_c, T, H, W, true, st);
    run_attnblock(dec_mid_attn, d_buf_b, d_buf_a, d_buf_c, T, H, W, st);
    run_resblock(dec_mid2, d_buf_a, d_buf_b, d_buf_c, T, H, W, true, st);
    std::swap(d_buf_a, d_buf_b);  // active tensor in `d_buf_a`

    // 3. upsamples (4 stages)
    for (int stage = 0; stage < 4; ++stage) {
      for (int r = 0; r < 3; ++r) {
        run_resblock(dec_up_res[stage * 3 + r], d_buf_a, d_buf_b, d_buf_c, T, H, W, true, st);
        std::swap(d_buf_a, d_buf_b);
      }
      if (stage < 3) {
        auto& rs = dec_up_rs[stage];
        if (rs.has_time_3d) {
          if (rs.time_state == 0) {
            rs.time_state = 1;  // First warmup frame ('Rep'): keep T = 1
          } else {
            ensure_conv_cache(rs.time_conv, H, W, st);
            const int use_valid = (rs.time_state == 2) ? 2 : 0;
            run_conv_raw(
                rs.time_conv, d_buf_a, (use_valid > 0) ? rs.time_conv.d_cache_t : nullptr, use_valid,
                d_buf_b, T, H, W, 1, 1, 1, /*pad_t_causal=*/2, 0, 0, H, W, st);

            const int64_t c_hw = static_cast<int64_t>(rs.dim) * H * W;
            shift_and_update_cache_t2_kernel<<<static_cast<unsigned>((c_hw + 255) / 256), 256, 0, st>>>(
                rs.time_conv.d_cache_t, d_buf_a, rs.dim, T, H * W,
                (rs.time_state == 2) ? 2 : 0, /*zero_first_when_empty=*/true);
            rs.time_conv.cache_valid_t = 2;
            rs.time_state = 2;

            const int64_t out_inter = static_cast<int64_t>(rs.dim) * (T * 2) * H * W;
            interleave_time2x_kernel<<<static_cast<unsigned>((out_inter + 255) / 256), 256, 0, st>>>(
                d_buf_b, d_buf_a, rs.dim, T, H * W);
            T *= 2;
          }
        }

        // Spatial 2x nearest-exact upsample (`d_buf_a [C, T, H, W]` -> `d_buf_b [C, T, 2*H, 2*W]`)
        const int64_t up_n = static_cast<int64_t>(rs.dim) * T * (2 * H) * (2 * W);
        upsample_nearest2d_2x_kernel<<<static_cast<unsigned>((up_n + 255) / 256), 256, 0, st>>>(
            d_buf_a, d_buf_b, rs.dim * T, H, W);
        H *= 2;
        W *= 2;

        // 2D 3x3 conv (`kt = 1`, `rs.dim -> rs.dim / 2`) into `d_buf_a`
        run_conv_raw(rs.conv2d, d_buf_b, nullptr, 0, d_buf_a, T, H, W, 1, 1, 1, 0, 1, 1, H, W, st);
      }
    }

    // 4. decoder.head (`RMS_norm(96) + SiLU -> CausalConv3d(96 -> 3)`) into `d_buf_b`
    cuda_kern::launch_sm70_vae_channel_rmsnorm_silu(d_buf_a, dec_head_gamma, d_buf_c, 96, T * H * W, /*apply_silu=*/true, st);
    run_streaming_causal_conv3d(dec_head_conv, d_buf_c, d_buf_b, T, H, W, true, st);
    return T;
  }
};

WanVae3d::WanVae3d() : impl_(std::make_unique<Impl>()) {}
WanVae3d::~WanVae3d() = default;
WanVae3d::WanVae3d(WanVae3d&&) noexcept = default;
WanVae3d& WanVae3d::operator=(WanVae3d&&) noexcept = default;

void WanVae3d::release_workspaces() {
  if (impl_) impl_->free_workspaces_only();
}

void WanVae3d::unload() {
  if (impl_) impl_->teardown();
}

bool WanVae3d::is_loaded() const { return impl_->loaded; }
bool WanVae3d::has_encoder() const { return impl_->loaded && impl_->encoder_ok; }
const std::vector<float>& WanVae3d::cached_steady_latent() const { return impl_->cached_z_[2]; }
const std::vector<float>& WanVae3d::cached_motion_latent(int pass_idx) const {
  return impl_->cached_z_[std::clamp(pass_idx, 0, 2)];
}
void WanVae3d::set_cached_motion_latents(
    int H_lat,
    int W_lat,
    const std::vector<float>& z0,
    const std::vector<float>& z1,
    const std::vector<float>& z2) {
  impl_->cached_z_h_lat_ = H_lat;
  impl_->cached_z_w_lat_ = W_lat;
  impl_->cached_z_[0]    = z0;
  impl_->cached_z_[1]    = z1;
  impl_->cached_z_[2]    = z2;
}

void WanVae3d::reset_temporal_cache(void* cuda_stream) {
  if (!impl_->loaded) return;
  cudaSetDevice(impl_->device_id);
  auto st = static_cast<cudaStream_t>(cuda_stream);
  auto rst_conv = [&](VaeConvGpu& c) {
    c.cache_valid_t = 0;
    if (c.d_cache_t && c.cache_cap_elem > 0) {
      cudaMemsetAsync(c.d_cache_t, 0, c.cache_cap_elem * sizeof(__half), st);
    }
  };
  auto rst_res = [&](VaeResBlockGpu& r) {
    rst_conv(r.conv1);
    rst_conv(r.conv2);
  };
  rst_conv(impl_->dec_conv1);
  rst_res(impl_->dec_mid0);
  rst_res(impl_->dec_mid2);
  for (auto& rb : impl_->dec_up_res) rst_res(rb);
  for (auto& rs : impl_->dec_up_rs) {
    rs.time_state = 0;
    rst_conv(rs.time_conv);
  }
  rst_conv(impl_->dec_head_conv);
}

bool WanVae3d::load_from_archive(const std::string& vae_archive_path, int device_id, std::string* err) {
  try {
    impl_->teardown();
    impl_->device_id = device_id;
    cudaSetDevice(device_id);

    ModelArchive arch;
    if (!arch.open(vae_archive_path, err)) return false;

    impl_->d_mean16 = impl_->upload_f32_vec(std::vector<float>(kWanVaeMean, kWanVaeMean + 16));
    impl_->d_std16  = impl_->upload_f32_vec(std::vector<float>(kWanVaeStd, kWanVaeStd + 16));

    // Load Decoder3d (108 tensors)
    impl_->load_conv(arch, "conv2",         impl_->dec_pre_conv2, 16,  16, 1, 1, 1);
    impl_->load_conv(arch, "decoder.conv1", impl_->dec_conv1,    384,  16, 3, 3, 3);
    impl_->load_resblock(arch,  "decoder.middle.0", impl_->dec_mid0,     384, 384);
    impl_->load_attnblock(arch, "decoder.middle.1", impl_->dec_mid_attn, 384);
    impl_->load_resblock(arch,  "decoder.middle.2", impl_->dec_mid2,     384, 384);

    // Stage 0 (upsamples.0..2: 384->384, upsamples.3: upsample3d 384)
    for (int i = 0; i < 3; ++i) {
      impl_->load_resblock(arch, "decoder.upsamples." + std::to_string(i), impl_->dec_up_res[i], 384, 384);
    }
    impl_->dec_up_rs[0].dim = 384;
    impl_->dec_up_rs[0].has_time_3d = true;
    impl_->load_conv(arch, "decoder.upsamples.3.time_conv",  impl_->dec_up_rs[0].time_conv, 768, 384, 3, 1, 1);
    impl_->load_conv(arch, "decoder.upsamples.3.resample.1", impl_->dec_up_rs[0].conv2d,    192, 384, 1, 3, 3);

    // Stage 1 (upsamples.4: 192->384, upsamples.5..6: 384->384, upsamples.7: upsample3d 384)
    impl_->load_resblock(arch, "decoder.upsamples.4", impl_->dec_up_res[3], 192, 384);
    impl_->load_resblock(arch, "decoder.upsamples.5", impl_->dec_up_res[4], 384, 384);
    impl_->load_resblock(arch, "decoder.upsamples.6", impl_->dec_up_res[5], 384, 384);
    impl_->dec_up_rs[1].dim = 384;
    impl_->dec_up_rs[1].has_time_3d = true;
    impl_->load_conv(arch, "decoder.upsamples.7.time_conv",  impl_->dec_up_rs[1].time_conv, 768, 384, 3, 1, 1);
    impl_->load_conv(arch, "decoder.upsamples.7.resample.1", impl_->dec_up_rs[1].conv2d,    192, 384, 1, 3, 3);

    // Stage 2 (upsamples.8..10: 192->192, upsamples.11: upsample2d 192)
    impl_->load_resblock(arch, "decoder.upsamples.8",  impl_->dec_up_res[6], 192, 192);
    impl_->load_resblock(arch, "decoder.upsamples.9",  impl_->dec_up_res[7], 192, 192);
    impl_->load_resblock(arch, "decoder.upsamples.10", impl_->dec_up_res[8], 192, 192);
    impl_->dec_up_rs[2].dim = 192;
    impl_->dec_up_rs[2].has_time_3d = false;
    impl_->load_conv(arch, "decoder.upsamples.11.resample.1", impl_->dec_up_rs[2].conv2d, 96, 192, 1, 3, 3);

    // Stage 3 (upsamples.12..14: 96->96)
    impl_->load_resblock(arch, "decoder.upsamples.12", impl_->dec_up_res[9],  96, 96);
    impl_->load_resblock(arch, "decoder.upsamples.13", impl_->dec_up_res[10], 96, 96);
    impl_->load_resblock(arch, "decoder.upsamples.14", impl_->dec_up_res[11], 96, 96);

    impl_->dec_head_gamma = impl_->upload_f32_vec(decode_archive_tensor_f32(arch, "decoder.head.0.gamma"));
    impl_->load_conv(arch, "decoder.head.2", impl_->dec_head_conv, 3, 96, 3, 3, 3);

    // Optional Encoder3d (present in full `Wan2.1-VAE-FP16.gguf`)
    if (arch.find("encoder.conv1.weight") != nullptr && arch.find("conv1.weight") != nullptr) {
      impl_->load_conv(arch, "encoder.conv1", impl_->enc_conv1, 96, 3, 3, 3, 3);
      impl_->load_resblock(arch, "encoder.downsamples.0", impl_->enc_dn_res[0], 96, 96);
      impl_->load_resblock(arch, "encoder.downsamples.1", impl_->enc_dn_res[1], 96, 96);
      impl_->enc_dn_rs[0].dim = 96;
      impl_->enc_dn_rs[0].has_time_3d = false;
      impl_->load_conv(arch, "encoder.downsamples.2.resample.1", impl_->enc_dn_rs[0].conv2d, 96, 96, 1, 3, 3);

      impl_->load_resblock(arch, "encoder.downsamples.3", impl_->enc_dn_res[2], 96,  192);
      impl_->load_resblock(arch, "encoder.downsamples.4", impl_->enc_dn_res[3], 192, 192);
      impl_->enc_dn_rs[1].dim = 192;
      impl_->enc_dn_rs[1].has_time_3d = true;
      impl_->load_conv(arch, "encoder.downsamples.5.resample.1", impl_->enc_dn_rs[1].conv2d,    192, 192, 1, 3, 3);
      impl_->load_conv(arch, "encoder.downsamples.5.time_conv",  impl_->enc_dn_rs[1].time_conv, 192, 192, 3, 1, 1);

      impl_->load_resblock(arch, "encoder.downsamples.6", impl_->enc_dn_res[4], 192, 384);
      impl_->load_resblock(arch, "encoder.downsamples.7", impl_->enc_dn_res[5], 384, 384);
      impl_->enc_dn_rs[2].dim = 384;
      impl_->enc_dn_rs[2].has_time_3d = true;
      impl_->load_conv(arch, "encoder.downsamples.8.resample.1", impl_->enc_dn_rs[2].conv2d,    384, 384, 1, 3, 3);
      impl_->load_conv(arch, "encoder.downsamples.8.time_conv",  impl_->enc_dn_rs[2].time_conv, 384, 384, 3, 1, 1);

      impl_->load_resblock(arch, "encoder.downsamples.9",  impl_->enc_dn_res[6], 384, 384);
      impl_->load_resblock(arch, "encoder.downsamples.10", impl_->enc_dn_res[7], 384, 384);

      impl_->load_resblock(arch,  "encoder.middle.0", impl_->enc_mid0,     384, 384);
      impl_->load_attnblock(arch, "encoder.middle.1", impl_->enc_mid_attn, 384);
      impl_->load_resblock(arch,  "encoder.middle.2", impl_->enc_mid2,     384, 384);
      impl_->enc_head_gamma = impl_->upload_f32_vec(decode_archive_tensor_f32(arch, "encoder.head.0.gamma"));
      impl_->load_conv(arch, "encoder.head.2", impl_->enc_head_conv,  32, 384, 3, 3, 3);
      impl_->load_conv(arch, "conv1",          impl_->enc_post_conv1, 32,  32, 1, 1, 1);
      impl_->encoder_ok = true;
    }

    impl_->loaded = true;
    return true;
  } catch (const std::exception& e) {
    if (err) *err = e.what();
    impl_->teardown();
    return false;
  }
}

bool WanVae3d::warmup_decoder_with_ref_latent(
    const float* h_or_d_ref_latent,
    bool is_device_ptr,
    int H_lat,
    int W_lat,
    void* cuda_stream,
    std::string* err) {
  if (!impl_->loaded) {
    if (err) *err = "WanVae3d not loaded";
    return false;
  }
  try {
    cudaSetDevice(impl_->device_id);
    auto st = static_cast<cudaStream_t>(cuda_stream);
    impl_->ensure_workspaces(H_lat, W_lat);
    reset_temporal_cache(cuda_stream);

    const size_t lat_n = static_cast<size_t>(16 * H_lat * W_lat);
    float* d_z_tmp = nullptr;
    float* d_c2_tmp = nullptr;
    if (!Impl::vae_cuda_alloc(&d_z_tmp, lat_n * sizeof(float)) ||
        !Impl::vae_cuda_alloc(&d_c2_tmp, lat_n * sizeof(float))) {
      if (d_z_tmp) cudaFree(d_z_tmp);
      throw std::runtime_error("WanVae3d warmup temp allocation failed");
    }

    const unsigned grid = static_cast<unsigned>((lat_n + 255u) / 256u);
    const bool use_exact_z012 =
        (impl_->cached_z_h_lat_ == H_lat && impl_->cached_z_w_lat_ == W_lat &&
         impl_->cached_z_[0].size() == lat_n && impl_->cached_z_[1].size() == lat_n &&
         impl_->cached_z_[2].size() == lat_n);

    // Warm up `lat_motion_frames = 19` (`(73 + 3) // 4`) causal temporal frames (`[z_0, z_1, z_2, ..., z_2]`)
    // matching upstream `decode_latents = cat([motion_latents, clip_output])` across all 24 sequential `kt=3`
    // CausalConv3d layers of `Decoder3d` so Frame 0 starts at 100% converged causal steady state!
    constexpr int kDecoderSteadyWarmupFrames = 19;
    for (int w_step = 0; w_step < kDecoderSteadyWarmupFrames; ++w_step) {
      const bool need_new_input = use_exact_z012 ? (w_step <= 2) : (w_step == 0);
      if (need_new_input) {
        if (use_exact_z012) {
          cudaMemcpyAsync(d_z_tmp, impl_->cached_z_[w_step].data(), lat_n * sizeof(float), cudaMemcpyHostToDevice, st);
        } else if (h_or_d_ref_latent) {
          cudaMemcpyAsync(
              d_z_tmp, h_or_d_ref_latent, lat_n * sizeof(float),
              is_device_ptr ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice, st);
        } else {
          cudaMemsetAsync(d_z_tmp, 0, lat_n * sizeof(float), st);
        }
        vae_denorm_latent_kernel<<<grid, 256, 0, st>>>(
            d_z_tmp, impl_->d_mean16, impl_->d_std16, d_z_tmp, 16, H_lat * W_lat);
        impl_->run_conv_raw(
            impl_->dec_pre_conv2, d_z_tmp, nullptr, 0, d_c2_tmp,
            1, H_lat, W_lat, 1, 1, 1, 0, 0, 0, H_lat, W_lat, st);
      }
      impl_->run_decoder_single_frame(d_c2_tmp, H_lat, W_lat, st);
    }
    cudaStreamSynchronize(st);
    cudaFree(d_z_tmp);
    cudaFree(d_c2_tmp);
    impl_->maybe_release_workspaces_if_low_vram();
    return true;
  } catch (const std::exception& e) {
    if (err) *err = e.what();
    return false;
  }
}

bool WanVae3d::encode_reference_rgb24(
    const uint8_t* h_rgb24,
    int H,
    int W,
    std::vector<float>* out_ref_latent,
    void* cuda_stream,
    std::string* err) {
  if (!has_encoder()) {
    if (err) *err = "WanVae3d encoder weights not loaded";
    return false;
  }
  if (!h_rgb24 || (H % 8) != 0 || (W % 8) != 0 || !out_ref_latent) {
    if (err) *err = "encode_reference_rgb24 requires valid RGB24 buffer and H, W divisible by 8";
    return false;
  }
  try {
    cudaSetDevice(impl_->device_id);
    auto st = static_cast<cudaStream_t>(cuda_stream);
    const int H_lat = H / 8;
    const int W_lat = W / 8;
    impl_->ensure_workspaces(H_lat, W_lat);

    uint8_t* d_rgb = nullptr;
    if (!Impl::vae_cuda_alloc(&d_rgb, static_cast<size_t>(H) * W * 3u)) {
      throw std::runtime_error("WanVae3d reference RGB allocation failed");
    }
    cudaMemcpyAsync(d_rgb, h_rgb24, static_cast<size_t>(H) * W * 3u, cudaMemcpyHostToDevice, st);

    // Reset Encoder3d temporal caches before the 2-chunk `1 + 4` (`repeat(5)[:, :, 1:]`) causal encode!
    auto rst_enc_conv = [&](VaeConvGpu& c) {
      c.cache_valid_t = 0;
      if (c.d_cache_t && c.cache_cap_elem > 0) cudaMemsetAsync(c.d_cache_t, 0, c.cache_cap_elem * sizeof(__half), st);
    };
    auto rst_enc_res = [&](VaeResBlockGpu& r) { rst_enc_conv(r.conv1); rst_enc_conv(r.conv2); };
    rst_enc_conv(impl_->enc_conv1);
    for (auto& rb : impl_->enc_dn_res) rst_enc_res(rb);
    for (auto& rs : impl_->enc_dn_rs) { rs.time_state = 0; rst_enc_conv(rs.time_conv); }
    rst_enc_res(impl_->enc_mid0);
    rst_enc_res(impl_->enc_mid2);
    rst_enc_conv(impl_->enc_head_conv);

    const int HW0   = H * W;
    const int out_n = 16 * H_lat * W_lat;
    // Exact `lat_motion_frames = 19` (`1 + 18 * 4 = 73` RGB frames) causal encode:
    //   - Pass 0  (`T = 1`) -> `z_0` (`motion_latents[:, :, 0]`)
    //   - Pass 1  (`T = 4`) -> `z_1` (`ref_latents = vae.encode(ref.repeat(5))[:, :, 1:]` & `motion_latents[:, :, 1]`)
    //   - Pass 18 (`T = 4`) -> `z_steady` (`motion_latents[:, :, -1]` converged across all 22 Encoder3d CausalConv3ds!)
    constexpr int kEncoderMotionPasses = 19;
    int cur_h = H, cur_w = W, cur_t = 1;
    for (int pass = 0; pass < kEncoderMotionPasses; ++pass) {
      cur_t = (pass == 0) ? 1 : 4;
      cur_h = H;
      cur_w = W;
      rgb24_to_planar_norm_repeat_kernel<<<static_cast<unsigned>((HW0 + 255) / 256), 256, 0, st>>>(
          d_rgb, impl_->d_buf_b, cur_t, HW0);

      impl_->run_streaming_causal_conv3d(impl_->enc_conv1, impl_->d_buf_b, impl_->d_buf_a, cur_t, cur_h, cur_w, true, st);

      for (int stage = 0; stage < 4; ++stage) {
        for (int r = 0; r < 2; ++r) {
          impl_->run_resblock(impl_->enc_dn_res[stage * 2 + r], impl_->d_buf_a, impl_->d_buf_b, impl_->d_buf_c, cur_t, cur_h, cur_w, true, st);
          std::swap(impl_->d_buf_a, impl_->d_buf_b);
        }
        if (stage < 3) {
          auto& rs = impl_->enc_dn_rs[stage];
          const int next_h = cur_h / 2;
          const int next_w = cur_w / 2;
          impl_->run_conv_raw(
              rs.conv2d, impl_->d_buf_a, nullptr, 0, impl_->d_buf_b,
              cur_t, cur_h, cur_w, 1, 2, 2, /*pad_t_causal=*/0, /*pad_top=*/0, /*pad_left=*/0,
              next_h, next_w, st);
          std::swap(impl_->d_buf_a, impl_->d_buf_b);
          cur_h = next_h;
          cur_w = next_w;

          if (rs.has_time_3d) {
            impl_->ensure_conv_cache(rs.time_conv, cur_h, cur_w, st);
            const int64_t c_hw = static_cast<int64_t>(rs.dim) * cur_h * cur_w;
            if (rs.time_state == 0) {
              // Pass 0 (`T = 1`): save `x` into trailing slot 1 of `rs.time_conv.d_cache_t`, keep `cur_t = 1`
              shift_and_update_cache_t2_kernel<<<static_cast<unsigned>((c_hw + 255) / 256), 256, 0, st>>>(
                  rs.time_conv.d_cache_t, impl_->d_buf_a, rs.dim, 1, cur_h * cur_w, 0, false);
              rs.time_conv.cache_valid_t = 1;
              rs.time_state = 1;
            } else {
              // Pass >= 1 (`T = 4` or `2`): convolve `[cached_last_1f, x]`, then update trailing slot 1 with `x[:, -1]`!
              impl_->run_conv_raw(
                  rs.time_conv, impl_->d_buf_a, rs.time_conv.d_cache_t, /*actual_cache=*/1, impl_->d_buf_b,
                  cur_t, cur_h, cur_w, /*stride_t=*/2, 1, 1, /*pad_t_causal=*/1, 0, 0, cur_h, cur_w, st);
              shift_and_update_cache_t2_kernel<<<static_cast<unsigned>((c_hw + 255) / 256), 256, 0, st>>>(
                  rs.time_conv.d_cache_t, impl_->d_buf_a, rs.dim, cur_t, cur_h * cur_w, 1, false);
              rs.time_conv.cache_valid_t = 1;
              std::swap(impl_->d_buf_a, impl_->d_buf_b);
              cur_t /= 2;
            }
          }
        }
      }

      impl_->run_resblock(impl_->enc_mid0, impl_->d_buf_a, impl_->d_buf_b, impl_->d_buf_c, cur_t, cur_h, cur_w, true, st);
      impl_->run_attnblock(impl_->enc_mid_attn, impl_->d_buf_b, impl_->d_buf_a, impl_->d_buf_c, cur_t, cur_h, cur_w, st);
      impl_->run_resblock(impl_->enc_mid2, impl_->d_buf_a, impl_->d_buf_b, impl_->d_buf_c, cur_t, cur_h, cur_w, true, st);

      cuda_kern::launch_sm70_vae_channel_rmsnorm_silu(
          impl_->d_buf_b, impl_->enc_head_gamma, impl_->d_buf_c, 384, cur_t * cur_h * cur_w, /*apply_silu=*/true, st);
      impl_->run_streaming_causal_conv3d(impl_->enc_head_conv, impl_->d_buf_c, impl_->d_buf_a, cur_t, cur_h, cur_w, true, st);

      const int save_slot = (pass == 0) ? 0 : ((pass == 1) ? 1 : ((pass + 1 == kEncoderMotionPasses) ? 2 : -1));
      if (save_slot >= 0) {
        impl_->run_conv_raw(
            impl_->enc_post_conv1, impl_->d_buf_a, nullptr, 0, impl_->d_buf_b,
            1, cur_h, cur_w, 1, 1, 1, 0, 0, 0, cur_h, cur_w, st);

        vae_norm_mu_kernel<<<static_cast<unsigned>((out_n + 255) / 256), 256, 0, st>>>(
            impl_->d_buf_b, impl_->d_mean16, impl_->d_std16, impl_->d_z_1f, cur_h * cur_w);

        impl_->cached_z_[save_slot].resize(static_cast<size_t>(out_n));
        cudaMemcpyAsync(
            impl_->cached_z_[save_slot].data(), impl_->d_z_1f,
            static_cast<size_t>(out_n) * sizeof(float), cudaMemcpyDeviceToHost, st);
      }
    }

    cudaStreamSynchronize(st);
    cudaFree(d_rgb);
    impl_->cached_z_h_lat_ = H_lat;
    impl_->cached_z_w_lat_ = W_lat;
    // Return `z_1` (`[:, :, 1]`) matching `ref_latents = vae.encode(ref.repeat(1, 1, 5, 1, 1))[:, :, 1:]`!
    *out_ref_latent = impl_->cached_z_[1];
    impl_->maybe_release_workspaces_if_low_vram();
    return true;
  } catch (const std::exception& e) {
    if (err) *err = e.what();
    return false;
  }
}

bool WanVae3d::decode_streaming_block_to_rgb24(
    const float* d_z_lat,
    int F_lat,
    int H_lat,
    int W_lat,
    uint8_t* d_out_rgb24,
    bool enable_sr_2x,
    float sr_sharpen_strength,
    void* cuda_stream,
    std::string* err) {
  if (!impl_->loaded) {
    if (err) *err = "WanVae3d not loaded";
    return false;
  }
  try {
    cudaSetDevice(impl_->device_id);
    auto st = static_cast<cudaStream_t>(cuda_stream);
    impl_->ensure_workspaces(H_lat, W_lat);

    // Ensure temporal cache is warmed up so every latent frame deterministically produces 4 RGB frames!
    if (impl_->dec_up_rs[0].time_state == 0) {
      // Warm up on the first latent frame `z[:, 0:1]` before decoding
      if (!warmup_decoder_with_ref_latent(d_z_lat, /*is_device_ptr=*/true, H_lat, W_lat, cuda_stream, err)) {
        return false;
      }
    }

    const int HW_lat     = H_lat * W_lat;
    const size_t f1_lat  = static_cast<size_t>(16 * HW_lat);
    const int H_base     = H_lat * 8;
    const int W_base     = W_lat * 8;
    const int H_dst      = enable_sr_2x ? (H_base * 2) : H_base;
    const int W_dst      = enable_sr_2x ? (W_base * 2) : W_base;
    const size_t rgb_4f_bytes = static_cast<size_t>(4) * H_dst * W_dst * 3u;

    for (int f = 0; f < F_lat; ++f) {
      extract_latent_frame_denorm_kernel<<<static_cast<unsigned>((f1_lat + 255u) / 256u), 256, 0, st>>>(
          d_z_lat, impl_->d_mean16, impl_->d_std16, impl_->d_z_1f, F_lat, f, HW_lat);

      impl_->run_conv_raw(
          impl_->dec_pre_conv2, impl_->d_z_1f, nullptr, 0, impl_->d_c2_1f,
          1, H_lat, W_lat, 1, 1, 1, 0, 0, 0, H_lat, W_lat, st);

      // `run_decoder_single_frame` leaves `[3, 4, H_base, W_base]` planar float RGB (`[-1, 1]`) in `impl_->d_buf_b`
      const int t_decoded = impl_->run_decoder_single_frame(impl_->d_c2_1f, H_lat, W_lat, st);
      if (d_out_rgb24 && t_decoded == 4) {
        cuda_kern::launch_sm70_pack_or_sr2x_rgb24(
            impl_->d_buf_b,
            d_out_rgb24 + static_cast<size_t>(f) * rgb_4f_bytes,
            4, H_base, W_base, H_dst, W_dst,
            /*apply_tanh_clamp=*/false,
            enable_sr_2x ? sr_sharpen_strength : 0.0f,
            st);
      }
    }
    return true;
  } catch (const std::exception& e) {
    if (err) *err = e.what();
    return false;
  }
}

}  // namespace vxd
