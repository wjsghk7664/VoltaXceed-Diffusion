#include "vxd/kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace vxd::cuda_kern {

namespace {

// Fast Shared-Memory Filter-Tiled Streaming CausalConv3d Kernel for Wan2.1/2.2 3D-VAE (`kt <= 3, kh <= 3, kw <= 3`)
// Each 256-thread CTA computes `[16 output channels x 64 spatial/temporal positions]` (4 spatial outputs/thread),
// staging `[16 Cout x 16 Cin x 27]` filter weights in Shared Memory ONCE per input-channel tile (cutting weight HBM reads by 64x!).
__global__ void __launch_bounds__(256, 2)
causal_conv3d_tiled_k3_sm70_kernel(
    const float* __restrict__ x,
    const float* __restrict__ cache_t,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int C_in, int C_out,
    int T, int H, int W,
    int kt, int kh, int kw,
    int stride_t, int stride_h, int stride_w,
    int pad_h, int pad_w,
    int actual_cache, int zero_pad_t, int T_cache,
    int T_out, int H_out, int W_out) {
  __shared__ float sm_w[16][16][27];  // 27.6 KB

  const int tid    = static_cast<int>(threadIdx.x);
  const int oc_loc = tid & 15;         // 0..15 (output channel within 16-ch tile)
  const int sp_loc = tid >> 4;         // 0..15 (spatial thread group)

  const int oc = static_cast<int>(blockIdx.y) * 16 + oc_loc;
  const int64_t total_sp = static_cast<int64_t>(T_out) * H_out * W_out;
  const int64_t sp_base  = static_cast<int64_t>(blockIdx.x) * 64 + sp_loc * 4;
  const int kvol         = kt * kh * kw;  // <= 27

  float acc[4];
  const float bv = (oc < C_out && bias) ? __ldg(&bias[oc]) : 0.0f;
  acc[0] = bv;
  acc[1] = bv;
  acc[2] = bv;
  acc[3] = bv;

  // Pre-decode (to, ho, wo) for this thread's 4 output coordinates
  int to_arr[4], ho_arr[4], wo_arr[4];
  bool sp_valid[4];
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int64_t s = sp_base + p;
    sp_valid[p] = (oc < C_out) && (s < total_sp);
    if (sp_valid[p]) {
      wo_arr[p]  = static_cast<int>(s % W_out);
      int64_t rm = s / W_out;
      ho_arr[p]  = static_cast<int>(rm % H_out);
      to_arr[p]  = static_cast<int>(rm / H_out);
    } else {
      wo_arr[p] = ho_arr[p] = to_arr[p] = 0;
    }
  }

  for (int ic_base = 0; ic_base < C_in; ic_base += 16) {
    // Cooperative 256-thread load of `[16 x 16 x kvol]` weights into Shared Memory
    const int total_w = 256 * kvol;
    for (int wi = tid; wi < total_w; wi += 256) {
      const int kv_i = wi % kvol;
      const int pair = wi / kvol;
      const int o_i  = pair >> 4;
      const int i_i  = pair & 15;
      const int g_oc = static_cast<int>(blockIdx.y) * 16 + o_i;
      const int g_ic = ic_base + i_i;
      sm_w[o_i][i_i][kv_i] = (g_oc < C_out && g_ic < C_in)
          ? __ldg(&weight[(static_cast<int64_t>(g_oc) * C_in + g_ic) * kvol + kv_i])
          : 0.0f;
    }
    __syncthreads();

    const int ic_lim = min(16, C_in - ic_base);
    for (int i_sub = 0; i_sub < ic_lim; ++i_sub) {
      const int ic = ic_base + i_sub;
      for (int dt = 0; dt < kt; ++dt) {
        for (int dh = 0; dh < kh; ++dh) {
          const int w_row_off = (dt * kh + dh) * kw;
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            if (!sp_valid[p]) continue;
            const int te = to_arr[p] * stride_t + dt;
            if (te < zero_pad_t) continue;
            const int he = ho_arr[p] * stride_h - pad_h + dh;
            if (he < 0 || he >= H) continue;

            const int t_rel = te - zero_pad_t;
            const float* in_slice = (t_rel < actual_cache)
                ? (cache_t + (static_cast<int64_t>(ic) * T_cache + (T_cache - actual_cache + t_rel)) * H * W)
                : (x + (static_cast<int64_t>(ic) * T + (t_rel - actual_cache)) * H * W);
            const float* in_row = in_slice + static_cast<int64_t>(he) * W;

            for (int dw = 0; dw < kw; ++dw) {
              const int we = wo_arr[p] * stride_w - pad_w + dw;
              if (we >= 0 && we < W) {
                acc[p] = fmaf(__ldg(&in_row[we]), sm_w[oc_loc][i_sub][w_row_off + dw], acc[p]);
              }
            }
          }
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int p = 0; p < 4; ++p) {
    if (sp_valid[p]) {
      y[static_cast<int64_t>(oc) * total_sp + (sp_base + p)] = acc[p];
    }
  }
}

// General fallback CausalConv3d kernel for arbitrary filter sizes (kt > 3 or kh > 3 or kw > 3)
__global__ void __launch_bounds__(256)
causal_conv3d_general_sm70_kernel(
    const float* __restrict__ x,
    const float* __restrict__ cache_t,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int C_in, int C_out,
    int T, int H, int W,
    int kt, int kh, int kw,
    int stride_t, int stride_h, int stride_w,
    int pad_h, int pad_w,
    int actual_cache, int zero_pad_t, int T_cache,
    int T_out, int H_out, int W_out) {
  const int64_t total_out = static_cast<int64_t>(C_out) * T_out * H_out * W_out;
  const int64_t idx       = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total_out) return;

  const int wo = static_cast<int>(idx % W_out);
  int64_t rem  = idx / W_out;
  const int ho = static_cast<int>(rem % H_out);
  rem /= H_out;
  const int to = static_cast<int>(rem % T_out);
  const int oc = static_cast<int>(rem / T_out);

  float acc = bias ? __ldg(&bias[oc]) : 0.0f;
  const float* w_oc = weight + static_cast<int64_t>(oc) * C_in * kt * kh * kw;

  for (int ic = 0; ic < C_in; ++ic) {
    const float* w_ic = w_oc + static_cast<int64_t>(ic) * kt * kh * kw;
    for (int dt = 0; dt < kt; ++dt) {
      const int te = to * stride_t + dt;
      if (te < zero_pad_t) continue;
      const int t_rel = te - zero_pad_t;
      const float* in_slice = (t_rel < actual_cache)
          ? (cache_t + (static_cast<int64_t>(ic) * T_cache + (T_cache - actual_cache + t_rel)) * H * W)
          : (x + (static_cast<int64_t>(ic) * T + (t_rel - actual_cache)) * H * W);

      for (int dh = 0; dh < kh; ++dh) {
        const int he = ho * stride_h - pad_h + dh;
        if (he < 0 || he >= H) continue;
        const float* in_row = in_slice + static_cast<int64_t>(he) * W;
        const float* w_row  = w_ic + (dt * kh + dh) * kw;
        for (int dw = 0; dw < kw; ++dw) {
          const int we = wo * stride_w - pad_w + dw;
          if (we >= 0 && we < W) {
            acc = fmaf(__ldg(&in_row[we]), __ldg(&w_row[dw]), acc);
          }
        }
      }
    }
  }
  y[idx] = acc;
}

__global__ void __launch_bounds__(256)
vae_channel_rmsnorm_silu_sm70_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    float* __restrict__ y,
    int C, int spatial_thw, bool apply_silu) {
  const int s_idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (s_idx >= spatial_thw) return;

  float ss = 0.0f;
  for (int c = 0; c < C; ++c) {
    const float v = __ldg(&x[static_cast<int64_t>(c) * spatial_thw + s_idx]);
    ss = fmaf(v, v, ss);
  }
  const float inv_rms = rsqrtf(ss / static_cast<float>(C) + 1e-12f);

  for (int c = 0; c < C; ++c) {
    const int64_t off = static_cast<int64_t>(c) * spatial_thw + s_idx;
    float out_v = __ldg(&x[off]) * inv_rms * (gamma ? __ldg(&gamma[c]) : 1.0f);
    if (apply_silu) {
      out_v = out_v / (1.0f + expf(-out_v));
    }
    y[off] = out_v;
  }
}

}  // namespace

void launch_sm70_causal_conv3d(
    const float* d_x, const float* d_cache_t,
    const float* d_weight, const float* d_bias, float* d_y,
    int C_in, int C_out, int T, int H, int W,
    int kt, int kh, int kw,
    int stride_t, int stride_h, int stride_w,
    int pad_t_causal, int pad_h, int pad_w,
    int T_cache, void* cuda_stream) {
  if (C_in <= 0 || C_out <= 0 || T <= 0 || H <= 0 || W <= 0) return;

  const int actual_cache = (d_cache_t && T_cache > 0) ? std::min(T_cache, pad_t_causal) : 0;
  const int zero_pad_t   = std::max(0, pad_t_causal - actual_cache);
  const int T_ext        = zero_pad_t + actual_cache + T;

  const int T_out = (T_ext - kt) / stride_t + 1;
  const int H_out = (H + 2 * pad_h - kh) / stride_h + 1;
  const int W_out = (W + 2 * pad_w - kw) / stride_w + 1;
  const int64_t total_sp  = static_cast<int64_t>(T_out) * H_out * W_out;
  const int64_t total_out = static_cast<int64_t>(C_out) * total_sp;
  if (total_out <= 0) return;

  auto st = static_cast<cudaStream_t>(cuda_stream);
  if (kt * kh * kw <= 27) {
    const dim3 grid(
        static_cast<unsigned>((total_sp + 63) / 64),
        static_cast<unsigned>((C_out + 15) / 16),
        1u);
    causal_conv3d_tiled_k3_sm70_kernel<<<grid, 256, 0, st>>>(
        d_x, d_cache_t, d_weight, d_bias, d_y,
        C_in, C_out, T, H, W, kt, kh, kw,
        stride_t, stride_h, stride_w,
        pad_h, pad_w,
        actual_cache, zero_pad_t, T_cache,
        T_out, H_out, W_out);
  } else {
    const unsigned grid = static_cast<unsigned>((total_out + 255) / 256);
    causal_conv3d_general_sm70_kernel<<<grid, 256, 0, st>>>(
        d_x, d_cache_t, d_weight, d_bias, d_y,
        C_in, C_out, T, H, W, kt, kh, kw,
        stride_t, stride_h, stride_w,
        pad_h, pad_w,
        actual_cache, zero_pad_t, T_cache,
        T_out, H_out, W_out);
  }
}

void launch_sm70_vae_channel_rmsnorm_silu(
    const float* d_x, const float* d_gamma, float* d_y,
    int C, int spatial_t_h_w, bool apply_silu, void* cuda_stream) {
  if (C <= 0 || spatial_t_h_w <= 0) return;
  const unsigned grid = static_cast<unsigned>((spatial_t_h_w + 255) / 256);
  vae_channel_rmsnorm_silu_sm70_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(cuda_stream)>>>(
      d_x, d_gamma, d_y, C, spatial_t_h_w, apply_silu);
}

}  // namespace vxd::cuda_kern
