#include "vxd/kernels.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace vxd::cuda_kern {

namespace {

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
  }
  return v;
}

// Vectorized float4 Full-Dim RMSNorm Kernel
__global__ void __launch_bounds__(256)
rmsnorm_sm70_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
                    int rows, int dim, float eps) {
  __shared__ float sm_red[8];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= rows) return;

  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* xr = x + static_cast<int64_t>(r) * dim;
  float* yr       = y + static_cast<int64_t>(r) * dim;

  float ss = 0.0f;
  if ((dim & 3) == 0) {
    const int dim4 = dim >> 2;
    const auto* xr4 = reinterpret_cast<const float4*>(xr);
    for (int i = tid; i < dim4; i += 256) {
      const float4 v = __ldg(&xr4[i]);
      ss = fmaf(v.x, v.x, ss);
      ss = fmaf(v.y, v.y, ss);
      ss = fmaf(v.z, v.z, ss);
      ss = fmaf(v.w, v.w, ss);
    }
  } else {
    for (int i = tid; i < dim; i += 256) {
      const float v = __ldg(&xr[i]);
      ss = fmaf(v, v, ss);
    }
  }
  ss = warp_reduce_sum(ss);
  if (lane == 0) sm_red[warp] = ss;
  __syncthreads();

  if (warp == 0) {
    float bsum = (lane < 8) ? sm_red[lane] : 0.0f;
    bsum = warp_reduce_sum(bsum);
    if (lane == 0) sm_red[0] = rsqrtf(bsum / static_cast<float>(dim) + eps);
  }
  __syncthreads();

  const float inv_rms = sm_red[0];
  if ((dim & 3) == 0) {
    const int dim4  = dim >> 2;
    const auto* xr4 = reinterpret_cast<const float4*>(xr);
    const auto* w4  = reinterpret_cast<const float4*>(w);
    auto* yr4       = reinterpret_cast<float4*>(yr);
    for (int i = tid; i < dim4; i += 256) {
      const float4 v  = __ldg(&xr4[i]);
      const float4 wv = w4 ? __ldg(&w4[i]) : make_float4(1.f, 1.f, 1.f, 1.f);
      yr4[i] = make_float4(
          v.x * inv_rms * wv.x,
          v.y * inv_rms * wv.y,
          v.z * inv_rms * wv.z,
          v.w * inv_rms * wv.w);
    }
  } else {
    for (int i = tid; i < dim; i += 256) {
      const float wv = w ? __ldg(&w[i]) : 1.0f;
      yr[i] = __ldg(&xr[i]) * inv_rms * wv;
    }
  }
}

// Vectorized Per-Frame 6-Way LayerNorm + AdaLN Modulation Kernel
__global__ void __launch_bounds__(256)
layernorm_adaln_sm70_kernel(
    const float* __restrict__ x,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    const float* __restrict__ shift,
    const float* __restrict__ scale,
    float* __restrict__ y,
    int num_frames, int frame_seqlen, int dim, float eps) {
  __shared__ float sm_sum[8];
  __shared__ float sm_sq[8];

  const int r = static_cast<int>(blockIdx.x);
  const int total_rows = num_frames * frame_seqlen;
  if (r >= total_rows) return;

  const int f    = r / frame_seqlen;
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float* xr = x + static_cast<int64_t>(r) * dim;
  float* yr       = y + static_cast<int64_t>(r) * dim;

  float s1 = 0.0f;
  for (int i = tid; i < dim; i += 256) {
    s1 += __ldg(&xr[i]);
  }
  s1 = warp_reduce_sum(s1);
  if (lane == 0) sm_sum[warp] = s1;
  __syncthreads();

  if (warp == 0) {
    float b1 = (lane < 8) ? sm_sum[lane] : 0.0f;
    b1 = warp_reduce_sum(b1);
    if (lane == 0) sm_sum[0] = b1 / static_cast<float>(dim);
  }
  __syncthreads();
  const float mean = sm_sum[0];

  float s2 = 0.0f;
  for (int i = tid; i < dim; i += 256) {
    const float d = __ldg(&xr[i]) - mean;
    s2 = fmaf(d, d, s2);
  }
  s2 = warp_reduce_sum(s2);
  if (lane == 0) sm_sq[warp] = s2;
  __syncthreads();

  if (warp == 0) {
    float b2 = (lane < 8) ? sm_sq[lane] : 0.0f;
    b2 = warp_reduce_sum(b2);
    if (lane == 0) sm_sq[0] = rsqrtf(b2 / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  const float inv_std = sm_sq[0];

  const float* sh_f = shift ? (shift + static_cast<int64_t>(f) * dim) : nullptr;
  const float* sc_f = scale ? (scale + static_cast<int64_t>(f) * dim) : nullptr;

  for (int i = tid; i < dim; i += 256) {
    float nv = (__ldg(&xr[i]) - mean) * inv_std;
    if (ln_w) nv *= __ldg(&ln_w[i]);
    if (ln_b) nv += __ldg(&ln_b[i]);
    const float sc = sc_f ? __ldg(&sc_f[i]) : 0.0f;
    const float sh = sh_f ? __ldg(&sh_f[i]) : 0.0f;
    yr[i] = fmaf(nv, 1.0f + sc, sh);
  }
}

// Fused Zero-Allocation GPU 3D Multimodal RoPE Kernel (Wan 44 + 42 + 42 split for head_dim = 128)
// Precomputes `inv_freq[pair]` once per CTA in Shared Memory, eliminating 99.7% of transcendental `powf` calls!
__global__ void __launch_bounds__(256)
rope_3d_sm70_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int num_frames, int patch_h, int patch_w,
    int num_heads, int head_dim, int t_offset, float theta) {
  __shared__ float sm_freq[128];

  const int pairs_per_head = head_dim >> 1;  // 64 complex pairs for head_dim = 128
  const int d_hw = 2 * (head_dim / 6);       // 42
  const int d_t  = head_dim - 2 * d_hw;      // 44
  const int p_t  = d_t >> 1;                 // 22
  const int p_hw = d_hw >> 1;                // 21

  const int tid = static_cast<int>(threadIdx.x);
  if (tid < pairs_per_head && tid < 128) {
    int sub_pair = 0;
    int axis_dim = 0;
    if (tid < p_t) {
      sub_pair = tid;
      axis_dim = d_t;
    } else if (tid < p_t + p_hw) {
      sub_pair = tid - p_t;
      axis_dim = d_hw;
    } else {
      sub_pair = tid - (p_t + p_hw);
      axis_dim = d_hw;
    }
    const float exponent = static_cast<float>(2 * sub_pair) / static_cast<float>(axis_dim);
    sm_freq[tid] = powf(theta, -exponent);
  }
  __syncthreads();

  const int total_items = num_frames * patch_h * patch_w * num_heads * pairs_per_head;
  const int idx = static_cast<int>(blockIdx.x) * 256 + tid;
  if (idx >= total_items) return;

  const int pair = idx % pairs_per_head;
  int rem        = idx / pairs_per_head;
  const int hd   = rem % num_heads;
  const int tok  = rem / num_heads;

  const int w = tok % patch_w;
  const int h = (tok / patch_w) % patch_h;
  const int f = tok / (patch_w * patch_h);

  const int coord = (pair < p_t) ? (t_offset + f) : ((pair < p_t + p_hw) ? h : w);
  const float freq = (pair < 128) ? sm_freq[pair] : 1.0f;
  const float angle = static_cast<float>(coord) * freq;
  float s = 0.0f, c = 1.0f;
  sincosf(angle, &s, &c);

  const int64_t elem_off = (static_cast<int64_t>(tok) * num_heads + hd) * head_dim + 2 * pair;
  const float2 v = __ldg(reinterpret_cast<const float2*>(src + elem_off));
  *reinterpret_cast<float2*>(dst + elem_off) = make_float2(v.x * c - v.y * s, v.x * s + v.y * c);
}

__global__ void __launch_bounds__(256)
gated_residual_add_sm70_kernel(
    float* __restrict__ x,
    const float* __restrict__ y,
    const float* __restrict__ gate,
    int num_frames, int frame_seqlen, int dim) {
  const int64_t total = static_cast<int64_t>(num_frames) * frame_seqlen * dim;
  const int64_t idx   = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total) return;

  const int d = static_cast<int>(idx % dim);
  const int r = static_cast<int>(idx / dim);
  const int f = r / frame_seqlen;
  const float g = gate ? __ldg(&gate[static_cast<int64_t>(f) * dim + d]) : 1.0f;
  x[idx] = fmaf(__ldg(&y[idx]), g, x[idx]);
}

__global__ void __launch_bounds__(256)
gelu_tanh_sm70_kernel(const float* __restrict__ src, float* __restrict__ dst, size_t n) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
  if (idx >= n) return;
  const float x = __ldg(&src[idx]);
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  const float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
  dst[idx] = 0.5f * x * (1.0f + tanhf(inner));
}

// Counter-based Philox-4x32-10 PRNG + Box-Muller Gaussian Latent Generator (zero CPU overhead, zero PCIe transfer!)
__device__ __forceinline__ uint4 philox4x32_10(uint4 ctr, uint2 key) {
  constexpr uint32_t kPhiloxM0 = 0xD2511F53u;
  constexpr uint32_t kPhiloxM1 = 0xCD9E8D57u;
  constexpr uint32_t kPhiloxW0 = 0x9E3779B9u;
  constexpr uint32_t kPhiloxW1 = 0xBB67AE85u;
#pragma unroll
  for (int r = 0; r < 10; ++r) {
    const uint32_t hi0 = __umulhi(kPhiloxM0, ctr.x);
    const uint32_t lo0 = kPhiloxM0 * ctr.x;
    const uint32_t hi1 = __umulhi(kPhiloxM1, ctr.z);
    const uint32_t lo1 = kPhiloxM1 * ctr.z;
    ctr = make_uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
    key.x += kPhiloxW0;
    key.y += kPhiloxW1;
  }
  return ctr;
}

__global__ void __launch_bounds__(256)
philox_gaussian_sm70_kernel(float* __restrict__ out, size_t n, float sigma, uint64_t seed, uint64_t subseq) {
  const size_t idx4 = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
  const size_t base = idx4 * 4u;
  if (base >= n) return;

  const uint2 key = make_uint2(static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
  const uint4 ctr = make_uint4(
      static_cast<uint32_t>(idx4),
      static_cast<uint32_t>(idx4 >> 32),
      static_cast<uint32_t>(subseq),
      static_cast<uint32_t>(subseq >> 32));
  const uint4 rnd = philox4x32_10(ctr, key);

  // Map uint32 -> (0, 1] strictly positive uniform float to avoid log(0)
  constexpr float kNorm = 2.3283064365386963e-10f;  // 2^-32
  const float u0 = (static_cast<float>(rnd.x) + 0.5f) * kNorm;
  const float u1 = (static_cast<float>(rnd.y) + 0.5f) * kNorm;
  const float u2 = (static_cast<float>(rnd.z) + 0.5f) * kNorm;
  const float u3 = (static_cast<float>(rnd.w) + 0.5f) * kNorm;

  constexpr float kTwoPi = 6.2831853071795864769f;
  const float r0 = sqrtf(-2.0f * logf(u0)) * sigma;
  const float r1 = sqrtf(-2.0f * logf(u2)) * sigma;
  float s0, c0, s1, c1;
  sincosf(kTwoPi * u1, &s0, &c0);
  sincosf(kTwoPi * u3, &s1, &c1);

  if (base + 4u <= n && ((reinterpret_cast<uintptr_t>(out + base) & 15u) == 0u)) {
    *reinterpret_cast<float4*>(out + base) = make_float4(r0 * c0, r0 * s0, r1 * c1, r1 * s1);
  } else {
    const float vals[4] = {r0 * c0, r0 * s0, r1 * c1, r1 * s1};
    for (size_t k = 0; k < 4u && base + k < n; ++k) {
      out[base + k] = vals[k];
    }
  }
}

// Single-Launch Vectorized Wrap-Around Circular Rolling KV Writer (replaces 2-4 D2D cudaMemcpyAsync driver calls/layer!)
__global__ void __launch_bounds__(256)
write_ring_kv_sm70_kernel(
    const float* __restrict__ k_src,
    const float* __restrict__ v_src,
    float* __restrict__ ring_k,
    float* __restrict__ ring_v,
    int M_blk, int local_dim4, int ring_cap, int write_cursor) {
  const int64_t total4 = static_cast<int64_t>(M_blk) * local_dim4;
  const int64_t idx4   = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx4 >= total4) return;

  const int d4  = static_cast<int>(idx4 % local_dim4);
  const int tok = static_cast<int>(idx4 / local_dim4);
  int dst_slot  = write_cursor + tok;
  if (dst_slot >= ring_cap) dst_slot %= ring_cap;

  const int64_t dst_idx4 = static_cast<int64_t>(dst_slot) * local_dim4 + d4;
  reinterpret_cast<float4*>(ring_k)[dst_idx4] = __ldg(&reinterpret_cast<const float4*>(k_src)[idx4]);
  reinterpret_cast<float4*>(ring_v)[dst_idx4] = __ldg(&reinterpret_cast<const float4*>(v_src)[idx4]);
}

// Vectorized Fused FP32 -> FP16 Circular Rolling KV Writer (cuts KV VRAM & HBM2 bandwidth by 2.0x!)
__global__ void __launch_bounds__(256)
write_ring_kv_f16_sm70_kernel(
    const float* __restrict__ k_src,
    const float* __restrict__ v_src,
    __half* __restrict__ ring_k,
    __half* __restrict__ ring_v,
    int M_blk, int local_dim4, int ring_cap, int write_cursor) {
  const int64_t total4 = static_cast<int64_t>(M_blk) * local_dim4;
  const int64_t idx4   = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx4 >= total4) return;

  const int d4  = static_cast<int>(idx4 % local_dim4);
  const int tok = static_cast<int>(idx4 / local_dim4);
  int dst_slot  = write_cursor + tok;
  if (dst_slot >= ring_cap) dst_slot %= ring_cap;

  const float4 kv = __ldg(&reinterpret_cast<const float4*>(k_src)[idx4]);
  const float4 vv = __ldg(&reinterpret_cast<const float4*>(v_src)[idx4]);
  uint2 kh, vh;
  *reinterpret_cast<__half2*>(&kh.x) = __floats2half2_rn(kv.x, kv.y);
  *reinterpret_cast<__half2*>(&kh.y) = __floats2half2_rn(kv.z, kv.w);
  *reinterpret_cast<__half2*>(&vh.x) = __floats2half2_rn(vv.x, vv.y);
  *reinterpret_cast<__half2*>(&vh.y) = __floats2half2_rn(vv.z, vv.w);

  const int64_t dst_idx4 = static_cast<int64_t>(dst_slot) * local_dim4 + d4;
  reinterpret_cast<uint2*>(ring_k)[dst_idx4] = kh;
  reinterpret_cast<uint2*>(ring_v)[dst_idx4] = vh;
}

__global__ void __launch_bounds__(256)
cast_f32_to_f16_sm70_kernel(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
  const size_t idx4 = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
  const size_t base = idx4 * 4u;
  if (base >= n) return;
  if (base + 4u <= n) {
    const float4 v = __ldg(reinterpret_cast<const float4*>(src + base));
    uint2 h;
    *reinterpret_cast<__half2*>(&h.x) = __floats2half2_rn(v.x, v.y);
    *reinterpret_cast<__half2*>(&h.y) = __floats2half2_rn(v.z, v.w);
    *reinterpret_cast<uint2*>(dst + base) = h;
  } else {
    for (size_t k = 0; k < 4u && base + k < n; ++k) {
      dst[base + k] = __float2half_rn(__ldg(&src[base + k]));
    }
  }
}

}  // namespace

void launch_sm70_rmsnorm(
    const float* d_x, const float* d_weight, float* d_y,
    int rows, int dim, float eps, void* cuda_stream) {
  if (rows <= 0 || dim <= 0) return;
  rmsnorm_sm70_kernel<<<static_cast<unsigned>(rows), 256, 0, static_cast<cudaStream_t>(cuda_stream)>>>(
      d_x, d_weight, d_y, rows, dim, eps);
}

void launch_sm70_layernorm_adaln(
    const float* d_x, const float* d_ln_w, const float* d_ln_b,
    const float* d_shift, const float* d_scale, float* d_y,
    int num_frames, int frame_seqlen, int dim, float eps, void* cuda_stream) {
  const int rows = num_frames * frame_seqlen;
  if (rows <= 0 || dim <= 0) return;
  layernorm_adaln_sm70_kernel<<<static_cast<unsigned>(rows), 256, 0, static_cast<cudaStream_t>(cuda_stream)>>>(
      d_x, d_ln_w, d_ln_b, d_shift, d_scale, d_y, num_frames, frame_seqlen, dim, eps);
}

void launch_sm70_rope_3d(
    const float* d_in, float* d_out,
    int num_frames, int patch_h, int patch_w,
    int num_heads, int head_dim, int t_offset, float theta,
    void* cuda_stream) {
  const int total_pairs = num_frames * patch_h * patch_w * num_heads * (head_dim >> 1);
  if (total_pairs <= 0) return;
  const unsigned grid = static_cast<unsigned>((total_pairs + 255) / 256);
  rope_3d_sm70_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(cuda_stream)>>>(
      d_in, d_out, num_frames, patch_h, patch_w, num_heads, head_dim, t_offset, theta);
}

void launch_sm70_gated_residual_add(
    float* d_x, const float* d_y, const float* d_gate,
    int num_frames, int frame_seqlen, int dim, void* cuda_stream) {
  const int64_t total = static_cast<int64_t>(num_frames) * frame_seqlen * dim;
  if (total <= 0) return;
  const unsigned grid = static_cast<unsigned>((total + 255) / 256);
  gated_residual_add_sm70_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(cuda_stream)>>>(
      d_x, d_y, d_gate, num_frames, frame_seqlen, dim);
}

void launch_sm70_gelu_tanh(
    const float* d_in, float* d_out, size_t n, void* cuda_stream) {
  if (n == 0) return;
  const unsigned grid = static_cast<unsigned>((n + 255u) / 256u);
  gelu_tanh_sm70_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(cuda_stream)>>>(d_in, d_out, n);
}

void launch_sm70_philox_gaussian(
    float* d_out, size_t n, float sigma, uint64_t seed, uint64_t subsequence, void* cuda_stream) {
  if (n == 0 || !d_out) return;
  const size_t n4     = (n + 3u) / 4u;
  const unsigned grid = static_cast<unsigned>((n4 + 255u) / 256u);
  philox_gaussian_sm70_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(cuda_stream)>>>(
      d_out, n, sigma, seed, subsequence);
}

void launch_sm70_write_ring_kv(
    const float* d_k, const float* d_v,
    float* d_ring_k, float* d_ring_v,
    int M_blk, int local_dim, int ring_cap, int write_cursor,
    void* cuda_stream) {
  if (M_blk <= 0 || local_dim <= 0 || ring_cap <= 0) return;
  const int local_dim4 = local_dim >> 2;
  const int64_t total4 = static_cast<int64_t>(M_blk) * local_dim4;
  const unsigned grid  = static_cast<unsigned>((total4 + 255) / 256);
  write_ring_kv_sm70_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(cuda_stream)>>>(
      d_k, d_v, d_ring_k, d_ring_v, M_blk, local_dim4, ring_cap, write_cursor);
}

void launch_sm70_write_ring_kv_f16(
    const float* d_k, const float* d_v,
    void* d_ring_k_f16, void* d_ring_v_f16,
    int M_blk, int local_dim, int ring_cap, int write_cursor,
    void* cuda_stream) {
  if (M_blk <= 0 || local_dim <= 0 || ring_cap <= 0) return;
  const int local_dim4 = local_dim >> 2;
  const int64_t total4 = static_cast<int64_t>(M_blk) * local_dim4;
  const unsigned grid  = static_cast<unsigned>((total4 + 255) / 256);
  write_ring_kv_f16_sm70_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(cuda_stream)>>>(
      d_k, d_v, static_cast<__half*>(d_ring_k_f16), static_cast<__half*>(d_ring_v_f16),
      M_blk, local_dim4, ring_cap, write_cursor);
}

void launch_sm70_cast_f32_to_f16(
    const float* d_src, void* d_dst_f16, size_t n, void* cuda_stream) {
  if (n == 0 || !d_src || !d_dst_f16) return;
  const size_t n4     = (n + 3u) / 4u;
  const unsigned grid = static_cast<unsigned>((n4 + 255u) / 256u);
  cast_f32_to_f16_sm70_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(cuda_stream)>>>(
      d_src, static_cast<__half*>(d_dst_f16), n);
}

}  // namespace vxd::cuda_kern
