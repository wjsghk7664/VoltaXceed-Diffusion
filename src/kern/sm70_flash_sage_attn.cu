#include "vxd/kernels.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace vxd::cuda_kern {

namespace {

// Full Tensor-Core (`Q * K^T` AND `P * V`) `head_dim = 128` Tiled Dual-Segment Flash/SageAttention!
//   - Zero `torch.cat` allocation/copy across `[Permanent Sink KV + Circular Rolling Window KV]`
//   - Supports both `float` KV (`kcheck` gold baseline) and `__half` KV (2x lower VRAM & 2x lower HBM bandwidth!)
//   - Zero Shared-Memory bank conflicts via skew-padded `sm_k_h2[32][68]` and transposed `sm_vt_h2[128][20]`!

__device__ __forceinline__ float4 load_kv4_as_f32(const float* p) {
  return __ldg(reinterpret_cast<const float4*>(p));
}

__device__ __forceinline__ float4 load_kv4_as_f32(const __half* p) {
  const uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
  const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
  const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
  return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ float load_kv1_as_f32(const float* p) {
  return __ldg(p);
}

__device__ __forceinline__ float load_kv1_as_f32(const __half* p) {
  return __half2float(__ldg(p));
}

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
__device__ __forceinline__ void attn_mma_m8n8k4(
    float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
  const int lane = threadIdx.x & 31;
  const int q = (lane >> 2) & 3;
  const int rDa = (lane & 1) + 4 * (lane >> 4);
  const int rDb = rDa + 2;
  const int src_r0 = 4 * q + (rDa & 3) + 16 * (rDa >> 2);
  const int src_r1 = 4 * q + (rDb & 3) + 16 * (rDb >> 2);
  const uint32_t ar0_0 = __shfl_sync(0xFFFFFFFFu, a0, src_r0);
  const uint32_t ar0_1 = __shfl_sync(0xFFFFFFFFu, a1, src_r0);
  const uint32_t ar1_0 = __shfl_sync(0xFFFFFFFFu, a0, src_r1);
  const uint32_t ar1_1 = __shfl_sync(0xFFFFFFFFu, a1, src_r1);
  const float2 fa0_0 = __half22float2(*reinterpret_cast<const __half2*>(&ar0_0));
  const float2 fa0_1 = __half22float2(*reinterpret_cast<const __half2*>(&ar0_1));
  const float2 fa1_0 = __half22float2(*reinterpret_cast<const __half2*>(&ar1_0));
  const float2 fa1_1 = __half22float2(*reinterpret_cast<const __half2*>(&ar1_1));
#pragma unroll
  for (int ci = 0; ci < 4; ++ci) {
    const int cD = (lane & 2) + (ci & 1) + 4 * (ci >> 1);
    const int src_c = 4 * q + (cD & 3) + 16 * (cD >> 2);
    const uint32_t bc0 = __shfl_sync(0xFFFFFFFFu, b0, src_c);
    const uint32_t bc1 = __shfl_sync(0xFFFFFFFFu, b1, src_c);
    const float2 fb0 = __half22float2(*reinterpret_cast<const __half2*>(&bc0));
    const float2 fb1 = __half22float2(*reinterpret_cast<const __half2*>(&bc1));
    const int idx0 = (ci & 1) + ((ci & 2) << 1);
    const int idx1 = idx0 + 2;
    d[idx0] += fa0_0.x * fb0.x + fa0_0.y * fb0.y + fa0_1.x * fb1.x + fa0_1.y * fb1.y;
    d[idx1] += fa1_0.x * fb0.x + fa1_0.y * fb0.y + fa1_1.x * fb1.x + fa1_1.y * fb1.y;
  }
#endif
}
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void attn_mma_m16n8k16(
    float (&d)[4],
    uint32_t ra0, uint32_t ra1, uint32_t ra2, uint32_t ra3,
    uint32_t rb0, uint32_t rb1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(ra0), "r"(ra1), "r"(ra2), "r"(ra3), "r"(rb0), "r"(rb1));
}
#endif

template <typename KVT>
__global__ void __launch_bounds__(256)
compute_k_mean_dual_kernel(
    const KVT* __restrict__ sink_k, int Lsink,
    const KVT* __restrict__ ring_k, int ring_valid,
    int H, float* __restrict__ k_mean) {
  __shared__ double sm_part[8][32];

  const int h     = static_cast<int>(blockIdx.x);
  const int d_grp = static_cast<int>(blockIdx.y);
  const int warp  = threadIdx.x >> 5;
  const int lane  = threadIdx.x & 31;
  const int d     = d_grp * 32 + lane;
  if (h >= H || d >= 128) return;

  const int total = Lsink + ring_valid;
  if (total <= 0) {
    if (warp == 0) k_mean[h * 128 + d] = 0.0f;
    return;
  }

  double sum = 0.0;
  for (int i = warp; i < Lsink; i += 8) {
    sum += static_cast<double>(load_kv1_as_f32(&sink_k[(static_cast<int64_t>(i) * H + h) * 128 + d]));
  }
  for (int i = warp; i < ring_valid; i += 8) {
    sum += static_cast<double>(load_kv1_as_f32(&ring_k[(static_cast<int64_t>(i) * H + h) * 128 + d]));
  }
  sm_part[warp][lane] = sum;
  __syncthreads();

  if (warp == 0) {
    double acc = sm_part[0][lane] + sm_part[1][lane] + sm_part[2][lane] + sm_part[3][lane] +
                 sm_part[4][lane] + sm_part[5][lane] + sm_part[6][lane] + sm_part[7][lane];
    k_mean[h * 128 + d] = static_cast<float>(acc / static_cast<double>(total));
  }
}

template <typename KVT>
__global__ void __launch_bounds__(128, 2)
sm70_dual_flash_sage_attn_kernel(
    const float* __restrict__ q_in,
    const KVT* __restrict__ sink_k,
    const KVT* __restrict__ sink_v,
    int Lsink,
    const KVT* __restrict__ ring_k,
    const KVT* __restrict__ ring_v,
    int ring_valid,
    const float* __restrict__ k_mean,
    float* __restrict__ out,
    int Lq, int H) {
  constexpr int kBQ = 32;  // 4 warps x 8 queries/warp
  constexpr int kBK = 32;  // 32 keys per tile

  __shared__ float    sm_km[128];
  __shared__ uint32_t sm_k_h2[32][68];      // Linear skew-padded K [32 keys x 64 half2s] -> 8.7 KB (0 bank conflicts!)
  __shared__ float    sm_k_inv[32];
  __shared__ float    sm_scores[4][8][32];  // 4.0 KB

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  // Transposed FP16 V^T [128 dims x 16 half2-keys, stride 20 (`gcd(5,8)=1` -> 0 bank conflicts!)] for Tensor-Core P * V!
  __shared__ uint32_t sm_vt_h2[128][20];    // 10.24 KB
  __shared__ uint32_t sm_p_h2[4][8][20];    // 2.56 KB
  __shared__ float    sm_v_max_w[4];
  __shared__ float    sm_v_sc;
  __shared__ float    sm_v_inv;
#else
  __shared__ float    sm_v[kBK][136];       // Skew-padded by 8 floats -> 0 `LDS.128` bank conflicts on Volta sm_70!
#endif

  const int tid  = threadIdx.x;
  const int warp = tid >> 5;   // 0..3
  const int lane = tid & 31;   // 0..31

  const int h        = static_cast<int>(blockIdx.y);
  const int q_cta    = static_cast<int>(blockIdx.x) * kBQ;
  const int q_warp   = q_cta + warp * 8;
  const int total_kv = Lsink + ring_valid;
  if (h >= H || q_cta >= Lq || total_kv <= 0) return;

  if (tid < 128) {
    sm_km[tid] = k_mean ? __ldg(&k_mean[h * 128 + tid]) : 0.0f;
  }
  __syncthreads();

  constexpr float softmax_scale = 0.08838834764831845f;  // 1 / sqrt(128)

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const int gid  = lane >> 2;  // 0..7
  const int tid4 = lane & 3;   // 0..3

  // 1. Load this warp's 8 queries [8, 128] directly into Ampere+ `m16n8k16` A-fragments `q_ra0[8], q_ra2[8]`!
  //    Using `sm_k_h2` temporarily as scratch for zero-shuffle query staging before KV loop begins!
  uint32_t q_ra0[8], q_ra2[8];
  float q_inv_gid = 0.0f;
  {
    // 32 lanes = 4 threads per query (`q_sub = lane >> 3` in 0..3? Even better: loop `rq = 0..7`, all 32 lanes load 1 query coalesced!)
    for (int rq = 0; rq < 8; ++rq) {
      const int qi = q_warp + rq;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (qi < Lq) {
        v = __ldg(reinterpret_cast<const float4*>(q_in + (static_cast<int64_t>(qi) * H + h) * 128 + lane * 4));
      }
      float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
      #pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, mask));
      }
      int e = 0;
      if (mx > 0.0f && isfinite(mx)) e = min(100, max(-110, 9 - ilogbf(mx)));
      const float sc  = (mx > 0.0f && isfinite(mx)) ? ldexpf(1.0f, e) : 0.0f;
      const float inv = (mx > 0.0f && isfinite(mx)) ? ldexpf(1.0f, -e) : 0.0f;

      uint32_t h01, h23;
      *reinterpret_cast<__half2*>(&h01) = __floats2half2_rn(v.x * sc, v.y * sc);
      *reinterpret_cast<__half2*>(&h23) = __floats2half2_rn(v.z * sc, v.w * sc);
      *reinterpret_cast<uint2*>(&sm_k_h2[warp * 8 + rq][2 * lane]) = make_uint2(h01, h23);
      if (lane == 0) sm_k_inv[warp * 8 + rq] = inv;
    }
    __syncwarp();

    q_inv_gid = sm_k_inv[warp * 8 + gid] * softmax_scale;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      q_ra0[ks] = sm_k_h2[warp * 8 + gid][ks * 8 + tid4];
      q_ra2[ks] = sm_k_h2[warp * 8 + gid][ks * 8 + 4 + tid4];
    }
  }
  __syncthreads();

  // `o_acc[16][2]` holds `[query = gid in 0..7, dim = dn*8 + 2*tid4 + {0,1}]` (32 floats/lane, exact Tensor-Core D layout!)
  float o_acc[16][2];
  #pragma unroll
  for (int dn = 0; dn < 16; ++dn) {
    o_acc[dn][0] = 0.0f;
    o_acc[dn][1] = 0.0f;
  }
  float m_gid = -1e30f;
  float l_gid = 0.0f;

  // 2. Main Dual-Segment Online-Softmax Loop (100% Hardware Tensor-Core `Q * K^T` AND `P * V`!)
  for (int kv_base = 0; kv_base < total_kv; kv_base += kBK) {
    // 2A. Coalesced 128-thread load of `32` keys into `sm_k_h2[32][68]` (each warp loads 8 keys, 32 lanes = 128 dims coalesced!)
    for (int rk = warp; rk < kBK; rk += 4) {
      const int g_ki = kv_base + rk;
      float4 kv = make_float4(0.f, 0.f, 0.f, 0.f);
      if (g_ki < total_kv) {
        const KVT* kp = (g_ki < Lsink)
            ? (sink_k + (static_cast<int64_t>(g_ki) * H + h) * 128 + lane * 4)
            : (ring_k + (static_cast<int64_t>(g_ki - Lsink) * H + h) * 128 + lane * 4);
        const float4 raw = load_kv4_as_f32(kp);
        const float4 km  = *reinterpret_cast<const float4*>(&sm_km[lane * 4]);
        kv = make_float4(raw.x - km.x, raw.y - km.y, raw.z - km.z, raw.w - km.w);
      }
      float mx = fmaxf(fmaxf(fabsf(kv.x), fabsf(kv.y)), fmaxf(fabsf(kv.z), fabsf(kv.w)));
      #pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, mask));
      }
      int e = 0;
      if (mx > 0.0f && isfinite(mx)) e = min(100, max(-110, 9 - ilogbf(mx)));
      const float sc  = (mx > 0.0f && isfinite(mx)) ? ldexpf(1.0f, e) : 0.0f;
      const float inv = (mx > 0.0f && isfinite(mx)) ? ldexpf(1.0f, -e) : 0.0f;

      uint32_t h01, h23;
      *reinterpret_cast<__half2*>(&h01) = __floats2half2_rn(kv.x * sc, kv.y * sc);
      *reinterpret_cast<__half2*>(&h23) = __floats2half2_rn(kv.z * sc, kv.w * sc);
      *reinterpret_cast<uint2*>(&sm_k_h2[rk][2 * lane]) = make_uint2(h01, h23);
      if (lane == 0) sm_k_inv[rk] = inv;
    }

    // Load `32` values into registers (`8` values per warp, 4 dims per lane), find tile-wide max for overflow-free FP16 V^T!
    float4 v_reg[8];
    float v_mx = 0.0f;
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
      const int vk   = warp * 8 + step;
      const int g_ki = kv_base + vk;
      float4 vv = make_float4(0.f, 0.f, 0.f, 0.f);
      if (g_ki < total_kv) {
        const KVT* vp = (g_ki < Lsink)
            ? (sink_v + (static_cast<int64_t>(g_ki) * H + h) * 128 + lane * 4)
            : (ring_v + (static_cast<int64_t>(g_ki - Lsink) * H + h) * 128 + lane * 4);
        vv = load_kv4_as_f32(vp);
      }
      v_reg[step] = vv;
      v_mx = fmaxf(v_mx, fmaxf(fmaxf(fabsf(vv.x), fabsf(vv.y)), fmaxf(fabsf(vv.z), fabsf(vv.w))));
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      v_mx = fmaxf(v_mx, __shfl_xor_sync(0xFFFFFFFFu, v_mx, mask));
    }
    if (lane == 0) sm_v_max_w[warp] = v_mx;
    __syncthreads();

    if (tid == 0) {
      const float g_mx = fmaxf(fmaxf(sm_v_max_w[0], sm_v_max_w[1]), fmaxf(sm_v_max_w[2], sm_v_max_w[3]));
      int ev = 0;
      if (g_mx > 0.0f && isfinite(g_mx)) ev = min(100, max(-110, 8 - ilogbf(g_mx)));
      sm_v_sc  = (g_mx > 0.0f && isfinite(g_mx)) ? ldexpf(1.0f, ev) : 0.0f;
      sm_v_inv = (g_mx > 0.0f && isfinite(g_mx)) ? ldexpf(1.0f, -ev) : 0.0f;
    }
    __syncthreads();

    // Write transposed FP16 `sm_vt_h2[128][20]` (`4` pairs of keys `2*p, 2*p+1` per warp -> `kp_idx = warp*4 + p`)
    const float v_sc = sm_v_sc;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int kp_idx   = warp * 4 + p;  // 0..15
      const float4& va   = v_reg[2 * p + 0];
      const float4& vb   = v_reg[2 * p + 1];
      const int d_base   = lane * 4;
      *reinterpret_cast<__half2*>(&sm_vt_h2[d_base + 0][kp_idx]) = __floats2half2_rn(va.x * v_sc, vb.x * v_sc);
      *reinterpret_cast<__half2*>(&sm_vt_h2[d_base + 1][kp_idx]) = __floats2half2_rn(va.y * v_sc, vb.y * v_sc);
      *reinterpret_cast<__half2*>(&sm_vt_h2[d_base + 2][kp_idx]) = __floats2half2_rn(va.z * v_sc, vb.z * v_sc);
      *reinterpret_cast<__half2*>(&sm_vt_h2[d_base + 3][kp_idx]) = __floats2half2_rn(va.w * v_sc, vb.w * v_sc);
    }
    __syncthreads();

    // 2B. Zero-Bank-Conflict Hardware Tensor-Core `Q * K^T` (`8 queries x 32 keys` = 4 x `m16n8k16` tiles!)
    #pragma unroll
    for (int sk = 0; sk < 4; ++sk) {
      float sub_d[4] = {0.f, 0.f, 0.f, 0.f};
      const int k_row = sk * 8 + gid;
      #pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const uint32_t kb0 = sm_k_h2[k_row][ks * 8 + tid4];
        const uint32_t kb1 = sm_k_h2[k_row][ks * 8 + 4 + tid4];
        attn_mma_m16n8k16(sub_d, q_ra0[ks], 0u, q_ra2[ks], 0u, kb0, kb1);
      }
      const int kc0 = 2 * tid4 + 0;
      const int kc1 = 2 * tid4 + 1;
      const int gk0 = kv_base + sk * 8 + kc0;
      const int gk1 = kv_base + sk * 8 + kc1;
      sm_scores[warp][gid][sk * 8 + kc0] = (gk0 < total_kv) ? (sub_d[0] * q_inv_gid * sm_k_inv[sk * 8 + kc0]) : -1e30f;
      sm_scores[warp][gid][sk * 8 + kc1] = (gk1 < total_kv) ? (sub_d[1] * q_inv_gid * sm_k_inv[sk * 8 + kc1]) : -1e30f;
    }
    __syncwarp();

    // 2C. Warp-Parallel FP32 Online Softmax -> Pack `P * 1024.0f` into `sm_p_h2[warp][8][20]`
    const int valid_k = min(kBK, total_kv - kv_base);
    float tile_max_gid = m_gid;
    float p_sum_gid    = 0.0f;
    #pragma unroll
    for (int rq = 0; rq < 8; ++rq) {
      const float s_ln = (lane < valid_k) ? sm_scores[warp][rq][lane] : -1e30f;
      float rmax = s_ln;
      #pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, mask));
      }
      const float prev_m = __shfl_sync(0xFFFFFFFFu, m_gid, rq * 4);
      const float tmax   = fmaxf(prev_m, rmax);
      const float p_ln   = (lane < valid_k) ? expf(s_ln - tmax) : 0.0f;

      // Pair adjacent lanes `(2*k, 2*k+1)` into `half2` scaled by `2^10 = 1024.0f` (zero FP16 subnormal loss!)
      const float p_mate = __shfl_down_sync(0xFFFFFFFFu, p_ln, 1);
      if ((lane & 1) == 0) {
        uint32_t ph2;
        *reinterpret_cast<__half2*>(&ph2) = __floats2half2_rn(p_ln * 1024.0f, p_mate * 1024.0f);
        sm_p_h2[warp][rq][lane >> 1] = ph2;
      }

      float psum = p_ln;
      #pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        psum += __shfl_xor_sync(0xFFFFFFFFu, psum, mask);
      }
      if (gid == rq) {
        tile_max_gid = tmax;
        p_sum_gid    = psum;
      }
    }
    __syncwarp();

    const float alpha = (m_gid > -1e29f) ? expf(m_gid - tile_max_gid) : 0.0f;
    l_gid = l_gid * alpha + p_sum_gid;
    m_gid = tile_max_gid;
    #pragma unroll
    for (int dn = 0; dn < 16; ++dn) {
      o_acc[dn][0] *= alpha;
      o_acc[dn][1] *= alpha;
    }

    // 2D. Zero-Bank-Conflict Hardware Tensor-Core `P * V` (`[8 queries x 32 keys] * [32 keys x 128 dims]`)!
    const uint32_t pra0_0 = sm_p_h2[warp][gid][0 + tid4];
    const uint32_t pra2_0 = sm_p_h2[warp][gid][4 + tid4];
    const uint32_t pra0_1 = sm_p_h2[warp][gid][8 + tid4];
    const uint32_t pra2_1 = sm_p_h2[warp][gid][12 + tid4];
    const float inv_pv    = sm_v_inv * (1.0f / 1024.0f);

    #pragma unroll
    for (int dn = 0; dn < 16; ++dn) {
      float pv_sub[4] = {0.f, 0.f, 0.f, 0.f};
      const int d_row = dn * 8 + gid;
      attn_mma_m16n8k16(pv_sub, pra0_0, 0u, pra2_0, 0u, sm_vt_h2[d_row][0 + tid4], sm_vt_h2[d_row][4 + tid4]);
      attn_mma_m16n8k16(pv_sub, pra0_1, 0u, pra2_1, 0u, sm_vt_h2[d_row][8 + tid4], sm_vt_h2[d_row][12 + tid4]);
      o_acc[dn][0] = fmaf(pv_sub[0], inv_pv, o_acc[dn][0]);
      o_acc[dn][1] = fmaf(pv_sub[1], inv_pv, o_acc[dn][1]);
    }
    __syncthreads();
  }

  // 3. Final normalization & coalesced `float2` global write
  const int qi = q_warp + gid;
  if (qi < Lq) {
    const float inv_l = (l_gid > 0.0f) ? (1.0f / l_gid) : 0.0f;
    float* dst_row = out + (static_cast<int64_t>(qi) * H + h) * 128;
    #pragma unroll
    for (int dn = 0; dn < 16; ++dn) {
      *reinterpret_cast<float2*>(&dst_row[dn * 8 + 2 * tid4]) =
          make_float2(o_acc[dn][0] * inv_l, o_acc[dn][1] * inv_l);
    }
  }

#else
  // Native Volta sm_70 Hardware Quadpair `mma.sync.aligned.m8n8k4` Path (with skew-padded `sm_k_h2` & `sm_v[32][136]`)
  const int qp    = (lane >> 2) & 3;
  const int row_j = (lane & 3) + 4 * (lane >> 4);
  const int rDa   = (lane & 1) + 4 * (lane >> 4);
  const int rDb   = rDa + 2;
  const int cCol0 = (lane & 2);

  uint32_t qa0[8], qa1[8];
  float q_inv_a = 0.0f, q_inv_b = 0.0f;
  {
    for (int rq = 0; rq < 8; ++rq) {
      const int qi = q_warp + rq;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (qi < Lq) {
        v = __ldg(reinterpret_cast<const float4*>(q_in + (static_cast<int64_t>(qi) * H + h) * 128 + lane * 4));
      }
      float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
      #pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, mask));
      int e = 0;
      if (mx > 0.0f && isfinite(mx)) e = min(100, max(-110, 9 - ilogbf(mx)));
      const float sc  = (mx > 0.0f && isfinite(mx)) ? ldexpf(1.0f, e) : 0.0f;
      const float inv = (mx > 0.0f && isfinite(mx)) ? ldexpf(1.0f, -e) : 0.0f;
      uint32_t h01, h23;
      *reinterpret_cast<__half2*>(&h01) = __floats2half2_rn(v.x * sc, v.y * sc);
      *reinterpret_cast<__half2*>(&h23) = __floats2half2_rn(v.z * sc, v.w * sc);
      *reinterpret_cast<uint2*>(&sm_k_h2[warp * 8 + rq][2 * lane]) = make_uint2(h01, h23);
      if (lane == 0) sm_k_inv[warp * 8 + rq] = inv;
    }
    __syncwarp();
    q_inv_a = sm_k_inv[warp * 8 + rDa] * softmax_scale;
    q_inv_b = sm_k_inv[warp * 8 + rDb] * softmax_scale;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      const int c2 = ((w >> 2) << 5) + (qp << 3) + ((w & 3) << 1);
      const uint2 qv = *reinterpret_cast<const uint2*>(&sm_k_h2[warp * 8 + row_j][c2]);
      qa0[w] = qv.x;
      qa1[w] = qv.y;
    }
  }
  __syncthreads();

  float o_acc[8][4];
  float m_i[8], l_i[8];
  #pragma unroll
  for (int rq = 0; rq < 8; ++rq) {
    m_i[rq] = -1e30f;
    l_i[rq] = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) o_acc[rq][c] = 0.0f;
  }

  for (int kv_base = 0; kv_base < total_kv; kv_base += kBK) {
    for (int rk = warp; rk < kBK; rk += 4) {
      const int g_ki = kv_base + rk;
      float4 kv = make_float4(0.f, 0.f, 0.f, 0.f);
      float4 vv = make_float4(0.f, 0.f, 0.f, 0.f);
      if (g_ki < total_kv) {
        const KVT* kp = (g_ki < Lsink)
            ? (sink_k + (static_cast<int64_t>(g_ki) * H + h) * 128 + lane * 4)
            : (ring_k + (static_cast<int64_t>(g_ki - Lsink) * H + h) * 128 + lane * 4);
        const KVT* vp = (g_ki < Lsink)
            ? (sink_v + (static_cast<int64_t>(g_ki) * H + h) * 128 + lane * 4)
            : (ring_v + (static_cast<int64_t>(g_ki - Lsink) * H + h) * 128 + lane * 4);
        const float4 raw = load_kv4_as_f32(kp);
        const float4 km  = *reinterpret_cast<const float4*>(&sm_km[lane * 4]);
        kv = make_float4(raw.x - km.x, raw.y - km.y, raw.z - km.z, raw.w - km.w);
        vv = load_kv4_as_f32(vp);
      }
      *reinterpret_cast<float4*>(&sm_v[rk][lane * 4]) = vv;

      float mx = fmaxf(fmaxf(fabsf(kv.x), fabsf(kv.y)), fmaxf(fabsf(kv.z), fabsf(kv.w)));
      #pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, mask));
      int e = 0;
      if (mx > 0.0f && isfinite(mx)) e = min(100, max(-110, 9 - ilogbf(mx)));
      const float sc  = (mx > 0.0f && isfinite(mx)) ? ldexpf(1.0f, e) : 0.0f;
      const float inv = (mx > 0.0f && isfinite(mx)) ? ldexpf(1.0f, -e) : 0.0f;
      uint32_t h01, h23;
      *reinterpret_cast<__half2*>(&h01) = __floats2half2_rn(kv.x * sc, kv.y * sc);
      *reinterpret_cast<__half2*>(&h23) = __floats2half2_rn(kv.z * sc, kv.w * sc);
      *reinterpret_cast<uint2*>(&sm_k_h2[rk][2 * lane]) = make_uint2(h01, h23);
      if (lane == 0) sm_k_inv[rk] = inv;
    }
    __syncthreads();

    #pragma unroll
    for (int sk = 0; sk < 4; ++sk) {
      float sub_s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      #pragma unroll
      for (int w = 0; w < 8; ++w) {
        const int c2 = ((w >> 2) << 5) + (qp << 3) + ((w & 3) << 1);
        const uint2 kb = *reinterpret_cast<const uint2*>(&sm_k_h2[sk * 8 + row_j][c2]);
        attn_mma_m8n8k4(sub_s, qa0[w], qa1[w], kb.x, kb.y);
      }
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        sub_s[i] += __shfl_xor_sync(0xFFFFFFFFu, sub_s[i], 4);
        sub_s[i] += __shfl_xor_sync(0xFFFFFFFFu, sub_s[i], 8);
      }
      if (qp == 0) {
        const float kscs[8] = {
            sm_k_inv[sk * 8 + cCol0 + 0], sm_k_inv[sk * 8 + cCol0 + 1],
            sm_k_inv[sk * 8 + cCol0 + 0], sm_k_inv[sk * 8 + cCol0 + 1],
            sm_k_inv[sk * 8 + cCol0 + 4], sm_k_inv[sk * 8 + cCol0 + 5],
            sm_k_inv[sk * 8 + cCol0 + 4], sm_k_inv[sk * 8 + cCol0 + 5]};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int cD = (lane & 2) + (i & 1) + 4 * (i >> 2);
          const int rD = (i & 2) ? rDb : rDa;
          const float qsc = (i & 2) ? q_inv_b : q_inv_a;
          const int g_ki = kv_base + sk * 8 + cD;
          sm_scores[warp][rD][sk * 8 + cD] = (g_ki < total_kv) ? (sub_s[i] * qsc * kscs[i]) : -1e30f;
        }
      }
    }
    __syncwarp();

    const int valid_k = min(kBK, total_kv - kv_base);
    #pragma unroll
    for (int rq = 0; rq < 8; ++rq) {
      if (q_warp + rq < Lq) {
        const float s_lane = (lane < valid_k) ? sm_scores[warp][rq][lane] : -1e30f;
        float row_max = s_lane;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, mask));
        const float tile_max = fmaxf(m_i[rq], row_max);
        const float alpha    = (m_i[rq] > -1e29f) ? expf(m_i[rq] - tile_max) : 0.0f;
        const float p_lane   = (lane < valid_k) ? expf(s_lane - tile_max) : 0.0f;
        sm_scores[warp][rq][lane] = p_lane;
        __syncwarp();

        float p_sum = p_lane;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) p_sum += __shfl_xor_sync(0xFFFFFFFFu, p_sum, mask);
        const float new_l = l_i[rq] * alpha + p_sum;

        o_acc[rq][0] *= alpha;
        o_acc[rq][1] *= alpha;
        o_acc[rq][2] *= alpha;
        o_acc[rq][3] *= alpha;

        for (int kk = 0; kk < valid_k; ++kk) {
          const float p   = sm_scores[warp][rq][kk];
          const float4 vv = *reinterpret_cast<const float4*>(&sm_v[kk][lane * 4]);
          o_acc[rq][0] = fmaf(p, vv.x, o_acc[rq][0]);
          o_acc[rq][1] = fmaf(p, vv.y, o_acc[rq][1]);
          o_acc[rq][2] = fmaf(p, vv.z, o_acc[rq][2]);
          o_acc[rq][3] = fmaf(p, vv.w, o_acc[rq][3]);
        }
        __syncwarp();

        m_i[rq] = tile_max;
        l_i[rq] = new_l;
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int rq = 0; rq < 8; ++rq) {
    const int qi = q_warp + rq;
    if (qi < Lq) {
      const float inv_l = (l_i[rq] > 0.0f) ? (1.0f / l_i[rq]) : 0.0f;
      float* dst = out + (static_cast<int64_t>(qi) * H + h) * 128 + lane * 4;
      *reinterpret_cast<float4*>(dst) = make_float4(
          o_acc[rq][0] * inv_l,
          o_acc[rq][1] * inv_l,
          o_acc[rq][2] * inv_l,
          o_acc[rq][3] * inv_l);
    }
  }
#endif
}

struct KMeanPool {
  float* ptr = nullptr;
  int cap_h  = 0;
  int dev_id = -1;

  float* ensure(int H) {
    int cur = 0;
    cudaGetDevice(&cur);
    if (cur != dev_id || H > cap_h) {
      if (ptr) cudaFree(ptr);
      cap_h  = std::max(H, 64);
      dev_id = cur;
      cudaMalloc(&ptr, static_cast<size_t>(cap_h) * 128u * sizeof(float));
    }
    return ptr;
  }
};

thread_local KMeanPool tls_kmean_pool;

template <typename KVT>
void launch_dual_attn_impl(
    const float* d_q,
    const KVT* d_sink_k,
    const KVT* d_sink_v,
    int Lsink,
    const KVT* d_ring_k,
    const KVT* d_ring_v,
    int ring_valid,
    float* d_out,
    int Lq, int H,
    bool enable_k_smoothing,
    void* cuda_stream) {
  if (Lq <= 0 || H <= 0 || (Lsink + ring_valid) <= 0) return;
  auto st = static_cast<cudaStream_t>(cuda_stream);

  float* d_kmean = nullptr;
  if (enable_k_smoothing) {
    d_kmean = tls_kmean_pool.ensure(H);
    const dim3 km_grid(static_cast<unsigned>(H), 4u, 1u);
    compute_k_mean_dual_kernel<KVT><<<km_grid, 256, 0, st>>>(
        d_sink_k, Lsink, d_ring_k, ring_valid, H, d_kmean);
  }

  const dim3 grid(static_cast<unsigned>((Lq + 31) / 32), static_cast<unsigned>(H), 1u);
  sm70_dual_flash_sage_attn_kernel<KVT><<<grid, 128, 0, st>>>(
      d_q, d_sink_k, d_sink_v, Lsink, d_ring_k, d_ring_v, ring_valid, d_kmean, d_out, Lq, H);
}

}  // namespace

void launch_sm70_dual_flash_sage_attn(
    const float* d_q,
    const float* d_sink_k,
    const float* d_sink_v,
    int Lsink,
    const float* d_ring_k,
    const float* d_ring_v,
    int ring_valid,
    float* d_out,
    int Lq, int H,
    bool enable_k_smoothing,
    void* cuda_stream) {
  launch_dual_attn_impl<float>(
      d_q, d_sink_k, d_sink_v, Lsink, d_ring_k, d_ring_v, ring_valid, d_out, Lq, H, enable_k_smoothing, cuda_stream);
}

void launch_sm70_dual_flash_sage_attn_f16kv(
    const float* d_q,
    const void* d_sink_k_f16,
    const void* d_sink_v_f16,
    int Lsink,
    const void* d_ring_k_f16,
    const void* d_ring_v_f16,
    int ring_valid,
    float* d_out,
    int Lq, int H,
    bool enable_k_smoothing,
    void* cuda_stream) {
  launch_dual_attn_impl<__half>(
      d_q,
      static_cast<const __half*>(d_sink_k_f16),
      static_cast<const __half*>(d_sink_v_f16),
      Lsink,
      static_cast<const __half*>(d_ring_k_f16),
      static_cast<const __half*>(d_ring_v_f16),
      ring_valid,
      d_out, Lq, H, enable_k_smoothing, cuda_stream);
}

}  // namespace vxd::cuda_kern
