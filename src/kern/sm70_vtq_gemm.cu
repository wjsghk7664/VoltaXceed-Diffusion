#include "vxd/kernels.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace vxd::cuda_kern {

namespace {

// Linear 128-element Pre-Rotated, Power-of-Two Exponent-Scaled FP16 Activation Block:
//   - `h2[0..63]` holds 128 contiguous FP16 values (`64 x half2 = 16 x uint4`, 100% coalesced!).
//   - `inv_scale = 2^-e` restores exact dynamic range after Tensor-Core accumulation, eliminating
//     both BF16 (> 65,504) FP16 overflow and Volta/Ampere subnormal underflow!
struct alignas(16) VtqFp16Act128 {
  float    inv_scale;
  uint32_t pad[3];
  uint32_t h2[64];  // 64 x half2 = 256 bytes (16 x uint4)
};
static_assert(sizeof(VtqFp16Act128) == 272, "VtqFp16Act128 layout check");

__device__ __forceinline__ float fast_gelu_tanh(float x) {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  const float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
  return 0.5f * x * (1.0f + tanhf(inner));
}

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
// Native Volta sm_70 mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 (with Turing sm_75 fallback)
__device__ __forceinline__ void sm70_mma_m8n8k4(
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
// Native Ampere/Ada/Hopper/Blackwell Tensor-Core PTX (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`)
__device__ __forceinline__ void sm80_mma_m16n8k16(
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

// Step 1: Prepare M x K FP32 activations into rotated/unrotated power-of-two scaled linear FP16 blocks,
// optionally fusing GELU-tanh in registers to eliminate FFN intermediate HBM2 read/write traffic!
template <bool APPLY_R64_ROT, bool FUSE_GELU_TANH>
__global__ void __launch_bounds__(256)
prep_act128_qp_kernel(const float* __restrict__ x, int M, int K, VtqFp16Act128* __restrict__ dst) {
  const int nb  = K >> 7;
  const int idx = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (idx >= M * nb) return;

  const int m    = idx / nb;
  const int b    = idx - m * nb;
  const int lane = threadIdx.x & 31;

  const float4 xv = __ldg(reinterpret_cast<const float4*>(
      x + static_cast<int64_t>(m) * K + static_cast<int64_t>(b) * 128 + lane * 4));
  float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;

  if constexpr (FUSE_GELU_TANH) {
    v0 = fast_gelu_tanh(v0);
    v1 = fast_gelu_tanh(v1);
    v2 = fast_gelu_tanh(v2);
    v3 = fast_gelu_tanh(v3);
  }

  if constexpr (APPLY_R64_ROT) {
    vx::quant::vtq::rot128_2x64_in_reg(v0, v1, v2, v3, lane);
  }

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

  VtqFp16Act128* out = dst + idx;
  *reinterpret_cast<uint2*>(&out->h2[2 * lane]) = make_uint2(b0, b1);
  if (lane == 0) {
    out->inv_scale = inv_sc;
  }
}

// Cooperative 256-thread coalesced `uint4` loader for 64 tokens (`BM = 64 x BK = 128`) into skew-padded SMEM!
// Row stride = 68 `uint32_t` (`68 mod 32 = 4` banks shift/row) -> 100.00% ZERO bank conflicts on Tensor-Core loads!
__device__ __forceinline__ void stage_x_tile_64_smem(
    const VtqFp16Act128* __restrict__ xq,
    int m_base, int M, int nb, int b, int tid,
    uint32_t (&sm_x_h2)[64][68],
    float (&sm_x_inv)[64]) {
  // 256 threads / 4 threads_per_token = 64 tokens loaded simultaneously!
  const int tok  = tid >> 2;         // 0..63
  const int sub4 = tid & 3;          // 0..3
  const int g_m  = m_base + tok;

  if (g_m < M) {
    const VtqFp16Act128* src = xq + static_cast<int64_t>(g_m) * nb + b;
    const auto* src4         = reinterpret_cast<const uint4*>(src->h2);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int idx4  = r * 4 + sub4;  // 0..15 (16 x uint4 = 64 x uint32_t = 128 halfs)
      const uint4 val = __ldg(&src4[idx4]);
      *reinterpret_cast<uint4*>(&sm_x_h2[tok][idx4 * 4]) = val;
    }
    if (sub4 == 0) {
      sm_x_inv[tok] = __ldg(&src->inv_scale);
    }
  } else {
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int idx4 = r * 4 + sub4;
      *reinterpret_cast<uint4*>(&sm_x_h2[tok][idx4 * 4]) = make_uint4(0u, 0u, 0u, 0u);
    }
    if (sub4 == 0) {
      sm_x_inv[tok] = 0.0f;
    }
  }
}

// Unified 2D Warp-Tiled (`BM = 64 tokens x BN = 64 weight rows`, 8 warps = 2 M-warps x 4 N-warps, `WM = 32 x WN = 16`)
// Zero-Shuffle, Zero-Bank-Conflict Hardware Tensor-Core Compute Step for one `K = 128` SMEM tile!
__device__ __forceinline__ void compute_tile_64x64x128_mma(
    const uint32_t (&sm_x_h2)[64][68],
    const float    (&sm_x_inv)[64],
    const uint32_t (&sm_w_h2)[64][68],
    const float    (&sm_w_sc)[64],
    int warp, int lane, bool has_w_scale,
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float (&acc)[2][2][4]
#else
    float (&acc)[4][2][8]
#endif
) {
  const int wm_base = (warp >> 2) * 32;  // 0 or 32
  const int wn_base = (warp & 3) * 16;   // 0, 16, 32, or 48

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const int gid  = lane >> 2;  // 0..7
  const int tid4 = lane & 3;   // 0..3

  float sub[2][2][4] = {{{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}},
                        {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}}};

#pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    const int c2 = ks * 8;
    // Bank = ((row) * 68 + c2 + tid4) mod 32 = (4*gid + tid4 + const) mod 32 = (lane + const) mod 32 -> 0 conflicts!
    const uint32_t ra0_0 = sm_x_h2[wm_base + gid     ][c2 + tid4];
    const uint32_t ra1_0 = sm_x_h2[wm_base + gid +  8][c2 + tid4];
    const uint32_t ra2_0 = sm_x_h2[wm_base + gid     ][c2 + 4 + tid4];
    const uint32_t ra3_0 = sm_x_h2[wm_base + gid +  8][c2 + 4 + tid4];

    const uint32_t ra0_1 = sm_x_h2[wm_base + gid + 16][c2 + tid4];
    const uint32_t ra1_1 = sm_x_h2[wm_base + gid + 24][c2 + tid4];
    const uint32_t ra2_1 = sm_x_h2[wm_base + gid + 16][c2 + 4 + tid4];
    const uint32_t ra3_1 = sm_x_h2[wm_base + gid + 24][c2 + 4 + tid4];

    const uint32_t rb0_0 = sm_w_h2[wn_base + gid    ][c2 + tid4];
    const uint32_t rb1_0 = sm_w_h2[wn_base + gid    ][c2 + 4 + tid4];
    const uint32_t rb0_1 = sm_w_h2[wn_base + gid + 8][c2 + tid4];
    const uint32_t rb1_1 = sm_w_h2[wn_base + gid + 8][c2 + 4 + tid4];

    sm80_mma_m16n8k16(sub[0][0], ra0_0, ra1_0, ra2_0, ra3_0, rb0_0, rb1_0);
    sm80_mma_m16n8k16(sub[0][1], ra0_0, ra1_0, ra2_0, ra3_0, rb0_1, rb1_1);
    sm80_mma_m16n8k16(sub[1][0], ra0_1, ra1_1, ra2_1, ra3_1, rb0_0, rb1_0);
    sm80_mma_m16n8k16(sub[1][1], ra0_1, ra1_1, ra2_1, ra3_1, rb0_1, rb1_1);
  }

#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const float xs_a = sm_x_inv[wm_base + mi * 16 + gid];
    const float xs_b = sm_x_inv[wm_base + mi * 16 + gid + 8];
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      const float ws0 = has_w_scale ? sm_w_sc[wn_base + ni * 8 + 2 * tid4 + 0] : 1.0f;
      const float ws1 = has_w_scale ? sm_w_sc[wn_base + ni * 8 + 2 * tid4 + 1] : 1.0f;
      acc[mi][ni][0] = fmaf(sub[mi][ni][0], xs_a * ws0, acc[mi][ni][0]);
      acc[mi][ni][1] = fmaf(sub[mi][ni][1], xs_a * ws1, acc[mi][ni][1]);
      acc[mi][ni][2] = fmaf(sub[mi][ni][2], xs_b * ws0, acc[mi][ni][2]);
      acc[mi][ni][3] = fmaf(sub[mi][ni][3], xs_b * ws1, acc[mi][ni][3]);
    }
  }
#else
  // Native Volta sm_70 Hardware Quadpair `mma.sync.aligned.m8n8k4` (`4 x 2` tiles = `32 tokens x 16 weight rows`/warp)
  const int q     = vx::quant::vtq::lane_quadpair(lane);
  const int j     = vx::quant::vtq::lane_row(lane);
  const int rDa   = (lane & 1) + 4 * (lane >> 4);
  const int rDb   = rDa + 2;
  const int cCol0 = (lane & 2);

  uint2 wa[2][8];
#pragma unroll
  for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const int c2 = ((w >> 2) << 5) + (q << 3) + ((w & 3) << 1);
      wa[ni][w] = *reinterpret_cast<const uint2*>(&sm_w_h2[wn_base + ni * 8 + j][c2]);
    }
  }

#pragma unroll
  for (int tg = 0; tg < 4; ++tg) {
    const int base_t = wm_base + tg * 8;
    uint2 xb[8];
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const int c2 = ((w >> 2) << 5) + (q << 3) + ((w & 3) << 1);
      xb[w] = *reinterpret_cast<const uint2*>(&sm_x_h2[base_t + j][c2]);
    }
    const float xsc0 = sm_x_inv[base_t + cCol0 + 0];
    const float xsc1 = sm_x_inv[base_t + cCol0 + 1];
    const float xsc2 = sm_x_inv[base_t + cCol0 + 4];
    const float xsc3 = sm_x_inv[base_t + cCol0 + 5];

#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      float sub_d[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        sm70_mma_m8n8k4(sub_d, wa[ni][w].x, wa[ni][w].y, xb[w].x, xb[w].y);
      }
      const float fa = has_w_scale ? sm_w_sc[wn_base + ni * 8 + rDa] : 1.0f;
      const float fb = has_w_scale ? sm_w_sc[wn_base + ni * 8 + rDb] : 1.0f;
      acc[tg][ni][0] = fmaf(fa * xsc0, sub_d[0], acc[tg][ni][0]);
      acc[tg][ni][1] = fmaf(fa * xsc1, sub_d[1], acc[tg][ni][1]);
      acc[tg][ni][2] = fmaf(fb * xsc0, sub_d[2], acc[tg][ni][2]);
      acc[tg][ni][3] = fmaf(fb * xsc1, sub_d[3], acc[tg][ni][3]);
      acc[tg][ni][4] = fmaf(fa * xsc2, sub_d[4], acc[tg][ni][4]);
      acc[tg][ni][5] = fmaf(fa * xsc3, sub_d[5], acc[tg][ni][5]);
      acc[tg][ni][6] = fmaf(fb * xsc2, sub_d[6], acc[tg][ni][6]);
      acc[tg][ni][7] = fmaf(fb * xsc3, sub_d[7], acc[tg][ni][7]);
    }
  }
#endif
}

template <typename AccT>
__device__ __forceinline__ void write_tile_64x64_epilogue(
    const AccT& acc,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int m_base, int n_cta_base, int M, int N, int warp, int lane) {
  const int wm_base = m_base + (warp >> 2) * 32;
  const int wn_base = n_cta_base + (warp & 3) * 16;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const int gid  = lane >> 2;
  const int tid4 = lane & 3;
#pragma unroll
  for (int ni = 0; ni < 2; ++ni) {
    const int n_col = wn_base + ni * 8 + 2 * tid4;
    if (n_col >= N) continue;
    const float b0 = bias ? __ldg(&bias[n_col + 0]) : 0.0f;
    const float b1 = bias ? __ldg(&bias[n_col + 1]) : 0.0f;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int r0 = wm_base + mi * 16 + gid;
      const int r1 = r0 + 8;
      if (r0 < M) {
        *reinterpret_cast<float2*>(&y[static_cast<int64_t>(r0) * N + n_col]) =
            make_float2(acc[mi][ni][0] + b0, acc[mi][ni][1] + b1);
      }
      if (r1 < M) {
        *reinterpret_cast<float2*>(&y[static_cast<int64_t>(r1) * N + n_col]) =
            make_float2(acc[mi][ni][2] + b0, acc[mi][ni][3] + b1);
      }
    }
  }
#else
  const int q   = vx::quant::vtq::lane_quadpair(lane);
  const int rDa = (lane & 1) + 4 * (lane >> 4);
  const int rDb = rDa + 2;
#pragma unroll
  for (int ni = 0; ni < 2; ++ni) {
    const int n_out = wn_base + ni * 8;
    if (n_out >= N) continue;
    const float bias_a = bias ? __ldg(&bias[n_out + rDa]) : 0.0f;
    const float bias_b = bias ? __ldg(&bias[n_out + rDb]) : 0.0f;
#pragma unroll
    for (int tg = 0; tg < 4; ++tg) {
      const int m_grp = wm_base + tg * 8;
      if (m_grp >= M) continue;
      float red[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float v = acc[tg][ni][i];
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
        red[i] = v;
      }
      if (q == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int cD = (lane & 2) + (i & 1) + 4 * (i >> 2);
          const int rD = (i & 2) ? rDb : rDa;
          const float bv = (i & 2) ? bias_b : bias_a;
          if (m_grp + cD < M) {
            y[static_cast<int64_t>(m_grp + cD) * N + n_out + rD] = red[i] + bv;
          }
        }
      }
    }
  }
#endif
}

// Step 2A: 2D Warp-Tiled (`BM = 64 x BN = 64 x BK = 128`) VTQ_T2..T5 Hardware Tensor-Core GEMM
template <int VTYPE>
__global__ void __launch_bounds__(256)
sm70_vtq_large_m_gemm_kernel(
    const VtqFp16Act128* __restrict__ xq,
    const uint8_t* __restrict__ w_qp,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int M, int N, int K) {
  constexpr int TB = vx::quant::vtq::Traits<VTYPE>::kTileBytes;

  __shared__ vx::quant::vtq::VtqSmemLut<VTYPE> sm_lut;
  __shared__ alignas(16) uint32_t sm_x_h2[64][68];  // 17,408 B
  __shared__ alignas(16) uint32_t sm_w_h2[64][68];  // 17,408 B
  __shared__ float sm_x_inv[64];                    // 256 B
  __shared__ float sm_w_sc[64];                     // 256 B

  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q    = vx::quant::vtq::lane_quadpair(lane);
  const int j    = vx::quant::vtq::lane_row(lane);

  vx::quant::vtq::init_vtq_smem_lut<VTYPE>(sm_lut, tid, 256);
  __syncthreads();

  const int m_base     = static_cast<int>(blockIdx.y) * 64;
  const int n_cta_base = static_cast<int>(blockIdx.x) * 64;
  if (m_base >= M || n_cta_base >= N) return;

  const int nb          = K >> 7;
  const int n_tile_ld   = (n_cta_base >> 3) + warp;  // Warp `warp` decodes 1 `[8 x 128]` supertile for all 64 tokens!
  const int n_tiles_tot = N >> 3;
  const int64_t tile_row_b = static_cast<int64_t>(nb) * TB;
  const uint8_t* w_ld_row  = (n_tile_ld < n_tiles_tot) ? (w_qp + static_cast<int64_t>(n_tile_ld) * tile_row_b) : nullptr;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  float acc[2][2][4] = {{{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}},
                        {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}}};
#else
  float acc[4][2][8];
  #pragma unroll
  for (int tg = 0; tg < 4; ++tg)
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni)
      #pragma unroll
      for (int i = 0; i < 8; ++i) acc[tg][ni][i] = 0.0f;
#endif

  for (int b = 0; b < nb; ++b) {
    // 1. Stage 64 tokens' activations into `sm_x_h2` via coalesced `uint4` loads
    stage_x_tile_64_smem(xq, m_base, M, nb, b, tid, sm_x_h2, sm_x_inv);

    // 2. Decode 8 supertiles (`64` weight rows) via 0-conflict `VtqSmemLut + 0x6000` into `sm_w_h2` (0 shuffles!)
    if (w_ld_row) {
      float d_row_j = 0.0f;
      uint32_t mw[8];
      vx::quant::vtq::vtq_load_decode_lane_qp_lut<VTYPE, true>(
          w_ld_row + static_cast<int64_t>(b) * TB, lane, sm_lut, d_row_j, mw);
      if (q == 0) {
        sm_w_sc[warp * 8 + j] = d_row_j;
      }
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        uint32_t a0, a1;
        vx::quant::vtq::bytes4_to_half2x2_0x6000(mw[w], a0, a1);
        const int c2 = ((w >> 2) << 5) + (q << 3) + ((w & 3) << 1);
        *reinterpret_cast<uint2*>(&sm_w_h2[warp * 8 + j][c2]) = make_uint2(a0, a1);
      }
    } else {
      if (q == 0) sm_w_sc[warp * 8 + j] = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        const int c2 = ((w >> 2) << 5) + (q << 3) + ((w & 3) << 1);
        *reinterpret_cast<uint2*>(&sm_w_h2[warp * 8 + j][c2]) = make_uint2(0u, 0u);
      }
    }
    __syncthreads();

    // 3. 2D Warp-Tiled Zero-Shuffle, Zero-Bank-Conflict Hardware Tensor-Core Multiply-Accumulate
    compute_tile_64x64x128_mma(sm_x_h2, sm_x_inv, sm_w_h2, sm_w_sc, warp, lane, true, acc);
    __syncthreads();
  }

  write_tile_64x64_epilogue(acc, bias, y, m_base, n_cta_base, M, N, warp, lane);
}

// Step 2B: 2D Warp-Tiled (`BM = 64 x BN = 64 x BK = 128`) Coalesced `uint4` Overflow-Free FP16 GEMM
__global__ void __launch_bounds__(256)
sm70_fp16_large_m_gemm_kernel(
    const VtqFp16Act128* __restrict__ xq,
    const __half* __restrict__ w_fp16,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int M, int N, int K) {
  __shared__ alignas(16) uint32_t sm_x_h2[64][68];  // 17,408 B
  __shared__ alignas(16) uint32_t sm_w_h2[64][68];  // 17,408 B
  __shared__ float sm_x_inv[64];                    // 256 B
  __shared__ float sm_w_sc[64];                     // unused for FP16

  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int m_base     = static_cast<int>(blockIdx.y) * 64;
  const int n_cta_base = static_cast<int>(blockIdx.x) * 64;
  if (m_base >= M || n_cta_base >= N) return;

  const int nb   = K >> 7;
  const int w_r  = tid >> 2;  // 0..63
  const int sub4 = tid & 3;   // 0..3

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  float acc[2][2][4] = {{{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}},
                        {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}}};
#else
  float acc[4][2][8];
  #pragma unroll
  for (int tg = 0; tg < 4; ++tg)
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni)
      #pragma unroll
      for (int i = 0; i < 8; ++i) acc[tg][ni][i] = 0.0f;
#endif

  for (int b = 0; b < nb; ++b) {
    stage_x_tile_64_smem(xq, m_base, M, nb, b, tid, sm_x_h2, sm_x_inv);

    // 100% Coalesced 128-bit `uint4` Weight Staging (`8` contiguous FP16s per `uint4` load!)
    const int g_n = n_cta_base + w_r;
    if (g_n < N) {
      const auto* w_src4 = reinterpret_cast<const uint4*>(w_fp16 + static_cast<int64_t>(g_n) * K + b * 128);
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int idx4 = r * 4 + sub4;
        *reinterpret_cast<uint4*>(&sm_w_h2[w_r][idx4 * 4]) = __ldg(&w_src4[idx4]);
      }
    } else {
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int idx4 = r * 4 + sub4;
        *reinterpret_cast<uint4*>(&sm_w_h2[w_r][idx4 * 4]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    compute_tile_64x64x128_mma(sm_x_h2, sm_x_inv, sm_w_h2, sm_w_sc, warp, lane, false, acc);
    __syncthreads();
  }

  write_tile_64x64_epilogue(acc, bias, y, m_base, n_cta_base, M, N, warp, lane);
}

struct ActScratchPool {
  VtqFp16Act128* ptr = nullptr;
  size_t cap_blocks  = 0;
  int dev_id         = -1;

  VtqFp16Act128* ensure(size_t needed_blocks) {
    int cur_dev = 0;
    cudaGetDevice(&cur_dev);
    if (cur_dev != dev_id || needed_blocks > cap_blocks) {
      if (ptr) {
        cudaFree(ptr);
        ptr = nullptr;
      }
      cap_blocks = std::max<size_t>(needed_blocks, 4096u);
      dev_id = cur_dev;
      if (cudaMalloc(&ptr, cap_blocks * sizeof(VtqFp16Act128)) != cudaSuccess) {
        throw std::runtime_error("cudaMalloc failed for VtqFp16Act128 scratch pool");
      }
    }
    return ptr;
  }
};

thread_local ActScratchPool tls_act_pool;

}  // namespace

size_t vtq_prepped_act_bytes(int M, int K) {
  if (M <= 0 || K <= 0) return 0u;
  return static_cast<size_t>(M) * static_cast<size_t>((K + 127) / 128) * sizeof(VtqFp16Act128);
}

void launch_sm70_prep_vtq_act(
    const float* d_x,
    void* d_act_buf,
    int M, int K,
    bool apply_r64_rot,
    bool fuse_gelu_tanh,
    void* cuda_stream) {
  if (M <= 0 || K <= 0 || !d_x || !d_act_buf) return;
  if ((K % 128) != 0) {
    throw std::invalid_argument("launch_sm70_prep_vtq_act requires K % 128 == 0");
  }
  auto st = static_cast<cudaStream_t>(cuda_stream);
  auto* dst = static_cast<VtqFp16Act128*>(d_act_buf);
  const size_t total_blocks = static_cast<size_t>(M) * static_cast<size_t>(K >> 7);
  const unsigned prep_grid  = static_cast<unsigned>((total_blocks + 7u) / 8u);

  if (apply_r64_rot) {
    if (fuse_gelu_tanh) {
      prep_act128_qp_kernel<true, true><<<prep_grid, 256, 0, st>>>(d_x, M, K, dst);
    } else {
      prep_act128_qp_kernel<true, false><<<prep_grid, 256, 0, st>>>(d_x, M, K, dst);
    }
  } else {
    if (fuse_gelu_tanh) {
      prep_act128_qp_kernel<false, true><<<prep_grid, 256, 0, st>>>(d_x, M, K, dst);
    } else {
      prep_act128_qp_kernel<false, false><<<prep_grid, 256, 0, st>>>(d_x, M, K, dst);
    }
  }
}

void launch_sm70_vtq_gemm_prepped(
    const void* d_act_buf,
    const uint8_t* d_w_qp,
    DType w_dtype,
    const float* d_bias,
    float* d_y,
    int M, int N, int K,
    void* cuda_stream) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  if ((N % 8) != 0 || (K % 128) != 0) {
    throw std::invalid_argument("launch_sm70_vtq_gemm_prepped requires N % 8 == 0 and K % 128 == 0");
  }
  auto st = static_cast<cudaStream_t>(cuda_stream);
  const auto* d_xq = static_cast<const VtqFp16Act128*>(d_act_buf);

  const dim3 grid(
      static_cast<unsigned>((N + 63) / 64),  // BN = 64 weight rows per CTA
      static_cast<unsigned>((M + 63) / 64),  // BM = 64 tokens per CTA
      1u);

  switch (w_dtype) {
    case DType::VTQ_T2:
      sm70_vtq_large_m_gemm_kernel<vx::quant::vtq::kVTQ_T2><<<grid, 256, 0, st>>>(d_xq, d_w_qp, d_bias, d_y, M, N, K);
      break;
    case DType::VTQ_T2P5:
      sm70_vtq_large_m_gemm_kernel<vx::quant::vtq::kVTQ_T2P5><<<grid, 256, 0, st>>>(d_xq, d_w_qp, d_bias, d_y, M, N, K);
      break;
    case DType::VTQ_T3:
      sm70_vtq_large_m_gemm_kernel<vx::quant::vtq::kVTQ_T3><<<grid, 256, 0, st>>>(d_xq, d_w_qp, d_bias, d_y, M, N, K);
      break;
    case DType::VTQ_T3P5:
      sm70_vtq_large_m_gemm_kernel<vx::quant::vtq::kVTQ_T3P5><<<grid, 256, 0, st>>>(d_xq, d_w_qp, d_bias, d_y, M, N, K);
      break;
    case DType::VTQ_T4:
      sm70_vtq_large_m_gemm_kernel<vx::quant::vtq::kVTQ_T4><<<grid, 256, 0, st>>>(d_xq, d_w_qp, d_bias, d_y, M, N, K);
      break;
    case DType::VTQ_T5:
      sm70_vtq_large_m_gemm_kernel<vx::quant::vtq::kVTQ_T5><<<grid, 256, 0, st>>>(d_xq, d_w_qp, d_bias, d_y, M, N, K);
      break;
    case DType::F16:
      sm70_fp16_large_m_gemm_kernel<<<grid, 256, 0, st>>>(
          d_xq, reinterpret_cast<const __half*>(d_w_qp), d_bias, d_y, M, N, K);
      break;
    default:
      throw std::invalid_argument("Unsupported weight DType in launch_sm70_vtq_gemm_prepped");
  }
}

void launch_sm70_vtq_gemm(
    const float* d_x,
    const uint8_t* d_w_qp,
    DType w_dtype,
    const float* d_bias,
    float* d_y,
    int M, int N, int K,
    void* cuda_stream,
    bool fuse_gelu_tanh) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  const size_t total_act_blocks = static_cast<size_t>(M) * static_cast<size_t>(K >> 7);
  VtqFp16Act128* d_xq = tls_act_pool.ensure(total_act_blocks);
  launch_sm70_prep_vtq_act(d_x, d_xq, M, K, is_vtq_dtype(w_dtype), fuse_gelu_tanh, cuda_stream);
  launch_sm70_vtq_gemm_prepped(d_xq, d_w_qp, w_dtype, d_bias, d_y, M, N, K, cuda_stream);
}

}  // namespace vxd::cuda_kern
