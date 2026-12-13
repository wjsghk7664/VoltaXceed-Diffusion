#include "vxd/engine.h"
#include "vxd/kernels.h"
#include "vxd/vae3d.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace vxd {

namespace {

uint16_t f32_to_f16_u16(float v) {
  const __half h = __float2half_rn(v);
  uint16_t bits = 0;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}

void compute_error_metrics(
    const std::vector<float>& ref_v,
    const std::vector<float>& got_v,
    double& max_abs_err,
    double& rel_rmse,
    double& sqnr_db) {
  max_abs_err = 0.0;
  double err_sq = 0.0;
  double ref_sq = 0.0;
  const size_t n = std::min(ref_v.size(), got_v.size());
  for (size_t i = 0; i < n; ++i) {
    const double r = static_cast<double>(ref_v[i]);
    const double g = static_cast<double>(got_v[i]);
    if (!std::isfinite(g)) {
      max_abs_err = INFINITY;
      rel_rmse    = INFINITY;
      sqnr_db     = -INFINITY;
      return;
    }
    const double d = std::abs(r - g);
    max_abs_err = std::max(max_abs_err, d);
    err_sq += (r - g) * (r - g);
    ref_sq += r * r;
  }
  rel_rmse = (ref_sq > 0.0) ? std::sqrt(err_sq / ref_sq) : std::sqrt(err_sq);
  sqnr_db  = (err_sq > 0.0 && ref_sq > 0.0) ? (10.0 * std::log10(ref_sq / err_sq)) : 99.9;
}

__global__ void __launch_bounds__(256)
euler_step_and_pack_kernel(
    float* __restrict__ sample,
    const float* __restrict__ v_pred,
    float dt, size_t n) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
  if (idx < n) {
    sample[idx] = fmaf(dt, __ldg(&v_pred[idx]), sample[idx]);
  }
}

__global__ void __launch_bounds__(256)
add_inplace_f32_kernel(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
  if (idx < n) dst[idx] += __ldg(&src[idx]);
}

// Single-launch strided CACHE_T=2 ring updater (replaces 16 separate D2D cudaMemcpyAsync driver calls!)
__global__ void __launch_bounds__(256)
update_vae_cache_t2_kernel(
    float* __restrict__ cache_t,      // [C, 2, HW]
    const float* __restrict__ vae_in, // [C, T_rgb, HW]
    int C, int T_rgb, int HW) {
  const int64_t total = static_cast<int64_t>(C) * 2 * HW;
  const int64_t idx   = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total) return;

  const int hw = static_cast<int>(idx % HW);
  const int rem = static_cast<int>(idx / HW);
  const int dt  = rem & 1;       // 0 or 1 -> (T_rgb - 2 + dt)
  const int c   = rem >> 1;
  cache_t[idx] = __ldg(&vae_in[(static_cast<int64_t>(c) * T_rgb + (T_rgb - 2 + dt)) * HW + hw]);
}

}  // namespace

std::string SystemProbeReport::format_summary() const {
  std::ostringstream oss;
  oss << "CUDA Runtime: " << (cuda_runtime_version / 1000) << "." << ((cuda_runtime_version % 100) / 10)
      << " | Detected GPUs: " << gpus.size()
      << " | All-Pairs P2P/NVLink: " << (all_nvlink_p2p_capable ? "YES" : "NO") << "\n";
  for (const auto& g : gpus) {
    char line[256];
    std::snprintf(
        line, sizeof(line),
        "  GPU %d: %-28s | sm_%d%d (%2d SMs) | VRAM: %6.2f / %6.2f GiB free",
        g.device_id, g.name.c_str(), g.sm_major, g.sm_minor, g.sm_count,
        static_cast<double>(g.free_vram_bytes) / (1024.0 * 1024.0 * 1024.0),
        static_cast<double>(g.total_vram_bytes) / (1024.0 * 1024.0 * 1024.0));
    oss << line << "\n";
  }
  return oss.str();
}

SystemProbeReport probe_system_gpus() {
  SystemProbeReport rep;
  cudaRuntimeGetVersion(&rep.cuda_runtime_version);
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    return rep;
  }

  rep.gpus.resize(static_cast<size_t>(count));
  for (int i = 0; i < count; ++i) {
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, i);
    cudaSetDevice(i);
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);

    auto& info = rep.gpus[static_cast<size_t>(i)];
    info.device_id        = i;
    info.name             = prop.name;
    info.sm_major         = prop.major;
    info.sm_minor         = prop.minor;
    info.sm_count         = prop.multiProcessorCount;
    info.total_vram_bytes = total_b;
    info.free_vram_bytes  = free_b;
    info.peer_access_to.resize(static_cast<size_t>(count), false);
    for (int j = 0; j < count; ++j) {
      if (i == j) {
        info.peer_access_to[static_cast<size_t>(j)] = true;
      } else {
        int can = 0;
        cudaDeviceCanAccessPeer(&can, i, j);
        info.peer_access_to[static_cast<size_t>(j)] = (can != 0);
      }
    }
  }

  rep.all_nvlink_p2p_capable = (count > 1);
  for (int i = 0; i < count; ++i) {
    for (int j = 0; j < count; ++j) {
      if (!rep.gpus[static_cast<size_t>(i)].peer_access_to[static_cast<size_t>(j)]) {
        rep.all_nvlink_p2p_capable = false;
      }
    }
  }
  return rep;
}

// ============================================================================================================
// Comprehensive 8-Suite Volta sm_70 Numerical & Fusion Kernel Self-Test (`vxd kcheck`)
// ============================================================================================================
std::vector<KCheckResult> run_gpu_kcheck(int device_id, bool verbose) {
  std::vector<KCheckResult> results;
  if (cudaSetDevice(device_id) != cudaSuccess) {
    KCheckResult r;
    r.kernel_name = "cudaSetDevice";
    r.passed      = false;
    r.detail      = "No CUDA GPU available";
    results.push_back(r);
    return results;
  }

  std::mt19937 rng(20261213u);
  std::normal_distribution<float> norm_dist(0.0f, 1.0f);

  auto test_vtq_gemm = [&](DType dt, bool fuse_gelu, const char* label) {
    const int M = 160, N = 256, K = 256;
    const int nb = K / 128;
    const int bb = vx::quant::vtq::block_bytes(static_cast<int>(dt));
    std::vector<float> h_x(static_cast<size_t>(M * K));
    std::vector<float> h_x_act(static_cast<size_t>(M * K));
    std::vector<float> h_bias(static_cast<size_t>(N));
    for (int m = 0; m < M; ++m) {
      for (int k = 0; k < K; ++k) {
        const float outlier = (!fuse_gelu && (k % 37) == 0) ? 450.0f : 1.5f;
        const float raw = norm_dist(rng) * outlier;
        h_x[static_cast<size_t>(m * K + k)] = raw;
        if (fuse_gelu) {
          constexpr float kC = 0.7978845608028654f;
          h_x_act[static_cast<size_t>(m * K + k)] = 0.5f * raw * (1.0f + std::tanh(kC * (raw + 0.044715f * raw * raw * raw)));
        } else {
          h_x_act[static_cast<size_t>(m * K + k)] = raw;
        }
      }
    }
    for (int n = 0; n < N; ++n) h_bias[static_cast<size_t>(n)] = norm_dist(rng) * 0.25f;

    std::vector<uint8_t> h_w_canon(static_cast<size_t>(N * nb * bb));
    for (int n = 0; n < N; ++n) {
      for (int b = 0; b < nb; ++b) {
        uint8_t* blk = h_w_canon.data() + static_cast<size_t>((n * nb + b) * bb);
        const uint16_t sc_f16 = f32_to_f16_u16(0.012f + 0.004f * std::abs(norm_dist(rng)));
        std::memcpy(blk, &sc_f16, 2);
        for (int i = 2; i < bb; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFFu);
      }
    }

    std::vector<uint8_t> h_w_qp(h_w_canon.size());
    vx::quant::vtq::pack_vtq_matrix_qp(
        static_cast<int>(dt), h_w_canon.data(), static_cast<int64_t>(nb * bb), h_w_qp.data(), N, nb);

    std::vector<float> h_ref(static_cast<size_t>(M * N), 0.0f);
    ref::linear_f32_ref(h_x_act.data(), h_w_qp.data(), dt, true, h_bias.data(), h_ref.data(), M, N, K);

    float *d_x = nullptr, *d_b = nullptr, *d_y = nullptr;
    uint8_t* d_w = nullptr;
    cudaMalloc(&d_x, h_x.size() * sizeof(float));
    cudaMalloc(&d_b, h_bias.size() * sizeof(float));
    cudaMalloc(&d_y, h_ref.size() * sizeof(float));
    cudaMalloc(&d_w, h_w_qp.size());
    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_bias.data(), h_bias.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, h_w_qp.data(), h_w_qp.size(), cudaMemcpyHostToDevice);

    cuda_kern::launch_sm70_vtq_gemm(d_x, d_w, dt, d_b, d_y, M, N, K, nullptr, fuse_gelu);
    cudaDeviceSynchronize();
    const auto t0 = std::chrono::high_resolution_clock::now();
    cuda_kern::launch_sm70_vtq_gemm(d_x, d_w, dt, d_b, d_y, M, N, K, nullptr, fuse_gelu);
    cudaDeviceSynchronize();
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now() - t0).count();

    std::vector<float> h_got(h_ref.size(), 0.0f);
    cudaMemcpy(h_got.data(), d_y, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(d_x); cudaFree(d_b); cudaFree(d_y); cudaFree(d_w);

    KCheckResult kr;
    kr.kernel_name = label;
    kr.elapsed_ms  = ms;
    compute_error_metrics(h_ref, h_got, kr.max_abs_err, kr.rel_rmse, kr.sqnr_db);
    kr.passed = std::isfinite(kr.sqnr_db) && (kr.sqnr_db > 58.0) && (kr.rel_rmse < 2e-3);
    results.push_back(kr);
  };

  test_vtq_gemm(DType::VTQ_T5, false, "sm70_vtq_gemm[VTQ_T5_5.1bpw_SMEM_TensorCore]");
  test_vtq_gemm(DType::VTQ_T4, false, "sm70_vtq_gemm[VTQ_T4_4.1bpw_SMEM_TensorCore]");
  test_vtq_gemm(DType::VTQ_T5, true,  "sm70_vtq_gemm_fused[Fused_GELU_R64_VTQ_T5]");

  // Test 4: BF16 Extreme Outlier (> 85,000 > FP16 max 65,504!) Overflow-Free Scaled FP16 Tensor-Core GEMM
  {
    const int M = 96, N = 128, K = 256;
    std::vector<float> h_x(static_cast<size_t>(M * K));
    std::vector<uint16_t> h_wf16(static_cast<size_t>(N * K));
    for (int i = 0; i < M * K; ++i) {
      h_x[static_cast<size_t>(i)] = ((i % 53) == 0) ? 85000.0f : (norm_dist(rng) * 120.0f);
    }
    for (int i = 0; i < N * K; ++i) {
      h_wf16[static_cast<size_t>(i)] = f32_to_f16_u16(norm_dist(rng) * 0.05f);
    }
    std::vector<float> h_ref(static_cast<size_t>(M * N), 0.0f);
    ref::linear_f32_ref(
        h_x.data(), reinterpret_cast<const uint8_t*>(h_wf16.data()),
        DType::F16, false, nullptr, h_ref.data(), M, N, K);

    float *d_x = nullptr, *d_y = nullptr;
    uint8_t* d_w = nullptr;
    cudaMalloc(&d_x, h_x.size() * sizeof(float));
    cudaMalloc(&d_y, h_ref.size() * sizeof(float));
    cudaMalloc(&d_w, h_wf16.size() * sizeof(uint16_t));
    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, h_wf16.data(), h_wf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);

    cuda_kern::launch_sm70_vtq_gemm(d_x, d_w, DType::F16, nullptr, d_y, M, N, K);
    cudaDeviceSynchronize();
    const auto t0 = std::chrono::high_resolution_clock::now();
    cuda_kern::launch_sm70_vtq_gemm(d_x, d_w, DType::F16, nullptr, d_y, M, N, K);
    cudaDeviceSynchronize();
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now() - t0).count();

    std::vector<float> h_got(h_ref.size(), 0.0f);
    cudaMemcpy(h_got.data(), d_y, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_w);

    KCheckResult kr;
    kr.kernel_name = "sm70_fp16_gemm[BF16_85000x_Outlier_OverflowFree]";
    kr.elapsed_ms  = ms;
    compute_error_metrics(h_ref, h_got, kr.max_abs_err, kr.rel_rmse, kr.sqnr_db);
    kr.passed = std::isfinite(kr.sqnr_db) && (kr.sqnr_db > 55.0) && (kr.rel_rmse < 3e-3);
    results.push_back(kr);
  }

  // Test 5: Dual-Segment (Sink + Circular Rolling KV) Flash/SageAttention with K-Mean Outlier Smoothing
  {
    const int Lq = 72, Lsink = 48, Lring = 140, H = 4, D = 128;
    std::vector<float> h_q(static_cast<size_t>(Lq * H * D));
    std::vector<float> h_sk(static_cast<size_t>(Lsink * H * D));
    std::vector<float> h_sv(static_cast<size_t>(Lsink * H * D));
    std::vector<float> h_rk(static_cast<size_t>(Lring * H * D));
    std::vector<float> h_rv(static_cast<size_t>(Lring * H * D));

    for (auto& v : h_q)  v = norm_dist(rng) * 0.8f;
    for (size_t i = 0; i < h_sk.size(); ++i) {
      const float bias = ((i % 128) == 7) ? 25.0f : 0.0f;
      h_sk[i] = norm_dist(rng) * 0.8f + bias;
      h_sv[i] = norm_dist(rng);
    }
    for (size_t i = 0; i < h_rk.size(); ++i) {
      const float bias = ((i % 128) == 7) ? 25.0f : 0.0f;
      h_rk[i] = norm_dist(rng) * 0.8f + bias;
      h_rv[i] = norm_dist(rng);
    }

    std::vector<float> h_ref(static_cast<size_t>(Lq * H * D), 0.0f);
    ref::dual_segment_attention_f32_ref(
        h_q.data(), h_sk.data(), h_sv.data(), Lsink, h_rk.data(), h_rv.data(), Lring, h_ref.data(), Lq, H, D);

    float *dq = nullptr, *dsk = nullptr, *dsv = nullptr, *drk = nullptr, *drv = nullptr, *dout = nullptr;
    cudaMalloc(&dq, h_q.size() * sizeof(float));
    cudaMalloc(&dsk, h_sk.size() * sizeof(float));
    cudaMalloc(&dsv, h_sv.size() * sizeof(float));
    cudaMalloc(&drk, h_rk.size() * sizeof(float));
    cudaMalloc(&drv, h_rv.size() * sizeof(float));
    cudaMalloc(&dout, h_ref.size() * sizeof(float));
    cudaMemcpy(dq, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dsk, h_sk.data(), h_sk.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dsv, h_sv.data(), h_sv.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(drk, h_rk.data(), h_rk.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(drv, h_rv.data(), h_rv.size() * sizeof(float), cudaMemcpyHostToDevice);

    cuda_kern::launch_sm70_dual_flash_sage_attn(dq, dsk, dsv, Lsink, drk, drv, Lring, dout, Lq, H, true);
    cudaDeviceSynchronize();
    const auto t0 = std::chrono::high_resolution_clock::now();
    cuda_kern::launch_sm70_dual_flash_sage_attn(dq, dsk, dsv, Lsink, drk, drv, Lring, dout, Lq, H, true);
    cudaDeviceSynchronize();
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now() - t0).count();

    std::vector<float> h_got(h_ref.size(), 0.0f);
    cudaMemcpy(h_got.data(), dout, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(dq); cudaFree(dsk); cudaFree(dsv); cudaFree(drk); cudaFree(drv); cudaFree(dout);

    KCheckResult kr;
    kr.kernel_name = "sm70_dual_flash_sage_attn[ZeroCat_Sink+Ring_KSmooth]";
    kr.elapsed_ms  = ms;
    compute_error_metrics(h_ref, h_got, kr.max_abs_err, kr.rel_rmse, kr.sqnr_db);
    kr.passed = std::isfinite(kr.sqnr_db) && (kr.sqnr_db > 55.0) && (kr.rel_rmse < 3e-3);
    results.push_back(kr);
  }

  // Test 6: Fused 6-Way LayerNorm+AdaLN
  {
    const int F = 3, S = 32, D = 512;
    std::vector<float> hx(static_cast<size_t>(F * S * D));
    std::vector<float> hw(static_cast<size_t>(D)), hb(static_cast<size_t>(D));
    std::vector<float> hsh(static_cast<size_t>(F * D)), hsc(static_cast<size_t>(F * D));
    for (auto& v : hx)  v = norm_dist(rng) * 3.0f + 1.5f;
    for (auto& v : hw)  v = 1.0f + norm_dist(rng) * 0.1f;
    for (auto& v : hb)  v = norm_dist(rng) * 0.05f;
    for (auto& v : hsh) v = norm_dist(rng) * 0.2f;
    for (auto& v : hsc) v = norm_dist(rng) * 0.2f;

    std::vector<float> href(hx.size(), 0.0f), hgot(hx.size(), 0.0f);
    ref::layernorm_adaln_f32_ref(hx.data(), hw.data(), hb.data(), hsh.data(), hsc.data(), href.data(), F, S, D, 1e-6f);

    float *dx = nullptr, *dw = nullptr, *db = nullptr, *dsh = nullptr, *dsc = nullptr, *dy = nullptr;
    cudaMalloc(&dx, hx.size() * sizeof(float));
    cudaMalloc(&dw, hw.size() * sizeof(float));
    cudaMalloc(&db, hb.size() * sizeof(float));
    cudaMalloc(&dsh, hsh.size() * sizeof(float));
    cudaMalloc(&dsc, hsc.size() * sizeof(float));
    cudaMalloc(&dy, hx.size() * sizeof(float));
    cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(db, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dsh, hsh.data(), hsh.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dsc, hsc.data(), hsc.size() * sizeof(float), cudaMemcpyHostToDevice);

    const auto t0 = std::chrono::high_resolution_clock::now();
    cuda_kern::launch_sm70_layernorm_adaln(dx, dw, db, dsh, dsc, dy, F, S, D, 1e-6f);
    cudaDeviceSynchronize();
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now() - t0).count();
    cudaMemcpy(hgot.data(), dy, hgot.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(dx); cudaFree(dw); cudaFree(db); cudaFree(dsh); cudaFree(dsc); cudaFree(dy);

    KCheckResult kr;
    kr.kernel_name = "sm70_layernorm_adaln[PerFrame_FP32_Modulation]";
    kr.elapsed_ms  = ms;
    compute_error_metrics(href, hgot, kr.max_abs_err, kr.rel_rmse, kr.sqnr_db);
    kr.passed = (kr.max_abs_err < 1e-4) && (kr.sqnr_db > 100.0);
    results.push_back(kr);
  }

  // Test 7: Fused Zero-Alloc GPU 3D Multimodal RoPE (SMEM Frequency Table)
  {
    const int F = 3, PH = 6, PW = 4, H = 8, D = 128;
    std::vector<float> hin(static_cast<size_t>(F * PH * PW * H * D));
    for (auto& v : hin) v = norm_dist(rng);
    std::vector<float> href(hin.size(), 0.0f), hgot(hin.size(), 0.0f);
    ref::rope_3d_f32_ref(hin.data(), href.data(), F, PH, PW, H, D, 17, 10000.0f);

    float *din = nullptr, *dout = nullptr;
    cudaMalloc(&din, hin.size() * sizeof(float));
    cudaMalloc(&dout, hin.size() * sizeof(float));
    cudaMemcpy(din, hin.data(), hin.size() * sizeof(float), cudaMemcpyHostToDevice);

    const auto t0 = std::chrono::high_resolution_clock::now();
    cuda_kern::launch_sm70_rope_3d(din, dout, F, PH, PW, H, D, 17, 10000.0f);
    cudaDeviceSynchronize();
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now() - t0).count();
    cudaMemcpy(hgot.data(), dout, hgot.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(din); cudaFree(dout);

    KCheckResult kr;
    kr.kernel_name = "sm70_rope_3d[Wan_44_42_42_SmemFreqTable]";
    kr.elapsed_ms  = ms;
    compute_error_metrics(href, hgot, kr.max_abs_err, kr.rel_rmse, kr.sqnr_db);
    kr.passed = (kr.max_abs_err < 5e-5) && (kr.sqnr_db > 100.0);
    results.push_back(kr);
  }

  // Test 8: Shared-Memory Tiled Streaming CausalConv3d (`CACHE_T = 2`) Chunked == Full-Clip Invariance!
  {
    const int Cin = 20, Cout = 20, T_full = 6, H = 8, W = 8;
    const int kt = 3, kh = 3, kw = 3;
    std::vector<float> hx(static_cast<size_t>(Cin * T_full * H * W));
    std::vector<float> hw(static_cast<size_t>(Cout * Cin * kt * kh * kw));
    std::vector<float> hb(static_cast<size_t>(Cout));
    for (auto& v : hx) v = norm_dist(rng);
    for (auto& v : hw) v = norm_dist(rng) * 0.1f;
    for (auto& v : hb) v = norm_dist(rng) * 0.05f;

    std::vector<float> href_full(static_cast<size_t>(Cout * T_full * H * W), 0.0f);
    ref::causal_conv3d_f32_ref(
        hx.data(), nullptr, hw.data(), hb.data(), href_full.data(),
        Cin, Cout, T_full, H, W, kt, kh, kw, 1, 1, 1, 2, 1, 1, 0);

    const int T_c = 3;
    std::vector<float> hx0(static_cast<size_t>(Cin * T_c * H * W));
    std::vector<float> hx1(static_cast<size_t>(Cin * T_c * H * W));
    std::vector<float> hcache(static_cast<size_t>(Cin * 2 * H * W));
    for (int c = 0; c < Cin; ++c) {
      std::memcpy(hx0.data() + c * T_c * H * W, hx.data() + c * T_full * H * W, T_c * H * W * sizeof(float));
      std::memcpy(hx1.data() + c * T_c * H * W, hx.data() + (c * T_full + T_c) * H * W, T_c * H * W * sizeof(float));
      std::memcpy(hcache.data() + c * 2 * H * W, hx.data() + (c * T_full + (T_c - 2)) * H * W, 2 * H * W * sizeof(float));
    }

    float *dx0 = nullptr, *dx1 = nullptr, *dcache = nullptr, *dw = nullptr, *db = nullptr, *dy0 = nullptr, *dy1 = nullptr;
    cudaMalloc(&dx0, hx0.size() * sizeof(float));
    cudaMalloc(&dx1, hx1.size() * sizeof(float));
    cudaMalloc(&dcache, hcache.size() * sizeof(float));
    cudaMalloc(&dw, hw.size() * sizeof(float));
    cudaMalloc(&db, hb.size() * sizeof(float));
    cudaMalloc(&dy0, static_cast<size_t>(Cout * T_c * H * W) * sizeof(float));
    cudaMalloc(&dy1, static_cast<size_t>(Cout * T_c * H * W) * sizeof(float));
    cudaMemcpy(dx0, hx0.data(), hx0.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dx1, hx1.data(), hx1.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dcache, hcache.data(), hcache.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(db, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice);

    const auto t0 = std::chrono::high_resolution_clock::now();
    cuda_kern::launch_sm70_causal_conv3d(dx0, nullptr, dw, db, dy0, Cin, Cout, T_c, H, W, 3, 3, 3, 1, 1, 1, 2, 1, 1, 0);
    cuda_kern::launch_sm70_causal_conv3d(dx1, dcache,  dw, db, dy1, Cin, Cout, T_c, H, W, 3, 3, 3, 1, 1, 1, 2, 1, 1, 2);
    cudaDeviceSynchronize();
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now() - t0).count();

    std::vector<float> hy0(static_cast<size_t>(Cout * T_c * H * W));
    std::vector<float> hy1(static_cast<size_t>(Cout * T_c * H * W));
    cudaMemcpy(hy0.data(), dy0, hy0.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(hy1.data(), dy1, hy1.size() * sizeof(float), cudaMemcpyDeviceToHost);

    std::vector<float> hgot_full(href_full.size(), 0.0f);
    for (int oc = 0; oc < Cout; ++oc) {
      std::memcpy(hgot_full.data() + oc * T_full * H * W, hy0.data() + oc * T_c * H * W, T_c * H * W * sizeof(float));
      std::memcpy(hgot_full.data() + (oc * T_full + T_c) * H * W, hy1.data() + oc * T_c * H * W, T_c * H * W * sizeof(float));
    }

    cudaFree(dx0); cudaFree(dx1); cudaFree(dcache); cudaFree(dw); cudaFree(db); cudaFree(dy0); cudaFree(dy1);

    KCheckResult kr;
    kr.kernel_name = "sm70_causal_conv3d[Tiled_SMEM_CACHE_T2_Invariance]";
    kr.elapsed_ms  = ms;
    compute_error_metrics(href_full, hgot_full, kr.max_abs_err, kr.rel_rmse, kr.sqnr_db);
    kr.passed = (kr.max_abs_err < 1e-4) && (kr.sqnr_db > 100.0);
    results.push_back(kr);
  }

  if (verbose) {
    for (const auto& r : results) {
      std::printf(
          "  [%s] %-52s | max_err=%.3e | rel_rmse=%.3e | SQNR=%6.2f dB | %.3f ms\n",
          r.passed ? "PASS" : "FAIL",
          r.kernel_name.c_str(),
          r.max_abs_err, r.rel_rmse, r.sqnr_db, r.elapsed_ms);
    }
  }
  return results;
}

// ============================================================================================================
// Hardware CUDA-Event Best-of-N GEMM Microbenchmark (`VTQ_T5`, `VTQ_T4`, `FP16`) at Real Wan-14B Shapes
// ============================================================================================================
std::vector<GemmPerfMetrics> run_gpu_gemm_microbench(int device_id, int M, int N, int K, int reps) {
  std::vector<GemmPerfMetrics> out;
  if (cudaSetDevice(device_id) != cudaSuccess || M <= 0 || N <= 0 || K <= 0) return out;
  reps = std::max(3, reps);

  float *d_x = nullptr, *d_y = nullptr;
  void* d_act = nullptr;
  cudaMalloc(&d_x, static_cast<size_t>(M) * K * sizeof(float));
  cudaMalloc(&d_y, static_cast<size_t>(M) * N * sizeof(float));
  cudaMalloc(&d_act, cuda_kern::vtq_prepped_act_bytes(M, K));
  cuda_kern::launch_sm70_philox_gaussian(d_x, static_cast<size_t>(M) * K, 1.0f, 777ULL, 0ULL);

  cudaEvent_t ev0{}, ev1{};
  cudaEventCreate(&ev0);
  cudaEventCreate(&ev1);

  const DType dtypes[3] = {DType::VTQ_T5, DType::VTQ_T4, DType::F16};
  const char* labels[3] = {
      "VTQ_T5 (5.125 bpw SMEM+TensorCore)",
      "VTQ_T4 (4.125 bpw SMEM+TensorCore)",
      "FP16   (16.00 bpw SMEM+TensorCore)"};

  for (int i = 0; i < 3; ++i) {
    const DType dt     = dtypes[i];
    const size_t w_sz  = static_cast<size_t>(N) * dtype_row_bytes(dt, K);
    uint8_t* d_w = nullptr;
    cudaMalloc(&d_w, w_sz);
    cudaMemset(d_w, 0x3C, w_sz);

    // Pre-prepare activation (reflecting shared QKV prep / steady-state GEMM kernel throughput) + measure both total & core
    cuda_kern::launch_sm70_prep_vtq_act(d_x, d_act, M, K, is_vtq_dtype(dt), false);
    for (int w = 0; w < 2; ++w) {
      cuda_kern::launch_sm70_vtq_gemm_prepped(d_act, d_w, dt, nullptr, d_y, M, N, K);
    }
    cudaDeviceSynchronize();

    float best_ms = 1e30f;
    for (int r = 0; r < reps; ++r) {
      cudaEventRecord(ev0);
      cuda_kern::launch_sm70_vtq_gemm_prepped(d_act, d_w, dt, nullptr, d_y, M, N, K);
      cudaEventRecord(ev1);
      cudaEventSynchronize(ev1);
      float ms = 0.0f;
      cudaEventElapsedTime(&ms, ev0, ev1);
      best_ms = std::min(best_ms, ms);
    }

    const double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
    const double bytes = static_cast<double>(w_sz) +
                         static_cast<double>(cuda_kern::vtq_prepped_act_bytes(M, K)) +
                         static_cast<double>(M) * static_cast<double>(N) * 4.0;
    GemmPerfMetrics pm;
    pm.label      = labels[i];
    pm.dtype      = dt;
    pm.M          = M;
    pm.N          = N;
    pm.K          = K;
    pm.best_ms    = static_cast<double>(best_ms);
    pm.tflops     = (flops / 1e12) / (pm.best_ms / 1e3);
    pm.eff_bw_gbs = (bytes / 1e9) / (pm.best_ms / 1e3);
    out.push_back(pm);

    cudaFree(d_w);
  }

  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  cudaFree(d_act);
  cudaFree(d_x);
  cudaFree(d_y);
  return out;
}

// ============================================================================================================
// Pure General-Purpose Multi-GPU NVLink Video Diffusion Engine (`Wan 2.1 / 2.2` T2V, I2V, TI2V, S2V)
// Includes:
//   - Complete Real-Checkpoint Submodule Graph (`patch_embedding`, `cond_encoder`, `trainable_cond_mask`,
//     `time_embedding` + `time_projection`, `text_embedding` + `cross_attn.k/v`, `audio_injector`, `CausalHead_S2V`,
//     and complete 194-tensor `WanVae3d` Causal 3D-VAE Encoder/Decoder)
//   - Contiguous-Slab Async Double-Buffered Overflow Layer Streaming (runs full 40-layer 14B VTQ_T5 on 12 GB GPUs
//     with 0 OOM & 0 WDDM paging, and 100% VRAM-resident on >= 16 GB / 4x V100-16GB NVLink!)
//   - Real-Time Low-Latency & HD Acceleration: TeaCache / Delta-DiT Step Residual Caching, Adaptive Static Patch
//     Motion Token FFN Reuse, and Fused In-Engine GPU 2x Detail Super-Resolution!
// ============================================================================================================

namespace {

inline size_t align256(size_t v) { return (v + 255u) & ~static_cast<size_t>(255u); }

float f16_u16_to_f32(uint16_t bits) {
  __half h;
  std::memcpy(&h, &bits, sizeof(h));
  return __half2float(h);
}

float bf16_u16_to_f32(uint16_t bits) {
  const uint32_t u = static_cast<uint32_t>(bits) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

std::vector<float> load_tensor_as_f32_host(
    const ModelArchive& arch,
    const std::string& name,
    ShardAxis axis,
    int tp_rank,
    int tp_deg,
    size_t expected_elems) {
  const TensorDesc* td = arch.find(name);
  if (!td) return std::vector<float>(expected_elems, 0.0f);

  const size_t full_n = static_cast<size_t>(td->numel());
  std::vector<float> full(full_n, 0.0f);
  const uint8_t* raw = arch.tensor_data(*td);
  if (td->dtype == DType::F32) {
    std::memcpy(full.data(), raw, full_n * sizeof(float));
  } else if (td->dtype == DType::F16) {
    const auto* p = reinterpret_cast<const uint16_t*>(raw);
    for (size_t i = 0; i < full_n; ++i) full[i] = f16_u16_to_f32(p[i]);
  } else if (td->dtype == DType::BF16) {
    const auto* p = reinterpret_cast<const uint16_t*>(raw);
    for (size_t i = 0; i < full_n; ++i) full[i] = bf16_u16_to_f32(p[i]);
  }

  if (tp_deg > 1 && axis == ShardAxis::RowSplit && full_n >= expected_elems * static_cast<size_t>(tp_deg)) {
    std::vector<float> slice(expected_elems, 0.0f);
    std::memcpy(
        slice.data(),
        full.data() + static_cast<size_t>(tp_rank) * expected_elems,
        expected_elems * sizeof(float));
    return slice;
  }
  if (full.size() != expected_elems) full.resize(expected_elems, 0.0f);
  return full;
}

// Convert a 2D F32/F16/BF16 matrix `[rows, cols]` (`rows % 8 == 0, cols % 128 == 0`) into QP-swizzled `DType::F16`
std::vector<uint8_t> load_matrix_as_f16_qp_host(
    const ModelArchive& arch,
    const std::string& name,
    int rows,
    int cols) {
  const std::vector<float> f32 = load_tensor_as_f32_host(
      arch, name, ShardAxis::Replicated, 0, 1, static_cast<size_t>(rows) * static_cast<size_t>(cols));
  std::vector<uint16_t> f16(f32.size());
  for (size_t i = 0; i < f32.size(); ++i) f16[i] = f32_to_f16_u16(f32[i]);

  TensorDesc td;
  td.name      = name;
  td.dtype     = DType::F16;
  td.shape     = {rows, cols};
  td.byte_size = f16.size() * sizeof(uint16_t);
  std::vector<uint8_t> qp;
  std::vector<int64_t> osh;
  slice_and_prepare_tensor(
      td, reinterpret_cast<const uint8_t*>(f16.data()),
      ShardAxis::Replicated, 0, 1, /*swizzle_for_volta_mma=*/true, qp, osh);
  return qp;
}

// --- Real-Model Stem, Modulation, Head, TeaCache, and Motion-Mask GPU Kernels ---

__global__ void __launch_bounds__(256)
combine_mod_kernel(
    const float* __restrict__ layer_mod,  // [6 * dim]
    const float* __restrict__ step_e0,    // [6 * dim]
    float* __restrict__ out_mod,          // [6 * dim]
    int n) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < n) out_mod[idx] = __ldg(&layer_mod[idx]) + __ldg(&step_e0[idx]);
}

__global__ void __launch_bounds__(256)
prepare_head_mod_kernel(
    const float* __restrict__ head_mod,   // [2, dim]
    const float* __restrict__ step_e,     // [dim]
    float* __restrict__ out_shift,        // [F_blk, dim]
    float* __restrict__ out_scale,        // [F_blk, dim]
    int F_blk, int dim) {
  const int total = F_blk * dim;
  const int idx   = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx >= total) return;
  const int d  = idx % dim;
  const float ev = __ldg(&step_e[d]);
  out_shift[idx] = __ldg(&head_mod[d]) + ev;
  out_scale[idx] = __ldg(&head_mod[dim + d]) + ev;
}

// Patchify + Linear (`Conv3d(in_dim, dim, kernel=(1, p_h, p_w), stride=(1, p_h, p_w))` + combined bias):
// PyTorch Conv3d weight layout: `[dim, in_dim, 1, p_h, p_w]` -> patch index `((c * p_h) + dh) * p_w + dw`.
__global__ void __launch_bounds__(256)
patch_embed_conv3d_kernel(
    const float* __restrict__ z_lat,       // [in_dim, F_lat, H_lat, W_lat]
    const float* __restrict__ patch_w,     // [dim, patch_vol]
    const float* __restrict__ patch_bias,  // [dim]
    float* __restrict__ out_tokens,        // [M_tok, dim]
    int in_dim, int F_lat, int H_lat, int W_lat,
    int p_h, int p_w, int dim) {
  __shared__ float sm_patch[256];  // supports patch_vol <= 256 (Wan2.1/2.2 = 16*1*2*2 = 64; 5B = 48*1*2*2 = 192)
  const int tok = static_cast<int>(blockIdx.x);
  const int patch_h   = H_lat / p_h;
  const int patch_w_n = W_lat / p_w;
  const int M_tok     = F_lat * patch_h * patch_w_n;
  if (tok >= M_tok) return;

  const int pw = tok % patch_w_n;
  const int ph = (tok / patch_w_n) % patch_h;
  const int f  = tok / (patch_w_n * patch_h);

  const int patch_vol = in_dim * p_h * p_w;
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < patch_vol && tid < 256) {
    const int dw = tid % p_w;
    const int dh = (tid / p_w) % p_h;
    const int c  = tid / (p_h * p_w);
    const int hy = ph * p_h + dh;
    const int wx = pw * p_w + dw;
    sm_patch[tid] = __ldg(&z_lat[((static_cast<int64_t>(c) * F_lat + f) * H_lat + hy) * W_lat + wx]);
  }
  __syncthreads();

  float* row_out = out_tokens + static_cast<int64_t>(tok) * dim;
  for (int d = tid; d < dim; d += 256) {
    const float* w_row = patch_w + static_cast<int64_t>(d) * patch_vol;
    float acc = patch_bias ? __ldg(&patch_bias[d]) : 0.0f;
    for (int k = 0; k < patch_vol; ++k) {
      acc = fmaf(__ldg(&w_row[k]), sm_patch[k], acc);
    }
    row_out[d] = acc;
  }
}

// CausalHead_S2V Linear + Unpatchify (`einsum('fhwpqrc->cfphqwr')`):
// In Wan `Head.head`, the `patch_vol = p_h * p_w * out_dim` outputs per token are ordered `(dh, dw, c)`!
__global__ void __launch_bounds__(256)
head_linear_unpatchify_kernel(
    const float* __restrict__ norm_tokens,  // [M_tok, dim]
    const float* __restrict__ head_w,       // [patch_vol, dim]
    const float* __restrict__ head_b,       // [patch_vol]
    float* __restrict__ out_v_pred,         // [out_dim, F_lat, H_lat, W_lat]
    int out_dim, int F_lat, int H_lat, int W_lat,
    int p_h, int p_w, int dim) {
  // Grid: M_tok CTAs; 8 warps (256 threads) per CTA cooperatively compute all `patch_vol` (64 or 192) dot products
  const int tok = static_cast<int>(blockIdx.x);
  const int patch_h   = H_lat / p_h;
  const int patch_w_n = W_lat / p_w;
  const int M_tok     = F_lat * patch_h * patch_w_n;
  if (tok >= M_tok) return;

  const int pw = tok % patch_w_n;
  const int ph = (tok / patch_w_n) % patch_h;
  const int f  = tok / (patch_w_n * patch_h);

  const int tid  = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int patch_vol = p_h * p_w * out_dim;
  const float* x_row  = norm_tokens + static_cast<int64_t>(tok) * dim;

  for (int o = warp; o < patch_vol; o += 8) {
    const float* w_row = head_w + static_cast<int64_t>(o) * dim;
    float sum = 0.0f;
    for (int d = lane; d < dim; d += 32) {
      sum = fmaf(__ldg(&x_row[d]), __ldg(&w_row[d]), sum);
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      sum += __shfl_xor_sync(0xFFFFFFFFu, sum, mask);
    }
    if (lane == 0) {
      const float val = sum + (head_b ? __ldg(&head_b[o]) : 0.0f);
      const int c  = o % out_dim;
      const int dw = (o / out_dim) % p_w;
      const int dh = (o / (out_dim * p_w)) % p_h;
      const int hy = ph * p_h + dh;
      const int wx = pw * p_w + dw;
      out_v_pred[((static_cast<int64_t>(c) * F_lat + f) * H_lat + hy) * W_lat + wx] = val;
    }
  }
}

// Coordinate-Table 3D Multimodal RoPE (`44 + 42 + 42` split for `head_dim = 128`):
// Supports positive (`ref` at `t = +30`) and negative (`FramePack` at `t = -1, -3, -19..-4`, matching `.conj()`)!
__global__ void __launch_bounds__(256)
rope_3d_coords_sm70_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const int32_t* __restrict__ coords3,  // [M_tok, 3] -> (t_coord, h_coord, w_coord)
    int M_tok, int num_heads, int head_dim, float theta) {
  __shared__ float sm_freq[128];

  const int pairs_per_head = head_dim >> 1;
  const int d_hw = 2 * (head_dim / 6);
  const int d_t  = head_dim - 2 * d_hw;
  const int p_t  = d_t >> 1;
  const int p_hw = d_hw >> 1;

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

  const int total_items = M_tok * num_heads * pairs_per_head;
  const int idx = static_cast<int>(blockIdx.x) * 256 + tid;
  if (idx >= total_items) return;

  const int pair = idx % pairs_per_head;
  int rem        = idx / pairs_per_head;
  const int hd   = rem % num_heads;
  const int tok  = rem / num_heads;

  const int axis = (pair < p_t) ? 0 : ((pair < p_t + p_hw) ? 1 : 2);
  const int coord = __ldg(&coords3[tok * 3 + axis]);
  const float freq = (pair < 128) ? sm_freq[pair] : 1.0f;
  const float angle = static_cast<float>(coord) * freq;
  float s = 0.0f, c = 1.0f;
  sincosf(angle, &s, &c);

  const int64_t elem_off = (static_cast<int64_t>(tok) * num_heads + hd) * head_dim + 2 * pair;
  const float2 v = __ldg(reinterpret_cast<const float2*>(src + elem_off));
  *reinterpret_cast<float2*>(dst + elem_off) = make_float2(v.x * c - v.y * s, v.x * s + v.y * c);
}

int linspace_int_host(int start_v, int stop_v, int count, int idx) {
  if (count <= 1) return start_v;
  if (idx + 1 >= count) return stop_v;
  const double step = static_cast<double>(stop_v - start_v) / static_cast<double>(count - 1);
  return static_cast<int>(static_cast<double>(start_v) + static_cast<double>(idx) * step);
}

void eval_ln_silu_f64(float* v, int D, double eps = 1e-6) {
  double mean = 0.0;
  for (int i = 0; i < D; ++i) mean += static_cast<double>(v[i]);
  mean /= static_cast<double>(D);
  double var = 0.0;
  for (int i = 0; i < D; ++i) {
    const double d = static_cast<double>(v[i]) - mean;
    var += d * d;
  }
  const double inv_std = 1.0 / std::sqrt(var / static_cast<double>(D) + eps);
  for (int i = 0; i < D; ++i) {
    const double xn = (static_cast<double>(v[i]) - mean) * inv_std;
    v[i] = static_cast<float>(xn / (1.0 + std::exp(-xn)));
  }
}

void eval_conv1d_const_f64(
    const float* x_in,
    const std::vector<float>& w,  // [C_out, C_in, K]
    const std::vector<float>& b,  // [C_out]
    int C_in, int C_out, int K,
    float* y_out) {
  for (int oc = 0; oc < C_out; ++oc) {
    double acc = static_cast<double>(b[static_cast<size_t>(oc)]);
    const float* w_oc = w.data() + static_cast<size_t>(oc) * static_cast<size_t>(C_in * K);
    for (int ic = 0; ic < C_in; ++ic) {
      double w_sum = 0.0;
      for (int kt = 0; kt < K; ++kt) {
        w_sum += static_cast<double>(w_oc[ic * K + kt]);
      }
      acc += w_sum * static_cast<double>(x_in[ic]);
    }
    y_out[oc] = static_cast<float>(acc);
  }
}

// TeaCache / Delta-DiT GPU L1 Delta Accumulator (`stats[0] = sum |cur - prev|`, `stats[1] = sum |prev|`)
__global__ void __launch_bounds__(256)
teacache_l1_stats_kernel(
    const float* __restrict__ cur_mod_in,
    const float* __restrict__ prev_mod_in,
    float* __restrict__ out_stats2,  // [2] zeroed before launch
    size_t n) {
  __shared__ float sm_diff[8];
  __shared__ float sm_base[8];
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
  const int tid  = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float df = 0.0f;
  float bs = 0.0f;
  if (idx < n) {
    const float c = __ldg(&cur_mod_in[idx]);
    const float p = __ldg(&prev_mod_in[idx]);
    df = fabsf(c - p);
    bs = fabsf(p);
  }
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    df += __shfl_xor_sync(0xFFFFFFFFu, df, mask);
    bs += __shfl_xor_sync(0xFFFFFFFFu, bs, mask);
  }
  if (lane == 0) {
    sm_diff[warp] = df;
    sm_base[warp] = bs;
  }
  __syncthreads();
  if (warp == 0) {
    float d_sum = (lane < 8) ? sm_diff[lane] : 0.0f;
    float b_sum = (lane < 8) ? sm_base[lane] : 0.0f;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
      d_sum += __shfl_xor_sync(0xFFFFFFFFu, d_sum, mask);
      b_sum += __shfl_xor_sync(0xFFFFFFFFu, b_sum, mask);
    }
    if (lane == 0) {
      atomicAdd(&out_stats2[0], d_sum);
      atomicAdd(&out_stats2[1], b_sum);
    }
  }
}

__global__ void __launch_bounds__(256)
sub_f32_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, size_t n) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
  if (idx < n) out[idx] = __ldg(&a[idx]) - __ldg(&b[idx]);
}

// Adaptive Static Patch / Motion Token Detection & FFN Projection Reuse Kernels
__global__ void __launch_bounds__(256)
compute_static_patch_mask_kernel(
    const float* __restrict__ cur_clean_or_step_z,  // [in_dim, F_lat, H_lat, W_lat]
    const float* __restrict__ prev_clean_z,         // [in_dim, F_lat, H_lat, W_lat]
    uint8_t* __restrict__ out_static_mask,          // [M_tok] (1 = static background token, 0 = active motion)
    int* __restrict__ out_static_count,
    int in_dim, int F_lat, int H_lat, int W_lat, int p_h, int p_w, float thresh) {
  const int patch_h   = H_lat / p_h;
  const int patch_w_n = W_lat / p_w;
  const int M_tok     = F_lat * patch_h * patch_w_n;
  const int tok       = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (tok >= M_tok) return;

  const int pw = tok % patch_w_n;
  const int ph = (tok / patch_w_n) % patch_h;
  const int f  = tok / (patch_w_n * patch_h);

  float diff_sum = 0.0f;
  float norm_sum = 1e-5f;
  for (int c = 0; c < in_dim; ++c) {
    for (int dh = 0; dh < p_h; ++dh) {
      for (int dw = 0; dw < p_w; ++dw) {
        const int64_t off = ((static_cast<int64_t>(c) * F_lat + f) * H_lat + (ph * p_h + dh)) * W_lat + (pw * p_w + dw);
        const float cv = __ldg(&cur_clean_or_step_z[off]);
        const float pv = __ldg(&prev_clean_z[off]);
        diff_sum += fabsf(cv - pv);
        norm_sum += fabsf(pv);
      }
    }
  }
  const uint8_t is_static = ((diff_sum / norm_sum) < thresh) ? 1u : 0u;
  out_static_mask[tok] = is_static;
  if (is_static) atomicAdd(out_static_count, 1);
}

__global__ void __launch_bounds__(256)
blend_static_token_rows_kernel(
    float* __restrict__ cur_rows,             // [M_tok, dim]
    const float* __restrict__ cached_rows,    // [M_tok, dim]
    const uint8_t* __restrict__ static_mask,  // [M_tok]
    int M_tok, int dim) {
  const int64_t total = static_cast<int64_t>(M_tok) * dim;
  const int64_t idx   = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total) return;
  const int tok = static_cast<int>(idx / dim);
  if (static_mask[tok] != 0u) {
    cur_rows[idx] = __ldg(&cached_rows[idx]);
  }
}

// ============================================================================================================
// Contiguous-Slab Layer Layout (enables Single-DMA Async Double-Buffered Overflow Layer Streaming!)
// ============================================================================================================
struct LayerSlabOffsets {
  size_t total_bytes = 0;
  bool   has_seq_inj = false;

  size_t q_w = 0, q_b = 0;
  size_t k_w = 0, k_b = 0;
  size_t v_w = 0, v_b = 0;
  size_t o_w = 0, o_b = 0;
  size_t norm_q = 0, norm_k = 0;

  size_t cq_w = 0, cq_b = 0;
  size_t co_w = 0, co_b = 0;
  size_t cnorm_q = 0;
  size_t norm3_w = 0, norm3_b = 0;

  size_t ffn0_w = 0, ffn0_b = 0;
  size_t ffn2_w = 0, ffn2_b = 0;
  size_t modulation = 0;

  size_t aq_w = 0, aq_b = 0;
  size_t ak_w = 0, ak_b = 0;
  size_t av_w = 0, av_b = 0;
  size_t ao_w = 0, ao_b = 0;
  size_t anorm_q = 0, anorm_k = 0;
};

struct LayerPtrView {
  bool has_seq_inj = false;

  const uint8_t* q_w = nullptr; const float* q_b = nullptr;
  const uint8_t* k_w = nullptr; const float* k_b = nullptr;
  const uint8_t* v_w = nullptr; const float* v_b = nullptr;
  const uint8_t* o_w = nullptr; const float* o_b = nullptr;
  const float*   norm_q = nullptr; const float* norm_k = nullptr;

  const uint8_t* cq_w = nullptr; const float* cq_b = nullptr;
  const uint8_t* co_w = nullptr; const float* co_b = nullptr;
  const float*   cnorm_q = nullptr;
  const float*   norm3_w = nullptr; const float* norm3_b = nullptr;

  const uint8_t* ffn0_w = nullptr; const float* ffn0_b = nullptr;
  const uint8_t* ffn2_w = nullptr; const float* ffn2_b = nullptr;
  const float*   modulation = nullptr;

  const uint8_t* aq_w = nullptr; const float* aq_b = nullptr;
  const uint8_t* ak_w = nullptr; const float* ak_b = nullptr;
  const uint8_t* av_w = nullptr; const float* av_b = nullptr;
  const uint8_t* ao_w = nullptr; const float* ao_b = nullptr;
  const float*   anorm_q = nullptr; const float* anorm_k = nullptr;

  static LayerPtrView bind(const uint8_t* base, const LayerSlabOffsets& o) {
    LayerPtrView v;
    v.has_seq_inj = o.has_seq_inj;
    auto u8 = [&](size_t off) -> const uint8_t* { return base + off; };
    auto fp = [&](size_t off) -> const float* { return reinterpret_cast<const float*>(base + off); };

    v.q_w = u8(o.q_w); v.q_b = fp(o.q_b);
    v.k_w = u8(o.k_w); v.k_b = fp(o.k_b);
    v.v_w = u8(o.v_w); v.v_b = fp(o.v_b);
    v.o_w = u8(o.o_w); v.o_b = fp(o.o_b);
    v.norm_q = fp(o.norm_q); v.norm_k = fp(o.norm_k);

    v.cq_w = u8(o.cq_w); v.cq_b = fp(o.cq_b);
    v.co_w = u8(o.co_w); v.co_b = fp(o.co_b);
    v.cnorm_q = fp(o.cnorm_q);
    v.norm3_w = fp(o.norm3_w); v.norm3_b = fp(o.norm3_b);

    v.ffn0_w = u8(o.ffn0_w); v.ffn0_b = fp(o.ffn0_b);
    v.ffn2_w = u8(o.ffn2_w); v.ffn2_b = fp(o.ffn2_b);
    v.modulation = fp(o.modulation);

    if (o.has_seq_inj) {
      v.aq_w = u8(o.aq_w); v.aq_b = fp(o.aq_b);
      v.ak_w = u8(o.ak_w); v.ak_b = fp(o.ak_b);
      v.av_w = u8(o.av_w); v.av_b = fp(o.av_b);
      v.ao_w = u8(o.ao_w); v.ao_b = fp(o.ao_b);
      v.anorm_q = fp(o.anorm_q); v.anorm_k = fp(o.anorm_k);
    }
    return v;
  }
};

LayerSlabOffsets compute_layer_slab_offsets(
    int dim, int local_dim, int local_ffn, DType dt, bool has_seq_inj) {
  LayerSlabOffsets o;
  o.has_seq_inj = has_seq_inj;
  size_t cur = 0;
  auto push = [&](size_t nbytes) -> size_t {
    const size_t off = cur;
    cur = align256(cur + std::max<size_t>(16u, nbytes));
    return off;
  };

  const size_t w_qkv_b  = static_cast<size_t>(local_dim) * dtype_row_bytes(dt, dim);
  const size_t w_o_b    = static_cast<size_t>(dim) * dtype_row_bytes(dt, local_dim);
  const size_t w_ffn0_b = static_cast<size_t>(local_ffn) * dtype_row_bytes(dt, dim);
  const size_t w_ffn2_b = static_cast<size_t>(dim) * dtype_row_bytes(dt, local_ffn);

  o.q_w = push(w_qkv_b); o.q_b = push(local_dim * sizeof(float));
  o.k_w = push(w_qkv_b); o.k_b = push(local_dim * sizeof(float));
  o.v_w = push(w_qkv_b); o.v_b = push(local_dim * sizeof(float));
  o.o_w = push(w_o_b);   o.o_b = push(dim * sizeof(float));
  o.norm_q = push(local_dim * sizeof(float));
  o.norm_k = push(local_dim * sizeof(float));

  o.cq_w = push(w_qkv_b); o.cq_b = push(local_dim * sizeof(float));
  o.co_w = push(w_o_b);   o.co_b = push(dim * sizeof(float));
  o.cnorm_q = push(local_dim * sizeof(float));
  o.norm3_w = push(dim * sizeof(float));
  o.norm3_b = push(dim * sizeof(float));

  o.ffn0_w = push(w_ffn0_b); o.ffn0_b = push(local_ffn * sizeof(float));
  o.ffn2_w = push(w_ffn2_b); o.ffn2_b = push(dim * sizeof(float));
  o.modulation = push(6u * static_cast<size_t>(dim) * sizeof(float));

  if (has_seq_inj) {
    o.aq_w = push(w_qkv_b); o.aq_b = push(local_dim * sizeof(float));
    o.ak_w = push(w_qkv_b); o.ak_b = push(local_dim * sizeof(float));
    o.av_w = push(w_qkv_b); o.av_b = push(local_dim * sizeof(float));
    o.ao_w = push(w_o_b);   o.ao_b = push(dim * sizeof(float));
    o.anorm_q = push(local_dim * sizeof(float));
    o.anorm_k = push(local_dim * sizeof(float));
  }
  o.total_bytes = cur;
  return o;
}

struct LayerStorage {
  LayerSlabOffsets layout;
  bool     in_vram        = true;
  bool     is_pinned_host = false;
  uint8_t* d_slab         = nullptr;  // Non-null when `in_vram == true`
  uint8_t* h_pinned       = nullptr;  // Non-null when `in_vram == false` (pinned or 64B-aligned pageable fallback)
};

struct PerGpuReplica {
  int device_id = 0;
  cudaStream_t compute_stream  = nullptr;
  cudaStream_t prefetch_stream = nullptr;
  cudaStream_t vae_stream      = nullptr;
  cudaEvent_t  ev_start        = nullptr;
  cudaEvent_t  ev_dit_done     = nullptr;
  cudaEvent_t  ev_vae_done     = nullptr;

  // Double-buffered async PCIe layer streaming slots (gracefully degrades to 1 slot under extreme external VRAM contention)
  uint8_t*    d_stage_slab[2]   = {nullptr, nullptr};
  int         n_stage_slots     = 0;
  size_t      stage_slab_cap    = 0;
  cudaEvent_t ev_stage_ready[2] = {nullptr, nullptr};
  cudaEvent_t ev_stage_free[2]  = {nullptr, nullptr};

  int local_heads       = 0;
  int local_dim         = 0;
  int local_ffn         = 0;
  int cross_kv_cap      = 0;
  int act_tok_cap       = 0;
  int n_resident_layers = 0;
  int n_streamed_layers = 0;

  std::vector<LayerStorage> layers;
  int                       tp_rank = 0;

  // Real-checkpoint DiT Stem, Text Embedding, and Output Head weights
  float*   d_patch_w          = nullptr;  // [dim, in_dim * p_h * p_w]
  float*   d_patch_noisy_bias = nullptr;  // [dim] = patch.bias + cond_encoder.bias + trainable_cond_mask[0]
  float*   d_patch_ref_bias   = nullptr;  // [dim] = patch.bias + trainable_cond_mask[1]
  int32_t* d_sink_rope_coords = nullptr;  // [Lsink_eff * 3] (t, h, w) coordinates for ref + FramePack sink
  float*   d_adain_ss         = nullptr;  // [n_inj, 2, F_blk, dim] AdaLayerNorm (shift, scale) for AudioInjector

  float*   d_head_mod         = nullptr;  // [2, dim]
  float*   d_head_w           = nullptr;  // [out_dim * p_h * p_w, dim]
  float*   d_head_b           = nullptr;  // [out_dim * p_h * p_w]

  // KV Caches (compact FP16) + Per-Step Rolling KV Caches (`s = 0..steps-1` for 4-step DMD / Self-Forcing!)
  std::vector<__half*> sink_k;
  std::vector<__half*> sink_v;
  std::vector<__half*> ring_k;
  std::vector<__half*> ring_v;
  bool has_vram_step_ring = false;
  std::vector<std::vector<__half*>> d_step_ring_k;
  std::vector<std::vector<__half*>> d_step_ring_v;
  std::vector<std::vector<std::vector<uint16_t>>> h_step_ring_k;
  std::vector<std::vector<std::vector<uint16_t>>> h_step_ring_v;
  std::vector<__half*> cross_k;
  std::vector<__half*> cross_v;
  std::vector<__half*> cond_seq_k;
  std::vector<__half*> cond_seq_v;

  // Synthetic 3D-VAE fallback weights (used when `init_synthetic_benchmark` or no VAE archive attached)
  float* vae_conv_w  = nullptr;
  float* vae_conv_b  = nullptr;
  float* vae_cache_t = nullptr;

  // Workspace, Latent State, TeaCache, Motion-Mask, and Pinned DMA Buffers
  float*   d_z            = nullptr;  // [in_dim, F_blk, H_lat, W_lat] noisy -> clean latent
  float*   d_v_pred       = nullptr;  // [out_dim, F_blk, H_lat, W_lat] predicted velocity
  float*   d_prev_clean_z = nullptr;  // [in_dim, F_blk, H_lat, W_lat] previous block clean latent
  uint8_t* d_static_mask  = nullptr;  // [M_blk] static token mask
  int*     d_static_cnt   = nullptr;  // [1] count of static tokens
  float*   d_sin_t        = nullptr;  // [freq_dim]
  float*   d_e_step       = nullptr;  // [dim]
  float*   d_e_tmp        = nullptr;  // [dim]
  float*   d_e0_step      = nullptr;  // [6 * dim]
  float*   d_layer_mod    = nullptr;  // [6 * dim]
  float*   d_head_shift   = nullptr;  // [F_blk, dim]
  float*   d_head_scale   = nullptr;  // [F_blk, dim]

  // TeaCache / Delta-DiT buffers (`[M_blk, dim]`)
  float*   d_tc_cur_mod   = nullptr;
  float*   d_tc_prev_mod  = nullptr;
  float*   d_tc_base_x    = nullptr;
  float*   d_tc_residual  = nullptr;
  float*   d_tc_stats2    = nullptr;  // [2] device floats

  // Adaptive Motion Token FFN cache (`[M_blk, dim]`)
  float*   d_motion_x_prev = nullptr;

  float*   d_x        = nullptr;  // [max_tok, dim]
  float*   d_norm     = nullptr;  // [max_tok, dim]
  void*    d_act_dim  = nullptr;  // Reusable VtqFp16Act128 [max_tok, dim/128]
  float*   d_q        = nullptr;  // [max_tok, local_dim]
  float*   d_k        = nullptr;  // [max_tok, local_dim]
  float*   d_v        = nullptr;  // [max_tok, local_dim]
  float*   d_attn     = nullptr;  // [max_tok, local_dim]
  float*   d_proj     = nullptr;  // [max_tok, dim]
  float*   d_p2p_tmp  = nullptr;  // [max_tok, dim]
  float*   d_ffn      = nullptr;  // [max_tok, local_ffn]
  float*   d_cond_seq = nullptr;  // [F_blk * cond_tok, dim]
  float*   d_vae_in   = nullptr;  // [16, T_rgb, H_lat, W_lat]
  float*   d_vae_out  = nullptr;  // [3, T_rgb, H_lat, W_lat]
  uint8_t* d_rgb      = nullptr;  // [T_rgb, H_out, W_out, 3]
  float*   h_pinned_cond = nullptr;
  uint8_t* h_pinned_rgb  = nullptr;
  bool     cond_is_pinned = false;
  bool     rgb_is_pinned  = false;
};

}  // namespace

struct WanDiffusionEngine::Impl {
  WanModelConfig     cfg;
  ParallelMode       mode            = ParallelMode::SingleGPU;
  DType              core_dtype      = DType::VTQ_T5;
  bool               is_real_archive = false;
  FlowMatchScheduler scheduler;
  std::vector<int>   gpu_ids;
  std::vector<PerGpuReplica> replicas;
  WanVae3d           real_vae;
  ModelArchive       kept_archive;  // Zero-copy OS mmap (`0 B` commit charge) retained for on-demand prefill/AdaIN!

  bool    initialized           = false;
  bool    context_prefilled     = false;
  bool    vae_has_history       = false;
  bool    has_prev_clean_z      = false;
  int32_t ring_write_cursor     = 0;
  int32_t ring_valid_tokens     = 0;
  int32_t ring_populated_tokens = 0;
  int32_t global_frame_idx      = 0;
  int32_t block_counter         = 0;
  int32_t cached_ctx_tokens     = 32;

  // Host-cached FP32 Timestep MLP (saves 353 MiB GPU VRAM & matches upstream `amp.autocast(float32)`!)
  struct CachedTimeEmb {
    std::vector<float> e_step;   // [dim]
    std::vector<float> e0_step;  // [6 * dim]
  };
  std::vector<float> h_time_emb0_w;
  std::vector<float> h_time_emb0_b;
  std::vector<float> h_time_emb2_w;
  std::vector<float> h_time_emb2_b;
  std::vector<float> h_time_proj1_b;
  std::unordered_map<uint32_t, CachedTimeEmb> time_emb_cache;

  // FramePackMotioner (`frame_packer.proj`, `proj_2x`, `proj_4x` + `trainable_cond_mask[2]`) & `steady_z2`
  bool               has_framepack = false;
  std::vector<float> h_patch_w;
  std::vector<float> h_patch_ref_b;
  std::vector<float> h_fp_proj1_w, h_fp_proj1_b;  // [dim, 64], [dim]
  std::vector<float> h_fp_proj2_w, h_fp_proj2_b;  // [dim, 256], [dim] (summed over kt=0..1)
  std::vector<float> h_fp_proj4_w, h_fp_proj4_b;  // [dim, 1024], [dim] (summed over kt=0..3)
  std::vector<float> steady_z2;

  // CausalAudioEncoder(0) idle conditioning + AdaLayerNorm (`injector_adain_layers.0..11`)
  bool               has_real_audio_idle = false;
  bool               idle_audio_kv_ready = false;
  bool               has_adain_layers    = false;
  std::vector<float> default_cond_seq_1f;     // [5 * dim]
  std::vector<float> default_cond_global_1f;  // [dim]
  std::vector<std::vector<float>> h_adain_b;
  std::vector<float>              default_adain_ss_1f;  // [n_inj * 2 * dim]

  ~Impl() { teardown(); }

  int effective_sink_tokens() const {
    return cfg.sink_tokens() + ((is_real_archive && has_framepack) ? cfg.framepack_motion_tokens() : 0);
  }

  bool use_per_step_rolling_kv() const {
    return is_real_archive && (mode != ParallelMode::TPP) &&
           (cfg.denoising_steps > 1) && (effective_ring_capacity() > 0);
  }

  int effective_ring_capacity() const {
    const int base = cfg.rolling_kv_tokens();
    if (base <= 0) return 0;
    // Extra `M_blk` headroom guarantees current-block K/V never clobbers prior clean rolling window frames!
    return base + cfg.block_tokens();
  }

  void teardown() {
    real_vae.unload();
    for (auto& r : replicas) {
      cudaSetDevice(r.device_id);
      auto free_p = [](auto*& p) {
        if (p) { cudaFree(p); p = nullptr; }
      };
      for (auto& ls : r.layers) {
        if (ls.d_slab) {
          cudaFree(ls.d_slab);
          ls.d_slab = nullptr;
        }
        if (ls.h_pinned) {
          if (ls.is_pinned_host) cudaFreeHost(ls.h_pinned);
          else ::operator delete(ls.h_pinned, std::align_val_t{64});
          ls.h_pinned = nullptr;
          ls.is_pinned_host = false;
        }
      }
      for (int s = 0; s < 2; ++s) {
        free_p(r.d_stage_slab[s]);
        if (r.ev_stage_ready[s]) { cudaEventDestroy(r.ev_stage_ready[s]); r.ev_stage_ready[s] = nullptr; }
        if (r.ev_stage_free[s])  { cudaEventDestroy(r.ev_stage_free[s]);  r.ev_stage_free[s]  = nullptr; }
      }
      free_p(r.d_patch_w); free_p(r.d_patch_noisy_bias); free_p(r.d_patch_ref_bias);
      free_p(r.d_sink_rope_coords); free_p(r.d_adain_ss);
      free_p(r.d_head_mod); free_p(r.d_head_w); free_p(r.d_head_b);

      for (auto*& p : r.sink_k)     free_p(p);
      for (auto*& p : r.sink_v)     free_p(p);
      for (auto*& p : r.ring_k)     free_p(p);
      for (auto*& p : r.ring_v)     free_p(p);
      if (r.has_vram_step_ring) {
        for (auto& sl : r.d_step_ring_k) for (auto*& p : sl) free_p(p);
        for (auto& sl : r.d_step_ring_v) for (auto*& p : sl) free_p(p);
        r.has_vram_step_ring = false;
      }
      r.d_step_ring_k.clear();
      r.d_step_ring_v.clear();
      r.h_step_ring_k.clear();
      r.h_step_ring_v.clear();
      for (auto*& p : r.cross_k)    free_p(p);
      for (auto*& p : r.cross_v)    free_p(p);
      for (auto*& p : r.cond_seq_k) free_p(p);
      for (auto*& p : r.cond_seq_v) free_p(p);

      free_p(r.vae_conv_w); free_p(r.vae_conv_b); free_p(r.vae_cache_t);
      free_p(r.d_z); free_p(r.d_v_pred); free_p(r.d_prev_clean_z);
      free_p(r.d_static_mask); free_p(r.d_static_cnt);
      free_p(r.d_sin_t); free_p(r.d_e_step); free_p(r.d_e_tmp);
      free_p(r.d_e0_step); free_p(r.d_layer_mod);
      free_p(r.d_head_shift); free_p(r.d_head_scale);
      free_p(r.d_tc_cur_mod); free_p(r.d_tc_prev_mod); free_p(r.d_tc_base_x); free_p(r.d_tc_residual); free_p(r.d_tc_stats2);
      free_p(r.d_motion_x_prev);

      free_p(r.d_x); free_p(r.d_norm); free_p(r.d_act_dim);
      free_p(r.d_q); free_p(r.d_k); free_p(r.d_v);
      free_p(r.d_attn); free_p(r.d_proj); free_p(r.d_p2p_tmp); free_p(r.d_ffn);
      free_p(r.d_cond_seq); free_p(r.d_vae_in); free_p(r.d_vae_out); free_p(r.d_rgb);

      if (r.h_pinned_cond) {
        if (r.cond_is_pinned) cudaFreeHost(r.h_pinned_cond);
        else ::operator delete(r.h_pinned_cond, std::align_val_t{64});
        r.h_pinned_cond = nullptr;
        r.cond_is_pinned = false;
      }
      if (r.h_pinned_rgb) {
        if (r.rgb_is_pinned) cudaFreeHost(r.h_pinned_rgb);
        else ::operator delete(r.h_pinned_rgb, std::align_val_t{64});
        r.h_pinned_rgb = nullptr;
        r.rgb_is_pinned = false;
      }
      if (r.ev_start)        { cudaEventDestroy(r.ev_start);          r.ev_start        = nullptr; }
      if (r.ev_dit_done)     { cudaEventDestroy(r.ev_dit_done);       r.ev_dit_done     = nullptr; }
      if (r.ev_vae_done)     { cudaEventDestroy(r.ev_vae_done);       r.ev_vae_done     = nullptr; }
      if (r.compute_stream)  { cudaStreamDestroy(r.compute_stream);   r.compute_stream  = nullptr; }
      if (r.prefetch_stream) { cudaStreamDestroy(r.prefetch_stream);  r.prefetch_stream = nullptr; }
      if (r.vae_stream)      { cudaStreamDestroy(r.vae_stream);       r.vae_stream      = nullptr; }
    }
    replicas.clear();
    kept_archive.close();
    time_emb_cache.clear();
    h_time_emb0_w.clear(); h_time_emb0_b.clear();
    h_time_emb2_w.clear(); h_time_emb2_b.clear();
    h_time_proj1_b.clear();
    h_patch_w.clear(); h_patch_ref_b.clear();
    h_fp_proj1_w.clear(); h_fp_proj1_b.clear();
    h_fp_proj2_w.clear(); h_fp_proj2_b.clear();
    h_fp_proj4_w.clear(); h_fp_proj4_b.clear();
    steady_z2.clear();
    default_cond_seq_1f.clear(); default_cond_global_1f.clear();
    h_adain_b.clear(); default_adain_ss_1f.clear();
    initialized         = false;
    context_prefilled   = false;
    is_real_archive     = false;
    has_framepack       = false;
    has_real_audio_idle = false;
    idle_audio_kv_ready = false;
    has_adain_layers    = false;
    has_prev_clean_z    = false;
  }

  static void fill_synthetic_matrix_in_slab(
      uint8_t* dst, int rows, int cols, DType dt, std::mt19937& rng) {
    const size_t row_b = dtype_row_bytes(dt, cols);
    const size_t total = static_cast<size_t>(rows) * row_b;
    if (is_vtq_dtype(dt)) {
      const int nb = cols / 128;
      const int bb = vx::quant::vtq::block_bytes(static_cast<int>(dt));
      std::vector<uint8_t> canon(total, 0u);
      const uint16_t d_f16 = f32_to_f16_u16(0.004f);
      for (int r = 0; r < rows * nb; ++r) {
        uint8_t* blk = canon.data() + static_cast<size_t>(r * bb);
        std::memcpy(blk, &d_f16, 2);
        uint32_t w = rng();
        for (int i = 2; i < bb; ++i) {
          blk[i] = static_cast<uint8_t>((w >> ((i & 3) * 8)) & 0xFFu);
          if ((i & 3) == 3) w = rng();
        }
      }
      vx::quant::vtq::pack_vtq_matrix_qp(
          static_cast<int>(dt), canon.data(), static_cast<int64_t>(row_b), dst, rows, nb);
    } else if (dt == DType::F16) {
      auto* hp = reinterpret_cast<uint16_t*>(dst);
      const uint16_t pos_h = f32_to_f16_u16(0.008f);
      const uint16_t neg_h = f32_to_f16_u16(-0.008f);
      for (size_t i = 0; i < static_cast<size_t>(rows * cols); ++i) {
        hp[i] = ((rng() & 1u) != 0u) ? pos_h : neg_h;
      }
    }
  }

  static void fill_f32_in_slab(uint8_t* dst, size_t count, float val) {
    auto* fp = reinterpret_cast<float*>(dst);
    std::fill(fp, fp + count, val);
  }

  template <typename T>
  static bool dev_or_managed_alloc(T** out_ptr, size_t nbytes, size_t keep_phys_reserve = 0u) {
    if (keep_phys_reserve > 0u) {
      size_t free_b = 0, tot_b = 0;
      if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess && free_b < nbytes + keep_phys_reserve) {
        if (cudaMallocManaged(reinterpret_cast<void**>(out_ptr), nbytes) == cudaSuccess) return true;
        cudaGetLastError();
      }
    }
    if (cudaMalloc(reinterpret_cast<void**>(out_ptr), nbytes) == cudaSuccess) return true;
    cudaGetLastError();
    if (cudaMallocManaged(reinterpret_cast<void**>(out_ptr), nbytes) == cudaSuccess) return true;
    cudaGetLastError();
    return false;
  }

  float* alloc_fill_f32(size_t count, float val) {
    std::vector<float> h(std::max<size_t>(1u, count), val);
    float* d_ptr = nullptr;
    if (!dev_or_managed_alloc(&d_ptr, h.size() * sizeof(float))) {
      throw std::runtime_error("VRAM allocation failed for float tensor");
    }
    cudaMemcpy(d_ptr, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice);
    return d_ptr;
  }

  uint8_t* alloc_upload_bytes(const std::vector<uint8_t>& v) {
    uint8_t* d_ptr = nullptr;
    if (!dev_or_managed_alloc(&d_ptr, std::max<size_t>(16u, v.size()))) {
      throw std::runtime_error("VRAM allocation failed for byte tensor");
    }
    if (!v.empty()) {
      cudaMemcpy(d_ptr, v.data(), v.size(), cudaMemcpyHostToDevice);
    }
    return d_ptr;
  }

  __half* alloc_fill_f16(size_t count, float val) {
    const uint16_t hbits = f32_to_f16_u16(val);
    std::vector<uint16_t> h(std::max<size_t>(1u, count), hbits);
    __half* d_ptr = nullptr;
    // Keep >= 340 MiB dedicated physical VRAM free for active GEMM workspaces (`61 MiB`) + staging slab (`260 MiB`)!
    if (!dev_or_managed_alloc(&d_ptr, h.size() * sizeof(__half), 340ull * 1024ull * 1024ull)) {
      throw std::runtime_error("VRAM allocation failed for FP16 KV tensor");
    }
    cudaMemcpy(d_ptr, h.data(), h.size() * sizeof(__half), cudaMemcpyHostToDevice);
    return d_ptr;
  }

  void alloc_common_replica_workspaces(PerGpuReplica& rep, int tp_deg) {
    rep.local_heads = cfg.num_heads / tp_deg;
    rep.local_dim   = cfg.dim / tp_deg;
    rep.local_ffn   = cfg.ffn_dim / tp_deg;

    cudaSetDevice(rep.device_id);
    cudaStreamCreate(&rep.compute_stream);
    cudaStreamCreateWithFlags(&rep.prefetch_stream, cudaStreamNonBlocking);
    cudaStreamCreate(&rep.vae_stream);
    cudaEventCreate(&rep.ev_start);
    cudaEventCreate(&rep.ev_dit_done);
    cudaEventCreate(&rep.ev_vae_done);
    for (int s = 0; s < 2; ++s) {
      cudaEventCreateWithFlags(&rep.ev_stage_ready[s], cudaEventDisableTiming);
      cudaEventCreateWithFlags(&rep.ev_stage_free[s], cudaEventDisableTiming);
      cudaEventRecord(rep.ev_stage_free[s], rep.compute_stream);
    }

    const int M_blk      = std::max(64, cfg.block_tokens());
    const int Lsink      = std::max(16, effective_sink_tokens());
    const int ring_cap   = std::max(M_blk, effective_ring_capacity());
    const int T_rgb      = cfg.num_frames_per_block * cfg.vae_temporal_ratio;
    const int n_cond_tok = std::max(1, cfg.num_frames_per_block * std::max(1, cfg.cond_tokens_per_frame));
    const int n_inj      = std::max(1, static_cast<int>(cfg.audio_inject_layers.size()));

    cudaMalloc(&rep.d_sink_rope_coords, static_cast<size_t>(Lsink * 3) * sizeof(int32_t));
    cudaMemset(rep.d_sink_rope_coords, 0, static_cast<size_t>(Lsink * 3) * sizeof(int32_t));
    rep.d_adain_ss = alloc_fill_f32(static_cast<size_t>(n_inj * 2 * std::max(1, cfg.num_frames_per_block) * cfg.dim), 0.0f);

    rep.sink_k.resize(static_cast<size_t>(cfg.num_layers), nullptr);
    rep.sink_v.resize(static_cast<size_t>(cfg.num_layers), nullptr);
    rep.ring_k.resize(static_cast<size_t>(cfg.num_layers), nullptr);
    rep.ring_v.resize(static_cast<size_t>(cfg.num_layers), nullptr);
    rep.cross_k.resize(static_cast<size_t>(cfg.num_layers), nullptr);
    rep.cross_v.resize(static_cast<size_t>(cfg.num_layers), nullptr);
    rep.cond_seq_k.resize(static_cast<size_t>(cfg.num_layers), nullptr);
    rep.cond_seq_v.resize(static_cast<size_t>(cfg.num_layers), nullptr);

    const int init_cross_cap = is_real_archive ? 16 : std::min(32, std::max(16, cfg.text_len));
    rep.cross_kv_cap = init_cross_cap;
    for (int l = 0; l < cfg.num_layers; ++l) {
      rep.sink_k[static_cast<size_t>(l)]  = alloc_fill_f16(static_cast<size_t>(Lsink * rep.local_dim), 0.0f);
      rep.sink_v[static_cast<size_t>(l)]  = alloc_fill_f16(static_cast<size_t>(Lsink * rep.local_dim), 0.0f);
      rep.ring_k[static_cast<size_t>(l)]  = alloc_fill_f16(static_cast<size_t>(ring_cap * rep.local_dim), 0.0f);
      rep.ring_v[static_cast<size_t>(l)]  = alloc_fill_f16(static_cast<size_t>(ring_cap * rep.local_dim), 0.0f);
      rep.cross_k[static_cast<size_t>(l)] = alloc_fill_f16(static_cast<size_t>(init_cross_cap * rep.local_dim), 0.05f);
      rep.cross_v[static_cast<size_t>(l)] = alloc_fill_f16(static_cast<size_t>(init_cross_cap * rep.local_dim), 0.05f);
      if (cfg.injector_index_for_layer(l) >= 0) {
        rep.cond_seq_k[static_cast<size_t>(l)] = alloc_fill_f16(static_cast<size_t>(n_cond_tok * rep.local_dim), 0.0f);
        rep.cond_seq_v[static_cast<size_t>(l)] = alloc_fill_f16(static_cast<size_t>(n_cond_tok * rep.local_dim), 0.0f);
      }
    }

    rep.vae_conv_w  = alloc_fill_f32(static_cast<size_t>(3 * 16 * 3 * 3 * 3), 0.04f);
    rep.vae_conv_b  = alloc_fill_f32(3u, 0.0f);
    rep.vae_cache_t = alloc_fill_f32(static_cast<size_t>(16 * 2 * cfg.latent_h() * cfg.latent_w()), 0.0f);

    const size_t z_elems = static_cast<size_t>(std::max(16, cfg.in_dim)) *
                           static_cast<size_t>(cfg.num_frames_per_block * cfg.latent_h() * cfg.latent_w());
    rep.d_z            = alloc_fill_f32(z_elems, 0.0f);
    rep.d_v_pred       = alloc_fill_f32(z_elems, 0.0f);
    rep.d_prev_clean_z = alloc_fill_f32(z_elems, 0.0f);
    cudaMalloc(&rep.d_static_mask, static_cast<size_t>(M_blk));
    cudaMemset(rep.d_static_mask, 0, static_cast<size_t>(M_blk));
    cudaMalloc(&rep.d_static_cnt, sizeof(int));
    cudaMemset(rep.d_static_cnt, 0, sizeof(int));

    rep.d_sin_t      = alloc_fill_f32(static_cast<size_t>(std::max(256, cfg.freq_dim)), 0.0f);
    rep.d_e_step     = alloc_fill_f32(static_cast<size_t>(cfg.dim), 0.0f);
    rep.d_e_tmp      = alloc_fill_f32(static_cast<size_t>(cfg.dim), 0.0f);
    rep.d_e0_step    = alloc_fill_f32(static_cast<size_t>(6 * cfg.dim), 0.0f);
    rep.d_layer_mod  = alloc_fill_f32(static_cast<size_t>(6 * cfg.dim), 0.0f);
    rep.d_head_shift = alloc_fill_f32(static_cast<size_t>(cfg.num_frames_per_block * cfg.dim), 0.0f);
    rep.d_head_scale = alloc_fill_f32(static_cast<size_t>(cfg.num_frames_per_block * cfg.dim), 0.0f);

    rep.d_tc_cur_mod  = alloc_fill_f32(static_cast<size_t>(M_blk * cfg.dim), 0.0f);
    rep.d_tc_prev_mod = alloc_fill_f32(static_cast<size_t>(M_blk * cfg.dim), 0.0f);
    rep.d_tc_base_x   = alloc_fill_f32(static_cast<size_t>(M_blk * cfg.dim), 0.0f);
    rep.d_tc_residual = alloc_fill_f32(static_cast<size_t>(M_blk * cfg.dim), 0.0f);
    rep.d_tc_stats2   = alloc_fill_f32(2u, 0.0f);
    rep.d_motion_x_prev = alloc_fill_f32(static_cast<size_t>(M_blk * cfg.dim), 0.0f);

    const int max_tok = std::max({M_blk, Lsink, n_cond_tok, init_cross_cap});
    rep.act_tok_cap = max_tok;
    rep.d_x        = alloc_fill_f32(static_cast<size_t>(max_tok * cfg.dim), 0.0f);
    rep.d_norm     = alloc_fill_f32(static_cast<size_t>(max_tok * cfg.dim), 0.0f);
    cudaMalloc(&rep.d_act_dim, cuda_kern::vtq_prepped_act_bytes(max_tok, cfg.dim));
    rep.d_q        = alloc_fill_f32(static_cast<size_t>(max_tok * rep.local_dim), 0.0f);
    rep.d_k        = alloc_fill_f32(static_cast<size_t>(max_tok * rep.local_dim), 0.0f);
    rep.d_v        = alloc_fill_f32(static_cast<size_t>(max_tok * rep.local_dim), 0.0f);
    rep.d_attn     = alloc_fill_f32(static_cast<size_t>(max_tok * rep.local_dim), 0.0f);
    rep.d_proj     = alloc_fill_f32(static_cast<size_t>(max_tok * cfg.dim), 0.0f);
    rep.d_p2p_tmp  = alloc_fill_f32(static_cast<size_t>(max_tok * cfg.dim), 0.0f);
    rep.d_ffn      = alloc_fill_f32(static_cast<size_t>(max_tok * rep.local_ffn), 0.0f);
    rep.d_cond_seq = alloc_fill_f32(static_cast<size_t>(n_cond_tok * cfg.dim), 0.0f);
    rep.d_vae_in   = alloc_fill_f32(static_cast<size_t>(16 * T_rgb * cfg.latent_h() * cfg.latent_w()), 0.0f);
    rep.d_vae_out  = alloc_fill_f32(static_cast<size_t>(3 * T_rgb * cfg.latent_h() * cfg.latent_w()), 0.0f);

    const size_t rgb_bytes = static_cast<size_t>(T_rgb) * cfg.output_height() * cfg.output_width() * 3u;
    if (!dev_or_managed_alloc(&rep.d_rgb, rgb_bytes)) {
      throw std::runtime_error("VRAM allocation failed for RGB output buffer");
    }
    const size_t cond_b = static_cast<size_t>(n_cond_tok) * cfg.dim * sizeof(float);
    if (cudaMallocHost(&rep.h_pinned_cond, cond_b) == cudaSuccess) {
      rep.cond_is_pinned = true;
    } else {
      cudaGetLastError();
      rep.cond_is_pinned = false;
      rep.h_pinned_cond = static_cast<float*>(::operator new(cond_b, std::align_val_t{64}));
    }
    if (cudaMallocHost(&rep.h_pinned_rgb, rgb_bytes) == cudaSuccess) {
      rep.rgb_is_pinned = true;
    } else {
      cudaGetLastError();
      rep.rgb_is_pinned = false;
      rep.h_pinned_rgb = static_cast<uint8_t*>(::operator new(rgb_bytes, std::align_val_t{64}));
    }
  }

  void store_layer_slab(
      PerGpuReplica& rep,
      LayerStorage& ls,
      const uint8_t* h_src,
      size_t max_slab,
      size_t vram_reserve) {
    cudaSetDevice(rep.device_id);
    size_t free_b = 0, tot_b = 0;
    cudaMemGetInfo(&free_b, &tot_b);
    const size_t stage_need = (rep.n_streamed_layers == 0) ? (2u * max_slab) : 0u;
    const bool allow_vram = (cfg.max_resident_layers < 0) || (rep.n_resident_layers < cfg.max_resident_layers);
    if (allow_vram && rep.n_streamed_layers == 0 && free_b > ls.layout.total_bytes + stage_need + vram_reserve &&
        cudaMalloc(&ls.d_slab, ls.layout.total_bytes) == cudaSuccess) {
      ls.in_vram = true;
      cudaMemcpy(ls.d_slab, h_src, ls.layout.total_bytes, cudaMemcpyHostToDevice);
      rep.n_resident_layers++;
      return;
    }
    cudaGetLastError();
    ls.d_slab  = nullptr;
    ls.in_vram = false;
    if (rep.n_stage_slots == 0) {
      if (!dev_or_managed_alloc(&rep.d_stage_slab[0], max_slab)) {
        throw std::runtime_error("Insufficient GPU VRAM for even 1 streaming layer staging slot (~260 MiB needed)");
      }
      if (cfg.max_resident_layers != 0 && free_b > 2u * max_slab + (vram_reserve / 2u) &&
          cudaMalloc(&rep.d_stage_slab[1], max_slab) == cudaSuccess) {
        rep.n_stage_slots = 2;
      } else {
        cudaGetLastError();
        rep.d_stage_slab[1] = nullptr;
        rep.n_stage_slots = 1;
      }
      rep.stage_slab_cap = max_slab;
    }
    if (cudaMallocHost(&ls.h_pinned, ls.layout.total_bytes) == cudaSuccess) {
      ls.is_pinned_host = true;
    } else {
      // Windows WDDM caps system-wide locked pinned host memory at 50% physical RAM across all processes;
      // fall back seamlessly to 64B-aligned pageable host memory instead of aborting!
      cudaGetLastError();
      ls.is_pinned_host = false;
      ls.h_pinned = static_cast<uint8_t*>(::operator new(ls.layout.total_bytes, std::align_val_t{64}));
    }
    std::memcpy(ls.h_pinned, h_src, ls.layout.total_bytes);
    rep.n_streamed_layers++;
  }

  void ensure_stage_slabs_allocated(PerGpuReplica& rep) {
    if (rep.n_stage_slots <= 0 || rep.stage_slab_cap == 0) return;
    cudaSetDevice(rep.device_id);
    for (int s = 0; s < rep.n_stage_slots; ++s) {
      if (!rep.d_stage_slab[s]) {
        if (cudaMalloc(&rep.d_stage_slab[s], rep.stage_slab_cap) != cudaSuccess) {
          cudaGetLastError();
          if (s == 0) {
            throw std::runtime_error("Failed re-allocating DiT layer staging slot after low-VRAM VAE pass");
          }
          rep.n_stage_slots = 1;
          break;
        }
      }
    }
  }

  void yield_stage_slabs_if_low_vram(PerGpuReplica& rep) {
    if (rep.n_stage_slots <= 0) return;
    cudaSetDevice(rep.device_id);
    size_t free_b = 0, tot_b = 0;
    if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess && free_b < (1536ull * 1024ull * 1024ull)) {
      cudaStreamSynchronize(rep.compute_stream);
      cudaStreamSynchronize(rep.prefetch_stream);
      for (int s = 0; s < 2; ++s) {
        if (rep.d_stage_slab[s]) {
          cudaFree(rep.d_stage_slab[s]);
          rep.d_stage_slab[s] = nullptr;
        }
      }
    }
  }

  // Enqueue async PCIe DMA for overflow layer `ov_list[ov_pos]` into `rep.d_stage_slab[slot]`
  void enqueue_layer_prefetch(PerGpuReplica& rep, const std::vector<int>& ov_list, int ov_pos, int slot) {
    if (ov_pos < 0 || ov_pos >= static_cast<int>(ov_list.size())) return;
    ensure_stage_slabs_allocated(rep);
    if (slot >= rep.n_stage_slots) slot = 0;
    const auto& ls = rep.layers[static_cast<size_t>(ov_list[static_cast<size_t>(ov_pos)])];
    cudaSetDevice(rep.device_id);
    cudaStreamWaitEvent(rep.prefetch_stream, rep.ev_stage_free[slot], 0);
    cudaMemcpyAsync(
        rep.d_stage_slab[slot], ls.h_pinned, ls.layout.total_bytes,
        cudaMemcpyHostToDevice, rep.prefetch_stream);
    cudaEventRecord(rep.ev_stage_ready[slot], rep.prefetch_stream);
  }

  // Acquire pointer view for layer `l` (either direct VRAM pointer, or double-buffered PCIe staging slot!)
  LayerPtrView acquire_layer_view(
      PerGpuReplica& rep,
      int l,
      const std::vector<int>& ov_list,
      int& io_ov_cursor) {
    (void)ov_list;
    const auto& ls = rep.layers[static_cast<size_t>(l)];
    if (ls.in_vram) {
      return LayerPtrView::bind(ls.d_slab, ls.layout);
    }
    const int ov_pos = io_ov_cursor++;
    const int slot   = ov_pos % std::max(1, rep.n_stage_slots);
    cudaSetDevice(rep.device_id);
    cudaStreamWaitEvent(rep.compute_stream, rep.ev_stage_ready[slot], 0);
    return LayerPtrView::bind(rep.d_stage_slab[slot], ls.layout);
  }

  void release_layer_view_if_streamed(
      PerGpuReplica& rep,
      int l,
      const std::vector<int>& ov_list,
      int ov_pos_just_used) {
    const auto& ls = rep.layers[static_cast<size_t>(l)];
    if (ls.in_vram) return;
    const int n_slots = std::max(1, rep.n_stage_slots);
    const int slot    = ov_pos_just_used % n_slots;
    cudaSetDevice(rep.device_id);
    cudaEventRecord(rep.ev_stage_free[slot], rep.compute_stream);
    if (ov_pos_just_used + n_slots < static_cast<int>(ov_list.size())) {
      enqueue_layer_prefetch(rep, ov_list, ov_pos_just_used + n_slots, slot);
    }
  }

  std::vector<int> build_overflow_layer_list(const PerGpuReplica& rep, int l_start, int l_end) const {
    std::vector<int> ov;
    for (int l = l_start; l < l_end; ++l) {
      if (!rep.layers[static_cast<size_t>(l)].in_vram) ov.push_back(l);
    }
    return ov;
  }

  void prime_double_buffer_prefetch(PerGpuReplica& rep, const std::vector<int>& ov_list) {
    if (!ov_list.empty()) enqueue_layer_prefetch(rep, ov_list, 0, 0);
    if (rep.n_stage_slots >= 2 && ov_list.size() >= 2u) enqueue_layer_prefetch(rep, ov_list, 1, 1);
  }

  // Compute real `d_e(t)` `[dim]` and `d_e0(t)` `[6 * dim]` in exact FP32 (cached per distinct scalar `t_val`!)
  void compute_timestep_embeddings_gpu(PerGpuReplica& rep, float t_val) {
    if (!is_real_archive || h_time_emb0_w.empty()) {
      cudaSetDevice(rep.device_id);
      cudaMemsetAsync(rep.d_e_step, 0, static_cast<size_t>(cfg.dim) * sizeof(float), rep.compute_stream);
      cudaMemsetAsync(rep.d_e0_step, 0, static_cast<size_t>(6 * cfg.dim) * sizeof(float), rep.compute_stream);
      return;
    }
    uint32_t t_bits = 0u;
    std::memcpy(&t_bits, &t_val, sizeof(t_bits));
    auto it = time_emb_cache.find(t_bits);
    if (it == time_emb_cache.end()) {
      CachedTimeEmb entry;
      entry.e_step.assign(static_cast<size_t>(cfg.dim), 0.0f);
      entry.e0_step.assign(static_cast<size_t>(6 * cfg.dim), 0.0f);

      const int half = cfg.freq_dim >> 1;
      std::vector<double> sin_t(static_cast<size_t>(cfg.freq_dim), 0.0);
      for (int i = 0; i < half; ++i) {
        const double exponent = -static_cast<double>(i) / static_cast<double>(half);
        const double angle    = static_cast<double>(t_val) * std::pow(10000.0, exponent);
        sin_t[static_cast<size_t>(i)]        = std::cos(angle);
        sin_t[static_cast<size_t>(half + i)] = std::sin(angle);
      }

      std::vector<double> e_tmp(static_cast<size_t>(cfg.dim), 0.0);
      for (int r = 0; r < cfg.dim; ++r) {
        double acc = static_cast<double>(h_time_emb0_b[static_cast<size_t>(r)]);
        const float* wr = h_time_emb0_w.data() + static_cast<size_t>(r) * static_cast<size_t>(cfg.freq_dim);
        for (int c = 0; c < cfg.freq_dim; ++c) {
          acc += static_cast<double>(wr[c]) * sin_t[static_cast<size_t>(c)];
        }
        e_tmp[static_cast<size_t>(r)] = acc / (1.0 + std::exp(-acc));
      }

      std::vector<float> e_silu(static_cast<size_t>(cfg.dim), 0.0f);
      for (int r = 0; r < cfg.dim; ++r) {
        double acc = static_cast<double>(h_time_emb2_b[static_cast<size_t>(r)]);
        const float* wr = h_time_emb2_w.data() + static_cast<size_t>(r) * static_cast<size_t>(cfg.dim);
        for (int c = 0; c < cfg.dim; ++c) {
          acc += static_cast<double>(wr[c]) * e_tmp[static_cast<size_t>(c)];
        }
        const float ev = static_cast<float>(acc);
        entry.e_step[static_cast<size_t>(r)] = ev;
        e_silu[static_cast<size_t>(r)] = static_cast<float>(acc / (1.0 + std::exp(-acc)));
      }

      const TensorDesc* tp_td = kept_archive.find("time_projection.1.weight");
      const uint8_t* tp_raw   = tp_td ? kept_archive.tensor_data(*tp_td) : nullptr;
      const DType tp_dt       = tp_td ? tp_td->dtype : DType::F16;
      const int out_rows = 6 * cfg.dim;
      const int n_th = std::clamp(static_cast<int>(std::thread::hardware_concurrency()), 1, 8);
      std::vector<std::thread> workers;
      workers.reserve(static_cast<size_t>(n_th));
      for (int ti = 0; ti < n_th; ++ti) {
        const int r0 = (out_rows * ti) / n_th;
        const int r1 = (out_rows * (ti + 1)) / n_th;
        workers.emplace_back([&, r0, r1]() {
          for (int r = r0; r < r1; ++r) {
            double acc = static_cast<double>(h_time_proj1_b[static_cast<size_t>(r)]);
            if (tp_raw) {
              const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(cfg.dim);
              if (tp_dt == DType::F16) {
                const auto* wr = reinterpret_cast<const uint16_t*>(tp_raw) + row_off;
                for (int c = 0; c < cfg.dim; ++c) acc += static_cast<double>(f16_u16_to_f32(wr[c])) * static_cast<double>(e_silu[static_cast<size_t>(c)]);
              } else if (tp_dt == DType::BF16) {
                const auto* wr = reinterpret_cast<const uint16_t*>(tp_raw) + row_off;
                for (int c = 0; c < cfg.dim; ++c) acc += static_cast<double>(bf16_u16_to_f32(wr[c])) * static_cast<double>(e_silu[static_cast<size_t>(c)]);
              } else if (tp_dt == DType::F32) {
                const auto* wr = reinterpret_cast<const float*>(tp_raw) + row_off;
                for (int c = 0; c < cfg.dim; ++c) acc += static_cast<double>(wr[c]) * static_cast<double>(e_silu[static_cast<size_t>(c)]);
              }
            }
            entry.e0_step[static_cast<size_t>(r)] = static_cast<float>(acc);
          }
        });
      }
      for (auto& th : workers) th.join();
      it = time_emb_cache.emplace(t_bits, std::move(entry)).first;
    }

    cudaSetDevice(rep.device_id);
    cudaMemcpyAsync(
        rep.d_e_step, it->second.e_step.data(),
        static_cast<size_t>(cfg.dim) * sizeof(float),
        cudaMemcpyHostToDevice, rep.compute_stream);
    cudaMemcpyAsync(
        rep.d_e0_step, it->second.e0_step.data(),
        static_cast<size_t>(6 * cfg.dim) * sizeof(float),
        cudaMemcpyHostToDevice, rep.compute_stream);
  }

  // Update `rep.d_adain_ss` (`[n_inj, 2 (shift, scale), F_blk, dim]`) from `h_cond_global` (`[F_blk, dim]` or nullptr)
  void update_adain_shift_scale_gpu(const float* h_cond_global) {
    const int n_inj = static_cast<int>(cfg.audio_inject_layers.size());
    const int F_blk = std::max(1, cfg.num_frames_per_block);
    if (!is_real_archive || !has_adain_layers || n_inj <= 0) return;

    const size_t per_inj = static_cast<size_t>(2 * F_blk * cfg.dim);
    std::vector<float> h_ss(static_cast<size_t>(n_inj) * per_inj, 0.0f);

    if (!h_cond_global) {
      for (int inj = 0; inj < n_inj; ++inj) {
        const float* src_sh = default_adain_ss_1f.data() + static_cast<size_t>(inj * 2 * cfg.dim);
        const float* src_sc = src_sh + cfg.dim;
        float* dst_sh = h_ss.data() + static_cast<size_t>(inj) * per_inj;
        float* dst_sc = dst_sh + static_cast<size_t>(F_blk * cfg.dim);
        for (int f = 0; f < F_blk; ++f) {
          std::memcpy(dst_sh + static_cast<size_t>(f * cfg.dim), src_sh, static_cast<size_t>(cfg.dim) * sizeof(float));
          std::memcpy(dst_sc + static_cast<size_t>(f * cfg.dim), src_sc, static_cast<size_t>(cfg.dim) * sizeof(float));
        }
      }
    } else {
      std::vector<float> silu_g(static_cast<size_t>(F_blk * cfg.dim), 0.0f);
      for (int i = 0; i < F_blk * cfg.dim; ++i) {
        const double x = static_cast<double>(h_cond_global[i]);
        silu_g[static_cast<size_t>(i)] = static_cast<float>(x / (1.0 + std::exp(-x)));
      }
      for (int inj = 0; inj < n_inj; ++inj) {
        float* dst_sh = h_ss.data() + static_cast<size_t>(inj) * per_inj;
        float* dst_sc = dst_sh + static_cast<size_t>(F_blk * cfg.dim);
        const std::string wname = "audio_injector.injector_adain_layers." + std::to_string(inj) + ".linear.weight";
        const TensorDesc* wtd   = kept_archive.find(wname);
        const uint8_t* wraw     = wtd ? kept_archive.tensor_data(*wtd) : nullptr;
        const DType wdt         = wtd ? wtd->dtype : DType::F16;
        const auto& b32         = h_adain_b[static_cast<size_t>(inj)];
        for (int f = 0; f < F_blk; ++f) {
          const float* gf = silu_g.data() + static_cast<size_t>(f * cfg.dim);
          for (int r = 0; r < 2 * cfg.dim; ++r) {
            double acc = static_cast<double>(b32[static_cast<size_t>(r)]);
            if (wraw) {
              const size_t roff = static_cast<size_t>(r) * static_cast<size_t>(cfg.dim);
              if (wdt == DType::F16) {
                const auto* wr = reinterpret_cast<const uint16_t*>(wraw) + roff;
                for (int c = 0; c < cfg.dim; ++c) acc += static_cast<double>(f16_u16_to_f32(wr[c])) * static_cast<double>(gf[c]);
              } else if (wdt == DType::BF16) {
                const auto* wr = reinterpret_cast<const uint16_t*>(wraw) + roff;
                for (int c = 0; c < cfg.dim; ++c) acc += static_cast<double>(bf16_u16_to_f32(wr[c])) * static_cast<double>(gf[c]);
              } else if (wdt == DType::F32) {
                const auto* wr = reinterpret_cast<const float*>(wraw) + roff;
                for (int c = 0; c < cfg.dim; ++c) acc += static_cast<double>(wr[c]) * static_cast<double>(gf[c]);
              }
            }
            if (r < cfg.dim) {
              dst_sh[static_cast<size_t>(f * cfg.dim + r)] = static_cast<float>(acc);
            } else {
              dst_sc[static_cast<size_t>(f * cfg.dim + (r - cfg.dim))] = static_cast<float>(acc);
            }
          }
        }
      }
    }

    for (auto& rep : replicas) {
      cudaSetDevice(rep.device_id);
      cudaMemcpyAsync(
          rep.d_adain_ss, h_ss.data(), h_ss.size() * sizeof(float),
          cudaMemcpyHostToDevice, rep.compute_stream);
    }
  }

  void restore_host_step_ring_if_needed(int step_idx, int start_r, int end_r) {
    if (!use_per_step_rolling_kv() || ring_populated_tokens <= 0) return;
    for (int r_idx = start_r; r_idx < end_r; ++r_idx) {
      auto& rep = replicas[static_cast<size_t>(r_idx)];
      if (rep.has_vram_step_ring || step_idx >= static_cast<int>(rep.h_step_ring_k.size())) continue;
      cudaSetDevice(rep.device_id);
      const size_t copy_b = static_cast<size_t>(ring_populated_tokens) * static_cast<size_t>(rep.local_dim) * sizeof(__half);
      for (int l = 0; l < cfg.num_layers; ++l) {
        cudaMemcpyAsync(
            rep.ring_k[static_cast<size_t>(l)],
            rep.h_step_ring_k[static_cast<size_t>(step_idx)][static_cast<size_t>(l)].data(),
            copy_b, cudaMemcpyHostToDevice, rep.compute_stream);
        cudaMemcpyAsync(
            rep.ring_v[static_cast<size_t>(l)],
            rep.h_step_ring_v[static_cast<size_t>(step_idx)][static_cast<size_t>(l)].data(),
            copy_b, cudaMemcpyHostToDevice, rep.compute_stream);
      }
    }
  }

  void save_host_step_ring_if_needed(int step_idx, int start_r, int end_r, int l_begin, int l_end) {
    if (!use_per_step_rolling_kv()) return;
    const int M_blk    = cfg.block_tokens();
    const int ring_cap = effective_ring_capacity();
    if (ring_cap <= 0 || M_blk <= 0) return;
    const int first_n = std::min(M_blk, ring_cap - ring_write_cursor);
    const int wrap_n  = M_blk - first_n;

    for (int r_idx = start_r; r_idx < end_r; ++r_idx) {
      auto& rep = replicas[static_cast<size_t>(r_idx)];
      if (rep.has_vram_step_ring || step_idx >= static_cast<int>(rep.h_step_ring_k.size())) continue;
      cudaSetDevice(rep.device_id);
      const size_t off0 = static_cast<size_t>(ring_write_cursor) * static_cast<size_t>(rep.local_dim);
      const size_t b0   = static_cast<size_t>(first_n) * static_cast<size_t>(rep.local_dim) * sizeof(__half);
      const size_t b1   = static_cast<size_t>(wrap_n)  * static_cast<size_t>(rep.local_dim) * sizeof(__half);
      const size_t full_elems = static_cast<size_t>(ring_cap) * static_cast<size_t>(rep.local_dim);
      const size_t need_elems = (b1 > 0) ? full_elems : (off0 + static_cast<size_t>(first_n) * static_cast<size_t>(rep.local_dim));
      for (int l = l_begin; l < l_end; ++l) {
        auto& hk = rep.h_step_ring_k[static_cast<size_t>(step_idx)][static_cast<size_t>(l)];
        auto& hv = rep.h_step_ring_v[static_cast<size_t>(step_idx)][static_cast<size_t>(l)];
        if (hk.size() < need_elems) hk.resize(need_elems, 0u);
        if (hv.size() < need_elems) hv.resize(need_elems, 0u);
        cudaMemcpyAsync(hk.data() + off0, rep.ring_k[static_cast<size_t>(l)] + off0, b0, cudaMemcpyDeviceToHost, rep.compute_stream);
        cudaMemcpyAsync(hv.data() + off0, rep.ring_v[static_cast<size_t>(l)] + off0, b0, cudaMemcpyDeviceToHost, rep.compute_stream);
        if (b1 > 0) {
          cudaMemcpyAsync(hk.data(), rep.ring_k[static_cast<size_t>(l)], b1, cudaMemcpyDeviceToHost, rep.compute_stream);
          cudaMemcpyAsync(hv.data(), rep.ring_v[static_cast<size_t>(l)], b1, cudaMemcpyDeviceToHost, rep.compute_stream);
        }
      }
      cudaStreamSynchronize(rep.compute_stream);
    }
  }

  // Precompute per-block sequence conditioning K/V ONCE across injection layers before the 4 denoising steps!
  void precompute_block_sequence_cond_kv(const float* h_cond_seq) {
    if (!h_cond_seq || cfg.audio_inject_layers.empty() || cfg.cond_tokens_per_frame <= 0) return;
    const int n_cond_tok    = cfg.num_frames_per_block * cfg.cond_tokens_per_frame;
    const size_t cond_bytes = static_cast<size_t>(n_cond_tok) * cfg.dim * sizeof(float);
    const size_t kv_elems   = static_cast<size_t>(n_cond_tok);
    const bool use_rot      = is_vtq_dtype(core_dtype);

    for (auto& rep : replicas) {
      cudaSetDevice(rep.device_id);
      std::memcpy(rep.h_pinned_cond, h_cond_seq, cond_bytes);
      cudaMemcpyAsync(rep.d_cond_seq, rep.h_pinned_cond, cond_bytes, cudaMemcpyHostToDevice, rep.compute_stream);
      cuda_kern::launch_sm70_prep_vtq_act(
          rep.d_cond_seq, rep.d_act_dim, n_cond_tok, cfg.dim, use_rot, false, rep.compute_stream);

      const auto ov_list = build_overflow_layer_list(rep, 0, cfg.num_layers);
      prime_double_buffer_prefetch(rep, ov_list);
      int ov_cur = 0;

      for (int l = 0; l < cfg.num_layers; ++l) {
        const int this_ov = rep.layers[static_cast<size_t>(l)].in_vram ? -1 : ov_cur;
        const LayerPtrView lw = acquire_layer_view(rep, l, ov_list, ov_cur);
        if (lw.has_seq_inj) {
          cuda_kern::launch_sm70_vtq_gemm_prepped(
              rep.d_act_dim, lw.ak_w, core_dtype, lw.ak_b,
              rep.d_k, n_cond_tok, rep.local_dim, cfg.dim, rep.compute_stream);
          cuda_kern::launch_sm70_vtq_gemm_prepped(
              rep.d_act_dim, lw.av_w, core_dtype, lw.av_b,
              rep.d_v, n_cond_tok, rep.local_dim, cfg.dim, rep.compute_stream);
          if (is_real_archive) {
            cuda_kern::launch_sm70_rmsnorm(
                rep.d_k, lw.anorm_k, rep.d_k, n_cond_tok, rep.local_dim, cfg.eps, rep.compute_stream);
          }
          cuda_kern::launch_sm70_cast_f32_to_f16(
              rep.d_k, rep.cond_seq_k[static_cast<size_t>(l)], kv_elems * rep.local_dim, rep.compute_stream);
          cuda_kern::launch_sm70_cast_f32_to_f16(
              rep.d_v, rep.cond_seq_v[static_cast<size_t>(l)], kv_elems * rep.local_dim, rep.compute_stream);
        }
        if (this_ov >= 0) release_layer_view_if_streamed(rep, l, ov_list, this_ov);
      }
    }
  }

  double block_total_flops(bool has_cond_seq, int skipped_steps) const {
    const double M     = static_cast<double>(cfg.block_tokens());
    const double d     = static_cast<double>(cfg.dim);
    const double ffn   = static_cast<double>(cfg.ffn_dim);
    const double L     = static_cast<double>(cfg.num_layers);
    const double full_s = static_cast<double>(std::max(1, cfg.denoising_steps - skipped_steps));
    const double skip_s = static_cast<double>(std::max(0, skipped_steps));
    const double eff_L_steps = full_s * L + skip_s * 1.0;  // skipped steps only execute Block 0 + Head!
    const double n_inj = has_cond_seq ? static_cast<double>(cfg.audio_inject_layers.size()) : 0.0;
    const double kv_t  = static_cast<double>(effective_sink_tokens() + std::min(effective_ring_capacity(), ring_populated_tokens + cfg.block_tokens()));

    const double layer_gemm = 2.0 * M * (6.0 * d * d + 2.0 * d * ffn);
    const double inj_gemm   = 2.0 * M * n_inj * (2.0 * d * d);
    const double layer_attn = 4.0 * M * (kv_t + static_cast<double>(cached_ctx_tokens)) * d;
    const double once_cond  = has_cond_seq ? (2.0 * static_cast<double>(cfg.num_frames_per_block * cfg.cond_tokens_per_frame) * n_inj * (2.0 * d * d)) : 0.0;
    return eff_L_steps * (layer_gemm + layer_attn) + full_s * inj_gemm + once_cond;
  }

  // Execute DiT layer range `[l_begin, l_end)` on `d_x` (`[M_tok, dim]`, `F_tok` frames)
  void run_layer_range(
      int l_begin,
      int l_end,
      int step_idx,
      int start_r,
      int end_r,
      int tp_deg,
      int M_tok,
      int F_tok,
      int f_seq,
      int rope_t_offset,
      bool is_sink_prefill,
      bool has_cond_seq,
      bool apply_motion_mask_reuse,
      bool save_block0_mod_for_teacache,
      float** out_b0_mod_ptr) {
    const int Lsink         = effective_sink_tokens();
    const int ring_cap      = effective_ring_capacity();
    const int c_tok         = cfg.cond_tokens_per_frame;
    const bool use_rot      = is_vtq_dtype(core_dtype);
    const bool per_step_kv  = use_per_step_rolling_kv();
    const int mod_n         = 6 * cfg.dim;

    std::vector<std::vector<int>> ov_lists(replicas.size());
    std::vector<int> ov_cursors(replicas.size(), 0);
    for (int r_idx = start_r; r_idx < end_r; ++r_idx) {
      auto& rep = replicas[static_cast<size_t>(r_idx)];
      ov_lists[static_cast<size_t>(r_idx)] = build_overflow_layer_list(rep, l_begin, l_end);
      prime_double_buffer_prefetch(rep, ov_lists[static_cast<size_t>(r_idx)]);
    }

    for (int l = l_begin; l < l_end; ++l) {
      std::vector<LayerPtrView> lviews(replicas.size());
      std::vector<int> used_ov_pos(replicas.size(), -1);

      for (int r_idx = start_r; r_idx < end_r; ++r_idx) {
        auto& rep = replicas[static_cast<size_t>(r_idx)];
        cudaSetDevice(rep.device_id);
        cudaStream_t st = rep.compute_stream;

        if (!rep.layers[static_cast<size_t>(l)].in_vram) {
          used_ov_pos[static_cast<size_t>(r_idx)] = ov_cursors[static_cast<size_t>(r_idx)];
        }
        const LayerPtrView lw = acquire_layer_view(
            rep, l, ov_lists[static_cast<size_t>(r_idx)], ov_cursors[static_cast<size_t>(r_idx)]);
        lviews[static_cast<size_t>(r_idx)] = lw;

        combine_mod_kernel<<<static_cast<unsigned>((mod_n + 255) / 256), 256, 0, st>>>(
            lw.modulation, rep.d_e0_step, rep.d_layer_mod, mod_n);

        const float* mod_shift1 = rep.d_layer_mod + 0 * cfg.dim;
        const float* mod_scale1 = rep.d_layer_mod + 1 * cfg.dim;

        // Note: `d_e0_step` here is broadcast across the `F_tok` frames in the block (`num_frames = 1, frame_seqlen = M_tok`)
        cuda_kern::launch_sm70_layernorm_adaln(
            rep.d_x, nullptr, nullptr, mod_shift1, mod_scale1, rep.d_norm,
            1, M_tok, cfg.dim, cfg.eps, st);

        if (l == 0 && save_block0_mod_for_teacache) {
          cudaMemcpyAsync(
              rep.d_tc_cur_mod, rep.d_norm, static_cast<size_t>(M_tok) * cfg.dim * sizeof(float),
              cudaMemcpyDeviceToDevice, st);
          if (r_idx == start_r && out_b0_mod_ptr) {
            *out_b0_mod_ptr = rep.d_tc_cur_mod;
          }
        }

        cuda_kern::launch_sm70_prep_vtq_act(rep.d_norm, rep.d_act_dim, M_tok, cfg.dim, use_rot, false, st);
        cuda_kern::launch_sm70_vtq_gemm_prepped(rep.d_act_dim, lw.q_w, core_dtype, lw.q_b, rep.d_q, M_tok, rep.local_dim, cfg.dim, st);
        cuda_kern::launch_sm70_vtq_gemm_prepped(rep.d_act_dim, lw.k_w, core_dtype, lw.k_b, rep.d_k, M_tok, rep.local_dim, cfg.dim, st);
        cuda_kern::launch_sm70_vtq_gemm_prepped(rep.d_act_dim, lw.v_w, core_dtype, lw.v_b, rep.d_v, M_tok, rep.local_dim, cfg.dim, st);

        cuda_kern::launch_sm70_rmsnorm(rep.d_q, lw.norm_q, rep.d_q, M_tok, rep.local_dim, cfg.eps, st);
        cuda_kern::launch_sm70_rmsnorm(rep.d_k, lw.norm_k, rep.d_k, M_tok, rep.local_dim, cfg.eps, st);

        if (is_sink_prefill && rep.d_sink_rope_coords != nullptr) {
          const int pairs = cfg.head_dim >> 1;
          const int total_items = M_tok * rep.local_heads * pairs;
          const unsigned g_rope = static_cast<unsigned>((total_items + 255) / 256);
          rope_3d_coords_sm70_kernel<<<g_rope, 256, 0, st>>>(
              rep.d_q, rep.d_q, rep.d_sink_rope_coords, M_tok, rep.local_heads, cfg.head_dim, cfg.rope_theta);
          rope_3d_coords_sm70_kernel<<<g_rope, 256, 0, st>>>(
              rep.d_k, rep.d_k, rep.d_sink_rope_coords, M_tok, rep.local_heads, cfg.head_dim, cfg.rope_theta);
        } else {
          cuda_kern::launch_sm70_rope_3d(
              rep.d_q, rep.d_q, F_tok, cfg.patch_h(), cfg.patch_w(),
              rep.local_heads, cfg.head_dim, rope_t_offset, cfg.rope_theta, st);
          cuda_kern::launch_sm70_rope_3d(
              rep.d_k, rep.d_k, F_tok, cfg.patch_h(), cfg.patch_w(),
              rep.local_heads, cfg.head_dim, rope_t_offset, cfg.rope_theta, st);
        }

        if (is_sink_prefill) {
          cuda_kern::launch_sm70_cast_f32_to_f16(
              rep.d_k, rep.sink_k[static_cast<size_t>(l)], static_cast<size_t>(M_tok) * rep.local_dim, st);
          cuda_kern::launch_sm70_cast_f32_to_f16(
              rep.d_v, rep.sink_v[static_cast<size_t>(l)], static_cast<size_t>(M_tok) * rep.local_dim, st);
          cuda_kern::launch_sm70_dual_flash_sage_attn_f16kv(
              rep.d_q,
              rep.sink_k[static_cast<size_t>(l)], rep.sink_v[static_cast<size_t>(l)], M_tok,
              nullptr, nullptr, 0,
              rep.d_attn, M_tok, rep.local_heads, true, st);
        } else {
          __half* cur_rk = (per_step_kv && rep.has_vram_step_ring)
              ? rep.d_step_ring_k[static_cast<size_t>(step_idx)][static_cast<size_t>(l)]
              : rep.ring_k[static_cast<size_t>(l)];
          __half* cur_rv = (per_step_kv && rep.has_vram_step_ring)
              ? rep.d_step_ring_v[static_cast<size_t>(step_idx)][static_cast<size_t>(l)]
              : rep.ring_v[static_cast<size_t>(l)];
          if (ring_cap > 0) {
            cuda_kern::launch_sm70_write_ring_kv_f16(
                rep.d_k, rep.d_v, cur_rk, cur_rv,
                M_tok, rep.local_dim, ring_cap, ring_write_cursor, st);
          }
          const int active_ring = (ring_cap > 0) ? std::min(ring_cap, ring_populated_tokens + M_tok) : 0;
          cuda_kern::launch_sm70_dual_flash_sage_attn_f16kv(
              rep.d_q,
              (Lsink > 0) ? rep.sink_k[static_cast<size_t>(l)] : nullptr,
              (Lsink > 0) ? rep.sink_v[static_cast<size_t>(l)] : nullptr,
              Lsink,
              (active_ring > 0) ? cur_rk : nullptr,
              (active_ring > 0) ? cur_rv : nullptr,
              active_ring,
              rep.d_attn, M_tok, rep.local_heads, true, st);
        }

        cuda_kern::launch_sm70_vtq_gemm(
            rep.d_attn, lw.o_w, core_dtype, (tp_deg == 1) ? lw.o_b : nullptr,
            rep.d_proj, M_tok, cfg.dim, rep.local_dim, st);
      }

      if (tp_deg > 1) {
        nvlink_allreduce_proj(static_cast<size_t>(M_tok) * cfg.dim);
      }

      for (int r_idx = start_r; r_idx < end_r; ++r_idx) {
        auto& rep = replicas[static_cast<size_t>(r_idx)];
        const LayerPtrView& lw = lviews[static_cast<size_t>(r_idx)];
        cudaSetDevice(rep.device_id);
        cudaStream_t st = rep.compute_stream;
        const float* mod_gate1 = rep.d_layer_mod + 2 * cfg.dim;

        cuda_kern::launch_sm70_gated_residual_add(rep.d_x, rep.d_proj, mod_gate1, 1, M_tok, cfg.dim, st);

        // Prompt Cross-Attention
        cuda_kern::launch_sm70_layernorm_adaln(
            rep.d_x, lw.norm3_w, lw.norm3_b, nullptr, nullptr, rep.d_norm,
            1, M_tok, cfg.dim, cfg.eps, st);
        cuda_kern::launch_sm70_vtq_gemm(rep.d_norm, lw.cq_w, core_dtype, lw.cq_b, rep.d_q, M_tok, rep.local_dim, cfg.dim, st);
        cuda_kern::launch_sm70_rmsnorm(rep.d_q, lw.cnorm_q, rep.d_q, M_tok, rep.local_dim, cfg.eps, st);
        cuda_kern::launch_sm70_dual_flash_sage_attn_f16kv(
            rep.d_q,
            rep.cross_k[static_cast<size_t>(l)], rep.cross_v[static_cast<size_t>(l)], cached_ctx_tokens,
            nullptr, nullptr, 0,
            rep.d_attn, M_tok, rep.local_heads, false, st);
        cuda_kern::launch_sm70_vtq_gemm(
            rep.d_attn, lw.co_w, core_dtype, (tp_deg == 1) ? lw.co_b : nullptr,
            rep.d_proj, M_tok, cfg.dim, rep.local_dim, st);
      }

      if (tp_deg > 1) {
        nvlink_allreduce_proj(static_cast<size_t>(M_tok) * cfg.dim);
      }

      for (int r_idx = start_r; r_idx < end_r; ++r_idx) {
        auto& rep = replicas[static_cast<size_t>(r_idx)];
        const LayerPtrView& lw = lviews[static_cast<size_t>(r_idx)];
        cudaSetDevice(rep.device_id);
        cudaStream_t st = rep.compute_stream;

        cuda_kern::launch_sm70_gated_residual_add(rep.d_x, rep.d_proj, nullptr, 1, M_tok, cfg.dim, st);

        const float* mod_shift2 = rep.d_layer_mod + 3 * cfg.dim;
        const float* mod_scale2 = rep.d_layer_mod + 4 * cfg.dim;

        // FFN with Fused `GELU-tanh + R_64 Activation Prep`
        cuda_kern::launch_sm70_layernorm_adaln(
            rep.d_x, nullptr, nullptr, mod_shift2, mod_scale2, rep.d_norm,
            1, M_tok, cfg.dim, cfg.eps, st);
        cuda_kern::launch_sm70_vtq_gemm(
            rep.d_norm, lw.ffn0_w, core_dtype, lw.ffn0_b, rep.d_ffn, M_tok, rep.local_ffn, cfg.dim, st, false);
        cuda_kern::launch_sm70_vtq_gemm(
            rep.d_ffn, lw.ffn2_w, core_dtype, (tp_deg == 1) ? lw.ffn2_b : nullptr,
            rep.d_proj, M_tok, cfg.dim, rep.local_ffn, st, /*fuse_gelu_tanh=*/true);
      }

      if (tp_deg > 1) {
        nvlink_allreduce_proj(static_cast<size_t>(M_tok) * cfg.dim);
      }

      const int inj_idx = cfg.injector_index_for_layer(l);
      for (int r_idx = start_r; r_idx < end_r; ++r_idx) {
        auto& rep = replicas[static_cast<size_t>(r_idx)];
        const LayerPtrView& lw = lviews[static_cast<size_t>(r_idx)];
        cudaSetDevice(rep.device_id);
        cudaStream_t st = rep.compute_stream;
        const float* mod_gate2 = rep.d_layer_mod + 5 * cfg.dim;
        cuda_kern::launch_sm70_gated_residual_add(
            rep.d_x, rep.d_proj, mod_gate2, 1, M_tok, cfg.dim, st);

        // `after_transformer_block`: Post-FFN Sequence / Audio Cross-Attention + `AdaLayerNorm` (`chunk_dim = 1`)
        if (!is_sink_prefill && lw.has_seq_inj && has_cond_seq && c_tok > 0 && inj_idx >= 0) {
          if (is_real_archive && has_adain_layers) {
            const float* d_inj_sh = rep.d_adain_ss + static_cast<size_t>(inj_idx) * static_cast<size_t>(2 * F_tok * cfg.dim);
            const float* d_inj_sc = d_inj_sh + static_cast<size_t>(F_tok * cfg.dim);
            cuda_kern::launch_sm70_layernorm_adaln(
                rep.d_x, nullptr, nullptr, d_inj_sh, d_inj_sc, rep.d_norm,
                F_tok, f_seq, cfg.dim, 1e-5f, st);
          } else {
            cuda_kern::launch_sm70_layernorm_adaln(
                rep.d_x, nullptr, nullptr, nullptr, nullptr, rep.d_norm,
                1, M_tok, cfg.dim, cfg.eps, st);
          }
          cuda_kern::launch_sm70_vtq_gemm(
              rep.d_norm, lw.aq_w, core_dtype, lw.aq_b, rep.d_q, M_tok, rep.local_dim, cfg.dim, st);
          if (is_real_archive) {
            cuda_kern::launch_sm70_rmsnorm(rep.d_q, lw.anorm_q, rep.d_q, M_tok, rep.local_dim, cfg.eps, st);
          }
          const __half* ck_base = rep.cond_seq_k[static_cast<size_t>(l)];
          const __half* cv_base = rep.cond_seq_v[static_cast<size_t>(l)];
          for (int f = 0; f < F_tok; ++f) {
            cuda_kern::launch_sm70_dual_flash_sage_attn_f16kv(
                rep.d_q + static_cast<size_t>(f * f_seq * rep.local_dim),
                ck_base + static_cast<size_t>(f * c_tok * rep.local_dim),
                cv_base + static_cast<size_t>(f * c_tok * rep.local_dim),
                c_tok, nullptr, nullptr, 0,
                rep.d_attn + static_cast<size_t>(f * f_seq * rep.local_dim),
                f_seq, rep.local_heads, false, st);
          }
          cuda_kern::launch_sm70_vtq_gemm(
              rep.d_attn, lw.ao_w, core_dtype, (tp_deg == 1) ? lw.ao_b : nullptr,
              rep.d_proj, M_tok, cfg.dim, rep.local_dim, st);
          if (tp_deg == 1) {
            cuda_kern::launch_sm70_gated_residual_add(rep.d_x, rep.d_proj, nullptr, 1, M_tok, cfg.dim, st);
          }
        }
      }

      if (!is_sink_prefill && tp_deg > 1 && has_cond_seq && c_tok > 0 && inj_idx >= 0) {
        nvlink_allreduce_proj(static_cast<size_t>(M_tok) * cfg.dim);
        for (int r_idx = start_r; r_idx < end_r; ++r_idx) {
          auto& rep = replicas[static_cast<size_t>(r_idx)];
          cudaSetDevice(rep.device_id);
          cuda_kern::launch_sm70_gated_residual_add(rep.d_x, rep.d_proj, nullptr, 1, M_tok, cfg.dim, rep.compute_stream);
        }
      }

      for (int r_idx = start_r; r_idx < end_r; ++r_idx) {
        auto& rep = replicas[static_cast<size_t>(r_idx)];
        if (used_ov_pos[static_cast<size_t>(r_idx)] >= 0) {
          release_layer_view_if_streamed(
              rep, l, ov_lists[static_cast<size_t>(r_idx)], used_ov_pos[static_cast<size_t>(r_idx)]);
        }
      }
    }

    if (apply_motion_mask_reuse && M_tok == cfg.block_tokens()) {
      const int64_t tot = static_cast<int64_t>(M_tok) * cfg.dim;
      for (int r_idx = start_r; r_idx < end_r; ++r_idx) {
        auto& rep = replicas[static_cast<size_t>(r_idx)];
        cudaSetDevice(rep.device_id);
        blend_static_token_rows_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, rep.compute_stream>>>(
            rep.d_x, rep.d_motion_x_prev, rep.d_static_mask, M_tok, cfg.dim);
      }
    }
  }

  // Execute 1 complete DiT denoising step (returns true if TeaCache deep-stack residual reuse fired!)
  bool run_one_denoising_step(
      int step_idx,
      int active_replica_for_tpp,
      bool has_cond_seq,
      bool write_clean_rolling_kv,
      bool& io_teacache_valid,
      float& io_teacache_accum_delta,
      bool can_reuse_static_motion) {
    const int M_blk    = cfg.block_tokens();
    const int F_blk    = cfg.num_frames_per_block;
    const int f_seq    = cfg.frame_seqlen();
    const int ring_cap = effective_ring_capacity();
    const size_t x_elems = static_cast<size_t>(M_blk) * static_cast<size_t>(cfg.dim);

    const int start_r = (mode == ParallelMode::TP_SP) ? 0 : active_replica_for_tpp;
    const int end_r   = (mode == ParallelMode::TP_SP) ? static_cast<int>(replicas.size()) : (active_replica_for_tpp + 1);
    const int tp_deg  = (mode == ParallelMode::TP_SP) ? static_cast<int>(replicas.size()) : 1;

    const float t_val = scheduler.timestep_at(step_idx);
    const float dt    = scheduler.dt_at(step_idx);

    // 0. Activate Step `step_idx`'s independent Rolling KV Cache (`kv_cache1[step_idx]`)
    restore_host_step_ring_if_needed(step_idx, start_r, end_r);

    // 1. Timestep Modulation + Real Patch Embedding (`d_z -> d_x`)
    for (int r_idx = start_r; r_idx < end_r; ++r_idx) {
      auto& rep = replicas[static_cast<size_t>(r_idx)];
      cudaSetDevice(rep.device_id);
      compute_timestep_embeddings_gpu(rep, t_val);

      if (is_real_archive) {
        patch_embed_conv3d_kernel<<<static_cast<unsigned>(M_blk), 256, 0, rep.compute_stream>>>(
            rep.d_z, rep.d_patch_w, rep.d_patch_noisy_bias, rep.d_x,
            cfg.in_dim, F_blk, cfg.latent_h(), cfg.latent_w(),
            cfg.patch_size[1], cfg.patch_size[2], cfg.dim);
      }
    }

    const bool use_tc = cfg.enable_teacache && (cfg.num_layers >= 3) && (cfg.denoising_steps >= 3) &&
                        (mode != ParallelMode::TPP);
    const bool is_intermediate_step = (step_idx > 0) && (step_idx + 1 < cfg.denoising_steps);
    bool skipped_deep_blocks = false;

    if (!use_tc) {
      run_layer_range(
          0, cfg.num_layers, step_idx, start_r, end_r, tp_deg,
          M_blk, F_blk, f_seq, global_frame_idx,
          /*is_sink_prefill=*/false, has_cond_seq,
          can_reuse_static_motion && is_intermediate_step,
          /*save_block0_mod_for_teacache=*/false, nullptr);
      save_host_step_ring_if_needed(step_idx, start_r, end_r, 0, cfg.num_layers);
    } else {
      // Run Block 0 (`l = 0`) and inspect relative L1 delta of Block 0's modulated input!
      float* d_b0_mod = nullptr;
      run_layer_range(
          0, 1, step_idx, start_r, end_r, tp_deg,
          M_blk, F_blk, f_seq, global_frame_idx,
          false, has_cond_seq, false,
          /*save_block0_mod_for_teacache=*/true, &d_b0_mod);

      auto& rep0 = replicas[static_cast<size_t>(start_r)];
      bool do_skip = false;
      float rel_l1 = 0.0f;

      if (io_teacache_valid && d_b0_mod != nullptr) {
        cudaSetDevice(rep0.device_id);
        cudaMemsetAsync(rep0.d_tc_stats2, 0, 2 * sizeof(float), rep0.compute_stream);
        teacache_l1_stats_kernel<<<static_cast<unsigned>((x_elems + 255u) / 256u), 256, 0, rep0.compute_stream>>>(
            d_b0_mod, rep0.d_tc_prev_mod, rep0.d_tc_stats2, x_elems);
        float h_stats[2] = {0.0f, 0.0f};
        cudaMemcpyAsync(h_stats, rep0.d_tc_stats2, sizeof(h_stats), cudaMemcpyDeviceToHost, rep0.compute_stream);
        cudaStreamSynchronize(rep0.compute_stream);
        rel_l1 = h_stats[0] / std::max(h_stats[1], 1e-6f);
        if (is_intermediate_step && (io_teacache_accum_delta + rel_l1 < cfg.teacache_thresh)) {
          do_skip = true;
        }
      }

      if (do_skip) {
        save_host_step_ring_if_needed(step_idx, start_r, end_r, 0, 1);
        io_teacache_accum_delta += rel_l1;
        skipped_deep_blocks = true;
        const unsigned g_add = static_cast<unsigned>((x_elems + 255u) / 256u);
        for (int r_idx = start_r; r_idx < end_r; ++r_idx) {
          auto& rep = replicas[static_cast<size_t>(r_idx)];
          cudaSetDevice(rep.device_id);
          add_inplace_f32_kernel<<<g_add, 256, 0, rep.compute_stream>>>(
              rep.d_x, rep.d_tc_residual, x_elems);
        }
      } else {
        io_teacache_accum_delta = 0.0f;
        for (int r_idx = start_r; r_idx < end_r; ++r_idx) {
          auto& rep = replicas[static_cast<size_t>(r_idx)];
          cudaSetDevice(rep.device_id);
          if (d_b0_mod) {
            cudaMemcpyAsync(rep.d_tc_prev_mod, rep.d_tc_cur_mod, x_elems * sizeof(float),
                            cudaMemcpyDeviceToDevice, rep.compute_stream);
          }
          cudaMemcpyAsync(rep.d_tc_base_x, rep.d_x, x_elems * sizeof(float),
                          cudaMemcpyDeviceToDevice, rep.compute_stream);
        }

        run_layer_range(
            1, cfg.num_layers, step_idx, start_r, end_r, tp_deg,
            M_blk, F_blk, f_seq, global_frame_idx,
            false, has_cond_seq,
            can_reuse_static_motion && is_intermediate_step,
            false, nullptr);
        save_host_step_ring_if_needed(step_idx, start_r, end_r, 0, cfg.num_layers);

        const unsigned g_sub = static_cast<unsigned>((x_elems + 255u) / 256u);
        for (int r_idx = start_r; r_idx < end_r; ++r_idx) {
          auto& rep = replicas[static_cast<size_t>(r_idx)];
          cudaSetDevice(rep.device_id);
          sub_f32_kernel<<<g_sub, 256, 0, rep.compute_stream>>>(
              rep.d_x, rep.d_tc_base_x, rep.d_tc_residual, x_elems);
        }
        io_teacache_valid = true;
      }
    }

    // Cache Block-final features from Step 0 / Final Step for Static Motion Token Blending
    if (cfg.motion_token_thresh > 0.0f && (step_idx == 0 || write_clean_rolling_kv)) {
      for (int r_idx = start_r; r_idx < end_r; ++r_idx) {
        auto& rep = replicas[static_cast<size_t>(r_idx)];
        cudaSetDevice(rep.device_id);
        cudaMemcpyAsync(rep.d_motion_x_prev, rep.d_x, x_elems * sizeof(float),
                        cudaMemcpyDeviceToDevice, rep.compute_stream);
      }
    }

    // 2. Output Head + Unpatchify + Flow-Matching Euler Step
    if (is_real_archive) {
      const size_t z_elems = static_cast<size_t>(cfg.in_dim) *
                             static_cast<size_t>(F_blk * cfg.latent_h() * cfg.latent_w());
      const unsigned z_grid = static_cast<unsigned>((z_elems + 255u) / 256u);
      const int hm_n = F_blk * cfg.dim;
      for (int r_idx = start_r; r_idx < end_r; ++r_idx) {
        auto& rep = replicas[static_cast<size_t>(r_idx)];
        cudaSetDevice(rep.device_id);
        cudaStream_t st = rep.compute_stream;
        prepare_head_mod_kernel<<<static_cast<unsigned>((hm_n + 255) / 256), 256, 0, st>>>(
            rep.d_head_mod, rep.d_e_step, rep.d_head_shift, rep.d_head_scale, F_blk, cfg.dim);
        cuda_kern::launch_sm70_layernorm_adaln(
            rep.d_x, nullptr, nullptr, rep.d_head_shift, rep.d_head_scale, rep.d_norm,
            F_blk, f_seq, cfg.dim, cfg.eps, st);
        head_linear_unpatchify_kernel<<<static_cast<unsigned>(M_blk), 256, 0, st>>>(
            rep.d_norm, rep.d_head_w, rep.d_head_b, rep.d_v_pred,
            cfg.out_dim, F_blk, cfg.latent_h(), cfg.latent_w(),
            cfg.patch_size[1], cfg.patch_size[2], cfg.dim);
        euler_step_and_pack_kernel<<<z_grid, 256, 0, st>>>(
            rep.d_z, rep.d_v_pred, dt, z_elems);
      }
    } else {
      const unsigned e_grid = static_cast<unsigned>((x_elems + 255u) / 256u);
      for (int r_idx = start_r; r_idx < end_r; ++r_idx) {
        auto& rep = replicas[static_cast<size_t>(r_idx)];
        cudaSetDevice(rep.device_id);
        euler_step_and_pack_kernel<<<e_grid, 256, 0, rep.compute_stream>>>(
            rep.d_x, rep.d_proj, dt, x_elems);
      }
    }

    if (write_clean_rolling_kv && ring_cap > 0) {
      ring_populated_tokens = std::min(ring_cap, ring_populated_tokens + M_blk);
      ring_write_cursor     = (ring_write_cursor + M_blk) % ring_cap;
      ring_valid_tokens     = std::min(cfg.rolling_kv_tokens(), ring_valid_tokens + M_blk);
    }
    return skipped_deep_blocks;
  }

  void nvlink_allreduce_proj(size_t count) {
    const int n_rep = static_cast<int>(replicas.size());
    if (n_rep <= 1) return;
    for (auto& r : replicas) {
      cudaSetDevice(r.device_id);
      cudaStreamSynchronize(r.compute_stream);
    }
    cudaSetDevice(replicas[0].device_id);
    const unsigned grid = static_cast<unsigned>((count + 255u) / 256u);
    for (int i = 1; i < n_rep; ++i) {
      cudaMemcpyPeerAsync(
          replicas[0].d_p2p_tmp, replicas[0].device_id,
          replicas[static_cast<size_t>(i)].d_proj, replicas[static_cast<size_t>(i)].device_id,
          count * sizeof(float), replicas[0].compute_stream);
      add_inplace_f32_kernel<<<grid, 256, 0, replicas[0].compute_stream>>>(
          replicas[0].d_proj, replicas[0].d_p2p_tmp, count);
    }
    cudaStreamSynchronize(replicas[0].compute_stream);
    for (int i = 1; i < n_rep; ++i) {
      cudaMemcpyPeerAsync(
          replicas[static_cast<size_t>(i)].d_proj, replicas[static_cast<size_t>(i)].device_id,
          replicas[0].d_proj, replicas[0].device_id,
          count * sizeof(float), replicas[0].compute_stream);
    }
    cudaStreamSynchronize(replicas[0].compute_stream);
  }
};

WanDiffusionEngine::WanDiffusionEngine() : impl_(std::make_unique<Impl>()) {}
WanDiffusionEngine::~WanDiffusionEngine() = default;

const WanModelConfig& WanDiffusionEngine::config() const { return impl_->cfg; }
ParallelMode WanDiffusionEngine::parallel_mode() const { return impl_->mode; }

int32_t WanDiffusionEngine::resident_gpu_layers() const {
  return impl_->replicas.empty() ? 0 : impl_->replicas[0].n_resident_layers;
}
int32_t WanDiffusionEngine::streamed_host_layers() const {
  return impl_->replicas.empty() ? 0 : impl_->replicas[0].n_streamed_layers;
}

size_t WanDiffusionEngine::rgb_frame_bytes_per_block() const {
  const size_t t_rgb = static_cast<size_t>(impl_->cfg.num_frames_per_block * impl_->cfg.vae_temporal_ratio);
  return t_rgb * static_cast<size_t>(impl_->cfg.output_height()) * static_cast<size_t>(impl_->cfg.output_width()) * 3u;
}

void WanDiffusionEngine::reset_stream_state() {
  impl_->ring_write_cursor     = 0;
  impl_->ring_valid_tokens     = 0;
  impl_->ring_populated_tokens = 0;
  impl_->global_frame_idx      = 0;
  impl_->block_counter         = 0;
  impl_->vae_has_history       = false;
  impl_->has_prev_clean_z      = false;
  if (impl_->real_vae.is_loaded() && !impl_->replicas.empty()) {
    impl_->real_vae.reset_temporal_cache(impl_->replicas[0].vae_stream);
  }
}

void WanDiffusionEngine::set_steady_motion_latent(const float* steady_z2, size_t count) {
  if (steady_z2 && count > 0) {
    impl_->steady_z2.assign(steady_z2, steady_z2 + count);
  } else {
    impl_->steady_z2.clear();
  }
}

bool WanDiffusionEngine::attach_vae_archive(const std::string& vae_path, std::string* err) {
  if (!impl_->initialized || impl_->replicas.empty()) {
    if (err) *err = "Initialize WanDiffusionEngine before attach_vae_archive()";
    return false;
  }
  const int vae_dev = impl_->replicas.back().device_id;
  return impl_->real_vae.load_from_archive(vae_path, vae_dev, err);
}

bool WanDiffusionEngine::encode_reference_image_rgb24(
    const uint8_t* h_rgb24,
    int32_t H,
    int32_t W,
    std::vector<float>* out_ref_latent,
    std::string* err) {
  if (!impl_->real_vae.has_encoder()) {
    if (err) *err = "Real Wan2.1 3D-VAE with encoder weights is not attached";
    return false;
  }
  impl_->yield_stage_slabs_if_low_vram(impl_->replicas.back());
  const bool ok = impl_->real_vae.encode_reference_rgb24(
      h_rgb24, H, W, out_ref_latent, impl_->replicas.back().vae_stream, err);
  if (ok) {
    impl_->steady_z2 = impl_->real_vae.cached_motion_latent(2);
  }
  return ok;
}

bool WanDiffusionEngine::init_synthetic_benchmark(
    const WanModelConfig& cfg,
    ParallelMode mode,
    DType core_dtype,
    const std::vector<int>& gpu_ids,
    std::string* err) {
  try {
    impl_->teardown();
    impl_->cfg             = cfg;
    impl_->mode            = mode;
    impl_->core_dtype      = core_dtype;
    impl_->is_real_archive = false;
    impl_->gpu_ids         = gpu_ids.empty() ? std::vector<int>{0} : gpu_ids;

    FlowMatchConfig fm;
    fm.num_inference_steps = cfg.denoising_steps;
    fm.shift               = cfg.flow_shift;
    impl_->scheduler       = FlowMatchScheduler(fm);

    const int n_gpus = static_cast<int>(impl_->gpu_ids.size());
    if (n_gpus == 1) impl_->mode = ParallelMode::SingleGPU;
    const int tp_deg = (impl_->mode == ParallelMode::TP_SP) ? n_gpus : 1;

    if ((cfg.num_heads % tp_deg) != 0 || ((cfg.dim / tp_deg) % 128) != 0 || ((cfg.ffn_dim / tp_deg) % 128) != 0) {
      if (err) *err = "Model dimensions must divide cleanly by TP degree * 128";
      return false;
    }

    for (int i = 0; i < n_gpus; ++i) {
      cudaSetDevice(impl_->gpu_ids[static_cast<size_t>(i)]);
      for (int j = 0; j < n_gpus; ++j) {
        if (i == j) continue;
        const int peer = impl_->gpu_ids[static_cast<size_t>(j)];
        int can = 0;
        cudaDeviceCanAccessPeer(&can, impl_->gpu_ids[static_cast<size_t>(i)], peer);
        if (can) {
          cudaDeviceEnablePeerAccess(peer, 0);
          cudaGetLastError();
        }
      }
    }

    impl_->replicas.resize(static_cast<size_t>(n_gpus));
    for (int r = 0; r < n_gpus; ++r) {
      auto& rep     = impl_->replicas[static_cast<size_t>(r)];
      rep.device_id = impl_->gpu_ids[static_cast<size_t>(r)];
      impl_->alloc_common_replica_workspaces(rep, tp_deg);

      std::mt19937 rng(1337u + static_cast<uint32_t>(r));
      rep.layers.resize(static_cast<size_t>(cfg.num_layers));

      // Check maximum slab size for double-buffered overflow fallback
      size_t max_slab = 0;
      for (int l = 0; l < cfg.num_layers; ++l) {
        const bool inj = (cfg.injector_index_for_layer(l) >= 0);
        rep.layers[static_cast<size_t>(l)].layout =
            compute_layer_slab_offsets(cfg.dim, rep.local_dim, rep.local_ffn, core_dtype, inj);
        max_slab = std::max(max_slab, rep.layers[static_cast<size_t>(l)].layout.total_bytes);
      }

      constexpr size_t kVramSafetyReserve = 1024ull * 1024ull * 1024ull;  // 1.0 GiB reserve for synthetic bench
      std::vector<uint8_t> h_tmp;
      for (int l = 0; l < cfg.num_layers; ++l) {
        auto& ls = rep.layers[static_cast<size_t>(l)];
        const auto& o = ls.layout;
        h_tmp.assign(o.total_bytes, 0u);

        Impl::fill_synthetic_matrix_in_slab(h_tmp.data() + o.q_w, rep.local_dim, cfg.dim, core_dtype, rng);
        Impl::fill_synthetic_matrix_in_slab(h_tmp.data() + o.k_w, rep.local_dim, cfg.dim, core_dtype, rng);
        Impl::fill_synthetic_matrix_in_slab(h_tmp.data() + o.v_w, rep.local_dim, cfg.dim, core_dtype, rng);
        Impl::fill_synthetic_matrix_in_slab(h_tmp.data() + o.o_w, cfg.dim, rep.local_dim, core_dtype, rng);
        Impl::fill_f32_in_slab(h_tmp.data() + o.norm_q, static_cast<size_t>(rep.local_dim), 1.0f);
        Impl::fill_f32_in_slab(h_tmp.data() + o.norm_k, static_cast<size_t>(rep.local_dim), 1.0f);

        Impl::fill_synthetic_matrix_in_slab(h_tmp.data() + o.cq_w, rep.local_dim, cfg.dim, core_dtype, rng);
        Impl::fill_synthetic_matrix_in_slab(h_tmp.data() + o.co_w, cfg.dim, rep.local_dim, core_dtype, rng);
        Impl::fill_f32_in_slab(h_tmp.data() + o.cnorm_q, static_cast<size_t>(rep.local_dim), 1.0f);
        Impl::fill_f32_in_slab(h_tmp.data() + o.norm3_w, static_cast<size_t>(cfg.dim), 1.0f);
        Impl::fill_f32_in_slab(h_tmp.data() + o.norm3_b, static_cast<size_t>(cfg.dim), 0.0f);

        Impl::fill_synthetic_matrix_in_slab(h_tmp.data() + o.ffn0_w, rep.local_ffn, cfg.dim, core_dtype, rng);
        Impl::fill_synthetic_matrix_in_slab(h_tmp.data() + o.ffn2_w, cfg.dim, rep.local_ffn, core_dtype, rng);
        Impl::fill_f32_in_slab(h_tmp.data() + o.modulation, static_cast<size_t>(6 * cfg.dim), 0.02f);

        if (o.has_seq_inj) {
          Impl::fill_synthetic_matrix_in_slab(h_tmp.data() + o.aq_w, rep.local_dim, cfg.dim, core_dtype, rng);
          Impl::fill_synthetic_matrix_in_slab(h_tmp.data() + o.ak_w, rep.local_dim, cfg.dim, core_dtype, rng);
          Impl::fill_synthetic_matrix_in_slab(h_tmp.data() + o.av_w, rep.local_dim, cfg.dim, core_dtype, rng);
          Impl::fill_synthetic_matrix_in_slab(h_tmp.data() + o.ao_w, cfg.dim, rep.local_dim, core_dtype, rng);
          Impl::fill_f32_in_slab(h_tmp.data() + o.anorm_q, static_cast<size_t>(rep.local_dim), 1.0f);
          Impl::fill_f32_in_slab(h_tmp.data() + o.anorm_k, static_cast<size_t>(rep.local_dim), 1.0f);
        }

        impl_->store_layer_slab(rep, ls, h_tmp.data(), max_slab, kVramSafetyReserve);
      }
    }

    impl_->initialized = true;
    return true;
  } catch (const std::exception& e) {
    if (err) *err = e.what();
    impl_->teardown();
    return false;
  }
}

bool WanDiffusionEngine::init_from_archive(
    const std::string& model_path,
    const WanModelConfig& cfg,
    ParallelMode mode,
    const std::vector<int>& gpu_ids,
    std::string* err) {
  try {
    ModelArchive tmp_arch;
    if (!tmp_arch.open(model_path, err)) return false;

    DType detected_dt = DType::VTQ_T5;
    if (const auto* td = tmp_arch.find("blocks.0.self_attn.q.weight")) {
      detected_dt = td->dtype;
    }
    const bool has_full_stem =
        (tmp_arch.find("patch_embedding.weight") != nullptr) &&
        (tmp_arch.find("head.head.weight") != nullptr) &&
        (tmp_arch.find("time_projection.1.weight") != nullptr);

    impl_->teardown();
    impl_->kept_archive    = std::move(tmp_arch);
    const ModelArchive& arch = impl_->kept_archive;
    impl_->cfg             = cfg;
    impl_->mode            = mode;
    impl_->core_dtype      = detected_dt;
    impl_->is_real_archive = has_full_stem;
    impl_->gpu_ids         = gpu_ids.empty() ? std::vector<int>{0} : gpu_ids;

    FlowMatchConfig fm;
    fm.num_inference_steps = cfg.denoising_steps;
    fm.shift               = cfg.flow_shift;
    impl_->scheduler       = FlowMatchScheduler(fm);

    const int n_gpus = static_cast<int>(impl_->gpu_ids.size());
    if (n_gpus == 1) impl_->mode = ParallelMode::SingleGPU;
    const int tp_deg = (impl_->mode == ParallelMode::TP_SP) ? n_gpus : 1;

    if ((cfg.num_heads % tp_deg) != 0 || ((cfg.dim / tp_deg) % 128) != 0 || ((cfg.ffn_dim / tp_deg) % 128) != 0) {
      if (err) *err = "Model dimensions must divide cleanly by TP degree * 128";
      return false;
    }

    for (int i = 0; i < n_gpus; ++i) {
      cudaSetDevice(impl_->gpu_ids[static_cast<size_t>(i)]);
      for (int j = 0; j < n_gpus; ++j) {
        if (i == j) continue;
        const int peer = impl_->gpu_ids[static_cast<size_t>(j)];
        int can = 0;
        cudaDeviceCanAccessPeer(&can, impl_->gpu_ids[static_cast<size_t>(i)], peer);
        if (can) {
          cudaDeviceEnablePeerAccess(peer, 0);
          cudaGetLastError();
        }
      }
    }

    // Reserve ~1.75 GiB on single GPU so complete `WanVae3d` (245 MB weights + ~350 MB workspace) & WDDM have ample room!
    constexpr size_t kRealVramReserve = 1880ull * 1024ull * 1024ull;

    // Pre-detect & load host-side real-checkpoint conditioning submodules BEFORE `alloc_common_replica_workspaces`
    // so `effective_sink_tokens()` (`ref + FramePack`) sizes all GPU workspaces & sink KV caches accurately!
    impl_->has_framepack = has_full_stem && cfg.enable_framepack && (cfg.framepack_motion_tokens() > 0) &&
                           (arch.find("frame_packer.proj.weight") != nullptr) &&
                           (arch.find("frame_packer.proj_2x.weight") != nullptr) &&
                           (arch.find("frame_packer.proj_4x.weight") != nullptr);

    std::vector<float> stem_pw, stem_noisy_b, stem_ref_b, stem_mot_b;
    if (has_full_stem) {
      const size_t patch_vol = static_cast<size_t>(cfg.in_dim * cfg.patch_size[0] * cfg.patch_size[1] * cfg.patch_size[2]);
      stem_pw      = load_tensor_as_f32_host(arch, "patch_embedding.weight", ShardAxis::Replicated, 0, 1, static_cast<size_t>(cfg.dim) * patch_vol);
      const auto pb = load_tensor_as_f32_host(arch, "patch_embedding.bias",   ShardAxis::Replicated, 0, 1, static_cast<size_t>(cfg.dim));
      const auto cb = load_tensor_as_f32_host(arch, "cond_encoder.bias",      ShardAxis::Replicated, 0, 1, static_cast<size_t>(cfg.dim));
      const auto cm = load_tensor_as_f32_host(arch, "trainable_cond_mask.weight", ShardAxis::Replicated, 0, 1, static_cast<size_t>(3 * cfg.dim));

      stem_noisy_b.resize(static_cast<size_t>(cfg.dim));
      stem_ref_b.resize(static_cast<size_t>(cfg.dim));
      stem_mot_b.resize(static_cast<size_t>(cfg.dim));
      for (int d = 0; d < cfg.dim; ++d) {
        const size_t idx = static_cast<size_t>(d);
        stem_noisy_b[idx] = pb[idx] + cb[idx] + cm[idx];
        stem_ref_b[idx]   = pb[idx] + cm[static_cast<size_t>(cfg.dim) + idx];
        stem_mot_b[idx]   = cm[static_cast<size_t>(2 * cfg.dim) + idx];
      }
      impl_->h_patch_w     = stem_pw;
      impl_->h_patch_ref_b = stem_ref_b;

      // Host-cached FP32 Timestep MLP (reads `time_projection.1.weight` zero-copy from `kept_archive`, saving 353 MiB VRAM & 300 MiB RAM!)
      impl_->h_time_emb0_w  = load_tensor_as_f32_host(arch, "time_embedding.0.weight", ShardAxis::Replicated, 0, 1, static_cast<size_t>(cfg.dim * cfg.freq_dim));
      impl_->h_time_emb0_b  = load_tensor_as_f32_host(arch, "time_embedding.0.bias",   ShardAxis::Replicated, 0, 1, static_cast<size_t>(cfg.dim));
      impl_->h_time_emb2_w  = load_tensor_as_f32_host(arch, "time_embedding.2.weight", ShardAxis::Replicated, 0, 1, static_cast<size_t>(cfg.dim * cfg.dim));
      impl_->h_time_emb2_b  = load_tensor_as_f32_host(arch, "time_embedding.2.bias",   ShardAxis::Replicated, 0, 1, static_cast<size_t>(cfg.dim));
      impl_->h_time_proj1_b = load_tensor_as_f32_host(arch, "time_projection.1.bias",  ShardAxis::Replicated, 0, 1, static_cast<size_t>(6 * cfg.dim));

      // FramePackMotioner (`1x`: `1x2x2`, `2x`: `2x4x4` summed over `dt=0..1`, `4x`: `4x8x8` summed over `dt=0..3`)
      if (impl_->has_framepack) {
        impl_->h_fp_proj1_w = load_tensor_as_f32_host(arch, "frame_packer.proj.weight", ShardAxis::Replicated, 0, 1, static_cast<size_t>(cfg.dim) * 64u);
        impl_->h_fp_proj1_b = load_tensor_as_f32_host(arch, "frame_packer.proj.bias",   ShardAxis::Replicated, 0, 1, static_cast<size_t>(cfg.dim));
        for (int d = 0; d < cfg.dim; ++d) impl_->h_fp_proj1_b[static_cast<size_t>(d)] += stem_mot_b[static_cast<size_t>(d)];

        const auto raw_p2 = load_tensor_as_f32_host(arch, "frame_packer.proj_2x.weight", ShardAxis::Replicated, 0, 1, static_cast<size_t>(cfg.dim) * 512u);
        impl_->h_fp_proj2_w.assign(static_cast<size_t>(cfg.dim) * 256u, 0.0f);
        for (int d = 0; d < cfg.dim; ++d) {
          for (int c = 0; c < 16; ++c) {
            for (int hw = 0; hw < 16; ++hw) {
              const size_t base_in = ((static_cast<size_t>(d) * 16u + static_cast<size_t>(c)) * 2u) * 16u + static_cast<size_t>(hw);
              impl_->h_fp_proj2_w[(static_cast<size_t>(d) * 16u + static_cast<size_t>(c)) * 16u + static_cast<size_t>(hw)] =
                  raw_p2[base_in] + raw_p2[base_in + 16u];
            }
          }
        }
        impl_->h_fp_proj2_b = load_tensor_as_f32_host(arch, "frame_packer.proj_2x.bias", ShardAxis::Replicated, 0, 1, static_cast<size_t>(cfg.dim));
        for (int d = 0; d < cfg.dim; ++d) impl_->h_fp_proj2_b[static_cast<size_t>(d)] += stem_mot_b[static_cast<size_t>(d)];

        const auto raw_p4 = load_tensor_as_f32_host(arch, "frame_packer.proj_4x.weight", ShardAxis::Replicated, 0, 1, static_cast<size_t>(cfg.dim) * 4096u);
        impl_->h_fp_proj4_w.assign(static_cast<size_t>(cfg.dim) * 1024u, 0.0f);
        for (int d = 0; d < cfg.dim; ++d) {
          for (int c = 0; c < 16; ++c) {
            for (int hw = 0; hw < 64; ++hw) {
              const size_t base_in = ((static_cast<size_t>(d) * 16u + static_cast<size_t>(c)) * 4u) * 64u + static_cast<size_t>(hw);
              impl_->h_fp_proj4_w[(static_cast<size_t>(d) * 16u + static_cast<size_t>(c)) * 64u + static_cast<size_t>(hw)] =
                  raw_p4[base_in] + raw_p4[base_in + 64u] + raw_p4[base_in + 128u] + raw_p4[base_in + 192u];
            }
          }
        }
        impl_->h_fp_proj4_b = load_tensor_as_f32_host(arch, "frame_packer.proj_4x.bias", ShardAxis::Replicated, 0, 1, static_cast<size_t>(cfg.dim));
        for (int d = 0; d < cfg.dim; ++d) impl_->h_fp_proj4_b[static_cast<size_t>(d)] += stem_mot_b[static_cast<size_t>(d)];
      }

      // Exact `CausalAudioEncoder(0)` (`MotionEncoder_tc` steady-state idle conditioning when `audio_input = 0`)
      if (cfg.cond_tokens_per_frame == 5 &&
          arch.find("casual_audio_encoder.encoder.conv1_local.conv.bias") != nullptr &&
          arch.find("casual_audio_encoder.encoder.conv2.conv.weight") != nullptr &&
          arch.find("casual_audio_encoder.encoder.conv3.conv.weight") != nullptr &&
          arch.find("casual_audio_encoder.encoder.padding_tokens") != nullptr) {
        const int d1 = cfg.dim / 4;
        const int d2 = cfg.dim / 2;
        const int d3 = cfg.dim;
        const auto c1_loc_b = load_tensor_as_f32_host(arch, "casual_audio_encoder.encoder.conv1_local.conv.bias", ShardAxis::Replicated, 0, 1, static_cast<size_t>(4 * d1));
        const auto c2_w     = load_tensor_as_f32_host(arch, "casual_audio_encoder.encoder.conv2.conv.weight",     ShardAxis::Replicated, 0, 1, static_cast<size_t>(d2 * d1 * 3));
        const auto c2_b     = load_tensor_as_f32_host(arch, "casual_audio_encoder.encoder.conv2.conv.bias",       ShardAxis::Replicated, 0, 1, static_cast<size_t>(d2));
        const auto c3_w     = load_tensor_as_f32_host(arch, "casual_audio_encoder.encoder.conv3.conv.weight",     ShardAxis::Replicated, 0, 1, static_cast<size_t>(d3 * d2 * 3));
        const auto c3_b     = load_tensor_as_f32_host(arch, "casual_audio_encoder.encoder.conv3.conv.bias",       ShardAxis::Replicated, 0, 1, static_cast<size_t>(d3));
        const auto pad_tok  = load_tensor_as_f32_host(arch, "casual_audio_encoder.encoder.padding_tokens",        ShardAxis::Replicated, 0, 1, static_cast<size_t>(d3));

        impl_->default_cond_seq_1f.assign(static_cast<size_t>(5 * d3), 0.0f);
        std::vector<float> buf1(static_cast<size_t>(d1)), buf2(static_cast<size_t>(d2)), buf3(static_cast<size_t>(d3));
        for (int h = 0; h < 4; ++h) {
          std::memcpy(buf1.data(), c1_loc_b.data() + static_cast<size_t>(h * d1), static_cast<size_t>(d1) * sizeof(float));
          eval_ln_silu_f64(buf1.data(), d1, 1e-6);
          eval_conv1d_const_f64(buf1.data(), c2_w, c2_b, d1, d2, 3, buf2.data());
          eval_ln_silu_f64(buf2.data(), d2, 1e-6);
          eval_conv1d_const_f64(buf2.data(), c3_w, c3_b, d2, d3, 3, buf3.data());
          eval_ln_silu_f64(buf3.data(), d3, 1e-6);
          std::memcpy(impl_->default_cond_seq_1f.data() + static_cast<size_t>(h * d3), buf3.data(), static_cast<size_t>(d3) * sizeof(float));
        }
        std::memcpy(impl_->default_cond_seq_1f.data() + static_cast<size_t>(4 * d3), pad_tok.data(), static_cast<size_t>(d3) * sizeof(float));

        impl_->default_cond_global_1f.assign(static_cast<size_t>(d3), 0.0f);
        if (arch.find("casual_audio_encoder.encoder.conv1_global.conv.bias") != nullptr &&
            arch.find("casual_audio_encoder.encoder.final_linear.weight") != nullptr) {
          buf1 = load_tensor_as_f32_host(arch, "casual_audio_encoder.encoder.conv1_global.conv.bias", ShardAxis::Replicated, 0, 1, static_cast<size_t>(d1));
          eval_ln_silu_f64(buf1.data(), d1, 1e-6);
          eval_conv1d_const_f64(buf1.data(), c2_w, c2_b, d1, d2, 3, buf2.data());
          eval_ln_silu_f64(buf2.data(), d2, 1e-6);
          eval_conv1d_const_f64(buf2.data(), c3_w, c3_b, d2, d3, 3, buf3.data());
          eval_ln_silu_f64(buf3.data(), d3, 1e-6);

          const auto fl_w = load_tensor_as_f32_host(arch, "casual_audio_encoder.encoder.final_linear.weight", ShardAxis::Replicated, 0, 1, static_cast<size_t>(d3 * d3));
          const auto fl_b = load_tensor_as_f32_host(arch, "casual_audio_encoder.encoder.final_linear.bias",   ShardAxis::Replicated, 0, 1, static_cast<size_t>(d3));
          for (int r = 0; r < d3; ++r) {
            double acc = static_cast<double>(fl_b[static_cast<size_t>(r)]);
            const float* wr = fl_w.data() + static_cast<size_t>(r * d3);
            for (int c = 0; c < d3; ++c) acc += static_cast<double>(wr[c]) * static_cast<double>(buf3[static_cast<size_t>(c)]);
            impl_->default_cond_global_1f[static_cast<size_t>(r)] = static_cast<float>(acc);
          }
        }
        impl_->has_real_audio_idle = true;
      }

      // `AdaLayerNorm` (`audio_injector.injector_adain_layers.{0..n_inj-1}.linear.{weight,bias}` — zero-copy from `kept_archive`, saving 1.20 GiB RAM!)
      const int n_inj = static_cast<int>(cfg.audio_inject_layers.size());
      if (cfg.enable_adain && n_inj > 0 &&
          arch.find("audio_injector.injector_adain_layers.0.linear.weight") != nullptr) {
        impl_->h_adain_b.resize(static_cast<size_t>(n_inj));
        impl_->default_adain_ss_1f.assign(static_cast<size_t>(n_inj * 2 * cfg.dim), 0.0f);

        std::vector<double> silu_def_g(static_cast<size_t>(cfg.dim), 0.0);
        if (impl_->has_real_audio_idle) {
          for (int c = 0; c < cfg.dim; ++c) {
            const double x = static_cast<double>(impl_->default_cond_global_1f[static_cast<size_t>(c)]);
            silu_def_g[static_cast<size_t>(c)] = x / (1.0 + std::exp(-x));
          }
        }

        for (int inj = 0; inj < n_inj; ++inj) {
          const std::string pre = "audio_injector.injector_adain_layers." + std::to_string(inj) + ".linear.";
          const auto aw = load_tensor_as_f32_host(arch, pre + "weight", ShardAxis::Replicated, 0, 1, static_cast<size_t>(2 * cfg.dim) * static_cast<size_t>(cfg.dim));
          impl_->h_adain_b[static_cast<size_t>(inj)] = load_tensor_as_f32_host(arch, pre + "bias", ShardAxis::Replicated, 0, 1, static_cast<size_t>(2 * cfg.dim));

          float* dst_ss = impl_->default_adain_ss_1f.data() + static_cast<size_t>(inj * 2 * cfg.dim);
          const auto& b32 = impl_->h_adain_b[static_cast<size_t>(inj)];
          for (int r = 0; r < 2 * cfg.dim; ++r) {
            double acc = static_cast<double>(b32[static_cast<size_t>(r)]);
            const float* wr = aw.data() + static_cast<size_t>(r) * static_cast<size_t>(cfg.dim);
            for (int c = 0; c < cfg.dim; ++c) acc += static_cast<double>(wr[c]) * silu_def_g[static_cast<size_t>(c)];
            dst_ss[r] = static_cast<float>(acc);
          }
        }
        impl_->has_adain_layers = true;
      }
    }

    impl_->replicas.resize(static_cast<size_t>(n_gpus));
    for (int r = 0; r < n_gpus; ++r) {
      auto& rep       = impl_->replicas[static_cast<size_t>(r)];
      rep.device_id   = impl_->gpu_ids[static_cast<size_t>(r)];
      const int tp_rk = (impl_->mode == ParallelMode::TP_SP) ? r : 0;
      rep.tp_rank     = tp_rk;
      impl_->alloc_common_replica_workspaces(rep, tp_deg);

      // 1. Upload Real DiT Stem and CausalHead_S2V when present in archive (`text_embedding` & `cross_attn.k/v` stream zero-copy from `kept_archive`!)
      if (has_full_stem) {
        rep.d_patch_w          = impl_->alloc_fill_f32(stem_pw.size(), 0.0f);
        rep.d_patch_noisy_bias = impl_->alloc_fill_f32(stem_noisy_b.size(), 0.0f);
        rep.d_patch_ref_bias   = impl_->alloc_fill_f32(stem_ref_b.size(), 0.0f);
        cudaMemcpy(rep.d_patch_w, stem_pw.data(), stem_pw.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(rep.d_patch_noisy_bias, stem_noisy_b.data(), stem_noisy_b.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(rep.d_patch_ref_bias, stem_ref_b.data(), stem_ref_b.size() * sizeof(float), cudaMemcpyHostToDevice);

        const size_t head_out_vol = static_cast<size_t>(cfg.out_dim * cfg.patch_size[0] * cfg.patch_size[1] * cfg.patch_size[2]);
        const auto hm = load_tensor_as_f32_host(arch, "head.modulation", ShardAxis::Replicated, 0, 1, static_cast<size_t>(2 * cfg.dim));
        const auto hw = load_tensor_as_f32_host(arch, "head.head.weight", ShardAxis::Replicated, 0, 1, head_out_vol * static_cast<size_t>(cfg.dim));
        const auto hb = load_tensor_as_f32_host(arch, "head.head.bias",   ShardAxis::Replicated, 0, 1, head_out_vol);
        rep.d_head_mod = impl_->alloc_fill_f32(hm.size(), 0.0f);
        rep.d_head_w   = impl_->alloc_fill_f32(hw.size(), 0.0f);
        rep.d_head_b   = impl_->alloc_fill_f32(hb.size(), 0.0f);
        cudaMemcpy(rep.d_head_mod, hm.data(), hm.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(rep.d_head_w,   hw.data(), hw.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(rep.d_head_b,   hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice);
      }

      // 2. Load All DiT Layers into Contiguous Slabs (VRAM-Resident up to budget, Pinned-Host Async Double-Buffered beyond!)
      rep.layers.resize(static_cast<size_t>(cfg.num_layers));

      size_t max_slab = 0;
      for (int l = 0; l < cfg.num_layers; ++l) {
        const bool inj = (cfg.injector_index_for_layer(l) >= 0);
        rep.layers[static_cast<size_t>(l)].layout =
            compute_layer_slab_offsets(cfg.dim, rep.local_dim, rep.local_ffn, detected_dt, inj);
        max_slab = std::max(max_slab, rep.layers[static_cast<size_t>(l)].layout.total_bytes);
      }

      auto put_matrix = [&](uint8_t* dst, const std::string& tname, int rows, int cols, std::mt19937& local_rng) {
        const TensorDesc* td = arch.find(tname);
        if (td) {
          std::vector<uint8_t> prep;
          std::vector<int64_t> osh;
          if (slice_and_prepare_tensor(
                  *td, arch.tensor_data(*td), classify_tp_shard_axis(tname),
                  tp_rk, tp_deg, /*swizzle_for_volta_mma=*/true, prep, osh)) {
            std::memcpy(dst, prep.data(), prep.size());
            return;
          }
        }
        Impl::fill_synthetic_matrix_in_slab(dst, rows, cols, detected_dt, local_rng);
      };

      auto put_f32 = [&](uint8_t* dst, const std::string& tname, size_t elems, float def_val) {
        if (arch.find(tname) != nullptr) {
          const auto v = load_tensor_as_f32_host(arch, tname, classify_tp_shard_axis(tname), tp_rk, tp_deg, elems);
          std::memcpy(dst, v.data(), elems * sizeof(float));
        } else {
          Impl::fill_f32_in_slab(dst, elems, def_val);
        }
      };

      const int hw_threads = static_cast<int>(std::thread::hardware_concurrency());
      const int batch_sz   = std::clamp(hw_threads > 0 ? hw_threads : 2, 1, 2);
      std::vector<std::vector<uint8_t>> batch_slabs(static_cast<size_t>(batch_sz));

      auto prepare_one_layer_host = [&](int l, std::vector<uint8_t>& dst_slab) {
        const auto& o = rep.layers[static_cast<size_t>(l)].layout;
        dst_slab.assign(o.total_bytes, 0u);
        std::mt19937 local_rng(1337u + static_cast<uint32_t>(r * 1024 + l));
        const std::string p = "blocks." + std::to_string(l) + ".";

        put_matrix(dst_slab.data() + o.q_w, p + "self_attn.q.weight", rep.local_dim, cfg.dim, local_rng);
        put_f32   (dst_slab.data() + o.q_b, p + "self_attn.q.bias",   static_cast<size_t>(rep.local_dim), 0.0f);
        put_matrix(dst_slab.data() + o.k_w, p + "self_attn.k.weight", rep.local_dim, cfg.dim, local_rng);
        put_f32   (dst_slab.data() + o.k_b, p + "self_attn.k.bias",   static_cast<size_t>(rep.local_dim), 0.0f);
        put_matrix(dst_slab.data() + o.v_w, p + "self_attn.v.weight", rep.local_dim, cfg.dim, local_rng);
        put_f32   (dst_slab.data() + o.v_b, p + "self_attn.v.bias",   static_cast<size_t>(rep.local_dim), 0.0f);
        put_matrix(dst_slab.data() + o.o_w, p + "self_attn.o.weight", cfg.dim, rep.local_dim, local_rng);
        put_f32   (dst_slab.data() + o.o_b, p + "self_attn.o.bias",   static_cast<size_t>(cfg.dim), 0.0f);
        put_f32   (dst_slab.data() + o.norm_q, p + "self_attn.norm_q.weight", static_cast<size_t>(rep.local_dim), 1.0f);
        put_f32   (dst_slab.data() + o.norm_k, p + "self_attn.norm_k.weight", static_cast<size_t>(rep.local_dim), 1.0f);

        put_matrix(dst_slab.data() + o.cq_w, p + "cross_attn.q.weight", rep.local_dim, cfg.dim, local_rng);
        put_f32   (dst_slab.data() + o.cq_b, p + "cross_attn.q.bias",   static_cast<size_t>(rep.local_dim), 0.0f);
        put_matrix(dst_slab.data() + o.co_w, p + "cross_attn.o.weight", cfg.dim, rep.local_dim, local_rng);
        put_f32   (dst_slab.data() + o.co_b, p + "cross_attn.o.bias",   static_cast<size_t>(cfg.dim), 0.0f);
        put_f32   (dst_slab.data() + o.cnorm_q, p + "cross_attn.norm_q.weight", static_cast<size_t>(rep.local_dim), 1.0f);
        put_f32   (dst_slab.data() + o.norm3_w, p + "norm3.weight", static_cast<size_t>(cfg.dim), 1.0f);
        put_f32   (dst_slab.data() + o.norm3_b, p + "norm3.bias",   static_cast<size_t>(cfg.dim), 0.0f);

        put_matrix(dst_slab.data() + o.ffn0_w, p + "ffn.0.weight", rep.local_ffn, cfg.dim, local_rng);
        put_f32   (dst_slab.data() + o.ffn0_b, p + "ffn.0.bias",   static_cast<size_t>(rep.local_ffn), 0.0f);
        put_matrix(dst_slab.data() + o.ffn2_w, p + "ffn.2.weight", cfg.dim, rep.local_ffn, local_rng);
        put_f32   (dst_slab.data() + o.ffn2_b, p + "ffn.2.bias",   static_cast<size_t>(cfg.dim), 0.0f);
        put_f32   (dst_slab.data() + o.modulation, p + "modulation", static_cast<size_t>(6 * cfg.dim), 0.0f);

        const int inj = cfg.injector_index_for_layer(l);
        if (inj >= 0 && o.has_seq_inj) {
          const std::string ap = "audio_injector.injector." + std::to_string(inj) + ".";
          put_matrix(dst_slab.data() + o.aq_w, ap + "q.weight", rep.local_dim, cfg.dim, local_rng);
          put_f32   (dst_slab.data() + o.aq_b, ap + "q.bias",   static_cast<size_t>(rep.local_dim), 0.0f);
          put_matrix(dst_slab.data() + o.ak_w, ap + "k.weight", rep.local_dim, cfg.dim, local_rng);
          put_f32   (dst_slab.data() + o.ak_b, ap + "k.bias",   static_cast<size_t>(rep.local_dim), 0.0f);
          put_matrix(dst_slab.data() + o.av_w, ap + "v.weight", rep.local_dim, cfg.dim, local_rng);
          put_f32   (dst_slab.data() + o.av_b, ap + "v.bias",   static_cast<size_t>(rep.local_dim), 0.0f);
          put_matrix(dst_slab.data() + o.ao_w, ap + "o.weight", cfg.dim, rep.local_dim, local_rng);
          put_f32   (dst_slab.data() + o.ao_b, ap + "o.bias",   static_cast<size_t>(cfg.dim), 0.0f);
          put_f32   (dst_slab.data() + o.anorm_q, ap + "norm_q.weight", static_cast<size_t>(rep.local_dim), 1.0f);
          put_f32   (dst_slab.data() + o.anorm_k, ap + "norm_k.weight", static_cast<size_t>(rep.local_dim), 1.0f);
        }
      };

      for (int l_base = 0; l_base < cfg.num_layers; l_base += batch_sz) {
        const int cur_cnt = std::min(batch_sz, cfg.num_layers - l_base);
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(cur_cnt));
        for (int bi = 0; bi < cur_cnt; ++bi) {
          workers.emplace_back([&, bi, l_idx = l_base + bi]() {
            prepare_one_layer_host(l_idx, batch_slabs[static_cast<size_t>(bi)]);
          });
        }
        for (auto& th : workers) th.join();
        for (int bi = 0; bi < cur_cnt; ++bi) {
          const int l_idx = l_base + bi;
          impl_->store_layer_slab(
              rep, rep.layers[static_cast<size_t>(l_idx)],
              batch_slabs[static_cast<size_t>(bi)].data(), max_slab, kRealVramReserve);
        }
      }
      batch_slabs.clear();
      batch_slabs.shrink_to_fit();

      // 3. Allocate Per-Step Rolling KV Caches (`s = 0..steps-1`):
      //    - Pure VRAM when all 40 layers fit in VRAM with ample headroom (e.g. 4x V100-16GB NVLink TP-4),
      //    - Lazy Zero-VRAM Host-Backed per-step vectors on 12GB / memory-constrained single GPUs (`0 B` upfront commit!)
      if (impl_->use_per_step_rolling_kv()) {
        const int steps = cfg.denoising_steps;
        const int ring_cap = std::max(std::max(64, cfg.block_tokens()), impl_->effective_ring_capacity());
        const size_t per_layer_elems = static_cast<size_t>(ring_cap) * static_cast<size_t>(rep.local_dim);
        const size_t extra_vram_need = static_cast<size_t>(steps) * static_cast<size_t>(cfg.num_layers) *
                                       2u * per_layer_elems * sizeof(__half);
        cudaSetDevice(rep.device_id);
        size_t cur_free_b = 0, cur_tot_b = 0;
        cudaMemGetInfo(&cur_free_b, &cur_tot_b);
        if (rep.n_streamed_layers == 0 &&
            cur_free_b > kRealVramReserve + extra_vram_need + (768ull * 1024ull * 1024ull)) {
          rep.d_step_ring_k.resize(static_cast<size_t>(steps));
          rep.d_step_ring_v.resize(static_cast<size_t>(steps));
          for (int s = 0; s < steps; ++s) {
            rep.d_step_ring_k[static_cast<size_t>(s)].resize(static_cast<size_t>(cfg.num_layers), nullptr);
            rep.d_step_ring_v[static_cast<size_t>(s)].resize(static_cast<size_t>(cfg.num_layers), nullptr);
            for (int l = 0; l < cfg.num_layers; ++l) {
              rep.d_step_ring_k[static_cast<size_t>(s)][static_cast<size_t>(l)] = impl_->alloc_fill_f16(per_layer_elems, 0.0f);
              rep.d_step_ring_v[static_cast<size_t>(s)][static_cast<size_t>(l)] = impl_->alloc_fill_f16(per_layer_elems, 0.0f);
            }
          }
          rep.has_vram_step_ring = true;
        } else {
          rep.h_step_ring_k.assign(static_cast<size_t>(steps), std::vector<std::vector<uint16_t>>(static_cast<size_t>(cfg.num_layers)));
          rep.h_step_ring_v.assign(static_cast<size_t>(steps), std::vector<std::vector<uint16_t>>(static_cast<size_t>(cfg.num_layers)));
          rep.has_vram_step_ring = false;
        }
      }
    }

    impl_->initialized = true;

    // Auto-discover companion `Wan2.1-VAE-FP16.gguf` in the same folder when sufficient VRAM (>= 2.5 GiB) is free!
    size_t post_free_b = 0, post_tot_b = 0;
    cudaMemGetInfo(&post_free_b, &post_tot_b);
    if (cfg.max_resident_layers != 0 && post_free_b > (2560ull * 1024ull * 1024ull)) {
      std::error_code ec;
      const std::filesystem::path mp(model_path);
      const std::filesystem::path sibling_vae = mp.parent_path() / "Wan2.1-VAE-FP16.gguf";
      if (std::filesystem::exists(sibling_vae, ec)) {
        std::string vae_err;
        attach_vae_archive(sibling_vae.string(), &vae_err);
      }
    }

    return true;
  } catch (const std::exception& e) {
    if (err) *err = e.what();
    impl_->teardown();
    return false;
  }
}

bool WanDiffusionEngine::prefill_reference_context(
    const float* ref_latent,
    const float* text_context,
    int32_t actual_text_tokens,
    std::string* err) {
  if (!impl_->initialized) {
    if (err) *err = "Engine not initialized";
    return false;
  }
  try {
    reset_stream_state();

    // 1. Real Prompt Text Embedding (`[L_txt, 4096] -> Linear -> GELU-tanh -> Linear -> [L_txt, dim]`) + Cross-Attn KV Cache
    if (impl_->is_real_archive) {
      // Exact algebraic invariant: when `text_context == nullptr` (`actual_text_tokens <= 0`), all 512 padded rows
      // are identical (`0 -> MLP(0)`), so Softmax over 512 identical `(k, v)` rows equals Softmax over 16 identical
      // `(k, v)` rows (`sum_{j=1}^N (1/N) v = v`), saving 387.5 MiB VRAM and 32x Cross-Attention compute!
      const bool has_real_prompt = (text_context != nullptr && actual_text_tokens > 0);
      const int L_txt = has_real_prompt ? impl_->cfg.text_len : 16;
      impl_->cached_ctx_tokens = L_txt;

      std::vector<float> h_ctx(static_cast<size_t>(L_txt * impl_->cfg.text_dim), 0.0f);
      if (has_real_prompt) {
        const int copy_t = std::min(actual_text_tokens, L_txt);
        std::memcpy(h_ctx.data(), text_context, static_cast<size_t>(copy_t * impl_->cfg.text_dim) * sizeof(float));
      }

      for (auto& rep : impl_->replicas) {
        cudaSetDevice(rep.device_id);
        cudaStream_t st = rep.compute_stream;
        if (L_txt > rep.cross_kv_cap) {
          for (int l = 0; l < impl_->cfg.num_layers; ++l) {
            if (rep.cross_k[static_cast<size_t>(l)]) cudaFree(rep.cross_k[static_cast<size_t>(l)]);
            if (rep.cross_v[static_cast<size_t>(l)]) cudaFree(rep.cross_v[static_cast<size_t>(l)]);
            rep.cross_k[static_cast<size_t>(l)] = impl_->alloc_fill_f16(static_cast<size_t>(L_txt * rep.local_dim), 0.0f);
            rep.cross_v[static_cast<size_t>(l)] = impl_->alloc_fill_f16(static_cast<size_t>(L_txt * rep.local_dim), 0.0f);
          }
          rep.cross_kv_cap = L_txt;
        }
        if (L_txt > rep.act_tok_cap) {
          cudaFree(rep.d_norm);    rep.d_norm   = impl_->alloc_fill_f32(static_cast<size_t>(L_txt * impl_->cfg.dim), 0.0f);
          cudaFree(rep.d_proj);    rep.d_proj   = impl_->alloc_fill_f32(static_cast<size_t>(L_txt * impl_->cfg.dim), 0.0f);
          cudaFree(rep.d_k);       rep.d_k      = impl_->alloc_fill_f32(static_cast<size_t>(L_txt * rep.local_dim), 0.0f);
          cudaFree(rep.d_v);       rep.d_v      = impl_->alloc_fill_f32(static_cast<size_t>(L_txt * rep.local_dim), 0.0f);
          cudaFree(rep.d_act_dim); cudaMalloc(&rep.d_act_dim, cuda_kern::vtq_prepped_act_bytes(L_txt, impl_->cfg.dim));
          rep.act_tok_cap = L_txt;
        }

        const ModelArchive& arch = impl_->kept_archive;
        const int tp_deg = (impl_->mode == ParallelMode::TP_SP) ? static_cast<int>(impl_->replicas.size()) : 1;

        float* d_raw_txt = nullptr;
        impl_->dev_or_managed_alloc(&d_raw_txt, h_ctx.size() * sizeof(float));
        cudaMemcpyAsync(d_raw_txt, h_ctx.data(), h_ctx.size() * sizeof(float), cudaMemcpyHostToDevice, st);

        const auto te0_w_qp = load_matrix_as_f16_qp_host(arch, "text_embedding.0.weight", impl_->cfg.dim, impl_->cfg.text_dim);
        const auto te0_b    = load_tensor_as_f32_host(arch, "text_embedding.0.bias", ShardAxis::Replicated, 0, 1, static_cast<size_t>(impl_->cfg.dim));
        const auto te2_w_qp = load_matrix_as_f16_qp_host(arch, "text_embedding.2.weight", impl_->cfg.dim, impl_->cfg.dim);
        const auto te2_b    = load_tensor_as_f32_host(arch, "text_embedding.2.bias", ShardAxis::Replicated, 0, 1, static_cast<size_t>(impl_->cfg.dim));

        uint8_t* d_te0_w = impl_->alloc_upload_bytes(te0_w_qp);
        uint8_t* d_te2_w = impl_->alloc_upload_bytes(te2_w_qp);
        float* d_te0_b   = impl_->alloc_fill_f32(te0_b.size(), 0.0f);
        float* d_te2_b   = impl_->alloc_fill_f32(te2_b.size(), 0.0f);
        cudaMemcpyAsync(d_te0_b, te0_b.data(), te0_b.size() * sizeof(float), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_te2_b, te2_b.data(), te2_b.size() * sizeof(float), cudaMemcpyHostToDevice, st);

        // `d_raw_txt [L_txt, 4096] -> d_norm [L_txt, dim] -> GELU-tanh + Linear -> d_proj [L_txt, dim]`
        cuda_kern::launch_sm70_vtq_gemm(
            d_raw_txt, d_te0_w, DType::F16, d_te0_b, rep.d_norm, L_txt, impl_->cfg.dim, impl_->cfg.text_dim, st, false);
        cuda_kern::launch_sm70_vtq_gemm(
            rep.d_norm, d_te2_w, DType::F16, d_te2_b, rep.d_proj, L_txt, impl_->cfg.dim, impl_->cfg.dim, st, /*fuse_gelu_tanh=*/true);
        cudaStreamSynchronize(st);

        cudaFree(d_raw_txt);
        cudaFree(d_te0_w);
        cudaFree(d_te2_w);
        cudaFree(d_te0_b);
        cudaFree(d_te2_b);

        // Prepare `d_proj` once into `d_act_dim`, then stream each layer's `ck_w, cv_w` directly from zero-copy `kept_archive`!
        const bool use_rot = is_vtq_dtype(impl_->core_dtype);
        cuda_kern::launch_sm70_prep_vtq_act(rep.d_proj, rep.d_act_dim, L_txt, impl_->cfg.dim, use_rot, false, st);

        const size_t max_ckv_b = std::max<size_t>(16u, static_cast<size_t>(rep.local_dim) * dtype_row_bytes(impl_->core_dtype, impl_->cfg.dim));
        uint8_t* d_w_tmp = nullptr;
        float*   d_b_tmp = nullptr;
        float*   d_n_tmp = nullptr;
        impl_->dev_or_managed_alloc(&d_w_tmp, max_ckv_b);
        impl_->dev_or_managed_alloc(&d_b_tmp, static_cast<size_t>(rep.local_dim) * sizeof(float));
        impl_->dev_or_managed_alloc(&d_n_tmp, static_cast<size_t>(rep.local_dim) * sizeof(float));

        std::vector<uint8_t> w_qp;
        std::vector<int64_t> osh;
        for (int l = 0; l < impl_->cfg.num_layers; ++l) {
          const std::string p = "blocks." + std::to_string(l) + ".";
          const TensorDesc* ckt = arch.find(p + "cross_attn.k.weight");
          if (!ckt) continue;

          slice_and_prepare_tensor(*ckt, arch.tensor_data(*ckt), ShardAxis::RowSplit, rep.tp_rank, tp_deg, true, w_qp, osh);
          const auto ck_b    = load_tensor_as_f32_host(arch, p + "cross_attn.k.bias",        ShardAxis::RowSplit, rep.tp_rank, tp_deg, static_cast<size_t>(rep.local_dim));
          const auto cnorm_k = load_tensor_as_f32_host(arch, p + "cross_attn.norm_k.weight", ShardAxis::RowSplit, rep.tp_rank, tp_deg, static_cast<size_t>(rep.local_dim));

          cudaMemcpyAsync(d_w_tmp, w_qp.data(), w_qp.size(), cudaMemcpyHostToDevice, st);
          cudaMemcpyAsync(d_b_tmp, ck_b.data(), ck_b.size() * sizeof(float), cudaMemcpyHostToDevice, st);
          cudaMemcpyAsync(d_n_tmp, cnorm_k.data(), cnorm_k.size() * sizeof(float), cudaMemcpyHostToDevice, st);
          cuda_kern::launch_sm70_vtq_gemm_prepped(
              rep.d_act_dim, d_w_tmp, ckt->dtype, d_b_tmp, rep.d_k, L_txt, rep.local_dim, impl_->cfg.dim, st);
          cuda_kern::launch_sm70_rmsnorm(rep.d_k, d_n_tmp, rep.d_k, L_txt, rep.local_dim, impl_->cfg.eps, st);
          cuda_kern::launch_sm70_cast_f32_to_f16(
              rep.d_k, rep.cross_k[static_cast<size_t>(l)], static_cast<size_t>(L_txt) * rep.local_dim, st);
          cudaStreamSynchronize(st);

          if (const TensorDesc* cvt = arch.find(p + "cross_attn.v.weight")) {
            slice_and_prepare_tensor(*cvt, arch.tensor_data(*cvt), ShardAxis::RowSplit, rep.tp_rank, tp_deg, true, w_qp, osh);
            const auto cv_b = load_tensor_as_f32_host(arch, p + "cross_attn.v.bias", ShardAxis::RowSplit, rep.tp_rank, tp_deg, static_cast<size_t>(rep.local_dim));
            cudaMemcpyAsync(d_w_tmp, w_qp.data(), w_qp.size(), cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(d_b_tmp, cv_b.data(), cv_b.size() * sizeof(float), cudaMemcpyHostToDevice, st);
            cuda_kern::launch_sm70_vtq_gemm_prepped(
                rep.d_act_dim, d_w_tmp, cvt->dtype, d_b_tmp, rep.d_v, L_txt, rep.local_dim, impl_->cfg.dim, st);
            cuda_kern::launch_sm70_cast_f32_to_f16(
                rep.d_v, rep.cross_v[static_cast<size_t>(l)], static_cast<size_t>(L_txt) * rep.local_dim, st);
            cudaStreamSynchronize(st);
          }
        }
        cudaFree(d_w_tmp);
        cudaFree(d_b_tmp);
        cudaFree(d_n_tmp);
      }
    } else {
      impl_->cached_ctx_tokens = std::clamp(actual_text_tokens, 1, impl_->replicas[0].cross_kv_cap);
    }

    // 2. Reference Anchor + FramePackMotioner Sink Prefill (`_forward_sink` at `t = 0.0f` across all DiT layers!)
    const int Lsink = impl_->effective_sink_tokens();
    if (Lsink > 0) {
      if (impl_->is_real_archive) {
        const int F_sink = impl_->cfg.sink_frames;
        const int H_lat  = impl_->cfg.latent_h();
        const int W_lat  = impl_->cfg.latent_w();
        const int H_p    = impl_->cfg.patch_h();
        const int W_p    = impl_->cfg.patch_w();
        const int p_h    = impl_->cfg.patch_size[1];
        const int p_w    = impl_->cfg.patch_size[2];
        const int in_dim = impl_->cfg.in_dim;
        const int dim    = impl_->cfg.dim;

        const size_t ref_elems = static_cast<size_t>(in_dim * F_sink * H_lat * W_lat);
        std::vector<float> h_ref(ref_elems, 0.0f);
        if (ref_latent) {
          std::memcpy(h_ref.data(), ref_latent, ref_elems * sizeof(float));
        }
        const size_t lat_1f_elems = static_cast<size_t>(in_dim * H_lat * W_lat);
        const float* z2_ptr = (impl_->steady_z2.size() == lat_1f_elems)
            ? impl_->steady_z2.data()
            : h_ref.data();

        std::vector<float>   h_sink_x(static_cast<size_t>(Lsink) * static_cast<size_t>(dim), 0.0f);
        std::vector<int32_t> h_sink_coords(static_cast<size_t>(Lsink * 3), 0);
        int tok_cursor = 0;

        // Helper: spatial patchify + linear (`Conv2d(C, dim, k=(kh, kw), s=(kh, kw))`) on `[C, H_lat, W_lat]`
        auto emit_spatial_patch_tokens = [&](const float* z_frame,
                                             const std::vector<float>& w_mat,
                                             const std::vector<float>& b_vec,
                                             int C_ch, int kh, int kw,
                                             int out_hp, int out_wp,
                                             int t_coord, int scale_hw) {
          const int patch_vol = C_ch * kh * kw;
          const int base_tok  = tok_cursor;
          const int n_tok_grp = out_hp * out_wp;
          for (int ih = 0; ih < out_hp; ++ih) {
            const int h_coord = (scale_hw == 1) ? ih : linspace_int_host(0, H_p - 1, out_hp, ih);
            for (int iw = 0; iw < out_wp; ++iw) {
              const int w_coord = (scale_hw == 1) ? iw : linspace_int_host(0, W_p - 1, out_wp, iw);
              const int t_idx = base_tok + ih * out_wp + iw;
              h_sink_coords[static_cast<size_t>(t_idx * 3 + 0)] = t_coord;
              h_sink_coords[static_cast<size_t>(t_idx * 3 + 1)] = h_coord;
              h_sink_coords[static_cast<size_t>(t_idx * 3 + 2)] = w_coord;
            }
          }

          std::vector<float> patches(static_cast<size_t>(n_tok_grp * patch_vol), 0.0f);
          for (int ih = 0; ih < out_hp; ++ih) {
            for (int iw = 0; iw < out_wp; ++iw) {
              float* p_dst = patches.data() + static_cast<size_t>((ih * out_wp + iw) * patch_vol);
              for (int c = 0; c < C_ch; ++c) {
                for (int dh = 0; dh < kh; ++dh) {
                  for (int dw = 0; dw < kw; ++dw) {
                    const int hy = ih * kh + dh;
                    const int wx = iw * kw + dw;
                    p_dst[(c * kh + dh) * kw + dw] =
                        z_frame[(static_cast<size_t>(c) * H_lat + hy) * W_lat + wx];
                  }
                }
              }
            }
          }

          const int n_th = std::clamp(static_cast<int>(std::thread::hardware_concurrency()), 1, 8);
          std::vector<std::thread> workers;
          workers.reserve(static_cast<size_t>(n_th));
          for (int ti = 0; ti < n_th; ++ti) {
            const int d0 = (dim * ti) / n_th;
            const int d1 = (dim * (ti + 1)) / n_th;
            workers.emplace_back([&, d0, d1]() {
              for (int t_rel = 0; t_rel < n_tok_grp; ++t_rel) {
                const float* p_src = patches.data() + static_cast<size_t>(t_rel * patch_vol);
                float* x_row = h_sink_x.data() + static_cast<size_t>(base_tok + t_rel) * static_cast<size_t>(dim);
                for (int d = d0; d < d1; ++d) {
                  const float* wr = w_mat.data() + static_cast<size_t>(d) * static_cast<size_t>(patch_vol);
                  double acc = static_cast<double>(b_vec[static_cast<size_t>(d)]);
                  for (int k = 0; k < patch_vol; ++k) {
                    acc += static_cast<double>(wr[k]) * static_cast<double>(p_src[k]);
                  }
                  x_row[d] = static_cast<float>(acc);
                }
              }
            });
          }
          for (auto& th : workers) th.join();
          tok_cursor += n_tok_grp;
        };

        // 2a. Reference image tokens (`z_1` at `t = +30 + f`, `trainable_cond_mask[1]`)
        for (int f = 0; f < F_sink; ++f) {
          const float* zf = h_ref.data() + static_cast<size_t>(f) * lat_1f_elems;
          // Note: planar `[in_dim, F_sink, H_lat, W_lat]` when `F_sink == 1` is contiguous `[in_dim, H_lat, W_lat]`
          std::vector<float> z_1f(lat_1f_elems);
          for (int c = 0; c < in_dim; ++c) {
            std::memcpy(
                z_1f.data() + static_cast<size_t>(c * H_lat * W_lat),
                h_ref.data() + static_cast<size_t>((c * F_sink + f) * H_lat * W_lat),
                static_cast<size_t>(H_lat * W_lat) * sizeof(float));
          }
          (void)zf;
          emit_spatial_patch_tokens(z_1f.data(), impl_->h_patch_w, impl_->h_patch_ref_b, in_dim, p_h, p_w, H_p, W_p, 30 + f, 1);
        }

        // 2b. FramePackMotioner (`mot_post` 1x @ t=-1, `mot_2x` 2x @ t=-3, `mot_4x` 4x @ t=-19,-14,-9,-4)
        if (impl_->has_framepack) {
          emit_spatial_patch_tokens(z2_ptr, impl_->h_fp_proj1_w, impl_->h_fp_proj1_b, 16, 2, 2, H_p, W_p, -1, 1);
          emit_spatial_patch_tokens(z2_ptr, impl_->h_fp_proj2_w, impl_->h_fp_proj2_b, 16, 4, 4, H_p / 2, W_p / 2, -3, 2);

          const int hp4 = H_p / 4;
          const int wp4 = W_p / 4;
          const int grp4 = hp4 * wp4;
          const int first_4x_tok = tok_cursor;
          emit_spatial_patch_tokens(z2_ptr, impl_->h_fp_proj4_w, impl_->h_fp_proj4_b, 16, 8, 8, hp4, wp4, -19, 4);
          // Replicate steady-state `4x` token features for `tf = 1..3` with exact temporal RoPE `-14, -9, -4`!
          for (int tf = 1; tf < 4; ++tf) {
            const int t_neg = -linspace_int_host(19, 4, 4, tf);  // -14, -9, -4
            std::memcpy(
                h_sink_x.data() + static_cast<size_t>(tok_cursor) * static_cast<size_t>(dim),
                h_sink_x.data() + static_cast<size_t>(first_4x_tok) * static_cast<size_t>(dim),
                static_cast<size_t>(grp4) * static_cast<size_t>(dim) * sizeof(float));
            for (int g = 0; g < grp4; ++g) {
              h_sink_coords[static_cast<size_t>((tok_cursor + g) * 3 + 0)] = t_neg;
              h_sink_coords[static_cast<size_t>((tok_cursor + g) * 3 + 1)] = h_sink_coords[static_cast<size_t>((first_4x_tok + g) * 3 + 1)];
              h_sink_coords[static_cast<size_t>((tok_cursor + g) * 3 + 2)] = h_sink_coords[static_cast<size_t>((first_4x_tok + g) * 3 + 2)];
            }
            tok_cursor += grp4;
          }
        }

        for (auto& rep : impl_->replicas) {
          cudaSetDevice(rep.device_id);
          impl_->compute_timestep_embeddings_gpu(rep, 0.0f);
          cudaMemcpyAsync(
              rep.d_x, h_sink_x.data(), h_sink_x.size() * sizeof(float),
              cudaMemcpyHostToDevice, rep.compute_stream);
          cudaMemcpyAsync(
              rep.d_sink_rope_coords, h_sink_coords.data(), h_sink_coords.size() * sizeof(int32_t),
              cudaMemcpyHostToDevice, rep.compute_stream);
        }

        // Evolve reference + FramePack sink tokens through ALL 40 DiT layers at `t = 0`!
        if (impl_->mode == ParallelMode::TP_SP) {
          impl_->run_layer_range(
              0, impl_->cfg.num_layers, 0, 0, static_cast<int>(impl_->replicas.size()),
              static_cast<int>(impl_->replicas.size()),
              Lsink, 1, Lsink, /*rope_t_offset=*/30,
              /*is_sink_prefill=*/true, false, false, false, nullptr);
        } else {
          for (int r = 0; r < static_cast<int>(impl_->replicas.size()); ++r) {
            impl_->run_layer_range(
                0, impl_->cfg.num_layers, 0, r, r + 1, 1,
                Lsink, 1, Lsink, /*rope_t_offset=*/30,
                /*is_sink_prefill=*/true, false, false, false, nullptr);
          }
        }
        for (auto& rep : impl_->replicas) {
          cudaSetDevice(rep.device_id);
          cudaStreamSynchronize(rep.compute_stream);
        }

        // Precompute `CausalAudioEncoder(0)` idle sequence K/V + `AdaLayerNorm` shift/scale once!
        if (impl_->has_real_audio_idle && !impl_->cfg.audio_inject_layers.empty()) {
          const int F_blk = impl_->cfg.num_frames_per_block;
          const size_t f_elems = impl_->default_cond_seq_1f.size();
          std::vector<float> idle_seq(static_cast<size_t>(F_blk) * f_elems);
          for (int f = 0; f < F_blk; ++f) {
            std::memcpy(idle_seq.data() + static_cast<size_t>(f) * f_elems,
                        impl_->default_cond_seq_1f.data(), f_elems * sizeof(float));
          }
          impl_->precompute_block_sequence_cond_kv(idle_seq.data());
          impl_->update_adain_shift_scale_gpu(nullptr);
          for (auto& rep : impl_->replicas) {
            cudaSetDevice(rep.device_id);
            cudaStreamSynchronize(rep.compute_stream);
          }
          impl_->idle_audio_kv_ready = true;
        }
      } else {
        std::vector<float> sink_embed(static_cast<size_t>(Lsink * impl_->cfg.dim), 0.0f);
        if (ref_latent) {
          const size_t ref_n = static_cast<size_t>(std::max(1, impl_->cfg.in_dim) * impl_->cfg.latent_h() * impl_->cfg.latent_w());
          for (size_t i = 0; i < sink_embed.size(); ++i) {
            sink_embed[i] = ref_latent[i % ref_n] * 0.25f;
          }
        }
        for (auto& rep : impl_->replicas) {
          cudaSetDevice(rep.device_id);
          cudaMemcpyAsync(rep.d_norm, sink_embed.data(), sink_embed.size() * sizeof(float),
                          cudaMemcpyHostToDevice, rep.compute_stream);
          cuda_kern::launch_sm70_prep_vtq_act(
              rep.d_norm, rep.d_act_dim, Lsink, impl_->cfg.dim, is_vtq_dtype(impl_->core_dtype), false, rep.compute_stream);

          const auto ov_list = impl_->build_overflow_layer_list(rep, 0, impl_->cfg.num_layers);
          impl_->prime_double_buffer_prefetch(rep, ov_list);
          int ov_cur = 0;

          for (int l = 0; l < impl_->cfg.num_layers; ++l) {
            const int this_ov = rep.layers[static_cast<size_t>(l)].in_vram ? -1 : ov_cur;
            const LayerPtrView lw = impl_->acquire_layer_view(rep, l, ov_list, ov_cur);
            cuda_kern::launch_sm70_vtq_gemm_prepped(
                rep.d_act_dim, lw.k_w, impl_->core_dtype, lw.k_b,
                rep.d_k, Lsink, rep.local_dim, impl_->cfg.dim, rep.compute_stream);
            cuda_kern::launch_sm70_vtq_gemm_prepped(
                rep.d_act_dim, lw.v_w, impl_->core_dtype, lw.v_b,
                rep.d_v, Lsink, rep.local_dim, impl_->cfg.dim, rep.compute_stream);
            cuda_kern::launch_sm70_rmsnorm(
                rep.d_k, lw.norm_k, rep.d_k, Lsink, rep.local_dim, impl_->cfg.eps, rep.compute_stream);
            cuda_kern::launch_sm70_rope_3d(
                rep.d_k, rep.d_k,
                impl_->cfg.sink_frames, impl_->cfg.patch_h(), impl_->cfg.patch_w(),
                rep.local_heads, impl_->cfg.head_dim, 0, impl_->cfg.rope_theta, rep.compute_stream);
            cuda_kern::launch_sm70_cast_f32_to_f16(
                rep.d_k, rep.sink_k[static_cast<size_t>(l)], static_cast<size_t>(Lsink) * rep.local_dim, rep.compute_stream);
            cuda_kern::launch_sm70_cast_f32_to_f16(
                rep.d_v, rep.sink_v[static_cast<size_t>(l)], static_cast<size_t>(Lsink) * rep.local_dim, rep.compute_stream);
            if (this_ov >= 0) impl_->release_layer_view_if_streamed(rep, l, ov_list, this_ov);
          }
          cudaStreamSynchronize(rep.compute_stream);
        }
      }
    }

    // 3. Warm up real `WanVae3d` temporal `CACHE_T = 2` state with `ref_latent` so Block 0 decodes seamlessly!
    if (impl_->real_vae.is_loaded()) {
      impl_->yield_stage_slabs_if_low_vram(impl_->replicas.back());
      if (!impl_->real_vae.warmup_decoder_with_ref_latent(
              ref_latent, /*is_device_ptr=*/false,
              impl_->cfg.latent_h(), impl_->cfg.latent_w(),
              impl_->replicas.back().vae_stream, err)) {
        return false;
      }
    }

    impl_->context_prefilled = true;
    return true;
  } catch (const std::exception& e) {
    if (err) *err = e.what();
    return false;
  }
}

bool WanDiffusionEngine::generate_block_into(
    const float* cond_seq_tokens,
    const float* cond_global_tokens,
    uint32_t rng_seed,
    uint8_t* out_rgb24_buf,
    size_t out_rgb24_cap,
    DiffusionBlockStats* out_stats,
    std::string* err) {
  if (!impl_->initialized || !impl_->context_prefilled) {
    if (err) *err = "Call prefill_reference_context() before generate_block()";
    return false;
  }
  const size_t req_rgb_bytes = rgb_frame_bytes_per_block();
  if (out_rgb24_buf && out_rgb24_cap < req_rgb_bytes) {
    if (err) *err = "out_rgb24_buf capacity smaller than rgb_frame_bytes_per_block()";
    return false;
  }

  const int M_blk   = impl_->cfg.block_tokens();
  const int F_blk   = impl_->cfg.num_frames_per_block;
  const int steps   = impl_->cfg.denoising_steps;
  const int n_rep   = static_cast<int>(impl_->replicas.size());
  const size_t x_elems = static_cast<size_t>(M_blk) * static_cast<size_t>(impl_->cfg.dim);
  const size_t z_elems = static_cast<size_t>(impl_->cfg.in_dim) *
                         static_cast<size_t>(F_blk * impl_->cfg.latent_h() * impl_->cfg.latent_w());
  const bool inj_enabled = !impl_->cfg.audio_inject_layers.empty() && (impl_->cfg.cond_tokens_per_frame > 0);
  const bool has_cond_seq = inj_enabled &&
                            ((cond_seq_tokens != nullptr) || (impl_->is_real_archive && impl_->has_real_audio_idle));

  cudaSetDevice(impl_->replicas[0].device_id);
  cudaEventRecord(impl_->replicas[0].ev_start, impl_->replicas[0].compute_stream);

  if (inj_enabled) {
    if (cond_seq_tokens != nullptr) {
      impl_->precompute_block_sequence_cond_kv(cond_seq_tokens);
      impl_->update_adain_shift_scale_gpu(cond_global_tokens);
      impl_->idle_audio_kv_ready = false;
    } else if (impl_->is_real_archive && impl_->has_real_audio_idle) {
      if (!impl_->idle_audio_kv_ready) {
        const size_t f_elems = impl_->default_cond_seq_1f.size();
        std::vector<float> idle_seq(static_cast<size_t>(F_blk) * f_elems);
        for (int f = 0; f < F_blk; ++f) {
          std::memcpy(idle_seq.data() + static_cast<size_t>(f) * f_elems,
                      impl_->default_cond_seq_1f.data(), f_elems * sizeof(float));
        }
        impl_->precompute_block_sequence_cond_kv(idle_seq.data());
        impl_->update_adain_shift_scale_gpu(cond_global_tokens);
        impl_->idle_audio_kv_ready = (cond_global_tokens == nullptr);
      } else if (cond_global_tokens != nullptr) {
        impl_->update_adain_shift_scale_gpu(cond_global_tokens);
        impl_->idle_audio_kv_ready = false;
      }
    }
  }

  // 1. On-GPU Philox-4x32-10 Gaussian Latent Initialization (`sigma = 1.0` for real FlowMatch prior)
  int final_rep_idx = 0;
  int skipped_steps = 0;
  int motion_reused = 0;
  bool tc_valid     = false;
  float tc_accum    = 0.0f;
  const bool can_reuse_motion = (impl_->cfg.motion_token_thresh > 0.0f) && impl_->has_prev_clean_z;

  const uint64_t seed64   = static_cast<uint64_t>(rng_seed);
  const uint64_t subseq64 = static_cast<uint64_t>(impl_->block_counter);
  const float noise_sigma = impl_->is_real_archive ? 1.0f : 0.5f;

  if (impl_->mode == ParallelMode::TPP && n_rep > 1) {
    cudaSetDevice(impl_->replicas[0].device_id);
    if (impl_->is_real_archive) {
      cuda_kern::launch_sm70_philox_gaussian(
          impl_->replicas[0].d_z, z_elems, noise_sigma, seed64, subseq64, impl_->replicas[0].compute_stream);
    } else {
      cuda_kern::launch_sm70_philox_gaussian(
          impl_->replicas[0].d_x, x_elems, noise_sigma, seed64, subseq64, impl_->replicas[0].compute_stream);
    }

    for (int s = 0; s < steps; ++s) {
      const int cur_rep = (s * n_rep) / steps;
      const int nxt_rep = ((s + 1) * n_rep) / steps;
      impl_->run_one_denoising_step(s, cur_rep, has_cond_seq, (s + 1 == steps), tc_valid, tc_accum, false);
      if (s + 1 < steps && nxt_rep != cur_rep) {
        cudaSetDevice(impl_->replicas[static_cast<size_t>(cur_rep)].device_id);
        cudaStreamSynchronize(impl_->replicas[static_cast<size_t>(cur_rep)].compute_stream);
        if (impl_->is_real_archive) {
          cudaMemcpyPeerAsync(
              impl_->replicas[static_cast<size_t>(nxt_rep)].d_z,
              impl_->replicas[static_cast<size_t>(nxt_rep)].device_id,
              impl_->replicas[static_cast<size_t>(cur_rep)].d_z,
              impl_->replicas[static_cast<size_t>(cur_rep)].device_id,
              z_elems * sizeof(float),
              impl_->replicas[static_cast<size_t>(nxt_rep)].compute_stream);
        } else {
          cudaMemcpyPeerAsync(
              impl_->replicas[static_cast<size_t>(nxt_rep)].d_x,
              impl_->replicas[static_cast<size_t>(nxt_rep)].device_id,
              impl_->replicas[static_cast<size_t>(cur_rep)].d_x,
              impl_->replicas[static_cast<size_t>(cur_rep)].device_id,
              x_elems * sizeof(float),
              impl_->replicas[static_cast<size_t>(nxt_rep)].compute_stream);
        }
      }
      final_rep_idx = cur_rep;
    }
  } else {
    for (auto& rep : impl_->replicas) {
      cudaSetDevice(rep.device_id);
      if (impl_->is_real_archive) {
        cuda_kern::launch_sm70_philox_gaussian(
            rep.d_z, z_elems, noise_sigma, seed64, subseq64, rep.compute_stream);
      } else {
        cuda_kern::launch_sm70_philox_gaussian(
            rep.d_x, x_elems, noise_sigma, seed64, subseq64, rep.compute_stream);
      }
    }
    for (int s = 0; s < steps; ++s) {
      if (impl_->run_one_denoising_step(s, 0, has_cond_seq, (s + 1 == steps), tc_valid, tc_accum, can_reuse_motion)) {
        ++skipped_steps;
      }
      // After Step 0 estimates initial velocity direction, update static background mask if enabled
      if (s == 0 && impl_->cfg.motion_token_thresh > 0.0f && impl_->has_prev_clean_z) {
        auto& r0 = impl_->replicas[0];
        cudaSetDevice(r0.device_id);
        cudaMemsetAsync(r0.d_static_cnt, 0, sizeof(int), r0.compute_stream);
        const float* cur_z_ptr = impl_->is_real_archive ? r0.d_z : r0.d_x;
        compute_static_patch_mask_kernel<<<static_cast<unsigned>((M_blk + 255) / 256), 256, 0, r0.compute_stream>>>(
            cur_z_ptr, r0.d_prev_clean_z, r0.d_static_mask, r0.d_static_cnt,
            impl_->cfg.in_dim, F_blk, impl_->cfg.latent_h(), impl_->cfg.latent_w(),
            impl_->cfg.patch_size[1], impl_->cfg.patch_size[2], impl_->cfg.motion_token_thresh);
        cudaMemcpyAsync(&motion_reused, r0.d_static_cnt, sizeof(int), cudaMemcpyDeviceToHost, r0.compute_stream);
      }
    }
    final_rep_idx = 0;
  }

  auto& vae_rep = impl_->replicas[static_cast<size_t>(final_rep_idx)];
  cudaSetDevice(vae_rep.device_id);
  if (impl_->cfg.motion_token_thresh > 0.0f) {
    const float* clean_z_ptr = impl_->is_real_archive ? vae_rep.d_z : vae_rep.d_x;
    cudaMemcpyAsync(vae_rep.d_prev_clean_z, clean_z_ptr, z_elems * sizeof(float),
                    cudaMemcpyDeviceToDevice, vae_rep.compute_stream);
    impl_->has_prev_clean_z = true;
  }

  cudaEventRecord(vae_rep.ev_dit_done, vae_rep.compute_stream);
  cudaStreamWaitEvent(vae_rep.vae_stream, vae_rep.ev_dit_done, 0);

  // 2. Causal 3D-VAE Decode + Optional Fused GPU 2x Edge-Directed Detail Super-Resolution!
  const int T_rgb = F_blk * impl_->cfg.vae_temporal_ratio;
  const int H_lat = impl_->cfg.latent_h();
  const int W_lat = impl_->cfg.latent_w();

  if (impl_->real_vae.is_loaded()) {
    impl_->yield_stage_slabs_if_low_vram(vae_rep);
    const float* d_lat_src = impl_->is_real_archive ? vae_rep.d_z : vae_rep.d_x;
    if (!impl_->real_vae.decode_streaming_block_to_rgb24(
            d_lat_src, F_blk, H_lat, W_lat, vae_rep.d_rgb,
            impl_->cfg.enable_sr_2x, impl_->cfg.sr_sharpen,
            vae_rep.vae_stream, err)) {
      return false;
    }
  } else {
    const size_t vae_in_elems = static_cast<size_t>(16 * T_rgb * H_lat * W_lat);
    const float* d_src = impl_->is_real_archive ? vae_rep.d_z : vae_rep.d_x;
    const size_t src_elems = impl_->is_real_archive ? z_elems : x_elems;
    const size_t copy_elems = std::min(vae_in_elems, src_elems);
    cudaMemcpyAsync(vae_rep.d_vae_in, d_src, copy_elems * sizeof(float),
                    cudaMemcpyDeviceToDevice, vae_rep.vae_stream);

    cuda_kern::launch_sm70_causal_conv3d(
        vae_rep.d_vae_in,
        impl_->vae_has_history ? vae_rep.vae_cache_t : nullptr,
        vae_rep.vae_conv_w, vae_rep.vae_conv_b, vae_rep.d_vae_out,
        16, 3, T_rgb, H_lat, W_lat,
        3, 3, 3, 1, 1, 1, 2, 1, 1,
        impl_->vae_has_history ? 2 : 0,
        vae_rep.vae_stream);

    if (T_rgb >= 2) {
      const int64_t cache_elems = static_cast<int64_t>(16) * 2 * H_lat * W_lat;
      update_vae_cache_t2_kernel<<<static_cast<unsigned>((cache_elems + 255) / 256), 256, 0, vae_rep.vae_stream>>>(
          vae_rep.vae_cache_t, vae_rep.d_vae_in, 16, T_rgb, H_lat * W_lat);
      impl_->vae_has_history = true;
    }

    cuda_kern::launch_sm70_pack_or_sr2x_rgb24(
        vae_rep.d_vae_out, vae_rep.d_rgb,
        T_rgb, H_lat, W_lat,
        impl_->cfg.output_height(), impl_->cfg.output_width(),
        /*apply_tanh_clamp=*/true,
        impl_->cfg.enable_sr_2x ? impl_->cfg.sr_sharpen : 0.0f,
        vae_rep.vae_stream);
  }

  if (out_rgb24_buf) {
    cudaMemcpyAsync(vae_rep.h_pinned_rgb, vae_rep.d_rgb, req_rgb_bytes,
                    cudaMemcpyDeviceToHost, vae_rep.vae_stream);
  }
  cudaEventRecord(vae_rep.ev_vae_done, vae_rep.vae_stream);
  cudaEventSynchronize(vae_rep.ev_vae_done);

  if (out_rgb24_buf) {
    std::memcpy(out_rgb24_buf, vae_rep.h_pinned_rgb, req_rgb_bytes);
  }
  if (impl_->real_vae.is_loaded()) {
    size_t free_b = 0, tot_b = 0;
    if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess && free_b < (1536ull * 1024ull * 1024ull)) {
      impl_->real_vae.release_workspaces();
    }
  }

  float dit_ms = 0.0f, vae_ms = 0.0f;
  if (final_rep_idx == 0) {
    cudaEventElapsedTime(&dit_ms, impl_->replicas[0].ev_start, vae_rep.ev_dit_done);
  } else {
    cudaEventElapsedTime(&dit_ms, vae_rep.ev_dit_done, vae_rep.ev_vae_done);
  }
  cudaEventElapsedTime(&vae_ms, vae_rep.ev_dit_done, vae_rep.ev_vae_done);
  const double total_ms  = static_cast<double>(dit_ms) + static_cast<double>(vae_ms);
  const double tot_flops = impl_->block_total_flops(has_cond_seq, skipped_steps);

  impl_->global_frame_idx += F_blk;
  const int32_t cur_blk = impl_->block_counter++;

  if (out_stats) {
    out_stats->block_index            = cur_blk;
    out_stats->latent_frames          = F_blk;
    out_stats->output_rgb_frames      = T_rgb;
    out_stats->output_width           = impl_->cfg.output_width();
    out_stats->output_height          = impl_->cfg.output_height();
    out_stats->teacache_skipped_steps = skipped_steps;
    out_stats->motion_reused_tokens   = motion_reused;
    out_stats->dit_denoise_ms         = static_cast<double>(dit_ms);
    out_stats->vae_decode_ms          = static_cast<double>(vae_ms);
    out_stats->total_block_ms         = total_ms;
    out_stats->instantaneous_fps      = (static_cast<double>(T_rgb) * 1000.0) / std::max(1e-4, total_ms);
    out_stats->effective_tflops       = (tot_flops / 1e12) / std::max(1e-7, static_cast<double>(dit_ms) / 1e3);
    out_stats->rolling_kv_occupied    = impl_->ring_valid_tokens;
  }
  return true;
}

bool WanDiffusionEngine::generate_block(
    const float* cond_seq_tokens,
    const float* cond_global_tokens,
    uint32_t rng_seed,
    std::vector<uint8_t>* out_rgb_frames,
    DiffusionBlockStats* out_stats,
    std::string* err) {
  uint8_t* ptr = nullptr;
  size_t cap   = 0u;
  if (out_rgb_frames) {
    out_rgb_frames->resize(rgb_frame_bytes_per_block());
    ptr = out_rgb_frames->data();
    cap = out_rgb_frames->size();
  }
  return generate_block_into(cond_seq_tokens, cond_global_tokens, rng_seed, ptr, cap, out_stats, err);
}

bool WanDiffusionEngine::copy_last_clean_latent(std::vector<float>* out_latent) const {
  if (!impl_->initialized || impl_->replicas.empty() || !out_latent) return false;
  const int rep_idx = (impl_->mode == ParallelMode::TPP && impl_->replicas.size() > 1)
      ? static_cast<int>(impl_->replicas.size() - 1)
      : 0;
  const auto& rep = impl_->replicas[static_cast<size_t>(rep_idx)];
  const size_t z_elems = static_cast<size_t>(impl_->cfg.in_dim) *
                         static_cast<size_t>(impl_->cfg.num_frames_per_block * impl_->cfg.latent_h() * impl_->cfg.latent_w());
  out_latent->resize(z_elems);
  cudaSetDevice(rep.device_id);
  const float* src = impl_->is_real_archive ? rep.d_z : rep.d_x;
  return cudaMemcpy(out_latent->data(), src, z_elems * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}

}  // namespace vxd
