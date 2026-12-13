#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "vxd/c_api.h"
#include "vxd/engine.h"
#include "vxd/kernels.h"
#include "vxd/model_format.h"
#include "vxd/planner.h"
#include "vxd/scheduler.h"
#include "vxd/types.h"

namespace {

int g_failures = 0;

void check_cond(bool ok, const char* expr, int line) {
  if (!ok) {
    std::fprintf(stderr, "[FAIL] Line %d: %s\n", line, expr);
    ++g_failures;
  }
}

#define VXD_ASSERT(cond) check_cond((cond), #cond, __LINE__)

uint16_t float_to_fp16_host(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = (x >> 13) & 0x3FFu;
  if (exp <= 0) return static_cast<uint16_t>(sign);
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

void test_hybrid_policy_and_tp4_vtq_slicing() {
  std::printf("[TEST 1] Hybrid VTQ_T5 Policy & TP-4 Zero-Reencode Row/Col Slicing + QP Swizzle...\n");
  VXD_ASSERT(vxd::should_quantize_tensor_vtq("blocks.0.self_attn.q.weight", {5120, 5120}));
  VXD_ASSERT(vxd::should_quantize_tensor_vtq("blocks.39.ffn.0.weight", {13824, 5120}));
  VXD_ASSERT(vxd::should_quantize_tensor_vtq("blocks.39.ffn.2.weight", {5120, 13824}));
  VXD_ASSERT(vxd::should_quantize_tensor_vtq("audio_injector.injector.11.o.weight", {5120, 5120}));

  VXD_ASSERT(!vxd::should_quantize_tensor_vtq("blocks.0.modulation", {1, 6, 5120}));
  VXD_ASSERT(!vxd::should_quantize_tensor_vtq("blocks.0.self_attn.norm_q.weight", {5120}));
  VXD_ASSERT(!vxd::should_quantize_tensor_vtq("head.head.weight", {64, 5120}));
  VXD_ASSERT(!vxd::should_quantize_tensor_vtq("text_embedding.0.weight", {5120, 4096}));
  VXD_ASSERT(!vxd::should_quantize_tensor_vtq("audio_injector.injector_adain_layers.0.linear.weight", {10240, 5120}));

  const int M = 12, N = 64, K = 512;
  const int nb = K / 128;
  const int bb = vx::quant::vtq::block_bytes(static_cast<int>(vxd::DType::VTQ_T5));
  std::mt19937 rng(777u);
  std::vector<uint8_t> w_canon(static_cast<size_t>(N * nb * bb));
  for (int r = 0; r < N * nb; ++r) {
    uint8_t* blk = w_canon.data() + static_cast<size_t>(r * bb);
    const uint16_t d16 = float_to_fp16_host(0.02f);
    std::memcpy(blk, &d16, 2);
    for (int i = 2; i < bb; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFFu);
  }
  std::vector<float> x(static_cast<size_t>(M * K));
  for (auto& v : x) v = static_cast<float>(static_cast<int>(rng() % 200) - 100) * 0.03f;

  std::vector<float> y_full(static_cast<size_t>(M * N), 0.0f);
  vxd::ref::linear_f32_ref(x.data(), w_canon.data(), vxd::DType::VTQ_T5, false, nullptr, y_full.data(), M, N, K);

  vxd::TensorDesc td;
  td.name      = "blocks.0.ffn.2.weight";
  td.dtype     = vxd::DType::VTQ_T5;
  td.shape     = {N, K};
  td.byte_size = w_canon.size();

  std::vector<float> y_tp4_sum(static_cast<size_t>(M * N), 0.0f);
  const int sub_K = K / 4;
  for (int rank = 0; rank < 4; ++rank) {
    std::vector<uint8_t> shard_qp;
    std::vector<int64_t> shard_shape;
    const bool ok = vxd::slice_and_prepare_tensor(
        td, w_canon.data(), vxd::ShardAxis::ColSplit, rank, 4, true, shard_qp, shard_shape);
    VXD_ASSERT(ok);
    VXD_ASSERT(shard_shape.size() == 2 && shard_shape[0] == N && shard_shape[1] == sub_K);

    std::vector<float> x_sub(static_cast<size_t>(M * sub_K));
    for (int m = 0; m < M; ++m) {
      std::memcpy(x_sub.data() + m * sub_K, x.data() + m * K + rank * sub_K, sub_K * sizeof(float));
    }
    std::vector<float> y_part(static_cast<size_t>(M * N), 0.0f);
    vxd::ref::linear_f32_ref(x_sub.data(), shard_qp.data(), vxd::DType::VTQ_T5, true, nullptr, y_part.data(), M, N, sub_K);
    for (size_t i = 0; i < y_tp4_sum.size(); ++i) y_tp4_sum[i] += y_part[i];
  }

  double max_diff = 0.0;
  for (size_t i = 0; i < y_full.size(); ++i) {
    max_diff = std::max(max_diff, static_cast<double>(std::abs(y_full[i] - y_tp4_sum[i])));
  }
  VXD_ASSERT(max_diff < 1e-4);
}

void test_flow_match_4step_dmd_scheduler() {
  std::printf("[TEST 2] FlowMatch 4-Step DMD Discrete Scheduler Trajectory...\n");
  vxd::FlowMatchConfig fc;
  fc.num_inference_steps = 4;
  fc.shift               = 3.0f;
  vxd::FlowMatchScheduler sched(fc);

  VXD_ASSERT(sched.num_steps() == 4);
  VXD_ASSERT(std::abs(sched.sigma_at(0) - 1.0f) < 1e-6f);
  // Step 3 must visit the dedicated low-noise detail refinement step (`t ~ 8.92857` for shift=3, 4 steps)
  VXD_ASSERT(sched.timestep_at(3) > 5.0f && sched.timestep_at(3) < 15.0f);
  VXD_ASSERT(std::abs(sched.sigmas().back() - 0.0f) < 1e-6f);

  std::vector<float> x0  = {0.42f, -1.35f, 2.10f, -0.77f};
  std::vector<float> eps = {-0.88f, 0.91f, -0.33f, 1.44f};
  std::vector<float> v(4), cur(4);
  for (size_t i = 0; i < 4; ++i) v[i] = eps[i] - x0[i];
  sched.add_noise_cpu(x0.data(), eps.data(), cur.data(), 4, 0);

  for (int s = 0; s < sched.num_steps(); ++s) {
    sched.step_cpu(v.data(), cur.data(), cur.data(), 4, s);
  }
  for (size_t i = 0; i < 4; ++i) {
    VXD_ASSERT(std::abs(cur[i] - x0[i]) < 1e-5f);
  }
}

void test_4xv100_nvlink_vram_planner() {
  std::printf("[TEST 3] 4x V100-SXM2-16GB NVLink VRAM & TPP-4 / TP-4 Planner (S2V-14B, I2V-14B, TI2V-5B)...\n");
  const auto cfg_s2v  = vxd::WanModelConfig::preset_wan22_s2v_14b(512, 768, 3);
  const auto cfg_i2v  = vxd::WanModelConfig::preset_wan22_i2v_14b(512, 768, 3);
  const auto cfg_5b   = vxd::WanModelConfig::preset_wan22_ti2v_5b(512, 768, 3);
  const auto topo     = vxd::V100TopologySpec::preset_4x16g_nvlink();

  const auto p_tpp_vtq5 = vxd::VxdPlanner::build_plan(cfg_s2v, topo, vxd::ParallelMode::TPP, vxd::DType::VTQ_T5);
  const auto p_tpp_vtq4 = vxd::VxdPlanner::build_plan(cfg_s2v, topo, vxd::ParallelMode::TPP, vxd::DType::VTQ_T4);
  const auto p_i2v_tpp  = vxd::VxdPlanner::build_plan(cfg_i2v, topo, vxd::ParallelMode::TPP, vxd::DType::VTQ_T5);
  const auto p_5b_tpp   = vxd::VxdPlanner::build_plan(cfg_5b,  topo, vxd::ParallelMode::TPP, vxd::DType::VTQ_T5);
  VXD_ASSERT(p_tpp_vtq5.fits_in_vram && p_tpp_vtq5.headroom_gib_per_gpu > 0.8);
  VXD_ASSERT(p_tpp_vtq4.fits_in_vram && p_tpp_vtq4.headroom_gib_per_gpu > 2.5);
  VXD_ASSERT(p_i2v_tpp.fits_in_vram && p_i2v_tpp.headroom_gib_per_gpu > p_tpp_vtq5.headroom_gib_per_gpu);
  VXD_ASSERT(p_5b_tpp.fits_in_vram && p_5b_tpp.headroom_gib_per_gpu > 8.0);

  const auto p_tpp_f16 = vxd::VxdPlanner::build_plan(cfg_s2v, topo, vxd::ParallelMode::TPP, vxd::DType::F16);
  VXD_ASSERT(!p_tpp_f16.fits_in_vram);

  const auto p_tp4_vtq5 = vxd::VxdPlanner::build_plan(cfg_s2v, topo, vxd::ParallelMode::TP_SP, vxd::DType::VTQ_T5);
  const auto p_tp4_f16  = vxd::VxdPlanner::build_plan(cfg_s2v, topo, vxd::ParallelMode::TP_SP, vxd::DType::F16);
  VXD_ASSERT(p_tp4_vtq5.fits_in_vram && p_tp4_vtq5.headroom_gib_per_gpu > 10.0);
  VXD_ASSERT(p_tp4_f16.fits_in_vram);
  VXD_ASSERT(p_tpp_vtq5.est_sustained_fps > p_tp4_vtq5.est_sustained_fps);
  VXD_ASSERT(p_tp4_vtq5.est_first_chunk_lat_ms < p_tpp_vtq5.est_first_chunk_lat_ms);
}

void test_gguf_v3_hybrid_roundtrip() {
  std::printf("[TEST 4] Hybrid GGUF v3 (VTQ_T5 + FP32) 64B-Aligned Round-Trip Serialization...\n");
  const std::string tmp_gguf = "test_vxd_roundtrip.gguf";
  std::vector<uint8_t> vtq_pay(16 * 82, 0x5Au);
  std::vector<float> fp32_pay(128, 1.25f);

  vxd::TensorDesc t0{"blocks.0.self_attn.q.weight", vxd::DType::VTQ_T5, {16, 128}, 0, vtq_pay.size()};
  vxd::TensorDesc t1{"blocks.0.self_attn.norm_q.weight", vxd::DType::F32, {128}, 0, fp32_pay.size() * 4};

  std::string err;
  const bool wok = vxd::ModelArchive::write_gguf_v3(
      tmp_gguf,
      {{"general.architecture", "wan2.2_dit"}},
      {t0, t1},
      {vtq_pay.data(), reinterpret_cast<const uint8_t*>(fp32_pay.data())},
      &err);
  VXD_ASSERT(wok);

  {
    vxd::ModelArchive rd;
    VXD_ASSERT(rd.open(tmp_gguf, &err));
    VXD_ASSERT(rd.tensors().size() == 2);
    const auto* f0 = rd.find("blocks.0.self_attn.q.weight");
    const auto* f1 = rd.find("blocks.0.self_attn.norm_q.weight");
    VXD_ASSERT(f0 && f0->dtype == vxd::DType::VTQ_T5 && f0->rows() == 16 && f0->cols() == 128);
    VXD_ASSERT(f1 && f1->dtype == vxd::DType::F32 && f1->numel() == 128);
    VXD_ASSERT((reinterpret_cast<uintptr_t>(rd.tensor_data(*f0)) % 64u) == 0u);
  }
  std::remove(tmp_gguf.c_str());
}

void test_streaming_causal_conv3d_cache_invariance() {
  std::printf("[TEST 5] Streaming CausalConv3d (CACHE_T=2) 3-Chunk == Full-Clip Exact Invariance...\n");
  const int Cin = 4, Cout = 4, T = 6, H = 5, W = 5;
  std::mt19937 rng(99u);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> x(static_cast<size_t>(Cin * T * H * W));
  std::vector<float> w(static_cast<size_t>(Cout * Cin * 27));
  std::vector<float> b(static_cast<size_t>(Cout));
  for (auto& v : x) v = nd(rng);
  for (auto& v : w) v = nd(rng) * 0.2f;
  for (auto& v : b) v = nd(rng) * 0.1f;

  std::vector<float> y_full(static_cast<size_t>(Cout * T * H * W), 0.0f);
  vxd::ref::causal_conv3d_f32_ref(x.data(), nullptr, w.data(), b.data(), y_full.data(),
                                  Cin, Cout, T, H, W, 3, 3, 3, 1, 1, 1, 2, 1, 1, 0);

  const int lens[3]   = {1, 2, 3};
  const int starts[3] = {0, 1, 3};
  std::vector<float> y_stream(y_full.size(), 0.0f);

  for (int ci = 0; ci < 3; ++ci) {
    const int s  = starts[ci];
    const int ln = lens[ci];
    const int tc = std::min(2, s);
    std::vector<float> x_sub(static_cast<size_t>(Cin * ln * H * W));
    std::vector<float> cache(static_cast<size_t>(Cin * std::max(1, tc) * H * W), 0.0f);
    for (int c = 0; c < Cin; ++c) {
      std::memcpy(x_sub.data() + c * ln * H * W, x.data() + (c * T + s) * H * W, ln * H * W * sizeof(float));
      if (tc > 0) {
        std::memcpy(cache.data() + c * tc * H * W, x.data() + (c * T + (s - tc)) * H * W, tc * H * W * sizeof(float));
      }
    }
    std::vector<float> y_sub(static_cast<size_t>(Cout * ln * H * W), 0.0f);
    vxd::ref::causal_conv3d_f32_ref(
        x_sub.data(), (tc > 0) ? cache.data() : nullptr, w.data(), b.data(), y_sub.data(),
        Cin, Cout, ln, H, W, 3, 3, 3, 1, 1, 1, 2, 1, 1, tc);
    for (int oc = 0; oc < Cout; ++oc) {
      std::memcpy(y_stream.data() + (oc * T + s) * H * W, y_sub.data() + oc * ln * H * W, ln * H * W * sizeof(float));
    }
  }

  double max_err = 0.0;
  for (size_t i = 0; i < y_full.size(); ++i) {
    max_err = std::max(max_err, static_cast<double>(std::abs(y_full[i] - y_stream[i])));
  }
  VXD_ASSERT(max_err < 1e-5);
}

void test_dual_segment_ring_wraparound_invariance() {
  std::printf("[TEST 6] Dual-Segment (Sink + Circular Ring KV) Wrap-Around Order Invariance...\n");
  const int Lq = 8, Lsink = 4, Lring = 12, H = 2, D = 128;
  std::mt19937 rng(1234u);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> q(static_cast<size_t>(Lq * H * D)), sk(static_cast<size_t>(Lsink * H * D)), sv(sk.size());
  std::vector<float> rk(static_cast<size_t>(Lring * H * D)), rv(rk.size());
  for (auto& v : q)  v = nd(rng);
  for (auto& v : sk) v = nd(rng);
  for (auto& v : sv) v = nd(rng);
  for (auto& v : rk) v = nd(rng);
  for (auto& v : rv) v = nd(rng);

  std::vector<float> rk_rot(rk.size()), rv_rot(rv.size());
  const size_t slot_stride = static_cast<size_t>(H * D);
  for (int i = 0; i < Lring; ++i) {
    const int dst = (i + 5) % Lring;
    std::memcpy(rk_rot.data() + dst * slot_stride, rk.data() + i * slot_stride, slot_stride * sizeof(float));
    std::memcpy(rv_rot.data() + dst * slot_stride, rv.data() + i * slot_stride, slot_stride * sizeof(float));
  }

  std::vector<float> o1(q.size(), 0.0f), o2(q.size(), 0.0f);
  vxd::ref::dual_segment_attention_f32_ref(q.data(), sk.data(), sv.data(), Lsink, rk.data(), rv.data(), Lring, o1.data(), Lq, H, D);
  vxd::ref::dual_segment_attention_f32_ref(q.data(), sk.data(), sv.data(), Lsink, rk_rot.data(), rv_rot.data(), Lring, o2.data(), Lq, H, D);

  double max_err = 0.0;
  for (size_t i = 0; i < o1.size(); ++i) max_err = std::max(max_err, static_cast<double>(std::abs(o1[i] - o2[i])));
  VXD_ASSERT(max_err < 1e-5);
}

void test_c_abi_lifecycle_and_decoupling() {
  std::printf("[TEST 7] Pure C99/C11 Stable ABI (vxd/c_api.h) TeaCache + 2x SR + Decoupling Contract...\n");
  VXD_ASSERT(std::string(vxd_version_string()) == "0.3.0");
  vxd_config_t cfg{};
  vxd_config_init_default(&cfg, VXD_PRESET_WAN22_I2V_14B, 128, 128, 1);
  cfg.num_layers      = 3;
  cfg.dim             = 256;
  cfg.ffn_dim         = 512;
  cfg.num_heads       = 2;
  cfg.enable_teacache = 1;
  cfg.teacache_thresh = 0.50f;
  cfg.enable_sr_2x    = 1;

  vxd_engine_t* eng = vxd_engine_create();
  VXD_ASSERT(eng != nullptr);

#if VXD_HAS_CUDA
  const auto sys = vxd::probe_system_gpus();
  if (!sys.gpus.empty()) {
    const int32_t gid = 0;
    VXD_ASSERT(vxd_engine_init_synthetic(eng, &cfg, VXD_PARALLEL_SINGLE_GPU, VXD_DTYPE_VTQ_T5, &gid, 1) == 0);
    // Pure T2V / I2V call with NULL reference latent and NULL sequence/audio conditioning!
    VXD_ASSERT(vxd_engine_prefill_context(eng, nullptr, nullptr, 16) == 0);
    const size_t rgb_cap = vxd_engine_rgb_bytes_per_block(eng);
    // With enable_sr_2x = 1, 128x128 outputs 256x256 HD RGB24 frames!
    VXD_ASSERT(rgb_cap == static_cast<size_t>(4 * 256 * 256 * 3));
    std::vector<uint8_t> rgb_buf(rgb_cap, 0u);
    vxd_block_stats_t st{};
    VXD_ASSERT(vxd_engine_generate_block(eng, nullptr, nullptr, 123u, rgb_buf.data(), rgb_buf.size(), &st) == 0);
    VXD_ASSERT(st.output_rgb_frames == 4 && st.output_width == 256 && st.output_height == 256);
    VXD_ASSERT(st.instantaneous_fps > 0.0 && st.effective_tflops > 0.0);
  }
#else
  const int32_t gid = 0;
  VXD_ASSERT(vxd_engine_init_synthetic(eng, &cfg, VXD_PARALLEL_SINGLE_GPU, VXD_DTYPE_VTQ_T5, &gid, 1) != 0);
  VXD_ASSERT(std::strlen(vxd_engine_last_error(eng)) > 0);
#endif

  vxd_engine_destroy(eng);
}

}  // namespace

int main() {
  std::printf("=== VoltaXceed-Diffusion Core & C-ABI Unit Test Suite ===\n");
  test_hybrid_policy_and_tp4_vtq_slicing();
  test_flow_match_4step_dmd_scheduler();
  test_4xv100_nvlink_vram_planner();
  test_gguf_v3_hybrid_roundtrip();
  test_streaming_causal_conv3d_cache_invariance();
  test_dual_segment_ring_wraparound_invariance();
  test_c_abi_lifecycle_and_decoupling();

#if VXD_HAS_CUDA
  const auto sys = vxd::probe_system_gpus();
  if (!sys.gpus.empty()) {
    std::printf("[TEST 8] Live GPU 8-Suite Numerical, Fusion & Outlier Verification on %s...\n", sys.gpus[0].name.c_str());
    const auto kres = vxd::run_gpu_kcheck(0, true);
    VXD_ASSERT(kres.size() == 8);
    for (const auto& r : kres) VXD_ASSERT(r.passed);
  }
#endif

  if (g_failures == 0) {
    std::printf("ALL VOLTAXCEED-DIFFUSION UNIT TESTS PASSED (0 failures)!\n");
    return 0;
  }
  std::fprintf(stderr, "%d test check(s) FAILED.\n", g_failures);
  return 1;
}
