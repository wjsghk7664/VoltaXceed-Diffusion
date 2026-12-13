#include "vxd/planner.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace vxd {

ExecutionPlan VxdPlanner::build_plan(
    const WanModelConfig& cfg,
    const V100TopologySpec& topo,
    ParallelMode mode,
    DType core_dtype) {
  ExecutionPlan plan;
  plan.mode              = mode;
  plan.core_linear_dtype = core_dtype;

  const int64_t d     = cfg.dim;
  const int64_t ffn   = cfg.ffn_dim;
  const int64_t L     = cfg.num_layers;
  const int64_t n_inj = static_cast<int64_t>(cfg.audio_inject_layers.size());

  // 1. Exact Core Quantizable Linear Parameters in Wan 2.1 / 2.2 DiT:
  //    Per DiT block: self_attn (4 * d * d) + cross_attn (4 * d * d) + ffn (2 * d * ffn)
  //    Plus optional sequence/audio injector blocks: 4 * d * d each.
  const int64_t block_linear_params = 8LL * d * d + 2LL * d * ffn;
  const int64_t seq_inj_params      = n_inj * (4LL * d * d);
  const int64_t total_core_params   = L * block_linear_params + seq_inj_params;

  const double bpw = dtype_bpw(core_dtype);
  const size_t total_core_bytes = static_cast<size_t>((static_cast<double>(total_core_params) * bpw) / 8.0);

  // 2. Sensitive Unquantized FP16/FP32 Layers:
  //    AdaLN modulations (FP32), norms/biases, optional AdaIN linears (n_inj * 2*d*d in FP16, row-sharded in TP),
  //    Condition Encoders + FramePack + Time/Text Embeddings + Patch/Cond/Head
  const int32_t gpus = std::max(1, topo.num_gpus);
  const int32_t tp_degree = (mode == ParallelMode::TP_SP) ? gpus : 1;

  const int64_t adain_params_per_gpu = (cfg.enable_adain && n_inj > 0) ? ((n_inj * 2LL * d * d) / tp_degree) : 0LL;
  const int64_t misc_fp16_params     = (n_inj > 0 ? 38LL : 22LL) * 1024LL * 1024LL;
  const int64_t misc_fp32_params     = L * (6LL * d + 12LL * d);
  const size_t total_sensitive_bytes_per_gpu =
      static_cast<size_t>(adain_params_per_gpu + misc_fp16_params) * 2u +
      static_cast<size_t>(misc_fp32_params) * 4u;

  if (mode == ParallelMode::SingleGPU) {
    plan.mode_label = "Single-GPU (" + std::string(dtype_name(core_dtype)) + ")";
  } else if (mode == ParallelMode::TP_SP) {
    plan.mode_label = "TP-" + std::to_string(gpus) + " + Ulysses SP-" + std::to_string(gpus) +
                      " (" + std::string(dtype_name(core_dtype)) + ")";
  } else {
    plan.mode_label = std::to_string(gpus) + "-Card TPP Pipeline (" + std::string(dtype_name(core_dtype)) + ")";
  }

  plan.dit_core_linear_bytes_per_gpu  = total_core_bytes / static_cast<size_t>(tp_degree);
  plan.dit_sensitive_fp_bytes_per_gpu = total_sensitive_bytes_per_gpu;

  // 3. Dual-Segment Rolling Sink KV (FP16 anchor) + Circular Window KV (Q8_0/FP16) + Pre-Cached Cross-Attention KV:
  const int64_t sink_tok  = static_cast<int64_t>(cfg.sink_tokens());
  const int64_t roll_tok  = static_cast<int64_t>(cfg.rolling_kv_tokens());
  const int64_t kv_tokens = sink_tok + roll_tok;
  const int64_t local_dim = d / tp_degree;
  const double  kv_bytes_per_elem = dtype_bpw(cfg.kv_cache_dtype) / 8.0;
  const size_t sink_kv_bytes  = static_cast<size_t>(L * 2LL * sink_tok * local_dim * 2LL);
  const size_t roll_kv_bytes  = static_cast<size_t>(static_cast<double>(L * 2LL * roll_tok * local_dim) * kv_bytes_per_elem);
  const size_t self_kv_bytes  = sink_kv_bytes + roll_kv_bytes;
  const size_t cross_kv_bytes = static_cast<size_t>(L * 2LL * cfg.text_len * local_dim * 2LL);
  plan.rolling_sink_kv_bytes_per_gpu = self_kv_bytes + cross_kv_bytes;

  // 4. Streaming Causal 3D-VAE (~254 MiB FP16 weights + CACHE_T=2 ring feature cache ~210 MiB) + optional seq encoder
  const uint64_t vae_cond_mib = (n_inj > 0) ? 594ULL : 464ULL;
  plan.vae_and_cond_bytes_per_gpu = static_cast<size_t>(vae_cond_mib * 1024ULL * 1024ULL);

  // 5. Activation & CUDA Graph Scratch Workspace (double-buffered [block_tokens, ffn_dim/tp] + attention tiles)
  const int64_t M_blk = std::max<int64_t>(256, cfg.block_tokens());
  const size_t act_bytes = static_cast<size_t>(M_blk * (ffn / tp_degree) * 4LL * 2LL + 192LL * 1024LL * 1024LL);
  plan.workspace_bytes_per_gpu = act_bytes;

  plan.total_bytes_per_gpu =
      plan.dit_core_linear_bytes_per_gpu +
      plan.dit_sensitive_fp_bytes_per_gpu +
      plan.rolling_sink_kv_bytes_per_gpu +
      plan.vae_and_cond_bytes_per_gpu +
      plan.workspace_bytes_per_gpu;

  const double used_gib = static_cast<double>(plan.total_bytes_per_gpu) / (1024.0 * 1024.0 * 1024.0);
  plan.headroom_gib_per_gpu = topo.vram_gb_per_gpu - used_gib;
  plan.fits_in_vram = (plan.headroom_gib_per_gpu >= 0.5);

  // 6. Calibrated Volta sm_70 Roofline Timing Model (Cross-Attention K_ctx/V_ctx pre-cached once per prompt):
  const int64_t active_step_linear_params = L * (6LL * d * d + 2LL * d * ffn) + seq_inj_params;
  const double step_linear_flops = 2.0 * static_cast<double>(M_blk) * static_cast<double>(active_step_linear_params);
  const double step_attn_flops   = 4.0 * static_cast<double>(L) * static_cast<double>(M_blk) *
                                   static_cast<double>(std::max<int64_t>(1, kv_tokens)) * static_cast<double>(d);

  // Cooperative Shared-Memory B-Tile + Direct-HMMA + Fused GELU-Prep achieves ~76% sustained HMMA efficiency on sm_70
  const double eff_gemm_tflops = topo.hmma_tflops * (is_vtq_dtype(core_dtype) ? 0.76 : 0.80);
  const double eff_attn_tflops = topo.hmma_tflops * 0.65;

  const double compute_ms_1gpu =
      (step_linear_flops / (eff_gemm_tflops * 1e9)) +
      (step_attn_flops   / (eff_attn_tflops * 1e9));
  const double mem_ms_1gpu =
      static_cast<double>(total_core_bytes + self_kv_bytes) / (topo.hbm2_bw_gbs * 1e6 * 0.85);
  const double single_card_step_ms = std::max(compute_ms_1gpu, mem_ms_1gpu);

  if (mode == ParallelMode::SingleGPU) {
    plan.est_step_ms = single_card_step_ms;
  } else if (mode == ParallelMode::TP_SP) {
    const double comm_bytes_per_step = static_cast<double>(L) * 4.0 * static_cast<double>(M_blk * d * 2LL);
    const double comm_ms = (comm_bytes_per_step / (topo.interconnect_gbs * 1e6)) + (static_cast<double>(L) * 0.015);
    plan.est_step_ms = (single_card_step_ms / static_cast<double>(gpus)) + comm_ms;
  } else {
    // TPP: Each GPU runs 1 full step independently (ZERO intra-layer AllReduce)
    plan.est_step_ms = single_card_step_ms;
  }

  const double out_rgb_frames = static_cast<double>(cfg.num_frames_per_block * cfg.vae_temporal_ratio);
  const double mpix = static_cast<double>(cfg.width * cfg.height) / (512.0 * 768.0);
  plan.est_vae_decode_ms = 3.6 * out_rgb_frames * mpix;

  const double steps = static_cast<double>(cfg.denoising_steps);
  if (mode == ParallelMode::TPP && gpus >= cfg.denoising_steps) {
    const double stage_period_ms = std::max(plan.est_step_ms, plan.est_vae_decode_ms);
    plan.est_first_chunk_lat_ms  = steps * plan.est_step_ms + plan.est_vae_decode_ms;
    plan.est_sustained_fps       = (out_rgb_frames * 1000.0) / stage_period_ms;
  } else if (mode == ParallelMode::TPP && gpus > 1) {
    const double steps_per_stage = std::ceil(steps / static_cast<double>(gpus));
    const double stage_period_ms = steps_per_stage * plan.est_step_ms;
    plan.est_first_chunk_lat_ms  = steps * plan.est_step_ms + plan.est_vae_decode_ms;
    plan.est_sustained_fps       = (out_rgb_frames * 1000.0) / std::max(stage_period_ms, plan.est_vae_decode_ms);
  } else {
    plan.est_first_chunk_lat_ms = steps * plan.est_step_ms + plan.est_vae_decode_ms;
    plan.est_sustained_fps      = (out_rgb_frames * 1000.0) / plan.est_first_chunk_lat_ms;
  }

  return plan;
}

std::vector<ExecutionPlan> VxdPlanner::evaluate_all_modes(
    const WanModelConfig& model_cfg,
    const V100TopologySpec& topo) {
  std::vector<ExecutionPlan> out;
  if (topo.num_gpus >= 2) {
    out.push_back(build_plan(model_cfg, topo, ParallelMode::TPP, DType::VTQ_T5));
    out.push_back(build_plan(model_cfg, topo, ParallelMode::TP_SP, DType::VTQ_T5));
    out.push_back(build_plan(model_cfg, topo, ParallelMode::TPP, DType::VTQ_T4));
    out.push_back(build_plan(model_cfg, topo, ParallelMode::TP_SP, DType::F16));
    out.push_back(build_plan(model_cfg, topo, ParallelMode::TPP, DType::F16));
  } else {
    out.push_back(build_plan(model_cfg, topo, ParallelMode::SingleGPU, DType::VTQ_T5));
    out.push_back(build_plan(model_cfg, topo, ParallelMode::SingleGPU, DType::VTQ_T4));
    out.push_back(build_plan(model_cfg, topo, ParallelMode::SingleGPU, DType::F16));
  }
  return out;
}

std::string ExecutionPlan::summary_report() const {
  auto to_gib = [](size_t b) { return static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0); };
  char buf[1024];
  std::snprintf(
      buf, sizeof(buf),
      "[%s] %-34s | VRAM/GPU: %5.2f GiB (Core %5.2f + Sens %4.2f + KV %4.2f + VAE %4.2f + WS %4.2f) | "
      "Headroom: %+5.2f GiB | TTFF: %6.1f ms | Sustained: %5.1f FPS",
      fits_in_vram ? "PASS" : "OOM ",
      mode_label.c_str(),
      to_gib(total_bytes_per_gpu),
      to_gib(dit_core_linear_bytes_per_gpu),
      to_gib(dit_sensitive_fp_bytes_per_gpu),
      to_gib(rolling_sink_kv_bytes_per_gpu),
      to_gib(vae_and_cond_bytes_per_gpu),
      to_gib(workspace_bytes_per_gpu),
      headroom_gib_per_gpu,
      est_first_chunk_lat_ms,
      est_sustained_fps);
  return std::string(buf);
}

}  // namespace vxd
