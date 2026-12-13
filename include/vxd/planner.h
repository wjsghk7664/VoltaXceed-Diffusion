#pragma once
// VoltaXceed-Diffusion (vxd) — Volta sm_70 NVLink Topology, VRAM Budget & Roofline Throughput Planner
// Computes exact byte-level VRAM usage and Roofline latency/FPS for 1-4x V100-SXM2-16GB/32GB NVLink.
// SPDX-License-Identifier: Apache-2.0

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "vxd/types.h"

namespace vxd {

struct V100TopologySpec {
  std::string name          = "4x V100-SXM2-16GB NVLink";
  int32_t num_gpus          = 4;
  double  vram_gb_per_gpu   = 16.0;    // GiB per card
  double  hbm2_bw_gbs       = 900.0;   // 900 GB/s stock 877.5 MHz HBM2 per V100-SXM2
  double  hmma_tflops       = 125.0;   // 125 TFLOPS FP16->FP32 mma.m8n8k4 per V100-SXM2
  double  interconnect_gbs  = 150.0;   // Uni-directional NVLink2 per GPU (300 GB/s bi-dir)
  bool    has_nvlink        = true;

  static V100TopologySpec preset_4x16g_nvlink() { return V100TopologySpec{}; }
  static V100TopologySpec preset_2x16g_nvlink() {
    V100TopologySpec t;
    t.name = "2x V100-SXM2-16GB NVLink";
    t.num_gpus = 2;
    return t;
  }
  static V100TopologySpec preset_1x16g() {
    V100TopologySpec t;
    t.name = "1x V100-SXM2-16GB";
    t.num_gpus = 1;
    t.has_nvlink = false;
    t.interconnect_gbs = 12.0;
    return t;
  }
  static V100TopologySpec preset_4x32g_nvlink() {
    V100TopologySpec t;
    t.name = "4x V100-SXM2-32GB NVLink";
    t.num_gpus = 4;
    t.vram_gb_per_gpu = 32.0;
    return t;
  }
};

struct ExecutionPlan {
  ParallelMode mode               = ParallelMode::TPP;
  DType        core_linear_dtype  = DType::VTQ_T5;
  bool         fits_in_vram       = false;
  std::string  mode_label;

  // Per-GPU exact memory breakdown (in bytes)
  size_t dit_core_linear_bytes_per_gpu  = 0;  // 98% VTQ-quantized (or FP16) DiT + Injector linears
  size_t dit_sensitive_fp_bytes_per_gpu = 0;  // <2% FP16/FP32 AdaLN, AdaIN, norms, patch/head, convs
  size_t rolling_sink_kv_bytes_per_gpu  = 0;  // Dual-Segment Permanent Sink KV + Circular Rolling Window KV + CrossAttn KV
  size_t vae_and_cond_bytes_per_gpu     = 0;  // Wan2.1/2.2 Causal 3D-VAE (with CACHE_T=2 ring) + sequence conditioner
  size_t workspace_bytes_per_gpu        = 0;  // Double-buffered activations, P2P buffers, CUDA Graph scratch
  size_t total_bytes_per_gpu            = 0;
  double headroom_gib_per_gpu           = 0.0;

  // Performance projections (Roofline HMMA + HBM2 + NVLink P2P)
  double est_step_ms              = 0.0;
  double est_vae_decode_ms        = 0.0;
  double est_first_chunk_lat_ms   = 0.0;  // End-to-end first-block latency (TTFF)
  double est_sustained_fps        = 0.0;  // Continuous output video FPS

  std::string summary_report() const;
};

class VxdPlanner {
 public:
  static ExecutionPlan build_plan(
      const WanModelConfig& model_cfg,
      const V100TopologySpec& topo,
      ParallelMode mode,
      DType core_dtype);

  static std::vector<ExecutionPlan> evaluate_all_modes(
      const WanModelConfig& model_cfg,
      const V100TopologySpec& topo);
};

}  // namespace vxd
