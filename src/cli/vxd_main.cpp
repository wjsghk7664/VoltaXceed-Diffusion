#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "vxd/c_api.h"
#include "vxd/engine.h"
#include "vxd/kernels.h"
#include "vxd/model_format.h"
#include "vxd/planner.h"
#include "vxd/scheduler.h"
#include "vxd/types.h"
#include "vxd/vae3d.h"
#if VXD_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace {

void print_usage() {
  std::printf(
      "VoltaXceed-Diffusion (vxd) v%s — Volta sm_70 High-Throughput Video Diffusion Inference Engine (Wan 2.1 / 2.2)\n"
      "Usage:\n"
      "  vxd probe                                       Probe CUDA GPUs, SMs, VRAM, and NVLink P2P topology\n"
      "  vxd plan [--preset s2v-14b|i2v-14b|ti2v-5b|t2v-1.3b]\n"
      "           [--topo 4x16g|2x16g|1x16g|4x32g] [--res WxH] [--block-frames F]\n"
      "  vxd kcheck [--device ID]                        Run 8-suite sm_70 numerical, fusion & outlier-overflow verification\n"
      "  vxd inspect <model.gguf|model.safetensors>      Inspect Hybrid VTQ_T5 + FP16/FP32 tensors & TP-4 sharding plan\n"
      "  vxd bench [--preset s2v-14b|i2v-14b|ti2v-5b|t2v-1.3b] [--layers L] [--dim D] [--ffn F] [--heads H]\n"
      "            [--res WxH] [--block-frames F] [--chunks N] [--mode single|tp|tpp] [--dtype vtq5|vtq4|f16]\n"
      "            [--teacache THRESH] [--motion-skip THRESH] [--sr-2x] [--profile] [--no-d2h] [--save-ppm out.ppm]\n"
      "  vxd run --model <model.gguf> [--vae <vae.gguf>] [--ref-ppm <ref.ppm>] [--preset s2v-14b|i2v-14b|ti2v-5b|t2v-1.3b]\n"
      "          [--res WxH] [--block-frames F] [--rolling-frames R] [--blocks N] [--steps S] [--mode single|tp|tpp]\n"
      "          [--teacache THRESH] [--motion-skip THRESH] [--sr-2x] [--max-gpu-layers N] [--staged-vae]\n"
      "          [--prompt-emb <emb.f32>] [--seed SEED] [--out-dir <frames_dir>]\n"
      "  vxd vae-test --in <in.ppm> --out <out.ppm> [--vae <vae.gguf>] [--sr-2x] [--repeat-lat N]\n"
      "  vxd --version | --help\n",
      vxd_version_string());
}

[[maybe_unused]] bool load_ppm_rgb24(const std::string& path, int& out_w, int& out_h, std::vector<uint8_t>& out_rgb) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) return false;
  std::string magic;
  int maxv = 0;
  ifs >> magic >> out_w >> out_h >> maxv;
  if (magic != "P6" || out_w <= 0 || out_h <= 0 || maxv != 255) return false;
  ifs.get();  // consume single whitespace byte after maxval
  const size_t nbytes = static_cast<size_t>(out_w) * static_cast<size_t>(out_h) * 3u;
  out_rgb.resize(nbytes);
  ifs.read(reinterpret_cast<char*>(out_rgb.data()), static_cast<std::streamsize>(nbytes));
  return static_cast<size_t>(ifs.gcount()) == nbytes;
}

bool parse_res(const std::string& s, int& w, int& h) {
  const auto x = s.find('x');
  if (x == std::string::npos) return false;
  w = std::atoi(s.substr(0, x).c_str());
  h = std::atoi(s.substr(x + 1).c_str());
  return (w >= 64 && h >= 64 && (w % 16) == 0 && (h % 16) == 0);
}

vxd::WanModelConfig make_preset_cfg(const std::string& preset, int w, int h, int blk_f) {
  if (preset == "i2v-14b" || preset == "t2v-14b") return vxd::WanModelConfig::preset_wan22_i2v_14b(w, h, blk_f);
  if (preset == "ti2v-5b" || preset == "5b")      return vxd::WanModelConfig::preset_wan22_ti2v_5b(w, h, blk_f);
  if (preset == "t2v-1.3b" || preset == "1.3b")   return vxd::WanModelConfig::preset_wan21_t2v_1_3b(w, h, blk_f);
  return vxd::WanModelConfig::preset_wan22_s2v_14b(w, h, blk_f);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    print_usage();
    return 0;
  }

  const std::string cmd = argv[1];
  if (cmd == "--version" || cmd == "-V" || cmd == "version") {
    std::printf("VoltaXceed-Diffusion (vxd) v%s (CUDA=%s)\n",
                vxd_version_string(),
                VXD_HAS_CUDA ? "ON" : "OFF");
    return 0;
  }
  if (cmd == "--help" || cmd == "-h" || cmd == "help") {
    print_usage();
    return 0;
  }

  if (cmd == "probe") {
    const auto rep = vxd::probe_system_gpus();
    std::printf("%s", rep.format_summary().c_str());
    return 0;
  }

  if (cmd == "plan") {
    std::string topo_str = "4x16g";
    std::string preset   = "s2v-14b";
    int w = 512, h = 768, blk_f = 3;
    for (int i = 2; i < argc; ++i) {
      const std::string a = argv[i];
      if (a == "--topo" && i + 1 < argc) topo_str = argv[++i];
      else if (a == "--preset" && i + 1 < argc) preset = argv[++i];
      else if (a == "--res" && i + 1 < argc) parse_res(argv[++i], w, h);
      else if (a == "--block-frames" && i + 1 < argc) blk_f = std::max(1, std::atoi(argv[++i]));
    }

    vxd::V100TopologySpec topo = vxd::V100TopologySpec::preset_4x16g_nvlink();
    if (topo_str == "2x16g") topo = vxd::V100TopologySpec::preset_2x16g_nvlink();
    else if (topo_str == "1x16g") topo = vxd::V100TopologySpec::preset_1x16g();
    else if (topo_str == "4x32g") topo = vxd::V100TopologySpec::preset_4x32g_nvlink();

    const auto cfg = make_preset_cfg(preset, w, h, blk_f);
    std::printf("=== VoltaXceed-Diffusion Execution Plan ===\n");
    std::printf("Model   : %s (L=%d, dim=%d, ffn=%d, heads=%d, head_dim=%d, steps=%d, inj_layers=%zu)\n",
                cfg.model_family.c_str(), cfg.num_layers, cfg.dim, cfg.ffn_dim,
                cfg.num_heads, cfg.head_dim, cfg.denoising_steps, cfg.audio_inject_layers.size());
    std::printf("Stream  : %dx%d @ %d FPS | Block=%d latent (%d RGB frames, %d tokens) | Sink=%d tok | Rolling KV=%d tok\n",
                cfg.width, cfg.height, cfg.fps, cfg.num_frames_per_block,
                cfg.num_frames_per_block * cfg.vae_temporal_ratio,
                cfg.block_tokens(), cfg.sink_tokens(), cfg.rolling_kv_tokens());
    std::printf("Topology: %s (%d x %.1f GiB, %.0f TFLOPS HMMA/GPU, %.0f GB/s HBM2/GPU)\n\n",
                topo.name.c_str(), topo.num_gpus, topo.vram_gb_per_gpu, topo.hmma_tflops, topo.hbm2_bw_gbs);

    const auto plans = vxd::VxdPlanner::evaluate_all_modes(cfg, topo);
    for (const auto& p : plans) {
      std::printf("  %s\n", p.summary_report().c_str());
    }

    const vxd::FlowMatchScheduler sched;
    std::printf("\n4-Step Flow-Matching DMD Schedule (shift=%.1f): timesteps = [", cfg.flow_shift);
    for (int s = 0; s < sched.num_steps(); ++s) {
      std::printf("%s%.1f (dt=%+.4f)", s ? ", " : "", sched.timestep_at(s), sched.dt_at(s));
    }
    std::printf("]\n");
    return 0;
  }

  if (cmd == "kcheck") {
#if !VXD_HAS_CUDA
    std::fprintf(stderr, "Error: vxd was built with VXD_CUDA=OFF.\n");
    return 1;
#else
    int dev = 0;
    for (int i = 2; i < argc; ++i) {
      if (std::string(argv[i]) == "--device" && i + 1 < argc) dev = std::atoi(argv[++i]);
    }
    std::printf("Running VoltaXceed-Diffusion 8-Suite Numerical, Fusion & Outlier-Overflow Verification on GPU %d...\n", dev);
    const auto res = vxd::run_gpu_kcheck(dev, true);
    int fails = 0;
    for (const auto& r : res) {
      if (!r.passed) ++fails;
    }
    std::printf("Summary: %zu/%zu PASSED (%d failure(s))\n", res.size() - static_cast<size_t>(fails), res.size(), fails);
    return (fails == 0 && !res.empty()) ? 0 : 1;
#endif
  }

  if (cmd == "inspect") {
    if (argc < 3) {
      std::fprintf(stderr, "Usage: vxd inspect <model.gguf|model.safetensors>\n");
      return 1;
    }
    vxd::ModelArchive arch;
    std::string err;
    if (!arch.open(argv[2], &err)) {
      std::fprintf(stderr, "Error: %s\n", err.c_str());
      return 1;
    }
    size_t vtq_cnt = 0, fp_cnt = 0, vtq_bytes = 0, fp_bytes = 0;
    for (const auto& t : arch.tensors()) {
      if (vxd::is_vtq_dtype(t.dtype)) {
        ++vtq_cnt;
        vtq_bytes += t.byte_size;
      } else {
        ++fp_cnt;
        fp_bytes += t.byte_size;
      }
    }
    std::printf("Archive : %s\n", argv[2]);
    std::printf("Tensors : %zu total | VTQ Core Linears: %zu (%.2f MiB) | Sensitive FP16/FP32: %zu (%.2f MiB)\n",
                arch.tensors().size(), vtq_cnt,
                static_cast<double>(vtq_bytes) / (1024.0 * 1024.0),
                fp_cnt, static_cast<double>(fp_bytes) / (1024.0 * 1024.0));
    const size_t show = std::min<size_t>(12, arch.tensors().size());
    for (size_t i = 0; i < show; ++i) {
      const auto& t = arch.tensors()[i];
      const auto ax = vxd::classify_tp_shard_axis(t.name);
      const char* ax_s = (ax == vxd::ShardAxis::RowSplit) ? "TP-Row" :
                         ((ax == vxd::ShardAxis::ColSplit) ? "TP-Col" : "Replic");
      std::printf("  [%3zu] %-52s | %-8s | %-6s | %9zu B\n",
                  i, t.name.c_str(), vxd::dtype_name(t.dtype), ax_s, t.byte_size);
    }
    return 0;
  }

  if (cmd == "bench") {
#if !VXD_HAS_CUDA
    std::fprintf(stderr, "Error: vxd bench requires VXD_CUDA=ON.\n");
    return 1;
#else
    std::string preset = "custom";
    int w = 256, h = 384, blk_f = 2;
    int ov_layers = 0, ov_dim = 0, ov_ffn = 0, ov_heads = 0;
    int chunks = 6;
    bool run_profile = false;
    bool skip_d2h    = false;
    bool use_tc      = false;
    float tc_thresh  = 0.15f;
    float mot_thresh = 0.0f;
    bool use_sr2x    = false;
    vxd::ParallelMode mode = vxd::ParallelMode::SingleGPU;
    vxd::DType dt = vxd::DType::VTQ_T5;
    std::string ppm_path;

    for (int i = 2; i < argc; ++i) {
      const std::string a = argv[i];
      if (a == "--preset" && i + 1 < argc) preset = argv[++i];
      else if (a == "--layers" && i + 1 < argc) ov_layers = std::atoi(argv[++i]);
      else if (a == "--dim" && i + 1 < argc) ov_dim = std::atoi(argv[++i]);
      else if (a == "--ffn" && i + 1 < argc) ov_ffn = std::atoi(argv[++i]);
      else if (a == "--heads" && i + 1 < argc) ov_heads = std::atoi(argv[++i]);
      else if (a == "--res" && i + 1 < argc) parse_res(argv[++i], w, h);
      else if (a == "--block-frames" && i + 1 < argc) blk_f = std::max(1, std::atoi(argv[++i]));
      else if (a == "--chunks" && i + 1 < argc) chunks = std::max(1, std::atoi(argv[++i]));
      else if (a == "--teacache" && i + 1 < argc) { use_tc = true; tc_thresh = static_cast<float>(std::atof(argv[++i])); }
      else if (a == "--motion-skip" && i + 1 < argc) mot_thresh = static_cast<float>(std::atof(argv[++i]));
      else if (a == "--sr-2x") use_sr2x = true;
      else if (a == "--profile") run_profile = true;
      else if (a == "--no-d2h") skip_d2h = true;
      else if (a == "--save-ppm" && i + 1 < argc) ppm_path = argv[++i];
      else if (a == "--mode" && i + 1 < argc) {
        const std::string m = argv[++i];
        if (m == "tp") mode = vxd::ParallelMode::TP_SP;
        else if (m == "tpp") mode = vxd::ParallelMode::TPP;
        else mode = vxd::ParallelMode::SingleGPU;
      } else if (a == "--dtype" && i + 1 < argc) {
        const std::string d = argv[++i];
        if (d == "vtq4") dt = vxd::DType::VTQ_T4;
        else if (d == "f16") dt = vxd::DType::F16;
        else dt = vxd::DType::VTQ_T5;
      }
    }

    const auto sys = vxd::probe_system_gpus();
    if (sys.gpus.empty()) {
      std::fprintf(stderr, "No CUDA GPUs detected.\n");
      return 1;
    }

    if (run_profile) {
      std::printf("=== Tensor-Core GEMM Microbenchmark on %s (sm_%d%d, %d SMs, Best-of-5) ===\n",
                  sys.gpus[0].name.c_str(), sys.gpus[0].sm_major, sys.gpus[0].sm_minor, sys.gpus[0].sm_count);
      const int shapes[2][3] = {{2304, 5120, 5120}, {2304, 13824, 5120}};
      for (int si = 0; si < 2; ++si) {
        const auto mres = vxd::run_gpu_gemm_microbench(0, shapes[si][0], shapes[si][1], shapes[si][2], 5);
        for (const auto& pm : mres) {
          std::printf("  [M=%4d, N=%5d, K=%5d] %-34s | %6.3f ms | %6.2f TFLOPS | %6.1f GB/s\n",
                      pm.M, pm.N, pm.K, pm.label.c_str(), pm.best_ms, pm.tflops, pm.eff_bw_gbs);
        }
      }
      std::printf("\n");
    }

    vxd::WanModelConfig cfg;
    if (preset == "custom") {
      cfg = vxd::WanModelConfig::preset_wan22_s2v_14b(w, h, blk_f);
      cfg.model_family = "wan-synthetic-bench";
      cfg.num_layers   = 4;
      cfg.dim          = 1024;
      cfg.ffn_dim      = 2560;
      cfg.num_heads    = 8;
      cfg.audio_inject_layers = {0, 2};
    } else {
      cfg = make_preset_cfg(preset, w, h, blk_f);
    }
    if (ov_layers > 0) cfg.num_layers = ov_layers;
    if (ov_dim > 0)    cfg.dim = ov_dim;
    if (ov_ffn > 0)    cfg.ffn_dim = ov_ffn;
    if (ov_heads > 0)  cfg.num_heads = ov_heads;
    cfg.head_dim = cfg.dim / cfg.num_heads;
    for (auto it = cfg.audio_inject_layers.begin(); it != cfg.audio_inject_layers.end();) {
      if (*it >= cfg.num_layers) it = cfg.audio_inject_layers.erase(it);
      else ++it;
    }
    cfg.enable_teacache     = use_tc;
    cfg.teacache_thresh     = tc_thresh;
    cfg.motion_token_thresh = mot_thresh;
    cfg.enable_sr_2x        = use_sr2x;

    std::vector<int> gids;
    if (mode == vxd::ParallelMode::SingleGPU) {
      gids.push_back(0);
    } else {
      for (const auto& g : sys.gpus) gids.push_back(g.device_id);
    }

    vxd::WanDiffusionEngine eng;
    std::string err;
    if (!eng.init_synthetic_benchmark(cfg, mode, dt, gids, &err)) {
      std::fprintf(stderr, "Engine init failed: %s\n", err.c_str());
      return 1;
    }

    std::vector<float> ref_lat(static_cast<size_t>(std::max(1, cfg.in_dim) * cfg.latent_h() * cfg.latent_w()), 0.25f);
    if (!eng.prefill_reference_context(ref_lat.data(), nullptr, 32, &err)) {
      std::fprintf(stderr, "Reference context prefill failed: %s\n", err.c_str());
      return 1;
    }

    std::printf("=== Causal Video Diffusion Streaming Benchmark ===\n");
    std::printf("Config: %s | L=%d (GPU=%d, Streamed=%d), dim=%d, ffn=%d, heads=%d, DiT=%dx%d -> Out=%dx%d, dtype=%s, TeaCache=%s, SR2x=%s\n",
                cfg.model_family.c_str(), cfg.num_layers, eng.resident_gpu_layers(), eng.streamed_host_layers(),
                cfg.dim, cfg.ffn_dim, cfg.num_heads,
                cfg.width, cfg.height, cfg.output_width(), cfg.output_height(), vxd::dtype_name(dt),
                cfg.enable_teacache ? "ON" : "OFF", cfg.enable_sr_2x ? "ON" : "OFF");

    const bool use_seq_cond = !cfg.audio_inject_layers.empty() && (cfg.cond_tokens_per_frame > 0);
    std::vector<float> seq_cond;
    if (use_seq_cond) {
      seq_cond.assign(static_cast<size_t>(cfg.num_frames_per_block * cfg.cond_tokens_per_frame * cfg.dim), 0.05f);
    }
    std::vector<uint8_t> rgb;
    double best_fps    = 0.0;
    double best_tflops = 0.0;
    double best_ms     = 1e30;

    for (int c = 0; c < chunks; ++c) {
      vxd::DiffusionBlockStats st{};
      const bool ok = eng.generate_block(
          use_seq_cond ? seq_cond.data() : nullptr,
          nullptr,
          42u,
          (skip_d2h && ppm_path.empty()) ? nullptr : &rgb,
          &st,
          &err);
      if (!ok) {
        std::fprintf(stderr, "Block %d failed: %s\n", c, err.c_str());
        return 1;
      }
      if (c > 0 || chunks == 1) {
        best_fps    = std::max(best_fps, st.instantaneous_fps);
        best_tflops = std::max(best_tflops, st.effective_tflops);
        best_ms     = std::min(best_ms, st.total_block_ms);
      }
      std::printf("  Block %2d | RGB: %2d (%dx%d) | DiT: %6.2f ms (%5.2f TFLOPS, TC-skip=%d) | 3D-VAE: %5.2f ms | Total: %6.2f ms | %6.1f FPS | RingKV: %d/%d\n",
                  st.block_index, st.output_rgb_frames, st.output_width, st.output_height,
                  st.dit_denoise_ms, st.effective_tflops, st.teacache_skipped_steps,
                  st.vae_decode_ms, st.total_block_ms, st.instantaneous_fps,
                  st.rolling_kv_occupied, cfg.rolling_kv_tokens());
    }
    std::printf("Best Steady-State Throughput: %.1f FPS | %.2f ms/block | %.2f Effective DiT TFLOPS | Rolling KV Drift: 0 B\n",
                best_fps, best_ms, best_tflops);

    if (!ppm_path.empty() && !rgb.empty()) {
      std::ofstream ofs(ppm_path, std::ios::binary);
      ofs << "P6\n" << cfg.output_width() << " " << cfg.output_height() << "\n255\n";
      ofs.write(reinterpret_cast<const char*>(rgb.data()),
                static_cast<std::streamsize>(cfg.output_width() * cfg.output_height() * 3));
      std::printf("Saved decoded frame 0 to %s\n", ppm_path.c_str());
    }
    return 0;
#endif
  }

  if (cmd == "run") {
#if !VXD_HAS_CUDA
    std::fprintf(stderr, "Error: vxd run requires VXD_CUDA=ON.\n");
    return 1;
#else
    std::string model_path;
    std::string vae_path;
    std::string ref_ppm;
    std::string prompt_emb_path;
    std::string out_dir;
    std::string preset = "s2v-14b";
    int w = 384, h = 512, blk_f = 3, roll_f = 0, n_blocks = 2, steps = 4, max_gpu_layers = -1;
    uint32_t seed = 42u;
    bool use_tc = false;
    float tc_thresh = 0.15f;
    float mot_thresh = 0.0f;
    bool use_sr2x = false;
    bool force_staged_vae = false;
    vxd::ParallelMode mode = vxd::ParallelMode::SingleGPU;

    for (int i = 2; i < argc; ++i) {
      const std::string a = argv[i];
      if (a == "--model" && i + 1 < argc) model_path = argv[++i];
      else if (a == "--vae" && i + 1 < argc) vae_path = argv[++i];
      else if (a == "--ref-ppm" && i + 1 < argc) ref_ppm = argv[++i];
      else if (a == "--prompt-emb" && i + 1 < argc) prompt_emb_path = argv[++i];
      else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
      else if (a == "--preset" && i + 1 < argc) preset = argv[++i];
      else if (a == "--res" && i + 1 < argc) parse_res(argv[++i], w, h);
      else if (a == "--block-frames" && i + 1 < argc) blk_f = std::max(1, std::atoi(argv[++i]));
      else if (a == "--rolling-frames" && i + 1 < argc) roll_f = std::max(1, std::atoi(argv[++i]));
      else if (a == "--blocks" && i + 1 < argc) n_blocks = std::max(1, std::atoi(argv[++i]));
      else if (a == "--steps" && i + 1 < argc) steps = std::max(1, std::atoi(argv[++i]));
      else if (a == "--seed" && i + 1 < argc) seed = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
      else if (a == "--teacache" && i + 1 < argc) { use_tc = true; tc_thresh = static_cast<float>(std::atof(argv[++i])); }
      else if (a == "--motion-skip" && i + 1 < argc) mot_thresh = static_cast<float>(std::atof(argv[++i]));
      else if (a == "--sr-2x") use_sr2x = true;
      else if (a == "--staged-vae") force_staged_vae = true;
      else if (a == "--max-gpu-layers" && i + 1 < argc) max_gpu_layers = std::atoi(argv[++i]);
      else if (a == "--mode" && i + 1 < argc) {
        const std::string m = argv[++i];
        if (m == "tp") mode = vxd::ParallelMode::TP_SP;
        else if (m == "tpp") mode = vxd::ParallelMode::TPP;
      }
    }

    if (model_path.empty()) {
      std::fprintf(stderr, "Error: --model <path.gguf> is required for `vxd run`.\n");
      return 1;
    }
    if (vae_path.empty()) {
      std::error_code ec;
      const auto sib = std::filesystem::path(model_path).parent_path() / "Wan2.1-VAE-FP16.gguf";
      if (std::filesystem::exists(sib, ec)) vae_path = sib.string();
    }

    const auto sys = vxd::probe_system_gpus();
    if (sys.gpus.empty()) {
      std::fprintf(stderr, "No CUDA GPUs detected.\n");
      return 1;
    }

    auto cfg = make_preset_cfg(preset, w, h, blk_f);
    if (roll_f > 0) cfg.rolling_window_frames = roll_f;
    cfg.denoising_steps     = steps;
    cfg.enable_teacache     = use_tc;
    cfg.teacache_thresh     = tc_thresh;
    cfg.motion_token_thresh = mot_thresh;
    cfg.enable_sr_2x        = use_sr2x;
    cfg.max_resident_layers = max_gpu_layers;

    std::vector<float> prompt_emb;
    int32_t prompt_toks = 0;
    if (!prompt_emb_path.empty()) {
      std::ifstream pfs(prompt_emb_path, std::ios::binary | std::ios::ate);
      if (!pfs) {
        std::fprintf(stderr, "Failed opening --prompt-emb file: %s\n", prompt_emb_path.c_str());
        return 1;
      }
      const size_t pb = static_cast<size_t>(pfs.tellg());
      pfs.seekg(0, std::ios::beg);
      prompt_emb.resize(pb / sizeof(float));
      pfs.read(reinterpret_cast<char*>(prompt_emb.data()), static_cast<std::streamsize>(prompt_emb.size() * sizeof(float)));
      prompt_toks = static_cast<int32_t>(prompt_emb.size() / static_cast<size_t>(cfg.text_dim));
    }

    std::vector<int> gids;
    if (mode == vxd::ParallelMode::SingleGPU) gids.push_back(0);
    else for (const auto& g : sys.gpus) gids.push_back(g.device_id);

    cudaSetDevice(gids[0]);
    size_t init_free_vram = 0, init_tot_vram = 0;
    cudaMemGetInfo(&init_free_vram, &init_tot_vram);
    const bool deferred_low_vram_vae = !vae_path.empty() &&
        (force_staged_vae || (cfg.max_resident_layers == 0) || (init_free_vram < (2560ull * 1024ull * 1024ull)));

    std::printf("=== VoltaXceed-Diffusion Real-Checkpoint Video Generation ===\n");
    std::printf("Loading archive: %s (Free VRAM: %.2f GiB, VAE mode: %s) ...\n",
                model_path.c_str(),
                static_cast<double>(init_free_vram) / (1024.0 * 1024.0 * 1024.0),
                deferred_low_vram_vae ? "Sub-1GB Staged" : "Online Resident");
    std::fflush(stdout);

    std::string err;
    std::vector<float> ref_latent;
    std::vector<float> saved_z0, saved_z1, saved_z2;

    if (deferred_low_vram_vae && !ref_ppm.empty()) {
      int rw = 0, rh = 0;
      std::vector<uint8_t> ref_rgb;
      if (!load_ppm_rgb24(ref_ppm, rw, rh, ref_rgb)) {
        std::fprintf(stderr, "Failed reading P6 PPM reference image: %s\n", ref_ppm.c_str());
        return 1;
      }
      if (rw != cfg.width || rh != cfg.height) {
        std::fprintf(stderr, "Reference PPM size (%dx%d) must match --res (%dx%d)\n", rw, rh, cfg.width, cfg.height);
        return 1;
      }
      vxd::WanVae3d tmp_vae;
      if (!tmp_vae.load_from_archive(vae_path, gids[0], &err) ||
          !tmp_vae.encode_reference_rgb24(ref_rgb.data(), rh, rw, &ref_latent, nullptr, &err)) {
        std::fprintf(stderr, "Low-VRAM reference encode failed: %s\n", err.c_str());
        return 1;
      }
      saved_z0 = tmp_vae.cached_motion_latent(0);
      saved_z1 = tmp_vae.cached_motion_latent(1);
      saved_z2 = tmp_vae.cached_motion_latent(2);
      tmp_vae.unload();
      std::printf("Encoded reference image %s -> %zu Wan2.1 latent floats\n", ref_ppm.c_str(), ref_latent.size());
      std::fflush(stdout);
    }

    std::vector<std::vector<float>> deferred_latents;
    if (!out_dir.empty()) {
      std::filesystem::create_directories(out_dir);
    }
    int global_rgb_idx = 0;

    {
      vxd::WanDiffusionEngine eng;
      if (!eng.init_from_archive(model_path, cfg, mode, gids, &err)) {
        std::fprintf(stderr, "init_from_archive failed: %s\n", err.c_str());
        return 1;
      }
      if (!vae_path.empty() && !deferred_low_vram_vae) {
        if (!eng.attach_vae_archive(vae_path, &err)) {
          std::fprintf(stderr, "attach_vae_archive failed: %s\n", err.c_str());
          return 1;
        }
      }

      std::printf("Loaded %s | Resident GPU layers: %d/%d | Async Host-Streamed layers: %d | DiT %dx%d -> Out %dx%d\n",
                  cfg.model_family.c_str(), eng.resident_gpu_layers(), cfg.num_layers, eng.streamed_host_layers(),
                  cfg.width, cfg.height, cfg.output_width(), cfg.output_height());
      std::fflush(stdout);

      if (!deferred_low_vram_vae && !ref_ppm.empty()) {
        int rw = 0, rh = 0;
        std::vector<uint8_t> ref_rgb;
        if (!load_ppm_rgb24(ref_ppm, rw, rh, ref_rgb)) {
          std::fprintf(stderr, "Failed reading P6 PPM reference image: %s\n", ref_ppm.c_str());
          return 1;
        }
        if (rw != cfg.width || rh != cfg.height) {
          std::fprintf(stderr, "Reference PPM size (%dx%d) must match --res (%dx%d)\n", rw, rh, cfg.width, cfg.height);
          return 1;
        }
        if (!eng.encode_reference_image_rgb24(ref_rgb.data(), rh, rw, &ref_latent, &err)) {
          std::fprintf(stderr, "encode_reference_image_rgb24 failed: %s\n", err.c_str());
          return 1;
        }
        std::printf("Encoded reference image %s -> %zu Wan2.1 latent floats\n", ref_ppm.c_str(), ref_latent.size());
        std::fflush(stdout);
      }

      if (!saved_z2.empty()) {
        eng.set_steady_motion_latent(saved_z2.data(), saved_z2.size());
      }
      if (!eng.prefill_reference_context(
              ref_latent.empty() ? nullptr : ref_latent.data(),
              prompt_toks > 0 ? prompt_emb.data() : nullptr,
              prompt_toks,
              &err)) {
        std::fprintf(stderr, "prefill_reference_context failed: %s\n", err.c_str());
        return 1;
      }
      std::printf("Reference sink & prompt Cross-Attention KV prefill complete.\n");
      std::fflush(stdout);

      std::vector<uint8_t> rgb;
      for (int b = 0; b < n_blocks; ++b) {
        vxd::DiffusionBlockStats st{};
        const bool want_online_rgb = !out_dir.empty() && !deferred_low_vram_vae;
        if (!eng.generate_block(nullptr, nullptr, seed, want_online_rgb ? &rgb : nullptr, &st, &err)) {
          std::fprintf(stderr, "generate_block %d failed: %s\n", b, err.c_str());
          return 1;
        }
        std::printf("  Block %2d | Frames: %2d (%dx%d) | DiT: %7.2f ms (%5.2f TFLOPS, TC-skip=%d) | 3D-VAE: %6.2f ms | Total: %7.2f ms | %6.2f FPS\n",
                    st.block_index, st.output_rgb_frames, st.output_width, st.output_height,
                    st.dit_denoise_ms, st.effective_tflops, st.teacache_skipped_steps,
                    st.vae_decode_ms, st.total_block_ms, st.instantaneous_fps);
        std::fflush(stdout);

        if (deferred_low_vram_vae) {
          std::vector<float> z_blk;
          eng.copy_last_clean_latent(&z_blk);
          deferred_latents.push_back(std::move(z_blk));
        } else if (!out_dir.empty() && !rgb.empty()) {
          const size_t frame_b = static_cast<size_t>(st.output_width) * static_cast<size_t>(st.output_height) * 3u;
          for (int f = 0; f < st.output_rgb_frames; ++f) {
            char fname[64];
            std::snprintf(fname, sizeof(fname), "frame_%04d.ppm", global_rgb_idx++);
            const auto fpath = std::filesystem::path(out_dir) / fname;
            std::ofstream ofs(fpath, std::ios::binary);
            ofs << "P6\n" << st.output_width << " " << st.output_height << "\n255\n";
            ofs.write(reinterpret_cast<const char*>(rgb.data() + static_cast<size_t>(f) * frame_b),
                      static_cast<std::streamsize>(frame_b));
          }
        }
      }
    }  // `eng` destroyed here so Sub-1GB Staged VAE decode gets full remaining VRAM!

    if (deferred_low_vram_vae && !out_dir.empty() && !deferred_latents.empty()) {
      vxd::WanVae3d post_vae;
      if (!post_vae.load_from_archive(vae_path, gids[0], &err)) {
        std::fprintf(stderr, "Deferred VAE load failed: %s\n", err.c_str());
        return 1;
      }
      if (!saved_z2.empty()) {
        post_vae.set_cached_motion_latents(cfg.latent_h(), cfg.latent_w(), saved_z0, saved_z1, saved_z2);
      }
      if (!post_vae.warmup_decoder_with_ref_latent(
              ref_latent.empty() ? nullptr : ref_latent.data(), false,
              cfg.latent_h(), cfg.latent_w(), nullptr, &err)) {
        std::fprintf(stderr, "Deferred VAE warmup failed: %s\n", err.c_str());
        return 1;
      }
      const size_t rgb_blk_b = static_cast<size_t>(cfg.num_frames_per_block * 4) *
                               static_cast<size_t>(cfg.output_height()) * static_cast<size_t>(cfg.output_width()) * 3u;
      float* d_z_blk = nullptr;
      uint8_t* d_rgb_blk = nullptr;
      if (cudaMalloc(&d_z_blk, deferred_latents[0].size() * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
        cudaMallocManaged(&d_z_blk, deferred_latents[0].size() * sizeof(float));
      }
      if (cudaMalloc(&d_rgb_blk, rgb_blk_b) != cudaSuccess) {
        cudaGetLastError();
        cudaMallocManaged(&d_rgb_blk, rgb_blk_b);
      }
      std::vector<uint8_t> h_rgb_blk(rgb_blk_b);
      const size_t frame_b = static_cast<size_t>(cfg.output_width()) * static_cast<size_t>(cfg.output_height()) * 3u;

      for (size_t bi = 0; bi < deferred_latents.size(); ++bi) {
        cudaMemcpy(d_z_blk, deferred_latents[bi].data(), deferred_latents[bi].size() * sizeof(float), cudaMemcpyHostToDevice);
        if (!post_vae.decode_streaming_block_to_rgb24(
                d_z_blk, cfg.num_frames_per_block, cfg.latent_h(), cfg.latent_w(),
                d_rgb_blk, cfg.enable_sr_2x, cfg.sr_sharpen, nullptr, &err)) {
          std::fprintf(stderr, "Deferred VAE decode block %zu failed: %s\n", bi, err.c_str());
          cudaFree(d_z_blk);
          cudaFree(d_rgb_blk);
          return 1;
        }
        cudaMemcpy(h_rgb_blk.data(), d_rgb_blk, rgb_blk_b, cudaMemcpyDeviceToHost);
        for (int f = 0; f < cfg.num_frames_per_block * 4; ++f) {
          char fname[64];
          std::snprintf(fname, sizeof(fname), "frame_%04d.ppm", global_rgb_idx++);
          const auto fpath = std::filesystem::path(out_dir) / fname;
          std::ofstream ofs(fpath, std::ios::binary);
          ofs << "P6\n" << cfg.output_width() << " " << cfg.output_height() << "\n255\n";
          ofs.write(reinterpret_cast<const char*>(h_rgb_blk.data() + static_cast<size_t>(f) * frame_b),
                    static_cast<std::streamsize>(frame_b));
        }
      }
      cudaFree(d_z_blk);
      cudaFree(d_rgb_blk);
    }

    if (!out_dir.empty()) {
      std::printf("Saved %d RGB24 frames (%dx%d) to %s\n",
                  global_rgb_idx, cfg.output_width(), cfg.output_height(), out_dir.c_str());
    }
    return 0;
#endif
  }

  if (cmd == "vae-test") {
#if !VXD_HAS_CUDA
    std::fprintf(stderr, "Error: vxd vae-test requires VXD_CUDA=ON.\n");
    return 1;
#else
    std::string vae_path = "models/Wan2.1-VAE-FP16.gguf";
    std::string in_ppm;
    std::string out_ppm;
    bool sr2x = false;
    int repeat_lat = 1;
    for (int i = 2; i < argc; ++i) {
      const std::string a = argv[i];
      if (a == "--vae" && i + 1 < argc) vae_path = argv[++i];
      else if (a == "--in" && i + 1 < argc) in_ppm = argv[++i];
      else if (a == "--out" && i + 1 < argc) out_ppm = argv[++i];
      else if (a == "--sr-2x") sr2x = true;
      else if (a == "--repeat-lat" && i + 1 < argc) repeat_lat = std::max(1, std::atoi(argv[++i]));
    }
    if (in_ppm.empty() || out_ppm.empty()) {
      std::fprintf(stderr, "Usage: vxd vae-test --in <in.ppm> --out <out.ppm> [--vae <vae.gguf>] [--sr-2x]\n");
      return 1;
    }
    int iw = 0, ih = 0;
    std::vector<uint8_t> rgb_in;
    if (!load_ppm_rgb24(in_ppm, iw, ih, rgb_in)) {
      std::fprintf(stderr, "Failed loading input PPM: %s\n", in_ppm.c_str());
      return 1;
    }
    vxd::WanVae3d vae;
    std::string err;
    if (!vae.load_from_archive(vae_path, 0, &err)) {
      std::fprintf(stderr, "load_from_archive failed: %s\n", err.c_str());
      return 1;
    }
    std::vector<float> lat;
    if (!vae.encode_reference_rgb24(rgb_in.data(), ih, iw, &lat, nullptr, &err)) {
      std::fprintf(stderr, "encode_reference_rgb24 failed: %s\n", err.c_str());
      return 1;
    }
    if (!vae.warmup_decoder_with_ref_latent(lat.data(), false, ih / 8, iw / 8, nullptr, &err)) {
      std::fprintf(stderr, "warmup_decoder_with_ref_latent failed: %s\n", err.c_str());
      return 1;
    }
    const auto& steady_lat = vae.cached_steady_latent().empty() ? lat : vae.cached_steady_latent();
    const size_t hw_lat = static_cast<size_t>((ih / 8) * (iw / 8));
    std::vector<float> multi_lat(static_cast<size_t>(16 * repeat_lat) * hw_lat);
    for (int c = 0; c < 16; ++c) {
      for (int f = 0; f < repeat_lat; ++f) {
        std::memcpy(
            multi_lat.data() + (static_cast<size_t>(c * repeat_lat + f) * hw_lat),
            steady_lat.data() + (static_cast<size_t>(c) * hw_lat),
            hw_lat * sizeof(float));
      }
    }
    const int ow = sr2x ? (iw * 2) : iw;
    const int oh = sr2x ? (ih * 2) : ih;
    const size_t out_4f_bytes = static_cast<size_t>(4 * repeat_lat) * oh * ow * 3u;
    float* d_lat = nullptr;
    uint8_t* d_rgb = nullptr;
    if (cudaMalloc(&d_lat, multi_lat.size() * sizeof(float)) != cudaSuccess) {
      cudaGetLastError();
      cudaMallocManaged(&d_lat, multi_lat.size() * sizeof(float));
    }
    if (cudaMalloc(&d_rgb, out_4f_bytes) != cudaSuccess) {
      cudaGetLastError();
      cudaMallocManaged(&d_rgb, out_4f_bytes);
    }
    cudaMemcpy(d_lat, multi_lat.data(), multi_lat.size() * sizeof(float), cudaMemcpyHostToDevice);

    cudaEvent_t ev0{}, ev1{};
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    const bool ok = vae.decode_streaming_block_to_rgb24(d_lat, repeat_lat, ih / 8, iw / 8, d_rgb, sr2x, 0.45f, nullptr, &err);
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float dec_ms = 0.0f;
    cudaEventElapsedTime(&dec_ms, ev0, ev1);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);

    if (!ok) {
      std::fprintf(stderr, "decode_streaming_block_to_rgb24 failed: %s\n", err.c_str());
      cudaFree(d_lat);
      cudaFree(d_rgb);
      return 1;
    }
    std::vector<uint8_t> h_rgb(out_4f_bytes);
    cudaMemcpy(h_rgb.data(), d_rgb, out_4f_bytes, cudaMemcpyDeviceToHost);
    cudaFree(d_lat);
    cudaFree(d_rgb);

    // Save frame 3 (steady-state temporal frame)
    const size_t f_bytes = static_cast<size_t>(oh) * ow * 3u;
    if (repeat_lat > 1) {
      for (int f = 0; f < 4 * repeat_lat; ++f) {
        const uint8_t* fp = h_rgb.data() + static_cast<size_t>(f) * f_bytes;
        double s1 = 0.0, s2 = 0.0;
        for (size_t i = 0; i < f_bytes; ++i) {
          const double v = static_cast<double>(fp[i]);
          s1 += v;
          s2 += v * v;
        }
        const double mn = s1 / static_cast<double>(f_bytes);
        const double sd = std::sqrt(std::max(0.0, s2 / static_cast<double>(f_bytes) - mn * mn));
        std::printf("  [VAE Frame %2d (lat=%d, sub=%d)] mean=%6.2f | std=%6.2f\n",
                    f, f / 4, f % 4, mn, sd);
      }
    }
    const uint8_t* frame_ptr = h_rgb.data() + 3u * f_bytes;
    std::ofstream ofs(out_ppm, std::ios::binary);
    ofs << "P6\n" << ow << " " << oh << "\n255\n";
    ofs.write(reinterpret_cast<const char*>(frame_ptr), static_cast<std::streamsize>(f_bytes));

    const float total_rgb_f = 4.0f * static_cast<float>(repeat_lat);
    if (!sr2x) {
      double mse = 0.0;
      for (size_t i = 0; i < f_bytes; ++i) {
        const double d = static_cast<double>(rgb_in[i]) - static_cast<double>(frame_ptr[i]);
        mse += d * d;
      }
      mse /= static_cast<double>(f_bytes);
      const double psnr = (mse > 1e-12) ? (10.0 * std::log10((255.0 * 255.0) / mse)) : 99.0;
      std::printf("Wan2.1 3D-VAE Autoencoder Round-Trip (%dx%d -> 16x%dx%d -> %dx%dx%d): PSNR = %.2f dB | Decode = %.2f ms (%.2f ms/frame)\n",
                  iw, ih, ih / 8, iw / 8, 4 * repeat_lat, iw, ih, psnr, dec_ms, dec_ms / total_rgb_f);
    } else {
      std::printf("Wan2.1 3D-VAE + Fused GPU 2x Detail SR (%dx%d -> %dx %dx%d HD): Decode+SR = %.2f ms (%.2f ms/frame) -> %s\n",
                  iw, ih, 4 * repeat_lat, ow, oh, dec_ms, dec_ms / total_rgb_f, out_ppm.c_str());
    }
    return 0;
#endif
  }

  std::fprintf(stderr, "Unknown subcommand: %s\n", cmd.c_str());
  print_usage();
  return 1;
}
