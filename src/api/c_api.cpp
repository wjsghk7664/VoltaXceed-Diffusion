#include "vxd/c_api.h"

#include <cstring>
#include <string>
#include <vector>

#include "vxd/engine.h"

struct vxd_engine_s {
  vxd::WanDiffusionEngine engine;
  std::string last_error;
};

namespace {

vxd::WanModelConfig to_cpp_config(const vxd_config_t* c) {
  const int32_t w   = (c && c->width > 0) ? c->width : 512;
  const int32_t h   = (c && c->height > 0) ? c->height : 768;
  const int32_t blk = (c && c->num_frames_per_block > 0) ? c->num_frames_per_block : 3;
  const int32_t pr  = c ? c->preset : VXD_PRESET_WAN22_S2V_14B;

  vxd::WanModelConfig cfg;
  switch (pr) {
    case VXD_PRESET_WAN22_I2V_14B:
      cfg = vxd::WanModelConfig::preset_wan22_i2v_14b(w, h, blk);
      break;
    case VXD_PRESET_WAN22_TI2V_5B:
      cfg = vxd::WanModelConfig::preset_wan22_ti2v_5b(w, h, blk);
      break;
    case VXD_PRESET_WAN21_T2V_1_3B:
      cfg = vxd::WanModelConfig::preset_wan21_t2v_1_3b(w, h, blk);
      break;
    case VXD_PRESET_WAN22_S2V_14B:
    default:
      cfg = vxd::WanModelConfig::preset_wan22_s2v_14b(w, h, blk);
      break;
  }
  if (!c) return cfg;

  if (c->fps > 0) cfg.fps = c->fps;
  if (c->rolling_window_frames > 0) cfg.rolling_window_frames = c->rolling_window_frames;
  if (c->sink_frames >= 0) cfg.sink_frames = c->sink_frames;
  if (c->denoising_steps > 0) cfg.denoising_steps = c->denoising_steps;
  if (c->flow_shift > 0.0f) cfg.flow_shift = c->flow_shift;
  if (c->num_layers > 0) cfg.num_layers = c->num_layers;
  if (c->dim > 0) cfg.dim = c->dim;
  if (c->ffn_dim > 0) cfg.ffn_dim = c->ffn_dim;
  if (c->num_heads > 0) {
    cfg.num_heads = c->num_heads;
    cfg.head_dim  = cfg.dim / cfg.num_heads;
  }
  if (c->enable_seq_injector == 0) {
    cfg.audio_inject_layers.clear();
    cfg.enable_adain = false;
    cfg.cond_tokens_per_frame = 0;
  } else if (c->enable_seq_injector == 1 && cfg.audio_inject_layers.empty()) {
    cfg.audio_inject_layers = {0, cfg.num_layers / 2};
    cfg.cond_tokens_per_frame = 5;
  }
  cfg.enable_teacache     = (c->enable_teacache != 0);
  if (c->teacache_thresh > 0.0f) cfg.teacache_thresh = c->teacache_thresh;
  if (c->motion_token_thresh > 0.0f) cfg.motion_token_thresh = c->motion_token_thresh;
  cfg.enable_sr_2x        = (c->enable_sr_2x != 0);
  if (c->sr_sharpen > 0.0f) cfg.sr_sharpen = c->sr_sharpen;
  return cfg;
}

}  // namespace

extern "C" {

void vxd_config_init_default(vxd_config_t* out_cfg, int32_t preset, int32_t width, int32_t height, int32_t block_latent_frames) {
  if (!out_cfg) return;
  std::memset(out_cfg, 0, sizeof(*out_cfg));
  out_cfg->preset                = preset;
  out_cfg->width                 = (width > 0) ? width : 512;
  out_cfg->height                = (height > 0) ? height : 768;
  out_cfg->fps                   = 24;
  out_cfg->num_frames_per_block  = (block_latent_frames > 0) ? block_latent_frames : 3;
  out_cfg->rolling_window_frames = 3;
  out_cfg->sink_frames           = 1;
  out_cfg->denoising_steps       = 4;
  out_cfg->flow_shift            = 3.0f;
  out_cfg->enable_seq_injector   = -1;
  out_cfg->enable_teacache       = 0;
  out_cfg->teacache_thresh       = 0.15f;
  out_cfg->motion_token_thresh   = 0.0f;
  out_cfg->enable_sr_2x          = 0;
  out_cfg->sr_sharpen            = 0.45f;
}

const char* vxd_version_string(void) {
  return "0.3.0";
}

vxd_engine_t* vxd_engine_create(void) {
  try {
    return new vxd_engine_s();
  } catch (...) {
    return nullptr;
  }
}

void vxd_engine_destroy(vxd_engine_t* engine) {
  delete engine;
}

const char* vxd_engine_last_error(const vxd_engine_t* engine) {
  if (!engine) return "Null vxd_engine_t handle";
  return engine->last_error.c_str();
}

int32_t vxd_engine_load_archive(
    vxd_engine_t* engine,
    const char* model_path,
    const vxd_config_t* cfg,
    int32_t parallel_mode,
    const int32_t* gpu_ids,
    int32_t num_gpus) {
  if (!engine || !model_path) return -1;
  engine->last_error.clear();
  std::vector<int> gpus;
  if (gpu_ids && num_gpus > 0) {
    gpus.assign(gpu_ids, gpu_ids + num_gpus);
  } else {
    gpus.push_back(0);
  }
  const auto cpp_cfg  = to_cpp_config(cfg);
  const auto cpp_mode = static_cast<vxd::ParallelMode>(parallel_mode);
  return engine->engine.init_from_archive(model_path, cpp_cfg, cpp_mode, gpus, &engine->last_error) ? 0 : -2;
}

int32_t vxd_engine_load_vae(vxd_engine_t* engine, const char* vae_path) {
  if (!engine || !vae_path) return -1;
  engine->last_error.clear();
  return engine->engine.attach_vae_archive(vae_path, &engine->last_error) ? 0 : -2;
}

int32_t vxd_engine_encode_image_rgb24(
    vxd_engine_t* engine,
    const uint8_t* rgb24,
    int32_t height,
    int32_t width,
    float* out_ref_latent,
    size_t out_ref_latent_floats) {
  if (!engine || !rgb24 || !out_ref_latent) return -1;
  engine->last_error.clear();
  std::vector<float> lat;
  if (!engine->engine.encode_reference_image_rgb24(rgb24, height, width, &lat, &engine->last_error)) {
    return -2;
  }
  if (out_ref_latent_floats < lat.size()) {
    engine->last_error = "out_ref_latent buffer too small";
    return -3;
  }
  std::memcpy(out_ref_latent, lat.data(), lat.size() * sizeof(float));
  return 0;
}

int32_t vxd_engine_init_synthetic(
    vxd_engine_t* engine,
    const vxd_config_t* cfg,
    int32_t parallel_mode,
    int32_t core_dtype,
    const int32_t* gpu_ids,
    int32_t num_gpus) {
  if (!engine) return -1;
  engine->last_error.clear();
  std::vector<int> gpus;
  if (gpu_ids && num_gpus > 0) {
    gpus.assign(gpu_ids, gpu_ids + num_gpus);
  } else {
    gpus.push_back(0);
  }
  const auto cpp_cfg  = to_cpp_config(cfg);
  const auto cpp_mode = static_cast<vxd::ParallelMode>(parallel_mode);
  const auto cpp_dt   = static_cast<vxd::DType>(core_dtype);
  return engine->engine.init_synthetic_benchmark(cpp_cfg, cpp_mode, cpp_dt, gpus, &engine->last_error) ? 0 : -2;
}

int32_t vxd_engine_prefill_context(
    vxd_engine_t* engine,
    const float* ref_latent,
    const float* text_context,
    int32_t actual_text_tokens) {
  if (!engine) return -1;
  engine->last_error.clear();
  return engine->engine.prefill_reference_context(ref_latent, text_context, actual_text_tokens, &engine->last_error) ? 0 : -2;
}

void vxd_engine_reset_stream(vxd_engine_t* engine) {
  if (engine) engine->engine.reset_stream_state();
}

size_t vxd_engine_rgb_bytes_per_block(const vxd_engine_t* engine) {
  if (!engine) return 0u;
  return engine->engine.rgb_frame_bytes_per_block();
}

int32_t vxd_engine_generate_block(
    vxd_engine_t* engine,
    const float* cond_seq_tokens,
    const float* cond_global_tokens,
    uint32_t rng_seed,
    uint8_t* out_rgb24_buf,
    size_t out_rgb24_cap,
    vxd_block_stats_t* out_stats) {
  if (!engine) return -1;
  engine->last_error.clear();
  vxd::DiffusionBlockStats st{};
  const bool ok = engine->engine.generate_block_into(
      cond_seq_tokens, cond_global_tokens, rng_seed, out_rgb24_buf, out_rgb24_cap, &st, &engine->last_error);
  if (!ok) return -2;
  if (out_stats) {
    out_stats->block_index            = st.block_index;
    out_stats->latent_frames          = st.latent_frames;
    out_stats->output_rgb_frames      = st.output_rgb_frames;
    out_stats->output_width           = st.output_width;
    out_stats->output_height          = st.output_height;
    out_stats->teacache_skipped_steps = st.teacache_skipped_steps;
    out_stats->motion_reused_tokens   = st.motion_reused_tokens;
    out_stats->dit_denoise_ms         = st.dit_denoise_ms;
    out_stats->vae_decode_ms          = st.vae_decode_ms;
    out_stats->total_block_ms         = st.total_block_ms;
    out_stats->instantaneous_fps      = st.instantaneous_fps;
    out_stats->effective_tflops       = st.effective_tflops;
    out_stats->rolling_kv_occupied    = st.rolling_kv_occupied;
  }
  return 0;
}

}  // extern "C"
