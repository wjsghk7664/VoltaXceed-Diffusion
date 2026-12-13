#pragma once
/* VoltaXceed-Diffusion (vxd) — Pure C99/C11 Stable ABI for External / Private Application Embedding
 * Enables zero-STL-coupling dynamic loading (`vxd.dll` / `libvxd.so`) or static linking from C, C++,
 * Rust FFI, Python `ctypes`/`cffi`, C#/.NET P/Invoke, Unity/Unreal, or Go.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
  #if defined(VXD_SHARED_EXPORTS)
    #define VXD_API __declspec(dllexport)
  #elif defined(VXD_SHARED_IMPORTS)
    #define VXD_API __declspec(dllimport)
  #else
    #define VXD_API
  #endif
#else
  #if defined(VXD_SHARED_EXPORTS)
    #define VXD_API __attribute__((visibility("default")))
  #else
    #define VXD_API
  #endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct vxd_engine_s vxd_engine_t;

typedef enum vxd_dtype_e {
  VXD_DTYPE_F32      = 0,
  VXD_DTYPE_F16      = 1,
  VXD_DTYPE_Q8_0     = 8,
  VXD_DTYPE_BF16     = 30,
  VXD_DTYPE_VTQ_T2   = 64,
  VXD_DTYPE_VTQ_T2P5 = 65,
  VXD_DTYPE_VTQ_T3   = 66,
  VXD_DTYPE_VTQ_T3P5 = 67,
  VXD_DTYPE_VTQ_T4   = 68,
  VXD_DTYPE_VTQ_T5   = 69
} vxd_dtype_t;

typedef enum vxd_parallel_mode_e {
  VXD_PARALLEL_SINGLE_GPU = 0,
  VXD_PARALLEL_TP_SP      = 1,
  VXD_PARALLEL_TPP        = 2
} vxd_parallel_mode_t;

typedef enum vxd_model_preset_e {
  VXD_PRESET_WAN22_S2V_14B  = 0,
  VXD_PRESET_WAN22_I2V_14B  = 1,
  VXD_PRESET_WAN22_TI2V_5B  = 2,
  VXD_PRESET_WAN21_T2V_1_3B = 3
} vxd_model_preset_t;

typedef struct vxd_config_s {
  int32_t preset;                 /* vxd_model_preset_t */
  int32_t width;                  /* Frame width (multiple of 16, e.g. 384 or 512) */
  int32_t height;                 /* Frame height (multiple of 16, e.g. 512 or 768) */
  int32_t fps;                    /* Target video FPS (default 24) */
  int32_t num_frames_per_block;   /* Latent frames per causal block (default 3 -> 12 RGB frames) */
  int32_t rolling_window_frames;  /* Rolling KV cache capacity in latent frames (default 3) */
  int32_t sink_frames;            /* Permanent reference anchor frames (default 1) */
  int32_t denoising_steps;        /* Flow-Matching Euler / DMD steps (default 4) */
  float   flow_shift;             /* FlowMatch shift (default 3.0f) */
  /* Optional explicit overrides (leave 0 to use preset defaults): */
  int32_t num_layers;
  int32_t dim;
  int32_t ffn_dim;
  int32_t num_heads;
  int32_t enable_seq_injector;    /* 1 = enable sequence/audio cross-attention injector, 0 = pure T2V/I2V, -1 = preset default */
  int32_t enable_teacache;        /* 1 = enable TeaCache / Delta-DiT intermediate step residual caching */
  float   teacache_thresh;        /* Relative L1 modulated input delta threshold (default 0.15f when enabled) */
  float   motion_token_thresh;    /* Static background token FFN reuse threshold (0.0f = off) */
  int32_t enable_sr_2x;           /* 1 = enable fused GPU 2x Catmull-Rom + CAS Detail Super-Resolution */
  float   sr_sharpen;             /* CAS sharpening strength (default 0.45f when enable_sr_2x == 1) */
} vxd_config_t;

typedef struct vxd_block_stats_s {
  int32_t block_index;
  int32_t latent_frames;
  int32_t output_rgb_frames;
  int32_t output_width;
  int32_t output_height;
  int32_t teacache_skipped_steps;
  int32_t motion_reused_tokens;
  double  dit_denoise_ms;
  double  vae_decode_ms;
  double  total_block_ms;
  double  instantaneous_fps;
  double  effective_tflops;
  int32_t rolling_kv_occupied;
} vxd_block_stats_t;

/* Populate default config for a preset and target resolution */
VXD_API void vxd_config_init_default(vxd_config_t* out_cfg, int32_t preset, int32_t width, int32_t height, int32_t block_latent_frames);

/* Query engine version string ("0.2.0") */
VXD_API const char* vxd_version_string(void);

/* Lifecycle & Initialization */
VXD_API vxd_engine_t* vxd_engine_create(void);
VXD_API void          vxd_engine_destroy(vxd_engine_t* engine);
VXD_API const char*   vxd_engine_last_error(const vxd_engine_t* engine);

VXD_API int32_t vxd_engine_load_archive(
    vxd_engine_t* engine,
    const char* model_path,
    const vxd_config_t* cfg,
    int32_t parallel_mode,
    const int32_t* gpu_ids,
    int32_t num_gpus);

VXD_API int32_t vxd_engine_load_vae(
    vxd_engine_t* engine,
    const char* vae_path);

VXD_API int32_t vxd_engine_encode_image_rgb24(
    vxd_engine_t* engine,
    const uint8_t* rgb24,
    int32_t height,
    int32_t width,
    float* out_ref_latent,
    size_t out_ref_latent_floats);

VXD_API int32_t vxd_engine_init_synthetic(
    vxd_engine_t* engine,
    const vxd_config_t* cfg,
    int32_t parallel_mode,
    int32_t core_dtype,
    const int32_t* gpu_ids,
    int32_t num_gpus);

/* Context Prefill & Stream Control */
VXD_API int32_t vxd_engine_prefill_context(
    vxd_engine_t* engine,
    const float* ref_latent,        /* Optional [in_dim, 1, H/8, W/8]; pass NULL for pure T2V */
    const float* text_context,      /* Optional [actual_text_tokens, text_dim]; pass NULL for zero/default */
    int32_t actual_text_tokens);

VXD_API void vxd_engine_reset_stream(vxd_engine_t* engine);

/* Required output byte buffer size for one generated block (`num_frames_per_block * 4 * H * W * 3`) */
VXD_API size_t vxd_engine_rgb_bytes_per_block(const vxd_engine_t* engine);

/* Generate one causal block of RGB24 video frames (`0` = success, non-zero = error; query `vxd_engine_last_error`) */
VXD_API int32_t vxd_engine_generate_block(
    vxd_engine_t* engine,
    const float* cond_seq_tokens,    /* Optional [F_blk * 5 * dim] sequence/audio tokens; NULL for T2V/I2V */
    const float* cond_global_tokens, /* Optional [F_blk * dim] global AdaIN tokens; NULL for T2V/I2V */
    uint32_t rng_seed,
    uint8_t* out_rgb24_buf,          /* Optional caller buffer (>= vxd_engine_rgb_bytes_per_block); NULL to skip D2H copy */
    size_t out_rgb24_cap,
    vxd_block_stats_t* out_stats);

#ifdef __cplusplus
}
#endif
