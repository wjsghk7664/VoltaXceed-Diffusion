#include "vxd/scheduler.h"

#include <algorithm>
#include <stdexcept>

namespace vxd {

FlowMatchScheduler::FlowMatchScheduler(const FlowMatchConfig& cfg) : cfg_(cfg) {
  set_timesteps(cfg_.num_inference_steps, 1.0f);
}

void FlowMatchScheduler::set_timesteps(int32_t num_steps, float denoising_strength) {
  if (num_steps <= 0) throw std::invalid_argument("num_steps must be >= 1");
  cfg_.num_inference_steps = num_steps;

  // Exact match to `diffusers.FlowMatchEulerDiscreteScheduler(num_train_timesteps, shift)`:
  // 1) Base training schedule ends at `t = 1` (`raw_min = 1 / num_train_timesteps`), shifted to `eff_sigma_min`.
  // 2) `set_timesteps(num_steps)` samples `num_steps` inclusive `linspace(sigma_start, eff_sigma_min, num_steps)`
  //    points (`frac = i / (num_steps - 1)` when `num_steps > 1`), applies `shift * s / (1 + (shift - 1) * s)`,
  //    and appends terminal `0.0f` — preserving the dedicated low-noise detail step (`t ~ 8.93` at 4 steps, shift=3)!
  const float raw_train_min = 1.0f / static_cast<float>(std::max(1, cfg_.num_train_timesteps));
  const float eff_sigma_min = (cfg_.sigma_min > 0.0f)
      ? cfg_.sigma_min
      : ((cfg_.shift * raw_train_min) / (1.0f + (cfg_.shift - 1.0f) * raw_train_min));
  const float sigma_start = eff_sigma_min + (cfg_.sigma_max - eff_sigma_min) * denoising_strength;

  sigmas_.resize(static_cast<size_t>(num_steps) + 1u);
  timesteps_.resize(static_cast<size_t>(num_steps));

  for (int32_t i = 0; i < num_steps; ++i) {
    const float frac = (num_steps > 1)
        ? (static_cast<float>(i) / static_cast<float>(num_steps - 1))
        : 0.0f;
    const float raw_s = sigma_start * (1.0f - frac) + eff_sigma_min * frac;
    const float shifted_s = (cfg_.shift * raw_s) / (1.0f + (cfg_.shift - 1.0f) * raw_s);
    sigmas_[static_cast<size_t>(i)]    = shifted_s;
    timesteps_[static_cast<size_t>(i)] = shifted_s * static_cast<float>(cfg_.num_train_timesteps);
  }
  sigmas_[static_cast<size_t>(num_steps)] = cfg_.terminal_zero ? 0.0f : eff_sigma_min;
}

void FlowMatchScheduler::step_cpu(
    const float* v_pred,
    const float* sample,
    float* out_sample,
    size_t n,
    int32_t step_idx) const {
  const float dt = dt_at(step_idx);  // sigma_{i+1} - sigma_i < 0
  for (size_t i = 0; i < n; ++i) {
    out_sample[i] = sample[i] + dt * v_pred[i];
  }
}

void FlowMatchScheduler::add_noise_cpu(
    const float* clean,
    const float* noise,
    float* noisy,
    size_t n,
    int32_t step_idx) const {
  const float s = sigma_at(step_idx);
  const float one_minus_s = 1.0f - s;
  for (size_t i = 0; i < n; ++i) {
    noisy[i] = one_minus_s * clean[i] + s * noise[i];
  }
}

}  // namespace vxd
