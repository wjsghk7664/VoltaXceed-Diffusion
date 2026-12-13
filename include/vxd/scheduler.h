#pragma once
// VoltaXceed-Diffusion (vxd) — Flow-Matching Euler & 4-Step DMD / Self-Forcing Discrete Scheduler
// Matches upstream Wan 2.1 / 2.2 FlowMatchScheduler & FlowMatchEulerDiscreteScheduler (shift=3.0 / 5.0).
// SPDX-License-Identifier: Apache-2.0

#include <cstddef>
#include <cstdint>
#include <vector>

namespace vxd {

struct FlowMatchConfig {
  int32_t num_train_timesteps = 1000;
  int32_t num_inference_steps = 4;      // 4-step DMD / Self-Forcing default (configurable to 4..50)
  float   shift               = 3.0f;   // Euler discrete default shift=3.0 (high-res T2V/I2V shift=5.0)
  float   sigma_max           = 1.0f;
  float   sigma_min           = 0.0f;   // Euler discrete terminal sigma = 0.0 (or 0.003/1.002 when extra_one_step=false)
  bool    terminal_zero       = true;   // Ensure final step lands cleanly on x_0 (sigma_next = 0)
};

class FlowMatchScheduler {
 public:
  explicit FlowMatchScheduler(const FlowMatchConfig& cfg = FlowMatchConfig{});

  void set_timesteps(int32_t num_steps, float denoising_strength = 1.0f);

  int32_t num_steps() const { return static_cast<int32_t>(timesteps_.size()); }
  const std::vector<float>& sigmas() const { return sigmas_; }        // size = num_steps + 1 (last is 0.0f)
  const std::vector<float>& timesteps() const { return timesteps_; }  // size = num_steps (in [0, 1000])

  float timestep_at(int32_t step_idx) const { return timesteps_.at(static_cast<size_t>(step_idx)); }
  float sigma_at(int32_t step_idx) const { return sigmas_.at(static_cast<size_t>(step_idx)); }
  float dt_at(int32_t step_idx) const {
    return sigmas_.at(static_cast<size_t>(step_idx + 1)) - sigmas_.at(static_cast<size_t>(step_idx));
  }

  // Host reference Euler update: x_{i+1} = x_i + dt * v_pred, where dt = sigma_{i+1} - sigma_i < 0
  void step_cpu(const float* v_pred, const float* sample, float* out_sample, size_t n, int32_t step_idx) const;

  // Forward noise injection: x_t = (1 - sigma) * x_0 + sigma * noise
  void add_noise_cpu(const float* clean, const float* noise, float* noisy, size_t n, int32_t step_idx) const;

 private:
  FlowMatchConfig cfg_;
  std::vector<float> sigmas_;
  std::vector<float> timesteps_;
};

}  // namespace vxd
