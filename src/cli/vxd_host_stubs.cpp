#include "vxd/engine.h"
#include "vxd/kernels.h"

#if !VXD_HAS_CUDA
namespace vxd {

struct WanDiffusionEngine::Impl {};

std::string SystemProbeReport::format_summary() const {
  return "Built with VXD_CUDA=OFF (Host-Only planner/verification build)\n";
}
SystemProbeReport probe_system_gpus() { return SystemProbeReport{}; }
std::vector<KCheckResult> run_gpu_kcheck(int, bool) { return {}; }
std::vector<GemmPerfMetrics> run_gpu_gemm_microbench(int, int, int, int, int) { return {}; }

WanDiffusionEngine::WanDiffusionEngine() = default;
WanDiffusionEngine::~WanDiffusionEngine() = default;

bool WanDiffusionEngine::init_synthetic_benchmark(
    const WanModelConfig&, ParallelMode, DType, const std::vector<int>&, std::string* err) {
  if (err) *err = "Built with VXD_CUDA=OFF";
  return false;
}
bool WanDiffusionEngine::init_from_archive(
    const std::string&, const WanModelConfig&, ParallelMode, const std::vector<int>&, std::string* err) {
  if (err) *err = "Built with VXD_CUDA=OFF";
  return false;
}
bool WanDiffusionEngine::attach_vae_archive(const std::string&, std::string* err) {
  if (err) *err = "Built with VXD_CUDA=OFF";
  return false;
}
bool WanDiffusionEngine::encode_reference_image_rgb24(
    const uint8_t*, int32_t, int32_t, std::vector<float>*, std::string* err) {
  if (err) *err = "Built with VXD_CUDA=OFF";
  return false;
}
int32_t WanDiffusionEngine::resident_gpu_layers() const { return 0; }
int32_t WanDiffusionEngine::streamed_host_layers() const { return 0; }
void WanDiffusionEngine::set_steady_motion_latent(const float*, size_t) {}
bool WanDiffusionEngine::prefill_reference_context(const float*, const float*, int32_t, std::string* err) {
  if (err) *err = "Built with VXD_CUDA=OFF";
  return false;
}
void WanDiffusionEngine::reset_stream_state() {}
bool WanDiffusionEngine::generate_block_into(
    const float*, const float*, uint32_t, uint8_t*, size_t, DiffusionBlockStats*, std::string* err) {
  if (err) *err = "Built with VXD_CUDA=OFF";
  return false;
}
bool WanDiffusionEngine::generate_block(
    const float*, const float*, uint32_t, std::vector<uint8_t>*, DiffusionBlockStats*, std::string* err) {
  if (err) *err = "Built with VXD_CUDA=OFF";
  return false;
}
bool WanDiffusionEngine::copy_last_clean_latent(std::vector<float>*) const { return false; }
size_t WanDiffusionEngine::rgb_frame_bytes_per_block() const { return 0u; }
const WanModelConfig& WanDiffusionEngine::config() const {
  static WanModelConfig c;
  return c;
}
ParallelMode WanDiffusionEngine::parallel_mode() const { return ParallelMode::SingleGPU; }

}  // namespace vxd
#endif
