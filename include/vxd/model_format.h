#pragma once
// VoltaXceed-Diffusion (vxd) — Hybrid GGUF v3 (VTQ Band 64..69 + FP16/FP32) & Safetensors Model Container
// Supports zero-reencoding TP-4 row/column slicing and O(1) load-time [8x128] Volta Quadpair swizzling.
// SPDX-License-Identifier: Apache-2.0

#include <cstddef>
#include <cstdint>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

#include "vxd/types.h"

namespace vxd {

template <typename T>
struct Aligned64Allocator {
  using value_type = T;
  Aligned64Allocator() noexcept = default;
  template <typename U>
  constexpr Aligned64Allocator(const Aligned64Allocator<U>&) noexcept {}

  T* allocate(size_t n) {
    if (n == 0) return nullptr;
    return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t{64}));
  }
  void deallocate(T* p, size_t) noexcept {
    ::operator delete(p, std::align_val_t{64});
  }
  template <typename U>
  bool operator==(const Aligned64Allocator<U>&) const noexcept { return true; }
  template <typename U>
  bool operator!=(const Aligned64Allocator<U>&) const noexcept { return false; }
};

inline constexpr uint32_t kGgufMagic   = 0x46554747u;  // "GGUF" little-endian
inline constexpr uint32_t kGgufVersion = 3u;
inline constexpr size_t   kGgufAlign   = 64u;          // 64-byte alignment for Volta Quadpair supertiles

struct TensorDesc {
  std::string name;
  DType dtype = DType::F16;
  std::vector<int64_t> shape;  // [out_features, in_features] in row-major order (PyTorch convention)
  uint64_t file_offset = 0;    // Absolute byte offset in mapped/loaded file
  size_t byte_size     = 0;

  int64_t numel() const {
    if (shape.empty()) return 0;
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return n;
  }

  int64_t rows() const { return shape.size() >= 2 ? shape[0] : (shape.size() == 1 ? 1 : 0); }
  int64_t cols() const { return shape.size() >= 2 ? shape.back() : (shape.size() == 1 ? shape[0] : 0); }
};

enum class ShardAxis : int {
  Replicated = 0,  // Replicated across all GPUs (norms, AdaLN modulations, TPP-4 full model)
  RowSplit   = 1,  // Split output rows [rows/tp, cols] across TP ranks (Q, K, V, FFN.0 up-proj)
  ColSplit   = 2,  // Split input cols [rows, cols/tp] across TP ranks (SelfAttn.O, CrossAttn.O, FFN.2 down-proj)
};

// Classifies any Wan 2.1 / 2.2 DiT tensor for Hybrid VTQ_T5 quantization:
//   - Large 128-aligned DiT & sequence-injector Linear weights (98% of bytes) -> VTQ_T5 (5.125 bpw)
//   - Sensitive <2% tensors (AdaLN modulation, AdaIN, time/text/cond embeddings, norms, patch/head, 3D-VAE) -> FP16 / FP32
bool should_quantize_tensor_vtq(const std::string& name, const std::vector<int64_t>& shape);

// Determines TP-2 / TP-4 sharding rule for a Wan-14B tensor
ShardAxis classify_tp_shard_axis(const std::string& name);

// Slice a canonical GGUF tensor (F32, F16, BF16, Q8_0, or VTQ_T2..T5 Layer-1 row-independent 128-blocks)
// for TP rank `tp_rank` out of `tp_world` with ZERO re-encoding, and optionally swizzle VTQ rows into
// Volta [M=8 x K=128] Quadpair Super-Tiles (`Layer 2`).
bool slice_and_prepare_tensor(
    const TensorDesc& desc,
    const uint8_t* src_bytes,
    ShardAxis axis,
    int tp_rank,
    int tp_world,
    bool swizzle_vtq_quadpair,
    std::vector<uint8_t>& dst_bytes,
    std::vector<int64_t>& out_shape);

class ModelArchive {
 public:
  ModelArchive() = default;
  ~ModelArchive();
  ModelArchive(const ModelArchive&) = delete;
  ModelArchive& operator=(const ModelArchive&) = delete;
  ModelArchive(ModelArchive&& other) noexcept;
  ModelArchive& operator=(ModelArchive&& other) noexcept;

  // Load either a Hybrid GGUF v3 file (.gguf) or a single-file Safetensors archive (.safetensors)
  // via zero-copy OS memory mapping (Win32 MapViewOfFile / POSIX mmap) with fallback buffer.
  bool open(const std::string& path, std::string* err = nullptr);
  void close() noexcept;

  // Write a minimal valid Hybrid GGUF v3 archive (used by tests & native quantization utilities)
  static bool write_gguf_v3(
      const std::string& path,
      const std::unordered_map<std::string, std::string>& kv_str,
      const std::vector<TensorDesc>& tensors,
      const std::vector<const uint8_t*>& tensor_payloads,
      std::string* err = nullptr);

  const std::vector<TensorDesc>& tensors() const { return tensors_; }
  const TensorDesc* find(const std::string& name) const;
  const uint8_t* tensor_data(const TensorDesc& desc) const;
  const std::unordered_map<std::string, std::string>& metadata_strings() const { return kv_strings_; }
  size_t total_payload_bytes() const { return total_payload_bytes_; }

 private:
  bool parse_gguf(std::string* err);
  bool parse_safetensors(std::string* err);
  const uint8_t* raw_data() const noexcept { return mmap_ptr_ ? mmap_ptr_ : file_buf_.data(); }
  size_t raw_size() const noexcept { return mmap_ptr_ ? mmap_size_ : file_buf_.size(); }

  const uint8_t* mmap_ptr_  = nullptr;
  size_t         mmap_size_ = 0;
  void*          os_file_h_ = nullptr;
  void*          os_map_h_  = nullptr;
  int            posix_fd_  = -1;

  std::vector<uint8_t, Aligned64Allocator<uint8_t>> file_buf_;
  std::vector<TensorDesc> tensors_;
  std::unordered_map<std::string, size_t> name_to_idx_;
  std::unordered_map<std::string, std::string> kv_strings_;
  size_t total_payload_bytes_ = 0;
};

}  // namespace vxd
