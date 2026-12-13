#include "vxd/model_format.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <utility>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace vxd {

namespace {

struct ByteSpanView {
  const uint8_t* ptr = nullptr;
  size_t         len = 0;
  const uint8_t* data() const noexcept { return ptr; }
  size_t         size() const noexcept { return len; }
};

bool ends_with(const std::string& s, const std::string& suf) {
  return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

bool starts_with(const std::string& s, const std::string& pre) {
  return s.size() >= pre.size() && s.compare(0, pre.size(), pre) == 0;
}

template <typename T, typename BufT>
bool read_pod(const BufT& buf, size_t& pos, T& out) {
  if (pos + sizeof(T) > buf.size()) return false;
  std::memcpy(&out, buf.data() + pos, sizeof(T));
  pos += sizeof(T);
  return true;
}

template <typename BufT>
bool read_gguf_str(const BufT& buf, size_t& pos, std::string& out) {
  uint64_t len = 0;
  if (!read_pod(buf, pos, len)) return false;
  if (pos + len > buf.size()) return false;
  out.assign(reinterpret_cast<const char*>(buf.data() + pos), static_cast<size_t>(len));
  pos += static_cast<size_t>(len);
  return true;
}

template <typename BufT>
bool skip_gguf_val(const BufT& buf, size_t& pos, uint32_t vtype, std::string* str_out = nullptr) {
  switch (vtype) {
    case 0: case 1: case 7: pos += 1; return pos <= buf.size();
    case 2: case 3:         pos += 2; return pos <= buf.size();
    case 4: case 5: case 6: pos += 4; return pos <= buf.size();
    case 10: case 11: case 12: pos += 8; return pos <= buf.size();
    case 8: {
      std::string tmp;
      if (!read_gguf_str(buf, pos, tmp)) return false;
      if (str_out) *str_out = std::move(tmp);
      return true;
    }
    case 9: {
      uint32_t elem_type = 0;
      uint64_t count = 0;
      if (!read_pod(buf, pos, elem_type) || !read_pod(buf, pos, count)) return false;
      for (uint64_t i = 0; i < count; ++i) {
        if (!skip_gguf_val(buf, pos, elem_type, nullptr)) return false;
      }
      return true;
    }
    default: return false;
  }
}

template <typename T>
void append_pod(std::vector<uint8_t>& out, const T& v) {
  const auto* p = reinterpret_cast<const uint8_t*>(&v);
  out.insert(out.end(), p, p + sizeof(T));
}

void append_gguf_str(std::vector<uint8_t>& out, const std::string& s) {
  append_pod<uint64_t>(out, static_cast<uint64_t>(s.size()));
  out.insert(out.end(), s.begin(), s.end());
}

size_t align_up(size_t v, size_t a) { return (v + a - 1u) & ~(a - 1u); }

}  // namespace

// Hybrid VTQ_T5 quantization policy for Wan 2.1 / 2.2 DiT models (T2V, I2V, TI2V, S2V):
// Quantize ONLY the 98% large 2D Linear matrices inside DiT blocks & AudioInjector Q/K/V/O whose
// input and output dimensions are multiples of 128 (and rows % 8 == 0). Keep all <2% sensitive
// modulation/AdaLN, AdaIN, time/text/audio encoders, norms, biases, patch/head, and 3D-VAE in FP16/FP32!
bool should_quantize_tensor_vtq(const std::string& name, const std::vector<int64_t>& shape) {
  if (shape.size() != 2) return false;
  const int64_t rows = shape[0];
  const int64_t cols = shape[1];
  if (rows < 128 || cols < 128 || (rows % 8) != 0 || (cols % 128) != 0) return false;
  if (!ends_with(name, ".weight")) return false;

  // Exclude sensitive modules explicitly
  if (name.find("modulation") != std::string::npos) return false;
  if (name.find("adain") != std::string::npos) return false;
  if (name.find("time_embedding") != std::string::npos) return false;
  if (name.find("time_projection") != std::string::npos) return false;
  if (name.find("text_embedding") != std::string::npos) return false;
  if (name.find("casual_audio_encoder") != std::string::npos) return false;
  if (name.find("causal_audio_encoder") != std::string::npos) return false;
  if (name.find("frame_packer") != std::string::npos) return false;
  if (name.find("patch_embedding") != std::string::npos) return false;
  if (name.find("cond_encoder") != std::string::npos) return false;
  if (name.find("trainable_cond_mask") != std::string::npos) return false;
  if (starts_with(name, "head.")) return false;
  if (starts_with(name, "vae.")) return false;
  if (name.find("norm") != std::string::npos) return false;

  // Include 40-layer DiT blocks (self_attn.{q,k,v,o}, cross_attn.{q,k,v,o}, ffn.{0,2})
  // and 12-layer audio_injector.injector.*.{q,k,v,o}
  if (starts_with(name, "blocks.") || starts_with(name, "audio_injector.injector.")) {
    return true;
  }
  return false;
}

ShardAxis classify_tp_shard_axis(const std::string& name) {
  if (starts_with(name, "blocks.") || starts_with(name, "audio_injector.injector.")) {
    if (ends_with(name, ".self_attn.q.weight") || ends_with(name, ".self_attn.q.bias") ||
        ends_with(name, ".self_attn.k.weight") || ends_with(name, ".self_attn.k.bias") ||
        ends_with(name, ".self_attn.v.weight") || ends_with(name, ".self_attn.v.bias") ||
        ends_with(name, ".cross_attn.q.weight") || ends_with(name, ".cross_attn.q.bias") ||
        ends_with(name, ".cross_attn.k.weight") || ends_with(name, ".cross_attn.k.bias") ||
        ends_with(name, ".cross_attn.v.weight") || ends_with(name, ".cross_attn.v.bias") ||
        ends_with(name, ".ffn.0.weight") || ends_with(name, ".ffn.0.bias") ||
        (starts_with(name, "audio_injector.injector.") &&
         (ends_with(name, ".q.weight") || ends_with(name, ".q.bias") ||
          ends_with(name, ".k.weight") || ends_with(name, ".k.bias") ||
          ends_with(name, ".v.weight") || ends_with(name, ".v.bias")))) {
      return ShardAxis::RowSplit;
    }
    if (ends_with(name, ".self_attn.o.weight") ||
        ends_with(name, ".cross_attn.o.weight") ||
        ends_with(name, ".ffn.2.weight") ||
        (starts_with(name, "audio_injector.injector.") && ends_with(name, ".o.weight"))) {
      return ShardAxis::ColSplit;
    }
  }
  if (starts_with(name, "audio_injector.injector_adain_layers.") &&
      (ends_with(name, ".linear.weight") || ends_with(name, ".linear.bias"))) {
    return ShardAxis::RowSplit;
  }
  return ShardAxis::Replicated;
}

bool slice_and_prepare_tensor(
    const TensorDesc& desc,
    const uint8_t* src_bytes,
    ShardAxis axis,
    int tp_rank,
    int tp_world,
    bool swizzle_vtq_quadpair,
    std::vector<uint8_t>& dst_bytes,
    std::vector<int64_t>& out_shape) {
  if (!src_bytes || tp_world < 1 || tp_rank < 0 || tp_rank >= tp_world) return false;

  if (tp_world == 1) axis = ShardAxis::Replicated;

  std::vector<uint8_t> canonical_slice;
  const uint8_t* canon_ptr = src_bytes;
  out_shape = desc.shape;

  if (axis == ShardAxis::Replicated) {
    if (!swizzle_vtq_quadpair || !is_vtq_dtype(desc.dtype) || desc.shape.size() != 2) {
      dst_bytes.assign(src_bytes, src_bytes + desc.byte_size);
      return true;
    }
  } else if (axis == ShardAxis::RowSplit) {
    if (desc.shape.empty() || (desc.shape[0] % tp_world) != 0) return false;
    const int64_t full_rows = desc.shape[0];
    const int64_t sub_rows  = full_rows / tp_world;
    const int64_t cols      = desc.shape.size() >= 2 ? desc.shape[1] : 1;
    out_shape[0] = sub_rows;

    const size_t row_b = (desc.shape.size() == 1)
                             ? (desc.byte_size / static_cast<size_t>(full_rows))
                             : dtype_row_bytes(desc.dtype, cols);
    if (row_b == 0) return false;
    const size_t slice_b = static_cast<size_t>(sub_rows) * row_b;
    const size_t off_b   = static_cast<size_t>(tp_rank) * slice_b;

    if (!swizzle_vtq_quadpair || !is_vtq_dtype(desc.dtype) || desc.shape.size() != 2) {
      dst_bytes.assign(src_bytes + off_b, src_bytes + off_b + slice_b);
      return true;
    }
    canonical_slice.assign(src_bytes + off_b, src_bytes + off_b + slice_b);
    canon_ptr = canonical_slice.data();
  } else if (axis == ShardAxis::ColSplit) {
    if (desc.shape.size() != 2) return false;
    const int64_t rows      = desc.shape[0];
    const int64_t full_cols = desc.shape[1];
    if ((full_cols % tp_world) != 0) return false;
    const int64_t sub_cols = full_cols / tp_world;
    if (is_vtq_dtype(desc.dtype) && (sub_cols % 128) != 0) return false;
    out_shape[1] = sub_cols;

    const size_t full_row_b = dtype_row_bytes(desc.dtype, full_cols);
    const size_t sub_row_b  = dtype_row_bytes(desc.dtype, sub_cols);
    if (full_row_b == 0 || sub_row_b == 0) return false;

    canonical_slice.resize(static_cast<size_t>(rows) * sub_row_b);
    const size_t col_off_b = static_cast<size_t>(tp_rank) * sub_row_b;
    for (int64_t r = 0; r < rows; ++r) {
      std::memcpy(
          canonical_slice.data() + static_cast<size_t>(r) * sub_row_b,
          src_bytes + static_cast<size_t>(r) * full_row_b + col_off_b,
          sub_row_b);
    }
    if (!swizzle_vtq_quadpair || !is_vtq_dtype(desc.dtype)) {
      dst_bytes = std::move(canonical_slice);
      return true;
    }
    canon_ptr = canonical_slice.data();
  }

  // Swizzle canonical VTQ Layer-1 128-blocks into Layer-2 [M=8 x K=128] Volta Quadpair Super-Tiles
  const int M  = static_cast<int>(out_shape[0]);
  const int K  = static_cast<int>(out_shape[1]);
  const int nb = K / 128;
  const size_t row_stride = dtype_row_bytes(desc.dtype, K);
  dst_bytes.resize(static_cast<size_t>(M) * row_stride);
  vx::quant::vtq::pack_vtq_matrix_qp(
      static_cast<int>(desc.dtype),
      canon_ptr,
      static_cast<int64_t>(row_stride),
      dst_bytes.data(),
      M,
      nb);
  return true;
}

ModelArchive::~ModelArchive() {
  close();
}

ModelArchive::ModelArchive(ModelArchive&& other) noexcept {
  *this = std::move(other);
}

ModelArchive& ModelArchive::operator=(ModelArchive&& other) noexcept {
  if (this != &other) {
    close();
    mmap_ptr_            = std::exchange(other.mmap_ptr_, nullptr);
    mmap_size_           = std::exchange(other.mmap_size_, 0);
    os_file_h_           = std::exchange(other.os_file_h_, nullptr);
    os_map_h_            = std::exchange(other.os_map_h_, nullptr);
    posix_fd_            = std::exchange(other.posix_fd_, -1);
    file_buf_            = std::move(other.file_buf_);
    tensors_             = std::move(other.tensors_);
    name_to_idx_         = std::move(other.name_to_idx_);
    kv_strings_          = std::move(other.kv_strings_);
    total_payload_bytes_ = std::exchange(other.total_payload_bytes_, 0);
  }
  return *this;
}

void ModelArchive::close() noexcept {
#if defined(_WIN32)
  if (mmap_ptr_) {
    UnmapViewOfFile(mmap_ptr_);
    mmap_ptr_ = nullptr;
  }
  if (os_map_h_) {
    CloseHandle(static_cast<HANDLE>(os_map_h_));
    os_map_h_ = nullptr;
  }
  if (os_file_h_) {
    CloseHandle(static_cast<HANDLE>(os_file_h_));
    os_file_h_ = nullptr;
  }
#else
  if (mmap_ptr_ && mmap_size_ > 0) {
    munmap(const_cast<uint8_t*>(mmap_ptr_), mmap_size_);
  }
  mmap_ptr_ = nullptr;
  if (posix_fd_ >= 0) {
    ::close(posix_fd_);
    posix_fd_ = -1;
  }
#endif
  mmap_size_ = 0;
  file_buf_.clear();
  file_buf_.shrink_to_fit();
}

bool ModelArchive::open(const std::string& path, std::string* err) {
  close();
  tensors_.clear();
  name_to_idx_.clear();
  kv_strings_.clear();
  total_payload_bytes_ = 0;

  bool mapped_ok = false;
#if defined(_WIN32)
  const int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
  std::wstring wpath;
  if (wlen > 0) {
    wpath.resize(static_cast<size_t>(wlen - 1));
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wlen);
  }
  HANDLE hf = wpath.empty()
      ? CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr)
      : CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (hf != INVALID_HANDLE_VALUE) {
    LARGE_INTEGER li{};
    if (GetFileSizeEx(hf, &li) && li.QuadPart > 0) {
      HANDLE hm = CreateFileMappingW(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
      if (hm != nullptr) {
        const void* view = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
        if (view != nullptr) {
          os_file_h_ = hf;
          os_map_h_  = hm;
          mmap_ptr_  = static_cast<const uint8_t*>(view);
          mmap_size_ = static_cast<size_t>(li.QuadPart);
          mapped_ok  = true;
        } else {
          CloseHandle(hm);
          CloseHandle(hf);
        }
      } else {
        CloseHandle(hf);
      }
    } else {
      CloseHandle(hf);
    }
  }
#else
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd >= 0) {
    struct stat st{};
    if (::fstat(fd, &st) == 0 && st.st_size > 0) {
      void* view = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
      if (view != MAP_FAILED) {
        posix_fd_  = fd;
        mmap_ptr_  = static_cast<const uint8_t*>(view);
        mmap_size_ = static_cast<size_t>(st.st_size);
        mapped_ok  = true;
      } else {
        ::close(fd);
      }
    } else {
      ::close(fd);
    }
  }
#endif

  if (!mapped_ok) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
      if (err) *err = "Failed to open model file: " + path;
      return false;
    }
    const auto sz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0, std::ios::beg);
    file_buf_.resize(sz);
    if (sz > 0 && !ifs.read(reinterpret_cast<char*>(file_buf_.data()), static_cast<std::streamsize>(sz))) {
      if (err) *err = "Failed to read model file: " + path;
      return false;
    }
  }

  if (raw_size() >= 4) {
    uint32_t magic = 0;
    std::memcpy(&magic, raw_data(), 4);
    if (magic == kGgufMagic) {
      return parse_gguf(err);
    }
  }
  if (ends_with(path, ".safetensors")) {
    return parse_safetensors(err);
  }
  if (err) *err = "Unrecognized archive format (expected GGUF v3 or .safetensors): " + path;
  return false;
}

bool ModelArchive::parse_gguf(std::string* err) {
  const ByteSpanView view{raw_data(), raw_size()};
  size_t pos = 0;
  uint32_t magic = 0, version = 0;
  uint64_t n_tensors = 0, n_kv = 0;
  if (!read_pod(view, pos, magic) || !read_pod(view, pos, version) ||
      !read_pod(view, pos, n_tensors) || !read_pod(view, pos, n_kv)) {
    if (err) *err = "Truncated GGUF header";
    return false;
  }
  if (version != 2 && version != 3) {
    if (err) *err = "Unsupported GGUF version";
    return false;
  }

  size_t alignment = 32u;
  for (uint64_t i = 0; i < n_kv; ++i) {
    std::string key;
    uint32_t vtype = 0;
    if (!read_gguf_str(view, pos, key) || !read_pod(view, pos, vtype)) {
      if (err) *err = "Malformed GGUF KV entry";
      return false;
    }
    if (key == "general.alignment" && vtype == 4) {
      uint32_t a32 = 32u;
      if (!read_pod(view, pos, a32)) return false;
      alignment = a32;
    } else {
      std::string sval;
      if (!skip_gguf_val(view, pos, vtype, &sval)) {
        if (err) *err = "Unsupported GGUF KV value type";
        return false;
      }
      if (vtype == 8) kv_strings_[key] = std::move(sval);
    }
  }

  tensors_.reserve(static_cast<size_t>(n_tensors));
  std::vector<uint64_t> rel_offsets(static_cast<size_t>(n_tensors), 0);
  for (uint64_t i = 0; i < n_tensors; ++i) {
    TensorDesc td;
    uint32_t n_dims = 0;
    if (!read_gguf_str(view, pos, td.name) || !read_pod(view, pos, n_dims)) {
      if (err) *err = "Malformed GGUF tensor header";
      return false;
    }
    std::vector<uint64_t> ggml_ne(n_dims, 1);
    for (uint32_t d = 0; d < n_dims; ++d) {
      if (!read_pod(view, pos, ggml_ne[d])) return false;
    }
    // GGUF stores dimensions inner-first (ne[0] = cols, ne[1] = rows, ...); reverse to PyTorch row-major order!
    td.shape.resize(n_dims);
    for (uint32_t d = 0; d < n_dims; ++d) {
      td.shape[d] = static_cast<int64_t>(ggml_ne[n_dims - 1 - d]);
    }
    uint32_t dtype_u32 = 0;
    uint64_t rel_off   = 0;
    if (!read_pod(view, pos, dtype_u32) || !read_pod(view, pos, rel_off)) return false;
    td.dtype = static_cast<DType>(static_cast<int32_t>(dtype_u32));
    rel_offsets[static_cast<size_t>(i)] = rel_off;

    if (td.shape.empty()) {
      td.byte_size = 0;
    } else if (td.shape.size() == 1) {
      td.byte_size = dtype_row_bytes(td.dtype, td.shape[0]);
    } else {
      int64_t outer = 1;
      for (size_t d = 0; d + 1 < td.shape.size(); ++d) outer *= td.shape[d];
      td.byte_size = static_cast<size_t>(outer) * dtype_row_bytes(td.dtype, td.shape.back());
    }
    name_to_idx_[td.name] = tensors_.size();
    tensors_.push_back(std::move(td));
  }

  const size_t data_base = align_up(pos, alignment);
  for (size_t i = 0; i < tensors_.size(); ++i) {
    tensors_[i].file_offset = static_cast<uint64_t>(data_base) + rel_offsets[i];
    if (tensors_[i].file_offset + tensors_[i].byte_size > view.size()) {
      if (err) *err = "GGUF tensor payload exceeds file bounds: " + tensors_[i].name;
      return false;
    }
    total_payload_bytes_ += tensors_[i].byte_size;
  }
  return true;
}

// Lightweight self-contained Safetensors parser (handles standard Hugging Face safetensors headers)
bool ModelArchive::parse_safetensors(std::string* err) {
  if (raw_size() < 8) {
    if (err) *err = "Truncated safetensors file";
    return false;
  }
  uint64_t hdr_len = 0;
  std::memcpy(&hdr_len, raw_data(), 8);
  if (8 + hdr_len > raw_size()) {
    if (err) *err = "Invalid safetensors header length";
    return false;
  }
  const std::string hdr(reinterpret_cast<const char*>(raw_data() + 8), static_cast<size_t>(hdr_len));
  const size_t data_base = 8 + static_cast<size_t>(hdr_len);

  // Scan top-level JSON keys: "tensor_name": {"dtype":"BF16","shape":[...],"data_offsets":[s,e]}
  size_t i = 0;
  auto skip_ws = [&]() {
    while (i < hdr.size() && (hdr[i] == ' ' || hdr[i] == '\t' || hdr[i] == '\r' || hdr[i] == '\n')) ++i;
  };
  auto parse_str = [&](std::string& s) -> bool {
    skip_ws();
    if (i >= hdr.size() || hdr[i] != '"') return false;
    ++i;
    s.clear();
    while (i < hdr.size() && hdr[i] != '"') {
      if (hdr[i] == '\\' && i + 1 < hdr.size()) ++i;
      s.push_back(hdr[i++]);
    }
    if (i >= hdr.size()) return false;
    ++i;
    return true;
  };

  skip_ws();
  if (i >= hdr.size() || hdr[i] != '{') return false;
  ++i;
  while (i < hdr.size()) {
    skip_ws();
    if (i < hdr.size() && hdr[i] == '}') break;
    std::string key;
    if (!parse_str(key)) break;
    skip_ws();
    if (i >= hdr.size() || hdr[i] != ':') return false;
    ++i;
    skip_ws();
    if (i >= hdr.size() || hdr[i] != '{') return false;
    int depth = 1;
    const size_t obj_start = ++i;
    while (i < hdr.size() && depth > 0) {
      if (hdr[i] == '"') {
        ++i;
        while (i < hdr.size() && hdr[i] != '"') {
          if (hdr[i] == '\\' && i + 1 < hdr.size()) ++i;
          ++i;
        }
      } else if (hdr[i] == '{') {
        ++depth;
      } else if (hdr[i] == '}') {
        --depth;
      }
      ++i;
    }
    const std::string obj = hdr.substr(obj_start, (i - 1) - obj_start);
    if (key != "__metadata__") {
      TensorDesc td;
      td.name = key;
      const auto dt_pos = obj.find("\"dtype\"");
      if (dt_pos != std::string::npos) {
        const auto q1 = obj.find('"', dt_pos + 7);
        const auto q2 = obj.find('"', q1 + 1);
        const std::string dts = obj.substr(q1 + 1, q2 - q1 - 1);
        if (dts == "F32") td.dtype = DType::F32;
        else if (dts == "F16") td.dtype = DType::F16;
        else if (dts == "BF16") td.dtype = DType::BF16;
      }
      const auto sh_pos = obj.find("\"shape\"");
      if (sh_pos != std::string::npos) {
        const auto b1 = obj.find('[', sh_pos);
        const auto b2 = obj.find(']', b1);
        std::string arr = obj.substr(b1 + 1, b2 - b1 - 1);
        size_t p = 0;
        while (p < arr.size()) {
          while (p < arr.size() && (arr[p] == ' ' || arr[p] == ',')) ++p;
          if (p >= arr.size()) break;
          size_t e = p;
          while (e < arr.size() && arr[e] >= '0' && arr[e] <= '9') ++e;
          if (e > p) td.shape.push_back(std::stoll(arr.substr(p, e - p)));
          p = e;
        }
      }
      const auto off_pos = obj.find("\"data_offsets\"");
      if (off_pos != std::string::npos) {
        const auto b1 = obj.find('[', off_pos);
        const auto cm = obj.find(',', b1);
        const auto b2 = obj.find(']', cm);
        const uint64_t s = std::stoull(obj.substr(b1 + 1, cm - b1 - 1));
        const uint64_t e = std::stoull(obj.substr(cm + 1, b2 - cm - 1));
        td.file_offset = static_cast<uint64_t>(data_base) + s;
        td.byte_size   = static_cast<size_t>(e - s);
      }
      name_to_idx_[td.name] = tensors_.size();
      total_payload_bytes_ += td.byte_size;
      tensors_.push_back(std::move(td));
    }
    skip_ws();
    if (i < hdr.size() && hdr[i] == ',') ++i;
  }
  return true;
}

bool ModelArchive::write_gguf_v3(
    const std::string& path,
    const std::unordered_map<std::string, std::string>& kv_str,
    const std::vector<TensorDesc>& tensors,
    const std::vector<const uint8_t*>& tensor_payloads,
    std::string* err) {
  if (tensors.size() != tensor_payloads.size()) {
    if (err) *err = "Tensor count mismatch in write_gguf_v3";
    return false;
  }

  std::vector<uint8_t> hdr;
  append_pod<uint32_t>(hdr, kGgufMagic);
  append_pod<uint32_t>(hdr, kGgufVersion);
  append_pod<uint64_t>(hdr, static_cast<uint64_t>(tensors.size()));
  append_pod<uint64_t>(hdr, static_cast<uint64_t>(kv_str.size() + 1u));

  // Always record 64-byte alignment for Volta Quadpair Super-Tile compatibility
  append_gguf_str(hdr, "general.alignment");
  append_pod<uint32_t>(hdr, 4u);  // UINT32
  append_pod<uint32_t>(hdr, static_cast<uint32_t>(kGgufAlign));

  for (const auto& [k, v] : kv_str) {
    append_gguf_str(hdr, k);
    append_pod<uint32_t>(hdr, 8u);  // STRING
    append_gguf_str(hdr, v);
  }

  std::vector<uint64_t> rel_offsets(tensors.size(), 0);
  size_t cur_rel = 0;
  for (size_t idx = 0; idx < tensors.size(); ++idx) {
    const auto& td = tensors[idx];
    cur_rel = align_up(cur_rel, kGgufAlign);
    rel_offsets[idx] = static_cast<uint64_t>(cur_rel);
    cur_rel += td.byte_size;

    append_gguf_str(hdr, td.name);
    const uint32_t n_dims = static_cast<uint32_t>(td.shape.size());
    append_pod<uint32_t>(hdr, n_dims);
    // Reverse row-major [rows, cols] -> GGUF inner-first [cols, rows]
    for (uint32_t d = 0; d < n_dims; ++d) {
      append_pod<uint64_t>(hdr, static_cast<uint64_t>(td.shape[n_dims - 1 - d]));
    }
    append_pod<uint32_t>(hdr, static_cast<uint32_t>(static_cast<int32_t>(td.dtype)));
    append_pod<uint64_t>(hdr, rel_offsets[idx]);
  }

  const size_t padded_hdr = align_up(hdr.size(), kGgufAlign);
  hdr.resize(padded_hdr, 0u);

  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  if (!ofs) {
    if (err) *err = "Failed to open output GGUF file: " + path;
    return false;
  }
  ofs.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));

  size_t written_rel = 0;
  const std::vector<uint8_t> zeros(kGgufAlign, 0u);
  for (size_t idx = 0; idx < tensors.size(); ++idx) {
    const size_t target_rel = static_cast<size_t>(rel_offsets[idx]);
    if (target_rel > written_rel) {
      ofs.write(reinterpret_cast<const char*>(zeros.data()),
                static_cast<std::streamsize>(target_rel - written_rel));
      written_rel = target_rel;
    }
    if (tensors[idx].byte_size > 0) {
      ofs.write(reinterpret_cast<const char*>(tensor_payloads[idx]),
                static_cast<std::streamsize>(tensors[idx].byte_size));
      written_rel += tensors[idx].byte_size;
    }
  }
  return ofs.good();
}

const TensorDesc* ModelArchive::find(const std::string& name) const {
  const auto it = name_to_idx_.find(name);
  if (it == name_to_idx_.end()) return nullptr;
  return &tensors_[it->second];
}

const uint8_t* ModelArchive::tensor_data(const TensorDesc& desc) const {
  if (desc.file_offset + desc.byte_size > raw_size()) return nullptr;
  return raw_data() + desc.file_offset;
}

}  // namespace vxd
