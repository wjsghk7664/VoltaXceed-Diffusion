#include "vxd/kernels.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace vxd::ref {

namespace {

float bf16_to_f32_host(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

void dequant_vtq_block_dispatch(DType dt, const uint8_t* blk, float out128[128]) {
  switch (dt) {
    case DType::VTQ_T2:   vx::quant::vtq::dequant_block_vtq_t2(blk, out128); break;
    case DType::VTQ_T2P5: vx::quant::vtq::dequant_block_vtq_t2p5(blk, out128); break;
    case DType::VTQ_T3:   vx::quant::vtq::dequant_block_vtq_t3(blk, out128); break;
    case DType::VTQ_T3P5: vx::quant::vtq::dequant_block_vtq_t3p5(blk, out128); break;
    case DType::VTQ_T4:   vx::quant::vtq::dequant_block_vtq_t4(blk, out128); break;
    case DType::VTQ_T5:   vx::quant::vtq::dequant_block_vtq_t5(blk, out128); break;
    default:
      std::fill(out128, out128 + 128, 0.0f);
      break;
  }
}

}  // namespace

void linear_f32_ref(
    const float* x,
    const uint8_t* w_bytes,
    DType w_dtype,
    bool w_is_qp_swizzled,
    const float* bias,
    float* y,
    int M, int N, int K) {
  std::vector<float> w_row(static_cast<size_t>(K), 0.0f);
  const size_t row_b = dtype_row_bytes(w_dtype, K);
  std::vector<uint8_t> canon_row(row_b, 0u);

  for (int n = 0; n < N; ++n) {
    if (w_dtype == DType::F32) {
      std::memcpy(w_row.data(), w_bytes + static_cast<size_t>(n) * row_b, row_b);
    } else if (w_dtype == DType::F16) {
      const auto* hp = reinterpret_cast<const uint16_t*>(w_bytes + static_cast<size_t>(n) * row_b);
      for (int k = 0; k < K; ++k) w_row[static_cast<size_t>(k)] = vx::quant::vtq::f16_to_f32(hp[k]);
    } else if (w_dtype == DType::BF16) {
      const auto* bp = reinterpret_cast<const uint16_t*>(w_bytes + static_cast<size_t>(n) * row_b);
      for (int k = 0; k < K; ++k) w_row[static_cast<size_t>(k)] = bf16_to_f32_host(bp[k]);
    } else if (is_vtq_dtype(w_dtype)) {
      const int nb = K / 128;
      const int bb = vx::quant::vtq::block_bytes(static_cast<int>(w_dtype));
      const uint8_t* rptr = nullptr;
      if (w_is_qp_swizzled) {
        vx::quant::vtq::unpack_vtq_row_qp(static_cast<int>(w_dtype), w_bytes, N, nb, n, canon_row.data());
        rptr = canon_row.data();
      } else {
        rptr = w_bytes + static_cast<size_t>(n) * row_b;
      }
      for (int b = 0; b < nb; ++b) {
        dequant_vtq_block_dispatch(w_dtype, rptr + static_cast<size_t>(b * bb), w_row.data() + b * 128);
      }
    }

    const float bval = bias ? bias[n] : 0.0f;
    for (int m = 0; m < M; ++m) {
      double acc = 0.0;
      const float* xm = x + static_cast<size_t>(m) * static_cast<size_t>(K);
      for (int k = 0; k < K; ++k) {
        acc += static_cast<double>(xm[k]) * static_cast<double>(w_row[static_cast<size_t>(k)]);
      }
      y[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n)] =
          static_cast<float>(acc) + bval;
    }
  }
}

void rmsnorm_f32_ref(const float* x, const float* weight, float* y, int rows, int dim, float eps) {
  for (int r = 0; r < rows; ++r) {
    const float* xr = x + static_cast<size_t>(r) * static_cast<size_t>(dim);
    float* yr       = y + static_cast<size_t>(r) * static_cast<size_t>(dim);
    double ss = 0.0;
    for (int i = 0; i < dim; ++i) ss += static_cast<double>(xr[i]) * static_cast<double>(xr[i]);
    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(dim)) + eps);
    for (int i = 0; i < dim; ++i) {
      yr[i] = xr[i] * inv_rms * (weight ? weight[i] : 1.0f);
    }
  }
}

void layernorm_adaln_f32_ref(
    const float* x,
    const float* ln_weight,
    const float* ln_bias,
    const float* shift,
    const float* scale,
    float* y,
    int num_frames, int frame_seqlen, int dim, float eps) {
  const int total_rows = num_frames * frame_seqlen;
  for (int r = 0; r < total_rows; ++r) {
    const int f = r / frame_seqlen;
    const float* xr = x + static_cast<size_t>(r) * static_cast<size_t>(dim);
    float* yr       = y + static_cast<size_t>(r) * static_cast<size_t>(dim);

    double sum = 0.0;
    for (int i = 0; i < dim; ++i) sum += static_cast<double>(xr[i]);
    const double mean = sum / static_cast<double>(dim);

    double var = 0.0;
    for (int i = 0; i < dim; ++i) {
      const double diff = static_cast<double>(xr[i]) - mean;
      var += diff * diff;
    }
    const float inv_std = 1.0f / std::sqrt(static_cast<float>(var / static_cast<double>(dim)) + eps);
    const float* sh_f = shift ? (shift + static_cast<size_t>(f) * static_cast<size_t>(dim)) : nullptr;
    const float* sc_f = scale ? (scale + static_cast<size_t>(f) * static_cast<size_t>(dim)) : nullptr;

    for (int i = 0; i < dim; ++i) {
      float norm_v = static_cast<float>(static_cast<double>(xr[i]) - mean) * inv_std;
      if (ln_weight) norm_v *= ln_weight[i];
      if (ln_bias)   norm_v += ln_bias[i];
      const float sc = sc_f ? sc_f[i] : 0.0f;
      const float sh = sh_f ? sh_f[i] : 0.0f;
      yr[i] = norm_v * (1.0f + sc) + sh;
    }
  }
}

void rope_3d_f32_ref(
    const float* q_or_k_in,
    float* q_or_k_out,
    int num_frames, int patch_h, int patch_w,
    int num_heads, int head_dim,
    int t_offset, float theta) {
  // Exact Wan 3D RoPE partition: d_h = 2 * (head_dim / 6), d_w = 2 * (head_dim / 6), d_t = head_dim - d_h - d_w
  // For head_dim = 128: head_dim / 6 = 21 -> d_h = 42, d_w = 42, d_t = 44 (22 + 21 + 21 complex pairs = 64 pairs!)
  const int d_hw = 2 * (head_dim / 6);
  const int d_t  = head_dim - 2 * d_hw;

  auto apply_axis = [&](const float* src, float* dst, int axis_dim, int coord) {
    const int pairs = axis_dim / 2;
    for (int p = 0; p < pairs; ++p) {
      const double exponent = static_cast<double>(2 * p) / static_cast<double>(axis_dim);
      const double freq     = 1.0 / std::pow(static_cast<double>(theta), exponent);
      const double angle    = static_cast<double>(coord) * freq;
      const float c = static_cast<float>(std::cos(angle));
      const float s = static_cast<float>(std::sin(angle));
      const float x0 = src[2 * p];
      const float x1 = src[2 * p + 1];
      dst[2 * p]     = x0 * c - x1 * s;
      dst[2 * p + 1] = x0 * s + x1 * c;
    }
  };

  for (int f = 0; f < num_frames; ++f) {
    for (int h = 0; h < patch_h; ++h) {
      for (int w = 0; w < patch_w; ++w) {
        const int tok = (f * patch_h + h) * patch_w + w;
        for (int hd = 0; hd < num_heads; ++hd) {
          const size_t base = (static_cast<size_t>(tok) * static_cast<size_t>(num_heads) +
                               static_cast<size_t>(hd)) * static_cast<size_t>(head_dim);
          apply_axis(q_or_k_in + base,                q_or_k_out + base,                d_t,  t_offset + f);
          apply_axis(q_or_k_in + base + d_t,          q_or_k_out + base + d_t,          d_hw, h);
          apply_axis(q_or_k_in + base + d_t + d_hw,   q_or_k_out + base + d_t + d_hw,   d_hw, w);
        }
      }
    }
  }
}

void dual_segment_attention_f32_ref(
    const float* q,
    const float* sink_k,
    const float* sink_v,
    int Lsink,
    const float* ring_k,
    const float* ring_v,
    int ring_valid,
    float* out,
    int Lq, int H, int D) {
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  const int total_kv = Lsink + ring_valid;
  std::vector<float> scores(static_cast<size_t>(total_kv), 0.0f);

  for (int qi = 0; qi < Lq; ++qi) {
    for (int h = 0; h < H; ++h) {
      const float* q_vec = q + (static_cast<size_t>(qi) * static_cast<size_t>(H) + static_cast<size_t>(h)) * static_cast<size_t>(D);
      float max_s = -1e30f;

      for (int ki = 0; ki < Lsink; ++ki) {
        const float* k_vec = sink_k + (static_cast<size_t>(ki) * static_cast<size_t>(H) + static_cast<size_t>(h)) * static_cast<size_t>(D);
        double dot = 0.0;
        for (int d = 0; d < D; ++d) dot += static_cast<double>(q_vec[d]) * static_cast<double>(k_vec[d]);
        const float s = static_cast<float>(dot) * scale;
        scores[static_cast<size_t>(ki)] = s;
        max_s = std::max(max_s, s);
      }

      for (int ki = 0; ki < ring_valid; ++ki) {
        const float* k_vec = ring_k + (static_cast<size_t>(ki) * static_cast<size_t>(H) + static_cast<size_t>(h)) * static_cast<size_t>(D);
        double dot = 0.0;
        for (int d = 0; d < D; ++d) dot += static_cast<double>(q_vec[d]) * static_cast<double>(k_vec[d]);
        const float s = static_cast<float>(dot) * scale;
        scores[static_cast<size_t>(Lsink + ki)] = s;
        max_s = std::max(max_s, s);
      }

      double sum_exp = 0.0;
      for (int ki = 0; ki < total_kv; ++ki) {
        const float e = std::exp(scores[static_cast<size_t>(ki)] - max_s);
        scores[static_cast<size_t>(ki)] = e;
        sum_exp += static_cast<double>(e);
      }
      const float inv_sum = 1.0f / static_cast<float>(sum_exp);

      float* o_vec = out + (static_cast<size_t>(qi) * static_cast<size_t>(H) + static_cast<size_t>(h)) * static_cast<size_t>(D);
      for (int d = 0; d < D; ++d) {
        double acc = 0.0;
        for (int ki = 0; ki < Lsink; ++ki) {
          const float* v_vec = sink_v + (static_cast<size_t>(ki) * static_cast<size_t>(H) + static_cast<size_t>(h)) * static_cast<size_t>(D);
          acc += static_cast<double>(scores[static_cast<size_t>(ki)] * inv_sum) * static_cast<double>(v_vec[d]);
        }
        for (int ki = 0; ki < ring_valid; ++ki) {
          const float* v_vec = ring_v + (static_cast<size_t>(ki) * static_cast<size_t>(H) + static_cast<size_t>(h)) * static_cast<size_t>(D);
          acc += static_cast<double>(scores[static_cast<size_t>(Lsink + ki)] * inv_sum) * static_cast<double>(v_vec[d]);
        }
        o_vec[d] = static_cast<float>(acc);
      }
    }
  }
}

void causal_conv3d_f32_ref(
    const float* x,
    const float* cache_t,
    const float* weight,
    const float* bias,
    float* y,
    int C_in, int C_out,
    int T, int H, int W,
    int kt, int kh, int kw,
    int stride_t, int stride_h, int stride_w,
    int pad_t_causal, int pad_h, int pad_w,
    int T_cache) {
  // Upstream Wan2.1 CausalConv3d semantics:
  // Total causal left temporal padding is `pad_t_causal` (= 2 * padding[0]).
  // If `cache_t` provides `actual_cache` frames (up to pad_t_causal), prepend `cache_t` and pad remaining
  // `zero_pad_t = max(0, pad_t_causal - actual_cache)` zeros on the left; right temporal pad is ALWAYS 0!
  const int actual_cache = (cache_t && T_cache > 0) ? std::min(T_cache, pad_t_causal) : 0;
  const int zero_pad_t   = std::max(0, pad_t_causal - actual_cache);
  const int T_ext        = zero_pad_t + actual_cache + T;

  const int T_out = (T_ext - kt) / stride_t + 1;
  const int H_out = (H + 2 * pad_h - kh) / stride_h + 1;
  const int W_out = (W + 2 * pad_w - kw) / stride_w + 1;

  auto sample_in = [&](int ic, int te, int he, int we) -> float {
    if (he < 0 || he >= H || we < 0 || we >= W) return 0.0f;
    if (te < zero_pad_t) return 0.0f;
    const int t_rel = te - zero_pad_t;
    if (t_rel < actual_cache) {
      // Take the last `actual_cache` frames of `cache_t`
      const int tc = (T_cache - actual_cache) + t_rel;
      return cache_t[((static_cast<size_t>(ic) * T_cache + tc) * H + he) * W + we];
    }
    const int tx = t_rel - actual_cache;
    return x[((static_cast<size_t>(ic) * T + tx) * H + he) * W + we];
  };

  for (int oc = 0; oc < C_out; ++oc) {
    const float bval = bias ? bias[oc] : 0.0f;
    for (int to = 0; to < T_out; ++to) {
      for (int ho = 0; ho < H_out; ++ho) {
        for (int wo = 0; wo < W_out; ++wo) {
          double acc = 0.0;
          for (int ic = 0; ic < C_in; ++ic) {
            for (int dt = 0; dt < kt; ++dt) {
              const int te = to * stride_t + dt;
              for (int dh = 0; dh < kh; ++dh) {
                const int he = ho * stride_h - pad_h + dh;
                for (int dw = 0; dw < kw; ++dw) {
                  const int we = wo * stride_w - pad_w + dw;
                  const float xv = sample_in(ic, te, he, we);
                  const size_t w_idx = ((((static_cast<size_t>(oc) * C_in + ic) * kt + dt) * kh + dh) * kw + dw);
                  acc += static_cast<double>(xv) * static_cast<double>(weight[w_idx]);
                }
              }
            }
          }
          y[((static_cast<size_t>(oc) * T_out + to) * H_out + ho) * W_out + wo] =
              static_cast<float>(acc) + bval;
        }
      }
    }
  }
}

}  // namespace vxd::ref
