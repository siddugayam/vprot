#pragma once

#include "hip_compat.hpp"
#include "wave_ops.hpp"

#include <cmath>
#include <cstdint>

namespace vprot {
namespace mosaic {
namespace hip_k {

// ============================================================================
// vprot-mosaic HIP Kernels (AF3-lineage Boltz-2 / OpenFold3 / Protenix-2)
// Strict IEEE FP32 deterministic compute:
//   - ZERO floating-point atomics!
//   - ZERO warpSize == 32 assumptions (wave64 CDNA & wave32 RDNA safe)!
// ============================================================================

__device__ __forceinline__ float m_sigmoid(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float m_gelu(float x) {
  return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

__device__ __forceinline__ float m_gelu_grad(float x) {
  constexpr float kInvSqrt2 = 0.70710678118654752440f;
  constexpr float kInvSqrt2Pi = 0.39894228040143267794f;
  return 0.5f * (1.0f + erff(x * kInvSqrt2)) + x * kInvSqrt2Pi * expf(-0.5f * x * x);
}

__device__ __forceinline__ int m_bond_type_row(int code) {
  return (code > 0 && code < 6) ? (code + 1) : 0;
}

__device__ __forceinline__ int m_plane_of(int c, int C2, int inter) {
  return inter ? ((c & 1) * (C2 / 2) + (c >> 1)) : c;
}

__device__ __forceinline__ int m_clamp_i(int v, int lo, int hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

__device__ __forceinline__ float m_clamp_f(float v, float lo, float hi) {
  return fminf(fmaxf(v, lo), hi);
}

// ============================================================================
// Basic Elementwise Kernels
// ============================================================================

__global__ void mosaic_add_f32(float* __restrict__ y, const float* __restrict__ x, size_t n) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid < n) y[tid] += x[tid];
}

__global__ void mosaic_add_const_f32(float* __restrict__ y, float a, size_t n) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid < n) y[tid] += a;
}

__global__ void mosaic_scale_f32(float* __restrict__ x, float a, size_t n) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid < n) x[tid] *= a;
}

__global__ void mosaic_fill_f32(float* __restrict__ x, float a, size_t n) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid < n) x[tid] = a;
}

__global__ void mosaic_mul_f32(float* __restrict__ y, const float* __restrict__ a,
                               const float* __restrict__ b, size_t n) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid < n) y[tid] = a[tid] * b[tid];
}

__global__ void mosaic_sigmoid_f32(float* __restrict__ x, size_t n) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid < n) x[tid] = m_sigmoid(x[tid]);
}

__global__ void mosaic_relu_f32(float* __restrict__ y, const float* __restrict__ x, size_t n) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid < n) y[tid] = fmaxf(x[tid], 0.0f);
}

__global__ void mosaic_gelu_f32(float* __restrict__ y, const float* __restrict__ x, size_t n) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid < n) y[tid] = m_gelu(x[tid]);
}

__global__ void mosaic_gelu_bwd_f32(float* __restrict__ dy, const float* __restrict__ x, size_t n) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid < n) dy[tid] *= m_gelu_grad(x[tid]);
}

__global__ void mosaic_clamp_f32(const float* __restrict__ x, float* __restrict__ y, float lim, size_t n) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid < n) y[tid] = m_clamp_f(x[tid], -lim, lim);
}

__global__ void mosaic_clamp_bwd_f32(const float* __restrict__ x, float* __restrict__ d, float lim, size_t n) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid < n) {
    if (x[tid] > lim || x[tid] < -lim) d[tid] = 0.0f;
  }
}

__global__ void mosaic_cast_f32_to_f16_clamped(const float* __restrict__ src,
                                               __half* __restrict__ dst, size_t n) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid < n) {
    dst[tid] = __float2half_rn(m_clamp_f(src[tid], -65504.0f, 65504.0f));
  }
}

__global__ void mosaic_bias_add_f32(float* __restrict__ y, const float* __restrict__ b,
                                    size_t rows, int C) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = rows * static_cast<size_t>(C);
  if (tid < total) y[tid] += b[tid % static_cast<size_t>(C)];
}

__global__ void mosaic_row_mask_f32(float* __restrict__ x, const float* __restrict__ mask,
                                    size_t rows, int C) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = rows * static_cast<size_t>(C);
  if (tid < total) x[tid] *= mask[tid / static_cast<size_t>(C)];
}

__global__ void mosaic_gate_bwd_f32(const float* __restrict__ dy, const float* __restrict__ a,
                                    const float* __restrict__ sig, float* __restrict__ da,
                                    float* __restrict__ dpre, size_t n) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid < n) {
    float g = dy[tid];
    float s = sig[tid];
    da[tid] = g * s;
    dpre[tid] = g * a[tid] * s * (1.0f - s);
  }
}

// ============================================================================
// LayerNorm Forward & Frozen-Weight Backward (1 wave per row, wave64/wave32 safe)
// ============================================================================

__global__ void mosaic_ln_fwd_f32(const float* __restrict__ x,
                                  const float* __restrict__ g,
                                  const float* __restrict__ b,
                                  float* __restrict__ y,
                                  float* __restrict__ mean_out,
                                  float* __restrict__ rstd_out,
                                  size_t rows, int C, float eps, uint32_t flags) {
  const int lane = vprot_lane_id();
  const int wid = vprot_warp_id();
  const int nwarps = vprot_num_warps();
  const size_t r = static_cast<size_t>(blockIdx.x) * nwarps + wid;
  if (r >= rows) return;

  const float* xr = x + r * static_cast<size_t>(C);
  float* yr = y + r * static_cast<size_t>(C);

  float s = 0.0f;
  for (int c = lane; c < C; c += warpSize) s += xr[c];
  float mu = vprot_warp_allreduce_sum(s) / static_cast<float>(C);

  float v = 0.0f;
  for (int c = lane; c < C; c += warpSize) {
    float d = xr[c] - mu;
    v += d * d;
  }
  float rs = rsqrtf(vprot_warp_allreduce_sum(v) / static_cast<float>(C) + eps);

  const bool has_g = (flags & 1u) != 0;
  const bool has_b = (flags & 2u) != 0;
  for (int c = lane; c < C; c += warpSize) {
    float val = (xr[c] - mu) * rs;
    if (has_g) val *= g[c];
    if (has_b) val += b[c];
    yr[c] = val;
  }
  if (lane == 0) {
    mean_out[r] = mu;
    rstd_out[r] = rs;
  }
}

__global__ void mosaic_ln_bwd_f32(const float* __restrict__ x,
                                  const float* __restrict__ dy,
                                  const float* __restrict__ g,
                                  const float* __restrict__ mean_in,
                                  const float* __restrict__ rstd_in,
                                  float* __restrict__ dx,
                                  size_t rows, int C, uint32_t flags) {
  const int lane = vprot_lane_id();
  const int wid = vprot_warp_id();
  const int nwarps = vprot_num_warps();
  const size_t r = static_cast<size_t>(blockIdx.x) * nwarps + wid;
  if (r >= rows) return;

  const float* xr = x + r * static_cast<size_t>(C);
  const float* dr = dy + r * static_cast<size_t>(C);
  float* dxr = dx + r * static_cast<size_t>(C);

  const float mu = mean_in[r];
  const float rs = rstd_in[r];
  const bool has_g = (flags & 1u) != 0;
  const bool acc = (flags & 4u) != 0;

  float s1 = 0.0f, s2 = 0.0f;
  for (int c = lane; c < C; c += warpSize) {
    float xh = (xr[c] - mu) * rs;
    float dh = dr[c] * (has_g ? g[c] : 1.0f);
    s1 += dh;
    s2 += dh * xh;
  }
  s1 = vprot_warp_allreduce_sum(s1) / static_cast<float>(C);
  s2 = vprot_warp_allreduce_sum(s2) / static_cast<float>(C);

  for (int c = lane; c < C; c += warpSize) {
    float xh = (xr[c] - mu) * rs;
    float dh = dr[c] * (has_g ? g[c] : 1.0f);
    float val = rs * (dh - s1 - xh * s2);
    dxr[c] = acc ? (dxr[c] + val) : val;
  }
}

// ============================================================================
// SwiGLU Forward & Backward
// ============================================================================

__global__ void mosaic_swiglu_fwd_f32(const float* __restrict__ wide,
                                      const float* __restrict__ up,
                                      float* __restrict__ out,
                                      size_t rows, int F, int has_up) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = rows * static_cast<size_t>(F);
  if (tid >= total) return;
  size_t r = tid / static_cast<size_t>(F);
  size_t f = tid % static_cast<size_t>(F);
  float a = wide[r * (2 * static_cast<size_t>(F)) + f];
  float b = wide[r * (2 * static_cast<size_t>(F)) + static_cast<size_t>(F) + f];
  float u = has_up ? up[tid] : 1.0f;
  out[tid] = (a * m_sigmoid(a)) * b * u;
}

__global__ void mosaic_swiglu_bwd_f32(const float* __restrict__ wide,
                                      const float* __restrict__ dg,
                                      float* __restrict__ dwide,
                                      size_t rows, int F) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = rows * static_cast<size_t>(F);
  if (tid >= total) return;
  size_t r = tid / static_cast<size_t>(F);
  size_t f = tid % static_cast<size_t>(F);
  float a = wide[r * (2 * static_cast<size_t>(F)) + f];
  float b = wide[r * (2 * static_cast<size_t>(F)) + static_cast<size_t>(F) + f];
  float s = m_sigmoid(a);
  float d = dg[tid];
  dwide[r * (2 * static_cast<size_t>(F)) + f] = d * b * (s + a * s * (1.0f - s));
  dwide[r * (2 * static_cast<size_t>(F)) + static_cast<size_t>(F) + f] = d * a * s;
}

// ============================================================================
// Swap01 ([A, B, C] -> [B, A, C], optional accumulate)
// ============================================================================

__global__ void mosaic_swap01_f32(const float* __restrict__ src, float* __restrict__ dst,
                                  int A, int B, int C, int acc) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(A) * B * C;
  if (tid >= total) return;
  size_t c = tid % static_cast<size_t>(C);
  size_t ab = tid / static_cast<size_t>(C);
  size_t a = ab / static_cast<size_t>(B);
  size_t b = ab % static_cast<size_t>(B);
  size_t dst_idx = (b * static_cast<size_t>(A) + a) * static_cast<size_t>(C) + c;
  if (acc) dst[dst_idx] += src[tid];
  else dst[dst_idx] = src[tid];
}

// ============================================================================
// TriMul Channel Split / Merge / Gate Backward (AF3 interleaved)
// ============================================================================

__global__ void mosaic_trimul_chan_f32(const float* __restrict__ x,
                                       const float* __restrict__ y,
                                       float* __restrict__ out,
                                       size_t rows, int C2, int inter, int mode) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = rows * static_cast<size_t>(C2);
  if (tid >= total) return;
  size_t r = tid / static_cast<size_t>(C2);
  int c = static_cast<int>(tid % static_cast<size_t>(C2));
  int plane = m_plane_of(c, C2, inter);
  size_t cm_idx = static_cast<size_t>(plane) * rows + r;
  if (mode == 1) {
    out[tid] = x[cm_idx];
  } else if (mode == 2) {
    out[cm_idx] = x[tid] * y[tid];
  } else {
    out[cm_idx] = x[tid];
  }
}

__global__ void mosaic_trimul_merge_gate_bwd_f32(const float* __restrict__ dab,
                                                 const float* __restrict__ proj,
                                                 const float* __restrict__ gate,
                                                 const float* __restrict__ mask,
                                                 float* __restrict__ dproj,
                                                 float* __restrict__ dgp,
                                                 size_t rows, int C2, int inter, int has_mask) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = rows * static_cast<size_t>(C2);
  if (tid >= total) return;
  size_t r = tid / static_cast<size_t>(C2);
  int c = static_cast<int>(tid % static_cast<size_t>(C2));
  int plane = m_plane_of(c, C2, inter);
  float d = dab[static_cast<size_t>(plane) * rows + r];
  float sg = gate[tid];
  float m = has_mask ? mask[r] : 1.0f;
  dproj[tid] = d * sg * m;
  dgp[tid] = d * proj[tid] * sg * (1.0f - sg);
}

// ============================================================================
// GridAttn / SingleAttn Bias Transpose & Zero-Atomic SDPA Forward/Backward
// ============================================================================

__global__ void mosaic_grid_bias_f32(float* __restrict__ raw, float* __restrict__ nb,
                                     int n, int H, int swap, int back) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t nn = static_cast<size_t>(n) * n;
  size_t total = nn * static_cast<size_t>(H);
  if (tid >= total) return;
  size_t h = tid / nn;
  size_t ij = tid % nn;
  size_t i = ij / static_cast<size_t>(n);
  size_t j = ij % static_cast<size_t>(n);
  size_t src = swap ? (j * static_cast<size_t>(n) + i) : ij;
  if (back) {
    raw[src * static_cast<size_t>(H) + h] = nb[tid];
  } else {
    nb[tid] = raw[src * static_cast<size_t>(H) + h];
  }
}

struct SdpaParams {
  uint32_t B;
  uint32_t H;
  uint32_t Q;
  uint32_t K;
  uint32_t D;
  float scale;
  uint32_t bias0_b_stride;
  uint32_t bias0_h_stride;
  uint32_t has_bias0;
  uint32_t has_bias1;
  uint32_t has_key_mask;
  uint32_t key_mask_b_stride;
};

// One wavefront (wave64 on CDNA, wave32 on RDNA) per (b, h, q). Exact 2-pass FP32 softmax.
// Supports D <= 128 on wave32 and D <= 256 on wave64.
__global__ void mosaic_sdpa_fwd_f32(const float* __restrict__ Q_buf,
                                    const float* __restrict__ K_buf,
                                    const float* __restrict__ V_buf,
                                    const float* __restrict__ bias0,
                                    const float* __restrict__ bias1,
                                    const float* __restrict__ key_mask,
                                    float* __restrict__ O_buf,
                                    float* __restrict__ lse_buf,
                                    SdpaParams p) {
  const int lane = vprot_lane_id();
  const int wid = vprot_warp_id();
  const int nwarps = vprot_num_warps();
  const size_t row = static_cast<size_t>(blockIdx.x) * nwarps + wid;
  const size_t total_rows = static_cast<size_t>(p.B) * p.H * p.Q;
  if (row >= total_rows) return;

  const uint32_t q = static_cast<uint32_t>(row % p.Q);
  const size_t bh = row / p.Q;
  const uint32_t h = static_cast<uint32_t>(bh % p.H);
  const uint32_t b = static_cast<uint32_t>(bh / p.H);
  const uint32_t HD = p.H * p.D;
  const uint32_t D = p.D;

  const float* q_ptr = Q_buf + (static_cast<size_t>(b) * p.Q + q) * HD + h * D;
  const float* k_base = K_buf + static_cast<size_t>(b) * p.K * HD + h * D;
  const float* v_base = V_buf + static_cast<size_t>(b) * p.K * HD + h * D;
  const float* b0_ptr = p.has_bias0
      ? (bias0 + static_cast<size_t>(b) * p.bias0_b_stride +
         static_cast<size_t>(h) * p.bias0_h_stride + static_cast<size_t>(q) * p.K)
      : nullptr;
  const float* b1_ptr = p.has_bias1
      ? (bias1 + (static_cast<size_t>(b) * p.Q + q) * p.K)
      : nullptr;
  const float* km_ptr = p.has_key_mask
      ? (key_mask + static_cast<size_t>(b) * p.key_mask_b_stride)
      : nullptr;

  float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint32_t idx = 0; idx < 4; ++idx) {
    uint32_t d = static_cast<uint32_t>(lane) + idx * static_cast<uint32_t>(warpSize);
    if (d < D) qv[idx] = q_ptr[d];
  }

  float mx = -INFINITY;
  for (uint32_t k = 0; k < p.K; ++k) {
    const float* kp = k_base + static_cast<size_t>(k) * HD;
    float dot_qk = 0.0f;
    for (uint32_t idx = 0; idx < 4; ++idx) {
      uint32_t d = static_cast<uint32_t>(lane) + idx * static_cast<uint32_t>(warpSize);
      if (d < D) dot_qk += qv[idx] * kp[d];
    }
    float score = vprot_warp_allreduce_sum(dot_qk) * p.scale;
    if (b0_ptr) score += b0_ptr[k];
    if (b1_ptr) score += b1_ptr[k];
    if (km_ptr && km_ptr[k] == 0.0f) score += -1e9f;
    mx = fmaxf(mx, score);
  }

  float denom = 0.0f;
  float ov[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint32_t k = 0; k < p.K; ++k) {
    const float* kp = k_base + static_cast<size_t>(k) * HD;
    const float* vp = v_base + static_cast<size_t>(k) * HD;
    float dot_qk = 0.0f;
    for (uint32_t idx = 0; idx < 4; ++idx) {
      uint32_t d = static_cast<uint32_t>(lane) + idx * static_cast<uint32_t>(warpSize);
      if (d < D) dot_qk += qv[idx] * kp[d];
    }
    float score = vprot_warp_allreduce_sum(dot_qk) * p.scale;
    if (b0_ptr) score += b0_ptr[k];
    if (b1_ptr) score += b1_ptr[k];
    if (km_ptr && km_ptr[k] == 0.0f) score += -1e9f;
    float w = expf(score - mx);
    denom += w;
    for (uint32_t idx = 0; idx < 4; ++idx) {
      uint32_t d = static_cast<uint32_t>(lane) + idx * static_cast<uint32_t>(warpSize);
      if (d < D) ov[idx] += w * vp[d];
    }
  }

  float inv_denom = 1.0f / denom;
  float* o_ptr = O_buf + (static_cast<size_t>(b) * p.Q + q) * HD + h * D;
  for (uint32_t idx = 0; idx < 4; ++idx) {
    uint32_t d = static_cast<uint32_t>(lane) + idx * static_cast<uint32_t>(warpSize);
    if (d < D) o_ptr[d] = ov[idx] * inv_denom;
  }
  if (lane == 0) {
    lse_buf[row] = mx + logf(denom);
  }
}

__global__ void mosaic_sdpa_bwd_dq_f32(const float* __restrict__ Q_buf,
                                       const float* __restrict__ K_buf,
                                       const float* __restrict__ V_buf,
                                       const float* __restrict__ O_buf,
                                       const float* __restrict__ dO_buf,
                                       const float* __restrict__ bias0,
                                       const float* __restrict__ key_mask,
                                       const float* __restrict__ lse_buf,
                                       float* __restrict__ dQ_buf,
                                       float* __restrict__ Dval_buf,
                                       SdpaParams p) {
  const int lane = vprot_lane_id();
  const int wid = vprot_warp_id();
  const int nwarps = vprot_num_warps();
  const size_t row = static_cast<size_t>(blockIdx.x) * nwarps + wid;
  const size_t total_rows = static_cast<size_t>(p.B) * p.H * p.Q;
  if (row >= total_rows) return;

  const uint32_t q = static_cast<uint32_t>(row % p.Q);
  const size_t bh = row / p.Q;
  const uint32_t h = static_cast<uint32_t>(bh % p.H);
  const uint32_t b = static_cast<uint32_t>(bh / p.H);
  const uint32_t HD = p.H * p.D;
  const uint32_t D = p.D;

  const float* q_ptr = Q_buf + (static_cast<size_t>(b) * p.Q + q) * HD + h * D;
  const float* o_ptr = O_buf + (static_cast<size_t>(b) * p.Q + q) * HD + h * D;
  const float* do_ptr = dO_buf + (static_cast<size_t>(b) * p.Q + q) * HD + h * D;
  const float* k_base = K_buf + static_cast<size_t>(b) * p.K * HD + h * D;
  const float* v_base = V_buf + static_cast<size_t>(b) * p.K * HD + h * D;
  const float* b0_ptr = p.has_bias0
      ? (bias0 + static_cast<size_t>(b) * p.bias0_b_stride +
         static_cast<size_t>(h) * p.bias0_h_stride + static_cast<size_t>(q) * p.K)
      : nullptr;
  const float* km_ptr = p.has_key_mask
      ? (key_mask + static_cast<size_t>(b) * p.key_mask_b_stride)
      : nullptr;

  float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float dov[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float dval_part = 0.0f;
  for (uint32_t idx = 0; idx < 4; ++idx) {
    uint32_t d = static_cast<uint32_t>(lane) + idx * static_cast<uint32_t>(warpSize);
    if (d < D) {
      qv[idx] = q_ptr[d];
      dov[idx] = do_ptr[d];
      dval_part += dov[idx] * o_ptr[d];
    }
  }
  const float Dval = vprot_warp_allreduce_sum(dval_part);
  if (lane == 0) Dval_buf[row] = Dval;

  const float lse = lse_buf[row];
  float dqv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint32_t k = 0; k < p.K; ++k) {
    const float* kp = k_base + static_cast<size_t>(k) * HD;
    const float* vp = v_base + static_cast<size_t>(k) * HD;
    float dot_qk = 0.0f, dot_dov = 0.0f;
    for (uint32_t idx = 0; idx < 4; ++idx) {
      uint32_t d = static_cast<uint32_t>(lane) + idx * static_cast<uint32_t>(warpSize);
      if (d < D) {
        dot_qk += qv[idx] * kp[d];
        dot_dov += dov[idx] * vp[d];
      }
    }
    float score = vprot_warp_allreduce_sum(dot_qk) * p.scale;
    if (b0_ptr) score += b0_ptr[k];
    if (km_ptr && km_ptr[k] == 0.0f) score += -1e9f;
    float prob = expf(score - lse);
    float ds = prob * (vprot_warp_allreduce_sum(dot_dov) - Dval) * p.scale;
    for (uint32_t idx = 0; idx < 4; ++idx) {
      uint32_t d = static_cast<uint32_t>(lane) + idx * static_cast<uint32_t>(warpSize);
      if (d < D) dqv[idx] += ds * kp[d];
    }
  }

  float* dq_ptr = dQ_buf + (static_cast<size_t>(b) * p.Q + q) * HD + h * D;
  for (uint32_t idx = 0; idx < 4; ++idx) {
    uint32_t d = static_cast<uint32_t>(lane) + idx * static_cast<uint32_t>(warpSize);
    if (d < D) dq_ptr[d] = dqv[idx];
  }
}

__global__ void mosaic_sdpa_bwd_dkv_f32(const float* __restrict__ Q_buf,
                                        const float* __restrict__ K_buf,
                                        const float* __restrict__ V_buf,
                                        const float* __restrict__ dO_buf,
                                        const float* __restrict__ bias0,
                                        const float* __restrict__ key_mask,
                                        const float* __restrict__ lse_buf,
                                        const float* __restrict__ Dval_buf,
                                        float* __restrict__ dK_buf,
                                        float* __restrict__ dV_buf,
                                        SdpaParams p) {
  const int lane = vprot_lane_id();
  const int wid = vprot_warp_id();
  const int nwarps = vprot_num_warps();
  const size_t col = static_cast<size_t>(blockIdx.x) * nwarps + wid;
  const size_t total_cols = static_cast<size_t>(p.B) * p.H * p.K;
  if (col >= total_cols) return;

  const uint32_t k = static_cast<uint32_t>(col % p.K);
  const size_t bh = col / p.K;
  const uint32_t h = static_cast<uint32_t>(bh % p.H);
  const uint32_t b = static_cast<uint32_t>(bh / p.H);
  const uint32_t HD = p.H * p.D;
  const uint32_t D = p.D;

  const float* q_base = Q_buf + static_cast<size_t>(b) * p.Q * HD + h * D;
  const float* do_base = dO_buf + static_cast<size_t>(b) * p.Q * HD + h * D;
  const float* k_ptr = K_buf + (static_cast<size_t>(b) * p.K + k) * HD + h * D;
  const float* v_ptr = V_buf + (static_cast<size_t>(b) * p.K + k) * HD + h * D;
  const float* b0_base = p.has_bias0
      ? (bias0 + static_cast<size_t>(b) * p.bias0_b_stride + static_cast<size_t>(h) * p.bias0_h_stride)
      : nullptr;
  const float km_bias = (p.has_key_mask && key_mask[static_cast<size_t>(b) * p.key_mask_b_stride + k] == 0.0f)
      ? -1e9f : 0.0f;

  float kv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float vv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint32_t idx = 0; idx < 4; ++idx) {
    uint32_t d = static_cast<uint32_t>(lane) + idx * static_cast<uint32_t>(warpSize);
    if (d < D) {
      kv[idx] = k_ptr[d];
      vv[idx] = v_ptr[d];
    }
  }

  float dkv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float dvv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const size_t row_base = (static_cast<size_t>(b) * p.H + h) * p.Q;
  for (uint32_t q = 0; q < p.Q; ++q) {
    const float* qp = q_base + static_cast<size_t>(q) * HD;
    const float* dop = do_base + static_cast<size_t>(q) * HD;
    float dot_qk = 0.0f, dot_dov = 0.0f;
    for (uint32_t idx = 0; idx < 4; ++idx) {
      uint32_t d = static_cast<uint32_t>(lane) + idx * static_cast<uint32_t>(warpSize);
      if (d < D) {
        dot_qk += qp[d] * kv[idx];
        dot_dov += dop[d] * vv[idx];
      }
    }
    float score = vprot_warp_allreduce_sum(dot_qk) * p.scale + km_bias;
    if (b0_base) score += b0_base[static_cast<size_t>(q) * p.K + k];
    float prob = expf(score - lse_buf[row_base + q]);
    float ds = prob * (vprot_warp_allreduce_sum(dot_dov) - Dval_buf[row_base + q]) * p.scale;
    for (uint32_t idx = 0; idx < 4; ++idx) {
      uint32_t d = static_cast<uint32_t>(lane) + idx * static_cast<uint32_t>(warpSize);
      if (d < D) {
        dkv[idx] += ds * qp[d];
        dvv[idx] += prob * dop[d];
      }
    }
  }

  float* dk_ptr = dK_buf + (static_cast<size_t>(b) * p.K + k) * HD + h * D;
  float* dv_ptr = dV_buf + (static_cast<size_t>(b) * p.K + k) * HD + h * D;
  for (uint32_t idx = 0; idx < 4; ++idx) {
    uint32_t d = static_cast<uint32_t>(lane) + idx * static_cast<uint32_t>(warpSize);
    if (d < D) {
      dk_ptr[d] = dkv[idx];
      dv_ptr[d] = dvv[idx];
    }
  }
}

__global__ void mosaic_sdpa_bwd_dbias_f32(const float* __restrict__ Q_buf,
                                          const float* __restrict__ K_buf,
                                          const float* __restrict__ V_buf,
                                          const float* __restrict__ dO_buf,
                                          const float* __restrict__ bias0,
                                          const float* __restrict__ key_mask,
                                          const float* __restrict__ lse_buf,
                                          const float* __restrict__ Dval_buf,
                                          float* __restrict__ dbias0,
                                          SdpaParams p) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(p.H) * p.Q * p.K;
  if (tid >= total) return;
  uint32_t k = static_cast<uint32_t>(tid % p.K);
  size_t hq = tid / p.K;
  uint32_t q = static_cast<uint32_t>(hq % p.Q);
  uint32_t h = static_cast<uint32_t>(hq / p.Q);
  uint32_t HD = p.H * p.D;
  uint32_t D = p.D;
  float b0_val = bias0[tid];

  float acc = 0.0f;
  for (uint32_t b = 0; b < p.B; ++b) {
    const float* qp = Q_buf + (static_cast<size_t>(b) * p.Q + q) * HD + h * D;
    const float* kp = K_buf + (static_cast<size_t>(b) * p.K + k) * HD + h * D;
    const float* vp = V_buf + (static_cast<size_t>(b) * p.K + k) * HD + h * D;
    const float* dop = dO_buf + (static_cast<size_t>(b) * p.Q + q) * HD + h * D;
    float dot_qk = 0.0f, dot_dov = 0.0f;
    for (uint32_t d = 0; d < D; ++d) {
      dot_qk += qp[d] * kp[d];
      dot_dov += dop[d] * vp[d];
    }
    float score = dot_qk * p.scale + b0_val;
    if (p.has_key_mask && key_mask[static_cast<size_t>(b) * p.key_mask_b_stride + k] == 0.0f) {
      score += -1e9f;
    }
    size_t row = (static_cast<size_t>(b) * p.H + h) * p.Q + q;
    float prob = expf(score - lse_buf[row]);
    acc += prob * (dot_dov - Dval_buf[row]);
  }
  dbias0[tid] = acc;
}

// ============================================================================
// OPM & PWA Kernels (AF3 / Boltz-2)
// ============================================================================

__global__ void mosaic_opm_norm_f32(const float* __restrict__ mask, float* __restrict__ norm,
                                    int S, int L, int clamp_one) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t nn = static_cast<size_t>(L) * L;
  if (tid >= nn) return;
  size_t i = tid / static_cast<size_t>(L);
  size_t j = tid % static_cast<size_t>(L);
  float s = 0.0f;
  for (int a = 0; a < S; ++a) {
    s += mask[static_cast<size_t>(a) * L + i] * mask[static_cast<size_t>(a) * L + j];
  }
  norm[tid] = clamp_one ? fmaxf(s, 1.0f) : (1e-3f + s);
}

__global__ void mosaic_outer_to_pair_f32(const float* __restrict__ o2, float* __restrict__ op,
                                         int L, int O, int back) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(L) * L * O * O;
  if (tid >= total) return;
  size_t e = tid % static_cast<size_t>(O);
  size_t r = tid / static_cast<size_t>(O);
  size_t c = r % static_cast<size_t>(O);
  r /= static_cast<size_t>(O);
  size_t j = r % static_cast<size_t>(L);
  size_t i = r / static_cast<size_t>(L);
  size_t q = ((i * static_cast<size_t>(O) + c) * static_cast<size_t>(L) + j) * static_cast<size_t>(O) + e;
  if (back) op[q] = o2[tid];
  else op[tid] = o2[q];
}

__global__ void mosaic_opm_transpose_wo_f32(const float* __restrict__ wo, float* __restrict__ wt,
                                            int O, int Cz) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(O) * O * Cz;
  if (tid >= total) return;
  size_t z = tid % static_cast<size_t>(Cz);
  size_t r = tid / static_cast<size_t>(Cz);
  size_t e = r % static_cast<size_t>(O);
  size_t c = r / static_cast<size_t>(O);
  wt[(e * static_cast<size_t>(O) + c) * static_cast<size_t>(Cz) + z] = wo[tid];
}

__global__ void mosaic_opm_permute_u_f32(const float* __restrict__ src, float* __restrict__ dst,
                                         int S, int L, int O, int Cz, int back) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(S) * L * O * Cz;
  if (tid >= total) return;
  size_t z = tid % static_cast<size_t>(Cz);
  size_t r = tid / static_cast<size_t>(Cz);
  size_t c = r % static_cast<size_t>(O);
  r /= static_cast<size_t>(O);
  size_t j = r % static_cast<size_t>(L);
  size_t s = r / static_cast<size_t>(L);
  size_t q = ((s * static_cast<size_t>(O) + c) * static_cast<size_t>(L) + j) * static_cast<size_t>(Cz) + z;
  if (back) dst[tid] = src[q];
  else dst[q] = src[tid];
}

__global__ void mosaic_div_rows_f32(float* __restrict__ x, const float* __restrict__ norm,
                                    float* __restrict__ into, size_t rows, int C, int acc_into) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = rows * static_cast<size_t>(C);
  if (tid >= total) return;
  float v = x[tid] / norm[tid / static_cast<size_t>(C)];
  if (acc_into) into[tid] += v;
  else x[tid] = v;
}

__global__ void mosaic_pwa_coverage_f32(const float* __restrict__ msa_mask,
                                        float* __restrict__ km, int S, int n) {
  int j = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (j >= n) return;
  float a = 0.0f;
  for (int s = 0; s < S; ++s) a = fmaxf(a, msa_mask[static_cast<size_t>(s) * n + j]);
  km[j] = a;
}

__global__ void mosaic_pwa_weights_fwd_f32(const float* __restrict__ flat,
                                           const float* __restrict__ km,
                                           float* __restrict__ w, int n, int H) {
  const int lane = vprot_lane_id();
  const int wid = vprot_warp_id();
  const int nwarps = vprot_num_warps();
  const size_t row = static_cast<size_t>(blockIdx.x) * nwarps + wid;
  if (row >= static_cast<size_t>(H) * n) return;
  const size_t h = row / static_cast<size_t>(n);
  const size_t i = row % static_cast<size_t>(n);
  float* wr = w + row * static_cast<size_t>(n);

  float mx = -INFINITY;
  for (int j = lane; j < n; j += warpSize) {
    float v = flat[(i * static_cast<size_t>(n) + j) * static_cast<size_t>(H) + h] + 1e9f * (km[j] - 1.0f);
    wr[j] = v;
    mx = fmaxf(mx, v);
  }
  mx = vprot_warp_allreduce_max(mx);

  float s = 0.0f;
  for (int j = lane; j < n; j += warpSize) {
    float e = expf(wr[j] - mx);
    wr[j] = e;
    s += e;
  }
  s = vprot_warp_allreduce_sum(s);
  for (int j = lane; j < n; j += warpSize) wr[j] /= s;
}

__global__ void mosaic_pwa_weights_bwd_f32(const float* __restrict__ dw,
                                           const float* __restrict__ w,
                                           float* __restrict__ dflat, int n, int H) {
  const int lane = vprot_lane_id();
  const int wid = vprot_warp_id();
  const int nwarps = vprot_num_warps();
  const size_t row = static_cast<size_t>(blockIdx.x) * nwarps + wid;
  if (row >= static_cast<size_t>(H) * n) return;
  const size_t h = row / static_cast<size_t>(n);
  const size_t i = row % static_cast<size_t>(n);
  const float* d = dw + row * static_cast<size_t>(n);
  const float* pw = w + row * static_cast<size_t>(n);

  float s = 0.0f;
  for (int j = lane; j < n; j += warpSize) s += d[j] * pw[j];
  s = vprot_warp_allreduce_sum(s);
  for (int j = lane; j < n; j += warpSize) {
    dflat[(i * static_cast<size_t>(n) + j) * static_cast<size_t>(H) + h] = pw[j] * (d[j] - s);
  }
}

__global__ void mosaic_pwa_heads_f32(const float* __restrict__ x, float* __restrict__ y,
                                     int S, int n, int H, int D, int back) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(S) * n * H * D;
  if (tid >= total) return;
  size_t d = tid % static_cast<size_t>(D);
  size_t r = tid / static_cast<size_t>(D);
  size_t h = r % static_cast<size_t>(H);
  r /= static_cast<size_t>(H);
  size_t j = r % static_cast<size_t>(n);
  size_t s = r / static_cast<size_t>(n);
  size_t q = ((h * static_cast<size_t>(n) + j) * static_cast<size_t>(S) + s) * static_cast<size_t>(D) + d;
  if (back) y[tid] = x[q];
  else y[q] = x[tid];
}

// ============================================================================
// TrunkEmbedder & DistogramHead Kernels
// ============================================================================

__global__ void mosaic_relpos_f32(const int* __restrict__ ri, const int* __restrict__ ti,
                                  const int* __restrict__ asym, const int* __restrict__ ent,
                                  const int* __restrict__ sym, float* __restrict__ out, int n) {
  constexpr int maxIdx = 32;
  constexpr int maxChain = 2;
  constexpr int positionBins = 2 * maxIdx + 2;
  constexpr int rel = positionBins * 2 + 1 + 2 * maxChain + 2;  // 139
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(n) * n * static_cast<size_t>(rel);
  if (tid >= total) return;
  int k = static_cast<int>(tid % static_cast<size_t>(rel));
  size_t ij = tid / static_cast<size_t>(rel);
  size_t i = ij / static_cast<size_t>(n);
  size_t j = ij % static_cast<size_t>(n);

  bool sameChain = (asym[i] == asym[j]);
  bool sameEntity = (ent[i] == ent[j]);
  int d_ri = m_clamp_i(ri[i] - ri[j] + maxIdx, 0, 2 * maxIdx);
  int c0 = sameChain ? d_ri : (2 * maxIdx + 1);
  bool sameRes = sameChain && (ri[i] == ri[j]);
  int d_ti = m_clamp_i(ti[i] - ti[j] + maxIdx, 0, 2 * maxIdx);
  int c1 = positionBins + (sameRes ? d_ti : (2 * maxIdx + 1));
  int c2 = positionBins * 2;
  int d_sym = m_clamp_i(sym[i] - sym[j] + maxChain, 0, 2 * maxChain);
  int c3 = positionBins * 2 + 1 + (sameEntity ? d_sym : (2 * maxChain + 1));
  out[tid] = (k == c0 || k == c1 || k == c3 || (k == c2 && sameEntity)) ? 1.0f : 0.0f;
}

__global__ void mosaic_outer_sum_bond_f32(const float* __restrict__ l,
                                          const float* __restrict__ r,
                                          const float* __restrict__ bonds,
                                          const float* __restrict__ bw,
                                          const float* __restrict__ orders,
                                          const float* __restrict__ table,
                                          const float* __restrict__ unspec,
                                          float* __restrict__ pair,
                                          int n, int C, int has_bw, int has_bt, int has_orders) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(n) * n * static_cast<size_t>(C);
  if (tid >= total) return;
  size_t c = tid % static_cast<size_t>(C);
  size_t ij = tid / static_cast<size_t>(C);
  size_t i = ij / static_cast<size_t>(n);
  size_t j = ij % static_cast<size_t>(n);
  float v = l[i * static_cast<size_t>(C) + c] + r[j * static_cast<size_t>(C) + c];
  if (has_bw) v += bonds[ij] * bw[c];
  if (has_bt) {
    int o = has_orders ? m_bond_type_row(static_cast<int>(orders[ij])) : 0;
    v += table[static_cast<size_t>(o) * C + c] + unspec[c];
  }
  pair[tid] = v;
}

__global__ void mosaic_outer_sum_bond_bwd_f32(const float* __restrict__ d,
                                              float* __restrict__ dl,
                                              float* __restrict__ dr, int n, int C) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(n) * C;
  if (tid >= total) return;
  size_t c = tid % static_cast<size_t>(C);
  size_t i = tid / static_cast<size_t>(C);
  float sl = 0.0f, sr = 0.0f;
  for (int j = 0; j < n; ++j) {
    sl += d[(i * static_cast<size_t>(n) + j) * static_cast<size_t>(C) + c];
    sr += d[(static_cast<size_t>(j) * n + i) * static_cast<size_t>(C) + c];
  }
  dl[tid] = sl;
  dr[tid] = sr;
}

__global__ void mosaic_msa_embed_f32(const int* __restrict__ rows,
                                     const float* __restrict__ del,
                                     const float* __restrict__ W,
                                     const float* __restrict__ ft,
                                     const float* __restrict__ dn_msa,
                                     const int* __restrict__ is_dna,
                                     float* __restrict__ msa,
                                     size_t count, int n, int C, int width,
                                     int paired_query, int has_dn) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = count * static_cast<size_t>(C);
  if (tid >= total) return;
  size_t c = tid % static_cast<size_t>(C);
  size_t row = tid / static_cast<size_t>(C);
  size_t tok = row % static_cast<size_t>(n);
  int code = rows[row];
  float d = del[row];
  float v = (code >= 0 && code < 32) ? W[static_cast<size_t>(code) * C + c] : 0.0f;
  v += m_clamp_f(d, 0.0f, 1.0f) * W[static_cast<size_t>(32) * C + c] +
       atanf(d / 3.0f) * (2.0f / 3.14159265358979f) * W[static_cast<size_t>(33) * C + c];
  if (width > 34 && paired_query && row < static_cast<size_t>(n)) {
    v += W[static_cast<size_t>(34) * C + c];
  }
  if (has_dn && code == 30 && is_dna[tok] != 0) {
    v += dn_msa[c];
  }
  msa[tid] = v + ft[tok * static_cast<size_t>(C) + c];
}

__global__ void mosaic_msa_embed_bwd_f32(const float* __restrict__ dmsa,
                                         float* __restrict__ dft,
                                         size_t count, int n, int C) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(n) * C;
  if (tid >= total) return;
  size_t c = tid % static_cast<size_t>(C);
  size_t tok = tid / static_cast<size_t>(C);
  float s = 0.0f;
  for (size_t row = tok; row < count; row += static_cast<size_t>(n)) {
    s += dmsa[row * static_cast<size_t>(C) + c];
  }
  dft[tid] = s;
}

__global__ void mosaic_sym_scale_f32(const float* __restrict__ h, float* __restrict__ out,
                                     int n, int B, float scale) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(n) * n * static_cast<size_t>(B);
  if (tid >= total) return;
  size_t c = tid % static_cast<size_t>(B);
  size_t ij = tid / static_cast<size_t>(B);
  size_t i = ij / static_cast<size_t>(n);
  size_t j = ij % static_cast<size_t>(n);
  out[tid] = scale * (h[tid] + h[(j * static_cast<size_t>(n) + i) * static_cast<size_t>(B) + c]);
}

// ============================================================================
// Static AtomEncoder Kernels
// ============================================================================

__global__ void mosaic_per_atom_fwd_f32(const float* __restrict__ pos,
                                        const float* __restrict__ mask,
                                        const int* __restrict__ element,
                                        const float* __restrict__ charge,
                                        const int* __restrict__ name,
                                        const float* __restrict__ Wpos,
                                        const float* __restrict__ Wmask,
                                        const float* __restrict__ Welem,
                                        const float* __restrict__ Wcharge,
                                        const float* __restrict__ Wname,
                                        const float* __restrict__ bias,
                                        float* __restrict__ act,
                                        size_t rows, int C, int has_bias, int raw_charge) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = rows * static_cast<size_t>(C);
  if (tid >= total) return;
  size_t r = tid / static_cast<size_t>(C);
  size_t c = tid % static_cast<size_t>(C);
  float m = mask[r];
  float ch = raw_charge ? charge[r] : asinhf(charge[r]);
  float v = pos[r * 3] * Wpos[c] + pos[r * 3 + 1] * Wpos[static_cast<size_t>(C) + c] +
            pos[r * 3 + 2] * Wpos[static_cast<size_t>(2) * C + c];
  if (has_bias) v += bias[c];
  v += m * Wmask[c];
  int z = element[r];
  if (z >= 0 && z < 128) v += Welem[static_cast<size_t>(z) * C + c];
  v += ch * Wcharge[c];
  for (int k = 0; k < 4; ++k) {
    int code = name[r * 4 + k];
    if (code >= 0 && code < 64) v += Wname[static_cast<size_t>(k * 64 + code) * C + c];
  }
  act[tid] = v * m;
}

__global__ void mosaic_gather_f32(const int* __restrict__ idx,
                                  const float* __restrict__ mask,
                                  const float* __restrict__ src,
                                  float* __restrict__ out,
                                  size_t count, int C, uint32_t clamp_len) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = count * static_cast<size_t>(C);
  if (tid >= total) return;
  size_t r = tid / static_cast<size_t>(C);
  size_t c = tid % static_cast<size_t>(C);
  if (mask[r] == 0.0f) {
    out[tid] = 0.0f;
    return;
  }
  uint32_t i = static_cast<uint32_t>(idx[r]);
  if (clamp_len > 0 && i >= clamp_len) i = clamp_len - 1;
  out[tid] = src[static_cast<size_t>(i) * C + c];
}

__global__ void mosaic_atom_pair_fwd_f32(const float* __restrict__ row,
                                         const float* __restrict__ col,
                                         const float* __restrict__ qPos,
                                         const float* __restrict__ kPos,
                                         const float* __restrict__ qUid,
                                         const float* __restrict__ kUid,
                                         const float* __restrict__ kMask,
                                         const float* __restrict__ Woff,
                                         const float* __restrict__ Wdist,
                                         const float* __restrict__ Wvalid,
                                         float* __restrict__ pair,
                                         int subsets, int Q, int K, int Cp, int mask_padded) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(subsets) * Q * K * Cp;
  if (tid >= total) return;
  size_t c = tid % static_cast<size_t>(Cp);
  size_t rest = tid / static_cast<size_t>(Cp);
  size_t key = rest % static_cast<size_t>(K);
  size_t qi = rest / static_cast<size_t>(K);
  size_t s = qi / static_cast<size_t>(Q);
  size_t ki = s * static_cast<size_t>(K) + key;

  float v = row[qi * static_cast<size_t>(Cp) + c] + col[ki * static_cast<size_t>(Cp) + c];
  bool valid = (qUid[qi] == kUid[ki]) && (!mask_padded || kMask[ki] != 0.0f);
  if (valid) {
    float d0 = qPos[qi * 3] - kPos[ki * 3];
    float d1 = qPos[qi * 3 + 1] - kPos[ki * 3 + 1];
    float d2 = qPos[qi * 3 + 2] - kPos[ki * 3 + 2];
    v += (d0 * Woff[c] + d1 * Woff[static_cast<size_t>(Cp) + c] +
          d2 * Woff[static_cast<size_t>(2) * Cp + c]) +
         Wdist[c] / (1.0f + d0 * d0 + d1 * d1 + d2 * d2) + Wvalid[c];
  }
  pair[tid] = v;
}

__global__ void mosaic_atom_mask_bias_f32(const float* __restrict__ qm,
                                          const float* __restrict__ km,
                                          float* __restrict__ out,
                                          int subsets, int Q, int K, int key_masked) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(subsets) * Q * K;
  if (tid >= total) return;
  size_t k = tid % static_cast<size_t>(K);
  size_t r = tid / static_cast<size_t>(K);
  size_t q = r % static_cast<size_t>(Q);
  size_t s = r / static_cast<size_t>(Q);
  float a = qm[s * static_cast<size_t>(Q) + q];
  float b = km[s * static_cast<size_t>(K) + k];
  out[tid] = key_masked ? (-1e9f * ((1.0f - a) + (1.0f - b))) : (1e9f * (a - 1.0f) * (b - 1.0f));
}

__global__ void mosaic_atom_logits_f32(const float* __restrict__ flat, float* __restrict__ pl,
                                       int subsets, int H, int Q, int K, int b_idx, int ldf) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(subsets) * H * Q * K;
  if (tid >= total) return;
  size_t k = tid % static_cast<size_t>(K);
  size_t r = tid / static_cast<size_t>(K);
  size_t q = r % static_cast<size_t>(Q);
  r /= static_cast<size_t>(Q);
  size_t h = r % static_cast<size_t>(H);
  size_t s = r / static_cast<size_t>(H);
  size_t row = (s * static_cast<size_t>(Q) + q) * static_cast<size_t>(K) + k;
  pl[tid] = flat[row * static_cast<size_t>(ldf) + static_cast<size_t>(b_idx) * H + h];
}

__global__ void mosaic_ada_combine_f32(const float* __restrict__ xn,
                                       const float* __restrict__ sig,
                                       const float* __restrict__ sh,
                                       float* __restrict__ out,
                                       size_t n, float plus, int raw) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= n) return;
  float s = raw ? (sig[tid] + plus) : m_sigmoid(sig[tid]);
  out[tid] = s * xn[tid] + sh[tid];
}

__global__ void mosaic_aggregate_f32(const float* __restrict__ proj,
                                     const int* __restrict__ q2tI,
                                     const float* __restrict__ q2tM,
                                     const float* __restrict__ atomMask,
                                     float* __restrict__ out,
                                     int tokens, int dense, int P) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(tokens) * P;
  if (tid >= total) return;
  size_t tok = tid / static_cast<size_t>(P);
  size_t c = tid % static_cast<size_t>(P);
  float s = 0.0f, cnt = 0.0f;
  for (int a = 0; a < dense; ++a) {
    size_t atom = tok * static_cast<size_t>(dense) + a;
    float am = atomMask[atom];
    if (am == 0.0f) continue;
    cnt += am;
    if (q2tM[atom] == 0.0f) continue;
    float v = proj[static_cast<size_t>(q2tI[atom]) * P + c];
    s += (v > 0.0f) ? v : 0.0f;
  }
  out[tid] = (cnt > 0.0f) ? (s / cnt) : 0.0f;
}

// ============================================================================
// ConfidenceHead Kernels
// ============================================================================

__global__ void mosaic_conf_bin_f32(const float* __restrict__ beta,
                                    int* __restrict__ binOut,
                                    float* __restrict__ sqOut,
                                    int n, int bins, float dmin, float dmax, int mode) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t nn = static_cast<size_t>(n) * n;
  if (tid >= nn) return;
  size_t i = tid / static_cast<size_t>(n);
  size_t j = tid % static_cast<size_t>(n);
  float d0 = beta[i * 3] - beta[j * 3];
  float d1 = beta[i * 3 + 1] - beta[j * 3 + 1];
  float d2 = beta[i * 3 + 2] - beta[j * 3 + 2];
  float sqf = d0 * d0 + d1 * d1 + d2 * d2;
  sqOut[tid] = sqf;

  int bin = -1;
  if (mode == 2) {
    float dist = sqrtf(sqf + 1e-10f);
    bin = 0;
    for (int at = 0; at + 1 < bins; ++at) {
      bin += (dist > 3.375f + static_cast<float>(at) * (18.0f / static_cast<float>(bins - 2))) ? 1 : 0;
    }
    binOut[tid] = bin;
    return;
  }
  if (mode == 1 || mode == 3) {
    float dist = sqrtf(sqf + 1e-10f);
    float lo = (mode == 1) ? dmin : 2.0f;
    int nb = (mode == 1) ? bins : 64;
    float step = (mode == 1) ? ((dmax - dmin) / static_cast<float>(nb - 1)) : (20.0f / 62.0f);
    bin = m_clamp_i(static_cast<int>((dist - lo) / step), 0, nb - 1);
    while (bin > 0 && !(dist > lo + static_cast<float>(bin - 1) * step)) --bin;
    while (bin < nb - 1 && (dist > lo + static_cast<float>(bin) * step)) ++bin;
    binOut[tid] = bin;
    return;
  }
  float dist = sqrtf(sqf);
  int b0 = m_clamp_i(static_cast<int>((dist - dmin) * (static_cast<float>(bins - 1) / (dmax - dmin))),
                     0, bins - 1);
  for (int dd = -1; dd <= 1; ++dd) {
    int b = b0 + dd;
    if (b < 0 || b >= bins) continue;
    float lo = dmin + (dmax - dmin) * static_cast<float>(b) / static_cast<float>(bins - 1);
    float hi = dmin + (dmax - dmin) * static_cast<float>(b + 1) / static_cast<float>(bins - 1);
    float lower = lo * lo;
    float upper = (b + 1 < bins) ? (hi * hi) : 1e8f;
    if (sqf > lower && sqf < upper) {
      bin = b;
      break;
    }
  }
  binOut[tid] = bin;
}

__global__ void mosaic_conf_pair_init_f32(float* __restrict__ pair,
                                          const float* __restrict__ left,
                                          const float* __restrict__ right,
                                          const int* __restrict__ bin,
                                          const float* __restrict__ sq,
                                          const float* __restrict__ pm,
                                          const float* __restrict__ Wd,
                                          const float* __restrict__ Wdist,
                                          int n, int C, int has_pm, int has_wdist) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(n) * n * C;
  if (tid >= total) return;
  size_t c = tid % static_cast<size_t>(C);
  size_t ij = tid / static_cast<size_t>(C);
  size_t i = ij / static_cast<size_t>(n);
  size_t j = ij % static_cast<size_t>(n);
  float v = left[j * static_cast<size_t>(C) + c] + right[i * static_cast<size_t>(C) + c];
  int b = bin[ij];
  if (b >= 0) v += Wd[static_cast<size_t>(b) * C + c] * (has_pm ? pm[ij] : 1.0f);
  if (has_wdist) v += sqrtf(sq[ij] + 1e-10f) * Wdist[c];
  pair[tid] += v;
}

__global__ void mosaic_conf_pair_init_bwd_lr_f32(const float* __restrict__ d,
                                                 float* __restrict__ dl,
                                                 float* __restrict__ dr, int n, int C) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(n) * C;
  if (tid >= total) return;
  size_t c = tid % static_cast<size_t>(C);
  size_t k = tid / static_cast<size_t>(C);
  float sl = 0.0f, sr = 0.0f;
  for (int o = 0; o < n; ++o) {
    sl += d[(static_cast<size_t>(o) * n + k) * static_cast<size_t>(C) + c];
    sr += d[(k * static_cast<size_t>(n) + o) * static_cast<size_t>(C) + c];
  }
  dl[tid] = sl;
  dr[tid] = sr;
}

__global__ void mosaic_reembed_terms_f32(float* __restrict__ pair,
                                         const float* __restrict__ bonds,
                                         const float* __restrict__ orders,
                                         const float* __restrict__ wb,
                                         const float* __restrict__ wbt,
                                         const float* __restrict__ un,
                                         size_t pairs, int C, int has_bonds, int has_orders) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = pairs * static_cast<size_t>(C);
  if (tid >= total) return;
  size_t c = tid % static_cast<size_t>(C);
  size_t ij = tid / static_cast<size_t>(C);
  int o = has_orders ? m_bond_type_row(static_cast<int>(orders[ij])) : 0;
  pair[tid] += (has_bonds ? bonds[ij] * wb[c] : 0.0f) + wbt[static_cast<size_t>(o) * C + c] + un[c];
}

__global__ void mosaic_outer_rows_f32(const float* __restrict__ a, const float* __restrict__ b,
                                      float* __restrict__ out, int n, int C) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(n) * n * C;
  if (tid >= total) return;
  size_t c = tid % static_cast<size_t>(C);
  size_t ij = tid / static_cast<size_t>(C);
  size_t i = ij / static_cast<size_t>(n);
  size_t j = ij % static_cast<size_t>(n);
  out[tid] = a[i * static_cast<size_t>(C) + c] * b[j * static_cast<size_t>(C) + c];
}

__global__ void mosaic_outer_rows_bwd_f32(const float* __restrict__ d,
                                          const float* __restrict__ a,
                                          const float* __restrict__ b,
                                          float* __restrict__ da,
                                          float* __restrict__ db, int n, int C) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(n) * C;
  if (tid >= total) return;
  size_t c = tid % static_cast<size_t>(C);
  size_t k = tid / static_cast<size_t>(C);
  float sa = 0.0f, sb = 0.0f;
  for (int o = 0; o < n; ++o) {
    sa += d[(k * static_cast<size_t>(n) + o) * static_cast<size_t>(C) + c] * b[static_cast<size_t>(o) * C + c];
    sb += d[(static_cast<size_t>(o) * n + k) * static_cast<size_t>(C) + c] * a[static_cast<size_t>(o) * C + c];
  }
  da[tid] = sa;
  db[tid] = sb;
}

__global__ void mosaic_pair_sym_f32(const float* __restrict__ x, float* __restrict__ out, int n, int C) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(n) * n * C;
  if (tid >= total) return;
  size_t c = tid % static_cast<size_t>(C);
  size_t ij = tid / static_cast<size_t>(C);
  size_t i = ij / static_cast<size_t>(n);
  size_t j = ij % static_cast<size_t>(n);
  out[tid] = x[tid] + x[(j * static_cast<size_t>(n) + i) * static_cast<size_t>(C) + c];
}

__global__ void mosaic_inter_merge_f32(float* __restrict__ logits,
                                       const float* __restrict__ inter,
                                       const int* __restrict__ asym, int n, int bins) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(n) * n * bins;
  if (tid >= total) return;
  size_t ij = tid / static_cast<size_t>(bins);
  if (asym[ij / static_cast<size_t>(n)] != asym[ij % static_cast<size_t>(n)]) logits[tid] = inter[tid];
}

__global__ void mosaic_inter_split_f32(const float* __restrict__ d,
                                       float* __restrict__ dIntra,
                                       float* __restrict__ dInter,
                                       const int* __restrict__ asym, int n, int bins) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(n) * n * bins;
  if (tid >= total) return;
  size_t ij = tid / static_cast<size_t>(bins);
  bool is_inter = (asym[ij / static_cast<size_t>(n)] != asym[ij % static_cast<size_t>(n)]);
  dIntra[tid] = is_inter ? 0.0f : d[tid];
  dInter[tid] = is_inter ? d[tid] : 0.0f;
}

// ============================================================================
// Soft Continuous PSSM Input Kernels (Forward & Zero-Atomic Backward)
// ============================================================================

__global__ void mosaic_soft_atom_sum_f32(const float* __restrict__ atom_feat,
                                         float* __restrict__ out_tf,
                                         const float* __restrict__ x_binder,
                                         const int* __restrict__ aatype,
                                         const float* __restrict__ profile,
                                         const float* __restrict__ del_mean,
                                         const int* __restrict__ is_dna,
                                         const int* __restrict__ is_rna,
                                         const int* __restrict__ is_ligand,
                                         const int* __restrict__ is_mod,
                                         const float* __restrict__ w_res,
                                         const float* __restrict__ w_prof,
                                         const float* __restrict__ w_mol,
                                         const float* __restrict__ w_method,
                                         const float* __restrict__ w_mod,
                                         const float* __restrict__ dn_res,
                                         const float* __restrict__ dn_prof,
                                         int L, int Lb, int S, int P,
                                         int method, int has_dn, int msa_gap) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(L) * P;
  if (tid >= total) return;
  int tok = static_cast<int>(tid / static_cast<size_t>(P));
  size_t c = tid % static_cast<size_t>(P);

  float v = atom_feat[tid];
  if (tok < Lb) {
    float inv_s = 1.0f / static_cast<float>(S > 0 ? S : 1);
    const float* xrow = x_binder + static_cast<size_t>(tok) * 20;
    for (int k = 0; k < 20; ++k) {
      v += xrow[k] * (w_res[static_cast<size_t>(k) * P + c] + inv_s * w_prof[static_cast<size_t>(k) * P + c]);
    }
    if (S > 1) {
      float gap_frac = static_cast<float>(S - 1) * inv_s;
      v += gap_frac * w_prof[static_cast<size_t>(msa_gap) * P + c];
    }
    v += del_mean[tok] * w_prof[static_cast<size_t>(31) * P + c];
    v += w_mol[c] + w_method[static_cast<size_t>(method) * P + c] + w_mod[c];
  } else {
    int a = aatype[tok];
    if (a >= 0 && a < 31) v += w_res[static_cast<size_t>(a) * P + c];
    for (int k = 0; k < 31; ++k) {
      v += profile[static_cast<size_t>(tok) * 31 + k] * w_prof[static_cast<size_t>(k) * P + c];
    }
    v += del_mean[tok] * w_prof[static_cast<size_t>(31) * P + c];
    bool dna = (is_dna[tok] != 0);
    if (has_dn && dna) {
      v += ((a == 30) ? dn_res[c] : 0.0f) + profile[static_cast<size_t>(tok) * 31 + 30] * dn_prof[c];
    }
    int mol = (is_ligand[tok] != 0) ? 3 : ((is_rna[tok] != 0) ? 2 : (dna ? 1 : 0));
    int mod = (is_mod[tok] != 0) ? 1 : 0;
    v += w_mol[static_cast<size_t>(mol) * P + c] +
         w_method[static_cast<size_t>(method) * P + c] +
         w_mod[static_cast<size_t>(mod) * P + c];
  }
  out_tf[tid] = v;
}

__global__ void mosaic_soft_target_feat_cat_f32(const float* __restrict__ atom_feat,
                                                float* __restrict__ out_tf,
                                                const float* __restrict__ x_binder,
                                                const int* __restrict__ aatype,
                                                const float* __restrict__ profile,
                                                const float* __restrict__ del_mean,
                                                int L, int Lb, int S, int P, int msa_gap) {
  int W = 63 + P;
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(L) * W;
  if (tid >= total) return;
  int tok = static_cast<int>(tid / static_cast<size_t>(W));
  int c = static_cast<int>(tid % static_cast<size_t>(W));

  if (tok < Lb) {
    float inv_s = 1.0f / static_cast<float>(S > 0 ? S : 1);
    if (c < 31) {
      out_tf[tid] = (c < 20) ? x_binder[static_cast<size_t>(tok) * 20 + c] : 0.0f;
    } else if (c < 62) {
      int k = c - 31;
      if (k < 20) out_tf[tid] = x_binder[static_cast<size_t>(tok) * 20 + k] * inv_s;
      else if (k == msa_gap && S > 1) out_tf[tid] = static_cast<float>(S - 1) * inv_s;
      else out_tf[tid] = 0.0f;
    } else if (c == 62) {
      out_tf[tid] = del_mean[tok];
    } else {
      out_tf[tid] = atom_feat[static_cast<size_t>(tok) * P + (c - 63)];
    }
  } else {
    if (c < 31) out_tf[tid] = (aatype[tok] == c) ? 1.0f : 0.0f;
    else if (c < 62) out_tf[tid] = profile[static_cast<size_t>(tok) * 31 + (c - 31)];
    else if (c == 62) out_tf[tid] = del_mean[tok];
    else out_tf[tid] = atom_feat[static_cast<size_t>(tok) * P + (c - 63)];
  }
}

__global__ void mosaic_soft_msa_row0_patch_f32(float* __restrict__ msa,
                                               const float* __restrict__ x_binder,
                                               const int* __restrict__ msa_rows,
                                               const float* __restrict__ w_msa,
                                               int Lb, int Cm) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(Lb) * Cm;
  if (tid >= total) return;
  size_t tok = tid / static_cast<size_t>(Cm);
  size_t c = tid % static_cast<size_t>(Cm);
  int code = msa_rows[tok];
  float old_v = (code >= 0 && code < 32) ? w_msa[static_cast<size_t>(code) * Cm + c] : 0.0f;
  float new_v = 0.0f;
  const float* xrow = x_binder + tok * 20;
  for (int k = 0; k < 20; ++k) {
    new_v += xrow[k] * w_msa[static_cast<size_t>(k) * Cm + c];
  }
  msa[tid] += (new_v - old_v);
}

__global__ void mosaic_soft_input_bwd_f32(const float* __restrict__ dtf,
                                          const float* __restrict__ dmsa0,
                                          const float* __restrict__ w_res,
                                          const float* __restrict__ w_prof,
                                          const float* __restrict__ w_msa,
                                          float* __restrict__ dx_binder,
                                          int Lb, int F, int Cm, int S,
                                          int atom_only, int has_dtf, int has_dmsa) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<size_t>(Lb) * 20) return;
  size_t tok = idx / 20;
  size_t k = idx % 20;
  double inv_s = 1.0 / static_cast<double>(S > 0 ? S : 1);

  double sum = 0.0;
  if (has_dtf) {
    if (atom_only) {
      const float* dt = dtf + tok * static_cast<size_t>(F);
      const float* wr = w_res + k * static_cast<size_t>(F);
      const float* wp = w_prof + k * static_cast<size_t>(F);
      for (int c = 0; c < F; ++c) {
        sum += static_cast<double>(dt[c]) * (static_cast<double>(wr[c]) + inv_s * static_cast<double>(wp[c]));
      }
    } else {
      const float* dt = dtf + tok * static_cast<size_t>(F);
      sum += static_cast<double>(dt[k]) + inv_s * static_cast<double>(dt[31 + k]);
    }
  }
  if (has_dmsa) {
    const float* dm = dmsa0 + tok * static_cast<size_t>(Cm);
    const float* wm = w_msa + k * static_cast<size_t>(Cm);
    for (int c = 0; c < Cm; ++c) {
      sum += static_cast<double>(dm[c]) * static_cast<double>(wm[c]);
    }
  }
  dx_binder[idx] = static_cast<float>(sum);
}

}  // namespace hip_k
}  // namespace mosaic
}  // namespace vprot
