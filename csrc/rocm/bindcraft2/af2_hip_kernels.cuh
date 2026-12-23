#pragma once

#include "hip_compat.hpp"
#include "wave_ops.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

// ============================================================================
// Native AMD ROCm / HIP AlphaFold 2 Forward + Frozen-Weight Backward Kernels
// - 100% wavefront-size-agnostic (CDNA wave64 gfx908/90a/942 & RDNA wave32 gfx1100)
// - Zero floating-point atomics; strict IEEE FP32 backward
// - Exact mix64 counter-hash dropout matching colabfold-cuda/grad/af2.cuh
// ============================================================================

namespace bc2 {
namespace af2h {
namespace k {

using vprot::kMaxWavesPerBlock;
using vprot::vprot_block_reduce_max;
using vprot::vprot_block_reduce_sum;

__device__ __forceinline__ int af2_clamp_i(int v, int lo, int hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

__device__ __forceinline__ float af2_clamp_f(float v, float lo, float hi) {
  return fminf(fmaxf(v, lo), hi);
}

// ----------------------------------------------------------------------------
// 1. Elementwise & Masking Utilities
// ----------------------------------------------------------------------------

__global__ void af2_add_inplace(float* __restrict__ dst, const float* __restrict__ src, uint64_t n) {
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid < n) dst[tid] += src[tid];
}

__global__ void af2_add3(float* __restrict__ out, const float* __restrict__ a,
                         const float* __restrict__ b, uint64_t n) {
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid < n) out[tid] = a[tid] + b[tid];
}

__global__ void af2_scale_inplace(float* __restrict__ x, float a, uint64_t n) {
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid < n) x[tid] *= a;
}

__global__ void af2_fill_const(float* __restrict__ x, float a, uint64_t n) {
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid < n) x[tid] = a;
}

__global__ void af2_sigmoid_inplace(float* __restrict__ x, uint64_t n) {
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid < n) x[tid] = 1.0f / (1.0f + expf(-x[tid]));
}

__global__ void af2_mul_out(float* __restrict__ y, const float* __restrict__ a,
                            const float* __restrict__ b, uint64_t n) {
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid < n) y[tid] = a[tid] * b[tid];
}

__global__ void af2_relu_out(float* __restrict__ y, const float* __restrict__ x, uint64_t n) {
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid < n) y[tid] = fmaxf(x[tid], 0.0f);
}

__global__ void af2_relu_out_f16(__half* __restrict__ y16, const float* __restrict__ x, uint64_t n) {
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid < n) {
    float v = fmaxf(x[tid], 0.0f);
    y16[tid] = __float2half(af2_clamp_f(v, -65504.0f, 65504.0f));
  }
}

__global__ void af2_cast_f32_to_f16(const float* __restrict__ x, __half* __restrict__ y, uint64_t n) {
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid < n) {
    y[tid] = __float2half(af2_clamp_f(x[tid], -65504.0f, 65504.0f));
  }
}

__global__ void af2_relu_bwd_inplace(float* __restrict__ d, const float* __restrict__ pre, uint64_t n) {
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid < n && pre[tid] <= 0.0f) d[tid] = 0.0f;
}

__global__ void af2_gate_bwd(const float* __restrict__ dy, const float* __restrict__ a,
                             const float* __restrict__ sig, float* __restrict__ da,
                             float* __restrict__ dpre, uint64_t n, int has_da) {
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= n) return;
  float s = sig[tid];
  float g = dy[tid];
  if (has_da) da[tid] = g * s;
  dpre[tid] = g * a[tid] * s * (1.0f - s);
}

__global__ void af2_bias_add(float* __restrict__ y, const float* __restrict__ b, uint64_t rows, int C) {
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  uint64_t total = rows * static_cast<uint64_t>(C);
  if (tid < total) y[tid] += b[tid % static_cast<uint64_t>(C)];
}

__global__ void af2_row_mask_inplace(float* __restrict__ x, const float* __restrict__ mask,
                                     uint64_t rows, int C) {
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  uint64_t total = rows * static_cast<uint64_t>(C);
  if (tid < total) x[tid] *= mask[tid / static_cast<uint64_t>(C)];
}

__global__ void af2_div_rows(float* __restrict__ x, const float* __restrict__ norm,
                             float* __restrict__ into, uint64_t rows, int C, int acc_into) {
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  uint64_t total = rows * static_cast<uint64_t>(C);
  if (tid >= total) return;
  float v = x[tid] / norm[tid / static_cast<uint64_t>(C)];
  if (acc_into) into[tid] += v;
  else x[tid] = v;
}

__global__ void af2_pair_mask(const float* __restrict__ seqMask, float* __restrict__ pairMask, int L) {
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  uint64_t total = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  if (tid >= total) return;
  int i = static_cast<int>(tid / static_cast<uint64_t>(L));
  int j = static_cast<int>(tid % static_cast<uint64_t>(L));
  pairMask[tid] = seqMask[i] * seqMask[j];
}

__global__ void af2_atom37_mask(const int32_t* __restrict__ aatype, const float* __restrict__ seqMask,
                                const float* __restrict__ table37, float* __restrict__ outMask, int L) {
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  uint64_t total = static_cast<uint64_t>(L) * 37ull;
  if (tid >= total) return;
  int i = static_cast<int>(tid / 37ull);
  int a = static_cast<int>(tid % 37ull);
  int aa = af2_clamp_i(aatype[i], 0, 20);
  outMask[tid] = table37[aa * 37 + a] * seqMask[i];
}

__global__ void af2_sym_out(const float* __restrict__ h, float* __restrict__ out, int L, int C) {
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  uint64_t total = static_cast<uint64_t>(L) * static_cast<uint64_t>(L) * static_cast<uint64_t>(C);
  if (tid >= total) return;
  int c = static_cast<int>(tid % static_cast<uint64_t>(C));
  uint64_t ij = tid / static_cast<uint64_t>(C);
  int i = static_cast<int>(ij / static_cast<uint64_t>(L));
  int j = static_cast<int>(ij % static_cast<uint64_t>(L));
  out[tid] = h[tid] + h[(static_cast<uint64_t>(j) * static_cast<uint64_t>(L) + static_cast<uint64_t>(i)) *
                        static_cast<uint64_t>(C) + static_cast<uint64_t>(c)];
}

__global__ void af2_add_mask_bias(float* __restrict__ nb, const float* __restrict__ pairMask,
                                  uint64_t LL, int H, int batch) {
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  uint64_t perH = static_cast<uint64_t>(H) * LL;
  uint64_t total = static_cast<uint64_t>(batch) * perH;
  if (tid >= total) return;
  uint64_t bat = tid / perH;
  nb[tid] += 1e9f * (pairMask[bat * LL + (tid % LL)] - 1.0f);
}

// ----------------------------------------------------------------------------
// 2. LayerNorm Forward & Frozen-Weight Backward (Wave64/Wave32-safe, Zero Atomics)
// ----------------------------------------------------------------------------

__global__ void af2_ln_fwd(const float* __restrict__ x, const float* __restrict__ g,
                           const float* __restrict__ b, float* __restrict__ y,
                           float* __restrict__ mean, float* __restrict__ rstd,
                           uint64_t rows, int C, float eps, int has_g, int has_b) {
  uint64_t r = static_cast<uint64_t>(blockIdx.x);
  if (r >= rows) return;
  const float* xr = x + r * static_cast<uint64_t>(C);
  float* yr = y + r * static_cast<uint64_t>(C);

  __shared__ float smem1[kMaxWavesPerBlock];
  __shared__ float smem2[kMaxWavesPerBlock];

  float s = 0.0f;
  for (int c = static_cast<int>(threadIdx.x); c < C; c += static_cast<int>(blockDim.x)) s += xr[c];
  float mu = vprot_block_reduce_sum(s, smem1) / static_cast<float>(C);

  float v = 0.0f;
  for (int c = static_cast<int>(threadIdx.x); c < C; c += static_cast<int>(blockDim.x)) {
    float d = xr[c] - mu;
    v += d * d;
  }
  float rs = rsqrtf(vprot_block_reduce_sum(v, smem2) / static_cast<float>(C) + eps);

  if (threadIdx.x == 0) {
    mean[r] = mu;
    rstd[r] = rs;
  }

  for (int c = static_cast<int>(threadIdx.x); c < C; c += static_cast<int>(blockDim.x)) {
    float gv = has_g ? g[c] : 1.0f;
    float bv = has_b ? b[c] : 0.0f;
    yr[c] = (xr[c] - mu) * rs * gv + bv;
  }
}

__global__ void af2_ln_fwd_f16(const float* __restrict__ x, const float* __restrict__ g,
                               const float* __restrict__ b, __half* __restrict__ y16,
                               uint64_t rows, int C, float eps, int has_g, int has_b) {
  uint64_t r = static_cast<uint64_t>(blockIdx.x);
  if (r >= rows) return;
  const float* xr = x + r * static_cast<uint64_t>(C);
  __half* yr16 = y16 + r * static_cast<uint64_t>(C);

  __shared__ float smem1[kMaxWavesPerBlock];
  __shared__ float smem2[kMaxWavesPerBlock];

  float s = 0.0f;
  for (int c = static_cast<int>(threadIdx.x); c < C; c += static_cast<int>(blockDim.x)) s += xr[c];
  float mu = vprot_block_reduce_sum(s, smem1) / static_cast<float>(C);

  float v = 0.0f;
  for (int c = static_cast<int>(threadIdx.x); c < C; c += static_cast<int>(blockDim.x)) {
    float d = xr[c] - mu;
    v += d * d;
  }
  float rs = rsqrtf(vprot_block_reduce_sum(v, smem2) / static_cast<float>(C) + eps);

  for (int c = static_cast<int>(threadIdx.x); c < C; c += static_cast<int>(blockDim.x)) {
    float gv = has_g ? g[c] : 1.0f;
    float bv = has_b ? b[c] : 0.0f;
    float outv = (xr[c] - mu) * rs * gv + bv;
    yr16[c] = __float2half(af2_clamp_f(outv, -65504.0f, 65504.0f));
  }
}

__global__ void af2_ln_bwd_dx(const float* __restrict__ x, const float* __restrict__ dy,
                              const float* __restrict__ g, const float* __restrict__ mean,
                              const float* __restrict__ rstd, float* __restrict__ dx,
                              uint64_t rows, int C, int has_g, int accumulate) {
  uint64_t r = static_cast<uint64_t>(blockIdx.x);
  if (r >= rows) return;
  const float* xr = x + r * static_cast<uint64_t>(C);
  const float* dr = dy + r * static_cast<uint64_t>(C);
  float* ox = dx + r * static_cast<uint64_t>(C);

  float mu = mean[r];
  float rs = rstd[r];

  __shared__ float smem1[kMaxWavesPerBlock];
  __shared__ float smem2[kMaxWavesPerBlock];

  float s1 = 0.0f, s2 = 0.0f;
  for (int c = static_cast<int>(threadIdx.x); c < C; c += static_cast<int>(blockDim.x)) {
    float xh = (xr[c] - mu) * rs;
    float dh = dr[c] * (has_g ? g[c] : 1.0f);
    s1 += dh;
    s2 += dh * xh;
  }
  float m1 = vprot_block_reduce_sum(s1, smem1) / static_cast<float>(C);
  float m2 = vprot_block_reduce_sum(s2, smem2) / static_cast<float>(C);

  for (int c = static_cast<int>(threadIdx.x); c < C; c += static_cast<int>(blockDim.x)) {
    float xh = (xr[c] - mu) * rs;
    float dh = dr[c] * (has_g ? g[c] : 1.0f);
    float v = rs * (dh - m1 - xh * m2);
    ox[c] = accumulate ? (ox[c] + v) : v;
  }
}

// ----------------------------------------------------------------------------
// 3. Permutes, Swaps, Head Packing, Triangle & OPM Layouts
// ----------------------------------------------------------------------------

__global__ void af2_swap01_batch(const float* __restrict__ in, float* __restrict__ out,
                                 const float* __restrict__ base,
                                 int batch, int A, int B, int C, int accumulate, int has_base) {
  uint64_t per = static_cast<uint64_t>(A) * static_cast<uint64_t>(B);
  uint64_t total = static_cast<uint64_t>(batch) * per * static_cast<uint64_t>(C);
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  int c = static_cast<int>(tid % static_cast<uint64_t>(C));
  uint64_t row = tid / static_cast<uint64_t>(C);
  uint64_t bat = row / per;
  uint64_t rem = row % per;
  int b = static_cast<int>(rem % static_cast<uint64_t>(B));
  int a = static_cast<int>(rem / static_cast<uint64_t>(B));
  uint64_t o = (bat * per + static_cast<uint64_t>(b) * static_cast<uint64_t>(A) + static_cast<uint64_t>(a)) *
               static_cast<uint64_t>(C) + static_cast<uint64_t>(c);
  float v = in[tid];
  if (has_base) out[o] = base[o] + v;
  else if (accumulate) out[o] += v;
  else out[o] = v;
}

__global__ void af2_transpose_batch(const float* __restrict__ in, float* __restrict__ out,
                                    int batch, int R, int C) {
  uint64_t per = static_cast<uint64_t>(R) * static_cast<uint64_t>(C);
  uint64_t total = static_cast<uint64_t>(batch) * per;
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  uint64_t bat = tid / per;
  uint64_t rem = tid % per;
  int c = static_cast<int>(rem % static_cast<uint64_t>(C));
  int r = static_cast<int>(rem / static_cast<uint64_t>(C));
  out[bat * per + static_cast<uint64_t>(c) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = in[tid];
}

__global__ void af2_to_heads(const float* __restrict__ in, float* __restrict__ out,
                             int B, int Q, int H, int D, int ld) {
  uint64_t total = static_cast<uint64_t>(B) * Q * H * D;
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  int d = static_cast<int>(tid % static_cast<uint64_t>(D));
  uint64_t r = tid / static_cast<uint64_t>(D);
  int h = static_cast<int>(r % static_cast<uint64_t>(H));
  r /= static_cast<uint64_t>(H);
  int q = static_cast<int>(r % static_cast<uint64_t>(Q));
  int b = static_cast<int>(r / static_cast<uint64_t>(Q));
  out[(((static_cast<uint64_t>(b) * H + h) * Q + q) * D + d)] =
      in[((static_cast<uint64_t>(b) * Q + q) * ld + static_cast<uint64_t>(h) * D + d)];
}

__global__ void af2_to_heads_f16(const float* __restrict__ in, __half* __restrict__ out,
                                 int B, int Q, int H, int D, int ld) {
  uint64_t total = static_cast<uint64_t>(B) * Q * H * D;
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  int d = static_cast<int>(tid % static_cast<uint64_t>(D));
  uint64_t r = tid / static_cast<uint64_t>(D);
  int h = static_cast<int>(r % static_cast<uint64_t>(H));
  r /= static_cast<uint64_t>(H);
  int q = static_cast<int>(r % static_cast<uint64_t>(Q));
  int b = static_cast<int>(r / static_cast<uint64_t>(Q));
  float v = in[((static_cast<uint64_t>(b) * Q + q) * ld + static_cast<uint64_t>(h) * D + d)];
  out[(((static_cast<uint64_t>(b) * H + h) * Q + q) * D + d)] =
      __float2half(af2_clamp_f(v, -65504.0f, 65504.0f));
}

__global__ void af2_from_heads(const float* __restrict__ in, float* __restrict__ out,
                               int B, int Q, int H, int D, int ld, int accumulate, float scale) {
  uint64_t total = static_cast<uint64_t>(B) * Q * H * D;
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  int d = static_cast<int>(tid % static_cast<uint64_t>(D));
  uint64_t r = tid / static_cast<uint64_t>(D);
  int h = static_cast<int>(r % static_cast<uint64_t>(H));
  r /= static_cast<uint64_t>(H);
  int q = static_cast<int>(r % static_cast<uint64_t>(Q));
  int b = static_cast<int>(r / static_cast<uint64_t>(Q));
  float v = in[(((static_cast<uint64_t>(b) * H + h) * Q + q) * D + d)] * scale;
  uint64_t idx = (static_cast<uint64_t>(b) * Q + q) * ld + static_cast<uint64_t>(h) * D + d;
  out[idx] = accumulate ? (out[idx] + v) : v;
}

// 32x32 coalesced tiled transposes for TriMul (block=(32,8,1))
__global__ void af2_tri_split_ab_tiled(const float* __restrict__ proj, const float* __restrict__ gate,
                                       float* __restrict__ A_out, float* __restrict__ B_out,
                                       uint64_t pr1, int I) {
  __shared__ float tile[32][33];
  int I2 = 2 * I;
  uint64_t bat = static_cast<uint64_t>(blockIdx.z);
  int c0 = static_cast<int>(blockIdx.x) * 32;
  uint64_t r0 = static_cast<uint64_t>(blockIdx.y) * 32ull;

  for (int k = 0; k < 32; k += 8) {
    uint64_t r = r0 + static_cast<uint64_t>(threadIdx.y + k);
    int c = c0 + static_cast<int>(threadIdx.x);
    float v = 0.0f;
    if (r < pr1 && c < I2) {
      uint64_t idx = (bat * pr1 + r) * static_cast<uint64_t>(I2) + static_cast<uint64_t>(c);
      v = proj[idx] * gate[idx];
    }
    tile[threadIdx.y + k][threadIdx.x] = v;
  }
  __syncthreads();

  for (int k = 0; k < 32; k += 8) {
    int c = c0 + static_cast<int>(threadIdx.y + k);
    uint64_t r = r0 + static_cast<uint64_t>(threadIdx.x);
    if (c < I2 && r < pr1) {
      float v = tile[threadIdx.x][threadIdx.y + k];
      if (c < I) A_out[(bat * static_cast<uint64_t>(I) + static_cast<uint64_t>(c)) * pr1 + r] = v;
      else B_out[(bat * static_cast<uint64_t>(I) + static_cast<uint64_t>(c - I)) * pr1 + r] = v;
    }
  }
}

__global__ void af2_tri_split_ab_tiled_f16(const float* __restrict__ proj, const float* __restrict__ gate,
                                           const float* __restrict__ mask,
                                           __half* __restrict__ A16_out, __half* __restrict__ B16_out,
                                           uint64_t pr1, int I, int has_mask) {
  __shared__ __half tile[32][33];
  int I2 = 2 * I;
  uint64_t bat = static_cast<uint64_t>(blockIdx.z);
  int c0 = static_cast<int>(blockIdx.x) * 32;
  uint64_t r0 = static_cast<uint64_t>(blockIdx.y) * 32ull;

  for (int k = 0; k < 32; k += 8) {
    uint64_t r = r0 + static_cast<uint64_t>(threadIdx.y + k);
    int c = c0 + static_cast<int>(threadIdx.x);
    __half hv = __float2half(0.0f);
    if (r < pr1 && c < I2) {
      uint64_t gr = bat * pr1 + r;
      uint64_t idx = gr * static_cast<uint64_t>(I2) + static_cast<uint64_t>(c);
      float m = has_mask ? mask[gr] : 1.0f;
      float g = 1.0f / (1.0f + expf(-gate[idx]));
      float v = proj[idx] * m * g;
      hv = __float2half(af2_clamp_f(v, -65504.0f, 65504.0f));
    }
    tile[threadIdx.y + k][threadIdx.x] = hv;
  }
  __syncthreads();

  for (int k = 0; k < 32; k += 8) {
    int c = c0 + static_cast<int>(threadIdx.y + k);
    uint64_t r = r0 + static_cast<uint64_t>(threadIdx.x);
    if (c < I2 && r < pr1) {
      __half hv = tile[threadIdx.x][threadIdx.y + k];
      if (c < I) A16_out[(bat * static_cast<uint64_t>(I) + static_cast<uint64_t>(c)) * pr1 + r] = hv;
      else B16_out[(bat * static_cast<uint64_t>(I) + static_cast<uint64_t>(c - I)) * pr1 + r] = hv;
    }
  }
}

__global__ void af2_tri_merge_center_tiled(const float* __restrict__ ccm, float* __restrict__ center,
                                           uint64_t pr1, int I) {
  __shared__ float tile[32][33];
  uint64_t bat = static_cast<uint64_t>(blockIdx.z);
  int c0 = static_cast<int>(blockIdx.x) * 32;
  uint64_t r0 = static_cast<uint64_t>(blockIdx.y) * 32ull;

  for (int k = 0; k < 32; k += 8) {
    int c = c0 + static_cast<int>(threadIdx.y + k);
    uint64_t r = r0 + static_cast<uint64_t>(threadIdx.x);
    float v = 0.0f;
    if (c < I && r < pr1) v = ccm[(bat * static_cast<uint64_t>(I) + static_cast<uint64_t>(c)) * pr1 + r];
    tile[threadIdx.y + k][threadIdx.x] = v;
  }
  __syncthreads();

  for (int k = 0; k < 32; k += 8) {
    uint64_t r = r0 + static_cast<uint64_t>(threadIdx.y + k);
    int c = c0 + static_cast<int>(threadIdx.x);
    if (r < pr1 && c < I) {
      center[(bat * pr1 + r) * static_cast<uint64_t>(I) + static_cast<uint64_t>(c)] = tile[threadIdx.x][threadIdx.y + k];
    }
  }
}

__global__ void af2_tri_split_dcenter_tiled(const float* __restrict__ dcenter, float* __restrict__ dccm,
                                            uint64_t pr1, int I) {
  __shared__ float tile[32][33];
  uint64_t bat = static_cast<uint64_t>(blockIdx.z);
  int c0 = static_cast<int>(blockIdx.x) * 32;
  uint64_t r0 = static_cast<uint64_t>(blockIdx.y) * 32ull;

  for (int k = 0; k < 32; k += 8) {
    uint64_t r = r0 + static_cast<uint64_t>(threadIdx.y + k);
    int c = c0 + static_cast<int>(threadIdx.x);
    float v = 0.0f;
    if (r < pr1 && c < I) v = dcenter[(bat * pr1 + r) * static_cast<uint64_t>(I) + static_cast<uint64_t>(c)];
    tile[threadIdx.y + k][threadIdx.x] = v;
  }
  __syncthreads();

  for (int k = 0; k < 32; k += 8) {
    int c = c0 + static_cast<int>(threadIdx.y + k);
    uint64_t r = r0 + static_cast<uint64_t>(threadIdx.x);
    if (c < I && r < pr1) {
      dccm[(bat * static_cast<uint64_t>(I) + static_cast<uint64_t>(c)) * pr1 + r] = tile[threadIdx.x][threadIdx.y + k];
    }
  }
}

__global__ void af2_tri_merge_gate_bwd_tiled(const float* __restrict__ dA, const float* __restrict__ dB,
                                             const float* __restrict__ proj, const float* __restrict__ gate,
                                             const float* __restrict__ mask,
                                             float* __restrict__ dproj, float* __restrict__ dgp,
                                             uint64_t pr1, int I, int has_mask) {
  __shared__ float tile[32][33];
  int I2 = 2 * I;
  uint64_t bat = static_cast<uint64_t>(blockIdx.z);
  int c0 = static_cast<int>(blockIdx.x) * 32;
  uint64_t r0 = static_cast<uint64_t>(blockIdx.y) * 32ull;

  for (int k = 0; k < 32; k += 8) {
    int c = c0 + static_cast<int>(threadIdx.y + k);
    uint64_t r = r0 + static_cast<uint64_t>(threadIdx.x);
    float d = 0.0f;
    if (c < I2 && r < pr1) {
      if (c < I) d = dA[(bat * static_cast<uint64_t>(I) + static_cast<uint64_t>(c)) * pr1 + r];
      else d = dB[(bat * static_cast<uint64_t>(I) + static_cast<uint64_t>(c - I)) * pr1 + r];
    }
    tile[threadIdx.y + k][threadIdx.x] = d;
  }
  __syncthreads();

  for (int k = 0; k < 32; k += 8) {
    uint64_t r = r0 + static_cast<uint64_t>(threadIdx.y + k);
    int c = c0 + static_cast<int>(threadIdx.x);
    if (r < pr1 && c < I2) {
      uint64_t gr = bat * pr1 + r;
      uint64_t idx = gr * static_cast<uint64_t>(I2) + static_cast<uint64_t>(c);
      float d = tile[threadIdx.x][threadIdx.y + k];
      float sg = gate[idx];
      float m = has_mask ? mask[gr] : 1.0f;
      dproj[idx] = d * sg * m;
      dgp[idx] = d * proj[idx] * sg * (1.0f - sg);
    }
  }
}

// OPM helpers
__global__ void af2_opm_transpose_wo(const float* __restrict__ wo, float* __restrict__ wt, int O, int Cz) {
  uint64_t total = static_cast<uint64_t>(O) * O * Cz;
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  int z = static_cast<int>(tid % static_cast<uint64_t>(Cz));
  uint64_t r = tid / static_cast<uint64_t>(Cz);
  int e = static_cast<int>(r % static_cast<uint64_t>(O));
  int c = static_cast<int>(r / static_cast<uint64_t>(O));
  wt[(static_cast<uint64_t>(e) * O + c) * Cz + z] = wo[tid];
}

__global__ void af2_opm_permute_u(const float* __restrict__ src, float* __restrict__ dst,
                                  int batch, int S, int L, int O, int Cz, int back) {
  uint64_t per = static_cast<uint64_t>(S) * L * O * Cz;
  uint64_t total = static_cast<uint64_t>(batch) * per;
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  uint64_t bat = tid / per;
  uint64_t loc = tid % per;
  int z = static_cast<int>(loc % static_cast<uint64_t>(Cz));
  uint64_t r = loc / static_cast<uint64_t>(Cz);
  int c = static_cast<int>(r % static_cast<uint64_t>(O));
  r /= static_cast<uint64_t>(O);
  int j = static_cast<int>(r % static_cast<uint64_t>(L));
  int s = static_cast<int>(r / static_cast<uint64_t>(L));
  uint64_t q = bat * per + (((static_cast<uint64_t>(s) * O + c) * L + j) * Cz + z);
  if (back) dst[tid] = src[q];
  else dst[q] = src[tid];
}

__global__ void af2_opm_norm_batch(const float* __restrict__ mask, float* __restrict__ norm,
                                   int batch, int S, int L, int clamp_one) {
  uint64_t pr1 = static_cast<uint64_t>(L) * L;
  uint64_t total = static_cast<uint64_t>(batch) * pr1;
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  uint64_t bat = tid / pr1;
  uint64_t rem = tid % pr1;
  int i = static_cast<int>(rem / static_cast<uint64_t>(L));
  int j = static_cast<int>(rem % static_cast<uint64_t>(L));
  const float* mb = mask + bat * static_cast<uint64_t>(S) * L;
  float s = 0.0f;
  for (int a = 0; a < S; ++a) s += mb[static_cast<uint64_t>(a) * L + i] * mb[static_cast<uint64_t>(a) * L + j];
  norm[tid] = clamp_one ? fmaxf(s, 1.0f) : (1e-3f + s);
}

__global__ void af2_outer_to_pair(const float* __restrict__ o2, float* __restrict__ op,
                                  int L, int O, int back) {
  uint64_t total = static_cast<uint64_t>(L) * L * O * O;
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  int e = static_cast<int>(tid % static_cast<uint64_t>(O));
  uint64_t r = tid / static_cast<uint64_t>(O);
  int c = static_cast<int>(r % static_cast<uint64_t>(O));
  r /= static_cast<uint64_t>(O);
  int j = static_cast<int>(r % static_cast<uint64_t>(L));
  int i = static_cast<int>(r / static_cast<uint64_t>(L));
  uint64_t q = ((static_cast<uint64_t>(i) * O + c) * L + j) * O + e;
  if (back) op[q] = o2[tid];
  else op[tid] = o2[q];
}

// ----------------------------------------------------------------------------
// 4. Attention Gating & SDPA Softmax Forward/Backward (Wave64/Wave32-safe)
// ----------------------------------------------------------------------------

__global__ void af2_gate_fwd_ld(float* __restrict__ qkvg, const float* __restrict__ bg,
                                uint64_t rows, int HD, int ld, int off) {
  uint64_t total = rows * static_cast<uint64_t>(HD);
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  uint64_t r = tid / static_cast<uint64_t>(HD);
  int c = static_cast<int>(tid % static_cast<uint64_t>(HD));
  uint64_t idx = r * static_cast<uint64_t>(ld) + static_cast<uint64_t>(off) + static_cast<uint64_t>(c);
  float v = qkvg[idx] + bg[c];
  qkvg[idx] = 1.0f / (1.0f + expf(-v));
}

__global__ void af2_gate_mul_ld(float* __restrict__ og, const float* __restrict__ o,
                                const float* __restrict__ qkvg,
                                uint64_t rows, int HD, int ld, int off) {
  uint64_t total = rows * static_cast<uint64_t>(HD);
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  uint64_t r = tid / static_cast<uint64_t>(HD);
  int c = static_cast<int>(tid % static_cast<uint64_t>(HD));
  og[tid] = o[tid] * qkvg[r * static_cast<uint64_t>(ld) + static_cast<uint64_t>(off) + static_cast<uint64_t>(c)];
}

__global__ void af2_gate_mul_ld_f16(__half* __restrict__ og16, const float* __restrict__ o,
                                    const float* __restrict__ qkvg, const float* __restrict__ bg,
                                    uint64_t rows, int HD, int ld, int off) {
  uint64_t total = rows * static_cast<uint64_t>(HD);
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  uint64_t r = tid / static_cast<uint64_t>(HD);
  int c = static_cast<int>(tid % static_cast<uint64_t>(HD));
  float g = 1.0f / (1.0f + expf(-(qkvg[r * static_cast<uint64_t>(ld) + static_cast<uint64_t>(off) + c] + bg[c])));
  float v = o[tid] * g;
  og16[tid] = __float2half(af2_clamp_f(v, -65504.0f, 65504.0f));
}

__global__ void af2_gate_bwd_ld(const float* __restrict__ dog, const float* __restrict__ o,
                                const float* __restrict__ qkvg, float* __restrict__ dO,
                                float* __restrict__ dqkvg,
                                uint64_t rows, int HD, int ld, int off) {
  uint64_t total = rows * static_cast<uint64_t>(HD);
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  uint64_t r = tid / static_cast<uint64_t>(HD);
  int c = static_cast<int>(tid % static_cast<uint64_t>(HD));
  uint64_t gi = r * static_cast<uint64_t>(ld) + static_cast<uint64_t>(off) + static_cast<uint64_t>(c);
  float s = qkvg[gi];
  float g = dog[tid];
  dO[tid] = g * s;
  dqkvg[gi] = g * o[tid] * s * (1.0f - s);
}

__global__ void af2_pack_roles(float* __restrict__ W, const float* __restrict__ w0,
                               const float* __restrict__ w1, const float* __restrict__ w2,
                               const float* __restrict__ w3, int C, int HD, int roles) {
  uint64_t total = static_cast<uint64_t>(C) * roles * HD;
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  int j = static_cast<int>(tid % static_cast<uint64_t>(HD));
  uint64_t r = tid / static_cast<uint64_t>(HD);
  int role = static_cast<int>(r % static_cast<uint64_t>(roles));
  int c = static_cast<int>(r / static_cast<uint64_t>(roles));
  uint64_t src_idx = static_cast<uint64_t>(c) * HD + j;
  float v = 0.0f;
  if (role == 0) v = w0[src_idx];
  else if (role == 1) v = w1[src_idx];
  else if (role == 2) v = w2[src_idx];
  else v = w3[src_idx];
  W[tid] = v;
}

struct SdpaParams {
  int32_t nb;
  int32_t b0;
  int32_t H;
  int32_t Q;
  int32_t K;
  int32_t has_mask;
  int32_t has_bias;
  int32_t bdiv;
  int32_t num_groups;
  int32_t clip;
};

__global__ void af2_sdpa_softmax_bias(float* __restrict__ S, const float* __restrict__ keyMask,
                                      const float* __restrict__ bias, SdpaParams p) {
  uint64_t row = static_cast<uint64_t>(blockIdx.x);
  uint64_t total_rows = static_cast<uint64_t>(p.nb) * p.H * p.Q;
  if (row >= total_rows) return;
  int q = static_cast<int>(row % static_cast<uint64_t>(p.Q));
  int h = static_cast<int>((row / static_cast<uint64_t>(p.Q)) % static_cast<uint64_t>(p.H));
  int b = p.b0 + static_cast<int>(row / (static_cast<uint64_t>(p.Q) * p.H));
  int K = p.K;

  float* s = S + row * static_cast<uint64_t>(K);
  const float* m = p.has_mask ? (keyMask + static_cast<uint64_t>(b) * K) : nullptr;
  int grp = (p.bdiv > 0) ? (b / p.bdiv) : 0;
  uint64_t boff = (((static_cast<uint64_t>(grp) * p.H + h) * p.Q + q) * K);
  const float* nb = p.has_bias ? (bias + boff) : nullptr;

  __shared__ float smem1[kMaxWavesPerBlock];
  __shared__ float smem2[kMaxWavesPerBlock];

  float mx = -INFINITY;
  for (int k = static_cast<int>(threadIdx.x); k < K; k += static_cast<int>(blockDim.x)) {
    float v = s[k];
    if (m) v += 1e9f * (m[k] - 1.0f);
    if (nb) v += nb[k];
    if (p.clip) v = af2_clamp_f(v, -1e8f, 1e8f);
    s[k] = v;
    mx = fmaxf(mx, v);
  }
  float gmx = vprot_block_reduce_max(mx, smem1);

  float sum = 0.0f;
  for (int k = static_cast<int>(threadIdx.x); k < K; k += static_cast<int>(blockDim.x)) {
    float e = expf(s[k] - gmx);
    s[k] = e;
    sum += e;
  }
  float tot = vprot_block_reduce_sum(sum, smem2);
  float inv = (tot > 0.0f) ? (1.0f / tot) : 0.0f;

  for (int k = static_cast<int>(threadIdx.x); k < K; k += static_cast<int>(blockDim.x)) s[k] *= inv;
}

__global__ void af2_sdpa_softmax_bias_f16(float* __restrict__ S, __half* __restrict__ S16,
                                          const float* __restrict__ keyMask,
                                          const float* __restrict__ bias, SdpaParams p) {
  uint64_t row = static_cast<uint64_t>(blockIdx.x);
  uint64_t total_rows = static_cast<uint64_t>(p.nb) * p.H * p.Q;
  if (row >= total_rows) return;
  int q = static_cast<int>(row % static_cast<uint64_t>(p.Q));
  int h = static_cast<int>((row / static_cast<uint64_t>(p.Q)) % static_cast<uint64_t>(p.H));
  int b = p.b0 + static_cast<int>(row / (static_cast<uint64_t>(p.Q) * p.H));
  int K = p.K;

  float* s = S + row * static_cast<uint64_t>(K);
  __half* s16 = S16 + row * static_cast<uint64_t>(K);
  const float* m = p.has_mask ? (keyMask + static_cast<uint64_t>(b) * K) : nullptr;
  int grp = (p.bdiv > 0) ? (b / p.bdiv) : 0;
  uint64_t boff = (((static_cast<uint64_t>(grp) * p.H + h) * p.Q + q) * K);
  const float* nb = p.has_bias ? (bias + boff) : nullptr;

  __shared__ float smem1[kMaxWavesPerBlock];
  __shared__ float smem2[kMaxWavesPerBlock];

  float mx = -INFINITY;
  for (int k = static_cast<int>(threadIdx.x); k < K; k += static_cast<int>(blockDim.x)) {
    float v = s[k];
    if (m) v += 1e9f * (m[k] - 1.0f);
    if (nb) v += nb[k];
    if (p.clip) v = af2_clamp_f(v, -1e8f, 1e8f);
    s[k] = v;
    mx = fmaxf(mx, v);
  }
  float gmx = vprot_block_reduce_max(mx, smem1);

  float sum = 0.0f;
  for (int k = static_cast<int>(threadIdx.x); k < K; k += static_cast<int>(blockDim.x)) {
    float e = expf(s[k] - gmx);
    s[k] = e;
    sum += e;
  }
  float tot = vprot_block_reduce_sum(sum, smem2);
  float inv = (tot > 0.0f) ? (1.0f / tot) : 0.0f;

  for (int k = static_cast<int>(threadIdx.x); k < K; k += static_cast<int>(blockDim.x)) {
    s16[k] = __float2half(s[k] * inv);
  }
}

__global__ void af2_sdpa_softmax_bwd(float* __restrict__ dP, const float* __restrict__ P, SdpaParams p) {
  uint64_t row = static_cast<uint64_t>(blockIdx.x);
  uint64_t total_rows = static_cast<uint64_t>(p.nb) * p.H * p.Q;
  if (row >= total_rows) return;
  int K = p.K;
  float* d = dP + row * static_cast<uint64_t>(K);
  const float* pr = P + row * static_cast<uint64_t>(K);

  __shared__ float smem[kMaxWavesPerBlock];
  float acc = 0.0f;
  for (int k = static_cast<int>(threadIdx.x); k < K; k += static_cast<int>(blockDim.x)) acc += d[k] * pr[k];
  float dot = vprot_block_reduce_sum(acc, smem);

  for (int k = static_cast<int>(threadIdx.x); k < K; k += static_cast<int>(blockDim.x)) {
    d[k] = pr[k] * (d[k] - dot);
  }
}

__global__ void af2_sdpa_bias_grad_reduce(const float* __restrict__ dS, float* __restrict__ dnb, SdpaParams p) {
  uint64_t per_grp = static_cast<uint64_t>(p.H) * p.Q * p.K;
  uint64_t total = static_cast<uint64_t>(p.num_groups) * per_grp;
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  int grp = static_cast<int>(tid / per_grp);
  uint64_t loc = tid % per_grp;

  int b_start = p.b0 > grp * p.bdiv ? p.b0 : grp * p.bdiv;
  int b_end = (p.b0 + p.nb) < ((grp + 1) * p.bdiv) ? (p.b0 + p.nb) : ((grp + 1) * p.bdiv);
  if (b_start >= b_end) return;

  float sum = 0.0f;
  for (int b = b_start; b < b_end; ++b) {
    int bl = b - p.b0;
    sum += dS[static_cast<uint64_t>(bl) * per_grp + loc];
  }
  dnb[tid] += sum;
}

// ----------------------------------------------------------------------------
// 5. Global Column Attention (Extra-MSA)
// ----------------------------------------------------------------------------

__global__ void af2_ga_fwd(const float* __restrict__ x, const float* __restrict__ mask,
                           const float* __restrict__ wq, const float* __restrict__ k,
                           const float* __restrict__ v, float* __restrict__ q,
                           float* __restrict__ w, float* __restrict__ wa,
                           int B, int S, int C, int H, int D) {
  int b = static_cast<int>(blockIdx.x);
  if (b >= B) return;
  int HD = H * D;
  const float* xb = x + static_cast<uint64_t>(b) * S * C;
  const float* mb = mask + static_cast<uint64_t>(b) * S;

  __shared__ float qa[256];
  __shared__ float qs[256];

  float msum = 0.0f;
  for (int s = 0; s < S; ++s) msum += mb[s];
  for (int c = static_cast<int>(threadIdx.x); c < C; c += static_cast<int>(blockDim.x)) {
    float a = 0.0f;
    for (int s = 0; s < S; ++s) a += mb[s] * xb[static_cast<uint64_t>(s) * C + c];
    qa[c] = a / (msum + 1e-10f);
  }
  __syncthreads();

  float scale = rsqrtf(static_cast<float>(D));
  for (int t = static_cast<int>(threadIdx.x); t < HD; t += static_cast<int>(blockDim.x)) {
    float a = 0.0f;
    for (int c = 0; c < C; ++c) a += qa[c] * wq[static_cast<uint64_t>(c) * HD + t];
    float sv = a * scale;
    qs[t] = sv;
    q[static_cast<uint64_t>(b) * HD + t] = sv;
  }
  __syncthreads();

  for (int h = static_cast<int>(threadIdx.x); h < H; h += static_cast<int>(blockDim.x)) {
    float* wr = w + (static_cast<uint64_t>(b) * H + h) * S;
    float mx = -INFINITY;
    for (int s = 0; s < S; ++s) {
      float a = 0.0f;
      for (int d = 0; d < D; ++d) a += qs[h * D + d] * k[(static_cast<uint64_t>(b) * S + s) * D + d];
      a += 1e9f * (mb[s] - 1.0f);
      wr[s] = a;
      mx = fmaxf(mx, a);
    }
    float sum = 0.0f;
    for (int s = 0; s < S; ++s) { float e = expf(wr[s] - mx); wr[s] = e; sum += e; }
    float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int s = 0; s < S; ++s) wr[s] *= inv;
    for (int d = 0; d < D; ++d) {
      float a = 0.0f;
      for (int s = 0; s < S; ++s) a += wr[s] * v[(static_cast<uint64_t>(b) * S + s) * D + d];
      wa[(static_cast<uint64_t>(b) * H + h) * D + d] = a;
    }
  }
}

__global__ void af2_ga_mix(const float* __restrict__ wa, const float* __restrict__ g,
                           float* __restrict__ y, int B, int S, int HD) {
  uint64_t total = static_cast<uint64_t>(B) * S * HD;
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  int hd = static_cast<int>(tid % static_cast<uint64_t>(HD));
  uint64_t bs = tid / static_cast<uint64_t>(HD);
  int b = static_cast<int>(bs / static_cast<uint64_t>(S));
  y[tid] = wa[static_cast<uint64_t>(b) * HD + hd] * g[tid];
}

__global__ void af2_ga_mix_bwd(const float* __restrict__ dy, const float* __restrict__ wa,
                               const float* __restrict__ g, float* __restrict__ dwa,
                               float* __restrict__ dgp, int B, int S, int HD) {
  uint64_t total = static_cast<uint64_t>(B) * HD;
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  int b = static_cast<int>(tid / static_cast<uint64_t>(HD));
  int hd = static_cast<int>(tid % static_cast<uint64_t>(HD));
  float a = 0.0f;
  float wv = wa[tid];
  for (int s = 0; s < S; ++s) {
    uint64_t idx = (static_cast<uint64_t>(b) * S + s) * HD + hd;
    float gv = g[idx];
    float dv = dy[idx];
    a += dv * gv;
    dgp[idx] = dv * wv * gv * (1.0f - gv);
  }
  dwa[tid] = a;
}

__global__ void af2_ga_bwd(const float* __restrict__ q, const float* __restrict__ k,
                           const float* __restrict__ v, const float* __restrict__ w,
                           const float* __restrict__ dwa, float* __restrict__ dq,
                           float* __restrict__ dk, float* __restrict__ dv,
                           float* __restrict__ dsAll, int B, int S, int H, int D) {
  int b = static_cast<int>(blockIdx.x);
  if (b >= B) return;
  float* ds = dsAll + static_cast<uint64_t>(b) * H * S;

  for (int t = static_cast<int>(threadIdx.x); t < H * S; t += static_cast<int>(blockDim.x)) {
    int h = t / S, s = t % S;
    float dp = 0.0f;
    for (int d = 0; d < D; ++d) {
      dp += dwa[(static_cast<uint64_t>(b) * H + h) * D + d] *
            v[(static_cast<uint64_t>(b) * S + s) * D + d];
    }
    ds[t] = dp;
  }
  __syncthreads();

  for (int h = static_cast<int>(threadIdx.x); h < H; h += static_cast<int>(blockDim.x)) {
    const float* wr = w + (static_cast<uint64_t>(b) * H + h) * S;
    float a = 0.0f;
    for (int s = 0; s < S; ++s) a += ds[h * S + s] * wr[s];
    for (int s = 0; s < S; ++s) ds[h * S + s] = wr[s] * (ds[h * S + s] - a);
  }
  __syncthreads();

  for (int t = static_cast<int>(threadIdx.x); t < H * D; t += static_cast<int>(blockDim.x)) {
    int h = t / D, d = t % D;
    float a = 0.0f;
    for (int s = 0; s < S; ++s) a += ds[h * S + s] * k[(static_cast<uint64_t>(b) * S + s) * D + d];
    dq[static_cast<uint64_t>(b) * (H * D) + t] = a;
  }
  for (int t = static_cast<int>(threadIdx.x); t < S * D; t += static_cast<int>(blockDim.x)) {
    int s = t / D, d = t % D;
    float ak = 0.0f, av = 0.0f;
    for (int h = 0; h < H; ++h) {
      ak += ds[h * S + s] * q[(static_cast<uint64_t>(b) * H + h) * D + d];
      av += w[(static_cast<uint64_t>(b) * H + h) * S + s] *
            dwa[(static_cast<uint64_t>(b) * H + h) * D + d];
    }
    dk[(static_cast<uint64_t>(b) * S + s) * D + d] = ak;
    dv[(static_cast<uint64_t>(b) * S + s) * D + d] = av;
  }
}

__global__ void af2_mask_sum(const float* __restrict__ mask, float* __restrict__ msum, int B, int S) {
  int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (tid >= B) return;
  float s = 0.0f;
  for (int a = 0; a < S; ++a) s += mask[static_cast<uint64_t>(tid) * S + a];
  msum[tid] = s;
}

__global__ void af2_ga_mean_bwd(const float* __restrict__ mask, const float* __restrict__ msum,
                                const float* __restrict__ dqa, float* __restrict__ dx,
                                int B, int S, int C) {
  uint64_t total = static_cast<uint64_t>(B) * S * C;
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  int c = static_cast<int>(tid % static_cast<uint64_t>(C));
  uint64_t bs = tid / static_cast<uint64_t>(C);
  int b = static_cast<int>(bs / static_cast<uint64_t>(S));
  dx[tid] += mask[bs] / (msum[b] + 1e-10f) * dqa[static_cast<uint64_t>(b) * C + c];
}

// ----------------------------------------------------------------------------
// 6. Counter-Hash Dropout (Exact mix64 match to af2.cuh & af2sm.cuh)
// ----------------------------------------------------------------------------

__device__ __forceinline__ uint64_t af2_mix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

__global__ void af2_evo_dropout(float* __restrict__ x, uint64_t seed, int batch,
                                int A, int B, int C, int perRow, int trans, float rate) {
  uint64_t per = static_cast<uint64_t>(A) * B;
  uint64_t total = static_cast<uint64_t>(batch) * per * C;
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  int c = static_cast<int>(tid % static_cast<uint64_t>(C));
  uint64_t r = tid / static_cast<uint64_t>(C);
  uint64_t bat = r / per;
  uint64_t rem = r % per;
  int a, b;
  if (trans) { a = static_cast<int>(rem % static_cast<uint64_t>(A)); b = static_cast<int>(rem / static_cast<uint64_t>(A)); }
  else { a = static_cast<int>(rem / static_cast<uint64_t>(B)); b = static_cast<int>(rem % static_cast<uint64_t>(B)); }
  uint64_t key = perRow
      ? (static_cast<uint64_t>(b) * C + c)
      : ((static_cast<uint64_t>(a) * C + c) | (1ull << 62));
  uint64_t seedB = bat ? af2_mix64(seed ^ bat * 0x517cc1b727220a95ull) : seed;
  float u = static_cast<float>(af2_mix64(seedB ^ af2_mix64(key)) >> 40) * (1.0f / 16777216.0f);
  x[tid] = (u < rate) ? 0.0f : (x[tid] / (1.0f - rate));
}

__global__ void af2_sm_dropout(float* __restrict__ x, uint64_t n, uint64_t seed, float rate) {
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= n) return;
  float u = static_cast<float>(af2_mix64(seed ^ af2_mix64(tid)) >> 40) * (1.0f / 16777216.0f);
  x[tid] = (u < rate) ? 0.0f : (x[tid] / (1.0f - rate));
}

// ----------------------------------------------------------------------------
// 7. Embedder & Input Backward Kernels
// ----------------------------------------------------------------------------

__global__ void af2_embed_pair(const int32_t* __restrict__ aatype, const int32_t* __restrict__ ri,
                               const int32_t* __restrict__ offset, const int32_t* __restrict__ asym,
                               const int32_t* __restrict__ entity, const int32_t* __restrict__ sym,
                               const float* __restrict__ prevPos,
                               const float* __restrict__ left, const float* __restrict__ leftB,
                               const float* __restrict__ right, const float* __restrict__ rightB,
                               const float* __restrict__ dg, const float* __restrict__ dgB,
                               const float* __restrict__ relW, const float* __restrict__ relB,
                               const float* __restrict__ prevLn, float* __restrict__ pair,
                               int L, int Cz, int multimer, int has_target_feat, int has_offset) {
  uint64_t total = static_cast<uint64_t>(L) * L * Cz;
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  int c = static_cast<int>(tid % static_cast<uint64_t>(Cz));
  uint64_t ij = tid / static_cast<uint64_t>(Cz);
  int i = static_cast<int>(ij / static_cast<uint64_t>(L));
  int j = static_cast<int>(ij % static_cast<uint64_t>(L));

  int ai_pb = (aatype[i] == 7) ? 1 : 3;
  int aj_pb = (aatype[j] == 7) ? 1 : 3;
  float d2 = 0.0f;
  for (int k = 0; k < 3; ++k) {
    float d = prevPos[(static_cast<uint64_t>(i) * 37ull + ai_pb) * 3ull + k] -
              prevPos[(static_cast<uint64_t>(j) * 37ull + aj_pb) * 3ull + k];
    d2 += d * d;
  }
  int bin = -1;
  for (int b = 0; b < 15; ++b) {
    float lo = 3.25f + (20.75f - 3.25f) * static_cast<float>(b) / 14.0f;
    float hi = (b + 1 < 15) ? (3.25f + (20.75f - 3.25f) * static_cast<float>(b + 1) / 14.0f) : 0.0f;
    float lower = lo * lo;
    float upper = (b + 1 < 15) ? (hi * hi) : 1e8f;
    if (d2 > lower && d2 < upper) bin = b;
  }
  int off = has_offset ? offset[static_cast<uint64_t>(i) * L + j] : (ri[i] - ri[j]);
  int clipped = af2_clamp_i(off + 32, 0, 64);
  int r0 = (asym[i] == asym[j])
      ? clipped
      : (multimer ? 65 : (has_offset ? clipped : ((asym[i] > asym[j]) ? 64 : 0)));
  int r1 = -1, r2 = -1;
  if (multimer) {
    bool same = (entity[i] == entity[j]);
    if (same) r1 = 66;
    r2 = 67 + (same ? af2_clamp_i(sym[i] - sym[j] + 2, 0, 4) : 5);
  }

  float v = 0.0f;
  if (has_target_feat) {
    v = left[static_cast<uint64_t>(i) * Cz + c] + right[static_cast<uint64_t>(j) * Cz + c];
  } else {
    int ai = af2_clamp_i(aatype[i], 0, 20);
    int aj = af2_clamp_i(aatype[j], 0, 20);
    v = left[static_cast<uint64_t>(ai) * Cz + c] + leftB[c] +
        right[static_cast<uint64_t>(aj) * Cz + c] + rightB[c];
  }
  v += ((bin >= 0) ? dg[static_cast<uint64_t>(bin) * Cz + c] : 0.0f) + dgB[c];
  v += prevLn[tid];
  v += relW[static_cast<uint64_t>(r0) * Cz + c] +
       ((r1 >= 0) ? relW[static_cast<uint64_t>(r1) * Cz + c] : 0.0f) +
       ((r2 >= 0) ? relW[static_cast<uint64_t>(r2) * Cz + c] : 0.0f) +
       relB[c];
  pair[tid] = v;
}

__global__ void af2_msa_add_cont(float* __restrict__ msa, const float* __restrict__ oneDAct,
                                 const float* __restrict__ prevLn, uint64_t rows, int L, int C) {
  uint64_t total = rows * static_cast<uint64_t>(C);
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  int c = static_cast<int>(tid % static_cast<uint64_t>(C));
  int i = static_cast<int>((tid / static_cast<uint64_t>(C)) % static_cast<uint64_t>(L));
  float v = oneDAct[static_cast<uint64_t>(i) * C + c];
  if (tid < static_cast<uint64_t>(L) * C) v += prevLn[tid];
  msa[tid] += v;
}

__global__ void af2_extra_feat(const int32_t* __restrict__ codes, const float* __restrict__ hasDel,
                               const float* __restrict__ delVal, float* __restrict__ f, uint64_t rows) {
  uint64_t total = rows * 25ull;
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  uint64_t r = tid / 25ull;
  int k = static_cast<int>(tid % 25ull);
  if (k < 23) f[tid] = (codes[r] == k) ? 1.0f : 0.0f;
  else if (k == 23) f[tid] = hasDel[r];
  else f[tid] = delVal[r];
}

__global__ void af2_sum_msa_rows(const float* __restrict__ dmsa, float* __restrict__ dOneD,
                                 int L, int C, int N) {
  uint64_t total = static_cast<uint64_t>(L) * C;
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  int i = static_cast<int>(tid / static_cast<uint64_t>(C));
  int c = static_cast<int>(tid % static_cast<uint64_t>(C));
  float s = 0.0f;
  for (int r = 0; r < N; ++r) s += dmsa[(static_cast<uint64_t>(r) * L + i) * C + c];
  dOneD[tid] = s;
}

__global__ void af2_sum_pair_lr(const float* __restrict__ dpair, float* __restrict__ dLeft,
                                float* __restrict__ dRight, int L, int C) {
  uint64_t total = static_cast<uint64_t>(L) * C;
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  int idx = static_cast<int>(tid / static_cast<uint64_t>(C));
  int c = static_cast<int>(tid % static_cast<uint64_t>(C));
  float sL = 0.0f, sR = 0.0f;
  for (int k = 0; k < L; ++k) {
    sL += dpair[(static_cast<uint64_t>(idx) * L + k) * C + c];
    sR += dpair[(static_cast<uint64_t>(k) * L + idx) * C + c];
  }
  dLeft[tid] = sL;
  dRight[tid] = sR;
}

// ----------------------------------------------------------------------------
// 8. Templates Kernels
// ----------------------------------------------------------------------------

__device__ __forceinline__ void tmpl_frame_d(const float* p, float* R, float* t) {
  float e0[3], e1[3];
  for (int k = 0; k < 3; ++k) {
    e0[k] = p[6 + k] - p[3 + k];
    e1[k] = p[k] - p[3 + k];
    t[k] = p[3 + k];
  }
  float n0 = rsqrtf(fmaxf(e0[0]*e0[0] + e0[1]*e0[1] + e0[2]*e0[2], 1e-12f));
  for (int k = 0; k < 3; ++k) e0[k] *= n0;
  float c = e1[0]*e0[0] + e1[1]*e0[1] + e1[2]*e0[2];
  for (int k = 0; k < 3; ++k) e1[k] -= c * e0[k];
  float n1 = rsqrtf(fmaxf(e1[0]*e1[0] + e1[1]*e1[1] + e1[2]*e1[2], 1e-12f));
  for (int k = 0; k < 3; ++k) e1[k] *= n1;
  float e2[3] = {
      e0[1]*e1[2] - e0[2]*e1[1],
      e0[2]*e1[0] - e0[0]*e1[2],
      e0[0]*e1[1] - e0[1]*e1[0]
  };
  for (int k = 0; k < 3; ++k) {
    R[k * 3] = e0[k]; R[k * 3 + 1] = e1[k]; R[k * 3 + 2] = e2[k];
  }
}

__global__ void af2_tmpl_pair_feat(const int32_t* __restrict__ tAatype, const float* __restrict__ tPos,
                                   const float* __restrict__ tMask, const int32_t* __restrict__ asymId,
                                   float* __restrict__ F, int L, int multimer, int mask_interchain, int has_asym) {
  uint64_t total = static_cast<uint64_t>(L) * L;
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  int i = static_cast<int>(tid / static_cast<uint64_t>(L));
  int j = static_cast<int>(tid % static_cast<uint64_t>(L));
  bool sameChain = (!mask_interchain || !has_asym || asymId[i] == asymId[j]);
  int rawAi = tAatype[i], rawAj = tAatype[j];
  int pi = (rawAi == 7) ? 1 : 3;
  int pj = (rawAj == 7) ? 1 : 3;
  float pb = sameChain ? (tMask[static_cast<uint64_t>(i) * 37ull + pi] * tMask[static_cast<uint64_t>(j) * 37ull + pj]) : 0.0f;
  float d2 = 0.0f;
  for (int k = 0; k < 3; ++k) {
    float d = tPos[(static_cast<uint64_t>(i) * 37ull + pi) * 3ull + k] -
              tPos[(static_cast<uint64_t>(j) * 37ull + pj) * 3ull + k];
    d2 += d * d;
  }
  int dbin = -1;
  if ((!multimer || pb != 0.0f) && sameChain) {
    for (int b = 0; b < 39; ++b) {
      float lo = 3.25f + (50.75f - 3.25f) * static_cast<float>(b) / 38.0f;
      float hi = 3.25f + (50.75f - 3.25f) * static_cast<float>(b + 1) / 38.0f;
      if (d2 > lo * lo && d2 < ((b + 1 < 39) ? (hi * hi) : 1e8f)) { dbin = b; break; }
    }
  }
  float bbm_i = tMask[static_cast<uint64_t>(i) * 37ull] * tMask[static_cast<uint64_t>(i) * 37ull + 1ull] * tMask[static_cast<uint64_t>(i) * 37ull + 2ull];
  float bbm_j = tMask[static_cast<uint64_t>(j) * 37ull] * tMask[static_cast<uint64_t>(j) * 37ull + 1ull] * tMask[static_cast<uint64_t>(j) * 37ull + 2ull];
  int ai = af2_clamp_i(rawAi, 0, 21), aj = af2_clamp_i(rawAj, 0, 21);
  float* f = F + tid * 88ull;
  for (int k = 0; k < 88; ++k) f[k] = 0.0f;
  if (multimer) {
    float R[9], ti[3], tj[3], Rj[9];
    tmpl_frame_d(tPos + static_cast<uint64_t>(i) * 111ull, R, ti);
    tmpl_frame_d(tPos + static_cast<uint64_t>(j) * 111ull, Rj, tj);
    float d[3] = {tj[0] - ti[0], tj[1] - ti[1], tj[2] - ti[2]};
    float v[3];
    for (int a = 0; a < 3; ++a) v[a] = R[a] * d[0] + R[3 + a] * d[1] + R[6 + a] * d[2];
    float nv = rsqrtf(fmaxf(v[0]*v[0] + v[1]*v[1] + v[2]*v[2], 1e-12f));
    float bb = sameChain ? sqrtf(bbm_i * bbm_j) : 0.0f;
    if (dbin >= 0) f[dbin] = pb;
    f[39] = pb; f[40 + aj] = 1.0f; f[62 + ai] = 1.0f;
    f[84] = v[0] * nv * bb; f[85] = v[1] * nv * bb; f[86] = v[2] * nv * bb; f[87] = bb;
  } else {
    float bb = sameChain ? (bbm_i * bbm_j) : 0.0f;
    if (dbin >= 0) f[dbin] = pb * bb;
    f[39] = pb * bb; f[40 + aj] = bb; f[62 + ai] = bb; f[87] = bb;
  }
}

__global__ void af2_relu_mean_fwd(const float* __restrict__ x, float* __restrict__ y, float a, uint64_t n) {
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid < n) y[tid] = fmaxf(0.0f, x[tid] * a);
}

__global__ void af2_relu_mean_bwd(const float* __restrict__ x, float* __restrict__ d, float a, uint64_t n) {
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid < n) d[tid] = (x[tid] * a > 0.0f) ? (d[tid] * a) : 0.0f;
}

__global__ void af2_tmpl_point_attn_fwd(const float* __restrict__ q, const float* __restrict__ k,
                                        const float* __restrict__ v, float* __restrict__ w,
                                        float* __restrict__ o, uint64_t pairs, int T, int H, int D) {
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= pairs * static_cast<uint64_t>(H)) return;
  uint64_t pr = tid / static_cast<uint64_t>(H);
  int h = static_cast<int>(tid % static_cast<uint64_t>(H));
  uint64_t W = static_cast<uint64_t>(H) * D;
  float* wr = w + tid * static_cast<uint64_t>(T);
  float mx = -1e30f;
  for (int s = 0; s < T; ++s) {
    float a = 0.0f;
    for (int d = 0; d < D; ++d) {
      a += q[pr * W + h * D + d] * k[(static_cast<uint64_t>(s) * pairs + pr) * W + h * D + d];
    }
    wr[s] = a; mx = fmaxf(mx, a);
  }
  float sum = 0.0f;
  for (int s = 0; s < T; ++s) { wr[s] = expf(wr[s] - mx); sum += wr[s]; }
  for (int s = 0; s < T; ++s) wr[s] /= sum;
  for (int d = 0; d < D; ++d) {
    float a = 0.0f;
    for (int s = 0; s < T; ++s) a += wr[s] * v[(static_cast<uint64_t>(s) * pairs + pr) * W + h * D + d];
    o[pr * W + h * D + d] = a;
  }
}

__global__ void af2_tmpl_point_attn_bwd(const float* __restrict__ q, const float* __restrict__ k,
                                        const float* __restrict__ v, const float* __restrict__ w,
                                        const float* __restrict__ dout, float* __restrict__ dq,
                                        float* __restrict__ dk, float* __restrict__ dv,
                                        uint64_t pairs, int T, int H, int D) {
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= pairs * static_cast<uint64_t>(H)) return;
  uint64_t pr = tid / static_cast<uint64_t>(H);
  int h = static_cast<int>(tid % static_cast<uint64_t>(H));
  uint64_t W = static_cast<uint64_t>(H) * D;
  const float* wr = w + tid * static_cast<uint64_t>(T);
  float dl[16];
  float sw = 0.0f;
  for (int s = 0; s < T; ++s) {
    float a = 0.0f;
    for (int d = 0; d < D; ++d) {
      uint64_t at = (static_cast<uint64_t>(s) * pairs + pr) * W + h * D + d;
      float dov = dout[pr * W + h * D + d];
      a += dov * v[at];
      dv[at] = wr[s] * dov;
    }
    dl[s] = a;
    sw += wr[s] * a;
  }
  for (int d = 0; d < D; ++d) dq[pr * W + h * D + d] = 0.0f;
  for (int s = 0; s < T; ++s) {
    float g = wr[s] * (dl[s] - sw);
    for (int d = 0; d < D; ++d) {
      uint64_t at = (static_cast<uint64_t>(s) * pairs + pr) * W + h * D + d;
      dq[pr * W + h * D + d] += g * k[at];
      dk[at] = g * q[pr * W + h * D + d];
    }
  }
}

// ----------------------------------------------------------------------------
// 9. Structure Module Kernels (Zero Atomics, Wave64/Wave32-safe)
// ----------------------------------------------------------------------------

__device__ __forceinline__ void r_apply_d(const float* r, const float* pt, float* o) {
  for (int a = 0; a < 3; ++a)
    o[a] = r[a * 3] * pt[0] + r[a * 3 + 1] * pt[1] + r[a * 3 + 2] * pt[2] + r[9 + a];
}

__device__ __forceinline__ void r_compose_d(const float* A, const float* B, float* C) {
  float R[9], t[3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      R[i * 3 + j] = A[i * 3] * B[j] + A[i * 3 + 1] * B[3 + j] + A[i * 3 + 2] * B[6 + j];
  r_apply_d(A, B + 9, t);
  for (int k = 0; k < 9; ++k) C[k] = R[k];
  for (int k = 0; k < 3; ++k) C[9 + k] = t[k];
}

__device__ __forceinline__ void r_compose_bwd_d(const float* A, const float* B, const float* dC,
                                                float* dA, float* dB) {
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      float s = 0.0f, u = 0.0f;
      for (int k = 0; k < 3; ++k) {
        s += dC[i * 3 + k] * B[j * 3 + k];
        u += A[k * 3 + i] * dC[k * 3 + j];
      }
      dA[i * 3 + j] += s + dC[9 + i] * B[9 + j];
      dB[i * 3 + j] += u;
    }
  }
  for (int i = 0; i < 3; ++i) {
    dA[9 + i] += dC[9 + i];
    float u = 0.0f;
    for (int k = 0; k < 3; ++k) u += A[k * 3 + i] * dC[9 + k];
    dB[9 + i] += u;
  }
}

__global__ void af2_identity_rigid(float* __restrict__ r, int L) {
  int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= L) return;
  for (int k = 0; k < 12; ++k) r[i * 12 + k] = (k == 0 || k == 4 || k == 8) ? 1.0f : 0.0f;
}

__global__ void af2_to_global(const float* __restrict__ loc, const float* __restrict__ rig,
                              float* __restrict__ g, int L, int H, int P) {
  uint64_t total = static_cast<uint64_t>(L) * H * P;
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  int pt = static_cast<int>(tid % static_cast<uint64_t>(P));
  uint64_t r = tid / static_cast<uint64_t>(P);
  int h = static_cast<int>(r % static_cast<uint64_t>(H));
  int i = static_cast<int>(r / static_cast<uint64_t>(H));
  const float* s = loc + (static_cast<uint64_t>(i) * H + h) * (3 * P);
  float l[3] = {s[pt], s[P + pt], s[2 * P + pt]};
  float R[12];
  for (int k = 0; k < 12; ++k) R[k] = rig[i * 12 + k];
  float o[3];
  r_apply_d(R, l, o);
  for (int a = 0; a < 3; ++a) g[tid * 3ull + a] = o[a];
}

__global__ void af2_to_global_bwd_dloc(const float* __restrict__ rig, const float* __restrict__ dg,
                                       float* __restrict__ dloc, int L, int H, int P) {
  uint64_t total = static_cast<uint64_t>(L) * H * P;
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  int pt = static_cast<int>(tid % static_cast<uint64_t>(P));
  uint64_t r = tid / static_cast<uint64_t>(P);
  int h = static_cast<int>(r % static_cast<uint64_t>(H));
  int i = static_cast<int>(r / static_cast<uint64_t>(H));
  float* ds = dloc + (static_cast<uint64_t>(i) * H + h) * (3 * P);
  const float* R = rig + i * 12;
  float d[3] = {dg[tid * 3ull], dg[tid * 3ull + 1ull], dg[tid * 3ull + 2ull]};
  for (int a = 0; a < 3; ++a) ds[a * P + pt] = R[a] * d[0] + R[3 + a] * d[1] + R[6 + a] * d[2];
}

__global__ void af2_to_global_bwd_drig(const float* __restrict__ loc, const float* __restrict__ dg,
                                       float* __restrict__ drig, int L, int H, int P) {
  int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= L) return;
  float acc[12] = {0,0,0,0,0,0,0,0,0,0,0,0};
  for (int h = 0; h < H; ++h) {
    const float* s = loc + (static_cast<uint64_t>(i) * H + h) * (3 * P);
    for (int pt = 0; pt < P; ++pt) {
      uint64_t idx = (static_cast<uint64_t>(i) * H + h) * P + pt;
      float l[3] = {s[pt], s[P + pt], s[2 * P + pt]};
      float d[3] = {dg[idx * 3ull], dg[idx * 3ull + 1ull], dg[idx * 3ull + 2ull]};
      for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) acc[a * 3 + b] += d[a] * l[b];
        acc[9 + a] += d[a];
      }
    }
  }
  for (int k = 0; k < 12; ++k) drig[i * 12 + k] += acc[k];
}

__global__ void af2_ipa_logits(const float* __restrict__ qs, const float* __restrict__ ks,
                               const float* __restrict__ qp, const float* __restrict__ kp,
                               const float* __restrict__ b2d, const float* __restrict__ w,
                               const float* __restrict__ mask, float* __restrict__ lg,
                               int L, int H, int Cs, int P) {
  uint64_t total = static_cast<uint64_t>(L) * H * L;
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  int k = static_cast<int>(tid % static_cast<uint64_t>(L));
  uint64_t r = tid / static_cast<uint64_t>(L);
  int h = static_cast<int>(r % static_cast<uint64_t>(H));
  int q = static_cast<int>(r / static_cast<uint64_t>(H));
  float sc = 0.0f, d2 = 0.0f;
  for (int c = 0; c < Cs; ++c)
    sc += qs[(static_cast<uint64_t>(q) * H + h) * Cs + c] *
          ks[(static_cast<uint64_t>(k) * H + h) * Cs + c];
  for (int j = 0; j < 3 * P; ++j) {
    float d = qp[(static_cast<uint64_t>(q) * H + h) * (3 * P) + j] -
              kp[(static_cast<uint64_t>(k) * H + h) * (3 * P) + j];
    d2 += d * d;
  }
  float s = sc - 0.5f * w[h] * d2 + b2d[(static_cast<uint64_t>(q) * L + k) * H + h] -
            1e5f * (1.0f - mask[q] * mask[k]);
  lg[tid] = s * sqrtf(1.0f / 3.0f);
}

__global__ void af2_ipa_row_softmax(float* __restrict__ x, int L, int H) {
  uint64_t total_rows = static_cast<uint64_t>(L) * H;
  if (static_cast<uint64_t>(blockIdx.x) >= total_rows) return;
  float* r = x + static_cast<uint64_t>(blockIdx.x) * L;
  __shared__ float smem1[kMaxWavesPerBlock];
  __shared__ float smem2[kMaxWavesPerBlock];

  float mx = -INFINITY;
  for (int j = static_cast<int>(threadIdx.x); j < L; j += static_cast<int>(blockDim.x)) mx = fmaxf(mx, r[j]);
  float gmx = vprot_block_reduce_max(mx, smem1);

  float s = 0.0f;
  for (int j = static_cast<int>(threadIdx.x); j < L; j += static_cast<int>(blockDim.x)) {
    float e = expf(r[j] - gmx);
    r[j] = e;
    s += e;
  }
  float inv = 1.0f / vprot_block_reduce_sum(s, smem2);
  for (int j = static_cast<int>(threadIdx.x); j < L; j += static_cast<int>(blockDim.x)) r[j] *= inv;
}

__global__ void af2_ipa_row_softmax_bwd(const float* __restrict__ a, float* __restrict__ d, int L, int H) {
  uint64_t total_rows = static_cast<uint64_t>(L) * H;
  if (static_cast<uint64_t>(blockIdx.x) >= total_rows) return;
  const float* ar = a + static_cast<uint64_t>(blockIdx.x) * L;
  float* dr = d + static_cast<uint64_t>(blockIdx.x) * L;
  __shared__ float smem[kMaxWavesPerBlock];

  float s = 0.0f;
  for (int j = static_cast<int>(threadIdx.x); j < L; j += static_cast<int>(blockDim.x)) s += ar[j] * dr[j];
  float dot = vprot_block_reduce_sum(s, smem);
  for (int j = static_cast<int>(threadIdx.x); j < L; j += static_cast<int>(blockDim.x)) dr[j] = ar[j] * (dr[j] - dot);
}

__global__ void af2_ipa_logits_bwd_q(const float* __restrict__ dl, const float* __restrict__ ks,
                                     const float* __restrict__ qp, const float* __restrict__ kp,
                                     const float* __restrict__ w, float* __restrict__ dqs,
                                     float* __restrict__ dqp, float* __restrict__ db2d,
                                     int L, int H, int Cs, int P) {
  uint64_t total = static_cast<uint64_t>(L) * H;
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  int h = static_cast<int>(tid % static_cast<uint64_t>(H));
  int q = static_cast<int>(tid / static_cast<uint64_t>(H));
  float c3 = sqrtf(1.0f / 3.0f);
  float* gq = dqs + tid * Cs;
  float* gp = dqp + tid * (3 * P);
  for (int c = 0; c < Cs; ++c) gq[c] = 0.0f;
  for (int j = 0; j < 3 * P; ++j) gp[j] = 0.0f;
  float wh = w[h];
  for (int k = 0; k < L; ++k) {
    float s = dl[tid * L + k] * c3;
    db2d[(static_cast<uint64_t>(q) * L + k) * H + h] += s;
    const float* kk = ks + (static_cast<uint64_t>(k) * H + h) * Cs;
    for (int c = 0; c < Cs; ++c) gq[c] += s * kk[c];
    const float* a = qp + tid * (3 * P);
    const float* b = kp + (static_cast<uint64_t>(k) * H + h) * (3 * P);
    for (int j = 0; j < 3 * P; ++j) gp[j] -= s * wh * (a[j] - b[j]);
  }
}

__global__ void af2_ipa_logits_bwd_k(const float* __restrict__ dl, const float* __restrict__ qs,
                                     const float* __restrict__ qp, const float* __restrict__ kp,
                                     const float* __restrict__ w, float* __restrict__ dks,
                                     float* __restrict__ dkp, int L, int H, int Cs, int P) {
  uint64_t total = static_cast<uint64_t>(L) * H;
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  int h = static_cast<int>(tid % static_cast<uint64_t>(H));
  int k = static_cast<int>(tid / static_cast<uint64_t>(H));
  float c3 = sqrtf(1.0f / 3.0f);
  float* gk = dks + tid * Cs;
  float* gp = dkp + tid * (3 * P);
  for (int c = 0; c < Cs; ++c) gk[c] = 0.0f;
  for (int j = 0; j < 3 * P; ++j) gp[j] = 0.0f;
  float wh = w[h];
  for (int q = 0; q < L; ++q) {
    float s = dl[(static_cast<uint64_t>(q) * H + h) * L + k] * c3;
    const float* qq = qs + (static_cast<uint64_t>(q) * H + h) * Cs;
    for (int c = 0; c < Cs; ++c) gk[c] += s * qq[c];
    const float* a = qp + (static_cast<uint64_t>(q) * H + h) * (3 * P);
    const float* b = kp + tid * (3 * P);
    for (int j = 0; j < 3 * P; ++j) gp[j] += s * wh * (a[j] - b[j]);
  }
}

__global__ void af2_pack_v(const float* __restrict__ vs, const float* __restrict__ vg,
                           float* __restrict__ V, int L, int H, int Cs, int P) {
  int J = Cs + 3 * P;
  uint64_t total = static_cast<uint64_t>(L) * H * J;
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  int j = static_cast<int>(tid % static_cast<uint64_t>(J));
  uint64_t r = tid / static_cast<uint64_t>(J);
  V[tid] = (j < Cs) ? vs[r * Cs + j] : vg[r * (3 * P) + (j - Cs)];
}

__global__ void af2_unpack_v(const float* __restrict__ dV, float* __restrict__ dvs,
                             float* __restrict__ dvg, int L, int H, int Cs, int P) {
  int J = Cs + 3 * P;
  uint64_t total = static_cast<uint64_t>(L) * H * J;
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  int j = static_cast<int>(tid % static_cast<uint64_t>(J));
  uint64_t r = tid / static_cast<uint64_t>(J);
  if (j < Cs) dvs[r * Cs + j] = dV[tid];
  else dvg[r * (3 * P) + (j - Cs)] = dV[tid];
}

__global__ void af2_attn_apply(const float* __restrict__ a, const float* __restrict__ V,
                               float* __restrict__ o, int L, int H, int J) {
  uint64_t total = static_cast<uint64_t>(L) * H * J;
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  int j = static_cast<int>(tid % static_cast<uint64_t>(J));
  uint64_t r = tid / static_cast<uint64_t>(J);
  int h = static_cast<int>(r % static_cast<uint64_t>(H));
  const float* ar = a + r * L;
  float s = 0.0f;
  for (int k = 0; k < L; ++k) s += ar[k] * V[(static_cast<uint64_t>(k) * H + h) * J + j];
  o[tid] = s;
}

__global__ void af2_attn_apply_bwd_v(const float* __restrict__ a, const float* __restrict__ dO,
                                     float* __restrict__ dV, int L, int H, int J) {
  uint64_t total = static_cast<uint64_t>(L) * H * J;
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  int j = static_cast<int>(tid % static_cast<uint64_t>(J));
  uint64_t r = tid / static_cast<uint64_t>(J);
  int h = static_cast<int>(r % static_cast<uint64_t>(H));
  int k = static_cast<int>(r / static_cast<uint64_t>(H));
  float s = 0.0f;
  for (int q = 0; q < L; ++q)
    s += a[(static_cast<uint64_t>(q) * H + h) * L + k] *
         dO[(static_cast<uint64_t>(q) * H + h) * J + j];
  dV[tid] = s;
}

__global__ void af2_attn_apply_bwd_a(const float* __restrict__ dO, const float* __restrict__ V,
                                     float* __restrict__ da, int L, int H, int J) {
  uint64_t total = static_cast<uint64_t>(L) * H * L;
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  int k = static_cast<int>(tid % static_cast<uint64_t>(L));
  uint64_t r = tid / static_cast<uint64_t>(L);
  int h = static_cast<int>(r % static_cast<uint64_t>(H));
  float s = 0.0f;
  for (int j = 0; j < J; ++j)
    s += dO[r * J + j] * V[(static_cast<uint64_t>(k) * H + h) * J + j];
  da[tid] += s;
}

__global__ void af2_ipa_final(const float* __restrict__ O, const float* __restrict__ o2d,
                              const float* __restrict__ rig, float* __restrict__ fin,
                              int L, int H, int Cs, int P, int C2) {
  uint64_t total = static_cast<uint64_t>(L) * H;
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  int J = Cs + 3 * P;
  int Fw = H * Cs + 4 * H * P + H * C2;
  int h = static_cast<int>(tid % static_cast<uint64_t>(H));
  int q = static_cast<int>(tid / static_cast<uint64_t>(H));
  float* f = fin + static_cast<uint64_t>(q) * Fw;
  const float* o = O + tid * J;
  for (int c = 0; c < Cs; ++c) f[h * Cs + c] = o[c];
  const float* R = rig + q * 12;
  int base = H * Cs;
  for (int pt = 0; pt < P; ++pt) {
    float d[3] = {o[Cs + pt * 3] - R[9], o[Cs + pt * 3 + 1] - R[10], o[Cs + pt * 3 + 2] - R[11]};
    float l[3];
    for (int a = 0; a < 3; ++a) l[a] = R[a] * d[0] + R[3 + a] * d[1] + R[6 + a] * d[2];
    int idx = h * P + pt;
    f[base + idx] = l[0];
    f[base + H * P + idx] = l[1];
    f[base + 2 * H * P + idx] = l[2];
    f[base + 3 * H * P + idx] = sqrtf(fmaxf(l[0]*l[0] + l[1]*l[1] + l[2]*l[2], 1e-16f));
  }
  for (int c = 0; c < C2; ++c)
    f[H * Cs + 4 * H * P + h * C2 + c] = o2d[(static_cast<uint64_t>(q) * H + h) * C2 + c];
}

__global__ void af2_ipa_final_bwd_do(const float* __restrict__ O, const float* __restrict__ rig,
                                     const float* __restrict__ dfin, float* __restrict__ dO,
                                     float* __restrict__ do2d, int L, int H, int Cs, int P, int C2) {
  uint64_t total = static_cast<uint64_t>(L) * H;
  uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  int J = Cs + 3 * P;
  int Fw = H * Cs + 4 * H * P + H * C2;
  int h = static_cast<int>(tid % static_cast<uint64_t>(H));
  int q = static_cast<int>(tid / static_cast<uint64_t>(H));
  const float* f = dfin + static_cast<uint64_t>(q) * Fw;
  const float* o = O + tid * J;
  float* go = dO + tid * J;
  for (int c = 0; c < Cs; ++c) go[c] = f[h * Cs + c];
  const float* R = rig + q * 12;
  int base = H * Cs;
  for (int pt = 0; pt < P; ++pt) {
    float d[3] = {o[Cs + pt * 3] - R[9], o[Cs + pt * 3 + 1] - R[10], o[Cs + pt * 3 + 2] - R[11]};
    float l[3];
    for (int a = 0; a < 3; ++a) l[a] = R[a] * d[0] + R[3 + a] * d[1] + R[6 + a] * d[2];
    int idx = h * P + pt;
    float dl[3] = {f[base + idx], f[base + H * P + idx], f[base + 2 * H * P + idx]};
    float n2 = l[0]*l[0] + l[1]*l[1] + l[2]*l[2];
    if (n2 > 1e-16f) {
      float dn = f[base + 3 * H * P + idx] / sqrtf(n2);
      for (int a = 0; a < 3; ++a) dl[a] += dn * l[a];
    }
    for (int b = 0; b < 3; ++b) {
      go[Cs + pt * 3 + b] = R[b * 3] * dl[0] + R[b * 3 + 1] * dl[1] + R[b * 3 + 2] * dl[2];
    }
  }
  for (int c = 0; c < C2; ++c)
    do2d[(static_cast<uint64_t>(q) * H + h) * C2 + c] = f[H * Cs + 4 * H * P + h * C2 + c];
}

__global__ void af2_ipa_final_bwd_drig(const float* __restrict__ O, const float* __restrict__ rig,
                                       const float* __restrict__ dfin, float* __restrict__ drig,
                                       int L, int H, int Cs, int P, int C2) {
  int q = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (q >= L) return;
  int J = Cs + 3 * P;
  int Fw = H * Cs + 4 * H * P + H * C2;
  const float* f = dfin + static_cast<uint64_t>(q) * Fw;
  const float* R = rig + q * 12;
  int base = H * Cs;
  float acc[12] = {0,0,0,0,0,0,0,0,0,0,0,0};
  for (int h = 0; h < H; ++h) {
    const float* o = O + (static_cast<uint64_t>(q) * H + h) * J;
    for (int pt = 0; pt < P; ++pt) {
      float d[3] = {o[Cs + pt * 3] - R[9], o[Cs + pt * 3 + 1] - R[10], o[Cs + pt * 3 + 2] - R[11]};
      float l[3];
      for (int a = 0; a < 3; ++a) l[a] = R[a] * d[0] + R[3 + a] * d[1] + R[6 + a] * d[2];
      int idx = h * P + pt;
      float dl[3] = {f[base + idx], f[base + H * P + idx], f[base + 2 * H * P + idx]};
      float n2 = l[0]*l[0] + l[1]*l[1] + l[2]*l[2];
      if (n2 > 1e-16f) {
        float dn = f[base + 3 * H * P + idx] / sqrtf(n2);
        for (int a = 0; a < 3; ++a) dl[a] += dn * l[a];
      }
      for (int b = 0; b < 3; ++b) {
        float g = R[b * 3] * dl[0] + R[b * 3 + 1] * dl[1] + R[b * 3 + 2] * dl[2];
        acc[9 + b] -= g;
        for (int a = 0; a < 3; ++a) acc[b * 3 + a] += dl[a] * d[b];
      }
    }
  }
  for (int k = 0; k < 12; ++k) drig[q * 12 + k] += acc[k];
}

__global__ void af2_softplus_scale(const float* __restrict__ raw, float* __restrict__ out, int H, float scale) {
  int h = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (h < H) {
    float x = raw[h];
    float sp = (x > 20.0f) ? x : logf(1.0f + expf(x));
    out[h] = scale * sp;
  }
}

__device__ __forceinline__ void quat_rigid_d(const float* u, float* U, float* qn) {
  float w = 1.0f, x = u[0], y = u[1], z = u[2];
  float inv = rsqrtf(fmaxf(1e-6f, w*w + x*x + y*y + z*z));
  w *= inv; x *= inv; y *= inv; z *= inv;
  qn[0] = w; qn[1] = x; qn[2] = y; qn[3] = z;
  U[0] = 1.0f - 2.0f * (y*y + z*z); U[1] = 2.0f * (x*y - w*z);       U[2] = 2.0f * (x*z + w*y);
  U[3] = 2.0f * (x*y + w*z);       U[4] = 1.0f - 2.0f * (x*x + z*z); U[5] = 2.0f * (y*z - w*x);
  U[6] = 2.0f * (x*z - w*y);       U[7] = 2.0f * (y*z + w*x);       U[8] = 1.0f - 2.0f * (x*x + y*y);
  U[9] = u[3]; U[10] = u[4]; U[11] = u[5];
}

__global__ void af2_rigid_update(const float* __restrict__ rig, const float* __restrict__ u,
                                 float* __restrict__ out, int L) {
  int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= L) return;
  float R[12], U[12], qn[4], C[12];
  for (int k = 0; k < 12; ++k) R[k] = rig[i * 12 + k];
  quat_rigid_d(u + i * 6, U, qn);
  r_compose_d(R, U, C);
  for (int k = 0; k < 12; ++k) out[i * 12 + k] = C[k];
}

__global__ void af2_rigid_update_bwd(const float* __restrict__ rig, const float* __restrict__ u,
                                     const float* __restrict__ dout, float* __restrict__ drig,
                                     float* __restrict__ du, int L) {
  int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= L) return;
  float R[12], U[12], qn[4], dOut[12];
  float dR[12] = {0,0,0,0,0,0,0,0,0,0,0,0};
  float dU[12] = {0,0,0,0,0,0,0,0,0,0,0,0};
  for (int k = 0; k < 12; ++k) { R[k] = rig[i * 12 + k]; dOut[k] = dout[i * 12 + k]; }
  quat_rigid_d(u + i * 6, U, qn);
  r_compose_bwd_d(R, U, dOut, dR, dU);
  for (int k = 0; k < 12; ++k) drig[i * 12 + k] += dR[k];
  float w = qn[0], x = qn[1], y = qn[2], z = qn[3];
  float dq[4];
  dq[0] = 2.0f * (-z*dU[1] + y*dU[2] + z*dU[3] - x*dU[5] - y*dU[6] + x*dU[7]);
  dq[1] = 2.0f * (y*dU[1] + z*dU[2] + y*dU[3] - 2.0f*x*dU[4] - w*dU[5] + z*dU[6] + w*dU[7] - 2.0f*x*dU[8]);
  dq[2] = 2.0f * (-2.0f*y*dU[0] + x*dU[1] + w*dU[2] + x*dU[3] + z*dU[5] - w*dU[6] + z*dU[7] - 2.0f*y*dU[8]);
  dq[3] = 2.0f * (-2.0f*z*dU[0] - w*dU[1] + x*dU[2] + w*dU[3] - 2.0f*z*dU[4] + y*dU[5] + x*dU[6] + y*dU[7]);
  const float* r = u + i * 6;
  float n2 = 1.0f + r[0]*r[0] + r[1]*r[1] + r[2]*r[2];
  float inv = rsqrtf(fmaxf(1e-6f, n2));
  float dot = qn[0]*dq[0] + qn[1]*dq[1] + qn[2]*dq[2] + qn[3]*dq[3];
  for (int a = 0; a < 3; ++a)
    du[i * 6 + a] = (n2 > 1e-6f) ? (inv * (dq[a + 1] - qn[a + 1] * dot)) : (inv * dq[a + 1]);
  for (int a = 0; a < 3; ++a) du[i * 6 + 3 + a] = dU[9 + a];
}

__global__ void af2_scale_rigid(const float* __restrict__ rig, float* __restrict__ out,
                                int L, float scale, int acc) {
  int t = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (t >= L * 12) return;
  float v = rig[t] * ((t % 12 >= 9) ? scale : 1.0f);
  out[t] = acc ? (out[t] + v) : v;
}

__global__ void af2_zero_rotation(float* __restrict__ r, int L) {
  int t = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (t < L * 12 && (t % 12) < 9) r[t] = 0.0f;
}

__device__ __forceinline__ void norm_angles_d(const float* un, float* sinA, float* cosA, float* angles) {
  sinA[0] = 0.0f; cosA[0] = 1.0f;
  for (int a = 0; a < 7; ++a) {
    float s = un[a * 2], c = un[a * 2 + 1];
    float inv = rsqrtf(fmaxf(s*s + c*c, 1e-12f));
    s *= inv; c *= inv;
    if (angles) { angles[a * 2] = s; angles[a * 2 + 1] = c; }
    sinA[a + 1] = s; cosA[a + 1] = c;
  }
}

__device__ __forceinline__ void group_frames_d(const float* defaultFrames, int aa,
                                               const float* sinA, const float* cosA,
                                               float cur[8][12]) {
  for (int g = 0; g < 8; ++g) {
    const float* m = defaultFrames + (static_cast<uint64_t>(aa) * 8ull + g) * 16ull;
    float D[12] = {m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10], m[3], m[7], m[11]};
    float Rx[12] = {1, 0, 0, 0, cosA[g], -sinA[g], 0, sinA[g], cosA[g], 0, 0, 0};
    float R[12];
    r_compose_d(D, Rx, R);
    for (int k = 9; k < 12; ++k) R[k] = D[k];
    if (g >= 5) r_compose_d(cur[g - 1], R, cur[g]);
    else for (int k = 0; k < 12; ++k) cur[g][k] = R[k];
  }
}

__global__ void af2_sidechain_fwd(const float* __restrict__ un, const float* __restrict__ rig,
                                  const float* __restrict__ defaultFrames, const float* __restrict__ litPos,
                                  const float* __restrict__ atom14Mask, const float* __restrict__ atom37Mask,
                                  const int32_t* __restrict__ atom14Group, const int32_t* __restrict__ atom37To14,
                                  const int32_t* __restrict__ aatype, const float* __restrict__ seqMask,
                                  float* __restrict__ angles, float* __restrict__ pos14,
                                  float* __restrict__ pos37, float* __restrict__ frames,
                                  int L, float scale) {
  int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= L) return;
  int aa = af2_clamp_i(aatype[i], 0, 20);
  float bb[12];
  for (int k = 0; k < 12; ++k) bb[k] = rig[i * 12 + k] * ((k >= 9) ? scale : 1.0f);
  float sinA[8], cosA[8], cur[8][12];
  norm_angles_d(un + i * 14, sinA, cosA, angles + i * 14);
  group_frames_d(defaultFrames, aa, sinA, cosA, cur);
  for (int g = 0; g < 8; ++g) {
    float glob[12];
    r_compose_d(bb, cur[g], glob);
    for (int k = 0; k < 12; ++k) frames[(static_cast<uint64_t>(i) * 8ull + g) * 12ull + k] = glob[k];
    for (int a = 0; a < 14; ++a) {
      if (atom14Group[aa * 14 + a] != g) continue;
      float lp[3] = {
          litPos[(static_cast<uint64_t>(aa) * 14ull + a) * 3ull],
          litPos[(static_cast<uint64_t>(aa) * 14ull + a) * 3ull + 1ull],
          litPos[(static_cast<uint64_t>(aa) * 14ull + a) * 3ull + 2ull]
      };
      float pt[3];
      r_apply_d(glob, lp, pt);
      float mk = atom14Mask[aa * 14 + a];
      for (int x = 0; x < 3; ++x) pos14[(static_cast<uint64_t>(i) * 14ull + a) * 3ull + x] = pt[x] * mk;
    }
  }
  for (int a = 0; a < 37; ++a) {
    int s = atom37To14[aa * 37 + a];
    float m = atom37Mask[aa * 37 + a] * seqMask[i];
    for (int x = 0; x < 3; ++x)
      pos37[(static_cast<uint64_t>(i) * 37ull + a) * 3ull + x] =
          pos14[(static_cast<uint64_t>(i) * 14ull + s) * 3ull + x] * m;
  }
}

__global__ void af2_sidechain_bwd(const float* __restrict__ un, const float* __restrict__ rig,
                                  const float* __restrict__ defaultFrames, const float* __restrict__ litPos,
                                  const float* __restrict__ atom14Mask, const float* __restrict__ atom37Mask,
                                  const int32_t* __restrict__ atom14Group, const int32_t* __restrict__ atom37To14,
                                  const int32_t* __restrict__ aatype, const float* __restrict__ seqMask,
                                  const float* __restrict__ dpos37, float* __restrict__ dun,
                                  float* __restrict__ drig, int L, float scale, int has_dpos37) {
  int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= L) return;
  int aa = af2_clamp_i(aatype[i], 0, 20);
  float bb[12];
  for (int k = 0; k < 12; ++k) bb[k] = rig[i * 12 + k] * ((k >= 9) ? scale : 1.0f);
  float sinA[8], cosA[8], cur[8][12];
  norm_angles_d(un + i * 14, sinA, cosA, nullptr);
  group_frames_d(defaultFrames, aa, sinA, cosA, cur);

  float d14[14][3];
  for (int a = 0; a < 14; ++a) for (int x = 0; x < 3; ++x) d14[a][x] = 0.0f;
  if (has_dpos37) {
    for (int a = 0; a < 37; ++a) {
      int s = atom37To14[aa * 37 + a];
      float m = atom37Mask[aa * 37 + a] * seqMask[i];
      for (int x = 0; x < 3; ++x)
        d14[s][x] += dpos37[(static_cast<uint64_t>(i) * 37ull + a) * 3ull + x] * m;
    }
  }
  float dbb[12] = {0,0,0,0,0,0,0,0,0,0,0,0};
  float dcur[8][12];
  for (int g = 0; g < 8; ++g) for (int k = 0; k < 12; ++k) dcur[g][k] = 0.0f;
  for (int g = 0; g < 8; ++g) {
    float dglob[12] = {0,0,0,0,0,0,0,0,0,0,0,0};
    for (int a = 0; a < 14; ++a) {
      if (atom14Group[aa * 14 + a] != g) continue;
      const float* lp = litPos + (static_cast<uint64_t>(aa) * 14ull + a) * 3ull;
      float mk = atom14Mask[aa * 14 + a];
      for (int x = 0; x < 3; ++x) {
        float dp = d14[a][x] * mk;
        for (int y = 0; y < 3; ++y) dglob[x * 3 + y] += dp * lp[y];
        dglob[9 + x] += dp;
      }
    }
    r_compose_bwd_d(bb, cur[g], dglob, dbb, dcur[g]);
  }
  float dsin[8] = {0,0,0,0,0,0,0,0};
  float dcos[8] = {0,0,0,0,0,0,0,0};
  for (int g = 7; g >= 0; --g) {
    const float* m = defaultFrames + (static_cast<uint64_t>(aa) * 8ull + g) * 16ull;
    float D[12] = {m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10], m[3], m[7], m[11]};
    float Rx[12] = {1, 0, 0, 0, cosA[g], -sinA[g], 0, sinA[g], cosA[g], 0, 0, 0};
    float R[12];
    r_compose_d(D, Rx, R);
    for (int k = 9; k < 12; ++k) R[k] = D[k];
    float dR[12] = {0,0,0,0,0,0,0,0,0,0,0,0};
    if (g >= 5) r_compose_bwd_d(cur[g - 1], R, dcur[g], dcur[g - 1], dR);
    else for (int k = 0; k < 12; ++k) dR[k] = dcur[g][k];
    float dRx[9];
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) {
        float s = 0.0f;
        for (int k = 0; k < 3; ++k) s += D[k * 3 + a] * dR[k * 3 + b];
        dRx[a * 3 + b] = s;
      }
    dcos[g] += dRx[4] + dRx[8];
    dsin[g] += -dRx[5] + dRx[7];
  }
  for (int a = 0; a < 7; ++a) {
    float s = un[i * 14 + a * 2], c = un[i * 14 + a * 2 + 1];
    float n2 = s*s + c*c;
    float r = sqrtf(fmaxf(n2, 1e-12f));
    float sn = s / r, cn = c / r;
    float ds = dsin[a + 1], dc = dcos[a + 1];
    if (n2 > 1e-12f) {
      float dot = sn * ds + cn * dc;
      dun[i * 14 + a * 2] = (ds - sn * dot) / r;
      dun[i * 14 + a * 2 + 1] = (dc - cn * dot) / r;
    } else {
      dun[i * 14 + a * 2] = ds / r;
      dun[i * 14 + a * 2 + 1] = dc / r;
    }
  }
  for (int k = 0; k < 12; ++k) drig[i * 12 + k] += dbb[k] * ((k >= 9) ? scale : 1.0f);
}

__global__ void af2_norm_angles(const float* __restrict__ un, float* __restrict__ angles, int n_pairs) {
  int t = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (t >= n_pairs) return;
  float s = un[t * 2], c = un[t * 2 + 1];
  float inv = rsqrtf(fmaxf(s*s + c*c, 1e-12f));
  angles[t * 2] = s * inv;
  angles[t * 2 + 1] = c * inv;
}

}  // namespace k
}  // namespace af2h
}  // namespace bc2
