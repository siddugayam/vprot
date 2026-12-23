#pragma once

#include "hip_compat.hpp"
#include "rfd3_types.hpp"
#include "rfd3_weights.cuh"
#include "rocblas_ops.hpp"
#include "wave_ops.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace vprot {
namespace rfd3 {

#define RFD3_HIP_CHECK(expr)                                                                   \
    do {                                                                                       \
        hipError_t _err = (expr);                                                              \
        if (_err != hipSuccess) {                                                              \
            throw std::runtime_error(std::string("HIP error at ") + __FILE__ + ":" +           \
                                     std::to_string(__LINE__) + ": " + hipGetErrorString(_err)); \
        }                                                                                      \
    } while (0)

#define RFD3_ROCBLAS_CHECK(expr)                                                               \
    do {                                                                                       \
        rocblas_status _st = (expr);                                                           \
        if (_st != rocblas_status_success) {                                                   \
            throw std::runtime_error(std::string("rocBLAS error at ") + __FILE__ + ":" +       \
                                     std::to_string(__LINE__) + " code=" + std::to_string(_st)); \
        }                                                                                      \
    } while (0)

// ============================================================================
// Wave64/Wave32-Safe Sub-Warp (32-lane) Reduction Helpers
// ============================================================================
__device__ __forceinline__ float subwarp32_reduce_sum_bcast(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down(v, off, 32);
    }
    return __shfl(v, 0, 32);
}

__device__ __forceinline__ float sigmoidf_fast(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float siluf_fast(float x) {
    return x / (1.0f + expf(-x));
}

// ============================================================================
// Basic Elementwise & Conversion Kernels
// ============================================================================
__global__ inline void f32_to_fp16_kernel(const float* __restrict__ src,
                                          __half* __restrict__ dst,
                                          size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        float c = fminf(fmaxf(src[idx], -65000.0f), 65000.0f);
        dst[idx] = __float2half_rn(c);
    }
}

__global__ inline void f32_to_bf16_kernel(const float* __restrict__ src,
                                          __hip_bfloat16* __restrict__ dst,
                                          size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __float2bfloat16_rn(src[idx]);
}

__global__ inline void add_bias_rows_kernel(float* __restrict__ y,
                                            const float* __restrict__ bias,
                                            int rows, int cols) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * cols;
    if (idx < total) y[idx] += bias[idx % cols];
}

__global__ inline void add_bcast_batch_kernel(const float* __restrict__ base,
                                              float* __restrict__ dst,
                                              int B, size_t stride) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * stride;
    if (idx < total) dst[idx] += base[idx % stride];
}

__global__ inline void copy_bcast_batch_kernel(const float* __restrict__ base,
                                               float* __restrict__ dst,
                                               int B, size_t stride) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * stride;
    if (idx < total) dst[idx] = base[idx % stride];
}

__global__ inline void relu_kernel(const float* __restrict__ x,
                                   float* __restrict__ y,
                                   size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = x[idx];
        y[idx] = v > 0.0f ? v : 0.0f;
    }
}

__global__ inline void swiglu_kernel(const float* __restrict__ a,
                                     const float* __restrict__ b,
                                     float* __restrict__ out,
                                     size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = siluf_fast(a[idx]) * b[idx];
}

__global__ inline void gated_residual_add_kernel(float* __restrict__ dst,
                                                 const float* __restrict__ src,
                                                 const float* __restrict__ gate_pre,
                                                 size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] += sigmoidf_fast(gate_pre[idx]) * src[idx];
}

// ============================================================================
// Linear GEMM Dispatcher (--exact: FP32, --fast: FP16/BF16 Matrix Cores)
// ============================================================================
inline void linear_gemm(rocblas_handle cublas,
                        hipStream_t stream,
                        const float* x,
                        const LinearW& w,
                        float* y,
                        int M,
                        bool exact_fp32,
                        bool use_fp16,
                        void* low_buf,
                        float beta = 0.0f,
                        bool apply_bias = true) {
    if (M <= 0) return;
    const int N = w.out_dim;
    const int K = w.in_dim;

    bool use_low = (!exact_fp32) && (w.w_low != nullptr) && (low_buf != nullptr) &&
                   (K >= 16) && (N >= 16) && (M >= 4);

    if (use_low) {
        size_t x_elems = static_cast<size_t>(M) * K;
        int tb = 256;
        int gb = static_cast<int>((x_elems + tb - 1) / tb);
        if (use_fp16) {
            f32_to_fp16_kernel<<<gb, tb, 0, stream>>>(x, reinterpret_cast<__half*>(low_buf), x_elems);
            vprot::gemm_fp16_nn_t_f32out(
                cublas, M, N, K,
                reinterpret_cast<const __half*>(low_buf),
                reinterpret_cast<const __half*>(w.w_low),
                y, 1.0f, beta);
        } else {
            f32_to_bf16_kernel<<<gb, tb, 0, stream>>>(x, reinterpret_cast<__hip_bfloat16*>(low_buf), x_elems);
            vprot::gemm_bf16_nn_t_f32out(
                cublas, M, N, K,
                reinterpret_cast<const __hip_bfloat16*>(low_buf),
                reinterpret_cast<const __hip_bfloat16*>(w.w_low),
                y, 1.0f, beta);
        }
    } else {
        vprot::gemm_nn_t_f32(cublas, M, N, K, x, K, w.w_f32, K, y, N, 1.0f, beta);
    }

    if (apply_bias && w.bias != nullptr) {
        size_t total = static_cast<size_t>(M) * N;
        int tb = 256;
        int gb = static_cast<int>((total + tb - 1) / tb);
        add_bias_rows_kernel<<<gb, tb, 0, stream>>>(y, w.bias, M, N);
    }
}

// ============================================================================
// Wave64/Wave32-Safe RMSNorm & AdaLN Apply
// ============================================================================
__global__ inline void rmsnorm_kernel(const float* __restrict__ x,
                                      const float* __restrict__ weight,
                                      float* __restrict__ y,
                                      int rows, int cols) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + static_cast<size_t>(r) * cols;
    float* yr = y + static_cast<size_t>(r) * cols;

    __shared__ float smem[kMaxWavesPerBlock];
    float sum_sq = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = xr[c];
        sum_sq += v * v;
    }
    float inv_rms = rsqrtf(vprot_block_reduce_sum(sum_sq, smem) / static_cast<float>(cols) + kRmsNormEps);

    if (weight != nullptr) {
        for (int c = threadIdx.x; c < cols; c += blockDim.x) {
            yr[c] = xr[c] * inv_rms * weight[c];
        }
    } else {
        for (int c = threadIdx.x; c < cols; c += blockDim.x) {
            yr[c] = xr[c] * inv_rms;
        }
    }
}

inline void launch_rmsnorm(const float* x, const float* w, float* y, int rows, int cols, hipStream_t stream) {
    if (rows <= 0) return;
    int threads = (cols <= 64) ? 64 : ((cols <= 128) ? 128 : 256);
    rmsnorm_kernel<<<rows, threads, 0, stream>>>(x, w, y, rows, cols);
}

__global__ inline void adaln_apply_kernel(const float* __restrict__ a,
                                          const float* __restrict__ gain_pre,
                                          const float* __restrict__ bias,
                                          float* __restrict__ out,
                                          int rows, int cols) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* ar = a + static_cast<size_t>(r) * cols;
    const float* gr = gain_pre + static_cast<size_t>(r) * cols;
    const float* br = bias + static_cast<size_t>(r) * cols;
    float* orow = out + static_cast<size_t>(r) * cols;

    __shared__ float smem[kMaxWavesPerBlock];
    float sum_sq = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = ar[c];
        sum_sq += v * v;
    }
    float inv_rms = rsqrtf(vprot_block_reduce_sum(sum_sq, smem) / static_cast<float>(cols) + kRmsNormEps);

    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        orow[c] = sigmoidf_fast(gr[c]) * (ar[c] * inv_rms) + br[c];
    }
}

// ============================================================================
// TokenInitializer Pair & Geometry Embedding Kernels
// ============================================================================
__global__ inline void outer_sum_z_init_kernel(const float* __restrict__ zi_col,
                                               const float* __restrict__ zj_row,
                                               float* __restrict__ out,
                                               int I, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(I) * I * C;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C);
    size_t ij = idx / C;
    int j = static_cast<int>(ij % I);
    int i = static_cast<int>(ij / I);
    out[idx] = zi_col[static_cast<size_t>(j) * C + c] + zj_row[static_cast<size_t>(i) * C + c];
}

__global__ inline void add_outer_sum_pll_kernel(const float* __restrict__ pl_row,
                                                const float* __restrict__ pm_col,
                                                float* __restrict__ pll,
                                                int L, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * L * C;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C);
    size_t ij = idx / C;
    int j = static_cast<int>(ij % L);
    int i = static_cast<int>(ij / L);
    pll[idx] += pl_row[static_cast<size_t>(i) * C + c] + pm_col[static_cast<size_t>(j) * C + c];
}

__global__ inline void add_token_z_to_pll_kernel(const float* __restrict__ z_proj,
                                                 const int32_t* __restrict__ tok_idx,
                                                 float* __restrict__ pll,
                                                 int L, int I, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * L * C;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C);
    size_t ij = idx / C;
    int j = static_cast<int>(ij % L);
    int i = static_cast<int>(ij / L);
    int ti = tok_idx[i];
    int tj = tok_idx[j];
    pll[idx] += z_proj[(static_cast<size_t>(ti) * I + tj) * C + c];
}

__global__ inline void build_rpe_features_kernel(const int32_t* __restrict__ asym_id,
                                                 const int32_t* __restrict__ entity_id,
                                                 const int32_t* __restrict__ residue_index,
                                                 const int32_t* __restrict__ token_index,
                                                 const int32_t* __restrict__ sym_id,
                                                 const uint8_t* __restrict__ unidx_mask,
                                                 int has_cyclic,
                                                 int cyclic_asym_id,
                                                 int cyclic_length,
                                                 float* __restrict__ out,
                                                 int I) {
    size_t ij = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(I) * I;
    if (ij >= total) return;
    int i = static_cast<int>(ij / I);
    int j = static_cast<int>(ij % I);
    float* row = out + ij * kRpeInDim;
    for (int k = 0; k < kRpeInDim; ++k) row[k] = 0.0f;

    bool same_chain = (asym_id[i] == asym_id[j]);
    bool same_entity = (entity_id[i] == entity_id[j]);
    bool same_res = (residue_index[i] == residue_index[j]);

    int res_off = residue_index[i] - residue_index[j];
    if (has_cyclic && asym_id[i] == cyclic_asym_id && asym_id[j] == cyclic_asym_id && cyclic_length > 0) {
        if (2 * res_off > cyclic_length) res_off -= cyclic_length;
        else if (2 * res_off < -cyclic_length) res_off += cyclic_length;
    }

    int d_res = same_chain ? max(0, min(2 * kRMax, res_off + kRMax)) : (2 * kRMax + 1);
    int tok_off = token_index[i] - token_index[j] + kRMax;
    int d_tok = (same_chain && same_res) ? max(0, min(2 * kRMax, tok_off)) : (2 * kRMax + 1);
    int sym_off = sym_id[i] - sym_id[j] + kSMax;
    int d_chain = same_entity ? max(0, min(2 * kSMax, sym_off)) : (2 * kSMax + 1);

    if (unidx_mask[ij]) {
        d_res = kNumTokPosBins - 1;
        d_tok = kNumTokPosBins - 1;
    }

    row[d_res] = 1.0f;
    row[kNumTokPosBins + d_tok] = 1.0f;
    row[2 * kNumTokPosBins] = same_entity ? 1.0f : 0.0f;
    row[2 * kNumTokPosBins + 1 + d_chain] = 1.0f;
}

__global__ inline void add_pos_pair_dist_embed_kernel(const float* __restrict__ pos,
                                                      const int32_t* __restrict__ uid,
                                                      const uint8_t* __restrict__ extra_ok,
                                                      const float* __restrict__ w_inv,
                                                      const float* __restrict__ w_val,
                                                      float* __restrict__ out,
                                                      int N, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * N * C;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C);
    size_t ij = idx / C;
    int j = static_cast<int>(ij % N);
    int i = static_cast<int>(ij / N);
    if (uid[i] != uid[j]) return;
    if (extra_ok != nullptr && (!extra_ok[i] || !extra_ok[j])) return;
    float dx = pos[i * 3 + 0] - pos[j * 3 + 0];
    float dy = pos[i * 3 + 1] - pos[j * 3 + 1];
    float dz = pos[i * 3 + 2] - pos[j * 3 + 2];
    float dist = sqrtf(dx * dx + dy * dy + dz * dz);
    float norm2 = fmaxf(dist * dist, 1e-6f);
    float inv_dist = 1.0f / (1.0f + norm2);
    out[idx] += inv_dist * w_inv[c] + w_val[c];
}

__global__ inline void sinusoidal_motif_dist_embed_kernel(const float* __restrict__ motif_pos,
                                                          const uint8_t* __restrict__ is_fixed,
                                                          const float* __restrict__ w_proj,
                                                          const float* __restrict__ w_val,
                                                          float* __restrict__ out,
                                                          int L) {
    size_t ij = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * L;
    if (ij >= total) return;
    int i = static_cast<int>(ij / L);
    int j = static_cast<int>(ij % L);
    float* dst = out + ij * kCAtomPair;
    if (!is_fixed[i] || !is_fixed[j]) {
        for (int c = 0; c < kCAtomPair; ++c) dst[c] = 0.0f;
        return;
    }
    float dx = motif_pos[i * 3 + 0] - motif_pos[j * 3 + 0];
    float dy = motif_pos[i * 3 + 1] - motif_pos[j * 3 + 1];
    float dz = motif_pos[i * 3 + 2] - motif_pos[j * 3 + 2];
    float dist = sqrtf(dx * dx + dy * dy + dz * dz);

    float sc[64];
    constexpr float kNegLog10000Div32 = -9.210340371976184f / 32.0f;
    #pragma unroll
    for (int f = 0; f < 32; ++f) {
        float freq = expf(kNegLog10000Div32 * static_cast<float>(f));
        float ang = dist * freq;
        float s, co;
        sincosf(ang, &s, &co);
        sc[f] = s;
        sc[32 + f] = co;
    }
    for (int c = 0; c < kCAtomPair; ++c) {
        const float* wr = w_proj + c * 64;
        float acc = w_val[c];
        #pragma unroll
        for (int k = 0; k < 64; ++k) acc += wr[k] * sc[k];
        dst[c] = acc;
    }
}

__global__ inline void pairwise_mean_pool_csr_kernel(const float* __restrict__ pll_proc,
                                                     const int32_t* __restrict__ csr_offsets,
                                                     const int32_t* __restrict__ csr_indices,
                                                     float* __restrict__ out,
                                                     int L, int I) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(I) * I * kCAtomPair;
    if (idx >= total) return;
    int c = static_cast<int>(idx % kCAtomPair);
    size_t titj = idx / kCAtomPair;
    int tj = static_cast<int>(titj % I);
    int ti = static_cast<int>(titj / I);

    int a0 = csr_offsets[ti], a1 = csr_offsets[ti + 1];
    int b0 = csr_offsets[tj], b1 = csr_offsets[tj + 1];
    int cnt = (a1 - a0) * (b1 - b0);
    if (cnt <= 0) {
        out[idx] = 0.0f;
        return;
    }
    float acc = 0.0f;
    for (int ia = a0; ia < a1; ++ia) {
        int l1 = csr_indices[ia];
        size_t row_off = static_cast<size_t>(l1) * L;
        for (int ib = b0; ib < b1; ++ib) {
            int l2 = csr_indices[ib];
            acc += pll_proc[(row_off + l2) * kCAtomPair + c];
        }
    }
    out[idx] = acc / static_cast<float>(cnt);
}

__global__ inline void add_gather_token_to_atom_kernel(const float* __restrict__ base,
                                                       const float* __restrict__ tok_feat,
                                                       const int32_t* __restrict__ tok_idx,
                                                       float* __restrict__ out,
                                                       int L, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * C;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C);
    int l = static_cast<int>(idx / C);
    int t = tok_idx[l];
    out[idx] = base[idx] + tok_feat[static_cast<size_t>(t) * C + c];
}

__global__ inline void gather_ca_coords_kernel(const float* __restrict__ pos,
                                               const int32_t* __restrict__ ca_idx,
                                               float* __restrict__ ca_pos,
                                               int B, int L, int I) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * I * 3;
    if (idx >= total) return;
    int d = static_cast<int>(idx % 3);
    size_t bi = idx / 3;
    int i = static_cast<int>(bi % I);
    int b = static_cast<int>(bi / I);
    int l = ca_idx[i];
    ca_pos[idx] = pos[(static_cast<size_t>(b) * L + l) * 3 + d];
}

__global__ inline void build_dte_z_concat_kernel(const float* __restrict__ z_init,
                                                 const float* __restrict__ r_unif_ca,
                                                 const float* __restrict__ x_self_ca,
                                                 float* __restrict__ out,
                                                 int B, int I) {
    size_t bij = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * I * I;
    if (bij >= total) return;
    int j = static_cast<int>(bij % I);
    size_t bi = bij / I;
    int i = static_cast<int>(bi % I);
    int b = static_cast<int>(bi / I);

    constexpr int kOutDim = kCz + 2 * kDistoBins;
    float* dst = out + bij * kOutDim;
    const float* zs = z_init + (static_cast<size_t>(i) * I + j) * kCz;
    for (int c = 0; c < kCz; ++c) dst[c] = zs[c];
    for (int c = kCz; c < kOutDim; ++c) dst[c] = 0.0f;

    auto bucketize_65 = [](float dist, float sigma) -> int {
        float lo = 1.0f / sigma;
        float hi = 30.0f / sigma;
        if (dist <= lo) return 0;
        if (dist > hi) return 64;
        float step = (hi - lo) / 63.0f;
        int est = static_cast<int>(floorf((dist - lo) / step));
        if (est < 0) est = 0;
        if (est > 63) est = 63;
        while (est < 64 && dist > (lo + static_cast<float>(est) * step)) ++est;
        while (est > 0 && dist <= (lo + static_cast<float>(est - 1) * step)) --est;
        return est;
    };

    const float* ri = r_unif_ca + (static_cast<size_t>(b) * I + i) * 3;
    const float* rj = r_unif_ca + (static_cast<size_t>(b) * I + j) * 3;
    float dx = ri[0] - rj[0], dy = ri[1] - rj[1], dz = ri[2] - rj[2];
    int b1 = bucketize_65(sqrtf(dx * dx + dy * dy + dz * dz), kSigmaData);
    dst[kCz + b1] = 1.0f;

    if (x_self_ca != nullptr) {
        const float* si = x_self_ca + (static_cast<size_t>(b) * I + i) * 3;
        const float* sj = x_self_ca + (static_cast<size_t>(b) * I + j) * 3;
        float sx = si[0] - sj[0], sy = si[1] - sj[1], sz = si[2] - sj[2];
        int b2 = bucketize_65(sqrtf(sx * sx + sy * sy + sz * sz), 1.0f);
        dst[kCz + kDistoBins + b2] = 1.0f;
    }
}

__global__ inline void fourier_time_embed_kernel(const float* __restrict__ t_scalar,
                                                 const uint8_t* __restrict__ is_fixed,
                                                 const float* __restrict__ w,
                                                 const float* __restrict__ b_vec,
                                                 float* __restrict__ out,
                                                 int B, int N) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * N * kCTEmbed;
    if (idx >= total) return;
    int c = static_cast<int>(idx % kCTEmbed);
    size_t bn = idx / kCTEmbed;
    int n = static_cast<int>(bn % N);
    float t_val = is_fixed[n] ? 0.0f : t_scalar[0];
    float log_t = 0.25f * logf(fmaxf(t_val, 1e-20f) / kSigmaData);
    constexpr float kTwoPi = 6.28318530717958647692f;
    out[idx] = cosf(kTwoPi * (log_t * w[c] + b_vec[c]));
}

__global__ inline void add_masked_time_kernel(float* __restrict__ dst,
                                              const float* __restrict__ src,
                                              const float* __restrict__ t_scalar,
                                              const uint8_t* __restrict__ is_fixed,
                                              int B, int N, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * N * C;
    if (idx >= total) return;
    int n = static_cast<int>((idx / C) % N);
    float t_val = is_fixed[n] ? 0.0f : t_scalar[0];
    if (t_val > 0.0f) dst[idx] += src[idx];
}

__global__ inline void scale_positions_in_kernel(const float* __restrict__ x_noisy,
                                                 const float* __restrict__ t_scalar,
                                                 const uint8_t* __restrict__ is_fixed,
                                                 float* __restrict__ r_uniform,
                                                 float* __restrict__ r_noisy,
                                                 int B, int L) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * L * 3;
    if (idx >= total) return;
    int l = static_cast<int>((idx / 3) % L);
    float t = t_scalar[0];
    float t_l = is_fixed[l] ? 0.0f : t;
    float x = x_noisy[idx];
    r_uniform[idx] = x * rsqrtf(t * t + kSigmaData * kSigmaData);
    r_noisy[idx] = x * rsqrtf(t_l * t_l + kSigmaData * kSigmaData);
}

__global__ inline void scale_positions_out_kernel(const float* __restrict__ r_update,
                                                  const float* __restrict__ x_noisy,
                                                  const float* __restrict__ t_scalar,
                                                  const uint8_t* __restrict__ is_fixed,
                                                  float* __restrict__ x_out,
                                                  int B, int L) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * L * 3;
    if (idx >= total) return;
    int l = static_cast<int>((idx / 3) % L);
    float t_l = is_fixed[l] ? 0.0f : t_scalar[0];
    float s2 = kSigmaData * kSigmaData;
    float denom = s2 + t_l * t_l;
    float c_skip = s2 / denom;
    float c_out = (kSigmaData * t_l) * rsqrtf(denom);
    x_out[idx] = c_skip * x_noisy[idx] + c_out * r_update[idx];
}

__global__ inline void scatter_mean_csr_kernel(const float* __restrict__ in_atoms,
                                               const int32_t* __restrict__ csr_offsets,
                                               const int32_t* __restrict__ csr_indices,
                                               float* __restrict__ out_toks,
                                               int B, int L, int I, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * I * C;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C);
    size_t bi = idx / C;
    int t = static_cast<int>(bi % I);
    int b = static_cast<int>(bi / I);
    int a0 = csr_offsets[t];
    int a1 = csr_offsets[t + 1];
    int cnt = a1 - a0;
    if (cnt <= 0) {
        out_toks[idx] = 0.0f;
        return;
    }
    float acc = 0.0f;
    size_t b_off = static_cast<size_t>(b) * L;
    for (int k = a0; k < a1; ++k) {
        int l = csr_indices[k];
        acc += in_atoms[(b_off + l) * C + c];
    }
    out_toks[idx] = acc / static_cast<float>(cnt);
}

// ============================================================================
// Wave64/Wave32-Safe GCA & Local/Pairformer Attention Kernels (32 threads/CTA)
// ============================================================================
__global__ inline void downcast_gca_attn_kernel(const float* __restrict__ q_proj,
                                                const float* __restrict__ k_proj,
                                                const float* __restrict__ v_proj,
                                                const float* __restrict__ g_pre,
                                                const int32_t* __restrict__ csr_offsets,
                                                const int32_t* __restrict__ csr_indices,
                                                float* __restrict__ out,
                                                int B, int I, int L) {
    int bh_t = blockIdx.x;
    int total_warps = B * I * 4;
    if (bh_t >= total_warps) return;
    int h = bh_t & 3;
    int bt = bh_t >> 2;
    int t = bt % I;
    int b = bt / I;
    int lane = threadIdx.x;

    int a0 = csr_offsets[t];
    int a1 = csr_offsets[t + 1];
    int cnt = a1 - a0;
    size_t q_off = (static_cast<size_t>(b) * I + t) * 128 + h * 32 + lane;
    if (cnt <= 0) {
        out[q_off] = 0.0f;
        return;
    }

    constexpr float kScale = 0.17677669529663687f;
    float qv = q_proj[q_off] * kScale;
    size_t kv_base = static_cast<size_t>(b) * L;

    float max_logit = -1e30f;
    for (int k = 0; k < cnt; ++k) {
        int l = csr_indices[a0 + k];
        float kv = k_proj[(kv_base + l) * 128 + h * 32 + lane];
        float dot = subwarp32_reduce_sum_bcast(qv * kv);
        if (dot > max_logit) max_logit = dot;
    }

    float sum_exp = 0.0f;
    float acc = 0.0f;
    for (int k = 0; k < cnt; ++k) {
        int l = csr_indices[a0 + k];
        size_t loff = (kv_base + l) * 128 + h * 32 + lane;
        float kv = k_proj[loff];
        float dot = subwarp32_reduce_sum_bcast(qv * kv);
        float w = expf(dot - max_logit);
        sum_exp += w;
        acc += w * v_proj[loff];
    }
    float gv = sigmoidf_fast(g_pre[q_off]);
    out[q_off] = (acc / sum_exp) * gv;
}

__global__ inline void upcast_gca_attn_kernel(const float* __restrict__ q_proj,
                                              const float* __restrict__ k_proj,
                                              const float* __restrict__ v_proj,
                                              const float* __restrict__ g_pre,
                                              const int32_t* __restrict__ tok_idx,
                                              float* __restrict__ out,
                                              int B, int L, int I) {
    int blh = blockIdx.x;
    if (blh >= B * L * 4) return;
    int h = blh & 3;
    int bl = blh >> 2;
    int l = bl % L;
    int b = bl / L;
    int lane = threadIdx.x;

    int t = tok_idx[l];
    size_t q_off = (static_cast<size_t>(b) * L + l) * 128 + h * 32 + lane;
    constexpr float kScale = 0.17677669529663687f;
    float qv = q_proj[q_off] * kScale;

    float logits[3];
    size_t kv_tok_base = (static_cast<size_t>(b) * I + t) * 3;
    #pragma unroll
    for (int s = 0; s < 3; ++s) {
        float kv = k_proj[(kv_tok_base + s) * 128 + h * 32 + lane];
        logits[s] = subwarp32_reduce_sum_bcast(qv * kv);
    }
    float mx = fmaxf(logits[0], fmaxf(logits[1], logits[2]));
    float w0 = expf(logits[0] - mx);
    float w1 = expf(logits[1] - mx);
    float w2 = expf(logits[2] - mx);
    float inv = 1.0f / (w0 + w1 + w2);
    float acc = w0 * v_proj[(kv_tok_base + 0) * 128 + h * 32 + lane] +
                w1 * v_proj[(kv_tok_base + 1) * 128 + h * 32 + lane] +
                w2 * v_proj[(kv_tok_base + 2) * 128 + h * 32 + lane];
    out[q_off] = (acc * inv) * sigmoidf_fast(g_pre[q_off]);
}

// ============================================================================
// GPU Deterministic create_attention_indices
// ============================================================================
__device__ __forceinline__ bool pair_less(float d1, int i1, float d2, int i2) {
    return (d1 < d2) || (d1 == d2 && i1 < i2);
}

__device__ inline void bitonic_sort_256_pairs(float* s_d, int* s_i, int tid) {
    for (int k = 2; k <= 256; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int block_idx = tid / j;
            int offset = tid % j;
            int a = block_idx * (2 * j) + offset;
            int b = a + j;
            bool asc = ((a & k) == 0);
            float da = s_d[a], db = s_d[b];
            int ia = s_i[a], ib = s_i[b];
            bool swap = asc ? pair_less(db, ib, da, ia) : pair_less(da, ia, db, ib);
            if (swap) {
                s_d[a] = db; s_i[a] = ib;
                s_d[b] = da; s_i[b] = ia;
            }
            __syncthreads();
        }
    }
}

__device__ inline void bitonic_sort_128_ints(int* s_i, int tid) {
    for (int k = 2; k <= 128; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            if (tid < 64) {
                int block_idx = tid / j;
                int offset = tid % j;
                int a = block_idx * (2 * j) + offset;
                int b = a + j;
                bool asc = ((a & k) == 0);
                int ia = s_i[a], ib = s_i[b];
                if (asc ? (ib < ia) : (ia < ib)) {
                    s_i[a] = ib;
                    s_i[b] = ia;
                }
            }
            __syncthreads();
        }
    }
}

__global__ inline void fill_identity_indices_kernel(int32_t* __restrict__ indices,
                                                    int B, int N) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * N * N;
    if (idx < total) indices[idx] = static_cast<int32_t>(idx % N);
}

__global__ inline void sparse_attn_indices_regular_kernel(const float* __restrict__ coords,
                                                          const uint8_t* __restrict__ forced_mask,
                                                          int32_t* __restrict__ out_indices,
                                                          int B, int N, int K) {
    int bi = blockIdx.x;
    if (bi >= B * N) return;
    int i = bi % N;
    int b = bi / N;
    int tid = threadIdx.x;

    __shared__ float s_d[256];
    __shared__ int s_i[256];

    const float* xb = coords + static_cast<size_t>(b) * N * 3;
    float xi = xb[i * 3 + 0];
    float yi = xb[i * 3 + 1];
    float zi = xb[i * 3 + 2];
    const uint8_t* mask_row = forced_mask + static_cast<size_t>(i) * N;

    constexpr float kInf = 1e30f;
    s_d[tid] = kInf;
    s_i[tid] = 0x7fffffff;
    __syncthreads();

    for (int base = 0; base < N; base += 128) {
        int j = base + tid;
        if (j < N) {
            if (mask_row[j]) {
                s_d[128 + tid] = -2.0f;
                s_i[128 + tid] = j;
            } else {
                float dx = xi - xb[j * 3 + 0];
                float dy = yi - xb[j * 3 + 1];
                float dz = zi - xb[j * 3 + 2];
                s_d[128 + tid] = sqrtf(dx * dx + dy * dy + dz * dz);
                s_i[128 + tid] = j;
            }
        } else {
            s_d[128 + tid] = kInf;
            s_i[128 + tid] = 0x7fffffff;
        }
        __syncthreads();
        bitonic_sort_256_pairs(s_d, s_i, tid);
    }

    if (tid >= K) s_i[tid] = 0x7fffffff;
    __syncthreads();
    bitonic_sort_128_ints(s_i, tid);

    if (tid < K) {
        out_indices[(static_cast<size_t>(b) * N + i) * K + tid] = s_i[tid];
    }
}

__global__ inline void sparse_attn_indices_interchain_kernel(const float* __restrict__ coords,
                                                             const int32_t* __restrict__ tok_idx,
                                                             const int32_t* __restrict__ chain_id,
                                                             const uint8_t* __restrict__ base_mask,
                                                             int32_t* __restrict__ out_indices,
                                                             int B, int N, int K,
                                                             int n_seq_neigh,
                                                             int k_intra, int k_inter) {
    int bi = blockIdx.x;
    if (bi >= B * N) return;
    int i = bi % N;
    int b = bi / N;
    int tid = threadIdx.x;

    __shared__ float s_d[256];
    __shared__ int s_i[256];
    __shared__ int s_reserved[128];
    __shared__ uint8_t s_filled[128];

    const float* xb = coords + static_cast<size_t>(b) * N * 3;
    float xi = xb[i * 3 + 0];
    float yi = xb[i * 3 + 1];
    float zi = xb[i * 3 + 2];
    int ci = chain_id[i];
    int ti = tok_idx[i];
    const uint8_t* bmask = base_mask + static_cast<size_t>(i) * N;
    constexpr float kInf = 1e30f;
    constexpr float kInterCutoff = 12.0f;

    s_d[tid] = kInf;
    s_i[tid] = 0x7fffffff;
    __syncthreads();
    for (int base = 0; base < N; base += 128) {
        int j = base + tid;
        float dval = kInf;
        int idxv = 0x7fffffff;
        if (j < N && bmask[j] && chain_id[j] != ci) {
            float dx = xi - xb[j * 3 + 0];
            float dy = yi - xb[j * 3 + 1];
            float dz = zi - xb[j * 3 + 2];
            float d = sqrtf(dx * dx + dy * dy + dz * dz);
            if (d < kInterCutoff) {
                dval = d;
                idxv = j;
            }
        }
        s_d[128 + tid] = dval;
        s_i[128 + tid] = idxv;
        __syncthreads();
        bitonic_sort_256_pairs(s_d, s_i, tid);
    }
    if (tid < k_inter) {
        s_reserved[tid] = s_i[tid];
        s_filled[tid] = (s_d[tid] < kInf * 0.5f) ? 1 : 0;
    } else {
        s_reserved[tid] = -1;
        s_filled[tid] = 0;
    }
    __syncthreads();

    s_d[tid] = kInf;
    s_i[tid] = 0x7fffffff;
    __syncthreads();
    for (int base = 0; base < N; base += 128) {
        int j = base + tid;
        float dval = kInf;
        int idxv = 0x7fffffff;
        if (j < N && bmask[j]) {
            bool is_res = false;
            for (int r = 0; r < k_inter; ++r) {
                if (s_filled[r] && s_reserved[r] == j) { is_res = true; break; }
            }
            if (!is_res) {
                bool same = (chain_id[j] == ci);
                bool local = (abs(ti - tok_idx[j]) <= n_seq_neigh);
                if (same && local) {
                    dval = -1.0f;
                } else {
                    float dx = xi - xb[j * 3 + 0];
                    float dy = yi - xb[j * 3 + 1];
                    float dz = zi - xb[j * 3 + 2];
                    float d = sqrtf(dx * dx + dy * dy + dz * dz);
                    dval = same ? d : (d + 1e6f);
                }
                idxv = j;
            }
        }
        s_d[128 + tid] = dval;
        s_i[128 + tid] = idxv;
        __syncthreads();
        bitonic_sort_256_pairs(s_d, s_i, tid);
    }

    int chosen = 0x7fffffff;
    if (tid < k_intra) {
        chosen = s_i[tid];
    } else if (tid < K) {
        int r = tid - k_intra;
        chosen = s_filled[r] ? s_reserved[r] : s_i[tid];
    }
    s_i[tid] = chosen;
    __syncthreads();
    bitonic_sort_128_ints(s_i, tid);
    if (tid < K) {
        out_indices[(static_cast<size_t>(b) * N + i) * K + tid] = s_i[tid];
    }
}

__global__ inline void atom_sparse_pairbias_attn_kernel(const float* __restrict__ q,
                                                        const float* __restrict__ k_mat,
                                                        const float* __restrict__ v_mat,
                                                        const float* __restrict__ g_pre,
                                                        const float* __restrict__ pll,
                                                        const float* __restrict__ w_b,
                                                        const int32_t* __restrict__ indices,
                                                        float* __restrict__ out,
                                                        int B, int L, int K) {
    int blh = blockIdx.x;
    if (blh >= B * L * 4) return;
    int h = blh & 3;
    int bl = blh >> 2;
    int i = bl % L;
    int b = bl / L;
    int lane = threadIdx.x;

    __shared__ float s_logits[128];

    constexpr float kScale = 0.17677669529663687f;
    size_t b_off = static_cast<size_t>(b) * L;
    size_t qi_off = (b_off + i) * 128 + h * 32 + lane;
    float qv = q[qi_off] * kScale;
    float wb_val = (lane < 16) ? w_b[h * 16 + lane] : 0.0f;

    const int32_t* idx_row = indices + (b_off + i) * K;
    size_t pll_row = static_cast<size_t>(i) * L;

    float max_logit = -1e30f;
    for (int k = 0; k < K; ++k) {
        int j = idx_row[k];
        float kv = k_mat[(b_off + j) * 128 + h * 32 + lane];
        float pb_part = (lane < 16) ? (pll[(pll_row + j) * 16 + lane] * wb_val) : 0.0f;
        float logit = subwarp32_reduce_sum_bcast(qv * kv + pb_part);
        if (lane == 0) s_logits[k] = logit;
        if (logit > max_logit) max_logit = logit;
    }
    __syncthreads();

    float sum_exp = 0.0f;
    for (int k = lane; k < K; k += 32) {
        float e = expf(s_logits[k] - max_logit);
        s_logits[k] = e;
        sum_exp += e;
    }
    float inv_sum = 1.0f / subwarp32_reduce_sum_bcast(sum_exp);
    __syncthreads();

    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        int j = idx_row[k];
        float w = s_logits[k] * inv_sum;
        acc += w * v_mat[(b_off + j) * 128 + h * 32 + lane];
    }
    out[qi_off] = acc * sigmoidf_fast(g_pre[qi_off]);
}

__global__ inline void token_local_pairbias_attn_kernel(const float* __restrict__ q,
                                                        const float* __restrict__ k_mat,
                                                        const float* __restrict__ v_mat,
                                                        const float* __restrict__ g_pre,
                                                        const float* __restrict__ b_iih,
                                                        const int32_t* __restrict__ indices,
                                                        float* __restrict__ out,
                                                        int B, int I, int K) {
    int bih = blockIdx.x;
    if (bih >= B * I * 16) return;
    int h = bih & 15;
    int bi = bih >> 4;
    int i = bi % I;
    int b = bi / I;
    int lane = threadIdx.x;

    __shared__ float s_logits[128];

    constexpr float kScale = 0.14433756729740643f;
    size_t b_off = static_cast<size_t>(b) * I;
    size_t q_base = (b_off + i) * 768 + h * 48;
    float q0 = q[q_base + lane] * kScale;
    float q1 = (lane < 16) ? (q[q_base + 32 + lane] * kScale) : 0.0f;

    const int32_t* idx_row = indices + (b_off + i) * K;
    size_t b_row = (static_cast<size_t>(b) * I + i) * I;

    float max_logit = -1e30f;
    for (int k = 0; k < K; ++k) {
        int j = idx_row[k];
        size_t k_base = (b_off + j) * 768 + h * 48;
        float prod = q0 * k_mat[k_base + lane];
        if (lane < 16) prod += q1 * k_mat[k_base + 32 + lane];
        float dot = subwarp32_reduce_sum_bcast(prod);
        float logit = dot + b_iih[(b_row + j) * 16 + h];
        if (lane == 0) s_logits[k] = logit;
        if (logit > max_logit) max_logit = logit;
    }
    __syncthreads();

    float sum_exp = 0.0f;
    for (int k = lane; k < K; k += 32) {
        float e = expf(s_logits[k] - max_logit);
        s_logits[k] = e;
        sum_exp += e;
    }
    float inv_sum = 1.0f / subwarp32_reduce_sum_bcast(sum_exp);
    __syncthreads();

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int k = 0; k < K; ++k) {
        int j = idx_row[k];
        float w = s_logits[k] * inv_sum;
        size_t v_base = (b_off + j) * 768 + h * 48;
        acc0 += w * v_mat[v_base + lane];
        if (lane < 16) acc1 += w * v_mat[v_base + 32 + lane];
    }
    out[q_base + lane] = acc0 * sigmoidf_fast(g_pre[q_base + lane]);
    if (lane < 16) {
        out[q_base + 32 + lane] = acc1 * sigmoidf_fast(g_pre[q_base + 32 + lane]);
    }
}

__global__ inline void pairformer_attn_kernel(const float* __restrict__ q,
                                              const float* __restrict__ k_mat,
                                              const float* __restrict__ v_mat,
                                              const float* __restrict__ g_pre,
                                              const float* __restrict__ b_iih,
                                              float* __restrict__ out,
                                              int B, int I) {
    int bih = blockIdx.x;
    if (bih >= B * I * 16) return;
    int h = bih & 15;
    int bi = bih >> 4;
    int i = bi % I;
    int b = bi / I;
    int lane = threadIdx.x;

    constexpr float kScale = 0.20412414523193154f;
    size_t b_off = static_cast<size_t>(b) * I;
    size_t q_base = (b_off + i) * 384 + h * 24;
    float qv = (lane < 24) ? (q[q_base + lane] * kScale) : 0.0f;
    size_t b_row = (static_cast<size_t>(b) * I + i) * I;

    float max_logit = -1e30f;
    for (int j = 0; j < I; ++j) {
        size_t k_base = (b_off + j) * 384 + h * 24;
        float kv = (lane < 24) ? k_mat[k_base + lane] : 0.0f;
        float logit = subwarp32_reduce_sum_bcast(qv * kv) + b_iih[(b_row + j) * 16 + h];
        if (logit > max_logit) max_logit = logit;
    }

    float sum_exp = 0.0f;
    float acc = 0.0f;
    for (int j = 0; j < I; ++j) {
        size_t k_base = (b_off + j) * 384 + h * 24;
        float kv = (lane < 24) ? k_mat[k_base + lane] : 0.0f;
        float logit = subwarp32_reduce_sum_bcast(qv * kv) + b_iih[(b_row + j) * 16 + h];
        float w = expf(logit - max_logit);
        sum_exp += w;
        if (lane < 24) acc += w * v_mat[k_base + lane];
    }

    if (lane < 24) {
        out[q_base + lane] = (acc / sum_exp) * sigmoidf_fast(g_pre[q_base + lane]);
    }
}

__global__ inline void decode_sequence_head_kernel(const float* __restrict__ logits,
                                                   const float* __restrict__ valid_mask,
                                                   int32_t* __restrict__ out_indices,
                                                   int B, int I) {
    int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= B * I) return;
    const float* row = logits + static_cast<size_t>(bi) * 32;
    float mx = row[0];
    for (int k = 1; k < 32; ++k) mx = fmaxf(mx, row[k]);
    float best_p = -1.0f;
    int best_k = 0;
    for (int k = 0; k < 32; ++k) {
        float p = expf(row[k] - mx) * valid_mask[k];
        if (p > best_p) {
            best_p = p;
            best_k = k;
        }
    }
    out_indices[bi] = best_k;
}

__device__ __forceinline__ uint4 rfd3_philox4x32_10(uint4 ctr, uint2 key) {
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = static_cast<uint64_t>(kM0) * ctr.x;
        uint64_t p1 = static_cast<uint64_t>(kM1) * ctr.z;
        ctr = make_uint4(static_cast<uint32_t>(p1 >> 32) ^ ctr.y ^ key.x,
                         static_cast<uint32_t>(p1),
                         static_cast<uint32_t>(p0 >> 32) ^ ctr.w ^ key.y,
                         static_cast<uint32_t>(p0));
        key.x += kW0;
        key.y += kW1;
    }
    return ctr;
}

__device__ __forceinline__ float2 rfd3_box_muller(uint32_t u0, uint32_t u1) {
    constexpr float kScale = 2.3283064365386963e-10f;
    constexpr float kTwoPi = 6.28318530717958647692f;
    float a = (static_cast<float>(u0) + 0.5f) * kScale;
    float b = (static_cast<float>(u1) + 0.5f) * kScale;
    float r = sqrtf(-2.0f * logf(fmaxf(a, 1e-38f)));
    float s, c;
    sincosf(kTwoPi * b, &s, &c);
    return make_float2(r * c, r * s);
}

__global__ inline void rfd3_init_x_kernel(const float* __restrict__ base_coords,
                                          const uint8_t* __restrict__ is_fixed,
                                          float* __restrict__ x_out,
                                          int B, int L, float c0, uint64_t seed) {
    size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * L * 3;
    size_t base = idx4 * 4;
    if (base >= total) return;
    uint2 key = make_uint2(static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
    uint4 rnd = rfd3_philox4x32_10(make_uint4(static_cast<uint32_t>(idx4),
                                              static_cast<uint32_t>(idx4 >> 32), 0u, 0x5246u), key);
    float2 g0 = rfd3_box_muller(rnd.x, rnd.y);
    float2 g1 = rfd3_box_muller(rnd.z, rnd.w);
    float vals[4] = {g0.x, g0.y, g1.x, g1.y};
    for (int k = 0; k < 4; ++k) {
        size_t pos = base + k;
        if (pos < total) {
            int l = static_cast<int>((pos / 3) % L);
            int d = static_cast<int>(pos % 3);
            float noise = is_fixed[l] ? 0.0f : (c0 * vals[k]);
            x_out[pos] = base_coords[l * 3 + d] + noise;
        }
    }
}

__global__ inline void rfd3_add_step_noise_kernel(const float* __restrict__ x_cur,
                                                  const uint8_t* __restrict__ is_fixed,
                                                  float* __restrict__ x_noisy,
                                                  int B, int L, float sigma_eps,
                                                  uint64_t seed, uint32_t step_id) {
    size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * L * 3;
    size_t base = idx4 * 4;
    if (base >= total) return;
    uint2 key = make_uint2(static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
    uint4 rnd = rfd3_philox4x32_10(make_uint4(static_cast<uint32_t>(idx4),
                                              static_cast<uint32_t>(idx4 >> 32), step_id, 0x4433u), key);
    float2 g0 = rfd3_box_muller(rnd.x, rnd.y);
    float2 g1 = rfd3_box_muller(rnd.z, rnd.w);
    float vals[4] = {g0.x, g0.y, g1.x, g1.y};
    for (int k = 0; k < 4; ++k) {
        size_t pos = base + k;
        if (pos < total) {
            int l = static_cast<int>((pos / 3) % L);
            float noise = is_fixed[l] ? 0.0f : (sigma_eps * vals[k]);
            x_noisy[pos] = x_cur[pos] + noise;
        }
    }
}

__global__ inline void rfd3_add_given_noise_kernel(const float* __restrict__ x_cur,
                                                   const float* __restrict__ unit_eps,
                                                   const uint8_t* __restrict__ is_fixed,
                                                   float* __restrict__ x_noisy,
                                                   int B, int L, float sigma_eps) {
    size_t pos = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * L * 3;
    if (pos >= total) return;
    int l = static_cast<int>((pos / 3) % L);
    float noise = is_fixed[l] ? 0.0f : (sigma_eps * unit_eps[pos]);
    x_noisy[pos] = x_cur[pos] + noise;
}

__global__ inline void rfd3_edm_update_kernel(const float* __restrict__ x_noisy,
                                              const float* __restrict__ x_denoised,
                                              const float* __restrict__ x_denoised_ref,
                                              float* __restrict__ x_cur,
                                              int B, int L, int L_ref,
                                              float t_hat, float d_t, float step_scale,
                                              float cfg_scale) {
    size_t pos = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * L * 3;
    if (pos >= total) return;
    int d = static_cast<int>(pos % 3);
    size_t bl = pos / 3;
    int l = static_cast<int>(bl % L);
    int b = static_cast<int>(bl / L);

    float xn = x_noisy[pos];
    float delta = (xn - x_denoised[pos]) / t_hat;
    if (x_denoised_ref != nullptr) {
        float delta_ref = 0.0f;
        if (l < L_ref) {
            size_t ref_pos = (static_cast<size_t>(b) * L_ref + l) * 3 + d;
            delta_ref = (xn - x_denoised_ref[ref_pos]) / t_hat;
        }
        delta = delta + (cfg_scale - 1.0f) * (delta - delta_ref);
    }
    x_cur[pos] = xn + step_scale * d_t * delta;
}

__global__ inline void strip_coords_kernel(const float* __restrict__ src,
                                           float* __restrict__ dst,
                                           int B, int L, int L_ref) {
    size_t pos = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * L_ref * 3;
    if (pos >= total) return;
    int d = static_cast<int>(pos % 3);
    size_t bl = pos / 3;
    int l = static_cast<int>(bl % L_ref);
    int b = static_cast<int>(bl / L_ref);
    dst[pos] = src[(static_cast<size_t>(b) * L + l) * 3 + d];
}

__global__ inline void apply_symmetry_com_and_transform_kernel(
    float* __restrict__ x,
    float* __restrict__ x_tmp,
    const int32_t* __restrict__ asu_src_atom,
    const int32_t* __restrict__ sym_transform_id,
    const float* __restrict__ transforms_R,
    const float* __restrict__ transforms_t,
    int B, int L, int do_com_center) {
    int b = blockIdx.x;
    if (b >= B) return;
    float* xb = x + static_cast<size_t>(b) * L * 3;
    float* tb = x_tmp + static_cast<size_t>(b) * L * 3;

    if (do_com_center) {
        float sx = 0.0f, sy = 0.0f, sz = 0.0f, sc = 0.0f;
        for (int l = threadIdx.x; l < L; l += blockDim.x) {
            if (asu_src_atom[l] >= 0) {
                sx += xb[l * 3 + 0];
                sy += xb[l * 3 + 1];
                sz += xb[l * 3 + 2];
                sc += 1.0f;
            }
        }
        __shared__ float smem[kMaxWavesPerBlock];
        float total_c = vprot_block_reduce_sum(sc, smem);
        float inv = (total_c > 0.0f) ? (1.0f / total_c) : 0.0f;
        float mx = vprot_block_reduce_sum(sx, smem) * inv;
        float my = vprot_block_reduce_sum(sy, smem) * inv;
        float mz = vprot_block_reduce_sum(sz, smem) * inv;
        for (int l = threadIdx.x; l < L; l += blockDim.x) {
            if (asu_src_atom[l] >= 0) {
                tb[l * 3 + 0] = xb[l * 3 + 0] - mx;
                tb[l * 3 + 1] = xb[l * 3 + 1] - my;
                tb[l * 3 + 2] = xb[l * 3 + 2] - mz;
            } else {
                tb[l * 3 + 0] = xb[l * 3 + 0];
                tb[l * 3 + 1] = xb[l * 3 + 1];
                tb[l * 3 + 2] = xb[l * 3 + 2];
            }
        }
    } else {
        for (int l = threadIdx.x; l < L; l += blockDim.x) {
            tb[l * 3 + 0] = xb[l * 3 + 0];
            tb[l * 3 + 1] = xb[l * 3 + 1];
            tb[l * 3 + 2] = xb[l * 3 + 2];
        }
    }
    __syncthreads();

    for (int l = threadIdx.x; l < L; l += blockDim.x) {
        int src = asu_src_atom[l];
        int tid = sym_transform_id[l];
        if (src >= 0 && tid >= 0) {
            float ax = tb[src * 3 + 0];
            float ay = tb[src * 3 + 1];
            float az = tb[src * 3 + 2];
            const float* R = transforms_R + tid * 9;
            const float* T = transforms_t + tid * 3;
            xb[l * 3 + 0] = ax * R[0] + ay * R[3] + az * R[6] + T[0];
            xb[l * 3 + 1] = ax * R[1] + ay * R[4] + az * R[7] + T[1];
            xb[l * 3 + 2] = ax * R[2] + ay * R[5] + az * R[8] + T[2];
        } else {
            xb[l * 3 + 0] = tb[l * 3 + 0];
            xb[l * 3 + 1] = tb[l * 3 + 1];
            xb[l * 3 + 2] = tb[l * 3 + 2];
        }
    }
}

}  // namespace rfd3
}  // namespace vprot
