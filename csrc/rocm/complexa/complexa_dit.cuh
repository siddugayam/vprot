#pragma once

#include "complexa_weights.cuh"
#include "cuda_utils.cuh"
#include "rocblas_ops.hpp"
#include "tc_ops.cuh"
#include "wave_ops.hpp"

#include <cmath>
#include <cstdint>

namespace vprot {
namespace complexa {

static constexpr float kCxLnEps = 1e-5f;

// ============================================================================
// Low-Precision Traits (FP16 on gfx908/RDNA, BF16 on gfx90a/gfx942)
// ============================================================================
template <typename LowT>
struct CxLowTraits;

template <>
struct CxLowTraits<__half> {
    using ShadowT = FP16Shadow;
    static __device__ __forceinline__ __half from_f32(float v) {
        return __float2half_rn(fminf(fmaxf(v, -65000.0f), 65000.0f));
    }
    static __device__ __forceinline__ float to_f32(__half v) { return __half2float(v); }
    static inline const __half* folded_w(const CxFoldedPairBias& f) { return f.d_w_fp16; }
    static inline void gemm_nn_t_f32out(rocblas_handle h, int M, int N, int K,
                                        const __half* X, const __half* W, float* Y,
                                        float alpha = 1.0f, float beta = 0.0f) {
        vprot::gemm_fp16_nn_t_f32out(h, M, N, K, X, W, Y, alpha, beta);
    }
    static inline void gemm_strided_batched_f32out(
        rocblas_handle h, bool transA, bool transB, int M, int N, int K,
        const __half* A, int lda, int64_t strideA,
        const __half* B, int ldb, int64_t strideB,
        float* C, int ldc, int64_t strideC, int batch_count,
        float alpha = 1.0f, float beta = 0.0f) {
        vprot::gemm_fp16_strided_batched_f32out(
            h, transA, transB, M, N, K, A, lda, strideA, B, ldb, strideB,
            C, ldc, strideC, batch_count, alpha, beta);
    }
    static inline void linear_f32in(rocblas_handle h, hipStream_t stream,
                                    const float* X, const __half* W, const float* b,
                                    float* Y, int M, int N, int K, DeviceArena& scratch) {
        linear_f32in_fp16tc_f32out(h, stream, X, W, b, Y, M, N, K, scratch);
    }
};

template <>
struct CxLowTraits<__hip_bfloat16> {
    using ShadowT = BF16Shadow;
    static __device__ __forceinline__ __hip_bfloat16 from_f32(float v) {
        return __float2bfloat16_rn(v);
    }
    static __device__ __forceinline__ float to_f32(__hip_bfloat16 v) { return __bfloat162float(v); }
    static inline const __hip_bfloat16* folded_w(const CxFoldedPairBias& f) { return f.d_w_bf16; }
    static inline void gemm_nn_t_f32out(rocblas_handle h, int M, int N, int K,
                                        const __hip_bfloat16* X, const __hip_bfloat16* W, float* Y,
                                        float alpha = 1.0f, float beta = 0.0f) {
        vprot::gemm_bf16_nn_t_f32out(h, M, N, K, X, W, Y, alpha, beta);
    }
    static inline void gemm_strided_batched_f32out(
        rocblas_handle h, bool transA, bool transB, int M, int N, int K,
        const __hip_bfloat16* A, int lda, int64_t strideA,
        const __hip_bfloat16* B, int ldb, int64_t strideB,
        float* C, int ldc, int64_t strideC, int batch_count,
        float alpha = 1.0f, float beta = 0.0f) {
        vprot::gemm_bf16_strided_batched_f32out(
            h, transA, transB, M, N, K, A, lda, strideA, B, ldb, strideB,
            C, ldc, strideC, batch_count, alpha, beta);
    }
    static inline void linear_f32in(rocblas_handle h, hipStream_t stream,
                                    const float* X, const __hip_bfloat16* W, const float* b,
                                    float* Y, int M, int N, int K, DeviceArena& scratch) {
        linear_f32in_bf16tc_f32out(h, stream, X, W, b, Y, M, N, K, scratch);
    }
};

// ============================================================================
// Basic Linear & Bias Helpers
// ============================================================================
__global__ inline void cx_add_bias_f32_kernel(float* __restrict__ Y,
                                              const float* __restrict__ bias,
                                              size_t M, int N) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = M * static_cast<size_t>(N);
    if (idx < total) Y[idx] += bias[idx % N];
}

inline void cx_linear_f32(rocblas_handle h, hipStream_t stream,
                          const float* X, const float* W, const float* bias,
                          float* Y, int M, int N, int K, float beta = 0.0f) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    vprot::gemm_nn_t_f32(h, M, N, K, X, K, W, K, Y, N, 1.0f, beta);
    if (bias) {
        size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
        cx_add_bias_f32_kernel<<<(total + 255) / 256, 256, 0, stream>>>(Y, bias, static_cast<size_t>(M), N);
    }
}

template <typename LowT>
inline void cx_linear_low_f32out(rocblas_handle h, hipStream_t stream,
                                 const LowT* X, const LowT* W, const float* bias,
                                 float* Y, int M, int N, int K, float beta = 0.0f) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    CxLowTraits<LowT>::gemm_nn_t_f32out(h, M, N, K, X, W, Y, 1.0f, beta);
    if (bias) {
        size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
        cx_add_bias_f32_kernel<<<(total + 255) / 256, 256, 0, stream>>>(Y, bias, static_cast<size_t>(M), N);
    }
}

template <typename LowT>
__global__ inline void cx_layernorm_to_low_kernel(const float* __restrict__ X,
                                                  const float* __restrict__ W,
                                                  const float* __restrict__ B,
                                                  LowT* __restrict__ Y,
                                                  int rows, int C, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = X + static_cast<size_t>(r) * C;
    LowT* yr = Y + static_cast<size_t>(r) * C;

    __shared__ float smem[kMaxWavesPerBlock];
    float sum = 0.0f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) sum += xr[i];
    float mean = vprot_block_reduce_sum(sum, smem) / static_cast<float>(C);

    float vsum = 0.0f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        float d = xr[i] - mean;
        vsum += d * d;
    }
    float inv_std = rsqrtf(vprot_block_reduce_sum(vsum, smem) / static_cast<float>(C) + eps);

    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        float v = (xr[i] - mean) * inv_std;
        if (W) v *= W[i];
        if (B) v += B[i];
        yr[i] = CxLowTraits<LowT>::from_f32(v);
    }
}

template <typename LowT>
inline void cx_launch_layernorm_to_low(const float* X, const float* W, const float* B,
                                       LowT* Y, int rows, int C, float eps, hipStream_t stream) {
    if (rows <= 0) return;
    int threads = (C <= 64) ? 64 : ((C <= 128) ? 128 : 256);
    cx_layernorm_to_low_kernel<LowT><<<rows, threads, 0, stream>>>(X, W, B, Y, rows, C, eps);
}

__global__ inline void cx_sigmoid_mul_inplace_kernel(float* __restrict__ o,
                                                     const float* __restrict__ g_lin,
                                                     size_t total) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        float g = 1.0f / (1.0f + expf(-g_lin[idx]));
        o[idx] *= g;
    }
}

// ============================================================================
// Exact Feature Construction Kernels (Zero atomicAdd, Deterministic)
// ============================================================================

__global__ inline void cx_time_embed_pair_kernel(const float* __restrict__ d_t_pair,
                                                 float* __restrict__ out512,
                                                 int edim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 2 * edim) return;
    int mode = idx / edim;
    int c = idx % edim;
    int half = edim / 2;
    int k = (c < half) ? c : (c - half);
    float t_scaled = d_t_pair[mode] * 2000.0f;
    float log_step = logf(2000.0f) / static_cast<float>(half - 1);
    float arg = t_scaled * expf(-log_step * static_cast<float>(k));
    out512[idx] = (c < half) ? sinf(arg) : cosf(arg);
}

__global__ inline void cx_idx_embed_kernel(float* __restrict__ out, int N, int edim) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * edim;
    if (idx >= total) return;
    int c = static_cast<int>(idx % edim);
    int r = static_cast<int>(idx / edim);
    int half = edim / 2;
    int k = (c < half) ? c : (c - half);
    constexpr float kPi = 3.14159265358979323846f;
    float pos = static_cast<float>(r + 1);
    float denom = powf(2056.0f, 2.0f * static_cast<float>(k) / static_cast<float>(edim));
    float arg = pos * kPi / denom;
    out[idx] = (c < half) ? sinf(arg) : cosf(arg);
}

__global__ inline void cx_build_binder_seq_feats_kernel(
    const float* __restrict__ xt_ca,
    const float* __restrict__ xt_lat,
    const float* __restrict__ xsc_ca,
    const float* __restrict__ xsc_lat,
    const float* __restrict__ idx_emb,
    const int32_t* __restrict__ d_has_sc,
    float* __restrict__ out,
    int B, int N_b) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    constexpr int D = 302;
    size_t total = static_cast<size_t>(B) * N_b * D;
    if (idx >= total) return;
    int c = static_cast<int>(idx % D);
    size_t bn = idx / D;
    int n = static_cast<int>(bn % N_b);
    float sc = (d_has_sc[0] != 0) ? 1.0f : 0.0f;
    float v = 0.0f;
    if (c < 3) v = xt_ca[bn * 3 + c];
    else if (c < 11) v = xt_lat[bn * 8 + (c - 3)];
    else if (c < 14) v = sc * xsc_ca[bn * 3 + (c - 11)];
    else if (c < 22) v = sc * xsc_lat[bn * 8 + (c - 14)];
    else if (c >= 46) v = idx_emb[static_cast<size_t>(n) * 256 + (c - 46)];
    out[idx] = v;
}

__device__ __forceinline__ int cx_bucketize(float val, float lo, float hi, int n_limits) {
    if (val <= lo) return 0;
    if (val > hi) return n_limits;
    float step = (hi - lo) / static_cast<float>(n_limits - 1);
    int b = static_cast<int>(ceilf((val - lo) / step));
    if (b < 0) b = 0;
    if (b > n_limits) b = n_limits;
    while (b > 0 && val <= (lo + (hi - lo) * static_cast<float>(b - 1) / static_cast<float>(n_limits - 1))) --b;
    while (b < n_limits && val > (lo + (hi - lo) * static_cast<float>(b) / static_cast<float>(n_limits - 1))) ++b;
    return b;
}

__global__ inline void cx_build_binder_pair_feats_kernel(
    const float* __restrict__ xt_ca,
    const float* __restrict__ xsc_ca,
    const int32_t* __restrict__ d_has_sc,
    float* __restrict__ out,
    int B, int N_b) {
    size_t pair = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t NN = static_cast<size_t>(N_b) * N_b;
    size_t total = static_cast<size_t>(B) * NN;
    if (pair >= total) return;
    int b = static_cast<int>(pair / NN);
    size_t ij = pair % NN;
    int i = static_cast<int>(ij / N_b);
    int j = static_cast<int>(ij % N_b);

    float* row = out + pair * 219;
    for (int k = 0; k < 219; ++k) row[k] = 0.0f;

    int sep = i - j;
    int sep_bin = sep + 63;
    if (sep_bin < 0) sep_bin = 0;
    if (sep_bin > 126) sep_bin = 126;
    row[sep_bin] = 1.0f;

    const float* ci = xt_ca + (static_cast<size_t>(b) * N_b + i) * 3;
    const float* cj = xt_ca + (static_cast<size_t>(b) * N_b + j) * 3;
    float dx = ci[0] - cj[0], dy = ci[1] - cj[1], dz = ci[2] - cj[2];
    float d_xt = sqrtf(dx * dx + dy * dy + dz * dz);
    row[127 + cx_bucketize(d_xt, 0.1f, 3.0f, 29)] = 1.0f;

    if (d_has_sc[0] != 0) {
        const float* si = xsc_ca + (static_cast<size_t>(b) * N_b + i) * 3;
        const float* sj = xsc_ca + (static_cast<size_t>(b) * N_b + j) * 3;
        float sx = si[0] - sj[0], sy = si[1] - sj[1], sz = si[2] - sj[2];
        float d_sc = sqrtf(sx * sx + sy * sy + sz * sz);
        row[157 + cx_bucketize(d_sc, 0.1f, 3.0f, 29)] = 1.0f;
    }
}

__global__ inline void cx_build_upper_right_pair_feats_kernel(
    const float* __restrict__ xt_ca,
    const float* __restrict__ tgt_bb4,
    const uint8_t* __restrict__ tgt_has_cb,
    const float* __restrict__ tgt_hs,
    float* __restrict__ out,
    int B, int N_b, int N_t) {
    size_t pair = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t bt_stride = static_cast<size_t>(N_b) * N_t;
    size_t total = static_cast<size_t>(B) * bt_stride;
    if (pair >= total) return;
    int b = static_cast<int>(pair / bt_stride);
    size_t rem = pair % bt_stride;
    int i = static_cast<int>(rem / N_t);
    int j = static_cast<int>(rem % N_t);

    float* row = out + pair * 213;
    for (int k = 0; k < 213; ++k) row[k] = 0.0f;

    const float* ca = xt_ca + (static_cast<size_t>(b) * N_b + i) * 3;
    const float* t4 = tgt_bb4 + static_cast<size_t>(j) * 12;
    for (int a = 0; a < 4; ++a) {
        float dist = 0.0f;
        if (a < 3 || tgt_has_cb[j]) {
            float dx = ca[0] - t4[a * 3 + 0];
            float dy = ca[1] - t4[a * 3 + 1];
            float dz = ca[2] - t4[a * 3 + 2];
            dist = sqrtf(dx * dx + dy * dy + dz * dz);
        }
        row[127 + a * 21 + cx_bucketize(dist, 0.1f, 2.0f, 20)] = 1.0f;
    }
    row[211] = 1.0f;
    row[212] = tgt_hs[j];
}

__global__ inline void cx_build_lower_right_pair_feats_kernel(
    const float* __restrict__ tgt_bb4,
    const uint8_t* __restrict__ tgt_has_cb,
    const int32_t* __restrict__ tgt_pdb_idx,
    const int32_t* __restrict__ tgt_chains,
    const float* __restrict__ tgt_hs,
    float* __restrict__ out,
    int N_t) {
    size_t pair = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N_t) * N_t;
    if (pair >= total) return;
    int i = static_cast<int>(pair / N_t);
    int j = static_cast<int>(pair % N_t);

    float* row = out + pair * 213;
    for (int k = 0; k < 213; ++k) row[k] = 0.0f;

    int sep = tgt_pdb_idx[i] - tgt_pdb_idx[j];
    int sep_bin = sep + 63;
    if (sep_bin < 0) sep_bin = 0;
    if (sep_bin > 126) sep_bin = 126;
    row[sep_bin] = 1.0f;

    const float* cai = tgt_bb4 + static_cast<size_t>(i) * 12 + 3;
    const float* t4j = tgt_bb4 + static_cast<size_t>(j) * 12;
    for (int a = 0; a < 4; ++a) {
        float dist = 0.0f;
        if (a < 3 || tgt_has_cb[j]) {
            float dx = cai[0] - t4j[a * 3 + 0];
            float dy = cai[1] - t4j[a * 3 + 1];
            float dz = cai[2] - t4j[a * 3 + 2];
            dist = sqrtf(dx * dx + dy * dy + dz * dz);
        }
        row[127 + a * 21 + cx_bucketize(dist, 0.1f, 2.0f, 20)] = 1.0f;
    }
    row[211] = (tgt_chains[i] != tgt_chains[j]) ? 1.0f : 0.0f;
    row[212] = tgt_hs[i] + tgt_hs[j];
}

__global__ inline void cx_concat_seqs_kernel(
    const float* __restrict__ binder_s,
    const float* __restrict__ target_s,
    float* __restrict__ ext_s,
    int B, int N_b, int N_t, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int N_ext = N_b + N_t;
    size_t total = static_cast<size_t>(B) * N_ext * D;
    if (idx >= total) return;
    int c = static_cast<int>(idx % D);
    size_t bn = idx / D;
    int n = static_cast<int>(bn % N_ext);
    int b = static_cast<int>(bn / N_ext);
    if (n < N_b) {
        ext_s[idx] = binder_s[(static_cast<size_t>(b) * N_b + n) * D + c];
    } else {
        ext_s[idx] = target_s[static_cast<size_t>(n - N_b) * D + c];
    }
}

__global__ inline void cx_assemble_ext_pair_kernel(
    const float* __restrict__ ul,
    const float* __restrict__ ur,
    const float* __restrict__ lr,
    float* __restrict__ dst,
    int B, int N_b, int N_t, int Dp) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int N_ext = N_b + N_t;
    size_t total = static_cast<size_t>(B) * N_ext * N_ext * Dp;
    if (idx >= total) return;
    int c = static_cast<int>(idx % Dp);
    size_t tmp = idx / Dp;
    int j = static_cast<int>(tmp % N_ext);
    tmp /= N_ext;
    int i = static_cast<int>(tmp % N_ext);
    int b = static_cast<int>(tmp / N_ext);

    if (i < N_b && j < N_b) {
        dst[idx] = ul[((static_cast<size_t>(b) * N_b + i) * N_b + j) * Dp + c];
    } else if (i < N_b && j >= N_b) {
        dst[idx] = ur[((static_cast<size_t>(b) * N_b + i) * N_t + (j - N_b)) * Dp + c];
    } else if (i >= N_b && j < N_b) {
        dst[idx] = ur[((static_cast<size_t>(b) * N_b + j) * N_t + (i - N_b)) * Dp + c];
    } else {
        dst[idx] = lr[(static_cast<size_t>(i - N_b) * N_t + (j - N_b)) * Dp + c];
    }
}

__global__ inline void cx_build_decoder_seq_feats_kernel(
    const float* __restrict__ ca_nm,
    const float* __restrict__ z_lat,
    float* __restrict__ out,
    int B, int N, int latent_dim) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int D = 3 + latent_dim;
    size_t total = static_cast<size_t>(B) * N * D;
    if (idx >= total) return;
    int c = static_cast<int>(idx % D);
    size_t bn = idx / D;
    out[idx] = (c < 3) ? ca_nm[bn * 3 + c] : z_lat[bn * latent_dim + (c - 3)];
}

__global__ inline void cx_build_decoder_pair_feats_kernel(
    const float* __restrict__ ca_nm,
    float* __restrict__ out,
    int B, int N) {
    size_t pair = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t NN = static_cast<size_t>(N) * N;
    size_t total = static_cast<size_t>(B) * NN;
    if (pair >= total) return;
    int b = static_cast<int>(pair / NN);
    size_t ij = pair % NN;
    int i = static_cast<int>(ij / N);
    int j = static_cast<int>(ij % N);

    float* row = out + pair * 157;
    for (int k = 0; k < 157; ++k) row[k] = 0.0f;
    int sep_bin = (i - j) + 63;
    if (sep_bin < 0) sep_bin = 0;
    if (sep_bin > 126) sep_bin = 126;
    row[sep_bin] = 1.0f;

    const float* ci = ca_nm + (static_cast<size_t>(b) * N + i) * 3;
    const float* cj = ca_nm + (static_cast<size_t>(b) * N + j) * 3;
    float dx = ci[0] - cj[0], dy = ci[1] - cj[1], dz = ci[2] - cj[2];
    float d = sqrtf(dx * dx + dy * dy + dz * dz);
    row[127 + cx_bucketize(d, 0.1f, 3.0f, 29)] = 1.0f;
}

// ============================================================================
// Wave64/Wave32-Safe SwiGLU, Two-Class AdaLN, Output Scale, QKV + QK-LN
// ============================================================================

__global__ inline void cx_swiglu_chunk_f32_kernel(const float* __restrict__ inp,
                                                  float* __restrict__ out,
                                                  int rows, int H) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * H;
    if (idx >= total) return;
    size_t r = idx / H;
    int c = static_cast<int>(idx % H);
    float x = inp[r * static_cast<size_t>(2 * H) + c];
    float g = inp[r * static_cast<size_t>(2 * H) + H + c];
    out[idx] = (g / (1.0f + expf(-g))) * x;
}

template <typename LowT>
__global__ inline void cx_swiglu_chunk_to_low_kernel(const float* __restrict__ inp,
                                                     LowT* __restrict__ out,
                                                     int rows, int H) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * H;
    if (idx >= total) return;
    size_t r = idx / H;
    int c = static_cast<int>(idx % H);
    float x = inp[r * static_cast<size_t>(2 * H) + c];
    float g = inp[r * static_cast<size_t>(2 * H) + H + c];
    out[idx] = CxLowTraits<LowT>::from_f32((g / (1.0f + expf(-g))) * x);
}

__global__ inline void cx_two_class_adaln_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gamma_lin2,
    const float* __restrict__ beta2,
    float* __restrict__ out,
    int rows, int N_ext, int N_binder, int D, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int n = r % N_ext;
    int cls = (n < N_binder) ? 0 : 1;
    const float* xr = x + static_cast<size_t>(r) * D;
    const float* gl = gamma_lin2 + static_cast<size_t>(cls) * D;
    const float* be = beta2 + static_cast<size_t>(cls) * D;
    float* yr = out + static_cast<size_t>(r) * D;

    __shared__ float smem[kMaxWavesPerBlock];
    float sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) sum += xr[i];
    float mean = vprot_block_reduce_sum(sum, smem) / static_cast<float>(D);

    float vsum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float d = xr[i] - mean;
        vsum += d * d;
    }
    float inv_std = rsqrtf(vprot_block_reduce_sum(vsum, smem) / static_cast<float>(D) + eps);

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float xn = (xr[i] - mean) * inv_std;
        float g = 1.0f / (1.0f + expf(-gl[i]));
        yr[i] = xn * g + be[i];
    }
}

template <typename LowT>
__global__ inline void cx_two_class_adaln_to_low_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gamma_lin2,
    const float* __restrict__ beta2,
    LowT* __restrict__ out,
    int rows, int N_ext, int N_binder, int D, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int n = r % N_ext;
    int cls = (n < N_binder) ? 0 : 1;
    const float* xr = x + static_cast<size_t>(r) * D;
    const float* gl = gamma_lin2 + static_cast<size_t>(cls) * D;
    const float* be = beta2 + static_cast<size_t>(cls) * D;
    LowT* yr = out + static_cast<size_t>(r) * D;

    __shared__ float smem[kMaxWavesPerBlock];
    float sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) sum += xr[i];
    float mean = vprot_block_reduce_sum(sum, smem) / static_cast<float>(D);

    float vsum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float d = xr[i] - mean;
        vsum += d * d;
    }
    float inv_std = rsqrtf(vprot_block_reduce_sum(vsum, smem) / static_cast<float>(D) + eps);

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float xn = (xr[i] - mean) * inv_std;
        float g = 1.0f / (1.0f + expf(-gl[i]));
        yr[i] = CxLowTraits<LowT>::from_f32(xn * g + be[i]);
    }
}

__global__ inline void cx_two_class_scale_resadd_kernel(
    float* __restrict__ x,
    const float* __restrict__ delta,
    const float* __restrict__ gate_lin2,
    int rows, int N_ext, int N_binder, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * D;
    if (idx >= total) return;
    int c = static_cast<int>(idx % D);
    int r = static_cast<int>(idx / D);
    int cls = ((r % N_ext) < N_binder) ? 0 : 1;
    float g = 1.0f / (1.0f + expf(-gate_lin2[static_cast<size_t>(cls) * D + c]));
    x[idx] += delta[idx] * g;
}

__global__ inline void cx_pair_bcast_adaln_f32_kernel(
    float* __restrict__ pair,
    const float* __restrict__ gamma_lin,
    const float* __restrict__ beta,
    int rows, int Dp, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    float* xr = pair + static_cast<size_t>(r) * Dp;
    __shared__ float smem[kMaxWavesPerBlock];

    float sum = 0.0f;
    for (int i = threadIdx.x; i < Dp; i += blockDim.x) sum += xr[i];
    float mean = vprot_block_reduce_sum(sum, smem) / static_cast<float>(Dp);

    float vsum = 0.0f;
    for (int i = threadIdx.x; i < Dp; i += blockDim.x) {
        float d = xr[i] - mean;
        vsum += d * d;
    }
    float inv_std = rsqrtf(vprot_block_reduce_sum(vsum, smem) / static_cast<float>(Dp) + eps);

    for (int i = threadIdx.x; i < Dp; i += blockDim.x) {
        float xn = (xr[i] - mean) * inv_std;
        float g = 1.0f / (1.0f + expf(-gamma_lin[i]));
        xr[i] = xn * g + beta[i];
    }
}

__global__ inline void cx_qkv_qkln_f32_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ q_w,
    const float* __restrict__ q_b,
    const float* __restrict__ k_w,
    const float* __restrict__ k_b,
    float* __restrict__ Q_out,
    float* __restrict__ K_out,
    float* __restrict__ V_out,
    int rows, int D, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* q_in = qkv + static_cast<size_t>(r) * (3 * D);
    const float* k_in = q_in + D;
    const float* v_in = k_in + D;
    float* q_dst = Q_out + static_cast<size_t>(r) * D;
    float* k_dst = K_out + static_cast<size_t>(r) * D;
    float* v_dst = V_out + static_cast<size_t>(r) * D;

    __shared__ float smem[kMaxWavesPerBlock];
    float sq = 0.0f, sk = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        sq += q_in[i];
        sk += k_in[i];
        v_dst[i] = v_in[i];
    }
    float mq = vprot_block_reduce_sum(sq, smem) / static_cast<float>(D);
    float mk = vprot_block_reduce_sum(sk, smem) / static_cast<float>(D);

    float vq = 0.0f, vk = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float dq = q_in[i] - mq;
        float dk = k_in[i] - mk;
        vq += dq * dq;
        vk += dk * dk;
    }
    float iq = rsqrtf(vprot_block_reduce_sum(vq, smem) / static_cast<float>(D) + eps);
    float ik = rsqrtf(vprot_block_reduce_sum(vk, smem) / static_cast<float>(D) + eps);

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        q_dst[i] = (q_in[i] - mq) * iq * q_w[i] + q_b[i];
        k_dst[i] = (k_in[i] - mk) * ik * k_w[i] + k_b[i];
    }
}

template <typename LowT>
__global__ inline void cx_qkv_qkln_to_low_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ q_w,
    const float* __restrict__ q_b,
    const float* __restrict__ k_w,
    const float* __restrict__ k_b,
    LowT* __restrict__ Q_out,
    LowT* __restrict__ K_out,
    LowT* __restrict__ V_out,
    int rows, int D, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* q_in = qkv + static_cast<size_t>(r) * (3 * D);
    const float* k_in = q_in + D;
    const float* v_in = k_in + D;
    LowT* q_dst = Q_out + static_cast<size_t>(r) * D;
    LowT* k_dst = K_out + static_cast<size_t>(r) * D;
    LowT* v_dst = V_out + static_cast<size_t>(r) * D;

    __shared__ float smem[kMaxWavesPerBlock];
    float sq = 0.0f, sk = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        sq += q_in[i];
        sk += k_in[i];
        v_dst[i] = CxLowTraits<LowT>::from_f32(v_in[i]);
    }
    float mq = vprot_block_reduce_sum(sq, smem) / static_cast<float>(D);
    float mk = vprot_block_reduce_sum(sk, smem) / static_cast<float>(D);

    float vq = 0.0f, vk = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float dq = q_in[i] - mq;
        float dk = k_in[i] - mk;
        vq += dq * dq;
        vk += dk * dk;
    }
    float iq = rsqrtf(vprot_block_reduce_sum(vq, smem) / static_cast<float>(D) + eps);
    float ik = rsqrtf(vprot_block_reduce_sum(vk, smem) / static_cast<float>(D) + eps);

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        q_dst[i] = CxLowTraits<LowT>::from_f32((q_in[i] - mq) * iq * q_w[i] + q_b[i]);
        k_dst[i] = CxLowTraits<LowT>::from_f32((k_in[i] - mk) * ik * k_w[i] + k_b[i]);
    }
}

// ============================================================================
// Wave64/Wave32-Safe Attention with Pair Bias (Strict FP32 & Matrix-Core TC)
// ============================================================================

__global__ inline void cx_attn_pair_bias_f32_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ bias,
    float* __restrict__ O,
    int B, int L, int H, int hd,
    int bias_stride_h, int bias_head_off) {
    int q_global = blockIdx.x;
    int h = blockIdx.y;
    int b = q_global / L;
    if (b >= B || h >= H) return;

    int D = H * hd;
    const float* q_vec = Q + (static_cast<size_t>(q_global) * D) + h * hd;
    const float* k_base = K + static_cast<size_t>(b) * L * D + h * hd;
    const float* v_base = V + static_cast<size_t>(b) * L * D + h * hd;
    const float* bias_row = bias + (static_cast<size_t>(q_global) * L) * bias_stride_h + bias_head_off + h;
    float scale = rsqrtf(static_cast<float>(hd));

    extern __shared__ float smem[];
    float* s_q = smem;
    float* s_acc = smem + hd;
    float* s_red = smem + 2 * hd;

    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        s_q[d] = q_vec[d];
        s_acc[d] = 0.0f;
    }
    __syncthreads();

    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (int kj = 0; kj < L; ++kj) {
        const float* k_vec = k_base + static_cast<size_t>(kj) * D;
        float dot = 0.0f;
        for (int d = threadIdx.x; d < hd; d += blockDim.x) {
            dot += s_q[d] * k_vec[d];
        }
        s_red[threadIdx.x] = dot;
        __syncthreads();
        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) s_red[threadIdx.x] += s_red[threadIdx.x + stride];
            __syncthreads();
        }
        float score = s_red[0] * scale + bias_row[static_cast<size_t>(kj) * bias_stride_h];
        float m_new = fmaxf(m_max, score);
        float alpha = (kj == 0) ? 0.0f : expf(m_max - m_new);
        float p = expf(score - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        const float* v_vec = v_base + static_cast<size_t>(kj) * D;
        for (int d = threadIdx.x; d < hd; d += blockDim.x) {
            s_acc[d] = s_acc[d] * alpha + p * v_vec[d];
        }
        __syncthreads();
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* o_vec = O + (static_cast<size_t>(q_global) * D) + h * hd;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        o_vec[d] = s_acc[d] * inv_l;
    }
}

inline void cx_launch_attn_pair_bias_f32(
    const float* Q, const float* K, const float* V,
    const float* bias, float* O,
    int B, int L, int H, int hd,
    int bias_stride_h, int bias_head_off, hipStream_t stream) {
    dim3 grid(B * L, H);
    int threads = 64;
    size_t smem_bytes = static_cast<size_t>(2 * hd + threads) * sizeof(float);
    cx_attn_pair_bias_f32_kernel<<<grid, threads, smem_bytes, stream>>>(
        Q, K, V, bias, O, B, L, H, hd, bias_stride_h, bias_head_off);
}

template <typename LowT>
__global__ inline void cx_pack_qkv_bnhd_to_bhnd_kernel(
    const LowT* __restrict__ Q_src, const LowT* __restrict__ K_src, const LowT* __restrict__ V_src,
    LowT* __restrict__ Q_dst, LowT* __restrict__ K_dst, LowT* __restrict__ V_dst,
    int B, int L, int H, int hd) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * H * L * hd;
    if (idx >= total) return;
    int d = static_cast<int>(idx % hd);
    size_t tmp = idx / hd;
    int l = static_cast<int>(tmp % L);
    tmp /= L;
    int h = static_cast<int>(tmp % H);
    int b = static_cast<int>(tmp / H);
    size_t s = (static_cast<size_t>(b) * L + l) * (H * hd) + h * hd + d;
    Q_dst[idx] = Q_src[s];
    K_dst[idx] = K_src[s];
    V_dst[idx] = V_src[s];
}

template <typename LowT>
__global__ inline void cx_attn_bias_softmax_low_kernel(
    float* __restrict__ S_f32,
    LowT* __restrict__ P_low,
    const float* __restrict__ bias,
    int B, int L, int H, int bias_stride_h, int bias_head_off) {
    size_t row_id = static_cast<size_t>(blockIdx.x);
    size_t num_rows = static_cast<size_t>(B) * H * L;
    if (row_id >= num_rows) return;

    int q = static_cast<int>(row_id % L);
    size_t bh = row_id / L;
    int h = static_cast<int>(bh % H);
    int b = static_cast<int>(bh / H);
    size_t q_global = static_cast<size_t>(b) * L + q;

    float* s_row = S_f32 + row_id * L;
    LowT* p_row = P_low + row_id * L;
    const float* b_row = bias + (q_global * L) * bias_stride_h + bias_head_off + h;

    __shared__ float smem[kMaxWavesPerBlock];
    float mx = -1e30f;
    for (int k = threadIdx.x; k < L; k += blockDim.x) {
        float v = s_row[k] + b_row[static_cast<size_t>(k) * bias_stride_h];
        s_row[k] = v;
        if (v > mx) mx = v;
    }
    mx = vprot_block_reduce_max(mx, smem);

    float sum = 0.0f;
    for (int k = threadIdx.x; k < L; k += blockDim.x) {
        float e = expf(s_row[k] - mx);
        s_row[k] = e;
        sum += e;
    }
    sum = vprot_block_reduce_sum(sum, smem);
    float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int k = threadIdx.x; k < L; k += blockDim.x) {
        p_row[k] = CxLowTraits<LowT>::from_f32(s_row[k] * inv);
    }
}

template <typename LowT>
__global__ inline void cx_attn_unpack_gate_to_low_kernel(
    const float* __restrict__ O_p,
    const float* __restrict__ G_f32,
    LowT* __restrict__ O_low,
    int B, int L, int H, int hd) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * L * H * hd;
    if (idx >= total) return;
    int D = H * hd;
    int c = static_cast<int>(idx % D);
    size_t bq = idx / D;
    int q = static_cast<int>(bq % L);
    int b = static_cast<int>(bq / L);
    int h = c / hd;
    int d = c % hd;
    float o = O_p[((static_cast<size_t>(b) * H + h) * L + q) * hd + d];
    float gv = 1.0f / (1.0f + expf(-G_f32[idx]));
    O_low[idx] = CxLowTraits<LowT>::from_f32(o * gv);
}

template <typename LowT>
inline void cx_launch_attn_pair_bias_tc(
    rocblas_handle h, hipStream_t stream,
    const LowT* Q_low, const LowT* K_low, const LowT* V_low,
    const float* G_f32, const float* bias, LowT* O_low,
    int B, int L, int H, int hd,
    int bias_stride_h, int bias_head_off, DeviceArena& scratch) {
    ArenaScope sc(scratch);
    int BH = B * H;
    size_t q_tot = static_cast<size_t>(BH) * L * hd;
    size_t s_tot = static_cast<size_t>(BH) * L * L;

    LowT* Q_p = scratch.alloc<LowT>(q_tot);
    LowT* K_p = scratch.alloc<LowT>(q_tot);
    LowT* V_p = scratch.alloc<LowT>(q_tot);
    float* S_f32 = scratch.alloc<float>(s_tot);
    LowT* P_low = scratch.alloc<LowT>(s_tot);
    float* O_p = scratch.alloc<float>(q_tot);

    cx_pack_qkv_bnhd_to_bhnd_kernel<LowT><<<(q_tot + 255) / 256, 256, 0, stream>>>(
        Q_low, K_low, V_low, Q_p, K_p, V_p, B, L, H, hd);

    float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    CxLowTraits<LowT>::gemm_strided_batched_f32out(
        h, false, true, L, L, hd,
        Q_p, hd, static_cast<int64_t>(L) * hd,
        K_p, hd, static_cast<int64_t>(L) * hd,
        S_f32, L, static_cast<int64_t>(L) * L, BH, scale, 0.0f);

    size_t num_rows = static_cast<size_t>(BH) * L;
    int threads = (L <= 64) ? 64 : ((L <= 128) ? 128 : 256);
    cx_attn_bias_softmax_low_kernel<LowT><<<static_cast<unsigned int>(num_rows), threads, 0, stream>>>(
        S_f32, P_low, bias, B, L, H, bias_stride_h, bias_head_off);

    CxLowTraits<LowT>::gemm_strided_batched_f32out(
        h, false, false, L, hd, L,
        P_low, L, static_cast<int64_t>(L) * L,
        V_p, hd, static_cast<int64_t>(L) * hd,
        O_p, hd, static_cast<int64_t>(L) * hd, BH, 1.0f, 0.0f);

    cx_attn_unpack_gate_to_low_kernel<LowT><<<(q_tot + 255) / 256, 256, 0, stream>>>(
        O_p, G_f32, O_low, B, L, H, hd);
}

// ============================================================================
// Shared Block Runners for LocalLatentsTransformer (14L) & Decoder (12L)
// ============================================================================

inline void compute_two_class_adaln_params_f32(
    rocblas_handle cublas, hipStream_t stream,
    const float* cond2,
    const CxAdaLNWeights& w,
    float* gamma_lin2,
    float* beta2,
    int dim, int dim_cond, DeviceArena& scratch) {
    ArenaScope sc(scratch);
    float* c_norm = scratch.alloc<float>(static_cast<size_t>(2) * dim_cond);
    launch_layernorm_f32(cond2, w.norm_cond_w, w.norm_cond_b, c_norm, 2, dim_cond, kCxLnEps, stream);
    cx_linear_f32(cublas, stream, c_norm, w.gamma_w, w.gamma_b, gamma_lin2, 2, dim, dim_cond);
    cx_linear_f32(cublas, stream, c_norm, w.beta_w, nullptr, beta2, 2, dim, dim_cond);
}

inline void run_cx_transition_c_f32(
    rocblas_handle cublas, hipStream_t stream,
    const float* x, const CxTransitionWeights& w, float* y,
    int rows, int dim, int expansion, DeviceArena& scratch) {
    ArenaScope sc(scratch);
    int H = dim * expansion;
    float* sw_in = scratch.alloc<float>(static_cast<size_t>(rows) * (2 * H));
    float* sw_out = scratch.alloc<float>(static_cast<size_t>(rows) * H);
    cx_linear_f32(cublas, stream, x, w.swish_w, nullptr, sw_in, rows, 2 * H, dim);
    size_t tot = static_cast<size_t>(rows) * H;
    cx_swiglu_chunk_f32_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(sw_in, sw_out, rows, H);
    cx_linear_f32(cublas, stream, sw_out, w.out_w, nullptr, y, rows, dim, H);
}

template <typename LowT>
inline void compute_all_layer_biases_tc(
    rocblas_handle cublas, hipStream_t stream,
    const float* pair_rep, const CxFoldedPairBias& folded,
    float* all_bias_out, int total_pairs, DeviceArena& scratch) {
    ArenaScope sc(scratch);
    int LH = folded.nlayers * folded.nheads;
    int Dp = folded.dim_pair;
    LowT* z_hat = scratch.alloc<LowT>(static_cast<size_t>(total_pairs) * Dp);
    cx_launch_layernorm_to_low<LowT>(pair_rep, nullptr, nullptr, z_hat, total_pairs, Dp, kCxLnEps, stream);
    cx_linear_low_f32out<LowT>(cublas, stream, z_hat, CxLowTraits<LowT>::folded_w(folded),
                               folded.d_b_f32, all_bias_out, total_pairs, LH, Dp);
}

inline void compute_all_layer_biases_f32(
    rocblas_handle cublas, hipStream_t stream,
    const float* pair_rep, const CxFoldedPairBias& folded,
    float* all_bias_out, int total_pairs, DeviceArena& scratch) {
    ArenaScope sc(scratch);
    int LH = folded.nlayers * folded.nheads;
    int Dp = folded.dim_pair;
    float* z_hat = scratch.alloc<float>(static_cast<size_t>(total_pairs) * Dp);
    launch_layernorm_f32(pair_rep, nullptr, nullptr, z_hat, total_pairs, Dp, kCxLnEps, stream);
    cx_linear_f32(cublas, stream, z_hat, folded.d_w_f32, folded.d_b_f32, all_bias_out, total_pairs, LH, Dp);
}

inline void run_cx_block_f32(
    rocblas_handle cublas, hipStream_t stream,
    float* x,
    const float* all_bias,
    const float* cond2,
    const CxBlockWeights& w,
    int B, int N_ext, int N_binder, int D, int H, int dim_cond,
    int bias_stride_h, int bias_head_off,
    DeviceArena& scratch) {
    const int rows = B * N_ext;
    const int hd = D / H;
    const int ln_threads = (D <= 128) ? 128 : 256;

    {
        ArenaScope sa(scratch);
        float* gamma2 = scratch.alloc<float>(2 * D);
        float* beta2 = scratch.alloc<float>(2 * D);
        float* out_g2 = scratch.alloc<float>(2 * D);
        compute_two_class_adaln_params_f32(cublas, stream, cond2, w.attn_adaln, gamma2, beta2, D, dim_cond, scratch);
        cx_linear_f32(cublas, stream, cond2, w.attn_scale.gamma_w, w.attn_scale.gamma_b, out_g2, 2, D, dim_cond);

        float* x_ad = scratch.alloc<float>(static_cast<size_t>(rows) * D);
        float* x_nn = scratch.alloc<float>(static_cast<size_t>(rows) * D);
        cx_two_class_adaln_f32_kernel<<<rows, ln_threads, 0, stream>>>(
            x, gamma2, beta2, x_ad, rows, N_ext, N_binder, D, kCxLnEps);
        launch_layernorm_f32(x_ad, w.node_norm_w, w.node_norm_b, x_nn, rows, D, kCxLnEps, stream);

        float* qkv = scratch.alloc<float>(static_cast<size_t>(rows) * (3 * D));
        float* G = scratch.alloc<float>(static_cast<size_t>(rows) * D);
        cx_linear_f32(cublas, stream, x_nn, w.qkv_w, w.qkv_b, qkv, rows, 3 * D, D);
        cx_linear_f32(cublas, stream, x_nn, w.g_w, w.g_b, G, rows, D, D);

        float* Q = scratch.alloc<float>(static_cast<size_t>(rows) * D);
        float* K = scratch.alloc<float>(static_cast<size_t>(rows) * D);
        float* V = scratch.alloc<float>(static_cast<size_t>(rows) * D);
        float* O = scratch.alloc<float>(static_cast<size_t>(rows) * D);
        cx_qkv_qkln_f32_kernel<<<rows, ln_threads, 0, stream>>>(
            qkv, w.q_ln_w, w.q_ln_b, w.k_ln_w, w.k_ln_b, Q, K, V, rows, D, kCxLnEps);

        cx_launch_attn_pair_bias_f32(
            Q, K, V, all_bias, O, B, N_ext, H, hd, bias_stride_h, bias_head_off, stream);

        size_t tot = static_cast<size_t>(rows) * D;
        cx_sigmoid_mul_inplace_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(O, G, tot);
        float* O_proj = scratch.alloc<float>(tot);
        cx_linear_f32(cublas, stream, O, w.out_w, w.out_b, O_proj, rows, D, D);
        cx_two_class_scale_resadd_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
            x, O_proj, out_g2, rows, N_ext, N_binder, D);
    }

    {
        ArenaScope st(scratch);
        float* gamma2 = scratch.alloc<float>(2 * D);
        float* beta2 = scratch.alloc<float>(2 * D);
        float* out_g2 = scratch.alloc<float>(2 * D);
        compute_two_class_adaln_params_f32(cublas, stream, cond2, w.trans_adaln, gamma2, beta2, D, dim_cond, scratch);
        cx_linear_f32(cublas, stream, cond2, w.trans_scale.gamma_w, w.trans_scale.gamma_b, out_g2, 2, D, dim_cond);

        float* x_ad = scratch.alloc<float>(static_cast<size_t>(rows) * D);
        cx_two_class_adaln_f32_kernel<<<rows, ln_threads, 0, stream>>>(
            x, gamma2, beta2, x_ad, rows, N_ext, N_binder, D, kCxLnEps);

        int H_in = 4 * D;
        float* sw_in = scratch.alloc<float>(static_cast<size_t>(rows) * (2 * H_in));
        float* sw_out = scratch.alloc<float>(static_cast<size_t>(rows) * H_in);
        float* tr_out = scratch.alloc<float>(static_cast<size_t>(rows) * D);
        cx_linear_f32(cublas, stream, x_ad, w.trans.swish_w, nullptr, sw_in, rows, 2 * H_in, D);
        size_t tot_h = static_cast<size_t>(rows) * H_in;
        cx_swiglu_chunk_f32_kernel<<<(tot_h + 255) / 256, 256, 0, stream>>>(sw_in, sw_out, rows, H_in);
        cx_linear_f32(cublas, stream, sw_out, w.trans.out_w, nullptr, tr_out, rows, D, H_in);

        size_t tot = static_cast<size_t>(rows) * D;
        cx_two_class_scale_resadd_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
            x, tr_out, out_g2, rows, N_ext, N_binder, D);
    }
}

template <typename LowT>
inline void run_cx_block_tc(
    rocblas_handle cublas, hipStream_t stream,
    float* x,
    const float* all_bias,
    const float* cond2,
    const CxBlockWeights& w,
    const typename CxLowTraits<LowT>::ShadowT& sh,
    int B, int N_ext, int N_binder, int D, int H, int dim_cond,
    int bias_stride_h, int bias_head_off,
    DeviceArena& scratch) {
    const int rows = B * N_ext;
    const int hd = D / H;
    const int ln_threads = (D <= 128) ? 128 : 256;

    {
        ArenaScope sa(scratch);
        float* gamma2 = scratch.alloc<float>(2 * D);
        float* beta2 = scratch.alloc<float>(2 * D);
        float* out_g2 = scratch.alloc<float>(2 * D);
        compute_two_class_adaln_params_f32(cublas, stream, cond2, w.attn_adaln, gamma2, beta2, D, dim_cond, scratch);
        cx_linear_f32(cublas, stream, cond2, w.attn_scale.gamma_w, w.attn_scale.gamma_b, out_g2, 2, D, dim_cond);

        float* x_ad = scratch.alloc<float>(static_cast<size_t>(rows) * D);
        LowT* x_nn = scratch.alloc<LowT>(static_cast<size_t>(rows) * D);
        cx_two_class_adaln_f32_kernel<<<rows, ln_threads, 0, stream>>>(
            x, gamma2, beta2, x_ad, rows, N_ext, N_binder, D, kCxLnEps);
        cx_launch_layernorm_to_low<LowT>(x_ad, w.node_norm_w, w.node_norm_b, x_nn, rows, D, kCxLnEps, stream);

        float* qkv = scratch.alloc<float>(static_cast<size_t>(rows) * (3 * D));
        float* G = scratch.alloc<float>(static_cast<size_t>(rows) * D);
        cx_linear_low_f32out<LowT>(cublas, stream, x_nn, sh.map(w.qkv_w), w.qkv_b, qkv, rows, 3 * D, D);
        cx_linear_low_f32out<LowT>(cublas, stream, x_nn, sh.map(w.g_w), w.g_b, G, rows, D, D);

        LowT* Q = scratch.alloc<LowT>(static_cast<size_t>(rows) * D);
        LowT* K = scratch.alloc<LowT>(static_cast<size_t>(rows) * D);
        LowT* V = scratch.alloc<LowT>(static_cast<size_t>(rows) * D);
        LowT* O_low = scratch.alloc<LowT>(static_cast<size_t>(rows) * D);
        cx_qkv_qkln_to_low_kernel<LowT><<<rows, ln_threads, 0, stream>>>(
            qkv, w.q_ln_w, w.q_ln_b, w.k_ln_w, w.k_ln_b, Q, K, V, rows, D, kCxLnEps);

        cx_launch_attn_pair_bias_tc<LowT>(
            cublas, stream, Q, K, V, G, all_bias, O_low,
            B, N_ext, H, hd, bias_stride_h, bias_head_off, scratch);

        size_t tot = static_cast<size_t>(rows) * D;
        float* O_proj = scratch.alloc<float>(tot);
        cx_linear_low_f32out<LowT>(cublas, stream, O_low, sh.map(w.out_w), w.out_b, O_proj, rows, D, D);
        cx_two_class_scale_resadd_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
            x, O_proj, out_g2, rows, N_ext, N_binder, D);
    }

    {
        ArenaScope st(scratch);
        float* gamma2 = scratch.alloc<float>(2 * D);
        float* beta2 = scratch.alloc<float>(2 * D);
        float* out_g2 = scratch.alloc<float>(2 * D);
        compute_two_class_adaln_params_f32(cublas, stream, cond2, w.trans_adaln, gamma2, beta2, D, dim_cond, scratch);
        cx_linear_f32(cublas, stream, cond2, w.trans_scale.gamma_w, w.trans_scale.gamma_b, out_g2, 2, D, dim_cond);

        LowT* x_ad = scratch.alloc<LowT>(static_cast<size_t>(rows) * D);
        cx_two_class_adaln_to_low_kernel<LowT><<<rows, ln_threads, 0, stream>>>(
            x, gamma2, beta2, x_ad, rows, N_ext, N_binder, D, kCxLnEps);

        int H_in = 4 * D;
        float* sw_in = scratch.alloc<float>(static_cast<size_t>(rows) * (2 * H_in));
        LowT* sw_out = scratch.alloc<LowT>(static_cast<size_t>(rows) * H_in);
        float* tr_out = scratch.alloc<float>(static_cast<size_t>(rows) * D);
        cx_linear_low_f32out<LowT>(cublas, stream, x_ad, sh.map(w.trans.swish_w), nullptr, sw_in, rows, 2 * H_in, D);
        size_t tot_h = static_cast<size_t>(rows) * H_in;
        cx_swiglu_chunk_to_low_kernel<LowT><<<(tot_h + 255) / 256, 256, 0, stream>>>(sw_in, sw_out, rows, H_in);
        cx_linear_low_f32out<LowT>(cublas, stream, sw_out, sh.map(w.trans.out_w), nullptr, tr_out, rows, D, H_in);

        size_t tot = static_cast<size_t>(rows) * D;
        cx_two_class_scale_resadd_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
            x, tr_out, out_g2, rows, N_ext, N_binder, D);
    }
}

}  // namespace complexa
}  // namespace vprot
