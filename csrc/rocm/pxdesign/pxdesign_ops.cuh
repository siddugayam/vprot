#pragma once

#include "cuda_utils.cuh"
#include "pxdesign_weights.cuh"
#include "rocblas_ops.hpp"
#include "tc_ops.cuh"
#include "wave_ops.hpp"

#include <cmath>
#include <cstdint>

namespace vprot {
namespace pxdesign {

static constexpr float kPxLnEps = 1e-5f;
static constexpr float kPxLocalInf = 1e10f;

// ============================================================================
// Low-Precision Traits (FP16 on gfx908/RDNA, BF16 on gfx90a/gfx942)
// ============================================================================
template <typename LowT>
struct PxLowTraits;

template <>
struct PxLowTraits<__half> {
    using ShadowT = FP16Shadow;
    static __device__ __forceinline__ __half from_f32(float v) {
        float c = fminf(fmaxf(v, -65000.0f), 65000.0f);
        return __float2half_rn(c);
    }
    static __device__ __forceinline__ float to_f32(__half v) {
        return __half2float(v);
    }
    static inline void cast_f32_to_low(const float* src, __half* dst, size_t n, hipStream_t stream) {
        launch_cast_f32_to_fp16(src, dst, n, stream);
    }
    static inline void gemm_nn_t_f32out(rocblas_handle h, int M, int N, int K,
                                        const __half* X, const __half* W, float* Y,
                                        float alpha = 1.0f, float beta = 0.0f) {
        vprot::gemm_fp16_nn_t_f32out(h, M, N, K, X, W, Y, alpha, beta);
    }
    static inline void gemm_nn_t_lowout(rocblas_handle h, int M, int N, int K,
                                        const __half* X, const __half* W, __half* Y,
                                        float alpha = 1.0f, float beta = 0.0f) {
        vprot::gemm_fp16_nn_t_fp16out(h, M, N, K, X, W, Y, alpha, beta);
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
};

template <>
struct PxLowTraits<__hip_bfloat16> {
    using ShadowT = BF16Shadow;
    static __device__ __forceinline__ __hip_bfloat16 from_f32(float v) {
        return __float2bfloat16_rn(v);
    }
    static __device__ __forceinline__ float to_f32(__hip_bfloat16 v) {
        return __bfloat162float(v);
    }
    static inline void cast_f32_to_low(const float* src, __hip_bfloat16* dst, size_t n, hipStream_t stream) {
        launch_cast_f32_to_bf16(src, dst, n, stream);
    }
    static inline void gemm_nn_t_f32out(rocblas_handle h, int M, int N, int K,
                                        const __hip_bfloat16* X, const __hip_bfloat16* W, float* Y,
                                        float alpha = 1.0f, float beta = 0.0f) {
        vprot::gemm_bf16_nn_t_f32out(h, M, N, K, X, W, Y, alpha, beta);
    }
    static inline void gemm_nn_t_lowout(rocblas_handle h, int M, int N, int K,
                                        const __hip_bfloat16* X, const __hip_bfloat16* W, __hip_bfloat16* Y,
                                        float alpha = 1.0f, float beta = 0.0f) {
        vprot::gemm_bf16_nn_t_bf16out(h, M, N, K, X, W, Y, alpha, beta);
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
};

// ============================================================================
// Core Wave64/Wave32-Safe Linear, Bias, LayerNorm, AdaLN, SwiGLU Kernels
// ============================================================================

__global__ inline void px_add_bias_f32_kernel(float* __restrict__ Y,
                                              const float* __restrict__ bias,
                                              size_t M, int N) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = M * static_cast<size_t>(N);
    if (idx < total) Y[idx] += bias[idx % N];
}

__global__ inline void px_add_bias_relu_f32_kernel(float* __restrict__ Y,
                                                   const float* __restrict__ bias,
                                                   size_t M, int N) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = M * static_cast<size_t>(N);
    if (idx < total) {
        float v = Y[idx] + (bias ? bias[idx % N] : 0.0f);
        Y[idx] = (v > 0.0f) ? v : 0.0f;
    }
}

template <typename LowT>
__global__ inline void px_add_bias_low_kernel(LowT* __restrict__ Y,
                                              const float* __restrict__ bias,
                                              size_t M, int N) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = M * static_cast<size_t>(N);
    if (idx < total) {
        float v = PxLowTraits<LowT>::to_f32(Y[idx]) + bias[idx % N];
        Y[idx] = PxLowTraits<LowT>::from_f32(v);
    }
}

inline void px_linear_f32(rocblas_handle h, hipStream_t stream,
                          const float* X, const float* W, const float* bias,
                          float* Y, int M, int N, int K, float beta = 0.0f) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    vprot::gemm_nn_t_f32(h, M, N, K, X, K, W, K, Y, N, 1.0f, beta);
    if (bias) {
        size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
        px_add_bias_f32_kernel<<<(total + 255) / 256, 256, 0, stream>>>(Y, bias, static_cast<size_t>(M), N);
    }
}

inline void px_linear_relu_f32(rocblas_handle h, hipStream_t stream,
                               const float* X, const float* W, const float* bias,
                               float* Y, int M, int N, int K) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    vprot::gemm_nn_t_f32(h, M, N, K, X, K, W, K, Y, N, 1.0f, 0.0f);
    size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
    px_add_bias_relu_f32_kernel<<<(total + 255) / 256, 256, 0, stream>>>(Y, bias, static_cast<size_t>(M), N);
}

template <typename LowT>
inline void px_linear_low_f32out(rocblas_handle h, hipStream_t stream,
                                 const LowT* X, const LowT* W, const float* bias,
                                 float* Y, int M, int N, int K, float beta = 0.0f) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    PxLowTraits<LowT>::gemm_nn_t_f32out(h, M, N, K, X, W, Y, 1.0f, beta);
    if (bias) {
        size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
        px_add_bias_f32_kernel<<<(total + 255) / 256, 256, 0, stream>>>(Y, bias, static_cast<size_t>(M), N);
    }
}

template <typename LowT>
inline void px_linear_low_lowout(rocblas_handle h, hipStream_t stream,
                                 const LowT* X, const LowT* W, const float* bias,
                                 LowT* Y, int M, int N, int K) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    PxLowTraits<LowT>::gemm_nn_t_lowout(h, M, N, K, X, W, Y, 1.0f, 0.0f);
    if (bias) {
        size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
        px_add_bias_low_kernel<LowT><<<(total + 255) / 256, 256, 0, stream>>>(Y, bias, static_cast<size_t>(M), N);
    }
}

template <typename LowT>
__global__ inline void px_layernorm_to_low_kernel(const float* __restrict__ X,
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
        yr[i] = PxLowTraits<LowT>::from_f32(v);
    }
}

template <typename LowT>
inline void px_launch_layernorm_to_low(const float* X, const float* W, const float* B,
                                       LowT* Y, int rows, int C, float eps, hipStream_t stream) {
    if (rows <= 0) return;
    int threads = (C <= 64) ? 64 : ((C <= 128) ? 128 : 256);
    px_layernorm_to_low_kernel<LowT><<<rows, threads, 0, stream>>>(X, W, B, Y, rows, C, eps);
}

template <typename LowT>
__global__ inline void px_layernorm_adaln_to_low_kernel(const float* __restrict__ a,
                                                        const float* __restrict__ s_scale,
                                                        const float* __restrict__ s_bias,
                                                        LowT* __restrict__ out,
                                                        int rows, int C, int cond_rows, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* ar = a + static_cast<size_t>(r) * C;
    int cr = (cond_rows > 0 && cond_rows < rows) ? (r % cond_rows) : r;
    const float* sc_r = s_scale + static_cast<size_t>(cr) * C;
    const float* bi_r = s_bias + static_cast<size_t>(cr) * C;
    LowT* orow = out + static_cast<size_t>(r) * C;

    __shared__ float smem[kMaxWavesPerBlock];
    float sum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) sum += ar[c];
    float mean = vprot_block_reduce_sum(sum, smem) / static_cast<float>(C);

    float var = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float d = ar[c] - mean;
        var += d * d;
    }
    float inv = rsqrtf(vprot_block_reduce_sum(var, smem) / static_cast<float>(C) + eps);

    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float an = (ar[c] - mean) * inv;
        float sig = 1.0f / (1.0f + expf(-sc_r[c]));
        orow[c] = PxLowTraits<LowT>::from_f32(sig * an + bi_r[c]);
    }
}

template <typename LowT>
inline void px_launch_layernorm_adaln_to_low(const float* a, const float* s_scale, const float* s_bias,
                                             LowT* out, int rows, int C, int cond_rows,
                                             float eps, hipStream_t stream) {
    if (rows <= 0) return;
    int threads = (C <= 64) ? 64 : ((C <= 128) ? 128 : 256);
    px_layernorm_adaln_to_low_kernel<LowT><<<rows, threads, 0, stream>>>(
        a, s_scale, s_bias, out, rows, C, cond_rows, eps);
}

__global__ inline void px_adaln_combine_f32_kernel(const float* __restrict__ a_norm,
                                                   const float* __restrict__ scale_lin,
                                                   const float* __restrict__ bias_lin,
                                                   float* __restrict__ out,
                                                   size_t total,
                                                   size_t cond_stride = 0) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        size_t ci = (cond_stride > 0) ? (idx % cond_stride) : idx;
        float sig = 1.0f / (1.0f + expf(-scale_lin[ci]));
        out[idx] = sig * a_norm[idx] + bias_lin[ci];
    }
}

__global__ inline void px_sigmoid_gate_resadd_kernel(float* __restrict__ a,
                                                     const float* __restrict__ proj_s,
                                                     const float* __restrict__ delta,
                                                     size_t total,
                                                     size_t cond_stride = 0) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        size_t ci = (cond_stride > 0) ? (idx % cond_stride) : idx;
        float g = 1.0f / (1.0f + expf(-proj_s[ci]));
        a[idx] += g * delta[idx];
    }
}

__global__ inline void px_sigmoid_mul_inplace_kernel(float* __restrict__ o,
                                                     const float* __restrict__ g_lin,
                                                     size_t total) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        float g = 1.0f / (1.0f + expf(-g_lin[idx]));
        o[idx] *= g;
    }
}

// ============================================================================
// Protenix Elementwise & Embedding Kernels (Zero atomicAdd, Deterministic)
// ============================================================================

__global__ inline void swiglu_pair_f32_kernel(const float* __restrict__ A,
                                              const float* __restrict__ B,
                                              float* __restrict__ Out,
                                              size_t total) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        float a = A[idx];
        float silu_a = a / (1.0f + expf(-a));
        Out[idx] = silu_a * B[idx];
    }
}

template <typename LowT>
__global__ inline void swiglu_pair_to_low_kernel(const float* __restrict__ A,
                                                 const float* __restrict__ B,
                                                 LowT* __restrict__ Out,
                                                 size_t total) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        float a = A[idx];
        float silu_a = a / (1.0f + expf(-a));
        Out[idx] = PxLowTraits<LowT>::from_f32(silu_a * B[idx]);
    }
}

__global__ inline void arcsinh_f32_kernel(const float* __restrict__ x, float* __restrict__ y, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) y[idx] = asinhf(x[idx]);
}

__global__ inline void mul_row_mask_f32_kernel(float* __restrict__ X, const float* __restrict__ mask,
                                               int rows, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * D;
    if (idx < total) {
        int r = static_cast<int>(idx / D);
        X[idx] *= mask[r];
    }
}

__global__ inline void relu_f32_kernel(const float* __restrict__ x, float* __restrict__ y, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = x[idx];
        y[idx] = v > 0.0f ? v : 0.0f;
    }
}

__global__ inline void concat2_f32_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                          float* __restrict__ Out, int rows, int Da, int Db) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int D = Da + Db;
    size_t total = static_cast<size_t>(rows) * D;
    if (idx >= total) return;
    int c = static_cast<int>(idx % D);
    int r = static_cast<int>(idx / D);
    Out[idx] = (c < Da) ? A[static_cast<size_t>(r) * Da + c]
                        : B[static_cast<size_t>(r) * Db + (c - Da)];
}

__global__ inline void px_embed_cond_templ_kernel(const int32_t* __restrict__ templ,
                                                  const int32_t* __restrict__ mask,
                                                  const float* __restrict__ table,
                                                  float* __restrict__ z_out,
                                                  int NN, int c_z) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(NN) * c_z;
    if (idx >= total) return;
    int c = static_cast<int>(idx % c_z);
    int ij = static_cast<int>(idx / c_z);
    int bin = (mask[ij] != 0) ? (1 + templ[ij]) : 0;
    if (bin < 0) bin = 0;
    if (bin > 64) bin = 64;
    z_out[idx] = table[static_cast<size_t>(bin) * c_z + c];
}

__global__ inline void px_relpe_features_kernel(
    const int32_t* __restrict__ asym_id,
    const int32_t* __restrict__ residue_index,
    const int32_t* __restrict__ entity_id,
    const int32_t* __restrict__ sym_id,
    const int32_t* __restrict__ token_index,
    float* __restrict__ feat_out,
    int N, int r_max, int s_max) {
    size_t pair = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t NN = static_cast<size_t>(N) * N;
    if (pair >= NN) return;
    int i = static_cast<int>(pair / N);
    int j = static_cast<int>(pair % N);
    int dim = 4 * r_max + 2 * s_max + 7;
    float* out = feat_out + pair * dim;
    for (int k = 0; k < dim; ++k) out[k] = 0.0f;

    int same_chain = (asym_id[i] == asym_id[j]) ? 1 : 0;
    int same_res = (residue_index[i] == residue_index[j]) ? 1 : 0;
    int same_ent = (entity_id[i] == entity_id[j]) ? 1 : 0;

    int d_res = 2 * r_max + 1;
    if (same_chain) {
        int v = residue_index[i] - residue_index[j] + r_max;
        if (v < 0) v = 0;
        if (v > 2 * r_max) v = 2 * r_max;
        d_res = v;
    }
    int n_pos = 2 * (r_max + 1);
    out[d_res] = 1.0f;

    int d_tok = 2 * r_max + 1;
    if (same_chain && same_res) {
        int v = token_index[i] - token_index[j] + r_max;
        if (v < 0) v = 0;
        if (v > 2 * r_max) v = 2 * r_max;
        d_tok = v;
    }
    out[n_pos + d_tok] = 1.0f;

    out[2 * n_pos] = static_cast<float>(same_ent);

    int d_chain = 2 * s_max + 1;
    if (same_ent) {
        int v = sym_id[i] - sym_id[j] + s_max;
        if (v < 0) v = 0;
        if (v > 2 * s_max) v = 2 * s_max;
        d_chain = v;
    }
    out[2 * n_pos + 1 + d_chain] = 1.0f;
}

__global__ inline void px_atom_pair_init_kernel(
    const float* __restrict__ ref_pos,
    const int32_t* __restrict__ ref_space_uid,
    const int32_t* __restrict__ atom_to_tok,
    const float* __restrict__ w_d,
    const float* __restrict__ w_invd,
    const float* __restrict__ w_v,
    const float* __restrict__ z2p,
    const float* __restrict__ cl_proj,
    const float* __restrict__ cm_proj,
    float* __restrict__ p_out,
    float* __restrict__ mask_k_out,
    int K_win, int N_atom, int N_token, int c_ap) {
    size_t pair_idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total_pairs = static_cast<size_t>(K_win) * 32 * 128;
    if (pair_idx >= total_pairs) return;

    int j = static_cast<int>(pair_idx % 128);
    size_t tmp = pair_idx / 128;
    int w = static_cast<int>(tmp % 32);
    int k = static_cast<int>(tmp / 32);

    int q_idx = k * 32 + w;
    int k_idx = k * 32 - 48 + j;

    bool q_valid = (q_idx >= 0 && q_idx < N_atom);
    bool k_valid = (k_idx >= 0 && k_idx < N_atom);
    if (w == 0 && mask_k_out) {
        mask_k_out[static_cast<size_t>(k) * 128 + j] = k_valid ? 1.0f : 0.0f;
    }

    float qx = q_valid ? ref_pos[q_idx * 3 + 0] : 0.0f;
    float qy = q_valid ? ref_pos[q_idx * 3 + 1] : 0.0f;
    float qz = q_valid ? ref_pos[q_idx * 3 + 2] : 0.0f;
    float kx = k_valid ? ref_pos[k_idx * 3 + 0] : 0.0f;
    float ky = k_valid ? ref_pos[k_idx * 3 + 1] : 0.0f;
    float kz = k_valid ? ref_pos[k_idx * 3 + 2] : 0.0f;

    float dx = qx - kx;
    float dy = qy - ky;
    float dz = qz - kz;
    float invd = 1.0f / (1.0f + dx * dx + dy * dy + dz * dz);

    int uid_q = q_valid ? ref_space_uid[q_idx] : 0;
    int uid_k = k_valid ? ref_space_uid[k_idx] : 0;
    float v_lm = (uid_q == uid_k) ? 1.0f : 0.0f;
    float mask_trunked = (q_valid && k_valid) ? 1.0f : 0.0f;

    const float* zrow = nullptr;
    if (z2p) {
        int tq = q_valid ? atom_to_tok[q_idx] : 0;
        int tk = k_valid ? atom_to_tok[k_idx] : 0;
        if (tq >= 0 && tq < N_token && tk >= 0 && tk < N_token) {
            zrow = z2p + (static_cast<size_t>(tq) * N_token + tk) * c_ap;
        }
    }

    const float* clq = q_valid ? (cl_proj + static_cast<size_t>(q_idx) * c_ap) : nullptr;
    const float* cmk = k_valid ? (cm_proj + static_cast<size_t>(k_idx) * c_ap) : nullptr;
    float* pout = p_out + pair_idx * c_ap;

    for (int c = 0; c < c_ap; ++c) {
        float d_term = (w_d[c * 3 + 0] * dx + w_d[c * 3 + 1] * dy + w_d[c * 3 + 2] * dz) * v_lm * mask_trunked;
        float invd_term = w_invd[c] * invd * v_lm;
        float v_term = w_v[c] * v_lm;
        float val = d_term + invd_term + v_term;
        if (zrow) val += zrow[c];
        if (clq) val += clq[c];
        if (cmk) val += cmk[c];
        pout[c] = val;
    }
}

__global__ inline void px_atom_to_tok_mean_pool_kernel(
    const float* __restrict__ x_atom,
    const int32_t* __restrict__ tok_off,
    const int32_t* __restrict__ tok_idx,
    float* __restrict__ x_tok,
    int B_samp, int N_atom, int N_token, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B_samp) * N_token * D;
    if (idx >= total) return;
    int d = static_cast<int>(idx % D);
    size_t tmp = idx / D;
    int t = static_cast<int>(tmp % N_token);
    int bs = static_cast<int>(tmp / N_token);
    int beg = tok_off[t];
    int end = tok_off[t + 1];
    int cnt = end - beg;
    if (cnt <= 0) {
        x_tok[idx] = 0.0f;
        return;
    }
    float sum = 0.0f;
    size_t base_b = static_cast<size_t>(bs) * N_atom;
    for (int p = beg; p < end; ++p) {
        int a = tok_idx[p];
        float v = x_atom[(base_b + static_cast<size_t>(a)) * D + d];
        sum += (v > 0.0f) ? v : 0.0f;
    }
    x_tok[idx] = sum / static_cast<float>(cnt);
}

__global__ inline void px_broadcast_tok_to_atom_kernel(
    const float* __restrict__ x_tok,
    const int32_t* __restrict__ atom_to_tok,
    float* __restrict__ x_atom,
    int B_samp, int N_atom, int N_token, int D, bool accumulate) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B_samp) * N_atom * D;
    if (idx >= total) return;
    int d = static_cast<int>(idx % D);
    size_t tmp = idx / D;
    int a = static_cast<int>(tmp % N_atom);
    int bs = static_cast<int>(tmp / N_atom);
    int t = atom_to_tok[a];
    float v = (t >= 0 && t < N_token) ? x_tok[(static_cast<size_t>(bs) * N_token + t) * D + d] : 0.0f;
    if (accumulate) x_atom[idx] += v;
    else x_atom[idx] = v;
}

__global__ inline void px_pad_rows_f32_kernel(const float* __restrict__ src, float* __restrict__ dst,
                                              int B_samp, int N_src, int N_dst, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B_samp) * N_dst * D;
    if (idx >= total) return;
    int d = static_cast<int>(idx % D);
    size_t tmp = idx / D;
    int r = static_cast<int>(tmp % N_dst);
    int bs = static_cast<int>(tmp / N_dst);
    dst[idx] = (r < N_src) ? src[(static_cast<size_t>(bs) * N_src + r) * D + d] : 0.0f;
}

template <typename LowT>
__global__ inline void px_pad_rows_low_kernel(const LowT* __restrict__ src,
                                              LowT* __restrict__ dst,
                                              int B_samp, int N_src, int N_dst, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B_samp) * N_dst * D;
    if (idx >= total) return;
    int d = static_cast<int>(idx % D);
    size_t tmp = idx / D;
    int r = static_cast<int>(tmp % N_dst);
    int bs = static_cast<int>(tmp / N_dst);
    dst[idx] = (r < N_src) ? src[(static_cast<size_t>(bs) * N_src + r) * D + d]
                           : PxLowTraits<LowT>::from_f32(0.0f);
}

__global__ inline void px_unpad_rows_f32_kernel(const float* __restrict__ src, float* __restrict__ dst,
                                                int B_samp, int N_src, int N_dst, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B_samp) * N_dst * D;
    if (idx >= total) return;
    int d = static_cast<int>(idx % D);
    size_t tmp = idx / D;
    int r = static_cast<int>(tmp % N_dst);
    int bs = static_cast<int>(tmp / N_dst);
    dst[idx] = src[(static_cast<size_t>(bs) * N_src + r) * D + d];
}

template <typename LowT>
__global__ inline void px_unpad_rows_low_kernel(const LowT* __restrict__ src,
                                                LowT* __restrict__ dst,
                                                int B_samp, int N_src, int N_dst, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B_samp) * N_dst * D;
    if (idx >= total) return;
    int d = static_cast<int>(idx % D);
    size_t tmp = idx / D;
    int r = static_cast<int>(tmp % N_dst);
    int bs = static_cast<int>(tmp / N_dst);
    dst[idx] = src[(static_cast<size_t>(bs) * N_src + r) * D + d];
}

__global__ inline void px_gather_atom_keys_f32_kernel(const float* __restrict__ src_arr,
                                                      float* __restrict__ dst_arr,
                                                      int B_samp, int K_win, int N_atom, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B_samp) * K_win * 128 * D;
    if (idx >= total) return;
    int d = static_cast<int>(idx % D);
    size_t tmp = idx / D;
    int j = static_cast<int>(tmp % 128);
    tmp /= 128;
    int k = static_cast<int>(tmp % K_win);
    int bs = static_cast<int>(tmp / K_win);
    int src = k * 32 - 48 + j;
    dst_arr[idx] = (src >= 0 && src < N_atom)
        ? src_arr[(static_cast<size_t>(bs) * N_atom + src) * D + d]
        : 0.0f;
}

__global__ inline void px_fourier_embed_kernel(const float* __restrict__ d_t_hat,
                                               float sigma_data,
                                               const float* __restrict__ w,
                                               const float* __restrict__ b,
                                               float* __restrict__ out, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < D) {
        constexpr float kTwoPi = 6.28318530717958647692f;
        float c_noise = 0.25f * logf(d_t_hat[0] / sigma_data);
        out[d] = cosf(kTwoPi * (c_noise * w[d] + b[d]));
    }
}

__global__ inline void px_add_bcast_vec_kernel(const float* __restrict__ base,
                                               const float* __restrict__ vec,
                                               float* __restrict__ out,
                                               int rows, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * D;
    if (idx < total) out[idx] = base[idx] + vec[idx % D];
}

__global__ inline void px_scale_f32_kernel(const float* __restrict__ in, float* __restrict__ out,
                                           const float* __restrict__ d_t_hat, float sigma_data,
                                           size_t total) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        float t = d_t_hat[0];
        float inv = rsqrtf(sigma_data * sigma_data + t * t);
        out[idx] = in[idx] * inv;
    }
}

__global__ inline void px_edm_denoise_out_kernel(const float* __restrict__ x_noisy,
                                                 const float* __restrict__ r_update,
                                                 float* __restrict__ x_denoised,
                                                 const float* __restrict__ d_t_hat,
                                                 float sigma_data, size_t total) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        float t = d_t_hat[0];
        float s_ratio = t / sigma_data;
        float denom = 1.0f + s_ratio * s_ratio;
        float c_skip = 1.0f / denom;
        float c_out = t * rsqrtf(denom);
        x_denoised[idx] = c_skip * x_noisy[idx] + c_out * r_update[idx];
    }
}

// ============================================================================
// Wave64/Wave32-Safe Attention with Pair Bias (Strict FP32 & Fast Matrix-Core)
// ============================================================================

__global__ inline void px_attn_pair_bias_f32_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ bias,
    const float* __restrict__ mask,
    float* __restrict__ O,
    int B, int Q_len, int K_len, int H, int hd,
    int bias_stride_h, int bias_head_off, float inf_val,
    int bias_batch_mod = 0) {
    int q_global = blockIdx.x;
    int h = blockIdx.y;
    int b = q_global / Q_len;
    if (b >= B || h >= H) return;
    int q_local = q_global - b * Q_len;
    int b_bias = (bias_batch_mod > 0) ? (b % bias_batch_mod) : b;
    size_t q_bias = static_cast<size_t>(b_bias) * Q_len + q_local;

    int D = H * hd;
    const float* q_vec = Q + (static_cast<size_t>(q_global) * D) + h * hd;
    const float* k_base = K + static_cast<size_t>(b) * K_len * D + h * hd;
    const float* v_base = V + static_cast<size_t>(b) * K_len * D + h * hd;
    const float* m_base = mask ? (mask + static_cast<size_t>(b_bias) * K_len) : nullptr;
    const float* bias_row = bias
        ? (bias + (q_bias * K_len) * bias_stride_h + bias_head_off + h)
        : nullptr;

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

    for (int kj = 0; kj < K_len; ++kj) {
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
        float score = s_red[0] * scale;
        if (bias_row) score += bias_row[static_cast<size_t>(kj) * bias_stride_h];
        if (m_base) score += (1.0f - m_base[kj]) * (-inf_val);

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

inline void px_launch_attn_pair_bias_f32(
    const float* Q, const float* K, const float* V,
    const float* bias, const float* mask, float* O,
    int B, int Q_len, int K_len, int H, int hd,
    int bias_stride_h, int bias_head_off,
    hipStream_t stream, float inf_val = kPxLocalInf, int bias_batch_mod = 0) {
    dim3 grid(B * Q_len, H);
    int threads = 64;
    size_t smem_bytes = static_cast<size_t>(2 * hd + threads) * sizeof(float);
    px_attn_pair_bias_f32_kernel<<<grid, threads, smem_bytes, stream>>>(
        Q, K, V, bias, mask, O, B, Q_len, K_len, H, hd, bias_stride_h, bias_head_off, inf_val, bias_batch_mod);
}

template <typename LowT>
__global__ inline void px_pack_bnhd_to_bhnd_low_kernel(const LowT* __restrict__ src,
                                                       LowT* __restrict__ dst,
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
    int D = H * hd;
    dst[idx] = src[(static_cast<size_t>(b) * L + l) * D + h * hd + d];
}

template <typename LowT>
__global__ inline void px_pack_kv_bnhd_to_bhnd_low_kernel(const LowT* __restrict__ K_src,
                                                          const LowT* __restrict__ V_src,
                                                          LowT* __restrict__ K_dst,
                                                          LowT* __restrict__ V_dst,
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
    int D = H * hd;
    size_t s = (static_cast<size_t>(b) * L + l) * D + h * hd + d;
    K_dst[idx] = K_src[s];
    V_dst[idx] = V_src[s];
}

template <typename LowT>
__global__ inline void px_gather_pack_kv_windowed_low_kernel(
    const LowT* __restrict__ K_flat,
    const LowT* __restrict__ V_flat,
    LowT* __restrict__ K_dst,
    LowT* __restrict__ V_dst,
    int B_samp, int K_win, int M, int H, int hd) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B_samp) * K_win * H * 128 * hd;
    if (idx >= total) return;
    int d = static_cast<int>(idx % hd);
    size_t tmp = idx / hd;
    int j = static_cast<int>(tmp % 128);
    tmp /= 128;
    int h = static_cast<int>(tmp % H);
    tmp /= H;
    int k = static_cast<int>(tmp % K_win);
    int bs = static_cast<int>(tmp / K_win);
    int src = k * 32 - 48 + j;
    if (src >= 0 && src < M) {
        size_t s = (static_cast<size_t>(bs) * M + src) * (H * hd) + h * hd + d;
        K_dst[idx] = K_flat[s];
        V_dst[idx] = V_flat[s];
    } else {
        LowT z = PxLowTraits<LowT>::from_f32(0.0f);
        K_dst[idx] = z;
        V_dst[idx] = z;
    }
}

// 1-block-per-row wave64/wave32-safe bias + mask + softmax -> LowT
template <typename LowT>
__global__ inline void px_attn_bias_mask_softmax_low_kernel(
    float* __restrict__ S_f32,
    LowT* __restrict__ P_low,
    const float* __restrict__ bias,
    const float* __restrict__ mask,
    int B, int Q_len, int K_len, int H,
    int bias_stride_h, int bias_head_off, float inf_val,
    int bias_batch_mod = 0) {
    size_t row_id = static_cast<size_t>(blockIdx.x);
    size_t num_rows = static_cast<size_t>(B) * H * Q_len;
    if (row_id >= num_rows) return;

    int q = static_cast<int>(row_id % Q_len);
    size_t bh = row_id / Q_len;
    int h = static_cast<int>(bh % H);
    int b = static_cast<int>(bh / H);
    int b_bias = (bias_batch_mod > 0) ? (b % bias_batch_mod) : b;
    size_t q_bias = static_cast<size_t>(b_bias) * Q_len + q;

    float* s_row = S_f32 + row_id * K_len;
    LowT* p_row = P_low + row_id * K_len;
    const float* b_row = bias ? (bias + (q_bias * K_len) * bias_stride_h + bias_head_off + h) : nullptr;
    const float* m_row = mask ? (mask + static_cast<size_t>(b_bias) * K_len) : nullptr;

    __shared__ float smem[kMaxWavesPerBlock];
    float mx = -1e30f;
    for (int k = threadIdx.x; k < K_len; k += blockDim.x) {
        float v = s_row[k];
        if (b_row) v += b_row[static_cast<size_t>(k) * bias_stride_h];
        if (m_row) v += (1.0f - m_row[k]) * (-inf_val);
        s_row[k] = v;
        if (v > mx) mx = v;
    }
    mx = vprot_block_reduce_max(mx, smem);

    float sum = 0.0f;
    for (int k = threadIdx.x; k < K_len; k += blockDim.x) {
        float e = expf(s_row[k] - mx);
        s_row[k] = e;
        sum += e;
    }
    sum = vprot_block_reduce_sum(sum, smem);
    float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int k = threadIdx.x; k < K_len; k += blockDim.x) {
        p_row[k] = PxLowTraits<LowT>::from_f32(s_row[k] * inv);
    }
}

template <typename LowT>
__global__ inline void px_attn_unpack_gate_to_low_kernel(
    const float* __restrict__ O_p,
    const float* __restrict__ G_f32,
    LowT* __restrict__ O_low,
    int B, int Q_len, int H, int hd) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * Q_len * H * hd;
    if (idx >= total) return;
    int D = H * hd;
    int c = static_cast<int>(idx % D);
    size_t bq = idx / D;
    int q = static_cast<int>(bq % Q_len);
    int b = static_cast<int>(bq / Q_len);
    int h = c / hd;
    int d = c % hd;
    float o = O_p[((static_cast<size_t>(b) * H + h) * Q_len + q) * hd + d];
    float gv = 1.0f / (1.0f + expf(-G_f32[idx]));
    O_low[idx] = PxLowTraits<LowT>::from_f32(o * gv);
}

template <typename LowT>
inline void px_launch_attn_pair_bias_tc(
    rocblas_handle h, hipStream_t stream,
    const LowT* Q_low, const LowT* K_low, const LowT* V_low,
    const float* G_f32, const float* bias, const float* mask,
    LowT* O_low,
    int B, int Q_len, int K_len, int H, int hd,
    int bias_stride_h, int bias_head_off,
    DeviceArena& scratch, float inf_val = kPxLocalInf, int bias_batch_mod = 0,
    bool windowed_flat_kv = false, int B_samp_win = 1, int K_win_cnt = 0, int M_atoms = 0) {
    ArenaScope sc(scratch);
    int BH = B * H;
    size_t q_tot = static_cast<size_t>(BH) * Q_len * hd;
    size_t kv_tot = static_cast<size_t>(BH) * K_len * hd;
    size_t s_tot = static_cast<size_t>(BH) * Q_len * K_len;

    LowT* Q_p = scratch.alloc<LowT>(q_tot);
    LowT* K_p = scratch.alloc<LowT>(kv_tot);
    LowT* V_p = scratch.alloc<LowT>(kv_tot);
    float* S_f32 = scratch.alloc<float>(s_tot);
    LowT* P_low = scratch.alloc<LowT>(s_tot);
    float* O_p = scratch.alloc<float>(q_tot);

    px_pack_bnhd_to_bhnd_low_kernel<LowT><<<(q_tot + 255) / 256, 256, 0, stream>>>(Q_low, Q_p, B, Q_len, H, hd);
    if (windowed_flat_kv) {
        px_gather_pack_kv_windowed_low_kernel<LowT><<<(kv_tot + 255) / 256, 256, 0, stream>>>(
            K_low, V_low, K_p, V_p, B_samp_win, K_win_cnt, M_atoms, H, hd);
    } else {
        px_pack_kv_bnhd_to_bhnd_low_kernel<LowT><<<(kv_tot + 255) / 256, 256, 0, stream>>>(
            K_low, V_low, K_p, V_p, B, K_len, H, hd);
    }

    // S[BH, Q_len, K_len] = scale * Q_p[BH, Q_len, hd] @ K_p[BH, K_len, hd]^T
    float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    PxLowTraits<LowT>::gemm_strided_batched_f32out(
        h, /*transA=*/false, /*transB=*/true,
        Q_len, K_len, hd,
        Q_p, hd, static_cast<int64_t>(Q_len) * hd,
        K_p, hd, static_cast<int64_t>(K_len) * hd,
        S_f32, K_len, static_cast<int64_t>(Q_len) * K_len,
        BH, scale, 0.0f);

    size_t num_rows = static_cast<size_t>(BH) * Q_len;
    int threads = (K_len <= 64) ? 64 : ((K_len <= 128) ? 128 : 256);
    px_attn_bias_mask_softmax_low_kernel<LowT><<<static_cast<unsigned int>(num_rows), threads, 0, stream>>>(
        S_f32, P_low, bias, mask, B, Q_len, K_len, H, bias_stride_h, bias_head_off, inf_val, bias_batch_mod);

    // O_p[BH, Q_len, hd] = P_low[BH, Q_len, K_len] @ V_p[BH, K_len, hd]
    PxLowTraits<LowT>::gemm_strided_batched_f32out(
        h, /*transA=*/false, /*transB=*/false,
        Q_len, hd, K_len,
        P_low, K_len, static_cast<int64_t>(Q_len) * K_len,
        V_p, hd, static_cast<int64_t>(K_len) * hd,
        O_p, hd, static_cast<int64_t>(Q_len) * hd,
        BH, 1.0f, 0.0f);

    px_attn_unpack_gate_to_low_kernel<LowT><<<(q_tot + 255) / 256, 256, 0, stream>>>(
        O_p, G_f32, O_low, B, Q_len, H, hd);
}

// ============================================================================
// Precomputed Step-Invariant Conditioning for Atom Encoder/Decoder Blocks
// ============================================================================
struct PxPrecomputedAtomBlockCond {
    const float* a_scale = nullptr;
    const float* a_bias = nullptr;
    const float* kv_scale = nullptr;
    const float* kv_bias = nullptr;
    const float* attn_gate = nullptr;
    const float* tr_scale = nullptr;
    const float* tr_bias = nullptr;
    const float* tr_gate = nullptr;
};

// ============================================================================
// Protenix Building Block Runners (Dual-Mode: Strict FP32 & Fast FP16/BF16)
// ============================================================================

inline void run_px_transition_f32(rocblas_handle cublas, hipStream_t stream,
                                  const float* X, const PxTransitionWeights& w, float* Y,
                                  int rows, int C, int mult, DeviceArena& scratch,
                                  float beta_out = 1.0f) {
    ArenaScope sc(scratch);
    int H = C * mult;
    float* x_ln = scratch.alloc<float>(static_cast<size_t>(rows) * C);
    float* a = scratch.alloc<float>(static_cast<size_t>(rows) * H);
    float* b = scratch.alloc<float>(static_cast<size_t>(rows) * H);
    float* mid = scratch.alloc<float>(static_cast<size_t>(rows) * H);

    launch_layernorm_f32(X, w.ln_w, w.ln_b, x_ln, rows, C, kPxLnEps, stream);
    px_linear_f32(cublas, stream, x_ln, w.a_w, nullptr, a, rows, H, C);
    px_linear_f32(cublas, stream, x_ln, w.b_w, nullptr, b, rows, H, C);
    size_t tot = static_cast<size_t>(rows) * H;
    swiglu_pair_f32_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(a, b, mid, tot);
    px_linear_f32(cublas, stream, mid, w.out_w, nullptr, Y, rows, C, H, beta_out);
}

template <typename LowT>
inline void run_px_transition_tc(rocblas_handle cublas, hipStream_t stream,
                                 const float* X, const PxTransitionWeights& w,
                                 const typename PxLowTraits<LowT>::ShadowT& sh,
                                 float* Y, int rows, int C, int mult, DeviceArena& scratch,
                                 float beta_out = 1.0f) {
    ArenaScope sc(scratch);
    int H = C * mult;
    LowT* x_ln = scratch.alloc<LowT>(static_cast<size_t>(rows) * C);
    float* a = scratch.alloc<float>(static_cast<size_t>(rows) * H);
    float* b = scratch.alloc<float>(static_cast<size_t>(rows) * H);
    LowT* mid = scratch.alloc<LowT>(static_cast<size_t>(rows) * H);

    px_launch_layernorm_to_low<LowT>(X, w.ln_w, w.ln_b, x_ln, rows, C, kPxLnEps, stream);
    px_linear_low_f32out<LowT>(cublas, stream, x_ln, sh.map(w.a_w), nullptr, a, rows, H, C);
    px_linear_low_f32out<LowT>(cublas, stream, x_ln, sh.map(w.b_w), nullptr, b, rows, H, C);
    size_t tot = static_cast<size_t>(rows) * H;
    swiglu_pair_to_low_kernel<LowT><<<(tot + 255) / 256, 256, 0, stream>>>(a, b, mid, tot);
    px_linear_low_f32out<LowT>(cublas, stream, mid, sh.map(w.out_w), nullptr, Y, rows, C, H, beta_out);
}

inline void run_px_adaln_f32(rocblas_handle cublas, hipStream_t stream,
                             const float* a, const float* s,
                             const PxAdaLNWeights& w, float* out,
                             int rows, int c_a, int c_s, DeviceArena& scratch,
                             int cond_rows = 0,
                             const float* pre_scale = nullptr,
                             const float* pre_bias = nullptr) {
    ArenaScope sc(scratch);
    int s_rows = (cond_rows > 0) ? cond_rows : rows;
    float* a_norm = scratch.alloc<float>(static_cast<size_t>(rows) * c_a);
    launch_layernorm_f32(a, nullptr, nullptr, a_norm, rows, c_a, kPxLnEps, stream);

    const float* s_scale = pre_scale;
    const float* s_bias = pre_bias;
    if (!s_scale || !s_bias) {
        float* s_norm = scratch.alloc<float>(static_cast<size_t>(s_rows) * c_s);
        float* sc_buf = scratch.alloc<float>(static_cast<size_t>(s_rows) * c_a);
        float* bi_buf = scratch.alloc<float>(static_cast<size_t>(s_rows) * c_a);
        launch_layernorm_f32(s, w.ln_s_w, nullptr, s_norm, s_rows, c_s, kPxLnEps, stream);
        px_linear_f32(cublas, stream, s_norm, w.lin_s_w, w.lin_s_b, sc_buf, s_rows, c_a, c_s);
        px_linear_f32(cublas, stream, s_norm, w.lin_nb_s_w, nullptr, bi_buf, s_rows, c_a, c_s);
        s_scale = sc_buf;
        s_bias = bi_buf;
    }

    size_t total = static_cast<size_t>(rows) * c_a;
    size_t cstride = (s_rows < rows) ? (static_cast<size_t>(s_rows) * c_a) : 0;
    px_adaln_combine_f32_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        a_norm, s_scale, s_bias, out, total, cstride);
}

template <typename LowT>
inline void run_px_adaln_tc(rocblas_handle cublas, hipStream_t stream,
                            const float* a, const float* s,
                            const PxAdaLNWeights& w,
                            const typename PxLowTraits<LowT>::ShadowT& sh,
                            LowT* out_low,
                            int rows, int c_a, int c_s, DeviceArena& scratch,
                            int cond_rows = 0,
                            const float* pre_scale = nullptr,
                            const float* pre_bias = nullptr) {
    int s_rows = (cond_rows > 0) ? cond_rows : rows;
    if (pre_scale && pre_bias) {
        px_launch_layernorm_adaln_to_low<LowT>(a, pre_scale, pre_bias, out_low, rows, c_a, s_rows, kPxLnEps, stream);
        return;
    }
    ArenaScope sc(scratch);
    LowT* s_norm = scratch.alloc<LowT>(static_cast<size_t>(s_rows) * c_s);
    float* s_scale = scratch.alloc<float>(static_cast<size_t>(s_rows) * c_a);
    float* s_bias = scratch.alloc<float>(static_cast<size_t>(s_rows) * c_a);
    px_launch_layernorm_to_low<LowT>(s, w.ln_s_w, nullptr, s_norm, s_rows, c_s, kPxLnEps, stream);
    px_linear_low_f32out<LowT>(cublas, stream, s_norm, sh.map(w.lin_s_w), w.lin_s_b, s_scale, s_rows, c_a, c_s);
    px_linear_low_f32out<LowT>(cublas, stream, s_norm, sh.map(w.lin_nb_s_w), nullptr, s_bias, s_rows, c_a, c_s);
    px_launch_layernorm_adaln_to_low<LowT>(a, s_scale, s_bias, out_low, rows, c_a, s_rows, kPxLnEps, stream);
}

inline void run_px_cond_transition_f32(
    rocblas_handle cublas, hipStream_t stream,
    float* a, const float* s,
    const PxCondTransitionWeights& w,
    int rows, int c_a, int c_s, DeviceArena& scratch,
    int cond_rows = 0,
    const PxPrecomputedAtomBlockCond* pre = nullptr) {
    ArenaScope sc(scratch);
    int s_rows = (cond_rows > 0) ? cond_rows : rows;
    int H = 2 * c_a;
    float* a_mod = scratch.alloc<float>(static_cast<size_t>(rows) * c_a);
    run_px_adaln_f32(cublas, stream, a, s, w.adaln, a_mod, rows, c_a, c_s, scratch, s_rows,
                     pre ? pre->tr_scale : nullptr, pre ? pre->tr_bias : nullptr);

    float* a1 = scratch.alloc<float>(static_cast<size_t>(rows) * H);
    float* a2 = scratch.alloc<float>(static_cast<size_t>(rows) * H);
    float* mid = scratch.alloc<float>(static_cast<size_t>(rows) * H);
    float* b_out = scratch.alloc<float>(static_cast<size_t>(rows) * c_a);

    px_linear_f32(cublas, stream, a_mod, w.a1_w, nullptr, a1, rows, H, c_a);
    px_linear_f32(cublas, stream, a_mod, w.a2_w, nullptr, a2, rows, H, c_a);
    size_t tot_h = static_cast<size_t>(rows) * H;
    swiglu_pair_f32_kernel<<<(tot_h + 255) / 256, 256, 0, stream>>>(a1, a2, mid, tot_h);
    px_linear_f32(cublas, stream, mid, w.b_w, nullptr, b_out, rows, c_a, H);

    const float* gate = (pre && pre->tr_gate) ? pre->tr_gate : nullptr;
    if (!gate) {
        float* g_tmp = scratch.alloc<float>(static_cast<size_t>(s_rows) * c_a);
        px_linear_f32(cublas, stream, s, w.s_w, w.s_b, g_tmp, s_rows, c_a, c_s);
        gate = g_tmp;
    }
    size_t tot_a = static_cast<size_t>(rows) * c_a;
    size_t cstride = (s_rows < rows) ? (static_cast<size_t>(s_rows) * c_a) : 0;
    px_sigmoid_gate_resadd_kernel<<<(tot_a + 255) / 256, 256, 0, stream>>>(a, gate, b_out, tot_a, cstride);
}

template <typename LowT>
inline void run_px_cond_transition_tc(
    rocblas_handle cublas, hipStream_t stream,
    float* a, const float* s_f32, const LowT* s_low,
    const PxCondTransitionWeights& w,
    const typename PxLowTraits<LowT>::ShadowT& sh,
    int rows, int c_a, int c_s, DeviceArena& scratch,
    int cond_rows = 0,
    const PxPrecomputedAtomBlockCond* pre = nullptr) {
    ArenaScope sc(scratch);
    int s_rows = (cond_rows > 0) ? cond_rows : rows;
    int H = 2 * c_a;
    LowT* a_mod = scratch.alloc<LowT>(static_cast<size_t>(rows) * c_a);
    run_px_adaln_tc<LowT>(cublas, stream, a, s_f32, w.adaln, sh, a_mod, rows, c_a, c_s, scratch, s_rows,
                          pre ? pre->tr_scale : nullptr, pre ? pre->tr_bias : nullptr);

    float* a1 = scratch.alloc<float>(static_cast<size_t>(rows) * H);
    float* a2 = scratch.alloc<float>(static_cast<size_t>(rows) * H);
    LowT* mid = scratch.alloc<LowT>(static_cast<size_t>(rows) * H);
    float* b_out = scratch.alloc<float>(static_cast<size_t>(rows) * c_a);

    px_linear_low_f32out<LowT>(cublas, stream, a_mod, sh.map(w.a1_w), nullptr, a1, rows, H, c_a);
    px_linear_low_f32out<LowT>(cublas, stream, a_mod, sh.map(w.a2_w), nullptr, a2, rows, H, c_a);
    size_t tot_h = static_cast<size_t>(rows) * H;
    swiglu_pair_to_low_kernel<LowT><<<(tot_h + 255) / 256, 256, 0, stream>>>(a1, a2, mid, tot_h);
    px_linear_low_f32out<LowT>(cublas, stream, mid, sh.map(w.b_w), nullptr, b_out, rows, c_a, H);

    const float* gate = (pre && pre->tr_gate) ? pre->tr_gate : nullptr;
    if (!gate) {
        float* g_tmp = scratch.alloc<float>(static_cast<size_t>(s_rows) * c_a);
        px_linear_low_f32out<LowT>(cublas, stream, s_low, sh.map(w.s_w), w.s_b, g_tmp, s_rows, c_a, c_s);
        gate = g_tmp;
    }
    size_t tot_a = static_cast<size_t>(rows) * c_a;
    size_t cstride = (s_rows < rows) ? (static_cast<size_t>(s_rows) * c_a) : 0;
    px_sigmoid_gate_resadd_kernel<<<(tot_a + 255) / 256, 256, 0, stream>>>(a, gate, b_out, tot_a, cstride);
}

inline void run_px_diff_block_f32(
    rocblas_handle cublas, hipStream_t stream,
    float* a,
    const float* s,
    const float* bias,
    const float* mask_k,
    const PxDiffBlockWeights& w,
    int N_seq, int c_a, int c_s, int n_heads,
    bool windowed_atom, int B_samp,
    DeviceArena& scratch,
    const PxPrecomputedAtomBlockCond* pre = nullptr) {
    ArenaScope sc(scratch);
    int rows_q = B_samp * N_seq;
    int hd = c_a / n_heads;

    {
        ArenaScope sa(scratch);
        float* a_mod = scratch.alloc<float>(static_cast<size_t>(rows_q) * c_a);
        run_px_adaln_f32(cublas, stream, a, s, w.ln_a, a_mod, rows_q, c_a, c_s, scratch, N_seq,
                         pre ? pre->a_scale : nullptr, pre ? pre->a_bias : nullptr);

        const float* kv_src = a_mod;
        if (w.has_ln_kv) {
            float* kv_mod = scratch.alloc<float>(static_cast<size_t>(rows_q) * c_a);
            run_px_adaln_f32(cublas, stream, a_mod, s, w.ln_kv, kv_mod, rows_q, c_a, c_s, scratch, N_seq,
                             pre ? pre->kv_scale : nullptr, pre ? pre->kv_bias : nullptr);
            kv_src = kv_mod;
        }

        float* Q_flat = scratch.alloc<float>(static_cast<size_t>(rows_q) * c_a);
        float* G_flat = scratch.alloc<float>(static_cast<size_t>(rows_q) * c_a);
        px_linear_f32(cublas, stream, a_mod, w.q_w, w.q_b, Q_flat, rows_q, c_a, c_a);
        px_linear_f32(cublas, stream, a_mod, w.g_w, nullptr, G_flat, rows_q, c_a, c_a);

        float* O_flat = scratch.alloc<float>(static_cast<size_t>(rows_q) * c_a);
        if (windowed_atom) {
            int K_win = (N_seq + 31) / 32;
            int M_pad = K_win * 32;
            float* Q_pad = scratch.alloc<float>(static_cast<size_t>(B_samp) * M_pad * c_a);
            float* kv_gath = scratch.alloc<float>(static_cast<size_t>(B_samp) * K_win * 128 * c_a);
            size_t tot_pad = static_cast<size_t>(B_samp) * M_pad * c_a;
            px_pad_rows_f32_kernel<<<(tot_pad + 255) / 256, 256, 0, stream>>>(
                Q_flat, Q_pad, B_samp, N_seq, M_pad, c_a);
            size_t tot_kv = static_cast<size_t>(B_samp) * K_win * 128 * c_a;
            px_gather_atom_keys_f32_kernel<<<(tot_kv + 255) / 256, 256, 0, stream>>>(
                kv_src, kv_gath, B_samp, K_win, N_seq, c_a);

            int rows_k = B_samp * K_win * 128;
            float* K_win_buf = scratch.alloc<float>(static_cast<size_t>(rows_k) * c_a);
            float* V_win_buf = scratch.alloc<float>(static_cast<size_t>(rows_k) * c_a);
            float* O_pad = scratch.alloc<float>(static_cast<size_t>(B_samp) * M_pad * c_a);
            px_linear_f32(cublas, stream, kv_gath, w.k_w, nullptr, K_win_buf, rows_k, c_a, c_a);
            px_linear_f32(cublas, stream, kv_gath, w.v_w, nullptr, V_win_buf, rows_k, c_a, c_a);

            px_launch_attn_pair_bias_f32(
                Q_pad, K_win_buf, V_win_buf, bias, mask_k, O_pad,
                B_samp * K_win, 32, 128, n_heads, hd,
                n_heads, 0, stream, kPxLocalInf, (B_samp > 1) ? K_win : 0);

            size_t tot_unpad = static_cast<size_t>(rows_q) * c_a;
            px_unpad_rows_f32_kernel<<<(tot_unpad + 255) / 256, 256, 0, stream>>>(
                O_pad, O_flat, B_samp, M_pad, N_seq, c_a);
        } else {
            float* K_flat = scratch.alloc<float>(static_cast<size_t>(rows_q) * c_a);
            float* V_flat = scratch.alloc<float>(static_cast<size_t>(rows_q) * c_a);
            px_linear_f32(cublas, stream, kv_src, w.k_w, nullptr, K_flat, rows_q, c_a, c_a);
            px_linear_f32(cublas, stream, kv_src, w.v_w, nullptr, V_flat, rows_q, c_a, c_a);
            px_launch_attn_pair_bias_f32(
                Q_flat, K_flat, V_flat, bias, nullptr, O_flat,
                B_samp, N_seq, N_seq, n_heads, hd,
                n_heads, 0, stream, kPxLocalInf, (B_samp > 1) ? 1 : 0);
        }

        size_t tot_q = static_cast<size_t>(rows_q) * c_a;
        px_sigmoid_mul_inplace_kernel<<<(tot_q + 255) / 256, 256, 0, stream>>>(O_flat, G_flat, tot_q);
        float* O_proj = scratch.alloc<float>(tot_q);
        px_linear_f32(cublas, stream, O_flat, w.o_w, nullptr, O_proj, rows_q, c_a, c_a);

        const float* out_gate = (pre && pre->attn_gate) ? pre->attn_gate : nullptr;
        if (!out_gate) {
            float* g_tmp = scratch.alloc<float>(static_cast<size_t>(N_seq) * c_a);
            px_linear_f32(cublas, stream, s, w.a_last_w, w.a_last_b, g_tmp, N_seq, c_a, c_s);
            out_gate = g_tmp;
        }
        size_t cstride = (B_samp > 1) ? (static_cast<size_t>(N_seq) * c_a) : 0;
        px_sigmoid_gate_resadd_kernel<<<(tot_q + 255) / 256, 256, 0, stream>>>(a, out_gate, O_proj, tot_q, cstride);
    }

    run_px_cond_transition_f32(cublas, stream, a, s, w.trans, rows_q, c_a, c_s, scratch, N_seq, pre);
}

template <typename LowT>
inline void run_px_diff_block_tc(
    rocblas_handle cublas, hipStream_t stream,
    float* a, const float* s_f32, const LowT* s_low,
    const float* bias_f32,
    const float* mask_k,
    const PxDiffBlockWeights& w,
    const typename PxLowTraits<LowT>::ShadowT& sh,
    int N_seq, int c_a, int c_s, int n_heads,
    bool windowed_atom, int B_samp,
    DeviceArena& scratch,
    const PxPrecomputedAtomBlockCond* pre = nullptr) {
    ArenaScope sc(scratch);
    int rows_q = B_samp * N_seq;
    int hd = c_a / n_heads;

    {
        ArenaScope sa(scratch);
        LowT* a_mod_low = scratch.alloc<LowT>(static_cast<size_t>(rows_q) * c_a);
        LowT* kv_mod_low = a_mod_low;
        if (w.has_ln_kv) {
            float* a_mod_f32 = scratch.alloc<float>(static_cast<size_t>(rows_q) * c_a);
            run_px_adaln_f32(cublas, stream, a, s_f32, w.ln_a, a_mod_f32, rows_q, c_a, c_s, scratch, N_seq,
                             pre ? pre->a_scale : nullptr, pre ? pre->a_bias : nullptr);
            PxLowTraits<LowT>::cast_f32_to_low(a_mod_f32, a_mod_low, static_cast<size_t>(rows_q) * c_a, stream);
            kv_mod_low = scratch.alloc<LowT>(static_cast<size_t>(rows_q) * c_a);
            run_px_adaln_tc<LowT>(cublas, stream, a_mod_f32, s_f32, w.ln_kv, sh, kv_mod_low, rows_q, c_a, c_s,
                                  scratch, N_seq, pre ? pre->kv_scale : nullptr, pre ? pre->kv_bias : nullptr);
        } else {
            run_px_adaln_tc<LowT>(cublas, stream, a, s_f32, w.ln_a, sh, a_mod_low, rows_q, c_a, c_s,
                                  scratch, N_seq, pre ? pre->a_scale : nullptr, pre ? pre->a_bias : nullptr);
        }

        LowT* Q = scratch.alloc<LowT>(static_cast<size_t>(rows_q) * c_a);
        LowT* K = scratch.alloc<LowT>(static_cast<size_t>(rows_q) * c_a);
        LowT* V = scratch.alloc<LowT>(static_cast<size_t>(rows_q) * c_a);
        float* G = scratch.alloc<float>(static_cast<size_t>(rows_q) * c_a);
        LowT* O_low = scratch.alloc<LowT>(static_cast<size_t>(rows_q) * c_a);

        px_linear_low_lowout<LowT>(cublas, stream, a_mod_low, sh.map(w.q_w), w.q_b, Q, rows_q, c_a, c_a);
        px_linear_low_lowout<LowT>(cublas, stream, kv_mod_low, sh.map(w.k_w), nullptr, K, rows_q, c_a, c_a);
        px_linear_low_lowout<LowT>(cublas, stream, kv_mod_low, sh.map(w.v_w), nullptr, V, rows_q, c_a, c_a);
        px_linear_low_f32out<LowT>(cublas, stream, a_mod_low, sh.map(w.g_w), nullptr, G, rows_q, c_a, c_a);

        if (windowed_atom) {
            int K_win = (N_seq + 31) / 32;
            int M_pad = K_win * 32;
            LowT* Q_pad = scratch.alloc<LowT>(static_cast<size_t>(B_samp) * M_pad * c_a);
            float* G_pad = scratch.alloc<float>(static_cast<size_t>(B_samp) * M_pad * c_a);
            LowT* O_pad = scratch.alloc<LowT>(static_cast<size_t>(B_samp) * M_pad * c_a);
            size_t tot_pad = static_cast<size_t>(B_samp) * M_pad * c_a;
            px_pad_rows_low_kernel<LowT><<<(tot_pad + 255) / 256, 256, 0, stream>>>(
                Q, Q_pad, B_samp, N_seq, M_pad, c_a);
            px_pad_rows_f32_kernel<<<(tot_pad + 255) / 256, 256, 0, stream>>>(
                G, G_pad, B_samp, N_seq, M_pad, c_a);

            px_launch_attn_pair_bias_tc<LowT>(
                cublas, stream, Q_pad, K, V, G_pad, bias_f32, mask_k, O_pad,
                B_samp * K_win, 32, 128, n_heads, hd,
                n_heads, 0, scratch, kPxLocalInf, (B_samp > 1) ? K_win : 0,
                /*windowed_flat_kv=*/true, B_samp, K_win, N_seq);

            size_t tot_unpad = static_cast<size_t>(rows_q) * c_a;
            px_unpad_rows_low_kernel<LowT><<<(tot_unpad + 255) / 256, 256, 0, stream>>>(
                O_pad, O_low, B_samp, M_pad, N_seq, c_a);
        } else {
            px_launch_attn_pair_bias_tc<LowT>(
                cublas, stream, Q, K, V, G, bias_f32, nullptr, O_low,
                B_samp, N_seq, N_seq, n_heads, hd,
                n_heads, 0, scratch, kPxLocalInf, (B_samp > 1) ? 1 : 0,
                /*windowed_flat_kv=*/false);
        }

        float* O_proj = scratch.alloc<float>(static_cast<size_t>(rows_q) * c_a);
        px_linear_low_f32out<LowT>(cublas, stream, O_low, sh.map(w.o_w), nullptr, O_proj, rows_q, c_a, c_a);

        const float* out_gate = (pre && pre->attn_gate) ? pre->attn_gate : nullptr;
        if (!out_gate) {
            float* g_tmp = scratch.alloc<float>(static_cast<size_t>(N_seq) * c_a);
            px_linear_low_f32out<LowT>(cublas, stream, s_low, sh.map(w.a_last_w), w.a_last_b, g_tmp, N_seq, c_a, c_s);
            out_gate = g_tmp;
        }
        size_t tot_q = static_cast<size_t>(rows_q) * c_a;
        size_t cstride = (B_samp > 1) ? (static_cast<size_t>(N_seq) * c_a) : 0;
        px_sigmoid_gate_resadd_kernel<<<(tot_q + 255) / 256, 256, 0, stream>>>(a, out_gate, O_proj, tot_q, cstride);
    }

    run_px_cond_transition_tc<LowT>(cublas, stream, a, s_f32, s_low, w.trans, sh, rows_q, c_a, c_s,
                                    scratch, N_seq, pre);
}

}  // namespace pxdesign
}  // namespace vprot
