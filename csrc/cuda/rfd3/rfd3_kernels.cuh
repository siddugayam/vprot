#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include "rfd3_types.hpp"
#include "rfd3_weights.cuh"

namespace vprot {
namespace rfd3 {

// ============================================================================
// CUDA / cuBLAS Error Checking Helpers
// ============================================================================
#define RFD3_CUDA_CHECK(expr)                                                                  \
    do {                                                                                       \
        cudaError_t _err = (expr);                                                             \
        if (_err != cudaSuccess) {                                                             \
            throw std::runtime_error(std::string("CUDA error at ") + __FILE__ + ":" +          \
                                     std::to_string(__LINE__) + ": " + cudaGetErrorString(_err)); \
        }                                                                                      \
    } while (0)

#define RFD3_CUBLAS_CHECK(expr)                                                                \
    do {                                                                                       \
        cublasStatus_t _st = (expr);                                                           \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                                    \
            throw std::runtime_error(std::string("cuBLAS error at ") + __FILE__ + ":" +        \
                                     std::to_string(__LINE__) + " code=" + std::to_string(_st)); \
        }                                                                                      \
    } while (0)

// ============================================================================
// Warp Reduction Helpers
// ============================================================================
__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    }
    return v;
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
__global__ inline void f32_to_bf16_kernel(const float* __restrict__ src,
                                          __nv_bfloat16* __restrict__ dst,
                                          size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __float2bfloat16(src[idx]);
}

__global__ inline void add_bias_rows_kernel(float* __restrict__ y,
                                            const float* __restrict__ bias,
                                            int rows, int cols) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * cols;
    if (idx < total) {
        y[idx] += bias[idx % cols];
    }
}

__global__ inline void add_inplace_kernel(float* __restrict__ dst,
                                          const float* __restrict__ src,
                                          size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] += src[idx];
}

__global__ inline void add_bcast_batch_kernel(const float* __restrict__ base,
                                              float* __restrict__ dst,
                                              int B, size_t stride) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * stride;
    if (idx < total) {
        dst[idx] += base[idx % stride];
    }
}

__global__ inline void copy_bcast_batch_kernel(const float* __restrict__ base,
                                               float* __restrict__ dst,
                                               int B, size_t stride) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * stride;
    if (idx < total) {
        dst[idx] = base[idx % stride];
    }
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
    if (idx < n) {
        out[idx] = siluf_fast(a[idx]) * b[idx];
    }
}

__global__ inline void gated_residual_add_kernel(float* __restrict__ dst,
                                                 const float* __restrict__ src,
                                                 const float* __restrict__ gate_pre,
                                                 size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] += sigmoidf_fast(gate_pre[idx]) * src[idx];
    }
}

__global__ inline void sigmoid_mul_kernel(const float* __restrict__ a,
                                          const float* __restrict__ gate_pre,
                                          float* __restrict__ out,
                                          size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = a[idx] * sigmoidf_fast(gate_pre[idx]);
    }
}

// ============================================================================
// Linear GEMM Dispatcher (--exact: FP32 Pedantic, --fast: BF16 TC -> FP32)
// ============================================================================
inline void linear_gemm(cublasHandle_t cublas,
                        cudaStream_t stream,
                        const float* x,            // [M, K]
                        const LinearW& w,          // [N, K]
                        float* y,                  // [M, N]
                        int M,
                        bool exact_fp32,
                        __nv_bfloat16* bf16_buf,   // scratch >= M * K (may be nullptr if exact)
                        float beta = 0.0f,
                        bool apply_bias = true) {
    if (M <= 0) return;
    const int N = w.out_dim;
    const int K = w.in_dim;
    const float alpha = 1.0f;

    bool use_bf16 = (!exact_fp32) && (w.w_bf16 != nullptr) && (bf16_buf != nullptr) &&
                    (K >= 16) && (N >= 16) && (M >= 4);

    if (use_bf16) {
        size_t x_elems = static_cast<size_t>(M) * K;
        int tb = 256;
        int gb = static_cast<int>((x_elems + tb - 1) / tb);
        f32_to_bf16_kernel<<<gb, tb, 0, stream>>>(x, bf16_buf, x_elems);
        RFD3_CUBLAS_CHECK(cublasGemmEx(
            cublas,
            CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K,
            &alpha,
            w.w_bf16, CUDA_R_16BF, K,
            bf16_buf, CUDA_R_16BF, K,
            &beta,
            y, CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        RFD3_CUBLAS_CHECK(cublasSgemm(
            cublas,
            CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K,
            &alpha,
            w.w_f32, K,
            x, K,
            &beta,
            y, N));
    }

    if (apply_bias && w.bias != nullptr) {
        size_t total = static_cast<size_t>(M) * N;
        int tb = 256;
        int gb = static_cast<int>((total + tb - 1) / tb);
        add_bias_rows_kernel<<<gb, tb, 0, stream>>>(y, w.bias, M, N);
    }
}

// ============================================================================
// RMSNorm (exact match to PyTorch nn.RMSNorm(eps=None -> FLT_EPSILON))
// ============================================================================
__global__ inline void rmsnorm_kernel(const float* __restrict__ x,
                                      const float* __restrict__ weight,
                                      float* __restrict__ y,
                                      int rows, int cols) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + static_cast<size_t>(r) * cols;
    float* yr = y + static_cast<size_t>(r) * cols;

    float sum_sq = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = xr[c];
        sum_sq += v * v;
    }
    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;
    if (lane == 0) smem[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float val = (lane < nwarps) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem[0] = rsqrtf(val / static_cast<float>(cols) + kRmsNormEps);
    }
    __syncthreads();
    float inv_rms = smem[0];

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

inline void launch_rmsnorm(const float* x, const float* w, float* y, int rows, int cols, cudaStream_t stream) {
    if (rows <= 0) return;
    int threads = (cols <= 64) ? 64 : ((cols <= 128) ? 128 : 256);
    rmsnorm_kernel<<<rows, threads, 0, stream>>>(x, w, y, rows, cols);
}

// Fused AdaLN apply: out[r,c] = sigmoid(gain_pre[r,c]) * (A[r,c] * inv_rms(A[r])) + bias[r,c]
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

    float sum_sq = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = ar[c];
        sum_sq += v * v;
    }
    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;
    if (lane == 0) smem[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float val = (lane < nwarps) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem[0] = rsqrtf(val / static_cast<float>(cols) + kRmsNormEps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        orow[c] = sigmoidf_fast(gr[c]) * (ar[c] * inv_rms) + br[c];
    }
}

// ============================================================================
// TokenInitializer Pair & Geometry Embedding Kernels
// ============================================================================

// Z_init[i, j, c] = z_i[j, c] + z_j[i, c]
// NOTE: Exact match to encoders.py:188:
//   Z_init_II = to_z_init_i(S_I).unsqueeze(-3) + to_z_init_j(S_I).unsqueeze(-2)
__global__ inline void outer_sum_z_init_kernel(const float* __restrict__ zi_col,  // [I, Cz] -> indexed by j
                                               const float* __restrict__ zj_row,  // [I, Cz] -> indexed by i
                                               float* __restrict__ out,           // [I, I, Cz]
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

// P_LL[i, j, c] += pl[i, c] + pm[j, c]  (encoders.py:266: single_l.unsqueeze(-2) + single_m.unsqueeze(-3))
__global__ inline void add_outer_sum_pll_kernel(const float* __restrict__ pl_row,  // [L, 16] -> indexed by i
                                                const float* __restrict__ pm_col,  // [L, 16] -> indexed by j
                                                float* __restrict__ pll,           // [L, L, 16]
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

// P_LL[i, j, c] += z_proj[tok[i], tok[j], c]
__global__ inline void add_token_z_to_pll_kernel(const float* __restrict__ z_proj,  // [I, I, 16]
                                                 const int32_t* __restrict__ tok_idx,  // [L]
                                                 float* __restrict__ pll,           // [L, L, 16]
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

// RelativePositionEncodingWithIndexRemoval: builds [I, I, 141] one-hot features
__global__ inline void build_rpe_features_kernel(const int32_t* __restrict__ asym_id,
                                                 const int32_t* __restrict__ entity_id,
                                                 const int32_t* __restrict__ residue_index,
                                                 const int32_t* __restrict__ token_index,
                                                 const int32_t* __restrict__ sym_id,
                                                 const uint8_t* __restrict__ unidx_mask,
                                                 int has_cyclic,
                                                 int cyclic_asym_id,
                                                 int cyclic_length,
                                                 float* __restrict__ out,  // [I, I, 141]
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

// PositionPairDistEmbedder (embed_frame=False):
//   norm = max(||pos[i] - pos[j]||^2, 1e-6)
//   inv_dist = 1 / (1 + norm)
//   out[i, j, c] += valid ? (inv_dist * w_inv[c] + 1.0 * w_val[c]) : 0
__global__ inline void add_pos_pair_dist_embed_kernel(const float* __restrict__ pos,       // [N, 3]
                                                      const int32_t* __restrict__ uid,     // [N]
                                                      const uint8_t* __restrict__ extra_ok,// [N] or nullptr
                                                      const float* __restrict__ w_inv,     // [C]
                                                      const float* __restrict__ w_val,     // [C]
                                                      float* __restrict__ out,             // [N, N, C]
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
    // PyTorch: norm = torch.linalg.norm(D_LL, dim=-1)**2; clamp(min=1e-6)
    float dist = sqrtf(dx * dx + dy * dy + dz * dz);
    float norm2 = fmaxf(dist * dist, 1e-6f);
    float inv_dist = 1.0f / (1.0f + norm2);
    out[idx] += inv_dist * w_inv[c] + w_val[c];
}

// SinusoidalDistEmbed for motif_pos -> P_LL [L, L, 16]:
//   dist = ||pos[i] - pos[j]||
//   freq[f] = exp(-log(10000) * f / 32), f=0..31
//   sincos = [sin(dist*freq), cos(dist*freq)] (64)
//   out[i, j, c] = valid ? (sum_k W[c, k]*sincos[k] + W_val[c]) : 0
__global__ inline void sinusoidal_motif_dist_embed_kernel(const float* __restrict__ motif_pos,   // [L, 3]
                                                          const uint8_t* __restrict__ is_fixed,  // [L]
                                                          const float* __restrict__ w_proj,      // [16, 64]
                                                          const float* __restrict__ w_val,       // [16]
                                                          float* __restrict__ out,               // [L, L, 16]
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
        for (int k = 0; k < 64; ++k) {
            acc += wr[k] * sc[k];
        }
        dst[c] = acc;
    }
}

// Deterministic zero-atomicAdd pairwise_mean_pool using CSR:
//   pooled[ti, tj, c] = mean_{l1 in ti, l2 in tj} pll_proc[l1, l2, c]
__global__ inline void pairwise_mean_pool_csr_kernel(const float* __restrict__ pll_proc,      // [L, L, 16]
                                                     const int32_t* __restrict__ csr_offsets, // [I + 1]
                                                     const int32_t* __restrict__ csr_indices, // [L]
                                                     float* __restrict__ out,                 // [I, I, 16]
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

// Gather token features to atoms: out[l, c] = base[l, c] + tok_feat[tok_idx[l], c]
__global__ inline void add_gather_token_to_atom_kernel(const float* __restrict__ base,       // [L, C]
                                                       const float* __restrict__ tok_feat,   // [I, C]
                                                       const int32_t* __restrict__ tok_idx,  // [L]
                                                       float* __restrict__ out,              // [L, C]
                                                       int L, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * C;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C);
    int l = static_cast<int>(idx / C);
    int t = tok_idx[l];
    out[idx] = base[idx] + tok_feat[static_cast<size_t>(t) * C + c];
}

// Gather CA positions: ca_pos[b, i, 0..2] = pos[b, ca_idx[i], 0..2]
__global__ inline void gather_ca_coords_kernel(const float* __restrict__ pos,       // [B, L, 3]
                                               const int32_t* __restrict__ ca_idx,  // [I]
                                               float* __restrict__ ca_pos,          // [B, I, 3]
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

// Concat [Z_init_II(128), D_LL(65), D_II_self(65)] -> [B, I, I, 258] directly on the fly!
// Bucketizes R_L_uniform_ca (sigma=16) and optionally X_self_ca (sigma=1) inside one fused kernel.
__global__ inline void build_dte_z_concat_kernel(const float* __restrict__ z_init,       // [I, I, 128]
                                                 const float* __restrict__ r_unif_ca,    // [B, I, 3]
                                                 const float* __restrict__ x_self_ca,    // [B, I, 3] or nullptr
                                                 float* __restrict__ out,                // [B, I, I, 258]
                                                 int B, int I) {
    size_t bij = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * I * I;
    if (bij >= total) return;
    int j = static_cast<int>(bij % I);
    size_t bi = bij / I;
    int i = static_cast<int>(bi % I);
    int b = static_cast<int>(bi / I);

    constexpr int kOutDim = kCz + 2 * kDistoBins;  // 258
    float* dst = out + bij * kOutDim;
    const float* zs = z_init + (static_cast<size_t>(i) * I + j) * kCz;
    for (int c = 0; c < kCz; ++c) dst[c] = zs[c];
    for (int c = kCz; c < kOutDim; ++c) dst[c] = 0.0f;

    // Bin boundaries: linspace(min_dist/sigma, max_dist/sigma, 64) -> 65 bins via torch.bucketize (right=False: bins[k-1] < d <= bins[k])
    auto bucketize_65 = [](float dist, float sigma) -> int {
        float lo = 1.0f / sigma;
        float hi = 30.0f / sigma;
        // Exact match to torch.bucketize(d, torch.linspace(lo, hi, 64), right=False)
        // Find smallest idx in 0..64 such that d <= bins[idx] (where bins[k] = lo + k*(hi-lo)/63)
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

// ============================================================================
// Diffusion Time Embedding, Scaling, Scatter Mean & EDM Kernels
// ============================================================================
__global__ inline void fourier_time_embed_kernel(const float* __restrict__ t_scalar,   // [1] device scalar
                                                 const uint8_t* __restrict__ is_fixed, // [N]
                                                 const float* __restrict__ w,          // [256]
                                                 const float* __restrict__ b_vec,      // [256]
                                                 float* __restrict__ out,              // [B, N, 256]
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

// Mask out zero-time rows after process_n: dst[b, n, c] += (t_n > 0) ? src[b, n, c] : 0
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
    if (t_val > 0.0f) {
        dst[idx] += src[idx];
    }
}

__global__ inline void scale_positions_in_kernel(const float* __restrict__ x_noisy,   // [B, L, 3]
                                                 const float* __restrict__ t_scalar,  // [1]
                                                 const uint8_t* __restrict__ is_fixed,// [L]
                                                 float* __restrict__ r_uniform,       // [B, L, 3]
                                                 float* __restrict__ r_noisy,         // [B, L, 3]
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

__global__ inline void scale_positions_out_kernel(const float* __restrict__ r_update,  // [B, L, 3]
                                                  const float* __restrict__ x_noisy,   // [B, L, 3]
                                                  const float* __restrict__ t_scalar,  // [1]
                                                  const uint8_t* __restrict__ is_fixed,// [L]
                                                  float* __restrict__ x_out,           // [B, L, 3]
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

// Deterministic CSR scatter mean: out[b, t, c] = mean_{l in token t} in[b, l, c]
__global__ inline void scatter_mean_csr_kernel(const float* __restrict__ in_atoms,     // [B, L, C]
                                               const int32_t* __restrict__ csr_offsets,// [I + 1]
                                               const int32_t* __restrict__ csr_indices,// [L]
                                               float* __restrict__ out_toks,           // [B, I, C]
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
// Fused CSR Downcast & Split-Token Upcast GatedCrossAttention Kernels
// ============================================================================

// Downcast GCA attention (c_model = 128, n_head = 4, d_head = 32):
//   q_proj: [B, I, 128] (already q_norm'd)
//   k_proj: [B, L, 128] (already k_norm'd)
//   v_proj: [B, L, 128]
//   g_pre:  [B, I, 128] (pre-sigmoid)
//   out:    [B, I, 128] (gated attention output before to_out)
// 1 warp (32 threads = d_head) per (b, t, h). Zero padding!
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
    int lane = threadIdx.x;  // 0..31

    int a0 = csr_offsets[t];
    int a1 = csr_offsets[t + 1];
    int cnt = a1 - a0;
    size_t q_off = (static_cast<size_t>(b) * I + t) * 128 + h * 32 + lane;
    if (cnt <= 0) {
        out[q_off] = 0.0f;
        return;
    }

    constexpr float kScale = 0.17677669529663687f;  // 1 / sqrt(32)
    float qv = q_proj[q_off] * kScale;
    size_t kv_base = static_cast<size_t>(b) * L;

    // Pass 1: max logit
    float max_logit = -1e30f;
    for (int k = 0; k < cnt; ++k) {
        int l = csr_indices[a0 + k];
        float kv = k_proj[(kv_base + l) * 128 + h * 32 + lane];
        float dot = warp_reduce_sum(qv * kv);
        dot = __shfl_sync(0xffffffffu, dot, 0);
        if (dot > max_logit) max_logit = dot;
    }

    // Pass 2: sum exp & weighted V
    float sum_exp = 0.0f;
    float acc = 0.0f;
    for (int k = 0; k < cnt; ++k) {
        int l = csr_indices[a0 + k];
        size_t loff = (kv_base + l) * 128 + h * 32 + lane;
        float kv = k_proj[loff];
        float dot = warp_reduce_sum(qv * kv);
        dot = __shfl_sync(0xffffffffu, dot, 0);
        float w = expf(dot - max_logit);
        sum_exp += w;
        acc += w * v_proj[loff];
    }
    float gv = sigmoidf_fast(g_pre[q_off]);
    out[q_off] = (acc / sum_exp) * gv;
}

// Upcast GCA attention (n_split = 3, c_model = 128, n_head = 4, d_head = 32):
//   q_proj: [B, L, 128] (already q_norm'd)
//   k_proj: [B, I, 3, 128] (already k_norm'd)
//   v_proj: [B, I, 3, 128]
//   g_pre:  [B, L, 128] (pre-sigmoid)
//   out:    [B, L, 128]
// 1 warp (32 threads = d_head) per (b, l, h).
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
    int lane = threadIdx.x;  // 0..31

    int t = tok_idx[l];
    size_t q_off = (static_cast<size_t>(b) * L + l) * 128 + h * 32 + lane;
    constexpr float kScale = 0.17677669529663687f;  // 1 / sqrt(32)
    float qv = q_proj[q_off] * kScale;

    float logits[3];
    size_t kv_tok_base = (static_cast<size_t>(b) * I + t) * 3;
    #pragma unroll
    for (int s = 0; s < 3; ++s) {
        float kv = k_proj[(kv_tok_base + s) * 128 + h * 32 + lane];
        float dot = warp_reduce_sum(qv * kv);
        logits[s] = __shfl_sync(0xffffffffu, dot, 0);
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
// GPU Deterministic create_attention_indices (Zero O(L^2) VRAM, Graph-Safe!)
// ============================================================================

// Shared-memory 256-element bitonic sort on (dist, idx) ascending (lexicographic: smaller dist, tie by smaller idx)
__device__ __forceinline__ bool pair_less(float d1, int i1, float d2, int i2) {
    return (d1 < d2) || (d1 == d2 && i1 < i2);
}

__device__ inline void bitonic_sort_256_pairs(float* s_d, int* s_i, int tid) {
    // 128 threads sorting 256 elements (each thread handles 2 elements per stage)
    for (int k = 2; k <= 256; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            // Map tid in 0..127 to pair (a, b) with b = a ^ j, a < b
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
    // 128 threads, only first 64 active per compare-exchange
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

// Trivial identity indices when N <= k_max
__global__ inline void fill_identity_indices_kernel(int32_t* __restrict__ indices,
                                                    int B, int N) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * N * N;
    if (idx < total) {
        indices[idx] = static_cast<int32_t>(idx % N);
    }
}

// Regular sparse attention indices (n_chains <= 3, exact match to get_sparse_attention_indices):
//   forced_mask: [N, N] uint8 (precomputed build_index_mask)
//   coords:      [B, N, 3]
//   out_indices: [B, N, K] sorted ascending (K <= 128)
// 1 block of 128 threads per (b, i).
__global__ inline void sparse_attn_indices_regular_kernel(const float* __restrict__ coords,
                                                          const uint8_t* __restrict__ forced_mask,
                                                          int32_t* __restrict__ out_indices,
                                                          int B, int N, int K) {
    int bi = blockIdx.x;
    if (bi >= B * N) return;
    int i = bi % N;
    int b = bi / N;
    int tid = threadIdx.x;  // 0..127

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

    // Pad unused slots above K with INT_MAX before final sort by index
    if (tid >= K) s_i[tid] = 0x7fffffff;
    __syncthreads();
    bitonic_sort_128_ints(s_i, tid);

    if (tid < K) {
        out_indices[(static_cast<size_t>(b) * N + i) * K + tid] = s_i[tid];
    }
}

// Multi-chain sparse attention indices (n_chains > 3, exact match to get_sparse_attention_indices_with_inter_chain):
// Reserves k_inter = max(32, K/4) inter-chain keys (< 12A, interleaved by per-chain rank) + k_intra = K - k_inter.
// 1 block of 128 threads per (b, i).
__global__ inline void sparse_attn_indices_interchain_kernel(const float* __restrict__ coords,
                                                             const int32_t* __restrict__ tok_idx,
                                                             const int32_t* __restrict__ chain_id,
                                                             const uint8_t* __restrict__ base_mask,  // [N, N]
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

    // Pass 1: find top k_inter inter-chain neighbors within 12A (by distance; deterministic tie-break)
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

    // Pass 2: intra-chain / local / fallback (excluding filled reserved)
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

// ============================================================================
// LocalAttentionPairBias Kernels (Atom Sparse K=128 & Token Local/Full)
// ============================================================================

// Atom-level sparse pair-bias attention (c_a = 128, H = 4, d = 32, c_pair = 16, K <= 128)
// Fuses pair bias projection P_LL[i, j, 0..15] @ W_b[h, 0..15]^T on-the-fly -> ZERO [L, L, 4] memory!
// 1 warp (32 threads) per (b, i, h).
__global__ inline void atom_sparse_pairbias_attn_kernel(const float* __restrict__ q,       // [B, L, 128]
                                                        const float* __restrict__ k_mat,   // [B, L, 128]
                                                        const float* __restrict__ v_mat,   // [B, L, 128]
                                                        const float* __restrict__ g_pre,   // [B, L, 128]
                                                        const float* __restrict__ pll,     // [L, L, 16]
                                                        const float* __restrict__ w_b,     // [4, 16]
                                                        const int32_t* __restrict__ indices,// [B, L, K]
                                                        float* __restrict__ out,           // [B, L, 128]
                                                        int B, int L, int K) {
    int blh = blockIdx.x;
    if (blh >= B * L * 4) return;
    int h = blh & 3;
    int bl = blh >> 2;
    int i = bl % L;
    int b = bl / L;
    int lane = threadIdx.x;  // 0..31

    __shared__ float s_logits[128];

    constexpr float kScale = 0.17677669529663687f;  // 1 / sqrt(32)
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
        float dot = warp_reduce_sum(qv * kv);
        float pb_part = (lane < 16) ? (pll[(pll_row + j) * 16 + lane] * wb_val) : 0.0f;
        float pb = warp_reduce_sum(pb_part);
        float logit = __shfl_sync(0xffffffffu, dot + pb, 0);
        if (lane == 0) s_logits[k] = logit;
        if (logit > max_logit) max_logit = logit;
    }
    __syncwarp();

    float sum_exp = 0.0f;
    for (int k = lane; k < K; k += 32) {
        float e = expf(s_logits[k] - max_logit);
        s_logits[k] = e;
        sum_exp += e;
    }
    sum_exp = warp_reduce_sum(sum_exp);
    float inv_sum = 1.0f / __shfl_sync(0xffffffffu, sum_exp, 0);
    __syncwarp();

    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        int j = idx_row[k];
        float w = s_logits[k] * inv_sum;
        acc += w * v_mat[(b_off + j) * 128 + h * 32 + lane];
    }
    out[qi_off] = acc * sigmoidf_fast(g_pre[qi_off]);
}

// Token-level LocalTokenTransformer pair-bias attention (c_a = 768, H = 16, d = 48, K <= 128)
// Uses pre-projected bias B_IIH [B, I, I, 16] and selected indices [B, I, K].
// 1 warp (32 threads) per (b, i, h): lanes 0..31 hold dims 0..31, lanes 0..15 also hold dims 32..47!
__global__ inline void token_local_pairbias_attn_kernel(const float* __restrict__ q,       // [B, I, 768]
                                                        const float* __restrict__ k_mat,   // [B, I, 768]
                                                        const float* __restrict__ v_mat,   // [B, I, 768]
                                                        const float* __restrict__ g_pre,   // [B, I, 768]
                                                        const float* __restrict__ b_iih,   // [B, I, I, 16]
                                                        const int32_t* __restrict__ indices,// [B, I, K]
                                                        float* __restrict__ out,           // [B, I, 768]
                                                        int B, int I, int K) {
    int bih = blockIdx.x;
    if (bih >= B * I * 16) return;
    int h = bih & 15;
    int bi = bih >> 4;
    int i = bi % I;
    int b = bi / I;
    int lane = threadIdx.x;  // 0..31

    __shared__ float s_logits[128];

    constexpr float kScale = 0.14433756729740643f;  // 1 / sqrt(48)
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
        float dot = warp_reduce_sum(prod);
        float bias = b_iih[(b_row + j) * 16 + h];
        float logit = __shfl_sync(0xffffffffu, dot, 0) + bias;
        if (lane == 0) s_logits[k] = logit;
        if (logit > max_logit) max_logit = logit;
    }
    __syncwarp();

    float sum_exp = 0.0f;
    for (int k = lane; k < K; k += 32) {
        float e = expf(s_logits[k] - max_logit);
        s_logits[k] = e;
        sum_exp += e;
    }
    sum_exp = warp_reduce_sum(sum_exp);
    float inv_sum = 1.0f / __shfl_sync(0xffffffffu, sum_exp, 0);
    __syncwarp();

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

// ============================================================================
// PairformerBlock AttentionPairBiasPairformerDeepspeed (c_a=384, H=16, d=24)
// Exact two-pass dense attention over j = 0..I-1 (zero shared-memory limit on I!)
// ============================================================================
__global__ inline void pairformer_attn_kernel(const float* __restrict__ q,      // [B, I, 384]
                                              const float* __restrict__ k_mat,  // [B, I, 384]
                                              const float* __restrict__ v_mat,  // [B, I, 384]
                                              const float* __restrict__ g_pre,  // [B, I, 384]
                                              const float* __restrict__ b_iih,  // [B, I, I, 16]
                                              float* __restrict__ out,          // [B, I, 384]
                                              int B, int I) {
    int bih = blockIdx.x;
    if (bih >= B * I * 16) return;
    int h = bih & 15;
    int bi = bih >> 4;
    int i = bi % I;
    int b = bi / I;
    int lane = threadIdx.x;  // 0..31 (active lanes 0..23)

    constexpr float kScale = 0.20412414523193154f;  // 1 / sqrt(24)
    size_t b_off = static_cast<size_t>(b) * I;
    size_t q_base = (b_off + i) * 384 + h * 24;
    float qv = (lane < 24) ? (q[q_base + lane] * kScale) : 0.0f;
    size_t b_row = (static_cast<size_t>(b) * I + i) * I;

    // Pass 1: max logit
    float max_logit = -1e30f;
    for (int j = 0; j < I; ++j) {
        size_t k_base = (b_off + j) * 384 + h * 24;
        float kv = (lane < 24) ? k_mat[k_base + lane] : 0.0f;
        float dot = warp_reduce_sum(qv * kv);
        float logit = __shfl_sync(0xffffffffu, dot, 0) + b_iih[(b_row + j) * 16 + h];
        if (logit > max_logit) max_logit = logit;
    }

    // Pass 2: sum exp & weighted V
    float sum_exp = 0.0f;
    float acc = 0.0f;
    for (int j = 0; j < I; ++j) {
        size_t k_base = (b_off + j) * 384 + h * 24;
        float kv = (lane < 24) ? k_mat[k_base + lane] : 0.0f;
        float dot = warp_reduce_sum(qv * kv);
        float logit = __shfl_sync(0xffffffffu, dot, 0) + b_iih[(b_row + j) * 16 + h];
        float w = expf(logit - max_logit);
        sum_exp += w;
        if (lane < 24) acc += w * v_mat[k_base + lane];
    }

    if (lane < 24) {
        out[q_base + lane] = (acc / sum_exp) * sigmoidf_fast(g_pre[q_base + lane]);
    }
}

// ============================================================================
// Sequence Head Argmax Decode (with valid_out_mask)
// ============================================================================
__global__ inline void decode_sequence_head_kernel(const float* __restrict__ logits,      // [B, I, 32]
                                                   const float* __restrict__ valid_mask,  // [32]
                                                   int32_t* __restrict__ out_indices,     // [B, I]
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

// ============================================================================
// EDM Sampler + Philox4x32-10 RNG + CFG + Symmetry Kernels
// ============================================================================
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
    __sincosf(kTwoPi * b, &s, &c);
    return make_float2(r * c, r * s);
}

__global__ inline void rfd3_init_x_kernel(const float* __restrict__ base_coords,   // [L, 3]
                                          const uint8_t* __restrict__ is_fixed,    // [L]
                                          float* __restrict__ x_out,               // [B, L, 3]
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

// EDM update (with optional CFG):
//   delta_L = (X_noisy - X_denoised) / t_hat
//   if use_cfg: delta_L = delta_L + (cfg_scale - 1) * (delta_L - delta_L_ref)  (for l < L_ref; delta_ref=0 for l >= L_ref)
//   X_cur = X_noisy + step_scale * (c_t - t_hat) * delta_L
__global__ inline void rfd3_edm_update_kernel(const float* __restrict__ x_noisy,
                                              const float* __restrict__ x_denoised,
                                              const float* __restrict__ x_denoised_ref, // nullptr if no CFG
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

// Strip first L_ref atoms from [B, L, 3] -> [B, L_ref, 3]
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

// Point-group symmetry enforcement (exact match to apply_symmetry_to_xyz_atomwise)
// Pre-mapped on host: for each non-fixed atom l, asu_src_atom[l] is the matching ASU atom index,
// and sym_transform_id[l] indexes R[t, 9], T[t, 3].
__global__ inline void apply_symmetry_com_and_transform_kernel(
    float* __restrict__ x,                        // [B, L, 3]
    float* __restrict__ x_tmp,                    // [B, L, 3]
    const int32_t* __restrict__ asu_src_atom,     // [L] (-1 if fixed)
    const int32_t* __restrict__ sym_transform_id, // [L] (-1 if fixed)
    const float* __restrict__ transforms_R,       // [n_sym, 9]
    const float* __restrict__ transforms_t,       // [n_sym, 3]
    int B, int L, int do_com_center) {
    int b = blockIdx.x;
    if (b >= B) return;
    float* xb = x + static_cast<size_t>(b) * L * 3;
    float* tb = x_tmp + static_cast<size_t>(b) * L * 3;

    // 1. Optional COM subtraction over non-fixed atoms
    __shared__ float s_com[3];
    if (do_com_center) {
        float sx = 0.0f, sy = 0.0f, sz = 0.0f;
        int cnt = 0;
        for (int l = threadIdx.x; l < L; l += blockDim.x) {
            if (asu_src_atom[l] >= 0) {
                sx += xb[l * 3 + 0];
                sy += xb[l * 3 + 1];
                sz += xb[l * 3 + 2];
                ++cnt;
            }
        }
        __shared__ float smx[32], smy[32], smz[32];
        __shared__ int smc[32];
        int lane = threadIdx.x & 31;
        int wid = threadIdx.x >> 5;
        int nwarps = blockDim.x >> 5;
        sx = warp_reduce_sum(sx);
        sy = warp_reduce_sum(sy);
        sz = warp_reduce_sum(sz);
        for (int off = 16; off > 0; off >>= 1) cnt += __shfl_down_sync(0xffffffffu, cnt, off);
        if (lane == 0) { smx[wid] = sx; smy[wid] = sy; smz[wid] = sz; smc[wid] = cnt; }
        __syncthreads();
        if (threadIdx.x == 0) {
            float mx = 0.0f, my = 0.0f, mz = 0.0f;
            int mc = 0;
            for (int w = 0; w < nwarps; ++w) { mx += smx[w]; my += smy[w]; mz += smz[w]; mc += smc[w]; }
            float inv = (mc > 0) ? (1.0f / static_cast<float>(mc)) : 0.0f;
            s_com[0] = mx * inv; s_com[1] = my * inv; s_com[2] = mz * inv;
        }
        __syncthreads();
        for (int l = threadIdx.x; l < L; l += blockDim.x) {
            if (asu_src_atom[l] >= 0) {
                tb[l * 3 + 0] = xb[l * 3 + 0] - s_com[0];
                tb[l * 3 + 1] = xb[l * 3 + 1] - s_com[1];
                tb[l * 3 + 2] = xb[l * 3 + 2] - s_com[2];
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

    // 2. Transform ASU atoms to every symmetry subunit: y = asu @ R + t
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
