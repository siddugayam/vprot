#pragma once
// Native AMD ROCm / HIP RoseTTAFold2 / RFdiffusion / RFantibody core operations.
// Wavefront-size-agnostic (CDNA wave64 & RDNA wave32), strict IEEE FP32 --exact,
// and FP16 (gfx908) / BF16 (gfx90a/gfx942) rocBLAS Matrix-Core --fast.

#include "cuda_utils.cuh"
#include "fused_transition.cuh"
#include "fused_trimul.cuh"
#include "rocblas_ops.hpp"
#include "tc_ops.cuh"
#include "wave_ops.hpp"
#include "se3.cuh"

// Avoid ROCm stream-ordered allocator (hipMallocAsync/hipFreeAsync) quirks on gfx908 (MI100).
template <typename T>
inline hipError_t vprot_rf_malloc_async(T** ptr, size_t bytes, hipStream_t /*stream*/) {
    return hipMalloc(reinterpret_cast<void**>(ptr), bytes);
}
inline hipError_t vprot_rf_free_async(void* ptr, hipStream_t stream) {
    if (!ptr) return hipSuccess;
    hipError_t serr = hipStreamSynchronize(stream);
    hipError_t ferr = hipFree(ptr);
    return (serr != hipSuccess) ? serr : ferr;
}
#ifndef cudaMallocAsync
#define cudaMallocAsync vprot_rf_malloc_async
#endif
#ifndef cudaFreeAsync
#define cudaFreeAsync vprot_rf_free_async
#endif

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace vprot {
namespace rfantibody {

constexpr float kRfLnEps = 1e-5f;

inline size_t rf_wave_grid_blocks(size_t num_rows, int threads_per_block) {
    int ws = rocm_arch_info().warp_size;
    int warps_per_blk = std::max(1, threads_per_block / ws);
    return (num_rows + static_cast<size_t>(warps_per_blk) - 1) / static_cast<size_t>(warps_per_blk);
}

// ============================================================================
// Basic elementwise, linear, activation & normalization helpers
// ============================================================================

__global__ inline void add_bias_relu_kernel(float* __restrict__ x,
                                            const float* __restrict__ bias,
                                            size_t rows, int cols) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < rows * static_cast<size_t>(cols)) {
        float v = x[idx] + (bias ? bias[idx % cols] : 0.0f);
        x[idx] = v > 0.0f ? v : 0.0f;
    }
}

__global__ inline void add_bias_sigmoid_kernel(float* __restrict__ x,
                                               const float* __restrict__ bias,
                                               size_t rows, int cols) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < rows * static_cast<size_t>(cols)) {
        float v = x[idx] + (bias ? bias[idx % cols] : 0.0f);
        x[idx] = 1.0f / (1.0f + expf(-v));
    }
}

__global__ inline void mul_inplace_kernel(float* __restrict__ a,
                                          const float* __restrict__ b,
                                          size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) a[idx] *= b[idx];
}

__global__ inline void add_inplace_kernel(float* __restrict__ a,
                                          const float* __restrict__ b,
                                          size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) a[idx] += b[idx];
}

__global__ inline void add_gated_inplace_kernel(float* __restrict__ dst,
                                                const float* __restrict__ gate,
                                                const float* __restrict__ val,
                                                size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] += gate[idx] * val[idx];
}

__global__ inline void mul_scale_kernel(float* __restrict__ a, float s, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) a[idx] *= s;
}

__global__ inline void relu_inplace_kernel(float* __restrict__ x, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n && x[idx] < 0.0f) x[idx] = 0.0f;
}

__global__ inline void add_arrays_kernel(const float* __restrict__ a,
                                         const float* __restrict__ b,
                                         float* __restrict__ out,
                                         size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = a[idx] + b[idx];
}

inline void linear_f32(cublasHandle_t cublas, cudaStream_t stream,
                       const float* x, const float* w, const float* b,
                       float* y, int M, int N, int K,
                       bool with_relu = false, bool with_sigmoid = false) {
    gemm_nn_t_f32(cublas, M, N, K, x, K, w, K, y, N);
    size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
    size_t blocks = (total + 255) / 256;
    if (with_relu) {
        add_bias_relu_kernel<<<blocks, 256, 0, stream>>>(y, b, static_cast<size_t>(M), N);
    } else if (with_sigmoid) {
        add_bias_sigmoid_kernel<<<blocks, 256, 0, stream>>>(y, b, static_cast<size_t>(M), N);
    } else if (b != nullptr) {
        add_bias_f32_tc_kernel<<<blocks, 256, 0, stream>>>(y, b, static_cast<size_t>(M), N);
    }
}

inline void linear_opt_bf16(cublasHandle_t cublas, cudaStream_t stream,
                            const float* x, const float* w, const float* b,
                            float* y, int M, int N, int K,
                            DeviceArena& scratch, const BF16Shadow* bf16,
                            bool with_relu = false, bool with_sigmoid = false,
                            float beta = 0.0f) {
    if (!bf16 || !bf16->active()) {
        if (beta == 0.0f) {
            linear_f32(cublas, stream, x, w, b, y, M, N, K, with_relu, with_sigmoid);
        } else {
            gemm_nn_t_f32(cublas, M, N, K, x, K, w, K, y, N, 1.0f, beta);
            if (b != nullptr) {
                size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
                add_bias_f32_tc_kernel<<<(total + 255) / 256, 256, 0, stream>>>(y, b, static_cast<size_t>(M), N);
            }
        }
        return;
    }
    ArenaScope sc(scratch);
    size_t n_in = static_cast<size_t>(M) * static_cast<size_t>(K);
    __hip_bfloat16* x_b = scratch.alloc<__hip_bfloat16>(n_in);
    launch_cast_f32_to_bf16(x, x_b, n_in, stream);
    gemm_bf16_nn_t_f32out(cublas, M, N, K, x_b, bf16->map(w), y, 1.0f, beta);
    size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
    size_t blocks = (total + 255) / 256;
    if (with_relu) {
        add_bias_relu_kernel<<<blocks, 256, 0, stream>>>(y, b, static_cast<size_t>(M), N);
    } else if (with_sigmoid) {
        add_bias_sigmoid_kernel<<<blocks, 256, 0, stream>>>(y, b, static_cast<size_t>(M), N);
    } else if (b != nullptr) {
        add_bias_f32_tc_kernel<<<blocks, 256, 0, stream>>>(y, b, static_cast<size_t>(M), N);
    }
}

struct FFNWeights {
    const float *norm_w, *norm_b;
    const float *l1_w, *l1_b;
    const float *l2_w, *l2_b;
};

inline void run_ffn_add_f32(cublasHandle_t cublas, cudaStream_t stream,
                            float* x_inout, const FFNWeights& w,
                            int rows, int D, int D_ff,
                            float* scratch_norm, float* scratch_ff, float* scratch_out,
                            const BF16Shadow* bf16 = nullptr) {
    if (bf16 && bf16->active() && D_ff <= 2 * D) {
        __hip_bfloat16* norm_b = reinterpret_cast<__hip_bfloat16*>(scratch_norm);
        __hip_bfloat16* ff_bf16 = reinterpret_cast<__hip_bfloat16*>(scratch_out);
        launch_layernorm_to_bf16(x_inout, w.norm_w, w.norm_b, norm_b, rows, D, kRfLnEps, stream);
        linear_bf16_f32out(cublas, stream, norm_b, bf16->map(w.l1_w), nullptr, scratch_ff, rows, D_ff, D);
        size_t tot_ff = static_cast<size_t>(rows) * static_cast<size_t>(D_ff);
        add_bias_relu_to_bf16_kernel<<<(tot_ff + 255) / 256, 256, 0, stream>>>(
            scratch_ff, w.l1_b, ff_bf16, static_cast<size_t>(rows), D_ff);
        linear_bf16_f32out(cublas, stream, ff_bf16, bf16->map(w.l2_w), w.l2_b, x_inout, rows, D, D_ff, /*beta=*/1.0f);
        return;
    }
    launch_layernorm_f32(x_inout, w.norm_w, w.norm_b, scratch_norm, rows, D, kRfLnEps, stream);
    linear_f32(cublas, stream, scratch_norm, w.l1_w, w.l1_b, scratch_ff, rows, D_ff, D, true, false);
    linear_f32(cublas, stream, scratch_ff, w.l2_w, w.l2_b, scratch_out, rows, D, D_ff, false, false);
    int n = rows * D;
    add_inplace_kernel<<<(n + 255) / 256, 256, 0, stream>>>(x_inout, scratch_out, n);
}

inline void run_ffn_add_arena(cublasHandle_t cublas, cudaStream_t stream,
                              float* x_inout, const FFNWeights& w,
                              int rows, int D, int D_ff,
                              DeviceArena& scratch,
                              const BF16Shadow* bf16 = nullptr,
                              const FusedTransitionCache* trans_cache = nullptr) {
    if (bf16 && bf16->active() && trans_cache) {
        if (const FusedTransitionPacked* pw = trans_cache->find(w.l1_w)) {
            launch_fused_transition_resadd(cublas, stream, x_inout, w.norm_w, w.norm_b,
                                           *pw, static_cast<size_t>(rows), kRfLnEps, scratch);
            return;
        }
    }
    ArenaScope sc(scratch);
    if (bf16 && bf16->active()) {
        __hip_bfloat16* norm_b = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(rows) * D);
        float* ff_f32 = scratch.alloc<float>(static_cast<size_t>(rows) * D_ff);
        __hip_bfloat16* ff_b = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(rows) * D_ff);
        launch_layernorm_to_bf16(x_inout, w.norm_w, w.norm_b, norm_b, rows, D, kRfLnEps, stream);
        linear_bf16_f32out(cublas, stream, norm_b, bf16->map(w.l1_w), nullptr, ff_f32, rows, D_ff, D);
        size_t tot_ff = static_cast<size_t>(rows) * static_cast<size_t>(D_ff);
        add_bias_relu_to_bf16_kernel<<<(tot_ff + 255) / 256, 256, 0, stream>>>(
            ff_f32, w.l1_b, ff_b, static_cast<size_t>(rows), D_ff);
        linear_bf16_f32out(cublas, stream, ff_b, bf16->map(w.l2_w), w.l2_b, x_inout, rows, D, D_ff, /*beta=*/1.0f);
        return;
    }
    float* sn = scratch.alloc<float>(static_cast<size_t>(rows) * D);
    float* sff = scratch.alloc<float>(static_cast<size_t>(rows) * D_ff);
    float* sout = scratch.alloc<float>(static_cast<size_t>(rows) * D);
    run_ffn_add_f32(cublas, stream, x_inout, w, rows, D, D_ff, sn, sff, sout, nullptr);
}

// ============================================================================
// Geometry, RBF & Positional Encodings
// ============================================================================

__global__ inline void rf_get_cb_kernel(const float* __restrict__ xyz,
                                        float* __restrict__ cb,
                                        int L, int stride_atoms) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= L) return;
    const float* base = xyz + static_cast<size_t>(i) * stride_atoms * 3;
    float nx = base[0], ny = base[1], nz = base[2];
    float cax = base[3], cay = base[4], caz = base[5];
    float cx = base[6], cy = base[7], cz = base[8];
    float bx = cax - nx, by = cay - ny, bz = caz - nz;
    float cxv = cx - cax, cyv = cy - cay, czv = cz - caz;
    float ax = by * czv - bz * cyv;
    float ay = bz * cxv - bx * czv;
    float az = bx * cyv - by * cxv;
    cb[i * 3 + 0] = -0.58273431f * ax + 0.56802827f * bx - 0.54067466f * cxv + cax;
    cb[i * 3 + 1] = -0.58273431f * ay + 0.56802827f * by - 0.54067466f * cyv + cay;
    cb[i * 3 + 2] = -0.58273431f * az + 0.56802827f * bz - 0.54067466f * czv + caz;
}

__global__ inline void pairwise_rbf_kernel(
    const float* __restrict__ xyz,
    const float* __restrict__ mask_2d,
    const int32_t* __restrict__ idx,
    const float* __restrict__ pos_emb,
    float* __restrict__ out,
    int L, int atom_stride, int atom_offset,
    int D_count, float D_min, float D_max, float D_sigma) {
    int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair_idx >= L * L) return;
    int i = pair_idx / L;
    int j = pair_idx % L;

    const float* pi = xyz + (static_cast<size_t>(i) * atom_stride + atom_offset) * 3;
    const float* pj = xyz + (static_cast<size_t>(j) * atom_stride + atom_offset) * 3;
    float dx = pi[0] - pj[0];
    float dy = pi[1] - pj[1];
    float dz = pi[2] - pj[2];
    float d = (i == j) ? 0.0f : sqrtf(dx * dx + dy * dy + dz * dz);

    float m = mask_2d ? mask_2d[pair_idx] : 1.0f;
    float step = (D_count > 1) ? (D_max - D_min) / static_cast<float>(D_count - 1) : 0.0f;
    float inv_sigma = 1.0f / D_sigma;

    int bin = 0;
    if (pos_emb && idx) {
        int sep = idx[j] - idx[i];
        bin = min(max(sep + 32, 0), 64);
    }

    float* dst = out + static_cast<size_t>(pair_idx) * D_count;
    for (int k = 0; k < D_count; ++k) {
        float mu = D_min + step * static_cast<float>(k);
        float z = (d - mu) * inv_sigma;
        float val = m * expf(-z * z);
        if (pos_emb) val += pos_emb[bin * D_count + k];
        dst[k] = val;
    }
}

__global__ inline void pairwise_rbf_seqsep_kernel(
    const float* __restrict__ xyz,
    const int32_t* __restrict__ idx,
    float* __restrict__ out,
    int L, int atom_stride, int atom_offset,
    int D_count, float D_min, float D_max, float D_sigma) {
    int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair_idx >= L * L) return;
    int i = pair_idx / L;
    int j = pair_idx % L;

    const float* pi = xyz + (static_cast<size_t>(i) * atom_stride + atom_offset) * 3;
    const float* pj = xyz + (static_cast<size_t>(j) * atom_stride + atom_offset) * 3;
    float dx = pi[0] - pj[0];
    float dy = pi[1] - pj[1];
    float dz = pi[2] - pj[2];
    float d = (i == j) ? 0.0f : sqrtf(dx * dx + dy * dy + dz * dz);

    float step = (D_count > 1) ? (D_max - D_min) / static_cast<float>(D_count - 1) : 0.0f;
    float inv_sigma = 1.0f / D_sigma;

    float* dst = out + static_cast<size_t>(pair_idx) * (D_count + 1);
    for (int k = 0; k < D_count; ++k) {
        float mu = D_min + step * static_cast<float>(k);
        float z = (d - mu) * inv_sigma;
        dst[k] = expf(-z * z);
    }
    int sep = idx[j] - idx[i];
    float s = 0.0f;
    if (sep == 1) s = 1.0f;
    else if (sep == -1) s = -1.0f;
    dst[D_count] = s;
}

__global__ inline void apply_rigid_bb_kernel(const float* __restrict__ R,
                                             const float* __restrict__ T,
                                             const float* __restrict__ xyz_in,
                                             float* __restrict__ xyz_out,
                                             int L) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= L) return;
    const float* Ri = R + i * 9;
    const float* Ti = T + i * 3;
    const float* xi = xyz_in + i * 9;
    float* xo = xyz_out + i * 9;
    #pragma unroll
    for (int a = 0; a < 3; ++a) {
        float x = xi[a * 3 + 0], y = xi[a * 3 + 1], z = xi[a * 3 + 2];
        xo[a * 3 + 0] = Ri[0] * x + Ri[1] * y + Ri[2] * z + Ti[0];
        xo[a * 3 + 1] = Ri[3] * x + Ri[4] * y + Ri[5] * z + Ti[1];
        xo[a * 3 + 2] = Ri[6] * x + Ri[7] * y + Ri[8] * z + Ti[2];
    }
}

__global__ inline void update_rigid_from_se3_kernel(
    const float* __restrict__ shift_l1,
    const uint8_t* __restrict__ motif_mask,
    float* __restrict__ R_inout,
    float* __restrict__ T_inout,
    int L, float trans_scale, float rot_scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= L) return;
    if (motif_mask && motif_mask[i]) return;

    const float* s = shift_l1 + i * 6;
    float tx = s[0] * trans_scale;
    float ty = s[1] * trans_scale;
    float tz = s[2] * trans_scale;
    float rx = s[3] * rot_scale;
    float ry = s[4] * rot_scale;
    float rz = s[5] * rot_scale;

    float inv_norm = rsqrtf(1.0f + rx * rx + ry * ry + rz * rz);
    float qa = inv_norm;
    float qb = rx * inv_norm;
    float qc = ry * inv_norm;
    float qd = rz * inv_norm;

    float dR[9];
    dR[0] = qa * qa + qb * qb - qc * qc - qd * qd;
    dR[1] = 2.0f * (qb * qc - qa * qd);
    dR[2] = 2.0f * (qb * qd + qa * qc);
    dR[3] = 2.0f * (qb * qc + qa * qd);
    dR[4] = qa * qa - qb * qb + qc * qc - qd * qd;
    dR[5] = 2.0f * (qc * qd - qa * qb);
    dR[6] = 2.0f * (qb * qd - qa * qc);
    dR[7] = 2.0f * (qc * qd + qa * qb);
    dR[8] = qa * qa - qb * qb - qc * qc + qd * qd;

    float* Ri = R_inout + i * 9;
    float oldR[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) oldR[k] = Ri[k];

    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            Ri[r * 3 + c] = dR[r * 3 + 0] * oldR[0 * 3 + c]
                          + dR[r * 3 + 1] * oldR[1 * 3 + c]
                          + dR[r * 3 + 2] * oldR[2 * 3 + c];
        }
    }

    float* Ti = T_inout + i * 3;
    Ti[0] += tx;
    Ti[1] += ty;
    Ti[2] += tz;
}

// ============================================================================
// Attention & Triangle Kernels (strict FP32)
// ============================================================================

__global__ inline void softmax_rows_f32_kernel(float* __restrict__ x, int rows, int N) {
    int r = blockIdx.x;
    if (r >= rows) return;
    float* xr = x + static_cast<size_t>(r) * N;
    extern __shared__ float smem[];

    float lmax = -FLT_MAX;
    for (int i = threadIdx.x; i < N; i += blockDim.x) lmax = fmaxf(lmax, xr[i]);
    smem[threadIdx.x] = lmax;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] = fmaxf(smem[threadIdx.x], smem[threadIdx.x + s]);
        __syncthreads();
    }
    float gmax = smem[0];
    __syncthreads();

    float lsum = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float e = expf(xr[i] - gmax);
        xr[i] = e;
        lsum += e;
    }
    smem[threadIdx.x] = lsum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    float inv_sum = 1.0f / smem[0];
    for (int i = threadIdx.x; i < N; i += blockDim.x) xr[i] *= inv_sum;
}

inline void launch_softmax_rows_f32(float* x, int rows, int N, cudaStream_t stream) {
    int threads = 128;
    while (threads < N && threads < 512) threads <<= 1;
    softmax_rows_f32_kernel<<<rows, threads, threads * sizeof(float), stream>>>(x, rows, N);
}

__global__ inline void transpose_pair_ij_kernel(const float* __restrict__ src,
                                                float* __restrict__ dst,
                                                int L, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = L * L * C;
    if (idx >= total) return;
    int c = idx % C;
    int p = idx / C;
    int i = p / L;
    int j = p % L;
    dst[(static_cast<size_t>(j) * L + i) * C + c] = src[idx];
}

__global__ inline void add_bias_to_hll_kernel(float* __restrict__ attn_hll,
                                              const float* __restrict__ bias_llh,
                                              int L, int H) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = H * L * L;
    if (idx >= total) return;
    int j = idx % L;
    int hi = idx / L;
    int i = hi % L;
    int h = hi / L;
    attn_hll[idx] += bias_llh[(static_cast<size_t>(i) * L + j) * H + h];
}

__global__ inline void permute_lhd_to_hld_kernel(const float* __restrict__ src,
                                                 float* __restrict__ dst,
                                                 int L, int H, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = L * H * D;
    if (idx >= total) return;
    int d = idx % D;
    int lh = idx / D;
    int h = lh % H;
    int l = lh / H;
    dst[(h * L + l) * D + d] = src[idx];
}

__global__ inline void permute_hld_to_lhd_gated_kernel(const float* __restrict__ src_hld,
                                                       const float* __restrict__ gate_lhd,
                                                       float* __restrict__ dst_lhd,
                                                       int L, int H, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = L * H * D;
    if (idx >= total) return;
    int d = idx % D;
    int lh = idx / D;
    int h = lh % H;
    int l = lh / H;
    dst_lhd[idx] = src_hld[(h * L + l) * D + d] * gate_lhd[idx];
}

__global__ inline void permute_nlhd_to_hlnd_kernel(const float* __restrict__ src,
                                                   float* __restrict__ dst,
                                                   int N, int L, int H, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * L * H * D;
    if (idx >= total) return;
    int d = idx % D;
    int rem = idx / D;
    int h = rem % H;
    rem /= H;
    int l = rem % L;
    int n = rem / L;
    dst[(((static_cast<size_t>(h) * L + l) * N + n) * D) + d] = src[idx];
}

__global__ inline void permute_nlhd_to_hnld_kernel(const float* __restrict__ src,
                                                   float* __restrict__ dst,
                                                   int N, int L, int H, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * L * H * D;
    if (idx >= total) return;
    int d = idx % D;
    int rem = idx / D;
    int h = rem % H;
    rem /= H;
    int l = rem % L;
    int n = rem / L;
    dst[(((static_cast<size_t>(h) * N + n) * L + l) * D) + d] = src[idx];
}

__global__ inline void permute_hnld_to_nlhd_gated_kernel(const float* __restrict__ src,
                                                         const float* __restrict__ gate,
                                                         float* __restrict__ dst,
                                                         int N, int L, int H, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * L * H * D;
    if (idx >= total) return;
    int d = idx % D;
    int rem = idx / D;
    int h = rem % H;
    rem /= H;
    int l = rem % L;
    int n = rem / L;
    dst[idx] = src[(((static_cast<size_t>(h) * N + n) * L + l) * D) + d] * gate[idx];
}

__global__ inline void permute_hnld_to_lnhd_gated_kernel(const float* __restrict__ src,
                                                         const float* __restrict__ gate,
                                                         float* __restrict__ dst,
                                                         int N, int L, int H, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = L * N * H * D;
    if (idx >= total) return;
    int d = idx % D;
    int rem = idx / D;
    int h = rem % H;
    rem /= H;
    int n = rem % N;
    int l = rem / N;
    dst[idx] = src[(((static_cast<size_t>(h) * N + n) * L + l) * D) + d] * gate[idx];
}

__global__ inline void permute_lld_to_dll_kernel(const float* __restrict__ src,
                                                 float* __restrict__ dst,
                                                 int L, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = L * L * D;
    if (idx >= total) return;
    int d = idx % D;
    int p = idx / D;
    dst[static_cast<size_t>(d) * (L * L) + p] = src[idx];
}

__global__ inline void permute_dll_to_lld_kernel(const float* __restrict__ src,
                                                 float* __restrict__ dst,
                                                 int L, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = L * L * D;
    if (idx >= total) return;
    int d = idx % D;
    int p = idx / D;
    dst[idx] = src[static_cast<size_t>(d) * (L * L) + p];
}

__global__ inline void outer_product_ll_kernel(const float* __restrict__ left,
                                               const float* __restrict__ right,
                                               float* __restrict__ out,
                                               int L, int Dh) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int Dh2 = Dh * Dh;
    int total = L * L * Dh2;
    if (idx >= total) return;
    int ab = idx % Dh2;
    int a = ab / Dh;
    int b = ab % Dh;
    int p = idx / Dh2;
    int i = p / L;
    int j = p % L;
    out[idx] = left[i * Dh + a] * right[j * Dh + b];
}

__global__ inline void broadcast_v_gated_kernel(const float* __restrict__ V,
                                                const float* __restrict__ gate,
                                                float* __restrict__ out,
                                                int L, int H, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L * H * D) return;
    int d = idx % D;
    int l = idx / (H * D);
    out[idx] = V[l * D + d] * gate[idx];
}

// ============================================================================
// Wave64/Wave32-Safe Matrix-Core Fast Path Helper Kernels
// ============================================================================

__global__ inline void rf_trimul_gate_transpose_bf16_kernel(
    const float* __restrict__ proj,
    const float* __restrict__ proj_b,
    const float* __restrict__ gate_pre,
    const float* __restrict__ gate_b,
    __hip_bfloat16* __restrict__ dst_dll,
    int LL, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(LL) * D;
    if (idx >= total) return;
    int d = static_cast<int>(idx % D);
    size_t p = idx / D;
    float pv = proj[idx] + (proj_b ? proj_b[d] : 0.0f);
    float gv = gate_pre[idx] + (gate_b ? gate_b[d] : 0.0f);
    float sig = 1.0f / (1.0f + expf(-gv));
    dst_dll[static_cast<size_t>(d) * LL + p] = __float2bfloat16_rn(pv * sig);
}

__global__ inline void rf_transpose_dll_ln_to_bf16_kernel(
    const float* __restrict__ src_dll,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __hip_bfloat16* __restrict__ dst_bf16,
    int LL, int D, float eps) {
    int p = blockIdx.x;
    if (p >= LL) return;

    __shared__ float smem1[kMaxWavesPerBlock];
    __shared__ float smem2[kMaxWavesPerBlock];
    float sum = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        sum += src_dll[static_cast<size_t>(d) * LL + p];
    }
    float mean = vprot_block_reduce_sum(sum, smem1) / static_cast<float>(D);

    float vsum = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float diff = src_dll[static_cast<size_t>(d) * LL + p] - mean;
        vsum += diff * diff;
    }
    float inv_std = rsqrtf(vprot_block_reduce_sum(vsum, smem2) / static_cast<float>(D) + eps);

    __hip_bfloat16* dst = dst_bf16 + static_cast<size_t>(p) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = (src_dll[static_cast<size_t>(d) * LL + p] - mean) * inv_std;
        if (ln_w) v *= ln_w[d];
        if (ln_b) v += ln_b[d];
        dst[d] = __float2bfloat16_rn(v);
    }
}

__global__ inline void rf_add_bias_sigmoid_gated_resadd_kernel(
    float* __restrict__ dst,
    const float* __restrict__ gate_pre,
    const float* __restrict__ gate_b,
    const float* __restrict__ out_pre,
    const float* __restrict__ out_b,
    int rows, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * C;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C);
    float g = 1.0f / (1.0f + expf(-(gate_pre[idx] + (gate_b ? gate_b[c] : 0.0f))));
    float o = out_pre[idx] + (out_b ? out_b[c] : 0.0f);
    dst[idx] += g * o;
}

__global__ inline void rf_add_bias_softmax_to_bf16_kernel(
    float* __restrict__ attn_hll,
    const float* __restrict__ bias_llh,
    __hip_bfloat16* __restrict__ out_bf16,
    int L, int H) {
    const size_t warp_id = static_cast<size_t>(blockIdx.x) * (blockDim.x / warpSize)
                         + static_cast<size_t>(threadIdx.x / warpSize);
    const size_t total_rows = static_cast<size_t>(H) * L;
    if (warp_id >= total_rows) return;
    const int lane = vprot_lane_id();

    int h = static_cast<int>(warp_id / L);
    int i = static_cast<int>(warp_id % L);
    float* row = attn_hll + warp_id * L;
    __hip_bfloat16* ob = out_bf16 + warp_id * L;

    float lmax = -FLT_MAX;
    for (int j = lane; j < L; j += warpSize) {
        float v = row[j] + bias_llh[(static_cast<size_t>(i) * L + j) * H + h];
        row[j] = v;
        lmax = fmaxf(lmax, v);
    }
    lmax = vprot_warp_allreduce_max(lmax);

    float lsum = 0.0f;
    for (int j = lane; j < L; j += warpSize) {
        float e = expf(row[j] - lmax);
        row[j] = e;
        lsum += e;
    }
    lsum = vprot_warp_allreduce_sum(lsum);
    float inv_sum = 1.0f / lsum;

    for (int j = lane; j < L; j += warpSize) {
        ob[j] = __float2bfloat16_rn(row[j] * inv_sum);
    }
}

__global__ inline void permute_lhd_to_hld_bf16_kernel(const __hip_bfloat16* __restrict__ src,
                                                      __hip_bfloat16* __restrict__ dst,
                                                      int L, int H, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * H * D;
    if (idx >= total) return;
    int d = static_cast<int>(idx % D);
    size_t lh = idx / D;
    int h = static_cast<int>(lh % H);
    int l = static_cast<int>(lh / H);
    dst[(static_cast<size_t>(h) * L + l) * D + d] = src[idx];
}

__global__ inline void permute_hld_to_lhd_sig_gated_bf16_kernel(
    const float* __restrict__ src_hld,
    const float* __restrict__ gate_pre,
    const float* __restrict__ gate_b,
    __hip_bfloat16* __restrict__ dst_lhd,
    int L, int H, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int HD = H * D;
    size_t total = static_cast<size_t>(L) * HD;
    if (idx >= total) return;
    int hd = static_cast<int>(idx % HD);
    int l = static_cast<int>(idx / HD);
    int h = hd / D;
    int d = hd % D;
    float g = 1.0f / (1.0f + expf(-(gate_pre[idx] + (gate_b ? gate_b[hd] : 0.0f))));
    dst_lhd[idx] = __float2bfloat16_rn(src_hld[(static_cast<size_t>(h) * L + l) * D + d] * g);
}

__global__ inline void permute_nlhd_to_hlnd_bf16_kernel(const __hip_bfloat16* __restrict__ src,
                                                        __hip_bfloat16* __restrict__ dst,
                                                        int N, int L, int H, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * L * H * D;
    if (idx >= total) return;
    int d = static_cast<int>(idx % D);
    size_t rem = idx / D;
    int h = static_cast<int>(rem % H);
    rem /= H;
    int l = static_cast<int>(rem % L);
    int n = static_cast<int>(rem / L);
    dst[(((static_cast<size_t>(h) * L + l) * N + n) * D) + d] = src[idx];
}

__global__ inline void permute_nlhd_to_hnld_bf16_kernel(const __hip_bfloat16* __restrict__ src,
                                                        __hip_bfloat16* __restrict__ dst,
                                                        int N, int L, int H, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * L * H * D;
    if (idx >= total) return;
    int d = static_cast<int>(idx % D);
    size_t rem = idx / D;
    int h = static_cast<int>(rem % H);
    rem /= H;
    int l = static_cast<int>(rem % L);
    int n = static_cast<int>(rem / L);
    dst[(((static_cast<size_t>(h) * N + n) * L + l) * D) + d] = src[idx];
}

__global__ inline void permute_hnld_to_nlhd_sig_gated_bf16_kernel(
    const float* __restrict__ src,
    const float* __restrict__ gate_pre,
    const float* __restrict__ gate_b,
    __hip_bfloat16* __restrict__ dst,
    int N, int L, int H, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int HD = H * D;
    size_t total = static_cast<size_t>(N) * L * HD;
    if (idx >= total) return;
    int hd = static_cast<int>(idx % HD);
    size_t nl = idx / HD;
    int l = static_cast<int>(nl % L);
    int n = static_cast<int>(nl / L);
    int h = hd / D;
    int d = hd % D;
    float g = 1.0f / (1.0f + expf(-(gate_pre[idx] + (gate_b ? gate_b[hd] : 0.0f))));
    dst[idx] = __float2bfloat16_rn(src[(((static_cast<size_t>(h) * N + n) * L + l) * D) + d] * g);
}

__global__ inline void permute_hnld_to_lnhd_sig_gated_bf16_kernel(
    const float* __restrict__ src,
    const float* __restrict__ gate_pre,
    const float* __restrict__ gate_b,
    __hip_bfloat16* __restrict__ dst,
    int N, int L, int H, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int HD = H * D;
    size_t total = static_cast<size_t>(L) * N * HD;
    if (idx >= total) return;
    int hd = static_cast<int>(idx % HD);
    size_t ln = idx / HD;
    int n = static_cast<int>(ln % N);
    int l = static_cast<int>(ln / N);
    int h = hd / D;
    int d = hd % D;
    float g = 1.0f / (1.0f + expf(-(gate_pre[idx] + (gate_b ? gate_b[hd] : 0.0f))));
    dst[idx] = __float2bfloat16_rn(src[(((static_cast<size_t>(h) * N + n) * L + l) * D) + d] * g);
}

__global__ inline void transpose_pair_ij_add_bias_resadd_kernel(
    const float* __restrict__ src,
    const float* __restrict__ bias,
    float* __restrict__ dst_inout,
    int L, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * L * C;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C);
    size_t p = idx / C;
    int i = static_cast<int>(p / L);
    int j = static_cast<int>(p % L);
    dst_inout[(static_cast<size_t>(j) * L + i) * C + c] += src[idx] + (bias ? bias[c] : 0.0f);
}

__global__ inline void transpose_pair_ij_layernorm_to_f16_kernel(
    const float* __restrict__ src,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __half* __restrict__ dst,
    int L, int C, float eps) {
    int p = blockIdx.x;
    int LL = L * L;
    if (p >= LL) return;
    int i = p / L;
    int j = p % L;
    const float* row = src + (static_cast<size_t>(j) * L + i) * C;

    __shared__ float smem1[kMaxWavesPerBlock];
    __shared__ float smem2[kMaxWavesPerBlock];
    float sum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) sum += row[c];
    float mean = vprot_block_reduce_sum(sum, smem1) / static_cast<float>(C);

    float vsum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float d = row[c] - mean;
        vsum += d * d;
    }
    float inv_std = rsqrtf(vprot_block_reduce_sum(vsum, smem2) / static_cast<float>(C) + eps);

    __half* out = dst + static_cast<size_t>(p) * C;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float v = (row[c] - mean) * inv_std;
        if (ln_w) v *= ln_w[c];
        if (ln_b) v += ln_b[c];
        out[c] = __float2half_rn(v);
    }
}

__global__ inline void layernorm_f32_to_f16_rf_kernel(
    const float* __restrict__ src,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __half* __restrict__ dst,
    int rows, int C, float eps) {
    int p = blockIdx.x;
    if (p >= rows) return;
    const float* row = src + static_cast<size_t>(p) * C;

    __shared__ float smem1[kMaxWavesPerBlock];
    __shared__ float smem2[kMaxWavesPerBlock];
    float sum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) sum += row[c];
    float mean = vprot_block_reduce_sum(sum, smem1) / static_cast<float>(C);

    float vsum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float d = row[c] - mean;
        vsum += d * d;
    }
    float inv_std = rsqrtf(vprot_block_reduce_sum(vsum, smem2) / static_cast<float>(C) + eps);

    __half* out = dst + static_cast<size_t>(p) * C;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float v = (row[c] - mean) * inv_std;
        if (ln_w) v *= ln_w[c];
        if (ln_b) v += ln_b[c];
        out[c] = __float2half_rn(v);
    }
}

__global__ inline void transpose_pair_ij_layernorm_to_bf16_kernel(
    const float* __restrict__ src,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __hip_bfloat16* __restrict__ dst,
    int L, int C, float eps) {
    int p = blockIdx.x;
    int LL = L * L;
    if (p >= LL) return;
    int i = p / L;
    int j = p % L;
    const float* row = src + (static_cast<size_t>(j) * L + i) * C;

    __shared__ float smem1[kMaxWavesPerBlock];
    __shared__ float smem2[kMaxWavesPerBlock];
    float sum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) sum += row[c];
    float mean = vprot_block_reduce_sum(sum, smem1) / static_cast<float>(C);

    float vsum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float d = row[c] - mean;
        vsum += d * d;
    }
    float inv_std = rsqrtf(vprot_block_reduce_sum(vsum, smem2) / static_cast<float>(C) + eps);

    __hip_bfloat16* out = dst + static_cast<size_t>(p) * C;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float v = (row[c] - mean) * inv_std;
        if (ln_w) v *= ln_w[c];
        if (ln_b) v += ln_b[c];
        out[c] = __float2bfloat16_rn(v);
    }
}

inline void launch_transpose_pair_ij_layernorm_to_f16(
    const float* src, const float* ln_w, const float* ln_b,
    __half* dst, int L, int C, float eps, cudaStream_t stream) {
    int LL = L * L;
    if (LL <= 0) return;
    int threads = (C <= 64) ? 64 : ((C <= 128) ? 128 : 256);
    transpose_pair_ij_layernorm_to_f16_kernel<<<LL, threads, 0, stream>>>(src, ln_w, ln_b, dst, L, C, eps);
}

inline void launch_layernorm_to_f16_rf(
    const float* src, const float* ln_w, const float* ln_b,
    __half* dst, int rows, int C, float eps, cudaStream_t stream) {
    if (rows <= 0) return;
    int threads = (C <= 64) ? 64 : ((C <= 128) ? 128 : 256);
    layernorm_f32_to_f16_rf_kernel<<<rows, threads, 0, stream>>>(src, ln_w, ln_b, dst, rows, C, eps);
}

inline void launch_transpose_pair_ij_layernorm_to_bf16(
    const float* src, const float* ln_w, const float* ln_b,
    __hip_bfloat16* dst, int L, int C, float eps, cudaStream_t stream) {
    int LL = L * L;
    if (LL <= 0) return;
    int threads = (C <= 64) ? 64 : ((C <= 128) ? 128 : 256);
    transpose_pair_ij_layernorm_to_bf16_kernel<<<LL, threads, 0, stream>>>(src, ln_w, ln_b, dst, L, C, eps);
}

__global__ inline void pack_qkvg_f16_kernel(
    const float* __restrict__ qw, const float* __restrict__ kw,
    const float* __restrict__ vw, const float* __restrict__ gw,
    __half* __restrict__ dst, size_t elems_each) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = elems_each * 4;
    if (idx >= total) return;
    size_t q = idx / elems_each;
    size_t r = idx % elems_each;
    const float* src = (q == 0) ? qw : ((q == 1) ? kw : ((q == 2) ? vw : gw));
    dst[idx] = __float2half_rn(src[r]);
}

class AxialAttnCache {
public:
    AxialAttnCache() = default;
    ~AxialAttnCache() { clear(); }
    AxialAttnCache(const AxialAttnCache&) = delete;
    AxialAttnCache& operator=(const AxialAttnCache&) = delete;

    void clear() {
        for (void* p : allocs_) {
            if (p) (void)hipFree(p);
        }
        allocs_.clear();
        by_key_.clear();
    }

    bool empty() const { return by_key_.empty(); }

    const __half* find(const void* q_key) const {
        auto it = by_key_.find(q_key);
        return (it != by_key_.end()) ? it->second : nullptr;
    }

    void add(const float* qw, const float* kw, const float* vw, const float* gw,
             int HD, int d_pair, cudaStream_t stream) {
        if (by_key_.count(qw)) return;
        size_t each = static_cast<size_t>(HD) * d_pair;
        __half* buf = nullptr;
        CUDA_CHECK(cudaMalloc(&buf, each * 4 * sizeof(__half)));
        allocs_.push_back(buf);
        pack_qkvg_f16_kernel<<<(each * 4 + 255) / 256, 256, 0, stream>>>(qw, kw, vw, gw, buf, each);
        by_key_[qw] = buf;
    }

private:
    std::vector<void*> allocs_;
    std::unordered_map<const void*, __half*> by_key_;
};

__global__ inline void split_qkvg_to_hlnd_f16_kernel(
    const __half* __restrict__ qkvg,
    __half* __restrict__ Q_hlnd,
    __half* __restrict__ K_hlnd,
    __half* __restrict__ V_hlnd,
    __half* __restrict__ G_nlhd,
    int L, int H, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int HD = H * D;
    size_t total = static_cast<size_t>(L) * L * HD;
    if (idx >= total) return;
    int hd = static_cast<int>(idx % HD);
    int h = hd / D;
    int d = hd % D;
    size_t nl = idx / HD;
    int l = static_cast<int>(nl % L);
    int n = static_cast<int>(nl / L);

    size_t src_base = nl * static_cast<size_t>(4 * HD) + hd;
    size_t dst_hlnd = (((static_cast<size_t>(h) * L + l) * L + n) * D) + d;
    Q_hlnd[dst_hlnd] = qkvg[src_base];
    K_hlnd[dst_hlnd] = qkvg[src_base + HD];
    V_hlnd[dst_hlnd] = qkvg[src_base + 2 * HD];
    G_nlhd[idx]      = qkvg[src_base + 3 * HD];
}

__global__ inline void rf_add_bias_softmax_to_f16_kernel(
    float* __restrict__ attn_hll,
    const float* __restrict__ bias_llh,
    __half* __restrict__ out_f16,
    int L, int H) {
    const size_t warp_id = static_cast<size_t>(blockIdx.x) * (blockDim.x / warpSize)
                         + static_cast<size_t>(threadIdx.x / warpSize);
    const size_t total_rows = static_cast<size_t>(H) * L;
    if (warp_id >= total_rows) return;
    const int lane = vprot_lane_id();

    int h = static_cast<int>(warp_id / L);
    int i = static_cast<int>(warp_id % L);
    float* row = attn_hll + warp_id * L;
    __half* oh = out_f16 + warp_id * L;

    float lmax = -FLT_MAX;
    for (int j = lane; j < L; j += warpSize) {
        float v = row[j] + bias_llh[(static_cast<size_t>(i) * L + j) * H + h];
        row[j] = v;
        lmax = fmaxf(lmax, v);
    }
    lmax = vprot_warp_allreduce_max(lmax);

    float lsum = 0.0f;
    for (int j = lane; j < L; j += warpSize) {
        float e = expf(row[j] - lmax);
        row[j] = e;
        lsum += e;
    }
    lsum = vprot_warp_allreduce_sum(lsum);
    float inv_sum = 1.0f / lsum;

    for (int j = lane; j < L; j += warpSize) {
        oh[j] = __float2half_rn(row[j] * inv_sum);
    }
}

template <typename GT>
__device__ __forceinline__ float to_f32_gate(GT v);
template <>
__device__ __forceinline__ float to_f32_gate<__half>(__half v) { return __half2float(v); }
template <>
__device__ __forceinline__ float to_f32_gate<__hip_bfloat16>(__hip_bfloat16 v) { return __bfloat162float(v); }

template <typename OT, typename GT>
__global__ inline void permute_hlnd_sig_gated_bf16_kernel(
    const OT* __restrict__ out_hlnd,
    const GT* __restrict__ G_in,
    const float* __restrict__ gate_b,
    __hip_bfloat16* __restrict__ dst,
    int L, int H, int D, bool is_row, bool transpose_out_ni) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int HD = H * D;
    size_t total = static_cast<size_t>(L) * L * HD;
    if (idx >= total) return;
    int hd = static_cast<int>(idx % HD);
    int h = hd / D;
    int d = hd % D;
    size_t r = idx / HD;
    int r0 = static_cast<int>(r / L);
    int r1 = static_cast<int>(r % L);

    bool i_is_r0 = (is_row != transpose_out_ni);
    int i = i_is_r0 ? r0 : r1;
    int n = i_is_r0 ? r1 : r0;
    size_t g_pos = is_row ? (static_cast<size_t>(r1) * L + r0) : (static_cast<size_t>(r0) * L + r1);

    float o_val;
    if constexpr (std::is_same<OT, __half>::value) {
        o_val = __half2float(out_hlnd[(((static_cast<size_t>(h) * L + i) * L + n) * D) + d]);
    } else {
        o_val = out_hlnd[(((static_cast<size_t>(h) * L + i) * L + n) * D) + d];
    }
    float g_pre = to_f32_gate<GT>(G_in[g_pos * HD + hd]) + (gate_b ? gate_b[hd] : 0.0f);
    float g = 1.0f / (1.0f + expf(-g_pre));
    dst[idx] = __float2bfloat16_rn(o_val * g);
}

__global__ inline void outer_product_ll_to_bf16_kernel(const float* __restrict__ left,
                                                       const float* __restrict__ right,
                                                       __hip_bfloat16* __restrict__ out,
                                                       int L, int Dh) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int Dh2 = Dh * Dh;
    size_t total = static_cast<size_t>(L) * L * Dh2;
    if (idx >= total) return;
    int ab = static_cast<int>(idx % Dh2);
    int a = ab / Dh;
    int b = ab % Dh;
    size_t p = idx / Dh2;
    int i = static_cast<int>(p / L);
    int j = static_cast<int>(p % L);
    out[idx] = __float2bfloat16_rn(left[i * Dh + a] * right[j * Dh + b]);
}

// ============================================================================
// High-level RoseTTAFold2 / RFdiffusion Block Ops
// ============================================================================

struct MSARowAttnWeights {
    const float *norm_msa_w, *norm_msa_b;
    const float *norm_pair_w, *norm_pair_b;
    const float *to_q_w, *to_k_w, *to_v_w, *to_b_w;
    const float *to_g_w, *to_g_b;
    const float *to_out_w, *to_out_b;
};

inline void run_msa_row_attn_n1_add_f32(
    cublasHandle_t cublas, cudaStream_t stream,
    float* msa_inout,
    const float* pair_in,
    const MSARowAttnWeights& w,
    int L, int d_msa, int d_pair, int H, int D,
    DeviceArena& scratch,
    const BF16Shadow* bf16 = nullptr) {
    ArenaScope scope(scratch);
    int HD = H * D;
    if (bf16 && bf16->active()) {
        size_t LL = static_cast<size_t>(L) * L;
        __hip_bfloat16* msa_n = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(L) * d_msa);
        __hip_bfloat16* pair_n = scratch.alloc<__hip_bfloat16>(LL * d_pair);
        __hip_bfloat16* Q = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(L) * HD);
        __hip_bfloat16* K = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(L) * HD);
        __hip_bfloat16* V = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(L) * HD);
        float* G_pre = scratch.alloc<float>(static_cast<size_t>(L) * HD);
        __hip_bfloat16* Qh = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(H) * L * D);
        __hip_bfloat16* Kh = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(H) * L * D);
        __hip_bfloat16* Vh = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(H) * L * D);
        float* B_llh = scratch.alloc<float>(LL * H);
        float* attn = scratch.alloc<float>(static_cast<size_t>(H) * LL);
        __hip_bfloat16* attn_b = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(H) * LL);
        float* out_h = scratch.alloc<float>(static_cast<size_t>(H) * L * D);
        __hip_bfloat16* out_l = Q;

        launch_layernorm_to_bf16(msa_inout, w.norm_msa_w, w.norm_msa_b, msa_n, L, d_msa, kRfLnEps, stream);
        launch_layernorm_to_bf16(pair_in, w.norm_pair_w, w.norm_pair_b, pair_n, static_cast<int>(LL), d_pair, kRfLnEps, stream);

        linear_bf16_bf16out(cublas, stream, msa_n, bf16->map(w.to_q_w), nullptr, Q, L, HD, d_msa);
        linear_bf16_bf16out(cublas, stream, msa_n, bf16->map(w.to_k_w), nullptr, K, L, HD, d_msa);
        linear_bf16_bf16out(cublas, stream, msa_n, bf16->map(w.to_v_w), nullptr, V, L, HD, d_msa);
        linear_bf16_f32out(cublas, stream, msa_n, bf16->map(w.to_g_w), nullptr, G_pre, L, HD, d_msa);
        linear_bf16_f32out(cublas, stream, pair_n, bf16->map(w.to_b_w), nullptr, B_llh, static_cast<int>(LL), H, d_pair);

        size_t lhd = static_cast<size_t>(L) * HD;
        permute_lhd_to_hld_bf16_kernel<<<(lhd + 255) / 256, 256, 0, stream>>>(Q, Qh, L, H, D);
        permute_lhd_to_hld_bf16_kernel<<<(lhd + 255) / 256, 256, 0, stream>>>(K, Kh, L, H, D);
        permute_lhd_to_hld_bf16_kernel<<<(lhd + 255) / 256, 256, 0, stream>>>(V, Vh, L, H, D);

        float scale = 1.0f / sqrtf(static_cast<float>(D));
        gemm_bf16_strided_batched_f32out(
            cublas, /*transA=*/false, /*transB=*/true,
            L, L, D,
            Qh, D, static_cast<int64_t>(L) * D,
            Kh, D, static_cast<int64_t>(L) * D,
            attn, L, static_cast<int64_t>(LL),
            H, scale, 0.0f);

        size_t sm_blks = rf_wave_grid_blocks(static_cast<size_t>(H) * L, 256);
        rf_add_bias_softmax_to_bf16_kernel<<<sm_blks, 256, 0, stream>>>(attn, B_llh, attn_b, L, H);

        gemm_bf16_strided_batched_f32out(
            cublas, /*transA=*/false, /*transB=*/false,
            L, D, L,
            attn_b, L, static_cast<int64_t>(LL),
            Vh, D, static_cast<int64_t>(L) * D,
            out_h, D, static_cast<int64_t>(L) * D,
            H, 1.0f, 0.0f);

        permute_hld_to_lhd_sig_gated_bf16_kernel<<<(lhd + 255) / 256, 256, 0, stream>>>(
            out_h, G_pre, w.to_g_b, out_l, L, H, D);
        linear_bf16_f32out(cublas, stream, out_l, bf16->map(w.to_out_w), w.to_out_b, msa_inout, L, d_msa, HD, /*beta=*/1.0f);
        return;
    }

    float* msa_n = scratch.alloc<float>(L * d_msa);
    float* pair_n = scratch.alloc<float>(static_cast<size_t>(L) * L * d_pair);
    float* Q = scratch.alloc<float>(L * HD);
    float* K = scratch.alloc<float>(L * HD);
    float* V = scratch.alloc<float>(L * HD);
    float* G = scratch.alloc<float>(L * HD);
    float* Qh = scratch.alloc<float>(H * L * D);
    float* Kh = scratch.alloc<float>(H * L * D);
    float* Vh = scratch.alloc<float>(H * L * D);
    float* B_llh = scratch.alloc<float>(static_cast<size_t>(L) * L * H);
    float* attn = scratch.alloc<float>(static_cast<size_t>(H) * L * L);
    float* out_h = scratch.alloc<float>(H * L * D);
    float* out_l = scratch.alloc<float>(L * HD);
    float* res = scratch.alloc<float>(L * d_msa);

    launch_layernorm_f32(msa_inout, w.norm_msa_w, w.norm_msa_b, msa_n, L, d_msa, kRfLnEps, stream);
    launch_layernorm_f32(pair_in, w.norm_pair_w, w.norm_pair_b, pair_n, L * L, d_pair, kRfLnEps, stream);

    linear_f32(cublas, stream, msa_n, w.to_q_w, nullptr, Q, L, HD, d_msa);
    linear_f32(cublas, stream, msa_n, w.to_k_w, nullptr, K, L, HD, d_msa);
    linear_f32(cublas, stream, msa_n, w.to_v_w, nullptr, V, L, HD, d_msa);
    linear_f32(cublas, stream, msa_n, w.to_g_w, w.to_g_b, G, L, HD, d_msa, false, true);
    linear_f32(cublas, stream, pair_n, w.to_b_w, nullptr, B_llh, L * L, H, d_pair);

    int lhd = L * HD;
    permute_lhd_to_hld_kernel<<<(lhd + 255) / 256, 256, 0, stream>>>(Q, Qh, L, H, D);
    permute_lhd_to_hld_kernel<<<(lhd + 255) / 256, 256, 0, stream>>>(K, Kh, L, H, D);
    permute_lhd_to_hld_kernel<<<(lhd + 255) / 256, 256, 0, stream>>>(V, Vh, L, H, D);

    float scale = 1.0f / sqrtf(static_cast<float>(D));
    gemm_strided_batched_f32(
        cublas, /*transA=*/false, /*transB=*/true,
        L, L, D,
        Qh, D, static_cast<int64_t>(L) * D,
        Kh, D, static_cast<int64_t>(L) * D,
        attn, L, static_cast<int64_t>(L) * L,
        H, scale, 0.0f);

    add_bias_to_hll_kernel<<<(H * L * L + 255) / 256, 256, 0, stream>>>(attn, B_llh, L, H);
    launch_softmax_rows_f32(attn, H * L, L, stream);

    gemm_strided_batched_f32(
        cublas, /*transA=*/false, /*transB=*/false,
        L, D, L,
        attn, L, static_cast<int64_t>(L) * L,
        Vh, D, static_cast<int64_t>(L) * D,
        out_h, D, static_cast<int64_t>(L) * D,
        H, 1.0f, 0.0f);

    permute_hld_to_lhd_gated_kernel<<<(lhd + 255) / 256, 256, 0, stream>>>(out_h, G, out_l, L, H, D);
    linear_f32(cublas, stream, out_l, w.to_out_w, w.to_out_b, res, L, d_msa, HD);
    add_inplace_kernel<<<(L * d_msa + 255) / 256, 256, 0, stream>>>(msa_inout, res, L * d_msa);
}

struct MSAColAttnWeights {
    const float *norm_msa_w, *norm_msa_b;
    const float *to_v_w;
    const float *to_g_w, *to_g_b;
    const float *to_out_w, *to_out_b;
};

inline void run_msa_col_attn_n1_add_f32(
    cublasHandle_t cublas, cudaStream_t stream,
    float* msa_inout, const MSAColAttnWeights& w,
    int L, int d_msa, int H, int D, bool use_global,
    DeviceArena& scratch,
    const BF16Shadow* bf16 = nullptr) {
    ArenaScope scope(scratch);
    int HD = H * D;
    if (bf16 && bf16->active()) {
        __hip_bfloat16* msa_n = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(L) * d_msa);
        float* G = scratch.alloc<float>(static_cast<size_t>(L) * HD);
        float* out_l = scratch.alloc<float>(static_cast<size_t>(L) * HD);
        __hip_bfloat16* out_b = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(L) * HD);

        launch_layernorm_to_bf16(msa_inout, w.norm_msa_w, w.norm_msa_b, msa_n, L, d_msa, kRfLnEps, stream);
        linear_bf16_f32out(cublas, stream, msa_n, bf16->map(w.to_g_w), nullptr, G, L, HD, d_msa);
        add_bias_sigmoid_kernel<<<(L * HD + 255) / 256, 256, 0, stream>>>(G, w.to_g_b, L, HD);

        if (use_global) {
            float* V = scratch.alloc<float>(static_cast<size_t>(L) * D);
            linear_bf16_f32out(cublas, stream, msa_n, bf16->map(w.to_v_w), nullptr, V, L, D, d_msa);
            broadcast_v_gated_kernel<<<(L * HD + 255) / 256, 256, 0, stream>>>(V, G, out_l, L, H, D);
        } else {
            linear_bf16_f32out(cublas, stream, msa_n, bf16->map(w.to_v_w), nullptr, out_l, L, HD, d_msa);
            mul_inplace_kernel<<<(L * HD + 255) / 256, 256, 0, stream>>>(out_l, G, L * HD);
        }
        launch_cast_f32_to_bf16(out_l, out_b, static_cast<size_t>(L) * HD, stream);
        linear_bf16_f32out(cublas, stream, out_b, bf16->map(w.to_out_w), w.to_out_b, msa_inout, L, d_msa, HD, /*beta=*/1.0f);
        return;
    }

    float* msa_n = scratch.alloc<float>(L * d_msa);
    float* G = scratch.alloc<float>(L * HD);
    float* out_l = scratch.alloc<float>(L * HD);
    float* res = scratch.alloc<float>(L * d_msa);

    launch_layernorm_f32(msa_inout, w.norm_msa_w, w.norm_msa_b, msa_n, L, d_msa, kRfLnEps, stream);
    linear_f32(cublas, stream, msa_n, w.to_g_w, w.to_g_b, G, L, HD, d_msa, false, true);

    if (use_global) {
        float* V = scratch.alloc<float>(L * D);
        linear_f32(cublas, stream, msa_n, w.to_v_w, nullptr, V, L, D, d_msa);
        broadcast_v_gated_kernel<<<(L * HD + 255) / 256, 256, 0, stream>>>(V, G, out_l, L, H, D);
    } else {
        linear_f32(cublas, stream, msa_n, w.to_v_w, nullptr, out_l, L, HD, d_msa);
        mul_inplace_kernel<<<(L * HD + 255) / 256, 256, 0, stream>>>(out_l, G, L * HD);
    }
    linear_f32(cublas, stream, out_l, w.to_out_w, w.to_out_b, res, L, d_msa, HD);
    add_inplace_kernel<<<(L * d_msa + 255) / 256, 256, 0, stream>>>(msa_inout, res, L * d_msa);
}

struct MSA2PairWeights {
    const float *norm_w, *norm_b;
    const float *proj_left_w, *proj_left_b;
    const float *proj_right_w, *proj_right_b;
    const float *proj_out_w, *proj_out_b;
};

inline void run_msa2pair_n1_add_f32(
    cublasHandle_t cublas, cudaStream_t stream,
    const float* msa_in,
    float* pair_inout,
    const MSA2PairWeights& w,
    int L, int d_msa, int d_pair, int d_hidden,
    DeviceArena& scratch,
    const BF16Shadow* bf16 = nullptr) {
    ArenaScope scope(scratch);
    int Dh2 = d_hidden * d_hidden;
    if (bf16 && bf16->active()) {
        size_t LL = static_cast<size_t>(L) * L;
        __hip_bfloat16* msa_n = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(L) * d_msa);
        float* left = scratch.alloc<float>(static_cast<size_t>(L) * d_hidden);
        float* right = scratch.alloc<float>(static_cast<size_t>(L) * d_hidden);
        __hip_bfloat16* outer_b = scratch.alloc<__hip_bfloat16>(LL * Dh2);

        launch_layernorm_to_bf16(msa_in, w.norm_w, w.norm_b, msa_n, L, d_msa, kRfLnEps, stream);
        linear_bf16_f32out(cublas, stream, msa_n, bf16->map(w.proj_left_w), w.proj_left_b, left, L, d_hidden, d_msa);
        linear_bf16_f32out(cublas, stream, msa_n, bf16->map(w.proj_right_w), w.proj_right_b, right, L, d_hidden, d_msa);
        size_t tot_o = LL * Dh2;
        outer_product_ll_to_bf16_kernel<<<(tot_o + 255) / 256, 256, 0, stream>>>(left, right, outer_b, L, d_hidden);
        linear_bf16_f32out(cublas, stream, outer_b, bf16->map(w.proj_out_w), w.proj_out_b, pair_inout,
                           static_cast<int>(LL), d_pair, Dh2, /*beta=*/1.0f);
        return;
    }

    float* msa_n = scratch.alloc<float>(L * d_msa);
    float* left = scratch.alloc<float>(L * d_hidden);
    float* right = scratch.alloc<float>(L * d_hidden);
    float* outer = scratch.alloc<float>(static_cast<size_t>(L) * L * Dh2);
    float* out = scratch.alloc<float>(static_cast<size_t>(L) * L * d_pair);

    launch_layernorm_f32(msa_in, w.norm_w, w.norm_b, msa_n, L, d_msa, kRfLnEps, stream);
    linear_f32(cublas, stream, msa_n, w.proj_left_w, w.proj_left_b, left, L, d_hidden, d_msa);
    linear_f32(cublas, stream, msa_n, w.proj_right_w, w.proj_right_b, right, L, d_hidden, d_msa);
    outer_product_ll_kernel<<<(L * L * Dh2 + 255) / 256, 256, 0, stream>>>(left, right, outer, L, d_hidden);
    linear_f32(cublas, stream, outer, w.proj_out_w, w.proj_out_b, out, L * L, d_pair, Dh2);
    add_inplace_kernel<<<(L * L * d_pair + 255) / 256, 256, 0, stream>>>(pair_inout, out, L * L * d_pair);
}

struct TriMulWeights {
    const float *norm_w, *norm_b;
    const float *left_proj_w, *left_proj_b;
    const float *right_proj_w, *right_proj_b;
    const float *left_gate_w, *left_gate_b;
    const float *right_gate_w, *right_gate_b;
    const float *gate_w, *gate_b;
    const float *norm_out_w, *norm_out_b;
    const float *out_proj_w, *out_proj_b;
};

inline void run_trimul_add_f32(
    cublasHandle_t cublas, cudaStream_t stream,
    float* pair_inout,
    const TriMulWeights& w,
    int L, int d_pair, int d_hidden, bool outgoing,
    DeviceArena& scratch,
    const BF16Shadow* bf16 = nullptr,
    const FusedTriMulCache* trimul_cache = nullptr) {
    if (bf16 && bf16->active() && trimul_cache) {
        if (const FusedTriMulPacked* pw = trimul_cache->find(w.left_proj_w)) {
            launch_fused_trimul_resadd(cublas, stream, pair_inout, nullptr,
                                       w.norm_w, w.norm_b, w.norm_out_w, w.norm_out_b,
                                       *pw, L, outgoing, 1.0f / static_cast<float>(L), kRfLnEps, scratch);
            return;
        }
    }
    ArenaScope scope(scratch);
    int LL = L * L;
    if (bf16 && bf16->active()) {
        __hip_bfloat16* pair_n = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(LL) * d_pair);
        float* out_d = scratch.alloc<float>(static_cast<size_t>(d_hidden) * LL);

        launch_layernorm_to_bf16(pair_inout, w.norm_w, w.norm_b, pair_n, LL, d_pair, kRfLnEps, stream);

        {
            ArenaScope s_gemm(scratch);
            __hip_bfloat16* left_d = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(d_hidden) * LL);
            __hip_bfloat16* right_d = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(d_hidden) * LL);
            {
                ArenaScope s_proj(scratch);
                float* buf = scratch.alloc<float>(static_cast<size_t>(LL) * d_hidden);
                float* tmp_g = scratch.alloc<float>(static_cast<size_t>(LL) * d_hidden);
                size_t tot_h = static_cast<size_t>(LL) * d_hidden;

                linear_bf16_f32out(cublas, stream, pair_n, bf16->map(w.left_proj_w), nullptr, buf, LL, d_hidden, d_pair);
                linear_bf16_f32out(cublas, stream, pair_n, bf16->map(w.left_gate_w), nullptr, tmp_g, LL, d_hidden, d_pair);
                rf_trimul_gate_transpose_bf16_kernel<<<(tot_h + 255) / 256, 256, 0, stream>>>(
                    buf, w.left_proj_b, tmp_g, w.left_gate_b, left_d, LL, d_hidden);

                linear_bf16_f32out(cublas, stream, pair_n, bf16->map(w.right_proj_w), nullptr, buf, LL, d_hidden, d_pair);
                linear_bf16_f32out(cublas, stream, pair_n, bf16->map(w.right_gate_w), nullptr, tmp_g, LL, d_hidden, d_pair);
                rf_trimul_gate_transpose_bf16_kernel<<<(tot_h + 255) / 256, 256, 0, stream>>>(
                    buf, w.right_proj_b, tmp_g, w.right_gate_b, right_d, LL, d_hidden);
            }

            float alpha = 1.0f / static_cast<float>(L);
            gemm_bf16_strided_batched_f32out(
                cublas, /*transA=*/!outgoing, /*transB=*/outgoing,
                L, L, L,
                left_d, L, static_cast<int64_t>(LL),
                right_d, L, static_cast<int64_t>(LL),
                out_d, L, static_cast<int64_t>(LL),
                d_hidden, alpha, 0.0f);
        }

        __hip_bfloat16* out_ln = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(LL) * d_hidden);
        float* out_pre = scratch.alloc<float>(static_cast<size_t>(LL) * d_pair);
        float* gate_pre = scratch.alloc<float>(static_cast<size_t>(LL) * d_pair);

        int ln_threads = (d_hidden <= 64) ? 64 : ((d_hidden <= 128) ? 128 : 256);
        rf_transpose_dll_ln_to_bf16_kernel<<<LL, ln_threads, 0, stream>>>(
            out_d, w.norm_out_w, w.norm_out_b, out_ln, LL, d_hidden, kRfLnEps);
        linear_bf16_f32out(cublas, stream, out_ln, bf16->map(w.out_proj_w), nullptr, out_pre, LL, d_pair, d_hidden);
        linear_bf16_f32out(cublas, stream, pair_n, bf16->map(w.gate_w), nullptr, gate_pre, LL, d_pair, d_pair);
        size_t tot_p = static_cast<size_t>(LL) * d_pair;
        rf_add_bias_sigmoid_gated_resadd_kernel<<<(tot_p + 255) / 256, 256, 0, stream>>>(
            pair_inout, gate_pre, w.gate_b, out_pre, w.out_proj_b, LL, d_pair);
        return;
    }

    float* pair_n = scratch.alloc<float>(static_cast<size_t>(LL) * d_pair);
    float* out_d = scratch.alloc<float>(static_cast<size_t>(d_hidden) * LL);

    launch_layernorm_f32(pair_inout, w.norm_w, w.norm_b, pair_n, LL, d_pair, kRfLnEps, stream);

    {
        ArenaScope s_gemm(scratch);
        float* left_d = scratch.alloc<float>(static_cast<size_t>(d_hidden) * LL);
        float* right_d = scratch.alloc<float>(static_cast<size_t>(d_hidden) * LL);
        {
            ArenaScope s_proj(scratch);
            float* buf = scratch.alloc<float>(static_cast<size_t>(LL) * d_hidden);
            float* tmp_g = scratch.alloc<float>(static_cast<size_t>(LL) * d_hidden);

            linear_f32(cublas, stream, pair_n, w.left_proj_w, w.left_proj_b, buf, LL, d_hidden, d_pair);
            linear_f32(cublas, stream, pair_n, w.left_gate_w, w.left_gate_b, tmp_g, LL, d_hidden, d_pair, false, true);
            mul_inplace_kernel<<<(LL * d_hidden + 255) / 256, 256, 0, stream>>>(buf, tmp_g, LL * d_hidden);
            permute_lld_to_dll_kernel<<<(LL * d_hidden + 255) / 256, 256, 0, stream>>>(buf, left_d, L, d_hidden);

            linear_f32(cublas, stream, pair_n, w.right_proj_w, w.right_proj_b, buf, LL, d_hidden, d_pair);
            linear_f32(cublas, stream, pair_n, w.right_gate_w, w.right_gate_b, tmp_g, LL, d_hidden, d_pair, false, true);
            mul_inplace_kernel<<<(LL * d_hidden + 255) / 256, 256, 0, stream>>>(buf, tmp_g, LL * d_hidden);
            permute_lld_to_dll_kernel<<<(LL * d_hidden + 255) / 256, 256, 0, stream>>>(buf, right_d, L, d_hidden);
        }

        float alpha = 1.0f / static_cast<float>(L);
        gemm_strided_batched_f32(
            cublas, /*transA=*/!outgoing, /*transB=*/outgoing,
            L, L, L,
            left_d, L, static_cast<int64_t>(LL),
            right_d, L, static_cast<int64_t>(LL),
            out_d, L, static_cast<int64_t>(LL),
            d_hidden, alpha, 0.0f);
    }

    float* out_lld = scratch.alloc<float>(static_cast<size_t>(LL) * d_hidden);
    float* out_ln = scratch.alloc<float>(static_cast<size_t>(LL) * d_hidden);
    float* out_proj = scratch.alloc<float>(static_cast<size_t>(LL) * d_pair);
    float* gate = scratch.alloc<float>(static_cast<size_t>(LL) * d_pair);

    permute_dll_to_lld_kernel<<<(LL * d_hidden + 255) / 256, 256, 0, stream>>>(out_d, out_lld, L, d_hidden);
    launch_layernorm_f32(out_lld, w.norm_out_w, w.norm_out_b, out_ln, LL, d_hidden, kRfLnEps, stream);
    linear_f32(cublas, stream, out_ln, w.out_proj_w, w.out_proj_b, out_proj, LL, d_pair, d_hidden);
    linear_f32(cublas, stream, pair_n, w.gate_w, w.gate_b, gate, LL, d_pair, d_pair, false, true);
    add_gated_inplace_kernel<<<(LL * d_pair + 255) / 256, 256, 0, stream>>>(pair_inout, gate, out_proj, LL * d_pair);
}

struct BiasedAxialAttnWeights {
    const float *norm_pair_w, *norm_pair_b;
    const float *norm_bias_w, *norm_bias_b;
    const float *to_q_w, *to_k_w, *to_v_w, *to_b_w;
    const float *to_g_w, *to_g_b;
    const float *to_out_w, *to_out_b;
};

inline void run_biased_axial_attn_add_f32(
    cublasHandle_t cublas, cudaStream_t stream,
    float* pair_inout,
    const float* bias_in,
    const BiasedAxialAttnWeights& w,
    int L, int d_pair, int d_bias, int H, int D, bool is_row,
    DeviceArena& scratch,
    bool sqrt_l_norm = false,
    bool transpose_out_ni = false,
    const BF16Shadow* bf16 = nullptr,
    const AxialAttnCache* axial_cache = nullptr) {
    ArenaScope scope(scratch);
    int LL = L * L;
    int HD = H * D;
    size_t total_qkv = static_cast<size_t>(LL) * HD;

    if (bf16 && bf16->active()) {
        const __half* w_qkvg_f16 = axial_cache ? axial_cache->find(w.to_q_w) : nullptr;
        if (w_qkvg_f16) {
            __half* G_f16 = scratch.alloc<__half>(total_qkv);
            __half* V_hlnd = scratch.alloc<__half>(static_cast<size_t>(H) * LL * D);
            __half* attn_h16 = scratch.alloc<__half>(static_cast<size_t>(H) * LL);

            {
                ArenaScope s_qkb(scratch);
                float* B_llh = scratch.alloc<float>(static_cast<size_t>(LL) * H);
                {
                    ArenaScope s_b(scratch);
                    __hip_bfloat16* bias_n = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(LL) * d_bias);
                    if (is_row) {
                        launch_transpose_pair_ij_layernorm_to_bf16(
                            bias_in, w.norm_bias_w, w.norm_bias_b, bias_n, L, d_bias, kRfLnEps, stream);
                    } else {
                        launch_layernorm_to_bf16(bias_in, w.norm_bias_w, w.norm_bias_b, bias_n, LL, d_bias, kRfLnEps, stream);
                    }
                    linear_bf16_f32out(cublas, stream, bias_n, bf16->map(w.to_b_w), nullptr, B_llh, LL, H, d_bias);
                }

                __half* Q_hlnd = scratch.alloc<__half>(static_cast<size_t>(H) * LL * D);
                __half* K_hlnd = scratch.alloc<__half>(static_cast<size_t>(H) * LL * D);
                {
                    ArenaScope s_proj(scratch);
                    __half* pair_n = scratch.alloc<__half>(static_cast<size_t>(LL) * d_pair);
                    if (is_row) {
                        launch_transpose_pair_ij_layernorm_to_f16(
                            pair_inout, w.norm_pair_w, w.norm_pair_b, pair_n, L, d_pair, kRfLnEps, stream);
                    } else {
                        launch_layernorm_to_f16_rf(pair_inout, w.norm_pair_w, w.norm_pair_b, pair_n, LL, d_pair, kRfLnEps, stream);
                    }
                    __half* qkvg = scratch.alloc<__half>(total_qkv * 4);
                    gemm_fp16_nn_t_fp16out(cublas, LL, 4 * HD, d_pair, pair_n, w_qkvg_f16, qkvg, 1.0f, 0.0f);
                    split_qkvg_to_hlnd_f16_kernel<<<(total_qkv + 255) / 256, 256, 0, stream>>>(
                        qkvg, Q_hlnd, K_hlnd, V_hlnd, G_f16, L, H, D);
                }

                float* attn_f32 = scratch.alloc<float>(static_cast<size_t>(H) * LL);
                int LD = L * D;
                float denom_l = sqrt_l_norm ? sqrtf(static_cast<float>(L)) : static_cast<float>(L);
                float scale = 1.0f / (denom_l * sqrtf(static_cast<float>(D)));
                gemm_fp16_strided_batched_f32out(
                    cublas, /*transA=*/false, /*transB=*/true,
                    L, L, LD,
                    Q_hlnd, LD, static_cast<int64_t>(L) * LD,
                    K_hlnd, LD, static_cast<int64_t>(L) * LD,
                    attn_f32, L, static_cast<int64_t>(LL),
                    H, scale, 0.0f);

                size_t sm_blks = rf_wave_grid_blocks(static_cast<size_t>(H) * L, 256);
                rf_add_bias_softmax_to_f16_kernel<<<sm_blks, 256, 0, stream>>>(
                    attn_f32, B_llh, attn_h16, L, H);
            }

            __half* out_hlnd = scratch.alloc<__half>(static_cast<size_t>(H) * LL * D);
            __hip_bfloat16* out_nlhd = scratch.alloc<__hip_bfloat16>(total_qkv);
            int LD = L * D;
            float one = 1.0f, zero = 0.0f;
            ROCBLAS_CHECK(rocblas_gemm_strided_batched_ex(
                cublas,
                rocblas_operation_none, rocblas_operation_none,
                LD, L, L,
                &one,
                V_hlnd, rocblas_datatype_f16_r, LD, static_cast<int64_t>(L) * LD,
                attn_h16, rocblas_datatype_f16_r, L, static_cast<int64_t>(LL),
                &zero,
                out_hlnd, rocblas_datatype_f16_r, LD, static_cast<int64_t>(L) * LD,
                out_hlnd, rocblas_datatype_f16_r, LD, static_cast<int64_t>(L) * LD,
                H,
                rocblas_datatype_f32_r,
                rocblas_gemm_algo_standard, 0, 0));

            permute_hlnd_sig_gated_bf16_kernel<__half, __half><<<(total_qkv + 255) / 256, 256, 0, stream>>>(
                out_hlnd, G_f16, w.to_g_b, out_nlhd, L, H, D, is_row, transpose_out_ni);

            linear_bf16_f32out(cublas, stream, out_nlhd, bf16->map(w.to_out_w), w.to_out_b, pair_inout,
                               LL, d_pair, HD, /*beta=*/1.0f);
            return;
        }

        __hip_bfloat16* G_bf16 = scratch.alloc<__hip_bfloat16>(total_qkv);
        __hip_bfloat16* V_hlnd = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(H) * LL * D);
        __hip_bfloat16* attn_b = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(H) * LL);

        {
            ArenaScope s_qkb(scratch);
            float* B_llh = scratch.alloc<float>(static_cast<size_t>(LL) * H);
            {
                ArenaScope s_b(scratch);
                __hip_bfloat16* bias_n = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(LL) * d_bias);
                if (is_row) {
                    launch_transpose_pair_ij_layernorm_to_bf16(
                        bias_in, w.norm_bias_w, w.norm_bias_b, bias_n, L, d_bias, kRfLnEps, stream);
                } else {
                    launch_layernorm_to_bf16(bias_in, w.norm_bias_w, w.norm_bias_b, bias_n, LL, d_bias, kRfLnEps, stream);
                }
                linear_bf16_f32out(cublas, stream, bias_n, bf16->map(w.to_b_w), nullptr, B_llh, LL, H, d_bias);
            }

            __hip_bfloat16* Q_hlnd = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(H) * LL * D);
            __hip_bfloat16* K_hlnd = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(H) * LL * D);
            {
                ArenaScope s_proj(scratch);
                __hip_bfloat16* pair_n = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(LL) * d_pair);
                if (is_row) {
                    launch_transpose_pair_ij_layernorm_to_bf16(
                        pair_inout, w.norm_pair_w, w.norm_pair_b, pair_n, L, d_pair, kRfLnEps, stream);
                } else {
                    launch_layernorm_to_bf16(pair_inout, w.norm_pair_w, w.norm_pair_b, pair_n, LL, d_pair, kRfLnEps, stream);
                }

                linear_bf16_bf16out(cublas, stream, pair_n, bf16->map(w.to_g_w), nullptr, G_bf16, LL, HD, d_pair);
                __hip_bfloat16* tmp_qkv = scratch.alloc<__hip_bfloat16>(total_qkv);
                linear_bf16_bf16out(cublas, stream, pair_n, bf16->map(w.to_q_w), nullptr, tmp_qkv, LL, HD, d_pair);
                permute_nlhd_to_hlnd_bf16_kernel<<<(total_qkv + 255) / 256, 256, 0, stream>>>(tmp_qkv, Q_hlnd, L, L, H, D);
                linear_bf16_bf16out(cublas, stream, pair_n, bf16->map(w.to_k_w), nullptr, tmp_qkv, LL, HD, d_pair);
                permute_nlhd_to_hlnd_bf16_kernel<<<(total_qkv + 255) / 256, 256, 0, stream>>>(tmp_qkv, K_hlnd, L, L, H, D);
                linear_bf16_bf16out(cublas, stream, pair_n, bf16->map(w.to_v_w), nullptr, tmp_qkv, LL, HD, d_pair);
                permute_nlhd_to_hlnd_bf16_kernel<<<(total_qkv + 255) / 256, 256, 0, stream>>>(tmp_qkv, V_hlnd, L, L, H, D);
            }

            float* attn_f32 = scratch.alloc<float>(static_cast<size_t>(H) * LL);
            int LD = L * D;
            float denom_l = sqrt_l_norm ? sqrtf(static_cast<float>(L)) : static_cast<float>(L);
            float scale = 1.0f / (denom_l * sqrtf(static_cast<float>(D)));
            gemm_bf16_strided_batched_f32out(
                cublas, /*transA=*/false, /*transB=*/true,
                L, L, LD,
                Q_hlnd, LD, static_cast<int64_t>(L) * LD,
                K_hlnd, LD, static_cast<int64_t>(L) * LD,
                attn_f32, L, static_cast<int64_t>(LL),
                H, scale, 0.0f);

            size_t sm_blks = rf_wave_grid_blocks(static_cast<size_t>(H) * L, 256);
            rf_add_bias_softmax_to_bf16_kernel<<<sm_blks, 256, 0, stream>>>(
                attn_f32, B_llh, attn_b, L, H);
        }

        float* out_hlnd = scratch.alloc<float>(static_cast<size_t>(H) * LL * D);
        __hip_bfloat16* out_nlhd = scratch.alloc<__hip_bfloat16>(total_qkv);
        int LD = L * D;
        gemm_bf16_strided_batched_f32out(
            cublas, /*transA=*/false, /*transB=*/false,
            L, LD, L,
            attn_b, L, static_cast<int64_t>(LL),
            V_hlnd, LD, static_cast<int64_t>(L) * LD,
            out_hlnd, LD, static_cast<int64_t>(L) * LD,
            H, 1.0f, 0.0f);

        permute_hlnd_sig_gated_bf16_kernel<float, __hip_bfloat16><<<(total_qkv + 255) / 256, 256, 0, stream>>>(
            out_hlnd, G_bf16, w.to_g_b, out_nlhd, L, H, D, is_row, transpose_out_ni);
        linear_bf16_f32out(cublas, stream, out_nlhd, bf16->map(w.to_out_w), w.to_out_b, pair_inout,
                           LL, d_pair, HD, /*beta=*/1.0f);
        return;
    }

    // Strict FP32 path
    float* G = scratch.alloc<float>(static_cast<size_t>(LL) * HD);
    float* V_hnld = scratch.alloc<float>(static_cast<size_t>(H) * LL * D);
    float* attn = scratch.alloc<float>(static_cast<size_t>(H) * LL);

    {
        ArenaScope s_qkb(scratch);
        float* B_llh = scratch.alloc<float>(static_cast<size_t>(LL) * H);
        {
            ArenaScope s_b(scratch);
            const float* bias_src = bias_in;
            if (is_row) {
                float* bias_t = scratch.alloc<float>(static_cast<size_t>(LL) * d_bias);
                transpose_pair_ij_kernel<<<(LL * d_bias + 255) / 256, 256, 0, stream>>>(bias_in, bias_t, L, d_bias);
                bias_src = bias_t;
            }
            float* bias_n = scratch.alloc<float>(static_cast<size_t>(LL) * d_bias);
            launch_layernorm_f32(bias_src, w.norm_bias_w, w.norm_bias_b, bias_n, LL, d_bias, kRfLnEps, stream);
            linear_f32(cublas, stream, bias_n, w.to_b_w, nullptr, B_llh, LL, H, d_bias);
        }

        float* Q_hlnd = scratch.alloc<float>(static_cast<size_t>(H) * LL * D);
        float* K_hlnd = scratch.alloc<float>(static_cast<size_t>(H) * LL * D);
        {
            ArenaScope s_proj(scratch);
            float* pair_n = scratch.alloc<float>(static_cast<size_t>(LL) * d_pair);
            {
                ArenaScope s_pt(scratch);
                const float* pair_src = pair_inout;
                if (is_row) {
                    float* pair_t = scratch.alloc<float>(static_cast<size_t>(LL) * d_pair);
                    transpose_pair_ij_kernel<<<(LL * d_pair + 255) / 256, 256, 0, stream>>>(pair_inout, pair_t, L, d_pair);
                    pair_src = pair_t;
                }
                launch_layernorm_f32(pair_src, w.norm_pair_w, w.norm_pair_b, pair_n, LL, d_pair, kRfLnEps, stream);
            }

            linear_f32(cublas, stream, pair_n, w.to_g_w, w.to_g_b, G, LL, HD, d_pair, false, true);

            float* tmp_qkv = scratch.alloc<float>(static_cast<size_t>(LL) * HD);
            linear_f32(cublas, stream, pair_n, w.to_q_w, nullptr, tmp_qkv, LL, HD, d_pair);
            permute_nlhd_to_hlnd_kernel<<<(total_qkv + 255) / 256, 256, 0, stream>>>(tmp_qkv, Q_hlnd, L, L, H, D);

            linear_f32(cublas, stream, pair_n, w.to_k_w, nullptr, tmp_qkv, LL, HD, d_pair);
            permute_nlhd_to_hlnd_kernel<<<(total_qkv + 255) / 256, 256, 0, stream>>>(tmp_qkv, K_hlnd, L, L, H, D);

            linear_f32(cublas, stream, pair_n, w.to_v_w, nullptr, tmp_qkv, LL, HD, d_pair);
            permute_nlhd_to_hnld_kernel<<<(total_qkv + 255) / 256, 256, 0, stream>>>(tmp_qkv, V_hnld, L, L, H, D);
        }

        int LD = L * D;
        float denom_l = sqrt_l_norm ? sqrtf(static_cast<float>(L)) : static_cast<float>(L);
        float scale = 1.0f / (denom_l * sqrtf(static_cast<float>(D)));
        gemm_strided_batched_f32(
            cublas, /*transA=*/false, /*transB=*/true,
            L, L, LD,
            Q_hlnd, LD, static_cast<int64_t>(L) * LD,
            K_hlnd, LD, static_cast<int64_t>(L) * LD,
            attn, L, static_cast<int64_t>(LL),
            H, scale, 0.0f);

        add_bias_to_hll_kernel<<<(H * LL + 255) / 256, 256, 0, stream>>>(attn, B_llh, L, H);
        launch_softmax_rows_f32(attn, H * L, L, stream);
    }

    float* out_hnld = scratch.alloc<float>(static_cast<size_t>(H) * LL * D);
    float* out_nlhd = scratch.alloc<float>(static_cast<size_t>(LL) * HD);
    float* out_p = scratch.alloc<float>(static_cast<size_t>(LL) * d_pair);

    for (int h = 0; h < H; ++h) {
        gemm_strided_batched_f32(
            cublas, /*transA=*/false, /*transB=*/false,
            L, D, L,
            attn + static_cast<size_t>(h) * LL, L, 0,
            V_hnld + static_cast<size_t>(h) * LL * D, D, static_cast<int64_t>(L) * D,
            out_hnld + static_cast<size_t>(h) * LL * D, D, static_cast<int64_t>(L) * D,
            L, 1.0f, 0.0f);
    }

    if (transpose_out_ni) {
        permute_hnld_to_lnhd_gated_kernel<<<(total_qkv + 255) / 256, 256, 0, stream>>>(out_hnld, G, out_nlhd, L, L, H, D);
    } else {
        permute_hnld_to_nlhd_gated_kernel<<<(total_qkv + 255) / 256, 256, 0, stream>>>(out_hnld, G, out_nlhd, L, L, H, D);
    }
    linear_f32(cublas, stream, out_nlhd, w.to_out_w, w.to_out_b, out_p, LL, d_pair, HD);

    if (is_row) {
        float* out_t = scratch.alloc<float>(static_cast<size_t>(LL) * d_pair);
        transpose_pair_ij_kernel<<<(LL * d_pair + 255) / 256, 256, 0, stream>>>(out_p, out_t, L, d_pair);
        add_inplace_kernel<<<(LL * d_pair + 255) / 256, 256, 0, stream>>>(pair_inout, out_t, LL * d_pair);
    } else {
        add_inplace_kernel<<<(LL * d_pair + 255) / 256, 256, 0, stream>>>(pair_inout, out_p, LL * d_pair);
    }
}

struct SCPredWeights {
    const float *norm_s0_w, *norm_s0_b;
    const float *norm_si_w, *norm_si_b;
    const float *lin_s0_w, *lin_s0_b;
    const float *lin_si_w, *lin_si_b;
    const float *lin1_w, *lin1_b;
    const float *lin2_w, *lin2_b;
    const float *lin3_w, *lin3_b;
    const float *lin4_w, *lin4_b;
    const float *lin_out_w, *lin_out_b;
};

inline void run_sc_pred_f32(
    cublasHandle_t cublas, cudaStream_t stream,
    const float* seq_in,
    const float* state_in,
    const SCPredWeights& w,
    float* alpha_out,
    int L, int d_msa, int d_state, int d_hidden,
    DeviceArena& scratch,
    bool inplace_relu = false) {
    float* seq_n = scratch.alloc<float>(L * d_msa);
    float* st_n = scratch.alloc<float>(L * d_state);
    float* si = scratch.alloc<float>(L * d_hidden);
    float* tmp = scratch.alloc<float>(L * d_hidden);
    float* act = scratch.alloc<float>(L * d_hidden);

    launch_layernorm_f32(seq_in, w.norm_s0_w, w.norm_s0_b, seq_n, L, d_msa, kRfLnEps, stream);
    launch_layernorm_f32(state_in, w.norm_si_w, w.norm_si_b, st_n, L, d_state, kRfLnEps, stream);
    linear_f32(cublas, stream, seq_n, w.lin_s0_w, w.lin_s0_b, si, L, d_hidden, d_msa);
    linear_f32(cublas, stream, st_n, w.lin_si_w, w.lin_si_b, tmp, L, d_hidden, d_state);
    int n = L * d_hidden;
    add_inplace_kernel<<<(n + 255) / 256, 256, 0, stream>>>(si, tmp, n);

    if (inplace_relu) {
        relu_inplace_kernel<<<(n + 255) / 256, 256, 0, stream>>>(si, n);
        linear_f32(cublas, stream, si, w.lin1_w, w.lin1_b, tmp, L, d_hidden, d_hidden, true, false);
    } else {
        CUDA_CHECK(cudaMemcpyAsync(act, si, n * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        relu_inplace_kernel<<<(n + 255) / 256, 256, 0, stream>>>(act, n);
        linear_f32(cublas, stream, act, w.lin1_w, w.lin1_b, tmp, L, d_hidden, d_hidden, true, false);
    }
    linear_f32(cublas, stream, tmp, w.lin2_w, w.lin2_b, act, L, d_hidden, d_hidden);
    add_inplace_kernel<<<(n + 255) / 256, 256, 0, stream>>>(si, act, n);

    if (inplace_relu) {
        relu_inplace_kernel<<<(n + 255) / 256, 256, 0, stream>>>(si, n);
        linear_f32(cublas, stream, si, w.lin3_w, w.lin3_b, tmp, L, d_hidden, d_hidden, true, false);
    } else {
        CUDA_CHECK(cudaMemcpyAsync(act, si, n * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        relu_inplace_kernel<<<(n + 255) / 256, 256, 0, stream>>>(act, n);
        linear_f32(cublas, stream, act, w.lin3_w, w.lin3_b, tmp, L, d_hidden, d_hidden, true, false);
    }
    linear_f32(cublas, stream, tmp, w.lin4_w, w.lin4_b, act, L, d_hidden, d_hidden);
    add_inplace_kernel<<<(n + 255) / 256, 256, 0, stream>>>(si, act, n);

    relu_inplace_kernel<<<(n + 255) / 256, 256, 0, stream>>>(si, n);
    linear_f32(cublas, stream, si, w.lin_out_w, w.lin_out_b, alpha_out, L, 20, d_hidden);
}

// ============================================================================
// Graph builders (zero DGL!)
// ============================================================================

__global__ inline void build_full_graph_edges_kernel(
    const float* __restrict__ xyz,
    const float* __restrict__ pair_e,
    int32_t* __restrict__ src_out,
    int32_t* __restrict__ dst_out,
    float* __restrict__ rel_pos_out,
    float* __restrict__ edge_feat_out,
    int L, int atom_stride, int atom_offset, int E_dim) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    int E = L * (L - 1);
    if (e >= E) return;
    int i = e / (L - 1);
    int r = e % (L - 1);
    int j = (r < i) ? r : (r + 1);

    src_out[e] = i;
    dst_out[e] = j;
    const float* pi = xyz + (static_cast<size_t>(i) * atom_stride + atom_offset) * 3;
    const float* pj = xyz + (static_cast<size_t>(j) * atom_stride + atom_offset) * 3;
    rel_pos_out[e * 3 + 0] = pj[0] - pi[0];
    rel_pos_out[e * 3 + 1] = pj[1] - pi[1];
    rel_pos_out[e * 3 + 2] = pj[2] - pi[2];

    const float* ef_src = pair_e + (static_cast<size_t>(i) * L + j) * E_dim;
    float* ef_dst = edge_feat_out + static_cast<size_t>(e) * E_dim;
    for (int c = 0; c < E_dim; ++c) ef_dst[c] = ef_src[c];
}

__global__ inline void compute_topk_adj_kernel(
    const float* __restrict__ xyz,
    const int32_t* __restrict__ idx,
    float* __restrict__ D_work,
    uint8_t* __restrict__ adj,
    int L, int atom_stride, int atom_offset, int top_k, int kmin) {
    int i = blockIdx.x;
    if (i >= L) return;
    int tid = threadIdx.x;
    int eff_k = (top_k <= 0 || top_k >= L - 1) ? (L - 1) : top_k;

    const float* pi = xyz + (static_cast<size_t>(i) * atom_stride + atom_offset) * 3;
    float xi = pi[0], yi = pi[1], zi = pi[2];
    int idxi = idx[i];
    float* row = D_work + static_cast<size_t>(i) * L;
    uint8_t* arow = adj + static_cast<size_t>(i) * L;

    for (int j = tid; j < L; j += blockDim.x) {
        if (i == j) {
            row[j] = 1e9f;
            arow[j] = 0;
        } else {
            const float* pj = xyz + (static_cast<size_t>(j) * atom_stride + atom_offset) * 3;
            float dx = xi - pj[0], dy = yi - pj[1], dz = zi - pj[2];
            int sep = abs(idx[j] - idxi);
            row[j] = sqrtf(dx * dx + dy * dy + dz * dz) + static_cast<float>(sep) * 1e-6f;
            arow[j] = (sep < kmin) ? 1 : 0;
        }
    }
    __syncthreads();

    if (eff_k == L - 1) {
        for (int j = tid; j < L; j += blockDim.x) {
            if (i != j) arow[j] = 1;
        }
        return;
    }

    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    for (int k = 0; k < eff_k; ++k) {
        float bv = FLT_MAX;
        int bj = L;
        for (int j = tid; j < L; j += blockDim.x) {
            float v = row[j];
            if (v < bv || (v == bv && j < bj)) {
                bv = v;
                bj = j;
            }
        }
        s_val[tid] = bv;
        s_idx[tid] = bj;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                if (s_val[tid + s] < s_val[tid] || (s_val[tid + s] == s_val[tid] && s_idx[tid + s] < s_idx[tid])) {
                    s_val[tid] = s_val[tid + s];
                    s_idx[tid] = s_idx[tid + s];
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            int chosen = s_idx[0];
            if (chosen < L) {
                arow[chosen] = 1;
                row[chosen] = FLT_MAX;
            }
        }
        __syncthreads();
    }
}

}  // namespace rfantibody
}  // namespace vprot
