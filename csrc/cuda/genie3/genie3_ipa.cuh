#pragma once

#include "cuda_utils.cuh"
#include "genie3_weights.cuh"
#include "tc_ops.cuh"
#include "vmm_arena.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace vprot {
namespace genie3 {

// ============================================================================
// Linear GEMM Dispatcher (FP32 exact vs BF16 Tensor Core fast) + Bias / ReLU
// ============================================================================

__global__ inline void add_bias_kernel(float* __restrict__ Y, const float* __restrict__ b, size_t M, int N) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = M * static_cast<size_t>(N);
    if (idx < tot) Y[idx] += b[idx % N];
}

__global__ inline void add_bias_relu_kernel(float* __restrict__ Y, const float* __restrict__ b, size_t M, int N) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = M * static_cast<size_t>(N);
    if (idx < tot) {
        float v = Y[idx] + (b ? b[idx % N] : 0.0f);
        Y[idx] = (v > 0.0f) ? v : 0.0f;
    }
}

__global__ inline void add_res_bias_kernel(float* __restrict__ dst, const float* __restrict__ delta,
                                           const float* __restrict__ b, size_t M, int N) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = M * static_cast<size_t>(N);
    if (idx < tot) {
        dst[idx] += delta[idx] + (b ? b[idx % N] : 0.0f);
    }
}

// Computes Y [M, N] = X [M, K] @ W^T [K, N] (+ b if add_b), or accumulates into Y if beta=1
inline void linear_op(
    cublasHandle_t cublas, cudaStream_t stream,
    const float* X, const LinearWB& lw, float* Y,
    size_t M, bool fast_mode, DeviceArena& scratch,
    float beta = 0.0f, bool apply_bias = true) {
    if (M == 0) return;
    const int N = lw.out_dim;
    const int K = lw.in_dim;
    const float alpha = 1.0f;

    if (fast_mode && lw.w_bf16 != nullptr) {
        ArenaScope sc(scratch);
        __nv_bfloat16* X_bf16 = scratch.alloc<__nv_bfloat16>(M * static_cast<size_t>(K));
        launch_cast_f32_to_bf16(X, X_bf16, M * static_cast<size_t>(K), stream);
        CUBLAS_CHECK(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N, static_cast<int>(M), K, &alpha,
            lw.w_bf16, CUDA_R_16BF, K,
            X_bf16, CUDA_R_16BF, K,
            &beta,
            Y, CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        CUBLAS_CHECK(cublasSgemm(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N, static_cast<int>(M), K, &alpha,
            lw.w, K,
            X, K,
            &beta,
            Y, N));
    }

    if (apply_bias && lw.b != nullptr) {
        size_t tot = M * static_cast<size_t>(N);
        add_bias_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(Y, lw.b, M, N);
    }
}

// ============================================================================
// Exact FP32 LayerNorm (in-place or out-of-place, eps=1e-5)
// ============================================================================

__global__ inline void layernorm_f32_kernel(
    const float* __restrict__ X,
    const float* __restrict__ W,
    const float* __restrict__ B,
    float* __restrict__ Y,
    size_t rows, int C, float eps) {
    size_t r = static_cast<size_t>(blockIdx.x);
    if (r >= rows) return;
    const float* xr = X + r * static_cast<size_t>(C);
    float* yr = Y + r * static_cast<size_t>(C);

    __shared__ float smem[32];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nwarps = blockDim.x >> 5;

    float sum = 0.0f;
    for (int i = tid; i < C; i += blockDim.x) sum += xr[i];
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        sum = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
        if (lane == 0) smem[0] = sum / static_cast<float>(C);
    }
    __syncthreads();
    float mean = smem[0];

    float vsum = 0.0f;
    for (int i = tid; i < C; i += blockDim.x) {
        float d = xr[i] - mean;
        vsum += d * d;
    }
    for (int o = 16; o > 0; o >>= 1) vsum += __shfl_down_sync(0xffffffff, vsum, o);
    if (lane == 0) smem[wid] = vsum;
    __syncthreads();
    if (wid == 0) {
        vsum = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) vsum += __shfl_down_sync(0xffffffff, vsum, o);
        if (lane == 0) smem[0] = 1.0f / sqrtf(vsum / static_cast<float>(C) + eps);
    }
    __syncthreads();
    float inv = smem[0];

    for (int i = tid; i < C; i += blockDim.x) {
        float v = (xr[i] - mean) * inv;
        if (W) v *= W[i];
        if (B) v += B[i];
        yr[i] = v;
    }
}

inline void launch_layernorm_f32(
    const float* X, const LayerNormWB& ln, float* Y, size_t rows, cudaStream_t stream, float eps = 1e-5f) {
    if (rows == 0) return;
    int threads = (ln.dim <= 128) ? 128 : 256;
    layernorm_f32_kernel<<<static_cast<unsigned>(rows), threads, 0, stream>>>(X, ln.w, ln.b, Y, rows, ln.dim, eps);
}

// ============================================================================
// Padding, Slicing, Masking, Outer-Sum Helpers
// ============================================================================

__global__ inline void mask_single_and_pad_global_kernel(
    const float* __restrict__ si_raw,    // [B, N, 384]
    const int32_t* __restrict__ tok_mask,// [N]
    float* __restrict__ si_masked,       // [B, N, 384] (si_init)
    float* __restrict__ si_g_out,        // [B, N + G, 384]
    int B, int N, int G, int C) {
    int N_g = N + G;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(B) * N_g * C;
    if (idx >= tot) return;
    int c = static_cast<int>(idx % C);
    size_t tok = idx / C;
    int b = static_cast<int>(tok / N_g);
    int gi = static_cast<int>(tok - static_cast<size_t>(b) * N_g);
    if (gi < G) {
        si_g_out[idx] = 0.0f;
    } else {
        int i = gi - G;
        size_t src_idx = (static_cast<size_t>(b) * N + i) * C + c;
        float v = (tok_mask[i] != 0) ? si_raw[src_idx] : 0.0f;
        si_masked[src_idx] = v;
        si_g_out[idx] = v;
    }
}

__global__ inline void slice_global_single_kernel(
    const float* __restrict__ si_g, float* __restrict__ si_out,
    int B, int N, int G, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(B) * N * C;
    if (idx >= tot) return;
    int c = static_cast<int>(idx % C);
    size_t tok = idx / C;
    int b = static_cast<int>(tok / N);
    int i = static_cast<int>(tok - static_cast<size_t>(b) * N);
    si_out[idx] = si_g[(static_cast<size_t>(b) * (N + G) + (i + G)) * C + c];
}

__global__ inline void slice_global_pair_kernel(
    const float* __restrict__ zij_g, float* __restrict__ zij_out,
    int B, int N, int G, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(B) * N * N * C;
    if (idx >= tot) return;
    int c = static_cast<int>(idx % C);
    size_t rem = idx / C;
    size_t NN = static_cast<size_t>(N) * N;
    int b = static_cast<int>(rem / NN);
    rem -= static_cast<size_t>(b) * NN;
    int i = static_cast<int>(rem / N);
    int j = static_cast<int>(rem - static_cast<size_t>(i) * N);
    int N_g = N + G;
    zij_out[idx] = zij_g[((static_cast<size_t>(b) * N_g + (i + G)) * N_g + (j + G)) * C + c];
}

__global__ inline void mask_single_f32_kernel(
    float* __restrict__ s, const float* __restrict__ mask, int B, int N, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(B) * N * C;
    if (idx >= tot) return;
    int i = static_cast<int>((idx / C) % N);
    if (mask[i] == 0.0f) s[idx] = 0.0f;
}

__global__ inline void mask_pair_f32_kernel(
    float* __restrict__ p, const float* __restrict__ pair_mask, int B, int N, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t NN = static_cast<size_t>(N) * N;
    size_t tot = static_cast<size_t>(B) * NN * C;
    if (idx >= tot) return;
    size_t ij = (idx / C) % NN;
    if (pair_mask[ij] == 0.0f) p[idx] = 0.0f;
}

__global__ inline void add_outer_sum_to_pair_kernel(
    float* __restrict__ p,
    const float* __restrict__ pi, // [B, N, C]
    const float* __restrict__ pj, // [B, N, C]
    int B, int N, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t NN = static_cast<size_t>(N) * N;
    size_t tot = static_cast<size_t>(B) * NN * C;
    if (idx >= tot) return;
    int c = static_cast<int>(idx % C);
    size_t rem = idx / C;
    int b = static_cast<int>(rem / NN);
    rem -= static_cast<size_t>(b) * NN;
    int i = static_cast<int>(rem / N);
    int j = static_cast<int>(rem - static_cast<size_t>(i) * N);
    p[idx] += pi[(static_cast<size_t>(b) * N + i) * C + c]
            + pj[(static_cast<size_t>(b) * N + j) * C + c];
}

// ============================================================================
// Exact FP32 Triangle Multiplicative Update & PairTransition (for --exact mode)
// ============================================================================

__global__ inline void trimul_gate_transpose_kernel(
    const float* __restrict__ ap, const float* __restrict__ ag,
    const float* __restrict__ bp, const float* __restrict__ bg,
    const float* __restrict__ pair_mask, // [N*N]
    float* __restrict__ A_cnn,           // [B, C, N, N]
    float* __restrict__ B_cnn,           // [B, C, N, N]
    int B, int N, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t NN = static_cast<size_t>(N) * N;
    size_t tot = static_cast<size_t>(B) * NN * C;
    if (idx >= tot) return;
    int c = static_cast<int>(idx % C);
    size_t rem = idx / C;
    int b = static_cast<int>(rem / NN);
    size_t ij = rem - static_cast<size_t>(b) * NN;
    float m = pair_mask[ij];
    float sa = 1.0f / (1.0f + expf(-ag[idx]));
    float sb = 1.0f / (1.0f + expf(-bg[idx]));
    size_t dst = (static_cast<size_t>(b) * C + c) * NN + ij;
    A_cnn[dst] = ap[idx] * sa * m;
    B_cnn[dst] = bp[idx] * sb * m;
}

__global__ inline void trimul_untranspose_kernel(
    const float* __restrict__ C_cnn, // [B, C, N, N]
    float* __restrict__ X_nnc,       // [B, N, N, C]
    int B, int N, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t NN = static_cast<size_t>(N) * N;
    size_t tot = static_cast<size_t>(B) * NN * C;
    if (idx >= tot) return;
    int c = static_cast<int>(idx % C);
    size_t rem = idx / C;
    int b = static_cast<int>(rem / NN);
    size_t ij = rem - static_cast<size_t>(b) * NN;
    X_nnc[idx] = C_cnn[(static_cast<size_t>(b) * C + c) * NN + ij];
}

__global__ inline void trimul_out_gate_resadd_kernel(
    float* __restrict__ z,
    const float* __restrict__ x,
    const float* __restrict__ g,
    size_t tot) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < tot) {
        float sg = 1.0f / (1.0f + expf(-g[idx]));
        z[idx] += x[idx] * sg;
    }
}

inline void run_trimul_resadd(
    cublasHandle_t cublas, cudaStream_t stream,
    float* d_z, const float* d_pair_mask,
    const TriMulWeights& tm, int B, int N, bool outgoing,
    bool fast_mode, DeviceArena& scratch) {
    const int C = 128;
    const size_t NN = static_cast<size_t>(N) * N;

    if (fast_mode && tm.has_fused) {
        for (int b = 0; b < B; ++b) {
            vprot::detail::launch_fused_trimul_impl<128, 128, true>(
                cublas, stream,
                d_z + static_cast<size_t>(b) * NN * C,
                d_pair_mask,
                tm.ln_in.w, tm.ln_in.b,
                tm.ln_out.w, tm.ln_out.b,
                tm.fused, N, outgoing, 1.0f, 1e-5f, scratch);
        }
        return;
    }

    // Strict IEEE FP32 path (--exact)
    ArenaScope sc(scratch);
    const size_t BNN = static_cast<size_t>(B) * NN;
    const size_t tot = BNN * C;

    float* z_ln = scratch.alloc<float>(tot);
    float* ap   = scratch.alloc<float>(tot);
    float* ag   = scratch.alloc<float>(tot);
    float* bp   = scratch.alloc<float>(tot);
    float* bg   = scratch.alloc<float>(tot);
    float* A_c  = scratch.alloc<float>(tot);
    float* B_c  = scratch.alloc<float>(tot);
    float* C_c  = scratch.alloc<float>(tot);

    launch_layernorm_f32(d_z, tm.ln_in, z_ln, BNN, stream, 1e-5f);
    linear_op(cublas, stream, z_ln, tm.a_p, ap, BNN, false, scratch);
    linear_op(cublas, stream, z_ln, tm.a_g, ag, BNN, false, scratch);
    linear_op(cublas, stream, z_ln, tm.b_p, bp, BNN, false, scratch);
    linear_op(cublas, stream, z_ln, tm.b_g, bg, BNN, false, scratch);

    trimul_gate_transpose_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
        ap, ag, bp, bg, d_pair_mask, A_c, B_c, B, N, C);

    float alpha = 1.0f, beta = 0.0f;
    long long stride = static_cast<long long>(NN);
    if (outgoing) {
        // Row-major C[i,j] = sum_k A[i,k] * B[j,k] => col-major C^T = B^T @ A => OP_T(B), OP_N(A)
        CUBLAS_CHECK(cublasSgemmStridedBatched(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N, N, N, &alpha,
            B_c, N, stride,
            A_c, N, stride,
            &beta,
            C_c, N, stride,
            B * C));
    } else {
        // Row-major C[i,j] = sum_k A[k,i] * B[k,j] => col-major C^T = B @ A^T => OP_N(B), OP_T(A)
        CUBLAS_CHECK(cublasSgemmStridedBatched(
            cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            N, N, N, &alpha,
            B_c, N, stride,
            A_c, N, stride,
            &beta,
            C_c, N, stride,
            B * C));
    }

    // Reuse ap/ag/bp buffers for x_nnc, x_ln, g_out
    trimul_untranspose_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(C_c, ap, B, N, C);
    launch_layernorm_f32(ap, tm.ln_out, ag, BNN, stream, 1e-5f);
    linear_op(cublas, stream, ag, tm.z, bp, BNN, false, scratch);
    linear_op(cublas, stream, z_ln, tm.g, bg, BNN, false, scratch);
    trimul_out_gate_resadd_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(d_z, bp, bg, tot);
}

inline void run_pair_transition_resadd(
    cublasHandle_t cublas, cudaStream_t stream,
    float* d_z, const float* d_pair_mask,
    const PairTransitionWeights& pt, int B, int N,
    bool fast_mode, DeviceArena& scratch) {
    const size_t BNN = static_cast<size_t>(B) * N * N;
    if (fast_mode && pt.fused != nullptr) {
        launch_fused_transition_resadd(stream, d_z, pt.ln.w, pt.ln.b, *pt.fused, BNN, 1e-5f);
        size_t tot = BNN * 128;
        mask_pair_f32_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(d_z, d_pair_mask, B, N, 128);
        return;
    }

    ArenaScope sc(scratch);
    float* z_ln = scratch.alloc<float>(BNN * 128);
    float* h    = scratch.alloc<float>(BNN * 512);
    float* out  = scratch.alloc<float>(BNN * 128);
    launch_layernorm_f32(d_z, pt.ln, z_ln, BNN, stream, 1e-5f);
    linear_op(cublas, stream, z_ln, pt.l1, h, BNN, false, scratch, 0.0f, false);
    add_bias_relu_kernel<<<(BNN * 512 + 255) / 256, 256, 0, stream>>>(h, pt.l1.b, BNN, 512);
    linear_op(cublas, stream, h, pt.l2, out, BNN, false, scratch);
    // z = (z + out * mask) * mask == (z + out) * mask since z already masked
    size_t tot = BNN * 128;
    add_res_bias_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(d_z, out, nullptr, BNN, 128);
    mask_pair_f32_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(d_z, d_pair_mask, B, N, 128);
}

// ============================================================================
// StructureTransition (1-layer 3-Linear ReLU MLP + residual + LayerNorm)
// ============================================================================

inline void run_structure_transition(
    cublasHandle_t cublas, cudaStream_t stream,
    float* d_s, const StructTransitionWeights& st,
    size_t rows, bool fast_mode, DeviceArena& scratch) {
    ArenaScope sc(scratch);
    const int C = 384;
    float* h1 = scratch.alloc<float>(rows * C);
    float* h2 = scratch.alloc<float>(rows * C);

    linear_op(cublas, stream, d_s, st.l1, h1, rows, fast_mode, scratch, 0.0f, false);
    add_bias_relu_kernel<<<(rows * C + 255) / 256, 256, 0, stream>>>(h1, st.l1.b, rows, C);

    linear_op(cublas, stream, h1, st.l2, h2, rows, fast_mode, scratch, 0.0f, false);
    add_bias_relu_kernel<<<(rows * C + 255) / 256, 256, 0, stream>>>(h2, st.l2.b, rows, C);

    // d_s += l3(h2)
    linear_op(cublas, stream, h2, st.l3, d_s, rows, fast_mode, scratch, 1.0f, true);
    launch_layernorm_f32(d_s, st.ln, d_s, rows, stream, 1e-5f);
}

// ============================================================================
// Invariant Point Attention & Reduced IPA Kernels (H=12, C_hid=16, C_z=128)
// ============================================================================

// Shared Pair Term Kernel for BOTH ReducedIPA (offset=192, Fw=1728) & FullIPA (offset=576, Fw=2112)
// One CTA (128 threads, 1 per c) per (b, q): reads z[b, q, k, c] ONCE for all 12 heads!
constexpr int kIpaKt = 256;
__global__ inline void ipa_pair_term_kernel(
    const float* __restrict__ attn,  // [B, N, 12, N]
    const float* __restrict__ z,     // [B, N, N, 128]
    float* __restrict__ concat_out,  // [B, N, Fw]
    int B, int N, int Fw, int pair_offset) {
    __shared__ float as[12][kIpaKt];
    int bq = blockIdx.x;
    if (bq >= B * N) return;
    int b = bq / N;
    int q = bq - b * N;
    int c = threadIdx.x; // 0..127

    float acc[12];
    #pragma unroll
    for (int h = 0; h < 12; ++h) acc[h] = 0.0f;

    const float* attn_bq = attn + static_cast<size_t>(bq) * 12 * N;
    const float* z_bq = z + (static_cast<size_t>(b) * N + q) * N * 128 + c;

    for (int k0 = 0; k0 < N; k0 += kIpaKt) {
        int kt = min(kIpaKt, N - k0);
        for (int t = c; t < 12 * kt; t += 128) {
            int h = t / kt;
            int k = t - h * kt;
            as[h][k] = __ldg(attn_bq + static_cast<size_t>(h) * N + k0 + k);
        }
        __syncthreads();
        const float* zk = z_bq + static_cast<size_t>(k0) * 128;
        #pragma unroll 8
        for (int k = 0; k < kt; ++k) {
            float zv = __ldg(zk + static_cast<size_t>(k) * 128);
            #pragma unroll
            for (int h = 0; h < 12; ++h) {
                acc[h] += as[h][k] * zv;
            }
        }
        __syncthreads();
    }

    float* dst = concat_out + static_cast<size_t>(bq) * Fw + pair_offset + c;
    #pragma unroll
    for (int h = 0; h < 12; ++h) {
        dst[h * 128] = acc[h];
    }
}

// ReducedIPA attention weights: 1 warp per (b, q, h), H=12, C_hid=16
// a[b, q, h, k] = softmax_k( sqrt(1/32)*(q.k) + sqrt(1/2)*b[b,q,k,h] + 1e5*(mask[q]*mask[k]-1) )
__global__ inline void reduced_ipa_attn_kernel(
    const float* __restrict__ q_all,  // [B, N, 12, 16]
    const float* __restrict__ kv_all, // [B, N, 12, 32] (k=0..15, v=16..31)
    const float* __restrict__ b_all,  // [B, N, N, 12]
    const float* __restrict__ mask,   // [N]
    float* __restrict__ attn_out,     // [B, N, 12, N]
    int B, int N) {
    __shared__ float srow[8][512];
    size_t wid = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (wid >= static_cast<size_t>(B) * N * 12) return;

    int h = static_cast<int>(wid % 12);
    size_t bq = wid / 12;
    int b = static_cast<int>(bq / N);
    int q = static_cast<int>(bq - static_cast<size_t>(b) * N);

    const float4* q4 = reinterpret_cast<const float4*>(q_all + (bq * 12 + h) * 16);
    float4 qv0 = __ldg(q4 + 0);
    float4 qv1 = __ldg(q4 + 1);
    float4 qv2 = __ldg(q4 + 2);
    float4 qv3 = __ldg(q4 + 3);

    float mq = __ldg(mask + q);
    constexpr float kScaleQK = 0.17677669529663689f; // sqrt(1 / 32)
    constexpr float kScaleB  = 0.70710678118654752f; // sqrt(1 / 2)

    float* row = attn_out + wid * N;
    float* sr = (N <= 512) ? srow[warp] : row;
    float mx = -1e30f;

    const float* kv_b = kv_all + static_cast<size_t>(b) * N * 384 + h * 32;
    const float* b_bq = b_all + (static_cast<size_t>(b) * N + q) * N * 12 + h;

    for (int k = lane; k < N; k += 32) {
        const float4* k4 = reinterpret_cast<const float4*>(kv_b + static_cast<size_t>(k) * 384);
        float4 kv0 = __ldg(k4 + 0);
        float4 kv1 = __ldg(k4 + 1);
        float4 kv2 = __ldg(k4 + 2);
        float4 kv3 = __ldg(k4 + 3);
        float dot = qv0.x * kv0.x + qv0.y * kv0.y + qv0.z * kv0.z + qv0.w * kv0.w
                  + qv1.x * kv1.x + qv1.y * kv1.y + qv1.z * kv1.z + qv1.w * kv1.w
                  + qv2.x * kv2.x + qv2.y * kv2.y + qv2.z * kv2.z + qv2.w * kv2.w
                  + qv3.x * kv3.x + qv3.y * kv3.y + qv3.z * kv3.z + qv3.w * kv3.w;
        float s = kScaleQK * dot + kScaleB * __ldg(b_bq + static_cast<size_t>(k) * 12);
        float mpair = mq * __ldg(mask + k);
        s += 1e5f * (mpair - 1.0f);
        sr[k] = s;
        mx = fmaxf(mx, s);
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));

    float sum = 0.0f;
    for (int k = lane; k < N; k += 32) {
        float e = expf(sr[k] - mx);
        sr[k] = e;
        sum += e;
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
    float inv_sum = 1.0f / sum;
    for (int k = lane; k < N; k += 32) {
        row[k] = sr[k] * inv_sum;
    }
}

// ReducedIPA scalar value output: 1 warp per (b, q, h), lanes 0..15 accumulate v[0..15]
__global__ inline void reduced_ipa_v_out_kernel(
    const float* __restrict__ attn,   // [B, N, 12, N]
    const float* __restrict__ kv_all, // [B, N, 12, 32] (v = +16)
    float* __restrict__ concat_out,   // [B, N, 1728]
    int B, int N) {
    size_t wid = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (wid >= static_cast<size_t>(B) * N * 12 || lane >= 16) return;
    int h = static_cast<int>(wid % 12);
    size_t bq = wid / 12;
    int b = static_cast<int>(bq / N);

    const float* a = attn + wid * N;
    const float* v_b = kv_all + static_cast<size_t>(b) * N * 384 + h * 32 + 16 + lane;
    float acc = 0.0f;
    #pragma unroll 8
    for (int k = 0; k < N; ++k) {
        acc += __ldg(a + k) * __ldg(v_b + static_cast<size_t>(k) * 384);
    }
    concat_out[bq * 1728 + h * 16 + lane] = acc;
}

inline void run_reduced_ipa_resadd(
    cublasHandle_t cublas, cudaStream_t stream,
    float* d_s, const float* d_z, const float* d_mask,
    const ReducedIPAWeights& w, int B, int N,
    bool fast_mode, DeviceArena& scratch) {
    ArenaScope sc(scratch);
    const size_t BN = static_cast<size_t>(B) * N;
    const size_t BNN = BN * N;

    float* d_q   = scratch.alloc<float>(BN * 192);
    float* d_kv  = scratch.alloc<float>(BN * 384);
    float* d_b   = scratch.alloc<float>(BNN * 12);
    float* d_att = scratch.alloc<float>(BN * 12 * N);
    float* d_cat = scratch.alloc<float>(BN * 1728);

    linear_op(cublas, stream, d_s, w.q, d_q, BN, fast_mode, scratch);
    linear_op(cublas, stream, d_s, w.kv, d_kv, BN, fast_mode, scratch);
    linear_op(cublas, stream, d_z, w.b, d_b, BNN, fast_mode, scratch);

    size_t n_warps = BN * 12;
    int blocks = static_cast<int>((n_warps + 7) / 8);
    reduced_ipa_attn_kernel<<<blocks, 256, 0, stream>>>(d_q, d_kv, d_b, d_mask, d_att, B, N);
    reduced_ipa_v_out_kernel<<<blocks, 256, 0, stream>>>(d_att, d_kv, d_cat, B, N);
    ipa_pair_term_kernel<<<static_cast<unsigned>(BN), 128, 0, stream>>>(d_att, d_z, d_cat, B, N, 1728, 192);

    linear_op(cublas, stream, d_cat, w.out, d_s, BN, fast_mode, scratch, 1.0f, true);
}

// ============================================================================
// Full SE(3) Invariant Point Attention (H=12, C_hid=16, P_q=4, P_v=8, C_z=128)
// ============================================================================

__device__ __forceinline__ void apply_rigid(const float* f, float px, float py, float pz,
                                            float& ox, float& oy, float& oz) {
    ox = f[0] * px + f[1] * py + f[2] * pz + f[9];
    oy = f[3] * px + f[4] * py + f[5] * pz + f[10];
    oz = f[6] * px + f[7] * py + f[8] * pz + f[11];
}

__device__ __forceinline__ void invert_apply_rigid(const float* f, float gx, float gy, float gz,
                                                   float& ox, float& oy, float& oz) {
    float dx = gx - f[9];
    float dy = gy - f[10];
    float dz = gz - f[11];
    ox = f[0] * dx + f[3] * dy + f[6] * dz;
    oy = f[1] * dx + f[4] * dy + f[7] * dz;
    oz = f[2] * dx + f[5] * dy + f[8] * dz;
}

// Unpacks OpenFold's [all X | all Y | all Z] point projections and applies rigid frames:
// q_raw [B*N, 144] -> q_pts [B*N, 12, 4, 3]
// kv_raw [B*N, 432] -> k_pts [B*N, 12, 4, 3], v_pts [B*N, 12, 8, 3]
__global__ inline void ipa_transform_points_kernel(
    const float* __restrict__ q_raw,  // [BN, 144]
    const float* __restrict__ kv_raw, // [BN, 432]
    const float* __restrict__ frames, // [BN, 12]
    float* __restrict__ q_pts,        // [BN, 12, 4, 3]
    float* __restrict__ k_pts,        // [BN, 12, 4, 3]
    float* __restrict__ v_pts,        // [BN, 12, 8, 3]
    size_t BN) {
    size_t tok = static_cast<size_t>(blockIdx.x);
    if (tok >= BN) return;
    int tid = threadIdx.x; // 0..191 (48 q_pts + 144 kv_pts)
    const float* f = frames + tok * 12;

    if (tid < 48) {
        const float* qr = q_raw + tok * 144;
        float ox, oy, oz;
        apply_rigid(f, qr[tid], qr[48 + tid], qr[96 + tid], ox, oy, oz);
        float* dst = q_pts + tok * 144 + tid * 3;
        dst[0] = ox; dst[1] = oy; dst[2] = oz;
    } else if (tid < 192) {
        int idx = tid - 48; // 0..143 -> h = idx / 12, p = idx % 12
        const float* kvr = kv_raw + tok * 432;
        float ox, oy, oz;
        apply_rigid(f, kvr[idx], kvr[144 + idx], kvr[288 + idx], ox, oy, oz);
        int h = idx / 12;
        int p = idx - h * 12;
        if (p < 4) {
            float* dst = k_pts + tok * 144 + (h * 4 + p) * 3;
            dst[0] = ox; dst[1] = oy; dst[2] = oz;
        } else {
            float* dst = v_pts + tok * 288 + (h * 8 + (p - 4)) * 3;
            dst[0] = ox; dst[1] = oy; dst[2] = oz;
        }
    }
}

// Full IPA attention weights: 1 warp per (b, q, h), H=12, C_hid=16, P_q=4
__global__ inline void full_ipa_attn_kernel(
    const float* __restrict__ q_all,  // [B, N, 12, 16]
    const float* __restrict__ kv_all, // [B, N, 12, 32]
    const float* __restrict__ q_pts,  // [B, N, 12, 4, 3]
    const float* __restrict__ k_pts,  // [B, N, 12, 4, 3]
    const float* __restrict__ b_all,  // [B, N, N, 12]
    const float* __restrict__ gamma,  // [12] = softplus(hw) * sqrt(1/54)
    const float* __restrict__ mask,   // [N] (token_struct_frame_mask)
    float* __restrict__ attn_out,     // [B, N, 12, N]
    int B, int N) {
    __shared__ float srow[8][512];
    size_t wid = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (wid >= static_cast<size_t>(B) * N * 12) return;

    int h = static_cast<int>(wid % 12);
    size_t bq = wid / 12;
    int b = static_cast<int>(bq / N);
    int q = static_cast<int>(bq - static_cast<size_t>(b) * N);

    const float4* q4 = reinterpret_cast<const float4*>(q_all + (bq * 12 + h) * 16);
    float4 qv0 = __ldg(q4 + 0);
    float4 qv1 = __ldg(q4 + 1);
    float4 qv2 = __ldg(q4 + 2);
    float4 qv3 = __ldg(q4 + 3);

    const float4* qp4 = reinterpret_cast<const float4*>(q_pts + (bq * 12 + h) * 12);
    float4 qp0 = __ldg(qp4 + 0);
    float4 qp1 = __ldg(qp4 + 1);
    float4 qp2 = __ldg(qp4 + 2);

    float gh = __ldg(gamma + h);
    float mq = __ldg(mask + q);
    constexpr float kScaleQK = 0.14433756729740643f; // sqrt(1 / 48)
    constexpr float kScaleB  = 0.57735026918962573f; // sqrt(1 / 3)

    float* row = attn_out + wid * N;
    float* sr = (N <= 512) ? srow[warp] : row;
    float mx = -1e30f;

    const float* kv_b = kv_all + static_cast<size_t>(b) * N * 384 + h * 32;
    const float* kp_b = k_pts + static_cast<size_t>(b) * N * 144 + h * 12;
    const float* b_bq = b_all + (static_cast<size_t>(b) * N + q) * N * 12 + h;

    for (int k = lane; k < N; k += 32) {
        const float4* k4 = reinterpret_cast<const float4*>(kv_b + static_cast<size_t>(k) * 384);
        float4 kv0 = __ldg(k4 + 0);
        float4 kv1 = __ldg(k4 + 1);
        float4 kv2 = __ldg(k4 + 2);
        float4 kv3 = __ldg(k4 + 3);
        float dot = qv0.x * kv0.x + qv0.y * kv0.y + qv0.z * kv0.z + qv0.w * kv0.w
                  + qv1.x * kv1.x + qv1.y * kv1.y + qv1.z * kv1.z + qv1.w * kv1.w
                  + qv2.x * kv2.x + qv2.y * kv2.y + qv2.z * kv2.z + qv2.w * kv2.w
                  + qv3.x * kv3.x + qv3.y * kv3.y + qv3.z * kv3.z + qv3.w * kv3.w;

        const float4* kp4 = reinterpret_cast<const float4*>(kp_b + static_cast<size_t>(k) * 144);
        float4 kp0 = __ldg(kp4 + 0);
        float4 kp1 = __ldg(kp4 + 1);
        float4 kp2 = __ldg(kp4 + 2);
        float d2 = 0.0f;
        float dx, dy, dz;
        dx = qp0.x - kp0.x; dy = qp0.y - kp0.y; dz = qp0.z - kp0.z; d2 += dx * dx + dy * dy + dz * dz;
        dx = qp0.w - kp0.w; dy = qp1.x - kp1.x; dz = qp1.y - kp1.y; d2 += dx * dx + dy * dy + dz * dz;
        dx = qp1.z - kp1.z; dy = qp1.w - kp1.w; dz = qp2.x - kp2.x; d2 += dx * dx + dy * dy + dz * dz;
        dx = qp2.y - kp2.y; dy = qp2.z - kp2.z; dz = qp2.w - kp2.w; d2 += dx * dx + dy * dy + dz * dz;

        float s = kScaleQK * dot + kScaleB * __ldg(b_bq + static_cast<size_t>(k) * 12)
                - 0.5f * gh * d2;
        float mpair = mq * __ldg(mask + k);
        s += 1e5f * (mpair - 1.0f);
        sr[k] = s;
        mx = fmaxf(mx, s);
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));

    float sum = 0.0f;
    for (int k = lane; k < N; k += 32) {
        float e = expf(sr[k] - mx);
        sr[k] = e;
        sum += e;
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
    float inv_sum = 1.0f / sum;
    for (int k = lane; k < N; k += 32) {
        row[k] = sr[k] * inv_sum;
    }
}

// Full IPA scalar + point output: 1 warp per (b, q, h), lanes 0..15 scalar v, lanes 16..31 & 24..31 point v (24 floats)
__global__ inline void full_ipa_scalar_point_out_kernel(
    const float* __restrict__ attn,   // [B, N, 12, N]
    const float* __restrict__ kv_all, // [B, N, 12, 32] (v = +16)
    const float* __restrict__ v_pts,  // [B, N, 12, 8, 3]
    const float* __restrict__ frames, // [B, N, 12]
    float* __restrict__ concat_out,   // [B, N, 2112]
    int B, int N) {
    __shared__ float sp[8][24];
    size_t wid = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (wid >= static_cast<size_t>(B) * N * 12) return;

    int h = static_cast<int>(wid % 12);
    size_t bq = wid / 12;
    int b = static_cast<int>(bq / N);

    const float* a = attn + wid * N;
    const float* p0 = (lane < 16)
        ? (kv_all + static_cast<size_t>(b) * N * 384 + h * 32 + 16 + lane)
        : (v_pts + static_cast<size_t>(b) * N * 288 + h * 24 + (lane - 16));
    const float* p1 = v_pts + static_cast<size_t>(b) * N * 288 + h * 24 + (lane - 8);
    int st0 = (lane < 16) ? 384 : 288;
    int st1 = 288;

    float g0 = 0.0f, g1 = 0.0f;
    #pragma unroll 8
    for (int k = 0; k < N; ++k) {
        float ak = __ldg(a + k);
        g0 += ak * __ldg(p0 + static_cast<size_t>(k) * st0);
        if (lane >= 24) g1 += ak * __ldg(p1 + static_cast<size_t>(k) * st1);
    }

    float* dst = concat_out + bq * 2112;
    if (lane < 16) {
        dst[h * 16 + lane] = g0;
    } else {
        sp[warp][lane - 16] = g0;
    }
    if (lane >= 24) {
        sp[warp][lane - 8] = g1;
    }
    __syncwarp();

    if (lane < 8) {
        int p = lane;
        float lx, ly, lz;
        invert_apply_rigid(frames + bq * 12,
                           sp[warp][p * 3 + 0], sp[warp][p * 3 + 1], sp[warp][p * 3 + 2],
                           lx, ly, lz);
        int idx = h * 8 + p;
        dst[192 + idx]       = lx;
        dst[192 + 96 + idx]  = ly;
        dst[192 + 192 + idx] = lz;
        dst[192 + 288 + idx] = sqrtf(lx * lx + ly * ly + lz * lz + 1e-8f);
    }
}

inline void run_full_ipa_resadd(
    cublasHandle_t cublas, cudaStream_t stream,
    float* d_s, const float* d_z, const float* d_frames, const float* d_frame_mask,
    const FullIPAWeights& w, int B, int N,
    bool fast_mode, DeviceArena& scratch) {
    ArenaScope sc(scratch);
    const size_t BN = static_cast<size_t>(B) * N;
    const size_t BNN = BN * N;

    float* d_q      = scratch.alloc<float>(BN * 192);
    float* d_kv     = scratch.alloc<float>(BN * 384);
    float* d_q_raw  = scratch.alloc<float>(BN * 144);
    float* d_kv_raw = scratch.alloc<float>(BN * 432);
    float* d_q_pts  = scratch.alloc<float>(BN * 144);
    float* d_k_pts  = scratch.alloc<float>(BN * 144);
    float* d_v_pts  = scratch.alloc<float>(BN * 288);
    float* d_b      = scratch.alloc<float>(BNN * 12);
    float* d_att    = scratch.alloc<float>(BN * 12 * N);
    float* d_cat    = scratch.alloc<float>(BN * 2112);

    linear_op(cublas, stream, d_s, w.q, d_q, BN, fast_mode, scratch);
    linear_op(cublas, stream, d_s, w.kv, d_kv, BN, fast_mode, scratch);
    linear_op(cublas, stream, d_s, w.q_pts, d_q_raw, BN, fast_mode, scratch);
    linear_op(cublas, stream, d_s, w.kv_pts, d_kv_raw, BN, fast_mode, scratch);
    linear_op(cublas, stream, d_z, w.b, d_b, BNN, fast_mode, scratch);

    ipa_transform_points_kernel<<<static_cast<unsigned>(BN), 192, 0, stream>>>(
        d_q_raw, d_kv_raw, d_frames, d_q_pts, d_k_pts, d_v_pts, BN);

    size_t n_warps = BN * 12;
    int blocks = static_cast<int>((n_warps + 7) / 8);
    full_ipa_attn_kernel<<<blocks, 256, 0, stream>>>(
        d_q, d_kv, d_q_pts, d_k_pts, d_b, w.gamma, d_frame_mask, d_att, B, N);
    full_ipa_scalar_point_out_kernel<<<blocks, 256, 0, stream>>>(
        d_att, d_kv, d_v_pts, d_frames, d_cat, B, N);
    ipa_pair_term_kernel<<<static_cast<unsigned>(BN), 128, 0, stream>>>(
        d_att, d_z, d_cat, B, N, 2112, 576);

    linear_op(cublas, stream, d_cat, w.out, d_s, BN, fast_mode, scratch, 1.0f, true);
}

// ============================================================================
// BackboneUpdate + SE(3) Frame Composition (backbone_update.py + affine_utils.py)
// ============================================================================

__global__ inline void backbone_update_compose_kernel(
    const float* __restrict__ params, // [BN, 6] = [b, c, d, tx, ty, tz]
    float* __restrict__ frames,       // [BN, 12] in/out
    size_t BN) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= BN) return;

    const float* p = params + idx * 6;
    float b = p[0], c = p[1], d = p[2];
    float tx = p[3], ty = p[4], tz = p[5];

    float inv_n = 1.0f / sqrtf(1.0f + b * b + c * c + d * d);
    float qa = inv_n;
    float qb = b * inv_n;
    float qc = c * inv_n;
    float qd = d * inv_n;

    float d00 = qa * qa + qb * qb - qc * qc - qd * qd;
    float d01 = 2.0f * (qb * qc - qa * qd);
    float d02 = 2.0f * (qb * qd + qa * qc);
    float d10 = 2.0f * (qb * qc + qa * qd);
    float d11 = qa * qa - qb * qb + qc * qc - qd * qd;
    float d12 = 2.0f * (qc * qd - qa * qb);
    float d20 = 2.0f * (qb * qd - qa * qc);
    float d21 = 2.0f * (qc * qd + qa * qb);
    float d22 = qa * qa - qb * qb - qc * qc + qd * qd;

    float* f = frames + idx * 12;
    float r00 = f[0], r01 = f[1], r02 = f[2];
    float r10 = f[3], r11 = f[4], r12 = f[5];
    float r20 = f[6], r21 = f[7], r22 = f[8];

    f[0] = r00 * d00 + r01 * d10 + r02 * d20;
    f[1] = r00 * d01 + r01 * d11 + r02 * d21;
    f[2] = r00 * d02 + r01 * d12 + r02 * d22;

    f[3] = r10 * d00 + r11 * d10 + r12 * d20;
    f[4] = r10 * d01 + r11 * d11 + r12 * d21;
    f[5] = r10 * d02 + r11 * d12 + r12 * d22;

    f[6] = r20 * d00 + r21 * d10 + r22 * d20;
    f[7] = r20 * d01 + r21 * d11 + r22 * d21;
    f[8] = r20 * d02 + r21 * d12 + r22 * d22;

    f[9]  += r00 * tx + r01 * ty + r02 * tz;
    f[10] += r10 * tx + r11 * ty + r12 * tz;
    f[11] += r20 * tx + r21 * ty + r22 * tz;
}

__global__ inline void extract_frame_trans_kernel(
    const float* __restrict__ frames, // [BN, 12]
    float* __restrict__ trans_out,    // [BN, 3]
    size_t BN) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= BN) return;
    const float* f = frames + idx * 12 + 9;
    float* o = trans_out + idx * 3;
    o[0] = f[0];
    o[1] = f[1];
    o[2] = f[2];
}

} // namespace genie3
} // namespace vprot
