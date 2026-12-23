#pragma once
// Native AMD ROCm / HIP BoltzGen & BoltzIF core operations.
// Wavefront-size-agnostic (CDNA wave64 & RDNA wave32), strict IEEE FP32 --exact,
// and FP16 (gfx908) / BF16 (gfx90a/gfx942) rocBLAS Matrix-Core --fast.

#include "cuda_utils.cuh"
#include "flash_pair_attn.cuh"
#include "fp8_gemm.cuh"
#include "op_profiler.cuh"
#include "tc_ops.cuh"
#include "wave_ops.hpp"

#include <cmath>
#include <cstdint>

namespace vprot {
namespace boltzgen {

static constexpr float kBoltzLnEps = 1e-5f;
static constexpr float kBoltzBnEps = 1e-5f;

// ============================================================================
// Core Elementwise, Normalization, Linear, AdaLN, SwiGLU, Attention Ops (FP32)
// ============================================================================

inline void linear_f32(cublasHandle_t cublas, cudaStream_t stream,
                       const float* X, const float* W, const float* bias,
                       float* Y, int M, int N, int K,
                       float beta = 0.0f);

__global__ inline void add_bias_kernel(float* Y, const float* bias, size_t M, int N) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = M * static_cast<size_t>(N);
    if (idx < total) {
        Y[idx] += bias[idx % N];
    }
}

__global__ inline void add_bias_relu_kernel(float* Y, const float* bias, size_t M, int N) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = M * static_cast<size_t>(N);
    if (idx < total) {
        float v = Y[idx] + (bias ? bias[idx % N] : 0.0f);
        Y[idx] = v > 0.0f ? v : 0.0f;
    }
}

__global__ inline void add_bias_gelu_kernel(float* Y, const float* bias, size_t M, int N) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = M * static_cast<size_t>(N);
    if (idx < total) {
        float x = Y[idx] + (bias ? bias[idx % N] : 0.0f);
        Y[idx] = 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
    }
}

inline void linear_f32(cublasHandle_t cublas, cudaStream_t stream,
                       const float* X, const float* W, const float* bias,
                       float* Y, int M, int N, int K, float beta) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    gemm_nn_t_f32(cublas, M, N, K, X, K, W, K, Y, N, 1.0f, beta);
    if (bias) {
        size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
        add_bias_kernel<<<(total + 255) / 256, 256, 0, stream>>>(Y, bias, static_cast<size_t>(M), N);
    }
}

inline void linear_relu_f32(cublasHandle_t cublas, cudaStream_t stream,
                            const float* X, const float* W, const float* bias,
                            float* Y, int M, int N, int K) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    gemm_nn_t_f32(cublas, M, N, K, X, K, W, K, Y, N, 1.0f, 0.0f);
    size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
    add_bias_relu_kernel<<<(total + 255) / 256, 256, 0, stream>>>(Y, bias, static_cast<size_t>(M), N);
}

inline void linear_gelu_f32(cublasHandle_t cublas, cudaStream_t stream,
                            const float* X, const float* W, const float* bias,
                            float* Y, int M, int N, int K) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    gemm_nn_t_f32(cublas, M, N, K, X, K, W, K, Y, N, 1.0f, 0.0f);
    size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
    add_bias_gelu_kernel<<<(total + 255) / 256, 256, 0, stream>>>(Y, bias, static_cast<size_t>(M), N);
}

// Wave64/wave32-safe LayerNorm over last dim C
__global__ inline void boltz_layernorm_kernel(const float* __restrict__ X,
                                              const float* __restrict__ W,
                                              const float* __restrict__ B,
                                              float* __restrict__ Y,
                                              int rows, int C, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = X + static_cast<size_t>(r) * C;
    float* yr = Y + static_cast<size_t>(r) * C;

    __shared__ float smem1[kMaxWavesPerBlock];
    __shared__ float smem2[kMaxWavesPerBlock];
    float sum = 0.0f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) sum += xr[i];
    float mean = vprot_block_reduce_sum(sum, smem1) / static_cast<float>(C);

    float vsum = 0.0f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        float d = xr[i] - mean;
        vsum += d * d;
    }
    float inv_std = rsqrtf(vprot_block_reduce_sum(vsum, smem2) / static_cast<float>(C) + eps);

    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        float v = (xr[i] - mean) * inv_std;
        if (W) v *= W[i];
        if (B) v += B[i];
        yr[i] = v;
    }
}

inline void launch_layernorm_f32(const float* X, const float* W, const float* B,
                                 float* Y, int rows, int C, cudaStream_t stream,
                                 float eps = kBoltzLnEps) {
    if (rows <= 0) return;
    int threads = (C <= 64) ? 64 : ((C <= 128) ? 128 : 256);
    boltz_layernorm_kernel<<<rows, threads, 0, stream>>>(X, W, B, Y, rows, C, eps);
}

__global__ inline void batchnorm1d_eval_resadd_kernel(const float* __restrict__ X,
                                                      const float* __restrict__ W,
                                                      const float* __restrict__ B,
                                                      const float* __restrict__ running_mean,
                                                      const float* __restrict__ running_var,
                                                      float* __restrict__ dst,
                                                      size_t rows, int C, float eps) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = rows * static_cast<size_t>(C);
    if (idx < total) {
        int c = static_cast<int>(idx % C);
        float inv_std = rsqrtf(running_var[c] + eps);
        float y = (X[idx] - running_mean[c]) * inv_std * W[c] + B[c];
        dst[idx] += y;
    }
}

inline void launch_batchnorm1d_eval_resadd(const float* X, const float* W, const float* B,
                                           const float* running_mean, const float* running_var,
                                           float* dst, int rows, int C, cudaStream_t stream,
                                           float eps = kBoltzBnEps) {
    if (rows <= 0 || C <= 0) return;
    size_t total = static_cast<size_t>(rows) * static_cast<size_t>(C);
    batchnorm1d_eval_resadd_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        X, W, B, running_mean, running_var, dst, static_cast<size_t>(rows), C, eps);
}

__global__ inline void adaln_combine_kernel(const float* __restrict__ a_norm,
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

__global__ inline void swiglu_mul_kernel(const float* __restrict__ sw_in,
                                         const float* __restrict__ ab_in,
                                         float* __restrict__ out,
                                         size_t M, int H) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = M * static_cast<size_t>(H);
    if (idx < total) {
        size_t r = idx / H;
        int c = static_cast<int>(idx % H);
        float x = sw_in[r * static_cast<size_t>(2 * H) + c];
        float g = sw_in[r * static_cast<size_t>(2 * H) + H + c];
        float silu_g = g / (1.0f + expf(-g));
        out[idx] = (silu_g * x) * ab_in[idx];
    }
}

__global__ inline void sigmoid_gate_resadd_kernel(float* __restrict__ a,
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

__global__ inline void sigmoid_mul_inplace_kernel(float* __restrict__ o,
                                                  const float* __restrict__ g_lin,
                                                  size_t total) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        float g = 1.0f / (1.0f + expf(-g_lin[idx]));
        o[idx] *= g;
    }
}

__global__ inline void add_inplace_kernel(float* __restrict__ dst,
                                          const float* __restrict__ src,
                                          size_t total) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) dst[idx] += src[idx];
}

// ============================================================================
// Exact FP32 Multi-Head Attention with Pair Bias (Windowed or Dense)
// ============================================================================
__global__ inline void attn_pair_bias_f32_kernel(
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

inline void launch_attn_pair_bias_f32(
    const float* Q, const float* K, const float* V,
    const float* bias, const float* mask, float* O,
    int B, int Q_len, int K_len, int H, int hd,
    int bias_stride_h, int bias_head_off,
    cudaStream_t stream, float inf_val = 1e6f, int bias_batch_mod = 0) {
    dim3 grid(B * Q_len, H);
    int threads = 64;
    size_t smem_bytes = static_cast<size_t>(2 * hd + threads) * sizeof(float);
    attn_pair_bias_f32_kernel<<<grid, threads, smem_bytes, stream>>>(
        Q, K, V, bias, mask, O, B, Q_len, K_len, H, hd, bias_stride_h, bias_head_off, inf_val, bias_batch_mod);
}

// ============================================================================
// Structured Weight Views for DiffusionTransformerLayer
// ============================================================================
struct AdaLNWeights {
    const float* s_norm_w = nullptr;
    const float* s_scale_w = nullptr;
    const float* s_scale_b = nullptr;
    const float* s_bias_w = nullptr;
};

struct ConditionedTransitionWeights {
    AdaLNWeights adaln;
    const float* swish_gate_w = nullptr;
    const float* a_to_b_w = nullptr;
    const float* b_to_a_w = nullptr;
    const float* out_proj_w = nullptr;
    const float* out_proj_b = nullptr;
};

struct DiffTransformerLayerWeights {
    AdaLNWeights adaln;
    const float* proj_q_w = nullptr;
    const float* proj_q_b = nullptr;
    const float* proj_k_w = nullptr;
    const float* proj_v_w = nullptr;
    const float* proj_g_w = nullptr;
    const float* proj_o_w = nullptr;
    const float* out_proj_w = nullptr;
    const float* out_proj_b = nullptr;
    ConditionedTransitionWeights transition;
};

inline void run_adaln_f32(cublasHandle_t cublas, cudaStream_t stream,
                          const float* a, const float* s,
                          const AdaLNWeights& w, float* out,
                          int rows, int D, int D_cond, DeviceArena& scratch,
                          int cond_rows = 0) {
    ArenaScope scope(scratch);
    int s_rows = (cond_rows > 0) ? cond_rows : rows;
    float* a_norm = scratch.alloc<float>(static_cast<size_t>(rows) * D);
    float* s_norm = scratch.alloc<float>(static_cast<size_t>(s_rows) * D_cond);
    float* s_scale = scratch.alloc<float>(static_cast<size_t>(s_rows) * D);
    float* s_bias = scratch.alloc<float>(static_cast<size_t>(s_rows) * D);

    launch_layernorm_f32(a, nullptr, nullptr, a_norm, rows, D, stream);
    launch_layernorm_f32(s, w.s_norm_w, nullptr, s_norm, s_rows, D_cond, stream);
    linear_f32(cublas, stream, s_norm, w.s_scale_w, w.s_scale_b, s_scale, s_rows, D, D_cond);
    linear_f32(cublas, stream, s_norm, w.s_bias_w, nullptr, s_bias, s_rows, D, D_cond);

    size_t total = static_cast<size_t>(rows) * static_cast<size_t>(D);
    size_t cstride = (s_rows < rows) ? (static_cast<size_t>(s_rows) * static_cast<size_t>(D)) : 0;
    adaln_combine_kernel<<<(total + 255) / 256, 256, 0, stream>>>(a_norm, s_scale, s_bias, out, total, cstride);
}

inline void run_conditioned_transition_resadd_f32(
    cublasHandle_t cublas, cudaStream_t stream,
    float* a, const float* s,
    const ConditionedTransitionWeights& w,
    int rows, int D, int D_cond, int expansion_factor, DeviceArena& scratch,
    int cond_rows = 0) {
    ArenaScope scope(scratch);
    int s_rows = (cond_rows > 0) ? cond_rows : rows;
    int H_inner = D * expansion_factor;
    float* a_mod = scratch.alloc<float>(static_cast<size_t>(rows) * D);
    run_adaln_f32(cublas, stream, a, s, w.adaln, a_mod, rows, D, D_cond, scratch, s_rows);

    float* sw_lin = scratch.alloc<float>(static_cast<size_t>(rows) * (2 * H_inner));
    float* ab_lin = scratch.alloc<float>(static_cast<size_t>(rows) * H_inner);
    float* b_mid = scratch.alloc<float>(static_cast<size_t>(rows) * H_inner);
    float* b_out = scratch.alloc<float>(static_cast<size_t>(rows) * D);
    float* gate_lin = scratch.alloc<float>(static_cast<size_t>(s_rows) * D);

    linear_f32(cublas, stream, a_mod, w.swish_gate_w, nullptr, sw_lin, rows, 2 * H_inner, D);
    linear_f32(cublas, stream, a_mod, w.a_to_b_w, nullptr, ab_lin, rows, H_inner, D);
    size_t total_h = static_cast<size_t>(rows) * static_cast<size_t>(H_inner);
    swiglu_mul_kernel<<<(total_h + 255) / 256, 256, 0, stream>>>(sw_lin, ab_lin, b_mid, static_cast<size_t>(rows), H_inner);

    linear_f32(cublas, stream, b_mid, w.b_to_a_w, nullptr, b_out, rows, D, H_inner);
    linear_f32(cublas, stream, s, w.out_proj_w, w.out_proj_b, gate_lin, s_rows, D, D_cond);
    size_t total_d = static_cast<size_t>(rows) * static_cast<size_t>(D);
    size_t cstride = (s_rows < rows) ? (static_cast<size_t>(s_rows) * static_cast<size_t>(D)) : 0;
    sigmoid_gate_resadd_kernel<<<(total_d + 255) / 256, 256, 0, stream>>>(a, gate_lin, b_out, total_d, cstride);
}

__global__ inline void gather_atom_keys_batched_kernel(const float* __restrict__ src_arr,
                                                       float* __restrict__ dst_arr,
                                                       int B_samp, int K_win, int M, int D) {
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
    dst_arr[idx] = (src >= 0 && src < M)
        ? src_arr[(static_cast<size_t>(bs) * M + src) * D + d]
        : 0.0f;
}

inline void launch_gather_atom_keys(const float* src, float* dst, int K_win, int M, int D, cudaStream_t stream,
                                    int B_samp = 1) {
    size_t total = static_cast<size_t>(B_samp) * K_win * 128 * D;
    if (total == 0) return;
    gather_atom_keys_batched_kernel<<<(total + 255) / 256, 256, 0, stream>>>(src, dst, B_samp, K_win, M, D);
}

inline void run_diff_transformer_layer_f32(
    cublasHandle_t cublas, cudaStream_t stream,
    float* a,
    const float* s,
    const float* bias,
    const float* mask_k,
    const DiffTransformerLayerWeights& w,
    int B_win, int Q_len, int K_len, int D, int D_cond, int num_heads,
    int bias_stride_h, int bias_head_off,
    bool windowed_atom_keys,
    DeviceArena& scratch,
    int B_samp = 1) {
    ArenaScope scope(scratch);
    int base_rows_q = B_win * Q_len;
    int rows_q = B_samp * base_rows_q;
    int rows_k = B_samp * B_win * K_len;
    int hd = D / num_heads;

    {
        ArenaScope s_attn(scratch);
        float* b_mod = scratch.alloc<float>(static_cast<size_t>(rows_q) * D);
        run_adaln_f32(cublas, stream, a, s, w.adaln, b_mod, rows_q, D, D_cond, scratch, base_rows_q);

        const float* k_in = b_mod;
        if (windowed_atom_keys) {
            float* k_gath = scratch.alloc<float>(static_cast<size_t>(rows_k) * D);
            launch_gather_atom_keys(b_mod, k_gath, B_win, base_rows_q, D, stream, B_samp);
            k_in = k_gath;
        }

        float* Q = scratch.alloc<float>(static_cast<size_t>(rows_q) * D);
        float* K = scratch.alloc<float>(static_cast<size_t>(rows_k) * D);
        float* V = scratch.alloc<float>(static_cast<size_t>(rows_k) * D);
        float* G = scratch.alloc<float>(static_cast<size_t>(rows_q) * D);
        float* O = scratch.alloc<float>(static_cast<size_t>(rows_q) * D);
        float* O_proj = scratch.alloc<float>(static_cast<size_t>(rows_q) * D);
        float* out_gate = scratch.alloc<float>(static_cast<size_t>(base_rows_q) * D);

        linear_f32(cublas, stream, b_mod, w.proj_q_w, w.proj_q_b, Q, rows_q, D, D);
        linear_f32(cublas, stream, k_in, w.proj_k_w, nullptr, K, rows_k, D, D);
        linear_f32(cublas, stream, k_in, w.proj_v_w, nullptr, V, rows_k, D, D);
        linear_f32(cublas, stream, b_mod, w.proj_g_w, nullptr, G, rows_q, D, D);

        launch_attn_pair_bias_f32(Q, K, V, bias, mask_k, O, B_samp * B_win, Q_len, K_len, num_heads, hd,
                                  bias_stride_h, bias_head_off, stream, 1e6f, (B_samp > 1) ? B_win : 0);

        size_t total_q = static_cast<size_t>(rows_q) * static_cast<size_t>(D);
        size_t cstride = (B_samp > 1) ? (static_cast<size_t>(base_rows_q) * static_cast<size_t>(D)) : 0;
        sigmoid_mul_inplace_kernel<<<(total_q + 255) / 256, 256, 0, stream>>>(O, G, total_q);
        linear_f32(cublas, stream, O, w.proj_o_w, nullptr, O_proj, rows_q, D, D);
        linear_f32(cublas, stream, s, w.out_proj_w, w.out_proj_b, out_gate, base_rows_q, D, D_cond);
        sigmoid_gate_resadd_kernel<<<(total_q + 255) / 256, 256, 0, stream>>>(a, out_gate, O_proj, total_q, cstride);
    }

    run_conditioned_transition_resadd_f32(cublas, stream, a, s, w.transition, rows_q, D, D_cond, 2, scratch, base_rows_q);
}

inline DiffTransformerLayerWeights bind_diff_transformer_layer(const WeightSlab& slab, const std::string& pfx) {
    DiffTransformerLayerWeights w;
    w.adaln.s_norm_w = slab.f32(pfx + "adaln.s_norm.weight");
    w.adaln.s_scale_w = slab.f32(pfx + "adaln.s_scale.weight");
    w.adaln.s_scale_b = slab.f32(pfx + "adaln.s_scale.bias");
    w.adaln.s_bias_w = slab.f32(pfx + "adaln.s_bias.weight");
    w.proj_q_w = slab.f32(pfx + "pair_bias_attn.proj_q.weight");
    w.proj_q_b = slab.f32(pfx + "pair_bias_attn.proj_q.bias");
    w.proj_k_w = slab.f32(pfx + "pair_bias_attn.proj_k.weight");
    w.proj_v_w = slab.f32(pfx + "pair_bias_attn.proj_v.weight");
    w.proj_g_w = slab.f32(pfx + "pair_bias_attn.proj_g.weight");
    w.proj_o_w = slab.f32(pfx + "pair_bias_attn.proj_o.weight");
    w.out_proj_w = slab.f32(pfx + "output_projection_linear.weight");
    w.out_proj_b = slab.f32(pfx + "output_projection_linear.bias");
    w.transition.adaln.s_norm_w = slab.f32(pfx + "transition.adaln.s_norm.weight");
    w.transition.adaln.s_scale_w = slab.f32(pfx + "transition.adaln.s_scale.weight");
    w.transition.adaln.s_scale_b = slab.f32(pfx + "transition.adaln.s_scale.bias");
    w.transition.adaln.s_bias_w = slab.f32(pfx + "transition.adaln.s_bias.weight");
    w.transition.swish_gate_w = slab.f32(pfx + "transition.swish_gate.0.weight");
    w.transition.a_to_b_w = slab.f32(pfx + "transition.a_to_b.weight");
    w.transition.b_to_a_w = slab.f32(pfx + "transition.b_to_a.weight");
    w.transition.out_proj_w = slab.f32(pfx + "transition.output_projection.0.weight");
    w.transition.out_proj_b = slab.f32(pfx + "transition.output_projection.0.bias");
    return w;
}

// ============================================================================
// Matrix-Core Fast Path Ops (FP16 on gfx908, BF16 on gfx90a/gfx942; FP32 residuals)
// ============================================================================

__global__ inline void gather_atom_keys_batched_bf16_kernel(const __hip_bfloat16* __restrict__ src_arr,
                                                            __hip_bfloat16* __restrict__ dst_arr,
                                                            int B_samp, int K_win, int M, int D) {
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
    dst_arr[idx] = (src >= 0 && src < M)
        ? src_arr[(static_cast<size_t>(bs) * M + src) * D + d]
        : __float2bfloat16_rn(0.0f);
}

inline void launch_gather_atom_keys_bf16(const __hip_bfloat16* src, __hip_bfloat16* dst,
                                         int K_win, int M, int D, cudaStream_t stream,
                                         int B_samp = 1) {
    size_t total = static_cast<size_t>(B_samp) * K_win * 128 * D;
    if (total == 0) return;
    gather_atom_keys_batched_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(src, dst, B_samp, K_win, M, D);
}

__global__ inline void pack_bnhd_to_bhnd_bf16_kernel(const __hip_bfloat16* __restrict__ src,
                                                     __hip_bfloat16* __restrict__ dst,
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

__global__ inline void pack_kv_bnhd_to_bhnd_bf16_kernel(const __hip_bfloat16* __restrict__ K_src,
                                                        const __hip_bfloat16* __restrict__ V_src,
                                                        __hip_bfloat16* __restrict__ K_dst,
                                                        __hip_bfloat16* __restrict__ V_dst,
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

// Wave64/wave32-safe 1-wave-per-row bias + mask + softmax -> BF16
__global__ inline void attn_bias_mask_softmax_bf16_kernel(
    float* __restrict__ S_f32,
    __hip_bfloat16* __restrict__ P_bf16,
    const float* __restrict__ bias,
    const float* __restrict__ mask,
    int B, int Q_len, int K_len, int H,
    int bias_stride_h, int bias_head_off, float inf_val,
    int bias_batch_mod = 0) {
    const size_t warp_id = static_cast<size_t>(blockIdx.x) * (blockDim.x / warpSize)
                         + static_cast<size_t>(threadIdx.x / warpSize);
    const size_t num_rows = static_cast<size_t>(B) * H * Q_len;
    if (warp_id >= num_rows) return;
    const int lane = vprot_lane_id();

    int q = static_cast<int>(warp_id % Q_len);
    size_t bh = warp_id / Q_len;
    int h = static_cast<int>(bh % H);
    int b = static_cast<int>(bh / H);
    int b_bias = (bias_batch_mod > 0) ? (b % bias_batch_mod) : b;
    size_t q_bias = static_cast<size_t>(b_bias) * Q_len + q;

    float* s_row = S_f32 + warp_id * K_len;
    __hip_bfloat16* p_row = P_bf16 + warp_id * K_len;
    const float* b_row = bias ? (bias + (q_bias * K_len) * bias_stride_h + bias_head_off + h) : nullptr;
    const float* m_row = mask ? (mask + static_cast<size_t>(b_bias) * K_len) : nullptr;

    float mx = -1e30f;
    for (int k = lane; k < K_len; k += warpSize) {
        float v = s_row[k];
        if (b_row) v += b_row[static_cast<size_t>(k) * bias_stride_h];
        if (m_row) v += (1.0f - m_row[k]) * (-inf_val);
        s_row[k] = v;
        if (v > mx) mx = v;
    }
    mx = vprot_warp_allreduce_max(mx);

    float sum = 0.0f;
    for (int k = lane; k < K_len; k += warpSize) {
        float e = expf(s_row[k] - mx);
        s_row[k] = e;
        sum += e;
    }
    sum = vprot_warp_allreduce_sum(sum);
    float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int k = lane; k < K_len; k += warpSize) {
        p_row[k] = __float2bfloat16_rn(s_row[k] * inv);
    }
}

__global__ inline void attn_unpack_gate_to_bf16_kernel(
    const float* __restrict__ O_p,
    const float* __restrict__ G_f32,
    __hip_bfloat16* __restrict__ O_bf16,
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
    O_bf16[idx] = __float2bfloat16_rn(o * gv);
}

struct PrecomputedLayerCond {
    const float* attn_scale = nullptr;
    const float* attn_bias = nullptr;
    const float* attn_gate = nullptr;
    const float* trans_scale = nullptr;
    const float* trans_bias = nullptr;
    const float* trans_gate = nullptr;
};

__global__ inline void gather_pack_kv_windowed_bf16_kernel(
    const __hip_bfloat16* __restrict__ K_flat,
    const __hip_bfloat16* __restrict__ V_flat,
    __hip_bfloat16* __restrict__ K_dst,
    __hip_bfloat16* __restrict__ V_dst,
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
        __hip_bfloat16 z = __float2bfloat16_rn(0.0f);
        K_dst[idx] = z;
        V_dst[idx] = z;
    }
}

inline void launch_attn_pair_bias_bf16_tc(
    cublasHandle_t cublas, cudaStream_t stream,
    const __hip_bfloat16* Q_bf16, const __hip_bfloat16* K_bf16, const __hip_bfloat16* V_bf16,
    const float* G_f32, const float* bias, const float* mask,
    __hip_bfloat16* O_bf16,
    int B, int Q_len, int K_len, int H, int hd,
    int bias_stride_h, int bias_head_off,
    DeviceArena& scratch, float inf_val = 1e6f, int bias_batch_mod = 0,
    bool windowed_flat_kv = false, int B_samp_win = 1, int K_win_cnt = 0, int M_atoms = 0) {
    ArenaScope sc(scratch);
    int BH = B * H;
    size_t q_tot = static_cast<size_t>(BH) * Q_len * hd;
    size_t kv_tot = static_cast<size_t>(BH) * K_len * hd;
    size_t s_tot = static_cast<size_t>(BH) * Q_len * K_len;

    __hip_bfloat16* Q_p = scratch.alloc<__hip_bfloat16>(q_tot);
    __hip_bfloat16* K_p = scratch.alloc<__hip_bfloat16>(kv_tot);
    __hip_bfloat16* V_p = scratch.alloc<__hip_bfloat16>(kv_tot);
    float* S_f32 = scratch.alloc<float>(s_tot);
    __hip_bfloat16* P_bf16 = scratch.alloc<__hip_bfloat16>(s_tot);
    float* O_p = scratch.alloc<float>(q_tot);

    pack_bnhd_to_bhnd_bf16_kernel<<<(q_tot + 255) / 256, 256, 0, stream>>>(Q_bf16, Q_p, B, Q_len, H, hd);
    if (windowed_flat_kv) {
        gather_pack_kv_windowed_bf16_kernel<<<(kv_tot + 255) / 256, 256, 0, stream>>>(
            K_bf16, V_bf16, K_p, V_p, B_samp_win, K_win_cnt, M_atoms, H, hd);
    } else {
        pack_kv_bnhd_to_bhnd_bf16_kernel<<<(kv_tot + 255) / 256, 256, 0, stream>>>(K_bf16, V_bf16, K_p, V_p, B, K_len, H, hd);
    }

    float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    gemm_bf16_strided_batched_f32out(
        cublas, /*transA=*/false, /*transB=*/true,
        Q_len, K_len, hd,
        Q_p, hd, static_cast<int64_t>(Q_len) * hd,
        K_p, hd, static_cast<int64_t>(K_len) * hd,
        S_f32, K_len, static_cast<int64_t>(Q_len) * K_len,
        BH, scale, 0.0f);

    size_t num_rows = static_cast<size_t>(BH) * Q_len;
    size_t sm_blks = fa_detail::wave_grid_blocks(num_rows, 256);
    attn_bias_mask_softmax_bf16_kernel<<<sm_blks, 256, 0, stream>>>(
        S_f32, P_bf16, bias, mask, B, Q_len, K_len, H, bias_stride_h, bias_head_off, inf_val, bias_batch_mod);

    gemm_bf16_strided_batched_f32out(
        cublas, /*transA=*/false, /*transB=*/false,
        Q_len, hd, K_len,
        P_bf16, K_len, static_cast<int64_t>(Q_len) * K_len,
        V_p, hd, static_cast<int64_t>(K_len) * hd,
        O_p, hd, static_cast<int64_t>(Q_len) * hd,
        BH, 1.0f, 0.0f);

    attn_unpack_gate_to_bf16_kernel<<<(q_tot + 255) / 256, 256, 0, stream>>>(O_p, G_f32, O_bf16, B, Q_len, H, hd);
}

inline void run_adaln_bf16(cublasHandle_t cublas, cudaStream_t stream,
                           const float* a, const float* s,
                           const AdaLNWeights& w, const BF16Shadow& sh,
                           __hip_bfloat16* out_bf16,
                           int rows, int D, int D_cond, DeviceArena& scratch,
                           int cond_rows = 0,
                           const float* pre_scale = nullptr,
                           const float* pre_bias = nullptr) {
    int s_rows = (cond_rows > 0) ? cond_rows : rows;
    if (pre_scale && pre_bias) {
        launch_layernorm_adaln_to_bf16(a, pre_scale, pre_bias, out_bf16, rows, D, s_rows, kBoltzLnEps, stream);
        return;
    }
    ArenaScope scope(scratch);
    __hip_bfloat16* s_norm = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(s_rows) * D_cond);
    float* s_scale = scratch.alloc<float>(static_cast<size_t>(s_rows) * D);
    float* s_bias = scratch.alloc<float>(static_cast<size_t>(s_rows) * D);

    launch_layernorm_to_bf16(s, w.s_norm_w, nullptr, s_norm, s_rows, D_cond, kBoltzLnEps, stream);
    linear_bf16_f32out(cublas, stream, s_norm, sh.map(w.s_scale_w), w.s_scale_b, s_scale, s_rows, D, D_cond);
    linear_bf16_f32out(cublas, stream, s_norm, sh.map(w.s_bias_w), nullptr, s_bias, s_rows, D, D_cond);

    launch_layernorm_adaln_to_bf16(a, s_scale, s_bias, out_bf16, rows, D, s_rows, kBoltzLnEps, stream);
}

inline void run_adaln_f16(cublasHandle_t cublas, cudaStream_t stream,
                          const float* a, const float* s,
                          const AdaLNWeights& w, const BF16Shadow& sh,
                          __half* out_f16,
                          int rows, int D, int D_cond, DeviceArena& scratch,
                          int cond_rows = 0,
                          const float* pre_scale = nullptr,
                          const float* pre_bias = nullptr) {
    int s_rows = (cond_rows > 0) ? cond_rows : rows;
    if (pre_scale && pre_bias) {
        launch_layernorm_adaln_to_f16(a, pre_scale, pre_bias, out_f16, rows, D, s_rows, kBoltzLnEps, stream);
        return;
    }
    ArenaScope scope(scratch);
    __hip_bfloat16* s_norm = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(s_rows) * D_cond);
    float* s_scale = scratch.alloc<float>(static_cast<size_t>(s_rows) * D);
    float* s_bias = scratch.alloc<float>(static_cast<size_t>(s_rows) * D);

    launch_layernorm_to_bf16(s, w.s_norm_w, nullptr, s_norm, s_rows, D_cond, kBoltzLnEps, stream);
    linear_bf16_f32out(cublas, stream, s_norm, sh.map(w.s_scale_w), w.s_scale_b, s_scale, s_rows, D, D_cond);
    linear_bf16_f32out(cublas, stream, s_norm, sh.map(w.s_bias_w), nullptr, s_bias, s_rows, D, D_cond);

    launch_layernorm_adaln_to_f16(a, s_scale, s_bias, out_f16, rows, D, s_rows, kBoltzLnEps, stream);
}

inline void run_conditioned_transition_resadd_bf16(
    cublasHandle_t cublas, cudaStream_t stream,
    float* a, const float* s_f32, const __hip_bfloat16* s_bf16,
    const ConditionedTransitionWeights& w, const BF16Shadow& sh,
    int rows, int D, int D_cond, int expansion_factor, DeviceArena& scratch,
    int cond_rows = 0,
    const float* pre_scale = nullptr,
    const float* pre_bias = nullptr,
    const float* pre_gate = nullptr,
    const MergedCondTransCache* ct_cache = nullptr) {
    ArenaScope scope(scratch);
    int s_rows = (cond_rows > 0) ? cond_rows : rows;
    int H_inner = D * expansion_factor;
    float* b_out = scratch.alloc<float>(static_cast<size_t>(rows) * D);
    const MergedCondTransPacked* mct = ct_cache ? ct_cache->find(w.swish_gate_w) : nullptr;

    if (mct && mct->use_fp16 && mct->d_w3_fp16 && mct->d_wdown_fp16) {
        // MI100 (gfx908) full-rate FP16 Matrix-Core path
        __half* a_mod_f16 = scratch.alloc<__half>(static_cast<size_t>(rows) * D);
        run_adaln_f16(cublas, stream, a, s_f32, w.adaln, sh, a_mod_f16, rows, D, D_cond, scratch, s_rows, pre_scale, pre_bias);
        size_t total_h = static_cast<size_t>(rows) * static_cast<size_t>(H_inner);
        __half* merged_f16 = scratch.alloc<__half>(static_cast<size_t>(rows) * (3 * H_inner));
        __half* b_mid_f16 = scratch.alloc<__half>(total_h);
        gemm_fp16_nn_t_fp16out(cublas, rows, 3 * H_inner, D, a_mod_f16, mct->d_w3_fp16, merged_f16, 1.0f, 0.0f);
        swiglu_3way_fp16_to_fp16_kernel<<<(total_h + 255) / 256, 256, 0, stream>>>(
            merged_f16, b_mid_f16, static_cast<size_t>(rows), H_inner);
        gemm_fp16_nn_t_f32out(cublas, rows, D, H_inner, b_mid_f16, mct->d_wdown_fp16, b_out, 1.0f, 0.0f);
    } else if (mct && mct->d_w3_bf16) {
        // CDNA2/3 (gfx90a/gfx942) full-rate BF16 Matrix-Core path
        __hip_bfloat16* a_mod = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(rows) * D);
        run_adaln_bf16(cublas, stream, a, s_f32, w.adaln, sh, a_mod, rows, D, D_cond, scratch, s_rows, pre_scale, pre_bias);
        size_t total_h = static_cast<size_t>(rows) * static_cast<size_t>(H_inner);
        __hip_bfloat16* merged_b = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(rows) * (3 * H_inner));
        __hip_bfloat16* b_mid = scratch.alloc<__hip_bfloat16>(total_h);
        linear_bf16_bf16out(cublas, stream, a_mod, mct->d_w3_bf16, nullptr, merged_b, rows, 3 * H_inner, D);
        swiglu_3way_bf16_to_bf16_kernel<<<(total_h + 255) / 256, 256, 0, stream>>>(
            merged_b, b_mid, static_cast<size_t>(rows), H_inner);
        linear_bf16_f32out(cublas, stream, b_mid, sh.map(w.b_to_a_w), nullptr, b_out, rows, D, H_inner);
    } else {
        __hip_bfloat16* a_mod = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(rows) * D);
        run_adaln_bf16(cublas, stream, a, s_f32, w.adaln, sh, a_mod, rows, D, D_cond, scratch, s_rows, pre_scale, pre_bias);
        __hip_bfloat16* b_mid = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(rows) * H_inner);
        float* sw_lin = scratch.alloc<float>(static_cast<size_t>(rows) * (2 * H_inner));
        float* ab_lin = scratch.alloc<float>(static_cast<size_t>(rows) * H_inner);
        linear_bf16_f32out(cublas, stream, a_mod, sh.map(w.swish_gate_w), nullptr, sw_lin, rows, 2 * H_inner, D);
        linear_bf16_f32out(cublas, stream, a_mod, sh.map(w.a_to_b_w), nullptr, ab_lin, rows, H_inner, D);
        size_t total_h = static_cast<size_t>(rows) * static_cast<size_t>(H_inner);
        swiglu_mul_to_bf16_kernel<<<(total_h + 255) / 256, 256, 0, stream>>>(
            sw_lin, ab_lin, b_mid, static_cast<size_t>(rows), H_inner);
        linear_bf16_f32out(cublas, stream, b_mid, sh.map(w.b_to_a_w), nullptr, b_out, rows, D, H_inner);
    }

    const float* gate_lin = pre_gate;
    if (!gate_lin) {
        float* g_tmp = scratch.alloc<float>(static_cast<size_t>(s_rows) * D);
        linear_bf16_f32out(cublas, stream, s_bf16, sh.map(w.out_proj_w), w.out_proj_b, g_tmp, s_rows, D, D_cond);
        gate_lin = g_tmp;
    }
    size_t total_d = static_cast<size_t>(rows) * static_cast<size_t>(D);
    size_t cstride = (s_rows < rows) ? (static_cast<size_t>(s_rows) * static_cast<size_t>(D)) : 0;
    sigmoid_gate_resadd_kernel<<<(total_d + 255) / 256, 256, 0, stream>>>(a, gate_lin, b_out, total_d, cstride);
}

inline void run_diff_transformer_layer_bf16(
    cublasHandle_t cublas, cudaStream_t stream,
    float* a, const float* s_f32, const __hip_bfloat16* s_bf16,
    const float* bias, const float* mask_k,
    const DiffTransformerLayerWeights& w, const BF16Shadow& sh,
    int B_win, int Q_len, int K_len, int D, int D_cond, int num_heads,
    int bias_stride_h, int bias_head_off,
    bool windowed_atom_keys, DeviceArena& scratch,
    int B_samp = 1,
    const PrecomputedLayerCond* pre_cond = nullptr,
    const FusedAttnCache* attn_cache = nullptr,
    const __half* bias_h16 = nullptr,
    int K_stride_h16 = 0,
    const MergedCondTransCache* ct_cache = nullptr) {
    ArenaScope scope(scratch);
    int base_rows_q = B_win * Q_len;
    int rows_q = B_samp * base_rows_q;
    int hd = D / num_heads;

    const FusedAttnPacked* fap = (attn_cache && bias_h16) ? attn_cache->find(w.proj_q_w) : nullptr;
    if (fap && ((windowed_atom_keys && hd == 32 && Q_len == 32 && K_len == 128) ||
                (!windowed_atom_keys && hd == 48 && Q_len == K_len))) {
        __half* b_mod_f16 = scratch.alloc<__half>(static_cast<size_t>(rows_q) * D);
        {
            VPROT_PROF_SCOPE(windowed_atom_keys ? "bg.atom.adaln" : "bg.dit.adaln", stream);
            run_adaln_f16(cublas, stream, a, s_f32, w.adaln, sh, b_mod_f16, rows_q, D, D_cond, scratch, base_rows_q,
                          pre_cond ? pre_cond->attn_scale : nullptr,
                          pre_cond ? pre_cond->attn_bias : nullptr);
        }

        float* O_proj = scratch.alloc<float>(static_cast<size_t>(rows_q) * D);
        {
            VPROT_PROF_SCOPE(windowed_atom_keys ? "bg.atom.flash_attn" : "bg.dit.flash_attn", stream);
            if (windowed_atom_keys) {
                launch_flash_atom_attn(cublas, stream, b_mod_f16, w.proj_q_b, bias_h16, mask_k,
                                       *fap, O_proj, B_samp, B_win, base_rows_q, num_heads, hd, scratch);
            } else {
                launch_flash_dit_attn(cublas, stream, b_mod_f16, w.proj_q_b, bias_h16, mask_k,
                                      *fap, O_proj, B_samp, Q_len, K_stride_h16, num_heads, hd, scratch);
            }
        }

        {
            VPROT_PROF_SCOPE(windowed_atom_keys ? "bg.atom.out_gate" : "bg.dit.out_gate", stream);
            const float* out_gate = (pre_cond && pre_cond->attn_gate) ? pre_cond->attn_gate : nullptr;
            if (!out_gate) {
                float* g_tmp = scratch.alloc<float>(static_cast<size_t>(base_rows_q) * D);
                linear_bf16_f32out(cublas, stream, s_bf16, sh.map(w.out_proj_w), w.out_proj_b, g_tmp, base_rows_q, D, D_cond);
                out_gate = g_tmp;
            }
            size_t total_q = static_cast<size_t>(rows_q) * static_cast<size_t>(D);
            size_t cstride = (B_samp > 1) ? (static_cast<size_t>(base_rows_q) * static_cast<size_t>(D)) : 0;
            sigmoid_gate_resadd_kernel<<<(total_q + 255) / 256, 256, 0, stream>>>(a, out_gate, O_proj, total_q, cstride);
        }

        {
            VPROT_PROF_SCOPE(windowed_atom_keys ? "bg.atom.cond_trans" : "bg.dit.cond_trans", stream);
            run_conditioned_transition_resadd_bf16(
                cublas, stream, a, s_f32, s_bf16, w.transition, sh, rows_q, D, D_cond, 2, scratch, base_rows_q,
                pre_cond ? pre_cond->trans_scale : nullptr,
                pre_cond ? pre_cond->trans_bias : nullptr,
                pre_cond ? pre_cond->trans_gate : nullptr,
                ct_cache);
        }
        return;
    }

    __hip_bfloat16* b_mod = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(rows_q) * D);
    {
        VPROT_PROF_SCOPE(windowed_atom_keys ? "bg.atom.adaln" : "bg.dit.adaln", stream);
        run_adaln_bf16(cublas, stream, a, s_f32, w.adaln, sh, b_mod, rows_q, D, D_cond, scratch, base_rows_q,
                       pre_cond ? pre_cond->attn_scale : nullptr,
                       pre_cond ? pre_cond->attn_bias : nullptr);
    }

    __hip_bfloat16* Q = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(rows_q) * D);
    __hip_bfloat16* K = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(rows_q) * D);
    __hip_bfloat16* V = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(rows_q) * D);
    float* G = scratch.alloc<float>(static_cast<size_t>(rows_q) * D);
    __hip_bfloat16* O_bf16 = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(rows_q) * D);
    float* O_proj = scratch.alloc<float>(static_cast<size_t>(rows_q) * D);

    {
        VPROT_PROF_SCOPE(windowed_atom_keys ? "bg.atom.qkvg_proj" : "bg.dit.qkvg_proj", stream);
        linear_bf16_bf16out(cublas, stream, b_mod, sh.map(w.proj_q_w), w.proj_q_b, Q, rows_q, D, D);
        linear_bf16_bf16out(cublas, stream, b_mod, sh.map(w.proj_k_w), nullptr, K, rows_q, D, D);
        linear_bf16_bf16out(cublas, stream, b_mod, sh.map(w.proj_v_w), nullptr, V, rows_q, D, D);
        linear_bf16_f32out(cublas, stream, b_mod, sh.map(w.proj_g_w), nullptr, G, rows_q, D, D);
    }

    {
        VPROT_PROF_SCOPE(windowed_atom_keys ? "bg.atom.attn_tc" : "bg.dit.attn_tc", stream);
        launch_attn_pair_bias_bf16_tc(cublas, stream, Q, K, V, G, bias, mask_k, O_bf16,
                                      B_samp * B_win, Q_len, K_len, num_heads, hd, bias_stride_h, bias_head_off,
                                      scratch, 1e6f, (B_samp > 1) ? B_win : 0,
                                      windowed_atom_keys, B_samp, B_win, base_rows_q);
    }

    {
        VPROT_PROF_SCOPE(windowed_atom_keys ? "bg.atom.out_proj" : "bg.dit.out_proj", stream);
        linear_bf16_f32out(cublas, stream, O_bf16, sh.map(w.proj_o_w), nullptr, O_proj, rows_q, D, D);
        const float* out_gate = (pre_cond && pre_cond->attn_gate) ? pre_cond->attn_gate : nullptr;
        if (!out_gate) {
            float* g_tmp = scratch.alloc<float>(static_cast<size_t>(base_rows_q) * D);
            linear_bf16_f32out(cublas, stream, s_bf16, sh.map(w.out_proj_w), w.out_proj_b, g_tmp, base_rows_q, D, D_cond);
            out_gate = g_tmp;
        }
        size_t total_q = static_cast<size_t>(rows_q) * static_cast<size_t>(D);
        size_t cstride = (B_samp > 1) ? (static_cast<size_t>(base_rows_q) * static_cast<size_t>(D)) : 0;
        sigmoid_gate_resadd_kernel<<<(total_q + 255) / 256, 256, 0, stream>>>(a, out_gate, O_proj, total_q, cstride);
    }

    {
        VPROT_PROF_SCOPE(windowed_atom_keys ? "bg.atom.cond_trans" : "bg.dit.cond_trans", stream);
        run_conditioned_transition_resadd_bf16(
            cublas, stream, a, s_f32, s_bf16, w.transition, sh, rows_q, D, D_cond, 2, scratch, base_rows_q,
            pre_cond ? pre_cond->trans_scale : nullptr,
            pre_cond ? pre_cond->trans_bias : nullptr,
            pre_cond ? pre_cond->trans_gate : nullptr,
            ct_cache);
    }
}

}  // namespace boltzgen
}  // namespace vprot
