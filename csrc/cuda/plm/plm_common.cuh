#pragma once

#include "cuda_utils.cuh"
#include "tc_ops.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace vprot {
namespace plm {

// ============================================================================
// Shared PLM CUDA Kernels (Zero atomicAdd, Deterministic FP32 & BF16 TC)
// ============================================================================

__global__ inline void embed_lookup_f32_kernel(const int32_t* __restrict__ ids,
                                               const float* __restrict__ table,
                                               float* __restrict__ out,
                                               int T, int D, int vocab_size) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(T) * static_cast<size_t>(D);
    if (idx >= total) return;
    int t = static_cast<int>(idx / static_cast<size_t>(D));
    int d = static_cast<int>(idx - static_cast<size_t>(t) * static_cast<size_t>(D));
    int tok = ids[t];
    if (tok < 0 || tok >= vocab_size) tok = 0;
    out[idx] = table[static_cast<size_t>(tok) * static_cast<size_t>(D) + d];
}

inline void launch_embed_lookup_f32(const int32_t* ids, const float* table, float* out,
                                    int T, int D, int vocab_size, cudaStream_t stream) {
    if (T <= 0 || D <= 0) return;
    size_t total = static_cast<size_t>(T) * static_cast<size_t>(D);
    embed_lookup_f32_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        ids, table, out, T, D, vocab_size);
}

// General arbitrary-width LayerNorm (supports D = 960, 1024, 1152, 1536, 2560, 4096+)
// Supports strided input/output (ldx, ldy) and optional gamma/beta.
template <typename OutT>
__global__ inline void layernorm_row_strided_kernel(const float* __restrict__ x,
                                                    const float* __restrict__ gamma,
                                                    const float* __restrict__ beta,
                                                    OutT* __restrict__ y,
                                                    int rows, int D, int ldx, int ldy,
                                                    float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + static_cast<size_t>(r) * static_cast<size_t>(ldx);
    OutT* yr = y + static_cast<size_t>(r) * static_cast<size_t>(ldy);

    __shared__ float smem[32];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nwarps = (blockDim.x + 31) >> 5;

    float sum = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) sum += xr[i];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float tsum = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) tsum += __shfl_down_sync(0xffffffffu, tsum, off);
        if (lane == 0) smem[0] = tsum / static_cast<float>(D);
    }
    __syncthreads();
    float mean = smem[0];
    __syncthreads();

    float vsum = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float d = xr[i] - mean;
        vsum += d * d;
    }
    for (int off = 16; off > 0; off >>= 1) vsum += __shfl_down_sync(0xffffffffu, vsum, off);
    if (lane == 0) smem[wid] = vsum;
    __syncthreads();
    if (wid == 0) {
        float tv = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) tv += __shfl_down_sync(0xffffffffu, tv, off);
        if (lane == 0) smem[0] = rsqrtf(tv / static_cast<float>(D) + eps);
    }
    __syncthreads();
    float inv_std = smem[0];

    for (int i = tid; i < D; i += blockDim.x) {
        float v = (xr[i] - mean) * inv_std;
        if (gamma) v *= gamma[i];
        if (beta) v += beta[i];
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
            yr[i] = __float2bfloat16_rn(v);
        } else {
            yr[i] = v;
        }
    }
}

template <typename OutT>
inline void launch_plm_layernorm(const float* x, const float* gamma, const float* beta,
                                 OutT* y, int rows, int D, float eps, cudaStream_t stream,
                                 int ldx = 0, int ldy = 0) {
    if (rows <= 0 || D <= 0) return;
    int sx = (ldx > 0) ? ldx : D;
    int sy = (ldy > 0) ? ldy : D;
    int threads = 256;
    if (D <= 128) threads = 128;
    else if (D >= 2048) threads = 512;
    layernorm_row_strided_kernel<OutT><<<rows, threads, 0, stream>>>(
        x, gamma, beta, y, rows, D, sx, sy, eps);
}

// NeoX split-half RoPE (ESM-C): pairs (d, d + head_dim/2) inside each head.
__global__ inline void rope_neox_f32_kernel(float* __restrict__ x,
                                            int T, int num_heads, int head_dim,
                                            int row_stride, int pos_offset,
                                            float rope_base) {
    int half = head_dim >> 1;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(T) * static_cast<size_t>(num_heads) * static_cast<size_t>(half);
    if (idx >= total) return;
    int d = static_cast<int>(idx % static_cast<size_t>(half));
    size_t tmp = idx / static_cast<size_t>(half);
    int h = static_cast<int>(tmp % static_cast<size_t>(num_heads));
    int t = static_cast<int>(tmp / static_cast<size_t>(num_heads));

    float exponent = static_cast<float>(2 * d) / static_cast<float>(head_dim);
    float inv_freq = 1.0f / powf(rope_base, exponent);
    float angle = static_cast<float>(pos_offset + t) * inv_freq;
    float s = sinf(angle);
    float c = cosf(angle);

    float* p = x + static_cast<size_t>(t) * static_cast<size_t>(row_stride) +
               static_cast<size_t>(h) * static_cast<size_t>(head_dim) + d;
    float a = p[0];
    float b = p[half];
    p[0] = a * c - b * s;
    p[half] = a * s + b * c;
}

inline void launch_rope_neox_f32(float* x, int T, int num_heads, int head_dim,
                                 int row_stride, int pos_offset, float rope_base,
                                 cudaStream_t stream) {
    int half = head_dim >> 1;
    size_t total = static_cast<size_t>(T) * static_cast<size_t>(num_heads) * static_cast<size_t>(half);
    if (total == 0) return;
    rope_neox_f32_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        x, T, num_heads, head_dim, row_stride, pos_offset, rope_base);
}

// GPT-J partial interleaved RoPE (ProGen2): pairs (2*j, 2*j + 1) for j in [0, rotary_dim/2).
__global__ inline void rope_interleaved_f32_kernel(float* __restrict__ x,
                                                   int T, int num_heads, int head_dim,
                                                   int rotary_dim, int row_stride,
                                                   int pos_offset, float rope_base) {
    int half_rot = rotary_dim >> 1;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(T) * static_cast<size_t>(num_heads) * static_cast<size_t>(half_rot);
    if (idx >= total) return;
    int j = static_cast<int>(idx % static_cast<size_t>(half_rot));
    size_t tmp = idx / static_cast<size_t>(half_rot);
    int h = static_cast<int>(tmp % static_cast<size_t>(num_heads));
    int t = static_cast<int>(tmp / static_cast<size_t>(num_heads));

    float exponent = static_cast<float>(2 * j) / static_cast<float>(rotary_dim);
    float inv_freq = 1.0f / powf(rope_base, exponent);
    float angle = static_cast<float>(pos_offset + t) * inv_freq;
    float s = sinf(angle);
    float c = cosf(angle);

    float* p = x + static_cast<size_t>(t) * static_cast<size_t>(row_stride) +
               static_cast<size_t>(h) * static_cast<size_t>(head_dim) + 2 * j;
    float x0 = p[0];
    float x1 = p[1];
    p[0] = x0 * c - x1 * s;
    p[1] = x1 * c + x0 * s;
}

inline void launch_rope_interleaved_f32(float* x, int T, int num_heads, int head_dim,
                                        int rotary_dim, int row_stride, int pos_offset,
                                        float rope_base, cudaStream_t stream) {
    int half_rot = rotary_dim >> 1;
    size_t total = static_cast<size_t>(T) * static_cast<size_t>(num_heads) * static_cast<size_t>(half_rot);
    if (total == 0) return;
    rope_interleaved_f32_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        x, T, num_heads, head_dim, rotary_dim, row_stride, pos_offset, rope_base);
}

// SwiGLU (ESM-C): silu(h[r, c]) * h[r, F + c]
template <typename OutT>
__global__ inline void swiglu_split_kernel(const float* __restrict__ h,
                                           OutT* __restrict__ out,
                                           int rows, int F) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * static_cast<size_t>(F);
    if (idx >= total) return;
    size_t r = idx / static_cast<size_t>(F);
    int c = static_cast<int>(idx - r * static_cast<size_t>(F));
    float x1 = h[r * static_cast<size_t>(2 * F) + c];
    float x2 = h[r * static_cast<size_t>(2 * F) + F + c];
    float v = (x1 / (1.0f + expf(-x1))) * x2;
    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
        out[idx] = __float2bfloat16_rn(v);
    } else {
        out[idx] = v;
    }
}

template <typename OutT>
inline void launch_swiglu_split(const float* h, OutT* out, int rows, int F, cudaStream_t stream) {
    size_t total = static_cast<size_t>(rows) * static_cast<size_t>(F);
    if (total == 0) return;
    swiglu_split_kernel<OutT><<<(total + 255) / 256, 256, 0, stream>>>(h, out, rows, F);
}

// NewGELU (HuggingFace `gelu_new` used by ProGen2):
// 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
__device__ __forceinline__ float gelu_new_f32(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

template <typename OutT>
__global__ inline void add_bias_gelu_new_kernel(const float* __restrict__ x,
                                                const float* __restrict__ bias,
                                                OutT* __restrict__ out,
                                                int rows, int cols) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    if (idx >= total) return;
    int c = static_cast<int>(idx % static_cast<size_t>(cols));
    float v = x[idx] + (bias ? bias[c] : 0.0f);
    float g = gelu_new_f32(v);
    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
        out[idx] = __float2bfloat16_rn(g);
    } else {
        out[idx] = g;
    }
}

template <typename OutT>
inline void launch_add_bias_gelu_new(const float* x, const float* bias, OutT* out,
                                     int rows, int cols, cudaStream_t stream) {
    size_t total = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    if (total == 0) return;
    add_bias_gelu_new_kernel<OutT><<<(total + 255) / 256, 256, 0, stream>>>(
        x, bias, out, rows, cols);
}

// Exact GELU (PyTorch `nn.GELU()` used by ESM-C sequence_head)
__global__ inline void add_bias_gelu_exact_f32_kernel(float* __restrict__ x,
                                                      const float* __restrict__ bias,
                                                      int rows, int cols) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    if (idx >= total) return;
    int c = static_cast<int>(idx % static_cast<size_t>(cols));
    float v = x[idx] + (bias ? bias[c] : 0.0f);
    x[idx] = 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
}

inline void launch_add_bias_gelu_exact_f32(float* x, const float* bias, int rows, int cols,
                                           cudaStream_t stream) {
    size_t total = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    if (total == 0) return;
    add_bias_gelu_exact_f32_kernel<<<(total + 255) / 256, 256, 0, stream>>>(x, bias, rows, cols);
}

// Warp-per-row exact FP32 Softmax for [H_grp, T_q, T_k] scores.
// Supports bidirectional (optional seq_ids chain mask) or causal (j <= offset + q).
template <bool CAUSAL>
__global__ inline void attn_softmax_f32_kernel(float* __restrict__ S,
                                               const int32_t* __restrict__ seq_ids,
                                               int T_q, int T_k, int total_rows,
                                               int pos_offset, float scale) {
    size_t row = static_cast<size_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= static_cast<size_t>(total_rows)) return;
    int lane = threadIdx.x & 31;
    int q = static_cast<int>(row % static_cast<size_t>(T_q));
    float* sr = S + row * static_cast<size_t>(T_k);
    int sq = (!CAUSAL && seq_ids) ? seq_ids[q] : 0;
    int max_k = CAUSAL ? (pos_offset + q + 1) : T_k;

    float m = -INFINITY;
    for (int j = lane; j < T_k; j += 32) {
        bool valid = CAUSAL ? (j < max_k) : (!seq_ids || (seq_ids[j] == sq && sq >= 0));
        float v = valid ? (sr[j] * scale) : -INFINITY;
        sr[j] = v;
        m = fmaxf(m, v);
    }
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));

    float sum = 0.0f;
    for (int j = lane; j < T_k; j += 32) {
        float v = sr[j];
        float e = (v > -1e30f) ? expf(v - m) : 0.0f;
        sr[j] = e;
        sum += e;
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int j = lane; j < T_k; j += 32) sr[j] *= inv;
}

template <bool CAUSAL>
inline void launch_attn_softmax_f32(float* S, const int32_t* seq_ids,
                                    int T_q, int T_k, int H_grp, int pos_offset,
                                    float scale, cudaStream_t stream) {
    int total_rows = H_grp * T_q;
    if (total_rows <= 0) return;
    int warps_per_block = 8;
    int blocks = (total_rows + warps_per_block - 1) / warps_per_block;
    attn_softmax_f32_kernel<CAUSAL><<<blocks, warps_per_block * 32, 0, stream>>>(
        S, seq_ids, T_q, T_k, total_rows, pos_offset, scale);
}

// ============================================================================
// Tiled Online-Softmax Flash Attention (O(1) HBM workspace, Zero atomicAdd)
// Supports arbitrary head_dim <= 256 (64, 80, 96, 256), bidirectional & causal,
// optional seq_ids chain mask, and direct FP32 or BF16 output.
// 4 warps (128 threads) per block -> 4 query rows share K/V shared-memory tiles.
// ============================================================================
template <bool CAUSAL, int MAX_REG, int BK, typename OutT>
__global__ inline void flash_attn_online_kernel(const float* __restrict__ Q,
                                                const float* __restrict__ K,
                                                const float* __restrict__ V,
                                                const int32_t* __restrict__ seq_ids,
                                                OutT* __restrict__ O,
                                                int T_q, int T_k, int num_heads, int head_dim,
                                                int q_row_stride, int k_row_stride, int v_row_stride,
                                                int o_row_stride, int pos_offset, float scale) {
    // Shared memory tile for K and V: [2][BK][head_dim]
    extern __shared__ float smem[];
    float* sK = smem;
    float* sV = smem + static_cast<size_t>(BK) * static_cast<size_t>(head_dim);

    int tid = threadIdx.x;
    int wid = tid >> 5;   // 0..3 (4 warps = 4 query rows per block)
    int lane = tid & 31;  // 0..31
    int h = blockIdx.y;
    int q_base = blockIdx.x * 4;
    int q = q_base + wid;
    bool q_valid = (q < T_q);
    int sq = (!CAUSAL && seq_ids && q_valid) ? seq_ids[q] : 0;

    float q_reg[MAX_REG];
    float acc_reg[MAX_REG];
    #pragma unroll
    for (int r = 0; r < MAX_REG; ++r) {
        int d = r * 32 + lane;
        q_reg[r] = (q_valid && d < head_dim)
                       ? Q[static_cast<size_t>(q) * q_row_stride + h * head_dim + d]
                       : 0.0f;
        acc_reg[r] = 0.0f;
    }

    float m_val = -INFINITY;
    float l_val = 0.0f;

    // For causal masking, the block's furthest query is min(q_base + 3, T_q - 1)
    int block_max_k = CAUSAL ? min(T_k, pos_offset + min(q_base + 3, T_q - 1) + 1) : T_k;
    int q_max_k = CAUSAL ? min(T_k, pos_offset + q + 1) : T_k;

    for (int k0 = 0; k0 < block_max_k; k0 += BK) {
        int tile_k = min(BK, block_max_k - k0);
        int tile_elems = tile_k * head_dim;
        for (int idx = tid; idx < tile_elems; idx += blockDim.x) {
            int kt = idx / head_dim;
            int d = idx - kt * head_dim;
            int gk = k0 + kt;
            sK[idx] = K[static_cast<size_t>(gk) * k_row_stride + h * head_dim + d];
            sV[idx] = V[static_cast<size_t>(gk) * v_row_stride + h * head_dim + d];
        }
        __syncthreads();

        if (q_valid) {
            int local_end = CAUSAL ? min(tile_k, max(0, q_max_k - k0)) : tile_k;
            for (int kt = 0; kt < local_end; ++kt) {
                if (!CAUSAL && seq_ids) {
                    int sk = seq_ids[k0 + kt];
                    if (sq < 0 || sk != sq) continue;
                }
                const float* kr = sK + kt * head_dim;
                float dot = 0.0f;
                #pragma unroll
                for (int r = 0; r < MAX_REG; ++r) {
                    int d = r * 32 + lane;
                    if (d < head_dim) dot += q_reg[r] * kr[d];
                }
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xffffffffu, dot, off);
                }
                float s = dot * scale;
                float m_new = fmaxf(m_val, s);
                float alpha = (m_val > -1e30f) ? expf(m_val - m_new) : 0.0f;
                float p = expf(s - m_new);
                l_val = l_val * alpha + p;
                const float* vr = sV + kt * head_dim;
                #pragma unroll
                for (int r = 0; r < MAX_REG; ++r) {
                    int d = r * 32 + lane;
                    if (d < head_dim) acc_reg[r] = acc_reg[r] * alpha + p * vr[d];
                }
                m_val = m_new;
            }
        }
        __syncthreads();
    }

    if (q_valid) {
        float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        OutT* orow = O + static_cast<size_t>(q) * o_row_stride + h * head_dim;
        #pragma unroll
        for (int r = 0; r < MAX_REG; ++r) {
            int d = r * 32 + lane;
            if (d < head_dim) {
                float v = acc_reg[r] * inv_l;
                if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                    orow[d] = __float2bfloat16_rn(v);
                } else {
                    orow[d] = v;
                }
            }
        }
    }
}

template <bool CAUSAL, typename OutT>
inline void launch_flash_attn_online(const float* Q, const float* K, const float* V,
                                     const int32_t* seq_ids, OutT* O,
                                     int T_q, int T_k, int num_heads, int head_dim,
                                     int q_row_stride, int k_row_stride, int v_row_stride,
                                     int o_row_stride, int pos_offset, float scale,
                                     cudaStream_t stream) {
    if (T_q <= 0 || T_k <= 0 || num_heads <= 0) return;
    dim3 grid((T_q + 3) / 4, num_heads);
    if (head_dim <= 64) {
        constexpr int BK = 32;
        size_t smem = 2ULL * BK * head_dim * sizeof(float);
        flash_attn_online_kernel<CAUSAL, 2, BK, OutT><<<grid, 128, smem, stream>>>(
            Q, K, V, seq_ids, O, T_q, T_k, num_heads, head_dim,
            q_row_stride, k_row_stride, v_row_stride, o_row_stride, pos_offset, scale);
    } else if (head_dim <= 128) {
        constexpr int BK = 32;
        size_t smem = 2ULL * BK * head_dim * sizeof(float);
        flash_attn_online_kernel<CAUSAL, 4, BK, OutT><<<grid, 128, smem, stream>>>(
            Q, K, V, seq_ids, O, T_q, T_k, num_heads, head_dim,
            q_row_stride, k_row_stride, v_row_stride, o_row_stride, pos_offset, scale);
    } else if (head_dim <= 256) {
        constexpr int BK = 16;
        size_t smem = 2ULL * BK * head_dim * sizeof(float);
        flash_attn_online_kernel<CAUSAL, 8, BK, OutT><<<grid, 128, smem, stream>>>(
            Q, K, V, seq_ids, O, T_q, T_k, num_heads, head_dim,
            q_row_stride, k_row_stride, v_row_stride, o_row_stride, pos_offset, scale);
    } else {
        throw std::runtime_error("flash_attn_online supports head_dim <= 256");
    }
}

// ============================================================================
// KV-Cache Write & Single-Token Decode Attention (ProGen2 Autoregressive)
// KV Cache layout per layer: K_cache[H, max_len, head_dim], V_cache[H, max_len, head_dim]
// ============================================================================
__global__ inline void write_kv_cache_kernel(const float* __restrict__ K_in,
                                             const float* __restrict__ V_in,
                                             float* __restrict__ K_cache,
                                             float* __restrict__ V_cache,
                                             int T, int num_heads, int head_dim,
                                             int kv_in_stride, int max_len, int pos_offset) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(T) * static_cast<size_t>(num_heads) * static_cast<size_t>(head_dim);
    if (idx >= total) return;
    int d = static_cast<int>(idx % static_cast<size_t>(head_dim));
    size_t tmp = idx / static_cast<size_t>(head_dim);
    int h = static_cast<int>(tmp % static_cast<size_t>(num_heads));
    int t = static_cast<int>(tmp / static_cast<size_t>(num_heads));
    size_t src_off = static_cast<size_t>(t) * kv_in_stride + static_cast<size_t>(h) * head_dim + d;
    size_t dst_off = (static_cast<size_t>(h) * max_len + static_cast<size_t>(pos_offset + t)) * head_dim + d;
    K_cache[dst_off] = K_in[src_off];
    V_cache[dst_off] = V_in[src_off];
}

inline void launch_write_kv_cache(const float* K_in, const float* V_in,
                                  float* K_cache, float* V_cache,
                                  int T, int num_heads, int head_dim,
                                  int kv_in_stride, int max_len, int pos_offset,
                                  cudaStream_t stream) {
    size_t total = static_cast<size_t>(T) * static_cast<size_t>(num_heads) * static_cast<size_t>(head_dim);
    if (total == 0) return;
    write_kv_cache_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        K_in, V_in, K_cache, V_cache, T, num_heads, head_dim, kv_in_stride, max_len, pos_offset);
}

// Single-token decode attention: 1 block (4 warps = 128 threads) per head.
// Warps split keys [0..total_len-1] strided by 4, then merge (m, l, acc) deterministically.
template <int MAX_REG, typename OutT>
__global__ inline void decode_attn_kv_kernel(const float* __restrict__ Q,
                                             const float* __restrict__ K_cache,
                                             const float* __restrict__ V_cache,
                                             OutT* __restrict__ O,
                                             int total_len, int max_len, int head_dim,
                                             float scale) {
    int h = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    const float* qh = Q + static_cast<size_t>(h) * head_dim;
    const float* kh_base = K_cache + static_cast<size_t>(h) * max_len * head_dim;
    const float* vh_base = V_cache + static_cast<size_t>(h) * max_len * head_dim;

    float q_reg[MAX_REG];
    float acc_reg[MAX_REG];
    #pragma unroll
    for (int r = 0; r < MAX_REG; ++r) {
        int d = r * 32 + lane;
        q_reg[r] = (d < head_dim) ? qh[d] : 0.0f;
        acc_reg[r] = 0.0f;
    }

    float m_val = -INFINITY;
    float l_val = 0.0f;
    for (int k = wid; k < total_len; k += 4) {
        const float* kr = kh_base + static_cast<size_t>(k) * head_dim;
        float dot = 0.0f;
        #pragma unroll
        for (int r = 0; r < MAX_REG; ++r) {
            int d = r * 32 + lane;
            if (d < head_dim) dot += q_reg[r] * kr[d];
        }
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        float s = dot * scale;
        float m_new = fmaxf(m_val, s);
        float alpha = (m_val > -1e30f) ? expf(m_val - m_new) : 0.0f;
        float p = expf(s - m_new);
        l_val = l_val * alpha + p;
        const float* vr = vh_base + static_cast<size_t>(k) * head_dim;
        #pragma unroll
        for (int r = 0; r < MAX_REG; ++r) {
            int d = r * 32 + lane;
            if (d < head_dim) acc_reg[r] = acc_reg[r] * alpha + p * vr[d];
        }
        m_val = m_new;
    }

    // Merge 4 warps via shared memory (deterministic fixed warp order 0..3)
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_acc[4][256];
    if (lane == 0) {
        s_m[wid] = m_val;
        s_l[wid] = l_val;
    }
    #pragma unroll
    for (int r = 0; r < MAX_REG; ++r) {
        int d = r * 32 + lane;
        if (d < head_dim) s_acc[wid][d] = acc_reg[r];
    }
    __syncthreads();

    if (wid == 0) {
        float mg = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        float w0 = (s_m[0] > -1e30f) ? expf(s_m[0] - mg) : 0.0f;
        float w1 = (s_m[1] > -1e30f) ? expf(s_m[1] - mg) : 0.0f;
        float w2 = (s_m[2] > -1e30f) ? expf(s_m[2] - mg) : 0.0f;
        float w3 = (s_m[3] > -1e30f) ? expf(s_m[3] - mg) : 0.0f;
        float lg = w0 * s_l[0] + w1 * s_l[1] + w2 * s_l[2] + w3 * s_l[3];
        float inv_lg = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
        OutT* oh = O + static_cast<size_t>(h) * head_dim;
        #pragma unroll
        for (int r = 0; r < MAX_REG; ++r) {
            int d = r * 32 + lane;
            if (d < head_dim) {
                float v = (w0 * s_acc[0][d] + w1 * s_acc[1][d] +
                           w2 * s_acc[2][d] + w3 * s_acc[3][d]) * inv_lg;
                if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                    oh[d] = __float2bfloat16_rn(v);
                } else {
                    oh[d] = v;
                }
            }
        }
    }
}

template <typename OutT>
inline void launch_decode_attn_kv(const float* Q, const float* K_cache, const float* V_cache,
                                  OutT* O, int total_len, int max_len, int num_heads, int head_dim,
                                  float scale, cudaStream_t stream) {
    if (total_len <= 0 || num_heads <= 0) return;
    if (head_dim <= 64) {
        decode_attn_kv_kernel<2, OutT><<<num_heads, 128, 0, stream>>>(
            Q, K_cache, V_cache, O, total_len, max_len, head_dim, scale);
    } else if (head_dim <= 128) {
        decode_attn_kv_kernel<4, OutT><<<num_heads, 128, 0, stream>>>(
            Q, K_cache, V_cache, O, total_len, max_len, head_dim, scale);
    } else if (head_dim <= 256) {
        decode_attn_kv_kernel<8, OutT><<<num_heads, 128, 0, stream>>>(
            Q, K_cache, V_cache, O, total_len, max_len, head_dim, scale);
    } else {
        throw std::runtime_error("decode_attn_kv supports head_dim <= 256");
    }
}

// Helper: exact FP32 linear Y[M, N] = alpha * X[M, K] @ W[N, K]^T + beta * Y + bias
inline void plm_linear_f32(cublasHandle_t cublas, cudaStream_t stream,
                           const float* X, const float* W, const float* bias,
                           float* Y, int M, int N, int K,
                           float alpha = 1.0f, float beta = 0.0f) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    gemm_nn_t_f32(cublas, M, N, K, X, K, W, K, Y, N, alpha, beta);
    if (bias) {
        size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
        add_bias_f32_tc_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            Y, bias, static_cast<size_t>(M), N);
    }
}

// Helper: BF16 TC linear Y[M, N] = alpha * X_bf16[M, K] @ W_bf16[N, K]^T + beta * Y + bias
inline void plm_linear_bf16_f32out(cublasHandle_t cublas, cudaStream_t stream,
                                   const __nv_bfloat16* X_bf16, const __nv_bfloat16* W_bf16,
                                   const float* bias, float* Y, int M, int N, int K,
                                   float alpha = 1.0f, float beta = 0.0f) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    gemm_bf16_nn_t_f32out(cublas, M, N, K, X_bf16, W_bf16, Y, alpha, beta);
    if (bias) {
        size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
        add_bias_f32_tc_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            Y, bias, static_cast<size_t>(M), N);
    }
}

// Host utility: compute log-softmax of logits row [V] in float64 for exact scoring
inline double log_softmax_at(const float* logits, int V, int target_id) {
    float max_v = logits[0];
    for (int i = 1; i < V; ++i) {
        if (logits[i] > max_v) max_v = logits[i];
    }
    double sum_exp = 0.0;
    for (int i = 0; i < V; ++i) {
        sum_exp += std::exp(static_cast<double>(logits[i] - max_v));
    }
    double lse = static_cast<double>(max_v) + std::log(sum_exp);
    return static_cast<double>(logits[target_id]) - lse;
}

}  // namespace plm
}  // namespace vprot
