#pragma once

#include "hip_compat.hpp"
#include "wave_ops.hpp"
#include "ef2inv_types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace vprot::ef2inv {

// ============================================================================
// Constant AA permutation tables & constants on device
// ============================================================================
__device__ __constant__ int D_FT_TO_LM_AA[20] = {
    1, 6, 13, 9, 19, 12, 5, 2, 17, 8, 0, 11, 16, 14, 10, 4, 7, 18, 15, 3
};

static constexpr float EF2_ATOM_RMS_EPS = 1.1920928955078125e-7f;
static constexpr int EF2_ATOM_HD = 32;

__device__ __forceinline__ float ef2_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float ef2_gelu_exact(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

__device__ __forceinline__ float ef2_gelu_exact_grad(float x) {
    return 0.5f * (1.0f + erff(x * 0.70710678118654752440f)) +
           x * 0.39894228040143267794f * expf(-0.5f * x * x);
}

__device__ __forceinline__ uint64_t ef2_drop_mix64(uint64_t z) {
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// ============================================================================
// 1. Basic Elementwise & Conversion Kernels
// ============================================================================

__global__ void ef2_add_inplace_k(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < n) dst[tid] += src[tid];
}

__global__ void ef2_add_scaled_k(float* __restrict__ y, const float* __restrict__ x,
                                 const float* __restrict__ u, float a, size_t n) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < n) y[tid] = x[tid] + a * u[tid];
}

__global__ void ef2_axpy_k(float* __restrict__ y, const float* __restrict__ x, float a, size_t n) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < n) y[tid] += a * x[tid];
}

__global__ void ef2_scale_inplace_k(float* __restrict__ x, float a, size_t n) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < n) x[tid] *= a;
}

__global__ void ef2_sigmoid_inplace_k(float* __restrict__ x, size_t n) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < n) x[tid] = ef2_sigmoid(x[tid]);
}

__global__ void ef2_mul_out_k(float* __restrict__ y, const float* __restrict__ a,
                              const float* __restrict__ b, size_t n) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < n) y[tid] = a[tid] * b[tid];
}

__global__ void ef2_relu_out_k(float* __restrict__ y, const float* __restrict__ x, size_t n) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < n) y[tid] = fmaxf(x[tid], 0.0f);
}

__global__ void ef2_silu_fwd_k(const float* __restrict__ x, float* __restrict__ y, size_t n) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < n) {
        float v = x[tid];
        y[tid] = v * ef2_sigmoid(v);
    }
}

__global__ void ef2_gelu_fwd_k(const float* __restrict__ x, float* __restrict__ y, size_t n) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < n) y[tid] = ef2_gelu_exact(x[tid]);
}

__global__ void ef2_gelu_bwd_inplace_k(float* __restrict__ d, const float* __restrict__ x, size_t n) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < n) d[tid] *= ef2_gelu_exact_grad(x[tid]);
}

__global__ void ef2_gate_bwd_k(const float* __restrict__ dy, const float* __restrict__ a,
                               const float* __restrict__ sig, float* __restrict__ da,
                               float* __restrict__ dpre, size_t n) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < n) {
        float s = sig[tid];
        float g = dy[tid];
        da[tid] = g * s;
        dpre[tid] = g * a[tid] * s * (1.0f - s);
    }
}

__global__ void ef2_cast_f32_to_fp16_k(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < n) {
        float v = fminf(65000.0f, fmaxf(-65000.0f, src[tid]));
        dst[tid] = __float2half(v);
    }
}

__global__ void ef2_cast_f32_to_bf16_k(const float* __restrict__ src, __hip_bfloat16* __restrict__ dst, size_t n) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < n) {
        dst[tid] = __float2bfloat16(src[tid]);
    }
}

__global__ void ef2_bias_add_k(float* __restrict__ y, const float* __restrict__ b, size_t rows, int C) {
    size_t total = rows * static_cast<size_t>(C);
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < total) y[tid] += b[tid % static_cast<size_t>(C)];
}

__global__ void ef2_swiglu_fwd_k(const float* __restrict__ h, float* __restrict__ g, size_t rows, int F) {
    size_t Fu = static_cast<size_t>(F);
    size_t total = rows * Fu;
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    size_t r = tid / Fu;
    size_t f = tid % Fu;
    float a = h[r * 2ULL * Fu + f];
    float b = h[r * 2ULL * Fu + Fu + f];
    g[tid] = a * ef2_sigmoid(a) * b;
}

__global__ void ef2_swiglu_bwd_k(const float* __restrict__ h, const float* __restrict__ dg,
                                 float* __restrict__ dh, size_t rows, int F) {
    size_t Fu = static_cast<size_t>(F);
    size_t total = rows * Fu;
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    size_t r = tid / Fu;
    size_t f = tid % Fu;
    float a = h[r * 2ULL * Fu + f];
    float b = h[r * 2ULL * Fu + Fu + f];
    float sg = ef2_sigmoid(a);
    float g = dg[tid];
    dh[r * 2ULL * Fu + f] = g * b * (sg + a * sg * (1.0f - sg));
    dh[r * 2ULL * Fu + Fu + f] = g * a * sg;
}

__global__ void ef2_copy_cols_k(const float* __restrict__ x, int ldx, int x_off,
                                float* __restrict__ y, int ldy, int y_off,
                                size_t rows, int cols) {
    size_t total = rows * static_cast<size_t>(cols);
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    size_t r = tid / static_cast<size_t>(cols);
    int c = static_cast<int>(tid % static_cast<size_t>(cols));
    y[r * static_cast<size_t>(ldy) + static_cast<size_t>(y_off + c)] =
        x[r * static_cast<size_t>(ldx) + static_cast<size_t>(x_off + c)];
}

__global__ void ef2_dropout_hash_k(const float* __restrict__ in, float* __restrict__ out,
                                   size_t n, uint64_t seed, uint64_t stream_id, float p_drop) {
    size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= n) return;
    uint64_t h = ef2_drop_mix64(seed ^ ef2_drop_mix64(stream_id * 0x100000001B3ULL + t));
    float u = static_cast<float>(h >> 40) * (1.0f / 16777216.0f);
    out[t] = (u < p_drop) ? 0.0f : (in[t] / (1.0f - p_drop));
}

// ============================================================================
// 2. LayerNorm Forward & Frozen-Weight Backward (Wave64/Wave32-Safe, Zero Atomics,
//    Dedicated Dual Shared-Memory Buffers -> Zero smem[0] WAR Hazards, FP64 Stats)
// ============================================================================

__device__ __forceinline__ double ef2_block_reduce_sum_f64(double val, double* smem) {
    const int lane = vprot::vprot_lane_id();
    const int wid = vprot::vprot_warp_id();
    const int nwarps = vprot::vprot_num_warps();

    for (int off = warpSize >> 1; off > 0; off >>= 1) {
        val += __shfl_down(val, off);
    }
    if (lane == 0) smem[wid] = val;
    __syncthreads();

    if (threadIdx.x == 0) {
        double tot = 0.0;
        for (int w = 0; w < nwarps; ++w) tot += smem[w];
        smem[0] = tot;
    }
    __syncthreads();
    return smem[0];
}

__global__ void ef2_ln_fwd_k(
    const float* __restrict__ x,
    const float* __restrict__ g,
    const float* __restrict__ b,
    float* __restrict__ y,
    float* __restrict__ mean,
    float* __restrict__ rstd,
    size_t rows, int C, float eps, bool save_stats) {
    size_t r = static_cast<size_t>(blockIdx.x);
    if (r >= rows) return;
    const float* xr = x + r * static_cast<size_t>(C);
    float* yr = y + r * static_cast<size_t>(C);

    __shared__ double smem1[vprot::kMaxWavesPerBlock];
    __shared__ double smem2[vprot::kMaxWavesPerBlock];

    double s = 0.0;
    for (int c = static_cast<int>(threadIdx.x); c < C; c += static_cast<int>(blockDim.x)) {
        s += static_cast<double>(xr[c]);
    }
    double mu_d = ef2_block_reduce_sum_f64(s, smem1) / static_cast<double>(C);
    float mu = static_cast<float>(mu_d);

    double v = 0.0;
    for (int c = static_cast<int>(threadIdx.x); c < C; c += static_cast<int>(blockDim.x)) {
        double d = static_cast<double>(xr[c]) - mu_d;
        v += d * d;
    }
    double var_d = ef2_block_reduce_sum_f64(v, smem2) / static_cast<double>(C);
    float rs = static_cast<float>(1.0 / sqrt(var_d + static_cast<double>(eps)));
    if (save_stats && threadIdx.x == 0) {
        mean[r] = mu;
        rstd[r] = rs;
    }

    for (int c = static_cast<int>(threadIdx.x); c < C; c += static_cast<int>(blockDim.x)) {
        float gv = g ? g[c] : 1.0f;
        float bv = b ? b[c] : 0.0f;
        yr[c] = (xr[c] - mu) * rs * gv + bv;
    }
}

__global__ void ef2_ln_bwd_dx_k(
    const float* __restrict__ x,
    const float* __restrict__ dy,
    const float* __restrict__ g,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    float* __restrict__ dx,
    size_t rows, int C, bool accumulate) {
    size_t r = static_cast<size_t>(blockIdx.x);
    if (r >= rows) return;
    const float* xr = x + r * static_cast<size_t>(C);
    const float* dr = dy + r * static_cast<size_t>(C);
    float* ox = dx + r * static_cast<size_t>(C);

    float mu = mean[r];
    float rs = rstd[r];

    __shared__ double smem1[vprot::kMaxWavesPerBlock];
    __shared__ double smem2[vprot::kMaxWavesPerBlock];

    double s1 = 0.0;
    double s2 = 0.0;
    for (int c = static_cast<int>(threadIdx.x); c < C; c += static_cast<int>(blockDim.x)) {
        float xh = (xr[c] - mu) * rs;
        float dh = dr[c] * (g ? g[c] : 1.0f);
        s1 += static_cast<double>(dh);
        s2 += static_cast<double>(dh) * static_cast<double>(xh);
    }
    float m1 = static_cast<float>(ef2_block_reduce_sum_f64(s1, smem1) / static_cast<double>(C));
    float m2 = static_cast<float>(ef2_block_reduce_sum_f64(s2, smem2) / static_cast<double>(C));

    for (int c = static_cast<int>(threadIdx.x); c < C; c += static_cast<int>(blockDim.x)) {
        float xh = (xr[c] - mu) * rs;
        float dh = dr[c] * (g ? g[c] : 1.0f);
        float v = rs * (dh - m1 - xh * m2);
        ox[c] = accumulate ? (ox[c] + v) : v;
    }
}

// ============================================================================
// 3. ESMC Kernels (Embedding, Exact Float64-Tabled RoPE, Head Ops, SDPA Softmax)
// ============================================================================

__global__ void ef2_embed_lookup_k(
    const int32_t* __restrict__ ids,
    const float* __restrict__ table,
    float* __restrict__ out,
    int R, int C, int V) {
    size_t total = static_cast<size_t>(R) * static_cast<size_t>(C);
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    size_t r = tid / static_cast<size_t>(C);
    int c = static_cast<int>(tid % static_cast<size_t>(C));
    int id = ids[r];
    if (id < 0) id = 0;
    if (id >= V) id = V - 1;
    out[tid] = table[static_cast<size_t>(id) * static_cast<size_t>(C) + static_cast<size_t>(c)];
}

__global__ void ef2_rope_split_half_k(
    float* __restrict__ x,
    const int32_t* __restrict__ pos,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    int rows, int heads, int D, int ld, float sign) {
    int half_d = D >> 1;
    size_t total = static_cast<size_t>(rows) * static_cast<size_t>(heads) * static_cast<size_t>(half_d);
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    int d = static_cast<int>(tid % static_cast<size_t>(half_d));
    size_t rem = tid / static_cast<size_t>(half_d);
    int h = static_cast<int>(rem % static_cast<size_t>(heads));
    int row = static_cast<int>(rem / static_cast<size_t>(heads));
    int pv = pos ? pos[row] : row;
    float c = cos_tbl[static_cast<size_t>(pv) * static_cast<size_t>(half_d) + static_cast<size_t>(d)];
    float s = sin_tbl[static_cast<size_t>(pv) * static_cast<size_t>(half_d) + static_cast<size_t>(d)] * sign;
    float* ptr = x + static_cast<size_t>(row) * static_cast<size_t>(ld) +
                 static_cast<size_t>(h) * static_cast<size_t>(D) + static_cast<size_t>(d);
    float a = ptr[0];
    float b = ptr[half_d];
    ptr[0] = a * c - b * s;
    ptr[half_d] = a * s + b * c;
}

__global__ void ef2_to_heads_k(
    const float* __restrict__ in,
    float* __restrict__ out,
    int R, int H, int D, int ld, int col_off) {
    size_t total = static_cast<size_t>(R) * static_cast<size_t>(H) * static_cast<size_t>(D);
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    int d = static_cast<int>(tid % static_cast<size_t>(D));
    size_t rem = tid / static_cast<size_t>(D);
    int h = static_cast<int>(rem % static_cast<size_t>(H));
    int r = static_cast<int>(rem / static_cast<size_t>(H));
    out[(static_cast<size_t>(h) * static_cast<size_t>(R) + static_cast<size_t>(r)) * static_cast<size_t>(D) +
        static_cast<size_t>(d)] =
        in[static_cast<size_t>(r) * static_cast<size_t>(ld) + static_cast<size_t>(col_off + h * D + d)];
}

__global__ void ef2_from_heads_k(
    const float* __restrict__ in,
    float* __restrict__ out,
    int R, int H, int D, int ld, int col_off, float scale) {
    size_t total = static_cast<size_t>(R) * static_cast<size_t>(H) * static_cast<size_t>(D);
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    int d = static_cast<int>(tid % static_cast<size_t>(D));
    size_t rem = tid / static_cast<size_t>(D);
    int h = static_cast<int>(rem % static_cast<size_t>(H));
    int r = static_cast<int>(rem / static_cast<size_t>(H));
    out[static_cast<size_t>(r) * static_cast<size_t>(ld) + static_cast<size_t>(col_off + h * D + d)] =
        in[(static_cast<size_t>(h) * static_cast<size_t>(R) + static_cast<size_t>(r)) * static_cast<size_t>(D) +
           static_cast<size_t>(d)] * scale;
}

__global__ void ef2_esmc_attn_softmax_k(
    float* __restrict__ S,
    const int32_t* __restrict__ seq_id,
    int nh, int R) {
    size_t gid = static_cast<size_t>(blockIdx.x);
    if (gid >= static_cast<size_t>(nh) * static_cast<size_t>(R)) return;
    int q = static_cast<int>(gid % static_cast<size_t>(R));
    int sq = seq_id ? seq_id[q] : 0;
    float* row = S + gid * static_cast<size_t>(R);

    __shared__ float smem1[vprot::kMaxWavesPerBlock];
    __shared__ float smem2[vprot::kMaxWavesPerBlock];

    float mx = -INFINITY;
    for (int k = static_cast<int>(threadIdx.x); k < R; k += static_cast<int>(blockDim.x)) {
        if (!seq_id || seq_id[k] == sq) {
            mx = fmaxf(mx, row[k]);
        }
    }
    mx = vprot::vprot_block_reduce_max(mx, smem1);

    float sum = 0.0f;
    for (int k = static_cast<int>(threadIdx.x); k < R; k += static_cast<int>(blockDim.x)) {
        float e = (!seq_id || seq_id[k] == sq) ? expf(row[k] - mx) : 0.0f;
        row[k] = e;
        sum += e;
    }
    float tot = vprot::vprot_block_reduce_sum(sum, smem2);
    float inv = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
    for (int k = static_cast<int>(threadIdx.x); k < R; k += static_cast<int>(blockDim.x)) {
        row[k] *= inv;
    }
}

__global__ void ef2_esmc_attn_softmax_bwd_k(
    float* __restrict__ dP,
    const float* __restrict__ P,
    int nh, int R) {
    size_t gid = static_cast<size_t>(blockIdx.x);
    if (gid >= static_cast<size_t>(nh) * static_cast<size_t>(R)) return;
    float* dp = dP + gid * static_cast<size_t>(R);
    const float* pr = P + gid * static_cast<size_t>(R);

    __shared__ float smem[vprot::kMaxWavesPerBlock];

    float dot = 0.0f;
    for (int k = static_cast<int>(threadIdx.x); k < R; k += static_cast<int>(blockDim.x)) {
        dot += pr[k] * dp[k];
    }
    dot = vprot::vprot_block_reduce_sum(dot, smem);
    for (int k = static_cast<int>(threadIdx.x); k < R; k += static_cast<int>(blockDim.x)) {
        dp[k] = pr[k] * (dp[k] - dot);
    }
}

// ============================================================================
// 4. LanguageModelShim, ZInit & Distogram Kernels
// ============================================================================

__global__ void ef2_scatter_tokens_k(
    const float* __restrict__ rows,
    const int32_t* __restrict__ token_to_row,
    const float* __restrict__ zero_row,
    float* __restrict__ out,
    int T, int C) {
    size_t total = static_cast<size_t>(T) * static_cast<size_t>(C);
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    int tok = static_cast<int>(tid / static_cast<size_t>(C));
    int c = static_cast<int>(tid % static_cast<size_t>(C));
    int r = token_to_row[tok];
    out[tid] = (r < 0) ? zero_row[c] : rows[static_cast<size_t>(r) * static_cast<size_t>(C) + static_cast<size_t>(c)];
}

__global__ void ef2_pair_join_k(
    const float* __restrict__ s,
    float* __restrict__ out,
    int T, int i0, int b, int C) {
    size_t total = static_cast<size_t>(b) * static_cast<size_t>(T) * static_cast<size_t>(C);
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    int c = static_cast<int>(tid % static_cast<size_t>(C));
    size_t ij = tid / static_cast<size_t>(C);
    int i = i0 + static_cast<int>(ij / static_cast<size_t>(T));
    int j = static_cast<int>(ij % static_cast<size_t>(T));
    float a = s[static_cast<size_t>(i) * static_cast<size_t>(C) + static_cast<size_t>(c)];
    float v = s[static_cast<size_t>(j) * static_cast<size_t>(C) + static_cast<size_t>(c)];
    out[ij * 2ULL * static_cast<size_t>(C) + static_cast<size_t>(c)] = a * v;
    out[ij * 2ULL * static_cast<size_t>(C) + static_cast<size_t>(C) + static_cast<size_t>(c)] = a - v;
}

__global__ void ef2_rel_onehot_k(
    const int32_t* __restrict__ ri,
    const int32_t* __restrict__ asym,
    const int32_t* __restrict__ sym,
    const int32_t* __restrict__ ent,
    const int32_t* __restrict__ ti,
    float* __restrict__ out,
    int T) {
    const int rb = 32, cb = 2, w = 66, W = 139;
    size_t total = static_cast<size_t>(T) * static_cast<size_t>(T) * static_cast<size_t>(W);
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    int c = static_cast<int>(tid % static_cast<size_t>(W));
    size_t ij = tid / static_cast<size_t>(W);
    int i = static_cast<int>(ij / static_cast<size_t>(T));
    int j = static_cast<int>(ij % static_cast<size_t>(T));
    bool same_c = (asym[i] == asym[j]);
    bool same_r = (ri[i] == ri[j]);
    int d_ri = ri[i] - ri[j] + rb;
    d_ri = d_ri < 0 ? 0 : (d_ri > 2 * rb ? 2 * rb : d_ri);
    int b0 = same_c ? d_ri : (2 * rb + 1);
    int d_ti = ti[i] - ti[j] + rb;
    d_ti = d_ti < 0 ? 0 : (d_ti > 2 * rb ? 2 * rb : d_ti);
    int b1 = (same_c && same_r) ? d_ti : (2 * rb + 1);
    int d_sym = sym[i] - sym[j] + cb;
    d_sym = d_sym < 0 ? 0 : (d_sym > 2 * cb ? 2 * cb : d_sym);
    int b3 = same_c ? (2 * cb + 1) : d_sym;
    bool hit = (c == b0) || (c == w + b1) || (c == 2 * w + 1 + b3) || (c == 2 * w && ent[i] == ent[j]);
    out[tid] = hit ? 1.0f : 0.0f;
}

__global__ void ef2_outer_sum_k(
    const float* __restrict__ rows,
    const float* __restrict__ cols,
    const float* __restrict__ bonds,
    const float* __restrict__ wb,
    const float* __restrict__ lm,
    float* __restrict__ z,
    int T, int C) {
    size_t total = static_cast<size_t>(T) * static_cast<size_t>(T) * static_cast<size_t>(C);
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    int c = static_cast<int>(tid % static_cast<size_t>(C));
    size_t ij = tid / static_cast<size_t>(C);
    int i = static_cast<int>(ij / static_cast<size_t>(T));
    int j = static_cast<int>(ij % static_cast<size_t>(T));
    float v = rows[static_cast<size_t>(i) * static_cast<size_t>(C) + static_cast<size_t>(c)] +
              cols[static_cast<size_t>(j) * static_cast<size_t>(C) + static_cast<size_t>(c)];
    if (bonds && wb) v += bonds[ij] * wb[c];
    if (lm) v += lm[tid];
    z[tid] = v;
}

__global__ void ef2_pair_row_sum_k(
    const float* __restrict__ dz,
    float* __restrict__ out,
    int T, int C, bool by_row) {
    size_t total = static_cast<size_t>(T) * static_cast<size_t>(C);
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    int a = static_cast<int>(tid / static_cast<size_t>(C));
    int c = static_cast<int>(tid % static_cast<size_t>(C));
    float acc = 0.0f;
    for (int k = 0; k < T; ++k) {
        size_t ij = by_row ? (static_cast<size_t>(a) * static_cast<size_t>(T) + static_cast<size_t>(k))
                           : (static_cast<size_t>(k) * static_cast<size_t>(T) + static_cast<size_t>(a));
        acc += dz[ij * static_cast<size_t>(C) + static_cast<size_t>(c)];
    }
    out[tid] = acc;
}

__global__ void ef2_sym_k(
    const float* __restrict__ z,
    float* __restrict__ out,
    int T, int C, bool accumulate) {
    size_t total = static_cast<size_t>(T) * static_cast<size_t>(T) * static_cast<size_t>(C);
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    int c = static_cast<int>(tid % static_cast<size_t>(C));
    size_t ij = tid / static_cast<size_t>(C);
    int i = static_cast<int>(ij / static_cast<size_t>(T));
    int j = static_cast<int>(ij % static_cast<size_t>(T));
    float v = z[tid] + z[(static_cast<size_t>(j) * static_cast<size_t>(T) + static_cast<size_t>(i)) *
                             static_cast<size_t>(C) + static_cast<size_t>(c)];
    if (accumulate) out[tid] += v;
    else out[tid] = v;
}

// ============================================================================
// 5. Atom Attention Encoder Kernels (Forward-Only, Exact FP32)
// ============================================================================

__global__ void ef2_rms_mod_fwd_k(
    const float* __restrict__ x,
    const float* __restrict__ mod,
    float* __restrict__ y,
    int rows, int C, int shift_idx, int scale_idx) {
    int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const float* xr = x + static_cast<size_t>(row) * static_cast<size_t>(C);
    const float* mr = mod + static_cast<size_t>(row) * 6ULL * static_cast<size_t>(C);
    float* yr = y + static_cast<size_t>(row) * static_cast<size_t>(C);

    __shared__ double smem[vprot::kMaxWavesPerBlock];

    double s = 0.0;
    for (int c = static_cast<int>(threadIdx.x); c < C; c += static_cast<int>(blockDim.x)) {
        double xv = static_cast<double>(xr[c]);
        s += xv * xv;
    }
    float iv = static_cast<float>(1.0 / sqrt(ef2_block_reduce_sum_f64(s, smem) / static_cast<double>(C) +
                                             static_cast<double>(EF2_ATOM_RMS_EPS)));
    for (int c = static_cast<int>(threadIdx.x); c < C; c += static_cast<int>(blockDim.x)) {
        float h = xr[c] * iv;
        yr[c] = h * (1.0f + mr[scale_idx * C + c]) + mr[shift_idx * C + c];
    }
}

__global__ void ef2_atom_gated_add_k(
    float* __restrict__ x,
    const float* __restrict__ mod,
    const float* __restrict__ d,
    int A, int C, int which) {
    size_t total = static_cast<size_t>(A) * static_cast<size_t>(C);
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    size_t a = tid / static_cast<size_t>(C);
    int c = static_cast<int>(tid % static_cast<size_t>(C));
    x[tid] += mod[a * 6ULL * static_cast<size_t>(C) + static_cast<size_t>(which * C + c)] * d[tid];
}

__global__ void ef2_atom_qk_prep_k(
    float* __restrict__ qkv,
    const float* __restrict__ cosT,
    const float* __restrict__ sinT,
    int A, int C) {
    int heads = C / EF2_ATOM_HD;
    size_t total = static_cast<size_t>(A) * 2ULL * static_cast<size_t>(heads);
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    int h = static_cast<int>(tid % static_cast<size_t>(heads));
    int part = static_cast<int>((tid / static_cast<size_t>(heads)) % 2ULL);
    size_t a = tid / (2ULL * static_cast<size_t>(heads));

    float* ptr = qkv + a * 3ULL * static_cast<size_t>(C) + static_cast<size_t>(part * C + h * EF2_ATOM_HD);
    double s = 0.0;
    for (int d = 0; d < EF2_ATOM_HD; ++d) {
        double pv = static_cast<double>(ptr[d]);
        s += pv * pv;
    }
    float iv = static_cast<float>(1.0 / sqrt(s / static_cast<double>(EF2_ATOM_HD) +
                                             static_cast<double>(EF2_ATOM_RMS_EPS)));
    float n[32];
    for (int d = 0; d < EF2_ATOM_HD; ++d) n[d] = ptr[d] * iv;
    for (int d = 0; d < EF2_ATOM_HD; ++d) {
        float c = cosT[a * 16ULL + static_cast<size_t>(d & 15)];
        float sn = sinT[a * 16ULL + static_cast<size_t>(d & 15)];
        ptr[d] = n[d] * c + (d < 16 ? -1.0f : 1.0f) * n[d ^ 16] * sn;
    }
}

__global__ void ef2_swa_scores_k(
    const float* __restrict__ qkv,
    const int32_t* __restrict__ valid,
    float* __restrict__ P,
    int nValid, int hw, int C, float scale) {
    int heads = C / EF2_ATOM_HD;
    int W = 2 * hw + 1;
    size_t total = static_cast<size_t>(heads) * static_cast<size_t>(nValid);
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    int h = static_cast<int>(tid / static_cast<size_t>(nValid));
    int r = static_cast<int>(tid % static_cast<size_t>(nValid));
    const float* q = qkv + static_cast<size_t>(valid[r]) * 3ULL * static_cast<size_t>(C) +
                     static_cast<size_t>(h * EF2_ATOM_HD);
    float* prow = P + tid * static_cast<size_t>(W);
    float mx = -INFINITY;
    for (int o = 0; o < W; ++o) {
        int k = r - hw + o;
        if (k < 0 || k >= nValid) {
            prow[o] = -INFINITY;
            continue;
        }
        const float* kk = qkv + static_cast<size_t>(valid[k]) * 3ULL * static_cast<size_t>(C) +
                          static_cast<size_t>(C + h * EF2_ATOM_HD);
        float s = 0.0f;
        for (int d = 0; d < EF2_ATOM_HD; ++d) s += q[d] * kk[d];
        float sc = s * scale;
        prow[o] = sc;
        mx = fmaxf(mx, sc);
    }
    float sum = 0.0f;
    for (int o = 0; o < W; ++o) {
        float e = (prow[o] == -INFINITY) ? 0.0f : expf(prow[o] - mx);
        prow[o] = e;
        sum += e;
    }
    float inv = 1.0f / sum;
    for (int o = 0; o < W; ++o) prow[o] *= inv;
}

__global__ void ef2_swa_apply_k(
    const float* __restrict__ qkv,
    const int32_t* __restrict__ valid,
    const float* __restrict__ P,
    float* __restrict__ ctx,
    int nValid, int hw, int C) {
    int heads = C / EF2_ATOM_HD;
    int W = 2 * hw + 1;
    size_t total = static_cast<size_t>(heads) * static_cast<size_t>(nValid) * static_cast<size_t>(EF2_ATOM_HD);
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    int d = static_cast<int>(tid % static_cast<size_t>(EF2_ATOM_HD));
    size_t hr = tid / static_cast<size_t>(EF2_ATOM_HD);
    int h = static_cast<int>(hr / static_cast<size_t>(nValid));
    int r = static_cast<int>(hr % static_cast<size_t>(nValid));
    const float* prow = P + hr * static_cast<size_t>(W);
    float s = 0.0f;
    for (int o = 0; o < W; ++o) {
        int k = r - hw + o;
        if (k < 0 || k >= nValid) continue;
        s += prow[o] * qkv[static_cast<size_t>(valid[k]) * 3ULL * static_cast<size_t>(C) +
                           static_cast<size_t>(2 * C + h * EF2_ATOM_HD + d)];
    }
    ctx[static_cast<size_t>(valid[r]) * static_cast<size_t>(C) + static_cast<size_t>(h * EF2_ATOM_HD + d)] = s;
}

__global__ void ef2_atom_gate_live_k(
    const float* __restrict__ ctx,
    const float* __restrict__ g,
    const float* __restrict__ mask,
    float* __restrict__ out,
    int A, int C) {
    size_t total = static_cast<size_t>(A) * static_cast<size_t>(C);
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    size_t a = tid / static_cast<size_t>(C);
    out[tid] = (mask[a] == 0.0f) ? 0.0f : (ctx[tid] * ef2_sigmoid(g[tid]));
}

__global__ void ef2_atom_pool_to_sinputs_k(
    const float* __restrict__ tok_a,
    const int32_t* __restrict__ tok_start,
    const int32_t* __restrict__ tok_atoms,
    float* __restrict__ s_inputs,
    int T, int Ct, int Si) {
    size_t total = static_cast<size_t>(T) * static_cast<size_t>(Ct);
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    int tok = static_cast<int>(tid / static_cast<size_t>(Ct));
    int c = static_cast<int>(tid % static_cast<size_t>(Ct));
    int a0 = tok_start[tok];
    int a1 = tok_start[tok + 1];
    float s = 0.0f;
    for (int k = a0; k < a1; ++k) {
        s += tok_a[static_cast<size_t>(tok_atoms[k]) * static_cast<size_t>(Ct) + static_cast<size_t>(c)];
    }
    s_inputs[static_cast<size_t>(tok) * static_cast<size_t>(Si) + static_cast<size_t>(c)] =
        (a1 > a0) ? (s / static_cast<float>(a1 - a0)) : 0.0f;
}

// ============================================================================
// 6. TriMul Tiled Channel-Major Split/Merge Kernels (Blocked [a | b], Zero Atomics)
// ============================================================================

__global__ void ef2_tri_split_ab_tiled_k(
    const float* __restrict__ proj,
    const float* __restrict__ gate,
    float* __restrict__ A_out,
    float* __restrict__ B_out,
    size_t pr1, int I) {
    __shared__ float tile[32][33];
    int I2 = 2 * I;
    int c0 = static_cast<int>(blockIdx.x) * 32;
    size_t r0 = static_cast<size_t>(blockIdx.y) * 32ULL;

    for (int k = 0; k < 32; k += 8) {
        size_t r = r0 + static_cast<size_t>(threadIdx.y + k);
        int c = c0 + static_cast<int>(threadIdx.x);
        float v = 0.0f;
        if (r < pr1 && c < I2) {
            size_t idx = r * static_cast<size_t>(I2) + static_cast<size_t>(c);
            v = proj[idx] * gate[idx];
        }
        tile[threadIdx.y + k][threadIdx.x] = v;
    }
    __syncthreads();

    for (int k = 0; k < 32; k += 8) {
        int c = c0 + static_cast<int>(threadIdx.y + k);
        size_t r = r0 + static_cast<size_t>(threadIdx.x);
        if (c < I2 && r < pr1) {
            float v = tile[threadIdx.x][threadIdx.y + k];
            if (c < I) A_out[static_cast<size_t>(c) * pr1 + r] = v;
            else B_out[static_cast<size_t>(c - I) * pr1 + r] = v;
        }
    }
}

__global__ void ef2_tri_merge_center_tiled_k(
    const float* __restrict__ ccm,
    float* __restrict__ center,
    size_t pr1, int I) {
    __shared__ float tile[32][33];
    int c0 = static_cast<int>(blockIdx.x) * 32;
    size_t r0 = static_cast<size_t>(blockIdx.y) * 32ULL;

    for (int k = 0; k < 32; k += 8) {
        int c = c0 + static_cast<int>(threadIdx.y + k);
        size_t r = r0 + static_cast<size_t>(threadIdx.x);
        float v = 0.0f;
        if (c < I && r < pr1) v = ccm[static_cast<size_t>(c) * pr1 + r];
        tile[threadIdx.y + k][threadIdx.x] = v;
    }
    __syncthreads();

    for (int k = 0; k < 32; k += 8) {
        size_t r = r0 + static_cast<size_t>(threadIdx.y + k);
        int c = c0 + static_cast<int>(threadIdx.x);
        if (r < pr1 && c < I) {
            center[r * static_cast<size_t>(I) + static_cast<size_t>(c)] = tile[threadIdx.x][threadIdx.y + k];
        }
    }
}

__global__ void ef2_tri_split_dcenter_tiled_k(
    const float* __restrict__ dcenter,
    float* __restrict__ dccm,
    size_t pr1, int I) {
    __shared__ float tile[32][33];
    int c0 = static_cast<int>(blockIdx.x) * 32;
    size_t r0 = static_cast<size_t>(blockIdx.y) * 32ULL;

    for (int k = 0; k < 32; k += 8) {
        size_t r = r0 + static_cast<size_t>(threadIdx.y + k);
        int c = c0 + static_cast<int>(threadIdx.x);
        float v = 0.0f;
        if (r < pr1 && c < I) v = dcenter[r * static_cast<size_t>(I) + static_cast<size_t>(c)];
        tile[threadIdx.y + k][threadIdx.x] = v;
    }
    __syncthreads();

    for (int k = 0; k < 32; k += 8) {
        int c = c0 + static_cast<int>(threadIdx.y + k);
        size_t r = r0 + static_cast<size_t>(threadIdx.x);
        if (c < I && r < pr1) {
            dccm[static_cast<size_t>(c) * pr1 + r] = tile[threadIdx.x][threadIdx.y + k];
        }
    }
}

__global__ void ef2_tri_merge_gate_bwd_tiled_k(
    const float* __restrict__ dA,
    const float* __restrict__ dB,
    const float* __restrict__ proj,
    const float* __restrict__ gate,
    float* __restrict__ dproj,
    float* __restrict__ dgp,
    size_t pr1, int I) {
    __shared__ float tile[32][33];
    int I2 = 2 * I;
    int c0 = static_cast<int>(blockIdx.x) * 32;
    size_t r0 = static_cast<size_t>(blockIdx.y) * 32ULL;

    for (int k = 0; k < 32; k += 8) {
        int c = c0 + static_cast<int>(threadIdx.y + k);
        size_t r = r0 + static_cast<size_t>(threadIdx.x);
        float v = 0.0f;
        if (c < I2 && r < pr1) {
            if (c < I) v = dA[static_cast<size_t>(c) * pr1 + r];
            else v = dB[static_cast<size_t>(c - I) * pr1 + r];
        }
        tile[threadIdx.y + k][threadIdx.x] = v;
    }
    __syncthreads();

    for (int k = 0; k < 32; k += 8) {
        size_t r = r0 + static_cast<size_t>(threadIdx.y + k);
        int c = c0 + static_cast<int>(threadIdx.x);
        if (r < pr1 && c < I2) {
            size_t idx = r * static_cast<size_t>(I2) + static_cast<size_t>(c);
            float d = tile[threadIdx.x][threadIdx.y + k];
            float sg = gate[idx];
            dproj[idx] = d * sg;
            dgp[idx] = d * proj[idx] * sg * (1.0f - sg);
        }
    }
}

// ============================================================================
// 7. Softmax, Soft-AAtype Splicing, Structural Losses, and PLM NLL (Zero Atomics)
// ============================================================================

__global__ void ef2_softmax_temp_fwd_k(
    const float* __restrict__ logits,
    float* __restrict__ probs,
    int L_b, float inv_T) {
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= L_b) return;
    const float* lg = logits + i * 20;
    float* pr = probs + i * 20;
    float mx = -1e30f;
    for (int a = 0; a < 20; ++a) mx = fmaxf(mx, lg[a] * inv_T);
    float sum = 0.0f;
    float tmp[20];
    for (int a = 0; a < 20; ++a) {
        tmp[a] = expf(lg[a] * inv_T - mx);
        sum += tmp[a];
    }
    float inv_s = 1.0f / sum;
    for (int a = 0; a < 20; ++a) pr[a] = tmp[a] * inv_s;
}

__global__ void ef2_softmax_temp_bwd_k(
    const float* __restrict__ probs,
    const float* __restrict__ dprobs,
    float* __restrict__ dlogits,
    int L_b, float inv_T) {
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= L_b) return;
    const float* pr = probs + i * 20;
    const float* dp = dprobs + i * 20;
    float* dl = dlogits + i * 20;
    float dot = 0.0f;
    for (int a = 0; a < 20; ++a) dot += pr[a] * dp[a];
    for (int a = 0; a < 20; ++a) dl[a] = pr[a] * (dp[a] - dot) * inv_T;
}

__global__ void ef2_splice_soft_aatype_k(
    const int32_t* __restrict__ target_ft_aa,
    const float* __restrict__ binder_probs,
    float* __restrict__ s_inputs,
    int L_t, int L_b, int Ct, int Si) {
    int T = L_t + L_b;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(T) * FT_NUM_RES_TYPES) return;
    int t = static_cast<int>(idx / FT_NUM_RES_TYPES);
    int k = static_cast<int>(idx % FT_NUM_RES_TYPES);
    float val = 0.0f;
    if (t < L_t) {
        int aa = target_ft_aa[t];
        val = (k == aa + FT_AA_OFFSET) ? 1.0f : 0.0f;
    } else {
        int bi = t - L_t;
        if (k >= FT_AA_OFFSET && k < FT_AA_OFFSET + 20) {
            val = binder_probs[bi * 20 + (k - FT_AA_OFFSET)];
        }
    }
    s_inputs[static_cast<size_t>(t) * static_cast<size_t>(Si) + static_cast<size_t>(Ct + k)] = val;
}

__global__ void ef2_extract_binder_grad_k(
    const float* __restrict__ ds_inputs,
    float* __restrict__ d_binder_probs,
    int L_t, int L_b, int Ct, int Si) {
    int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= L_b * 20) return;
    int bi = idx / 20;
    int a = idx % 20;
    d_binder_probs[idx] = ds_inputs[static_cast<size_t>(L_t + bi) * static_cast<size_t>(Si) +
                                    static_cast<size_t>(Ct + FT_AA_OFFSET + a)];
}

__global__ void ef2_binned_entropy_fwd_k(
    const float* __restrict__ dgram,
    const float* __restrict__ bin_dist,
    float* __restrict__ entropy,
    int T, int B, float cutoff) {
    size_t ij = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (ij >= static_cast<size_t>(T) * static_cast<size_t>(T)) return;
    const float* d = dgram + ij * static_cast<size_t>(B);

    float mx_all = -1e30f;
    float mx_cut = -1e30f;
    for (int b = 0; b < B; ++b) {
        float v = d[b];
        mx_all = fmaxf(mx_all, v);
        float vm = (bin_dist[b] < cutoff) ? v : (v - 1e7f);
        mx_cut = fmaxf(mx_cut, vm);
    }
    float sum_all = 0.0f;
    float sum_cut = 0.0f;
    for (int b = 0; b < B; ++b) {
        float v = d[b];
        sum_all += expf(v - mx_all);
        float vm = (bin_dist[b] < cutoff) ? v : (v - 1e7f);
        sum_cut += expf(vm - mx_cut);
    }
    float lse_all = mx_all + logf(sum_all);
    float inv_cut = 1.0f / sum_cut;
    float H = 0.0f;
    for (int b = 0; b < B; ++b) {
        float v = d[b];
        float vm = (bin_dist[b] < cutoff) ? v : (v - 1e7f);
        float q = expf(vm - mx_cut) * inv_cut;
        float log_p = v - lse_all;
        H -= q * log_p;
    }
    entropy[ij] = H;
}

__global__ void ef2_contact_mink_weights_k(
    const float* __restrict__ metric,
    const uint8_t* __restrict__ row_mask,
    const uint8_t* __restrict__ col_mask,
    float* __restrict__ row_vals,
    float* __restrict__ pair_grad_scale,
    int T, int k, int min_sep, float loss_weight) {
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= T) return;

    for (int j = 0; j < T; ++j) {
        pair_grad_scale[static_cast<size_t>(i) * static_cast<size_t>(T) + static_cast<size_t>(j)] = 0.0f;
    }
    if (!row_mask[i]) {
        row_vals[i] = 0.0f;
        return;
    }

    int n_rows_active = 0;
    for (int r = 0; r < T; ++r) n_rows_active += row_mask[r] ? 1 : 0;
    float row_scale = loss_weight / (static_cast<float>(n_rows_active) + 1e-8f);

    float best_v[8];
    int best_j[8];
    for (int m = 0; m < k; ++m) {
        best_v[m] = 1e30f;
        best_j[m] = -1;
    }
    int valid_cnt = 0;
    for (int j = 0; j < T; ++j) {
        if (!col_mask[j]) continue;
        if (min_sep > 0 && abs(i - j) < min_sep) continue;
        float v = metric[static_cast<size_t>(i) * static_cast<size_t>(T) + static_cast<size_t>(j)];
        ++valid_cnt;
        if (v < best_v[k - 1]) {
            int pos = k - 1;
            while (pos > 0 && v < best_v[pos - 1]) {
                best_v[pos] = best_v[pos - 1];
                best_j[pos] = best_j[pos - 1];
                --pos;
            }
            best_v[pos] = v;
            best_j[pos] = j;
        }
    }
    int used = (valid_cnt < k) ? valid_cnt : k;
    float sum = 0.0f;
    float pair_w = row_scale / (static_cast<float>(used) + 1e-8f);
    for (int m = 0; m < used; ++m) {
        sum += best_v[m];
        if (best_j[m] >= 0) {
            pair_grad_scale[static_cast<size_t>(i) * static_cast<size_t>(T) + static_cast<size_t>(best_j[m])] = pair_w;
        }
    }
    row_vals[i] = sum / (static_cast<float>(used) + 1e-8f);
}

__global__ void ef2_binned_entropy_bwd_k(
    const float* __restrict__ dgram,
    const float* __restrict__ bin_dist,
    const float* __restrict__ pair_grad_scale,
    float* __restrict__ d_dgram,
    int T, int B, float cutoff) {
    size_t ij = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (ij >= static_cast<size_t>(T) * static_cast<size_t>(T)) return;
    float scale = pair_grad_scale[ij];
    if (scale == 0.0f) return;

    const float* d = dgram + ij * static_cast<size_t>(B);
    float* dd = d_dgram + ij * static_cast<size_t>(B);

    float mx_all = -1e30f;
    float mx_cut = -1e30f;
    for (int b = 0; b < B; ++b) {
        float v = d[b];
        mx_all = fmaxf(mx_all, v);
        float vm = (bin_dist[b] < cutoff) ? v : (v - 1e7f);
        mx_cut = fmaxf(mx_cut, vm);
    }
    float sum_all = 0.0f;
    float sum_cut = 0.0f;
    for (int b = 0; b < B; ++b) {
        float v = d[b];
        sum_all += expf(v - mx_all);
        float vm = (bin_dist[b] < cutoff) ? v : (v - 1e7f);
        sum_cut += expf(vm - mx_cut);
    }
    float lse_all = mx_all + logf(sum_all);
    float inv_all = 1.0f / sum_all;
    float inv_cut = 1.0f / sum_cut;

    float H = 0.0f;
    for (int b = 0; b < B; ++b) {
        float v = d[b];
        float vm = (bin_dist[b] < cutoff) ? v : (v - 1e7f);
        float q = expf(vm - mx_cut) * inv_cut;
        H -= q * (v - lse_all);
    }
    for (int b = 0; b < B; ++b) {
        float v = d[b];
        float vm = (bin_dist[b] < cutoff) ? v : (v - 1e7f);
        float p = expf(v - mx_all) * inv_all;
        float q = expf(vm - mx_cut) * inv_cut;
        float log_p = v - lse_all;
        float dH_dv = (p - q) - q * (log_p + H);
        dd[b] += scale * dH_dv;
    }
}

__global__ void ef2_glob_pair_sq_k(
    const float* __restrict__ dgram,
    const float* __restrict__ bin_dist,
    float* __restrict__ e_sq_out,
    int T, int L_t, int L_b, int B) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(L_b) * static_cast<size_t>(L_b)) return;
    int bi = static_cast<int>(idx / static_cast<size_t>(L_b));
    int bj = static_cast<int>(idx % static_cast<size_t>(L_b));
    if (bj >= bi) {
        e_sq_out[idx] = 0.0f;
        return;
    }
    const float* d = dgram + (static_cast<size_t>(L_t + bi) * static_cast<size_t>(T) +
                              static_cast<size_t>(L_t + bj)) * static_cast<size_t>(B);
    float mx = -1e30f;
    for (int b = 0; b < B; ++b) mx = fmaxf(mx, d[b]);
    float sum = 0.0f;
    for (int b = 0; b < B; ++b) sum += expf(d[b] - mx);
    float inv_s = 1.0f / sum;
    float esq = 0.0f;
    for (int b = 0; b < B; ++b) {
        float p = expf(d[b] - mx) * inv_s;
        float bd = fminf(bin_dist[b], 27.0f);
        esq += p * bd * bd;
    }
    e_sq_out[idx] = esq;
}

__global__ void ef2_glob_bwd_k(
    const float* __restrict__ dgram,
    const float* __restrict__ bin_dist,
    float* __restrict__ d_dgram,
    int T, int L_t, int L_b, int B, float d_esq_scale) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(L_b) * static_cast<size_t>(L_b)) return;
    int bi = static_cast<int>(idx / static_cast<size_t>(L_b));
    int bj = static_cast<int>(idx % static_cast<size_t>(L_b));
    if (bj >= bi) return;
    size_t off = (static_cast<size_t>(L_t + bi) * static_cast<size_t>(T) +
                  static_cast<size_t>(L_t + bj)) * static_cast<size_t>(B);
    const float* d = dgram + off;
    float* dd = d_dgram + off;

    float mx = -1e30f;
    for (int b = 0; b < B; ++b) mx = fmaxf(mx, d[b]);
    float sum = 0.0f;
    for (int b = 0; b < B; ++b) sum += expf(d[b] - mx);
    float inv_s = 1.0f / sum;
    float esq = 0.0f;
    for (int b = 0; b < B; ++b) {
        float p = expf(d[b] - mx) * inv_s;
        float bd = fminf(bin_dist[b], 27.0f);
        esq += p * bd * bd;
    }
    for (int b = 0; b < B; ++b) {
        float p = expf(d[b] - mx) * inv_s;
        float bd = fminf(bin_dist[b], 27.0f);
        dd[b] += d_esq_scale * p * (bd * bd - esq);
    }
}

__global__ void ef2_epitope_measure_fwd_k(
    const float* __restrict__ dgram,
    const float* __restrict__ bin_dist,
    float* __restrict__ measure,
    int T, int B, float cutoff) {
    size_t ij = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (ij >= static_cast<size_t>(T) * static_cast<size_t>(T)) return;
    const float* d = dgram + ij * static_cast<size_t>(B);
    float mx = -1e30f;
    for (int b = 0; b < B; ++b) mx = fmaxf(mx, d[b]);
    float sum = 0.0f;
    for (int b = 0; b < B; ++b) sum += expf(d[b] - mx);
    float inv_s = 1.0f / sum;
    float p_pos = 0.0f;
    for (int b = 0; b < B; ++b) {
        if (bin_dist[b] < cutoff) p_pos += expf(d[b] - mx) * inv_s;
    }
    measure[ij] = -logf(p_pos + 1e-8f);
}

__global__ void ef2_epitope_measure_bwd_k(
    const float* __restrict__ dgram,
    const float* __restrict__ bin_dist,
    const float* __restrict__ pair_grad_scale,
    float* __restrict__ d_dgram,
    int T, int B, float cutoff) {
    size_t ij = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (ij >= static_cast<size_t>(T) * static_cast<size_t>(T)) return;
    float scale = pair_grad_scale[ij];
    if (scale == 0.0f) return;
    const float* d = dgram + ij * static_cast<size_t>(B);
    float* dd = d_dgram + ij * static_cast<size_t>(B);

    float mx = -1e30f;
    for (int b = 0; b < B; ++b) mx = fmaxf(mx, d[b]);
    float sum = 0.0f;
    for (int b = 0; b < B; ++b) sum += expf(d[b] - mx);
    float inv_s = 1.0f / sum;
    float p_pos = 0.0f;
    for (int b = 0; b < B; ++b) {
        if (bin_dist[b] < cutoff) p_pos += expf(d[b] - mx) * inv_s;
    }
    float coeff = -scale / (p_pos + 1e-8f);
    for (int b = 0; b < B; ++b) {
        float p = expf(d[b] - mx) * inv_s;
        float ind = (bin_dist[b] < cutoff) ? 1.0f : 0.0f;
        dd[b] += coeff * p * (ind - p_pos);
    }
}

__global__ void ef2_build_plm_inputs_k(
    const float* __restrict__ binder_probs,
    const uint8_t* __restrict__ pass_masks,
    float* __restrict__ target_esm,
    float* __restrict__ masked_chunks,
    int L_b, int n_passes, int vocab, bool straight_through) {
    int seq_len = L_b + 2;
    int total_rows = n_passes * seq_len;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(total_rows) * static_cast<size_t>(vocab)) return;

    int row = static_cast<int>(idx / static_cast<size_t>(vocab));
    int v = static_cast<int>(idx % static_cast<size_t>(vocab));
    int pass = row / seq_len;
    int pos = row % seq_len;

    if (pos == 0) {
        masked_chunks[idx] = (v == ESM_CLS_ID) ? 1.0f : 0.0f;
        return;
    }
    if (pos == seq_len - 1) {
        masked_chunks[idx] = (v == ESM_EOS_ID) ? 1.0f : 0.0f;
        return;
    }
    int bi = pos - 1;
    int best_esm = 0;
    float best_p = -1.0f;
    float esm_p_for_v = 0.0f;
    for (int ft = 0; ft < 20; ++ft) {
        float p = binder_probs[bi * 20 + ft];
        int esm = D_FT_TO_LM_AA[ft];
        if (pass == 0 && v == 0) {
            target_esm[bi * 20 + esm] = p;
        }
        if (v == ESM_AA_OFFSET + esm) {
            esm_p_for_v = p;
        }
        if (p > best_p || (p == best_p && esm < best_esm)) {
            best_p = p;
            best_esm = esm;
        }
    }
    if (pass_masks[pass * L_b + bi]) {
        masked_chunks[idx] = (v == ESM_MASK_ID) ? 1.0f : 0.0f;
    } else if (straight_through) {
        masked_chunks[idx] = (v == ESM_AA_OFFSET + best_esm) ? 1.0f : 0.0f;
    } else {
        masked_chunks[idx] = esm_p_for_v;
    }
}

__global__ void ef2_plm_nll_fwd_bwd_k(
    const float* __restrict__ logits,
    const float* __restrict__ target_esm,
    const uint8_t* __restrict__ pass_masks,
    float* __restrict__ nll_buf,
    float* __restrict__ d_logits,
    float* __restrict__ d_target_per_pass,
    int L_b, int n_passes, int vocab, int total_masked) {
    int seq_len = L_b + 2;
    int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= n_passes * seq_len) return;

    int pass = row / seq_len;
    int pos = row % seq_len;
    float* dl = d_logits + static_cast<size_t>(row) * static_cast<size_t>(vocab);

    if (pos == 0 || pos == seq_len - 1) {
        for (int v = 0; v < vocab; ++v) dl[v] = 0.0f;
        return;
    }
    int bi = pos - 1;
    int m_idx = pass * L_b + bi;
    float* dt = d_target_per_pass + static_cast<size_t>(m_idx) * 20ULL;

    if (!pass_masks[m_idx]) {
        nll_buf[m_idx] = 0.0f;
        for (int v = 0; v < vocab; ++v) dl[v] = 0.0f;
        for (int a = 0; a < 20; ++a) dt[a] = 0.0f;
        return;
    }

    const float* lg = logits + static_cast<size_t>(row) * static_cast<size_t>(vocab);
    float mx = -1e30f;
    for (int v = 0; v < vocab; ++v) mx = fmaxf(mx, lg[v]);
    float sum = 0.0f;
    for (int v = 0; v < vocab; ++v) sum += expf(lg[v] - mx);
    float lse = mx + logf(sum);
    float inv_s = 1.0f / sum;
    float inv_m = 1.0f / static_cast<float>(total_masked);

    const float* tw = target_esm + bi * 20;
    float tw_sum = 0.0f;
    float nll = 0.0f;
    for (int a = 0; a < 20; ++a) {
        float lp = lg[ESM_AA_OFFSET + a] - lse;
        tw_sum += tw[a];
        nll -= lp * tw[a];
        dt[a] = -lp * inv_m;
    }
    nll_buf[m_idx] = nll;

    for (int v = 0; v < vocab; ++v) {
        float p = expf(lg[v] - mx) * inv_s;
        float t = (v >= ESM_AA_OFFSET && v < ESM_AA_OFFSET + 20) ? tw[v - ESM_AA_OFFSET] : 0.0f;
        dl[v] = (p * tw_sum - t) * inv_m;
    }
}

__global__ void ef2_plm_reduce_binder_grad_k(
    const float* __restrict__ d_target_per_pass,
    const float* __restrict__ d_chunks,
    const uint8_t* __restrict__ pass_masks,
    float* __restrict__ d_binder_probs,
    int L_b, int n_passes, int vocab) {
    int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= L_b * 20) return;
    int bi = idx / 20;
    int ft = idx % 20;
    int esm = D_FT_TO_LM_AA[ft];
    int seq_len = L_b + 2;

    float acc = 0.0f;
    for (int p = 0; p < n_passes; ++p) {
        int m_idx = p * L_b + bi;
        acc += d_target_per_pass[static_cast<size_t>(m_idx) * 20ULL + static_cast<size_t>(esm)];
        if (!pass_masks[m_idx]) {
            int row = p * seq_len + (bi + 1);
            acc += d_chunks[static_cast<size_t>(row) * static_cast<size_t>(vocab) +
                            static_cast<size_t>(ESM_AA_OFFSET + esm)];
        }
    }
    d_binder_probs[idx] = acc;
}

// ============================================================================
// 8. Host Loss & Optimizer Helpers (Exact Match to CUDA/Metal Oracles)
// ============================================================================

inline std::vector<float> make_ef2_bin_midpoints(int n_bins = 128) {
    std::vector<float> edges(n_bins + 1);
    edges[0] = 1.0f;
    for (int i = 0; i < n_bins - 1; ++i) {
        edges[1 + i] = 2.0f + 50.0f * (static_cast<float>(i) / static_cast<float>(n_bins - 2));
    }
    edges[n_bins] = 57.0f;
    std::vector<float> mid(n_bins);
    for (int i = 0; i < n_bins; ++i) {
        mid[i] = 0.5f * (edges[i] + edges[i + 1]);
    }
    return mid;
}

inline void apply_normalized_sgd_step_host(
    std::vector<float>& logits,
    const std::vector<float>& g_struct,
    const std::vector<float>& g_plm,
    const std::vector<float>& grad_mask,
    int L_b, float plm_weight, float lr, float temperature) {
    auto normalize_grad = [&](const std::vector<float>& g) -> std::vector<float> {
        std::vector<float> out(static_cast<size_t>(L_b) * 20, 0.0f);
        double norm_sq = 0.0;
        int eff_L = 0;
        for (int i = 0; i < L_b; ++i) {
            double row_sq = 0.0;
            for (int a = 0; a < 20; ++a) {
                size_t k = static_cast<size_t>(i) * 20 + a;
                float mg = g[k] * grad_mask[k];
                out[k] = mg;
                row_sq += static_cast<double>(mg) * mg;
            }
            if (row_sq > 0.0) ++eff_L;
            norm_sq += row_sq;
        }
        double scale = std::sqrt(static_cast<double>(eff_L)) / (std::sqrt(norm_sq) + 1e-7);
        for (size_t k = 0; k < out.size(); ++k) {
            out[k] = static_cast<float>(out[k] * scale) * grad_mask[k];
        }
        return out;
    };

    auto ns = normalize_grad(g_struct);
    auto np = normalize_grad(g_plm);
    float step_lr = lr * temperature;
    for (size_t k = 0; k < logits.size(); ++k) {
        float comb = ns[k] + plm_weight * np[k];
        logits[k] -= step_lr * comb;
    }
}

inline float compute_distogram_iptm_proxy_host(
    const float* dgram,
    const std::vector<float>& bin_dist,
    int L_t, int L_b, int B, float cutoff = 22.0f) {
    int T = L_t + L_b;
    std::vector<double> entropies;
    entropies.reserve(static_cast<size_t>(L_b) * L_t);
    for (int bi = 0; bi < L_b; ++bi) {
        int row = L_t + bi;
        for (int tj = 0; tj < L_t; ++tj) {
            const float* d = dgram + (static_cast<size_t>(row) * T + tj) * B;
            double mx = -1e300;
            for (int b = 0; b < B; ++b) mx = std::max(mx, static_cast<double>(d[b]));
            double sum = 0.0;
            for (int b = 0; b < B; ++b) sum += std::exp(static_cast<double>(d[b]) - mx);
            double inv_s = 1.0 / sum;
            double p_cut_sum = 0.0;
            for (int b = 0; b < B; ++b) {
                if (bin_dist[b] < cutoff) p_cut_sum += std::exp(static_cast<double>(d[b]) - mx) * inv_s;
            }
            double H = 0.0;
            for (int b = 0; b < B; ++b) {
                if (bin_dist[b] < cutoff) {
                    double pc = (std::exp(static_cast<double>(d[b]) - mx) * inv_s) / (p_cut_sum + 1e-8);
                    H -= pc * std::log(pc + 1e-10);
                }
            }
            entropies.push_back(H);
        }
    }
    std::sort(entropies.begin(), entropies.end());
    int k = std::min(L_b, static_cast<int>(entropies.size()));
    double mean_h = 0.0;
    for (int i = 0; i < k; ++i) mean_h += entropies[i];
    mean_h /= std::max(1, k);
    double conf = 1.0 - mean_h / std::log(51.0);
    return static_cast<float>(std::max(0.0, std::min(1.0, conf)));
}

}  // namespace vprot::ef2inv
