#pragma once
// Native AMD ROCm / HIP Pair-Biased Attention with Sigmoid Output Gate
// (BoltzGen Pairformer TriAttn starting & zero-transpose ending, DiT, and AtomEnc/AtomDec).
// Zero NVIDIA PTX, zero warpSize == 32 assumptions.
// Uses full-rate FP16 rocBLAS Matrix Cores (FP32 accumulation) + wave64/wave32-safe HIP kernels.

#include "cuda_utils.cuh"
#include "rocblas_ops.hpp"
#include "tc_ops.cuh"
#include "wave_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace vprot {

struct FusedAttnPacked {
    int C_in = 0;
    int D_tot = 0;  // H * hd
    int C_out = 0;
    __half* d_wqkvg = nullptr;  // [4 * D_tot, C_in] row-major FP16
    __half* d_wo = nullptr;     // [C_out, D_tot] row-major FP16
    __half* d_wbias = nullptr;  // [H, C_in] row-major FP16 (optional, used by TriAttn)
};

namespace fa_detail {

__global__ inline void pack_qkvgo_f16_kernel(
    const float* __restrict__ qw,
    const float* __restrict__ kw,
    const float* __restrict__ vw,
    const float* __restrict__ gw,
    const float* __restrict__ ow,
    const float* __restrict__ bw,
    __half* __restrict__ dst_qkvg,
    __half* __restrict__ dst_o,
    __half* __restrict__ dst_b,
    int C_in, int D_tot, int C_out, int H_bias) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t n_q = static_cast<size_t>(D_tot) * C_in;
    size_t n_qkvg = 4 * n_q;
    size_t n_o = static_cast<size_t>(C_out) * D_tot;
    size_t n_b = bw ? (static_cast<size_t>(H_bias) * C_in) : 0;
    if (idx < n_qkvg) {
        int part = static_cast<int>(idx / n_q);
        size_t off = idx - static_cast<size_t>(part) * n_q;
        const float* src = (part == 0) ? qw : (part == 1 ? kw : (part == 2 ? vw : gw));
        dst_qkvg[idx] = __float2half_rn(src[off]);
    } else if (idx < n_qkvg + n_o) {
        dst_o[idx - n_qkvg] = __float2half_rn(ow[idx - n_qkvg]);
    } else if (idx < n_qkvg + n_o + n_b) {
        dst_b[idx - n_qkvg - n_o] = __float2half_rn(bw[idx - n_qkvg - n_o]);
    }
}

// Wave64/wave32-safe FP32 LayerNorm -> FP16 [rows, C]
__global__ inline void layernorm_f32_to_f16_kernel(
    const float* __restrict__ X,
    const float* __restrict__ W,
    const float* __restrict__ B,
    __half* __restrict__ Y,
    int rows, int C, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = X + static_cast<size_t>(r) * C;
    __half* yr = Y + static_cast<size_t>(r) * C;

    __shared__ float smem1[kMaxWavesPerBlock];
    __shared__ float smem2[kMaxWavesPerBlock];
    float sum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) sum += xr[c];
    float mean = vprot_block_reduce_sum(sum, smem1) / static_cast<float>(C);

    float var = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float d = xr[c] - mean;
        var += d * d;
    }
    float inv = rsqrtf(vprot_block_reduce_sum(var, smem2) / static_cast<float>(C) + eps);

    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float v = (xr[c] - mean) * inv;
        if (W) v *= W[c];
        if (B) v += B[c];
        yr[c] = __float2half_rn(v);
    }
}

// Wave64/wave32-safe single-pass fused LayerNorm(a) * sigmoid(s_scale) + s_bias -> FP16
__global__ inline void layernorm_adaln_to_f16_kernel(
    const float* __restrict__ a,
    const float* __restrict__ s_scale,
    const float* __restrict__ s_bias,
    __half* __restrict__ out,
    int rows, int C, int cond_rows, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* ar = a + static_cast<size_t>(r) * C;
    int cr = (cond_rows > 0 && cond_rows < rows) ? (r % cond_rows) : r;
    const float* sc_r = s_scale + static_cast<size_t>(cr) * C;
    const float* bi_r = s_bias + static_cast<size_t>(cr) * C;
    __half* orow = out + static_cast<size_t>(r) * C;

    __shared__ float smem1[kMaxWavesPerBlock];
    __shared__ float smem2[kMaxWavesPerBlock];
    float sum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) sum += ar[c];
    float mean = vprot_block_reduce_sum(sum, smem1) / static_cast<float>(C);

    float var = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float d = ar[c] - mean;
        var += d * d;
    }
    float inv = rsqrtf(vprot_block_reduce_sum(var, smem2) / static_cast<float>(C) + eps);

    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float an = (ar[c] - mean) * inv;
        float sig = 1.0f / (1.0f + expf(-sc_r[c]));
        orow[c] = __float2half_rn(sig * an + bi_r[c]);
    }
}

// Transpose [B_bias, Q, K, H] (FP32) -> [H, B_bias, Q, K_stride] (FP16, natural-log units).
// If transpose_qk=true (TriAttnEnd): reads [k, q, h] when writing [h, q, k].
__global__ inline void pack_bias_f16_kernel(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    int B_bias, int Q, int K, int K_stride, int H, bool transpose_qk) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(H) * B_bias * Q * K_stride;
    if (idx >= total) return;
    int k = static_cast<int>(idx % K_stride);
    size_t tmp = idx / K_stride;
    int q = static_cast<int>(tmp % Q);
    tmp /= Q;
    int b = static_cast<int>(tmp % B_bias);
    int h = static_cast<int>(tmp / B_bias);
    if (k >= K) {
        dst[idx] = __float2half_rn(0.0f);
        return;
    }
    size_t s_idx;
    if (transpose_qk) {
        s_idx = (static_cast<size_t>(k) * Q + q) * H + h;
    } else {
        s_idx = ((static_cast<size_t>(b) * Q + q) * K + k) * H + h;
    }
    dst[idx] = __float2half_rn(src[s_idx]);
}

// Pack Q, K, V from merged qkvg [N, N, 4*D] slice row in [r0, r0+cr) into [cr*H, N, hd] (FP16).
// Supports both starting (row=i, pos=j) and zero-transpose ending (row=j, pos=i)!
__global__ inline void pack_tri_qkv_from_qkvg_f16_kernel(
    const __half* __restrict__ qkvg,
    __half* __restrict__ Q_ch,
    __half* __restrict__ K_ch,
    __half* __restrict__ V_ch,
    int r0, int cr, int N, int H, int hd, bool starting) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(cr) * H * N * hd;
    if (idx >= total) return;
    int d = static_cast<int>(idx % hd);
    size_t tmp = idx / hd;
    int p = static_cast<int>(tmp % N);
    tmp /= N;
    int h = static_cast<int>(tmp % H);
    int dr = static_cast<int>(tmp / H);
    int r = r0 + dr;
    int D = H * hd;
    int D4 = 4 * D;
    size_t ij = starting
        ? (static_cast<size_t>(r) * N + p)
        : (static_cast<size_t>(p) * N + r);
    size_t base = ij * D4 + h * hd + d;
    Q_ch[idx] = qkvg[base];
    K_ch[idx] = qkvg[base + D];
    V_ch[idx] = qkvg[base + 2 * D];
}

// Wave64/wave32-safe 1-wave-per-row TriAttn bias + mask + FP32 softmax -> FP16
__global__ inline void tri_bias_mask_softmax_f32_to_f16_kernel(
    const float* __restrict__ S_f32,   // [cr*H, N, N]
    __half* __restrict__ P_f16,        // [cr*H, N, N]
    const float* __restrict__ b_raw,   // [N, N, H]
    const float* __restrict__ mask,    // [N, N] or nullptr
    int r0, int cr, int N, int H, bool starting) {
    const size_t warp_id = static_cast<size_t>(blockIdx.x) * (blockDim.x / warpSize)
                         + static_cast<size_t>(threadIdx.x / warpSize);
    const size_t num_rows = static_cast<size_t>(cr) * H * N;
    if (warp_id >= num_rows) return;
    const int lane = vprot_lane_id();

    const int q = static_cast<int>(warp_id % N);
    const size_t bh = warp_id / N;
    const int h = static_cast<int>(bh % H);
    const int dr = static_cast<int>(bh / H);
    const int r = r0 + dr;

    const float* s_row = S_f32 + warp_id * N;
    __half* p_row = P_f16 + warp_id * N;

    float mx = -1e30f;
    for (int k = lane; k < N; k += warpSize) {
        size_t b_idx = starting
            ? ((static_cast<size_t>(q) * N + k) * H + h)
            : ((static_cast<size_t>(k) * N + q) * H + h);
        float v = s_row[k] + b_raw[b_idx];
        if (mask) {
            float mv = starting ? mask[static_cast<size_t>(r) * N + k]
                                : mask[static_cast<size_t>(k) * N + r];
            v += (mv - 1.0f) * 1e6f;
        }
        if (v > mx) mx = v;
    }
    mx = vprot_warp_allreduce_max(mx);

    float sum = 0.0f;
    for (int k = lane; k < N; k += warpSize) {
        size_t b_idx = starting
            ? ((static_cast<size_t>(q) * N + k) * H + h)
            : ((static_cast<size_t>(k) * N + q) * H + h);
        float v = s_row[k] + b_raw[b_idx];
        if (mask) {
            float mv = starting ? mask[static_cast<size_t>(r) * N + k]
                                : mask[static_cast<size_t>(k) * N + r];
            v += (mv - 1.0f) * 1e6f;
        }
        sum += expf(v - mx);
    }
    sum = vprot_warp_allreduce_sum(sum);
    float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;

    for (int k = lane; k < N; k += warpSize) {
        size_t b_idx = starting
            ? ((static_cast<size_t>(q) * N + k) * H + h)
            : ((static_cast<size_t>(k) * N + q) * H + h);
        float v = s_row[k] + b_raw[b_idx];
        if (mask) {
            float mv = starting ? mask[static_cast<size_t>(r) * N + k]
                                : mask[static_cast<size_t>(k) * N + r];
            v += (mv - 1.0f) * 1e6f;
        }
        p_row[k] = __float2half_rn(expf(v - mx) * inv);
    }
}

__global__ inline void unpack_tri_out_gate_f16_kernel(
    const float* __restrict__ O_ch,    // [cr*H, N, hd]
    const __half* __restrict__ qkvg,   // [N, N, 4*D]
    __half* __restrict__ o_h16,        // [N, N, D]
    int r0, int cr, int N, int H, int hd, bool starting) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(cr) * H * N * hd;
    if (idx >= total) return;
    int d = static_cast<int>(idx % hd);
    size_t tmp = idx / hd;
    int p = static_cast<int>(tmp % N);
    tmp /= N;
    int h = static_cast<int>(tmp % H);
    int dr = static_cast<int>(tmp / H);
    int r = r0 + dr;
    int D = H * hd;
    size_t ij = starting
        ? (static_cast<size_t>(r) * N + p)
        : (static_cast<size_t>(p) * N + r);
    int col = h * hd + d;
    float g = __half2float(qkvg[ij * (4 * D) + 3 * D + col]);
    float sig = 1.0f / (1.0f + expf(-g));
    o_h16[ij * D + col] = __float2half_rn(O_ch[idx] * sig);
}

// Pack DiT Q (+ q_bias), K, V from merged qkvg [B_samp, N, 4*D] -> [B_samp*H, N, hd] (FP16)
__global__ inline void pack_dit_qkv_f16_kernel(
    const __half* __restrict__ qkvg,
    const float* __restrict__ q_bias,
    __half* __restrict__ Q_p,
    __half* __restrict__ K_p,
    __half* __restrict__ V_p,
    int B_samp, int N, int H, int hd) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B_samp) * H * N * hd;
    if (idx >= total) return;
    int d = static_cast<int>(idx % hd);
    size_t tmp = idx / hd;
    int n = static_cast<int>(tmp % N);
    tmp /= N;
    int h = static_cast<int>(tmp % H);
    int b = static_cast<int>(tmp / H);
    int D = H * hd;
    int col = h * hd + d;
    size_t base = (static_cast<size_t>(b) * N + n) * (4 * D) + col;
    float qv = __half2float(qkvg[base]) + (q_bias ? q_bias[col] : 0.0f);
    Q_p[idx] = __float2half_rn(qv);
    K_p[idx] = qkvg[base + D];
    V_p[idx] = qkvg[base + 2 * D];
}

// Pack AtomEnc/Dec Q (+ q_bias) from flat qkvg [B_samp, M_atoms, 4*D] -> [B_samp*K_win*H, 32, hd]
__global__ inline void pack_atom_q_f16_kernel(
    const __half* __restrict__ qkvg,
    const float* __restrict__ q_bias,
    __half* __restrict__ Q_p,
    int B_samp, int K_win, int M_atoms, int H, int hd) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B_samp) * K_win * H * 32 * hd;
    if (idx >= total) return;
    int d = static_cast<int>(idx % hd);
    size_t tmp = idx / hd;
    int qi = static_cast<int>(tmp % 32);
    tmp /= 32;
    int h = static_cast<int>(tmp % H);
    tmp /= H;
    int kw = static_cast<int>(tmp % K_win);
    int bs = static_cast<int>(tmp / K_win);
    int D = H * hd;
    int col = h * hd + d;
    int atom = kw * 32 + qi;
    size_t base = (static_cast<size_t>(bs) * M_atoms + atom) * (4 * D) + col;
    float qv = __half2float(qkvg[base]) + (q_bias ? q_bias[col] : 0.0f);
    Q_p[idx] = __float2half_rn(qv);
}

// On-the-fly windowed gather + pack AtomEnc/Dec K, V from flat qkvg [B_samp, M_atoms, 4*D]
// into [B_samp*K_win*H, 128, hd]
__global__ inline void gather_pack_atom_kv_f16_kernel(
    const __half* __restrict__ qkvg,
    __half* __restrict__ K_p,
    __half* __restrict__ V_p,
    int B_samp, int K_win, int M_atoms, int H, int hd) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B_samp) * K_win * H * 128 * hd;
    if (idx >= total) return;
    int d = static_cast<int>(idx % hd);
    size_t tmp = idx / hd;
    int j = static_cast<int>(tmp % 128);
    tmp /= 128;
    int h = static_cast<int>(tmp % H);
    tmp /= H;
    int kw = static_cast<int>(tmp % K_win);
    int bs = static_cast<int>(tmp / K_win);
    int src_atom = kw * 32 - 48 + j;
    if (src_atom >= 0 && src_atom < M_atoms) {
        int D = H * hd;
        int col = h * hd + d;
        size_t base = (static_cast<size_t>(bs) * M_atoms + src_atom) * (4 * D) + col;
        K_p[idx] = qkvg[base + D];
        V_p[idx] = qkvg[base + 2 * D];
    } else {
        __half z = __float2half_rn(0.0f);
        K_p[idx] = z;
        V_p[idx] = z;
    }
}

// Wave64/wave32-safe 1-wave-per-row bias(FP16 [H, B_bias, Q_len, K_stride]) + mask + softmax -> FP16
__global__ inline void pair_bias_mask_softmax_f32_to_f16_kernel(
    const float* __restrict__ S_f32,     // [B_rows * H, Q_len, K_len]
    __half* __restrict__ P_f16,          // [B_rows * H, Q_len, K_len]
    const __half* __restrict__ bias_h16, // [H, B_bias, Q_len, K_stride]
    const float* __restrict__ mask_k,    // [B_bias, K_len] (if mask_row_stride > 0) else [K_len]
    int B_rows, int B_bias, int Q_len, int K_len, int K_stride, int H, int mask_row_stride) {
    const size_t warp_id = static_cast<size_t>(blockIdx.x) * (blockDim.x / warpSize)
                         + static_cast<size_t>(threadIdx.x / warpSize);
    const size_t num_rows = static_cast<size_t>(B_rows) * H * Q_len;
    if (warp_id >= num_rows) return;
    const int lane = vprot_lane_id();

    const int q = static_cast<int>(warp_id % Q_len);
    const size_t bh = warp_id / Q_len;
    const int h = static_cast<int>(bh % H);
    const int r = static_cast<int>(bh / H);
    const int b_bias = (B_bias == 1) ? 0 : (r % B_bias);

    const float* s_row = S_f32 + warp_id * K_len;
    __half* p_row = P_f16 + warp_id * K_len;
    const __half* b_row = bias_h16
        + ((static_cast<size_t>(h) * B_bias + b_bias) * Q_len + q) * K_stride;
    const float* m_row = mask_k
        ? (mask_k + (mask_row_stride > 0 ? static_cast<size_t>(b_bias) * mask_row_stride : 0))
        : nullptr;

    float mx = -1e30f;
    for (int k = lane; k < K_len; k += warpSize) {
        float v = s_row[k] + __half2float(b_row[k]);
        if (m_row) v += (1.0f - m_row[k]) * (-1e6f);
        if (v > mx) mx = v;
    }
    mx = vprot_warp_allreduce_max(mx);

    float sum = 0.0f;
    for (int k = lane; k < K_len; k += warpSize) {
        float v = s_row[k] + __half2float(b_row[k]);
        if (m_row) v += (1.0f - m_row[k]) * (-1e6f);
        sum += expf(v - mx);
    }
    sum = vprot_warp_allreduce_sum(sum);
    float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;

    for (int k = lane; k < K_len; k += warpSize) {
        float v = s_row[k] + __half2float(b_row[k]);
        if (m_row) v += (1.0f - m_row[k]) * (-1e6f);
        p_row[k] = __float2half_rn(expf(v - mx) * inv);
    }
}

// Unpack O_p [B_rows * H, Q_len, hd] + sigmoid(qkvg[3*D..]) -> o_h16 [B_rows * Q_len, D]
__global__ inline void unpack_out_gate_from_qkvg_f16_kernel(
    const float* __restrict__ O_p,
    const __half* __restrict__ qkvg,
    __half* __restrict__ o_h16,
    int B_rows, int Q_len, int H, int hd) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B_rows) * Q_len * H * hd;
    if (idx >= total) return;
    int D = H * hd;
    int col = static_cast<int>(idx % D);
    size_t rq = idx / D;
    int q = static_cast<int>(rq % Q_len);
    int r = static_cast<int>(rq / Q_len);
    int h = col / hd;
    int d = col % hd;
    float o = O_p[((static_cast<size_t>(r) * H + h) * Q_len + q) * hd + d];
    float g = __half2float(qkvg[rq * (4 * D) + 3 * D + col]);
    float sig = 1.0f / (1.0f + expf(-g));
    o_h16[idx] = __float2half_rn(o * sig);
}

inline size_t wave_grid_blocks(size_t num_rows, int threads_per_block) {
    int ws = rocm_arch_info().warp_size;
    int warps_per_blk = std::max(1, threads_per_block / ws);
    return (num_rows + static_cast<size_t>(warps_per_blk) - 1) / static_cast<size_t>(warps_per_blk);
}

}  // namespace fa_detail

class FusedAttnCache {
public:
    FusedAttnCache() = default;
    ~FusedAttnCache() { clear(); }
    FusedAttnCache(const FusedAttnCache&) = delete;
    FusedAttnCache& operator=(const FusedAttnCache&) = delete;

    void clear() {
        for (void* p : allocs_) {
            if (p) (void)hipFree(p);
        }
        allocs_.clear();
        by_key_.clear();
    }

    bool empty() const { return by_key_.empty(); }

    const FusedAttnPacked* find(const void* key) const {
        auto it = by_key_.find(key);
        return (it != by_key_.end()) ? &it->second : nullptr;
    }

    void add(const float* qw, const float* kw, const float* vw, const float* gw,
             const float* ow, const float* bw,
             int C_in, int D_tot, int C_out, int H_bias, hipStream_t stream) {
        if (by_key_.count(qw)) return;
        size_t n_qkvg = static_cast<size_t>(4) * D_tot * C_in;
        size_t n_o = static_cast<size_t>(C_out) * D_tot;
        size_t n_b = bw ? (static_cast<size_t>(H_bias) * C_in) : 0;
        size_t tot = n_qkvg + n_o + n_b;
        __half* slab = nullptr;
        HIP_CHECK(hipMalloc(&slab, tot * sizeof(__half)));
        allocs_.push_back(slab);
        FusedAttnPacked pw;
        pw.C_in = C_in;
        pw.D_tot = D_tot;
        pw.C_out = C_out;
        pw.d_wqkvg = slab;
        pw.d_wo = slab + n_qkvg;
        pw.d_wbias = bw ? (slab + n_qkvg + n_o) : nullptr;
        fa_detail::pack_qkvgo_f16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
            qw, kw, vw, gw, ow, bw, pw.d_wqkvg, pw.d_wo, pw.d_wbias, C_in, D_tot, C_out, H_bias);
        by_key_[qw] = pw;
    }

private:
    std::vector<void*> allocs_;
    std::unordered_map<const void*, FusedAttnPacked> by_key_;
};

inline void launch_layernorm_to_f16(const float* X, const float* W, const float* B,
                                    __half* Y, int rows, int C, float eps, hipStream_t stream) {
    if (rows <= 0) return;
    int threads = (C <= 64) ? 64 : ((C <= 128) ? 128 : 256);
    fa_detail::layernorm_f32_to_f16_kernel<<<rows, threads, 0, stream>>>(X, W, B, Y, rows, C, eps);
}

inline void launch_layernorm_adaln_to_f16(const float* a, const float* s_scale, const float* s_bias,
                                          __half* out, int rows, int C, int cond_rows,
                                          float eps, hipStream_t stream) {
    if (rows <= 0) return;
    int threads = (C <= 64) ? 64 : ((C <= 128) ? 128 : 256);
    fa_detail::layernorm_adaln_to_f16_kernel<<<rows, threads, 0, stream>>>(
        a, s_scale, s_bias, out, rows, C, cond_rows, eps);
}

inline void launch_pack_bias_log2e_f16(const float* src, __half* dst,
                                       int B_bias, int Q, int K, int K_stride, int H,
                                       bool transpose_qk, hipStream_t stream) {
    size_t tot = static_cast<size_t>(H) * B_bias * Q * K_stride;
    if (tot == 0) return;
    fa_detail::pack_bias_f16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
        src, dst, B_bias, Q, K, K_stride, H, transpose_qk);
}

// 1. BoltzGen Pairformer Triangle Attention (Starting & ZERO-TRANSPOSE Ending!)
inline void launch_fused_triattn_resadd(
    rocblas_handle handle, hipStream_t stream,
    float* d_z, const float* d_mask,
    const float* ln_w, const float* ln_b,
    const FusedAttnPacked& pw,
    int N, int C, int hd, int H, bool starting, float ln_eps,
    DeviceArena& scratch) {
    if (N <= 0) return;
    ArenaScope scope(scratch);
    const int NN = N * N;
    const int D_tot = H * hd;

    __half* x_ln = scratch.alloc<__half>(static_cast<size_t>(NN) * C);
    __half* qkvg = scratch.alloc<__half>(static_cast<size_t>(NN) * 4 * D_tot);
    float* b_raw = scratch.alloc<float>(static_cast<size_t>(NN) * H);
    __half* o_h16 = scratch.alloc<__half>(static_cast<size_t>(NN) * D_tot);

    launch_layernorm_to_f16(d_z, ln_w, ln_b, x_ln, NN, C, ln_eps, stream);
    gemm_fp16_nn_t_fp16out(handle, NN, 4 * D_tot, C, x_ln, pw.d_wqkvg, qkvg, 1.0f, 0.0f);
    gemm_fp16_nn_t_f32out(handle, NN, H, C, x_ln, pw.d_wbias, b_raw, 1.0f, 0.0f);

    const int chunk_r = std::min(N, 32);
    const size_t max_qkv = static_cast<size_t>(chunk_r) * H * N * hd;
    const size_t max_scores = static_cast<size_t>(chunk_r) * H * NN;
    __half* Q_ch = scratch.alloc<__half>(max_qkv);
    __half* K_ch = scratch.alloc<__half>(max_qkv);
    __half* V_ch = scratch.alloc<__half>(max_qkv);
    float* S_ch = scratch.alloc<float>(max_scores);
    __half* P_ch = scratch.alloc<__half>(max_scores);
    float* O_ch = scratch.alloc<float>(max_qkv);

    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const int64_t stride_nhd = static_cast<int64_t>(N) * hd;
    const int64_t stride_nn = static_cast<int64_t>(NN);

    for (int r0 = 0; r0 < N; r0 += chunk_r) {
        const int cr = std::min(chunk_r, N - r0);
        const int batch_cnt = cr * H;
        const size_t tot_ch = static_cast<size_t>(batch_cnt) * N * hd;

        fa_detail::pack_tri_qkv_from_qkvg_f16_kernel<<<(tot_ch + 255) / 256, 256, 0, stream>>>(
            qkvg, Q_ch, K_ch, V_ch, r0, cr, N, H, hd, starting);

        gemm_fp16_strided_batched_f32out(
            handle, /*transA=*/false, /*transB=*/true,
            N, N, hd,
            Q_ch, hd, stride_nhd,
            K_ch, hd, stride_nhd,
            S_ch, N, stride_nn,
            batch_cnt, scale, 0.0f);

        const size_t num_rows = static_cast<size_t>(batch_cnt) * N;
        const size_t sm_blks = fa_detail::wave_grid_blocks(num_rows, 256);
        fa_detail::tri_bias_mask_softmax_f32_to_f16_kernel<<<sm_blks, 256, 0, stream>>>(
            S_ch, P_ch, b_raw, d_mask, r0, cr, N, H, starting);

        gemm_fp16_strided_batched_f32out(
            handle, /*transA=*/false, /*transB=*/false,
            N, hd, N,
            P_ch, N, stride_nn,
            V_ch, hd, stride_nhd,
            O_ch, hd, stride_nhd,
            batch_cnt, 1.0f, 0.0f);

        fa_detail::unpack_tri_out_gate_f16_kernel<<<(tot_ch + 255) / 256, 256, 0, stream>>>(
            O_ch, qkvg, o_h16, r0, cr, N, H, hd, starting);
    }

    gemm_fp16_nn_t_f32out(handle, NN, C, D_tot, o_h16, pw.d_wo, d_z, 1.0f, 1.0f);
}

// 2. BoltzGen DiT AttentionPairBias (D=48, H=16, B_samp>=1)
inline void launch_flash_dit_attn(
    rocblas_handle handle, hipStream_t stream,
    const __half* b_mod, const float* q_bias,
    const __half* bias_h16, const float* mask_k,
    const FusedAttnPacked& pw,
    float* O_proj,
    int B_samp, int N, int N_pad8, int H, int hd,
    DeviceArena& scratch) {
    if (B_samp <= 0 || N <= 0) return;
    ArenaScope scope(scratch);
    const int rows_q = B_samp * N;
    const int D_tot = H * hd;
    const int BH = B_samp * H;
    const size_t qkv_tot = static_cast<size_t>(BH) * N * hd;
    const size_t s_tot = static_cast<size_t>(BH) * N * N;

    __half* qkvg = scratch.alloc<__half>(static_cast<size_t>(rows_q) * 4 * D_tot);
    __half* Q_p = scratch.alloc<__half>(qkv_tot);
    __half* K_p = scratch.alloc<__half>(qkv_tot);
    __half* V_p = scratch.alloc<__half>(qkv_tot);
    float* S_f32 = scratch.alloc<float>(s_tot);
    __half* P_f16 = scratch.alloc<__half>(s_tot);
    float* O_p = scratch.alloc<float>(qkv_tot);
    __half* o_h16 = scratch.alloc<__half>(static_cast<size_t>(rows_q) * D_tot);

    gemm_fp16_nn_t_fp16out(handle, rows_q, 4 * D_tot, D_tot, b_mod, pw.d_wqkvg, qkvg, 1.0f, 0.0f);

    fa_detail::pack_dit_qkv_f16_kernel<<<(qkv_tot + 255) / 256, 256, 0, stream>>>(
        qkvg, q_bias, Q_p, K_p, V_p, B_samp, N, H, hd);

    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const int64_t stride_nhd = static_cast<int64_t>(N) * hd;
    const int64_t stride_nn = static_cast<int64_t>(N) * N;
    gemm_fp16_strided_batched_f32out(
        handle, /*transA=*/false, /*transB=*/true,
        N, N, hd,
        Q_p, hd, stride_nhd,
        K_p, hd, stride_nhd,
        S_f32, N, stride_nn,
        BH, scale, 0.0f);

    const size_t num_rows = static_cast<size_t>(BH) * N;
    const size_t sm_blks = fa_detail::wave_grid_blocks(num_rows, 256);
    fa_detail::pair_bias_mask_softmax_f32_to_f16_kernel<<<sm_blks, 256, 0, stream>>>(
        S_f32, P_f16, bias_h16, mask_k, B_samp, 1, N, N, N_pad8, H, /*mask_row_stride=*/0);

    gemm_fp16_strided_batched_f32out(
        handle, /*transA=*/false, /*transB=*/false,
        N, hd, N,
        P_f16, N, stride_nn,
        V_p, hd, stride_nhd,
        O_p, hd, stride_nhd,
        BH, 1.0f, 0.0f);

    fa_detail::unpack_out_gate_from_qkvg_f16_kernel<<<(qkv_tot + 255) / 256, 256, 0, stream>>>(
        O_p, qkvg, o_h16, B_samp, N, H, hd);

    gemm_fp16_nn_t_f32out(handle, rows_q, D_tot, D_tot, o_h16, pw.d_wo, O_proj, 1.0f, 0.0f);
}

// 3. BoltzGen AtomEnc / AtomDec Windowed Attention (D=32, H=4, Q=32, K=128, on-the-fly KV gather!)
inline void launch_flash_atom_attn(
    rocblas_handle handle, hipStream_t stream,
    const __half* b_mod, const float* q_bias,
    const __half* bias_h16, const float* mask_k,
    const FusedAttnPacked& pw,
    float* O_proj,
    int B_samp, int K_win, int M_atoms, int H, int hd,
    DeviceArena& scratch) {
    if (B_samp <= 0 || K_win <= 0 || M_atoms <= 0) return;
    ArenaScope scope(scratch);
    const int rows_q = B_samp * M_atoms;
    const int D_tot = H * hd;
    const int B_rows = B_samp * K_win;
    const int BH = B_rows * H;
    const size_t q_tot = static_cast<size_t>(BH) * 32 * hd;
    const size_t kv_tot = static_cast<size_t>(BH) * 128 * hd;
    const size_t s_tot = static_cast<size_t>(BH) * 32 * 128;

    __half* qkvg = scratch.alloc<__half>(static_cast<size_t>(rows_q) * 4 * D_tot);
    __half* Q_p = scratch.alloc<__half>(q_tot);
    __half* K_p = scratch.alloc<__half>(kv_tot);
    __half* V_p = scratch.alloc<__half>(kv_tot);
    float* S_f32 = scratch.alloc<float>(s_tot);
    __half* P_f16 = scratch.alloc<__half>(s_tot);
    float* O_p = scratch.alloc<float>(q_tot);
    __half* o_h16 = scratch.alloc<__half>(static_cast<size_t>(rows_q) * D_tot);

    gemm_fp16_nn_t_fp16out(handle, rows_q, 4 * D_tot, D_tot, b_mod, pw.d_wqkvg, qkvg, 1.0f, 0.0f);

    fa_detail::pack_atom_q_f16_kernel<<<(q_tot + 255) / 256, 256, 0, stream>>>(
        qkvg, q_bias, Q_p, B_samp, K_win, M_atoms, H, hd);
    fa_detail::gather_pack_atom_kv_f16_kernel<<<(kv_tot + 255) / 256, 256, 0, stream>>>(
        qkvg, K_p, V_p, B_samp, K_win, M_atoms, H, hd);

    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const int64_t stride_q = static_cast<int64_t>(32) * hd;
    const int64_t stride_kv = static_cast<int64_t>(128) * hd;
    const int64_t stride_s = static_cast<int64_t>(32) * 128;
    gemm_fp16_strided_batched_f32out(
        handle, /*transA=*/false, /*transB=*/true,
        32, 128, hd,
        Q_p, hd, stride_q,
        K_p, hd, stride_kv,
        S_f32, 128, stride_s,
        BH, scale, 0.0f);

    const size_t num_rows = static_cast<size_t>(BH) * 32;
    const size_t sm_blks = fa_detail::wave_grid_blocks(num_rows, 256);
    fa_detail::pair_bias_mask_softmax_f32_to_f16_kernel<<<sm_blks, 256, 0, stream>>>(
        S_f32, P_f16, bias_h16, mask_k, B_rows, K_win, 32, 128, 128, H, /*mask_row_stride=*/128);

    gemm_fp16_strided_batched_f32out(
        handle, /*transA=*/false, /*transB=*/false,
        32, hd, 128,
        P_f16, 128, stride_s,
        V_p, hd, stride_kv,
        O_p, hd, stride_q,
        BH, 1.0f, 0.0f);

    fa_detail::unpack_out_gate_from_qkvg_f16_kernel<<<(q_tot + 255) / 256, 256, 0, stream>>>(
        O_p, qkvg, o_h16, B_rows, 32, H, hd);

    gemm_fp16_nn_t_f32out(handle, rows_q, D_tot, D_tot, o_h16, pw.d_wo, O_proj, 1.0f, 0.0f);
}

}  // namespace vprot
