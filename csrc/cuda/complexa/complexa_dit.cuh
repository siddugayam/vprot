#pragma once

#include "boltz_ops.cuh"
#include "complexa_weights.cuh"
#include "tc_ops.cuh"

#include <cmath>
#include <cstdint>

namespace vprot {
namespace complexa {

namespace bg = vprot::boltzgen;

static constexpr float kCxLnEps = 1e-5f;

// ============================================================================
// Exact Feature Construction Kernels (Zero atomicAdd, Deterministic)
// ============================================================================

// Exact FrameFlow get_time_embedding(t, edim=256, max_positions=2000)
// Writes [time_emb(t_ca) (256), time_emb(t_lat) (256)] -> out[512]
__global__ inline void cx_time_embed_pair_kernel(const float* __restrict__ d_t_pair, // [2] = {t_ca, t_lat}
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

// Exact FrameFlow get_index_embedding(1..N, edim=256, max_len=2056)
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

// Build binder sequence features [B, N_b, 302]:
//   xt_ca(3) | xt_lat(8) | xsc_ca(3) | xsc_lat(8) | opt_ca(3=0) | opt_res(20=0) | hs(1=0) | idx_emb(256)
__global__ inline void cx_build_binder_seq_feats_kernel(
    const float* __restrict__ xt_ca,   // [B, N_b, 3]
    const float* __restrict__ xt_lat,  // [B, N_b, 8]
    const float* __restrict__ xsc_ca,  // [B, N_b, 3]
    const float* __restrict__ xsc_lat, // [B, N_b, 8]
    const float* __restrict__ idx_emb, // [N_b, 256]
    const int32_t* __restrict__ d_has_sc, // [1] (0 or 1)
    float* __restrict__ out,           // [B, N_b, 302]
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
    // Matches torch.bucketize(val, torch.linspace(lo, hi, n_limits), right=False)
    if (val <= lo) return 0;
    if (val > hi) return n_limits;
    float step = (hi - lo) / static_cast<float>(n_limits - 1);
    int b = static_cast<int>(ceilf((val - lo) / step));
    if (b < 0) b = 0;
    if (b > n_limits) b = n_limits;
    // Exact boundary correction matching floating-point linspace
    while (b > 0 && val <= (lo + (hi - lo) * static_cast<float>(b - 1) / static_cast<float>(n_limits - 1))) --b;
    while (b < n_limits && val > (lo + (hi - lo) * static_cast<float>(b) / static_cast<float>(n_limits - 1))) ++b;
    return b;
}

// Build binder-binder pair features [B, N_b, N_b, 219]:
//   rel_seq_sep(127) | xt_dist(30) | xsc_dist(30) | opt_ca_dist(30=0) | chain_diff(1=0) | hs_pair(1=0)
__global__ inline void cx_build_binder_pair_feats_kernel(
    const float* __restrict__ xt_ca,      // [B, N_b, 3]
    const float* __restrict__ xsc_ca,     // [B, N_b, 3]
    const int32_t* __restrict__ d_has_sc, // [1]
    float* __restrict__ out,              // [B, N_b, N_b, 219]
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

    // 0..126: rel_seq_sep (i - j, limits linspace(-62.5, 62.5, 126))
    int sep = i - j;
    int sep_bin = sep + 63;
    if (sep_bin < 0) sep_bin = 0;
    if (sep_bin > 126) sep_bin = 126;
    row[sep_bin] = 1.0f;

    // 127..156: xt_bb_ca_pair_dists (30 bins, 29 limits in [0.1, 3.0] nm)
    const float* ci = xt_ca + (static_cast<size_t>(b) * N_b + i) * 3;
    const float* cj = xt_ca + (static_cast<size_t>(b) * N_b + j) * 3;
    float dx = ci[0] - cj[0], dy = ci[1] - cj[1], dz = ci[2] - cj[2];
    float d_xt = sqrtf(dx * dx + dy * dy + dz * dz);
    row[127 + cx_bucketize(d_xt, 0.1f, 3.0f, 29)] = 1.0f;

    // 157..186: x_sc_bb_ca_pair_dists (zeros when has_sc == 0!)
    if (d_has_sc[0] != 0) {
        const float* si = xsc_ca + (static_cast<size_t>(b) * N_b + i) * 3;
        const float* sj = xsc_ca + (static_cast<size_t>(b) * N_b + j) * 3;
        float sx = si[0] - sj[0], sy = si[1] - sj[1], sz = si[2] - sj[2];
        float d_sc = sqrtf(sx * sx + sy * sy + sz * sz);
        row[157 + cx_bucketize(d_sc, 0.1f, 3.0f, 29)] = 1.0f;
    }
}

// Build upper-right binder->target pair features [B, N_b, N_t, 213]:
//   seq_sep(127=0) | CA1->{N2,CA2,C2,CB2} dists (4*21=84, [0.1, 2.0] nm) | chain_diff(1=1.0) | hs_j(1)
__global__ inline void cx_build_upper_right_pair_feats_kernel(
    const float* __restrict__ xt_ca,        // [B, N_b, 3]
    const float* __restrict__ tgt_bb4,      // [N_t, 4, 3] (N, CA, C, CB in nm)
    const uint8_t* __restrict__ tgt_has_cb, // [N_t]
    const float* __restrict__ tgt_hs,       // [N_t]
    float* __restrict__ out,                // [B, N_b, N_t, 213]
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
    row[211] = 1.0f;      // binder chain (0) != target chain (>=1)
    row[212] = tgt_hs[j]; // 0 + target_hotspot_mask[j]
}

// Build step-invariant lower-right target->target pair features [N_t, N_t, 213]:
//   seq_sep(127) | CA_i->{N_j,CA_j,C_j,CB_j} (84) | chain_diff(1) | hs_i + hs_j (1, unclamped!)
__global__ inline void cx_build_lower_right_pair_feats_kernel(
    const float* __restrict__ tgt_bb4,        // [N_t, 4, 3]
    const uint8_t* __restrict__ tgt_has_cb,   // [N_t]
    const int32_t* __restrict__ tgt_pdb_idx,  // [N_t]
    const int32_t* __restrict__ tgt_chains,   // [N_t]
    const float* __restrict__ tgt_hs,         // [N_t]
    float* __restrict__ out,                  // [N_t, N_t, 213]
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

    const float* cai = tgt_bb4 + static_cast<size_t>(i) * 12 + 3; // slot 1 = CA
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
    row[212] = tgt_hs[i] + tgt_hs[j]; // exact CrossSequenceHotspotMaskPairFeat (unclamped sum!)
}

// Assemble extended seqs [B, N_b + N_t, D] from binder [B, N_b, D] and static target [N_t, D]
__global__ inline void cx_concat_seqs_kernel(
    const float* __restrict__ binder_s, // [B, N_b, D]
    const float* __restrict__ target_s, // [N_t, D] (or nullptr if N_t == 0)
    float* __restrict__ ext_s,          // [B, N_ext, D]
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

// Assemble extended pair [B, N_ext, N_ext, Dp] from UL (orig), UR (upper_right), LL (UR^T), LR (static lower_right)
__global__ inline void cx_assemble_ext_pair_kernel(
    const float* __restrict__ ul, // [B, N_b, N_b, Dp]
    const float* __restrict__ ur, // [B, N_b, N_t, Dp]
    const float* __restrict__ lr, // [N_t, N_t, Dp]
    float* __restrict__ dst,      // [B, N_ext, N_ext, Dp]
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
        // lower_left = upper_right.transpose(1, 2): [b, j, i - N_b, c]
        dst[idx] = ur[((static_cast<size_t>(b) * N_b + j) * N_t + (i - N_b)) * Dp + c];
    } else {
        dst[idx] = lr[(static_cast<size_t>(i - N_b) * N_t + (j - N_b)) * Dp + c];
    }
}

// Decoder input features: [B, N, 11] = [ca_nm(3), z_lat(8)] and pair [B, N, N, 157] = [rel_seq_sep(127), ca_dist(30)]
__global__ inline void cx_build_decoder_seq_feats_kernel(
    const float* __restrict__ ca_nm, // [B, N, 3]
    const float* __restrict__ z_lat, // [B, N, latent_dim]
    float* __restrict__ out,         // [B, N, 3 + latent_dim]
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
    const float* __restrict__ ca_nm, // [B, N, 3]
    float* __restrict__ out,         // [B, N, N, 157]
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
// SwiGLU, Two-Class AdaLN, Output Scale, Fused QKV + Full-D QK-LN + Pack
// ============================================================================

// Exact Lucidrains SwiGLU: x, gates = inp.chunk(2, dim=-1); return F.silu(gates) * x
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

__global__ inline void cx_swiglu_chunk_to_bf16_kernel(const float* __restrict__ inp,
                                                      __nv_bfloat16* __restrict__ out,
                                                      int rows, int H) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * H;
    if (idx >= total) return;
    size_t r = idx / H;
    int c = static_cast<int>(idx % H);
    float x = inp[r * static_cast<size_t>(2 * H) + c];
    float g = inp[r * static_cast<size_t>(2 * H) + H + c];
    out[idx] = __float2bfloat16_rn((g / (1.0f + expf(-g))) * x);
}

// Two-class AdaLN (row 0 for n < N_binder, row 1 for n >= N_binder) + optional follow-on affine LN!
// Fuses AdaptiveLayerNorm(x, cond2) directly into FP32 (or BF16 when node_norm is absent).
__global__ inline void cx_two_class_adaln_f32_kernel(
    const float* __restrict__ x,          // [B * N_ext, D]
    const float* __restrict__ gamma_lin2, // [2, D] (pre-sigmoid!)
    const float* __restrict__ beta2,      // [2, D]
    float* __restrict__ out,              // [B * N_ext, D]
    int rows, int N_ext, int N_binder, int D, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int n = r % N_ext;
    int cls = (n < N_binder) ? 0 : 1;
    const float* xr = x + static_cast<size_t>(r) * D;
    const float* gl = gamma_lin2 + static_cast<size_t>(cls) * D;
    const float* be = beta2 + static_cast<size_t>(cls) * D;
    float* yr = out + static_cast<size_t>(r) * D;

    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) sum += xr[i];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        sum = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
        if (lane == 0) smem[0] = sum / static_cast<float>(D);
    }
    __syncthreads();
    float mean = smem[0];

    float vsum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float d = xr[i] - mean;
        vsum += d * d;
    }
    for (int off = 16; off > 0; off >>= 1) vsum += __shfl_down_sync(0xffffffff, vsum, off);
    if (lane == 0) smem[wid] = vsum;
    __syncthreads();
    if (wid == 0) {
        vsum = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) vsum += __shfl_down_sync(0xffffffff, vsum, off);
        if (lane == 0) smem[0] = rsqrtf(vsum / static_cast<float>(D) + eps);
    }
    __syncthreads();
    float inv_std = smem[0];

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float xn = (xr[i] - mean) * inv_std;
        float g = 1.0f / (1.0f + expf(-gl[i]));
        yr[i] = xn * g + be[i];
    }
}

__global__ inline void cx_two_class_adaln_to_bf16_kernel(
    const float* __restrict__ x,          // [B * N_ext, D]
    const float* __restrict__ gamma_lin2, // [2, D]
    const float* __restrict__ beta2,      // [2, D]
    __nv_bfloat16* __restrict__ out,      // [B * N_ext, D]
    int rows, int N_ext, int N_binder, int D, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int n = r % N_ext;
    int cls = (n < N_binder) ? 0 : 1;
    const float* xr = x + static_cast<size_t>(r) * D;
    const float* gl = gamma_lin2 + static_cast<size_t>(cls) * D;
    const float* be = beta2 + static_cast<size_t>(cls) * D;
    __nv_bfloat16* yr = out + static_cast<size_t>(r) * D;

    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) sum += xr[i];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        sum = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
        if (lane == 0) smem[0] = sum / static_cast<float>(D);
    }
    __syncthreads();
    float mean = smem[0];

    float vsum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float d = xr[i] - mean;
        vsum += d * d;
    }
    for (int off = 16; off > 0; off >>= 1) vsum += __shfl_down_sync(0xffffffff, vsum, off);
    if (lane == 0) smem[wid] = vsum;
    __syncthreads();
    if (wid == 0) {
        vsum = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) vsum += __shfl_down_sync(0xffffffff, vsum, off);
        if (lane == 0) smem[0] = rsqrtf(vsum / static_cast<float>(D) + eps);
    }
    __syncthreads();
    float inv_std = smem[0];

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float xn = (xr[i] - mean) * inv_std;
        float g = 1.0f / (1.0f + expf(-gl[i]));
        yr[i] = __float2bfloat16_rn(xn * g + be[i]);
    }
}

__global__ inline void cx_two_class_scale_resadd_kernel(
    float* __restrict__ x,               // [B * N_ext, D] (in/out)
    const float* __restrict__ delta,     // [B * N_ext, D]
    const float* __restrict__ gate_lin2, // [2, D]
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

// Single-row broadcast AdaLN for PairReprBuilder: pair[B*N*N, Dp] modulated by single [Dp] gamma_lin, beta
__global__ inline void cx_pair_bcast_adaln_f32_kernel(
    float* __restrict__ pair,           // [rows, Dp] (in/out)
    const float* __restrict__ gamma_lin,// [Dp]
    const float* __restrict__ beta,     // [Dp]
    int rows, int Dp, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    float* xr = pair + static_cast<size_t>(r) * Dp;
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < Dp; i += blockDim.x) sum += xr[i];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        sum = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
        if (lane == 0) smem[0] = sum / static_cast<float>(Dp);
    }
    __syncthreads();
    float mean = smem[0];

    float vsum = 0.0f;
    for (int i = threadIdx.x; i < Dp; i += blockDim.x) {
        float d = xr[i] - mean;
        vsum += d * d;
    }
    for (int off = 16; off > 0; off >>= 1) vsum += __shfl_down_sync(0xffffffff, vsum, off);
    if (lane == 0) smem[wid] = vsum;
    __syncthreads();
    if (wid == 0) {
        vsum = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) vsum += __shfl_down_sync(0xffffffff, vsum, off);
        if (lane == 0) smem[0] = rsqrtf(vsum / static_cast<float>(Dp) + eps);
    }
    __syncthreads();
    float inv_std = smem[0];

    for (int i = threadIdx.x; i < Dp; i += blockDim.x) {
        float xn = (xr[i] - mean) * inv_std;
        float g = 1.0f / (1.0f + expf(-gamma_lin[i]));
        xr[i] = xn * g + beta[i];
    }
}

// Fused split QKV [B*N, 3*D] + full-D LayerNorm(Q) + full-D LayerNorm(K) -> Q, K, V [B*N, D] (FP32)
__global__ inline void cx_qkv_qkln_f32_kernel(
    const float* __restrict__ qkv,  // [rows, 3*D]
    const float* __restrict__ q_w,  // [D]
    const float* __restrict__ q_b,  // [D]
    const float* __restrict__ k_w,  // [D]
    const float* __restrict__ k_b,  // [D]
    float* __restrict__ Q_out,      // [rows, D]
    float* __restrict__ K_out,      // [rows, D]
    float* __restrict__ V_out,      // [rows, D]
    int rows, int D, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* q_in = qkv + static_cast<size_t>(r) * (3 * D);
    const float* k_in = q_in + D;
    const float* v_in = k_in + D;
    float* q_dst = Q_out + static_cast<size_t>(r) * D;
    float* k_dst = K_out + static_cast<size_t>(r) * D;
    float* v_dst = V_out + static_cast<size_t>(r) * D;

    __shared__ float smq[32], smk[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;

    float sq = 0.0f, sk = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        sq += q_in[i];
        sk += k_in[i];
        v_dst[i] = v_in[i];
    }
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_down_sync(0xffffffff, sq, off);
        sk += __shfl_down_sync(0xffffffff, sk, off);
    }
    if (lane == 0) { smq[wid] = sq; smk[wid] = sk; }
    __syncthreads();
    if (wid == 0) {
        sq = (lane < nwarps) ? smq[lane] : 0.0f;
        sk = (lane < nwarps) ? smk[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            sq += __shfl_down_sync(0xffffffff, sq, off);
            sk += __shfl_down_sync(0xffffffff, sk, off);
        }
        if (lane == 0) {
            smq[0] = sq / static_cast<float>(D);
            smk[0] = sk / static_cast<float>(D);
        }
    }
    __syncthreads();
    float mq = smq[0], mk = smk[0];

    float vq = 0.0f, vk = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float dq = q_in[i] - mq;
        float dk = k_in[i] - mk;
        vq += dq * dq;
        vk += dk * dk;
    }
    for (int off = 16; off > 0; off >>= 1) {
        vq += __shfl_down_sync(0xffffffff, vq, off);
        vk += __shfl_down_sync(0xffffffff, vk, off);
    }
    if (lane == 0) { smq[wid] = vq; smk[wid] = vk; }
    __syncthreads();
    if (wid == 0) {
        vq = (lane < nwarps) ? smq[lane] : 0.0f;
        vk = (lane < nwarps) ? smk[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            vq += __shfl_down_sync(0xffffffff, vq, off);
            vk += __shfl_down_sync(0xffffffff, vk, off);
        }
        if (lane == 0) {
            smq[0] = rsqrtf(vq / static_cast<float>(D) + eps);
            smk[0] = rsqrtf(vk / static_cast<float>(D) + eps);
        }
    }
    __syncthreads();
    float iq = smq[0], ik = smk[0];

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        q_dst[i] = (q_in[i] - mq) * iq * q_w[i] + q_b[i];
        k_dst[i] = (k_in[i] - mk) * ik * k_w[i] + k_b[i];
    }
}

// Fused split QKV + full-D LayerNorm(Q/K) -> Q_bf16, K_bf16, V_bf16 [rows, D] for BF16 TC attention!
__global__ inline void cx_qkv_qkln_to_bf16_kernel(
    const float* __restrict__ qkv,  // [rows, 3*D]
    const float* __restrict__ q_w,
    const float* __restrict__ q_b,
    const float* __restrict__ k_w,
    const float* __restrict__ k_b,
    __nv_bfloat16* __restrict__ Q_out,
    __nv_bfloat16* __restrict__ K_out,
    __nv_bfloat16* __restrict__ V_out,
    int rows, int D, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* q_in = qkv + static_cast<size_t>(r) * (3 * D);
    const float* k_in = q_in + D;
    const float* v_in = k_in + D;
    __nv_bfloat16* q_dst = Q_out + static_cast<size_t>(r) * D;
    __nv_bfloat16* k_dst = K_out + static_cast<size_t>(r) * D;
    __nv_bfloat16* v_dst = V_out + static_cast<size_t>(r) * D;

    __shared__ float smq[32], smk[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;

    float sq = 0.0f, sk = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        sq += q_in[i];
        sk += k_in[i];
        v_dst[i] = __float2bfloat16_rn(v_in[i]);
    }
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_down_sync(0xffffffff, sq, off);
        sk += __shfl_down_sync(0xffffffff, sk, off);
    }
    if (lane == 0) { smq[wid] = sq; smk[wid] = sk; }
    __syncthreads();
    if (wid == 0) {
        sq = (lane < nwarps) ? smq[lane] : 0.0f;
        sk = (lane < nwarps) ? smk[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            sq += __shfl_down_sync(0xffffffff, sq, off);
            sk += __shfl_down_sync(0xffffffff, sk, off);
        }
        if (lane == 0) {
            smq[0] = sq / static_cast<float>(D);
            smk[0] = sk / static_cast<float>(D);
        }
    }
    __syncthreads();
    float mq = smq[0], mk = smk[0];

    float vq = 0.0f, vk = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float dq = q_in[i] - mq;
        float dk = k_in[i] - mk;
        vq += dq * dq;
        vk += dk * dk;
    }
    for (int off = 16; off > 0; off >>= 1) {
        vq += __shfl_down_sync(0xffffffff, vq, off);
        vk += __shfl_down_sync(0xffffffff, vk, off);
    }
    if (lane == 0) { smq[wid] = vq; smk[wid] = vk; }
    __syncthreads();
    if (wid == 0) {
        vq = (lane < nwarps) ? smq[lane] : 0.0f;
        vk = (lane < nwarps) ? smk[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            vq += __shfl_down_sync(0xffffffff, vq, off);
            vk += __shfl_down_sync(0xffffffff, vk, off);
        }
        if (lane == 0) {
            smq[0] = rsqrtf(vq / static_cast<float>(D) + eps);
            smk[0] = rsqrtf(vk / static_cast<float>(D) + eps);
        }
    }
    __syncthreads();
    float iq = smq[0], ik = smk[0];

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        q_dst[i] = __float2bfloat16_rn((q_in[i] - mq) * iq * q_w[i] + q_b[i]);
        k_dst[i] = __float2bfloat16_rn((k_in[i] - mk) * ik * k_w[i] + k_b[i]);
    }
}

// ============================================================================
// Shared Block Runners for LocalLatentsTransformer (14L) & DecoderTransformer (12L)
// ============================================================================

inline void compute_two_class_adaln_params_f32(
    cublasHandle_t cublas, cudaStream_t stream,
    const float* cond2, // [2, dim_cond]
    const CxAdaLNWeights& w,
    float* gamma_lin2,  // [2, dim]
    float* beta2,       // [2, dim]
    int dim, int dim_cond, DeviceArena& scratch) {
    ArenaScope sc(scratch);
    float* c_norm = scratch.alloc<float>(static_cast<size_t>(2) * dim_cond);
    bg::launch_layernorm_f32(cond2, w.norm_cond_w, w.norm_cond_b, c_norm, 2, dim_cond, stream, kCxLnEps);
    bg::linear_f32(cublas, stream, c_norm, w.gamma_w, w.gamma_b, gamma_lin2, 2, dim, dim_cond);
    bg::linear_f32(cublas, stream, c_norm, w.beta_w, nullptr, beta2, 2, dim, dim_cond);
}

inline void run_cx_transition_c_f32(
    cublasHandle_t cublas, cudaStream_t stream,
    const float* x, const CxTransitionWeights& w, float* y,
    int rows, int dim, int expansion, DeviceArena& scratch) {
    ArenaScope sc(scratch);
    int H = dim * expansion;
    float* sw_in = scratch.alloc<float>(static_cast<size_t>(rows) * (2 * H));
    float* sw_out = scratch.alloc<float>(static_cast<size_t>(rows) * H);
    bg::linear_f32(cublas, stream, x, w.swish_w, nullptr, sw_in, rows, 2 * H, dim);
    size_t tot = static_cast<size_t>(rows) * H;
    cx_swiglu_chunk_f32_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(sw_in, sw_out, rows, H);
    bg::linear_f32(cublas, stream, sw_out, w.out_w, nullptr, y, rows, dim, H);
}

// Compute all L layers' attention biases in ONE pass:
// pair_rep [B*N*N, Dp] -> pure LN(no affine) -> 1 GEMM -> all_bias [B*N*N, L*H]
inline void compute_all_layer_biases(
    cublasHandle_t cublas, cudaStream_t stream,
    const float* pair_rep, const CxFoldedPairBias& folded,
    float* all_bias_out, int total_pairs, bool fast_mode, DeviceArena& scratch) {
    ArenaScope sc(scratch);
    int LH = folded.nlayers * folded.nheads;
    int Dp = folded.dim_pair;
    if (fast_mode) {
        __nv_bfloat16* z_hat = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(total_pairs) * Dp);
        launch_layernorm_to_bf16(pair_rep, nullptr, nullptr, z_hat, total_pairs, Dp, kCxLnEps, stream);
        linear_bf16_f32out(cublas, stream, z_hat, folded.d_w_bf16, folded.d_b_f32, all_bias_out, total_pairs, LH, Dp);
    } else {
        float* z_hat = scratch.alloc<float>(static_cast<size_t>(total_pairs) * Dp);
        bg::launch_layernorm_f32(pair_rep, nullptr, nullptr, z_hat, total_pairs, Dp, stream, kCxLnEps);
        bg::linear_f32(cublas, stream, z_hat, folded.d_w_f32, folded.d_b_f32, all_bias_out, total_pairs, LH, Dp);
    }
}

inline void run_cx_block_f32(
    cublasHandle_t cublas, cudaStream_t stream,
    float* x,                   // [B * N_ext, D] (in/out)
    const float* all_bias,      // [B, N_ext, N_ext, L * H]
    const float* cond2,         // [2, dim_cond]
    const CxBlockWeights& w,
    int B, int N_ext, int N_binder, int D, int H, int dim_cond,
    int bias_stride_h, int bias_head_off,
    DeviceArena& scratch) {
    const int rows = B * N_ext;
    const int hd = D / H;
    const int ln_threads = (D <= 128) ? 128 : 256;

    // 1. MultiHeadBiasedAttentionADALN_MM
    {
        ArenaScope sa(scratch);
        float* gamma2 = scratch.alloc<float>(2 * D);
        float* beta2 = scratch.alloc<float>(2 * D);
        float* out_g2 = scratch.alloc<float>(2 * D);
        compute_two_class_adaln_params_f32(cublas, stream, cond2, w.attn_adaln, gamma2, beta2, D, dim_cond, scratch);
        bg::linear_f32(cublas, stream, cond2, w.attn_scale.gamma_w, w.attn_scale.gamma_b, out_g2, 2, D, dim_cond);

        float* x_ad = scratch.alloc<float>(static_cast<size_t>(rows) * D);
        float* x_nn = scratch.alloc<float>(static_cast<size_t>(rows) * D);
        cx_two_class_adaln_f32_kernel<<<rows, ln_threads, 0, stream>>>(
            x, gamma2, beta2, x_ad, rows, N_ext, N_binder, D, kCxLnEps);
        bg::launch_layernorm_f32(x_ad, w.node_norm_w, w.node_norm_b, x_nn, rows, D, stream, kCxLnEps);

        float* qkv = scratch.alloc<float>(static_cast<size_t>(rows) * (3 * D));
        float* G = scratch.alloc<float>(static_cast<size_t>(rows) * D);
        bg::linear_f32(cublas, stream, x_nn, w.qkv_w, w.qkv_b, qkv, rows, 3 * D, D);
        bg::linear_f32(cublas, stream, x_nn, w.g_w, w.g_b, G, rows, D, D);

        float* Q = scratch.alloc<float>(static_cast<size_t>(rows) * D);
        float* K = scratch.alloc<float>(static_cast<size_t>(rows) * D);
        float* V = scratch.alloc<float>(static_cast<size_t>(rows) * D);
        float* O = scratch.alloc<float>(static_cast<size_t>(rows) * D);
        cx_qkv_qkln_f32_kernel<<<rows, ln_threads, 0, stream>>>(
            qkv, w.q_ln_w, w.q_ln_b, w.k_ln_w, w.k_ln_b, Q, K, V, rows, D, kCxLnEps);

        bg::launch_attn_pair_bias_f32(
            Q, K, V, all_bias, nullptr, O,
            B, N_ext, N_ext, H, hd, bias_stride_h, bias_head_off, stream);

        size_t tot = static_cast<size_t>(rows) * D;
        bg::sigmoid_mul_inplace_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(O, G, tot);
        float* O_proj = scratch.alloc<float>(tot);
        bg::linear_f32(cublas, stream, O, w.out_w, w.out_b, O_proj, rows, D, D);
        cx_two_class_scale_resadd_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
            x, O_proj, out_g2, rows, N_ext, N_binder, D);
    }

    // 2. TransitionADALN (expansion_factor = 4)
    {
        ArenaScope st(scratch);
        float* gamma2 = scratch.alloc<float>(2 * D);
        float* beta2 = scratch.alloc<float>(2 * D);
        float* out_g2 = scratch.alloc<float>(2 * D);
        compute_two_class_adaln_params_f32(cublas, stream, cond2, w.trans_adaln, gamma2, beta2, D, dim_cond, scratch);
        bg::linear_f32(cublas, stream, cond2, w.trans_scale.gamma_w, w.trans_scale.gamma_b, out_g2, 2, D, dim_cond);

        float* x_ad = scratch.alloc<float>(static_cast<size_t>(rows) * D);
        cx_two_class_adaln_f32_kernel<<<rows, ln_threads, 0, stream>>>(
            x, gamma2, beta2, x_ad, rows, N_ext, N_binder, D, kCxLnEps);

        int H_in = 4 * D;
        float* sw_in = scratch.alloc<float>(static_cast<size_t>(rows) * (2 * H_in));
        float* sw_out = scratch.alloc<float>(static_cast<size_t>(rows) * H_in);
        float* tr_out = scratch.alloc<float>(static_cast<size_t>(rows) * D);
        bg::linear_f32(cublas, stream, x_ad, w.trans.swish_w, nullptr, sw_in, rows, 2 * H_in, D);
        size_t tot_h = static_cast<size_t>(rows) * H_in;
        cx_swiglu_chunk_f32_kernel<<<(tot_h + 255) / 256, 256, 0, stream>>>(sw_in, sw_out, rows, H_in);
        bg::linear_f32(cublas, stream, sw_out, w.trans.out_w, nullptr, tr_out, rows, D, H_in);

        size_t tot = static_cast<size_t>(rows) * D;
        cx_two_class_scale_resadd_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
            x, tr_out, out_g2, rows, N_ext, N_binder, D);
    }
}

inline void run_cx_block_bf16(
    cublasHandle_t cublas, cudaStream_t stream,
    float* x,
    const float* all_bias,
    const float* cond2,
    const CxBlockWeights& w, const BF16Shadow& sh,
    int B, int N_ext, int N_binder, int D, int H, int dim_cond,
    int bias_stride_h, int bias_head_off,
    DeviceArena& scratch) {
    const int rows = B * N_ext;
    const int hd = D / H;
    const int ln_threads = (D <= 128) ? 128 : 256;

    // 1. MultiHeadBiasedAttentionADALN_MM (BF16 Tensor Cores!)
    {
        ArenaScope sa(scratch);
        float* gamma2 = scratch.alloc<float>(2 * D);
        float* beta2 = scratch.alloc<float>(2 * D);
        float* out_g2 = scratch.alloc<float>(2 * D);
        compute_two_class_adaln_params_f32(cublas, stream, cond2, w.attn_adaln, gamma2, beta2, D, dim_cond, scratch);
        bg::linear_f32(cublas, stream, cond2, w.attn_scale.gamma_w, w.attn_scale.gamma_b, out_g2, 2, D, dim_cond);

        float* x_ad = scratch.alloc<float>(static_cast<size_t>(rows) * D);
        __nv_bfloat16* x_nn = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(rows) * D);
        cx_two_class_adaln_f32_kernel<<<rows, ln_threads, 0, stream>>>(
            x, gamma2, beta2, x_ad, rows, N_ext, N_binder, D, kCxLnEps);
        launch_layernorm_to_bf16(x_ad, w.node_norm_w, w.node_norm_b, x_nn, rows, D, kCxLnEps, stream);

        float* qkv = scratch.alloc<float>(static_cast<size_t>(rows) * (3 * D));
        float* G = scratch.alloc<float>(static_cast<size_t>(rows) * D);
        linear_bf16_f32out(cublas, stream, x_nn, sh.map(w.qkv_w), w.qkv_b, qkv, rows, 3 * D, D);
        linear_bf16_f32out(cublas, stream, x_nn, sh.map(w.g_w), w.g_b, G, rows, D, D);

        __nv_bfloat16* Q = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(rows) * D);
        __nv_bfloat16* K = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(rows) * D);
        __nv_bfloat16* V = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(rows) * D);
        __nv_bfloat16* O_bf16 = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(rows) * D);
        cx_qkv_qkln_to_bf16_kernel<<<rows, ln_threads, 0, stream>>>(
            qkv, w.q_ln_w, w.q_ln_b, w.k_ln_w, w.k_ln_b, Q, K, V, rows, D, kCxLnEps);

        bg::launch_attn_pair_bias_bf16_tc(
            cublas, stream, Q, K, V, G, all_bias, nullptr, O_bf16,
            B, N_ext, N_ext, H, hd, bias_stride_h, bias_head_off, scratch);

        size_t tot = static_cast<size_t>(rows) * D;
        float* O_proj = scratch.alloc<float>(tot);
        linear_bf16_f32out(cublas, stream, O_bf16, sh.map(w.out_w), w.out_b, O_proj, rows, D, D);
        cx_two_class_scale_resadd_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
            x, O_proj, out_g2, rows, N_ext, N_binder, D);
    }

    // 2. TransitionADALN (BF16 Tensor Cores!)
    {
        ArenaScope st(scratch);
        float* gamma2 = scratch.alloc<float>(2 * D);
        float* beta2 = scratch.alloc<float>(2 * D);
        float* out_g2 = scratch.alloc<float>(2 * D);
        compute_two_class_adaln_params_f32(cublas, stream, cond2, w.trans_adaln, gamma2, beta2, D, dim_cond, scratch);
        bg::linear_f32(cublas, stream, cond2, w.trans_scale.gamma_w, w.trans_scale.gamma_b, out_g2, 2, D, dim_cond);

        __nv_bfloat16* x_ad = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(rows) * D);
        cx_two_class_adaln_to_bf16_kernel<<<rows, ln_threads, 0, stream>>>(
            x, gamma2, beta2, x_ad, rows, N_ext, N_binder, D, kCxLnEps);

        int H_in = 4 * D;
        float* sw_in = scratch.alloc<float>(static_cast<size_t>(rows) * (2 * H_in));
        __nv_bfloat16* sw_out = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(rows) * H_in);
        float* tr_out = scratch.alloc<float>(static_cast<size_t>(rows) * D);
        linear_bf16_f32out(cublas, stream, x_ad, sh.map(w.trans.swish_w), nullptr, sw_in, rows, 2 * H_in, D);
        size_t tot_h = static_cast<size_t>(rows) * H_in;
        cx_swiglu_chunk_to_bf16_kernel<<<(tot_h + 255) / 256, 256, 0, stream>>>(sw_in, sw_out, rows, H_in);
        linear_bf16_f32out(cublas, stream, sw_out, sh.map(w.trans.out_w), nullptr, tr_out, rows, D, H_in);

        size_t tot = static_cast<size_t>(rows) * D;
        cx_two_class_scale_resadd_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
            x, tr_out, out_g2, rows, N_ext, N_binder, D);
    }
}

}  // namespace complexa
}  // namespace vprot
