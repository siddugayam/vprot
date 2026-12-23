// Native AMD ROCm / HIP BoltzGen Trunk (TokenDistance, MSA, 64-block Pairformer).
// Wavefront-size-agnostic (CDNA wave64 & RDNA wave32), strict IEEE FP32 --exact,
// and FP16 (gfx908) / BF16 (gfx90a/gfx942) rocBLAS Matrix-Core --fast.

#include "boltzgen_engine.cuh"
#include "op_profiler.cuh"
#include "wave_ops.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace vprot {
namespace boltzgen {

namespace {

constexpr float kTwoPi = 6.28318530717958647692f;

__global__ void silu_mul_kernel(const float* __restrict__ a,
                                const float* __restrict__ b,
                                float* __restrict__ out, size_t total) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        float x = a[idx];
        float sx = x / (1.0f + expf(-x));
        out[idx] = sx * b[idx];
    }
}

__global__ void trimul_gate_split_kernel(
    const float* __restrict__ p_in,
    const float* __restrict__ g_in,
    const float* __restrict__ mask,
    float* __restrict__ A_cnn,
    float* __restrict__ B_cnn,
    int N, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t NN = static_cast<size_t>(N) * N;
    size_t total = NN * C;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C);
    size_t ij = idx / C;
    float m = mask ? mask[ij] : 1.0f;
    size_t base = ij * (2 * C);
    float pa = p_in[base + c];
    float ga = g_in[base + c];
    float pb = p_in[base + C + c];
    float gb = g_in[base + C + c];
    A_cnn[static_cast<size_t>(c) * NN + ij] = pa * (1.0f / (1.0f + expf(-ga))) * m;
    B_cnn[static_cast<size_t>(c) * NN + ij] = pb * (1.0f / (1.0f + expf(-gb))) * m;
}

__global__ void transpose_cnn_to_nnc_kernel(const float* __restrict__ src_cnn,
                                            float* __restrict__ dst_nnc,
                                            int N, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t NN = static_cast<size_t>(N) * N;
    size_t total = NN * C;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C);
    size_t ij = idx / C;
    dst_nnc[idx] = src_cnn[static_cast<size_t>(c) * NN + ij];
}

__global__ void transpose_pair_ij_kernel(const float* __restrict__ src,
                                         float* __restrict__ dst,
                                         int N, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * N * C;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C);
    size_t ij = idx / C;
    int j = static_cast<int>(ij % N);
    int i = static_cast<int>(ij / N);
    dst[(static_cast<size_t>(j) * N + i) * C + c] = src[idx];
}

__global__ void tri_qkv_pack_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ Q_ch,
    float* __restrict__ K_ch,
    float* __restrict__ V_ch,
    int i0, int ci, int N, int H, int hd) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(ci) * H * N * hd;
    if (idx >= total) return;
    int d = static_cast<int>(idx % hd);
    size_t tmp = idx / hd;
    int j = static_cast<int>(tmp % N);
    tmp /= N;
    int h = static_cast<int>(tmp % H);
    int di = static_cast<int>(tmp / H);
    int D = H * hd;
    size_t src = (static_cast<size_t>(i0 + di) * N + j) * D + h * hd + d;
    Q_ch[idx] = Q[src];
    K_ch[idx] = K[src];
    V_ch[idx] = V[src];
}

__global__ void tri_bias_mask_softmax_kernel(
    float* __restrict__ S_ch,
    const float* __restrict__ tri_bias,
    const float* __restrict__ mask,
    int i0, int ci, int N, int H) {
    int blk = blockIdx.x;
    int j = blk % N;
    int bh = blk / N;
    int h = bh % H;
    int di = bh / H;
    if (di >= ci) return;
    int i = i0 + di;

    float* s_row = S_ch + static_cast<size_t>(blk) * N;
    const float* b_row = tri_bias + static_cast<size_t>(j) * N * H + h;
    const float* m_row = mask ? (mask + static_cast<size_t>(i) * N) : nullptr;

    __shared__ float s_red[128];
    float local_max = -1e30f;
    for (int k = threadIdx.x; k < N; k += blockDim.x) {
        float v = s_row[k] + b_row[static_cast<size_t>(k) * H];
        if (m_row) v += (m_row[k] - 1.0f) * 1e9f;
        s_row[k] = v;
        if (v > local_max) local_max = v;
    }
    s_red[threadIdx.x] = local_max;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            float o = s_red[threadIdx.x + stride];
            if (o > s_red[threadIdx.x]) s_red[threadIdx.x] = o;
        }
        __syncthreads();
    }
    float mx = s_red[0];
    __syncthreads();

    float local_sum = 0.0f;
    for (int k = threadIdx.x; k < N; k += blockDim.x) {
        float e = expf(s_row[k] - mx);
        s_row[k] = e;
        local_sum += e;
    }
    s_red[threadIdx.x] = local_sum;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) s_red[threadIdx.x] += s_red[threadIdx.x + stride];
        __syncthreads();
    }
    float inv_sum = (s_red[0] > 0.0f) ? (1.0f / s_red[0]) : 0.0f;
    for (int k = threadIdx.x; k < N; k += blockDim.x) {
        s_row[k] *= inv_sum;
    }
}

__global__ void tri_out_unpack_gate_kernel(
    const float* __restrict__ O_ch,
    const float* __restrict__ G,
    float* __restrict__ O,
    int i0, int ci, int N, int H, int hd) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(ci) * H * N * hd;
    if (idx >= total) return;
    int d = static_cast<int>(idx % hd);
    size_t tmp = idx / hd;
    int j = static_cast<int>(tmp % N);
    tmp /= N;
    int h = static_cast<int>(tmp % H);
    int di = static_cast<int>(tmp / H);
    int D = H * hd;
    size_t dst = (static_cast<size_t>(i0 + di) * N + j) * D + h * hd + d;
    float gv = 1.0f / (1.0f + expf(-G[dst]));
    O[dst] = O_ch[idx] * gv;
}

// ---------------- BF16 Matrix-Core Fallback Kernels (wave64/wave32 safe) ----------------

__global__ void trimul_gate_split_bf16_kernel(
    const float* __restrict__ p_in,
    const float* __restrict__ g_in,
    const float* __restrict__ mask,
    __hip_bfloat16* __restrict__ A_cnn,
    __hip_bfloat16* __restrict__ B_cnn,
    int N, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t NN = static_cast<size_t>(N) * N;
    size_t total = NN * C;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C);
    size_t ij = idx / C;
    float m = mask ? mask[ij] : 1.0f;
    size_t base = ij * (2 * C);
    float pa = p_in[base + c];
    float ga = g_in[base + c];
    float pb = p_in[base + C + c];
    float gb = g_in[base + C + c];
    A_cnn[static_cast<size_t>(c) * NN + ij] = __float2bfloat16_rn(pa * (1.0f / (1.0f + expf(-ga))) * m);
    B_cnn[static_cast<size_t>(c) * NN + ij] = __float2bfloat16_rn(pb * (1.0f / (1.0f + expf(-gb))) * m);
}

__global__ void transpose_cnn_ln_to_bf16_kernel(
    const float* __restrict__ src_cnn,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __hip_bfloat16* __restrict__ dst_nnc,
    int N, int C) {
    size_t ij = blockIdx.x;
    size_t NN = static_cast<size_t>(N) * N;
    if (ij >= NN) return;

    __shared__ float smem1[kMaxWavesPerBlock];
    __shared__ float smem2[kMaxWavesPerBlock];
    float sum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        sum += src_cnn[static_cast<size_t>(c) * NN + ij];
    }
    float mean = vprot_block_reduce_sum(sum, smem1) / static_cast<float>(C);

    float vsum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float d = src_cnn[static_cast<size_t>(c) * NN + ij] - mean;
        vsum += d * d;
    }
    float inv_std = rsqrtf(vprot_block_reduce_sum(vsum, smem2) / static_cast<float>(C) + kBoltzLnEps);

    __hip_bfloat16* out_row = dst_nnc + ij * C;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float v = (src_cnn[static_cast<size_t>(c) * NN + ij] - mean) * inv_std;
        if (ln_w) v *= ln_w[c];
        if (ln_b) v += ln_b[c];
        out_row[c] = __float2bfloat16_rn(v);
    }
}

__global__ void tri_qkv_pack_bf16_kernel(
    const __hip_bfloat16* __restrict__ Q,
    const __hip_bfloat16* __restrict__ K,
    const __hip_bfloat16* __restrict__ V,
    __hip_bfloat16* __restrict__ Q_ch,
    __hip_bfloat16* __restrict__ K_ch,
    __hip_bfloat16* __restrict__ V_ch,
    int i0, int ci, int N, int H, int hd) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(ci) * H * N * hd;
    if (idx >= total) return;
    int d = static_cast<int>(idx % hd);
    size_t tmp = idx / hd;
    int j = static_cast<int>(tmp % N);
    tmp /= N;
    int h = static_cast<int>(tmp % H);
    int di = static_cast<int>(tmp / H);
    int D = H * hd;
    size_t src = (static_cast<size_t>(i0 + di) * N + j) * D + h * hd + d;
    Q_ch[idx] = Q[src];
    K_ch[idx] = K[src];
    V_ch[idx] = V[src];
}

__global__ void tri_bias_mask_softmax_f32_to_bf16_kernel(
    const float* __restrict__ S_ch,
    __hip_bfloat16* __restrict__ P_ch,
    const float* __restrict__ tri_bias,
    const float* __restrict__ mask,
    int i0, int ci, int N, int H) {
    const size_t warp_id = static_cast<size_t>(blockIdx.x) * (blockDim.x / warpSize)
                         + static_cast<size_t>(threadIdx.x / warpSize);
    const size_t num_rows = static_cast<size_t>(ci) * H * N;
    if (warp_id >= num_rows) return;
    const int lane = vprot_lane_id();

    int j = static_cast<int>(warp_id % N);
    size_t bh = warp_id / N;
    int h = static_cast<int>(bh % H);
    int di = static_cast<int>(bh / H);
    int i = i0 + di;

    const float* s_row = S_ch + warp_id * N;
    __hip_bfloat16* p_row = P_ch + warp_id * N;
    const float* b_row = tri_bias + static_cast<size_t>(j) * N * H + h;
    const float* m_row = mask ? (mask + static_cast<size_t>(i) * N) : nullptr;

    float mx = -1e30f;
    for (int k = lane; k < N; k += warpSize) {
        float v = s_row[k] + b_row[static_cast<size_t>(k) * H];
        if (m_row) v += (m_row[k] - 1.0f) * 1e9f;
        if (v > mx) mx = v;
    }
    mx = vprot_warp_allreduce_max(mx);

    float sum = 0.0f;
    for (int k = lane; k < N; k += warpSize) {
        float v = s_row[k] + b_row[static_cast<size_t>(k) * H];
        if (m_row) v += (m_row[k] - 1.0f) * 1e9f;
        sum += expf(v - mx);
    }
    sum = vprot_warp_allreduce_sum(sum);
    float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int k = lane; k < N; k += warpSize) {
        float v = s_row[k] + b_row[static_cast<size_t>(k) * H];
        if (m_row) v += (m_row[k] - 1.0f) * 1e9f;
        p_row[k] = __float2bfloat16_rn(expf(v - mx) * inv);
    }
}

__global__ void tri_out_unpack_gate_to_bf16_kernel(
    const float* __restrict__ O_ch,
    const float* __restrict__ G,
    __hip_bfloat16* __restrict__ O_bf16,
    int i0, int ci, int N, int H, int hd) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(ci) * H * N * hd;
    if (idx >= total) return;
    int d = static_cast<int>(idx % hd);
    size_t tmp = idx / hd;
    int j = static_cast<int>(tmp % N);
    tmp /= N;
    int h = static_cast<int>(tmp % H);
    int di = static_cast<int>(tmp / H);
    int D = H * hd;
    size_t dst = (static_cast<size_t>(i0 + di) * N + j) * D + h * hd + d;
    float gv = 1.0f / (1.0f + expf(-G[dst]));
    O_bf16[dst] = __float2bfloat16_rn(O_ch[idx] * gv);
}

__global__ void pwa_softmax_kernel(const float* __restrict__ b_nnh,
                                   const float* __restrict__ mask,
                                   float* __restrict__ w_hnn,
                                   int N, int H) {
    int i = blockIdx.x;
    int h = blockIdx.y;
    if (i >= N || h >= H) return;
    if (threadIdx.x != 0) return;

    float mx = -1e30f;
    for (int j = 0; j < N; ++j) {
        size_t ij = static_cast<size_t>(i) * N + j;
        float v = b_nnh[ij * H + h] + (1.0f - (mask ? mask[ij] : 1.0f)) * (-1e6f);
        if (v > mx) mx = v;
    }
    float sum = 0.0f;
    float* dst = w_hnn + (static_cast<size_t>(h) * N + i) * N;
    for (int j = 0; j < N; ++j) {
        size_t ij = static_cast<size_t>(i) * N + j;
        float v = b_nnh[ij * H + h] + (1.0f - (mask ? mask[ij] : 1.0f)) * (-1e6f);
        float e = expf(v - mx);
        dst[j] = e;
        sum += e;
    }
    float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int j = 0; j < N; ++j) dst[j] *= inv;
}

__global__ void pwa_weighted_sum_gate_kernel(
    const float* __restrict__ w_hnn,
    const float* __restrict__ v_snhd,
    const float* __restrict__ g_snhd,
    float* __restrict__ out_snhd,
    int S, int N, int H, int hd) {
    int si = blockIdx.x;
    int h = blockIdx.y;
    int s = si / N;
    int i = si % N;
    if (s >= S || h >= H) return;
    int D = H * hd;
    const float* w_row = w_hnn + (static_cast<size_t>(h) * N + i) * N;
    const float* v_s = v_snhd + static_cast<size_t>(s) * N * D + h * hd;
    const float* g_si = g_snhd + static_cast<size_t>(si) * D + h * hd;
    float* o_si = out_snhd + static_cast<size_t>(si) * D + h * hd;

    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < N; ++j) {
            acc += w_row[j] * v_s[static_cast<size_t>(j) * D + d];
        }
        float gv = 1.0f / (1.0f + expf(-g_si[d]));
        o_si[d] = acc * gv;
    }
}

__global__ void opm_mask_mul_kernel(float* __restrict__ a,
                                    float* __restrict__ b,
                                    const float* __restrict__ msa_mask,
                                    int S, int N, int C_h) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(S) * N * C_h;
    if (idx >= total) return;
    int sn = static_cast<int>(idx / C_h);
    float m = msa_mask[sn];
    a[idx] *= m;
    b[idx] *= m;
}

__global__ void opm_compute_kernel(const float* __restrict__ a,
                                   const float* __restrict__ b,
                                   const float* __restrict__ msa_mask,
                                   float* __restrict__ z_opm,
                                   int S, int N, int C_h) {
    int ij = blockIdx.x;
    int i = ij / N;
    int j = ij % N;
    if (i >= N) return;

    float msum = 0.0f;
    for (int s = 0; s < S; ++s) msum += msa_mask[s * N + i] * msa_mask[s * N + j];
    float inv_m = 1.0f / fmaxf(msum, 1.0f);

    int HH = C_h * C_h;
    float* dst = z_opm + static_cast<size_t>(ij) * HH;
    for (int cd = threadIdx.x; cd < HH; cd += blockDim.x) {
        int c = cd / C_h;
        int d = cd % C_h;
        float acc = 0.0f;
        for (int s = 0; s < S; ++s) {
            acc += a[(static_cast<size_t>(s) * N + i) * C_h + c] *
                   b[(static_cast<size_t>(s) * N + j) * C_h + d];
        }
        dst[cd] = acc * inv_m;
    }
}

__global__ void z_init_outer_sum_kernel(const float* __restrict__ z1,
                                        const float* __restrict__ z2,
                                        float* __restrict__ z_out,
                                        int N, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * N * C;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C);
    size_t ij = idx / C;
    int j = static_cast<int>(ij % N);
    int i = static_cast<int>(ij / N);
    z_out[idx] = z1[static_cast<size_t>(i) * C + c] + z2[static_cast<size_t>(j) * C + c];
}

__global__ void add_token_bonds_type_kernel(float* __restrict__ z,
                                            const float* __restrict__ tb,
                                            const float* __restrict__ tb_w,
                                            const int32_t* __restrict__ tbt,
                                            const float* __restrict__ tbt_w,
                                            int N, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * N * C;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C);
    size_t ij = idx / C;
    float acc = z[idx] + tb[ij] * tb_w[c];
    int bt = tbt[ij];
    if (bt >= 0 && bt < 7) acc += tbt_w[bt * C + c];
    z[idx] = acc;
}

__global__ void build_contact_cond_in_kernel(
    const float* __restrict__ cc,
    const float* __restrict__ cthresh,
    const float* __restrict__ fw,
    const float* __restrict__ fb,
    float* __restrict__ enc_in,
    int N, float cmin, float cmax) {
    size_t ij = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t NN = static_cast<size_t>(N) * N;
    if (ij >= NN) return;
    float tn = (cthresh[ij] - cmin) / (cmax - cmin);
    float* dst = enc_in + ij * 132;
    dst[0] = cc[ij * 5 + 2];
    dst[1] = cc[ij * 5 + 3];
    dst[2] = cc[ij * 5 + 4];
    dst[3] = tn;
    for (int d = 0; d < 128; ++d) {
        dst[4 + d] = cosf(kTwoPi * (fb[d] + tn * fw[d]));
    }
}

__global__ void apply_contact_cond_out_kernel(
    float* __restrict__ z,
    const float* __restrict__ enc_out,
    const float* __restrict__ cc,
    const float* __restrict__ unspec,
    const float* __restrict__ unsel,
    int N, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * N * C;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C);
    size_t ij = idx / C;
    float c0 = cc[ij * 5 + 0];
    float c1 = cc[ij * 5 + 1];
    z[idx] += enc_out[idx] * (1.0f - (c0 + c1)) + unspec[c] * c0 + unsel[c] * c1;
}

__global__ void build_dist_tok_enc_in_kernel(
    const float* __restrict__ bb4,
    const float* __restrict__ rel_pos,
    const float* __restrict__ g_offset,
    float* __restrict__ out,
    int N, float g_coeff) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t NN = static_cast<size_t>(N) * N;
    size_t total = 4 * NN;
    if (idx >= total) return;
    int a = static_cast<int>(idx / NN);
    size_t ij = idx % NN;
    int i = static_cast<int>(ij / N);
    int j = static_cast<int>(ij % N);

    const float* pi = bb4 + (i * 4 + a) * 3;
    const float* pj = bb4 + (j * 4 + a) * 3;
    float dx = pi[0] - pj[0], dy = pi[1] - pj[1], dz = pi[2] - pj[2];
    float dist = sqrtf(dx * dx + dy * dy + dz * dz);

    float* dst = out + idx * 161;
    for (int g = 0; g < 32; ++g) {
        float diff = dist - g_offset[g];
        dst[g] = expf(g_coeff * diff * diff);
    }
    dst[32] = dist;
    const float* rp = rel_pos + ij * 128;
    for (int c = 0; c < 128; ++c) dst[33 + c] = rp[c];
}

__global__ void assemble_td_a_in_kernel(
    const float* __restrict__ center_coords,
    const float* __restrict__ dist_trans,
    const float* __restrict__ td_mask,
    float* __restrict__ out_550,
    int N) {
    size_t ij = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t NN = static_cast<size_t>(N) * N;
    if (ij >= NN) return;
    int i = static_cast<int>(ij / N);
    int j = static_cast<int>(ij % N);
    float m = td_mask[ij];
    float* dst = out_550 + ij * 550;

    if (m == 0.0f) {
        for (int k = 0; k < 550; ++k) dst[k] = 0.0f;
        return;
    }

    float dx = center_coords[i * 3 + 0] - center_coords[j * 3 + 0];
    float dy = center_coords[i * 3 + 1] - center_coords[j * 3 + 1];
    float dz = center_coords[i * 3 + 2] - center_coords[j * 3 + 2];
    float dist = sqrtf(dx * dx + dy * dy + dz * dz);

    int bin = 0;
    float bstep = (50.75f - 3.25f) / 36.0f;
    for (int b = 0; b < 37; ++b) {
        if (dist > 3.25f + b * bstep) ++bin;
    }
    for (int b = 0; b < 38; ++b) dst[b] = (b == bin) ? m : 0.0f;

    for (int c = 0; c < 128; ++c) {
        for (int a = 0; a < 4; ++a) {
            dst[38 + c * 4 + a] = dist_trans[(static_cast<size_t>(a) * NN + ij) * 128 + c] * m;
        }
    }
}

__global__ void broadcast_add_s_to_msa_kernel(float* __restrict__ m,
                                              const float* __restrict__ s,
                                              int S, int N, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(S) * N * C;
    if (idx >= total) return;
    int nc = static_cast<int>(idx % (N * C));
    m[idx] += s[nc];
}

__global__ void relu_inplace_f32_kernel(float* x, size_t total) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) x[idx] = x[idx] > 0.0f ? x[idx] : 0.0f;
}

}  // namespace

// ============================================================================
// Shared BoltzGen Trunk Building Blocks (Strict IEEE FP32 --exact)
// ============================================================================

void run_transition_f32(cublasHandle_t cublas, cudaStream_t stream,
                        const float* X, const TransitionWeights& w, float* Y,
                        int rows, int D, int H, int D_out, DeviceArena& scratch,
                        float beta_out) {
    ArenaScope scope(scratch);
    float* x_ln = scratch.alloc<float>(static_cast<size_t>(rows) * D);
    float* h1 = scratch.alloc<float>(static_cast<size_t>(rows) * H);
    float* h2 = scratch.alloc<float>(static_cast<size_t>(rows) * H);

    launch_layernorm_f32(X, w.norm_w, w.norm_b, x_ln, rows, D, stream);
    linear_f32(cublas, stream, x_ln, w.fc1_w, nullptr, h1, rows, H, D);
    linear_f32(cublas, stream, x_ln, w.fc2_w, nullptr, h2, rows, H, D);
    size_t tot_h = static_cast<size_t>(rows) * H;
    silu_mul_kernel<<<(tot_h + 255) / 256, 256, 0, stream>>>(h1, h2, h1, tot_h);
    linear_f32(cublas, stream, h1, w.fc3_w, nullptr, Y, rows, D_out, H, beta_out);
}

static void run_trimul_resadd_f32(cublasHandle_t cublas, cudaStream_t stream,
                                  float* d_z, const float* d_mask,
                                  const TriMulWeights& w, int N, int C,
                                  bool outgoing, DeviceArena& scratch) {
    ArenaScope scope(scratch);
    int NN = N * N;
    float* z_ln = scratch.alloc<float>(static_cast<size_t>(NN) * C);
    float* p_in = scratch.alloc<float>(static_cast<size_t>(NN) * (2 * C));
    float* g_in = scratch.alloc<float>(static_cast<size_t>(NN) * (2 * C));
    float* A_cnn = scratch.alloc<float>(static_cast<size_t>(C) * NN);
    float* B_cnn = scratch.alloc<float>(static_cast<size_t>(C) * NN);
    float* C_cnn = scratch.alloc<float>(static_cast<size_t>(C) * NN);

    launch_layernorm_f32(d_z, w.norm_in_w, w.norm_in_b, z_ln, NN, C, stream);
    linear_f32(cublas, stream, z_ln, w.p_in_w, nullptr, p_in, NN, 2 * C, C);
    linear_f32(cublas, stream, z_ln, w.g_in_w, nullptr, g_in, NN, 2 * C, C);

    size_t tot = static_cast<size_t>(NN) * C;
    trimul_gate_split_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(p_in, g_in, d_mask, A_cnn, B_cnn, N, C);

    int64_t stride = static_cast<int64_t>(NN);
    gemm_strided_batched_f32(
        cublas, /*transA=*/!outgoing, /*transB=*/outgoing,
        N, N, N,
        A_cnn, N, stride,
        B_cnn, N, stride,
        C_cnn, N, stride,
        C, 1.0f, 0.0f);

    float* c_nnc = p_in;
    float* c_ln = g_in;
    float* p_out = A_cnn;
    float* g_out = B_cnn;
    transpose_cnn_to_nnc_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(C_cnn, c_nnc, N, C);
    launch_layernorm_f32(c_nnc, w.norm_out_w, w.norm_out_b, c_ln, NN, C, stream);
    linear_f32(cublas, stream, c_ln, w.p_out_w, nullptr, p_out, NN, C, C);
    linear_f32(cublas, stream, z_ln, w.g_out_w, nullptr, g_out, NN, C, C);
    sigmoid_gate_resadd_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(d_z, g_out, p_out, tot);
}

static void run_triattn_resadd_f32(cublasHandle_t cublas, cudaStream_t stream,
                                   float* d_z, const float* d_mask,
                                   const TriAttnWeights& w, int N, int C,
                                   int hd, int H, bool starting, DeviceArena& scratch) {
    ArenaScope scope(scratch);
    int NN = N * N;
    int D = H * hd;
    float* x_work = d_z;
    const float* m_work = d_mask;
    if (!starting) {
        x_work = scratch.alloc<float>(static_cast<size_t>(NN) * C);
        size_t tot = static_cast<size_t>(NN) * C;
        transpose_pair_ij_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(d_z, x_work, N, C);
        if (d_mask) {
            float* m_t = scratch.alloc<float>(NN);
            transpose_pair_ij_kernel<<<(NN + 255) / 256, 256, 0, stream>>>(d_mask, m_t, N, 1);
            m_work = m_t;
        }
    }

    float* x_ln = scratch.alloc<float>(static_cast<size_t>(NN) * C);
    float* Q = scratch.alloc<float>(static_cast<size_t>(NN) * D);
    float* K = scratch.alloc<float>(static_cast<size_t>(NN) * D);
    float* V = scratch.alloc<float>(static_cast<size_t>(NN) * D);
    float* G = scratch.alloc<float>(static_cast<size_t>(NN) * D);
    float* B_tri = scratch.alloc<float>(static_cast<size_t>(NN) * H);
    float* O = scratch.alloc<float>(static_cast<size_t>(NN) * D);

    launch_layernorm_f32(x_work, w.ln_w, w.ln_b, x_ln, NN, C, stream);
    linear_f32(cublas, stream, x_ln, w.q_w, nullptr, Q, NN, D, C);
    linear_f32(cublas, stream, x_ln, w.k_w, nullptr, K, NN, D, C);
    linear_f32(cublas, stream, x_ln, w.v_w, nullptr, V, NN, D, C);
    linear_f32(cublas, stream, x_ln, w.g_w, nullptr, G, NN, D, C);
    linear_f32(cublas, stream, x_ln, w.bias_w, nullptr, B_tri, NN, H, C);

    int chunk_i = std::min(N, 128);
    size_t max_qkv = static_cast<size_t>(chunk_i) * H * N * hd;
    size_t max_scores = static_cast<size_t>(chunk_i) * H * NN;
    float* Q_ch = scratch.alloc<float>(max_qkv);
    float* K_ch = scratch.alloc<float>(max_qkv);
    float* V_ch = scratch.alloc<float>(max_qkv);
    float* S_ch = scratch.alloc<float>(max_scores);
    float* O_ch = Q_ch;

    float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    int64_t stride_nhd = static_cast<int64_t>(N) * hd;
    int64_t stride_nn = static_cast<int64_t>(NN);

    for (int i0 = 0; i0 < N; i0 += chunk_i) {
        int ci = std::min(chunk_i, N - i0);
        int batch_cnt = ci * H;
        size_t tot_ch = static_cast<size_t>(batch_cnt) * N * hd;

        tri_qkv_pack_kernel<<<(tot_ch + 255) / 256, 256, 0, stream>>>(
            Q, K, V, Q_ch, K_ch, V_ch, i0, ci, N, H, hd);

        gemm_strided_batched_f32(
            cublas, /*transA=*/false, /*transB=*/true,
            N, N, hd,
            Q_ch, hd, stride_nhd,
            K_ch, hd, stride_nhd,
            S_ch, N, stride_nn,
            batch_cnt, scale, 0.0f);

        tri_bias_mask_softmax_kernel<<<batch_cnt * N, 128, 0, stream>>>(
            S_ch, B_tri, m_work, i0, ci, N, H);

        gemm_strided_batched_f32(
            cublas, /*transA=*/false, /*transB=*/false,
            N, hd, N,
            S_ch, N, stride_nn,
            V_ch, hd, stride_nhd,
            O_ch, hd, stride_nhd,
            batch_cnt, 1.0f, 0.0f);

        tri_out_unpack_gate_kernel<<<(tot_ch + 255) / 256, 256, 0, stream>>>(
            O_ch, G, O, i0, ci, N, H, hd);
    }

    if (starting) {
        linear_f32(cublas, stream, O, w.o_w, nullptr, d_z, NN, C, D, /*beta=*/1.0f);
    } else {
        float* o_proj = scratch.alloc<float>(static_cast<size_t>(NN) * C);
        float* o_t = x_ln;
        linear_f32(cublas, stream, O, w.o_w, nullptr, o_proj, NN, C, D);
        size_t tot_c = static_cast<size_t>(NN) * C;
        transpose_pair_ij_kernel<<<(tot_c + 255) / 256, 256, 0, stream>>>(o_proj, o_t, N, C);
        add_inplace_kernel<<<(tot_c + 255) / 256, 256, 0, stream>>>(d_z, o_t, tot_c);
    }
}

void run_pairformer_noseq_layer_f32(cublasHandle_t cublas, cudaStream_t stream,
                                    float* d_z, const float* d_pair_mask,
                                    const PairformerNoSeqLayerWeights& w,
                                    int N, int C, int tri_h_width, int tri_n_heads,
                                    DeviceArena& scratch) {
    run_trimul_resadd_f32(cublas, stream, d_z, d_pair_mask, w.tri_mul_out, N, C, true, scratch);
    run_trimul_resadd_f32(cublas, stream, d_z, d_pair_mask, w.tri_mul_in, N, C, false, scratch);
    run_triattn_resadd_f32(cublas, stream, d_z, d_pair_mask, w.tri_att_start, N, C, tri_h_width, tri_n_heads, true, scratch);
    run_triattn_resadd_f32(cublas, stream, d_z, d_pair_mask, w.tri_att_end, N, C, tri_h_width, tri_n_heads, false, scratch);
    run_transition_f32(cublas, stream, d_z, w.transition_z, d_z, N * N, C, C * 4, C, scratch, /*beta_out=*/1.0f);
}

void run_pairformer_layer_f32(cublasHandle_t cublas, cudaStream_t stream,
                              float* d_s, float* d_z,
                              const float* d_mask, const float* d_pair_mask,
                              const PairformerLayerWeights& w,
                              int N, int C_s, int C_z, int n_heads_s,
                              int tri_h_width, int tri_n_heads,
                              DeviceArena& scratch) {
    run_pairformer_noseq_layer_f32(cublas, stream, d_z, d_pair_mask, w.pair, N, C_z, tri_h_width, tri_n_heads, scratch);

    {
        ArenaScope sc(scratch);
        int NN = N * N;
        int hd = C_s / n_heads_s;
        float* s_ln = scratch.alloc<float>(static_cast<size_t>(N) * C_s);
        float* z_ln = scratch.alloc<float>(static_cast<size_t>(NN) * C_z);
        float* z_bias = scratch.alloc<float>(static_cast<size_t>(NN) * n_heads_s);
        float* Q = scratch.alloc<float>(static_cast<size_t>(N) * C_s);
        float* K = scratch.alloc<float>(static_cast<size_t>(N) * C_s);
        float* V = scratch.alloc<float>(static_cast<size_t>(N) * C_s);
        float* G = scratch.alloc<float>(static_cast<size_t>(N) * C_s);
        float* O = scratch.alloc<float>(static_cast<size_t>(N) * C_s);

        launch_layernorm_f32(d_s, w.pre_norm_s_w, w.pre_norm_s_b, s_ln, N, C_s, stream);
        launch_layernorm_f32(d_z, w.attn_z_ln_w, w.attn_z_ln_b, z_ln, NN, C_z, stream);
        linear_f32(cublas, stream, z_ln, w.attn_z_w, nullptr, z_bias, NN, n_heads_s, C_z);

        linear_f32(cublas, stream, s_ln, w.attn_q_w, w.attn_q_b, Q, N, C_s, C_s);
        linear_f32(cublas, stream, s_ln, w.attn_k_w, nullptr, K, N, C_s, C_s);
        linear_f32(cublas, stream, s_ln, w.attn_v_w, nullptr, V, N, C_s, C_s);
        linear_f32(cublas, stream, s_ln, w.attn_g_w, nullptr, G, N, C_s, C_s);

        launch_attn_pair_bias_f32(Q, K, V, z_bias, d_mask, O, 1, N, N, n_heads_s, hd, n_heads_s, 0, stream);
        size_t tot_s = static_cast<size_t>(N) * C_s;
        sigmoid_mul_inplace_kernel<<<(tot_s + 255) / 256, 256, 0, stream>>>(O, G, tot_s);
        linear_f32(cublas, stream, O, w.attn_o_w, nullptr, d_s, N, C_s, C_s, /*beta=*/1.0f);
    }

    run_transition_f32(cublas, stream, d_s, w.transition_s, d_s, N, C_s, C_s * 4, C_s, scratch, /*beta_out=*/1.0f);
}

// ============================================================================
// Matrix-Core Fast Path Trunk Building Blocks (FP16 on gfx908, BF16 on gfx90a/942)
// ============================================================================

void run_transition_bf16(cublasHandle_t cublas, cudaStream_t stream,
                         const float* X, const TransitionWeights& w, const BF16Shadow& sh,
                         float* Y, int rows, int D, int H, int D_out, DeviceArena& scratch,
                         float beta_out,
                         const FusedTransitionCache* trans_cache) {
    if (trans_cache && X == Y && beta_out == 1.0f && D == D_out) {
        if (const FusedTransitionPacked* ftp = trans_cache->find(w.fc1_w)) {
            launch_fused_transition_resadd(cublas, stream, Y, w.norm_w, w.norm_b, *ftp,
                                           static_cast<size_t>(rows), kBoltzLnEps, scratch);
            return;
        }
    }
    ArenaScope scope(scratch);
    __hip_bfloat16* x_ln = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(rows) * D);
    float* h1 = scratch.alloc<float>(static_cast<size_t>(rows) * H);
    float* h2 = scratch.alloc<float>(static_cast<size_t>(rows) * H);
    __hip_bfloat16* h_mid = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(rows) * H);

    launch_layernorm_to_bf16(X, w.norm_w, w.norm_b, x_ln, rows, D, kBoltzLnEps, stream);
    linear_bf16_f32out(cublas, stream, x_ln, sh.map(w.fc1_w), nullptr, h1, rows, H, D);
    linear_bf16_f32out(cublas, stream, x_ln, sh.map(w.fc2_w), nullptr, h2, rows, H, D);
    size_t tot_h = static_cast<size_t>(rows) * H;
    silu_mul_to_bf16_kernel<<<(tot_h + 255) / 256, 256, 0, stream>>>(h1, h2, h_mid, tot_h);
    linear_bf16_f32out(cublas, stream, h_mid, sh.map(w.fc3_w), nullptr, Y, rows, D_out, H, beta_out);
}

static void run_trimul_resadd_bf16(cublasHandle_t cublas, cudaStream_t stream,
                                   float* d_z, const float* d_mask,
                                   const TriMulWeights& w, const BF16Shadow& sh,
                                   int N, int C, bool outgoing, DeviceArena& scratch,
                                   const FusedTriMulCache* trimul_cache = nullptr) {
    if (trimul_cache) {
        if (const FusedTriMulPacked* pw = trimul_cache->find(w.p_in_w)) {
            launch_fused_trimul_resadd(cublas, stream, d_z, d_mask,
                                       w.norm_in_w, w.norm_in_b, w.norm_out_w, w.norm_out_b,
                                       *pw, N, outgoing, 1.0f, kBoltzLnEps, scratch);
            return;
        }
    }
    ArenaScope scope(scratch);
    int NN = N * N;
    __hip_bfloat16* z_ln = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(NN) * C);
    float* p_in = scratch.alloc<float>(static_cast<size_t>(NN) * (2 * C));
    float* g_in = scratch.alloc<float>(static_cast<size_t>(NN) * (2 * C));
    __hip_bfloat16* A_cnn = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(C) * NN);
    __hip_bfloat16* B_cnn = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(C) * NN);
    float* C_cnn = scratch.alloc<float>(static_cast<size_t>(C) * NN);

    launch_layernorm_to_bf16(d_z, w.norm_in_w, w.norm_in_b, z_ln, NN, C, kBoltzLnEps, stream);
    linear_bf16_f32out(cublas, stream, z_ln, sh.map(w.p_in_w), nullptr, p_in, NN, 2 * C, C);
    linear_bf16_f32out(cublas, stream, z_ln, sh.map(w.g_in_w), nullptr, g_in, NN, 2 * C, C);

    size_t tot = static_cast<size_t>(NN) * C;
    trimul_gate_split_bf16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(p_in, g_in, d_mask, A_cnn, B_cnn, N, C);

    int64_t stride = static_cast<int64_t>(NN);
    gemm_bf16_strided_batched_f32out(
        cublas, /*transA=*/!outgoing, /*transB=*/outgoing,
        N, N, N,
        A_cnn, N, stride,
        B_cnn, N, stride,
        C_cnn, N, stride,
        C, 1.0f, 0.0f);

    __hip_bfloat16* c_ln = A_cnn;
    float* p_out = p_in;
    float* g_out = g_in;
    int ln_threads = (C <= 64) ? 64 : ((C <= 128) ? 128 : 256);
    transpose_cnn_ln_to_bf16_kernel<<<NN, ln_threads, 0, stream>>>(C_cnn, w.norm_out_w, w.norm_out_b, c_ln, N, C);
    linear_bf16_f32out(cublas, stream, c_ln, sh.map(w.p_out_w), nullptr, p_out, NN, C, C);
    linear_bf16_f32out(cublas, stream, z_ln, sh.map(w.g_out_w), nullptr, g_out, NN, C, C);
    sigmoid_gate_resadd_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(d_z, g_out, p_out, tot);
}

static void run_triattn_resadd_bf16(cublasHandle_t cublas, cudaStream_t stream,
                                    float* d_z, const float* d_mask,
                                    const TriAttnWeights& w, const BF16Shadow& sh,
                                    int N, int C, int hd, int H, bool starting,
                                    DeviceArena& scratch,
                                    const FusedAttnCache* attn_cache = nullptr) {
    if (attn_cache && hd == 32) {
        if (const FusedAttnPacked* fap = attn_cache->find(w.q_w)) {
            launch_fused_triattn_resadd(cublas, stream, d_z, d_mask,
                                        w.ln_w, w.ln_b, *fap, N, C, hd, H, starting, kBoltzLnEps, scratch);
            return;
        }
    }
    ArenaScope scope(scratch);
    int NN = N * N;
    int D = H * hd;
    float* x_work = d_z;
    const float* m_work = d_mask;
    if (!starting) {
        x_work = scratch.alloc<float>(static_cast<size_t>(NN) * C);
        size_t tot = static_cast<size_t>(NN) * C;
        transpose_pair_ij_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(d_z, x_work, N, C);
        if (d_mask) {
            float* m_t = scratch.alloc<float>(NN);
            transpose_pair_ij_kernel<<<(NN + 255) / 256, 256, 0, stream>>>(d_mask, m_t, N, 1);
            m_work = m_t;
        }
    }

    __hip_bfloat16* x_ln = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(NN) * C);
    __hip_bfloat16* Q = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(NN) * D);
    __hip_bfloat16* K = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(NN) * D);
    __hip_bfloat16* V = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(NN) * D);
    float* G = scratch.alloc<float>(static_cast<size_t>(NN) * D);
    float* B_tri = scratch.alloc<float>(static_cast<size_t>(NN) * H);
    __hip_bfloat16* O_bf16 = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(NN) * D);

    launch_layernorm_to_bf16(x_work, w.ln_w, w.ln_b, x_ln, NN, C, kBoltzLnEps, stream);
    linear_bf16_bf16out(cublas, stream, x_ln, sh.map(w.q_w), nullptr, Q, NN, D, C);
    linear_bf16_bf16out(cublas, stream, x_ln, sh.map(w.k_w), nullptr, K, NN, D, C);
    linear_bf16_bf16out(cublas, stream, x_ln, sh.map(w.v_w), nullptr, V, NN, D, C);
    linear_bf16_f32out(cublas, stream, x_ln, sh.map(w.g_w), nullptr, G, NN, D, C);
    linear_bf16_f32out(cublas, stream, x_ln, sh.map(w.bias_w), nullptr, B_tri, NN, H, C);

    int chunk_i = std::min(N, 32);
    size_t max_qkv = static_cast<size_t>(chunk_i) * H * N * hd;
    size_t max_scores = static_cast<size_t>(chunk_i) * H * NN;
    __hip_bfloat16* Q_ch = scratch.alloc<__hip_bfloat16>(max_qkv);
    __hip_bfloat16* K_ch = scratch.alloc<__hip_bfloat16>(max_qkv);
    __hip_bfloat16* V_ch = scratch.alloc<__hip_bfloat16>(max_qkv);
    float* S_ch = scratch.alloc<float>(max_scores);
    __hip_bfloat16* P_ch = scratch.alloc<__hip_bfloat16>(max_scores);
    float* O_ch = scratch.alloc<float>(max_qkv);

    float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    int64_t stride_nhd = static_cast<int64_t>(N) * hd;
    int64_t stride_nn = static_cast<int64_t>(NN);

    for (int i0 = 0; i0 < N; i0 += chunk_i) {
        int ci = std::min(chunk_i, N - i0);
        int batch_cnt = ci * H;
        size_t tot_ch = static_cast<size_t>(batch_cnt) * N * hd;

        tri_qkv_pack_bf16_kernel<<<(tot_ch + 255) / 256, 256, 0, stream>>>(
            Q, K, V, Q_ch, K_ch, V_ch, i0, ci, N, H, hd);

        gemm_bf16_strided_batched_f32out(
            cublas, /*transA=*/false, /*transB=*/true,
            N, N, hd,
            Q_ch, hd, stride_nhd,
            K_ch, hd, stride_nhd,
            S_ch, N, stride_nn,
            batch_cnt, scale, 0.0f);

        size_t num_rows = static_cast<size_t>(batch_cnt) * N;
        size_t sm_blks = fa_detail::wave_grid_blocks(num_rows, 256);
        tri_bias_mask_softmax_f32_to_bf16_kernel<<<sm_blks, 256, 0, stream>>>(
            S_ch, P_ch, B_tri, m_work, i0, ci, N, H);

        gemm_bf16_strided_batched_f32out(
            cublas, /*transA=*/false, /*transB=*/false,
            N, hd, N,
            P_ch, N, stride_nn,
            V_ch, hd, stride_nhd,
            O_ch, hd, stride_nhd,
            batch_cnt, 1.0f, 0.0f);

        tri_out_unpack_gate_to_bf16_kernel<<<(tot_ch + 255) / 256, 256, 0, stream>>>(
            O_ch, G, O_bf16, i0, ci, N, H, hd);
    }

    if (starting) {
        linear_bf16_f32out(cublas, stream, O_bf16, sh.map(w.o_w), nullptr, d_z, NN, C, D, /*beta=*/1.0f);
    } else {
        float* o_proj = scratch.alloc<float>(static_cast<size_t>(NN) * C);
        float* o_t = scratch.alloc<float>(static_cast<size_t>(NN) * C);
        linear_bf16_f32out(cublas, stream, O_bf16, sh.map(w.o_w), nullptr, o_proj, NN, C, D);
        size_t tot_c = static_cast<size_t>(NN) * C;
        transpose_pair_ij_kernel<<<(tot_c + 255) / 256, 256, 0, stream>>>(o_proj, o_t, N, C);
        add_inplace_kernel<<<(tot_c + 255) / 256, 256, 0, stream>>>(d_z, o_t, tot_c);
    }
}

void run_pairformer_noseq_layer_bf16(cublasHandle_t cublas, cudaStream_t stream,
                                     float* d_z, const float* d_pair_mask,
                                     const PairformerNoSeqLayerWeights& w, const BF16Shadow& sh,
                                     int N, int C, int tri_h_width, int tri_n_heads,
                                     DeviceArena& scratch,
                                     const FusedTriMulCache* trimul_cache,
                                     const FusedAttnCache* attn_cache,
                                     const FusedTransitionCache* trans_cache) {
    { VPROT_PROF_SCOPE("bg.pf.trimul_out", stream);
      run_trimul_resadd_bf16(cublas, stream, d_z, d_pair_mask, w.tri_mul_out, sh, N, C, true, scratch, trimul_cache); }
    { VPROT_PROF_SCOPE("bg.pf.trimul_in", stream);
      run_trimul_resadd_bf16(cublas, stream, d_z, d_pair_mask, w.tri_mul_in, sh, N, C, false, scratch, trimul_cache); }
    { VPROT_PROF_SCOPE("bg.pf.triattn_start", stream);
      run_triattn_resadd_bf16(cublas, stream, d_z, d_pair_mask, w.tri_att_start, sh, N, C, tri_h_width, tri_n_heads, true, scratch, attn_cache); }
    { VPROT_PROF_SCOPE("bg.pf.triattn_end", stream);
      run_triattn_resadd_bf16(cublas, stream, d_z, d_pair_mask, w.tri_att_end, sh, N, C, tri_h_width, tri_n_heads, false, scratch, attn_cache); }
    { VPROT_PROF_SCOPE("bg.pf.trans_z", stream);
      run_transition_bf16(cublas, stream, d_z, w.transition_z, sh, d_z, N * N, C, C * 4, C, scratch, /*beta_out=*/1.0f, trans_cache); }
}

void run_pairformer_layer_bf16(cublasHandle_t cublas, cudaStream_t stream,
                               float* d_s, float* d_z,
                               const float* d_mask, const float* d_pair_mask,
                               const PairformerLayerWeights& w, const BF16Shadow& sh,
                               int N, int C_s, int C_z, int n_heads_s,
                               int tri_h_width, int tri_n_heads,
                               DeviceArena& scratch,
                               const FusedTriMulCache* trimul_cache,
                               const FusedAttnCache* attn_cache,
                               const FusedTransitionCache* trans_cache) {
    run_pairformer_noseq_layer_bf16(cublas, stream, d_z, d_pair_mask, w.pair, sh, N, C_z, tri_h_width, tri_n_heads, scratch, trimul_cache, attn_cache, trans_cache);

    {
        VPROT_PROF_SCOPE("bg.pf.single_attn", stream);
        ArenaScope sc(scratch);
        int NN = N * N;
        int hd = C_s / n_heads_s;
        __hip_bfloat16* s_ln = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(N) * C_s);
        __hip_bfloat16* z_ln = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(NN) * C_z);
        float* z_bias = scratch.alloc<float>(static_cast<size_t>(NN) * n_heads_s);
        __hip_bfloat16* Q = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(N) * C_s);
        __hip_bfloat16* K = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(N) * C_s);
        __hip_bfloat16* V = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(N) * C_s);
        float* G = scratch.alloc<float>(static_cast<size_t>(N) * C_s);
        __hip_bfloat16* O_bf16 = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(N) * C_s);

        launch_layernorm_to_bf16(d_s, w.pre_norm_s_w, w.pre_norm_s_b, s_ln, N, C_s, kBoltzLnEps, stream);
        launch_layernorm_to_bf16(d_z, w.attn_z_ln_w, w.attn_z_ln_b, z_ln, NN, C_z, kBoltzLnEps, stream);
        linear_bf16_f32out(cublas, stream, z_ln, sh.map(w.attn_z_w), nullptr, z_bias, NN, n_heads_s, C_z);

        linear_bf16_bf16out(cublas, stream, s_ln, sh.map(w.attn_q_w), w.attn_q_b, Q, N, C_s, C_s);
        linear_bf16_bf16out(cublas, stream, s_ln, sh.map(w.attn_k_w), nullptr, K, N, C_s, C_s);
        linear_bf16_bf16out(cublas, stream, s_ln, sh.map(w.attn_v_w), nullptr, V, N, C_s, C_s);
        linear_bf16_f32out(cublas, stream, s_ln, sh.map(w.attn_g_w), nullptr, G, N, C_s, C_s);

        launch_attn_pair_bias_bf16_tc(cublas, stream, Q, K, V, G, z_bias, d_mask, O_bf16,
                                      1, N, N, n_heads_s, hd, n_heads_s, 0, scratch);
        linear_bf16_f32out(cublas, stream, O_bf16, sh.map(w.attn_o_w), nullptr, d_s, N, C_s, C_s, /*beta=*/1.0f);
    }

    { VPROT_PROF_SCOPE("bg.pf.trans_s", stream);
      run_transition_bf16(cublas, stream, d_s, w.transition_s, sh, d_s, N, C_s, C_s * 4, C_s, scratch, /*beta_out=*/1.0f, trans_cache); }
}

// ============================================================================
// Weight Binding Helpers & Trunk Execution
// ============================================================================

static TransitionWeights bind_transition(const WeightSlab& slab, const std::string& pfx) {
    return TransitionWeights{
        slab.f32(pfx + "norm.weight"),
        slab.f32(pfx + "norm.bias"),
        slab.f32(pfx + "fc1.weight"),
        slab.f32(pfx + "fc2.weight"),
        slab.f32(pfx + "fc3.weight"),
    };
}

static TriMulWeights bind_trimul(const WeightSlab& slab, const std::string& pfx) {
    return TriMulWeights{
        slab.f32(pfx + "norm_in.weight"),
        slab.f32(pfx + "norm_in.bias"),
        slab.f32(pfx + "p_in.weight"),
        slab.f32(pfx + "g_in.weight"),
        slab.f32(pfx + "norm_out.weight"),
        slab.f32(pfx + "norm_out.bias"),
        slab.f32(pfx + "p_out.weight"),
        slab.f32(pfx + "g_out.weight"),
    };
}

static TriAttnWeights bind_triattn(const WeightSlab& slab, const std::string& pfx) {
    return TriAttnWeights{
        slab.f32(pfx + "layer_norm.weight"),
        slab.f32(pfx + "layer_norm.bias"),
        slab.f32(pfx + "linear.weight"),
        slab.f32(pfx + "mha.linear_q.weight"),
        slab.f32(pfx + "mha.linear_k.weight"),
        slab.f32(pfx + "mha.linear_v.weight"),
        slab.f32(pfx + "mha.linear_g.weight"),
        slab.f32(pfx + "mha.linear_o.weight"),
    };
}

static PairformerNoSeqLayerWeights bind_pf_noseq(const WeightSlab& slab, const std::string& pfx) {
    return PairformerNoSeqLayerWeights{
        bind_trimul(slab, pfx + "tri_mul_out."),
        bind_trimul(slab, pfx + "tri_mul_in."),
        bind_triattn(slab, pfx + "tri_att_start."),
        bind_triattn(slab, pfx + "tri_att_end."),
        bind_transition(slab, pfx + "transition_z."),
    };
}

static ProjLNWeights bind_proj_ln(const WeightSlab& slab, const std::string& pfx) {
    return ProjLNWeights{
        slab.f32(pfx + "0.weight"),
        slab.f32(pfx + "0.bias"),
        slab.f32(pfx + "1.weight"),
    };
}

void BoltzGenEngine::ensure_fused_caches() {
    if ((!trimul_cache_.empty() && !attn_cache_.empty() && !trans_cache_.empty() && !cond_trans_cache_.empty()) ||
        w_.pf_layers.empty()) return;
    int tri_D = cfg_.pairwise_num_heads * cfg_.pairwise_head_width;
    auto reg_tm = [&](const TriMulWeights& tm, int C) {
        trimul_cache_.add_boltzgen(tm.p_in_w, tm.g_in_w, tm.g_out_w, tm.p_out_w, C, stream_);
    };
    auto reg_ta = [&](const TriAttnWeights& ta, int C) {
        attn_cache_.add(ta.q_w, ta.k_w, ta.v_w, ta.g_w, ta.o_w, ta.bias_w,
                        C, tri_D, C, cfg_.pairwise_num_heads, stream_);
    };
    auto reg_tr = [&](const TransitionWeights& tr, int C, int I) {
        trans_cache_.add_swiglu(tr.fc1_w, tr.fc2_w, tr.fc3_w, C, I, stream_);
    };
    auto reg_dt = [&](const DiffTransformerLayerWeights& dl, int D) {
        attn_cache_.add(dl.proj_q_w, dl.proj_k_w, dl.proj_v_w, dl.proj_g_w, dl.proj_o_w, nullptr,
                        D, D, D, 0, stream_);
        cond_trans_cache_.add(dl.transition.swish_gate_w, dl.transition.a_to_b_w, dl.transition.b_to_a_w,
                              D, 2 * D, stream_);
    };
    for (const auto& l : w_.td_layers) {
        reg_tm(l.tri_mul_out, cfg_.token_distance_dim);
        reg_tm(l.tri_mul_in, cfg_.token_distance_dim);
        reg_ta(l.tri_att_start, cfg_.token_distance_dim);
        reg_ta(l.tri_att_end, cfg_.token_distance_dim);
        reg_tr(l.transition_z, cfg_.token_distance_dim, cfg_.token_distance_dim * 4);
    }
    for (const auto& ml : w_.msa_layers) {
        reg_tm(ml.pairformer.tri_mul_out, cfg_.token_z);
        reg_tm(ml.pairformer.tri_mul_in, cfg_.token_z);
        reg_ta(ml.pairformer.tri_att_start, cfg_.token_z);
        reg_ta(ml.pairformer.tri_att_end, cfg_.token_z);
        reg_tr(ml.pairformer.transition_z, cfg_.token_z, cfg_.token_z * 4);
        reg_tr(ml.msa_transition, cfg_.msa_s, cfg_.msa_s * 4);
    }
    for (const auto& pf : w_.pf_layers) {
        reg_tm(pf.pair.tri_mul_out, cfg_.token_z);
        reg_tm(pf.pair.tri_mul_in, cfg_.token_z);
        reg_ta(pf.pair.tri_att_start, cfg_.token_z);
        reg_ta(pf.pair.tri_att_end, cfg_.token_z);
        reg_tr(pf.pair.transition_z, cfg_.token_z, cfg_.token_z * 4);
        reg_tr(pf.transition_s, cfg_.token_s, cfg_.token_s * 4);
    }
    reg_tr(w_.dc_pw_trans[0], cfg_.token_z, cfg_.token_z * 2);
    reg_tr(w_.dc_pw_trans[1], cfg_.token_z, cfg_.token_z * 2);
    for (const auto& l : w_.dm_atom_enc_layers) reg_dt(l, cfg_.atom_s);
    for (const auto& l : w_.dm_token_layers)    reg_dt(l, cfg_.tfmr_s);
    for (const auto& l : w_.dm_atom_dec_layers) reg_dt(l, cfg_.atom_s);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void BoltzGenEngine::set_fast_mode(bool enabled) {
    if (enabled == fast_mode_) return;
    destroy_diff_graph();
    fast_mode_ = enabled;
    if (fast_mode_) {
        if (slab_.total_bytes() > 0 && !slab_.has_bf16()) {
            slab_.build_bf16_shadow(stream_);
        }
        if (slab_.has_bf16()) {
            shadow_.f32_base = slab_.raw_f32_base();
            shadow_.f32_count = slab_.raw_f32_count();
            shadow_.bf16_base = slab_.raw_bf16_base();
        }
        ensure_fused_caches();
        CUBLAS_CHECK(cublasSetMathMode(cublas_, CUBLAS_DEFAULT_MATH));
    } else {
        CUBLAS_CHECK(cublasSetMathMode(cublas_, CUBLAS_PEDANTIC_MATH));
    }
}

void BoltzGenEngine::load_weights(const std::string& cudw_path, const BoltzGenConfig& cfg, bool fast_mode) {
    destroy_diff_graph();
    free_design_buffers();
    trimul_cache_.clear();
    attn_cache_.clear();
    trans_cache_.clear();
    cond_trans_cache_.clear();
    w_ = BoltzGenWeights{};
    cfg_ = cfg;
    slab_.load(cudw_path, stream_);
    fast_mode_ = fast_mode;
    shadow_ = BF16Shadow{};
    if (fast_mode_) {
        slab_.build_bf16_shadow(stream_);
        shadow_.f32_base = slab_.raw_f32_base();
        shadow_.f32_count = slab_.raw_f32_count();
        shadow_.bf16_base = slab_.raw_bf16_base();
        CUBLAS_CHECK(cublasSetMathMode(cublas_, CUBLAS_DEFAULT_MATH));
    } else {
        CUBLAS_CHECK(cublasSetMathMode(cublas_, CUBLAS_PEDANTIC_MATH));
    }

    w_.embedder = bind_input_embedder(slab_, cfg_.embedder, "input_embedder.");
    w_.s_init_w = slab_.f32("s_init.weight");
    w_.z_init_1_w = slab_.f32("z_init_1.weight");
    w_.z_init_2_w = slab_.f32("z_init_2.weight");
    w_.rel_pos_w = slab_.f32("rel_pos.linear_layer.weight");
    w_.token_bonds_w = slab_.f32("token_bonds.weight");
    w_.token_bonds_type_w = slab_.f32("token_bonds_type.weight");
    w_.cc_unspec = slab_.f32("contact_conditioning.encoding_unspecified");
    w_.cc_unsel = slab_.f32("contact_conditioning.encoding_unselected");
    w_.cc_fourier_w = slab_.f32("contact_conditioning.fourier_embedding.proj.weight");
    w_.cc_fourier_b = slab_.f32("contact_conditioning.fourier_embedding.proj.bias");
    w_.cc_enc_w = slab_.f32("contact_conditioning.encoder.weight");
    w_.cc_enc_b = slab_.f32("contact_conditioning.encoder.bias");
    w_.s_norm_w = slab_.f32("s_norm.weight");
    w_.s_norm_b = slab_.f32("s_norm.bias");
    w_.s_recycle_w = slab_.f32("s_recycle.weight");
    w_.z_norm_w = slab_.f32("z_norm.weight");
    w_.z_norm_b = slab_.f32("z_norm.bias");
    w_.z_recycle_w = slab_.f32("z_recycle.weight");

    w_.td_z_norm_w = slab_.f32("token_distance_module.z_norm.weight");
    w_.td_z_norm_b = slab_.f32("token_distance_module.z_norm.bias");
    w_.td_v_norm_w = slab_.f32("token_distance_module.v_norm.weight");
    w_.td_v_norm_b = slab_.f32("token_distance_module.v_norm.bias");
    w_.td_z_proj_w = slab_.f32("token_distance_module.z_proj.weight");
    w_.td_a_proj_w = slab_.f32("token_distance_module.a_proj.weight");
    w_.td_u_proj_w = slab_.f32("token_distance_module.u_proj.weight");
    w_.td_gauss_offset = slab_.f32("token_distance_module.token_distance_encoder.distance_gaussian_smearing.offset");
    w_.td_dist_trans = bind_transition(slab_, "token_distance_module.token_distance_encoder.distance_token_bias_trans.");
    w_.td_layers.resize(cfg_.token_distance_blocks);
    for (int l = 0; l < cfg_.token_distance_blocks; ++l) {
        w_.td_layers[l] = bind_pf_noseq(slab_, "token_distance_module.pairformer.layers." + std::to_string(l) + ".");
    }

    w_.msa_s_proj_w = slab_.f32("msa_module.s_proj.weight");
    w_.msa_proj_w = slab_.f32("msa_module.msa_proj.weight");
    w_.msa_layers.resize(cfg_.msa_blocks);
    for (int l = 0; l < cfg_.msa_blocks; ++l) {
        std::string p = "msa_module.layers." + std::to_string(l) + ".";
        MSALayerWeights ml{};
        ml.msa_transition = bind_transition(slab_, p + "msa_transition.");
        ml.pwa_norm_m_w = slab_.f32(p + "pair_weighted_averaging.norm_m.weight");
        ml.pwa_norm_m_b = slab_.f32(p + "pair_weighted_averaging.norm_m.bias");
        ml.pwa_norm_z_w = slab_.f32(p + "pair_weighted_averaging.norm_z.weight");
        ml.pwa_norm_z_b = slab_.f32(p + "pair_weighted_averaging.norm_z.bias");
        ml.pwa_proj_m_w = slab_.f32(p + "pair_weighted_averaging.proj_m.weight");
        ml.pwa_proj_g_w = slab_.f32(p + "pair_weighted_averaging.proj_g.weight");
        ml.pwa_proj_z_w = slab_.f32(p + "pair_weighted_averaging.proj_z.weight");
        ml.pwa_proj_o_w = slab_.f32(p + "pair_weighted_averaging.proj_o.weight");
        ml.opm_norm_w = slab_.f32(p + "outer_product_mean.norm.weight");
        ml.opm_norm_b = slab_.f32(p + "outer_product_mean.norm.bias");
        ml.opm_proj_a_w = slab_.f32(p + "outer_product_mean.proj_a.weight");
        ml.opm_proj_b_w = slab_.f32(p + "outer_product_mean.proj_b.weight");
        ml.opm_proj_o_w = slab_.f32(p + "outer_product_mean.proj_o.weight");
        ml.opm_proj_o_b = slab_.f32(p + "outer_product_mean.proj_o.bias");
        ml.pairformer = bind_pf_noseq(slab_, p + "pairformer_layer.");
        w_.msa_layers[l] = ml;
    }

    w_.pf_layers.resize(cfg_.pairformer_blocks);
    for (int l = 0; l < cfg_.pairformer_blocks; ++l) {
        std::string p = "pairformer_module.layers." + std::to_string(l) + ".";
        PairformerLayerWeights pl{};
        pl.pair = bind_pf_noseq(slab_, p);
        pl.pre_norm_s_w = slab_.f32(p + "pre_norm_s.weight");
        pl.pre_norm_s_b = slab_.f32(p + "pre_norm_s.bias");
        pl.attn_q_w = slab_.f32(p + "attention.proj_q.weight");
        pl.attn_q_b = slab_.f32(p + "attention.proj_q.bias");
        pl.attn_k_w = slab_.f32(p + "attention.proj_k.weight");
        pl.attn_v_w = slab_.f32(p + "attention.proj_v.weight");
        pl.attn_g_w = slab_.f32(p + "attention.proj_g.weight");
        pl.attn_o_w = slab_.f32(p + "attention.proj_o.weight");
        pl.attn_z_ln_w = slab_.f32(p + "attention.proj_z.0.weight");
        pl.attn_z_ln_b = slab_.f32(p + "attention.proj_z.0.bias");
        pl.attn_z_w = slab_.f32(p + "attention.proj_z.1.weight");
        pl.transition_s = bind_transition(slab_, p + "transition_s.");
        w_.pf_layers[l] = pl;
    }

    w_.dc_pw_ln_w = slab_.f32("diffusion_conditioning.pairwise_conditioner.dim_pairwise_init_proj.0.weight");
    w_.dc_pw_ln_b = slab_.f32("diffusion_conditioning.pairwise_conditioner.dim_pairwise_init_proj.0.bias");
    w_.dc_pw_lin_w = slab_.f32("diffusion_conditioning.pairwise_conditioner.dim_pairwise_init_proj.1.weight");
    w_.dc_pw_trans[0] = bind_transition(slab_, "diffusion_conditioning.pairwise_conditioner.transitions.0.");
    w_.dc_pw_trans[1] = bind_transition(slab_, "diffusion_conditioning.pairwise_conditioner.transitions.1.");
    w_.dc_ae_embed_w = slab_.f32("diffusion_conditioning.atom_encoder.embed_atom_features.weight");
    w_.dc_ae_embed_b = slab_.f32("diffusion_conditioning.atom_encoder.embed_atom_features.bias");
    w_.dc_ae_pos_w = slab_.f32("diffusion_conditioning.atom_encoder.embed_atompair_ref_pos.weight");
    w_.dc_ae_dist_w = slab_.f32("diffusion_conditioning.atom_encoder.embed_atompair_ref_dist.weight");
    w_.dc_ae_mask_w = slab_.f32("diffusion_conditioning.atom_encoder.embed_atompair_mask.weight");
    w_.dc_ae_s2c_ln_w = slab_.f32("diffusion_conditioning.atom_encoder.s_to_c_trans.0.weight");
    w_.dc_ae_s2c_ln_b = slab_.f32("diffusion_conditioning.atom_encoder.s_to_c_trans.0.bias");
    w_.dc_ae_s2c_lin_w = slab_.f32("diffusion_conditioning.atom_encoder.s_to_c_trans.1.weight");
    w_.dc_ae_z2p_ln_w = slab_.f32("diffusion_conditioning.atom_encoder.z_to_p_trans.0.weight");
    w_.dc_ae_z2p_ln_b = slab_.f32("diffusion_conditioning.atom_encoder.z_to_p_trans.0.bias");
    w_.dc_ae_z2p_lin_w = slab_.f32("diffusion_conditioning.atom_encoder.z_to_p_trans.1.weight");
    w_.dc_ae_c2pk_w = slab_.f32("diffusion_conditioning.atom_encoder.c_to_p_trans_k.1.weight");
    w_.dc_ae_c2pq_w = slab_.f32("diffusion_conditioning.atom_encoder.c_to_p_trans_q.1.weight");
    w_.dc_ae_pmlp1_w = slab_.f32("diffusion_conditioning.atom_encoder.p_mlp.1.weight");
    w_.dc_ae_pmlp3_w = slab_.f32("diffusion_conditioning.atom_encoder.p_mlp.3.weight");
    w_.dc_ae_pmlp5_w = slab_.f32("diffusion_conditioning.atom_encoder.p_mlp.5.weight");

    w_.dc_atom_enc_proj_z.resize(cfg_.atom_encoder_depth);
    for (int l = 0; l < cfg_.atom_encoder_depth; ++l)
        w_.dc_atom_enc_proj_z[l] = bind_proj_ln(slab_, "diffusion_conditioning.atom_enc_proj_z." + std::to_string(l) + ".");
    w_.dc_atom_dec_proj_z.resize(cfg_.atom_decoder_depth);
    for (int l = 0; l < cfg_.atom_decoder_depth; ++l)
        w_.dc_atom_dec_proj_z[l] = bind_proj_ln(slab_, "diffusion_conditioning.atom_dec_proj_z." + std::to_string(l) + ".");
    w_.dc_token_trans_proj_z.resize(cfg_.token_transformer_depth);
    for (int l = 0; l < cfg_.token_transformer_depth; ++l)
        w_.dc_token_trans_proj_z[l] = bind_proj_ln(slab_, "diffusion_conditioning.token_trans_proj_z." + std::to_string(l) + ".");

    std::string sm = "structure_module.score_model.";
    w_.sc_norm_w = slab_.f32(sm + "single_conditioner.norm_single.weight");
    w_.sc_norm_b = slab_.f32(sm + "single_conditioner.norm_single.bias");
    w_.sc_embed_w = slab_.f32(sm + "single_conditioner.single_embed.weight");
    w_.sc_embed_b = slab_.f32(sm + "single_conditioner.single_embed.bias");
    w_.sc_fourier_w = slab_.f32(sm + "single_conditioner.fourier_embed.proj.weight");
    w_.sc_fourier_b = slab_.f32(sm + "single_conditioner.fourier_embed.proj.bias");
    w_.sc_fourier_ln_w = slab_.f32(sm + "single_conditioner.norm_fourier.weight");
    w_.sc_fourier_ln_b = slab_.f32(sm + "single_conditioner.norm_fourier.bias");
    w_.sc_fourier_to_s_w = slab_.f32(sm + "single_conditioner.fourier_to_single.weight");
    w_.sc_trans[0] = bind_transition(slab_, sm + "single_conditioner.transitions.0.");
    w_.sc_trans[1] = bind_transition(slab_, sm + "single_conditioner.transitions.1.");

    w_.dm_r_to_q_w = slab_.f32(sm + "atom_attention_encoder.r_to_q_trans.weight");
    w_.dm_atom_enc_layers.resize(cfg_.atom_encoder_depth);
    for (int l = 0; l < cfg_.atom_encoder_depth; ++l) {
        w_.dm_atom_enc_layers[l] = bind_diff_transformer_layer(
            slab_, sm + "atom_attention_encoder.atom_encoder.diffusion_transformer.layers." + std::to_string(l) + ".");
    }
    w_.dm_atom_to_tok_w = slab_.f32(sm + "atom_attention_encoder.atom_to_token_trans.0.weight");
    w_.dm_s_to_a_ln_w = slab_.f32(sm + "s_to_a_linear.0.weight");
    w_.dm_s_to_a_ln_b = slab_.f32(sm + "s_to_a_linear.0.bias");
    w_.dm_s_to_a_lin_w = slab_.f32(sm + "s_to_a_linear.1.weight");

    std::string tt_pfx = slab_.has(sm + "token_transformer_layers.0.layers.0.adaln.s_norm.weight")
        ? (sm + "token_transformer_layers.0.layers.")
        : (sm + "token_transformer.layers.");
    w_.dm_token_layers.resize(cfg_.token_transformer_depth);
    for (int l = 0; l < cfg_.token_transformer_depth; ++l) {
        w_.dm_token_layers[l] = bind_diff_transformer_layer(slab_, tt_pfx + std::to_string(l) + ".");
    }
    w_.dm_a_norm_w = slab_.f32(sm + "a_norm.weight");
    w_.dm_a_norm_b = slab_.f32(sm + "a_norm.bias");

    w_.dm_a_to_q_w = slab_.f32(sm + "atom_attention_decoder.a_to_q_trans.weight");
    w_.dm_atom_dec_layers.resize(cfg_.atom_decoder_depth);
    for (int l = 0; l < cfg_.atom_decoder_depth; ++l) {
        w_.dm_atom_dec_layers[l] = bind_diff_transformer_layer(
            slab_, sm + "atom_attention_decoder.atom_decoder.diffusion_transformer.layers." + std::to_string(l) + ".");
    }
    w_.dm_pos_ln_w = slab_.f32(sm + "atom_attention_decoder.atom_feat_to_atom_pos_update.0.weight");
    w_.dm_pos_ln_b = slab_.f32(sm + "atom_attention_decoder.atom_feat_to_atom_pos_update.0.bias");
    w_.dm_pos_lin_w = slab_.f32(sm + "atom_attention_decoder.atom_feat_to_atom_pos_update.1.weight");

    if (fast_mode_) {
        ensure_fused_caches();
    }
}

void BoltzGenEngine::prepare_design(const BoltzGenHostInputs& in, int recycling_steps, BoltzGenDebugDump* dbg) {
    int M = in.M;
    int N = in.N;
    int S_msa = in.S_msa;
    if (M <= 0 || M % 32 != 0 || N <= 0 || S_msa <= 0) {
        throw std::runtime_error("BoltzGenEngine::prepare_design: invalid M=" + std::to_string(M) +
                                 " N=" + std::to_string(N) + " S_msa=" + std::to_string(S_msa));
    }
    auto check_sz = [](const char* name, size_t got, size_t want) {
        if (got != want) {
            throw std::runtime_error(std::string("BoltzGenEngine::prepare_design: ") + name +
                                     " size mismatch (got " + std::to_string(got) +
                                     ", expected " + std::to_string(want) + ")");
        }
    };
    size_t Mz = static_cast<size_t>(M);
    size_t Nz = static_cast<size_t>(N);
    size_t NN = Nz * Nz;
    size_t SN = static_cast<size_t>(S_msa) * Nz;
    check_sz("atom_feats", in.atom_feats.size(), Mz * 388);
    check_sz("ref_pos", in.ref_pos.size(), Mz * 3);
    check_sz("atom_pad_mask", in.atom_pad_mask.size(), Mz);
    check_sz("ref_space_uid", in.ref_space_uid.size(), Mz);
    check_sz("atom_to_tok_idx", in.atom_to_tok_idx.size(), Mz);
    check_sz("res_type", in.res_type.size(), Nz * 33);
    check_sz("profile_del", in.profile_del.size(), Nz * 34);
    check_sz("method_feature", in.method_feature.size(), Nz);
    check_sz("modified", in.modified.size(), Nz);
    check_sz("cyclic", in.cyclic.size(), Nz);
    check_sz("mol_type", in.mol_type.size(), Nz);
    check_sz("design_mask", in.design_mask.size(), Nz);
    check_sz("binding_type", in.binding_type.size(), Nz);
    check_sz("ss_type", in.ss_type.size(), Nz);
    check_sz("token_pad_mask", in.token_pad_mask.size(), Nz);
    check_sz("feature_asym_id", in.feature_asym_id.size(), Nz);
    check_sz("feature_res_index", in.feature_res_index.size(), Nz);
    check_sz("entity_id", in.entity_id.size(), Nz);
    check_sz("token_index", in.token_index.size(), Nz);
    check_sz("sym_id", in.sym_id.size(), Nz);
    check_sz("token_bonds", in.token_bonds.size(), NN);
    check_sz("type_bonds", in.type_bonds.size(), NN);
    check_sz("contact_conditioning", in.contact_conditioning.size(), NN * 5);
    check_sz("contact_threshold", in.contact_threshold.size(), NN);
    check_sz("token_distance_mask", in.token_distance_mask.size(), NN);
    check_sz("center_coords", in.center_coords.size(), Nz * 3);
    check_sz("bb4_coords", in.bb4_coords.size(), Nz * 12);
    check_sz("msa_feat", in.msa_feat.size(), SN * 36);
    check_sz("msa_mask", in.msa_mask.size(), SN);

    const void* old_base = scratch_.base();
    size_t peak_embed_dc = Mz * 7200 * sizeof(float) + NN * 768 * sizeof(float);
    size_t peak_dte = NN * 3200 * sizeof(float) + Nz * 1024 * sizeof(float);
    size_t peak_msa = NN * 2200 * sizeof(float) + SN * 1150 * sizeof(float);
    size_t peak_tri = NN * (1600 + static_cast<size_t>(std::min(N, 128)) * 4) * sizeof(float);
    size_t scratch_bytes = std::max<size_t>({
        512ULL * 1024 * 1024,
        peak_embed_dc + 64ULL * 1024 * 1024,
        peak_dte + 64ULL * 1024 * 1024,
        peak_msa + 64ULL * 1024 * 1024,
        peak_tri + 64ULL * 1024 * 1024,
    });
    scratch_.reserve(scratch_bytes);
    if (scratch_.base() != old_base) {
        destroy_diff_graph();
    }
    scratch_.reset();
    alloc_design_buffers(M, N);
    h_atom_mask_ = in.atom_pad_mask;

    CUDA_CHECK(cudaMemcpyAsync(d_atom_mask_, in.atom_pad_mask.data(), M * sizeof(float), cudaMemcpyHostToDevice, stream_));
    launch_gather_atom_keys(d_atom_mask_, d_atom_mask_k_, M / 32, M, 1, stream_);
    CUDA_CHECK(cudaMemcpyAsync(d_tok_mask_, in.token_pad_mask.data(), N * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_atom_to_tok_, in.atom_to_tok_idx.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    {
        std::vector<int32_t> tok_off(static_cast<size_t>(N) + 1, 0);
        for (int m = 0; m < M; ++m) {
            int t = in.atom_to_tok_idx[m];
            if (t >= 0 && t < N) tok_off[t + 1]++;
        }
        for (int t = 0; t < N; ++t) tok_off[t + 1] += tok_off[t];
        std::vector<int32_t> tok_idx(static_cast<size_t>(M), -1);
        std::vector<int32_t> cur = tok_off;
        for (int m = 0; m < M; ++m) {
            int t = in.atom_to_tok_idx[m];
            if (t >= 0 && t < N) tok_idx[cur[t]++] = m;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_tok_atom_off_, tok_off.data(), (static_cast<size_t>(N) + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_tok_atom_idx_, tok_idx.data(), static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    }

    ArenaScope scope(scratch_);

    // 1. InputEmbedder -> d_s_inputs_ [N, 384]
    {
        ArenaScope es(scratch_);
        InputEmbedderDeviceInputs ein{};
        ein.M = M;
        ein.N = N;
        float* d_af = scratch_.alloc<float>(static_cast<size_t>(M) * 388);
        float* d_rp = scratch_.alloc<float>(static_cast<size_t>(M) * 3);
        int32_t* d_uid = scratch_.alloc<int32_t>(M);
        float* d_rt = scratch_.alloc<float>(static_cast<size_t>(N) * 33);
        float* d_pd = scratch_.alloc<float>(static_cast<size_t>(N) * 34);
        int32_t* d_mf = scratch_.alloc<int32_t>(N);
        int32_t* d_mod = scratch_.alloc<int32_t>(N);
        float* d_cyc = scratch_.alloc<float>(N);
        int32_t* d_mt = scratch_.alloc<int32_t>(N);
        int32_t* d_dm = scratch_.alloc<int32_t>(N);
        int32_t* d_bt = scratch_.alloc<int32_t>(N);
        int32_t* d_ss = scratch_.alloc<int32_t>(N);

        CUDA_CHECK(cudaMemcpyAsync(d_af, in.atom_feats.data(), static_cast<size_t>(M) * 388 * sizeof(float), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_rp, in.ref_pos.data(), static_cast<size_t>(M) * 3 * sizeof(float), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_uid, in.ref_space_uid.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_rt, in.res_type.data(), static_cast<size_t>(N) * 33 * sizeof(float), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_pd, in.profile_del.data(), static_cast<size_t>(N) * 34 * sizeof(float), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_mf, in.method_feature.data(), N * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_mod, in.modified.data(), N * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_cyc, in.cyclic.data(), N * sizeof(float), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_mt, in.mol_type.data(), N * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_dm, in.design_mask.data(), N * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_bt, in.binding_type.data(), N * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_ss, in.ss_type.data(), N * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

        ein.d_atom_feats = d_af;
        ein.d_ref_pos = d_rp;
        ein.d_atom_pad_mask = d_atom_mask_;
        ein.d_ref_space_uid = d_uid;
        ein.d_atom_to_tok_idx = d_atom_to_tok_;
        ein.d_res_type = d_rt;
        ein.d_profile_del = d_pd;
        ein.d_method_feature = d_mf;
        ein.d_modified = d_mod;
        ein.d_cyclic = d_cyc;
        ein.d_mol_type = d_mt;
        ein.d_design_mask = d_dm;
        ein.d_binding_type = d_bt;
        ein.d_ss_type = d_ss;

        run_input_embedder_f32(cublas_, stream_, ein, w_.embedder, cfg_.embedder, d_s_inputs_, scratch_);
    }

    // 2. RelativePositionEncoder [N, N, 139] -> d_rel_pos_ [N, N, 128]
    {
        ArenaScope rs(scratch_);
        std::vector<float> h_rp_in(static_cast<size_t>(NN) * 139, 0.0f);
        bool any_cyc = false;
        for (float c : in.cyclic) if (c > 0.0f) any_cyc = true;
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                float* row = h_rp_in.data() + (static_cast<size_t>(i) * N + j) * 139;
                bool same_ch = (in.feature_asym_id[i] == in.feature_asym_id[j]);
                bool same_res = (in.feature_res_index[i] == in.feature_res_index[j]);
                bool same_ent = (in.entity_id[i] == in.entity_id[j]);

                int dr = in.feature_res_index[i] - in.feature_res_index[j];
                if (any_cyc) {
                    float period = (in.cyclic[j] > 0.0f) ? in.cyclic[j] : 10000.0f;
                    dr = static_cast<int>(std::llround(dr - period * std::nearbyint(static_cast<double>(dr) / period)));
                }
                int r_bin = same_ch ? std::min(std::max(dr + 32, 0), 64) : 65;
                row[r_bin] = 1.0f;

                int dt = in.token_index[i] - in.token_index[j] + 32;
                int t_bin = (same_ch && same_res) ? std::min(std::max(dt, 0), 64) : 65;
                row[66 + t_bin] = 1.0f;

                row[132] = same_ent ? 1.0f : 0.0f;

                int dc = in.sym_id[i] - in.sym_id[j] + 2;
                int c_bin = same_ent ? std::min(std::max(dc, 0), 4) : 5;
                row[133 + c_bin] = 1.0f;
            }
        }
        float* d_rp_in = scratch_.alloc<float>(static_cast<size_t>(NN) * 139);
        CUDA_CHECK(cudaMemcpyAsync(d_rp_in, h_rp_in.data(), h_rp_in.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
        linear_f32(cublas_, stream_, d_rp_in, w_.rel_pos_w, nullptr, d_rel_pos_, NN, cfg_.token_z, 139);
    }

    // 3. s_init, z_init
    float* d_s_init = scratch_.alloc<float>(static_cast<size_t>(N) * cfg_.token_s);
    float* d_z_init = scratch_.alloc<float>(static_cast<size_t>(NN) * cfg_.token_z);
    linear_f32(cublas_, stream_, d_s_inputs_, w_.s_init_w, nullptr, d_s_init, N, cfg_.token_s, cfg_.token_s);
    {
        ArenaScope zs(scratch_);
        float* d_z1 = scratch_.alloc<float>(static_cast<size_t>(N) * cfg_.token_z);
        float* d_z2 = scratch_.alloc<float>(static_cast<size_t>(N) * cfg_.token_z);
        linear_f32(cublas_, stream_, d_s_inputs_, w_.z_init_1_w, nullptr, d_z1, N, cfg_.token_z, cfg_.token_s);
        linear_f32(cublas_, stream_, d_s_inputs_, w_.z_init_2_w, nullptr, d_z2, N, cfg_.token_z, cfg_.token_s);
        size_t tot_z = static_cast<size_t>(NN) * cfg_.token_z;
        z_init_outer_sum_kernel<<<(tot_z + 255) / 256, 256, 0, stream_>>>(d_z1, d_z2, d_z_init, N, cfg_.token_z);
        add_inplace_kernel<<<(tot_z + 255) / 256, 256, 0, stream_>>>(d_z_init, d_rel_pos_, tot_z);

        float* d_tb = scratch_.alloc<float>(NN);
        int32_t* d_tbt = scratch_.alloc<int32_t>(NN);
        CUDA_CHECK(cudaMemcpyAsync(d_tb, in.token_bonds.data(), NN * sizeof(float), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_tbt, in.type_bonds.data(), NN * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        add_token_bonds_type_kernel<<<(tot_z + 255) / 256, 256, 0, stream_>>>(
            d_z_init, d_tb, w_.token_bonds_w, d_tbt, w_.token_bonds_type_w, N, cfg_.token_z);

        float* d_cc = scratch_.alloc<float>(static_cast<size_t>(NN) * 5);
        float* d_ct = scratch_.alloc<float>(NN);
        float* d_cc_in = scratch_.alloc<float>(static_cast<size_t>(NN) * 132);
        float* d_cc_out = scratch_.alloc<float>(tot_z);
        CUDA_CHECK(cudaMemcpyAsync(d_cc, in.contact_conditioning.data(), static_cast<size_t>(NN) * 5 * sizeof(float), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_ct, in.contact_threshold.data(), NN * sizeof(float), cudaMemcpyHostToDevice, stream_));
        build_contact_cond_in_kernel<<<(NN + 255) / 256, 256, 0, stream_>>>(
            d_cc, d_ct, w_.cc_fourier_w, w_.cc_fourier_b, d_cc_in, N, cfg_.cutoff_min, cfg_.cutoff_max);
        linear_f32(cublas_, stream_, d_cc_in, w_.cc_enc_w, w_.cc_enc_b, d_cc_out, NN, cfg_.token_z, 132);
        apply_contact_cond_out_kernel<<<(tot_z + 255) / 256, 256, 0, stream_>>>(
            d_z_init, d_cc_out, d_cc, w_.cc_unspec, w_.cc_unsel, N, cfg_.token_z);
    }

    // 4. Precompute pair_mask, TokenDistance a_ij, and MSA m_init
    std::vector<float> h_pair_mask(NN);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            h_pair_mask[static_cast<size_t>(i) * N + j] = in.token_pad_mask[i] * in.token_pad_mask[j];
    float* d_pair_mask = d_pair_mask_;
    CUDA_CHECK(cudaMemcpyAsync(d_pair_mask, h_pair_mask.data(), NN * sizeof(float), cudaMemcpyHostToDevice, stream_));

    float* d_td_a_ij = scratch_.alloc<float>(static_cast<size_t>(NN) * cfg_.token_distance_dim);
    {
        ArenaScope ts(scratch_);
        float* d_bb4 = scratch_.alloc<float>(static_cast<size_t>(N) * 12);
        float* d_cc = scratch_.alloc<float>(static_cast<size_t>(N) * 3);
        float* d_td_m = scratch_.alloc<float>(NN);
        float* d_dte_in = scratch_.alloc<float>(static_cast<size_t>(4) * NN * 161);
        float* d_dte_out = scratch_.alloc<float>(static_cast<size_t>(4) * NN * 128);

        CUDA_CHECK(cudaMemcpyAsync(d_bb4, in.bb4_coords.data(), static_cast<size_t>(N) * 12 * sizeof(float), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_cc, in.center_coords.data(), static_cast<size_t>(N) * 3 * sizeof(float), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_td_m, in.token_distance_mask.data(), NN * sizeof(float), cudaMemcpyHostToDevice, stream_));

        float gstep = 2.0f / 31.0f;
        float gcoeff = -0.5f / (gstep * gstep);
        size_t tot_4nn = static_cast<size_t>(4) * NN;
        build_dist_tok_enc_in_kernel<<<(tot_4nn + 255) / 256, 256, 0, stream_>>>(
            d_bb4, d_rel_pos_, w_.td_gauss_offset, d_dte_in, N, gcoeff);
        if (fast_mode_) {
            run_transition_bf16(cublas_, stream_, d_dte_in, w_.td_dist_trans, shadow_, d_dte_out,
                                static_cast<int>(tot_4nn), 161, 128, 128, scratch_);
        } else {
            run_transition_f32(cublas_, stream_, d_dte_in, w_.td_dist_trans, d_dte_out,
                               static_cast<int>(tot_4nn), 161, 128, 128, scratch_);
        }
        float* d_td_550 = scratch_.alloc<float>(NN * 550);
        assemble_td_a_in_kernel<<<(NN + 255) / 256, 256, 0, stream_>>>(d_cc, d_dte_out, d_td_m, d_td_550, N);
        if (fast_mode_) {
            linear_f32in_bf16tc_f32out(cublas_, stream_, d_td_550, shadow_.map(w_.td_a_proj_w), nullptr,
                                       d_td_a_ij, static_cast<int>(NN), cfg_.token_distance_dim, 550, scratch_);
        } else {
            linear_f32(cublas_, stream_, d_td_550, w_.td_a_proj_w, nullptr, d_td_a_ij, static_cast<int>(NN), cfg_.token_distance_dim, 550);
        }
    }

    float* d_m_init = scratch_.alloc<float>(static_cast<size_t>(S_msa) * N * cfg_.msa_s);
    float* d_msa_mask = scratch_.alloc<float>(static_cast<size_t>(S_msa) * N);
    {
        ArenaScope ms(scratch_);
        float* d_mf = scratch_.alloc<float>(static_cast<size_t>(S_msa) * N * 36);
        float* d_sp = scratch_.alloc<float>(static_cast<size_t>(N) * cfg_.msa_s);
        CUDA_CHECK(cudaMemcpyAsync(d_mf, in.msa_feat.data(), static_cast<size_t>(S_msa) * N * 36 * sizeof(float), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_msa_mask, in.msa_mask.data(), static_cast<size_t>(S_msa) * N * sizeof(float), cudaMemcpyHostToDevice, stream_));
        linear_f32(cublas_, stream_, d_mf, w_.msa_proj_w, nullptr, d_m_init, S_msa * N, cfg_.msa_s, 36);
        linear_f32(cublas_, stream_, d_s_inputs_, w_.msa_s_proj_w, nullptr, d_sp, N, cfg_.msa_s, cfg_.token_s);
        size_t tot_m = static_cast<size_t>(S_msa) * N * cfg_.msa_s;
        broadcast_add_s_to_msa_kernel<<<(tot_m + 255) / 256, 256, 0, stream_>>>(d_m_init, d_sp, S_msa, N, cfg_.msa_s);
    }

    if (dbg) {
        dbg->s_inputs.resize(static_cast<size_t>(N) * cfg_.token_s);
        dbg->rel_pos.resize(static_cast<size_t>(NN) * cfg_.token_z);
        dbg->z_init.resize(static_cast<size_t>(NN) * cfg_.token_z);
        dbg->td_a_ij.resize(static_cast<size_t>(NN) * cfg_.token_distance_dim);
        CUDA_CHECK(cudaMemcpyAsync(dbg->s_inputs.data(), d_s_inputs_, dbg->s_inputs.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(dbg->rel_pos.data(), d_rel_pos_, dbg->rel_pos.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(dbg->z_init.data(), d_z_init, dbg->z_init.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(dbg->td_a_ij.data(), d_td_a_ij, dbg->td_a_ij.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    }

    // 5. Recycling Trunk
    CUDA_CHECK(cudaMemsetAsync(d_s_trunk_, 0, static_cast<size_t>(N) * cfg_.token_s * sizeof(float), stream_));
    CUDA_CHECK(cudaMemsetAsync(d_z_trunk_, 0, static_cast<size_t>(NN) * cfg_.token_z * sizeof(float), stream_));

    for (int rec = 0; rec <= recycling_steps; ++rec) {
        {
            ArenaScope rs(scratch_);
            if (fast_mode_) {
                __hip_bfloat16* d_sn = scratch_.alloc<__hip_bfloat16>(static_cast<size_t>(N) * cfg_.token_s);
                __hip_bfloat16* d_zn = scratch_.alloc<__hip_bfloat16>(static_cast<size_t>(NN) * cfg_.token_z);
                launch_layernorm_to_bf16(d_s_trunk_, w_.s_norm_w, w_.s_norm_b, d_sn, N, cfg_.token_s, kBoltzLnEps, stream_);
                launch_layernorm_to_bf16(d_z_trunk_, w_.z_norm_w, w_.z_norm_b, d_zn, static_cast<int>(NN), cfg_.token_z, kBoltzLnEps, stream_);
                CUDA_CHECK(cudaMemcpyAsync(d_s_trunk_, d_s_init, static_cast<size_t>(N) * cfg_.token_s * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
                CUDA_CHECK(cudaMemcpyAsync(d_z_trunk_, d_z_init, static_cast<size_t>(NN) * cfg_.token_z * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
                linear_bf16_f32out(cublas_, stream_, d_sn, shadow_.map(w_.s_recycle_w), nullptr, d_s_trunk_, N, cfg_.token_s, cfg_.token_s, /*beta=*/1.0f);
                linear_bf16_f32out(cublas_, stream_, d_zn, shadow_.map(w_.z_recycle_w), nullptr, d_z_trunk_, static_cast<int>(NN), cfg_.token_z, cfg_.token_z, /*beta=*/1.0f);
            } else {
                float* d_sn = scratch_.alloc<float>(static_cast<size_t>(N) * cfg_.token_s);
                float* d_zn = scratch_.alloc<float>(static_cast<size_t>(NN) * cfg_.token_z);
                launch_layernorm_f32(d_s_trunk_, w_.s_norm_w, w_.s_norm_b, d_sn, N, cfg_.token_s, stream_);
                launch_layernorm_f32(d_z_trunk_, w_.z_norm_w, w_.z_norm_b, d_zn, static_cast<int>(NN), cfg_.token_z, stream_);
                CUDA_CHECK(cudaMemcpyAsync(d_s_trunk_, d_s_init, static_cast<size_t>(N) * cfg_.token_s * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
                CUDA_CHECK(cudaMemcpyAsync(d_z_trunk_, d_z_init, static_cast<size_t>(NN) * cfg_.token_z * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
                linear_f32(cublas_, stream_, d_sn, w_.s_recycle_w, nullptr, d_s_trunk_, N, cfg_.token_s, cfg_.token_s, /*beta=*/1.0f);
                linear_f32(cublas_, stream_, d_zn, w_.z_recycle_w, nullptr, d_z_trunk_, static_cast<int>(NN), cfg_.token_z, cfg_.token_z, /*beta=*/1.0f);
            }
        }

        // TokenDistanceModule
        {
            ArenaScope ts(scratch_);
            int C_td = cfg_.token_distance_dim;
            float* v_in = scratch_.alloc<float>(static_cast<size_t>(NN) * C_td);
            float* v_pf = scratch_.alloc<float>(static_cast<size_t>(NN) * C_td);
            CUDA_CHECK(cudaMemcpyAsync(v_in, d_td_a_ij, static_cast<size_t>(NN) * C_td * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
            if (fast_mode_) {
                __hip_bfloat16* z_ln = scratch_.alloc<__hip_bfloat16>(static_cast<size_t>(NN) * cfg_.token_z);
                launch_layernorm_to_bf16(d_z_trunk_, w_.td_z_norm_w, w_.td_z_norm_b, z_ln, static_cast<int>(NN), cfg_.token_z, kBoltzLnEps, stream_);
                linear_bf16_f32out(cublas_, stream_, z_ln, shadow_.map(w_.td_z_proj_w), nullptr, v_in, static_cast<int>(NN), C_td, cfg_.token_z, /*beta=*/1.0f);
            } else {
                float* z_ln = scratch_.alloc<float>(static_cast<size_t>(NN) * cfg_.token_z);
                launch_layernorm_f32(d_z_trunk_, w_.td_z_norm_w, w_.td_z_norm_b, z_ln, static_cast<int>(NN), cfg_.token_z, stream_);
                linear_f32(cublas_, stream_, z_ln, w_.td_z_proj_w, nullptr, v_in, static_cast<int>(NN), C_td, cfg_.token_z, /*beta=*/1.0f);
            }
            CUDA_CHECK(cudaMemcpyAsync(v_pf, v_in, static_cast<size_t>(NN) * C_td * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
            for (int l = 0; l < cfg_.token_distance_blocks; ++l) {
                if (fast_mode_) {
                    run_pairformer_noseq_layer_bf16(cublas_, stream_, v_pf, d_pair_mask, w_.td_layers[l], shadow_,
                                                    N, C_td, cfg_.pairwise_head_width, cfg_.pairwise_num_heads, scratch_, &trimul_cache_, &attn_cache_, &trans_cache_);
                } else {
                    run_pairformer_noseq_layer_f32(cublas_, stream_, v_pf, d_pair_mask, w_.td_layers[l],
                                                   N, C_td, cfg_.pairwise_head_width, cfg_.pairwise_num_heads, scratch_);
                }
            }
            size_t tot_v = NN * C_td;
            add_inplace_kernel<<<(tot_v + 255) / 256, 256, 0, stream_>>>(v_in, v_pf, tot_v);
            if (fast_mode_) {
                __hip_bfloat16* v_bf16 = scratch_.alloc<__hip_bfloat16>(tot_v);
                launch_layernorm_relu_to_bf16(v_in, w_.td_v_norm_w, w_.td_v_norm_b, v_bf16, static_cast<int>(NN), C_td, kBoltzLnEps, stream_);
                linear_bf16_f32out(cublas_, stream_, v_bf16, shadow_.map(w_.td_u_proj_w), nullptr, d_z_trunk_, static_cast<int>(NN), cfg_.token_z, C_td, /*beta=*/1.0f);
            } else {
                launch_layernorm_f32(v_in, w_.td_v_norm_w, w_.td_v_norm_b, v_pf, static_cast<int>(NN), C_td, stream_);
                relu_inplace_f32_kernel<<<(tot_v + 255) / 256, 256, 0, stream_>>>(v_pf, tot_v);
                linear_f32(cublas_, stream_, v_pf, w_.td_u_proj_w, nullptr, d_z_trunk_, static_cast<int>(NN), cfg_.token_z, C_td, /*beta=*/1.0f);
            }
        }

        // MSAModule
        {
            ArenaScope ms(scratch_);
            int C_m = cfg_.msa_s;
            int C_z = cfg_.token_z;
            float* d_z_msa = scratch_.alloc<float>(static_cast<size_t>(NN) * C_z);
            float* d_m = scratch_.alloc<float>(static_cast<size_t>(S_msa) * N * C_m);
            CUDA_CHECK(cudaMemcpyAsync(d_z_msa, d_z_trunk_, static_cast<size_t>(NN) * C_z * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(d_m, d_m_init, static_cast<size_t>(S_msa) * N * C_m * sizeof(float), cudaMemcpyDeviceToDevice, stream_));

            for (int l = 0; l < cfg_.msa_blocks; ++l) {
                const auto& ml = w_.msa_layers[l];
                {
                    ArenaScope ps(scratch_);
                    int SN_i = S_msa * N;
                    float* m_ln = scratch_.alloc<float>(static_cast<size_t>(SN_i) * C_m);
                    float* z_ln = scratch_.alloc<float>(static_cast<size_t>(NN) * C_z);
                    float* v_m = scratch_.alloc<float>(static_cast<size_t>(SN_i) * 256);
                    float* g_m = scratch_.alloc<float>(static_cast<size_t>(SN_i) * 256);
                    float* b_z = scratch_.alloc<float>(static_cast<size_t>(NN) * 8);
                    float* w_z = scratch_.alloc<float>(static_cast<size_t>(8) * NN);
                    float* o_m = scratch_.alloc<float>(static_cast<size_t>(SN_i) * 256);

                    launch_layernorm_f32(d_m, ml.pwa_norm_m_w, ml.pwa_norm_m_b, m_ln, SN_i, C_m, stream_);
                    launch_layernorm_f32(d_z_msa, ml.pwa_norm_z_w, ml.pwa_norm_z_b, z_ln, static_cast<int>(NN), C_z, stream_);
                    linear_f32(cublas_, stream_, m_ln, ml.pwa_proj_m_w, nullptr, v_m, SN_i, 256, C_m);
                    linear_f32(cublas_, stream_, m_ln, ml.pwa_proj_g_w, nullptr, g_m, SN_i, 256, C_m);
                    linear_f32(cublas_, stream_, z_ln, ml.pwa_proj_z_w, nullptr, b_z, static_cast<int>(NN), 8, C_z);
                    pwa_softmax_kernel<<<dim3(N, 8), 1, 0, stream_>>>(b_z, d_pair_mask, w_z, N, 8);
                    pwa_weighted_sum_gate_kernel<<<dim3(SN_i, 8), 32, 0, stream_>>>(w_z, v_m, g_m, o_m, S_msa, N, 8, 32);
                    linear_f32(cublas_, stream_, o_m, ml.pwa_proj_o_w, nullptr, d_m, SN_i, C_m, 256, /*beta=*/1.0f);
                }
                if (fast_mode_) {
                    run_transition_bf16(cublas_, stream_, d_m, ml.msa_transition, shadow_, d_m, S_msa * N, C_m, C_m * 4, C_m, scratch_, /*beta_out=*/1.0f, &trans_cache_);
                } else {
                    run_transition_f32(cublas_, stream_, d_m, ml.msa_transition, d_m, S_msa * N, C_m, C_m * 4, C_m, scratch_, /*beta_out=*/1.0f);
                }
                {
                    ArenaScope os(scratch_);
                    int SN_i = S_msa * N;
                    float* m_ln = scratch_.alloc<float>(static_cast<size_t>(SN_i) * C_m);
                    float* pa = scratch_.alloc<float>(static_cast<size_t>(SN_i) * 32);
                    float* pb = scratch_.alloc<float>(static_cast<size_t>(SN_i) * 32);
                    float* z_opm = scratch_.alloc<float>(static_cast<size_t>(NN) * 1024);

                    launch_layernorm_f32(d_m, ml.opm_norm_w, ml.opm_norm_b, m_ln, SN_i, C_m, stream_);
                    linear_f32(cublas_, stream_, m_ln, ml.opm_proj_a_w, nullptr, pa, SN_i, 32, C_m);
                    linear_f32(cublas_, stream_, m_ln, ml.opm_proj_b_w, nullptr, pb, SN_i, 32, C_m);
                    size_t tot_a = static_cast<size_t>(SN_i) * 32;
                    opm_mask_mul_kernel<<<(tot_a + 255) / 256, 256, 0, stream_>>>(pa, pb, d_msa_mask, S_msa, N, 32);
                    opm_compute_kernel<<<static_cast<int>(NN), 256, 0, stream_>>>(pa, pb, d_msa_mask, z_opm, S_msa, N, 32);
                    if (fast_mode_) {
                        linear_f32in_bf16tc_f32out(cublas_, stream_, z_opm, shadow_.map(ml.opm_proj_o_w),
                                                   ml.opm_proj_o_b, d_z_msa, static_cast<int>(NN), C_z, 1024, scratch_, /*beta=*/1.0f);
                    } else {
                        linear_f32(cublas_, stream_, z_opm, ml.opm_proj_o_w, ml.opm_proj_o_b, d_z_msa, static_cast<int>(NN), C_z, 1024, /*beta=*/1.0f);
                    }
                }
                if (fast_mode_) {
                    run_pairformer_noseq_layer_bf16(cublas_, stream_, d_z_msa, d_pair_mask, ml.pairformer, shadow_,
                                                    N, C_z, cfg_.pairwise_head_width, cfg_.pairwise_num_heads, scratch_, &trimul_cache_, &attn_cache_, &trans_cache_);
                } else {
                    run_pairformer_noseq_layer_f32(cublas_, stream_, d_z_msa, d_pair_mask, ml.pairformer,
                                                   N, C_z, cfg_.pairwise_head_width, cfg_.pairwise_num_heads, scratch_);
                }
            }
            size_t tot_z = NN * C_z;
            add_inplace_kernel<<<(tot_z + 255) / 256, 256, 0, stream_>>>(d_z_trunk_, d_z_msa, tot_z);
        }

        // PairformerModule (64 blocks)
        auto run_pf64 = [&]() {
            for (int l = 0; l < cfg_.pairformer_blocks; ++l) {
                if (fast_mode_) {
                    run_pairformer_layer_bf16(cublas_, stream_, d_s_trunk_, d_z_trunk_, d_tok_mask_, d_pair_mask,
                                              w_.pf_layers[l], shadow_, N, cfg_.token_s, cfg_.token_z, cfg_.pairformer_heads,
                                              cfg_.pairwise_head_width, cfg_.pairwise_num_heads, scratch_, &trimul_cache_, &attn_cache_, &trans_cache_);
                } else {
                    run_pairformer_layer_f32(cublas_, stream_, d_s_trunk_, d_z_trunk_, d_tok_mask_, d_pair_mask,
                                             w_.pf_layers[l], N, cfg_.token_s, cfg_.token_z, cfg_.pairformer_heads,
                                             cfg_.pairwise_head_width, cfg_.pairwise_num_heads, scratch_);
                }
            }
        };

        if (fast_mode_) {
            GraphKey pkey{
                static_cast<uint64_t>(N),
                static_cast<uint64_t>(fast_mode_ ? 1 : 0),
                static_cast<uint64_t>(scratch_.used()),
                static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_s_trunk_)),
                static_cast<uint64_t>(reinterpret_cast<uintptr_t>(scratch_.base())),
                scratch_.mapping_epoch()};
            cudaGraphExec_t exec = pf_graph_pool_.get(pkey);
            if (exec) {
                CUDA_CHECK(cudaGraphLaunch(exec, stream_));
            } else if (recycling_steps == 0 || rec == 0) {
                run_pf64();
            } else {
                CUDA_CHECK(cudaStreamSynchronize(stream_));
                cudaGraph_t g = nullptr;
                StreamCaptureGuard cap(stream_);
                run_pf64();
                cap.end(&g);
                CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
                pf_graph_pool_.put(pkey, g, exec);
                CUDA_CHECK(cudaGraphLaunch(exec, stream_));
            }
        } else {
            run_pf64();
        }
    }

    if (dbg) {
        dbg->s_trunk.resize(static_cast<size_t>(N) * cfg_.token_s);
        dbg->z_trunk.resize(static_cast<size_t>(NN) * cfg_.token_z);
        CUDA_CHECK(cudaMemcpyAsync(dbg->s_trunk.data(), d_s_trunk_, dbg->s_trunk.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(dbg->z_trunk.data(), d_z_trunk_, dbg->z_trunk.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    }

    run_diffusion_conditioning_on_device(in, dbg);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

}  // namespace boltzgen
}  // namespace vprot
