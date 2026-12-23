#include "atlasfold_engine.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>
#include <vector>

namespace vprot {
namespace atlasfold {

namespace {

// ============================================================================
// Trunk & Confidence Helper Kernels
// ============================================================================

// PairwiseProdDiff: given proj[L, 2*Cz] = [s_i, s_j], compute out[L, L, 2*Cz] = [s_i - s_j, s_i * s_j]
__global__ void pairwise_prod_diff_kernel(const float* __restrict__ proj,
                                          float* __restrict__ out,
                                          int L, int Cz) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * L * Cz;
    if (idx < total) {
        int c = static_cast<int>(idx % Cz);
        size_t ij = idx / Cz;
        int i = static_cast<int>(ij / L);
        int j = static_cast<int>(ij % L);
        float si = proj[static_cast<size_t>(i) * (2 * Cz) + c];
        float sj = proj[static_cast<size_t>(j) * (2 * Cz) + Cz + c];
        float* dst = out + ij * static_cast<size_t>(2 * Cz);
        dst[c] = si - sj;
        dst[Cz + c] = si * sj;
    }
}

// Split z_init[L, 2*Cz] -> z[i, j, c] = a[i, c] + b[j, c]
__global__ void z_init_outer_kernel(const float* __restrict__ ab,
                                    float* __restrict__ z,
                                    int L, int Cz) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * L * Cz;
    if (idx < total) {
        int c = static_cast<int>(idx % Cz);
        size_t ij = idx / Cz;
        int i = static_cast<int>(ij / L);
        int j = static_cast<int>(ij % L);
        z[idx] = ab[static_cast<size_t>(i) * (2 * Cz) + c] +
                 ab[static_cast<size_t>(j) * (2 * Cz) + Cz + c];
    }
}

// TriMul exact: split gated linear_in [L, L, 2*C] into a[C, L, L] and b[C, L, L]
__global__ void trimul_split_ab_kernel(const float* __restrict__ lin_in,
                                       const float* __restrict__ g_in,
                                       float* __restrict__ a_cll,
                                       float* __restrict__ b_cll,
                                       int L, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * L * C;
    if (idx < total) {
        int c = static_cast<int>(idx % C);
        size_t ij = idx / C;
        size_t base = ij * static_cast<size_t>(2 * C);
        float va = lin_in[base + c] / (1.0f + expf(-g_in[base + c]));
        float vb = lin_in[base + C + c] / (1.0f + expf(-g_in[base + C + c]));
        a_cll[static_cast<size_t>(c) * (static_cast<size_t>(L) * L) + ij] = va;
        b_cll[static_cast<size_t>(c) * (static_cast<size_t>(L) * L) + ij] = vb;
    }
}

// Transpose [C, L, L] -> [L, L, C]
__global__ void transpose_cll_to_llc_kernel(const float* __restrict__ src,
                                            float* __restrict__ dst,
                                            int L, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * L * C;
    if (idx < total) {
        int c = static_cast<int>(idx % C);
        size_t ij = idx / C;
        dst[idx] = src[static_cast<size_t>(c) * (static_cast<size_t>(L) * L) + ij];
    }
}

// Transpose [L, L, C] -> [L, L, C] swapping i and j
__global__ void transpose_ij_llc_kernel(const float* __restrict__ src,
                                        float* __restrict__ dst,
                                        int L, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * L * C;
    if (idx < total) {
        int c = static_cast<int>(idx % C);
        size_t ij = idx / C;
        int i = static_cast<int>(ij / L);
        int j = static_cast<int>(ij % L);
        dst[(static_cast<size_t>(j) * L + i) * C + c] = src[idx];
    }
}

// Add transposed [L, L, C]: dst[i, j, c] += src[j, i, c]
__global__ void add_transposed_ij_llc_kernel(const float* __restrict__ src,
                                             float* __restrict__ dst,
                                             int L, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * L * C;
    if (idx < total) {
        int c = static_cast<int>(idx % C);
        size_t ij = idx / C;
        int i = static_cast<int>(ij / L);
        int j = static_cast<int>(ij % L);
        dst[idx] += src[(static_cast<size_t>(j) * L + i) * C + c];
    }
}

// TriAttn exact: unpack qkv [L, L, 3*C] -> q, k, v each [L, H, L, hd]
__global__ void triattn_unpack_qkv_kernel(const float* __restrict__ qkv,
                                          float* __restrict__ q_out,
                                          float* __restrict__ k_out,
                                          float* __restrict__ v_out,
                                          int L, int H, int hd) {
    int C = H * hd;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * L * C;
    if (idx < total) {
        int c = static_cast<int>(idx % C);
        size_t ij = idx / C;
        int i = static_cast<int>(ij / L);
        int j = static_cast<int>(ij % L);
        int h = c / hd;
        int d = c % hd;
        const float* row = qkv + ij * static_cast<size_t>(3 * C);
        size_t dst_off = ((static_cast<size_t>(i) * H + h) * L + j) * hd + d;
        q_out[dst_off] = row[c];
        k_out[dst_off] = row[C + c];
        v_out[dst_off] = row[2 * C + c];
    }
}

// TriAttn exact: add pair_mask (-1e9) and bias[L, L, H] to scores[L, H, L, L], then softmax along last dim
__global__ void triattn_mask_bias_softmax_kernel(float* __restrict__ scores,    // [L, H, L, L]
                                                 const float* __restrict__ bias,// [L, L, H]
                                                 const float* __restrict__ mask,// [L, L] (already transposed for ending)
                                                 int L, int H) {
    int row_idx = blockIdx.x;  // (i * H + h) * L + q
    int total_rows = L * H * L;
    if (row_idx >= total_rows) return;
    int q = row_idx % L;
    int ih = row_idx / L;
    int h = ih % H;
    int i = ih / H;
    float* sr = scores + static_cast<size_t>(row_idx) * L;
    const float* mr = mask + static_cast<size_t>(i) * L;

    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;

    float mx = -1e30f;
    for (int k = threadIdx.x; k < L; k += blockDim.x) {
        float m = (mr[k] > 0.5f) ? 0.0f : -1e9f;
        float b = bias[(static_cast<size_t>(q) * L + k) * H + h];
        float v = sr[k] + m + b;
        sr[k] = v;
        mx = fmaxf(mx, v);
    }
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffff, mx, off));
    if (lane == 0) smem[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        mx = (lane < nwarps) ? smem[lane] : -1e30f;
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffff, mx, off));
        if (lane == 0) smem[0] = mx;
    }
    __syncthreads();
    mx = smem[0];
    __syncthreads();

    float sum = 0.0f;
    for (int k = threadIdx.x; k < L; k += blockDim.x) {
        float e = expf(sr[k] - mx);
        sr[k] = e;
        sum += e;
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        sum = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
        if (lane == 0) smem[0] = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    }
    __syncthreads();
    float inv = smem[0];
    for (int k = threadIdx.x; k < L; k += blockDim.x) sr[k] *= inv;
}

// TriAttn exact: merge [L, H, L, hd] * sigmoid(g[L, L, C]) -> out[L, L, C]
__global__ void triattn_merge_gate_kernel(const float* __restrict__ ctx,
                                          const float* __restrict__ g,
                                          float* __restrict__ out,
                                          int L, int H, int hd) {
    int C = H * hd;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * L * C;
    if (idx < total) {
        int c = static_cast<int>(idx % C);
        size_t ij = idx / C;
        int i = static_cast<int>(ij / L);
        int j = static_cast<int>(ij % L);
        int h = c / hd;
        int d = c % hd;
        float v = ctx[((static_cast<size_t>(i) * H + h) * L + j) * hd + d];
        float sg = 1.0f / (1.0f + expf(-g[idx]));
        out[idx] = v * sg;
    }
}

// SelfAttention unpack [L, H*hd] -> [H, L, hd]
__global__ void split_heads_lhd_to_hld_kernel(const float* __restrict__ src,
                                              float* __restrict__ dst,
                                              int L, int H, int hd) {
    int C = H * hd;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * C;
    if (idx < total) {
        int l = static_cast<int>(idx / C);
        int c = static_cast<int>(idx % C);
        int h = c / hd;
        int d = c % hd;
        dst[(static_cast<size_t>(h) * L + l) * hd + d] = src[idx];
    }
}

// SelfAttention mask + bias[L, L, H] + softmax on scores[H, L, L]
__global__ void self_attn_mask_bias_softmax_kernel(float* __restrict__ scores,    // [H, L, L]
                                                   const float* __restrict__ bias,// [L, L, H]
                                                   const float* __restrict__ mask,// [L]
                                                   int L, int H) {
    int row_idx = blockIdx.x;  // h * L + q
    if (row_idx >= H * L) return;
    int h = row_idx / L;
    int q = row_idx % L;
    float* sr = scores + static_cast<size_t>(row_idx) * L;

    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;

    float mx = -1e30f;
    for (int k = threadIdx.x; k < L; k += blockDim.x) {
        float m = (mask[k] > 0.5f) ? 0.0f : -1e9f;
        float b = bias[(static_cast<size_t>(q) * L + k) * H + h];
        float v = sr[k] + m + b;
        sr[k] = v;
        mx = fmaxf(mx, v);
    }
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffff, mx, off));
    if (lane == 0) smem[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        mx = (lane < nwarps) ? smem[lane] : -1e30f;
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffff, mx, off));
        if (lane == 0) smem[0] = mx;
    }
    __syncthreads();
    mx = smem[0];
    __syncthreads();

    float sum = 0.0f;
    for (int k = threadIdx.x; k < L; k += blockDim.x) {
        float e = expf(sr[k] - mx);
        sr[k] = e;
        sum += e;
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        sum = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
        if (lane == 0) smem[0] = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    }
    __syncthreads();
    float inv = smem[0];
    for (int k = threadIdx.x; k < L; k += blockDim.x) sr[k] *= inv;
}

// Merge [H, L, hd] * sigmoid(g[L, C]) -> out[L, C]
__global__ void merge_heads_gate_kernel(const float* __restrict__ ctx,
                                        const float* __restrict__ g,
                                        float* __restrict__ out,
                                        int L, int H, int hd) {
    int C = H * hd;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * C;
    if (idx < total) {
        int l = static_cast<int>(idx / C);
        int c = static_cast<int>(idx % C);
        int h = c / hd;
        int d = c % hd;
        float v = ctx[(static_cast<size_t>(h) * L + l) * hd + d];
        float sg = 1.0f / (1.0f + expf(-g[idx]));
        out[idx] = v * sg;
    }
}

// Distogram symmetrize: out[i, j, b] = in[i, j, b] + in[j, i, b]
__global__ void symmetrize_pair_kernel(const float* __restrict__ in,
                                       float* __restrict__ out,
                                       int L, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * L * C;
    if (idx < total) {
        int c = static_cast<int>(idx % C);
        size_t ij = idx / C;
        int i = static_cast<int>(ij / L);
        int j = static_cast<int>(ij % L);
        out[idx] = in[idx] + in[(static_cast<size_t>(j) * L + i) * C + c];
    }
}

// ConfidenceHead Cbeta distogram (39 bins, boundaries = linspace(3.25, 50.75, 38))
__global__ void confidence_cbeta_distogram_kernel(const float* __restrict__ coords,      // [L, 14, 3]
                                                  const int32_t* __restrict__ cbeta_idx, // [L]
                                                  float* __restrict__ distogram,         // [L, L, 39]
                                                  int L) {
    size_t ij = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * L;
    if (ij >= total) return;
    int i = static_cast<int>(ij / L);
    int j = static_cast<int>(ij % L);
    int bi = cbeta_idx[i];
    int bj = cbeta_idx[j];
    const float* pi = coords + (static_cast<size_t>(i) * 14 + bi) * 3;
    const float* pj = coords + (static_cast<size_t>(j) * 14 + bj) * 3;
    float dx = pi[0] - pj[0];
    float dy = pi[1] - pj[1];
    float dz = pi[2] - pj[2];
    float d = sqrtf(dx * dx + dy * dy + dz * dz);

    // boundaries = linspace(3.25, 50.75, 38): step = (50.75 - 3.25) / 37
    int bin = 0;
    const float step = (50.75f - 3.25f) / 37.0f;
    for (int k = 0; k < 38; ++k) {
        float bnd = 3.25f + static_cast<float>(k) * step;
        if (d > bnd) ++bin;
    }
    float* out = distogram + ij * 39;
    for (int k = 0; k < 39; ++k) out[k] = (k == bin) ? 1.0f : 0.0f;
}

// Template pair feature builder for one template t: [L, L, 86]
// [f_distogram(39), b_pseudo_beta_mask(1), f_unit_vector(3), b_backbone_frame_mask(1), aa_i(21), aa_j(21)]
__global__ void template_pair_features_kernel(const float* __restrict__ t_aatype,   // [L, 21]
                                              const float* __restrict__ t_pb,       // [L, 3]
                                              const float* __restrict__ t_pb_mask,  // [L]
                                              const float* __restrict__ t_bb,       // [L, 3, 3] (N, CA, C)
                                              const float* __restrict__ t_bb_mask,  // [L]
                                              const float* __restrict__ pair_mask,  // [L, L]
                                              const int32_t* __restrict__ asym_id,  // [L]
                                              float* __restrict__ out,              // [L, L, 86]
                                              int L) {
    size_t ij = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * L;
    if (ij >= total) return;
    int i = static_cast<int>(ij / L);
    int j = static_cast<int>(ij % L);

    float* dst = out + ij * 86;
    bool same_chain = (asym_id[i] == asym_id[j]) && (pair_mask[ij] > 0.5f);
    float sc_f = same_chain ? 1.0f : 0.0f;

    // 1. Distogram (39 bins: lower_breaks = linspace(3.25, 50.75, 39)^2, upper = [lower[1:], 1e8])
    bool pb_valid = (t_pb_mask[i] > 0.5f) && (t_pb_mask[j] > 0.5f);
    float pbm = (pb_valid && same_chain) ? 1.0f : 0.0f;
    float dx = t_pb[j * 3 + 0] - t_pb[i * 3 + 0];
    float dy = t_pb[j * 3 + 1] - t_pb[i * 3 + 1];
    float dz = t_pb[j * 3 + 2] - t_pb[i * 3 + 2];
    float dist2 = dx * dx + dy * dy + dz * dz;
    const float step = (50.75f - 3.25f) / 38.0f;
    for (int k = 0; k < 39; ++k) {
        float lb = 3.25f + static_cast<float>(k) * step;
        float lb2 = lb * lb;
        float ub2 = (k + 1 < 39) ? ((3.25f + static_cast<float>(k + 1) * step) *
                                    (3.25f + static_cast<float>(k + 1) * step))
                                 : 1e8f;
        float v = (pbm > 0.5f && dist2 > lb2 && dist2 < ub2) ? 1.0f : 0.0f;
        dst[k] = v;
    }
    dst[39] = pbm;

    // 2. Local-frame unit vector (3) + backbone_frame_mask (1)
    bool bb_valid = (t_bb_mask[i] > 0.5f) && (t_bb_mask[j] > 0.5f);
    float bbm = (bb_valid && same_chain) ? 1.0f : 0.0f;
    if (bbm > 0.5f) {
        const float* n_i = t_bb + (static_cast<size_t>(i) * 3 + 0) * 3;
        const float* ca_i = t_bb + (static_cast<size_t>(i) * 3 + 1) * 3;
        const float* c_i = t_bb + (static_cast<size_t>(i) * 3 + 2) * 3;
        const float* ca_j = t_bb + (static_cast<size_t>(j) * 3 + 1) * 3;
        const float eps2 = 1e-12f;

        auto norm3 = [&](float x, float y, float z, float& ox, float& oy, float& oz) {
            float n2 = fmaxf(x * x + y * y + z * z, eps2);
            float inv = rsqrtf(n2);
            ox = x * inv; oy = y * inv; oz = z * inv;
        };
        float e0x, e0y, e0z;
        norm3(n_i[0] - ca_i[0], n_i[1] - ca_i[1], n_i[2] - ca_i[2], e0x, e0y, e0z);
        float v1x = c_i[0] - ca_i[0], v1y = c_i[1] - ca_i[1], v1z = c_i[2] - ca_i[2];
        float dot01 = v1x * e0x + v1y * e0y + v1z * e0z;
        float e1x, e1y, e1z;
        norm3(v1x - dot01 * e0x, v1y - dot01 * e0y, v1z - dot01 * e0z, e1x, e1y, e1z);
        float e2x = e0y * e1z - e0z * e1y;
        float e2y = e0z * e1x - e0x * e1z;
        float e2z = e0x * e1y - e0y * e1x;

        float cvx = ca_j[0] - ca_i[0];
        float cvy = ca_j[1] - ca_i[1];
        float cvz = ca_j[2] - ca_i[2];
        float lx = e0x * cvx + e0y * cvy + e0z * cvz;
        float ly = e1x * cvx + e1y * cvy + e1z * cvz;
        float lz = e2x * cvx + e2y * cvy + e2z * cvz;
        float ux, uy, uz;
        norm3(lx, ly, lz, ux, uy, uz);
        dst[40] = ux * sc_f;
        dst[41] = uy * sc_f;
        dst[42] = uz * sc_f;
    } else {
        dst[40] = 0.0f;
        dst[41] = 0.0f;
        dst[42] = 0.0f;
    }
    dst[43] = bbm;

    // 3. restype_i (21) and restype_j (21)
    const float* aai = t_aatype + static_cast<size_t>(i) * 21;
    const float* aaj = t_aatype + static_cast<size_t>(j) * 21;
    for (int k = 0; k < 21; ++k) dst[44 + k] = aai[k];
    for (int k = 0; k < 21; ++k) dst[65 + k] = aaj[k];
}

// Helper: exact FP32 / BF16 TriMul resadd (used in --exact and fallback)
void run_trimul_unfused(cublasHandle_t cublas, cudaStream_t stream,
                        float* d_z, const float* d_pair_mask,
                        const TriMulWeights& w, int L, int C, bool outgoing,
                        bool fast_mode, const BF16Shadow& shadow,
                        DeviceArena& scratch) {
    ArenaScope sc(scratch);
    const int LL = L * L;
    float* z_ln = scratch.alloc<float>(static_cast<size_t>(LL) * C);
    launch_layernorm_f32(d_z, w.ln_in_w, w.ln_in_b, z_ln, LL, C, 1e-5f, stream);
    launch_mask_rows_inplace(z_ln, d_pair_mask, LL, C, stream);

    float* lin_in = scratch.alloc<float>(static_cast<size_t>(LL) * 2 * C);
    float* g_in = scratch.alloc<float>(static_cast<size_t>(LL) * 2 * C);
    float* g_out = scratch.alloc<float>(static_cast<size_t>(LL) * C);
    linear_f32(cublas, stream, z_ln, w.linear_in_w, nullptr, lin_in, LL, 2 * C, C, fast_mode, shadow, scratch);
    linear_f32(cublas, stream, z_ln, w.linear_g_in_w, nullptr, g_in, LL, 2 * C, C, fast_mode, shadow, scratch);
    linear_f32(cublas, stream, z_ln, w.linear_g_out_w, nullptr, g_out, LL, C, C, fast_mode, shadow, scratch);

    float* a_cll = scratch.alloc<float>(static_cast<size_t>(C) * LL);
    float* b_cll = scratch.alloc<float>(static_cast<size_t>(C) * LL);
    float* out_cll = scratch.alloc<float>(static_cast<size_t>(C) * LL);
    size_t tot = static_cast<size_t>(LL) * C;
    trimul_split_ab_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(lin_in, g_in, a_cll, b_cll, L, C);

    float alpha1 = 1.0f, beta0 = 0.0f;
    // Outgoing: z[c, i, j] = sum_k a[c, i, k] * b[c, j, k] = A @ B^T
    //   Row-major C = A @ B^T => col-major C^T = B_cm^T @ A_cm (OP_T, OP_N)
    // Incoming: z[c, i, j] = sum_k a[c, k, i] * b[c, k, j] = A^T @ B
    //   Row-major C = A^T @ B => col-major C^T = B_cm @ A_cm^T (OP_N, OP_T)
    cublasOperation_t op_b = outgoing ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t op_a = outgoing ? CUBLAS_OP_N : CUBLAS_OP_T;
    CUBLAS_CHECK(cublasSgemmStridedBatched(
        cublas, op_b, op_a,
        L, L, L, &alpha1,
        b_cll, L, static_cast<long long>(LL),
        a_cll, L, static_cast<long long>(LL),
        &beta0,
        out_cll, L, static_cast<long long>(LL),
        C));

    transpose_cll_to_llc_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(out_cll, z_ln, L, C);
    launch_layernorm_f32(z_ln, w.ln_out_w, w.ln_out_b, z_ln, LL, C, 1e-5f, stream);
    float* proj = scratch.alloc<float>(tot);
    linear_f32(cublas, stream, z_ln, w.linear_out_w, nullptr, proj, LL, C, C, fast_mode, shadow, scratch);
    launch_sigmoid_mul_resadd(d_z, g_out, proj, tot, stream);
}

// Helper: exact FP32 / fallback TriAttn resadd (used in --exact and hd=16 TemplateModule)
void run_triattn_unfused(cublasHandle_t cublas, cudaStream_t stream,
                         float* d_z, const float* d_pair_mask,
                         const TriAttnWeights& w, int L, int C, int H, bool starting,
                         bool fast_mode, const BF16Shadow& shadow,
                         DeviceArena& scratch) {
    ArenaScope sc(scratch);
    const int LL = L * L;
    const int hd = C / H;
    const size_t tot = static_cast<size_t>(LL) * C;

    float* z_in = scratch.alloc<float>(tot);
    const float* mask_in = d_pair_mask;
    if (starting) {
        launch_layernorm_f32(d_z, w.ln_w, w.ln_b, z_in, LL, C, 1e-5f, stream);
    } else {
        float* z_t = scratch.alloc<float>(tot);
        transpose_ij_llc_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(d_z, z_t, L, C);
        launch_layernorm_f32(z_t, w.ln_w, w.ln_b, z_in, LL, C, 1e-5f, stream);
        // Transpose pair_mask (symmetric for seq_mask[i]*seq_mask[j], but transpose anyway for generality)
        float* m_t = scratch.alloc<float>(LL);
        transpose_ij_llc_kernel<<<(LL + 255) / 256, 256, 0, stream>>>(d_pair_mask, m_t, L, 1);
        mask_in = m_t;
    }

    float* qkv = scratch.alloc<float>(tot * 3);
    float* bias = scratch.alloc<float>(static_cast<size_t>(LL) * H);
    float* g = scratch.alloc<float>(tot);
    linear_f32(cublas, stream, z_in, w.linear_qkv_w, nullptr, qkv, LL, 3 * C, C, fast_mode, shadow, scratch);
    linear_f32(cublas, stream, z_in, w.linear_bias_w, nullptr, bias, LL, H, C, fast_mode, shadow, scratch);
    linear_f32(cublas, stream, z_in, w.linear_g_w, nullptr, g, LL, C, C, fast_mode, shadow, scratch);

    float* q_buf = scratch.alloc<float>(tot);
    float* k_buf = scratch.alloc<float>(tot);
    float* v_buf = scratch.alloc<float>(tot);
    triattn_unpack_qkv_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(qkv, q_buf, k_buf, v_buf, L, H, hd);

    float* scores = scratch.alloc<float>(static_cast<size_t>(L) * H * LL);
    float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    float beta0 = 0.0f;
    CUBLAS_CHECK(cublasSgemmStridedBatched(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        L, L, hd, &scale,
        k_buf, hd, static_cast<long long>(L) * hd,
        q_buf, hd, static_cast<long long>(L) * hd,
        &beta0,
        scores, L, static_cast<long long>(LL),
        L * H));

    int threads = (L <= 64) ? 64 : ((L <= 128) ? 128 : 256);
    triattn_mask_bias_softmax_kernel<<<L * H * L, threads, 0, stream>>>(scores, bias, mask_in, L, H);

    float* ctx = scratch.alloc<float>(tot);
    float alpha1 = 1.0f;
    CUBLAS_CHECK(cublasSgemmStridedBatched(
        cublas, CUBLAS_OP_N, CUBLAS_OP_N,
        hd, L, L, &alpha1,
        v_buf, hd, static_cast<long long>(L) * hd,
        scores, L, static_cast<long long>(LL),
        &beta0,
        ctx, hd, static_cast<long long>(L) * hd,
        L * H));

    triattn_merge_gate_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(ctx, g, z_in, L, H, hd);
    if (starting) {
        linear_f32(cublas, stream, z_in, w.linear_out_w, nullptr, d_z,
                   LL, C, C, fast_mode, shadow, scratch, /*beta=*/1.0f);
    } else {
        float* out_t = scratch.alloc<float>(tot);
        linear_f32(cublas, stream, z_in, w.linear_out_w, nullptr, out_t,
                   LL, C, C, fast_mode, shadow, scratch, /*beta=*/0.0f);
        add_transposed_ij_llc_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(out_t, d_z, L, C);
    }
}

// Helper: exact FP32 / BF16 Transition resadd
void run_transition_unfused(cublasHandle_t cublas, cudaStream_t stream,
                            float* d_x, const TransitionWeights& w, int rows,
                            bool fast_mode, const BF16Shadow& shadow,
                            DeviceArena& scratch) {
    ArenaScope sc(scratch);
    float* x_ln = scratch.alloc<float>(static_cast<size_t>(rows) * w.C);
    float* h2 = scratch.alloc<float>(static_cast<size_t>(rows) * 2 * w.I);
    float* h = scratch.alloc<float>(static_cast<size_t>(rows) * w.I);
    launch_layernorm_f32(d_x, w.ln_w, w.ln_b, x_ln, rows, w.C, 1e-5f, stream);
    linear_f32(cublas, stream, x_ln, w.w1, nullptr, h2, rows, 2 * w.I, w.C, fast_mode, shadow, scratch);
    launch_swiglu_f32(h2, h, rows, w.I, stream);
    linear_f32(cublas, stream, h, w.w2, nullptr, d_x, rows, w.C, w.I, fast_mode, shadow, scratch, /*beta=*/1.0f);
}

}  // namespace

// ============================================================================
// AtlasFoldEngine Lifecycle & PairBlock / Trunk / Confidence Implementations
// ============================================================================

AtlasFoldEngine::AtlasFoldEngine() {
    CUDA_CHECK(cudaStreamCreate(&stream_));
    CUBLAS_CHECK(cublasCreate(&cublas_));
    CUBLAS_CHECK(cublasSetStream(cublas_, stream_));
    CUDA_CHECK(cudaMalloc(&d_cublas_ws_, kCublasWsBytes));
    CUBLAS_CHECK(cublasSetWorkspace(cublas_, d_cublas_ws_, kCublasWsBytes));
}

AtlasFoldEngine::~AtlasFoldEngine() {
    graph_pool_.clear();
    arena_.release();
    weights_.release();
    if (d_cublas_ws_) {
        cudaFree(d_cublas_ws_);
        d_cublas_ws_ = nullptr;
    }
    if (cublas_) {
        cublasDestroy(cublas_);
        cublas_ = nullptr;
    }
    if (stream_) {
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
}

void AtlasFoldEngine::load_weights(const std::string& lm_cudw_path,
                                   const std::string& fold_cudw_path,
                                   bool fast_mode) {
    graph_pool_.clear();
    arena_.trim_physical(0);
    fast_mode_ = fast_mode;
    if (fast_mode_) {
        CUBLAS_CHECK(cublasSetMathMode(cublas_, CUBLAS_DEFAULT_MATH));
    } else {
        CUBLAS_CHECK(cublasSetMathMode(cublas_, CUBLAS_PEDANTIC_MATH));
    }
    weights_.load(lm_cudw_path, fold_cudw_path, fast_mode_, stream_);
    arena_.reserve(128ULL << 20);
    last_arena_epoch_ = arena_.mapping_epoch();
    loaded_ = true;
}

void AtlasFoldEngine::check_graph_epoch() {
    uint64_t cur = arena_.mapping_epoch();
    if (cur != last_arena_epoch_) {
        graph_pool_.clear();
        last_arena_epoch_ = cur;
    }
}

size_t AtlasFoldEngine::trim_scratch(size_t keep_bytes) {
    size_t reclaimed = arena_.trim_physical(keep_bytes);
    check_graph_epoch();
    return reclaimed;
}

void AtlasFoldEngine::ensure_scratch_for_length(int L_pad, int lm_S, int N_chunk) {
    size_t L = static_cast<size_t>(L_pad);
    size_t S = static_cast<size_t>(lm_S);
    size_t N = static_cast<size_t>(std::max(1, N_chunk));
    size_t est = 0;
    // LM working set + 113 MiB BF16->FP32 cast buffer in exact mode
    est += S * S * 128 * sizeof(float) + S * S * 36 * 2 * sizeof(float) + (160ULL << 20);
    // Trunk + Diffusion working set
    est += L * L * 128 * 12 * sizeof(float);
    est += N * L * 14 * 96 * 8 * sizeof(float);
    est += (64ULL << 20);
    arena_.reserve(est);
    check_graph_epoch();
}

void AtlasFoldEngine::run_pair_block_gpu(const PairBlockWeights& bw,
                                         float* d_s,
                                         float* d_z,
                                         const float* d_seq_mask,
                                         const float* d_pair_mask,
                                         int L) {
    ArenaScope sc(arena_);
    const int LL = L * L;
    const int Cz = bw.c_z;
    const int Cs = bw.c_s;

    // Step 1: Single-to-Pair (PairwiseProdDiff, LMStack only)
    if (bw.has_single_to_pair && d_s != nullptr) {
        ArenaScope s1(arena_);
        float* s_ln = arena_.alloc<float>(static_cast<size_t>(L) * Cs);
        float* s_proj = arena_.alloc<float>(static_cast<size_t>(L) * 2 * Cz);
        float* pd = arena_.alloc<float>(static_cast<size_t>(LL) * 2 * Cz);
        launch_layernorm_f32(d_s, bw.s2p.ln_w, bw.s2p.ln_b, s_ln, L, Cs, 1e-5f, stream_);
        linear_f32(cublas_, stream_, s_ln, bw.s2p.linear_in_w, bw.s2p.linear_in_b,
                   s_proj, L, 2 * Cz, Cs, fast_mode_, weights_.fold_shadow, arena_);
        size_t tot = static_cast<size_t>(LL) * Cz;
        pairwise_prod_diff_kernel<<<(tot + 255) / 256, 256, 0, stream_>>>(s_proj, pd, L, Cz);
        linear_f32(cublas_, stream_, pd, bw.s2p.linear_out_w, nullptr,
                   d_z, LL, Cz, 2 * Cz, fast_mode_, weights_.fold_shadow, arena_, /*beta=*/1.0f);
    }

    // Step 2: Pair-to-Pair (TriMulOut -> TriMulIn -> TriAttnStart -> TriAttnEnd -> TransitionZ -> mask)
    if (fast_mode_) {
        if (const auto* pw = weights_.trimul_cache.find(bw.tri_mul_out.linear_in_w)) {
            launch_fused_trimul_resadd(cublas_, stream_, d_z, d_pair_mask,
                                       bw.tri_mul_out.ln_in_w, bw.tri_mul_out.ln_in_b,
                                       bw.tri_mul_out.ln_out_w, bw.tri_mul_out.ln_out_b,
                                       *pw, L, /*outgoing=*/true, 1.0f, 1e-5f, arena_);
        } else {
            run_trimul_unfused(cublas_, stream_, d_z, d_pair_mask, bw.tri_mul_out, L, Cz, true,
                               fast_mode_, weights_.fold_shadow, arena_);
        }
        if (const auto* pw = weights_.trimul_cache.find(bw.tri_mul_in.linear_in_w)) {
            launch_fused_trimul_resadd(cublas_, stream_, d_z, d_pair_mask,
                                       bw.tri_mul_in.ln_in_w, bw.tri_mul_in.ln_in_b,
                                       bw.tri_mul_in.ln_out_w, bw.tri_mul_in.ln_out_b,
                                       *pw, L, /*outgoing=*/false, 1.0f, 1e-5f, arena_);
        } else {
            run_trimul_unfused(cublas_, stream_, d_z, d_pair_mask, bw.tri_mul_in, L, Cz, false,
                               fast_mode_, weights_.fold_shadow, arena_);
        }
        if (const auto* pw = weights_.attn_cache.find(bw.tri_attn_start.linear_qkv_w)) {
            launch_fused_triattn_resadd(cublas_, stream_, d_z, d_pair_mask,
                                        bw.tri_attn_start.ln_w, bw.tri_attn_start.ln_b,
                                        *pw, L, Cz, Cz / bw.num_heads_tri, bw.num_heads_tri,
                                        /*starting=*/true, 1e-5f, arena_);
        } else {
            run_triattn_unfused(cublas_, stream_, d_z, d_pair_mask, bw.tri_attn_start, L, Cz,
                                bw.num_heads_tri, true, fast_mode_, weights_.fold_shadow, arena_);
        }
        if (const auto* pw = weights_.attn_cache.find(bw.tri_attn_end.linear_qkv_w)) {
            launch_fused_triattn_resadd(cublas_, stream_, d_z, d_pair_mask,
                                        bw.tri_attn_end.ln_w, bw.tri_attn_end.ln_b,
                                        *pw, L, Cz, Cz / bw.num_heads_tri, bw.num_heads_tri,
                                        /*starting=*/false, 1e-5f, arena_);
        } else {
            run_triattn_unfused(cublas_, stream_, d_z, d_pair_mask, bw.tri_attn_end, L, Cz,
                                bw.num_heads_tri, false, fast_mode_, weights_.fold_shadow, arena_);
        }
        if (const auto* pw = weights_.trans_cache.find(bw.trans_z.w1)) {
            launch_fused_transition_resadd(stream_, d_z, bw.trans_z.ln_w, bw.trans_z.ln_b,
                                           *pw, static_cast<size_t>(LL), 1e-5f);
        } else {
            run_transition_unfused(cublas_, stream_, d_z, bw.trans_z, LL,
                                   fast_mode_, weights_.fold_shadow, arena_);
        }
    } else {
        run_trimul_unfused(cublas_, stream_, d_z, d_pair_mask, bw.tri_mul_out, L, Cz, true,
                           false, weights_.fold_shadow, arena_);
        run_trimul_unfused(cublas_, stream_, d_z, d_pair_mask, bw.tri_mul_in, L, Cz, false,
                           false, weights_.fold_shadow, arena_);
        run_triattn_unfused(cublas_, stream_, d_z, d_pair_mask, bw.tri_attn_start, L, Cz,
                            bw.num_heads_tri, true, false, weights_.fold_shadow, arena_);
        run_triattn_unfused(cublas_, stream_, d_z, d_pair_mask, bw.tri_attn_end, L, Cz,
                            bw.num_heads_tri, false, false, weights_.fold_shadow, arena_);
        run_transition_unfused(cublas_, stream_, d_z, bw.trans_z, LL,
                               false, weights_.fold_shadow, arena_);
    }
    launch_mask_rows_inplace(d_z, d_pair_mask, LL, Cz, stream_);

    // Step 3: Pair-to-Single (SelfAttention with pair bias + TransitionS + mask)
    if (bw.has_pair_to_single && d_s != nullptr) {
        ArenaScope s3(arena_);
        const int H = bw.num_heads_attn;
        const int hd = Cs / H;

        // pair_bias = linear(LN(z)) -> [L, L, H]
        float* z_ln = arena_.alloc<float>(static_cast<size_t>(LL) * Cz);
        float* pair_bias = arena_.alloc<float>(static_cast<size_t>(LL) * H);
        launch_layernorm_f32(d_z, bw.attn_s.p2s_ln_w, bw.attn_s.p2s_ln_b, z_ln, LL, Cz, 1e-5f, stream_);
        linear_f32(cublas_, stream_, z_ln, bw.attn_s.p2s_w, nullptr, pair_bias,
                   LL, H, Cz, fast_mode_, weights_.fold_shadow, arena_);

        // SelfAttention on s
        float* s_ln = arena_.alloc<float>(static_cast<size_t>(L) * Cs);
        float* q_raw = arena_.alloc<float>(static_cast<size_t>(L) * Cs);
        float* k_raw = arena_.alloc<float>(static_cast<size_t>(L) * Cs);
        float* v_raw = arena_.alloc<float>(static_cast<size_t>(L) * Cs);
        float* g_raw = arena_.alloc<float>(static_cast<size_t>(L) * Cs);
        launch_layernorm_f32(d_s, bw.attn_s.ln_a_w, bw.attn_s.ln_a_b, s_ln, L, Cs, 1e-5f, stream_);
        linear_f32(cublas_, stream_, s_ln, bw.attn_s.q_w, bw.attn_s.q_b, q_raw,
                   L, Cs, Cs, fast_mode_, weights_.fold_shadow, arena_);
        linear_f32(cublas_, stream_, s_ln, bw.attn_s.k_w, nullptr, k_raw,
                   L, Cs, Cs, fast_mode_, weights_.fold_shadow, arena_);
        linear_f32(cublas_, stream_, s_ln, bw.attn_s.v_w, nullptr, v_raw,
                   L, Cs, Cs, fast_mode_, weights_.fold_shadow, arena_);
        linear_f32(cublas_, stream_, s_ln, bw.attn_s.g_w, nullptr, g_raw,
                   L, Cs, Cs, fast_mode_, weights_.fold_shadow, arena_);

        float* q_h = arena_.alloc<float>(static_cast<size_t>(L) * Cs);
        float* k_h = arena_.alloc<float>(static_cast<size_t>(L) * Cs);
        float* v_h = arena_.alloc<float>(static_cast<size_t>(L) * Cs);
        size_t tot_s = static_cast<size_t>(L) * Cs;
        split_heads_lhd_to_hld_kernel<<<(tot_s + 255) / 256, 256, 0, stream_>>>(q_raw, q_h, L, H, hd);
        split_heads_lhd_to_hld_kernel<<<(tot_s + 255) / 256, 256, 0, stream_>>>(k_raw, k_h, L, H, hd);
        split_heads_lhd_to_hld_kernel<<<(tot_s + 255) / 256, 256, 0, stream_>>>(v_raw, v_h, L, H, hd);

        float* scores = arena_.alloc<float>(static_cast<size_t>(H) * LL);
        float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        float beta0 = 0.0f;
        CUBLAS_CHECK(cublasSgemmStridedBatched(
            cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
            L, L, hd, &scale,
            k_h, hd, static_cast<long long>(L) * hd,
            q_h, hd, static_cast<long long>(L) * hd,
            &beta0,
            scores, L, static_cast<long long>(LL),
            H));

        int threads = (L <= 64) ? 64 : ((L <= 128) ? 128 : 256);
        self_attn_mask_bias_softmax_kernel<<<H * L, threads, 0, stream_>>>(scores, pair_bias, d_seq_mask, L, H);

        float* ctx_h = arena_.alloc<float>(tot_s);
        float alpha1 = 1.0f;
        CUBLAS_CHECK(cublasSgemmStridedBatched(
            cublas_, CUBLAS_OP_N, CUBLAS_OP_N,
            hd, L, L, &alpha1,
            v_h, hd, static_cast<long long>(L) * hd,
            scores, L, static_cast<long long>(LL),
            &beta0,
            ctx_h, hd, static_cast<long long>(L) * hd,
            H));

        merge_heads_gate_kernel<<<(tot_s + 255) / 256, 256, 0, stream_>>>(ctx_h, g_raw, s_ln, L, H, hd);
        linear_f32(cublas_, stream_, s_ln, bw.attn_s.o_w, nullptr, d_s,
                   L, Cs, Cs, fast_mode_, weights_.fold_shadow, arena_, /*beta=*/1.0f);

        // Transition_s
        run_transition_unfused(cublas_, stream_, d_s, bw.trans_s, L,
                               fast_mode_, weights_.fold_shadow, arena_);
        launch_mask_rows_inplace(d_s, d_seq_mask, L, Cs, stream_);
    }
}

void AtlasFoldEngine::run_template_module_gpu(const AtlasFoldFeatures& feat,
                                              const float* d_z,
                                              const float* d_seq_mask,
                                              const float* d_pair_mask,
                                              const int32_t* d_asym_id,
                                              float* d_z_out) {
    const int L = feat.L_pad;
    const int LL = L * L;
    const int Cz = weights_.fold_cfg.channel_z;
    const int Ct = weights_.fold_cfg.channel_tmpl;  // 64

    if (!weights_.fold_cfg.has_template || feat.templates.T <= 0) {
        CUDA_CHECK(cudaMemsetAsync(d_z_out, 0, static_cast<size_t>(LL) * Cz * sizeof(float), stream_));
        return;
    }

    ArenaScope sc(arena_);
    const auto& tw = weights_.fold_w.tmpl;
    const auto& tf = feat.templates;
    const int T = tf.T;

    // Upload template tensors
    float* d_t_aa = arena_.alloc<float>(static_cast<size_t>(T) * L * 21);
    float* d_t_pb = arena_.alloc<float>(static_cast<size_t>(T) * L * 3);
    float* d_t_pbm = arena_.alloc<float>(static_cast<size_t>(T) * L);
    float* d_t_bb = arena_.alloc<float>(static_cast<size_t>(T) * L * 9);
    float* d_t_bbm = arena_.alloc<float>(static_cast<size_t>(T) * L);
    CUDA_CHECK(cudaMemcpyAsync(d_t_aa, tf.aatype.data(), static_cast<size_t>(T) * L * 21 * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_t_pb, tf.pseudo_beta.data(), static_cast<size_t>(T) * L * 3 * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_t_pbm, tf.pseudo_beta_mask.data(), static_cast<size_t>(T) * L * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_t_bb, tf.backbone_coords.data(), static_cast<size_t>(T) * L * 9 * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_t_bbm, tf.backbone_frame_mask.data(), static_cast<size_t>(T) * L * sizeof(float), cudaMemcpyHostToDevice, stream_));

    // z_proj = proj_z(z) [L, L, 64]
    float* z_ln = arena_.alloc<float>(static_cast<size_t>(LL) * Cz);
    float* z_proj = arena_.alloc<float>(static_cast<size_t>(LL) * Ct);
    launch_layernorm_f32(d_z, tw.proj_z_ln_w, tw.proj_z_ln_b, z_ln, LL, Cz, 1e-5f, stream_);
    linear_f32(cublas_, stream_, z_ln, tw.proj_z_w, nullptr, z_proj, LL, Ct, Cz,
               fast_mode_, weights_.fold_shadow, arena_);

    float* u = arena_.alloc<float>(static_cast<size_t>(LL) * Ct);
    CUDA_CHECK(cudaMemsetAsync(u, 0, static_cast<size_t>(LL) * Ct * sizeof(float), stream_));

    float* a_i = arena_.alloc<float>(static_cast<size_t>(LL) * 86);
    float* v = arena_.alloc<float>(static_cast<size_t>(LL) * Ct);
    float n_valid_t = 0.0f;

    for (int t = 0; t < T; ++t) {
        float tmask = tf.template_mask[t];
        n_valid_t += tmask;
        template_pair_features_kernel<<<(LL + 255) / 256, 256, 0, stream_>>>(
            d_t_aa + static_cast<size_t>(t) * L * 21,
            d_t_pb + static_cast<size_t>(t) * L * 3,
            d_t_pbm + static_cast<size_t>(t) * L,
            d_t_bb + static_cast<size_t>(t) * L * 9,
            d_t_bbm + static_cast<size_t>(t) * L,
            d_pair_mask, d_asym_id, a_i, L);

        CUDA_CHECK(cudaMemcpyAsync(v, z_proj, static_cast<size_t>(LL) * Ct * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream_));
        linear_f32(cublas_, stream_, a_i, tw.linear_template_w, nullptr, v,
                   LL, Ct, 86, fast_mode_, weights_.fold_shadow, arena_, /*beta=*/1.0f);

        for (size_t b = 0; b < tw.blocks.size(); ++b) {
            run_pair_block_gpu(tw.blocks[b], nullptr, v, d_seq_mask, d_pair_mask, L);
        }
        launch_layernorm_f32(v, tw.ln_out_w, tw.ln_out_b, v, LL, Ct, 1e-5f, stream_);
        if (tmask > 0.0f) {
            launch_axpy_inplace(u, v, tmask, static_cast<size_t>(LL) * Ct, stream_);
        }
    }

    float inv_n = 1.0f / std::max(n_valid_t, 1.0f);
    // Scale u by inv_n and ReLU -> linear_out(u)
    if (inv_n != 1.0f) {
        // reuse axpy? simply scale in-place via simple host-check or relu after scale
        // Note: ReLU(u * inv_n) = inv_n * ReLU(u) since inv_n > 0!
        launch_relu_inplace(u, static_cast<size_t>(LL) * Ct, stream_);
        float* u_scaled = arena_.alloc<float>(static_cast<size_t>(LL) * Ct);
        CUDA_CHECK(cudaMemsetAsync(u_scaled, 0, static_cast<size_t>(LL) * Ct * sizeof(float), stream_));
        launch_axpy_inplace(u_scaled, u, inv_n, static_cast<size_t>(LL) * Ct, stream_);
        linear_f32(cublas_, stream_, u_scaled, tw.linear_out_w, nullptr, d_z_out,
                   LL, Cz, Ct, fast_mode_, weights_.fold_shadow, arena_);
    } else {
        launch_relu_inplace(u, static_cast<size_t>(LL) * Ct, stream_);
        linear_f32(cublas_, stream_, u, tw.linear_out_w, nullptr, d_z_out,
                   LL, Cz, Ct, fast_mode_, weights_.fold_shadow, arena_);
    }
}

void AtlasFoldEngine::run_trunk_gpu(const AtlasFoldFeatures& feat,
                                    int num_recycles,
                                    float mlm_prob,
                                    uint64_t seed,
                                    const float* d_aatype,
                                    const float* d_seq_rel_pos,
                                    const float* d_seq_mask,
                                    const float* d_pair_mask,
                                    const int32_t* d_asym_id,
                                    const int32_t* d_seq_tok_idx,
                                    const int32_t* d_lm_pos,
                                    const int32_t* d_lm_seq,
                                    float* d_s_out,
                                    float* d_z_out,
                                    double* lm_ms_out,
                                    double* trunk_ms_out) {
    ArenaScope sc(arena_);
    const auto& fc = weights_.fold_cfg;
    const auto& fw = weights_.fold_w;
    const int L = feat.L_pad;
    const int LL = L * L;
    const int Cs = fc.channel_s;
    const int Cz = fc.channel_z;
    const int Clm = fc.channel_lm;

    float* d_s_prev = arena_.alloc<float>(static_cast<size_t>(L) * Cs);
    float* d_z_prev = arena_.alloc<float>(static_cast<size_t>(LL) * Cz);
    CUDA_CHECK(cudaMemsetAsync(d_s_prev, 0, static_cast<size_t>(L) * Cs * sizeof(float), stream_));
    CUDA_CHECK(cudaMemsetAsync(d_z_prev, 0, static_cast<size_t>(LL) * Cz * sizeof(float), stream_));

    // Precompute static base s_base and z_base (independent of recycle!)
    float* d_s_base = arena_.alloc<float>(static_cast<size_t>(L) * Cs);
    float* d_z_base = arena_.alloc<float>(static_cast<size_t>(LL) * Cz);
    {
        ArenaScope sb(arena_);
        linear_f32(cublas_, stream_, d_aatype, fw.s_init_w, nullptr, d_s_base,
                   L, Cs, kNumRestypes, fast_mode_, weights_.fold_shadow, arena_);
        float* z_ab = arena_.alloc<float>(static_cast<size_t>(L) * 2 * Cz);
        linear_f32(cublas_, stream_, d_aatype, fw.z_init_w, nullptr, z_ab,
                   L, 2 * Cz, kNumRestypes, fast_mode_, weights_.fold_shadow, arena_);
        size_t tot_z = static_cast<size_t>(LL) * Cz;
        z_init_outer_kernel<<<(tot_z + 255) / 256, 256, 0, stream_>>>(z_ab, d_z_base, L, Cz);
        linear_f32(cublas_, stream_, d_seq_rel_pos, fw.z_rel_pos_w, nullptr, d_z_base,
                   LL, Cz, kSeqRelPosDim, fast_mode_, weights_.fold_shadow, arena_, /*beta=*/1.0f);
    }

    float* d_s_lm = arena_.alloc<float>(static_cast<size_t>(L) * Clm);
    float* d_z_lm = arena_.alloc<float>(static_cast<size_t>(LL) * Cz);
    float* d_s_lm_proj = arena_.alloc<float>(static_cast<size_t>(L) * Cs);
    float* d_z_lm_proj = arena_.alloc<float>(static_cast<size_t>(LL) * Cz);
    int32_t* d_lm_ids = arena_.alloc<int32_t>(feat.lm_S);

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::vector<int32_t> h_ids_masked(feat.lm_S);

    double total_lm_ms = 0.0;
    double total_trunk_ms = 0.0;
    bool cached_det_lm = false;

    // Loop: range(0, num_recycles + 1) (exact match to model.py:380 & model_multimer.py:464)
    for (int r = 0; r <= num_recycles; ++r) {
        // 1. Run LM embedder (if mlm_prob <= 0, compute once and reuse identically across recycles!)
        if (!cached_det_lm) {
            auto t0 = std::chrono::steady_clock::now();
            h_ids_masked = feat.lm_input_ids;
            if (mlm_prob > 0.0f) {
                for (int i = 0; i < feat.lm_S; ++i) {
                    if (u01(rng) < mlm_prob && is_lm_aa_idx(h_ids_masked[i])) {
                        h_ids_masked[i] = kLmMaskIdx;
                    }
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(d_lm_ids, h_ids_masked.data(),
                                       feat.lm_S * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
            run_lm_embedder_gpu(feat, d_lm_ids, d_lm_pos, d_lm_seq, d_seq_tok_idx,
                                d_seq_mask, d_pair_mask, d_asym_id, d_s_lm, d_z_lm);

            // Project s_lm -> [L, Cs], z_lm -> [L, L, Cz]
            {
                ArenaScope sp(arena_);
                float* slm_ln = arena_.alloc<float>(static_cast<size_t>(L) * Clm);
                float* zlm_ln = arena_.alloc<float>(static_cast<size_t>(LL) * Cz);
                launch_layernorm_f32(d_s_lm, fw.proj_s_lm_ln_w, fw.proj_s_lm_ln_b,
                                     slm_ln, L, Clm, 1e-5f, stream_);
                linear_f32(cublas_, stream_, slm_ln, fw.proj_s_lm_w, nullptr, d_s_lm_proj,
                           L, Cs, Clm, fast_mode_, weights_.fold_shadow, arena_);
                launch_layernorm_f32(d_z_lm, fw.proj_z_lm_ln_w, fw.proj_z_lm_ln_b,
                                     zlm_ln, LL, Cz, 1e-5f, stream_);
                linear_f32(cublas_, stream_, zlm_ln, fw.proj_z_lm_w, nullptr, d_z_lm_proj,
                           LL, Cz, Cz, fast_mode_, weights_.fold_shadow, arena_);
            }
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            auto t1 = std::chrono::steady_clock::now();
            total_lm_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (mlm_prob <= 0.0f) cached_det_lm = true;
        }

        // 2. Trunk recycle body: s = s_base + recycle_s(s_prev) + s_lm_proj, z = z_base + recycle_z(z_prev) + z_lm_proj [+ template] -> main_stack
        auto t2 = std::chrono::steady_clock::now();

        auto launch_recycle_body = [&]() {
            ArenaScope rb(arena_);
            CUDA_CHECK(cudaMemcpyAsync(d_s_out, d_s_base, static_cast<size_t>(L) * Cs * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(d_z_out, d_z_base, static_cast<size_t>(LL) * Cz * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream_));
            {
                ArenaScope rc(arena_);
                float* sp_ln = arena_.alloc<float>(static_cast<size_t>(L) * Cs);
                float* zp_ln = arena_.alloc<float>(static_cast<size_t>(LL) * Cz);
                launch_layernorm_f32(d_s_prev, fw.recycle_s_ln_w, fw.recycle_s_ln_b,
                                     sp_ln, L, Cs, 1e-5f, stream_);
                linear_f32(cublas_, stream_, sp_ln, fw.recycle_s_w, nullptr, d_s_out,
                           L, Cs, Cs, fast_mode_, weights_.fold_shadow, arena_, /*beta=*/1.0f);
                launch_layernorm_f32(d_z_prev, fw.recycle_z_ln_w, fw.recycle_z_ln_b,
                                     zp_ln, LL, Cz, 1e-5f, stream_);
                linear_f32(cublas_, stream_, zp_ln, fw.recycle_z_w, nullptr, d_z_out,
                           LL, Cz, Cz, fast_mode_, weights_.fold_shadow, arena_, /*beta=*/1.0f);
            }
            launch_axpy_inplace(d_s_out, d_s_lm_proj, 1.0f, static_cast<size_t>(L) * Cs, stream_);
            launch_axpy_inplace(d_z_out, d_z_lm_proj, 1.0f, static_cast<size_t>(LL) * Cz, stream_);

            if (fc.has_template && feat.templates.T > 0) {
                float* d_z_tmpl = arena_.alloc<float>(static_cast<size_t>(LL) * Cz);
                run_template_module_gpu(feat, d_z_out, d_seq_mask, d_pair_mask, d_asym_id, d_z_tmpl);
                launch_axpy_inplace(d_z_out, d_z_tmpl, 1.0f, static_cast<size_t>(LL) * Cz, stream_);
            }

            for (int b = 0; b < fc.main_blocks; ++b) {
                run_pair_block_gpu(fw.main_stack[b], d_s_out, d_z_out, d_seq_mask, d_pair_mask, L);
            }
            CUDA_CHECK(cudaMemcpyAsync(d_s_prev, d_s_out, static_cast<size_t>(L) * Cs * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(d_z_prev, d_z_out, static_cast<size_t>(LL) * Cz * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream_));
        };

        // Use CUDA Graph pool in fast_mode when no host->device template upload is inside the body
        bool use_graph = fast_mode_ && !(fc.has_template && feat.templates.T > 0);
        if (use_graph) {
            check_graph_epoch();
            GraphKey gkey;
            gkey.k0 = 1ULL;  // stage = trunk_recycle
            gkey.k1 = static_cast<uint64_t>(L);
            gkey.k2 = static_cast<uint64_t>(fc.is_multimer ? 1 : 0);
            gkey.k3 = reinterpret_cast<uint64_t>(arena_.base());
            gkey.k4 = arena_.mapping_epoch();
            gkey.k5 = reinterpret_cast<uint64_t>(d_s_out) ^ (reinterpret_cast<uint64_t>(d_z_out) << 1);
            cudaGraphExec_t exec = graph_pool_.get(gkey);
            if (exec) {
                CUDA_CHECK(cudaGraphLaunch(exec, stream_));
            } else if (r == 0) {
                // Warmup eager on recycle 0 (ensures cuBLAS + VMM pages are resident before capture)
                launch_recycle_body();
                CUDA_CHECK(cudaStreamSynchronize(stream_));
            } else {
                // Capture on recycle 1 and replay for all subsequent recycles!
                cudaGraph_t graph = nullptr;
                {
                    StreamCaptureGuard cap(stream_);
                    launch_recycle_body();
                    cap.end(&graph);
                }
                cudaGraphExec_t new_exec = nullptr;
                CUDA_CHECK(cudaGraphInstantiate(&new_exec, graph, nullptr, nullptr, 0));
                graph_pool_.put(gkey, graph, new_exec);
                CUDA_CHECK(cudaGraphLaunch(new_exec, stream_));
            }
        } else {
            launch_recycle_body();
        }
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        auto t3 = std::chrono::steady_clock::now();
        total_trunk_ms += std::chrono::duration<double, std::milli>(t3 - t2).count();
    }

    if (lm_ms_out) *lm_ms_out = total_lm_ms;
    if (trunk_ms_out) *trunk_ms_out = total_trunk_ms;
}

void AtlasFoldEngine::run_distogram_head_gpu(const float* d_z, int L, float* d_logits) {
    ArenaScope sc(arena_);
    const int LL = L * L;
    const int Cz = weights_.fold_cfg.channel_z;
    const int B = weights_.fold_cfg.num_distogram_bins;
    float* raw = arena_.alloc<float>(static_cast<size_t>(LL) * B);
    linear_f32(cublas_, stream_, d_z, weights_.fold_w.distogram_w, nullptr, raw,
               LL, B, Cz, fast_mode_, weights_.fold_shadow, arena_);
    size_t tot = static_cast<size_t>(LL) * B;
    symmetrize_pair_kernel<<<(tot + 255) / 256, 256, 0, stream_>>>(raw, d_logits, L, B);
}

void AtlasFoldEngine::run_confidence_head_gpu(const AtlasFoldFeatures& feat,
                                              int N_samples,
                                              const float* d_aatype,
                                              const float* d_seq_mask,
                                              const float* d_pair_mask,
                                              const int32_t* d_pseudo_beta,
                                              const float* d_s,
                                              const float* d_z,
                                              const float* d_coords,
                                              float* d_plddt_logits_out,
                                              float* d_exp_res_logits_out,
                                              float* d_pae_logits_out,
                                              float* d_pde_logits_out) {
    ArenaScope sc(arena_);
    const auto& fc = weights_.fold_cfg;
    const auto& cw = weights_.fold_w.conf;
    const int L = feat.L_pad;
    const int LL = L * L;
    const int Cs = fc.channel_s;
    const int Cz = fc.channel_z;

    // Prepare base s and base z = z + embed_aa_i + embed_aa_j
    float* s_base = arena_.alloc<float>(static_cast<size_t>(L) * Cs);
    float* z_base = arena_.alloc<float>(static_cast<size_t>(LL) * Cz);
    if (cw.is_multimer) {
        ArenaScope sp(arena_);
        float* s_ln = arena_.alloc<float>(static_cast<size_t>(L) * Cs);
        launch_layernorm_f32(d_s, cw.proj_s_ln_w, cw.proj_s_ln_b, s_ln, L, Cs, 1e-5f, stream_);
        linear_f32(cublas_, stream_, s_ln, cw.proj_s_w, nullptr, s_base,
                   L, Cs, Cs, fast_mode_, weights_.fold_shadow, arena_);
    } else {
        CUDA_CHECK(cudaMemcpyAsync(s_base, d_s, static_cast<size_t>(L) * Cs * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream_));
    }
    CUDA_CHECK(cudaMemcpyAsync(z_base, d_z, static_cast<size_t>(LL) * Cz * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream_));
    {
        ArenaScope sa(arena_);
        float* aa_emb = arena_.alloc<float>(static_cast<size_t>(L) * Cz);
        linear_f32(cublas_, stream_, d_aatype, cw.embed_aa_w, nullptr, aa_emb,
                   L, Cz, kNumRestypes, fast_mode_, weights_.fold_shadow, arena_);
        launch_outer_sum(aa_emb, aa_emb, z_base, L, Cz, /*accumulate=*/true, stream_);
    }

    float* disto = arena_.alloc<float>(static_cast<size_t>(LL) * 39);
    float* s_cur = arena_.alloc<float>(static_cast<size_t>(L) * Cs);
    float* z_cur = arena_.alloc<float>(static_cast<size_t>(LL) * Cz);
    float* z_cur2 = arena_.alloc<float>(static_cast<size_t>(LL) * Cz);
    float* s_ln_h = arena_.alloc<float>(static_cast<size_t>(L) * Cs);
    float* z_ln_h = arena_.alloc<float>(static_cast<size_t>(LL) * Cz);

    for (int n = 0; n < N_samples; ++n) {
        const float* coords_n = d_coords + static_cast<size_t>(n) * L * 14 * 3;
        confidence_cbeta_distogram_kernel<<<(LL + 255) / 256, 256, 0, stream_>>>(
            coords_n, d_pseudo_beta, disto, L);

        CUDA_CHECK(cudaMemcpyAsync(s_cur, s_base, static_cast<size_t>(L) * Cs * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(z_cur, z_base, static_cast<size_t>(LL) * Cz * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream_));
        linear_f32(cublas_, stream_, disto, cw.linear_dist_w, nullptr, z_cur,
                   LL, Cz, 39, fast_mode_, weights_.fold_shadow, arena_, /*beta=*/1.0f);

        if (cw.is_multimer) {
            for (size_t b = 0; b < cw.shared_stack.size(); ++b) {
                run_pair_block_gpu(cw.shared_stack[b], s_cur, z_cur, d_seq_mask, d_pair_mask, L);
            }
        } else {
            // Monomer: both single_stack and pair_stack start from identical z_cur!
            CUDA_CHECK(cudaMemcpyAsync(z_cur2, z_cur, static_cast<size_t>(LL) * Cz * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream_));
            for (size_t b = 0; b < cw.single_stack.size(); ++b) {
                run_pair_block_gpu(cw.single_stack[b], s_cur, z_cur, d_seq_mask, d_pair_mask, L);
            }
            for (size_t b = 0; b < cw.pair_stack.size(); ++b) {
                run_pair_block_gpu(cw.pair_stack[b], nullptr, z_cur2, d_seq_mask, d_pair_mask, L);
            }
            std::swap(z_cur, z_cur2);
        }

        // Confidence heads run in FP32 (matches upstream `with torch.autocast(enabled=False)`)
        float* plddt_out = d_plddt_logits_out + static_cast<size_t>(n) * L * fc.num_plddt_bins;
        launch_layernorm_f32(s_cur, cw.plddt_ln_w, cw.plddt_ln_b, s_ln_h, L, Cs, 1e-5f, stream_);
        linear_f32(cublas_, stream_, s_ln_h, cw.plddt_w, nullptr, plddt_out,
                   L, fc.num_plddt_bins, Cs, /*fast_mode=*/false, weights_.fold_shadow, arena_);

        float* exp_out = d_exp_res_logits_out + static_cast<size_t>(n) * L * 37;
        launch_layernorm_f32(s_cur, cw.exp_res_ln_w, cw.exp_res_ln_b, s_ln_h, L, Cs, 1e-5f, stream_);
        linear_f32(cublas_, stream_, s_ln_h, cw.exp_res_w, nullptr, exp_out,
                   L, 37, Cs, /*fast_mode=*/false, weights_.fold_shadow, arena_);

        float* pae_out = d_pae_logits_out + static_cast<size_t>(n) * LL * fc.num_pae_bins;
        launch_layernorm_f32(z_cur, cw.pae_ln_w, cw.pae_ln_b, z_ln_h, LL, Cz, 1e-5f, stream_);
        linear_f32(cublas_, stream_, z_ln_h, cw.pae_w, nullptr, pae_out,
                   LL, fc.num_pae_bins, Cz, /*fast_mode=*/false, weights_.fold_shadow, arena_);

        if (cw.is_multimer && d_pde_logits_out != nullptr) {
            float* pde_out = d_pde_logits_out + static_cast<size_t>(n) * LL * fc.num_pde_bins;
            symmetrize_pair_kernel<<<(static_cast<size_t>(LL) * Cz + 255) / 256, 256, 0, stream_>>>(
                z_cur, z_cur2, L, Cz);
            launch_layernorm_f32(z_cur2, cw.pde_ln_w, cw.pde_ln_b, z_ln_h, LL, Cz, 1e-5f, stream_);
            linear_f32(cublas_, stream_, z_ln_h, cw.pde_w, nullptr, pde_out,
                       LL, fc.num_pde_bins, Cz, /*fast_mode=*/false, weights_.fold_shadow, arena_);
        }
    }
}

}  // namespace atlasfold
}  // namespace vprot
