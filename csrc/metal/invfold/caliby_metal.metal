#include <metal_stdlib>
#include "common_math.metal"
using namespace metal;

// ============================================================================
// Caliby Metal Kernels (TokenFeatures, MPNN Enc/Dec, GraphPotts, DLMC + LCP)
// ============================================================================

inline float caliby_rbf_bin(float dist, int b, int num_rbf) {
    float mu = 2.0f + float(b) * (20.0f / float(num_rbf - 1));
    float inv_sigma = float(num_rbf) / 20.0f;
    float z = (dist - mu) * inv_sigma;
    return exp(-(z * z));
}

inline float log1p_pos_f32(float x) {
    float u = 1.0f + x;
    if (u == 1.0f) return x;
    return log(u) * (x / (u - 1.0f));
}

inline float expm1_neg_f32(float x) {
    if (fabs(x) < 1e-4f) {
        return x + 0.5f * x * x + (1.0f / 6.0f) * x * x * x;
    }
    float u = exp(x);
    if (u == 1.0f) return x;
    if (u - 1.0f == -1.0f) return -1.0f;
    return (u - 1.0f) * (x / log(u));
}

struct CalibyEdgeTileParams {
    int32_t L;
    int32_t K;
    int32_t e_start;
    int32_t count;
    int32_t num_pos;
    int32_t num_rbf;
    int32_t edge_in;
    int32_t model_version;
    int32_t ca_only;
};

kernel void caliby_build_edge_tile_kernel(
    device const float* X14 [[buffer(0)]],
    device const float* Cb [[buffer(1)]],
    device const int32_t* E_idx [[buffer(2)]],
    device const int32_t* res_idx [[buffer(3)]],
    device const int32_t* ch_lbl [[buffer(4)]],
    device const float* pos_w [[buffer(5)]],
    device const float* pos_b [[buffer(6)]],
    device float* out_tile [[buffer(7)]],
    constant CalibyEdgeTileParams& p [[buffer(8)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    int e_local = int(tg_id);
    if (e_local >= p.count) return;
    int e = p.e_start + e_local;
    int i = e / p.K;
    int j = E_idx[e];

    device float* dst = out_tile + size_t(e_local) * size_t(p.edge_in);

    // 1. Positional encoding lookup (bin in 0..65)
    int same_chain = (ch_lbl[i] == ch_lbl[j]) ? 1 : 0;
    int off = res_idx[i] - res_idx[j] + 32;
    if (off < 0) off = 0;
    if (off > 64) off = 64;
    int bin = same_chain ? off : 65;

    for (int pi = int(tid); pi < p.num_pos; pi += int(tg_size)) {
        dst[pi] = pos_w[pi * 66 + bin] + pos_b[pi];
    }

    // 2. Pairwise RBFs
    device const float* Xi = X14 + size_t(i) * 42;
    device const float* Xj = X14 + size_t(j) * 42;
    device float* rbf_dst = dst + p.num_pos;

    if (p.ca_only != 0) {
        if (int(tid) < p.num_rbf) {
            float dx = Xi[3] - Xj[3];
            float dy = Xi[4] - Xj[4];
            float dz = Xi[5] - Xj[5];
            float d = sqrt(dx * dx + dy * dy + dz * dz + 1e-6f);
            rbf_dst[tid] = caliby_rbf_bin(d, int(tid), p.num_rbf);
        }
    } else if (p.model_version == 0) {
        // 23 x 23 = 529 pairs; slots 14..22 equal CA (slot 1)
        int total_rbf = 529 * p.num_rbf;
        for (int idx = int(tid); idx < total_rbf; idx += int(tg_size)) {
            int pair = idx / p.num_rbf;
            int b = idx % p.num_rbf;
            int a1 = pair / 23;
            int a2 = pair % 23;
            int s1 = (a1 < 14) ? a1 : 1;
            int s2 = (a2 < 14) ? a2 : 1;
            float dx = Xi[s1 * 3 + 0] - Xj[s2 * 3 + 0];
            float dy = Xi[s1 * 3 + 1] - Xj[s2 * 3 + 1];
            float dz = Xi[s1 * 3 + 2] - Xj[s2 * 3 + 2];
            float d = sqrt(dx * dx + dy * dy + dz * dz + 1e-6f);
            rbf_dst[idx] = caliby_rbf_bin(d, b, p.num_rbf);
        }
    } else {
        // model_version >= 1: 5x5 (N,CA,C,O,Cb) + 4x10 (N,CA,C,O x 4..13) = 65 pairs
        int total_rbf = 65 * p.num_rbf;
        device const float* Cbi = Cb + size_t(i) * 3;
        device const float* Cbj = Cb + size_t(j) * 3;
        for (int idx = int(tid); idx < total_rbf; idx += int(tg_size)) {
            int pair = idx / p.num_rbf;
            int b = idx % p.num_rbf;
            float ax, ay, az, bx, by, bz;
            if (pair < 25) {
                int a1 = pair / 5;
                int a2 = pair % 5;
                if (a1 < 4) { ax = Xi[a1 * 3 + 0]; ay = Xi[a1 * 3 + 1]; az = Xi[a1 * 3 + 2]; }
                else { ax = Cbi[0]; ay = Cbi[1]; az = Cbi[2]; }
                if (a2 < 4) { bx = Xj[a2 * 3 + 0]; by = Xj[a2 * 3 + 1]; bz = Xj[a2 * 3 + 2]; }
                else { bx = Cbj[0]; by = Cbj[1]; bz = Cbj[2]; }
            } else {
                int p2 = pair - 25;
                int a1 = p2 / 10;
                int a2 = 4 + (p2 % 10);
                ax = Xi[a1 * 3 + 0]; ay = Xi[a1 * 3 + 1]; az = Xi[a1 * 3 + 2];
                bx = Xj[a2 * 3 + 0]; by = Xj[a2 * 3 + 1]; bz = Xj[a2 * 3 + 2];
            }
            float dx = ax - bx, dy = ay - by, dz = az - bz;
            float d = sqrt(dx * dx + dy * dy + dz * dz + 1e-6f);
            rbf_dst[idx] = caliby_rbf_bin(d, b, p.num_rbf);
        }
    }

    // 3. token_bonds = 0.0f for polymer residues
    if (tid == 0) {
        dst[p.edge_in - 1] = 0.0f;
    }
}

struct CalibyEmbedSeqParams {
    int32_t L;
    int32_t C;
    int32_t n_tokens;
};

kernel void caliby_embed_seq_kernel(
    device const int32_t* tok [[buffer(0)]],
    device const float* W_s [[buffer(1)]],
    device float* h_S [[buffer(2)]],
    constant CalibyEmbedSeqParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    size_t idx = size_t(gid);
    size_t total = size_t(p.L) * size_t(p.C);
    if (idx < total) {
        int i = int(idx / size_t(p.C));
        int c = int(idx % size_t(p.C));
        int t = tok[i];
        h_S[idx] = W_s[size_t(c) * size_t(p.n_tokens) + size_t(t)];
    }
}

struct CalibyGraphDimsParams {
    int32_t L;
    int32_t K;
    int32_t C;
};

kernel void caliby_cat_enc_ev_kernel(
    device const float* h_V [[buffer(0)]],
    device const float* h_E [[buffer(1)]],
    device const int32_t* E_idx [[buffer(2)]],
    device float* out_buf [[buffer(3)]],
    constant CalibyGraphDimsParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    size_t e = size_t(tg_id);
    size_t total_e = size_t(p.L) * size_t(p.K);
    if (e >= total_e) return;
    int i = int(e / size_t(p.K));
    int j = E_idx[e];
    device float* dst = out_buf + e * size_t(3 * p.C);
    for (int c = int(tid); c < p.C; c += int(tg_size)) {
        dst[c] = h_V[size_t(i) * size_t(p.C) + size_t(c)];
        dst[p.C + c] = h_E[e * size_t(p.C) + size_t(c)];
        dst[2 * p.C + c] = h_V[size_t(j) * size_t(p.C) + size_t(c)];
    }
}

kernel void caliby_build_h_esv_kernel(
    device const float* h_E [[buffer(0)]],
    device const float* h_S [[buffer(1)]],
    device const float* h_V [[buffer(2)]],
    device const int32_t* E_idx [[buffer(3)]],
    device float* h_ESV [[buffer(4)]],
    constant CalibyGraphDimsParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    size_t e = size_t(tg_id);
    size_t total_e = size_t(p.L) * size_t(p.K);
    if (e >= total_e) return;
    int j = E_idx[e];
    device float* dst = h_ESV + e * size_t(3 * p.C);
    for (int c = int(tid); c < p.C; c += int(tg_size)) {
        dst[c] = h_E[e * size_t(p.C) + size_t(c)];
        dst[p.C + c] = h_S[size_t(j) * size_t(p.C) + size_t(c)];
        dst[2 * p.C + c] = h_V[size_t(j) * size_t(p.C) + size_t(c)];
    }
}

kernel void caliby_cat_dec_node_kernel(
    device const float* h_V [[buffer(0)]],
    device const float* h_ESV [[buffer(1)]],
    device float* out_buf [[buffer(2)]],
    constant CalibyGraphDimsParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    size_t e = size_t(tg_id);
    size_t total_e = size_t(p.L) * size_t(p.K);
    if (e >= total_e) return;
    int i = int(e / size_t(p.K));
    int E_dim = 3 * p.C;
    device float* dst = out_buf + e * size_t(p.C + E_dim);
    for (int c = int(tid); c < p.C + E_dim; c += int(tg_size)) {
        if (c < p.C) dst[c] = h_V[size_t(i) * size_t(p.C) + size_t(c)];
        else dst[c] = h_ESV[e * size_t(E_dim) + size_t(c - p.C)];
    }
}

kernel void caliby_cat_dec_edge_kernel(
    device const float* h_V [[buffer(0)]],
    device const float* h_ESV [[buffer(1)]],
    device const int32_t* E_idx [[buffer(2)]],
    device float* out_buf [[buffer(3)]],
    constant CalibyGraphDimsParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    size_t e = size_t(tg_id);
    size_t total_e = size_t(p.L) * size_t(p.K);
    if (e >= total_e) return;
    int i = int(e / size_t(p.K));
    int j = E_idx[e];
    int E_dim = 3 * p.C;
    device float* dst = out_buf + e * size_t(2 * p.C + E_dim);
    for (int c = int(tid); c < 2 * p.C + E_dim; c += int(tg_size)) {
        if (c < p.C) dst[c] = h_V[size_t(i) * size_t(p.C) + size_t(c)];
        else if (c < p.C + E_dim) dst[c] = h_ESV[e * size_t(E_dim) + size_t(c - p.C)];
        else dst[c] = h_V[size_t(j) * size_t(p.C) + size_t(c - p.C - E_dim)];
    }
}

struct CalibySumMsgParams {
    int32_t L;
    int32_t K;
    int32_t C;
    int32_t has_mask;
    float inv_scale;
};

kernel void caliby_sum_messages_kernel(
    device const float* msg [[buffer(0)]],
    device const float* mask_2d [[buffer(1)]],
    device float* dh [[buffer(2)]],
    constant CalibySumMsgParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    int i = int(tg_id);
    if (i >= p.L) return;
    for (int c = int(tid); c < p.C; c += int(tg_size)) {
        float acc = 0.0f;
        for (int k = 0; k < p.K; ++k) {
            size_t e = size_t(i) * size_t(p.K) + size_t(k);
            float m = (p.has_mask != 0) ? mask_2d[e] : 1.0f;
            acc += m * msg[e * size_t(p.C) + size_t(c)];
        }
        dh[size_t(i) * size_t(p.C) + size_t(c)] = acc * p.inv_scale;
    }
}

struct CalibyScaleRowsParams {
    int32_t rows;
    int32_t cols;
    float scale;
};

kernel void caliby_scale_rows_kernel(
    device float* x [[buffer(0)]],
    device const float* mask [[buffer(1)]],
    constant CalibyScaleRowsParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    size_t idx = size_t(gid);
    size_t total = size_t(p.rows) * size_t(p.cols);
    if (idx < total) {
        int r = int(idx / size_t(p.cols));
        x[idx] *= p.scale * mask[r];
    }
}

struct CalibyMatmulS32Params {
    int32_t E;
    int32_t S;
};

// Exact FP32 batched S x S matmul (S <= 32): C[e] = A[e] @ B[e]
kernel void caliby_batched_matmul_s32_kernel(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant CalibyMatmulS32Params& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    int e = int(tg_id);
    if (e >= p.E) return;
    int S = p.S;
    int SS = S * S;
    device const float* Ae = A + size_t(e) * size_t(SS);
    device const float* Be = B + size_t(e) * size_t(SS);
    device float* Ce = C + size_t(e) * size_t(SS);

    threadgroup float sA[1024];
    threadgroup float sB[1024];
    for (int idx = int(tid); idx < SS; idx += int(tg_size)) {
        sA[idx] = Ae[idx];
        sB[idx] = Be[idx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = int(tid); idx < SS; idx += int(tg_size)) {
        int r = idx / S;
        int c = idx % S;
        float acc = 0.0f;
        for (int k = 0; k < S; ++k) {
            acc += sA[r * S + k] * sB[k * S + c];
        }
        Ce[idx] = acc;
    }
}

struct CalibyZeroSumParams {
    int32_t count;
    int32_t S;
};

kernel void caliby_zero_sum_h_kernel(
    device float* h [[buffer(0)]],
    constant CalibyZeroSumParams& p [[buffer(1)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    int i = int(tg_id);
    if (i >= p.count) return;
    device float* hr = h + size_t(i) * size_t(p.S);
    threadgroup float s_mean;
    if (tid == 0) {
        float sum = 0.0f;
        for (int a = 0; a < p.S; ++a) sum += hr[a];
        s_mean = sum / float(p.S);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_mean;
    for (int a = int(tid); a < p.S; a += int(tg_size)) hr[a] -= mean;
}

kernel void caliby_zero_sum_J_kernel(
    device float* J [[buffer(0)]],
    constant CalibyZeroSumParams& p [[buffer(1)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    int e = int(tg_id);
    if (e >= p.count) return;
    int S = p.S;
    device float* M = J + size_t(e) * size_t(S) * size_t(S);
    threadgroup float row_mean[32];
    threadgroup float col_mean[32];
    threadgroup float all_mean;
    if (int(tid) < S) {
        float rs = 0.0f, cs = 0.0f;
        for (int k = 0; k < S; ++k) {
            rs += M[int(tid) * S + k];
            cs += M[k * S + int(tid)];
        }
        row_mean[tid] = rs / float(S);
        col_mean[tid] = cs / float(S);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < S; ++k) tot += row_mean[k];
        all_mean = tot / float(S);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(tid); idx < S * S; idx += int(tg_size)) {
        int a = idx / S;
        int b = idx % S;
        M[idx] = M[idx] - row_mean[a] - col_mean[b] + all_mean;
    }
}

struct CalibySymSliceJParams {
    int32_t E;
    int32_t symmetric_J;
};

kernel void caliby_symmetrize_and_slice_J_kernel(
    device const float* J_full [[buffer(0)]],
    device const int32_t* rev_edge [[buffer(1)]],
    device const float* mask_ji [[buffer(2)]],
    device float* J_potts [[buffer(3)]],
    constant CalibySymSliceJParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    int e = int(tg_id);
    if (e >= p.E) return;
    int rev = rev_edge[e];
    float mji = mask_ji[e];
    device const float* Jij = J_full + size_t(e) * 1024;
    device const float* Jji = (rev >= 0) ? (J_full + size_t(rev) * 1024) : nullptr;
    device float* dst = J_potts + size_t(e) * 484;

    for (int idx = int(tid); idx < 484; idx += int(tg_size)) {
        int a = idx / 22;
        int b = idx % 22;
        int af3_a = (a < 21) ? a : 31;
        int af3_b = (b < 21) ? b : 31;
        float val = Jij[af3_a * 32 + af3_b];
        if (p.symmetric_J != 0) {
            float rev_val = (rev >= 0) ? Jji[af3_b * 32 + af3_a] : 0.0f;
            val = 0.5f * mji * (val + rev_val);
        }
        dst[idx] = val;
    }
}

struct CalibySliceHParams {
    int32_t L;
};

kernel void caliby_slice_h_kernel(
    device const float* h_full [[buffer(0)]],
    device float* h_potts [[buffer(1)]],
    constant CalibySliceHParams& p [[buffer(2)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
    int i = int(tg_id);
    if (i >= p.L) return;
    int a = int(tid);
    if (a < 22) {
        int af3_a = (a < 21) ? a : 31;
        h_potts[size_t(i) * 22 + size_t(a)] = h_full[size_t(i) * 32 + size_t(af3_a)];
    }
}

// ============================================================================
// GPU Batched Potts Energy + LCP Complexity Regularizer + DLMC Sampler
// ============================================================================

inline float philox_uniform(uint32_t seed, uint32_t step, uint32_t b, uint32_t i) {
    uint64_t x = (uint64_t(seed) << 32) ^ (uint64_t(step) * 0x9e3779b97f4a7c15ULL);
    x ^= (uint64_t(b) * 0xbf58476d1ce4e5b9ULL) ^ (uint64_t(i) * 0x94d049bb133111ebULL);
    x = vprot_splitmix64(x);
    return float((x >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
}

struct PottsEnergyParams {
    int32_t B;
    int32_t L;
    int32_t K;
};

kernel void caliby_potts_local_energy_kernel(
    device const int32_t* S [[buffer(0)]],
    device const float* h [[buffer(1)]],
    device const float* J [[buffer(2)]],
    device const int32_t* E_idx [[buffer(3)]],
    device const float* mask_i [[buffer(4)]],
    device const float* mask_ij [[buffer(5)]],
    device float* U_i [[buffer(6)]],
    constant PottsEnergyParams& p [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
    int bi = int(tg_id);
    if (bi >= p.B * p.L) return;
    int b = bi / p.L;
    int i = bi % p.L;
    int a = int(tid);
    if (a >= 22) return;

    float mi = mask_i[i];
    float acc = mi * h[size_t(i) * 22 + size_t(a)];
    device const int32_t* Sb = S + size_t(b) * size_t(p.L);
    for (int k = 0; k < p.K; ++k) {
        size_t e = size_t(i) * size_t(p.K) + size_t(k);
        float mij = mask_ij[e];
        if (mij > 0.0f) {
            int j = E_idx[e];
            int sj = Sb[j];
            acc += mij * J[(e * 22 + size_t(a)) * 22 + size_t(sj)];
        }
    }
    U_i[size_t(bi) * 22 + size_t(a)] = acc;
}

struct LcpCountsParams {
    int32_t B;
    int32_t L;
    int32_t w;
    int32_t min_N;
};

kernel void caliby_lcp_counts_kernel(
    device const int32_t* S [[buffer(0)]],
    device const int32_t* C_chain [[buffer(1)]],
    device float* N_counts [[buffer(2)]],
    device uint8_t* cov_mask [[buffer(3)]],
    constant LcpCountsParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    int bi = int(gid);
    if (bi >= p.B * p.L) return;
    int b = bi / p.L;
    int i = bi % p.L;
    int ci = C_chain[i];
    device const int32_t* Sb = S + size_t(b) * size_t(p.L);

    float cnt[22];
    for (int a = 0; a < 22; ++a) cnt[a] = 0.0f;
    int half_w = p.w / 2;
    int total = 0;
    if (ci > 0) {
        for (int kw = 0; kw < p.w; ++kw) {
            int j = i + kw - half_w;
            if (j > 0 && j < p.L && C_chain[j] == ci && C_chain[j] > 0) {
                int sj = Sb[j];
                if (sj >= 0 && sj < 22) {
                    cnt[sj] += 1.0f;
                    ++total;
                }
            }
        }
    }
    device float* dst = N_counts + size_t(bi) * 22;
    for (int a = 0; a < 22; ++a) dst[a] = cnt[a];
    cov_mask[bi] = (total > p.min_N) ? 1 : 0;
}

struct LcpGradParams {
    int32_t B;
    int32_t L;
    int32_t w;
    float exp_ent_min;
};

kernel void caliby_lcp_add_grad_kernel(
    device const int32_t* S [[buffer(0)]],
    device const int32_t* C_chain [[buffer(1)]],
    device const float* N_counts [[buffer(2)]],
    device const uint8_t* cov_mask [[buffer(3)]],
    device float* U_i [[buffer(4)]],
    constant LcpGradParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
    int bi = int(tg_id);
    if (bi >= p.B * p.L) return;
    int b = bi / p.L;
    int i = bi % p.L;
    int ci = C_chain[i];
    if (ci <= 0) return;

    int a = int(tid);
    if (a >= 22) return;

    int si = S[bi];
    int half_w = p.w / 2;
    float grad_a = 0.0f;
    constexpr float eps = 1e-11f;

    for (int kw = 0; kw < p.w; ++kw) {
        int j = i + kw - half_w;
        if (j <= 0 || j >= p.L) continue;
        if (C_chain[j] != ci) continue;
        int bj = b * p.L + j;
        if (cov_mask[bj] == 0) continue;
        device const float* Nj = N_counts + size_t(bj) * 22;

        float n_tot = 0.0f;
        float vals[22];
        for (int c = 0; c < 22; ++c) {
            float v = Nj[c] - (c == si ? 1.0f : 0.0f) + (c == a ? 1.0f : 0.0f);
            if (v < 0.0f) v = 0.0f;
            vals[c] = v;
            n_tot += v;
        }
        float inv_tot = 1.0f / (n_tot + eps);
        float H = 0.0f;
        for (int c = 0; c < 22; ++c) {
            float prob = vals[c] * inv_tot;
            H -= prob * log(prob + eps);
        }
        float diff = exp(H) - p.exp_ent_min;
        if (diff < 0.0f) {
            grad_a += diff * diff;
        }
    }

    threadgroup float s_grad[22];
    s_grad[a] = grad_a;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    U_i[size_t(bi) * 22 + size_t(a)] += (grad_a - s_grad[si]);
}

struct DlmcStepParams {
    int32_t B;
    int32_t L;
    float inv_T;
    float dt;
    int32_t greedy;
    uint32_t seed;
    uint32_t step;
};

kernel void caliby_potts_dlmc_step_kernel(
    device int32_t* S [[buffer(0)]],
    device const float* U_i [[buffer(1)]],
    device const uint8_t* mut [[buffer(2)]],
    constant DlmcStepParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    int bi = int(gid);
    if (bi >= p.B * p.L) return;
    int b = bi / p.L;
    int i = bi % p.L;
    if (mut[i] == 0) return;

    device const float* ui = U_i + size_t(bi) * 22;
    int si = S[bi];

    // 1. logP_j = log_softmax(-U_i / T)
    float logits[22];
    float mx = -1e30f;
    for (int a = 0; a < 22; ++a) {
        float lv = -ui[a] * p.inv_T;
        logits[a] = lv;
        if (lv > mx) mx = lv;
    }
    float sum_e = 0.0f;
    for (int a = 0; a < 22; ++a) sum_e += exp(logits[a] - mx);
    float lse = mx + log(sum_e);

    float logP[22];
    for (int a = 0; a < 22; ++a) logP[a] = logits[a] - lse;
    float logP_i = logP[si];

    // 2. DLMC transition probabilities (sigmoid balancing function)
    float trans_p[22];
    float p_flip = 0.0f;
    for (int a = 0; a < 22; ++a) {
        if (a == si) {
            trans_p[a] = 0.0f;
            continue;
        }
        float diff = logP[a] - logP_i;
        float log_q = (diff >= 0.0f) ? (-log1p_pos_f32(exp(-diff))) : (diff - log1p_pos_f32(exp(diff)));
        float rate = exp(log_q - logP[a]);
        float p_jump = -expm1_neg_f32(-p.dt * rate);
        float p_ij = exp(logP[a]) * p_jump;
        trans_p[a] = p_ij;
        p_flip += p_ij;
    }
    float p_stay = 1.0f - p_flip;
    if (p_stay < 1e-5f) p_stay = 1e-5f;
    trans_p[si] = p_stay;

    if (p.greedy != 0) {
        int best = si;
        float best_p = -1.0f;
        for (int a = 0; a < 22; ++a) {
            if (trans_p[a] > best_p) {
                best_p = trans_p[a];
                best = a;
            }
        }
        S[bi] = best;
    } else {
        float psum = 0.0f;
        for (int a = 0; a < 22; ++a) psum += trans_p[a];
        float u = philox_uniform(p.seed, p.step, uint32_t(b), uint32_t(i)) * psum;
        float cdf = 0.0f;
        int chosen = si;
        for (int a = 0; a < 22; ++a) {
            cdf += trans_p[a];
            if (cdf >= u) {
                chosen = a;
                break;
            }
        }
        S[bi] = chosen;
    }
}
