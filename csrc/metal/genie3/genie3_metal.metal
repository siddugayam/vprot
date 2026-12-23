#include <metal_stdlib>
#include "common_math.metal"
using namespace metal;

// ============================================================================
// Genie 3 (V1Denoiser) Metal Compute Shaders
// ============================================================================

// --- Philox4x32-10 Deterministic GPU RNG + Box-Muller Normal ---
// (Reuses canonical vprot_philox4x32_10 & vprot_box_muller from common_math.metal)

struct PhiloxParams {
    uint64_t n;
    uint64_t seed;
    uint64_t subseq;
};

kernel void genie3_fill_randn_philox_kernel(
    device float* out_buf [[buffer(0)]],
    constant PhiloxParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx4 = uint64_t(gid);
    uint64_t base = idx4 * 4ULL;
    if (base >= p.n) return;

    uint2 key = uint2(uint32_t(p.seed), uint32_t(p.seed >> 32));
    uint4 ctr = uint4(
        uint32_t(idx4), uint32_t(idx4 >> 32),
        uint32_t(p.subseq), uint32_t(p.subseq >> 32));
    uint4 r = vprot_philox4x32_10(ctr, key);

    float2 g0 = vprot_box_muller(r.x, r.y, 1e-7f);
    float2 g1 = vprot_box_muller(r.z, r.w, 1e-7f);

    if (base + 0ULL < p.n) out_buf[base + 0ULL] = g0.x;
    if (base + 1ULL < p.n) out_buf[base + 1ULL] = g0.y;
    if (base + 2ULL < p.n) out_buf[base + 2ULL] = g1.x;
    if (base + 3ULL < p.n) out_buf[base + 3ULL] = g1.y;
}

// --- Pair Feature Precomputation & Noisy Pair Assembly ---

inline int dist_to_bin65(float dx, float dy, float dz) {
    float d = sqrt(1e-10f + dx * dx + dy * dy + dz * dz);
    if (d <= 0.0f) return 0;
    if (d >= 32.0f) return 64;
    int b0 = int(d * 2.0f);
    if (b0 > 63) b0 = 63;
    float e0 = fabs(d - 0.5f * float(b0));
    float e1 = fabs(d - 0.5f * float(b0 + 1));
    return (e1 < e0) ? (b0 + 1) : b0;
}

struct PairStaticParams {
    int32_t N;
};

kernel void genie3_precompute_pair_static_kernel(
    device const int32_t* asym_id [[buffer(0)]],
    device const int32_t* sym_id [[buffer(1)]],
    device const int32_t* entity_id [[buffer(2)]],
    device const int32_t* token_index [[buffer(3)]],
    device const int32_t* residue_index [[buffer(4)]],
    device const int32_t* cond_group [[buffer(5)]],
    device const int32_t* cond_struct_mask [[buffer(6)]],
    device const int32_t* cond_struct_frame_mask [[buffer(7)]],
    device const float* cond_frames [[buffer(8)]],
    device const float* cond_quats [[buffer(9)]],
    device const float* W_relpos [[buffer(10)]],
    device const float* W_cond_tmpl [[buffer(11)]],
    device float* z_static [[buffer(12)]],
    constant PairStaticParams& p [[buffer(13)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
    size_t pair_idx = size_t(tg_id);
    int N = p.N;
    if (pair_idx >= size_t(N) * size_t(N)) return;
    int i = int(pair_idx / size_t(N));
    int j = int(pair_idx - size_t(i) * size_t(N));
    int c = int(tid);  // 0..127

    bool same_chain = (asym_id[i] == asym_id[j]);
    bool same_res = (residue_index[i] == residue_index[j]);
    bool same_ent = (entity_id[i] == entity_id[j]);

    int rp_bin = 65;
    if (same_chain) {
        int off = residue_index[i] - residue_index[j] + 32;
        rp_bin = clamp(off, 0, 64);
    }
    int rt_bin = 65;
    if (same_chain && same_res) {
        int off = token_index[i] - token_index[j] + 32;
        rt_bin = clamp(off, 0, 64);
    }
    int rc_bin = 5;
    if (!same_chain) {
        int off = sym_id[i] - sym_id[j] + 2;
        rc_bin = clamp(off, 0, 4);
    }

    device const float* wr = W_relpos + size_t(c) * 139;
    float acc = wr[rp_bin] + wr[66 + rt_bin] + (same_ent ? wr[132] : 0.0f) + wr[133 + rc_bin];

    int cg_i = cond_group[i];
    bool cpair = (cg_i > 0) && (cg_i == cond_group[j]) &&
                 (cond_struct_mask[i] != 0) && (cond_struct_mask[j] != 0);
    if (cpair) {
        device const float* ti = cond_frames + i * 12 + 9;
        device const float* tj = cond_frames + j * 12 + 9;
        int dbin = dist_to_bin65(ti[0] - tj[0], ti[1] - tj[1], ti[2] - tj[2]);
        bool cfpair = (cond_struct_frame_mask[i] != 0) && (cond_struct_frame_mask[j] != 0);
        device const float* wc = W_cond_tmpl + size_t(c) * 71;
        float tc = wc[dbin] + wc[69];
        if (cfpair) {
            device const float* q = cond_quats + pair_idx * 4;
            tc += wc[65] * q[0] + wc[66] * q[1] + wc[67] * q[2] + wc[68] * q[3] + wc[70];
        }
        acc += tc;
    }

    z_static[pair_idx * 128 + size_t(c)] = acc;
}

struct AssemblePairParams {
    int32_t B;
    int32_t N;
    int32_t G;
};

kernel void genie3_assemble_noisy_pair_padded_kernel(
    device const float* zi [[buffer(0)]],
    device const float* zj [[buffer(1)]],
    device const float* z_static [[buffer(2)]],
    device const float* noisy_frames [[buffer(3)]],
    device const float* noisy_quats [[buffer(4)]],
    device const float* W_tmpl [[buffer(5)]],
    device const int32_t* token_mask [[buffer(6)]],
    device const int32_t* token_struct_mask [[buffer(7)]],
    device const int32_t* token_struct_frame_mask [[buffer(8)]],
    device const int32_t* cond_group [[buffer(9)]],
    device const int32_t* cond_struct_mask [[buffer(10)]],
    device const int32_t* cond_struct_frame_mask [[buffer(11)]],
    device float* zij_g_out [[buffer(12)]],
    constant AssemblePairParams& p [[buffer(13)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
    int N = p.N;
    int G = p.G;
    int N_g = N + G;
    size_t out_pair = size_t(tg_id);
    size_t Ng2 = size_t(N_g) * size_t(N_g);
    if (out_pair >= size_t(p.B) * Ng2) return;
    int b = int(out_pair / Ng2);
    size_t rem = out_pair - size_t(b) * Ng2;
    int gi = int(rem / size_t(N_g));
    int gj = int(rem - size_t(gi) * size_t(N_g));
    int c = int(tid);  // 0..127

    if (gi < G || gj < G) {
        zij_g_out[out_pair * 128 + size_t(c)] = 0.0f;
        return;
    }
    int i = gi - G;
    int j = gj - G;
    if (token_mask[i] == 0 || token_mask[j] == 0) {
        zij_g_out[out_pair * 128 + size_t(c)] = 0.0f;
        return;
    }

    size_t ij = size_t(i) * size_t(N) + size_t(j);
    float acc = zi[(size_t(b) * size_t(N) + size_t(i)) * 128 + size_t(c)]
              + zj[(size_t(b) * size_t(N) + size_t(j)) * 128 + size_t(c)]
              + z_static[ij * 128 + size_t(c)];

    bool tsp = (token_struct_mask[i] != 0) && (token_struct_mask[j] != 0);
    if (tsp) {
        device const float* ti = noisy_frames + (size_t(b) * size_t(N) + size_t(i)) * 12 + 9;
        device const float* tj = noisy_frames + (size_t(b) * size_t(N) + size_t(j)) * 12 + 9;
        int dbin = dist_to_bin65(ti[0] - tj[0], ti[1] - tj[1], ti[2] - tj[2]);

        bool tsfp = (token_struct_frame_mask[i] != 0) && (token_struct_frame_mask[j] != 0);
        int cg_i = cond_group[i];
        bool csgp = (cg_i > 0) && (cg_i == cond_group[j]) &&
                    (cond_struct_mask[i] != 0) && (cond_struct_mask[j] != 0);
        bool csgfp = csgp && (cond_struct_frame_mask[i] != 0) && (cond_struct_frame_mask[j] != 0);

        device const float* wt = W_tmpl + size_t(c) * 73;
        float tv = wt[dbin] + wt[69];
        if (tsfp) {
            device const float* q = noisy_quats + ((size_t(b) * size_t(N) + size_t(i)) * size_t(N) + size_t(j)) * 4;
            tv += wt[65] * q[0] + wt[66] * q[1] + wt[67] * q[2] + wt[68] * q[3] + wt[70];
        }
        if (csgp)  tv += wt[71];
        if (csgfp) tv += wt[72];
        acc += tv;
    }

    zij_g_out[out_pair * 128 + size_t(c)] = acc;
}

// --- Padding, Slicing, Masking, Outer-Sum Helpers ---

struct PadSliceParams {
    int32_t B;
    int32_t N;
    int32_t G;
    int32_t C;
};

// Broadcasts si_raw_1 [N, C] -> si_masked [B, N, C] & si_g_out [B, N + G, C]
kernel void genie3_broadcast_mask_pad_single_kernel(
    device const float* si_raw_1 [[buffer(0)]],
    device const int32_t* tok_mask [[buffer(1)]],
    device float* si_masked [[buffer(2)]],
    device float* si_g_out [[buffer(3)]],
    constant PadSliceParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    int N_g = p.N + p.G;
    size_t idx = size_t(gid);
    size_t tot = size_t(p.B) * size_t(N_g) * size_t(p.C);
    if (idx >= tot) return;
    int c = int(idx % size_t(p.C));
    size_t tok = idx / size_t(p.C);
    int b = int(tok / size_t(N_g));
    int gi = int(tok - size_t(b) * size_t(N_g));
    if (gi < p.G) {
        si_g_out[idx] = 0.0f;
    } else {
        int i = gi - p.G;
        float v = (tok_mask[i] != 0) ? si_raw_1[size_t(i) * size_t(p.C) + size_t(c)] : 0.0f;
        si_masked[(size_t(b) * size_t(p.N) + size_t(i)) * size_t(p.C) + size_t(c)] = v;
        si_g_out[idx] = v;
    }
}

kernel void genie3_slice_global_single_kernel(
    device const float* si_g [[buffer(0)]],
    device float* si_out [[buffer(1)]],
    constant PadSliceParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    size_t idx = size_t(gid);
    size_t tot = size_t(p.B) * size_t(p.N) * size_t(p.C);
    if (idx >= tot) return;
    int c = int(idx % size_t(p.C));
    size_t tok = idx / size_t(p.C);
    int b = int(tok / size_t(p.N));
    int i = int(tok - size_t(b) * size_t(p.N));
    si_out[idx] = si_g[(size_t(b) * size_t(p.N + p.G) + size_t(i + p.G)) * size_t(p.C) + size_t(c)];
}

kernel void genie3_slice_global_pair_kernel(
    device const float* zij_g [[buffer(0)]],
    device float* zij_out [[buffer(1)]],
    constant PadSliceParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    size_t idx = size_t(gid);
    size_t NN = size_t(p.N) * size_t(p.N);
    size_t tot = size_t(p.B) * NN * size_t(p.C);
    if (idx >= tot) return;
    int c = int(idx % size_t(p.C));
    size_t rem = idx / size_t(p.C);
    int b = int(rem / NN);
    rem -= size_t(b) * NN;
    int i = int(rem / size_t(p.N));
    int j = int(rem - size_t(i) * size_t(p.N));
    int N_g = p.N + p.G;
    zij_out[idx] = zij_g[((size_t(b) * size_t(N_g) + size_t(i + p.G)) * size_t(N_g) + size_t(j + p.G)) * size_t(p.C) + size_t(c)];
}

struct MaskDimsParams {
    int32_t B;
    int32_t N;
    int32_t C;
};

kernel void genie3_mask_single_f32_kernel(
    device float* s [[buffer(0)]],
    device const float* mask [[buffer(1)]],
    constant MaskDimsParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    size_t idx = size_t(gid);
    size_t tot = size_t(p.B) * size_t(p.N) * size_t(p.C);
    if (idx >= tot) return;
    int i = int((idx / size_t(p.C)) % size_t(p.N));
    if (mask[i] == 0.0f) s[idx] = 0.0f;
}

kernel void genie3_mask_pair_f32_kernel(
    device float* p_buf [[buffer(0)]],
    device const float* pair_mask [[buffer(1)]],
    constant MaskDimsParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    size_t idx = size_t(gid);
    size_t NN = size_t(p.N) * size_t(p.N);
    size_t tot = size_t(p.B) * NN * size_t(p.C);
    if (idx >= tot) return;
    size_t ij = (idx / size_t(p.C)) % NN;
    if (pair_mask[ij] == 0.0f) p_buf[idx] = 0.0f;
}

kernel void genie3_add_outer_sum_to_pair_kernel(
    device float* p_buf [[buffer(0)]],
    device const float* pi [[buffer(1)]],
    device const float* pj [[buffer(2)]],
    constant MaskDimsParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    size_t idx = size_t(gid);
    size_t NN = size_t(p.N) * size_t(p.N);
    size_t tot = size_t(p.B) * NN * size_t(p.C);
    if (idx >= tot) return;
    int c = int(idx % size_t(p.C));
    size_t rem = idx / size_t(p.C);
    int b = int(rem / NN);
    rem -= size_t(b) * NN;
    int i = int(rem / size_t(p.N));
    int j = int(rem - size_t(i) * size_t(p.N));
    p_buf[idx] += pi[(size_t(b) * size_t(p.N) + size_t(i)) * size_t(p.C) + size_t(c)]
                + pj[(size_t(b) * size_t(p.N) + size_t(j)) * size_t(p.C) + size_t(c)];
}

// --- Triangle Multiplicative Update Helpers ---

kernel void genie3_trimul_gate_transpose_f32_kernel(
    device const float* ap [[buffer(0)]],
    device const float* ag [[buffer(1)]],
    device const float* bp [[buffer(2)]],
    device const float* bg [[buffer(3)]],
    device const float* pair_mask [[buffer(4)]],
    device float* A_cnn [[buffer(5)]],
    device float* B_cnn [[buffer(6)]],
    constant MaskDimsParams& p [[buffer(7)]],
    uint gid [[thread_position_in_grid]]) {
    size_t idx = size_t(gid);
    size_t NN = size_t(p.N) * size_t(p.N);
    size_t tot = size_t(p.B) * NN * size_t(p.C);
    if (idx >= tot) return;
    int c = int(idx % size_t(p.C));
    size_t rem = idx / size_t(p.C);
    int b = int(rem / NN);
    size_t ij = rem - size_t(b) * NN;
    float m = pair_mask[ij];
    float sa = 1.0f / (1.0f + exp(-ag[idx]));
    float sb = 1.0f / (1.0f + exp(-bg[idx]));
    size_t dst = (size_t(b) * size_t(p.C) + size_t(c)) * NN + ij;
    A_cnn[dst] = ap[idx] * sa * m;
    B_cnn[dst] = bp[idx] * sb * m;
}

kernel void genie3_trimul_gate_transpose_f16_kernel(
    device const float* ap [[buffer(0)]],
    device const float* ag [[buffer(1)]],
    device const float* bp [[buffer(2)]],
    device const float* bg [[buffer(3)]],
    device const float* pair_mask [[buffer(4)]],
    device half* A_cnn [[buffer(5)]],
    device half* B_cnn [[buffer(6)]],
    constant MaskDimsParams& p [[buffer(7)]],
    uint gid [[thread_position_in_grid]]) {
    size_t idx = size_t(gid);
    size_t NN = size_t(p.N) * size_t(p.N);
    size_t tot = size_t(p.B) * NN * size_t(p.C);
    if (idx >= tot) return;
    int c = int(idx % size_t(p.C));
    size_t rem = idx / size_t(p.C);
    int b = int(rem / NN);
    size_t ij = rem - size_t(b) * NN;
    float m = pair_mask[ij];
    float sa = 1.0f / (1.0f + exp(-ag[idx]));
    float sb = 1.0f / (1.0f + exp(-bg[idx]));
    size_t dst = (size_t(b) * size_t(p.C) + size_t(c)) * NN + ij;
    A_cnn[dst] = half(ap[idx] * sa * m);
    B_cnn[dst] = half(bp[idx] * sb * m);
}

kernel void genie3_trimul_untranspose_kernel(
    device const float* C_cnn [[buffer(0)]],
    device float* X_nnc [[buffer(1)]],
    constant MaskDimsParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    size_t idx = size_t(gid);
    size_t NN = size_t(p.N) * size_t(p.N);
    size_t tot = size_t(p.B) * NN * size_t(p.C);
    if (idx >= tot) return;
    int c = int(idx % size_t(p.C));
    size_t rem = idx / size_t(p.C);
    int b = int(rem / NN);
    size_t ij = rem - size_t(b) * NN;
    X_nnc[idx] = C_cnn[(size_t(b) * size_t(p.C) + size_t(c)) * NN + ij];
}

struct TotParams {
    uint64_t tot;
};

kernel void genie3_trimul_out_gate_resadd_kernel(
    device float* z [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const float* g [[buffer(2)]],
    constant TotParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx = uint64_t(gid);
    if (idx < p.tot) {
        float sg = 1.0f / (1.0f + exp(-g[idx]));
        z[idx] += x[idx] * sg;
    }
}

// --- Invariant Point Attention & Reduced IPA Kernels ---

struct IpaPairTermParams {
    int32_t B;
    int32_t N;
    int32_t Fw;
    int32_t pair_offset;
};

constant int kIpaKt = 256;

kernel void genie3_ipa_pair_term_kernel(
    device const float* attn [[buffer(0)]],
    device const float* z [[buffer(1)]],
    device float* concat_out [[buffer(2)]],
    constant IpaPairTermParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float as[12][kIpaKt];
    int bq = int(tg_id);
    if (bq >= p.B * p.N) return;
    int b = bq / p.N;
    int q = bq - b * p.N;
    int c = int(tid);  // 0..127

    float acc[12];
    for (int h = 0; h < 12; ++h) acc[h] = 0.0f;

    device const float* attn_bq = attn + size_t(bq) * 12 * size_t(p.N);
    device const float* z_bq = z + (size_t(b) * size_t(p.N) + size_t(q)) * size_t(p.N) * 128 + size_t(c);

    for (int k0 = 0; k0 < p.N; k0 += kIpaKt) {
        int kt = min(kIpaKt, p.N - k0);
        for (int t = c; t < 12 * kt; t += 128) {
            int h = t / kt;
            int k = t - h * kt;
            as[h][k] = attn_bq[size_t(h) * size_t(p.N) + size_t(k0 + k)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const float* zk = z_bq + size_t(k0) * 128;
        for (int k = 0; k < kt; ++k) {
            float zv = zk[size_t(k) * 128];
            for (int h = 0; h < 12; ++h) {
                acc[h] += as[h][k] * zv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* dst = concat_out + size_t(bq) * size_t(p.Fw) + size_t(p.pair_offset) + size_t(c);
    for (int h = 0; h < 12; ++h) {
        dst[h * 128] = acc[h];
    }
}

struct IpaDimsParams {
    int32_t B;
    int32_t N;
};

// ReducedIPA attention weights: 1 simdgroup (32 threads) per (b, q, h); 4 simdgroups/TG (tg_size=128)
kernel void genie3_reduced_ipa_attn_kernel(
    device const float* q_all [[buffer(0)]],
    device const float* kv_all [[buffer(1)]],
    device const float* b_all [[buffer(2)]],
    device const float* mask [[buffer(3)]],
    device float* attn_out [[buffer(4)]],
    constant IpaDimsParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup float srow[4][512];
    size_t wid = size_t(tg_id) * 4 + size_t(simd_id);
    int lane = int(simd_lane);
    if (wid >= size_t(p.B) * size_t(p.N) * 12) return;

    int h = int(wid % 12);
    size_t bq = wid / 12;
    int b = int(bq / size_t(p.N));
    int q = int(bq - size_t(b) * size_t(p.N));

    device const float4* q4 = (device const float4*)(q_all + (bq * 12 + size_t(h)) * 16);
    float4 qv0 = q4[0];
    float4 qv1 = q4[1];
    float4 qv2 = q4[2];
    float4 qv3 = q4[3];

    float mq = mask[q];
    constexpr float kScaleQK = 0.17677669529663689f;
    constexpr float kScaleB  = 0.70710678118654752f;

    device float* row = attn_out + wid * size_t(p.N);
    device const float* kv_b = kv_all + size_t(b) * size_t(p.N) * 384 + size_t(h) * 32;
    device const float* b_bq = b_all + (size_t(b) * size_t(p.N) + size_t(q)) * size_t(p.N) * 12 + size_t(h);

    float mx = -1e30f;
    if (p.N <= 512) {
        for (int k = lane; k < p.N; k += 32) {
            device const float4* k4 = (device const float4*)(kv_b + size_t(k) * 384);
            float4 kv0 = k4[0], kv1 = k4[1], kv2 = k4[2], kv3 = k4[3];
            float d = qv0.x * kv0.x + qv0.y * kv0.y + qv0.z * kv0.z + qv0.w * kv0.w
                    + qv1.x * kv1.x + qv1.y * kv1.y + qv1.z * kv1.z + qv1.w * kv1.w
                    + qv2.x * kv2.x + qv2.y * kv2.y + qv2.z * kv2.z + qv2.w * kv2.w
                    + qv3.x * kv3.x + qv3.y * kv3.y + qv3.z * kv3.z + qv3.w * kv3.w;
            float s = kScaleQK * d + kScaleB * b_bq[size_t(k) * 12] + 1e5f * (mq * mask[k] - 1.0f);
            srow[simd_id][k] = s;
            mx = max(mx, s);
        }
        mx = simd_max(mx);
        float sum = 0.0f;
        for (int k = lane; k < p.N; k += 32) {
            float e = exp(srow[simd_id][k] - mx);
            srow[simd_id][k] = e;
            sum += e;
        }
        sum = simd_sum(sum);
        float inv_sum = 1.0f / sum;
        for (int k = lane; k < p.N; k += 32) {
            row[k] = srow[simd_id][k] * inv_sum;
        }
    } else {
        for (int k = lane; k < p.N; k += 32) {
            device const float4* k4 = (device const float4*)(kv_b + size_t(k) * 384);
            float4 kv0 = k4[0], kv1 = k4[1], kv2 = k4[2], kv3 = k4[3];
            float d = qv0.x * kv0.x + qv0.y * kv0.y + qv0.z * kv0.z + qv0.w * kv0.w
                    + qv1.x * kv1.x + qv1.y * kv1.y + qv1.z * kv1.z + qv1.w * kv1.w
                    + qv2.x * kv2.x + qv2.y * kv2.y + qv2.z * kv2.z + qv2.w * kv2.w
                    + qv3.x * kv3.x + qv3.y * kv3.y + qv3.z * kv3.z + qv3.w * kv3.w;
            float s = kScaleQK * d + kScaleB * b_bq[size_t(k) * 12] + 1e5f * (mq * mask[k] - 1.0f);
            row[k] = s;
            mx = max(mx, s);
        }
        mx = simd_max(mx);
        float sum = 0.0f;
        for (int k = lane; k < p.N; k += 32) {
            float e = exp(row[k] - mx);
            row[k] = e;
            sum += e;
        }
        sum = simd_sum(sum);
        float inv_sum = 1.0f / sum;
        for (int k = lane; k < p.N; k += 32) {
            row[k] *= inv_sum;
        }
    }
}

kernel void genie3_reduced_ipa_v_out_kernel(
    device const float* attn [[buffer(0)]],
    device const float* kv_all [[buffer(1)]],
    device float* concat_out [[buffer(2)]],
    constant IpaDimsParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
    size_t wid = size_t(tg_id) * 4 + size_t(simd_id);
    int lane = int(simd_lane);
    if (wid >= size_t(p.B) * size_t(p.N) * 12 || lane >= 16) return;
    int h = int(wid % 12);
    size_t bq = wid / 12;
    int b = int(bq / size_t(p.N));

    device const float* a = attn + wid * size_t(p.N);
    device const float* v_b = kv_all + size_t(b) * size_t(p.N) * 384 + size_t(h) * 32 + 16 + size_t(lane);
    float acc = 0.0f;
    for (int k = 0; k < p.N; ++k) {
        acc += a[k] * v_b[size_t(k) * 384];
    }
    concat_out[bq * 1728 + size_t(h) * 16 + size_t(lane)] = acc;
}

inline void apply_rigid(device const float* f, float px, float py, float pz,
                        thread float& ox, thread float& oy, thread float& oz) {
    ox = f[0] * px + f[1] * py + f[2] * pz + f[9];
    oy = f[3] * px + f[4] * py + f[5] * pz + f[10];
    oz = f[6] * px + f[7] * py + f[8] * pz + f[11];
}

inline void invert_apply_rigid(device const float* f, float gx, float gy, float gz,
                               thread float& ox, thread float& oy, thread float& oz) {
    float dx = gx - f[9];
    float dy = gy - f[10];
    float dz = gz - f[11];
    ox = f[0] * dx + f[3] * dy + f[6] * dz;
    oy = f[1] * dx + f[4] * dy + f[7] * dz;
    oz = f[2] * dx + f[5] * dy + f[8] * dz;
}

struct BnParams {
    uint64_t BN;
};

kernel void genie3_ipa_transform_points_kernel(
    device const float* q_raw [[buffer(0)]],
    device const float* kv_raw [[buffer(1)]],
    device const float* frames [[buffer(2)]],
    device float* q_pts [[buffer(3)]],
    device float* k_pts [[buffer(4)]],
    device float* v_pts [[buffer(5)]],
    constant BnParams& p [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
    size_t tok = size_t(tg_id);
    if (tok >= p.BN) return;
    int t = int(tid);  // 0..191
    device const float* f = frames + tok * 12;

    if (t < 48) {
        device const float* qr = q_raw + tok * 144;
        float ox, oy, oz;
        apply_rigid(f, qr[t], qr[48 + t], qr[96 + t], ox, oy, oz);
        device float* dst = q_pts + tok * 144 + size_t(t) * 3;
        dst[0] = ox; dst[1] = oy; dst[2] = oz;
    } else if (t < 192) {
        int idx = t - 48;
        device const float* kvr = kv_raw + tok * 432;
        float ox, oy, oz;
        apply_rigid(f, kvr[idx], kvr[144 + idx], kvr[288 + idx], ox, oy, oz);
        int h = idx / 12;
        int pt = idx - h * 12;
        if (pt < 4) {
            device float* dst = k_pts + tok * 144 + size_t(h * 4 + pt) * 3;
            dst[0] = ox; dst[1] = oy; dst[2] = oz;
        } else {
            device float* dst = v_pts + tok * 288 + size_t(h * 8 + (pt - 4)) * 3;
            dst[0] = ox; dst[1] = oy; dst[2] = oz;
        }
    }
}

// Full IPA attention weights: 1 simdgroup per (b, q, h); 4 simdgroups/TG (tg_size=128)
kernel void genie3_full_ipa_attn_kernel(
    device const float* q_all [[buffer(0)]],
    device const float* kv_all [[buffer(1)]],
    device const float* q_pts [[buffer(2)]],
    device const float* k_pts [[buffer(3)]],
    device const float* b_all [[buffer(4)]],
    device const float* gamma [[buffer(5)]],
    device const float* mask [[buffer(6)]],
    device float* attn_out [[buffer(7)]],
    constant IpaDimsParams& p [[buffer(8)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup float srow[4][512];
    size_t wid = size_t(tg_id) * 4 + size_t(simd_id);
    int lane = int(simd_lane);
    if (wid >= size_t(p.B) * size_t(p.N) * 12) return;

    int h = int(wid % 12);
    size_t bq = wid / 12;
    int b = int(bq / size_t(p.N));
    int q = int(bq - size_t(b) * size_t(p.N));

    device const float4* q4 = (device const float4*)(q_all + (bq * 12 + size_t(h)) * 16);
    float4 qv0 = q4[0], qv1 = q4[1], qv2 = q4[2], qv3 = q4[3];

    device const float4* qp4 = (device const float4*)(q_pts + (bq * 12 + size_t(h)) * 12);
    float4 qp0 = qp4[0], qp1 = qp4[1], qp2 = qp4[2];

    float gh = gamma[h];
    float mq = mask[q];
    constexpr float kScaleQK = 0.14433756729740643f;
    constexpr float kScaleB  = 0.57735026918962573f;

    device float* row = attn_out + wid * size_t(p.N);
    device const float* kv_b = kv_all + size_t(b) * size_t(p.N) * 384 + size_t(h) * 32;
    device const float* kp_b = k_pts + size_t(b) * size_t(p.N) * 144 + size_t(h) * 12;
    device const float* b_bq = b_all + (size_t(b) * size_t(p.N) + size_t(q)) * size_t(p.N) * 12 + size_t(h);

    float mx = -1e30f;
    if (p.N <= 512) {
        for (int k = lane; k < p.N; k += 32) {
            device const float4* k4 = (device const float4*)(kv_b + size_t(k) * 384);
            float4 kv0 = k4[0], kv1 = k4[1], kv2 = k4[2], kv3 = k4[3];
            float d = qv0.x * kv0.x + qv0.y * kv0.y + qv0.z * kv0.z + qv0.w * kv0.w
                    + qv1.x * kv1.x + qv1.y * kv1.y + qv1.z * kv1.z + qv1.w * kv1.w
                    + qv2.x * kv2.x + qv2.y * kv2.y + qv2.z * kv2.z + qv2.w * kv2.w
                    + qv3.x * kv3.x + qv3.y * kv3.y + qv3.z * kv3.z + qv3.w * kv3.w;

            device const float4* kp4 = (device const float4*)(kp_b + size_t(k) * 144);
            float4 kp0 = kp4[0], kp1 = kp4[1], kp2 = kp4[2];
            float d2 = 0.0f;
            float dx, dy, dz;
            dx = qp0.x - kp0.x; dy = qp0.y - kp0.y; dz = qp0.z - kp0.z; d2 += dx * dx + dy * dy + dz * dz;
            dx = qp0.w - kp0.w; dy = qp1.x - kp1.x; dz = qp1.y - kp1.y; d2 += dx * dx + dy * dy + dz * dz;
            dx = qp1.z - kp1.z; dy = qp1.w - kp1.w; dz = qp2.x - kp2.x; d2 += dx * dx + dy * dy + dz * dz;
            dx = qp2.y - kp2.y; dy = qp2.z - kp2.z; dz = qp2.w - kp2.w; d2 += dx * dx + dy * dy + dz * dz;

            float s = kScaleQK * d + kScaleB * b_bq[size_t(k) * 12] - 0.5f * gh * d2
                    + 1e5f * (mq * mask[k] - 1.0f);
            srow[simd_id][k] = s;
            mx = max(mx, s);
        }
        mx = simd_max(mx);
        float sum = 0.0f;
        for (int k = lane; k < p.N; k += 32) {
            float e = exp(srow[simd_id][k] - mx);
            srow[simd_id][k] = e;
            sum += e;
        }
        sum = simd_sum(sum);
        float inv_sum = 1.0f / sum;
        for (int k = lane; k < p.N; k += 32) {
            row[k] = srow[simd_id][k] * inv_sum;
        }
    } else {
        for (int k = lane; k < p.N; k += 32) {
            device const float4* k4 = (device const float4*)(kv_b + size_t(k) * 384);
            float4 kv0 = k4[0], kv1 = k4[1], kv2 = k4[2], kv3 = k4[3];
            float d = qv0.x * kv0.x + qv0.y * kv0.y + qv0.z * kv0.z + qv0.w * kv0.w
                    + qv1.x * kv1.x + qv1.y * kv1.y + qv1.z * kv1.z + qv1.w * kv1.w
                    + qv2.x * kv2.x + qv2.y * kv2.y + qv2.z * kv2.z + qv2.w * kv2.w
                    + qv3.x * kv3.x + qv3.y * kv3.y + qv3.z * kv3.z + qv3.w * kv3.w;

            device const float4* kp4 = (device const float4*)(kp_b + size_t(k) * 144);
            float4 kp0 = kp4[0], kp1 = kp4[1], kp2 = kp4[2];
            float d2 = 0.0f;
            float dx, dy, dz;
            dx = qp0.x - kp0.x; dy = qp0.y - kp0.y; dz = qp0.z - kp0.z; d2 += dx * dx + dy * dy + dz * dz;
            dx = qp0.w - kp0.w; dy = qp1.x - kp1.x; dz = qp1.y - kp1.y; d2 += dx * dx + dy * dy + dz * dz;
            dx = qp1.z - kp1.z; dy = qp1.w - kp1.w; dz = qp2.x - kp2.x; d2 += dx * dx + dy * dy + dz * dz;
            dx = qp2.y - kp2.y; dy = qp2.z - kp2.z; dz = qp2.w - kp2.w; d2 += dx * dx + dy * dy + dz * dz;

            float s = kScaleQK * d + kScaleB * b_bq[size_t(k) * 12] - 0.5f * gh * d2
                    + 1e5f * (mq * mask[k] - 1.0f);
            row[k] = s;
            mx = max(mx, s);
        }
        mx = simd_max(mx);
        float sum = 0.0f;
        for (int k = lane; k < p.N; k += 32) {
            float e = exp(row[k] - mx);
            row[k] = e;
            sum += e;
        }
        sum = simd_sum(sum);
        float inv_sum = 1.0f / sum;
        for (int k = lane; k < p.N; k += 32) {
            row[k] *= inv_sum;
        }
    }
}

// Full IPA scalar + point output: 1 simdgroup per (b, q, h); 4 simdgroups/TG (tg_size=128)
kernel void genie3_full_ipa_scalar_point_out_kernel(
    device const float* attn [[buffer(0)]],
    device const float* kv_all [[buffer(1)]],
    device const float* v_pts [[buffer(2)]],
    device const float* frames [[buffer(3)]],
    device float* concat_out [[buffer(4)]],
    constant IpaDimsParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sp[4][24];
    size_t wid = size_t(tg_id) * 4 + size_t(simd_id);
    int lane = int(simd_lane);
    if (wid >= size_t(p.B) * size_t(p.N) * 12) return;

    int h = int(wid % 12);
    size_t bq = wid / 12;
    int b = int(bq / size_t(p.N));

    device const float* a = attn + wid * size_t(p.N);
    device const float* p0 = (lane < 16)
        ? (kv_all + size_t(b) * size_t(p.N) * 384 + size_t(h) * 32 + 16 + size_t(lane))
        : (v_pts + size_t(b) * size_t(p.N) * 288 + size_t(h) * 24 + size_t(lane - 16));
    device const float* p1 = v_pts + size_t(b) * size_t(p.N) * 288 + size_t(h) * 24 + size_t(lane - 8);
    int st0 = (lane < 16) ? 384 : 288;
    int st1 = 288;

    float g0 = 0.0f, g1 = 0.0f;
    for (int k = 0; k < p.N; ++k) {
        float ak = a[k];
        g0 += ak * p0[size_t(k) * size_t(st0)];
        if (lane >= 24) g1 += ak * p1[size_t(k) * size_t(st1)];
    }

    device float* dst = concat_out + bq * 2112;
    if (lane < 16) {
        dst[h * 16 + lane] = g0;
    } else {
        sp[simd_id][lane - 16] = g0;
    }
    if (lane >= 24) {
        sp[simd_id][lane - 8] = g1;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (lane < 8) {
        int pt = lane;
        float lx, ly, lz;
        invert_apply_rigid(frames + bq * 12,
                           sp[simd_id][pt * 3 + 0], sp[simd_id][pt * 3 + 1], sp[simd_id][pt * 3 + 2],
                           lx, ly, lz);
        int idx = h * 8 + pt;
        dst[192 + idx]       = lx;
        dst[192 + 96 + idx]  = ly;
        dst[192 + 192 + idx] = lz;
        dst[192 + 288 + idx] = sqrt(lx * lx + ly * ly + lz * lz + 1e-8f);
    }
}

// --- BackboneUpdate + SE(3) Frame Composition ---

kernel void genie3_backbone_update_compose_kernel(
    device const float* params [[buffer(0)]],
    device float* frames [[buffer(1)]],
    constant BnParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    size_t idx = size_t(gid);
    if (idx >= p.BN) return;

    device const float* pr = params + idx * 6;
    float b = pr[0], c = pr[1], d = pr[2];
    float tx = pr[3], ty = pr[4], tz = pr[5];

    float inv_n = 1.0f / sqrt(1.0f + b * b + c * c + d * d);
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

    device float* f = frames + idx * 12;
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

kernel void genie3_extract_frame_trans_kernel(
    device const float* frames [[buffer(0)]],
    device float* trans_out [[buffer(1)]],
    constant BnParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    size_t idx = size_t(gid);
    if (idx >= p.BN) return;
    device const float* f = frames + idx * 12 + 9;
    device float* o = trans_out + idx * 3;
    o[0] = f[0];
    o[1] = f[1];
    o[2] = f[2];
}

// --- DDIM / DDPM Reverse Step & t=1 Noise Kernels ---

struct DdimStepParams {
    int32_t B;
    int32_t N;
    float sqrt_ac_s;
    float sqrt_1m_ac_s;
    float sqrt_ac_t;
    float dir_coeff;
    float noise_coeff;
    int32_t has_noise;
    int32_t is_final;
};

kernel void genie3_ddim_step_kernel(
    device const float* xs [[buffer(0)]],
    device const float* pred_xl [[buffer(1)]],
    device const float* noise [[buffer(2)]],
    device const int32_t* atom_mask [[buffer(3)]],
    device float* xt_out [[buffer(4)]],
    constant DdimStepParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    size_t idx = size_t(gid);
    size_t total = size_t(p.B) * size_t(p.N) * 3;
    if (idx >= total) return;
    int tok = int((idx / 3) % size_t(p.N));
    float m = (atom_mask[tok] != 0) ? 1.0f : 0.0f;

    float x = xs[idx];
    float zs = x - pred_xl[idx];
    float x0 = ((x - p.sqrt_1m_ac_s * zs) / p.sqrt_ac_s) * m;

    if (p.is_final != 0) {
        xt_out[idx] = x0;
    } else {
        float eps = (p.has_noise != 0 && p.noise_coeff != 0.0f) ? noise[idx] : 0.0f;
        xt_out[idx] = p.sqrt_ac_t * x0 + p.dir_coeff * zs + p.noise_coeff * eps;
    }
}

struct DdpmStepParams {
    int32_t B;
    int32_t N;
    float inv_sqrt_alpha_s;
    float w_z;
    float noise_coeff;
    int32_t has_noise;
    int32_t is_final;
};

kernel void genie3_ddpm_step_kernel(
    device const float* xs [[buffer(0)]],
    device const float* pred_xl [[buffer(1)]],
    device const float* noise [[buffer(2)]],
    device const int32_t* atom_mask [[buffer(3)]],
    device float* xt_out [[buffer(4)]],
    constant DdpmStepParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    size_t idx = size_t(gid);
    size_t total = size_t(p.B) * size_t(p.N) * 3;
    if (idx >= total) return;
    int tok = int((idx / 3) % size_t(p.N));
    float m = (atom_mask[tok] != 0) ? 1.0f : 0.0f;

    float x = xs[idx];
    float zs = x - pred_xl[idx];
    float mean = p.inv_sqrt_alpha_s * (x - p.w_z * zs) * m;
    if (p.is_final != 0) {
        xt_out[idx] = mean;
    } else {
        float eps = (p.has_noise != 0 && p.noise_coeff != 0.0f) ? noise[idx] : 0.0f;
        xt_out[idx] = (mean + p.noise_coeff * eps) * m;
    }
}

struct NoiseT1Params {
    int32_t B;
    int32_t N;
    float sqrt_ac1;
    float sqrt_1m_ac1;
};

kernel void genie3_add_noise_t1_kernel(
    device const float* x0 [[buffer(0)]],
    device const float* noise [[buffer(1)]],
    device const int32_t* atom_mask [[buffer(2)]],
    device float* x_out [[buffer(3)]],
    constant NoiseT1Params& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    size_t idx = size_t(gid);
    size_t total = size_t(p.B) * size_t(p.N) * 3;
    if (idx >= total) return;
    int tok = int((idx / 3) % size_t(p.N));
    float m = (atom_mask[tok] != 0) ? 1.0f : 0.0f;
    x_out[idx] = (p.sqrt_ac1 * x0[idx] + p.sqrt_1m_ac1 * noise[idx]) * m;
}
