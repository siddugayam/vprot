#include <metal_stdlib>
#include "common_math.metal"
using namespace metal;

constant float kRmsNormEps = 1.1920928955078125e-7f;
constant float kSigmaData = 16.0f;
constant float kTwoPi = 6.28318530717958647692f;
constant int kCz = 128;
constant int kCAtomPair = 16;
constant int kCTEmbed = 256;
constant int kRMax = 32;
constant int kSMax = 2;
constant int kNumTokPosBins = 67;
constant int kRpeInDim = 141;
constant int kDistoBins = 65;

inline float rfd3_sigmoid(float x) { return vprot_sigmoid(x); }
inline float rfd3_silu(float x) { return vprot_silu(x); }

// ============================================================================
// Parameter Structs (8-byte fields first for guaranteed C++/MSL ABI parity)
// ============================================================================

struct Rfd3ElemParams {
    uint64_t total;
    uint64_t stride;
};

struct Rfd3NormParams {
    uint32_t rows;
    uint32_t cols;
    int32_t has_weight;
    int32_t pad;
};

struct Rfd3OuterSumParams {
    int32_t N;
    int32_t C;
};

struct Rfd3TokZToPllParams {
    int32_t L;
    int32_t I;
    int32_t C;
    int32_t pad;
};

struct Rfd3Concat2Params {
    uint64_t rows;
    uint32_t D;
    uint32_t pad;
};

struct Rfd3RpeParams {
    int32_t I;
    int32_t has_cyclic;
    int32_t cyclic_asym_id;
    int32_t cyclic_length;
};

struct Rfd3PosPairParams {
    int32_t N;
    int32_t C;
    int32_t has_extra_ok;
    int32_t pad;
};

struct Rfd3MotifDistParams {
    int32_t L;
    int32_t pad;
};

struct Rfd3PairPoolParams {
    int32_t L;
    int32_t I;
};

struct Rfd3GatherTokAtomParams {
    int32_t L;
    int32_t C;
};

struct Rfd3GatherCaParams {
    int32_t B;
    int32_t L;
    int32_t I;
    int32_t pad;
};

struct Rfd3DteConcatParams {
    int32_t B;
    int32_t I;
    int32_t has_x_self;
    int32_t pad;
};

struct Rfd3TimeParams {
    int32_t B;
    int32_t N;
    int32_t C;
    float t_scalar;
};

struct Rfd3ScatterMeanParams {
    int32_t B;
    int32_t L;
    int32_t I;
    int32_t C;
};

struct Rfd3GcaParams {
    int32_t B;
    int32_t I;
    int32_t L;
    int32_t pad;
};

struct Rfd3SparseIdxParams {
    int32_t B;
    int32_t N;
    int32_t K;
    int32_t n_seq_neigh;
    int32_t k_intra;
    int32_t k_inter;
};

struct Rfd3AttnParams {
    int32_t B;
    int32_t N;
    int32_t K;
    int32_t pad;
};

struct Rfd3SeqDecodeParams {
    int32_t B;
    int32_t I;
};

struct Rfd3NoiseParams {
    uint64_t seed;
    int32_t B;
    int32_t L;
    float scale;
    uint32_t step_id;
};

struct Rfd3EdmUpdateParams {
    int32_t B;
    int32_t L;
    int32_t L_ref;
    int32_t has_ref;
    float t_hat;
    float d_t;
    float step_scale;
    float cfg_scale;
};

struct Rfd3StripCoordsParams {
    int32_t B;
    int32_t L;
    int32_t L_ref;
    int32_t pad;
};

struct Rfd3SymParams {
    int32_t B;
    int32_t L;
    int32_t do_com_center;
    int32_t pad;
};

// ============================================================================
// Basic Elementwise Kernels
// ============================================================================

kernel void rfd3_add_bcast_batch_kernel(
    device const float* base [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant Rfd3ElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx = uint64_t(gid);
    if (idx < p.total) {
        dst[idx] += base[idx % p.stride];
    }
}

kernel void rfd3_copy_bcast_batch_kernel(
    device const float* base [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant Rfd3ElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx = uint64_t(gid);
    if (idx < p.total) {
        dst[idx] = base[idx % p.stride];
    }
}

kernel void rfd3_relu_kernel(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant Rfd3ElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx = uint64_t(gid);
    if (idx < p.total) {
        float v = x[idx];
        y[idx] = (v > 0.0f) ? v : 0.0f;
    }
}

// SwiGLU pair kernel consolidated into csrc/metal/common/common_ops.metal (`swiglu_pair_f32_kernel`).

kernel void rfd3_gated_residual_add_kernel(
    device float* dst [[buffer(0)]],
    device const float* src [[buffer(1)]],
    device const float* gate_pre [[buffer(2)]],
    constant Rfd3ElemParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx = uint64_t(gid);
    if (idx < p.total) {
        dst[idx] += rfd3_sigmoid(gate_pre[idx]) * src[idx];
    }
}

kernel void rfd3_concat_last2_kernel(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant Rfd3Concat2Params& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx = uint64_t(gid);
    uint64_t total = p.rows * uint64_t(p.D);
    if (idx >= total) return;
    uint64_t r = idx / uint64_t(p.D);
    uint64_t c = idx % uint64_t(p.D);
    uint64_t dst_row = r * uint64_t(2u * p.D);
    out[dst_row + c] = a[idx];
    out[dst_row + uint64_t(p.D) + c] = b[idx];
}

// ============================================================================
// Fused AdaLN (RMSNorm consolidated into csrc/metal/common/common_ops.metal: `rmsnorm_f32_kernel`)
// ============================================================================

kernel void rfd3_adaln_apply_kernel(
    device const float* a [[buffer(0)]],
    device const float* gain_pre [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Rfd3NormParams& p [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
    if (r >= p.rows) return;
    uint64_t row_off = uint64_t(r) * uint64_t(p.cols);
    device const float* ar = a + row_off;
    device const float* gr = gain_pre + row_off;
    device const float* br = bias + row_off;
    device float* orow = out + row_off;

    float sum_sq = 0.0f;
    for (uint c = tid; c < p.cols; c += tg_size) {
        float v = ar[c];
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);

    threadgroup float smem[32];
    uint n_simd = tg_size >> 5;
    if (simd_lane == 0u) {
        smem[simd_id] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float val = (simd_lane < n_simd) ? smem[simd_lane] : 0.0f;
        val = simd_sum(val);
        if (simd_lane == 0u) {
            smem[0] = rsqrt(val / float(p.cols) + kRmsNormEps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = smem[0];

    for (uint c = tid; c < p.cols; c += tg_size) {
        orow[c] = rfd3_sigmoid(gr[c]) * (ar[c] * inv_rms) + br[c];
    }
}

// ============================================================================
// TokenInitializer Pair & Geometry Embedding Kernels
// ============================================================================

// Z_init[i, j, c] = zi_col[j, c] + zj_row[i, c]
kernel void rfd3_outer_sum_z_init_kernel(
    device const float* zi_col [[buffer(0)]],
    device const float* zj_row [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant Rfd3OuterSumParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx = uint64_t(gid);
    uint64_t N = uint64_t(p.N);
    uint64_t C = uint64_t(p.C);
    uint64_t total = N * N * C;
    if (idx >= total) return;
    uint64_t c = idx % C;
    uint64_t ij = idx / C;
    uint64_t j = ij % N;
    uint64_t i = ij / N;
    out[idx] = zi_col[j * C + c] + zj_row[i * C + c];
}

// P_LL[i, j, c] += pl_row[i, c] + pm_col[j, c]
kernel void rfd3_add_outer_sum_pll_kernel(
    device const float* pl_row [[buffer(0)]],
    device const float* pm_col [[buffer(1)]],
    device float* pll [[buffer(2)]],
    constant Rfd3OuterSumParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx = uint64_t(gid);
    uint64_t N = uint64_t(p.N);
    uint64_t C = uint64_t(p.C);
    uint64_t total = N * N * C;
    if (idx >= total) return;
    uint64_t c = idx % C;
    uint64_t ij = idx / C;
    uint64_t j = ij % N;
    uint64_t i = ij / N;
    pll[idx] += pl_row[i * C + c] + pm_col[j * C + c];
}

// P_LL[i, j, c] += z_proj[tok[i], tok[j], c]
kernel void rfd3_add_token_z_to_pll_kernel(
    device const float* z_proj [[buffer(0)]],
    device const int32_t* tok_idx [[buffer(1)]],
    device float* pll [[buffer(2)]],
    constant Rfd3TokZToPllParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx = uint64_t(gid);
    uint64_t L = uint64_t(p.L);
    uint64_t I = uint64_t(p.I);
    uint64_t C = uint64_t(p.C);
    uint64_t total = L * L * C;
    if (idx >= total) return;
    uint64_t c = idx % C;
    uint64_t ij = idx / C;
    uint64_t j = ij % L;
    uint64_t i = ij / L;
    uint64_t ti = uint64_t(tok_idx[i]);
    uint64_t tj = uint64_t(tok_idx[j]);
    pll[idx] += z_proj[(ti * I + tj) * C + c];
}

kernel void rfd3_build_rpe_features_kernel(
    device const int32_t* asym_id [[buffer(0)]],
    device const int32_t* entity_id [[buffer(1)]],
    device const int32_t* residue_index [[buffer(2)]],
    device const int32_t* token_index [[buffer(3)]],
    device const int32_t* sym_id [[buffer(4)]],
    device const uint8_t* unidx_mask [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant Rfd3RpeParams& p [[buffer(7)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t ij = uint64_t(gid);
    uint64_t I = uint64_t(p.I);
    if (ij >= I * I) return;
    int i = int(ij / I);
    int j = int(ij % I);
    device float* row = out + ij * uint64_t(kRpeInDim);
    for (int k = 0; k < kRpeInDim; ++k) row[k] = 0.0f;

    bool same_chain = (asym_id[i] == asym_id[j]);
    bool same_entity = (entity_id[i] == entity_id[j]);
    bool same_res = (residue_index[i] == residue_index[j]);

    int res_off = residue_index[i] - residue_index[j];
    if (p.has_cyclic != 0 && asym_id[i] == p.cyclic_asym_id &&
        asym_id[j] == p.cyclic_asym_id && p.cyclic_length > 0) {
        if (2 * res_off > p.cyclic_length) res_off -= p.cyclic_length;
        else if (2 * res_off < -p.cyclic_length) res_off += p.cyclic_length;
    }

    int d_res = same_chain ? max(0, min(2 * kRMax, res_off + kRMax)) : (2 * kRMax + 1);
    int tok_off = token_index[i] - token_index[j] + kRMax;
    int d_tok = (same_chain && same_res) ? max(0, min(2 * kRMax, tok_off)) : (2 * kRMax + 1);
    int sym_off = sym_id[i] - sym_id[j] + kSMax;
    int d_chain = same_entity ? max(0, min(2 * kSMax, sym_off)) : (2 * kSMax + 1);

    if (unidx_mask[ij] != 0u) {
        d_res = kNumTokPosBins - 1;
        d_tok = kNumTokPosBins - 1;
    }

    row[d_res] = 1.0f;
    row[kNumTokPosBins + d_tok] = 1.0f;
    row[2 * kNumTokPosBins] = same_entity ? 1.0f : 0.0f;
    row[2 * kNumTokPosBins + 1 + d_chain] = 1.0f;
}

kernel void rfd3_add_pos_pair_dist_embed_kernel(
    device const float* pos [[buffer(0)]],
    device const int32_t* uid [[buffer(1)]],
    device const uint8_t* extra_ok [[buffer(2)]],
    device const float* w_inv [[buffer(3)]],
    device const float* w_val [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant Rfd3PosPairParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx = uint64_t(gid);
    uint64_t N = uint64_t(p.N);
    uint64_t C = uint64_t(p.C);
    if (idx >= N * N * C) return;
    int c = int(idx % C);
    uint64_t ij = idx / C;
    int j = int(ij % N);
    int i = int(ij / N);
    if (uid[i] != uid[j]) return;
    if (p.has_extra_ok != 0 && (extra_ok[i] == 0u || extra_ok[j] == 0u)) return;
    float dx = pos[i * 3 + 0] - pos[j * 3 + 0];
    float dy = pos[i * 3 + 1] - pos[j * 3 + 1];
    float dz = pos[i * 3 + 2] - pos[j * 3 + 2];
    float dist = sqrt(dx * dx + dy * dy + dz * dz);
    float norm2 = fmax(dist * dist, 1e-6f);
    float inv_dist = 1.0f / (1.0f + norm2);
    out[idx] += inv_dist * w_inv[c] + w_val[c];
}

kernel void rfd3_sinusoidal_motif_dist_embed_kernel(
    device const float* motif_pos [[buffer(0)]],
    device const uint8_t* is_fixed [[buffer(1)]],
    device const float* w_proj [[buffer(2)]],
    device const float* w_val [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant Rfd3MotifDistParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t ij = uint64_t(gid);
    uint64_t L = uint64_t(p.L);
    if (ij >= L * L) return;
    int i = int(ij / L);
    int j = int(ij % L);
    device float* dst = out + ij * uint64_t(kCAtomPair);
    if (is_fixed[i] == 0u || is_fixed[j] == 0u) {
        for (int c = 0; c < kCAtomPair; ++c) dst[c] = 0.0f;
        return;
    }
    float dx = motif_pos[i * 3 + 0] - motif_pos[j * 3 + 0];
    float dy = motif_pos[i * 3 + 1] - motif_pos[j * 3 + 1];
    float dz = motif_pos[i * 3 + 2] - motif_pos[j * 3 + 2];
    float dist = sqrt(dx * dx + dy * dy + dz * dz);

    float sc[64];
    constexpr float kNegLog10000Div32 = -9.210340371976184f / 32.0f;
    for (int f = 0; f < 32; ++f) {
        float freq = exp(kNegLog10000Div32 * float(f));
        float ang = dist * freq;
        float co;
        float s = sincos(ang, co);
        sc[f] = s;
        sc[32 + f] = co;
    }
    for (int c = 0; c < kCAtomPair; ++c) {
        device const float* wr = w_proj + c * 64;
        float acc = w_val[c];
        for (int k = 0; k < 64; ++k) {
            acc += wr[k] * sc[k];
        }
        dst[c] = acc;
    }
}

kernel void rfd3_pairwise_mean_pool_csr_kernel(
    device const float* pll_proc [[buffer(0)]],
    device const int32_t* csr_offsets [[buffer(1)]],
    device const int32_t* csr_indices [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Rfd3PairPoolParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx = uint64_t(gid);
    uint64_t I = uint64_t(p.I);
    uint64_t L = uint64_t(p.L);
    if (idx >= I * I * uint64_t(kCAtomPair)) return;
    int c = int(idx % uint64_t(kCAtomPair));
    uint64_t titj = idx / uint64_t(kCAtomPair);
    int tj = int(titj % I);
    int ti = int(titj / I);

    int a0 = csr_offsets[ti];
    int a1 = csr_offsets[ti + 1];
    int b0 = csr_offsets[tj];
    int b1 = csr_offsets[tj + 1];
    int cnt = (a1 - a0) * (b1 - b0);
    if (cnt <= 0) {
        out[idx] = 0.0f;
        return;
    }
    float acc = 0.0f;
    for (int ia = a0; ia < a1; ++ia) {
        int l1 = csr_indices[ia];
        uint64_t row_off = uint64_t(l1) * L;
        for (int ib = b0; ib < b1; ++ib) {
            int l2 = csr_indices[ib];
            acc += pll_proc[(row_off + uint64_t(l2)) * uint64_t(kCAtomPair) + uint64_t(c)];
        }
    }
    out[idx] = acc / float(cnt);
}

kernel void rfd3_add_gather_token_to_atom_kernel(
    device const float* base [[buffer(0)]],
    device const float* tok_feat [[buffer(1)]],
    device const int32_t* tok_idx [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Rfd3GatherTokAtomParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx = uint64_t(gid);
    uint64_t L = uint64_t(p.L);
    uint64_t C = uint64_t(p.C);
    if (idx >= L * C) return;
    uint64_t c = idx % C;
    uint64_t l = idx / C;
    uint64_t t = uint64_t(tok_idx[l]);
    out[idx] = base[idx] + tok_feat[t * C + c];
}

kernel void rfd3_gather_ca_coords_kernel(
    device const float* pos [[buffer(0)]],
    device const int32_t* ca_idx [[buffer(1)]],
    device float* ca_pos [[buffer(2)]],
    constant Rfd3GatherCaParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx = uint64_t(gid);
    uint64_t total = uint64_t(p.B) * uint64_t(p.I) * 3u;
    if (idx >= total) return;
    uint64_t d = idx % 3u;
    uint64_t bi = idx / 3u;
    uint64_t i = bi % uint64_t(p.I);
    uint64_t b = bi / uint64_t(p.I);
    uint64_t l = uint64_t(ca_idx[i]);
    ca_pos[idx] = pos[(b * uint64_t(p.L) + l) * 3u + d];
}

inline int rfd3_bucketize_65(float dist, float sigma) {
    float lo = 1.0f / sigma;
    float hi = 30.0f / sigma;
    if (dist <= lo) return 0;
    if (dist > hi) return 64;
    float step = (hi - lo) / 63.0f;
    int est = int(floor((dist - lo) / step));
    if (est < 0) est = 0;
    if (est > 63) est = 63;
    while (est < 64 && dist > (lo + float(est) * step)) ++est;
    while (est > 0 && dist <= (lo + float(est - 1) * step)) --est;
    return est;
}

kernel void rfd3_build_dte_z_concat_kernel(
    device const float* z_init [[buffer(0)]],
    device const float* r_unif_ca [[buffer(1)]],
    device const float* x_self_ca [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Rfd3DteConcatParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t bij = uint64_t(gid);
    uint64_t I = uint64_t(p.I);
    uint64_t total = uint64_t(p.B) * I * I;
    if (bij >= total) return;
    uint64_t j = bij % I;
    uint64_t bi = bij / I;
    uint64_t i = bi % I;
    uint64_t b = bi / I;

    constexpr int kOutDim = kCz + 2 * kDistoBins;
    device float* dst = out + bij * uint64_t(kOutDim);
    device const float* zs = z_init + (i * I + j) * uint64_t(kCz);
    for (int c = 0; c < kCz; ++c) dst[c] = zs[c];
    for (int c = kCz; c < kOutDim; ++c) dst[c] = 0.0f;

    device const float* ri = r_unif_ca + (b * I + i) * 3u;
    device const float* rj = r_unif_ca + (b * I + j) * 3u;
    float dx = ri[0] - rj[0], dy = ri[1] - rj[1], dz = ri[2] - rj[2];
    int b1 = rfd3_bucketize_65(sqrt(dx * dx + dy * dy + dz * dz), kSigmaData);
    dst[kCz + b1] = 1.0f;

    if (p.has_x_self != 0) {
        device const float* si = x_self_ca + (b * I + i) * 3u;
        device const float* sj = x_self_ca + (b * I + j) * 3u;
        float sx = si[0] - sj[0], sy = si[1] - sj[1], sz = si[2] - sj[2];
        int b2 = rfd3_bucketize_65(sqrt(sx * sx + sy * sy + sz * sz), 1.0f);
        dst[kCz + kDistoBins + b2] = 1.0f;
    }
}

// ============================================================================
// Diffusion Time Embedding, Scaling, Scatter Mean
// ============================================================================

kernel void rfd3_fourier_time_embed_kernel(
    device const uint8_t* is_fixed [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* b_vec [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Rfd3TimeParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx = uint64_t(gid);
    uint64_t total = uint64_t(p.B) * uint64_t(p.N) * uint64_t(kCTEmbed);
    if (idx >= total) return;
    int c = int(idx % uint64_t(kCTEmbed));
    uint64_t bn = idx / uint64_t(kCTEmbed);
    int n = int(bn % uint64_t(p.N));
    float t_val = (is_fixed[n] != 0u) ? 0.0f : p.t_scalar;
    float log_t = 0.25f * log(fmax(t_val, 1e-20f) / kSigmaData);
    out[idx] = cos(kTwoPi * (log_t * w[c] + b_vec[c]));
}

kernel void rfd3_add_masked_time_kernel(
    device float* dst [[buffer(0)]],
    device const float* src [[buffer(1)]],
    device const uint8_t* is_fixed [[buffer(2)]],
    constant Rfd3TimeParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx = uint64_t(gid);
    uint64_t total = uint64_t(p.B) * uint64_t(p.N) * uint64_t(p.C);
    if (idx >= total) return;
    int n = int((idx / uint64_t(p.C)) % uint64_t(p.N));
    float t_val = (is_fixed[n] != 0u) ? 0.0f : p.t_scalar;
    if (t_val > 0.0f) {
        dst[idx] += src[idx];
    }
}

kernel void rfd3_scale_positions_in_kernel(
    device const float* x_noisy [[buffer(0)]],
    device const uint8_t* is_fixed [[buffer(1)]],
    device float* r_uniform [[buffer(2)]],
    device float* r_noisy [[buffer(3)]],
    constant Rfd3TimeParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx = uint64_t(gid);
    uint64_t total = uint64_t(p.B) * uint64_t(p.N) * 3u;
    if (idx >= total) return;
    int l = int((idx / 3u) % uint64_t(p.N));
    float t = p.t_scalar;
    float t_l = (is_fixed[l] != 0u) ? 0.0f : t;
    float x = x_noisy[idx];
    r_uniform[idx] = x * rsqrt(t * t + kSigmaData * kSigmaData);
    r_noisy[idx] = x * rsqrt(t_l * t_l + kSigmaData * kSigmaData);
}

kernel void rfd3_scale_positions_out_kernel(
    device const float* r_update [[buffer(0)]],
    device const float* x_noisy [[buffer(1)]],
    device const uint8_t* is_fixed [[buffer(2)]],
    device float* x_out [[buffer(3)]],
    constant Rfd3TimeParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx = uint64_t(gid);
    uint64_t total = uint64_t(p.B) * uint64_t(p.N) * 3u;
    if (idx >= total) return;
    int l = int((idx / 3u) % uint64_t(p.N));
    float t_l = (is_fixed[l] != 0u) ? 0.0f : p.t_scalar;
    float s2 = kSigmaData * kSigmaData;
    float denom = s2 + t_l * t_l;
    float c_skip = s2 / denom;
    float c_out = (kSigmaData * t_l) * rsqrt(denom);
    x_out[idx] = c_skip * x_noisy[idx] + c_out * r_update[idx];
}

kernel void rfd3_scatter_mean_csr_kernel(
    device const float* in_atoms [[buffer(0)]],
    device const int32_t* csr_offsets [[buffer(1)]],
    device const int32_t* csr_indices [[buffer(2)]],
    device float* out_toks [[buffer(3)]],
    constant Rfd3ScatterMeanParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx = uint64_t(gid);
    uint64_t I = uint64_t(p.I);
    uint64_t L = uint64_t(p.L);
    uint64_t C = uint64_t(p.C);
    if (idx >= uint64_t(p.B) * I * C) return;
    uint64_t c = idx % C;
    uint64_t bi = idx / C;
    int t = int(bi % I);
    uint64_t b = bi / I;
    int a0 = csr_offsets[t];
    int a1 = csr_offsets[t + 1];
    int cnt = a1 - a0;
    if (cnt <= 0) {
        out_toks[idx] = 0.0f;
        return;
    }
    float acc = 0.0f;
    uint64_t b_off = b * L;
    for (int k = a0; k < a1; ++k) {
        uint64_t l = uint64_t(csr_indices[k]);
        acc += in_atoms[(b_off + l) * C + c];
    }
    out_toks[idx] = acc / float(cnt);
}

// ============================================================================
// Fused CSR Downcast & Split-Token Upcast GatedCrossAttention Kernels
// ============================================================================

kernel void rfd3_downcast_gca_attn_kernel(
    device const float* q_proj [[buffer(0)]],
    device const float* k_proj [[buffer(1)]],
    device const float* v_proj [[buffer(2)]],
    device const float* g_pre [[buffer(3)]],
    device const int32_t* csr_offsets [[buffer(4)]],
    device const int32_t* csr_indices [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant Rfd3GcaParams& p [[buffer(7)]],
    uint bh_t [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (bh_t >= uint(p.B * p.I * 4)) return;
    uint h = bh_t & 3u;
    uint bt = bh_t >> 2;
    int t = int(bt % uint(p.I));
    uint64_t b = uint64_t(bt / uint(p.I));

    int a0 = csr_offsets[t];
    int a1 = csr_offsets[t + 1];
    int cnt = a1 - a0;
    uint64_t q_off = (b * uint64_t(p.I) + uint64_t(t)) * 128u + uint64_t(h * 32u + lane);
    if (cnt <= 0) {
        out[q_off] = 0.0f;
        return;
    }

    constexpr float kScale = 0.17677669529663687f;
    float qv = q_proj[q_off] * kScale;
    uint64_t kv_base = b * uint64_t(p.L);

    float max_logit = -1e30f;
    for (int k = 0; k < cnt; ++k) {
        uint64_t l = uint64_t(csr_indices[a0 + k]);
        float kv = k_proj[(kv_base + l) * 128u + uint64_t(h * 32u + lane)];
        float dot = simd_sum(qv * kv);
        if (dot > max_logit) max_logit = dot;
    }

    float sum_exp = 0.0f;
    float acc = 0.0f;
    for (int k = 0; k < cnt; ++k) {
        uint64_t l = uint64_t(csr_indices[a0 + k]);
        uint64_t loff = (kv_base + l) * 128u + uint64_t(h * 32u + lane);
        float kv = k_proj[loff];
        float dot = simd_sum(qv * kv);
        float w = exp(dot - max_logit);
        sum_exp += w;
        acc += w * v_proj[loff];
    }
    float gv = rfd3_sigmoid(g_pre[q_off]);
    out[q_off] = (acc / sum_exp) * gv;
}

kernel void rfd3_upcast_gca_attn_kernel(
    device const float* q_proj [[buffer(0)]],
    device const float* k_proj [[buffer(1)]],
    device const float* v_proj [[buffer(2)]],
    device const float* g_pre [[buffer(3)]],
    device const int32_t* tok_idx [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant Rfd3GcaParams& p [[buffer(6)]],
    uint blh [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (blh >= uint(p.B * p.L * 4)) return;
    uint h = blh & 3u;
    uint bl = blh >> 2;
    int l = int(bl % uint(p.L));
    uint64_t b = uint64_t(bl / uint(p.L));

    int t = tok_idx[l];
    uint64_t q_off = (b * uint64_t(p.L) + uint64_t(l)) * 128u + uint64_t(h * 32u + lane);
    constexpr float kScale = 0.17677669529663687f;
    float qv = q_proj[q_off] * kScale;

    float logits[3];
    uint64_t kv_tok_base = (b * uint64_t(p.I) + uint64_t(t)) * 3u;
    for (int s = 0; s < 3; ++s) {
        float kv = k_proj[(kv_tok_base + uint64_t(s)) * 128u + uint64_t(h * 32u + lane)];
        logits[s] = simd_sum(qv * kv);
    }
    float mx = fmax(logits[0], fmax(logits[1], logits[2]));
    float w0 = exp(logits[0] - mx);
    float w1 = exp(logits[1] - mx);
    float w2 = exp(logits[2] - mx);
    float inv = 1.0f / (w0 + w1 + w2);
    float acc = w0 * v_proj[(kv_tok_base + 0u) * 128u + uint64_t(h * 32u + lane)] +
                w1 * v_proj[(kv_tok_base + 1u) * 128u + uint64_t(h * 32u + lane)] +
                w2 * v_proj[(kv_tok_base + 2u) * 128u + uint64_t(h * 32u + lane)];
    out[q_off] = (acc * inv) * rfd3_sigmoid(g_pre[q_off]);
}

// ============================================================================
// Deterministic GPU create_attention_indices (Bitonic Sort in Threadgroup Mem)
// ============================================================================

inline bool rfd3_pair_less(float d1, int i1, float d2, int i2) {
    return (d1 < d2) || (d1 == d2 && i1 < i2);
}

inline void rfd3_bitonic_sort_256_pairs(threadgroup float* s_d, threadgroup int* s_i, int tid) {
    for (int k = 2; k <= 256; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int block_idx = tid / j;
            int offset = tid % j;
            int a = block_idx * (2 * j) + offset;
            int b = a + j;
            bool asc = ((a & k) == 0);
            float da = s_d[a], db = s_d[b];
            int ia = s_i[a], ib = s_i[b];
            bool do_swap = asc ? rfd3_pair_less(db, ib, da, ia) : rfd3_pair_less(da, ia, db, ib);
            if (do_swap) {
                s_d[a] = db; s_i[a] = ib;
                s_d[b] = da; s_i[b] = ia;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

inline void rfd3_bitonic_sort_128_ints(threadgroup int* s_i, int tid) {
    for (int k = 2; k <= 128; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            if (tid < 64) {
                int block_idx = tid / j;
                int offset = tid % j;
                int a = block_idx * (2 * j) + offset;
                int b = a + j;
                bool asc = ((a & k) == 0);
                int ia = s_i[a], ib = s_i[b];
                if (asc ? (ib < ia) : (ia < ib)) {
                    s_i[a] = ib;
                    s_i[b] = ia;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void rfd3_fill_identity_indices_kernel(
    device int32_t* indices [[buffer(0)]],
    constant Rfd3SparseIdxParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx = uint64_t(gid);
    uint64_t N = uint64_t(p.N);
    uint64_t total = uint64_t(p.B) * N * N;
    if (idx < total) {
        indices[idx] = int32_t(idx % N);
    }
}

kernel void rfd3_sparse_attn_indices_regular_kernel(
    device const float* coords [[buffer(0)]],
    device const uint8_t* forced_mask [[buffer(1)]],
    device int32_t* out_indices [[buffer(2)]],
    constant Rfd3SparseIdxParams& p [[buffer(3)]],
    uint bi [[threadgroup_position_in_grid]],
    uint tid_u [[thread_position_in_threadgroup]]) {
    if (bi >= uint(p.B * p.N)) return;
    int i = int(bi % uint(p.N));
    uint64_t b = uint64_t(bi / uint(p.N));
    int tid = int(tid_u);

    threadgroup float s_d[256];
    threadgroup int s_i[256];

    device const float* xb = coords + b * uint64_t(p.N) * 3u;
    float xi = xb[i * 3 + 0];
    float yi = xb[i * 3 + 1];
    float zi = xb[i * 3 + 2];
    device const uint8_t* mask_row = forced_mask + uint64_t(i) * uint64_t(p.N);

    constexpr float kInf = 1e30f;
    s_d[tid] = kInf;
    s_i[tid] = 0x7fffffff;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int base = 0; base < p.N; base += 128) {
        int j = base + tid;
        if (j < p.N) {
            if (mask_row[j] != 0u) {
                s_d[128 + tid] = -2.0f;
                s_i[128 + tid] = j;
            } else {
                float dx = xi - xb[j * 3 + 0];
                float dy = yi - xb[j * 3 + 1];
                float dz = zi - xb[j * 3 + 2];
                s_d[128 + tid] = sqrt(dx * dx + dy * dy + dz * dz);
                s_i[128 + tid] = j;
            }
        } else {
            s_d[128 + tid] = kInf;
            s_i[128 + tid] = 0x7fffffff;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        rfd3_bitonic_sort_256_pairs(s_d, s_i, tid);
    }

    if (tid >= p.K) s_i[tid] = 0x7fffffff;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    rfd3_bitonic_sort_128_ints(s_i, tid);

    if (tid < p.K) {
        out_indices[(b * uint64_t(p.N) + uint64_t(i)) * uint64_t(p.K) + uint64_t(tid)] = s_i[tid];
    }
}

kernel void rfd3_sparse_attn_indices_interchain_kernel(
    device const float* coords [[buffer(0)]],
    device const int32_t* tok_idx [[buffer(1)]],
    device const int32_t* chain_id [[buffer(2)]],
    device const uint8_t* base_mask [[buffer(3)]],
    device int32_t* out_indices [[buffer(4)]],
    constant Rfd3SparseIdxParams& p [[buffer(5)]],
    uint bi [[threadgroup_position_in_grid]],
    uint tid_u [[thread_position_in_threadgroup]]) {
    if (bi >= uint(p.B * p.N)) return;
    int i = int(bi % uint(p.N));
    uint64_t b = uint64_t(bi / uint(p.N));
    int tid = int(tid_u);

    threadgroup float s_d[256];
    threadgroup int s_i[256];
    threadgroup int s_reserved[128];
    threadgroup uint8_t s_filled[128];

    device const float* xb = coords + b * uint64_t(p.N) * 3u;
    float xi = xb[i * 3 + 0];
    float yi = xb[i * 3 + 1];
    float zi = xb[i * 3 + 2];
    int ci = chain_id[i];
    int ti = tok_idx[i];
    device const uint8_t* bmask = base_mask + uint64_t(i) * uint64_t(p.N);
    constexpr float kInf = 1e30f;
    constexpr float kInterCutoff = 12.0f;

    s_d[tid] = kInf;
    s_i[tid] = 0x7fffffff;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int base = 0; base < p.N; base += 128) {
        int j = base + tid;
        float dval = kInf;
        int idxv = 0x7fffffff;
        if (j < p.N && bmask[j] != 0u && chain_id[j] != ci) {
            float dx = xi - xb[j * 3 + 0];
            float dy = yi - xb[j * 3 + 1];
            float dz = zi - xb[j * 3 + 2];
            float d = sqrt(dx * dx + dy * dy + dz * dz);
            if (d < kInterCutoff) {
                dval = d;
                idxv = j;
            }
        }
        s_d[128 + tid] = dval;
        s_i[128 + tid] = idxv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        rfd3_bitonic_sort_256_pairs(s_d, s_i, tid);
    }

    if (tid < p.k_inter) {
        s_reserved[tid] = s_i[tid];
        s_filled[tid] = (s_d[tid] < kInf * 0.5f) ? 1u : 0u;
    } else {
        s_reserved[tid] = -1;
        s_filled[tid] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    s_d[tid] = kInf;
    s_i[tid] = 0x7fffffff;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int base = 0; base < p.N; base += 128) {
        int j = base + tid;
        float dval = kInf;
        int idxv = 0x7fffffff;
        if (j < p.N && bmask[j] != 0u) {
            bool is_res = false;
            for (int r = 0; r < p.k_inter; ++r) {
                if (s_filled[r] != 0u && s_reserved[r] == j) { is_res = true; break; }
            }
            if (!is_res) {
                bool same = (chain_id[j] == ci);
                bool local = (abs(ti - tok_idx[j]) <= p.n_seq_neigh);
                if (same && local) {
                    dval = -1.0f;
                } else {
                    float dx = xi - xb[j * 3 + 0];
                    float dy = yi - xb[j * 3 + 1];
                    float dz = zi - xb[j * 3 + 2];
                    float d = sqrt(dx * dx + dy * dy + dz * dz);
                    dval = same ? d : (d + 1e6f);
                }
                idxv = j;
            }
        }
        s_d[128 + tid] = dval;
        s_i[128 + tid] = idxv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        rfd3_bitonic_sort_256_pairs(s_d, s_i, tid);
    }

    int chosen = 0x7fffffff;
    if (tid < p.k_intra) {
        chosen = s_i[tid];
    } else if (tid < p.K) {
        int r = tid - p.k_intra;
        chosen = (s_filled[r] != 0u) ? s_reserved[r] : s_i[tid];
    }
    s_i[tid] = chosen;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    rfd3_bitonic_sort_128_ints(s_i, tid);

    if (tid < p.K) {
        out_indices[(b * uint64_t(p.N) + uint64_t(i)) * uint64_t(p.K) + uint64_t(tid)] = s_i[tid];
    }
}

// ============================================================================
// LocalAttentionPairBias & Pairformer Attention Kernels
// ============================================================================

// Atom sparse pair-bias attention: c_a=128, H=4, d=32, c_pair=16, K<=128
kernel void rfd3_atom_sparse_pairbias_attn_kernel(
    device const float* q [[buffer(0)]],
    device const float* k_mat [[buffer(1)]],
    device const float* v_mat [[buffer(2)]],
    device const float* g_pre [[buffer(3)]],
    device const float* pll [[buffer(4)]],
    device const float* w_b [[buffer(5)]],
    device const int32_t* indices [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant Rfd3AttnParams& p [[buffer(8)]],
    uint blh [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (blh >= uint(p.B * p.N * 4)) return;
    uint h = blh & 3u;
    uint bl = blh >> 2;
    uint64_t L = uint64_t(p.N);
    uint64_t i = uint64_t(bl % uint(p.N));
    uint64_t b = uint64_t(bl / uint(p.N));

    threadgroup float s_logits[128];

    constexpr float kScale = 0.17677669529663687f;
    uint64_t b_off = b * L;
    uint64_t qi_off = (b_off + i) * 128u + uint64_t(h * 32u + lane);
    float qv = q[qi_off] * kScale;
    float wb_val = (lane < 16u) ? w_b[h * 16u + lane] : 0.0f;

    device const int32_t* idx_row = indices + (b_off + i) * uint64_t(p.K);
    uint64_t pll_row = i * L;

    float max_logit = -1e30f;
    for (int k = 0; k < p.K; ++k) {
        uint64_t j = uint64_t(idx_row[k]);
        float kv = k_mat[(b_off + j) * 128u + uint64_t(h * 32u + lane)];
        float dot = simd_sum(qv * kv);
        float pb_part = (lane < 16u) ? (pll[(pll_row + j) * 16u + uint64_t(lane)] * wb_val) : 0.0f;
        float pb = simd_sum(pb_part);
        float logit = dot + pb;
        if (lane == 0u) s_logits[k] = logit;
        if (logit > max_logit) max_logit = logit;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sum_exp = 0.0f;
    for (int k = int(lane); k < p.K; k += 32) {
        float e = exp(s_logits[k] - max_logit);
        s_logits[k] = e;
        sum_exp += e;
    }
    sum_exp = simd_sum(sum_exp);
    float inv_sum = 1.0f / sum_exp;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc = 0.0f;
    for (int k = 0; k < p.K; ++k) {
        uint64_t j = uint64_t(idx_row[k]);
        float w = s_logits[k] * inv_sum;
        acc += w * v_mat[(b_off + j) * 128u + uint64_t(h * 32u + lane)];
    }
    out[qi_off] = acc * rfd3_sigmoid(g_pre[qi_off]);
}

// Token local pair-bias attention: c_a=768, H=16, d=48, K<=128
kernel void rfd3_token_local_pairbias_attn_kernel(
    device const float* q [[buffer(0)]],
    device const float* k_mat [[buffer(1)]],
    device const float* v_mat [[buffer(2)]],
    device const float* g_pre [[buffer(3)]],
    device const float* b_iih [[buffer(4)]],
    device const int32_t* indices [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant Rfd3AttnParams& p [[buffer(7)]],
    uint bih [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (bih >= uint(p.B * p.N * 16)) return;
    uint h = bih & 15u;
    uint bi = bih >> 4;
    uint64_t I = uint64_t(p.N);
    uint64_t i = uint64_t(bi % uint(p.N));
    uint64_t b = uint64_t(bi / uint(p.N));

    threadgroup float s_logits[128];

    constexpr float kScale = 0.14433756729740643f;
    uint64_t b_off = b * I;
    uint64_t q_base = (b_off + i) * 768u + uint64_t(h * 48u);
    float q0 = q[q_base + lane] * kScale;
    float q1 = (lane < 16u) ? (q[q_base + 32u + lane] * kScale) : 0.0f;

    device const int32_t* idx_row = indices + (b_off + i) * uint64_t(p.K);
    uint64_t b_row = (b * I + i) * I;

    float max_logit = -1e30f;
    for (int k = 0; k < p.K; ++k) {
        uint64_t j = uint64_t(idx_row[k]);
        uint64_t k_base = (b_off + j) * 768u + uint64_t(h * 48u);
        float prod = q0 * k_mat[k_base + lane];
        if (lane < 16u) prod += q1 * k_mat[k_base + 32u + lane];
        float dot = simd_sum(prod);
        float bias = b_iih[(b_row + j) * 16u + uint64_t(h)];
        float logit = dot + bias;
        if (lane == 0u) s_logits[k] = logit;
        if (logit > max_logit) max_logit = logit;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sum_exp = 0.0f;
    for (int k = int(lane); k < p.K; k += 32) {
        float e = exp(s_logits[k] - max_logit);
        s_logits[k] = e;
        sum_exp += e;
    }
    sum_exp = simd_sum(sum_exp);
    float inv_sum = 1.0f / sum_exp;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int k = 0; k < p.K; ++k) {
        uint64_t j = uint64_t(idx_row[k]);
        float w = s_logits[k] * inv_sum;
        uint64_t v_base = (b_off + j) * 768u + uint64_t(h * 48u);
        acc0 += w * v_mat[v_base + lane];
        if (lane < 16u) acc1 += w * v_mat[v_base + 32u + lane];
    }
    out[q_base + lane] = acc0 * rfd3_sigmoid(g_pre[q_base + lane]);
    if (lane < 16u) {
        out[q_base + 32u + lane] = acc1 * rfd3_sigmoid(g_pre[q_base + 32u + lane]);
    }
}

// Pairformer dense pair-bias attention: c_a=384, H=16, d=24
kernel void rfd3_pairformer_attn_kernel(
    device const float* q [[buffer(0)]],
    device const float* k_mat [[buffer(1)]],
    device const float* v_mat [[buffer(2)]],
    device const float* g_pre [[buffer(3)]],
    device const float* b_iih [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant Rfd3AttnParams& p [[buffer(6)]],
    uint bih [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (bih >= uint(p.B * p.N * 16)) return;
    uint h = bih & 15u;
    uint bi = bih >> 4;
    uint64_t I = uint64_t(p.N);
    uint64_t i = uint64_t(bi % uint(p.N));
    uint64_t b = uint64_t(bi / uint(p.N));

    constexpr float kScale = 0.20412414523193154f;
    uint64_t b_off = b * I;
    uint64_t q_base = (b_off + i) * 384u + uint64_t(h * 24u);
    float qv = (lane < 24u) ? (q[q_base + lane] * kScale) : 0.0f;
    uint64_t b_row = (b * I + i) * I;

    float max_logit = -1e30f;
    for (int j = 0; j < p.N; ++j) {
        uint64_t k_base = (b_off + uint64_t(j)) * 384u + uint64_t(h * 24u);
        float kv = (lane < 24u) ? k_mat[k_base + lane] : 0.0f;
        float dot = simd_sum(qv * kv);
        float logit = dot + b_iih[(b_row + uint64_t(j)) * 16u + uint64_t(h)];
        if (logit > max_logit) max_logit = logit;
    }

    float sum_exp = 0.0f;
    float acc = 0.0f;
    for (int j = 0; j < p.N; ++j) {
        uint64_t k_base = (b_off + uint64_t(j)) * 384u + uint64_t(h * 24u);
        float kv = (lane < 24u) ? k_mat[k_base + lane] : 0.0f;
        float dot = simd_sum(qv * kv);
        float logit = dot + b_iih[(b_row + uint64_t(j)) * 16u + uint64_t(h)];
        float w = exp(logit - max_logit);
        sum_exp += w;
        if (lane < 24u) acc += w * v_mat[k_base + lane];
    }

    if (lane < 24u) {
        out[q_base + lane] = (acc / sum_exp) * rfd3_sigmoid(g_pre[q_base + lane]);
    }
}

// ============================================================================
// Sequence Head Decode
// ============================================================================

kernel void rfd3_decode_sequence_head_kernel(
    device const float* logits [[buffer(0)]],
    device const float* valid_mask [[buffer(1)]],
    device int32_t* out_indices [[buffer(2)]],
    constant Rfd3SeqDecodeParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    int bi = int(gid);
    if (bi >= p.B * p.I) return;
    device const float* row = logits + uint64_t(bi) * 32u;
    float mx = row[0];
    for (int k = 1; k < 32; ++k) mx = fmax(mx, row[k]);
    float best_p = -1.0f;
    int best_k = 0;
    for (int k = 0; k < 32; ++k) {
        float pr = exp(row[k] - mx) * valid_mask[k];
        if (pr > best_p) {
            best_p = pr;
            best_k = k;
        }
    }
    out_indices[bi] = best_k;
}

// ============================================================================
// Philox4x32-10 RNG + Box-Muller + EDM Update + CFG + Symmetry
// (Philox4x32-10 & Box-Muller consolidated into csrc/metal/common/common_math.metal)
// ============================================================================

inline uint4 rfd3_philox4x32_10(uint4 ctr, uint2 key) { return vprot_philox4x32_10(ctr, key); }
inline float2 rfd3_box_muller(uint32_t u0, uint32_t u1) { return vprot_box_muller(u0, u1); }

kernel void rfd3_init_x_kernel(
    device const float* base_coords [[buffer(0)]],
    device const uint8_t* is_fixed [[buffer(1)]],
    device float* x_out [[buffer(2)]],
    constant Rfd3NoiseParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx4 = uint64_t(gid);
    uint64_t total = uint64_t(p.B) * uint64_t(p.L) * 3u;
    uint64_t base = idx4 * 4u;
    if (base >= total) return;
    uint2 key = uint2(uint32_t(p.seed), uint32_t(p.seed >> 32));
    uint4 rnd = rfd3_philox4x32_10(uint4(uint32_t(idx4), uint32_t(idx4 >> 32), 0u, 0x5246u), key);
    float2 g0 = rfd3_box_muller(rnd.x, rnd.y);
    float2 g1 = rfd3_box_muller(rnd.z, rnd.w);
    float vals[4] = {g0.x, g0.y, g1.x, g1.y};
    for (int k = 0; k < 4; ++k) {
        uint64_t pos = base + uint64_t(k);
        if (pos < total) {
            int l = int((pos / 3u) % uint64_t(p.L));
            int d = int(pos % 3u);
            float noise = (is_fixed[l] != 0u) ? 0.0f : (p.scale * vals[k]);
            x_out[pos] = base_coords[l * 3 + d] + noise;
        }
    }
}

kernel void rfd3_add_step_noise_kernel(
    device const float* x_cur [[buffer(0)]],
    device const uint8_t* is_fixed [[buffer(1)]],
    device float* x_noisy [[buffer(2)]],
    constant Rfd3NoiseParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx4 = uint64_t(gid);
    uint64_t total = uint64_t(p.B) * uint64_t(p.L) * 3u;
    uint64_t base = idx4 * 4u;
    if (base >= total) return;
    uint2 key = uint2(uint32_t(p.seed), uint32_t(p.seed >> 32));
    uint4 rnd = rfd3_philox4x32_10(uint4(uint32_t(idx4), uint32_t(idx4 >> 32), p.step_id, 0x4433u), key);
    float2 g0 = rfd3_box_muller(rnd.x, rnd.y);
    float2 g1 = rfd3_box_muller(rnd.z, rnd.w);
    float vals[4] = {g0.x, g0.y, g1.x, g1.y};
    for (int k = 0; k < 4; ++k) {
        uint64_t pos = base + uint64_t(k);
        if (pos < total) {
            int l = int((pos / 3u) % uint64_t(p.L));
            float noise = (is_fixed[l] != 0u) ? 0.0f : (p.scale * vals[k]);
            x_noisy[pos] = x_cur[pos] + noise;
        }
    }
}

kernel void rfd3_add_given_noise_kernel(
    device const float* x_cur [[buffer(0)]],
    device const float* unit_eps [[buffer(1)]],
    device const uint8_t* is_fixed [[buffer(2)]],
    device float* x_noisy [[buffer(3)]],
    constant Rfd3NoiseParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t pos = uint64_t(gid);
    uint64_t total = uint64_t(p.B) * uint64_t(p.L) * 3u;
    if (pos >= total) return;
    int l = int((pos / 3u) % uint64_t(p.L));
    float noise = (is_fixed[l] != 0u) ? 0.0f : (p.scale * unit_eps[pos]);
    x_noisy[pos] = x_cur[pos] + noise;
}

kernel void rfd3_edm_update_kernel(
    device const float* x_noisy [[buffer(0)]],
    device const float* x_denoised [[buffer(1)]],
    device const float* x_denoised_ref [[buffer(2)]],
    device float* x_cur [[buffer(3)]],
    constant Rfd3EdmUpdateParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t pos = uint64_t(gid);
    uint64_t total = uint64_t(p.B) * uint64_t(p.L) * 3u;
    if (pos >= total) return;
    uint64_t d = pos % 3u;
    uint64_t bl = pos / 3u;
    int l = int(bl % uint64_t(p.L));
    uint64_t b = bl / uint64_t(p.L);

    float xn = x_noisy[pos];
    float delta = (xn - x_denoised[pos]) / p.t_hat;
    if (p.has_ref != 0) {
        float delta_ref = 0.0f;
        if (l < p.L_ref) {
            uint64_t ref_pos = (b * uint64_t(p.L_ref) + uint64_t(l)) * 3u + d;
            delta_ref = (xn - x_denoised_ref[ref_pos]) / p.t_hat;
        }
        delta = delta + (p.cfg_scale - 1.0f) * (delta - delta_ref);
    }
    x_cur[pos] = xn + p.step_scale * p.d_t * delta;
}

kernel void rfd3_strip_coords_kernel(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant Rfd3StripCoordsParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t pos = uint64_t(gid);
    uint64_t total = uint64_t(p.B) * uint64_t(p.L_ref) * 3u;
    if (pos >= total) return;
    uint64_t d = pos % 3u;
    uint64_t bl = pos / 3u;
    uint64_t l = bl % uint64_t(p.L_ref);
    uint64_t b = bl / uint64_t(p.L_ref);
    dst[pos] = src[(b * uint64_t(p.L) + l) * 3u + d];
}

kernel void rfd3_apply_symmetry_com_and_transform_kernel(
    device float* x [[buffer(0)]],
    device float* x_tmp [[buffer(1)]],
    device const int32_t* asu_src_atom [[buffer(2)]],
    device const int32_t* sym_transform_id [[buffer(3)]],
    device const float* transforms_R [[buffer(4)]],
    device const float* transforms_t [[buffer(5)]],
    constant Rfd3SymParams& p [[buffer(6)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
    if (int(b) >= p.B) return;
    device float* xb = x + uint64_t(b) * uint64_t(p.L) * 3u;
    device float* tb = x_tmp + uint64_t(b) * uint64_t(p.L) * 3u;

    threadgroup float s_com[3];
    threadgroup float smx[32];
    threadgroup float smy[32];
    threadgroup float smz[32];
    threadgroup int smc[32];

    if (p.do_com_center != 0) {
        float sx = 0.0f, sy = 0.0f, sz = 0.0f;
        int cnt = 0;
        for (int l = int(tid); l < p.L; l += int(tg_size)) {
            if (asu_src_atom[l] >= 0) {
                sx += xb[l * 3 + 0];
                sy += xb[l * 3 + 1];
                sz += xb[l * 3 + 2];
                ++cnt;
            }
        }
        sx = simd_sum(sx);
        sy = simd_sum(sy);
        sz = simd_sum(sz);
        cnt = simd_sum(cnt);
        uint n_simd = tg_size >> 5;
        if (simd_lane == 0u) {
            smx[simd_id] = sx;
            smy[simd_id] = sy;
            smz[simd_id] = sz;
            smc[simd_id] = cnt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float mx = 0.0f, my = 0.0f, mz = 0.0f;
            int mc = 0;
            for (uint w = 0u; w < n_simd; ++w) {
                mx += smx[w];
                my += smy[w];
                mz += smz[w];
                mc += smc[w];
            }
            float inv = (mc > 0) ? (1.0f / float(mc)) : 0.0f;
            s_com[0] = mx * inv;
            s_com[1] = my * inv;
            s_com[2] = mz * inv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int l = int(tid); l < p.L; l += int(tg_size)) {
            if (asu_src_atom[l] >= 0) {
                tb[l * 3 + 0] = xb[l * 3 + 0] - s_com[0];
                tb[l * 3 + 1] = xb[l * 3 + 1] - s_com[1];
                tb[l * 3 + 2] = xb[l * 3 + 2] - s_com[2];
            } else {
                tb[l * 3 + 0] = xb[l * 3 + 0];
                tb[l * 3 + 1] = xb[l * 3 + 1];
                tb[l * 3 + 2] = xb[l * 3 + 2];
            }
        }
    } else {
        for (int l = int(tid); l < p.L; l += int(tg_size)) {
            tb[l * 3 + 0] = xb[l * 3 + 0];
            tb[l * 3 + 1] = xb[l * 3 + 1];
            tb[l * 3 + 2] = xb[l * 3 + 2];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int l = int(tid); l < p.L; l += int(tg_size)) {
        int src = asu_src_atom[l];
        int tr_id = sym_transform_id[l];
        if (src >= 0 && tr_id >= 0) {
            float ax = tb[src * 3 + 0];
            float ay = tb[src * 3 + 1];
            float az = tb[src * 3 + 2];
            device const float* R = transforms_R + tr_id * 9;
            device const float* T = transforms_t + tr_id * 3;
            xb[l * 3 + 0] = ax * R[0] + ay * R[3] + az * R[6] + T[0];
            xb[l * 3 + 1] = ax * R[1] + ay * R[4] + az * R[7] + T[1];
            xb[l * 3 + 2] = ax * R[2] + ay * R[5] + az * R[8] + T[2];
        } else {
            xb[l * 3 + 0] = tb[l * 3 + 0];
            xb[l * 3 + 1] = tb[l * 3 + 1];
            xb[l * 3 + 2] = tb[l * 3 + 2];
        }
    }
}
