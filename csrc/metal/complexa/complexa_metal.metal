#include <metal_stdlib>
#include "common_math.metal"
using namespace metal;

// ============================================================================
// Proteina-Complexa Metal Compute Kernels (Exact FP32 & Fast FP16)
// Covers 14L LocalLatentsTransformer DiT, 12L DecoderTransformer AE,
// and GPU-resident Philox4x32-10 SDE/ODE product-space flow integration.
// ============================================================================

constant float kCxPi = 3.14159265358979323846f;
constant float kCxTwoPi = 6.28318530717958647692f;

inline int cx_bucketize(float val, float lo, float hi, int n_limits) {
    // Exact match to torch.bucketize(val, torch.linspace(lo, hi, n_limits), right=False)
    if (val <= lo) return 0;
    if (val > hi) return n_limits;
    float step = (hi - lo) / float(n_limits - 1);
    int b = int(ceil((val - lo) / step));
    if (b < 0) b = 0;
    if (b > n_limits) b = n_limits;
    while (b > 0 && val <= (lo + (hi - lo) * float(b - 1) / float(n_limits - 1))) --b;
    while (b < n_limits && val > (lo + (hi - lo) * float(b) / float(n_limits - 1))) ++b;
    return b;
}

inline float cx_silu(float g) { return vprot_silu(g); }
inline float cx_sigmoid(float g) { return vprot_sigmoid_safe(g); }

// ============================================================================
// 1. Exact Feature Construction Kernels
// ============================================================================

struct CxTimeEmbedParams {
    float t_ca;
    float t_lat;
    uint32_t edim;
};

kernel void cx_time_embed_pair_kernel(
    device float* out512 [[buffer(0)]],
    constant CxTimeEmbedParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
    uint total = 2u * p.edim;
    if (gid >= total) return;
    uint mode = gid / p.edim;
    uint c = gid - mode * p.edim;
    uint half_d = p.edim >> 1;
    uint k = (c < half_d) ? c : (c - half_d);
    float t_val = (mode == 0u) ? p.t_ca : p.t_lat;
    float t_scaled = t_val * 2000.0f;
    float log_step = log(2000.0f) / float(half_d - 1u);
    float arg = t_scaled * exp(-log_step * float(k));
    out512[gid] = (c < half_d) ? sin(arg) : cos(arg);
}

struct CxIdxEmbedParams {
    uint32_t N;
    uint32_t edim;
};

kernel void cx_idx_embed_kernel(
    device float* out [[buffer(0)]],
    constant CxIdxEmbedParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.N) * uint64_t(p.edim);
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    uint c = uint(idx % uint64_t(p.edim));
    uint r = uint(idx / uint64_t(p.edim));
    uint half_d = p.edim >> 1;
    uint k = (c < half_d) ? c : (c - half_d);
    float pos = float(r + 1u);
    float denom = pow(2056.0f, 2.0f * float(k) / float(p.edim));
    float arg = pos * kCxPi / denom;
    out[idx] = (c < half_d) ? sin(arg) : cos(arg);
}

struct CxBinderSeqParams {
    uint32_t B;
    uint32_t N_b;
    uint32_t latent_dim;
    uint32_t idx_emb_dim;
    uint32_t out_dim;
    int32_t has_sc;
};

// [B, N_b, 302]: xt_ca(3) | xt_lat(L) | sc*xsc_ca(3) | sc*xsc_lat(L) | opt_ca(3=0) | opt_res(20=0) | hs(1=0) | idx_emb(256)
kernel void cx_build_binder_seq_feats_kernel(
    device const float* xt_ca [[buffer(0)]],
    device const float* xt_lat [[buffer(1)]],
    device const float* xsc_ca [[buffer(2)]],
    device const float* xsc_lat [[buffer(3)]],
    device const float* idx_emb [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant CxBinderSeqParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.B) * uint64_t(p.N_b) * uint64_t(p.out_dim);
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    uint c = uint(idx % uint64_t(p.out_dim));
    uint64_t bn = idx / uint64_t(p.out_dim);
    uint n = uint(bn % uint64_t(p.N_b));
    float sc = (p.has_sc != 0) ? 1.0f : 0.0f;
    uint L = p.latent_dim;
    uint off_sc_ca = 3u + L;
    uint off_sc_lat = 6u + L;
    uint off_zero = 6u + 2u * L;
    uint off_idx = off_zero + 24u;

    float v = 0.0f;
    if (c < 3u) {
        v = xt_ca[bn * 3u + c];
    } else if (c < off_sc_ca) {
        v = xt_lat[bn * uint64_t(L) + (c - 3u)];
    } else if (c < off_sc_lat) {
        v = sc * xsc_ca[bn * 3u + (c - off_sc_ca)];
    } else if (c < off_zero) {
        v = sc * xsc_lat[bn * uint64_t(L) + (c - off_sc_lat)];
    } else if (c >= off_idx && (c - off_idx) < p.idx_emb_dim) {
        v = idx_emb[uint64_t(n) * uint64_t(p.idx_emb_dim) + (c - off_idx)];
    }
    out[idx] = v;
}

struct CxBinderPairParams {
    uint32_t B;
    uint32_t N_b;
    int32_t has_sc;
};

// [B, N_b, N_b, 219]: rel_seq_sep(127) | xt_dist(30) | xsc_dist(30) | zeros(32)
kernel void cx_build_binder_pair_feats_kernel(
    device const float* xt_ca [[buffer(0)]],
    device const float* xsc_ca [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant CxBinderPairParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t NN = uint64_t(p.N_b) * uint64_t(p.N_b);
    uint64_t total = uint64_t(p.B) * NN;
    uint64_t pair = uint64_t(gid);
    if (pair >= total) return;
    uint b = uint(pair / NN);
    uint64_t ij = pair - uint64_t(b) * NN;
    int i = int(ij / uint64_t(p.N_b));
    int j = int(ij - uint64_t(i) * uint64_t(p.N_b));

    device float* row = out + pair * 219u;
    for (int k = 0; k < 219; ++k) row[k] = 0.0f;

    int sep_bin = (i - j) + 63;
    if (sep_bin < 0) sep_bin = 0;
    if (sep_bin > 126) sep_bin = 126;
    row[sep_bin] = 1.0f;

    device const float* ci = xt_ca + (uint64_t(b) * uint64_t(p.N_b) + uint64_t(i)) * 3u;
    device const float* cj = xt_ca + (uint64_t(b) * uint64_t(p.N_b) + uint64_t(j)) * 3u;
    float dx = ci[0] - cj[0], dy = ci[1] - cj[1], dz = ci[2] - cj[2];
    float d_xt = sqrt(dx * dx + dy * dy + dz * dz);
    row[127 + cx_bucketize(d_xt, 0.1f, 3.0f, 29)] = 1.0f;

    if (p.has_sc != 0) {
        device const float* si = xsc_ca + (uint64_t(b) * uint64_t(p.N_b) + uint64_t(i)) * 3u;
        device const float* sj = xsc_ca + (uint64_t(b) * uint64_t(p.N_b) + uint64_t(j)) * 3u;
        float sx = si[0] - sj[0], sy = si[1] - sj[1], sz = si[2] - sj[2];
        float d_sc = sqrt(sx * sx + sy * sy + sz * sz);
        row[157 + cx_bucketize(d_sc, 0.1f, 3.0f, 29)] = 1.0f;
    }
}

struct CxUpperRightPairParams {
    uint32_t B;
    uint32_t N_b;
    uint32_t N_t;
};

// [B, N_b, N_t, 213]: zeros(127) | CA1->{N2,CA2,C2,CB2} (84) | 1.0 | tgt_hs[j]
kernel void cx_build_upper_right_pair_feats_kernel(
    device const float* xt_ca [[buffer(0)]],
    device const float* tgt_bb4 [[buffer(1)]],
    device const uint8_t* tgt_has_cb [[buffer(2)]],
    device const float* tgt_hs [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant CxUpperRightPairParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t bt_stride = uint64_t(p.N_b) * uint64_t(p.N_t);
    uint64_t total = uint64_t(p.B) * bt_stride;
    uint64_t pair = uint64_t(gid);
    if (pair >= total) return;
    uint b = uint(pair / bt_stride);
    uint64_t rem = pair - uint64_t(b) * bt_stride;
    uint i = uint(rem / uint64_t(p.N_t));
    uint j = uint(rem - uint64_t(i) * uint64_t(p.N_t));

    device float* row = out + pair * 213u;
    for (int k = 0; k < 213; ++k) row[k] = 0.0f;

    device const float* ca = xt_ca + (uint64_t(b) * uint64_t(p.N_b) + uint64_t(i)) * 3u;
    device const float* t4 = tgt_bb4 + uint64_t(j) * 12u;
    for (int a = 0; a < 4; ++a) {
        float dist = 0.0f;
        if (a < 3 || tgt_has_cb[j] != 0u) {
            float dx = ca[0] - t4[a * 3 + 0];
            float dy = ca[1] - t4[a * 3 + 1];
            float dz = ca[2] - t4[a * 3 + 2];
            dist = sqrt(dx * dx + dy * dy + dz * dz);
        }
        row[127 + a * 21 + cx_bucketize(dist, 0.1f, 2.0f, 20)] = 1.0f;
    }
    row[211] = 1.0f;
    row[212] = tgt_hs[j];
}

struct CxLowerRightPairParams {
    uint32_t N_t;
};

// [N_t, N_t, 213]: seq_sep(127) | CA_i->{N_j,CA_j,C_j,CB_j} (84) | chain_diff(1) | hs_i + hs_j
kernel void cx_build_lower_right_pair_feats_kernel(
    device const float* tgt_bb4 [[buffer(0)]],
    device const uint8_t* tgt_has_cb [[buffer(1)]],
    device const int32_t* tgt_pdb_idx [[buffer(2)]],
    device const int32_t* tgt_chains [[buffer(3)]],
    device const float* tgt_hs [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant CxLowerRightPairParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.N_t) * uint64_t(p.N_t);
    uint64_t pair = uint64_t(gid);
    if (pair >= total) return;
    uint i = uint(pair / uint64_t(p.N_t));
    uint j = uint(pair - uint64_t(i) * uint64_t(p.N_t));

    device float* row = out + pair * 213u;
    for (int k = 0; k < 213; ++k) row[k] = 0.0f;

    int sep = tgt_pdb_idx[i] - tgt_pdb_idx[j];
    int sep_bin = sep + 63;
    if (sep_bin < 0) sep_bin = 0;
    if (sep_bin > 126) sep_bin = 126;
    row[sep_bin] = 1.0f;

    device const float* cai = tgt_bb4 + uint64_t(i) * 12u + 3u;
    device const float* t4j = tgt_bb4 + uint64_t(j) * 12u;
    for (int a = 0; a < 4; ++a) {
        float dist = 0.0f;
        if (a < 3 || tgt_has_cb[j] != 0u) {
            float dx = cai[0] - t4j[a * 3 + 0];
            float dy = cai[1] - t4j[a * 3 + 1];
            float dz = cai[2] - t4j[a * 3 + 2];
            dist = sqrt(dx * dx + dy * dy + dz * dz);
        }
        row[127 + a * 21 + cx_bucketize(dist, 0.1f, 2.0f, 20)] = 1.0f;
    }
    row[211] = (tgt_chains[i] != tgt_chains[j]) ? 1.0f : 0.0f;
    row[212] = tgt_hs[i] + tgt_hs[j];
}

struct CxConcatSeqsParams {
    uint32_t B;
    uint32_t N_b;
    uint32_t N_t;
    uint32_t D;
};

kernel void cx_concat_seqs_kernel(
    device const float* binder_s [[buffer(0)]],
    device const float* target_s [[buffer(1)]],
    device float* ext_s [[buffer(2)]],
    constant CxConcatSeqsParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint N_ext = p.N_b + p.N_t;
    uint64_t total = uint64_t(p.B) * uint64_t(N_ext) * uint64_t(p.D);
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    uint c = uint(idx % uint64_t(p.D));
    uint64_t bn = idx / uint64_t(p.D);
    uint n = uint(bn % uint64_t(N_ext));
    uint b = uint(bn / uint64_t(N_ext));
    if (n < p.N_b) {
        ext_s[idx] = binder_s[(uint64_t(b) * uint64_t(p.N_b) + uint64_t(n)) * uint64_t(p.D) + c];
    } else {
        ext_s[idx] = target_s[uint64_t(n - p.N_b) * uint64_t(p.D) + c];
    }
}

kernel void cx_assemble_ext_pair_kernel(
    device const float* ul [[buffer(0)]],
    device const float* ur [[buffer(1)]],
    device const float* lr [[buffer(2)]],
    device float* dst [[buffer(3)]],
    constant CxConcatSeqsParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    uint N_ext = p.N_b + p.N_t;
    uint64_t total = uint64_t(p.B) * uint64_t(N_ext) * uint64_t(N_ext) * uint64_t(p.D);
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    uint c = uint(idx % uint64_t(p.D));
    uint64_t tmp = idx / uint64_t(p.D);
    uint j = uint(tmp % uint64_t(N_ext));
    tmp /= uint64_t(N_ext);
    uint i = uint(tmp % uint64_t(N_ext));
    uint b = uint(tmp / uint64_t(N_ext));

    if (i < p.N_b && j < p.N_b) {
        dst[idx] = ul[((uint64_t(b) * uint64_t(p.N_b) + uint64_t(i)) * uint64_t(p.N_b) + uint64_t(j)) * uint64_t(p.D) + c];
    } else if (i < p.N_b && j >= p.N_b) {
        dst[idx] = ur[((uint64_t(b) * uint64_t(p.N_b) + uint64_t(i)) * uint64_t(p.N_t) + uint64_t(j - p.N_b)) * uint64_t(p.D) + c];
    } else if (i >= p.N_b && j < p.N_b) {
        dst[idx] = ur[((uint64_t(b) * uint64_t(p.N_b) + uint64_t(j)) * uint64_t(p.N_t) + uint64_t(i - p.N_b)) * uint64_t(p.D) + c];
    } else {
        dst[idx] = lr[(uint64_t(i - p.N_b) * uint64_t(p.N_t) + uint64_t(j - p.N_b)) * uint64_t(p.D) + c];
    }
}

struct CxDecoderSeqParams {
    uint32_t B;
    uint32_t N;
    uint32_t latent_dim;
};

kernel void cx_build_decoder_seq_feats_kernel(
    device const float* ca_nm [[buffer(0)]],
    device const float* z_lat [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant CxDecoderSeqParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint D = 3u + p.latent_dim;
    uint64_t total = uint64_t(p.B) * uint64_t(p.N) * uint64_t(D);
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    uint c = uint(idx % uint64_t(D));
    uint64_t bn = idx / uint64_t(D);
    out[idx] = (c < 3u) ? ca_nm[bn * 3u + c] : z_lat[bn * uint64_t(p.latent_dim) + (c - 3u)];
}

kernel void cx_build_decoder_pair_feats_kernel(
    device const float* ca_nm [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant CxDecoderSeqParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t NN = uint64_t(p.N) * uint64_t(p.N);
    uint64_t total = uint64_t(p.B) * NN;
    uint64_t pair = uint64_t(gid);
    if (pair >= total) return;
    uint b = uint(pair / NN);
    uint64_t ij = pair - uint64_t(b) * NN;
    int i = int(ij / uint64_t(p.N));
    int j = int(ij - uint64_t(i) * uint64_t(p.N));

    device float* row = out + pair * 157u;
    for (int k = 0; k < 157; ++k) row[k] = 0.0f;
    int sep_bin = (i - j) + 63;
    if (sep_bin < 0) sep_bin = 0;
    if (sep_bin > 126) sep_bin = 126;
    row[sep_bin] = 1.0f;

    device const float* ci = ca_nm + (uint64_t(b) * uint64_t(p.N) + uint64_t(i)) * 3u;
    device const float* cj = ca_nm + (uint64_t(b) * uint64_t(p.N) + uint64_t(j)) * 3u;
    float dx = ci[0] - cj[0], dy = ci[1] - cj[1], dz = ci[2] - cj[2];
    float d = sqrt(dx * dx + dy * dy + dz * dz);
    row[127 + cx_bucketize(d, 0.1f, 3.0f, 29)] = 1.0f;
}

struct CxSliceBinderParams {
    uint32_t B;
    uint32_t N_ext;
    uint32_t N_binder;
    uint32_t D;
};

kernel void cx_slice_binder_kernel(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant CxSliceBinderParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.B) * uint64_t(p.N_binder) * uint64_t(p.D);
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    uint c = uint(idx % uint64_t(p.D));
    uint64_t bn = idx / uint64_t(p.D);
    uint n = uint(bn % uint64_t(p.N_binder));
    uint b = uint(bn / uint64_t(p.N_binder));
    dst[idx] = src[(uint64_t(b) * uint64_t(p.N_ext) + uint64_t(n)) * uint64_t(p.D) + c];
}

struct CxDecoderPostParams {
    uint32_t B;
    uint32_t N;
    int32_t abs_coors;
};

kernel void cx_decoder_rel_to_abs_kernel(
    device float* coors_nm [[buffer(0)]],
    device const float* ca_nm [[buffer(1)]],
    constant CxDecoderPostParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.B) * uint64_t(p.N) * 37u * 3u;
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    uint xyz = uint(idx % 3u);
    uint64_t tmp = idx / 3u;
    uint a = uint(tmp % 37u);
    uint64_t bn = tmp / 37u;
    float ca = ca_nm[bn * 3u + xyz];
    if (a == 1u) {
        coors_nm[idx] = ca;
    } else if (p.abs_coors == 0) {
        coors_nm[idx] += ca;
    }
}

// ============================================================================
// 2. Norms, AdaLN, SwiGLU, Bias Epilogue, Fused QKV + Full-D QK-LN
// ============================================================================

struct CxBiasParams {
    uint64_t rows;
    uint32_t cols;
};

kernel void cx_add_bias_f32_kernel(
    device float* y [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant CxBiasParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = p.rows * uint64_t(p.cols);
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    uint c = uint(idx % uint64_t(p.cols));
    y[idx] += bias[c];
}

struct CxLnParams {
    uint32_t rows;
    uint32_t D;
    float eps;
    int32_t has_gamma;
    int32_t has_beta;
};

template <typename OutT>
inline void cx_layernorm_impl(
    device const float* x,
    device const float* gamma,
    device const float* beta,
    device OutT* y,
    constant CxLnParams& p,
    uint row,
    uint tid,
    uint tg_size,
    uint simd_lane,
    uint simd_id,
    threadgroup float* smem) {
    if (row >= p.rows) return;
    device const float* xr = x + size_t(row) * size_t(p.D);
    device OutT* yr = y + size_t(row) * size_t(p.D);
    uint nwarps = (tg_size + 31u) >> 5;

    float sum = 0.0f;
    for (uint i = tid; i < p.D; i += tg_size) sum += xr[i];
    sum = simd_sum(sum);
    if (simd_lane == 0u) smem[simd_id] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float tsum = (simd_lane < nwarps) ? smem[simd_lane] : 0.0f;
        tsum = simd_sum(tsum);
        if (simd_lane == 0u) smem[0] = tsum / float(p.D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = smem[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float vsum = 0.0f;
    for (uint i = tid; i < p.D; i += tg_size) {
        float d = xr[i] - mean;
        vsum += d * d;
    }
    vsum = simd_sum(vsum);
    if (simd_lane == 0u) smem[simd_id] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float tv = (simd_lane < nwarps) ? smem[simd_lane] : 0.0f;
        tv = simd_sum(tv);
        if (simd_lane == 0u) smem[0] = 1.0f / sqrt(tv / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = smem[0];

    for (uint i = tid; i < p.D; i += tg_size) {
        float v = (xr[i] - mean) * inv_std;
        if (p.has_gamma != 0) v *= gamma[i];
        if (p.has_beta != 0) v += beta[i];
        yr[i] = OutT(v);
    }
}

kernel void cx_layernorm_f32_kernel(
    device const float* x [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device const float* beta [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant CxLnParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup float smem[32];
    cx_layernorm_impl<float>(x, gamma, beta, y, p, row, tid, tg_size, simd_lane, simd_id, smem);
}

kernel void cx_layernorm_f16_kernel(
    device const float* x [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device const float* beta [[buffer(2)]],
    device half* y [[buffer(3)]],
    constant CxLnParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup float smem[32];
    cx_layernorm_impl<half>(x, gamma, beta, y, p, row, tid, tg_size, simd_lane, simd_id, smem);
}

struct CxTwoClassAdaLnParams {
    uint32_t rows;
    uint32_t N_ext;
    uint32_t N_binder;
    uint32_t D;
    float eps;
};

template <typename OutT>
inline void cx_two_class_adaln_impl(
    device const float* x,
    device const float* gamma_lin2,
    device const float* beta2,
    device OutT* out,
    constant CxTwoClassAdaLnParams& p,
    uint row,
    uint tid,
    uint tg_size,
    uint simd_lane,
    uint simd_id,
    threadgroup float* smem) {
    if (row >= p.rows) return;
    uint n = row % p.N_ext;
    uint cls = (n < p.N_binder) ? 0u : 1u;
    device const float* xr = x + size_t(row) * size_t(p.D);
    device const float* gl = gamma_lin2 + size_t(cls) * size_t(p.D);
    device const float* be = beta2 + size_t(cls) * size_t(p.D);
    device OutT* yr = out + size_t(row) * size_t(p.D);
    uint nwarps = (tg_size + 31u) >> 5;

    float sum = 0.0f;
    for (uint i = tid; i < p.D; i += tg_size) sum += xr[i];
    sum = simd_sum(sum);
    if (simd_lane == 0u) smem[simd_id] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float tsum = (simd_lane < nwarps) ? smem[simd_lane] : 0.0f;
        tsum = simd_sum(tsum);
        if (simd_lane == 0u) smem[0] = tsum / float(p.D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = smem[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float vsum = 0.0f;
    for (uint i = tid; i < p.D; i += tg_size) {
        float d = xr[i] - mean;
        vsum += d * d;
    }
    vsum = simd_sum(vsum);
    if (simd_lane == 0u) smem[simd_id] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float tv = (simd_lane < nwarps) ? smem[simd_lane] : 0.0f;
        tv = simd_sum(tv);
        if (simd_lane == 0u) smem[0] = 1.0f / sqrt(tv / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = smem[0];

    for (uint i = tid; i < p.D; i += tg_size) {
        float xn = (xr[i] - mean) * inv_std;
        float g = cx_sigmoid(gl[i]);
        yr[i] = OutT(xn * g + be[i]);
    }
}

kernel void cx_two_class_adaln_f32_kernel(
    device const float* x [[buffer(0)]],
    device const float* gamma_lin2 [[buffer(1)]],
    device const float* beta2 [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant CxTwoClassAdaLnParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup float smem[32];
    cx_two_class_adaln_impl<float>(x, gamma_lin2, beta2, out, p, row, tid, tg_size, simd_lane, simd_id, smem);
}

kernel void cx_two_class_adaln_f16_kernel(
    device const float* x [[buffer(0)]],
    device const float* gamma_lin2 [[buffer(1)]],
    device const float* beta2 [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant CxTwoClassAdaLnParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup float smem[32];
    cx_two_class_adaln_impl<half>(x, gamma_lin2, beta2, out, p, row, tid, tg_size, simd_lane, simd_id, smem);
}

kernel void cx_two_class_scale_resadd_kernel(
    device float* x [[buffer(0)]],
    device const float* delta [[buffer(1)]],
    device const float* gate_lin2 [[buffer(2)]],
    constant CxTwoClassAdaLnParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.rows) * uint64_t(p.D);
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    uint c = uint(idx % uint64_t(p.D));
    uint r = uint(idx / uint64_t(p.D));
    uint cls = ((r % p.N_ext) < p.N_binder) ? 0u : 1u;
    float g = cx_sigmoid(gate_lin2[size_t(cls) * size_t(p.D) + c]);
    x[idx] += delta[idx] * g;
}

struct CxPairBcastAdaLnParams {
    uint32_t rows;
    uint32_t Dp;
    float eps;
};

kernel void cx_pair_bcast_adaln_f32_kernel(
    device float* pair [[buffer(0)]],
    device const float* gamma_lin [[buffer(1)]],
    device const float* beta [[buffer(2)]],
    constant CxPairBcastAdaLnParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
    if (row >= p.rows) return;
    device float* xr = pair + size_t(row) * size_t(p.Dp);
    threadgroup float smem[32];
    uint nwarps = (tg_size + 31u) >> 5;

    float sum = 0.0f;
    for (uint i = tid; i < p.Dp; i += tg_size) sum += xr[i];
    sum = simd_sum(sum);
    if (simd_lane == 0u) smem[simd_id] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float tsum = (simd_lane < nwarps) ? smem[simd_lane] : 0.0f;
        tsum = simd_sum(tsum);
        if (simd_lane == 0u) smem[0] = tsum / float(p.Dp);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = smem[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float vsum = 0.0f;
    for (uint i = tid; i < p.Dp; i += tg_size) {
        float d = xr[i] - mean;
        vsum += d * d;
    }
    vsum = simd_sum(vsum);
    if (simd_lane == 0u) smem[simd_id] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float tv = (simd_lane < nwarps) ? smem[simd_lane] : 0.0f;
        tv = simd_sum(tv);
        if (simd_lane == 0u) smem[0] = 1.0f / sqrt(tv / float(p.Dp) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = smem[0];

    for (uint i = tid; i < p.Dp; i += tg_size) {
        float xn = (xr[i] - mean) * inv_std;
        float g = cx_sigmoid(gamma_lin[i]);
        xr[i] = xn * g + beta[i];
    }
}

// SwiGLU chunk kernels consolidated into csrc/metal/common/common_ops.metal
// (`swiglu_split_f32_kernel`, `swiglu_split_f16_kernel` with `gate_first=0`).

struct CxQkvLnParams {
    uint32_t rows;
    uint32_t D;
    float eps;
};

// Fused split QKV [rows, 3*D] + full-D LayerNorm(Q) + full-D LayerNorm(K) -> Q, K, V [rows, D]
kernel void cx_qkv_qkln_f32_kernel(
    device const float* qkv [[buffer(0)]],
    device const float* q_w [[buffer(1)]],
    device const float* q_b [[buffer(2)]],
    device const float* k_w [[buffer(3)]],
    device const float* k_b [[buffer(4)]],
    device float* Q_out [[buffer(5)]],
    device float* K_out [[buffer(6)]],
    device float* V_out [[buffer(7)]],
    constant CxQkvLnParams& p [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
    if (row >= p.rows) return;
    device const float* q_in = qkv + size_t(row) * size_t(3u * p.D);
    device const float* k_in = q_in + p.D;
    device const float* v_in = k_in + p.D;
    device float* q_dst = Q_out + size_t(row) * size_t(p.D);
    device float* k_dst = K_out + size_t(row) * size_t(p.D);
    device float* v_dst = V_out + size_t(row) * size_t(p.D);

    threadgroup float smq[32];
    threadgroup float smk[32];
    uint nwarps = (tg_size + 31u) >> 5;

    float sq = 0.0f, sk = 0.0f;
    for (uint i = tid; i < p.D; i += tg_size) {
        sq += q_in[i];
        sk += k_in[i];
        v_dst[i] = v_in[i];
    }
    sq = simd_sum(sq);
    sk = simd_sum(sk);
    if (simd_lane == 0u) { smq[simd_id] = sq; smk[simd_id] = sk; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float tq = (simd_lane < nwarps) ? smq[simd_lane] : 0.0f;
        float tk = (simd_lane < nwarps) ? smk[simd_lane] : 0.0f;
        tq = simd_sum(tq);
        tk = simd_sum(tk);
        if (simd_lane == 0u) {
            smq[0] = tq / float(p.D);
            smk[0] = tk / float(p.D);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mq = smq[0], mk = smk[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float vq = 0.0f, vk = 0.0f;
    for (uint i = tid; i < p.D; i += tg_size) {
        float dq = q_in[i] - mq;
        float dk = k_in[i] - mk;
        vq += dq * dq;
        vk += dk * dk;
    }
    vq = simd_sum(vq);
    vk = simd_sum(vk);
    if (simd_lane == 0u) { smq[simd_id] = vq; smk[simd_id] = vk; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float tq = (simd_lane < nwarps) ? smq[simd_lane] : 0.0f;
        float tk = (simd_lane < nwarps) ? smk[simd_lane] : 0.0f;
        tq = simd_sum(tq);
        tk = simd_sum(tk);
        if (simd_lane == 0u) {
            smq[0] = 1.0f / sqrt(tq / float(p.D) + p.eps);
            smk[0] = 1.0f / sqrt(tk / float(p.D) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float iq = smq[0], ik = smk[0];

    for (uint i = tid; i < p.D; i += tg_size) {
        q_dst[i] = (q_in[i] - mq) * iq * q_w[i] + q_b[i];
        k_dst[i] = (k_in[i] - mk) * ik * k_w[i] + k_b[i];
    }
}

// ============================================================================
// 3. Tiled Online-Softmax Multi-Head Attention with Pair Bias + Fused Gate
//    4 simdgroups (128 threads) per TG -> 4 query rows share K/V TG tiles.
//    Bias tile is cooperatively prefetched into registers and broadcast via simd_shuffle.
// ============================================================================

struct CxAttnPairBiasParams {
    uint32_t B;
    uint32_t N;
    uint32_t H;
    uint32_t hd;
    uint32_t bias_stride_h;
    uint32_t bias_head_off;
    float scale;
};

template <int MAX_REG, int BK, typename OutT>
inline void cx_attn_pair_bias_impl(
    device const float* Q,
    device const float* K,
    device const float* V,
    device const float* G,
    device const float* all_bias,
    device OutT* O,
    constant CxAttnPairBiasParams& p,
    threadgroup float* smem,
    uint3 tg_pos,
    uint tid,
    uint tg_size,
    uint simd_id,
    uint simd_lane) {
    threadgroup float* sK = smem;
    threadgroup float* sV = smem + size_t(BK) * size_t(p.hd);

    uint b = tg_pos.z;
    uint h = tg_pos.y;
    uint q_base = tg_pos.x * 4u;
    uint q = q_base + simd_id;
    bool q_valid = (b < p.B && h < p.H && q < p.N);

    uint D = p.H * p.hd;
    size_t batch_tok_base = size_t(b) * size_t(p.N);
    size_t head_off = size_t(h) * size_t(p.hd);

    float q_reg[MAX_REG];
    float acc_reg[MAX_REG];
    for (int r = 0; r < MAX_REG; ++r) {
        uint d = uint(r) * 32u + simd_lane;
        q_reg[r] = (q_valid && d < p.hd)
                       ? Q[(batch_tok_base + size_t(q)) * size_t(D) + head_off + d]
                       : 0.0f;
        acc_reg[r] = 0.0f;
    }

    size_t bias_row_base = ((batch_tok_base + size_t(q)) * size_t(p.N)) * size_t(p.bias_stride_h)
                         + size_t(p.bias_head_off + h);

    float m_val = -INFINITY;
    float l_val = 0.0f;

    for (uint k0 = 0u; k0 < p.N; k0 += uint(BK)) {
        uint tile_k = min(uint(BK), p.N - k0);
        uint tile_elems = tile_k * p.hd;
        for (uint idx = tid; idx < tile_elems; idx += tg_size) {
            uint kt = idx / p.hd;
            uint d = idx - kt * p.hd;
            size_t kv_off = (batch_tok_base + size_t(k0 + kt)) * size_t(D) + head_off + d;
            sK[idx] = K[kv_off];
            sV[idx] = V[kv_off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Prefetch tile_k (<= 32) bias entries in parallel across the 32 lanes of this simdgroup
        float b_lane = (q_valid && simd_lane < tile_k)
                           ? all_bias[bias_row_base + size_t(k0 + simd_lane) * size_t(p.bias_stride_h)]
                           : 0.0f;

        if (q_valid) {
            for (uint kt = 0u; kt < tile_k; ++kt) {
                threadgroup const float* kr = sK + kt * p.hd;
                float dot_v = 0.0f;
                for (int r = 0; r < MAX_REG; ++r) {
                    uint d = uint(r) * 32u + simd_lane;
                    if (d < p.hd) dot_v += q_reg[r] * kr[d];
                }
                dot_v = simd_sum(dot_v);
                float b_val = simd_shuffle(b_lane, ushort(kt));
                float s = dot_v * p.scale + b_val;

                float m_new = max(m_val, s);
                float alpha = (m_val > -1e30f) ? exp(m_val - m_new) : 0.0f;
                float pv = exp(s - m_new);
                l_val = l_val * alpha + pv;

                threadgroup const float* vr = sV + kt * p.hd;
                for (int r = 0; r < MAX_REG; ++r) {
                    uint d = uint(r) * 32u + simd_lane;
                    if (d < p.hd) acc_reg[r] = acc_reg[r] * alpha + pv * vr[d];
                }
                m_val = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_valid) {
        float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        size_t out_base = (batch_tok_base + size_t(q)) * size_t(D) + head_off;
        for (int r = 0; r < MAX_REG; ++r) {
            uint d = uint(r) * 32u + simd_lane;
            if (d < p.hd) {
                float g = cx_sigmoid(G[out_base + d]);
                O[out_base + d] = OutT((acc_reg[r] * inv_l) * g);
            }
        }
    }
}

#define DEFINE_CX_ATTN_KERNEL(NAME, MAX_REG, BK, OUT_T)                                  \
kernel void NAME(                                                                         \
    device const float* Q [[buffer(0)]],                                                  \
    device const float* K [[buffer(1)]],                                                  \
    device const float* V [[buffer(2)]],                                                  \
    device const float* G [[buffer(3)]],                                                  \
    device const float* all_bias [[buffer(4)]],                                           \
    device OUT_T* O [[buffer(5)]],                                                        \
    constant CxAttnPairBiasParams& p [[buffer(6)]],                                       \
    threadgroup float* smem [[threadgroup(0)]],                                           \
    uint3 tg_pos [[threadgroup_position_in_grid]],                                        \
    uint3 tid3 [[thread_position_in_threadgroup]],                                        \
    uint3 tg_size3 [[threads_per_threadgroup]],                                           \
    uint simd_id [[simdgroup_index_in_threadgroup]],                                      \
    uint simd_lane [[thread_index_in_simdgroup]]) {                                       \
    cx_attn_pair_bias_impl<MAX_REG, BK, OUT_T>(                                           \
        Q, K, V, G, all_bias, O, p, smem, tg_pos, tid3.x, tg_size3.x, simd_id, simd_lane);\
}

DEFINE_CX_ATTN_KERNEL(cx_attn_pair_bias_d64_f32,  2, 32, float)
DEFINE_CX_ATTN_KERNEL(cx_attn_pair_bias_d64_f16,  2, 32, half)
DEFINE_CX_ATTN_KERNEL(cx_attn_pair_bias_d128_f32, 4, 16, float)
DEFINE_CX_ATTN_KERNEL(cx_attn_pair_bias_d128_f16, 4, 16, half)
DEFINE_CX_ATTN_KERNEL(cx_attn_pair_bias_d256_f32, 8,  8, float)
DEFINE_CX_ATTN_KERNEL(cx_attn_pair_bias_d256_f16, 8,  8, half)

// ============================================================================
// 4. GPU-Resident Philox4x32-10 RNG & Product-Space Flow Integration
// (Philox4x32-10 & Box-Muller consolidated into csrc/metal/common/common_math.metal)
// ============================================================================

inline uint4 cx_philox4x32_10(uint4 ctr, uint2 key) { return vprot_philox4x32_10(ctr, key); }
inline float2 cx_box_muller(uint32_t u0, uint32_t u1) { return vprot_box_muller(u0, u1); }

struct CxFillNormalParams {
    uint64_t total;
    uint64_t seed;
    uint32_t stream_id;
    uint32_t tag;
};

kernel void cx_fill_normal_kernel(
    device float* dst [[buffer(0)]],
    constant CxFillNormalParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx4 = uint64_t(gid);
    uint64_t base = idx4 * 4u;
    if (base >= p.total) return;
    uint2 key = uint2(uint32_t(p.seed), uint32_t(p.seed >> 32));
    uint4 ctr = uint4(uint32_t(idx4), uint32_t(idx4 >> 32), p.stream_id, p.tag);
    uint4 rnd = cx_philox4x32_10(ctr, key);
    float2 g0 = cx_box_muller(rnd.x, rnd.y);
    float2 g1 = cx_box_muller(rnd.z, rnd.w);
    if (base + 0u < p.total) dst[base + 0u] = g0.x;
    if (base + 1u < p.total) dst[base + 1u] = g0.y;
    if (base + 2u < p.total) dst[base + 2u] = g1.x;
    if (base + 3u < p.total) dst[base + 3u] = g1.y;
}

struct CxZeroComParams {
    uint32_t B;
    uint32_t N;
};

kernel void cx_zero_com_3d_kernel(
    device float* x [[buffer(0)]],
    constant CxZeroComParams& p [[buffer(1)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
    if (b >= p.B) return;
    device float* xb = x + size_t(b) * size_t(p.N) * 3u;
    threadgroup float smx[32], smy[32], smz[32];
    uint nwarps = (tg_size + 31u) >> 5;

    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
    for (uint i = tid; i < p.N; i += tg_size) {
        sx += xb[i * 3u + 0u];
        sy += xb[i * 3u + 1u];
        sz += xb[i * 3u + 2u];
    }
    sx = simd_sum(sx);
    sy = simd_sum(sy);
    sz = simd_sum(sz);
    if (simd_lane == 0u) { smx[simd_id] = sx; smy[simd_id] = sy; smz[simd_id] = sz; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float tx = (simd_lane < nwarps) ? smx[simd_lane] : 0.0f;
        float ty = (simd_lane < nwarps) ? smy[simd_lane] : 0.0f;
        float tz = (simd_lane < nwarps) ? smz[simd_lane] : 0.0f;
        tx = simd_sum(tx);
        ty = simd_sum(ty);
        tz = simd_sum(tz);
        if (simd_lane == 0u) {
            float inv = 1.0f / float(p.N);
            smx[0] = tx * inv;
            smy[0] = ty * inv;
            smz[0] = tz * inv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = smx[0], my = smy[0], mz = smz[0];

    for (uint i = tid; i < p.N; i += tg_size) {
        xb[i * 3u + 0u] -= mx;
        xb[i * 3u + 1u] -= my;
        xb[i * 3u + 2u] -= mz;
    }
}

struct CxFlowStepParams {
    uint64_t total;
    uint64_t seed;
    float t;
    float dt;
    float gt;
    float sc_scale_noise;
    float t_lim_ode;
    int32_t mode_code;   // 0=vf (ODE), 1=sc (SDE -> low-temp ODE above t_lim_ode)
    int32_t write_xsc;
    uint32_t step_id;
    uint32_t mod_tag;
};

kernel void cx_flow_step_kernel(
    device float* x_t [[buffer(0)]],
    device const float* v [[buffer(1)]],
    device float* x_sc_out [[buffer(2)]],
    constant CxFlowStepParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx4 = uint64_t(gid);
    uint64_t base = idx4 * 4u;
    if (base >= p.total) return;

    float eps[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool need_noise = (p.mode_code == 1 && p.t <= p.t_lim_ode && p.sc_scale_noise > 0.0f && p.gt > 0.0f);
    if (need_noise) {
        uint2 key = uint2(uint32_t(p.seed), uint32_t(p.seed >> 32));
        uint4 ctr = uint4(uint32_t(idx4), uint32_t(idx4 >> 32), p.step_id, p.mod_tag);
        uint4 rnd = cx_philox4x32_10(ctr, key);
        float2 g0 = cx_box_muller(rnd.x, rnd.y);
        float2 g1 = cx_box_muller(rnd.z, rnd.w);
        eps[0] = g0.x; eps[1] = g0.y; eps[2] = g1.x; eps[3] = g1.y;
    }

    float std_eps = need_noise ? sqrt(2.0f * p.gt * p.sc_scale_noise * p.dt) : 0.0f;
    float one_m_t = 1.0f - p.t;

    for (uint k = 0u; k < 4u; ++k) {
        uint64_t i = base + uint64_t(k);
        if (i >= p.total) break;
        float xt = x_t[i];
        float vi = v[i];
        if (p.write_xsc != 0) x_sc_out[i] = xt + one_m_t * vi;

        float dx = 0.0f;
        if (p.mode_code == 0) {
            dx = vi * p.dt;
        } else {
            float score = (p.t * vi - xt) / one_m_t;
            if (p.t > p.t_lim_ode) {
                float v_scaled = (xt + one_m_t * (1.5f * score)) / p.t;
                dx = v_scaled * p.dt;
            } else {
                dx = (vi + p.gt * score) * p.dt + std_eps * eps[k];
            }
        }
        x_t[i] = xt + dx;
    }
}
