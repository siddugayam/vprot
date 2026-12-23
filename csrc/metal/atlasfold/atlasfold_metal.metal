#include <metal_stdlib>
using namespace metal;

// ============================================================================
// AtlasFold / AtlasFold-M / AtlasLM-3B Metal Compute Kernels
// Complementary to COMMON_OPS_MSL & PLM_METAL_MSL (which provide layernorm,
// swiglu, embed_lookup, add_bias, f32_to_f16, small-M linear).
// ============================================================================

struct CountParams {
    uint64_t n;
};

struct AlphaCountParams {
    uint64_t n;
    float alpha;
};

struct StrideCountParams {
    uint64_t n;
    uint64_t g_stride;
};

struct RowColParams {
    uint32_t rows;
    uint32_t cols;
};

struct PairDimParams {
    uint32_t L;
    uint32_t C;
    int32_t accumulate;
};

// ----------------------------------------------------------------------------
// 1. BF16 Casting & Basic Elementwise Kernels
// ----------------------------------------------------------------------------

kernel void atlas_cast_bf16_to_f32(
    device const uint16_t* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant CountParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx = uint64_t(gid);
    if (idx < p.n) {
        uint32_t bits = uint32_t(src[idx]) << 16;
        dst[idx] = as_type<float>(bits);
    }
}

kernel void atlas_cast_bf16_to_f16(
    device const uint16_t* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant CountParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx = uint64_t(gid);
    if (idx < p.n) {
        uint32_t bits = uint32_t(src[idx]) << 16;
        dst[idx] = half(as_type<float>(bits));
    }
}

kernel void atlas_scale_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant AlphaCountParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx = uint64_t(gid);
    if (idx < p.n) dst[idx] = src[idx] * p.alpha;
}

kernel void atlas_axpy_inplace_f32(
    device float* y [[buffer(0)]],
    device const float* x [[buffer(1)]],
    constant AlphaCountParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx = uint64_t(gid);
    if (idx < p.n) y[idx] += p.alpha * x[idx];
}

kernel void atlas_relu_inplace_f32(
    device float* x [[buffer(0)]],
    constant CountParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx = uint64_t(gid);
    if (idx < p.n) {
        float v = x[idx];
        x[idx] = (v > 0.0f) ? v : 0.0f;
    }
}

kernel void atlas_sigmoid_mul_resadd_f32(
    device float* y [[buffer(0)]],
    device const float* g [[buffer(1)]],
    device const float* x [[buffer(2)]],
    constant StrideCountParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx = uint64_t(gid);
    if (idx < p.n) {
        uint64_t gi = (p.g_stride > 0) ? (idx % p.g_stride) : idx;
        float sg = 1.0f / (1.0f + exp(-g[gi]));
        y[idx] += sg * x[idx];
    }
}

kernel void atlas_mask_rows_inplace_f32(
    device float* x [[buffer(0)]],
    device const float* mask [[buffer(1)]],
    constant RowColParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.rows) * uint64_t(p.cols);
    uint64_t idx = uint64_t(gid);
    if (idx < total) {
        uint r = uint(idx / uint64_t(p.cols));
        x[idx] *= mask[r];
    }
}

kernel void atlas_build_pair_mask_f32(
    device const float* seq_mask [[buffer(0)]],
    device float* pair_mask [[buffer(1)]],
    constant PairDimParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.L) * uint64_t(p.L);
    uint64_t idx = uint64_t(gid);
    if (idx < total) {
        uint i = uint(idx / uint64_t(p.L));
        uint j = uint(idx % uint64_t(p.L));
        pair_mask[idx] = seq_mask[i] * seq_mask[j];
    }
}

kernel void atlas_outer_sum_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* z [[buffer(2)]],
    constant PairDimParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.L) * uint64_t(p.L) * uint64_t(p.C);
    uint64_t idx = uint64_t(gid);
    if (idx < total) {
        uint c = uint(idx % uint64_t(p.C));
        uint64_t ij = idx / uint64_t(p.C);
        uint i = uint(ij / uint64_t(p.L));
        uint j = uint(ij % uint64_t(p.L));
        float v = a[size_t(i) * p.C + c] + b[size_t(j) * p.C + c];
        if (p.accumulate) z[idx] += v;
        else z[idx] = v;
    }
}

struct ConcatParams {
    uint32_t rows;
    uint32_t C1;
    uint32_t C2;
};

kernel void atlas_concat_last_dim_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant ConcatParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint C = p.C1 + p.C2;
    uint64_t total = uint64_t(p.rows) * uint64_t(C);
    uint64_t idx = uint64_t(gid);
    if (idx < total) {
        uint r = uint(idx / uint64_t(C));
        uint c = uint(idx % uint64_t(C));
        if (c < p.C1) out[idx] = a[size_t(r) * p.C1 + c];
        else out[idx] = b[size_t(r) * p.C2 + (c - p.C1)];
    }
}

struct AdaLnCombineParams {
    uint32_t rows;
    uint32_t C;
    uint32_t cond_rows;
};

kernel void atlas_adaln_combine_f32(
    device const float* a_norm [[buffer(0)]],
    device const float* g [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant AdaLnCombineParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.rows) * uint64_t(p.C);
    uint64_t idx = uint64_t(gid);
    if (idx < total) {
        uint r = uint(idx / uint64_t(p.C));
        uint c = uint(idx % uint64_t(p.C));
        uint cr = (p.cond_rows > 0u && p.cond_rows < p.rows) ? (r % p.cond_rows) : r;
        size_t ci = size_t(cr) * p.C + c;
        float sg = 1.0f / (1.0f + exp(-g[ci]));
        out[idx] = sg * a_norm[idx] + bias[ci];
    }
}

kernel void atlas_broadcast_add_row_f32(
    device float* dst [[buffer(0)]],
    device const float* vec [[buffer(1)]],
    constant RowColParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.rows) * uint64_t(p.cols);
    uint64_t idx = uint64_t(gid);
    if (idx < total) dst[idx] += vec[idx % uint64_t(p.cols)];
}

// ----------------------------------------------------------------------------
// 2. AtlasLM-3B Specific Kernels
// ----------------------------------------------------------------------------

struct LmHeadParams {
    uint32_t S;
    uint32_t H;
    uint32_t Dh;
    float rope_base;
};

kernel void atlas_lm_split_qkv_f32(
    device const float* qkv [[buffer(0)]],
    device float* q_flat [[buffer(1)]],
    device float* k_flat [[buffer(2)]],
    device float* v_h [[buffer(3)]],
    constant LmHeadParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    uint D = p.H * p.Dh;
    uint64_t total = uint64_t(p.S) * uint64_t(D);
    uint64_t idx = uint64_t(gid);
    if (idx < total) {
        uint s = uint(idx / uint64_t(D));
        uint c = uint(idx % uint64_t(D));
        uint h = c / p.Dh;
        uint d = c % p.Dh;
        device const float* row = qkv + size_t(s) * (3u * D);
        q_flat[idx] = row[c];
        k_flat[idx] = row[D + c];
        v_h[(size_t(h) * p.S + s) * p.Dh + d] = row[2u * D + c];
    }
}

kernel void atlas_lm_rope_transpose_f32(
    device const float* q_in [[buffer(0)]],
    device const float* k_in [[buffer(1)]],
    device const int32_t* pos_id [[buffer(2)]],
    device float* q_out [[buffer(3)]],
    device float* k_out [[buffer(4)]],
    constant LmHeadParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    uint half_d = p.Dh >> 1;
    uint64_t total = uint64_t(p.S) * uint64_t(p.H) * uint64_t(half_d);
    uint64_t idx = uint64_t(gid);
    if (idx < total) {
        uint d = uint(idx % uint64_t(half_d));
        uint64_t tmp = idx / uint64_t(half_d);
        uint h = uint(tmp % uint64_t(p.H));
        uint s = uint(tmp / uint64_t(p.H));

        float pos = float(pos_id[s]);
        float inv_freq = pow(p.rope_base, -2.0f * float(d) / float(p.Dh));
        float angle = pos * inv_freq;
        float ca = cos(angle);
        float sa = sin(angle);

        size_t in_base = (size_t(s) * p.H + h) * p.Dh;
        size_t out_base = (size_t(h) * p.S + s) * p.Dh;

        float q0 = q_in[in_base + d];
        float q1 = q_in[in_base + d + half_d];
        q_out[out_base + d] = q0 * ca - q1 * sa;
        q_out[out_base + d + half_d] = q1 * ca + q0 * sa;

        float k0 = k_in[in_base + d];
        float k1 = k_in[in_base + d + half_d];
        k_out[out_base + d] = k0 * ca - k1 * sa;
        k_out[out_base + d + half_d] = k1 * ca + k0 * sa;
    }
}

struct LmSoftmaxParams {
    uint32_t H;
    uint32_t S;
};

kernel void atlas_lm_mask_clamp_softmax_f32(
    device float* a_hss [[buffer(0)]],
    device float* clamped_ssh [[buffer(1)]],
    device const int32_t* seq_id [[buffer(2)]],
    constant LmSoftmaxParams& p [[buffer(3)]],
    uint row_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
    if (row_idx >= p.H * p.S) return;
    uint h = row_idx / p.S;
    uint i = row_idx % p.S;
    int32_t sid_i = seq_id[i];
    device float* ar = a_hss + size_t(row_idx) * p.S;
    threadgroup float smem[32];
    uint nwarps = (tg_size + 31u) >> 5;

    float mx = -INFINITY;
    for (uint j = tid; j < p.S; j += tg_size) {
        bool valid = (sid_i == seq_id[j]);
        float val = ar[j];
        float cl = 0.0f;
        if (valid && isfinite(val)) {
            cl = clamp(val, -100.0f, 100.0f) * 0.01f;
        }
        clamped_ssh[(size_t(i) * p.S + j) * p.H + h] = cl;
        float masked_val = valid ? val : -INFINITY;
        ar[j] = masked_val;
        mx = max(mx, masked_val);
    }
    mx = simd_max(mx);
    if (simd_lane == 0u) smem[simd_id] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float tmx = (simd_lane < nwarps) ? smem[simd_lane] : -INFINITY;
        tmx = simd_max(tmx);
        if (simd_lane == 0u) smem[0] = tmx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = smem[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sum = 0.0f;
    for (uint j = tid; j < p.S; j += tg_size) {
        float v = ar[j];
        float e = isfinite(v) ? exp(v - mx) : 0.0f;
        ar[j] = e;
        sum += e;
    }
    sum = simd_sum(sum);
    if (simd_lane == 0u) smem[simd_id] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float ts = (simd_lane < nwarps) ? smem[simd_lane] : 0.0f;
        ts = simd_sum(ts);
        if (simd_lane == 0u) smem[0] = (ts > 0.0f) ? (1.0f / ts) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = smem[0];
    for (uint j = tid; j < p.S; j += tg_size) ar[j] *= inv;
}

kernel void atlas_lm_merge_heads_f32(
    device const float* ctx_h [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant LmHeadParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint D = p.H * p.Dh;
    uint64_t total = uint64_t(p.S) * uint64_t(D);
    uint64_t idx = uint64_t(gid);
    if (idx < total) {
        uint s = uint(idx / uint64_t(D));
        uint c = uint(idx % uint64_t(D));
        uint h = c / p.Dh;
        uint d = c % p.Dh;
        out[idx] = ctx_h[(size_t(h) * p.S + s) * p.Dh + d];
    }
}

struct LmAccumParams {
    uint32_t S;
    uint32_t D;
    float layer_weight;
    float eps;
};

kernel void atlas_lm_accum_ln_emb_f32(
    device const float* x [[buffer(0)]],
    device const float* ln_w [[buffer(1)]],
    device const float* ln_b [[buffer(2)]],
    device float* lm_emb [[buffer(3)]],
    constant LmAccumParams& p [[buffer(4)]],
    uint s [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
    if (s >= p.S) return;
    device const float* xr = x + size_t(s) * p.D;
    device float* er = lm_emb + size_t(s) * p.D;
    threadgroup float smem[32];
    uint nwarps = (tg_size + 31u) >> 5;

    float sum = 0.0f;
    for (uint i = tid; i < p.D; i += tg_size) sum += xr[i];
    sum = simd_sum(sum);
    if (simd_lane == 0u) smem[simd_id] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float ts = (simd_lane < nwarps) ? smem[simd_lane] : 0.0f;
        ts = simd_sum(ts);
        if (simd_lane == 0u) smem[0] = ts / float(p.D);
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
        float v = (xr[i] - mean) * inv_std * ln_w[i] + ln_b[i];
        er[i] += p.layer_weight * v;
    }
}

struct GatherLmParams {
    uint32_t L;
    uint32_t S;
    uint32_t C;
};

kernel void atlas_gather_lm_emb_f32(
    device const float* src [[buffer(0)]],
    device const int32_t* seq_tok_idx [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant GatherLmParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.L) * uint64_t(p.C);
    uint64_t idx = uint64_t(gid);
    if (idx < total) {
        uint i = uint(idx / uint64_t(p.C));
        uint d = uint(idx % uint64_t(p.C));
        int si = seq_tok_idx[i];
        dst[idx] = src[size_t(si) * p.C + d];
    }
}

kernel void atlas_gather_lm_attn_f32(
    device const float* src [[buffer(0)]],
    device const int32_t* seq_tok_idx [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant GatherLmParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.L) * uint64_t(p.L) * uint64_t(p.C);
    uint64_t idx = uint64_t(gid);
    if (idx < total) {
        uint c = uint(idx % uint64_t(p.C));
        uint64_t ij = idx / uint64_t(p.C);
        uint i = uint(ij / uint64_t(p.L));
        uint j = uint(ij % uint64_t(p.L));
        int si = seq_tok_idx[i];
        int sj = seq_tok_idx[j];
        dst[idx] = src[(size_t(si) * p.S + sj) * p.C + c];
    }
}

kernel void atlas_mask_z_lm_intrachain_f32(
    device float* z_lm [[buffer(0)]],
    device const int32_t* asym_id [[buffer(1)]],
    device const float* pair_mask [[buffer(2)]],
    constant PairDimParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.L) * uint64_t(p.L) * uint64_t(p.C);
    uint64_t idx = uint64_t(gid);
    if (idx < total) {
        uint64_t ij = idx / uint64_t(p.C);
        uint i = uint(ij / uint64_t(p.L));
        uint j = uint(ij % uint64_t(p.L));
        float m = (asym_id[i] == asym_id[j]) ? pair_mask[ij] : 0.0f;
        z_lm[idx] *= m;
    }
}

// ----------------------------------------------------------------------------
// 3. Trunk / Pairformer / Template / Confidence Kernels
// ----------------------------------------------------------------------------

kernel void atlas_pairwise_prod_diff_f32(
    device const float* proj [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant PairDimParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.L) * uint64_t(p.L) * uint64_t(p.C);
    uint64_t idx = uint64_t(gid);
    if (idx < total) {
        uint c = uint(idx % uint64_t(p.C));
        uint64_t ij = idx / uint64_t(p.C);
        uint i = uint(ij / uint64_t(p.L));
        uint j = uint(ij % uint64_t(p.L));
        float si = proj[size_t(i) * (2u * p.C) + c];
        float sj = proj[size_t(j) * (2u * p.C) + p.C + c];
        device float* dst = out + ij * uint64_t(2u * p.C);
        dst[c] = si - sj;
        dst[p.C + c] = si * sj;
    }
}

kernel void atlas_z_init_outer_f32(
    device const float* ab [[buffer(0)]],
    device float* z [[buffer(1)]],
    constant PairDimParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.L) * uint64_t(p.L) * uint64_t(p.C);
    uint64_t idx = uint64_t(gid);
    if (idx < total) {
        uint c = uint(idx % uint64_t(p.C));
        uint64_t ij = idx / uint64_t(p.C);
        uint i = uint(ij / uint64_t(p.L));
        uint j = uint(ij % uint64_t(p.L));
        z[idx] = ab[size_t(i) * (2u * p.C) + c] + ab[size_t(j) * (2u * p.C) + p.C + c];
    }
}

kernel void atlas_trimul_split_ab_f32(
    device const float* lin_in [[buffer(0)]],
    device const float* g_in [[buffer(1)]],
    device float* a_cll [[buffer(2)]],
    device float* b_cll [[buffer(3)]],
    constant PairDimParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t LL = uint64_t(p.L) * uint64_t(p.L);
    uint64_t total = LL * uint64_t(p.C);
    uint64_t idx = uint64_t(gid);
    if (idx < total) {
        uint c = uint(idx % uint64_t(p.C));
        uint64_t ij = idx / uint64_t(p.C);
        uint64_t base = ij * uint64_t(2u * p.C);
        float va = lin_in[base + c] / (1.0f + exp(-g_in[base + c]));
        float vb = lin_in[base + p.C + c] / (1.0f + exp(-g_in[base + p.C + c]));
        a_cll[uint64_t(c) * LL + ij] = va;
        b_cll[uint64_t(c) * LL + ij] = vb;
    }
}

kernel void atlas_trimul_split_ab_f16(
    device const float* lin_in [[buffer(0)]],
    device const float* g_in [[buffer(1)]],
    device half* a_cll [[buffer(2)]],
    device half* b_cll [[buffer(3)]],
    constant PairDimParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t LL = uint64_t(p.L) * uint64_t(p.L);
    uint64_t total = LL * uint64_t(p.C);
    uint64_t idx = uint64_t(gid);
    if (idx < total) {
        uint c = uint(idx % uint64_t(p.C));
        uint64_t ij = idx / uint64_t(p.C);
        uint64_t base = ij * uint64_t(2u * p.C);
        float va = lin_in[base + c] / (1.0f + exp(-g_in[base + c]));
        float vb = lin_in[base + p.C + c] / (1.0f + exp(-g_in[base + p.C + c]));
        a_cll[uint64_t(c) * LL + ij] = half(va);
        b_cll[uint64_t(c) * LL + ij] = half(vb);
    }
}

kernel void atlas_transpose_cll_to_llc_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant PairDimParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t LL = uint64_t(p.L) * uint64_t(p.L);
    uint64_t total = LL * uint64_t(p.C);
    uint64_t idx = uint64_t(gid);
    if (idx < total) {
        uint c = uint(idx % uint64_t(p.C));
        uint64_t ij = idx / uint64_t(p.C);
        dst[idx] = src[uint64_t(c) * LL + ij];
    }
}

kernel void atlas_transpose_ij_llc_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant PairDimParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.L) * uint64_t(p.L) * uint64_t(p.C);
    uint64_t idx = uint64_t(gid);
    if (idx < total) {
        uint c = uint(idx % uint64_t(p.C));
        uint64_t ij = idx / uint64_t(p.C);
        uint i = uint(ij / uint64_t(p.L));
        uint j = uint(ij % uint64_t(p.L));
        dst[(size_t(j) * p.L + i) * p.C + c] = src[idx];
    }
}

kernel void atlas_add_transposed_ij_llc_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant PairDimParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.L) * uint64_t(p.L) * uint64_t(p.C);
    uint64_t idx = uint64_t(gid);
    if (idx < total) {
        uint c = uint(idx % uint64_t(p.C));
        uint64_t ij = idx / uint64_t(p.C);
        uint i = uint(ij / uint64_t(p.L));
        uint j = uint(ij % uint64_t(p.L));
        dst[idx] += src[(size_t(j) * p.L + i) * p.C + c];
    }
}

kernel void atlas_symmetrize_pair_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant PairDimParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.L) * uint64_t(p.L) * uint64_t(p.C);
    uint64_t idx = uint64_t(gid);
    if (idx < total) {
        uint c = uint(idx % uint64_t(p.C));
        uint64_t ij = idx / uint64_t(p.C);
        uint i = uint(ij / uint64_t(p.L));
        uint j = uint(ij % uint64_t(p.L));
        dst[idx] = src[idx] + src[(size_t(j) * p.L + i) * p.C + c];
    }
}

struct TriAttnParams {
    uint32_t L;
    uint32_t H;
    uint32_t hd;
    uint32_t i_offset;
    uint32_t i_count;
};

kernel void atlas_triattn_unpack_qkv_f32(
    device const float* qkv [[buffer(0)]],
    device float* q_out [[buffer(1)]],
    device float* k_out [[buffer(2)]],
    device float* v_out [[buffer(3)]],
    constant TriAttnParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    uint C = p.H * p.hd;
    uint64_t total = uint64_t(p.L) * uint64_t(p.L) * uint64_t(C);
    uint64_t idx = uint64_t(gid);
    if (idx < total) {
        uint c = uint(idx % uint64_t(C));
        uint64_t ij = idx / uint64_t(C);
        uint i = uint(ij / uint64_t(p.L));
        uint j = uint(ij % uint64_t(p.L));
        uint h = c / p.hd;
        uint d = c % p.hd;
        device const float* row = qkv + ij * uint64_t(3u * C);
        size_t dst_off = ((size_t(i) * p.H + h) * p.L + j) * p.hd + d;
        q_out[dst_off] = row[c];
        k_out[dst_off] = row[C + c];
        v_out[dst_off] = row[2u * C + c];
    }
}

kernel void atlas_triattn_mask_bias_softmax_f32(
    device float* scores [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device const float* mask [[buffer(2)]],
    constant TriAttnParams& p [[buffer(3)]],
    uint row_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
    uint total_rows = p.i_count * p.H * p.L;
    if (row_idx >= total_rows) return;
    uint q = row_idx % p.L;
    uint ih = row_idx / p.L;
    uint h = ih % p.H;
    uint i_local = ih / p.H;
    uint i_global = p.i_offset + i_local;

    device float* sr = scores + size_t(row_idx) * p.L;
    device const float* mr = mask + size_t(i_global) * p.L;
    threadgroup float smem[32];
    uint nwarps = (tg_size + 31u) >> 5;

    float mx = -1e30f;
    for (uint k = tid; k < p.L; k += tg_size) {
        float m = (mr[k] > 0.5f) ? 0.0f : -1e9f;
        float b = bias[(size_t(q) * p.L + k) * p.H + h];
        float v = sr[k] + m + b;
        sr[k] = v;
        mx = max(mx, v);
    }
    mx = simd_max(mx);
    if (simd_lane == 0u) smem[simd_id] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float tmx = (simd_lane < nwarps) ? smem[simd_lane] : -1e30f;
        tmx = simd_max(tmx);
        if (simd_lane == 0u) smem[0] = tmx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = smem[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sum = 0.0f;
    for (uint k = tid; k < p.L; k += tg_size) {
        float e = exp(sr[k] - mx);
        sr[k] = e;
        sum += e;
    }
    sum = simd_sum(sum);
    if (simd_lane == 0u) smem[simd_id] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float ts = (simd_lane < nwarps) ? smem[simd_lane] : 0.0f;
        ts = simd_sum(ts);
        if (simd_lane == 0u) smem[0] = (ts > 0.0f) ? (1.0f / ts) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = smem[0];
    for (uint k = tid; k < p.L; k += tg_size) sr[k] *= inv;
}

kernel void atlas_triattn_merge_gate_f32(
    device const float* ctx [[buffer(0)]],
    device const float* g [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant TriAttnParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint C = p.H * p.hd;
    uint64_t total = uint64_t(p.L) * uint64_t(p.L) * uint64_t(C);
    uint64_t idx = uint64_t(gid);
    if (idx < total) {
        uint c = uint(idx % uint64_t(C));
        uint64_t ij = idx / uint64_t(C);
        uint i = uint(ij / uint64_t(p.L));
        uint j = uint(ij % uint64_t(p.L));
        uint h = c / p.hd;
        uint d = c % p.hd;
        float v = ctx[((size_t(i) * p.H + h) * p.L + j) * p.hd + d];
        float sg = 1.0f / (1.0f + exp(-g[idx]));
        out[idx] = v * sg;
    }
}

struct BatchedHeadParams {
    uint32_t M_batches;
    uint32_t Seq;
    uint32_t H;
    uint32_t hd;
};

kernel void atlas_split_heads_batched_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant BatchedHeadParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint C = p.H * p.hd;
    uint64_t total = uint64_t(p.M_batches) * uint64_t(p.Seq) * uint64_t(C);
    uint64_t idx = uint64_t(gid);
    if (idx < total) {
        uint c = uint(idx % uint64_t(C));
        uint64_t tmp = idx / uint64_t(C);
        uint s = uint(tmp % uint64_t(p.Seq));
        uint m = uint(tmp / uint64_t(p.Seq));
        uint h = c / p.hd;
        uint d = c % p.hd;
        dst[((size_t(m) * p.H + h) * p.Seq + s) * p.hd + d] = src[idx];
    }
}

kernel void atlas_merge_heads_gate_batched_f32(
    device const float* ctx [[buffer(0)]],
    device const float* g [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant BatchedHeadParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint C = p.H * p.hd;
    uint64_t total = uint64_t(p.M_batches) * uint64_t(p.Seq) * uint64_t(C);
    uint64_t idx = uint64_t(gid);
    if (idx < total) {
        uint c = uint(idx % uint64_t(C));
        uint64_t tmp = idx / uint64_t(C);
        uint s = uint(tmp % uint64_t(p.Seq));
        uint m = uint(tmp / uint64_t(p.Seq));
        uint h = c / p.hd;
        uint d = c % p.hd;
        float v = ctx[((size_t(m) * p.H + h) * p.Seq + s) * p.hd + d];
        float sg = 1.0f / (1.0f + exp(-g[idx]));
        out[idx] = v * sg;
    }
}

struct SelfAttnSoftmaxParams {
    uint32_t N;
    uint32_t H;
    uint32_t L;
};

// bias layout: [L, L, H] (for PairSelfAttn, N=1)
kernel void atlas_self_attn_mask_bias_softmax_f32(
    device float* scores [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device const float* mask [[buffer(2)]],
    constant SelfAttnSoftmaxParams& p [[buffer(3)]],
    uint row_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
    if (row_idx >= p.H * p.L) return;
    uint h = row_idx / p.L;
    uint q = row_idx % p.L;
    device float* sr = scores + size_t(row_idx) * p.L;
    threadgroup float smem[32];
    uint nwarps = (tg_size + 31u) >> 5;

    float mx = -1e30f;
    for (uint k = tid; k < p.L; k += tg_size) {
        float m = (mask[k] > 0.5f) ? 0.0f : -1e9f;
        float b = bias[(size_t(q) * p.L + k) * p.H + h];
        float v = sr[k] + m + b;
        sr[k] = v;
        mx = max(mx, v);
    }
    mx = simd_max(mx);
    if (simd_lane == 0u) smem[simd_id] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float tmx = (simd_lane < nwarps) ? smem[simd_lane] : -1e30f;
        tmx = simd_max(tmx);
        if (simd_lane == 0u) smem[0] = tmx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = smem[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sum = 0.0f;
    for (uint k = tid; k < p.L; k += tg_size) {
        float e = exp(sr[k] - mx);
        sr[k] = e;
        sum += e;
    }
    sum = simd_sum(sum);
    if (simd_lane == 0u) smem[simd_id] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float ts = (simd_lane < nwarps) ? smem[simd_lane] : 0.0f;
        ts = simd_sum(ts);
        if (simd_lane == 0u) smem[0] = (ts > 0.0f) ? (1.0f / ts) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = smem[0];
    for (uint k = tid; k < p.L; k += tg_size) sr[k] *= inv;
}

// bias layout: [H, L, L] (for DiT attention, batched N)
kernel void atlas_dit_attn_mask_bias_softmax_f32(
    device float* scores [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device const float* mask [[buffer(2)]],
    constant SelfAttnSoftmaxParams& p [[buffer(3)]],
    uint row_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
    if (row_idx >= p.N * p.H * p.L) return;
    uint q = row_idx % p.L;
    uint nh = row_idx / p.L;
    uint h = nh % p.H;
    device float* sr = scores + size_t(row_idx) * p.L;
    device const float* br = bias + (size_t(h) * p.L + q) * p.L;
    threadgroup float smem[32];
    uint nwarps = (tg_size + 31u) >> 5;

    float mx = -1e30f;
    for (uint k = tid; k < p.L; k += tg_size) {
        float m = (mask[k] > 0.5f) ? 0.0f : -1e9f;
        float v = sr[k] + m + br[k];
        sr[k] = v;
        mx = max(mx, v);
    }
    mx = simd_max(mx);
    if (simd_lane == 0u) smem[simd_id] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float tmx = (simd_lane < nwarps) ? smem[simd_lane] : -1e30f;
        tmx = simd_max(tmx);
        if (simd_lane == 0u) smem[0] = tmx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = smem[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sum = 0.0f;
    for (uint k = tid; k < p.L; k += tg_size) {
        float e = exp(sr[k] - mx);
        sr[k] = e;
        sum += e;
    }
    sum = simd_sum(sum);
    if (simd_lane == 0u) smem[simd_id] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float ts = (simd_lane < nwarps) ? smem[simd_lane] : 0.0f;
        ts = simd_sum(ts);
        if (simd_lane == 0u) smem[0] = (ts > 0.0f) ? (1.0f / ts) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = smem[0];
    for (uint k = tid; k < p.L; k += tg_size) sr[k] *= inv;
}

kernel void atlas_confidence_cbeta_distogram_f32(
    device const float* coords [[buffer(0)]],
    device const int32_t* cbeta_idx [[buffer(1)]],
    device float* distogram [[buffer(2)]],
    constant PairDimParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.L) * uint64_t(p.L);
    uint64_t ij = uint64_t(gid);
    if (ij >= total) return;
    uint i = uint(ij / uint64_t(p.L));
    uint j = uint(ij % uint64_t(p.L));
    int bi = cbeta_idx[i];
    int bj = cbeta_idx[j];
    device const float* pi = coords + (size_t(i) * 14u + uint(bi)) * 3u;
    device const float* pj = coords + (size_t(j) * 14u + uint(bj)) * 3u;
    float dx = pi[0] - pj[0];
    float dy = pi[1] - pj[1];
    float dz = pi[2] - pj[2];
    float d = sqrt(dx * dx + dy * dy + dz * dz);

    int bin = 0;
    const float step = (50.75f - 3.25f) / 37.0f;
    for (int k = 0; k < 38; ++k) {
        float bnd = 3.25f + float(k) * step;
        if (d > bnd) ++bin;
    }
    device float* out = distogram + ij * 39u;
    for (int k = 0; k < 39; ++k) out[k] = (k == bin) ? 1.0f : 0.0f;
}

inline void atlas_norm3(float x, float y, float z, thread float& ox, thread float& oy, thread float& oz) {
    float n2 = max(x * x + y * y + z * z, 1e-12f);
    float inv = 1.0f / sqrt(n2);
    ox = x * inv;
    oy = y * inv;
    oz = z * inv;
}

kernel void atlas_template_pair_features_f32(
    device const float* t_aatype [[buffer(0)]],
    device const float* t_pb [[buffer(1)]],
    device const float* t_pb_mask [[buffer(2)]],
    device const float* t_bb [[buffer(3)]],
    device const float* t_bb_mask [[buffer(4)]],
    device const float* pair_mask [[buffer(5)]],
    device const int32_t* asym_id [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant PairDimParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.L) * uint64_t(p.L);
    uint64_t ij = uint64_t(gid);
    if (ij >= total) return;
    uint i = uint(ij / uint64_t(p.L));
    uint j = uint(ij % uint64_t(p.L));

    device float* dst = out + ij * 86u;
    bool same_chain = (asym_id[i] == asym_id[j]) && (pair_mask[ij] > 0.5f);
    float sc_f = same_chain ? 1.0f : 0.0f;

    bool pb_valid = (t_pb_mask[i] > 0.5f) && (t_pb_mask[j] > 0.5f);
    float pbm = (pb_valid && same_chain) ? 1.0f : 0.0f;
    float dx = t_pb[size_t(j) * 3u + 0u] - t_pb[size_t(i) * 3u + 0u];
    float dy = t_pb[size_t(j) * 3u + 1u] - t_pb[size_t(i) * 3u + 1u];
    float dz = t_pb[size_t(j) * 3u + 2u] - t_pb[size_t(i) * 3u + 2u];
    float dist2 = dx * dx + dy * dy + dz * dz;
    const float step = (50.75f - 3.25f) / 38.0f;
    for (int k = 0; k < 39; ++k) {
        float lb = 3.25f + float(k) * step;
        float lb2 = lb * lb;
        float ub = 3.25f + float(k + 1) * step;
        float ub2 = (k + 1 < 39) ? (ub * ub) : 1e8f;
        dst[k] = (pbm > 0.5f && dist2 > lb2 && dist2 < ub2) ? 1.0f : 0.0f;
    }
    dst[39] = pbm;

    bool bb_valid = (t_bb_mask[i] > 0.5f) && (t_bb_mask[j] > 0.5f);
    float bbm = (bb_valid && same_chain) ? 1.0f : 0.0f;
    if (bbm > 0.5f) {
        device const float* n_i = t_bb + (size_t(i) * 3u + 0u) * 3u;
        device const float* ca_i = t_bb + (size_t(i) * 3u + 1u) * 3u;
        device const float* c_i = t_bb + (size_t(i) * 3u + 2u) * 3u;
        device const float* ca_j = t_bb + (size_t(j) * 3u + 1u) * 3u;

        float e0x, e0y, e0z;
        atlas_norm3(n_i[0] - ca_i[0], n_i[1] - ca_i[1], n_i[2] - ca_i[2], e0x, e0y, e0z);
        float v1x = c_i[0] - ca_i[0], v1y = c_i[1] - ca_i[1], v1z = c_i[2] - ca_i[2];
        float dot01 = v1x * e0x + v1y * e0y + v1z * e0z;
        float e1x, e1y, e1z;
        atlas_norm3(v1x - dot01 * e0x, v1y - dot01 * e0y, v1z - dot01 * e0z, e1x, e1y, e1z);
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
        atlas_norm3(lx, ly, lz, ux, uy, uz);
        dst[40] = ux * sc_f;
        dst[41] = uy * sc_f;
        dst[42] = uz * sc_f;
    } else {
        dst[40] = 0.0f;
        dst[41] = 0.0f;
        dst[42] = 0.0f;
    }
    dst[43] = bbm;

    device const float* aai = t_aatype + size_t(i) * 21u;
    device const float* aaj = t_aatype + size_t(j) * 21u;
    for (int k = 0; k < 21; ++k) dst[44 + k] = aai[k];
    for (int k = 0; k < 21; ++k) dst[65 + k] = aaj[k];
}

// ----------------------------------------------------------------------------
// 4. Diffusion Conditioning, Atom Attention & EDM Kernels
// ----------------------------------------------------------------------------

struct FourierParams {
    uint32_t dim;
    float c_noise;
};

kernel void atlas_fourier_embed_f32(
    device const float* w [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant FourierParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid < p.dim) {
        const float two_pi = 6.28318530717958647692f;
        out[gid] = cos(two_pi * p.c_noise * w[gid] + b[gid]);
    }
}

struct UnpackPairBiasParams {
    uint32_t L;
    uint32_t n_blocks;
    uint32_t H;
};

kernel void atlas_unpack_pair_cond_bias_f32(
    device const float* src [[buffer(0)]],
    device float* dst_f32 [[buffer(1)]],
    constant UnpackPairBiasParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint BH = p.n_blocks * p.H;
    uint64_t total = uint64_t(p.L) * uint64_t(p.L) * uint64_t(BH);
    uint64_t idx = uint64_t(gid);
    if (idx < total) {
        uint bh = uint(idx % uint64_t(BH));
        uint64_t qk = idx / uint64_t(BH);
        uint q = uint(qk / uint64_t(p.L));
        uint k = uint(qk % uint64_t(p.L));
        dst_f32[(size_t(bh) * p.L + q) * p.L + k] = src[idx];
    }
}

struct AtomRelPosParams {
    uint32_t L;
    uint32_t W;
};

kernel void atlas_build_atom_rel_pos_mask_f32(
    device const int32_t* res_idx [[buffer(0)]],
    device const int32_t* asym_id [[buffer(1)]],
    device const float* seq_mask [[buffer(2)]],
    device const float* atom14_mask [[buffer(3)]],
    device const float* a_atom_dist [[buffer(4)]],
    device float* rel_pos_out [[buffer(5)]],
    device float* attn_mask_out [[buffer(6)]],
    constant AtomRelPosParams& p [[buffer(7)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.W) * 56u * 168u;
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;

    uint ak_flat = uint(idx % 168u);
    uint64_t tmp = idx / 168u;
    uint aq_flat = uint(tmp % 56u);
    uint w = uint(tmp / 56u);

    uint q = aq_flat / 14u;
    uint a1 = aq_flat % 14u;
    uint k = ak_flat / 14u;
    uint a2 = ak_flat % 14u;

    int iq = int(w * 4u + q);
    int ik = int(w * 4u + k) - 4;
    bool ik_in = (ik >= 0 && ik < int(p.L));

    int ri_q = res_idx[iq];
    int ri_k = ik_in ? res_idx[ik] : 1000000;
    int cid_q = asym_id[iq];
    int cid_k = ik_in ? asym_id[ik] : -1;
    bool mask_k_seq = ik_in && (seq_mask[ik] > 0.5f);
    bool mask_k_atom = ik_in && (atom14_mask[size_t(ik) * 14u + a2] > 0.5f);

    int diff = ri_q - ri_k;
    bool same_chain = (cid_q == cid_k);
    bool local_ok = (abs(diff) <= 4) && same_chain && mask_k_seq && mask_k_atom;
    attn_mask_out[idx] = local_ok ? 1.0f : 0.0f;

    device float* out = rel_pos_out + idx * 14u;
    int bin = diff + 4;
    if (bin < 0) bin = 0;
    if (bin > 9) bin = 9;
    for (int d = 0; d < 10; ++d) {
        out[d] = (same_chain && d == bin) ? 1.0f : 0.0f;
    }

    bool same_res = (diff == 0) && same_chain;
    if (same_res) {
        device const float* ad = a_atom_dist + size_t(iq) * (14u * 14u * 4u) +
                                 (size_t(a1) * 14u + a2) * 4u;
        out[10] = ad[0];
        out[11] = ad[1];
        out[12] = ad[2];
        out[13] = ad[3];
    } else {
        out[10] = 0.0f;
        out[11] = 0.0f;
        out[12] = 0.0f;
        out[13] = 0.0f;
    }
}

struct UnpackAtomBiasParams {
    uint32_t W;
    uint32_t n_blocks;
    uint32_t H;
};

kernel void atlas_unpack_atom_pair_bias_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant UnpackAtomBiasParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint BH = p.n_blocks * p.H;
    uint64_t total = uint64_t(p.W) * 56u * 168u * uint64_t(BH);
    uint64_t idx = uint64_t(gid);
    if (idx < total) {
        uint bh = uint(idx % uint64_t(BH));
        uint64_t tmp = idx / uint64_t(BH);
        uint ak = uint(tmp % 168u);
        tmp /= 168u;
        uint aq = uint(tmp % 56u);
        uint w = uint(tmp / 56u);
        uint b = bh / p.H;
        uint h = bh % p.H;
        size_t dst_off = (((size_t(b) * p.W + w) * p.H + h) * 56u + aq) * 168u + ak;
        dst[dst_off] = src[idx];
    }
}

struct AtomBatchParams {
    uint32_t N;
    uint32_t L;
    uint32_t W;
    uint32_t C;
};

kernel void atlas_init_atom_qc_f32(
    device const float* c_in [[buffer(0)]],
    device const float* r_proj [[buffer(1)]],
    device const float* mask [[buffer(2)]],
    device float* c_out [[buffer(3)]],
    device float* q_out [[buffer(4)]],
    constant AtomBatchParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t LA = uint64_t(p.L) * 14u;
    uint64_t total = uint64_t(p.N) * LA * uint64_t(p.C);
    uint64_t idx = uint64_t(gid);
    if (idx < total) {
        uint64_t rem = idx % (LA * uint64_t(p.C));
        uint la = uint(rem / uint64_t(p.C));
        float m = mask[la];
        if (idx < LA * uint64_t(p.C)) c_out[rem] = c_in[rem] * m;
        q_out[idx] = (c_in[rem] + r_proj[idx]) * m;
    }
}

kernel void atlas_mask_atom_batched_f32(
    device float* x [[buffer(0)]],
    device const float* mask [[buffer(1)]],
    constant AtomBatchParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t LA = uint64_t(p.L) * 14u;
    uint64_t total = uint64_t(p.N) * LA * uint64_t(p.C);
    uint64_t idx = uint64_t(gid);
    if (idx < total) {
        uint64_t rem = idx % (LA * uint64_t(p.C));
        uint la = uint(rem / uint64_t(p.C));
        x[idx] *= mask[la];
    }
}

kernel void atlas_gather_atom_keys_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant AtomBatchParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.N) * uint64_t(p.W) * 168u * uint64_t(p.C);
    uint64_t idx = uint64_t(gid);
    if (idx < total) {
        uint c = uint(idx % uint64_t(p.C));
        uint64_t tmp = idx / uint64_t(p.C);
        uint ak = uint(tmp % 168u);
        tmp /= 168u;
        uint w = uint(tmp % uint64_t(p.W));
        uint b = uint(tmp / uint64_t(p.W));
        uint k = ak / 14u;
        uint a = ak % 14u;
        int ik = int(w * 4u + k) - 4;
        if (ik >= 0 && ik < int(p.L)) {
            dst[idx] = src[((size_t(b) * p.L + uint(ik)) * 14u + a) * p.C + c];
        } else {
            dst[idx] = 0.0f;
        }
    }
}

struct AtomSoftmaxParams {
    uint32_t N;
    uint32_t W;
    uint32_t H;
};

kernel void atlas_atom_attn_mask_bias_softmax_f32(
    device float* scores [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device const float* mask [[buffer(2)]],
    constant AtomSoftmaxParams& p [[buffer(3)]],
    uint row_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
    uint total_rows = p.N * p.W * p.H * 56u;
    if (row_idx >= total_rows) return;
    uint aq = row_idx % 56u;
    uint rem = row_idx / 56u;
    uint h = rem % p.H;
    rem /= p.H;
    uint w = rem % p.W;

    device float* sr = scores + size_t(row_idx) * 168u;
    device const float* br = bias + ((size_t(w) * p.H + h) * 56u + aq) * 168u;
    device const float* mr = mask + (size_t(w) * 56u + aq) * 168u;
    threadgroup float smem[32];
    uint nwarps = (tg_size + 31u) >> 5;

    float mx = -1e30f;
    for (uint k = tid; k < 168u; k += tg_size) {
        float m = (mr[k] > 0.5f) ? 0.0f : -1e9f;
        float v = sr[k] + m + br[k];
        sr[k] = v;
        mx = max(mx, v);
    }
    mx = simd_max(mx);
    if (simd_lane == 0u) smem[simd_id] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float tmx = (simd_lane < nwarps) ? smem[simd_lane] : -1e30f;
        tmx = simd_max(tmx);
        if (simd_lane == 0u) smem[0] = tmx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = smem[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sum = 0.0f;
    for (uint k = tid; k < 168u; k += tg_size) {
        float e = exp(sr[k] - mx);
        sr[k] = e;
        sum += e;
    }
    sum = simd_sum(sum);
    if (simd_lane == 0u) smem[simd_id] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float ts = (simd_lane < nwarps) ? smem[simd_lane] : 0.0f;
        ts = simd_sum(ts);
        if (simd_lane == 0u) smem[0] = (ts > 0.0f) ? (1.0f / ts) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = smem[0];
    for (uint k = tid; k < 168u; k += tg_size) sr[k] *= inv;
}

kernel void atlas_pool_atom_to_res_f32(
    device const float* q_proj [[buffer(0)]],
    device const float* s_proj [[buffer(1)]],
    device const float* mask14 [[buffer(2)]],
    device float* a_out [[buffer(3)]],
    constant AtomBatchParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.N) * uint64_t(p.L) * uint64_t(p.C);
    uint64_t idx = uint64_t(gid);
    if (idx < total) {
        uint c = uint(idx % uint64_t(p.C));
        uint64_t nl = idx / uint64_t(p.C);
        uint l = uint(nl % uint64_t(p.L));
        float denom = 0.0f;
        for (uint m = 0u; m < 14u; ++m) denom += mask14[size_t(l) * 14u + m];
        if (denom < 1.0f) denom = 1.0f;
        float sum = 0.0f;
        device const float* base = q_proj + nl * 14u * uint64_t(p.C) + c;
        for (uint m = 0u; m < 14u; ++m) {
            float v = base[size_t(m) * p.C];
            if (v > 0.0f) sum += v;
        }
        a_out[idx] = sum / denom + s_proj[size_t(l) * p.C + c];
    }
}

struct EdmCombineParams {
    uint32_t N;
    uint32_t L;
    float c_skip;
    float c_out;
};

kernel void atlas_edm_combine_f32(
    device const float* x_noisy [[buffer(0)]],
    device const float* r_update [[buffer(1)]],
    device const float* mask14 [[buffer(2)]],
    device float* x_out [[buffer(3)]],
    constant EdmCombineParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t LA = uint64_t(p.L) * 14u;
    uint64_t total = uint64_t(p.N) * LA * 3u;
    uint64_t idx = uint64_t(gid);
    if (idx < total) {
        uint64_t rem = idx % (LA * 3u);
        uint la = uint(rem / 3u);
        x_out[idx] = (p.c_skip * x_noisy[idx] + p.c_out * r_update[idx]) * mask14[la];
    }
}
