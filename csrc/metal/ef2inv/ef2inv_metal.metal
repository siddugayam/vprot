#include <metal_stdlib>
#include "common_math.metal"
using namespace metal;

// ============================================================================
// Native Apple Silicon Metal Kernels for vprot-ef2inv
// - Strict FP32 differentiable forward + backward (zero floating-point atomics!)
// - Dedicated threadgroup broadcast scalars (zero smem[0] WAR hazards)
// - Exact RoPE backward + optional --compat-drop-rope-grad (EF2INV-0003)
// - Exact Biohub structural losses (intra/inter contact, globularity, epitope)
//   and Algorithm 14 ESMC pseudo-perplexity NLL
// ============================================================================

constant int D_FT_TO_LM_AA[20] = {
    1, 6, 13, 9, 19, 12, 5, 2, 17, 8, 0, 11, 16, 14, 10, 4, 7, 18, 15, 3
};

constant int EF2_FT_AA_OFFSET = 2;
constant int EF2_FT_NUM_RES_TYPES = 33;
constant int EF2_ESM_CLS_ID = 0;
constant int EF2_ESM_EOS_ID = 2;
constant int EF2_ESM_AA_OFFSET = 4;
constant int EF2_ESM_MASK_ID = 32;
constant float EF2_ATOM_RMS_EPS = 1.1920928955078125e-7f;
constant int EF2_ATOM_HD = 32;

// Math & PRNG helpers consolidated into csrc/metal/common/common_math.metal
inline float ef2_erf_exact(float x) { return vprot_erf_exact(x); }
inline float ef2_sigmoid(float x) { return vprot_sigmoid(x); }
inline uint64_t ef2_drop_mix64(uint64_t z) { return vprot_splitmix64(z + 0x9E3779B97F4A7C15ull); }

// ============================================================================
// 1. Basic Elementwise & Utility Kernels
// ============================================================================

struct NParams {
    uint64_t n;
    float a;
    int32_t flag;
    int32_t pad;
};

kernel void ef2_add_inplace(
    device float* dst [[buffer(0)]],
    device const float* src [[buffer(1)]],
    constant NParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    if ((uint64_t)tid >= p.n) return;
    dst[tid] += src[tid];
}

kernel void ef2_add_scaled(
    device float* y [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const float* u [[buffer(2)]],
    constant NParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    if ((uint64_t)tid >= p.n) return;
    y[tid] = x[tid] + p.a * u[tid];
}

kernel void ef2_axpy(
    device float* y [[buffer(0)]],
    device const float* x [[buffer(1)]],
    constant NParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    if ((uint64_t)tid >= p.n) return;
    y[tid] += p.a * x[tid];
}

kernel void ef2_scale_inplace(
    device float* x [[buffer(0)]],
    constant NParams& p [[buffer(1)]],
    uint tid [[thread_position_in_grid]]) {
    if ((uint64_t)tid >= p.n) return;
    x[tid] *= p.a;
}

kernel void ef2_sigmoid_inplace(
    device float* x [[buffer(0)]],
    constant NParams& p [[buffer(1)]],
    uint tid [[thread_position_in_grid]]) {
    if ((uint64_t)tid >= p.n) return;
    x[tid] = ef2_sigmoid(x[tid]);
}

kernel void ef2_mul_out(
    device float* y [[buffer(0)]],
    device const float* a [[buffer(1)]],
    device const float* b [[buffer(2)]],
    constant NParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    if ((uint64_t)tid >= p.n) return;
    y[tid] = a[tid] * b[tid];
}

kernel void ef2_relu_out(
    device float* y [[buffer(0)]],
    device const float* x [[buffer(1)]],
    constant NParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    if ((uint64_t)tid >= p.n) return;
    y[tid] = fmax(x[tid], 0.0f);
}

kernel void ef2_silu_fwd(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant NParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    if ((uint64_t)tid >= p.n) return;
    float v = x[tid];
    y[tid] = v * ef2_sigmoid(v);
}

kernel void ef2_gelu_fwd(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant NParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    if ((uint64_t)tid >= p.n) return;
    y[tid] = vprot_gelu_exact(x[tid]);
}

kernel void ef2_gelu_bwd_inplace(
    device float* d [[buffer(0)]],
    device const float* x [[buffer(1)]],
    constant NParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    if ((uint64_t)tid >= p.n) return;
    d[tid] *= vprot_gelu_exact_grad(x[tid]);
}

kernel void ef2_gate_bwd(
    device const float* dy [[buffer(0)]],
    device const float* a [[buffer(1)]],
    device const float* sig [[buffer(2)]],
    device float* da [[buffer(3)]],
    device float* dpre [[buffer(4)]],
    constant NParams& p [[buffer(5)]],
    uint tid [[thread_position_in_grid]]) {
    if ((uint64_t)tid >= p.n) return;
    float s = sig[tid];
    float g = dy[tid];
    da[tid] = g * s;
    dpre[tid] = g * a[tid] * s * (1.0f - s);
}

kernel void ef2_cast_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant NParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    if ((uint64_t)tid >= p.n) return;
    dst[tid] = half(clamp(src[tid], -65504.0f, 65504.0f));
}

struct RowColParams {
    uint64_t rows;
    int32_t C;
    int32_t ld;
    int32_t flag;
    int32_t pad;
};

kernel void ef2_bias_add(
    device float* y [[buffer(0)]],
    device const float* b [[buffer(1)]],
    constant RowColParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    uint64_t total = p.rows * (uint64_t)p.C;
    if ((uint64_t)tid >= total) return;
    y[tid] += b[(uint64_t)tid % (uint64_t)p.C];
}

// SwiGLU forward consolidated into csrc/metal/common/common_ops.metal (`swiglu_split_f32_kernel`).

kernel void ef2_swiglu_bwd(
    device const float* h [[buffer(0)]],
    device const float* dg [[buffer(1)]],
    device float* dh [[buffer(2)]],
    constant RowColParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    uint64_t F = (uint64_t)p.C;
    uint64_t total = p.rows * F;
    if ((uint64_t)tid >= total) return;
    uint64_t r = (uint64_t)tid / F;
    uint64_t f = (uint64_t)tid % F;
    float a = h[r * 2ull * F + f];
    float b = h[r * 2ull * F + F + f];
    float sg = ef2_sigmoid(a);
    float g = dg[tid];
    dh[r * 2ull * F + f] = g * b * (sg + a * sg * (1.0f - sg));
    dh[r * 2ull * F + F + f] = g * a * sg;
}

struct CopyColsParams {
    uint64_t rows;
    int32_t cols;
    int32_t ldx;
    int32_t ldy;
    int32_t x_off;
    int32_t y_off;
    int32_t pad;
};

kernel void ef2_copy_cols(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant CopyColsParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    uint64_t total = p.rows * (uint64_t)p.cols;
    if ((uint64_t)tid >= total) return;
    uint64_t r = (uint64_t)tid / (uint64_t)p.cols;
    int c = (int)((uint64_t)tid % (uint64_t)p.cols);
    y[r * (uint64_t)p.ldy + (uint64_t)(p.y_off + c)] =
        x[r * (uint64_t)p.ldx + (uint64_t)(p.x_off + c)];
}

struct DropoutParams {
    uint64_t n;
    uint64_t seed;
    uint64_t stream;
    float p_drop;
    int32_t pad;
};

kernel void ef2_dropout_hash(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant DropoutParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    uint64_t t = (uint64_t)tid;
    if (t >= p.n) return;
    uint64_t h = ef2_drop_mix64(p.seed ^ ef2_drop_mix64(p.stream * 0x100000001B3ull + t));
    float u = (float)(h >> 40) * (1.0f / 16777216.0f);
    out[t] = (u < p.p_drop) ? 0.0f : (in[t] / (1.0f - p.p_drop));
}

// ============================================================================
// 2. LayerNorm Forward & Frozen-Weight Backward (Zero WAR race, Zero atomics)
// ============================================================================

struct LnParams {
    uint64_t rows;
    int32_t C;
    float eps;
    int32_t has_g;
    int32_t has_b;
    int32_t save_stats;
    int32_t accumulate;
    int32_t pad;
};

kernel void ef2_ln_fwd(
    device const float* x [[buffer(0)]],
    device const float* g [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device float* y [[buffer(3)]],
    device float* mean [[buffer(4)]],
    device float* rstd [[buffer(5)]],
    constant LnParams& p [[buffer(6)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint64_t r = (uint64_t)gid;
    if (r >= p.rows) return;
    int C = p.C;
    device const float* xr = x + r * (uint64_t)C;
    device float* yr = y + r * (uint64_t)C;

    threadgroup float sg_sum[8];
    threadgroup float s_mu;
    threadgroup float s_rs;

    float s = 0.0f;
    for (int c = (int)lid; c < C; c += (int)tg_size) s += xr[c];
    s = simd_sum(s);
    if (lane == 0) sg_sum[sg_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        uint n_sg = (tg_size + 31u) >> 5;
        float tot = 0.0f;
        for (uint k = 0; k < n_sg; ++k) tot += sg_sum[k];
        s_mu = tot / (float)C;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mu = s_mu;

    float v = 0.0f;
    for (int c = (int)lid; c < C; c += (int)tg_size) {
        float d = xr[c] - mu;
        v += d * d;
    }
    v = simd_sum(v);
    if (lane == 0) sg_sum[sg_id] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        uint n_sg = (tg_size + 31u) >> 5;
        float tot = 0.0f;
        for (uint k = 0; k < n_sg; ++k) tot += sg_sum[k];
        float rs = 1.0f / sqrt(tot / (float)C + p.eps);
        s_rs = rs;
        if (p.save_stats) {
            mean[r] = mu;
            rstd[r] = rs;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rs = s_rs;

    for (int c = (int)lid; c < C; c += (int)tg_size) {
        float gv = p.has_g ? g[c] : 1.0f;
        float bv = p.has_b ? b[c] : 0.0f;
        yr[c] = (xr[c] - mu) * rs * gv + bv;
    }
}

kernel void ef2_ln_fwd_f16(
    device const float* x [[buffer(0)]],
    device const float* g [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device half* y16 [[buffer(3)]],
    constant LnParams& p [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint64_t r = (uint64_t)gid;
    if (r >= p.rows) return;
    int C = p.C;
    device const float* xr = x + r * (uint64_t)C;
    device half* yr = y16 + r * (uint64_t)C;

    threadgroup float sg_sum[8];
    threadgroup float s_mu;
    threadgroup float s_rs;

    float s = 0.0f;
    for (int c = (int)lid; c < C; c += (int)tg_size) s += xr[c];
    s = simd_sum(s);
    if (lane == 0) sg_sum[sg_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        uint n_sg = (tg_size + 31u) >> 5;
        float tot = 0.0f;
        for (uint k = 0; k < n_sg; ++k) tot += sg_sum[k];
        s_mu = tot / (float)C;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mu = s_mu;

    float v = 0.0f;
    for (int c = (int)lid; c < C; c += (int)tg_size) {
        float d = xr[c] - mu;
        v += d * d;
    }
    v = simd_sum(v);
    if (lane == 0) sg_sum[sg_id] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        uint n_sg = (tg_size + 31u) >> 5;
        float tot = 0.0f;
        for (uint k = 0; k < n_sg; ++k) tot += sg_sum[k];
        s_rs = 1.0f / sqrt(tot / (float)C + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rs = s_rs;

    for (int c = (int)lid; c < C; c += (int)tg_size) {
        float gv = p.has_g ? g[c] : 1.0f;
        float bv = p.has_b ? b[c] : 0.0f;
        float val = (xr[c] - mu) * rs * gv + bv;
        yr[c] = half(clamp(val, -65504.0f, 65504.0f));
    }
}

kernel void ef2_ln_bwd_dx(
    device const float* x [[buffer(0)]],
    device const float* dy [[buffer(1)]],
    device const float* g [[buffer(2)]],
    device const float* mean [[buffer(3)]],
    device const float* rstd [[buffer(4)]],
    device float* dx [[buffer(5)]],
    constant LnParams& p [[buffer(6)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint64_t r = (uint64_t)gid;
    if (r >= p.rows) return;
    int C = p.C;
    device const float* xr = x + r * (uint64_t)C;
    device const float* dr = dy + r * (uint64_t)C;
    device float* ox = dx + r * (uint64_t)C;

    float mu = mean[r];
    float rs = rstd[r];

    threadgroup float sg1[8];
    threadgroup float sg2[8];
    threadgroup float s_s1;
    threadgroup float s_s2;

    float s1 = 0.0f;
    float s2 = 0.0f;
    for (int c = (int)lid; c < C; c += (int)tg_size) {
        float xh = (xr[c] - mu) * rs;
        float dh = dr[c] * (p.has_g ? g[c] : 1.0f);
        s1 += dh;
        s2 += dh * xh;
    }
    s1 = simd_sum(s1);
    s2 = simd_sum(s2);
    if (lane == 0) {
        sg1[sg_id] = s1;
        sg2[sg_id] = s2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        uint n_sg = (tg_size + 31u) >> 5;
        float t1 = 0.0f, t2 = 0.0f;
        for (uint k = 0; k < n_sg; ++k) {
            t1 += sg1[k];
            t2 += sg2[k];
        }
        s_s1 = t1 / (float)C;
        s_s2 = t2 / (float)C;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m1 = s_s1;
    float m2 = s_s2;

    for (int c = (int)lid; c < C; c += (int)tg_size) {
        float xh = (xr[c] - mu) * rs;
        float dh = dr[c] * (p.has_g ? g[c] : 1.0f);
        float v = rs * (dh - m1 - xh * m2);
        ox[c] = p.accumulate ? (ox[c] + v) : v;
    }
}

// ============================================================================
// 3. ESMC Kernels (Embedding, Exact Float64-Tabled RoPE Fwd/Bwd, Head Ops, SDPA)
// ============================================================================

struct EmbedParams {
    int32_t R;
    int32_t C;
    int32_t V;
    int32_t pad;
};

kernel void ef2_embed_lookup(
    device const int32_t* ids [[buffer(0)]],
    device const float* table [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant EmbedParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    uint64_t total = (uint64_t)p.R * (uint64_t)p.C;
    if ((uint64_t)tid >= total) return;
    uint64_t r = (uint64_t)tid / (uint64_t)p.C;
    int c = (int)((uint64_t)tid % (uint64_t)p.C);
    int id = clamp(ids[r], 0, p.V - 1);
    out[tid] = table[(uint64_t)id * (uint64_t)p.C + (uint64_t)c];
}

struct RopeTableParams {
    int32_t rows;
    int32_t heads;
    int32_t D;
    int32_t ld;
    float sign;       // +1.0 for forward, -1.0 for inverse (backward)
    int32_t has_pos;
};

kernel void ef2_rope_split_half(
    device float* x [[buffer(0)]],
    device const int32_t* pos [[buffer(1)]],
    device const float* cos_tbl [[buffer(2)]],
    device const float* sin_tbl [[buffer(3)]],
    constant RopeTableParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
    int half_d = p.D >> 1;
    uint64_t total = (uint64_t)p.rows * (uint64_t)p.heads * (uint64_t)half_d;
    if ((uint64_t)tid >= total) return;
    int d = (int)((uint64_t)tid % (uint64_t)half_d);
    uint64_t rem = (uint64_t)tid / (uint64_t)half_d;
    int h = (int)(rem % (uint64_t)p.heads);
    int row = (int)(rem / (uint64_t)p.heads);
    int pv = p.has_pos ? pos[row] : row;
    float c = cos_tbl[(uint64_t)pv * (uint64_t)half_d + (uint64_t)d];
    float s = sin_tbl[(uint64_t)pv * (uint64_t)half_d + (uint64_t)d] * p.sign;
    device float* ptr = x + (uint64_t)row * (uint64_t)p.ld + (uint64_t)h * (uint64_t)p.D + (uint64_t)d;
    float a = ptr[0];
    float b = ptr[half_d];
    ptr[0] = a * c - b * s;
    ptr[half_d] = a * s + b * c;
}

struct HeadsParams {
    int32_t R;
    int32_t H;
    int32_t D;
    int32_t ld;
    int32_t col_off;
    float scale;
};

kernel void ef2_to_heads(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant HeadsParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    uint64_t total = (uint64_t)p.R * (uint64_t)p.H * (uint64_t)p.D;
    if ((uint64_t)tid >= total) return;
    int d = (int)((uint64_t)tid % (uint64_t)p.D);
    uint64_t rem = (uint64_t)tid / (uint64_t)p.D;
    int h = (int)(rem % (uint64_t)p.H);
    int r = (int)(rem / (uint64_t)p.H);
    out[((uint64_t)h * (uint64_t)p.R + (uint64_t)r) * (uint64_t)p.D + (uint64_t)d] =
        in[(uint64_t)r * (uint64_t)p.ld + (uint64_t)(p.col_off + h * p.D + d)];
}

kernel void ef2_from_heads(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant HeadsParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    uint64_t total = (uint64_t)p.R * (uint64_t)p.H * (uint64_t)p.D;
    if ((uint64_t)tid >= total) return;
    int d = (int)((uint64_t)tid % (uint64_t)p.D);
    uint64_t rem = (uint64_t)tid / (uint64_t)p.D;
    int h = (int)(rem % (uint64_t)p.H);
    int r = (int)(rem / (uint64_t)p.H);
    out[(uint64_t)r * (uint64_t)p.ld + (uint64_t)(p.col_off + h * p.D + d)] =
        in[((uint64_t)h * (uint64_t)p.R + (uint64_t)r) * (uint64_t)p.D + (uint64_t)d] * p.scale;
}

struct EsmcSdpaParams {
    int32_t nh;
    int32_t R;
    int32_t has_seq;
    int32_t pad;
};

kernel void ef2_esmc_attn_softmax(
    device float* S [[buffer(0)]],
    device const int32_t* seq_id [[buffer(1)]],
    constant EsmcSdpaParams& p [[buffer(2)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint64_t total_rows = (uint64_t)p.nh * (uint64_t)p.R;
    if ((uint64_t)gid >= total_rows) return;
    int R = p.R;
    int q = (int)((uint64_t)gid % (uint64_t)R);
    int sq = p.has_seq ? seq_id[q] : 0;
    device float* row = S + (uint64_t)gid * (uint64_t)R;

    threadgroup float sg_val[8];
    threadgroup float s_mx;
    threadgroup float s_sum;

    float mx = -INFINITY;
    for (int k = (int)lid; k < R; k += (int)tg_size) {
        if (!p.has_seq || seq_id[k] == sq) {
            mx = fmax(mx, row[k]);
        }
    }
    mx = simd_max(mx);
    if (lane == 0) sg_val[sg_id] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        uint n_sg = (tg_size + 31u) >> 5;
        float m = -INFINITY;
        for (uint i = 0; i < n_sg; ++i) m = fmax(m, sg_val[i]);
        s_mx = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = s_mx;

    float sum = 0.0f;
    for (int k = (int)lid; k < R; k += (int)tg_size) {
        float e = (!p.has_seq || seq_id[k] == sq) ? exp(row[k] - mx) : 0.0f;
        row[k] = e;
        sum += e;
    }
    sum = simd_sum(sum);
    if (lane == 0) sg_val[sg_id] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        uint n_sg = (tg_size + 31u) >> 5;
        float tot = 0.0f;
        for (uint i = 0; i < n_sg; ++i) tot += sg_val[i];
        s_sum = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_sum;
    for (int k = (int)lid; k < R; k += (int)tg_size) {
        row[k] *= inv;
    }
}

kernel void ef2_esmc_attn_softmax_bwd(
    device float* dP [[buffer(0)]],
    device const float* P [[buffer(1)]],
    constant EsmcSdpaParams& p [[buffer(2)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint64_t total_rows = (uint64_t)p.nh * (uint64_t)p.R;
    if ((uint64_t)gid >= total_rows) return;
    int R = p.R;
    device float* dp = dP + (uint64_t)gid * (uint64_t)R;
    device const float* pr = P + (uint64_t)gid * (uint64_t)R;

    threadgroup float sg_val[8];
    threadgroup float s_dot;

    float dot = 0.0f;
    for (int k = (int)lid; k < R; k += (int)tg_size) {
        dot += pr[k] * dp[k];
    }
    dot = simd_sum(dot);
    if (lane == 0) sg_val[sg_id] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        uint n_sg = (tg_size + 31u) >> 5;
        float tot = 0.0f;
        for (uint i = 0; i < n_sg; ++i) tot += sg_val[i];
        s_dot = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dot = s_dot;
    for (int k = (int)lid; k < R; k += (int)tg_size) {
        dp[k] = pr[k] * (dp[k] - dot);
    }
}

// ============================================================================
// 4. LanguageModelShim & ZInit & Distogram Kernels
// ============================================================================

struct ScatterTokParams {
    int32_t T;
    int32_t C;
};

kernel void ef2_scatter_tokens(
    device const float* rows [[buffer(0)]],
    device const int32_t* token_to_row [[buffer(1)]],
    device const float* zero_row [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant ScatterTokParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
    uint64_t total = (uint64_t)p.T * (uint64_t)p.C;
    if ((uint64_t)tid >= total) return;
    int tok = (int)((uint64_t)tid / (uint64_t)p.C);
    int c = (int)((uint64_t)tid % (uint64_t)p.C);
    int r = token_to_row[tok];
    out[tid] = (r < 0) ? zero_row[c] : rows[(uint64_t)r * (uint64_t)p.C + (uint64_t)c];
}

struct PairJoinParams {
    int32_t T;
    int32_t i0;
    int32_t b;
    int32_t C;
};

kernel void ef2_pair_join(
    device const float* s [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant PairJoinParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    uint64_t total = (uint64_t)p.b * (uint64_t)p.T * (uint64_t)p.C;
    if ((uint64_t)tid >= total) return;
    int c = (int)((uint64_t)tid % (uint64_t)p.C);
    uint64_t ij = (uint64_t)tid / (uint64_t)p.C;
    int i = p.i0 + (int)(ij / (uint64_t)p.T);
    int j = (int)(ij % (uint64_t)p.T);
    float a = s[(uint64_t)i * (uint64_t)p.C + (uint64_t)c];
    float v = s[(uint64_t)j * (uint64_t)p.C + (uint64_t)c];
    out[ij * 2ull * (uint64_t)p.C + (uint64_t)c] = a * v;
    out[ij * 2ull * (uint64_t)p.C + (uint64_t)p.C + (uint64_t)c] = a - v;
}

struct RelPosParams {
    int32_t T;
    int32_t pad;
};

kernel void ef2_rel_onehot(
    device const int32_t* ri [[buffer(0)]],
    device const int32_t* asym [[buffer(1)]],
    device const int32_t* sym [[buffer(2)]],
    device const int32_t* ent [[buffer(3)]],
    device const int32_t* ti [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant RelPosParams& p [[buffer(6)]],
    uint tid [[thread_position_in_grid]]) {
    const int rb = 32, cb = 2, w = 66, W = 139;
    uint64_t total = (uint64_t)p.T * (uint64_t)p.T * (uint64_t)W;
    if ((uint64_t)tid >= total) return;
    int c = (int)((uint64_t)tid % (uint64_t)W);
    uint64_t ij = (uint64_t)tid / (uint64_t)W;
    int i = (int)(ij / (uint64_t)p.T);
    int j = (int)(ij % (uint64_t)p.T);
    bool same_c = (asym[i] == asym[j]);
    bool same_r = (ri[i] == ri[j]);
    int b0 = same_c ? clamp(ri[i] - ri[j] + rb, 0, 2 * rb) : (2 * rb + 1);
    int b1 = (same_c && same_r) ? clamp(ti[i] - ti[j] + rb, 0, 2 * rb) : (2 * rb + 1);
    int b3 = same_c ? (2 * cb + 1) : clamp(sym[i] - sym[j] + cb, 0, 2 * cb);
    bool hit = (c == b0) || (c == w + b1) || (c == 2 * w + 1 + b3) || (c == 2 * w && ent[i] == ent[j]);
    out[tid] = hit ? 1.0f : 0.0f;
}

struct OuterSumParams {
    int32_t T;
    int32_t C;
    int32_t has_bonds;
    int32_t has_lm;
};

kernel void ef2_outer_sum(
    device const float* rows [[buffer(0)]],
    device const float* cols [[buffer(1)]],
    device const float* bonds [[buffer(2)]],
    device const float* wb [[buffer(3)]],
    device const float* lm [[buffer(4)]],
    device float* z [[buffer(5)]],
    constant OuterSumParams& p [[buffer(6)]],
    uint tid [[thread_position_in_grid]]) {
    uint64_t total = (uint64_t)p.T * (uint64_t)p.T * (uint64_t)p.C;
    if ((uint64_t)tid >= total) return;
    int c = (int)((uint64_t)tid % (uint64_t)p.C);
    uint64_t ij = (uint64_t)tid / (uint64_t)p.C;
    int i = (int)(ij / (uint64_t)p.T);
    int j = (int)(ij % (uint64_t)p.T);
    float v = rows[(uint64_t)i * (uint64_t)p.C + (uint64_t)c]
            + cols[(uint64_t)j * (uint64_t)p.C + (uint64_t)c];
    if (p.has_bonds) v += bonds[ij] * wb[c];
    if (p.has_lm) v += lm[tid];
    z[tid] = v;
}

struct PairSumParams {
    int32_t T;
    int32_t C;
    int32_t by_row;
    int32_t pad;
};

kernel void ef2_pair_row_sum(
    device const float* dz [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant PairSumParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    uint64_t total = (uint64_t)p.T * (uint64_t)p.C;
    if ((uint64_t)tid >= total) return;
    int a = (int)((uint64_t)tid / (uint64_t)p.C);
    int c = (int)((uint64_t)tid % (uint64_t)p.C);
    float acc = 0.0f;
    for (int k = 0; k < p.T; ++k) {
        uint64_t ij = p.by_row ? ((uint64_t)a * (uint64_t)p.T + (uint64_t)k)
                               : ((uint64_t)k * (uint64_t)p.T + (uint64_t)a);
        acc += dz[ij * (uint64_t)p.C + (uint64_t)c];
    }
    out[tid] = acc;
}

struct SymParams {
    int32_t T;
    int32_t C;
    int32_t accumulate;
    int32_t pad;
};

kernel void ef2_sym(
    device const float* z [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant SymParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    uint64_t total = (uint64_t)p.T * (uint64_t)p.T * (uint64_t)p.C;
    if ((uint64_t)tid >= total) return;
    int c = (int)((uint64_t)tid % (uint64_t)p.C);
    uint64_t ij = (uint64_t)tid / (uint64_t)p.C;
    int i = (int)(ij / (uint64_t)p.T);
    int j = (int)(ij % (uint64_t)p.T);
    float v = z[tid] + z[((uint64_t)j * (uint64_t)p.T + (uint64_t)i) * (uint64_t)p.C + (uint64_t)c];
    if (p.accumulate) out[tid] += v;
    else out[tid] = v;
}

// ============================================================================
// 5. Atom Attention Encoder Kernels (Forward-Only, Exact FP32)
// ============================================================================

struct RmsModParams {
    int32_t rows;
    int32_t C;
    int32_t shift_idx;
    int32_t scale_idx;
};

kernel void ef2_rms_mod_fwd(
    device const float* x [[buffer(0)]],
    device const float* mod [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant RmsModParams& p [[buffer(3)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    int row = (int)gid;
    if (row >= p.rows) return;
    int C = p.C;
    device const float* xr = x + (uint64_t)row * (uint64_t)C;
    device const float* mr = mod + (uint64_t)row * 6ull * (uint64_t)C;
    device float* yr = y + (uint64_t)row * (uint64_t)C;

    threadgroup float sg_sum[8];
    threadgroup float s_iv;

    float s = 0.0f;
    for (int c = (int)lid; c < C; c += (int)tg_size) {
        s += xr[c] * xr[c];
    }
    s = simd_sum(s);
    if (lane == 0) sg_sum[sg_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        uint n_sg = (tg_size + 31u) >> 5;
        float tot = 0.0f;
        for (uint k = 0; k < n_sg; ++k) tot += sg_sum[k];
        s_iv = 1.0f / sqrt(tot / (float)C + EF2_ATOM_RMS_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float iv = s_iv;
    for (int c = (int)lid; c < C; c += (int)tg_size) {
        float h = xr[c] * iv;
        yr[c] = h * (1.0f + mr[p.scale_idx * C + c]) + mr[p.shift_idx * C + c];
    }
}

struct AtomGatedAddParams {
    int32_t A;
    int32_t C;
    int32_t which;
    int32_t pad;
};

kernel void ef2_atom_gated_add(
    device float* x [[buffer(0)]],
    device const float* mod [[buffer(1)]],
    device const float* d [[buffer(2)]],
    constant AtomGatedAddParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    uint64_t total = (uint64_t)p.A * (uint64_t)p.C;
    if ((uint64_t)tid >= total) return;
    uint64_t a = (uint64_t)tid / (uint64_t)p.C;
    int c = (int)((uint64_t)tid % (uint64_t)p.C);
    x[tid] += mod[a * 6ull * (uint64_t)p.C + (uint64_t)(p.which * p.C + c)] * d[tid];
}

struct AtomQkParams {
    int32_t A;
    int32_t C;
};

kernel void ef2_atom_qk_prep(
    device float* qkv [[buffer(0)]],
    device const float* cosT [[buffer(1)]],
    device const float* sinT [[buffer(2)]],
    constant AtomQkParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    int heads = p.C / EF2_ATOM_HD;
    uint64_t total = (uint64_t)p.A * 2ull * (uint64_t)heads;
    if ((uint64_t)tid >= total) return;
    int h = (int)((uint64_t)tid % (uint64_t)heads);
    int part = (int)(((uint64_t)tid / (uint64_t)heads) % 2ull);
    uint64_t a = (uint64_t)tid / (2ull * (uint64_t)heads);

    device float* ptr = qkv + a * 3ull * (uint64_t)p.C + (uint64_t)(part * p.C + h * EF2_ATOM_HD);
    float s = 0.0f;
    for (int d = 0; d < EF2_ATOM_HD; ++d) s += ptr[d] * ptr[d];
    float iv = 1.0f / sqrt(s / (float)EF2_ATOM_HD + EF2_ATOM_RMS_EPS);
    float n[32];
    for (int d = 0; d < EF2_ATOM_HD; ++d) n[d] = ptr[d] * iv;
    for (int d = 0; d < EF2_ATOM_HD; ++d) {
        float c = cosT[a * 16ull + (uint64_t)(d & 15)];
        float sn = sinT[a * 16ull + (uint64_t)(d & 15)];
        ptr[d] = n[d] * c + (d < 16 ? -1.0f : 1.0f) * n[d ^ 16] * sn;
    }
}

struct SwaParams {
    int32_t nValid;
    int32_t hw;
    int32_t C;
    float scale;
};

kernel void ef2_swa_scores(
    device const float* qkv [[buffer(0)]],
    device const int32_t* valid [[buffer(1)]],
    device float* P [[buffer(2)]],
    constant SwaParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    int heads = p.C / EF2_ATOM_HD;
    int W = 2 * p.hw + 1;
    uint64_t total = (uint64_t)heads * (uint64_t)p.nValid;
    if ((uint64_t)tid >= total) return;
    int h = (int)((uint64_t)tid / (uint64_t)p.nValid);
    int r = (int)((uint64_t)tid % (uint64_t)p.nValid);
    device const float* q = qkv + (uint64_t)valid[r] * 3ull * (uint64_t)p.C + (uint64_t)(h * EF2_ATOM_HD);
    device float* prow = P + (uint64_t)tid * (uint64_t)W;
    float mx = -INFINITY;
    for (int o = 0; o < W; ++o) {
        int k = r - p.hw + o;
        if (k < 0 || k >= p.nValid) {
            prow[o] = -INFINITY;
            continue;
        }
        device const float* kk = qkv + (uint64_t)valid[k] * 3ull * (uint64_t)p.C + (uint64_t)(p.C + h * EF2_ATOM_HD);
        float s = 0.0f;
        for (int d = 0; d < EF2_ATOM_HD; ++d) s += q[d] * kk[d];
        float sc = s * p.scale;
        prow[o] = sc;
        mx = fmax(mx, sc);
    }
    float sum = 0.0f;
    for (int o = 0; o < W; ++o) {
        float e = (prow[o] == -INFINITY) ? 0.0f : exp(prow[o] - mx);
        prow[o] = e;
        sum += e;
    }
    float inv = 1.0f / sum;
    for (int o = 0; o < W; ++o) prow[o] *= inv;
}

kernel void ef2_swa_apply(
    device const float* qkv [[buffer(0)]],
    device const int32_t* valid [[buffer(1)]],
    device const float* P [[buffer(2)]],
    device float* ctx [[buffer(3)]],
    constant SwaParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
    int heads = p.C / EF2_ATOM_HD;
    int W = 2 * p.hw + 1;
    uint64_t total = (uint64_t)heads * (uint64_t)p.nValid * (uint64_t)EF2_ATOM_HD;
    if ((uint64_t)tid >= total) return;
    int d = (int)((uint64_t)tid % (uint64_t)EF2_ATOM_HD);
    uint64_t hr = (uint64_t)tid / (uint64_t)EF2_ATOM_HD;
    int h = (int)(hr / (uint64_t)p.nValid);
    int r = (int)(hr % (uint64_t)p.nValid);
    device const float* prow = P + hr * (uint64_t)W;
    float s = 0.0f;
    for (int o = 0; o < W; ++o) {
        int k = r - p.hw + o;
        if (k < 0 || k >= p.nValid) continue;
        s += prow[o] * qkv[(uint64_t)valid[k] * 3ull * (uint64_t)p.C + (uint64_t)(2 * p.C + h * EF2_ATOM_HD + d)];
    }
    ctx[(uint64_t)valid[r] * (uint64_t)p.C + (uint64_t)(h * EF2_ATOM_HD + d)] = s;
}

kernel void ef2_atom_gate_live(
    device const float* ctx [[buffer(0)]],
    device const float* g [[buffer(1)]],
    device const float* mask [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant AtomQkParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
    uint64_t total = (uint64_t)p.A * (uint64_t)p.C;
    if ((uint64_t)tid >= total) return;
    uint64_t a = (uint64_t)tid / (uint64_t)p.C;
    out[tid] = (mask[a] == 0.0f) ? 0.0f : (ctx[tid] * ef2_sigmoid(g[tid]));
}

struct PoolParams {
    int32_t T;
    int32_t Ct;
    int32_t Si;
    int32_t pad;
};

kernel void ef2_atom_pool_to_sinputs(
    device const float* tok_a [[buffer(0)]],
    device const int32_t* tok_start [[buffer(1)]],
    device const int32_t* tok_atoms [[buffer(2)]],
    device float* s_inputs [[buffer(3)]],
    constant PoolParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
    uint64_t total = (uint64_t)p.T * (uint64_t)p.Ct;
    if ((uint64_t)tid >= total) return;
    int tok = (int)((uint64_t)tid / (uint64_t)p.Ct);
    int c = (int)((uint64_t)tid % (uint64_t)p.Ct);
    int a0 = tok_start[tok];
    int a1 = tok_start[tok + 1];
    float s = 0.0f;
    for (int k = a0; k < a1; ++k) {
        s += tok_a[(uint64_t)tok_atoms[k] * (uint64_t)p.Ct + (uint64_t)c];
    }
    s_inputs[(uint64_t)tok * (uint64_t)p.Si + (uint64_t)c] = (a1 > a0) ? (s / (float)(a1 - a0)) : 0.0f;
}

// ============================================================================
// 6. TriMul Tiled Channel-Major Split/Merge Kernels (Blocked [a | b], Zero Atomics)
// ============================================================================

struct TriChanParams {
    uint64_t pr1;
    int32_t I;
    int32_t pad;
};

kernel void ef2_tri_split_ab_tiled(
    device const float* proj [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device float* A_out [[buffer(2)]],
    device float* B_out [[buffer(3)]],
    constant TriChanParams& p [[buffer(4)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup float tile[32][33];
    int I = p.I;
    int I2 = 2 * I;
    uint64_t pr1 = p.pr1;
    int c0 = (int)gid.x * 32;
    uint64_t r0 = (uint64_t)gid.y * 32ull;

    for (int k = 0; k < 32; k += 8) {
        uint64_t r = r0 + (uint64_t)(lid.y + k);
        int c = c0 + (int)lid.x;
        float v = 0.0f;
        if (r < pr1 && c < I2) {
            uint64_t idx = r * (uint64_t)I2 + (uint64_t)c;
            v = proj[idx] * gate[idx];
        }
        tile[lid.y + k][lid.x] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k = 0; k < 32; k += 8) {
        int c = c0 + (int)(lid.y + k);
        uint64_t r = r0 + (uint64_t)lid.x;
        if (c < I2 && r < pr1) {
            float v = tile[lid.x][lid.y + k];
            if (c < I) A_out[(uint64_t)c * pr1 + r] = v;
            else B_out[(uint64_t)(c - I) * pr1 + r] = v;
        }
    }
}

kernel void ef2_tri_merge_center_tiled(
    device const float* ccm [[buffer(0)]],
    device float* center [[buffer(1)]],
    constant TriChanParams& p [[buffer(2)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup float tile[32][33];
    int I = p.I;
    uint64_t pr1 = p.pr1;
    int c0 = (int)gid.x * 32;
    uint64_t r0 = (uint64_t)gid.y * 32ull;

    for (int k = 0; k < 32; k += 8) {
        int c = c0 + (int)(lid.y + k);
        uint64_t r = r0 + (uint64_t)lid.x;
        float v = 0.0f;
        if (c < I && r < pr1) v = ccm[(uint64_t)c * pr1 + r];
        tile[lid.y + k][lid.x] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k = 0; k < 32; k += 8) {
        uint64_t r = r0 + (uint64_t)(lid.y + k);
        int c = c0 + (int)lid.x;
        if (r < pr1 && c < I) {
            center[r * (uint64_t)I + (uint64_t)c] = tile[lid.x][lid.y + k];
        }
    }
}

kernel void ef2_tri_split_dcenter_tiled(
    device const float* dcenter [[buffer(0)]],
    device float* dccm [[buffer(1)]],
    constant TriChanParams& p [[buffer(2)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup float tile[32][33];
    int I = p.I;
    uint64_t pr1 = p.pr1;
    int c0 = (int)gid.x * 32;
    uint64_t r0 = (uint64_t)gid.y * 32ull;

    for (int k = 0; k < 32; k += 8) {
        uint64_t r = r0 + (uint64_t)(lid.y + k);
        int c = c0 + (int)lid.x;
        float v = 0.0f;
        if (r < pr1 && c < I) v = dcenter[r * (uint64_t)I + (uint64_t)c];
        tile[lid.y + k][lid.x] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k = 0; k < 32; k += 8) {
        int c = c0 + (int)(lid.y + k);
        uint64_t r = r0 + (uint64_t)lid.x;
        if (c < I && r < pr1) {
            dccm[(uint64_t)c * pr1 + r] = tile[lid.x][lid.y + k];
        }
    }
}

kernel void ef2_tri_merge_gate_bwd_tiled(
    device const float* dA [[buffer(0)]],
    device const float* dB [[buffer(1)]],
    device const float* proj [[buffer(2)]],
    device const float* gate [[buffer(3)]],
    device float* dproj [[buffer(4)]],
    device float* dgp [[buffer(5)]],
    constant TriChanParams& p [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup float tile[32][33];
    int I = p.I;
    int I2 = 2 * I;
    uint64_t pr1 = p.pr1;
    int c0 = (int)gid.x * 32;
    uint64_t r0 = (uint64_t)gid.y * 32ull;

    for (int k = 0; k < 32; k += 8) {
        int c = c0 + (int)(lid.y + k);
        uint64_t r = r0 + (uint64_t)lid.x;
        float v = 0.0f;
        if (c < I2 && r < pr1) {
            if (c < I) v = dA[(uint64_t)c * pr1 + r];
            else v = dB[(uint64_t)(c - I) * pr1 + r];
        }
        tile[lid.y + k][lid.x] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k = 0; k < 32; k += 8) {
        uint64_t r = r0 + (uint64_t)(lid.y + k);
        int c = c0 + (int)lid.x;
        if (r < pr1 && c < I2) {
            uint64_t idx = r * (uint64_t)I2 + (uint64_t)c;
            float d = tile[lid.x][lid.y + k];
            float sg = gate[idx];
            dproj[idx] = d * sg;
            dgp[idx] = d * proj[idx] * sg * (1.0f - sg);
        }
    }
}

// ============================================================================
// 7. Softmax, Soft-AAtype Splicing, Structural Losses, and PLM NLL (Zero Atomics)
// ============================================================================

struct SoftmaxTempParams {
    int32_t L_b;
    float inv_T;
};

kernel void ef2_softmax_temp_fwd(
    device const float* logits [[buffer(0)]],
    device float* probs [[buffer(1)]],
    constant SoftmaxTempParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    int i = (int)tid;
    if (i >= p.L_b) return;
    device const float* lg = logits + i * 20;
    device float* pr = probs + i * 20;
    float mx = -1e30f;
    for (int a = 0; a < 20; ++a) mx = fmax(mx, lg[a] * p.inv_T);
    float sum = 0.0f;
    float tmp[20];
    for (int a = 0; a < 20; ++a) {
        tmp[a] = exp(lg[a] * p.inv_T - mx);
        sum += tmp[a];
    }
    float inv_s = 1.0f / sum;
    for (int a = 0; a < 20; ++a) pr[a] = tmp[a] * inv_s;
}

kernel void ef2_softmax_temp_bwd(
    device const float* probs [[buffer(0)]],
    device const float* dprobs [[buffer(1)]],
    device float* dlogits [[buffer(2)]],
    constant SoftmaxTempParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    int i = (int)tid;
    if (i >= p.L_b) return;
    device const float* pr = probs + i * 20;
    device const float* dp = dprobs + i * 20;
    device float* dl = dlogits + i * 20;
    float dot = 0.0f;
    for (int a = 0; a < 20; ++a) dot += pr[a] * dp[a];
    for (int a = 0; a < 20; ++a) dl[a] = pr[a] * (dp[a] - dot) * p.inv_T;
}

struct SpliceParams {
    int32_t L_t;
    int32_t L_b;
    int32_t Ct;
    int32_t Si;
};

kernel void ef2_splice_soft_aatype(
    device const int32_t* target_ft_aa [[buffer(0)]],
    device const float* binder_probs [[buffer(1)]],
    device float* s_inputs [[buffer(2)]],
    constant SpliceParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    int T = p.L_t + p.L_b;
    uint64_t total = (uint64_t)T * (uint64_t)EF2_FT_NUM_RES_TYPES;
    if ((uint64_t)tid >= total) return;
    int t = (int)((uint64_t)tid / (uint64_t)EF2_FT_NUM_RES_TYPES);
    int k = (int)((uint64_t)tid % (uint64_t)EF2_FT_NUM_RES_TYPES);
    float val = 0.0f;
    if (t < p.L_t) {
        int aa = target_ft_aa[t];
        val = (k == aa + EF2_FT_AA_OFFSET) ? 1.0f : 0.0f;
    } else {
        int bi = t - p.L_t;
        if (k >= EF2_FT_AA_OFFSET && k < EF2_FT_AA_OFFSET + 20) {
            val = binder_probs[bi * 20 + (k - EF2_FT_AA_OFFSET)];
        }
    }
    s_inputs[(uint64_t)t * (uint64_t)p.Si + (uint64_t)(p.Ct + k)] = val;
}

kernel void ef2_extract_binder_grad(
    device const float* ds_inputs [[buffer(0)]],
    device float* d_binder_probs [[buffer(1)]],
    constant SpliceParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    int idx = (int)tid;
    if (idx >= p.L_b * 20) return;
    int bi = idx / 20;
    int a = idx % 20;
    d_binder_probs[idx] =
        ds_inputs[(uint64_t)(p.L_t + bi) * (uint64_t)p.Si + (uint64_t)(p.Ct + EF2_FT_AA_OFFSET + a)];
}

struct EntropyParams {
    int32_t T;
    int32_t B;
    float cutoff;
    int32_t pad;
};

kernel void ef2_binned_entropy_fwd(
    device const float* dgram [[buffer(0)]],
    device const float* bin_dist [[buffer(1)]],
    device float* entropy [[buffer(2)]],
    constant EntropyParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    uint64_t ij = (uint64_t)tid;
    if (ij >= (uint64_t)p.T * (uint64_t)p.T) return;
    device const float* d = dgram + ij * (uint64_t)p.B;

    float mx_all = -1e30f;
    float mx_cut = -1e30f;
    for (int b = 0; b < p.B; ++b) {
        float v = d[b];
        mx_all = fmax(mx_all, v);
        float vm = (bin_dist[b] < p.cutoff) ? v : (v - 1e7f);
        mx_cut = fmax(mx_cut, vm);
    }
    float sum_all = 0.0f;
    float sum_cut = 0.0f;
    for (int b = 0; b < p.B; ++b) {
        float v = d[b];
        sum_all += exp(v - mx_all);
        float vm = (bin_dist[b] < p.cutoff) ? v : (v - 1e7f);
        sum_cut += exp(vm - mx_cut);
    }
    float lse_all = mx_all + log(sum_all);
    float inv_cut = 1.0f / sum_cut;
    float H = 0.0f;
    for (int b = 0; b < p.B; ++b) {
        float v = d[b];
        float vm = (bin_dist[b] < p.cutoff) ? v : (v - 1e7f);
        float q = exp(vm - mx_cut) * inv_cut;
        H -= q * (v - lse_all);
    }
    entropy[ij] = H;
}

struct MinkParams {
    int32_t T;
    int32_t k;
    int32_t min_sep;
    float loss_weight;
};

kernel void ef2_contact_mink_weights(
    device const float* metric [[buffer(0)]],
    device const uint8_t* row_mask [[buffer(1)]],
    device const uint8_t* col_mask [[buffer(2)]],
    device float* row_vals [[buffer(3)]],
    device float* pair_grad_scale [[buffer(4)]],
    constant MinkParams& p [[buffer(5)]],
    uint tid [[thread_position_in_grid]]) {
    int i = (int)tid;
    if (i >= p.T) return;

    for (int j = 0; j < p.T; ++j) {
        pair_grad_scale[(uint64_t)i * (uint64_t)p.T + (uint64_t)j] = 0.0f;
    }
    if (!row_mask[i]) {
        row_vals[i] = 0.0f;
        return;
    }

    int n_rows_active = 0;
    for (int r = 0; r < p.T; ++r) n_rows_active += row_mask[r] ? 1 : 0;
    float row_scale = p.loss_weight / ((float)n_rows_active + 1e-8f);

    float best_v[8];
    int best_j[8];
    for (int m = 0; m < p.k; ++m) {
        best_v[m] = 1e30f;
        best_j[m] = -1;
    }
    int valid_cnt = 0;
    for (int j = 0; j < p.T; ++j) {
        if (!col_mask[j]) continue;
        if (p.min_sep > 0 && abs(i - j) < p.min_sep) continue;
        float v = metric[(uint64_t)i * (uint64_t)p.T + (uint64_t)j];
        ++valid_cnt;
        if (v < best_v[p.k - 1]) {
            int pos = p.k - 1;
            while (pos > 0 && v < best_v[pos - 1]) {
                best_v[pos] = best_v[pos - 1];
                best_j[pos] = best_j[pos - 1];
                --pos;
            }
            best_v[pos] = v;
            best_j[pos] = j;
        }
    }
    int used = (valid_cnt < p.k) ? valid_cnt : p.k;
    float sum = 0.0f;
    float pair_w = row_scale / ((float)used + 1e-8f);
    for (int m = 0; m < used; ++m) {
        sum += best_v[m];
        if (best_j[m] >= 0) {
            pair_grad_scale[(uint64_t)i * (uint64_t)p.T + (uint64_t)best_j[m]] = pair_w;
        }
    }
    row_vals[i] = sum / ((float)used + 1e-8f);
}

kernel void ef2_binned_entropy_bwd(
    device const float* dgram [[buffer(0)]],
    device const float* bin_dist [[buffer(1)]],
    device const float* pair_grad_scale [[buffer(2)]],
    device float* d_dgram [[buffer(3)]],
    constant EntropyParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
    uint64_t ij = (uint64_t)tid;
    if (ij >= (uint64_t)p.T * (uint64_t)p.T) return;
    float scale = pair_grad_scale[ij];
    if (scale == 0.0f) return;

    device const float* d = dgram + ij * (uint64_t)p.B;
    device float* dd = d_dgram + ij * (uint64_t)p.B;

    float mx_all = -1e30f;
    float mx_cut = -1e30f;
    for (int b = 0; b < p.B; ++b) {
        float v = d[b];
        mx_all = fmax(mx_all, v);
        float vm = (bin_dist[b] < p.cutoff) ? v : (v - 1e7f);
        mx_cut = fmax(mx_cut, vm);
    }
    float sum_all = 0.0f;
    float sum_cut = 0.0f;
    for (int b = 0; b < p.B; ++b) {
        float v = d[b];
        sum_all += exp(v - mx_all);
        float vm = (bin_dist[b] < p.cutoff) ? v : (v - 1e7f);
        sum_cut += exp(vm - mx_cut);
    }
    float lse_all = mx_all + log(sum_all);
    float inv_all = 1.0f / sum_all;
    float inv_cut = 1.0f / sum_cut;

    float H = 0.0f;
    for (int b = 0; b < p.B; ++b) {
        float v = d[b];
        float vm = (bin_dist[b] < p.cutoff) ? v : (v - 1e7f);
        float q = exp(vm - mx_cut) * inv_cut;
        H -= q * (v - lse_all);
    }
    for (int b = 0; b < p.B; ++b) {
        float v = d[b];
        float vm = (bin_dist[b] < p.cutoff) ? v : (v - 1e7f);
        float pr = exp(v - mx_all) * inv_all;
        float q = exp(vm - mx_cut) * inv_cut;
        float log_p = v - lse_all;
        float dH_dv = (pr - q) - q * (log_p + H);
        dd[b] += scale * dH_dv;
    }
}

struct GlobParams {
    int32_t T;
    int32_t L_t;
    int32_t L_b;
    int32_t B;
    float d_esq_scale;
    int32_t pad;
};

kernel void ef2_glob_pair_sq(
    device const float* dgram [[buffer(0)]],
    device const float* bin_dist [[buffer(1)]],
    device float* e_sq_out [[buffer(2)]],
    constant GlobParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    uint64_t idx = (uint64_t)tid;
    if (idx >= (uint64_t)p.L_b * (uint64_t)p.L_b) return;
    int bi = (int)(idx / (uint64_t)p.L_b);
    int bj = (int)(idx % (uint64_t)p.L_b);
    if (bj >= bi) {
        e_sq_out[idx] = 0.0f;
        return;
    }
    device const float* d =
        dgram + ((uint64_t)(p.L_t + bi) * (uint64_t)p.T + (uint64_t)(p.L_t + bj)) * (uint64_t)p.B;
    float mx = -1e30f;
    for (int b = 0; b < p.B; ++b) mx = fmax(mx, d[b]);
    float sum = 0.0f;
    for (int b = 0; b < p.B; ++b) sum += exp(d[b] - mx);
    float inv_s = 1.0f / sum;
    float esq = 0.0f;
    for (int b = 0; b < p.B; ++b) {
        float pr = exp(d[b] - mx) * inv_s;
        float bd = fmin(bin_dist[b], 27.0f);
        esq += pr * bd * bd;
    }
    e_sq_out[idx] = esq;
}

kernel void ef2_glob_bwd(
    device const float* dgram [[buffer(0)]],
    device const float* bin_dist [[buffer(1)]],
    device float* d_dgram [[buffer(2)]],
    constant GlobParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    uint64_t idx = (uint64_t)tid;
    if (idx >= (uint64_t)p.L_b * (uint64_t)p.L_b) return;
    int bi = (int)(idx / (uint64_t)p.L_b);
    int bj = (int)(idx % (uint64_t)p.L_b);
    if (bj >= bi) return;
    uint64_t off = ((uint64_t)(p.L_t + bi) * (uint64_t)p.T + (uint64_t)(p.L_t + bj)) * (uint64_t)p.B;
    device const float* d = dgram + off;
    device float* dd = d_dgram + off;

    float mx = -1e30f;
    for (int b = 0; b < p.B; ++b) mx = fmax(mx, d[b]);
    float sum = 0.0f;
    for (int b = 0; b < p.B; ++b) sum += exp(d[b] - mx);
    float inv_s = 1.0f / sum;
    float esq = 0.0f;
    for (int b = 0; b < p.B; ++b) {
        float pr = exp(d[b] - mx) * inv_s;
        float bd = fmin(bin_dist[b], 27.0f);
        esq += pr * bd * bd;
    }
    for (int b = 0; b < p.B; ++b) {
        float pr = exp(d[b] - mx) * inv_s;
        float bd = fmin(bin_dist[b], 27.0f);
        dd[b] += p.d_esq_scale * pr * (bd * bd - esq);
    }
}

kernel void ef2_epitope_measure_fwd(
    device const float* dgram [[buffer(0)]],
    device const float* bin_dist [[buffer(1)]],
    device float* measure [[buffer(2)]],
    constant EntropyParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    uint64_t ij = (uint64_t)tid;
    if (ij >= (uint64_t)p.T * (uint64_t)p.T) return;
    device const float* d = dgram + ij * (uint64_t)p.B;
    float mx = -1e30f;
    for (int b = 0; b < p.B; ++b) mx = fmax(mx, d[b]);
    float sum = 0.0f;
    for (int b = 0; b < p.B; ++b) sum += exp(d[b] - mx);
    float inv_s = 1.0f / sum;
    float p_pos = 0.0f;
    for (int b = 0; b < p.B; ++b) {
        if (bin_dist[b] < p.cutoff) p_pos += exp(d[b] - mx) * inv_s;
    }
    measure[ij] = -log(p_pos + 1e-8f);
}

kernel void ef2_epitope_measure_bwd(
    device const float* dgram [[buffer(0)]],
    device const float* bin_dist [[buffer(1)]],
    device const float* pair_grad_scale [[buffer(2)]],
    device float* d_dgram [[buffer(3)]],
    constant EntropyParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
    uint64_t ij = (uint64_t)tid;
    if (ij >= (uint64_t)p.T * (uint64_t)p.T) return;
    float scale = pair_grad_scale[ij];
    if (scale == 0.0f) return;
    device const float* d = dgram + ij * (uint64_t)p.B;
    device float* dd = d_dgram + ij * (uint64_t)p.B;

    float mx = -1e30f;
    for (int b = 0; b < p.B; ++b) mx = fmax(mx, d[b]);
    float sum = 0.0f;
    for (int b = 0; b < p.B; ++b) sum += exp(d[b] - mx);
    float inv_s = 1.0f / sum;
    float p_pos = 0.0f;
    for (int b = 0; b < p.B; ++b) {
        if (bin_dist[b] < p.cutoff) p_pos += exp(d[b] - mx) * inv_s;
    }
    float coeff = -scale / (p_pos + 1e-8f);
    for (int b = 0; b < p.B; ++b) {
        float pr = exp(d[b] - mx) * inv_s;
        float ind = (bin_dist[b] < p.cutoff) ? 1.0f : 0.0f;
        dd[b] += coeff * pr * (ind - p_pos);
    }
}

// ============================================================================
// 8. Algorithm 14 ESMC Pseudo-Perplexity NLL Kernels
// ============================================================================

struct PlmInputParams {
    int32_t L_b;
    int32_t n_passes;
    int32_t vocab;
    int32_t straight_through;
    int32_t total_masked;
    int32_t pad;
};

kernel void ef2_build_plm_inputs(
    device const float* binder_probs [[buffer(0)]],
    device const uint8_t* pass_masks [[buffer(1)]],
    device float* target_esm [[buffer(2)]],
    device float* masked_chunks [[buffer(3)]],
    constant PlmInputParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
    int seq_len = p.L_b + 2;
    int total_rows = p.n_passes * seq_len;
    uint64_t total = (uint64_t)total_rows * (uint64_t)p.vocab;
    if ((uint64_t)tid >= total) return;

    int row = (int)((uint64_t)tid / (uint64_t)p.vocab);
    int v = (int)((uint64_t)tid % (uint64_t)p.vocab);
    int pass = row / seq_len;
    int pos = row % seq_len;

    if (pos == 0) {
        masked_chunks[tid] = (v == EF2_ESM_CLS_ID) ? 1.0f : 0.0f;
        return;
    }
    if (pos == seq_len - 1) {
        masked_chunks[tid] = (v == EF2_ESM_EOS_ID) ? 1.0f : 0.0f;
        return;
    }
    int bi = pos - 1;
    int best_esm = 0;
    float best_p = -1.0f;
    float esm_p_for_v = 0.0f;
    for (int ft = 0; ft < 20; ++ft) {
        float pr = binder_probs[bi * 20 + ft];
        int esm = D_FT_TO_LM_AA[ft];
        if (pass == 0 && v == 0) {
            target_esm[bi * 20 + esm] = pr;
        }
        if (v == EF2_ESM_AA_OFFSET + esm) {
            esm_p_for_v = pr;
        }
        if (pr > best_p || (pr == best_p && esm < best_esm)) {
            best_p = pr;
            best_esm = esm;
        }
    }
    if (pass_masks[pass * p.L_b + bi]) {
        masked_chunks[tid] = (v == EF2_ESM_MASK_ID) ? 1.0f : 0.0f;
    } else if (p.straight_through) {
        masked_chunks[tid] = (v == EF2_ESM_AA_OFFSET + best_esm) ? 1.0f : 0.0f;
    } else {
        masked_chunks[tid] = esm_p_for_v;
    }
}

kernel void ef2_plm_nll_fwd_bwd(
    device const float* logits [[buffer(0)]],
    device const float* target_esm [[buffer(1)]],
    device const uint8_t* pass_masks [[buffer(2)]],
    device float* nll_buf [[buffer(3)]],
    device float* d_logits [[buffer(4)]],
    device float* d_target_per_pass [[buffer(5)]],
    constant PlmInputParams& p [[buffer(6)]],
    uint tid [[thread_position_in_grid]]) {
    int seq_len = p.L_b + 2;
    int row = (int)tid;
    if (row >= p.n_passes * seq_len) return;

    int pass = row / seq_len;
    int pos = row % seq_len;
    device float* dl = d_logits + (uint64_t)row * (uint64_t)p.vocab;

    if (pos == 0 || pos == seq_len - 1) {
        for (int v = 0; v < p.vocab; ++v) dl[v] = 0.0f;
        return;
    }
    int bi = pos - 1;
    int m_idx = pass * p.L_b + bi;
    device float* dt = d_target_per_pass + (uint64_t)m_idx * 20ull;

    if (!pass_masks[m_idx]) {
        nll_buf[m_idx] = 0.0f;
        for (int v = 0; v < p.vocab; ++v) dl[v] = 0.0f;
        for (int a = 0; a < 20; ++a) dt[a] = 0.0f;
        return;
    }

    device const float* lg = logits + (uint64_t)row * (uint64_t)p.vocab;
    float mx = -1e30f;
    for (int v = 0; v < p.vocab; ++v) mx = fmax(mx, lg[v]);
    float sum = 0.0f;
    for (int v = 0; v < p.vocab; ++v) sum += exp(lg[v] - mx);
    float lse = mx + log(sum);
    float inv_s = 1.0f / sum;
    float inv_m = 1.0f / (float)p.total_masked;

    device const float* tw = target_esm + bi * 20;
    float tw_sum = 0.0f;
    float nll = 0.0f;
    for (int a = 0; a < 20; ++a) {
        float lp = lg[EF2_ESM_AA_OFFSET + a] - lse;
        tw_sum += tw[a];
        nll -= lp * tw[a];
        dt[a] = -lp * inv_m;
    }
    nll_buf[m_idx] = nll;

    for (int v = 0; v < p.vocab; ++v) {
        float pr = exp(lg[v] - mx) * inv_s;
        float t = (v >= EF2_ESM_AA_OFFSET && v < EF2_ESM_AA_OFFSET + 20) ? tw[v - EF2_ESM_AA_OFFSET] : 0.0f;
        dl[v] = (pr * tw_sum - t) * inv_m;
    }
}

kernel void ef2_plm_reduce_binder_grad(
    device const float* d_target_per_pass [[buffer(0)]],
    device const float* d_chunks [[buffer(1)]],
    device const uint8_t* pass_masks [[buffer(2)]],
    device float* d_binder_probs [[buffer(3)]],
    constant PlmInputParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
    int idx = (int)tid;
    if (idx >= p.L_b * 20) return;
    int bi = idx / 20;
    int ft = idx % 20;
    int esm = D_FT_TO_LM_AA[ft];
    int seq_len = p.L_b + 2;

    float acc = 0.0f;
    for (int pass = 0; pass < p.n_passes; ++pass) {
        int m_idx = pass * p.L_b + bi;
        acc += d_target_per_pass[(uint64_t)m_idx * 20ull + (uint64_t)esm];
        if (!pass_masks[m_idx]) {
            int row = pass * seq_len + (bi + 1);
            acc += d_chunks[(uint64_t)row * (uint64_t)p.vocab + (uint64_t)(EF2_ESM_AA_OFFSET + esm)];
        }
    }
    d_binder_probs[idx] = acc;
}
