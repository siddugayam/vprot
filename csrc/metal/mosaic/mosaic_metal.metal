#include <metal_stdlib>
#include <metal_simdgroup>
#include "common_math.metal"
using namespace metal;

// ============================================================================
// vprot-mosaic Metal Shaders (AF3-lineage Boltz-2 / OpenFold3 / Protenix-2)
// Strict FP32 deterministic compute: ZERO floating-point atomics!
// (Math helpers consolidated into csrc/metal/common/common_math.metal)
// ============================================================================

inline float m_sigmoid(float x) { return vprot_sigmoid(x); }
inline float m_erf(float x) { return vprot_erf_exact(x); }
inline float m_gelu(float x) { return vprot_gelu_exact(x); }
inline float m_gelu_grad(float x) { return vprot_gelu_exact_grad(x); }

inline int m_bond_type_row(int code) {
    return (code > 0 && code < 6) ? (code + 1) : 0;
}

inline int m_plane_of(int c, int C2, int inter) {
    return inter ? ((c & 1) * (C2 / 2) + (c >> 1)) : c;
}

// ============================================================================
// Basic Elementwise Kernels
// ============================================================================

struct ElemNParams { uint n; float a; float b; uint flags; };

kernel void mosaic_add_f32(
    device float* y [[buffer(0)]],
    device const float* x [[buffer(1)]],
    constant ElemNParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < p.n) y[tid] += x[tid];
}

kernel void mosaic_add_const_f32(
    device float* y [[buffer(0)]],
    constant ElemNParams& p [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < p.n) y[tid] += p.a;
}

kernel void mosaic_scale_f32(
    device float* x [[buffer(0)]],
    constant ElemNParams& p [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < p.n) x[tid] *= p.a;
}

kernel void mosaic_fill_f32(
    device float* x [[buffer(0)]],
    constant ElemNParams& p [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < p.n) x[tid] = p.a;
}

kernel void mosaic_mul_f32(
    device float* y [[buffer(0)]],
    device const float* a [[buffer(1)]],
    device const float* b [[buffer(2)]],
    constant ElemNParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < p.n) y[tid] = a[tid] * b[tid];
}

kernel void mosaic_sigmoid_f32(
    device float* x [[buffer(0)]],
    constant ElemNParams& p [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < p.n) x[tid] = m_sigmoid(x[tid]);
}

kernel void mosaic_relu_f32(
    device float* y [[buffer(0)]],
    device const float* x [[buffer(1)]],
    constant ElemNParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < p.n) y[tid] = max(x[tid], 0.0f);
}

kernel void mosaic_gelu_f32(
    device float* y [[buffer(0)]],
    device const float* x [[buffer(1)]],
    constant ElemNParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < p.n) y[tid] = m_gelu(x[tid]);
}

kernel void mosaic_gelu_bwd_f32(
    device float* dy [[buffer(0)]],
    device const float* x [[buffer(1)]],
    constant ElemNParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < p.n) dy[tid] *= m_gelu_grad(x[tid]);
}

kernel void mosaic_clamp_f32(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant ElemNParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < p.n) y[tid] = clamp(x[tid], -p.a, p.a);
}

kernel void mosaic_clamp_bwd_f32(
    device const float* x [[buffer(0)]],
    device float* d [[buffer(1)]],
    constant ElemNParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < p.n) {
        if (x[tid] > p.a || x[tid] < -p.a) d[tid] = 0.0f;
    }
}

kernel void mosaic_cast_f32_to_f16_clamped(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant ElemNParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < p.n) {
        dst[tid] = half(clamp(src[tid], -65504.0f, 65504.0f));
    }
}

struct RowColParams { uint rows; uint C; uint flags; uint pad; };

kernel void mosaic_bias_add_f32(
    device float* y [[buffer(0)]],
    device const float* b [[buffer(1)]],
    constant RowColParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    uint total = p.rows * p.C;
    if (tid < total) y[tid] += b[tid % p.C];
}

kernel void mosaic_row_mask_f32(
    device float* x [[buffer(0)]],
    device const float* mask [[buffer(1)]],
    constant RowColParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    uint total = p.rows * p.C;
    if (tid < total) x[tid] *= mask[tid / p.C];
}

kernel void mosaic_gate_bwd_f32(
    device const float* dy [[buffer(0)]],
    device const float* a [[buffer(1)]],
    device const float* sig [[buffer(2)]],
    device float* da [[buffer(3)]],
    device float* dpre [[buffer(4)]],
    constant ElemNParams& p [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < p.n) {
        float g = dy[tid];
        float s = sig[tid];
        da[tid] = g * s;
        dpre[tid] = g * a[tid] * s * (1.0f - s);
    }
}

// ============================================================================
// LayerNorm Forward & Frozen-Weight Backward (1 simdgroup per row, 0 atomics)
// ============================================================================

struct LnParams {
    uint rows;
    uint C;
    float eps;
    uint flags; // bit0=has_g, bit1=has_b, bit2=accumulate_dx
};

kernel void mosaic_ln_fwd_f32(
    device const float* x [[buffer(0)]],
    device const float* g [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device float* y [[buffer(3)]],
    device float* mean_out [[buffer(4)]],
    device float* rstd_out [[buffer(5)]],
    constant LnParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint r = tgid * sgs + sg;
    if (r >= p.rows) return;
    uint C = p.C;
    device const float* xr = x + (ulong)r * C;
    device float* yr = y + (ulong)r * C;

    float s = 0.0f;
    for (uint c = lane; c < C; c += 32) s += xr[c];
    float mu = simd_sum(s) / float(C);

    float v = 0.0f;
    for (uint c = lane; c < C; c += 32) {
        float d = xr[c] - mu;
        v += d * d;
    }
    float rs = rsqrt(simd_sum(v) / float(C) + p.eps);

    bool has_g = (p.flags & 1u) != 0;
    bool has_b = (p.flags & 2u) != 0;
    for (uint c = lane; c < C; c += 32) {
        float val = (xr[c] - mu) * rs;
        if (has_g) val *= g[c];
        if (has_b) val += b[c];
        yr[c] = val;
    }
    if (lane == 0) {
        mean_out[r] = mu;
        rstd_out[r] = rs;
    }
}

kernel void mosaic_ln_bwd_f32(
    device const float* x [[buffer(0)]],
    device const float* dy [[buffer(1)]],
    device const float* g [[buffer(2)]],
    device const float* mean_in [[buffer(3)]],
    device const float* rstd_in [[buffer(4)]],
    device float* dx [[buffer(5)]],
    constant LnParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint r = tgid * sgs + sg;
    if (r >= p.rows) return;
    uint C = p.C;
    device const float* xr = x + (ulong)r * C;
    device const float* dr = dy + (ulong)r * C;
    device float* dxr = dx + (ulong)r * C;

    float mu = mean_in[r];
    float rs = rstd_in[r];
    bool has_g = (p.flags & 1u) != 0;
    bool acc = (p.flags & 4u) != 0;

    float s1 = 0.0f, s2 = 0.0f;
    for (uint c = lane; c < C; c += 32) {
        float xh = (xr[c] - mu) * rs;
        float dh = dr[c] * (has_g ? g[c] : 1.0f);
        s1 += dh;
        s2 += dh * xh;
    }
    s1 = simd_sum(s1) / float(C);
    s2 = simd_sum(s2) / float(C);

    for (uint c = lane; c < C; c += 32) {
        float xh = (xr[c] - mu) * rs;
        float dh = dr[c] * (has_g ? g[c] : 1.0f);
        float val = rs * (dh - s1 - xh * s2);
        dxr[c] = acc ? (dxr[c] + val) : val;
    }
}

// ============================================================================
// SwiGLU Forward & Backward (GatedTransition + AtomBlock optional up-gate)
// ============================================================================

struct SwigluParams { uint rows; uint F; uint has_up; uint pad; };

kernel void mosaic_swiglu_fwd_f32(
    device const float* wide [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant SwigluParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    uint total = p.rows * p.F;
    if (tid >= total) return;
    uint r = tid / p.F;
    uint f = tid % p.F;
    float a = wide[(ulong)r * (2 * p.F) + f];
    float b = wide[(ulong)r * (2 * p.F) + p.F + f];
    float u = p.has_up ? up[tid] : 1.0f;
    out[tid] = (a * m_sigmoid(a)) * b * u;
}

kernel void mosaic_swiglu_bwd_f32(
    device const float* wide [[buffer(0)]],
    device const float* dg [[buffer(1)]],
    device float* dwide [[buffer(2)]],
    constant SwigluParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    uint total = p.rows * p.F;
    if (tid >= total) return;
    uint r = tid / p.F;
    uint f = tid % p.F;
    float a = wide[(ulong)r * (2 * p.F) + f];
    float b = wide[(ulong)r * (2 * p.F) + p.F + f];
    float s = m_sigmoid(a);
    float d = dg[tid];
    dwide[(ulong)r * (2 * p.F) + f] = d * b * (s + a * s * (1.0f - s));
    dwide[(ulong)r * (2 * p.F) + p.F + f] = d * a * s;
}

// ============================================================================
// Swap01 ([A, B, C] -> [B, A, C], optional accumulate)
// ============================================================================

struct SwapParams { uint A; uint B; uint C; uint acc; };

kernel void mosaic_swap01_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant SwapParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    ulong total = (ulong)p.A * p.B * p.C;
    if (tid >= total) return;
    uint c = tid % p.C;
    uint ab = tid / p.C;
    uint a = ab / p.B;
    uint b = ab % p.B;
    ulong dst_idx = ((ulong)b * p.A + a) * p.C + c;
    if (p.acc) dst[dst_idx] += src[tid];
    else dst[dst_idx] = src[tid];
}

// ============================================================================
// TriMul Channel Split / Merge / Gate Backward (AF3 interleaved)
// ============================================================================

struct TriChanParams { uint rows; uint C2; uint inter; uint mode; };
// mode 0: cm = split(x); mode 1: out = merge(x); mode 2: cm = split(x * y)

kernel void mosaic_trimul_chan_f32(
    device const float* x [[buffer(0)]],
    device const float* y [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant TriChanParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    ulong total = (ulong)p.rows * p.C2;
    if (tid >= total) return;
    uint r = tid / p.C2;
    uint c = tid % p.C2;
    int plane = m_plane_of((int)c, (int)p.C2, (int)p.inter);
    ulong cm_idx = (ulong)plane * p.rows + r;
    if (p.mode == 1) {
        out[tid] = x[cm_idx];
    } else if (p.mode == 2) {
        out[cm_idx] = x[tid] * y[tid];
    } else {
        out[cm_idx] = x[tid];
    }
}

struct TriBwdParams { uint rows; uint C2; uint inter; uint has_mask; };

kernel void mosaic_trimul_merge_gate_bwd_f32(
    device const float* dab [[buffer(0)]],
    device const float* proj [[buffer(1)]],
    device const float* gate [[buffer(2)]],
    device const float* mask [[buffer(3)]],
    device float* dproj [[buffer(4)]],
    device float* dgp [[buffer(5)]],
    constant TriBwdParams& p [[buffer(6)]],
    uint tid [[thread_position_in_grid]])
{
    ulong total = (ulong)p.rows * p.C2;
    if (tid >= total) return;
    uint r = tid / p.C2;
    uint c = tid % p.C2;
    int plane = m_plane_of((int)c, (int)p.C2, (int)p.inter);
    float d = dab[(ulong)plane * p.rows + r];
    float sg = gate[tid];
    float m = p.has_mask ? mask[r] : 1.0f;
    dproj[tid] = d * sg * m;
    dgp[tid] = d * proj[tid] * sg * (1.0f - sg);
}

// ============================================================================
// GridAttn / SingleAttn Bias Transpose & Zero-Atomic SDPA Forward/Backward
// ============================================================================

struct GridBiasParams { uint n; uint H; uint swap; uint back; };

kernel void mosaic_grid_bias_f32(
    device float* raw [[buffer(0)]],
    device float* nb [[buffer(1)]],
    constant GridBiasParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    ulong nn = (ulong)p.n * p.n;
    ulong total = nn * p.H;
    if (tid >= total) return;
    uint h = tid / nn;
    uint ij = tid % nn;
    uint i = ij / p.n;
    uint j = ij % p.n;
    ulong src = p.swap ? ((ulong)j * p.n + i) : (ulong)ij;
    if (p.back) {
        // Bijective map (h, i, j) -> (src, h): zero conflicts, no atomics needed!
        raw[src * p.H + h] = nb[tid];
    } else {
        nb[tid] = raw[src * p.H + h];
    }
}

struct SdpaParams {
    uint B;
    uint H;
    uint Q;
    uint K;
    uint D;
    float scale;
    uint bias0_b_stride; // 0 if shared across batch, else H*Q*K
    uint bias0_h_stride; // Q*K
    uint has_bias0;
    uint has_bias1;      // AtomStack maskBias [B, Q, K]
    uint has_key_mask;   // [B, K] (or [1, K] when key_mask_b_stride == 0)
    uint key_mask_b_stride; // K or 0
};

// One simdgroup (32 threads) per (b, h, q). Exact 2-pass FP32 softmax.
// Q: [B, Q, H*D], K: [B, K, H*D], V: [B, K, H*D], O: [B, Q, H*D], LSE: [B, H, Q]
kernel void mosaic_sdpa_fwd_f32(
    device const float* Q_buf [[buffer(0)]],
    device const float* K_buf [[buffer(1)]],
    device const float* V_buf [[buffer(2)]],
    device const float* bias0 [[buffer(3)]],
    device const float* bias1 [[buffer(4)]],
    device const float* key_mask [[buffer(5)]],
    device float* O_buf [[buffer(6)]],
    device float* lse_buf [[buffer(7)]],
    constant SdpaParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row = tgid * sgs + sg;
    uint total_rows = p.B * p.H * p.Q;
    if (row >= total_rows) return;

    uint q = row % p.Q;
    uint bh = row / p.Q;
    uint h = bh % p.H;
    uint b = bh / p.H;
    uint HD = p.H * p.D;
    uint D = p.D;

    device const float* q_ptr = Q_buf + ((ulong)b * p.Q + q) * HD + h * D;
    device const float* k_base = K_buf + (ulong)b * p.K * HD + h * D;
    device const float* v_base = V_buf + (ulong)b * p.K * HD + h * D;
    device const float* b0_ptr = p.has_bias0
        ? (bias0 + (ulong)b * p.bias0_b_stride + (ulong)h * p.bias0_h_stride + (ulong)q * p.K)
        : nullptr;
    device const float* b1_ptr = p.has_bias1
        ? (bias1 + ((ulong)b * p.Q + q) * p.K)
        : nullptr;
    device const float* km_ptr = p.has_key_mask
        ? (key_mask + (ulong)b * p.key_mask_b_stride)
        : nullptr;

    // Load Q into registers (D <= 128 -> at most 4 floats per lane)
    float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint idx = 0; idx < 4; ++idx) {
        uint d = lane + idx * 32;
        if (d < D) qv[idx] = q_ptr[d];
    }

    // Pass 1: find max logit over k = 0..K-1
    float mx = -INFINITY;
    for (uint k = 0; k < p.K; ++k) {
        device const float* kp = k_base + (ulong)k * HD;
        float dot_qk = 0.0f;
        for (uint idx = 0; idx < 4; ++idx) {
            uint d = lane + idx * 32;
            if (d < D) dot_qk += qv[idx] * kp[d];
        }
        float score = simd_sum(dot_qk) * p.scale;
        if (b0_ptr) score += b0_ptr[k];
        if (b1_ptr) score += b1_ptr[k];
        if (km_ptr && km_ptr[k] == 0.0f) score += -1e9f;
        mx = max(mx, score);
    }

    // Pass 2: sum exp & accumulate O
    float denom = 0.0f;
    float ov[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0; k < p.K; ++k) {
        device const float* kp = k_base + (ulong)k * HD;
        device const float* vp = v_base + (ulong)k * HD;
        float dot_qk = 0.0f;
        for (uint idx = 0; idx < 4; ++idx) {
            uint d = lane + idx * 32;
            if (d < D) dot_qk += qv[idx] * kp[d];
        }
        float score = simd_sum(dot_qk) * p.scale;
        if (b0_ptr) score += b0_ptr[k];
        if (b1_ptr) score += b1_ptr[k];
        if (km_ptr && km_ptr[k] == 0.0f) score += -1e9f;
        float w = exp(score - mx);
        denom += w;
        for (uint idx = 0; idx < 4; ++idx) {
            uint d = lane + idx * 32;
            if (d < D) ov[idx] += w * vp[d];
        }
    }

    float inv_denom = 1.0f / denom;
    device float* o_ptr = O_buf + ((ulong)b * p.Q + q) * HD + h * D;
    for (uint idx = 0; idx < 4; ++idx) {
        uint d = lane + idx * 32;
        if (d < D) o_ptr[d] = ov[idx] * inv_denom;
    }
    if (lane == 0) {
        lse_buf[row] = mx + log(denom);
    }
}

// Compute D_val[b, h, q] = dot(dO[b, h, q], O[b, h, q]) AND dQ[b, h, q] (0 atomics!)
kernel void mosaic_sdpa_bwd_dq_f32(
    device const float* Q_buf [[buffer(0)]],
    device const float* K_buf [[buffer(1)]],
    device const float* V_buf [[buffer(2)]],
    device const float* O_buf [[buffer(3)]],
    device const float* dO_buf [[buffer(4)]],
    device const float* bias0 [[buffer(5)]],
    device const float* key_mask [[buffer(6)]],
    device const float* lse_buf [[buffer(7)]],
    device float* dQ_buf [[buffer(8)]],
    device float* Dval_buf [[buffer(9)]],
    constant SdpaParams& p [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row = tgid * sgs + sg;
    uint total_rows = p.B * p.H * p.Q;
    if (row >= total_rows) return;

    uint q = row % p.Q;
    uint bh = row / p.Q;
    uint h = bh % p.H;
    uint b = bh / p.H;
    uint HD = p.H * p.D;
    uint D = p.D;

    device const float* q_ptr = Q_buf + ((ulong)b * p.Q + q) * HD + h * D;
    device const float* o_ptr = O_buf + ((ulong)b * p.Q + q) * HD + h * D;
    device const float* do_ptr = dO_buf + ((ulong)b * p.Q + q) * HD + h * D;
    device const float* k_base = K_buf + (ulong)b * p.K * HD + h * D;
    device const float* v_base = V_buf + (ulong)b * p.K * HD + h * D;
    device const float* b0_ptr = p.has_bias0
        ? (bias0 + (ulong)b * p.bias0_b_stride + (ulong)h * p.bias0_h_stride + (ulong)q * p.K)
        : nullptr;
    device const float* km_ptr = p.has_key_mask
        ? (key_mask + (ulong)b * p.key_mask_b_stride)
        : nullptr;

    float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dov[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dval_part = 0.0f;
    for (uint idx = 0; idx < 4; ++idx) {
        uint d = lane + idx * 32;
        if (d < D) {
            qv[idx] = q_ptr[d];
            dov[idx] = do_ptr[d];
            dval_part += dov[idx] * o_ptr[d];
        }
    }
    float Dval = simd_sum(dval_part);
    if (lane == 0) Dval_buf[row] = Dval;

    float lse = lse_buf[row];
    float dqv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0; k < p.K; ++k) {
        device const float* kp = k_base + (ulong)k * HD;
        device const float* vp = v_base + (ulong)k * HD;
        float dot_qk = 0.0f, dot_dov = 0.0f;
        for (uint idx = 0; idx < 4; ++idx) {
            uint d = lane + idx * 32;
            if (d < D) {
                dot_qk += qv[idx] * kp[d];
                dot_dov += dov[idx] * vp[d];
            }
        }
        float score = simd_sum(dot_qk) * p.scale;
        if (b0_ptr) score += b0_ptr[k];
        if (km_ptr && km_ptr[k] == 0.0f) score += -1e9f;
        float prob = exp(score - lse);
        float ds = prob * (simd_sum(dot_dov) - Dval) * p.scale;
        for (uint idx = 0; idx < 4; ++idx) {
            uint d = lane + idx * 32;
            if (d < D) dqv[idx] += ds * kp[d];
        }
    }

    device float* dq_ptr = dQ_buf + ((ulong)b * p.Q + q) * HD + h * D;
    for (uint idx = 0; idx < 4; ++idx) {
        uint d = lane + idx * 32;
        if (d < D) dq_ptr[d] = dqv[idx];
    }
}

// One simdgroup per (b, h, k): computes dK and dV directly (0 atomics!)
kernel void mosaic_sdpa_bwd_dkv_f32(
    device const float* Q_buf [[buffer(0)]],
    device const float* K_buf [[buffer(1)]],
    device const float* V_buf [[buffer(2)]],
    device const float* dO_buf [[buffer(3)]],
    device const float* bias0 [[buffer(4)]],
    device const float* key_mask [[buffer(5)]],
    device const float* lse_buf [[buffer(6)]],
    device const float* Dval_buf [[buffer(7)]],
    device float* dK_buf [[buffer(8)]],
    device float* dV_buf [[buffer(9)]],
    constant SdpaParams& p [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint col = tgid * sgs + sg;
    uint total_cols = p.B * p.H * p.K;
    if (col >= total_cols) return;

    uint k = col % p.K;
    uint bh = col / p.K;
    uint h = bh % p.H;
    uint b = bh / p.H;
    uint HD = p.H * p.D;
    uint D = p.D;

    device const float* q_base = Q_buf + (ulong)b * p.Q * HD + h * D;
    device const float* do_base = dO_buf + (ulong)b * p.Q * HD + h * D;
    device const float* k_ptr = K_buf + ((ulong)b * p.K + k) * HD + h * D;
    device const float* v_ptr = V_buf + ((ulong)b * p.K + k) * HD + h * D;
    device const float* b0_base = p.has_bias0
        ? (bias0 + (ulong)b * p.bias0_b_stride + (ulong)h * p.bias0_h_stride)
        : nullptr;
    float km_bias = (p.has_key_mask && key_mask[(ulong)b * p.key_mask_b_stride + k] == 0.0f) ? -1e9f : 0.0f;

    float kv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float vv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint idx = 0; idx < 4; ++idx) {
        uint d = lane + idx * 32;
        if (d < D) {
            kv[idx] = k_ptr[d];
            vv[idx] = v_ptr[d];
        }
    }

    float dkv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dvv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    ulong row_base = ((ulong)b * p.H + h) * p.Q;
    for (uint q = 0; q < p.Q; ++q) {
        device const float* qp = q_base + (ulong)q * HD;
        device const float* dop = do_base + (ulong)q * HD;
        float dot_qk = 0.0f, dot_dov = 0.0f;
        for (uint idx = 0; idx < 4; ++idx) {
            uint d = lane + idx * 32;
            if (d < D) {
                dot_qk += qp[d] * kv[idx];
                dot_dov += dop[d] * vv[idx];
            }
        }
        float score = simd_sum(dot_qk) * p.scale + km_bias;
        if (b0_base) score += b0_base[(ulong)q * p.K + k];
        float prob = exp(score - lse_buf[row_base + q]);
        float ds = prob * (simd_sum(dot_dov) - Dval_buf[row_base + q]) * p.scale;
        for (uint idx = 0; idx < 4; ++idx) {
            uint d = lane + idx * 32;
            if (d < D) {
                dkv[idx] += ds * qp[d];
                dvv[idx] += prob * dop[d];
            }
        }
    }

    device float* dk_ptr = dK_buf + ((ulong)b * p.K + k) * HD + h * D;
    device float* dv_ptr = dV_buf + ((ulong)b * p.K + k) * HD + h * D;
    for (uint idx = 0; idx < 4; ++idx) {
        uint d = lane + idx * 32;
        if (d < D) {
            dk_ptr[d] = dkv[idx];
            dv_ptr[d] = dvv[idx];
        }
    }
}

// One thread per (h, q, k), summing deterministically over b = 0..B-1 -> dbias0[h, q, k] (0 atomics!)
kernel void mosaic_sdpa_bwd_dbias_f32(
    device const float* Q_buf [[buffer(0)]],
    device const float* K_buf [[buffer(1)]],
    device const float* V_buf [[buffer(2)]],
    device const float* dO_buf [[buffer(3)]],
    device const float* bias0 [[buffer(4)]],
    device const float* key_mask [[buffer(5)]],
    device const float* lse_buf [[buffer(6)]],
    device const float* Dval_buf [[buffer(7)]],
    device float* dbias0 [[buffer(8)]],
    constant SdpaParams& p [[buffer(9)]],
    uint tid [[thread_position_in_grid]])
{
    ulong total = (ulong)p.H * p.Q * p.K;
    if (tid >= total) return;
    uint k = tid % p.K;
    uint hq = tid / p.K;
    uint q = hq % p.Q;
    uint h = hq / p.Q;
    uint HD = p.H * p.D;
    uint D = p.D;
    float b0_val = bias0[tid];

    float acc = 0.0f;
    for (uint b = 0; b < p.B; ++b) {
        device const float* qp = Q_buf + ((ulong)b * p.Q + q) * HD + h * D;
        device const float* kp = K_buf + ((ulong)b * p.K + k) * HD + h * D;
        device const float* vp = V_buf + ((ulong)b * p.K + k) * HD + h * D;
        device const float* dop = dO_buf + ((ulong)b * p.Q + q) * HD + h * D;
        float dot_qk = 0.0f, dot_dov = 0.0f;
        for (uint d = 0; d < D; ++d) {
            dot_qk += qp[d] * kp[d];
            dot_dov += dop[d] * vp[d];
        }
        float score = dot_qk * p.scale + b0_val;
        if (p.has_key_mask && key_mask[(ulong)b * p.key_mask_b_stride + k] == 0.0f) {
            score += -1e9f;
        }
        ulong row = ((ulong)b * p.H + h) * p.Q + q;
        float prob = exp(score - lse_buf[row]);
        acc += prob * (dot_dov - Dval_buf[row]);
    }
    dbias0[tid] = acc;
}

// ============================================================================
// OPM & PWA Kernels (AF3 / Boltz-2)
// ============================================================================

struct OpmNormParams { uint S; uint L; uint clamp_one; uint pad; };

kernel void mosaic_opm_norm_f32(
    device const float* mask [[buffer(0)]],
    device float* norm [[buffer(1)]],
    constant OpmNormParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    ulong nn = (ulong)p.L * p.L;
    if (tid >= nn) return;
    uint i = tid / p.L;
    uint j = tid % p.L;
    float s = 0.0f;
    for (uint a = 0; a < p.S; ++a) {
        s += mask[(ulong)a * p.L + i] * mask[(ulong)a * p.L + j];
    }
    norm[tid] = p.clamp_one ? max(s, 1.0f) : (1e-3f + s);
}

struct OuterPairParams { uint L; uint O; uint back; uint pad; };

kernel void mosaic_outer_to_pair_f32(
    device const float* o2 [[buffer(0)]],
    device float* op [[buffer(1)]],
    constant OuterPairParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    ulong total = (ulong)p.L * p.L * p.O * p.O;
    if (tid >= total) return;
    uint e = tid % p.O;
    ulong r = tid / p.O;
    uint c = r % p.O;
    r /= p.O;
    uint j = r % p.L;
    uint i = r / p.L;
    ulong q = (((ulong)i * p.O + c) * p.L + j) * p.O + e;
    if (p.back) op[q] = o2[tid];
    else op[tid] = o2[q];
}

struct OpmTransWoParams { uint O; uint Cz; uint pad0; uint pad1; };

// wo[c, e, z] -> wt[e, c, z] for factored OPM
kernel void mosaic_opm_transpose_wo_f32(
    device const float* wo [[buffer(0)]],
    device float* wt [[buffer(1)]],
    constant OpmTransWoParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    ulong total = (ulong)p.O * p.O * p.Cz;
    if (tid >= total) return;
    uint z = tid % p.Cz;
    ulong r = tid / p.Cz;
    uint e = r % p.O;
    uint c = r / p.O;
    wt[((ulong)e * p.O + c) * p.Cz + z] = wo[tid];
}

struct OpmPermUParams { uint S; uint L; uint O; uint Cz; uint back; uint pad; };

// U[S, L, O, Cz] <-> T[S, O, L, Cz]
kernel void mosaic_opm_permute_u_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant OpmPermUParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    ulong total = (ulong)p.S * p.L * p.O * p.Cz;
    if (tid >= total) return;
    uint z = tid % p.Cz;
    ulong r = tid / p.Cz;
    uint c = r % p.O;
    r /= p.O;
    uint j = r % p.L;
    uint s = r / p.L;
    ulong q = (((ulong)s * p.O + c) * p.L + j) * p.Cz + z;
    if (p.back) dst[tid] = src[q];
    else dst[q] = src[tid];
}

struct DivRowsParams { uint rows; uint C; uint acc_into; uint pad; };

kernel void mosaic_div_rows_f32(
    device float* x [[buffer(0)]],
    device const float* norm [[buffer(1)]],
    device float* into [[buffer(2)]],
    constant DivRowsParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    ulong total = (ulong)p.rows * p.C;
    if (tid >= total) return;
    float v = x[tid] / norm[tid / p.C];
    if (p.acc_into) into[tid] += v;
    else x[tid] = v;
}

struct PwaCovParams { uint S; uint n; uint pad0; uint pad1; };

kernel void mosaic_pwa_coverage_f32(
    device const float* msa_mask [[buffer(0)]],
    device float* km [[buffer(1)]],
    constant PwaCovParams& p [[buffer(2)]],
    uint j [[thread_position_in_grid]])
{
    if (j >= p.n) return;
    float a = 0.0f;
    for (uint s = 0; s < p.S; ++s) a = max(a, msa_mask[(ulong)s * p.n + j]);
    km[j] = a;
}

struct PwaWeightParams { uint n; uint H; uint pad0; uint pad1; };

kernel void mosaic_pwa_weights_fwd_f32(
    device const float* flat [[buffer(0)]],
    device const float* km [[buffer(1)]],
    device float* w [[buffer(2)]],
    constant PwaWeightParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row = tgid * sgs + sg;
    if (row >= p.H * p.n) return;
    uint h = row / p.n;
    uint i = row % p.n;
    device float* wr = w + (ulong)row * p.n;

    float mx = -INFINITY;
    for (uint j = lane; j < p.n; j += 32) {
        float v = flat[((ulong)i * p.n + j) * p.H + h] + 1e9f * (km[j] - 1.0f);
        wr[j] = v;
        mx = max(mx, v);
    }
    mx = simd_max(mx);

    float s = 0.0f;
    for (uint j = lane; j < p.n; j += 32) {
        float e = exp(wr[j] - mx);
        wr[j] = e;
        s += e;
    }
    s = simd_sum(s);
    for (uint j = lane; j < p.n; j += 32) wr[j] /= s;
}

kernel void mosaic_pwa_weights_bwd_f32(
    device const float* dw [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* dflat [[buffer(2)]],
    constant PwaWeightParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row = tgid * sgs + sg;
    if (row >= p.H * p.n) return;
    uint h = row / p.n;
    uint i = row % p.n;
    device const float* d = dw + (ulong)row * p.n;
    device const float* pw = w + (ulong)row * p.n;

    float s = 0.0f;
    for (uint j = lane; j < p.n; j += 32) s += d[j] * pw[j];
    s = simd_sum(s);
    for (uint j = lane; j < p.n; j += 32) {
        dflat[((ulong)i * p.n + j) * p.H + h] = pw[j] * (d[j] - s);
    }
}

struct PwaHeadsParams { uint S; uint n; uint H; uint D; uint back; uint pad; };

kernel void mosaic_pwa_heads_f32(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant PwaHeadsParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    ulong total = (ulong)p.S * p.n * p.H * p.D;
    if (tid >= total) return;
    uint d = tid % p.D;
    ulong r = tid / p.D;
    uint h = r % p.H;
    r /= p.H;
    uint j = r % p.n;
    uint s = r / p.n;
    ulong q = (((ulong)h * p.n + j) * p.S + s) * p.D + d;
    if (p.back) y[tid] = x[q];
    else y[q] = x[tid];
}

// ============================================================================
// TrunkEmbedder & DistogramHead Kernels
// ============================================================================

struct RelposParams { uint n; uint pad0; uint pad1; uint pad2; };

kernel void mosaic_relpos_f32(
    device const int* ri [[buffer(0)]],
    device const int* ti [[buffer(1)]],
    device const int* asym [[buffer(2)]],
    device const int* ent [[buffer(3)]],
    device const int* sym [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant RelposParams& p [[buffer(6)]],
    uint tid [[thread_position_in_grid]])
{
    const int maxIdx = 32;
    const int maxChain = 2;
    const int positionBins = 2 * maxIdx + 2; // 66
    const int rel = positionBins * 2 + 1 + 2 * maxChain + 2; // 139
    ulong total = (ulong)p.n * p.n * (ulong)rel;
    if (tid >= total) return;
    int k = (int)(tid % (ulong)rel);
    ulong ij = tid / (ulong)rel;
    uint i = ij / p.n;
    uint j = ij % p.n;

    bool sameChain = (asym[i] == asym[j]);
    bool sameEntity = (ent[i] == ent[j]);
    int d_ri = clamp(ri[i] - ri[j] + maxIdx, 0, 2 * maxIdx);
    int c0 = sameChain ? d_ri : (2 * maxIdx + 1);
    bool sameRes = sameChain && (ri[i] == ri[j]);
    int d_ti = clamp(ti[i] - ti[j] + maxIdx, 0, 2 * maxIdx);
    int c1 = positionBins + (sameRes ? d_ti : (2 * maxIdx + 1));
    int c2 = positionBins * 2;
    int d_sym = clamp(sym[i] - sym[j] + maxChain, 0, 2 * maxChain);
    int c3 = positionBins * 2 + 1 + (sameEntity ? d_sym : (2 * maxChain + 1));
    out[tid] = (k == c0 || k == c1 || k == c3 || (k == c2 && sameEntity)) ? 1.0f : 0.0f;
}

struct OuterBondParams { uint n; uint C; uint has_bw; uint has_bt; uint has_orders; uint pad; };

kernel void mosaic_outer_sum_bond_f32(
    device const float* l [[buffer(0)]],
    device const float* r [[buffer(1)]],
    device const float* bonds [[buffer(2)]],
    device const float* bw [[buffer(3)]],
    device const float* orders [[buffer(4)]],
    device const float* table [[buffer(5)]],
    device const float* unspec [[buffer(6)]],
    device float* pair [[buffer(7)]],
    constant OuterBondParams& p [[buffer(8)]],
    uint tid [[thread_position_in_grid]])
{
    ulong total = (ulong)p.n * p.n * p.C;
    if (tid >= total) return;
    uint c = tid % p.C;
    ulong ij = tid / p.C;
    uint i = ij / p.n;
    uint j = ij % p.n;
    float v = l[(ulong)i * p.C + c] + r[(ulong)j * p.C + c];
    if (p.has_bw) v += bonds[ij] * bw[c];
    if (p.has_bt) {
        int o = p.has_orders ? m_bond_type_row((int)orders[ij]) : 0;
        v += table[(ulong)o * p.C + c] + unspec[c];
    }
    pair[tid] = v;
}

// Frozen-weight backward: writes dl[i, c] and dr[i, c] with 0 atomics!
kernel void mosaic_outer_sum_bond_bwd_f32(
    device const float* d [[buffer(0)]],
    device float* dl [[buffer(1)]],
    device float* dr [[buffer(2)]],
    constant OuterBondParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    ulong total = (ulong)p.n * p.C;
    if (tid >= total) return;
    uint c = tid % p.C;
    uint i = tid / p.C;
    float sl = 0.0f, sr = 0.0f;
    for (uint j = 0; j < p.n; ++j) {
        sl += d[((ulong)i * p.n + j) * p.C + c];
        sr += d[((ulong)j * p.n + i) * p.C + c];
    }
    dl[tid] = sl;
    dr[tid] = sr;
}

struct MsaEmbedParams {
    uint count; // S * n
    uint n;
    uint C;
    uint width;
    uint paired_query;
    uint has_dn;
};

kernel void mosaic_msa_embed_f32(
    device const int* rows [[buffer(0)]],
    device const float* del [[buffer(1)]],
    device const float* W [[buffer(2)]],
    device const float* ft [[buffer(3)]],
    device const float* dn_msa [[buffer(4)]],
    device const int* is_dna [[buffer(5)]],
    device float* msa [[buffer(6)]],
    constant MsaEmbedParams& p [[buffer(7)]],
    uint tid [[thread_position_in_grid]])
{
    ulong total = (ulong)p.count * p.C;
    if (tid >= total) return;
    uint c = tid % p.C;
    ulong row = tid / p.C;
    uint tok = (uint)(row % p.n);
    int code = rows[row];
    float d = del[row];
    float v = (code >= 0 && code < 32) ? W[(ulong)code * p.C + c] : 0.0f;
    v += clamp(d, 0.0f, 1.0f) * W[(ulong)32 * p.C + c] +
         atan(d / 3.0f) * (2.0f / 3.14159265358979f) * W[(ulong)33 * p.C + c];
    if (p.width > 34 && p.paired_query && row < p.n) {
        v += W[(ulong)34 * p.C + c];
    }
    if (p.has_dn && code == 30 && is_dna[tok] != 0) {
        v += dn_msa[c];
    }
    msa[tid] = v + ft[(ulong)tok * p.C + c];
}

// Frozen-weight backward: dft[tok, c] = sum_s dmsa[s, tok, c] (0 atomics!)
kernel void mosaic_msa_embed_bwd_f32(
    device const float* dmsa [[buffer(0)]],
    device float* dft [[buffer(1)]],
    constant MsaEmbedParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    ulong total = (ulong)p.n * p.C;
    if (tid >= total) return;
    uint c = tid % p.C;
    uint tok = tid / p.C;
    float s = 0.0f;
    for (ulong row = tok; row < p.count; row += p.n) {
        s += dmsa[row * p.C + c];
    }
    dft[tid] = s;
}

struct SymScaleParams { uint n; uint B; float scale; uint pad; };

kernel void mosaic_sym_scale_f32(
    device const float* h [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant SymScaleParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    ulong total = (ulong)p.n * p.n * p.B;
    if (tid >= total) return;
    uint c = tid % p.B;
    ulong ij = tid / p.B;
    uint i = ij / p.n;
    uint j = ij % p.n;
    out[tid] = p.scale * (h[tid] + h[((ulong)j * p.n + i) * p.B + c]);
}

// ============================================================================
// Static AtomEncoder (DiffEncoder forward-only in FP32)
// ============================================================================

struct PerAtomParams { uint rows; uint C; uint has_bias; uint raw_charge; };

kernel void mosaic_per_atom_fwd_f32(
    device const float* pos [[buffer(0)]],
    device const float* mask [[buffer(1)]],
    device const int* element [[buffer(2)]],
    device const float* charge [[buffer(3)]],
    device const int* name [[buffer(4)]],
    device const float* Wpos [[buffer(5)]],
    device const float* Wmask [[buffer(6)]],
    device const float* Welem [[buffer(7)]],
    device const float* Wcharge [[buffer(8)]],
    device const float* Wname [[buffer(9)]],
    device const float* bias [[buffer(10)]],
    device float* act [[buffer(11)]],
    constant PerAtomParams& p [[buffer(12)]],
    uint tid [[thread_position_in_grid]])
{
    ulong total = (ulong)p.rows * p.C;
    if (tid >= total) return;
    uint r = tid / p.C;
    uint c = tid % p.C;
    float m = mask[r];
    float ch = p.raw_charge ? charge[r] : asinh(charge[r]);
    float v = pos[r * 3] * Wpos[c] + pos[r * 3 + 1] * Wpos[p.C + c] + pos[r * 3 + 2] * Wpos[2 * p.C + c];
    if (p.has_bias) v += bias[c];
    v += m * Wmask[c];
    int z = element[r];
    if (z >= 0 && z < 128) v += Welem[(ulong)z * p.C + c];
    v += ch * Wcharge[c];
    for (int k = 0; k < 4; ++k) {
        int code = name[r * 4 + k];
        if (code >= 0 && code < 64) v += Wname[(ulong)(k * 64 + code) * p.C + c];
    }
    act[tid] = v * m;
}

struct GatherParams { uint count; uint C; uint clamp_len; uint pad; };

kernel void mosaic_gather_f32(
    device const int* idx [[buffer(0)]],
    device const float* mask [[buffer(1)]],
    device const float* src [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GatherParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    ulong total = (ulong)p.count * p.C;
    if (tid >= total) return;
    uint r = tid / p.C;
    uint c = tid % p.C;
    if (mask[r] == 0.0f) {
        out[tid] = 0.0f;
        return;
    }
    uint i = (uint)idx[r];
    if (p.clamp_len > 0 && i >= p.clamp_len) i = p.clamp_len - 1;
    out[tid] = src[(ulong)i * p.C + c];
}

struct AtomPairParams { uint subsets; uint Q; uint K; uint Cp; uint mask_padded; uint pad; };

kernel void mosaic_atom_pair_fwd_f32(
    device const float* row [[buffer(0)]],
    device const float* col [[buffer(1)]],
    device const float* qPos [[buffer(2)]],
    device const float* kPos [[buffer(3)]],
    device const float* qUid [[buffer(4)]],
    device const float* kUid [[buffer(5)]],
    device const float* kMask [[buffer(6)]],
    device const float* Woff [[buffer(7)]],
    device const float* Wdist [[buffer(8)]],
    device const float* Wvalid [[buffer(9)]],
    device float* pair [[buffer(10)]],
    constant AtomPairParams& p [[buffer(11)]],
    uint tid [[thread_position_in_grid]])
{
    ulong total = (ulong)p.subsets * p.Q * p.K * p.Cp;
    if (tid >= total) return;
    uint c = tid % p.Cp;
    ulong rest = tid / p.Cp;
    uint key = rest % p.K;
    ulong qi = rest / p.K;
    uint s = qi / p.Q;
    ulong ki = (ulong)s * p.K + key;

    float v = row[qi * p.Cp + c] + col[ki * p.Cp + c];
    bool valid = (qUid[qi] == kUid[ki]) && (!p.mask_padded || kMask[ki] != 0.0f);
    if (valid) {
        float d0 = qPos[qi * 3] - kPos[ki * 3];
        float d1 = qPos[qi * 3 + 1] - kPos[ki * 3 + 1];
        float d2 = qPos[qi * 3 + 2] - kPos[ki * 3 + 2];
        v += (d0 * Woff[c] + d1 * Woff[p.Cp + c] + d2 * Woff[2 * p.Cp + c]) +
             Wdist[c] / (1.0f + d0 * d0 + d1 * d1 + d2 * d2) + Wvalid[c];
    }
    pair[tid] = v;
}

struct AtomMaskBiasParams { uint subsets; uint Q; uint K; uint key_masked; };

kernel void mosaic_atom_mask_bias_f32(
    device const float* qm [[buffer(0)]],
    device const float* km [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant AtomMaskBiasParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    ulong total = (ulong)p.subsets * p.Q * p.K;
    if (tid >= total) return;
    uint k = tid % p.K;
    ulong r = tid / p.K;
    uint q = r % p.Q;
    uint s = r / p.Q;
    float a = qm[(ulong)s * p.Q + q];
    float b = km[(ulong)s * p.K + k];
    out[tid] = p.key_masked ? (-1e9f * ((1.0f - a) + (1.0f - b))) : (1e9f * (a - 1.0f) * (b - 1.0f));
}

struct AtomLogitsParams { uint subsets; uint H; uint Q; uint K; uint b_idx; uint ldf; };

kernel void mosaic_atom_logits_f32(
    device const float* flat [[buffer(0)]],
    device float* pl [[buffer(1)]],
    constant AtomLogitsParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    ulong total = (ulong)p.subsets * p.H * p.Q * p.K;
    if (tid >= total) return;
    uint k = tid % p.K;
    ulong r = tid / p.K;
    uint q = r % p.Q;
    r /= p.Q;
    uint h = r % p.H;
    uint s = r / p.H;
    ulong row = ((ulong)s * p.Q + q) * p.K + k;
    pl[tid] = flat[row * p.ldf + (ulong)p.b_idx * p.H + h];
}

struct AdaCombParams { uint n; float plus; uint raw; uint pad; };

kernel void mosaic_ada_combine_f32(
    device const float* xn [[buffer(0)]],
    device const float* sig [[buffer(1)]],
    device const float* sh [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant AdaCombParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.n) return;
    float s = p.raw ? (sig[tid] + p.plus) : m_sigmoid(sig[tid]);
    out[tid] = s * xn[tid] + sh[tid];
}

struct AggrParams { uint tokens; uint dense; uint P; uint pad; };

kernel void mosaic_aggregate_f32(
    device const float* proj [[buffer(0)]],
    device const int* q2tI [[buffer(1)]],
    device const float* q2tM [[buffer(2)]],
    device const float* atomMask [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant AggrParams& p [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    ulong total = (ulong)p.tokens * p.P;
    if (tid >= total) return;
    uint tok = tid / p.P;
    uint c = tid % p.P;
    float s = 0.0f, cnt = 0.0f;
    for (uint a = 0; a < p.dense; ++a) {
        ulong atom = (ulong)tok * p.dense + a;
        float am = atomMask[atom];
        if (am == 0.0f) continue;
        cnt += am;
        if (q2tM[atom] == 0.0f) continue;
        float v = proj[(ulong)q2tI[atom] * p.P + c];
        s += (v > 0.0f) ? v : 0.0f;
    }
    out[tid] = (cnt > 0.0f) ? (s / cnt) : 0.0f;
}

// ============================================================================
// ConfidenceHead Kernels (Boltz-2 reembed + generic + split heads)
// ============================================================================

struct ConfBinParams { uint n; uint bins; float dmin; float dmax; uint mode; uint pad; };

kernel void mosaic_conf_bin_f32(
    device const float* beta [[buffer(0)]],
    device int* binOut [[buffer(1)]],
    device float* sqOut [[buffer(2)]],
    constant ConfBinParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    ulong nn = (ulong)p.n * p.n;
    if (tid >= nn) return;
    uint i = tid / p.n;
    uint j = tid % p.n;
    float d0 = beta[i * 3] - beta[j * 3];
    float d1 = beta[i * 3 + 1] - beta[j * 3 + 1];
    float d2 = beta[i * 3 + 2] - beta[j * 3 + 2];
    float sqf = d0 * d0 + d1 * d1 + d2 * d2;
    sqOut[tid] = sqf;

    int bin = -1;
    if (p.mode == 2) { // BIN_CHAI
        float dist = sqrt(sqf + 1e-10f);
        bin = 0;
        for (uint at = 0; at + 1 < p.bins; ++at) {
            bin += (dist > 3.375f + float(at) * (18.0f / float(p.bins - 2))) ? 1 : 0;
        }
        binOut[tid] = bin;
        return;
    }
    if (p.mode == 1 || p.mode == 3) { // BIN_CA or BIN_REEMBED
        float dist = sqrt(sqf + 1e-10f);
        float lo = (p.mode == 1) ? p.dmin : 2.0f;
        uint nb = (p.mode == 1) ? p.bins : 64u;
        float step = (p.mode == 1) ? ((p.dmax - p.dmin) / float(nb - 1)) : (20.0f / 62.0f);
        bin = int((dist - lo) / step);
        bin = clamp(bin, 0, int(nb - 1));
        while (bin > 0 && !(dist > lo + float(bin - 1) * step)) --bin;
        while (bin < int(nb - 1) && (dist > lo + float(bin) * step)) ++bin;
        binOut[tid] = bin;
        return;
    }
    float dist = sqrt(sqf);
    int b0 = int((dist - p.dmin) * (float(p.bins - 1) / (p.dmax - p.dmin)));
    b0 = clamp(b0, 0, int(p.bins - 1));
    for (int dd = -1; dd <= 1; ++dd) {
        int b = b0 + dd;
        if (b < 0 || b >= int(p.bins)) continue;
        float lo = p.dmin + (p.dmax - p.dmin) * float(b) / float(p.bins - 1);
        float hi = p.dmin + (p.dmax - p.dmin) * float(b + 1) / float(p.bins - 1);
        float lower = lo * lo;
        float upper = (b + 1 < int(p.bins)) ? (hi * hi) : 1e8f;
        if (sqf > lower && sqf < upper) { bin = b; break; }
    }
    binOut[tid] = bin;
}

struct ConfInitParams { uint n; uint C; uint has_pm; uint has_wdist; };

kernel void mosaic_conf_pair_init_f32(
    device float* pair [[buffer(0)]],
    device const float* left [[buffer(1)]],
    device const float* right [[buffer(2)]],
    device const int* bin [[buffer(3)]],
    device const float* sq [[buffer(4)]],
    device const float* pm [[buffer(5)]],
    device const float* Wd [[buffer(6)]],
    device const float* Wdist [[buffer(7)]],
    constant ConfInitParams& p [[buffer(8)]],
    uint tid [[thread_position_in_grid]])
{
    ulong total = (ulong)p.n * p.n * p.C;
    if (tid >= total) return;
    uint c = tid % p.C;
    ulong ij = tid / p.C;
    uint i = ij / p.n;
    uint j = ij % p.n;
    float v = left[(ulong)j * p.C + c] + right[(ulong)i * p.C + c];
    int b = bin[ij];
    if (b >= 0) v += Wd[(ulong)b * p.C + c] * (p.has_pm ? pm[ij] : 1.0f);
    if (p.has_wdist) v += sqrt(sq[ij] + 1e-10f) * Wdist[c];
    pair[tid] += v;
}

kernel void mosaic_conf_pair_init_bwd_lr_f32(
    device const float* d [[buffer(0)]],
    device float* dl [[buffer(1)]],
    device float* dr [[buffer(2)]],
    constant ConfInitParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    ulong total = (ulong)p.n * p.C;
    if (tid >= total) return;
    uint c = tid % p.C;
    uint k = tid / p.C;
    float sl = 0.0f, sr = 0.0f;
    for (uint o = 0; o < p.n; ++o) {
        sl += d[((ulong)o * p.n + k) * p.C + c];
        sr += d[((ulong)k * p.n + o) * p.C + c];
    }
    dl[tid] = sl;
    dr[tid] = sr;
}

struct ReembedTermsParams { uint pairs; uint C; uint has_bonds; uint has_orders; };

kernel void mosaic_reembed_terms_f32(
    device float* pair [[buffer(0)]],
    device const float* bonds [[buffer(1)]],
    device const float* orders [[buffer(2)]],
    device const float* wb [[buffer(3)]],
    device const float* wbt [[buffer(4)]],
    device const float* un [[buffer(5)]],
    constant ReembedTermsParams& p [[buffer(6)]],
    uint tid [[thread_position_in_grid]])
{
    ulong total = (ulong)p.pairs * p.C;
    if (tid >= total) return;
    uint c = tid % p.C;
    ulong ij = tid / p.C;
    int o = p.has_orders ? m_bond_type_row((int)orders[ij]) : 0;
    pair[tid] += (p.has_bonds ? bonds[ij] * wb[c] : 0.0f) + wbt[(ulong)o * p.C + c] + un[c];
}

struct OuterRowsParams { uint n; uint C; uint pad0; uint pad1; };

kernel void mosaic_outer_rows_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant OuterRowsParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    ulong total = (ulong)p.n * p.n * p.C;
    if (tid >= total) return;
    uint c = tid % p.C;
    ulong ij = tid / p.C;
    uint i = ij / p.n;
    uint j = ij % p.n;
    out[tid] = a[(ulong)i * p.C + c] * b[(ulong)j * p.C + c];
}

kernel void mosaic_outer_rows_bwd_f32(
    device const float* d [[buffer(0)]],
    device const float* a [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device float* da [[buffer(3)]],
    device float* db [[buffer(4)]],
    constant OuterRowsParams& p [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    ulong total = (ulong)p.n * p.C;
    if (tid >= total) return;
    uint c = tid % p.C;
    uint k = tid / p.C;
    float sa = 0.0f, sb = 0.0f;
    for (uint o = 0; o < p.n; ++o) {
        sa += d[((ulong)k * p.n + o) * p.C + c] * b[(ulong)o * p.C + c];
        sb += d[((ulong)o * p.n + k) * p.C + c] * a[(ulong)o * p.C + c];
    }
    da[tid] = sa;
    db[tid] = sb;
}

kernel void mosaic_pair_sym_f32(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant OuterRowsParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    ulong total = (ulong)p.n * p.n * p.C;
    if (tid >= total) return;
    uint c = tid % p.C;
    ulong ij = tid / p.C;
    uint i = ij / p.n;
    uint j = ij % p.n;
    out[tid] = x[tid] + x[((ulong)j * p.n + i) * p.C + c];
}

struct InterSplitParams { uint n; uint bins; uint pad0; uint pad1; };

kernel void mosaic_inter_merge_f32(
    device float* logits [[buffer(0)]],
    device const float* inter [[buffer(1)]],
    device const int* asym [[buffer(2)]],
    constant InterSplitParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    ulong total = (ulong)p.n * p.n * p.bins;
    if (tid >= total) return;
    ulong ij = tid / p.bins;
    if (asym[ij / p.n] != asym[ij % p.n]) logits[tid] = inter[tid];
}

kernel void mosaic_inter_split_f32(
    device const float* d [[buffer(0)]],
    device float* dIntra [[buffer(1)]],
    device float* dInter [[buffer(2)]],
    device const int* asym [[buffer(3)]],
    constant InterSplitParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    ulong total = (ulong)p.n * p.n * p.bins;
    if (tid >= total) return;
    ulong ij = tid / p.bins;
    bool is_inter = (asym[ij / p.n] != asym[ij % p.n]);
    dIntra[tid] = is_inter ? 0.0f : d[tid];
    dInter[tid] = is_inter ? d[tid] : 0.0f;
}

// ============================================================================
// Soft Continuous PSSM Input Kernels (Forward & Zero-Atomic Backward)
// ============================================================================

struct SoftAtomSumParams {
    uint L;
    uint Lb;
    uint S;
    uint P;
    uint method;
    uint has_dn;
    uint msa_gap; // 21
    uint pad;
};

kernel void mosaic_soft_atom_sum_f32(
    device const float* atom_feat [[buffer(0)]],
    device float* out_tf [[buffer(1)]],
    device const float* x_binder [[buffer(2)]],
    device const int* aatype [[buffer(3)]],
    device const float* profile [[buffer(4)]],
    device const float* del_mean [[buffer(5)]],
    device const int* is_dna [[buffer(6)]],
    device const int* is_rna [[buffer(7)]],
    device const int* is_ligand [[buffer(8)]],
    device const int* is_mod [[buffer(9)]],
    device const float* w_res [[buffer(10)]],
    device const float* w_prof [[buffer(11)]],
    device const float* w_mol [[buffer(12)]],
    device const float* w_method [[buffer(13)]],
    device const float* w_mod [[buffer(14)]],
    device const float* dn_res [[buffer(15)]],
    device const float* dn_prof [[buffer(16)]],
    constant SoftAtomSumParams& p [[buffer(17)]],
    uint tid [[thread_position_in_grid]])
{
    ulong total = (ulong)p.L * p.P;
    if (tid >= total) return;
    uint tok = tid / p.P;
    uint c = tid % p.P;

    float v = atom_feat[tid];
    if (tok < p.Lb) {
        float inv_s = 1.0f / float(p.S > 0 ? p.S : 1);
        device const float* xrow = x_binder + (ulong)tok * 20;
        for (uint k = 0; k < 20; ++k) {
            v += xrow[k] * (w_res[(ulong)k * p.P + c] + inv_s * w_prof[(ulong)k * p.P + c]);
        }
        if (p.S > 1) {
            float gap_frac = float(p.S - 1) * inv_s;
            v += gap_frac * w_prof[(ulong)p.msa_gap * p.P + c];
        }
        v += del_mean[tok] * w_prof[(ulong)31 * p.P + c];
        v += w_mol[c] + w_method[(ulong)p.method * p.P + c] + w_mod[c];
    } else {
        int a = aatype[tok];
        if (a >= 0 && a < 31) v += w_res[(ulong)a * p.P + c];
        for (uint k = 0; k < 31; ++k) {
            v += profile[(ulong)tok * 31 + k] * w_prof[(ulong)k * p.P + c];
        }
        v += del_mean[tok] * w_prof[(ulong)31 * p.P + c];
        bool dna = (is_dna[tok] != 0);
        if (p.has_dn && dna) {
            v += ((a == 30) ? dn_res[c] : 0.0f) + profile[(ulong)tok * 31 + 30] * dn_prof[c];
        }
        uint mol = (is_ligand[tok] != 0) ? 3u : ((is_rna[tok] != 0) ? 2u : (dna ? 1u : 0u));
        uint mod = (is_mod[tok] != 0) ? 1u : 0u;
        v += w_mol[(ulong)mol * p.P + c] +
             w_method[(ulong)p.method * p.P + c] +
             w_mod[(ulong)mod * p.P + c];
    }
    out_tf[tid] = v;
}

kernel void mosaic_soft_target_feat_cat_f32(
    device const float* atom_feat [[buffer(0)]],
    device float* out_tf [[buffer(1)]],
    device const float* x_binder [[buffer(2)]],
    device const int* aatype [[buffer(3)]],
    device const float* profile [[buffer(4)]],
    device const float* del_mean [[buffer(5)]],
    constant SoftAtomSumParams& p [[buffer(6)]],
    uint tid [[thread_position_in_grid]])
{
    uint W = 63 + p.P;
    ulong total = (ulong)p.L * W;
    if (tid >= total) return;
    uint tok = tid / W;
    uint c = tid % W;

    if (tok < p.Lb) {
        float inv_s = 1.0f / float(p.S > 0 ? p.S : 1);
        if (c < 31) {
            out_tf[tid] = (c < 20) ? x_binder[(ulong)tok * 20 + c] : 0.0f;
        } else if (c < 62) {
            uint k = c - 31;
            if (k < 20) out_tf[tid] = x_binder[(ulong)tok * 20 + k] * inv_s;
            else if (k == p.msa_gap && p.S > 1) out_tf[tid] = float(p.S - 1) * inv_s;
            else out_tf[tid] = 0.0f;
        } else if (c == 62) {
            out_tf[tid] = del_mean[tok];
        } else {
            out_tf[tid] = atom_feat[(ulong)tok * p.P + (c - 63)];
        }
    } else {
        if (c < 31) out_tf[tid] = (aatype[tok] == (int)c) ? 1.0f : 0.0f;
        else if (c < 62) out_tf[tid] = profile[(ulong)tok * 31 + (c - 31)];
        else if (c == 62) out_tf[tid] = del_mean[tok];
        else out_tf[tid] = atom_feat[(ulong)tok * p.P + (c - 63)];
    }
}

struct SoftMsaPatchParams { uint Lb; uint Cm; uint pad0; uint pad1; };

kernel void mosaic_soft_msa_row0_patch_f32(
    device float* msa [[buffer(0)]],
    device const float* x_binder [[buffer(1)]],
    device const int* msa_rows [[buffer(2)]],
    device const float* w_msa [[buffer(3)]],
    constant SoftMsaPatchParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    ulong total = (ulong)p.Lb * p.Cm;
    if (tid >= total) return;
    uint tok = tid / p.Cm;
    uint c = tid % p.Cm;
    int code = msa_rows[tok];
    float old_v = (code >= 0 && code < 32) ? w_msa[(ulong)code * p.Cm + c] : 0.0f;
    float new_v = 0.0f;
    device const float* xrow = x_binder + (ulong)tok * 20;
    for (uint k = 0; k < 20; ++k) {
        new_v += xrow[k] * w_msa[(ulong)k * p.Cm + c];
    }
    msa[tid] += (new_v - old_v);
}

struct SoftInputBwdParams {
    uint Lb;
    uint F;
    uint Cm;
    uint S;
    uint atom_only;
    uint has_dtf;
    uint has_dmsa;
    uint pad;
};

kernel void mosaic_soft_input_bwd_f32(
    device const float* dtf [[buffer(0)]],
    device const float* dmsa0 [[buffer(1)]],
    device const float* w_res [[buffer(2)]],
    device const float* w_prof [[buffer(3)]],
    device const float* w_msa [[buffer(4)]],
    device float* dx_binder [[buffer(5)]],
    constant SoftInputBwdParams& p [[buffer(6)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= p.Lb * 20) return;
    uint tok = idx / 20;
    uint k = idx % 20;
    float inv_s = 1.0f / float(p.S > 0 ? p.S : 1);

    // Kahan compensated sum in FP32 for high precision on Apple Silicon (no float64 in MSL)
    float sum = 0.0f;
    float comp = 0.0f;
    if (p.has_dtf) {
        if (p.atom_only) {
            device const float* dt = dtf + (ulong)tok * p.F;
            device const float* wr = w_res + (ulong)k * p.F;
            device const float* wp = w_prof + (ulong)k * p.F;
            for (uint c = 0; c < p.F; ++c) {
                float y = dt[c] * (wr[c] + inv_s * wp[c]) - comp;
                float t = sum + y;
                comp = (t - sum) - y;
                sum = t;
            }
        } else {
            device const float* dt = dtf + (ulong)tok * p.F;
            float y = (dt[k] + inv_s * dt[31 + k]) - comp;
            float t = sum + y;
            comp = (t - sum) - y;
            sum = t;
        }
    }
    if (p.has_dmsa) {
        device const float* dm = dmsa0 + (ulong)tok * p.Cm;
        device const float* wm = w_msa + (ulong)k * p.Cm;
        for (uint c = 0; c < p.Cm; ++c) {
            float y = dm[c] * wm[c] - comp;
            float t = sum + y;
            comp = (t - sum) - y;
            sum = t;
        }
    }
    dx_binder[idx] = sum;
}
