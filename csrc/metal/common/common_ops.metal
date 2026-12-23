#include <metal_stdlib>
#include "common_math.metal"
using namespace metal;

inline float erf_exact(float x) { return vprot_erf_exact(x); }
inline float gelu_exact(float x) { return vprot_gelu_exact(x); }

struct CastParams {
    uint64_t n;
};

kernel void f32_to_f16_kernel(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant CastParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid < p.n) {
        dst[gid] = half(src[gid]);
    }
}

struct BiasActParams {
    uint32_t rows;
    uint32_t cols;
    int32_t act;       // 0=none, 1=relu, 2=gelu
    int32_t has_bias;
};

kernel void add_bias_act_kernel(
    device float* x [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant BiasActParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint total = p.rows * p.cols;
    if (gid >= total) return;
    uint c = gid % p.cols;
    float v = x[gid] + (p.has_bias ? bias[c] : 0.0f);
    if (p.act == 1) {
        v = (v > 0.0f) ? v : 0.0f;
    } else if (p.act == 2) {
        v = gelu_exact(v);
    }
    x[gid] = v;
}

struct LayerNormParams {
    uint32_t rows;
    uint32_t D;
    float eps;
    int32_t has_gamma;
    int32_t has_beta;
    int32_t has_mask;
};

kernel void layernorm_f32_kernel(
    device const float* x [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device const float* beta [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant LayerNormParams& p [[buffer(4)]],
    threadgroup float* smem [[threadgroup(0)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    if (row >= p.rows) return;
    device const float* xr = x + size_t(row) * p.D;
    device float* yr = y + size_t(row) * p.D;

    float sum = 0.0f;
    for (uint i = tid; i < p.D; i += tg_size) {
        sum += xr[i];
    }
    smem[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = smem[0] / float(p.D);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float vsum = 0.0f;
    for (uint i = tid; i < p.D; i += tg_size) {
        float d = xr[i] - mean;
        vsum += d * d;
    }
    smem[tid] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_std = 1.0f / sqrt(smem[0] / float(p.D) + p.eps);

    for (uint i = tid; i < p.D; i += tg_size) {
        float v = (xr[i] - mean) * inv_std;
        if (p.has_gamma) v *= gamma[i];
        if (p.has_beta) v += beta[i];
        yr[i] = v;
    }
}

kernel void residual_layernorm_f32_kernel(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device const float* gamma [[buffer(2)]],
    device const float* beta [[buffer(3)]],
    device const float* row_mask [[buffer(4)]],
    device float* y [[buffer(5)]],
    constant LayerNormParams& p [[buffer(6)]],
    threadgroup float* smem [[threadgroup(0)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    if (row >= p.rows) return;
    device const float* ar = a + size_t(row) * p.D;
    device const float* br = b + size_t(row) * p.D;
    device float* yr = y + size_t(row) * p.D;

    float sum = 0.0f;
    for (uint i = tid; i < p.D; i += tg_size) {
        sum += ar[i] + br[i];
    }
    smem[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = smem[0] / float(p.D);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float vsum = 0.0f;
    for (uint i = tid; i < p.D; i += tg_size) {
        float d = (ar[i] + br[i]) - mean;
        vsum += d * d;
    }
    smem[tid] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_std = 1.0f / sqrt(smem[0] / float(p.D) + p.eps);
    float m = p.has_mask ? row_mask[row] : 1.0f;

    for (uint i = tid; i < p.D; i += tg_size) {
        float v = ((ar[i] + br[i]) - mean) * inv_std;
        if (p.has_gamma) v *= gamma[i];
        if (p.has_beta) v += beta[i];
        yr[i] = m * v;
    }
}

struct ElemParams {
    uint64_t total;
    uint64_t cond_stride;
};

kernel void relu_inplace_kernel(
    device float* x [[buffer(0)]],
    constant ElemParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid < p.total) {
        float v = x[gid];
        x[gid] = (v > 0.0f) ? v : 0.0f;
    }
}

struct BnParams {
    uint64_t rows;
    uint32_t C;
    float eps;
};

kernel void batchnorm1d_eval_resadd_kernel(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device const float* B [[buffer(2)]],
    device const float* running_mean [[buffer(3)]],
    device const float* running_var [[buffer(4)]],
    device float* dst [[buffer(5)]],
    constant BnParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = p.rows * uint64_t(p.C);
    if (gid >= total) return;
    uint c = gid % p.C;
    float inv_std = 1.0f / sqrt(running_var[c] + p.eps);
    float y = (X[gid] - running_mean[c]) * inv_std * W[c] + B[c];
    dst[gid] += y;
}

kernel void adaln_combine_kernel(
    device const float* a_norm [[buffer(0)]],
    device const float* scale_lin [[buffer(1)]],
    device const float* bias_lin [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant ElemParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= p.total) return;
    uint64_t ci = (p.cond_stride > 0) ? (gid % p.cond_stride) : gid;
    float sig = 1.0f / (1.0f + exp(-scale_lin[ci]));
    out[gid] = sig * a_norm[gid] + bias_lin[ci];
}

struct SwiGluParams {
    uint64_t M;
    uint32_t H;
};

kernel void swiglu_mul_kernel(
    device const float* sw_in [[buffer(0)]],
    device const float* ab_in [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant SwiGluParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = p.M * uint64_t(p.H);
    if (gid >= total) return;
    uint64_t r = gid / p.H;
    uint c = gid % p.H;
    float x = sw_in[r * uint64_t(2 * p.H) + c];
    float g = sw_in[r * uint64_t(2 * p.H) + p.H + c];
    float silu_g = g / (1.0f + exp(-g));
    out[gid] = (silu_g * x) * ab_in[gid];
}

kernel void sigmoid_gate_resadd_kernel(
    device float* a [[buffer(0)]],
    device const float* proj_s [[buffer(1)]],
    device const float* delta [[buffer(2)]],
    constant ElemParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= p.total) return;
    uint64_t ci = (p.cond_stride > 0) ? (gid % p.cond_stride) : gid;
    float g = 1.0f / (1.0f + exp(-proj_s[ci]));
    a[gid] += g * delta[gid];
}

kernel void sigmoid_mul_inplace_kernel(
    device float* o [[buffer(0)]],
    device const float* g_lin [[buffer(1)]],
    constant ElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= p.total) return;
    float g = 1.0f / (1.0f + exp(-g_lin[gid]));
    o[gid] *= g;
}

kernel void add_inplace_kernel(
    device float* dst [[buffer(0)]],
    device const float* src [[buffer(1)]],
    constant ElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid < p.total) {
        dst[gid] += src[gid];
    }
}

struct SmallLinearParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    int32_t act;
    int32_t has_bias;
    float beta;
};

// Fused small-M linear (Y = act(A @ W^T + beta*Y + bias)) executed inside the active compute encoder.
// Avoids MPS compute-encoder switches during autoregressive decoding (M <= 64).
// Launch: grid = ((N + 3) / 4, M, 1), threadsPerThreadgroup = (128, 1, 1) -> 4 simdgroups/TG.
kernel void linear_small_m_f32_kernel(
    device const float* A [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant SmallLinearParams& p [[buffer(4)]],
    uint2 gid_tg [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
    uint m = gid_tg.y;
    uint n = gid_tg.x * 4u + simd_id;
    if (m >= p.M || n >= p.N) return;

    device const float* a_row = A + size_t(m) * p.K;
    device const float* w_row = W + size_t(n) * p.K;

    float acc = 0.0f;
    if ((p.K & 3u) == 0u) {
        for (uint k = simd_lane * 4u; k < p.K; k += 128u) {
            float4 av = *(device const float4*)(a_row + k);
            float4 wv = *(device const float4*)(w_row + k);
            acc += dot(av, wv);
        }
    } else {
        for (uint k = simd_lane; k < p.K; k += 32u) {
            acc += a_row[k] * w_row[k];
        }
    }
    acc = simd_sum(acc);

    if (simd_lane == 0u) {
        size_t yidx = size_t(m) * p.N + n;
        float v = acc;
        if (p.beta != 0.0f) v += p.beta * Y[yidx];
        if (p.has_bias) v += bias[n];
        if (p.act == 1) v = (v > 0.0f) ? v : 0.0f;
        else if (p.act == 2) v = gelu_exact(v);
        Y[yidx] = v;
    }
}

kernel void linear_small_m_f16w_kernel(
    device const float* A [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant SmallLinearParams& p [[buffer(4)]],
    uint2 gid_tg [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
    uint m = gid_tg.y;
    uint n = gid_tg.x * 4u + simd_id;
    if (m >= p.M || n >= p.N) return;

    device const float* a_row = A + size_t(m) * p.K;
    device const half* w_row = W + size_t(n) * p.K;

    float acc = 0.0f;
    if ((p.K & 3u) == 0u) {
        for (uint k = simd_lane * 4u; k < p.K; k += 128u) {
            float4 av = *(device const float4*)(a_row + k);
            half4 wv = *(device const half4*)(w_row + k);
            acc += dot(av, float4(wv));
        }
    } else {
        for (uint k = simd_lane; k < p.K; k += 32u) {
            acc += a_row[k] * float(w_row[k]);
        }
    }
    acc = simd_sum(acc);

    if (simd_lane == 0u) {
        size_t yidx = size_t(m) * p.N + n;
        float v = acc;
        if (p.beta != 0.0f) v += p.beta * Y[yidx];
        if (p.has_bias) v += bias[n];
        if (p.act == 1) v = (v > 0.0f) ? v : 0.0f;
        else if (p.act == 2) v = gelu_exact(v);
        Y[yidx] = v;
    }
}

// ============================================================================
// Canonical Shared Norm & SwiGLU Kernels (reused across v0.3 Metal engines)
// ============================================================================

struct CommonRmsNormParams {
    uint32_t rows;
    uint32_t cols;
    float eps;
    int32_t has_weight;
};

kernel void rmsnorm_f32_kernel(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant CommonRmsNormParams& p [[buffer(3)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
    if (r >= p.rows) return;
    device const float* xr = x + uint64_t(r) * uint64_t(p.cols);
    device float* yr = y + uint64_t(r) * uint64_t(p.cols);

    float sum_sq = 0.0f;
    for (uint c = tid; c < p.cols; c += tg_size) {
        float v = xr[c];
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);

    threadgroup float smem[32];
    uint n_simd = (tg_size + 31u) >> 5;
    if (simd_lane == 0u) smem[simd_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float val = (simd_lane < n_simd) ? smem[simd_lane] : 0.0f;
        val = simd_sum(val);
        if (simd_lane == 0u) smem[0] = rsqrt(val / float(p.cols) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = smem[0];

    if (p.has_weight != 0) {
        for (uint c = tid; c < p.cols; c += tg_size) yr[c] = xr[c] * inv_rms * weight[c];
    } else {
        for (uint c = tid; c < p.cols; c += tg_size) yr[c] = xr[c] * inv_rms;
    }
}

struct CommonSwiGluSplitParams {
    uint64_t rows;
    uint32_t F;
    int32_t gate_first;  // 1: silu(first)*second (ESM-C/AtlasFold/EF2Inv); 0: silu(second)*first (Complexa)
};

kernel void swiglu_split_f32_kernel(
    device const float* h [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant CommonSwiGluSplitParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t F = uint64_t(p.F);
    uint64_t total = p.rows * F;
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    uint64_t r = idx / F;
    uint64_t c = idx - r * F;
    float first = h[r * (2ull * F) + c];
    float second = h[r * (2ull * F) + F + c];
    float g = (p.gate_first != 0) ? first : second;
    float v = (p.gate_first != 0) ? second : first;
    out[idx] = vprot_silu(g) * v;
}

kernel void swiglu_split_f16_kernel(
    device const float* h [[buffer(0)]],
    device half* out [[buffer(1)]],
    constant CommonSwiGluSplitParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t F = uint64_t(p.F);
    uint64_t total = p.rows * F;
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    uint64_t r = idx / F;
    uint64_t c = idx - r * F;
    float first = h[r * (2ull * F) + c];
    float second = h[r * (2ull * F) + F + c];
    float g = (p.gate_first != 0) ? first : second;
    float v = (p.gate_first != 0) ? second : first;
    out[idx] = half(vprot_silu(g) * v);
}

struct CommonSwiGluPairParams {
    uint64_t total;
};

kernel void swiglu_pair_f32_kernel(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant CommonSwiGluPairParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx = uint64_t(gid);
    if (idx < p.total) {
        out[idx] = vprot_silu(a[idx]) * b[idx];
    }
}
