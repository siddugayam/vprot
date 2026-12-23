#include <metal_stdlib>
#include "common_math.metal"
using namespace metal;

// ============================================================================
// Shared PLM Metal Compute Kernels (Deterministic FP32 Exact & FP16 Fast)
// Supports ESM-C (300M/600M/6B) and ProGen2 (small..xlarge, incl. KV-cache).
// ============================================================================

inline float plm_gelu_new_f32(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
    float th = (fabs(inner) > 15.0f) ? (inner > 0.0f ? 1.0f : -1.0f) : tanh(inner);
    return 0.5f * x * (1.0f + th);
}

// ----------------------------------------------------------------------------
// 1. Embedding Lookup
// ----------------------------------------------------------------------------

struct EmbedParams {
    uint32_t T;
    uint32_t D;
    uint32_t vocab_size;
};

kernel void plm_embed_lookup_f32(
    device const int32_t* ids [[buffer(0)]],
    device const float* table [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant EmbedParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.T) * uint64_t(p.D);
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    uint t = uint(idx / uint64_t(p.D));
    uint d = uint(idx - uint64_t(t) * uint64_t(p.D));
    int tok = ids[t];
    if (tok < 0 || tok >= int(p.vocab_size)) tok = 0;
    out[idx] = table[size_t(tok) * size_t(p.D) + d];
}

// ----------------------------------------------------------------------------
// 2. Arbitrary-Width Strided LayerNorm (FP32 or FP16 output)
// ----------------------------------------------------------------------------

struct PlmLayerNormParams {
    uint32_t rows;
    uint32_t D;
    uint32_t ldx;
    uint32_t ldy;
    uint32_t x_col_off;
    float eps;
    int32_t has_gamma;
    int32_t has_beta;
};

template <typename OutT>
inline void plm_layernorm_impl(
    device const float* x,
    device const float* gamma,
    device const float* beta,
    device OutT* y,
    constant PlmLayerNormParams& p,
    uint row,
    uint tid,
    uint tg_size,
    uint simd_lane,
    uint simd_id,
    threadgroup float* smem) {
    if (row >= p.rows) return;
    device const float* xr = x + size_t(row) * size_t(p.ldx) + p.x_col_off;
    device OutT* yr = y + size_t(row) * size_t(p.ldy);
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
        if (p.has_gamma) v *= gamma[i];
        if (p.has_beta) v += beta[i];
        yr[i] = OutT(v);
    }
}

kernel void plm_layernorm_strided_f32(
    device const float* x [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device const float* beta [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant PlmLayerNormParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup float smem[32];
    plm_layernorm_impl<float>(x, gamma, beta, y, p, row, tid, tg_size, simd_lane, simd_id, smem);
}

kernel void plm_layernorm_strided_f16(
    device const float* x [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device const float* beta [[buffer(2)]],
    device half* y [[buffer(3)]],
    constant PlmLayerNormParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup float smem[32];
    plm_layernorm_impl<half>(x, gamma, beta, y, p, row, tid, tg_size, simd_lane, simd_id, smem);
}

// ----------------------------------------------------------------------------
// 3. Rotary Positional Embeddings (NeoX split-half & GPT-J partial interleaved)
// ----------------------------------------------------------------------------

struct RopeNeoxParams {
    uint32_t T;
    uint32_t num_heads;
    uint32_t head_dim;
    uint32_t row_stride;
    uint32_t col_off;
    int32_t pos_offset;
    float rope_base;
};

kernel void plm_rope_neox_f32(
    device float* x [[buffer(0)]],
    constant RopeNeoxParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
    uint half_d = p.head_dim >> 1;
    uint64_t total = uint64_t(p.T) * uint64_t(p.num_heads) * uint64_t(half_d);
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;

    uint d = uint(idx % uint64_t(half_d));
    uint64_t tmp = idx / uint64_t(half_d);
    uint h = uint(tmp % uint64_t(p.num_heads));
    uint t = uint(tmp / uint64_t(p.num_heads));

    float exponent = float(2u * d) / float(p.head_dim);
    float inv_freq = 1.0f / pow(p.rope_base, exponent);
    float angle = float(p.pos_offset + int(t)) * inv_freq;
    float s = sin(angle);
    float c = cos(angle);

    device float* ptr = x + size_t(t) * size_t(p.row_stride) + p.col_off +
                        size_t(h) * size_t(p.head_dim) + d;
    float a = ptr[0];
    float b = ptr[half_d];
    ptr[0] = a * c - b * s;
    ptr[half_d] = a * s + b * c;
}

struct RopeInterleavedParams {
    uint32_t T;
    uint32_t num_heads;
    uint32_t head_dim;
    uint32_t rotary_dim;
    uint32_t row_stride;
    uint32_t col_off;
    int32_t pos_offset;
    float rope_base;
};

kernel void plm_rope_interleaved_f32(
    device float* x [[buffer(0)]],
    constant RopeInterleavedParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
    uint half_rot = p.rotary_dim >> 1;
    uint64_t total = uint64_t(p.T) * uint64_t(p.num_heads) * uint64_t(half_rot);
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;

    uint j = uint(idx % uint64_t(half_rot));
    uint64_t tmp = idx / uint64_t(half_rot);
    uint h = uint(tmp % uint64_t(p.num_heads));
    uint t = uint(tmp / uint64_t(p.num_heads));

    float exponent = float(2u * j) / float(p.rotary_dim);
    float inv_freq = 1.0f / pow(p.rope_base, exponent);
    float angle = float(p.pos_offset + int(t)) * inv_freq;
    float s = sin(angle);
    float c = cos(angle);

    device float* ptr = x + size_t(t) * size_t(p.row_stride) + p.col_off +
                        size_t(h) * size_t(p.head_dim) + 2u * j;
    float x0 = ptr[0];
    float x1 = ptr[1];
    ptr[0] = x0 * c - x1 * s;
    ptr[1] = x1 * c + x0 * s;
}

// ----------------------------------------------------------------------------
// 4. Activations & Bias Epilogues (SwiGLU, NewGELU, Exact GELU, Add Bias)
// ----------------------------------------------------------------------------

// SwiGLU split kernels consolidated into csrc/metal/common/common_ops.metal
// (`swiglu_split_f32_kernel`, `swiglu_split_f16_kernel`).

struct PlmBiasParams {
    uint32_t rows;
    uint32_t cols;
    int32_t has_bias;
};

kernel void plm_add_bias_f32(
    device float* x [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant PlmBiasParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.rows) * uint64_t(p.cols);
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    uint c = uint(idx % uint64_t(p.cols));
    x[idx] += bias[c];
}

kernel void plm_add_bias_gelu_new_f32(
    device const float* x [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant PlmBiasParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.rows) * uint64_t(p.cols);
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    uint c = uint(idx % uint64_t(p.cols));
    float v = x[idx] + (p.has_bias ? bias[c] : 0.0f);
    out[idx] = plm_gelu_new_f32(v);
}

kernel void plm_add_bias_gelu_new_f16(
    device const float* x [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant PlmBiasParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.rows) * uint64_t(p.cols);
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    uint c = uint(idx % uint64_t(p.cols));
    float v = x[idx] + (p.has_bias ? bias[c] : 0.0f);
    out[idx] = half(plm_gelu_new_f32(v));
}

kernel void plm_add_bias_gelu_exact_f32(
    device float* x [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant PlmBiasParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.rows) * uint64_t(p.cols);
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    uint c = uint(idx % uint64_t(p.cols));
    float v = x[idx] + (p.has_bias ? bias[c] : 0.0f);
    x[idx] = vprot_gelu_exact(v);
}

// ----------------------------------------------------------------------------
// 5. Small-M Simdgroup Linear (Zero MPS encoder switch for M <= 16 / KV decode)
//    Y[M, N] = alpha * A[M, K] @ W[N, K]^T + beta * Y[M, N] + bias[N]
// ----------------------------------------------------------------------------

struct PlmSmallLinearParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    int32_t has_bias;
    float alpha;
    float beta;
};

kernel void plm_linear_small_m_f16w(
    device const float* A [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant PlmSmallLinearParams& p [[buffer(4)]],
    uint2 gid_tg [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
    uint m = gid_tg.y;
    uint n = gid_tg.x * 4u + simd_id;
    if (m >= p.M || n >= p.N) return;

    device const float* a_row = A + size_t(m) * size_t(p.K);
    device const half* w_row = W + size_t(n) * size_t(p.K);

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
        size_t yidx = size_t(m) * size_t(p.N) + n;
        float v = p.alpha * acc;
        if (p.beta != 0.0f) v += p.beta * Y[yidx];
        if (p.has_bias) v += bias[n];
        Y[yidx] = v;
    }
}

// ----------------------------------------------------------------------------
// 6. Head Layout Transposes & Exact Softmax for --exact Batched MPS Attention
// ----------------------------------------------------------------------------

struct TransposeHeadParams {
    uint32_t T;
    uint32_t num_heads;
    uint32_t head_dim;
    uint32_t row_stride;
    uint32_t col_off;
};

// [T, row_stride] (at col_off) -> [H, T, head_dim]
kernel void plm_transpose_thd_to_htd_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant TransposeHeadParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.T) * uint64_t(p.num_heads) * uint64_t(p.head_dim);
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    uint d = uint(idx % uint64_t(p.head_dim));
    uint64_t tmp = idx / uint64_t(p.head_dim);
    uint h = uint(tmp % uint64_t(p.num_heads));
    uint t = uint(tmp / uint64_t(p.num_heads));
    size_t src_off = size_t(t) * size_t(p.row_stride) + p.col_off + size_t(h) * size_t(p.head_dim) + d;
    size_t dst_off = (size_t(h) * size_t(p.T) + size_t(t)) * size_t(p.head_dim) + d;
    dst[dst_off] = src[src_off];
}

// [H, T, head_dim] -> [T, H * head_dim]
kernel void plm_transpose_htd_to_thd_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant TransposeHeadParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.T) * uint64_t(p.num_heads) * uint64_t(p.head_dim);
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    uint d = uint(idx % uint64_t(p.head_dim));
    uint64_t tmp = idx / uint64_t(p.head_dim);
    uint h = uint(tmp % uint64_t(p.num_heads));
    uint t = uint(tmp / uint64_t(p.num_heads));
    size_t src_off = (size_t(h) * size_t(p.T) + size_t(t)) * size_t(p.head_dim) + d;
    size_t dst_off = size_t(t) * size_t(p.row_stride) + size_t(h) * size_t(p.head_dim) + d;
    dst[dst_off] = src[src_off];
}

struct AttnSoftmaxParams {
    uint32_t T_q;
    uint32_t T_k;
    uint32_t total_rows;
    int32_t pos_offset;
    int32_t has_seq_ids;
    float scale;
};

template <bool CAUSAL>
inline void plm_attn_softmax_impl(
    device float* S,
    device const int32_t* seq_ids,
    constant AttnSoftmaxParams& p,
    uint tg_idx,
    uint simd_id,
    uint simd_lane,
    uint simdgroups_per_tg) {
    uint64_t row = uint64_t(tg_idx) * uint64_t(simdgroups_per_tg) + uint64_t(simd_id);
    if (row >= uint64_t(p.total_rows)) return;
    uint q = uint(row % uint64_t(p.T_q));
    device float* sr = S + size_t(row) * size_t(p.T_k);
    int sq = (!CAUSAL && p.has_seq_ids) ? seq_ids[q] : 0;
    uint max_k = CAUSAL ? uint(p.pos_offset + int(q) + 1) : p.T_k;

    float m = -INFINITY;
    for (uint j = simd_lane; j < p.T_k; j += 32u) {
        bool valid = CAUSAL ? (j < max_k) : (!p.has_seq_ids || (seq_ids[j] == sq && sq >= 0));
        float v = valid ? (sr[j] * p.scale) : -INFINITY;
        sr[j] = v;
        m = max(m, v);
    }
    m = simd_max(m);

    float sum = 0.0f;
    for (uint j = simd_lane; j < p.T_k; j += 32u) {
        float v = sr[j];
        float e = (v > -1e30f) ? exp(v - m) : 0.0f;
        sr[j] = e;
        sum += e;
    }
    sum = simd_sum(sum);
    float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (uint j = simd_lane; j < p.T_k; j += 32u) {
        sr[j] *= inv;
    }
}

kernel void plm_attn_softmax_bidir_f32(
    device float* S [[buffer(0)]],
    device const int32_t* seq_ids [[buffer(1)]],
    constant AttnSoftmaxParams& p [[buffer(2)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simdgroups_per_tg [[simdgroups_per_threadgroup]]) {
    plm_attn_softmax_impl<false>(S, seq_ids, p, tg_idx, simd_id, simd_lane, simdgroups_per_tg);
}

kernel void plm_attn_softmax_causal_f32(
    device float* S [[buffer(0)]],
    device const int32_t* seq_ids [[buffer(1)]],
    constant AttnSoftmaxParams& p [[buffer(2)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simdgroups_per_tg [[simdgroups_per_threadgroup]]) {
    plm_attn_softmax_impl<true>(S, seq_ids, p, tg_idx, simd_id, simd_lane, simdgroups_per_tg);
}

// ----------------------------------------------------------------------------
// 7. Tiled Online-Softmax Flash Attention (O(1) memory, zero encoder switches)
//    4 simdgroups (128 threads) per TG -> 4 query rows share K/V TG tiles.
// ----------------------------------------------------------------------------

struct FlashAttnParams {
    uint32_t T_q;
    uint32_t T_k;
    uint32_t num_heads;
    uint32_t head_dim;
    uint32_t q_row_stride;
    uint32_t k_row_stride;
    uint32_t v_row_stride;
    uint32_t o_row_stride;
    uint32_t q_col_off;
    uint32_t k_col_off;
    uint32_t v_col_off;
    int32_t pos_offset;
    int32_t has_seq_ids;
    float scale;
};

template <bool CAUSAL, int MAX_REG, int BK, typename OutT>
inline void plm_flash_attn_impl(
    device const float* Q,
    device const float* K,
    device const float* V,
    device const int32_t* seq_ids,
    device OutT* O,
    constant FlashAttnParams& p,
    threadgroup float* smem,
    uint2 tg_pos,
    uint tid,
    uint tg_size,
    uint simd_id,
    uint simd_lane) {
    threadgroup float* sK = smem;
    threadgroup float* sV = smem + size_t(BK) * size_t(p.head_dim);

    uint h = tg_pos.y;
    uint q_base = tg_pos.x * 4u;
    uint q = q_base + simd_id;
    bool q_valid = (q < p.T_q);
    int sq = (!CAUSAL && p.has_seq_ids && q_valid) ? seq_ids[q] : 0;

    float q_reg[MAX_REG];
    float acc_reg[MAX_REG];
    for (int r = 0; r < MAX_REG; ++r) {
        uint d = uint(r) * 32u + simd_lane;
        q_reg[r] = (q_valid && d < p.head_dim)
                       ? Q[size_t(q) * size_t(p.q_row_stride) + p.q_col_off + size_t(h) * size_t(p.head_dim) + d]
                       : 0.0f;
        acc_reg[r] = 0.0f;
    }

    float m_val = -INFINITY;
    float l_val = 0.0f;

    uint last_q_in_block = min(q_base + 3u, p.T_q - 1u);
    uint block_max_k = CAUSAL ? min(p.T_k, uint(max(0, p.pos_offset + int(last_q_in_block) + 1))) : p.T_k;
    uint q_max_k = CAUSAL ? min(p.T_k, uint(max(0, p.pos_offset + int(q) + 1))) : p.T_k;

    for (uint k0 = 0u; k0 < block_max_k; k0 += uint(BK)) {
        uint tile_k = min(uint(BK), block_max_k - k0);
        uint tile_elems = tile_k * p.head_dim;
        for (uint idx = tid; idx < tile_elems; idx += tg_size) {
            uint kt = idx / p.head_dim;
            uint d = idx - kt * p.head_dim;
            uint gk = k0 + kt;
            sK[idx] = K[size_t(gk) * size_t(p.k_row_stride) + p.k_col_off + size_t(h) * size_t(p.head_dim) + d];
            sV[idx] = V[size_t(gk) * size_t(p.v_row_stride) + p.v_col_off + size_t(h) * size_t(p.head_dim) + d];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (q_valid) {
            uint local_end = CAUSAL ? min(tile_k, (q_max_k > k0) ? (q_max_k - k0) : 0u) : tile_k;
            for (uint kt = 0u; kt < local_end; ++kt) {
                if (!CAUSAL && p.has_seq_ids) {
                    int sk = seq_ids[k0 + kt];
                    if (sq < 0 || sk != sq) continue;
                }
                threadgroup const float* kr = sK + kt * p.head_dim;
                float dot_v = 0.0f;
                for (int r = 0; r < MAX_REG; ++r) {
                    uint d = uint(r) * 32u + simd_lane;
                    if (d < p.head_dim) dot_v += q_reg[r] * kr[d];
                }
                dot_v = simd_sum(dot_v);
                float s = dot_v * p.scale;
                float m_new = max(m_val, s);
                float alpha = (m_val > -1e30f) ? exp(m_val - m_new) : 0.0f;
                float pv = exp(s - m_new);
                l_val = l_val * alpha + pv;
                threadgroup const float* vr = sV + kt * p.head_dim;
                for (int r = 0; r < MAX_REG; ++r) {
                    uint d = uint(r) * 32u + simd_lane;
                    if (d < p.head_dim) acc_reg[r] = acc_reg[r] * alpha + pv * vr[d];
                }
                m_val = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_valid) {
        float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        device OutT* orow = O + size_t(q) * size_t(p.o_row_stride) + size_t(h) * size_t(p.head_dim);
        for (int r = 0; r < MAX_REG; ++r) {
            uint d = uint(r) * 32u + simd_lane;
            if (d < p.head_dim) {
                orow[d] = OutT(acc_reg[r] * inv_l);
            }
        }
    }
}

#define DEFINE_FLASH_KERNEL(NAME, CAUSAL, MAX_REG, BK, OUT_T)                         \
kernel void NAME(                                                                      \
    device const float* Q [[buffer(0)]],                                               \
    device const float* K [[buffer(1)]],                                               \
    device const float* V [[buffer(2)]],                                               \
    device const int32_t* seq_ids [[buffer(3)]],                                       \
    device OUT_T* O [[buffer(4)]],                                                     \
    constant FlashAttnParams& p [[buffer(5)]],                                         \
    threadgroup float* smem [[threadgroup(0)]],                                        \
    uint2 tg_pos [[threadgroup_position_in_grid]],                                     \
    uint2 tid2 [[thread_position_in_threadgroup]],                                     \
    uint2 tg_size2 [[threads_per_threadgroup]],                                        \
    uint simd_id [[simdgroup_index_in_threadgroup]],                                   \
    uint simd_lane [[thread_index_in_simdgroup]]) {                                    \
    plm_flash_attn_impl<CAUSAL, MAX_REG, BK, OUT_T>(                                   \
        Q, K, V, seq_ids, O, p, smem, tg_pos, tid2.x, tg_size2.x, simd_id, simd_lane); \
}

DEFINE_FLASH_KERNEL(plm_flash_bidir_d64_f32,  false, 2, 32, float)
DEFINE_FLASH_KERNEL(plm_flash_bidir_d64_f16,  false, 2, 32, half)
DEFINE_FLASH_KERNEL(plm_flash_bidir_d128_f32, false, 4, 16, float)
DEFINE_FLASH_KERNEL(plm_flash_bidir_d128_f16, false, 4, 16, half)
DEFINE_FLASH_KERNEL(plm_flash_bidir_d256_f32, false, 8,  8, float)
DEFINE_FLASH_KERNEL(plm_flash_bidir_d256_f16, false, 8,  8, half)

DEFINE_FLASH_KERNEL(plm_flash_causal_d64_f32,  true, 2, 32, float)
DEFINE_FLASH_KERNEL(plm_flash_causal_d64_f16,  true, 2, 32, half)
DEFINE_FLASH_KERNEL(plm_flash_causal_d128_f32, true, 4, 16, float)
DEFINE_FLASH_KERNEL(plm_flash_causal_d128_f16, true, 4, 16, half)
DEFINE_FLASH_KERNEL(plm_flash_causal_d256_f32, true, 8,  8, float)
DEFINE_FLASH_KERNEL(plm_flash_causal_d256_f16, true, 8,  8, half)

// ----------------------------------------------------------------------------
// 8. KV-Cache Write & Single-Token Decode Attention (ProGen2 Autoregressive)
//    KV Cache layout per layer: K_cache[H, max_len, head_dim], V_cache[H, max_len, head_dim]
// ----------------------------------------------------------------------------

struct WriteKvParams {
    uint32_t T;
    uint32_t num_heads;
    uint32_t head_dim;
    uint32_t kv_in_stride;
    uint32_t k_col_off;
    uint32_t v_col_off;
    uint32_t max_len;
    int32_t pos_offset;
};

kernel void plm_write_kv_cache_f32(
    device const float* qkv_in [[buffer(0)]],
    device float* K_cache [[buffer(1)]],
    device float* V_cache [[buffer(2)]],
    constant WriteKvParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.T) * uint64_t(p.num_heads) * uint64_t(p.head_dim);
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    uint d = uint(idx % uint64_t(p.head_dim));
    uint64_t tmp = idx / uint64_t(p.head_dim);
    uint h = uint(tmp % uint64_t(p.num_heads));
    uint t = uint(tmp / uint64_t(p.num_heads));

    size_t row_base = size_t(t) * size_t(p.kv_in_stride) + size_t(h) * size_t(p.head_dim) + d;
    size_t dst_off = (size_t(h) * size_t(p.max_len) + size_t(p.pos_offset + int(t))) * size_t(p.head_dim) + d;
    K_cache[dst_off] = qkv_in[row_base + p.k_col_off];
    V_cache[dst_off] = qkv_in[row_base + p.v_col_off];
}

struct DecodeAttnParams {
    uint32_t total_len;
    uint32_t max_len;
    uint32_t head_dim;
    float scale;
};

template <int MAX_REG>
inline void plm_decode_attn_impl(
    device const float* Q,
    device const float* K_cache,
    device const float* V_cache,
    device float* O,
    constant DecodeAttnParams& p,
    uint h,
    uint simd_id,
    uint simd_lane,
    threadgroup float* s_m,
    threadgroup float* s_l,
    threadgroup float s_acc[4][256]) {
    device const float* qh = Q + size_t(h) * size_t(p.head_dim);
    device const float* kh_base = K_cache + size_t(h) * size_t(p.max_len) * size_t(p.head_dim);
    device const float* vh_base = V_cache + size_t(h) * size_t(p.max_len) * size_t(p.head_dim);

    float q_reg[MAX_REG];
    float acc_reg[MAX_REG];
    for (int r = 0; r < MAX_REG; ++r) {
        uint d = uint(r) * 32u + simd_lane;
        q_reg[r] = (d < p.head_dim) ? qh[d] : 0.0f;
        acc_reg[r] = 0.0f;
    }

    float m_val = -INFINITY;
    float l_val = 0.0f;
    for (uint k = simd_id; k < p.total_len; k += 4u) {
        device const float* kr = kh_base + size_t(k) * size_t(p.head_dim);
        float dot_v = 0.0f;
        for (int r = 0; r < MAX_REG; ++r) {
            uint d = uint(r) * 32u + simd_lane;
            if (d < p.head_dim) dot_v += q_reg[r] * kr[d];
        }
        dot_v = simd_sum(dot_v);
        float s = dot_v * p.scale;
        float m_new = max(m_val, s);
        float alpha = (m_val > -1e30f) ? exp(m_val - m_new) : 0.0f;
        float pv = exp(s - m_new);
        l_val = l_val * alpha + pv;
        device const float* vr = vh_base + size_t(k) * size_t(p.head_dim);
        for (int r = 0; r < MAX_REG; ++r) {
            uint d = uint(r) * 32u + simd_lane;
            if (d < p.head_dim) acc_reg[r] = acc_reg[r] * alpha + pv * vr[d];
        }
        m_val = m_new;
    }

    if (simd_lane == 0u) {
        s_m[simd_id] = m_val;
        s_l[simd_id] = l_val;
    }
    for (int r = 0; r < MAX_REG; ++r) {
        uint d = uint(r) * 32u + simd_lane;
        if (d < p.head_dim) s_acc[simd_id][d] = acc_reg[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float mg = max(max(s_m[0], s_m[1]), max(s_m[2], s_m[3]));
        float w0 = (s_m[0] > -1e30f) ? exp(s_m[0] - mg) : 0.0f;
        float w1 = (s_m[1] > -1e30f) ? exp(s_m[1] - mg) : 0.0f;
        float w2 = (s_m[2] > -1e30f) ? exp(s_m[2] - mg) : 0.0f;
        float w3 = (s_m[3] > -1e30f) ? exp(s_m[3] - mg) : 0.0f;
        float lg = w0 * s_l[0] + w1 * s_l[1] + w2 * s_l[2] + w3 * s_l[3];
        float inv_lg = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
        device float* oh = O + size_t(h) * size_t(p.head_dim);
        for (int r = 0; r < MAX_REG; ++r) {
            uint d = uint(r) * 32u + simd_lane;
            if (d < p.head_dim) {
                oh[d] = (w0 * s_acc[0][d] + w1 * s_acc[1][d] +
                         w2 * s_acc[2][d] + w3 * s_acc[3][d]) * inv_lg;
            }
        }
    }
}

#define DEFINE_DECODE_KERNEL(NAME, MAX_REG)                                           \
kernel void NAME(                                                                      \
    device const float* Q [[buffer(0)]],                                               \
    device const float* K_cache [[buffer(1)]],                                         \
    device const float* V_cache [[buffer(2)]],                                         \
    device float* O [[buffer(3)]],                                                     \
    constant DecodeAttnParams& p [[buffer(4)]],                                        \
    uint h [[threadgroup_position_in_grid]],                                           \
    uint simd_id [[simdgroup_index_in_threadgroup]],                                   \
    uint simd_lane [[thread_index_in_simdgroup]]) {                                    \
    threadgroup float s_m[4];                                                          \
    threadgroup float s_l[4];                                                          \
    threadgroup float s_acc[4][256];                                                   \
    plm_decode_attn_impl<MAX_REG>(Q, K_cache, V_cache, O, p, h, simd_id, simd_lane,    \
                                  s_m, s_l, s_acc);                                    \
}

DEFINE_DECODE_KERNEL(plm_decode_attn_d64_f32,  2)
DEFINE_DECODE_KERNEL(plm_decode_attn_d128_f32, 4)
DEFINE_DECODE_KERNEL(plm_decode_attn_d256_f32, 8)
