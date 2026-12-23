#include <metal_stdlib>
#include "common_math.metal"
using namespace metal;

constant float kPxTwoPi = 6.28318530717958647692f;

struct PxSizeParams {
    uint64_t total;
};

struct PxRowsDParams {
    uint32_t rows;
    uint32_t D;
};

struct PxConcat2Params {
    uint32_t rows;
    uint32_t Da;
    uint32_t Db;
};

struct PxCondTemplParams {
    uint32_t NN;
    uint32_t c_z;
};

struct PxRelpeParams {
    uint32_t N;
    int32_t r_max;
    int32_t s_max;
};

struct PxAtomPairInitParams {
    int32_t K_win;
    int32_t N_atom;
    int32_t N_token;
    int32_t c_ap;
    int32_t has_z2p;
    int32_t has_mask_k;
};

struct PxPoolParams {
    int32_t B_samp;
    int32_t N_atom;
    int32_t N_token;
    int32_t D;
};

struct PxBcastTokAtomParams {
    int32_t B_samp;
    int32_t N_atom;
    int32_t N_token;
    int32_t D;
    int32_t accumulate;
};

struct PxBcastBatchParams {
    int32_t B_samp;
    int32_t N_rows;
    int32_t D;
};

struct PxFourierParams {
    float t_hat;
    float sigma_data;
    uint32_t D;
};

struct PxScaleParams {
    uint64_t total;
    float t_hat;
    float sigma_data;
};

struct PxAttnWinParams {
    int32_t B_samp;
    int32_t N_atom;
    int32_t H;
    int32_t hd;
    float inf_val;
};

struct PxAttnGlobParams {
    int32_t B_samp;
    int32_t N_tok;
    int32_t H;
    int32_t hd;
};

struct PxRngStepParams {
    uint64_t total;
    uint64_t seed;
    float scale;
    uint32_t stream_id;
};

struct PxAugParams {
    int32_t B_samp;
    int32_t N_atom;
    uint64_t seed;
    uint32_t step_id;
};

struct PxEulerParams {
    uint64_t total;
    float coeff;
};

// ============================================================================
// Elementwise, Embedding & Pooling Kernels (Deterministic, Zero Atomics)
// (SwiGLU pair kernel consolidated into csrc/metal/common/common_ops.metal)
// ============================================================================

kernel void px_arcsinh_f32_kernel(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant PxSizeParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx = uint64_t(gid);
    if (idx < p.total) {
        y[idx] = asinh(x[idx]);
    }
}

kernel void px_mul_row_mask_f32_kernel(
    device float* X [[buffer(0)]],
    device const float* mask [[buffer(1)]],
    constant PxRowsDParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx = uint64_t(gid);
    uint64_t total = uint64_t(p.rows) * uint64_t(p.D);
    if (idx < total) {
        uint32_t r = uint32_t(idx / uint64_t(p.D));
        X[idx] *= mask[r];
    }
}

kernel void px_relu_f32_kernel(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant PxSizeParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx = uint64_t(gid);
    if (idx < p.total) {
        float v = x[idx];
        y[idx] = (v > 0.0f) ? v : 0.0f;
    }
}

kernel void px_concat2_f32_kernel(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant PxConcat2Params& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t D = uint64_t(p.Da + p.Db);
    uint64_t total = uint64_t(p.rows) * D;
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    uint32_t c = uint32_t(idx % D);
    uint64_t r = idx / D;
    Out[idx] = (c < p.Da) ? A[r * uint64_t(p.Da) + c]
                          : B[r * uint64_t(p.Db) + (c - p.Da)];
}

kernel void px_concat_atom_f_kernel(
    device const float* ref_mask [[buffer(0)]],
    device const float* ref_element [[buffer(1)]],
    device const float* ref_atom_name_chars [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint32_t& N_atom [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    constexpr uint64_t D = 385;
    uint64_t total = uint64_t(N_atom) * D;
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    uint32_t c = uint32_t(idx % D);
    uint64_t r = idx / D;
    float v = 0.0f;
    if (c == 0u) v = ref_mask[r];
    else if (c < 129u) v = ref_element[r * 128u + (c - 1u)];
    else v = ref_atom_name_chars[r * 256u + (c - 129u)];
    out[idx] = v;
}

kernel void px_concat_emb_inputs_kernel(
    device const float* a_emb [[buffer(0)]],
    device const float* restype [[buffer(1)]],
    device const float* plddt [[buffer(2)]],
    device const float* hotspot [[buffer(3)]],
    device const float* add_feat1 [[buffer(4)]],
    device const float* add_feat2 [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant uint32_t& N [[buffer(7)]],
    uint gid [[thread_position_in_grid]]) {
    constexpr uint64_t D = 430;
    uint64_t total = uint64_t(N) * D;
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    uint32_t c = uint32_t(idx % D);
    uint64_t r = idx / D;
    float v = 0.0f;
    if (c < 384u) v = a_emb[r * 384u + c];
    else if (c < 420u) v = restype[r * 36u + (c - 384u)];
    else if (c == 420u) v = plddt[r];
    else if (c == 421u) v = hotspot[r];
    else if (c < 426u) v = add_feat1[r * 4u + (c - 422u)];
    else v = add_feat2[r * 4u + (c - 426u)];
    out[idx] = v;
}

kernel void px_embed_cond_templ_kernel(
    device const int32_t* templ [[buffer(0)]],
    device const int32_t* mask [[buffer(1)]],
    device const float* table [[buffer(2)]],
    device float* z_out [[buffer(3)]],
    constant PxCondTemplParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.NN) * uint64_t(p.c_z);
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    uint32_t c = uint32_t(idx % uint64_t(p.c_z));
    uint32_t ij = uint32_t(idx / uint64_t(p.c_z));
    int32_t bin = (mask[ij] != 0) ? (1 + templ[ij]) : 0;
    bin = clamp(bin, 0, 64);
    z_out[idx] = table[uint64_t(bin) * uint64_t(p.c_z) + c];
}

kernel void px_relpe_features_kernel(
    device const int32_t* asym_id [[buffer(0)]],
    device const int32_t* residue_index [[buffer(1)]],
    device const int32_t* entity_id [[buffer(2)]],
    device const int32_t* sym_id [[buffer(3)]],
    device const int32_t* token_index [[buffer(4)]],
    device float* feat_out [[buffer(5)]],
    constant PxRelpeParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t pair = uint64_t(gid);
    uint64_t NN = uint64_t(p.N) * uint64_t(p.N);
    if (pair >= NN) return;
    int32_t i = int32_t(pair / uint64_t(p.N));
    int32_t j = int32_t(pair % uint64_t(p.N));
    int32_t dim = 4 * p.r_max + 2 * p.s_max + 7;
    device float* out = feat_out + pair * uint64_t(dim);
    for (int32_t k = 0; k < dim; ++k) out[k] = 0.0f;

    int32_t same_chain = (asym_id[i] == asym_id[j]) ? 1 : 0;
    int32_t same_res = (residue_index[i] == residue_index[j]) ? 1 : 0;
    int32_t same_ent = (entity_id[i] == entity_id[j]) ? 1 : 0;

    int32_t d_res = 2 * p.r_max + 1;
    if (same_chain != 0) {
        d_res = clamp(residue_index[i] - residue_index[j] + p.r_max, 0, 2 * p.r_max);
    }
    int32_t n_pos = 2 * (p.r_max + 1);
    out[d_res] = 1.0f;

    int32_t d_tok = 2 * p.r_max + 1;
    if (same_chain != 0 && same_res != 0) {
        d_tok = clamp(token_index[i] - token_index[j] + p.r_max, 0, 2 * p.r_max);
    }
    out[n_pos + d_tok] = 1.0f;

    out[2 * n_pos] = float(same_ent);

    int32_t d_chain = 2 * p.s_max + 1;
    if (same_ent != 0) {
        d_chain = clamp(sym_id[i] - sym_id[j] + p.s_max, 0, 2 * p.s_max);
    }
    out[2 * n_pos + 1 + d_chain] = 1.0f;
}

// Exact Protenix AtomAttentionEncoder windowed pair init [K_win, 32, 128, c_ap]
kernel void px_atom_pair_init_kernel(
    device const float* ref_pos [[buffer(0)]],
    device const int32_t* ref_space_uid [[buffer(1)]],
    device const int32_t* atom_to_tok [[buffer(2)]],
    device const float* w_d [[buffer(3)]],
    device const float* w_invd [[buffer(4)]],
    device const float* w_v [[buffer(5)]],
    device const float* z2p [[buffer(6)]],
    device const float* cl_proj [[buffer(7)]],
    device const float* cm_proj [[buffer(8)]],
    device float* p_out [[buffer(9)]],
    device float* mask_k_out [[buffer(10)]],
    constant PxAtomPairInitParams& p [[buffer(11)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t pair_idx = uint64_t(gid);
    uint64_t total_pairs = uint64_t(p.K_win) * 32u * 128u;
    if (pair_idx >= total_pairs) return;

    int32_t j = int32_t(pair_idx % 128u);
    uint64_t tmp = pair_idx / 128u;
    int32_t w = int32_t(tmp % 32u);
    int32_t k = int32_t(tmp / 32u);

    int32_t q_idx = k * 32 + w;
    int32_t k_idx = k * 32 - 48 + j;

    bool q_valid = (q_idx >= 0 && q_idx < p.N_atom);
    bool k_valid = (k_idx >= 0 && k_idx < p.N_atom);
    if (w == 0 && p.has_mask_k != 0) {
        mask_k_out[uint64_t(k) * 128u + uint64_t(j)] = k_valid ? 1.0f : 0.0f;
    }

    float qx = q_valid ? ref_pos[q_idx * 3 + 0] : 0.0f;
    float qy = q_valid ? ref_pos[q_idx * 3 + 1] : 0.0f;
    float qz = q_valid ? ref_pos[q_idx * 3 + 2] : 0.0f;
    float kx = k_valid ? ref_pos[k_idx * 3 + 0] : 0.0f;
    float ky = k_valid ? ref_pos[k_idx * 3 + 1] : 0.0f;
    float kz = k_valid ? ref_pos[k_idx * 3 + 2] : 0.0f;

    float dx = qx - kx;
    float dy = qy - ky;
    float dz = qz - kz;
    float invd = 1.0f / (1.0f + dx * dx + dy * dy + dz * dz);

    int32_t uid_q = q_valid ? ref_space_uid[q_idx] : 0;
    int32_t uid_k = k_valid ? ref_space_uid[k_idx] : 0;
    float v_lm = (uid_q == uid_k) ? 1.0f : 0.0f;
    float mask_trunked = (q_valid && k_valid) ? 1.0f : 0.0f;

    device const float* zrow = nullptr;
    if (p.has_z2p != 0) {
        int32_t tq = q_valid ? atom_to_tok[q_idx] : 0;
        int32_t tk = k_valid ? atom_to_tok[k_idx] : 0;
        if (tq >= 0 && tq < p.N_token && tk >= 0 && tk < p.N_token) {
            zrow = z2p + (uint64_t(tq) * uint64_t(p.N_token) + uint64_t(tk)) * uint64_t(p.c_ap);
        }
    }

    device const float* clq = q_valid ? (cl_proj + uint64_t(q_idx) * uint64_t(p.c_ap)) : nullptr;
    device const float* cmk = k_valid ? (cm_proj + uint64_t(k_idx) * uint64_t(p.c_ap)) : nullptr;
    device float* pout = p_out + pair_idx * uint64_t(p.c_ap);

    for (int32_t c = 0; c < p.c_ap; ++c) {
        float d_term = (w_d[c * 3 + 0] * dx + w_d[c * 3 + 1] * dy + w_d[c * 3 + 2] * dz) * v_lm * mask_trunked;
        float invd_term = w_invd[c] * invd * v_lm;
        float v_term = w_v[c] * v_lm;
        float val = d_term + invd_term + v_term;
        if (zrow) val += zrow[c];
        if (clq) val += clq[c];
        if (cmk) val += cmk[c];
        pout[c] = val;
    }
}

kernel void px_atom_to_tok_mean_pool_kernel(
    device const float* x_atom [[buffer(0)]],
    device const int32_t* tok_off [[buffer(1)]],
    device const int32_t* tok_idx [[buffer(2)]],
    device float* x_tok [[buffer(3)]],
    constant PxPoolParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.B_samp) * uint64_t(p.N_token) * uint64_t(p.D);
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    int32_t d = int32_t(idx % uint64_t(p.D));
    uint64_t tmp = idx / uint64_t(p.D);
    int32_t t = int32_t(tmp % uint64_t(p.N_token));
    int32_t bs = int32_t(tmp / uint64_t(p.N_token));
    int32_t beg = tok_off[t];
    int32_t end = tok_off[t + 1];
    int32_t cnt = end - beg;
    if (cnt <= 0) {
        x_tok[idx] = 0.0f;
        return;
    }
    float sum = 0.0f;
    uint64_t base_b = uint64_t(bs) * uint64_t(p.N_atom);
    for (int32_t k = beg; k < end; ++k) {
        int32_t a = tok_idx[k];
        float v = x_atom[(base_b + uint64_t(a)) * uint64_t(p.D) + uint64_t(d)];
        sum += (v > 0.0f) ? v : 0.0f;
    }
    x_tok[idx] = sum / float(cnt);
}

kernel void px_broadcast_tok_to_atom_kernel(
    device const float* x_tok [[buffer(0)]],
    device const int32_t* atom_to_tok [[buffer(1)]],
    device float* x_atom [[buffer(2)]],
    constant PxBcastTokAtomParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.B_samp) * uint64_t(p.N_atom) * uint64_t(p.D);
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    int32_t d = int32_t(idx % uint64_t(p.D));
    uint64_t tmp = idx / uint64_t(p.D);
    int32_t a = int32_t(tmp % uint64_t(p.N_atom));
    int32_t bs = int32_t(tmp / uint64_t(p.N_atom));
    int32_t t = atom_to_tok[a];
    float v = (t >= 0 && t < p.N_token)
        ? x_tok[(uint64_t(bs) * uint64_t(p.N_token) + uint64_t(t)) * uint64_t(p.D) + uint64_t(d)]
        : 0.0f;
    if (p.accumulate != 0) x_atom[idx] += v;
    else x_atom[idx] = v;
}

kernel void px_fourier_embed_kernel(
    device const float* w [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant PxFourierParams& p [[buffer(3)]],
    uint d [[thread_position_in_grid]]) {
    if (d < p.D) {
        float c_noise = 0.25f * log(p.t_hat / p.sigma_data);
        out[d] = cos(kPxTwoPi * (c_noise * w[d] + b[d]));
    }
}

kernel void px_add_bcast_vec_kernel(
    device const float* base [[buffer(0)]],
    device const float* vec [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant PxRowsDParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.rows) * uint64_t(p.D);
    uint64_t idx = uint64_t(gid);
    if (idx < total) {
        out[idx] = base[idx] + vec[idx % uint64_t(p.D)];
    }
}

kernel void px_add_bcast_batch_f32_kernel(
    device const float* base [[buffer(0)]],
    device float* inout [[buffer(1)]],
    constant PxBcastBatchParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t stride = uint64_t(p.N_rows) * uint64_t(p.D);
    uint64_t total = uint64_t(p.B_samp) * stride;
    uint64_t idx = uint64_t(gid);
    if (idx < total) {
        inout[idx] += base[idx % stride];
    }
}

kernel void px_scale_f32_kernel(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant PxScaleParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx = uint64_t(gid);
    if (idx < p.total) {
        float inv = 1.0f / sqrt(p.sigma_data * p.sigma_data + p.t_hat * p.t_hat);
        out[idx] = in[idx] * inv;
    }
}

kernel void px_edm_denoise_out_kernel(
    device const float* x_noisy [[buffer(0)]],
    device const float* r_update [[buffer(1)]],
    device float* x_denoised [[buffer(2)]],
    constant PxScaleParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx = uint64_t(gid);
    if (idx < p.total) {
        float s_ratio = p.t_hat / p.sigma_data;
        float denom = 1.0f + s_ratio * s_ratio;
        float c_skip = 1.0f / denom;
        float c_out = p.t_hat / sqrt(denom);
        x_denoised[idx] = c_skip * x_noisy[idx] + c_out * r_update[idx];
    }
}

// ============================================================================
// Register-Resident 1-Simdgroup Online-Softmax AttentionPairBias (Fused Gate)
// ============================================================================

// Direct windowed atom attention on flat Q, K, V [B_samp, N_atom, H*hd] + G [B_samp, N_atom, H*hd].
// Launch: grid = (B_samp * N_atom, H, 1), tg = (32, 1, 1).
kernel void px_attn_windowed_gated_f32_kernel(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device const float* G [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    device const float* mask_k [[buffer(5)]],
    device float* O [[buffer(6)]],
    constant PxAttnWinParams& p [[buffer(7)]],
    uint2 gid_tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    int32_t q_global = int32_t(gid_tg.x);
    int32_t h = int32_t(gid_tg.y);
    int32_t bs = q_global / p.N_atom;
    if (bs >= p.B_samp || h >= p.H) return;
    int32_t q_atom = q_global - bs * p.N_atom;
    int32_t k_win = q_atom / 32;
    int32_t w = q_atom - k_win * 32;
    int32_t D = p.H * p.hd;
    int32_t n_chunks = (p.hd + 31) / 32;
    float scale = 1.0f / sqrt(float(p.hd));

    device const float* q_vec = Q + uint64_t(q_global) * uint64_t(D) + uint64_t(h * p.hd);
    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int32_t c = 0; c < n_chunks; ++c) {
        int32_t d = c * 32 + int32_t(lane);
        if (d < p.hd) q_reg[c] = q_vec[d];
    }

    uint64_t kv_base = uint64_t(bs) * uint64_t(p.N_atom) * uint64_t(D) + uint64_t(h * p.hd);
    device const float* bias_row = bias + ((uint64_t(k_win) * 32u + uint64_t(w)) * 128u) * uint64_t(p.H) + uint64_t(h);
    device const float* mask_row = mask_k + uint64_t(k_win) * 128u;
    int32_t k_start = k_win * 32 - 48;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    for (int32_t kj = 0; kj < 128; ++kj) {
        int32_t k_atom = k_start + kj;
        bool k_valid = (k_atom >= 0 && k_atom < p.N_atom);
        float dot_val = 0.0f;
        if (k_valid) {
            device const float* k_vec = K + kv_base + uint64_t(k_atom) * uint64_t(D);
            for (int32_t c = 0; c < n_chunks; ++c) {
                int32_t d = c * 32 + int32_t(lane);
                if (d < p.hd) dot_val += q_reg[c] * k_vec[d];
            }
        }
        float score = simd_sum(dot_val) * scale
                    + bias_row[uint64_t(kj) * uint64_t(p.H)]
                    + (1.0f - mask_row[kj]) * (-p.inf_val);
        float m_new = max(m_max, score);
        float alpha = (kj == 0) ? 0.0f : exp(m_max - m_new);
        float pv = exp(score - m_new);
        l_sum = l_sum * alpha + pv;
        m_max = m_new;

        if (k_valid) {
            device const float* v_vec = V + kv_base + uint64_t(k_atom) * uint64_t(D);
            for (int32_t c = 0; c < n_chunks; ++c) {
                int32_t d = c * 32 + int32_t(lane);
                if (d < p.hd) acc_reg[c] = acc_reg[c] * alpha + pv * v_vec[d];
            }
        } else {
            for (int32_t c = 0; c < n_chunks; ++c) acc_reg[c] *= alpha;
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device const float* g_vec = G + uint64_t(q_global) * uint64_t(D) + uint64_t(h * p.hd);
    device float* o_vec = O + uint64_t(q_global) * uint64_t(D) + uint64_t(h * p.hd);
    for (int32_t c = 0; c < n_chunks; ++c) {
        int32_t d = c * 32 + int32_t(lane);
        if (d < p.hd) {
            float g = 1.0f / (1.0f + exp(-g_vec[d]));
            o_vec[d] = (acc_reg[c] * inv_l) * g;
        }
    }
}

// Global token AttentionPairBias on flat Q, K, V, G [B_samp, N_tok, H*hd] + bias [N_tok, N_tok, H].
// Launch: grid = (B_samp * N_tok, H, 1), tg = (32, 1, 1).
kernel void px_attn_global_gated_f32_kernel(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device const float* G [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    device float* O [[buffer(5)]],
    constant PxAttnGlobParams& p [[buffer(6)]],
    uint2 gid_tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    int32_t q_global = int32_t(gid_tg.x);
    int32_t h = int32_t(gid_tg.y);
    int32_t bs = q_global / p.N_tok;
    if (bs >= p.B_samp || h >= p.H) return;
    int32_t q_tok = q_global - bs * p.N_tok;
    int32_t D = p.H * p.hd;
    int32_t n_chunks = (p.hd + 31) / 32;
    float scale = 1.0f / sqrt(float(p.hd));

    device const float* q_vec = Q + uint64_t(q_global) * uint64_t(D) + uint64_t(h * p.hd);
    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int32_t c = 0; c < n_chunks; ++c) {
        int32_t d = c * 32 + int32_t(lane);
        if (d < p.hd) q_reg[c] = q_vec[d];
    }

    uint64_t kv_base = uint64_t(bs) * uint64_t(p.N_tok) * uint64_t(D) + uint64_t(h * p.hd);
    device const float* bias_row = bias + (uint64_t(q_tok) * uint64_t(p.N_tok)) * uint64_t(p.H) + uint64_t(h);

    float m_max = -1e30f;
    float l_sum = 0.0f;
    for (int32_t kj = 0; kj < p.N_tok; ++kj) {
        device const float* k_vec = K + kv_base + uint64_t(kj) * uint64_t(D);
        float dot_val = 0.0f;
        for (int32_t c = 0; c < n_chunks; ++c) {
            int32_t d = c * 32 + int32_t(lane);
            if (d < p.hd) dot_val += q_reg[c] * k_vec[d];
        }
        float score = simd_sum(dot_val) * scale + bias_row[uint64_t(kj) * uint64_t(p.H)];
        float m_new = max(m_max, score);
        float alpha = (kj == 0) ? 0.0f : exp(m_max - m_new);
        float pv = exp(score - m_new);
        l_sum = l_sum * alpha + pv;
        m_max = m_new;

        device const float* v_vec = V + kv_base + uint64_t(kj) * uint64_t(D);
        for (int32_t c = 0; c < n_chunks; ++c) {
            int32_t d = c * 32 + int32_t(lane);
            if (d < p.hd) acc_reg[c] = acc_reg[c] * alpha + pv * v_vec[d];
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device const float* g_vec = G + uint64_t(q_global) * uint64_t(D) + uint64_t(h * p.hd);
    device float* o_vec = O + uint64_t(q_global) * uint64_t(D) + uint64_t(h * p.hd);
    for (int32_t c = 0; c < n_chunks; ++c) {
        int32_t d = c * 32 + int32_t(lane);
        if (d < p.hd) {
            float g = 1.0f / (1.0f + exp(-g_vec[d]));
            o_vec[d] = (acc_reg[c] * inv_l) * g;
        }
    }
}

// ============================================================================
// GPU Philox4x32-10 RNG & EDM Sampler Kernels
// (Philox4x32-10 & Box-Muller consolidated into csrc/metal/common/common_math.metal)
// ============================================================================

kernel void px_init_noise_kernel(
    device float* x_cur [[buffer(0)]],
    constant PxRngStepParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx4 = uint64_t(gid);
    uint64_t base = idx4 * 4u;
    if (base >= p.total) return;
    uint2 key = uint2(uint32_t(p.seed), uint32_t(p.seed >> 32));
    uint4 ctr = uint4(uint32_t(idx4), uint32_t(idx4 >> 32), p.stream_id, 0x1111u);
    uint4 rnd = vprot_philox4x32_10(ctr, key);
    float2 g0 = vprot_box_muller(rnd.x, rnd.y);
    float2 g1 = vprot_box_muller(rnd.z, rnd.w);
    if (base + 0u < p.total) x_cur[base + 0u] = p.scale * g0.x;
    if (base + 1u < p.total) x_cur[base + 1u] = p.scale * g0.y;
    if (base + 2u < p.total) x_cur[base + 2u] = p.scale * g1.x;
    if (base + 3u < p.total) x_cur[base + 3u] = p.scale * g1.y;
}

kernel void px_add_noise_step_kernel(
    device const float* x_cur [[buffer(0)]],
    device float* x_noisy [[buffer(1)]],
    constant PxRngStepParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx4 = uint64_t(gid);
    uint64_t base = idx4 * 4u;
    if (base >= p.total) return;
    uint2 key = uint2(uint32_t(p.seed), uint32_t(p.seed >> 32));
    uint4 ctr = uint4(uint32_t(idx4), uint32_t(idx4 >> 32), p.stream_id, 0x2222u);
    uint4 rnd = vprot_philox4x32_10(ctr, key);
    float2 g0 = vprot_box_muller(rnd.x, rnd.y);
    float2 g1 = vprot_box_muller(rnd.z, rnd.w);
    if (base + 0u < p.total) x_noisy[base + 0u] = x_cur[base + 0u] + p.scale * g0.x;
    if (base + 1u < p.total) x_noisy[base + 1u] = x_cur[base + 1u] + p.scale * g0.y;
    if (base + 2u < p.total) x_noisy[base + 2u] = x_cur[base + 2u] + p.scale * g1.x;
    if (base + 3u < p.total) x_noisy[base + 3u] = x_cur[base + 3u] + p.scale * g1.y;
}

// Per-sample centre_random_augmentation: 1 threadgroup (256 threads) per sample b.
kernel void px_centre_random_aug_kernel(
    device float* x [[buffer(0)]],
    constant PxAugParams& p [[buffer(1)]],
    uint b_u [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
    int32_t b = int32_t(b_u);
    if (b >= p.B_samp) return;
    device float* xb = x + uint64_t(b) * uint64_t(p.N_atom) * 3u;

    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
    for (int32_t a = int32_t(tid); a < p.N_atom; a += int32_t(tg_size)) {
        sx += xb[a * 3 + 0];
        sy += xb[a * 3 + 1];
        sz += xb[a * 3 + 2];
    }
    sx = simd_sum(sx);
    sy = simd_sum(sy);
    sz = simd_sum(sz);

    threadgroup float smx[8];
    threadgroup float smy[8];
    threadgroup float smz[8];
    uint n_simd = tg_size >> 5;
    if (simd_lane == 0u) {
        smx[simd_id] = sx;
        smy[simd_id] = sy;
        smz[simd_id] = sz;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float s_mean[3];
    threadgroup float s_R[9];
    threadgroup float s_t[3];
    if (tid == 0u) {
        float mx = 0.0f, my = 0.0f, mz = 0.0f;
        for (uint w = 0u; w < n_simd; ++w) {
            mx += smx[w];
            my += smy[w];
            mz += smz[w];
        }
        float inv = 1.0f / float(p.N_atom);
        s_mean[0] = mx * inv;
        s_mean[1] = my * inv;
        s_mean[2] = mz * inv;

        uint2 key = uint2(uint32_t(p.seed), uint32_t(p.seed >> 32));
        uint4 r0 = vprot_philox4x32_10(uint4(uint32_t(b), p.step_id, 0u, 0x3333u), key);
        uint4 r1 = vprot_philox4x32_10(uint4(uint32_t(b), p.step_id, 1u, 0x3333u), key);
        constexpr float kU = 2.3283064365386963e-10f;
        float u1 = (float(r0.x) + 0.5f) * kU;
        float u2 = (float(r0.y) + 0.5f) * kU * kPxTwoPi;
        float u3 = (float(r0.z) + 0.5f) * kU * kPxTwoPi;
        float sq1 = sqrt(max(1.0f - u1, 0.0f));
        float sq2 = sqrt(max(u1, 0.0f));
        float qw = sq1 * sin(u2);
        float qx = sq1 * cos(u2);
        float qy = sq2 * sin(u3);
        float qz = sq2 * cos(u3);
        s_R[0] = 1.0f - 2.0f * (qy * qy + qz * qz);
        s_R[1] = 2.0f * (qx * qy - qz * qw);
        s_R[2] = 2.0f * (qx * qz + qy * qw);
        s_R[3] = 2.0f * (qx * qy + qz * qw);
        s_R[4] = 1.0f - 2.0f * (qx * qx + qz * qz);
        s_R[5] = 2.0f * (qy * qz - qx * qw);
        s_R[6] = 2.0f * (qx * qz - qy * qw);
        s_R[7] = 2.0f * (qy * qz + qx * qw);
        s_R[8] = 1.0f - 2.0f * (qx * qx + qy * qy);

        float2 t01 = vprot_box_muller(r1.x, r1.y);
        float2 t23 = vprot_box_muller(r1.z, r1.w);
        s_t[0] = t01.x;
        s_t[1] = t01.y;
        s_t[2] = t23.x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mx = s_mean[0], my = s_mean[1], mz = s_mean[2];
    float r00 = s_R[0], r01 = s_R[1], r02 = s_R[2];
    float r10 = s_R[3], r11 = s_R[4], r12 = s_R[5];
    float r20 = s_R[6], r21 = s_R[7], r22 = s_R[8];
    float tx = s_t[0], ty = s_t[1], tz = s_t[2];
    for (int32_t a = int32_t(tid); a < p.N_atom; a += int32_t(tg_size)) {
        float px = xb[a * 3 + 0] - mx;
        float py = xb[a * 3 + 1] - my;
        float pz = xb[a * 3 + 2] - mz;
        xb[a * 3 + 0] = r00 * px + r01 * py + r02 * pz + tx;
        xb[a * 3 + 1] = r10 * px + r11 * py + r12 * pz + ty;
        xb[a * 3 + 2] = r20 * px + r21 * py + r22 * pz + tz;
    }
}

kernel void px_edm_euler_step_kernel(
    device const float* x_noisy [[buffer(0)]],
    device const float* x_denoised [[buffer(1)]],
    device float* x_cur [[buffer(2)]],
    constant PxEulerParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx = uint64_t(gid);
    if (idx < p.total) {
        float xn = x_noisy[idx];
        x_cur[idx] = xn + p.coeff * (xn - x_denoised[idx]);
    }
}
