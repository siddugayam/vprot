#pragma once

#include "boltz_ops.cuh"
#include "pxdesign_weights.cuh"

#include <cmath>
#include <cstdint>

namespace vprot {
namespace pxdesign {

namespace bg = vprot::boltzgen;

static constexpr float kPxLnEps = 1e-5f;
static constexpr float kPxLocalInf = 1e10f;

// ============================================================================
// Protenix Elementwise & Embedding Kernels (Zero atomicAdd, Deterministic)
// ============================================================================

__global__ inline void swiglu_pair_f32_kernel(const float* __restrict__ A,
                                              const float* __restrict__ B,
                                              float* __restrict__ Out,
                                              size_t total) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        float a = A[idx];
        float silu_a = a / (1.0f + expf(-a));
        Out[idx] = silu_a * B[idx];
    }
}

__global__ inline void swiglu_pair_to_bf16_kernel(const float* __restrict__ A,
                                                  const float* __restrict__ B,
                                                  __nv_bfloat16* __restrict__ Out,
                                                  size_t total) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        float a = A[idx];
        float silu_a = a / (1.0f + expf(-a));
        Out[idx] = __float2bfloat16_rn(silu_a * B[idx]);
    }
}

__global__ inline void arcsinh_f32_kernel(const float* __restrict__ x, float* __restrict__ y, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) y[idx] = asinhf(x[idx]);
}

__global__ inline void mul_row_mask_f32_kernel(float* __restrict__ X, const float* __restrict__ mask,
                                               int rows, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * D;
    if (idx < total) {
        int r = static_cast<int>(idx / D);
        X[idx] *= mask[r];
    }
}

__global__ inline void relu_f32_kernel(const float* __restrict__ x, float* __restrict__ y, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = x[idx];
        y[idx] = v > 0.0f ? v : 0.0f;
    }
}

__global__ inline void concat2_f32_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                          float* __restrict__ Out, int rows, int Da, int Db) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int D = Da + Db;
    size_t total = static_cast<size_t>(rows) * D;
    if (idx >= total) return;
    int c = static_cast<int>(idx % D);
    int r = static_cast<int>(idx / D);
    Out[idx] = (c < Da) ? A[static_cast<size_t>(r) * Da + c]
                        : B[static_cast<size_t>(r) * Db + (c - Da)];
}

__global__ inline void px_embed_cond_templ_kernel(const int32_t* __restrict__ templ,
                                                  const int32_t* __restrict__ mask,
                                                  const float* __restrict__ table,
                                                  float* __restrict__ z_out,
                                                  int NN, int c_z) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(NN) * c_z;
    if (idx >= total) return;
    int c = static_cast<int>(idx % c_z);
    int ij = static_cast<int>(idx / c_z);
    int bin = (mask[ij] != 0) ? (1 + templ[ij]) : 0;
    if (bin < 0) bin = 0;
    if (bin > 64) bin = 64;
    z_out[idx] = table[static_cast<size_t>(bin) * c_z + c];
}

// Exact AF3 / Protenix RelativePositionEncoding (r_max=32, s_max=2 -> 139-dim one-hot)
__global__ inline void px_relpe_features_kernel(
    const int32_t* __restrict__ asym_id,
    const int32_t* __restrict__ residue_index,
    const int32_t* __restrict__ entity_id,
    const int32_t* __restrict__ sym_id,
    const int32_t* __restrict__ token_index,
    float* __restrict__ feat_out, // [N, N, 139]
    int N, int r_max, int s_max) {
    size_t pair = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t NN = static_cast<size_t>(N) * N;
    if (pair >= NN) return;
    int i = static_cast<int>(pair / N);
    int j = static_cast<int>(pair % N);
    int dim = 4 * r_max + 2 * s_max + 7; // 139
    float* out = feat_out + pair * dim;
    for (int k = 0; k < dim; ++k) out[k] = 0.0f;

    int same_chain = (asym_id[i] == asym_id[j]) ? 1 : 0;
    int same_res = (residue_index[i] == residue_index[j]) ? 1 : 0;
    int same_ent = (entity_id[i] == entity_id[j]) ? 1 : 0;

    int d_res = 2 * r_max + 1;
    if (same_chain) {
        int v = residue_index[i] - residue_index[j] + r_max;
        if (v < 0) v = 0;
        if (v > 2 * r_max) v = 2 * r_max;
        d_res = v;
    }
    int n_pos = 2 * (r_max + 1); // 66
    out[d_res] = 1.0f;

    int d_tok = 2 * r_max + 1;
    if (same_chain && same_res) {
        int v = token_index[i] - token_index[j] + r_max;
        if (v < 0) v = 0;
        if (v > 2 * r_max) v = 2 * r_max;
        d_tok = v;
    }
    out[n_pos + d_tok] = 1.0f;

    out[2 * n_pos] = static_cast<float>(same_ent);

    int d_chain = 2 * s_max + 1;
    if (same_ent) {
        int v = sym_id[i] - sym_id[j] + s_max;
        if (v < 0) v = 0;
        if (v > 2 * s_max) v = 2 * s_max;
        d_chain = v;
    }
    out[2 * n_pos + 1 + d_chain] = 1.0f;
}

// Protenix AtomAttentionEncoder pair init matching transformer.py:813-859 & 875-911
// EXACT: d_lm = ref_pos[q] - ref_pos[k] (padded with 0 for out-of-range atoms!),
//        v_lm = (ref_space_uid[q] == ref_space_uid[k]) (padded with 0!),
//        p_lm = (W_d(d_lm) * v_lm) * mask_trunked + W_invd(1/(1+||d_lm||^2)) * v_lm + W_v(v_lm)
//             + z2p[tok_q, tok_k] (if has_coords, padded atom_to_token_idx=0)
//             + cl[q] + cm[k] (0 if out-of-range)
__global__ inline void px_atom_pair_init_kernel(
    const float* __restrict__ ref_pos,         // [N_atom, 3]
    const int32_t* __restrict__ ref_space_uid, // [N_atom]
    const int32_t* __restrict__ atom_to_tok,   // [N_atom]
    const float* __restrict__ w_d,             // [16, 3]
    const float* __restrict__ w_invd,          // [16, 1]
    const float* __restrict__ w_v,             // [16, 1]
    const float* __restrict__ z2p,             // [N_token, N_token, 16] or nullptr
    const float* __restrict__ cl_proj,         // [N_atom, 16]
    const float* __restrict__ cm_proj,         // [N_atom, 16]
    float* __restrict__ p_out,                 // [K_win, 32, 128, 16]
    float* __restrict__ mask_k_out,            // [K_win, 128] (1.0 if valid key in [0, N_atom), else 0.0)
    int K_win, int N_atom, int N_token, int c_ap) {
    size_t pair_idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total_pairs = static_cast<size_t>(K_win) * 32 * 128;
    if (pair_idx >= total_pairs) return;

    int j = static_cast<int>(pair_idx % 128);
    size_t tmp = pair_idx / 128;
    int w = static_cast<int>(tmp % 32);
    int k = static_cast<int>(tmp / 32);

    int q_idx = k * 32 + w;
    int k_idx = k * 32 - 48 + j;

    bool q_valid = (q_idx >= 0 && q_idx < N_atom);
    bool k_valid = (k_idx >= 0 && k_idx < N_atom);
    if (w == 0 && mask_k_out) {
        mask_k_out[static_cast<size_t>(k) * 128 + j] = k_valid ? 1.0f : 0.0f;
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

    int uid_q = q_valid ? ref_space_uid[q_idx] : 0;
    int uid_k = k_valid ? ref_space_uid[k_idx] : 0;
    float v_lm = (uid_q == uid_k) ? 1.0f : 0.0f;
    float mask_trunked = (q_valid && k_valid) ? 1.0f : 0.0f;

    // Protenix pad_at_dim pads atom_to_token_idx with 0!
    const float* zrow = nullptr;
    if (z2p) {
        int tq = q_valid ? atom_to_tok[q_idx] : 0;
        int tk = k_valid ? atom_to_tok[k_idx] : 0;
        if (tq >= 0 && tq < N_token && tk >= 0 && tk < N_token) {
            zrow = z2p + (static_cast<size_t>(tq) * N_token + tk) * c_ap;
        }
    }

    const float* clq = q_valid ? (cl_proj + static_cast<size_t>(q_idx) * c_ap) : nullptr;
    const float* cmk = k_valid ? (cm_proj + static_cast<size_t>(k_idx) * c_ap) : nullptr;
    float* pout = p_out + pair_idx * c_ap;

    for (int c = 0; c < c_ap; ++c) {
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

// Exact deterministic mean pooling (sum / cnt, NO +1e-6) matching Protenix scatter(..., reduce="mean")
__global__ inline void px_atom_to_tok_mean_pool_kernel(
    const float* __restrict__ x_atom,     // [B_samp, N_atom, D]
    const int32_t* __restrict__ tok_off,  // [N_token + 1]
    const int32_t* __restrict__ tok_idx,  // [N_atom]
    float* __restrict__ x_tok,            // [B_samp, N_token, D]
    int B_samp, int N_atom, int N_token, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B_samp) * N_token * D;
    if (idx >= total) return;
    int d = static_cast<int>(idx % D);
    size_t tmp = idx / D;
    int t = static_cast<int>(tmp % N_token);
    int bs = static_cast<int>(tmp / N_token);
    int beg = tok_off[t];
    int end = tok_off[t + 1];
    int cnt = end - beg;
    if (cnt <= 0) {
        x_tok[idx] = 0.0f;
        return;
    }
    float sum = 0.0f;
    size_t base_b = static_cast<size_t>(bs) * N_atom;
    for (int p = beg; p < end; ++p) {
        int a = tok_idx[p];
        float v = x_atom[(base_b + static_cast<size_t>(a)) * D + d];
        sum += (v > 0.0f) ? v : 0.0f; // fused F.relu(linear_no_bias_q(q_l))
    }
    x_tok[idx] = sum / static_cast<float>(cnt);
}

__global__ inline void px_broadcast_tok_to_atom_kernel(
    const float* __restrict__ x_tok,        // [B_samp, N_token, D]
    const int32_t* __restrict__ atom_to_tok,// [N_atom]
    float* __restrict__ x_atom,             // [B_samp, N_atom, D]
    int B_samp, int N_atom, int N_token, int D, bool accumulate) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B_samp) * N_atom * D;
    if (idx >= total) return;
    int d = static_cast<int>(idx % D);
    size_t tmp = idx / D;
    int a = static_cast<int>(tmp % N_atom);
    int bs = static_cast<int>(tmp / N_atom);
    int t = atom_to_tok[a];
    float v = (t >= 0 && t < N_token) ? x_tok[(static_cast<size_t>(bs) * N_token + t) * D + d] : 0.0f;
    if (accumulate) x_atom[idx] += v;
    else x_atom[idx] = v;
}

// Pad/unpad [B_samp, N_atom, D] <-> [B_samp, M_pad, D] where M_pad = ceil(N_atom/32)*32
__global__ inline void px_pad_rows_f32_kernel(const float* __restrict__ src, float* __restrict__ dst,
                                              int B_samp, int N_src, int N_dst, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B_samp) * N_dst * D;
    if (idx >= total) return;
    int d = static_cast<int>(idx % D);
    size_t tmp = idx / D;
    int r = static_cast<int>(tmp % N_dst);
    int bs = static_cast<int>(tmp / N_dst);
    dst[idx] = (r < N_src) ? src[(static_cast<size_t>(bs) * N_src + r) * D + d] : 0.0f;
}

__global__ inline void px_pad_rows_bf16_kernel(const __nv_bfloat16* __restrict__ src,
                                               __nv_bfloat16* __restrict__ dst,
                                               int B_samp, int N_src, int N_dst, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B_samp) * N_dst * D;
    if (idx >= total) return;
    int d = static_cast<int>(idx % D);
    size_t tmp = idx / D;
    int r = static_cast<int>(tmp % N_dst);
    int bs = static_cast<int>(tmp / N_dst);
    dst[idx] = (r < N_src) ? src[(static_cast<size_t>(bs) * N_src + r) * D + d]
                           : __float2bfloat16_rn(0.0f);
}

__global__ inline void px_unpad_rows_f32_kernel(const float* __restrict__ src, float* __restrict__ dst,
                                                int B_samp, int N_src, int N_dst, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B_samp) * N_dst * D;
    if (idx >= total) return;
    int d = static_cast<int>(idx % D);
    size_t tmp = idx / D;
    int r = static_cast<int>(tmp % N_dst);
    int bs = static_cast<int>(tmp / N_dst);
    dst[idx] = src[(static_cast<size_t>(bs) * N_src + r) * D + d];
}

__global__ inline void px_unpad_rows_bf16_kernel(const __nv_bfloat16* __restrict__ src,
                                                 __nv_bfloat16* __restrict__ dst,
                                                 int B_samp, int N_src, int N_dst, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B_samp) * N_dst * D;
    if (idx >= total) return;
    int d = static_cast<int>(idx % D);
    size_t tmp = idx / D;
    int r = static_cast<int>(tmp % N_dst);
    int bs = static_cast<int>(tmp / N_dst);
    dst[idx] = src[(static_cast<size_t>(bs) * N_src + r) * D + d];
}

// Gather windowed keys [B_samp, K_win, 128, D] from [B_samp, N_atom, D] (src = k*32 - 48 + j)
__global__ inline void px_gather_atom_keys_f32_kernel(const float* __restrict__ src_arr,
                                                      float* __restrict__ dst_arr,
                                                      int B_samp, int K_win, int N_atom, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B_samp) * K_win * 128 * D;
    if (idx >= total) return;
    int d = static_cast<int>(idx % D);
    size_t tmp = idx / D;
    int j = static_cast<int>(tmp % 128);
    tmp /= 128;
    int k = static_cast<int>(tmp % K_win);
    int bs = static_cast<int>(tmp / K_win);
    int src = k * 32 - 48 + j;
    dst_arr[idx] = (src >= 0 && src < N_atom)
        ? src_arr[(static_cast<size_t>(bs) * N_atom + src) * D + d]
        : 0.0f;
}

__global__ inline void px_fourier_embed_kernel(const float* __restrict__ d_t_hat,
                                               float sigma_data,
                                               const float* __restrict__ w,
                                               const float* __restrict__ b,
                                               float* __restrict__ out, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < D) {
        constexpr float kTwoPi = 6.28318530717958647692f;
        float c_noise = 0.25f * logf(d_t_hat[0] / sigma_data);
        out[d] = cosf(kTwoPi * (c_noise * w[d] + b[d]));
    }
}

__global__ inline void px_add_bcast_vec_kernel(const float* __restrict__ base,
                                               const float* __restrict__ vec,
                                               float* __restrict__ out,
                                               int rows, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * D;
    if (idx < total) out[idx] = base[idx] + vec[idx % D];
}

__global__ inline void px_scale_f32_kernel(const float* __restrict__ in, float* __restrict__ out,
                                           const float* __restrict__ d_t_hat, float sigma_data,
                                           size_t total) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        float t = d_t_hat[0];
        float inv = rsqrtf(sigma_data * sigma_data + t * t);
        out[idx] = in[idx] * inv;
    }
}

__global__ inline void px_edm_denoise_out_kernel(const float* __restrict__ x_noisy,
                                                 const float* __restrict__ r_update,
                                                 float* __restrict__ x_denoised,
                                                 const float* __restrict__ d_t_hat,
                                                 float sigma_data, size_t total) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        float t = d_t_hat[0];
        float s_ratio = t / sigma_data;
        float denom = 1.0f + s_ratio * s_ratio;
        float c_skip = 1.0f / denom;
        float c_out = t * rsqrtf(denom);
        x_denoised[idx] = c_skip * x_noisy[idx] + c_out * r_update[idx];
    }
}

// ============================================================================
// Precomputed Step-Invariant Conditioning for Atom Encoder/Decoder Blocks
// ============================================================================
struct PxPrecomputedAtomBlockCond {
    const float* a_scale = nullptr;   // [N_atom, 128]
    const float* a_bias = nullptr;    // [N_atom, 128]
    const float* kv_scale = nullptr;  // [N_atom, 128]
    const float* kv_bias = nullptr;   // [N_atom, 128]
    const float* attn_gate = nullptr; // [N_atom, 128]
    const float* tr_scale = nullptr;  // [N_atom, 128]
    const float* tr_bias = nullptr;   // [N_atom, 128]
    const float* tr_gate = nullptr;   // [N_atom, 128]
};

// ============================================================================
// Protenix Building Block Runners (Dual-Mode: Exact FP32 & Fast BF16/FP16 TC)
// ============================================================================

inline void run_px_transition_f32(cublasHandle_t cublas, cudaStream_t stream,
                                  const float* X, const PxTransitionWeights& w, float* Y,
                                  int rows, int C, int mult, DeviceArena& scratch,
                                  float beta_out = 1.0f) {
    ArenaScope sc(scratch);
    int H = C * mult;
    float* x_ln = scratch.alloc<float>(static_cast<size_t>(rows) * C);
    float* a = scratch.alloc<float>(static_cast<size_t>(rows) * H);
    float* b = scratch.alloc<float>(static_cast<size_t>(rows) * H);
    float* mid = scratch.alloc<float>(static_cast<size_t>(rows) * H);

    bg::launch_layernorm_f32(X, w.ln_w, w.ln_b, x_ln, rows, C, stream, kPxLnEps);
    bg::linear_f32(cublas, stream, x_ln, w.a_w, nullptr, a, rows, H, C);
    bg::linear_f32(cublas, stream, x_ln, w.b_w, nullptr, b, rows, H, C);
    size_t tot = static_cast<size_t>(rows) * H;
    swiglu_pair_f32_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(a, b, mid, tot);
    bg::linear_f32(cublas, stream, mid, w.out_w, nullptr, Y, rows, C, H, beta_out);
}

inline void run_px_transition_bf16(cublasHandle_t cublas, cudaStream_t stream,
                                   const float* X, const PxTransitionWeights& w, const BF16Shadow& sh,
                                   float* Y, int rows, int C, int mult, DeviceArena& scratch,
                                   float beta_out = 1.0f) {
    ArenaScope sc(scratch);
    int H = C * mult;
    __nv_bfloat16* x_ln = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(rows) * C);
    float* a = scratch.alloc<float>(static_cast<size_t>(rows) * H);
    float* b = scratch.alloc<float>(static_cast<size_t>(rows) * H);
    __nv_bfloat16* mid = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(rows) * H);

    launch_layernorm_to_bf16(X, w.ln_w, w.ln_b, x_ln, rows, C, kPxLnEps, stream);
    linear_bf16_f32out(cublas, stream, x_ln, sh.map(w.a_w), nullptr, a, rows, H, C);
    linear_bf16_f32out(cublas, stream, x_ln, sh.map(w.b_w), nullptr, b, rows, H, C);
    size_t tot = static_cast<size_t>(rows) * H;
    swiglu_pair_to_bf16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(a, b, mid, tot);
    linear_bf16_f32out(cublas, stream, mid, sh.map(w.out_w), nullptr, Y, rows, C, H, beta_out);
}

inline void run_px_adaln_f32(cublasHandle_t cublas, cudaStream_t stream,
                             const float* a, const float* s,
                             const PxAdaLNWeights& w, float* out,
                             int rows, int c_a, int c_s, DeviceArena& scratch,
                             int cond_rows = 0,
                             const float* pre_scale = nullptr,
                             const float* pre_bias = nullptr) {
    ArenaScope sc(scratch);
    int s_rows = (cond_rows > 0) ? cond_rows : rows;
    float* a_norm = scratch.alloc<float>(static_cast<size_t>(rows) * c_a);
    bg::launch_layernorm_f32(a, nullptr, nullptr, a_norm, rows, c_a, stream, kPxLnEps);

    const float* s_scale = pre_scale;
    const float* s_bias = pre_bias;
    if (!s_scale || !s_bias) {
        float* s_norm = scratch.alloc<float>(static_cast<size_t>(s_rows) * c_s);
        float* sc_buf = scratch.alloc<float>(static_cast<size_t>(s_rows) * c_a);
        float* bi_buf = scratch.alloc<float>(static_cast<size_t>(s_rows) * c_a);
        bg::launch_layernorm_f32(s, w.ln_s_w, nullptr, s_norm, s_rows, c_s, stream, kPxLnEps);
        bg::linear_f32(cublas, stream, s_norm, w.lin_s_w, w.lin_s_b, sc_buf, s_rows, c_a, c_s);
        bg::linear_f32(cublas, stream, s_norm, w.lin_nb_s_w, nullptr, bi_buf, s_rows, c_a, c_s);
        s_scale = sc_buf;
        s_bias = bi_buf;
    }

    size_t total = static_cast<size_t>(rows) * c_a;
    size_t cstride = (s_rows < rows) ? (static_cast<size_t>(s_rows) * c_a) : 0;
    bg::adaln_combine_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        a_norm, s_scale, s_bias, out, total, cstride);
}

inline void run_px_adaln_bf16(cublasHandle_t cublas, cudaStream_t stream,
                              const float* a, const float* s,
                              const PxAdaLNWeights& w, const BF16Shadow& sh,
                              __nv_bfloat16* out_bf16,
                              int rows, int c_a, int c_s, DeviceArena& scratch,
                              int cond_rows = 0,
                              const float* pre_scale = nullptr,
                              const float* pre_bias = nullptr) {
    int s_rows = (cond_rows > 0) ? cond_rows : rows;
    if (pre_scale && pre_bias) {
        launch_layernorm_adaln_to_bf16(a, pre_scale, pre_bias, out_bf16, rows, c_a, s_rows, kPxLnEps, stream);
        return;
    }
    ArenaScope sc(scratch);
    __nv_bfloat16* s_norm = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(s_rows) * c_s);
    float* s_scale = scratch.alloc<float>(static_cast<size_t>(s_rows) * c_a);
    float* s_bias = scratch.alloc<float>(static_cast<size_t>(s_rows) * c_a);
    launch_layernorm_to_bf16(s, w.ln_s_w, nullptr, s_norm, s_rows, c_s, kPxLnEps, stream);
    linear_bf16_f32out(cublas, stream, s_norm, sh.map(w.lin_s_w), w.lin_s_b, s_scale, s_rows, c_a, c_s);
    linear_bf16_f32out(cublas, stream, s_norm, sh.map(w.lin_nb_s_w), nullptr, s_bias, s_rows, c_a, c_s);
    launch_layernorm_adaln_to_bf16(a, s_scale, s_bias, out_bf16, rows, c_a, s_rows, kPxLnEps, stream);
}

inline void run_px_adaln_f16(cublasHandle_t cublas, cudaStream_t stream,
                             const float* a, const float* s,
                             const PxAdaLNWeights& w, const BF16Shadow& sh,
                             __half* out_f16,
                             int rows, int c_a, int c_s, DeviceArena& scratch,
                             int cond_rows = 0,
                             const float* pre_scale = nullptr,
                             const float* pre_bias = nullptr) {
    int s_rows = (cond_rows > 0) ? cond_rows : rows;
    if (pre_scale && pre_bias) {
        launch_layernorm_adaln_to_f16(a, pre_scale, pre_bias, out_f16, rows, c_a, s_rows, kPxLnEps, stream);
        return;
    }
    ArenaScope sc(scratch);
    __nv_bfloat16* s_norm = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(s_rows) * c_s);
    float* s_scale = scratch.alloc<float>(static_cast<size_t>(s_rows) * c_a);
    float* s_bias = scratch.alloc<float>(static_cast<size_t>(s_rows) * c_a);
    launch_layernorm_to_bf16(s, w.ln_s_w, nullptr, s_norm, s_rows, c_s, kPxLnEps, stream);
    linear_bf16_f32out(cublas, stream, s_norm, sh.map(w.lin_s_w), w.lin_s_b, s_scale, s_rows, c_a, c_s);
    linear_bf16_f32out(cublas, stream, s_norm, sh.map(w.lin_nb_s_w), nullptr, s_bias, s_rows, c_a, c_s);
    launch_layernorm_adaln_to_f16(a, s_scale, s_bias, out_f16, rows, c_a, s_rows, kPxLnEps, stream);
}

inline void run_px_cond_transition_f32(
    cublasHandle_t cublas, cudaStream_t stream,
    float* a, const float* s,
    const PxCondTransitionWeights& w,
    int rows, int c_a, int c_s, DeviceArena& scratch,
    int cond_rows = 0,
    const PxPrecomputedAtomBlockCond* pre = nullptr) {
    ArenaScope sc(scratch);
    int s_rows = (cond_rows > 0) ? cond_rows : rows;
    int H = 2 * c_a;
    float* a_mod = scratch.alloc<float>(static_cast<size_t>(rows) * c_a);
    run_px_adaln_f32(cublas, stream, a, s, w.adaln, a_mod, rows, c_a, c_s, scratch, s_rows,
                     pre ? pre->tr_scale : nullptr, pre ? pre->tr_bias : nullptr);

    float* a1 = scratch.alloc<float>(static_cast<size_t>(rows) * H);
    float* a2 = scratch.alloc<float>(static_cast<size_t>(rows) * H);
    float* mid = scratch.alloc<float>(static_cast<size_t>(rows) * H);
    float* b_out = scratch.alloc<float>(static_cast<size_t>(rows) * c_a);

    bg::linear_f32(cublas, stream, a_mod, w.a1_w, nullptr, a1, rows, H, c_a);
    bg::linear_f32(cublas, stream, a_mod, w.a2_w, nullptr, a2, rows, H, c_a);
    size_t tot_h = static_cast<size_t>(rows) * H;
    swiglu_pair_f32_kernel<<<(tot_h + 255) / 256, 256, 0, stream>>>(a1, a2, mid, tot_h);
    bg::linear_f32(cublas, stream, mid, w.b_w, nullptr, b_out, rows, c_a, H);

    const float* gate = (pre && pre->tr_gate) ? pre->tr_gate : nullptr;
    if (!gate) {
        float* g_tmp = scratch.alloc<float>(static_cast<size_t>(s_rows) * c_a);
        bg::linear_f32(cublas, stream, s, w.s_w, w.s_b, g_tmp, s_rows, c_a, c_s);
        gate = g_tmp;
    }
    size_t tot_a = static_cast<size_t>(rows) * c_a;
    size_t cstride = (s_rows < rows) ? (static_cast<size_t>(s_rows) * c_a) : 0;
    bg::sigmoid_gate_resadd_kernel<<<(tot_a + 255) / 256, 256, 0, stream>>>(a, gate, b_out, tot_a, cstride);
}

inline void run_px_cond_transition_bf16(
    cublasHandle_t cublas, cudaStream_t stream,
    float* a, const float* s_f32, const __nv_bfloat16* s_bf16,
    const PxCondTransitionWeights& w, const BF16Shadow& sh,
    int rows, int c_a, int c_s, DeviceArena& scratch,
    int cond_rows = 0,
    const PxPrecomputedAtomBlockCond* pre = nullptr) {
    ArenaScope sc(scratch);
    int s_rows = (cond_rows > 0) ? cond_rows : rows;
    int H = 2 * c_a;
    __nv_bfloat16* a_mod = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(rows) * c_a);
    run_px_adaln_bf16(cublas, stream, a, s_f32, w.adaln, sh, a_mod, rows, c_a, c_s, scratch, s_rows,
                      pre ? pre->tr_scale : nullptr, pre ? pre->tr_bias : nullptr);

    float* a1 = scratch.alloc<float>(static_cast<size_t>(rows) * H);
    float* a2 = scratch.alloc<float>(static_cast<size_t>(rows) * H);
    __nv_bfloat16* mid = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(rows) * H);
    float* b_out = scratch.alloc<float>(static_cast<size_t>(rows) * c_a);

    linear_bf16_f32out(cublas, stream, a_mod, sh.map(w.a1_w), nullptr, a1, rows, H, c_a);
    linear_bf16_f32out(cublas, stream, a_mod, sh.map(w.a2_w), nullptr, a2, rows, H, c_a);
    size_t tot_h = static_cast<size_t>(rows) * H;
    swiglu_pair_to_bf16_kernel<<<(tot_h + 255) / 256, 256, 0, stream>>>(a1, a2, mid, tot_h);
    linear_bf16_f32out(cublas, stream, mid, sh.map(w.b_w), nullptr, b_out, rows, c_a, H);

    const float* gate = (pre && pre->tr_gate) ? pre->tr_gate : nullptr;
    if (!gate) {
        float* g_tmp = scratch.alloc<float>(static_cast<size_t>(s_rows) * c_a);
        linear_bf16_f32out(cublas, stream, s_bf16, sh.map(w.s_w), w.s_b, g_tmp, s_rows, c_a, c_s);
        gate = g_tmp;
    }
    size_t tot_a = static_cast<size_t>(rows) * c_a;
    size_t cstride = (s_rows < rows) ? (static_cast<size_t>(s_rows) * c_a) : 0;
    bg::sigmoid_gate_resadd_kernel<<<(tot_a + 255) / 256, 256, 0, stream>>>(a, gate, b_out, tot_a, cstride);
}

// ============================================================================
// Protenix DiffusionTransformerBlock (Global Token & Local Windowed Atom)
// ============================================================================
inline void run_px_diff_block_f32(
    cublasHandle_t cublas, cudaStream_t stream,
    float* a,                 // [B_samp * N_seq, c_a] (in/out)
    const float* s,           // [N_seq, c_s] (shared across B_samp)
    const float* bias,        // [K_win, 32, 128, n_heads] or [N, N, n_heads]
    const float* mask_k,      // [K_win, 128] (windowed) or nullptr (global)
    const PxDiffBlockWeights& w,
    int N_seq, int c_a, int c_s, int n_heads,
    bool windowed_atom, int B_samp,
    DeviceArena& scratch,
    const PxPrecomputedAtomBlockCond* pre = nullptr) {
    ArenaScope sc(scratch);
    int rows_q = B_samp * N_seq;
    int hd = c_a / n_heads;

    {
        ArenaScope sa(scratch);
        float* a_mod = scratch.alloc<float>(static_cast<size_t>(rows_q) * c_a);
        run_px_adaln_f32(cublas, stream, a, s, w.ln_a, a_mod, rows_q, c_a, c_s, scratch, N_seq,
                         pre ? pre->a_scale : nullptr, pre ? pre->a_bias : nullptr);

        // Exact Protenix cross_attention_mode: kv = layernorm_kv(a_mod, s)
        const float* kv_src = a_mod;
        if (w.has_ln_kv) {
            float* kv_mod = scratch.alloc<float>(static_cast<size_t>(rows_q) * c_a);
            run_px_adaln_f32(cublas, stream, a_mod, s, w.ln_kv, kv_mod, rows_q, c_a, c_s, scratch, N_seq,
                             pre ? pre->kv_scale : nullptr, pre ? pre->kv_bias : nullptr);
            kv_src = kv_mod;
        }

        float* Q_flat = scratch.alloc<float>(static_cast<size_t>(rows_q) * c_a);
        float* G_flat = scratch.alloc<float>(static_cast<size_t>(rows_q) * c_a);
        bg::linear_f32(cublas, stream, a_mod, w.q_w, w.q_b, Q_flat, rows_q, c_a, c_a);
        bg::linear_f32(cublas, stream, a_mod, w.g_w, nullptr, G_flat, rows_q, c_a, c_a);

        float* O_flat = scratch.alloc<float>(static_cast<size_t>(rows_q) * c_a);
        if (windowed_atom) {
            int K_win = (N_seq + 31) / 32;
            int M_pad = K_win * 32;
            float* Q_pad = scratch.alloc<float>(static_cast<size_t>(B_samp) * M_pad * c_a);
            float* kv_gath = scratch.alloc<float>(static_cast<size_t>(B_samp) * K_win * 128 * c_a);
            size_t tot_pad = static_cast<size_t>(B_samp) * M_pad * c_a;
            px_pad_rows_f32_kernel<<<(tot_pad + 255) / 256, 256, 0, stream>>>(
                Q_flat, Q_pad, B_samp, N_seq, M_pad, c_a);
            size_t tot_kv = static_cast<size_t>(B_samp) * K_win * 128 * c_a;
            px_gather_atom_keys_f32_kernel<<<(tot_kv + 255) / 256, 256, 0, stream>>>(
                kv_src, kv_gath, B_samp, K_win, N_seq, c_a);

            int rows_k = B_samp * K_win * 128;
            float* K_win_buf = scratch.alloc<float>(static_cast<size_t>(rows_k) * c_a);
            float* V_win_buf = scratch.alloc<float>(static_cast<size_t>(rows_k) * c_a);
            float* O_pad = scratch.alloc<float>(static_cast<size_t>(B_samp) * M_pad * c_a);
            bg::linear_f32(cublas, stream, kv_gath, w.k_w, nullptr, K_win_buf, rows_k, c_a, c_a);
            bg::linear_f32(cublas, stream, kv_gath, w.v_w, nullptr, V_win_buf, rows_k, c_a, c_a);

            bg::launch_attn_pair_bias_f32(
                Q_pad, K_win_buf, V_win_buf, bias, mask_k, O_pad,
                B_samp * K_win, 32, 128, n_heads, hd,
                n_heads, 0, stream, kPxLocalInf, (B_samp > 1) ? K_win : 0);

            size_t tot_unpad = static_cast<size_t>(rows_q) * c_a;
            px_unpad_rows_f32_kernel<<<(tot_unpad + 255) / 256, 256, 0, stream>>>(
                O_pad, O_flat, B_samp, M_pad, N_seq, c_a);
        } else {
            float* K_flat = scratch.alloc<float>(static_cast<size_t>(rows_q) * c_a);
            float* V_flat = scratch.alloc<float>(static_cast<size_t>(rows_q) * c_a);
            bg::linear_f32(cublas, stream, kv_src, w.k_w, nullptr, K_flat, rows_q, c_a, c_a);
            bg::linear_f32(cublas, stream, kv_src, w.v_w, nullptr, V_flat, rows_q, c_a, c_a);
            bg::launch_attn_pair_bias_f32(
                Q_flat, K_flat, V_flat, bias, nullptr, O_flat,
                B_samp, N_seq, N_seq, n_heads, hd,
                n_heads, 0, stream, kPxLocalInf, (B_samp > 1) ? 1 : 0);
        }

        size_t tot_q = static_cast<size_t>(rows_q) * c_a;
        bg::sigmoid_mul_inplace_kernel<<<(tot_q + 255) / 256, 256, 0, stream>>>(O_flat, G_flat, tot_q);
        float* O_proj = scratch.alloc<float>(tot_q);
        bg::linear_f32(cublas, stream, O_flat, w.o_w, nullptr, O_proj, rows_q, c_a, c_a);

        const float* out_gate = (pre && pre->attn_gate) ? pre->attn_gate : nullptr;
        if (!out_gate) {
            float* g_tmp = scratch.alloc<float>(static_cast<size_t>(N_seq) * c_a);
            bg::linear_f32(cublas, stream, s, w.a_last_w, w.a_last_b, g_tmp, N_seq, c_a, c_s);
            out_gate = g_tmp;
        }
        size_t cstride = (B_samp > 1) ? (static_cast<size_t>(N_seq) * c_a) : 0;
        bg::sigmoid_gate_resadd_kernel<<<(tot_q + 255) / 256, 256, 0, stream>>>(a, out_gate, O_proj, tot_q, cstride);
    }

    run_px_cond_transition_f32(cublas, stream, a, s, w.trans, rows_q, c_a, c_s, scratch, N_seq, pre);
}

inline void run_px_diff_block_bf16(
    cublasHandle_t cublas, cudaStream_t stream,
    float* a, const float* s_f32, const __nv_bfloat16* s_bf16,
    const float* bias_f32, const __half* bias_h16, int K_stride_h16,
    const float* mask_k,
    const PxDiffBlockWeights& w, const BF16Shadow& sh,
    const FusedAttnCache* attn_cache,
    int N_seq, int c_a, int c_s, int n_heads,
    bool windowed_atom, int B_samp,
    DeviceArena& scratch,
    const PxPrecomputedAtomBlockCond* pre = nullptr) {
    ArenaScope sc(scratch);
    int rows_q = B_samp * N_seq;
    int hd = c_a / n_heads;

    // Fast Path 1: Token DiffusionTransformer (cross_attention_mode=false, hd=48) -> Fused FlashAttn-2!
    const FusedAttnPacked* fap = (!windowed_atom && !w.has_ln_kv && attn_cache && bias_h16)
                                     ? attn_cache->find(w.q_w) : nullptr;
    if (fap && hd == 48) {
        {
            ArenaScope sa(scratch);
            __half* a_mod_f16 = scratch.alloc<__half>(static_cast<size_t>(rows_q) * c_a);
            run_px_adaln_f16(cublas, stream, a, s_f32, w.ln_a, sh, a_mod_f16, rows_q, c_a, c_s, scratch, N_seq);
            float* O_proj = scratch.alloc<float>(static_cast<size_t>(rows_q) * c_a);
            launch_flash_dit_attn(cublas, stream, a_mod_f16, w.q_b, bias_h16, nullptr,
                                  *fap, O_proj, B_samp, N_seq, K_stride_h16, n_heads, hd, scratch);
            float* out_gate = scratch.alloc<float>(static_cast<size_t>(N_seq) * c_a);
            linear_bf16_f32out(cublas, stream, s_bf16, sh.map(w.a_last_w), w.a_last_b, out_gate, N_seq, c_a, c_s);
            size_t tot_q = static_cast<size_t>(rows_q) * c_a;
            size_t cstride = (B_samp > 1) ? (static_cast<size_t>(N_seq) * c_a) : 0;
            bg::sigmoid_gate_resadd_kernel<<<(tot_q + 255) / 256, 256, 0, stream>>>(a, out_gate, O_proj, tot_q, cstride);
        }
        run_px_cond_transition_bf16(cublas, stream, a, s_f32, s_bf16, w.trans, sh, rows_q, c_a, c_s, scratch, N_seq);
        return;
    }

    // Fast Path 2: BF16 Tensor Core AttentionPairBias (handles cross_attention_mode=true & arbitrary N_atom!)
    {
        ArenaScope sa(scratch);
        __nv_bfloat16* a_mod_bf16 = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(rows_q) * c_a);
        __nv_bfloat16* kv_mod_bf16 = a_mod_bf16;
        if (w.has_ln_kv) {
            float* a_mod_f32 = scratch.alloc<float>(static_cast<size_t>(rows_q) * c_a);
            run_px_adaln_f32(cublas, stream, a, s_f32, w.ln_a, a_mod_f32, rows_q, c_a, c_s, scratch, N_seq,
                             pre ? pre->a_scale : nullptr, pre ? pre->a_bias : nullptr);
            launch_cast_f32_to_bf16(a_mod_f32, a_mod_bf16, static_cast<size_t>(rows_q) * c_a, stream);
            kv_mod_bf16 = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(rows_q) * c_a);
            run_px_adaln_bf16(cublas, stream, a_mod_f32, s_f32, w.ln_kv, sh, kv_mod_bf16, rows_q, c_a, c_s,
                              scratch, N_seq, pre ? pre->kv_scale : nullptr, pre ? pre->kv_bias : nullptr);
        } else {
            run_px_adaln_bf16(cublas, stream, a, s_f32, w.ln_a, sh, a_mod_bf16, rows_q, c_a, c_s,
                              scratch, N_seq, pre ? pre->a_scale : nullptr, pre ? pre->a_bias : nullptr);
        }

        __nv_bfloat16* Q = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(rows_q) * c_a);
        __nv_bfloat16* K = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(rows_q) * c_a);
        __nv_bfloat16* V = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(rows_q) * c_a);
        float* G = scratch.alloc<float>(static_cast<size_t>(rows_q) * c_a);
        __nv_bfloat16* O_bf16 = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(rows_q) * c_a);

        linear_bf16_bf16out(cublas, stream, a_mod_bf16, sh.map(w.q_w), w.q_b, Q, rows_q, c_a, c_a);
        linear_bf16_bf16out(cublas, stream, kv_mod_bf16, sh.map(w.k_w), nullptr, K, rows_q, c_a, c_a);
        linear_bf16_bf16out(cublas, stream, kv_mod_bf16, sh.map(w.v_w), nullptr, V, rows_q, c_a, c_a);
        linear_bf16_f32out(cublas, stream, a_mod_bf16, sh.map(w.g_w), nullptr, G, rows_q, c_a, c_a);

        if (windowed_atom) {
            int K_win = (N_seq + 31) / 32;
            int M_pad = K_win * 32;
            __nv_bfloat16* Q_pad = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(B_samp) * M_pad * c_a);
            float* G_pad = scratch.alloc<float>(static_cast<size_t>(B_samp) * M_pad * c_a);
            __nv_bfloat16* O_pad = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(B_samp) * M_pad * c_a);
            size_t tot_pad = static_cast<size_t>(B_samp) * M_pad * c_a;
            px_pad_rows_bf16_kernel<<<(tot_pad + 255) / 256, 256, 0, stream>>>(
                Q, Q_pad, B_samp, N_seq, M_pad, c_a);
            px_pad_rows_f32_kernel<<<(tot_pad + 255) / 256, 256, 0, stream>>>(
                G, G_pad, B_samp, N_seq, M_pad, c_a);

            // Note: gather_pack_kv_windowed_bf16_kernel uses M_atoms = N_seq so OOB keys >= N_seq zero cleanly!
            bg::launch_attn_pair_bias_bf16_tc(
                cublas, stream, Q_pad, K, V, G_pad, bias_f32, mask_k, O_pad,
                B_samp * K_win, 32, 128, n_heads, hd,
                n_heads, 0, scratch, kPxLocalInf, (B_samp > 1) ? K_win : 0,
                /*windowed_flat_kv=*/true, B_samp, K_win, N_seq);

            size_t tot_unpad = static_cast<size_t>(rows_q) * c_a;
            px_unpad_rows_bf16_kernel<<<(tot_unpad + 255) / 256, 256, 0, stream>>>(
                O_pad, O_bf16, B_samp, M_pad, N_seq, c_a);
        } else {
            bg::launch_attn_pair_bias_bf16_tc(
                cublas, stream, Q, K, V, G, bias_f32, nullptr, O_bf16,
                B_samp, N_seq, N_seq, n_heads, hd,
                n_heads, 0, scratch, kPxLocalInf, (B_samp > 1) ? 1 : 0,
                /*windowed_flat_kv=*/false);
        }

        float* O_proj = scratch.alloc<float>(static_cast<size_t>(rows_q) * c_a);
        linear_bf16_f32out(cublas, stream, O_bf16, sh.map(w.o_w), nullptr, O_proj, rows_q, c_a, c_a);

        const float* out_gate = (pre && pre->attn_gate) ? pre->attn_gate : nullptr;
        if (!out_gate) {
            float* g_tmp = scratch.alloc<float>(static_cast<size_t>(N_seq) * c_a);
            linear_bf16_f32out(cublas, stream, s_bf16, sh.map(w.a_last_w), w.a_last_b, g_tmp, N_seq, c_a, c_s);
            out_gate = g_tmp;
        }
        size_t tot_q = static_cast<size_t>(rows_q) * c_a;
        size_t cstride = (B_samp > 1) ? (static_cast<size_t>(N_seq) * c_a) : 0;
        bg::sigmoid_gate_resadd_kernel<<<(tot_q + 255) / 256, 256, 0, stream>>>(a, out_gate, O_proj, tot_q, cstride);
    }

    run_px_cond_transition_bf16(cublas, stream, a, s_f32, s_bf16, w.trans, sh, rows_q, c_a, c_s,
                                scratch, N_seq, pre);
}

}  // namespace pxdesign
}  // namespace vprot
