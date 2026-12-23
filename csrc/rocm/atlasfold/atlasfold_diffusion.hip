#include "atlasfold_engine.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>
#include <vector>

namespace vprot {
namespace atlasfold {

namespace {

// ============================================================================
// Diffusion Conditioning, Atom Attention & EDM Kernels (Wave64/Wave32-Safe)
// ============================================================================

__global__ void concat_last_dim_kernel(const float* __restrict__ a,
                                       const float* __restrict__ b,
                                       float* __restrict__ out,
                                       int rows, int C1, int C2) {
    int C = C1 + C2;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * C;
    if (idx < total) {
        int r = static_cast<int>(idx / C);
        int c = static_cast<int>(idx % C);
        if (c < C1) out[idx] = a[static_cast<size_t>(r) * C1 + c];
        else out[idx] = b[static_cast<size_t>(r) * C2 + (c - C1)];
    }
}

__global__ void fourier_embed_kernel(const float* __restrict__ w,
                                     const float* __restrict__ b,
                                     float* __restrict__ out,
                                     float c_noise, int dim) {
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < dim) {
        const float two_pi = 6.28318530717958647692f;
        out[i] = cosf(two_pi * c_noise * w[i] + b[i]);
    }
}

__global__ void broadcast_add_row_kernel(float* __restrict__ dst,
                                         const float* __restrict__ vec,
                                         int rows, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * C;
    if (idx < total) dst[idx] += vec[idx % C];
}

__global__ void unpack_pair_cond_bias_kernel(const float* __restrict__ src,
                                             float* __restrict__ dst_f32,
                                             int L, int n_blocks, int H) {
    int BH = n_blocks * H;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * L * BH;
    if (idx < total) {
        int bh = static_cast<int>(idx % BH);
        size_t qk = idx / BH;
        int q = static_cast<int>(qk / L);
        int k = static_cast<int>(qk % L);
        dst_f32[(static_cast<size_t>(bh) * L + q) * L + k] = src[idx];
    }
}

__global__ void build_atom_rel_pos_and_mask_kernel(
    const int32_t* __restrict__ res_idx,
    const int32_t* __restrict__ asym_id,
    const float* __restrict__ seq_mask,
    const float* __restrict__ atom14_mask,
    const float* __restrict__ a_atom_dist,
    float* __restrict__ rel_pos_out,
    float* __restrict__ attn_mask_out,
    int L, int W) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(W) * 56 * 168;
    if (idx >= total) return;

    int ak_flat = static_cast<int>(idx % 168);
    size_t tmp = idx / 168;
    int aq_flat = static_cast<int>(tmp % 56);
    int w = static_cast<int>(tmp / 56);

    int q = aq_flat / 14;
    int a1 = aq_flat % 14;
    int k = ak_flat / 14;
    int a2 = ak_flat % 14;

    int iq = w * 4 + q;
    int ik = w * 4 + k - 4;
    bool ik_in = (ik >= 0 && ik < L);

    int ri_q = res_idx[iq];
    int ri_k = ik_in ? res_idx[ik] : 1000000;
    int cid_q = asym_id[iq];
    int cid_k = ik_in ? asym_id[ik] : -1;
    bool mask_k_seq = ik_in && (seq_mask[ik] > 0.5f);
    bool mask_k_atom = ik_in && (atom14_mask[static_cast<size_t>(ik) * 14 + a2] > 0.5f);

    int diff = ri_q - ri_k;
    bool same_chain = (cid_q == cid_k);
    bool local_ok = (abs(diff) <= 4) && same_chain && mask_k_seq && mask_k_atom;
    attn_mask_out[idx] = local_ok ? 1.0f : 0.0f;

    float* out = rel_pos_out + idx * 14;
    int bin = diff + 4;
    if (bin < 0) bin = 0;
    if (bin > 9) bin = 9;
    for (int d = 0; d < 10; ++d) {
        out[d] = (same_chain && d == bin) ? 1.0f : 0.0f;
    }

    bool same_res = (diff == 0) && same_chain;
    if (same_res) {
        const float* ad = a_atom_dist + static_cast<size_t>(iq) * (14 * 14 * 4) +
                          (static_cast<size_t>(a1) * 14 + a2) * 4;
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

__global__ void unpack_atom_pair_bias_kernel(const float* __restrict__ src,
                                             float* __restrict__ dst,
                                             int W, int n_blocks, int H) {
    int BH = n_blocks * H;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(W) * 56 * 168 * BH;
    if (idx < total) {
        int bh = static_cast<int>(idx % BH);
        size_t tmp = idx / BH;
        int ak = static_cast<int>(tmp % 168);
        tmp /= 168;
        int aq = static_cast<int>(tmp % 56);
        int w = static_cast<int>(tmp / 56);
        int b = bh / H;
        int h = bh % H;
        size_t dst_off = (((static_cast<size_t>(b) * W + w) * H + h) * 56 + aq) * 168 + ak;
        dst[dst_off] = src[idx];
    }
}

__global__ void init_atom_qc_kernel(const float* __restrict__ c_in,
                                    const float* __restrict__ r_proj,
                                    const float* __restrict__ mask,
                                    float* __restrict__ c_out,
                                    float* __restrict__ q_out,
                                    int N, int L, int Ca) {
    size_t LA = static_cast<size_t>(L) * 14;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * LA * Ca;
    if (idx < total) {
        size_t rem = idx % (LA * Ca);
        int la = static_cast<int>(rem / Ca);
        float m = mask[la];
        float cv = c_in[rem] * m;
        if (idx < LA * Ca) c_out[rem] = cv;
        q_out[idx] = (c_in[rem] + r_proj[idx]) * m;
    }
}

__global__ void mask_atom_batched_kernel(float* __restrict__ x,
                                         const float* __restrict__ mask,
                                         int N, int L, int C) {
    size_t LA = static_cast<size_t>(L) * 14;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * LA * C;
    if (idx < total) {
        size_t rem = idx % (LA * C);
        int la = static_cast<int>(rem / C);
        x[idx] *= mask[la];
    }
}

__global__ void gather_atom_keys_kernel(const float* __restrict__ src,
                                        float* __restrict__ dst,
                                        int B_rows, int L, int W, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B_rows) * W * 168 * C;
    if (idx < total) {
        int c = static_cast<int>(idx % C);
        size_t tmp = idx / C;
        int ak = static_cast<int>(tmp % 168);
        tmp /= 168;
        int w = static_cast<int>(tmp % W);
        int b = static_cast<int>(tmp / W);
        int k = ak / 14;
        int a = ak % 14;
        int ik = w * 4 + k - 4;
        if (ik >= 0 && ik < L) {
            dst[idx] = src[((static_cast<size_t>(b) * L + ik) * 14 + a) * C + c];
        } else {
            dst[idx] = 0.0f;
        }
    }
}

__global__ void split_heads_batched_kernel(const float* __restrict__ src,
                                           float* __restrict__ dst,
                                           int M_batches, int Seq, int H, int hd) {
    int C = H * hd;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(M_batches) * Seq * C;
    if (idx < total) {
        int c = static_cast<int>(idx % C);
        size_t tmp = idx / C;
        int s = static_cast<int>(tmp % Seq);
        int m = static_cast<int>(tmp / Seq);
        int h = c / hd;
        int d = c % hd;
        dst[((static_cast<size_t>(m) * H + h) * Seq + s) * hd + d] = src[idx];
    }
}

// Wave64/Wave32-safe Atom attention mask + pair_bias + softmax
__global__ void atom_attn_mask_bias_softmax_kernel(float* __restrict__ scores,
                                                   const float* __restrict__ bias,
                                                   const float* __restrict__ mask,
                                                   int N, int W, int H) {
    int row_idx = static_cast<int>(blockIdx.x);
    int total_rows = N * W * H * 56;
    if (row_idx >= total_rows) return;
    int aq = row_idx % 56;
    int rem = row_idx / 56;
    int h = rem % H;
    rem /= H;
    int w = rem % W;

    float* sr = scores + static_cast<size_t>(row_idx) * 168;
    const float* br = bias + ((static_cast<size_t>(w) * H + h) * 56 + aq) * 168;
    const float* mr = mask + (static_cast<size_t>(w) * 56 + aq) * 168;

    __shared__ float smem[vprot::kMaxWavesPerBlock];

    float mx = -1e30f;
    for (int k = static_cast<int>(threadIdx.x); k < 168; k += static_cast<int>(blockDim.x)) {
        float m = (mr[k] > 0.5f) ? 0.0f : -1e9f;
        float v = sr[k] + m + br[k];
        sr[k] = v;
        mx = fmaxf(mx, v);
    }
    mx = vprot::vprot_block_reduce_max(mx, smem);

    float sum = 0.0f;
    for (int k = static_cast<int>(threadIdx.x); k < 168; k += static_cast<int>(blockDim.x)) {
        float e = expf(sr[k] - mx);
        sr[k] = e;
        sum += e;
    }
    sum = vprot::vprot_block_reduce_sum(sum, smem);
    float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int k = static_cast<int>(threadIdx.x); k < 168; k += static_cast<int>(blockDim.x)) sr[k] *= inv;
}

__global__ void merge_heads_gate_batched_kernel(const float* __restrict__ ctx,
                                                const float* __restrict__ g,
                                                float* __restrict__ out,
                                                int M_batches, int Seq, int H, int hd) {
    int C = H * hd;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(M_batches) * Seq * C;
    if (idx < total) {
        int c = static_cast<int>(idx % C);
        size_t tmp = idx / C;
        int s = static_cast<int>(tmp % Seq);
        int m = static_cast<int>(tmp / Seq);
        int h = c / hd;
        int d = c % hd;
        float v = ctx[((static_cast<size_t>(m) * H + h) * Seq + s) * hd + d];
        float sg = 1.0f / (1.0f + expf(-g[idx]));
        out[idx] = v * sg;
    }
}

__global__ void pool_atom_to_res_kernel(const float* __restrict__ q_proj,
                                        const float* __restrict__ s_proj,
                                        const float* __restrict__ mask14,
                                        float* __restrict__ a_out,
                                        int N, int L, int Ca) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * L * Ca;
    if (idx < total) {
        int c = static_cast<int>(idx % Ca);
        size_t nl = idx / Ca;
        int l = static_cast<int>(nl % L);
        float denom = 0.0f;
        for (int m = 0; m < 14; ++m) denom += mask14[static_cast<size_t>(l) * 14 + m];
        if (denom < 1.0f) denom = 1.0f;
        float sum = 0.0f;
        const float* base = q_proj + nl * static_cast<size_t>(14) * Ca + c;
        for (int m = 0; m < 14; ++m) {
            float v = base[static_cast<size_t>(m) * Ca];
            if (v > 0.0f) sum += v;
        }
        a_out[idx] = sum / denom + s_proj[static_cast<size_t>(l) * Ca + c];
    }
}

// Wave64/Wave32-safe DiT attention mask + bias + softmax
__global__ void dit_attn_mask_bias_softmax_kernel(float* __restrict__ scores,
                                                  const float* __restrict__ bias,
                                                  const float* __restrict__ mask,
                                                  int N, int H, int L) {
    int row_idx = static_cast<int>(blockIdx.x);
    if (row_idx >= N * H * L) return;
    int q = row_idx % L;
    int nh = row_idx / L;
    int h = nh % H;
    float* sr = scores + static_cast<size_t>(row_idx) * L;
    const float* br = bias + (static_cast<size_t>(h) * L + q) * L;

    __shared__ float smem[vprot::kMaxWavesPerBlock];

    float mx = -1e30f;
    for (int k = static_cast<int>(threadIdx.x); k < L; k += static_cast<int>(blockDim.x)) {
        float m = (mask[k] > 0.5f) ? 0.0f : -1e9f;
        float v = sr[k] + m + br[k];
        sr[k] = v;
        mx = fmaxf(mx, v);
    }
    mx = vprot::vprot_block_reduce_max(mx, smem);

    float sum = 0.0f;
    for (int k = static_cast<int>(threadIdx.x); k < L; k += static_cast<int>(blockDim.x)) {
        float e = expf(sr[k] - mx);
        sr[k] = e;
        sum += e;
    }
    sum = vprot::vprot_block_reduce_sum(sum, smem);
    float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int k = static_cast<int>(threadIdx.x); k < L; k += static_cast<int>(blockDim.x)) sr[k] *= inv;
}

__global__ void scale_kernel(const float* __restrict__ in, float* __restrict__ out, float s, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = in[idx] * s;
}

__global__ void edm_combine_kernel(const float* __restrict__ x_noisy,
                                   const float* __restrict__ r_update,
                                   const float* __restrict__ mask14,
                                   float* __restrict__ x_out,
                                   float c_skip, float c_out, int N, int L) {
    size_t LA = static_cast<size_t>(L) * 14;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * LA * 3;
    if (idx < total) {
        size_t rem = idx % (LA * 3);
        int la = static_cast<int>(rem / 3);
        x_out[idx] = (c_skip * x_noisy[idx] + c_out * r_update[idx]) * mask14[la];
    }
}

void run_adaln_f32(rocblas_handle cublas, hipStream_t stream,
                   const float* a, const float* cond,
                   const AdaLNWeights& w, float* out,
                   int rows, int cond_rows, int Ca, int Ccond,
                   bool fast_mode, const FoldLowShadow& shadow, DeviceArena& scratch) {
    ArenaScope sc(scratch);
    float* a_norm = scratch.alloc<float>(static_cast<size_t>(rows) * Ca);
    float* c_norm = scratch.alloc<float>(static_cast<size_t>(cond_rows) * Ccond);
    float* g = scratch.alloc<float>(static_cast<size_t>(cond_rows) * Ca);
    float* b = scratch.alloc<float>(static_cast<size_t>(cond_rows) * Ca);
    launch_layernorm_f32(a, nullptr, nullptr, a_norm, rows, Ca, 1e-5f, stream);
    launch_layernorm_f32(cond, w.ln_cond_w, nullptr, c_norm, cond_rows, Ccond, 1e-5f, stream);
    linear_f32(cublas, stream, c_norm, w.g_w, w.g_b, g, cond_rows, Ca, Ccond, fast_mode, shadow, scratch);
    linear_f32(cublas, stream, c_norm, w.bias_w, nullptr, b, cond_rows, Ca, Ccond, fast_mode, shadow, scratch);
    launch_adaln_combine_f32(a_norm, g, b, out, rows, Ca, cond_rows, stream);
}

void run_cond_transition_resadd(rocblas_handle cublas, hipStream_t stream,
                                float* d_a, const float* d_cond,
                                const CondTransitionWeights& w,
                                int rows, int cond_rows,
                                bool fast_mode, const FoldLowShadow& shadow, DeviceArena& scratch) {
    ArenaScope sc(scratch);
    float* a_mod = scratch.alloc<float>(static_cast<size_t>(rows) * w.c_a);
    run_adaln_f32(cublas, stream, d_a, d_cond, w.adaln, a_mod,
                  rows, cond_rows, w.c_a, w.c_cond, fast_mode, shadow, scratch);

    float* h2 = scratch.alloc<float>(static_cast<size_t>(rows) * 2 * w.I);
    float* h = scratch.alloc<float>(static_cast<size_t>(rows) * w.I);
    float* out = scratch.alloc<float>(static_cast<size_t>(rows) * w.c_a);
    float* g = scratch.alloc<float>(static_cast<size_t>(cond_rows) * w.c_a);

    linear_f32(cublas, stream, a_mod, w.swiglu_w, nullptr, h2,
               rows, 2 * w.I, w.c_a, fast_mode, shadow, scratch);
    launch_swiglu_f32(h2, h, rows, w.I, stream);
    linear_f32(cublas, stream, h, w.out_w, nullptr, out,
               rows, w.c_a, w.I, fast_mode, shadow, scratch);
    linear_f32(cublas, stream, d_cond, w.g_w, w.g_b, g,
               cond_rows, w.c_a, w.c_cond, fast_mode, shadow, scratch);

    size_t g_stride = (cond_rows < rows) ? static_cast<size_t>(cond_rows) * w.c_a : 0;
    launch_sigmoid_mul_resadd(d_a, g, out, static_cast<size_t>(rows) * w.c_a, stream, g_stride);
}

void run_atom_stack(rocblas_handle cublas, hipStream_t stream,
                    const std::vector<AtomBlockWeights>& blocks,
                    float* d_q,
                    const float* d_c,
                    const float* d_atom_bias,
                    const float* d_atom_mask,
                    int N, int L,
                    bool fast_mode, const FoldLowShadow& shadow, DeviceArena& scratch) {
    ArenaScope sc(scratch);
    const int W = L / 4;
    const int Ca = 96;
    const int H = 2;
    const int hd = 48;
    const int rows_q = N * W * 56;
    const int cond_rows_q = W * 56;
    const int rows_k = N * W * 168;
    const int cond_rows_k = W * 168;

    float* c_k = scratch.alloc<float>(static_cast<size_t>(cond_rows_k) * Ca);
    {
        size_t tot = static_cast<size_t>(cond_rows_k) * Ca;
        gather_atom_keys_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, stream>>>(
            d_c, c_k, 1, L, W, Ca);
    }

    float* a_k_raw = scratch.alloc<float>(static_cast<size_t>(rows_k) * Ca);
    float* a_q_mod = scratch.alloc<float>(static_cast<size_t>(rows_q) * Ca);
    float* a_k_mod = scratch.alloc<float>(static_cast<size_t>(rows_k) * Ca);
    float* q_lin = scratch.alloc<float>(static_cast<size_t>(rows_q) * Ca);
    float* k_lin = scratch.alloc<float>(static_cast<size_t>(rows_k) * Ca);
    float* v_lin = scratch.alloc<float>(static_cast<size_t>(rows_k) * Ca);
    float* g_lin = scratch.alloc<float>(static_cast<size_t>(rows_q) * Ca);
    float* q_h = scratch.alloc<float>(static_cast<size_t>(rows_q) * Ca);
    float* k_h = scratch.alloc<float>(static_cast<size_t>(rows_k) * Ca);
    float* v_h = scratch.alloc<float>(static_cast<size_t>(rows_k) * Ca);
    float* scores = scratch.alloc<float>(static_cast<size_t>(N) * W * H * 56 * 168);
    float* ctx_h = scratch.alloc<float>(static_cast<size_t>(rows_q) * Ca);
    float* attn_out = scratch.alloc<float>(static_cast<size_t>(rows_q) * Ca);
    float* ada_g = scratch.alloc<float>(static_cast<size_t>(cond_rows_q) * Ca);

    for (size_t b = 0; b < blocks.size(); ++b) {
        const auto& bw = blocks[b];
        const float* bias_b = d_atom_bias + b * static_cast<size_t>(W) * H * 56 * 168;

        {
            size_t tot_k = static_cast<size_t>(rows_k) * Ca;
            gather_atom_keys_kernel<<<static_cast<unsigned>((tot_k + 255) / 256), 256, 0, stream>>>(
                d_q, a_k_raw, N, L, W, Ca);
        }

        run_adaln_f32(cublas, stream, d_q, d_c, bw.adaln_q, a_q_mod,
                      rows_q, cond_rows_q, Ca, Ca, fast_mode, shadow, scratch);
        run_adaln_f32(cublas, stream, a_k_raw, c_k, bw.adaln_k, a_k_mod,
                      rows_k, cond_rows_k, Ca, Ca, fast_mode, shadow, scratch);

        linear_f32(cublas, stream, a_q_mod, bw.q_w, bw.q_b, q_lin, rows_q, Ca, Ca, fast_mode, shadow, scratch);
        linear_f32(cublas, stream, a_k_mod, bw.k_w, nullptr, k_lin, rows_k, Ca, Ca, fast_mode, shadow, scratch);
        linear_f32(cublas, stream, a_k_mod, bw.v_w, nullptr, v_lin, rows_k, Ca, Ca, fast_mode, shadow, scratch);
        linear_f32(cublas, stream, a_q_mod, bw.g_w, nullptr, g_lin, rows_q, Ca, Ca, fast_mode, shadow, scratch);

        size_t tot_q = static_cast<size_t>(rows_q) * Ca;
        size_t tot_k = static_cast<size_t>(rows_k) * Ca;
        split_heads_batched_kernel<<<static_cast<unsigned>((tot_q + 255) / 256), 256, 0, stream>>>(
            q_lin, q_h, N * W, 56, H, hd);
        split_heads_batched_kernel<<<static_cast<unsigned>((tot_k + 255) / 256), 256, 0, stream>>>(
            k_lin, k_h, N * W, 168, H, hd);
        split_heads_batched_kernel<<<static_cast<unsigned>((tot_k + 255) / 256), 256, 0, stream>>>(
            v_lin, v_h, N * W, 168, H, hd);

        // Attention scores: [N*W*H, 56, 168] = q_h[56, 48] @ k_h[168, 48]^T * scale
        float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        vprot::gemm_strided_batched_f32(
            cublas, false, true, 56, 168, hd,
            q_h, hd, static_cast<int64_t>(56) * hd,
            k_h, hd, static_cast<int64_t>(168) * hd,
            scores, 168, static_cast<int64_t>(56) * 168,
            N * W * H, scale, 0.0f);

        atom_attn_mask_bias_softmax_kernel<<<static_cast<unsigned>(N * W * H * 56), 128, 0, stream>>>(
            scores, bias_b, d_atom_mask, N, W, H);

        // Context: [N*W*H, 56, 48] = scores[56, 168] @ v_h[168, 48]
        vprot::gemm_strided_batched_f32(
            cublas, false, false, 56, hd, 168,
            scores, 168, static_cast<int64_t>(56) * 168,
            v_h, hd, static_cast<int64_t>(168) * hd,
            ctx_h, hd, static_cast<int64_t>(56) * hd,
            N * W * H, 1.0f, 0.0f);

        merge_heads_gate_batched_kernel<<<static_cast<unsigned>((tot_q + 255) / 256), 256, 0, stream>>>(
            ctx_h, g_lin, a_q_mod, N * W, 56, H, hd);
        linear_f32(cublas, stream, a_q_mod, bw.o_w, nullptr, attn_out,
                   rows_q, Ca, Ca, fast_mode, shadow, scratch);
        linear_f32(cublas, stream, d_c, bw.ada_out_w, bw.ada_out_b, ada_g,
                   cond_rows_q, Ca, Ca, fast_mode, shadow, scratch);
        size_t g_stride = (N > 1) ? static_cast<size_t>(cond_rows_q) * Ca : 0;
        launch_sigmoid_mul_resadd(d_q, ada_g, attn_out, tot_q, stream, g_stride);

        run_cond_transition_resadd(cublas, stream, d_q, d_c, bw.trans,
                                   rows_q, cond_rows_q, fast_mode, shadow, scratch);
    }
}

void random_augment_host(std::vector<float>& coords,
                         const std::vector<float>& mask14,
                         int N, int L_pad, std::mt19937_64& rng) {
    std::normal_distribution<float> normal(0.0f, 1.0f);
    const int LA = L_pad * 14;

    for (int n = 0; n < N; ++n) {
        float* c = coords.data() + static_cast<size_t>(n) * LA * 3;
        double sx = 0.0, sy = 0.0, sz = 0.0, mass = 0.0;
        for (int a = 0; a < LA; ++a) {
            if (mask14[a] > 0.5f) {
                sx += c[a * 3 + 0];
                sy += c[a * 3 + 1];
                sz += c[a * 3 + 2];
                mass += 1.0;
            }
        }
        if (mass < 1.0) mass = 1.0;
        float mx = static_cast<float>(sx / mass);
        float my = static_cast<float>(sy / mass);
        float mz = static_cast<float>(sz / mass);

        float q0 = normal(rng), q1 = normal(rng), q2 = normal(rng), q3 = normal(rng);
        float sn = std::sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
        float sign = std::copysign(sn, q0);
        if (std::abs(sign) < 1e-12f) sign = 1.0f;
        float r = q0 / sign, i = q1 / sign, j = q2 / sign, k = q3 / sign;
        float two_s = 2.0f / (r * r + i * i + j * j + k * k);
        float R[9] = {
            1.0f - two_s * (j * j + k * k), two_s * (i * j - k * r),        two_s * (i * k + j * r),
            two_s * (i * j + k * r),        1.0f - two_s * (i * i + k * k), two_s * (j * k - i * r),
            two_s * (i * k - j * r),        two_s * (j * k + i * r),        1.0f - two_s * (i * i + j * j)
        };

        float tx = normal(rng), ty = normal(rng), tz = normal(rng);

        for (int a = 0; a < LA; ++a) {
            if (mask14[a] > 0.5f) {
                float x = c[a * 3 + 0] - mx;
                float y = c[a * 3 + 1] - my;
                float z = c[a * 3 + 2] - mz;
                c[a * 3 + 0] = x * R[0] + y * R[3] + z * R[6] + tx;
                c[a * 3 + 1] = x * R[1] + y * R[4] + z * R[7] + ty;
                c[a * 3 + 2] = x * R[2] + y * R[5] + z * R[8] + tz;
            } else {
                c[a * 3 + 0] = 0.0f;
                c[a * 3 + 1] = 0.0f;
                c[a * 3 + 2] = 0.0f;
            }
        }
    }
}

}  // namespace

// ============================================================================
// AtlasFoldEngine Diffusion Methods
// ============================================================================

void AtlasFoldEngine::run_pair_conditioning_gpu(const float* d_z,
                                                const float* d_seq_rel_pos,
                                                int L,
                                                float* d_pair_bias_f32) {
    ArenaScope sc(arena_);
    const auto& dw = weights_.fold_w.diff;
    const auto& fc = weights_.fold_cfg;
    const int LL = L * L;
    const int Cz = fc.channel_z;
    const int Cin = Cz + kSeqRelPosDim;
    const int BH = fc.diff_blocks * fc.num_heads_diff;

    float* z_cat = arena_.alloc<float>(static_cast<size_t>(LL) * Cin);
    float* z_ln = arena_.alloc<float>(static_cast<size_t>(LL) * Cin);
    float* z_cur = arena_.alloc<float>(static_cast<size_t>(LL) * Cz);

    size_t tot_cat = static_cast<size_t>(LL) * Cin;
    concat_last_dim_kernel<<<static_cast<unsigned>((tot_cat + 255) / 256), 256, 0, stream_>>>(
        d_z, d_seq_rel_pos, z_cat, LL, Cz, kSeqRelPosDim);
    launch_layernorm_f32(z_cat, dw.pc_ln_w, nullptr, z_ln, LL, Cin, 1e-5f, stream_);
    linear_f32(cublas_, stream_, z_ln, dw.pc_lin_w, nullptr, z_cur,
               LL, Cz, Cin, /*fast_mode=*/false, weights_.fold_shadow, arena_);

    for (int t = 0; t < 2; ++t) {
        ArenaScope ts(arena_);
        float* x_ln = arena_.alloc<float>(static_cast<size_t>(LL) * Cz);
        float* h2 = arena_.alloc<float>(static_cast<size_t>(LL) * 2 * dw.pc_trans[t].I);
        float* h = arena_.alloc<float>(static_cast<size_t>(LL) * dw.pc_trans[t].I);
        launch_layernorm_f32(z_cur, dw.pc_trans[t].ln_w, dw.pc_trans[t].ln_b, x_ln, LL, Cz, 1e-5f, stream_);
        linear_f32(cublas_, stream_, x_ln, dw.pc_trans[t].w1, nullptr, h2,
                   LL, 2 * dw.pc_trans[t].I, Cz, fast_mode_, weights_.fold_shadow, arena_);
        launch_swiglu_f32(h2, h, LL, dw.pc_trans[t].I, stream_);
        linear_f32(cublas_, stream_, h, dw.pc_trans[t].w2, nullptr, z_cur,
                   LL, Cz, dw.pc_trans[t].I, fast_mode_, weights_.fold_shadow, arena_, /*beta=*/1.0f);
    }

    float* z_bln = arena_.alloc<float>(static_cast<size_t>(LL) * Cz);
    float* raw_bias = arena_.alloc<float>(static_cast<size_t>(LL) * BH);
    launch_layernorm_f32(z_cur, dw.pc_bias_ln_w, nullptr, z_bln, LL, Cz, 1e-5f, stream_);
    linear_f32(cublas_, stream_, z_bln, dw.pc_bias_lin_w, nullptr, raw_bias,
               LL, BH, Cz, fast_mode_, weights_.fold_shadow, arena_);

    size_t tot_b = static_cast<size_t>(LL) * BH;
    unpack_pair_cond_bias_kernel<<<static_cast<unsigned>((tot_b + 255) / 256), 256, 0, stream_>>>(
        raw_bias, d_pair_bias_f32, L, fc.diff_blocks, fc.num_heads_diff);
}

void AtlasFoldEngine::run_atom_rel_pos_gpu(const AtlasFoldFeatures& feat,
                                           const float* d_aatype,
                                           int L,
                                           float* d_enc_atom_bias,
                                           float* d_dec_atom_bias,
                                           float* d_atom_attn_mask) {
    ArenaScope sc(arena_);
    const auto& dw = weights_.fold_w.diff;
    const auto& fc = weights_.fold_cfg;
    const int W = L / 4;
    const int BH = fc.atom_blocks * fc.num_heads_atom;

    int32_t* d_res_idx = arena_.alloc<int32_t>(L);
    int32_t* d_asym_id = arena_.alloc<int32_t>(L);
    float* d_seq_mask = arena_.alloc<float>(L);
    float* d_atom14_mask = arena_.alloc<float>(static_cast<size_t>(L) * 14);
    HIP_CHECK(hipMemcpyAsync(d_res_idx, feat.res_idx.data(), L * sizeof(int32_t), hipMemcpyHostToDevice, stream_));
    HIP_CHECK(hipMemcpyAsync(d_asym_id, feat.asym_id.data(), L * sizeof(int32_t), hipMemcpyHostToDevice, stream_));
    HIP_CHECK(hipMemcpyAsync(d_seq_mask, feat.seq_mask.data(), L * sizeof(float), hipMemcpyHostToDevice, stream_));
    HIP_CHECK(hipMemcpyAsync(d_atom14_mask, feat.atom14_mask.data(), static_cast<size_t>(L) * 14 * sizeof(float), hipMemcpyHostToDevice, stream_));

    // a_atom_dist[L, 784] = aatype[L, 21] @ atom_rel_pos[21, 784]
    float* d_atom_dist = arena_.alloc<float>(static_cast<size_t>(L) * 784);
    vprot::gemm_nn_f32(cublas_, L, 784, 21, d_aatype, 21, dw.atom_rel_pos, 784, d_atom_dist, 784, 1.0f, 0.0f);

    float* d_rel_pos = arena_.alloc<float>(static_cast<size_t>(W) * 56 * 168 * 14);
    {
        size_t tot = static_cast<size_t>(W) * 56 * 168;
        build_atom_rel_pos_and_mask_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, stream_>>>(
            d_res_idx, d_asym_id, d_seq_mask, d_atom14_mask, d_atom_dist,
            d_rel_pos, d_atom_attn_mask, L, W);
    }

    int rows_rp = W * 56 * 168;
    float* raw_bias = arena_.alloc<float>(static_cast<size_t>(rows_rp) * BH);
    linear_f32(cublas_, stream_, d_rel_pos, dw.enc_pair_bias_w, nullptr, raw_bias,
               rows_rp, BH, 14, /*fast_mode=*/false, weights_.fold_shadow, arena_);
    size_t tot_b = static_cast<size_t>(rows_rp) * BH;
    unpack_atom_pair_bias_kernel<<<static_cast<unsigned>((tot_b + 255) / 256), 256, 0, stream_>>>(
        raw_bias, d_enc_atom_bias, W, fc.atom_blocks, fc.num_heads_atom);

    linear_f32(cublas_, stream_, d_rel_pos, dw.dec_pair_bias_w, nullptr, raw_bias,
               rows_rp, BH, 14, /*fast_mode=*/false, weights_.fold_shadow, arena_);
    unpack_atom_pair_bias_kernel<<<static_cast<unsigned>((tot_b + 255) / 256), 256, 0, stream_>>>(
        raw_bias, d_dec_atom_bias, W, fc.atom_blocks, fc.num_heads_atom);
}

void AtlasFoldEngine::run_single_conditioning_gpu(const float* d_s,
                                                  const float* d_aatype,
                                                  int L,
                                                  float c_noise,
                                                  float* d_s_cond) {
    ArenaScope sc(arena_);
    const auto& dw = weights_.fold_w.diff;
    const int Cs = weights_.fold_cfg.channel_s;
    const int Cin = Cs + kNumRestypes;
    const int Df = weights_.fold_cfg.dim_fourier;

    float* s_cat = arena_.alloc<float>(static_cast<size_t>(L) * Cin);
    float* s_ln = arena_.alloc<float>(static_cast<size_t>(L) * Cin);
    concat_last_dim_kernel<<<static_cast<unsigned>((static_cast<size_t>(L) * Cin + 255) / 256), 256, 0, stream_>>>(
        d_s, d_aatype, s_cat, L, Cs, kNumRestypes);
    launch_layernorm_f32(s_cat, dw.sc_ln_w, nullptr, s_ln, L, Cin, 1e-5f, stream_);
    linear_f32(cublas_, stream_, s_ln, dw.sc_lin_w, nullptr, d_s_cond,
               L, Cs, Cin, /*fast_mode=*/false, weights_.fold_shadow, arena_);

    float* f_raw = arena_.alloc<float>(Df);
    float* f_ln = arena_.alloc<float>(Df);
    float* f_proj = arena_.alloc<float>(Cs);
    fourier_embed_kernel<<<static_cast<unsigned>((Df + 255) / 256), 256, 0, stream_>>>(
        dw.fourier_w, dw.fourier_b, f_raw, c_noise, Df);
    launch_layernorm_f32(f_raw, dw.fourier_ln_w, nullptr, f_ln, 1, Df, 1e-5f, stream_);
    linear_f32(cublas_, stream_, f_ln, dw.fourier_lin_w, nullptr, f_proj,
               1, Cs, Df, fast_mode_, weights_.fold_shadow, arena_);
    broadcast_add_row_kernel<<<static_cast<unsigned>((static_cast<size_t>(L) * Cs + 255) / 256), 256, 0, stream_>>>(
        d_s_cond, f_proj, L, Cs);

    for (int t = 0; t < 2; ++t) {
        ArenaScope ts(arena_);
        const auto& tr = dw.sc_trans[t];
        float* x_ln = arena_.alloc<float>(static_cast<size_t>(L) * Cs);
        float* h2 = arena_.alloc<float>(static_cast<size_t>(L) * 2 * tr.I);
        float* h = arena_.alloc<float>(static_cast<size_t>(L) * tr.I);
        launch_layernorm_f32(d_s_cond, tr.ln_w, tr.ln_b, x_ln, L, Cs, 1e-5f, stream_);
        linear_f32(cublas_, stream_, x_ln, tr.w1, nullptr, h2, L, 2 * tr.I, Cs, fast_mode_, weights_.fold_shadow, arena_);
        launch_swiglu_f32(h2, h, L, tr.I, stream_);
        linear_f32(cublas_, stream_, h, tr.w2, nullptr, d_s_cond, L, Cs, tr.I, fast_mode_, weights_.fold_shadow, arena_, /*beta=*/1.0f);
    }
}

void AtlasFoldEngine::run_diffusion_step_gpu(int L, int N_batch,
                                             const float* d_aatype,
                                             const float* d_seq_mask,
                                             const float* d_atom14_mask,
                                             const float* d_x_noisy,
                                             float t_hat,
                                             const float* d_s_cond,
                                             const float* d_pair_bias_f32,
                                             const float* d_enc_atom_bias,
                                             const float* d_dec_atom_bias,
                                             const float* d_atom_attn_mask,
                                             float* d_x_out) {
    ArenaScope sc(arena_);
    const auto& dw = weights_.fold_w.diff;
    const auto& fc = weights_.fold_cfg;
    const int Ca = fc.channel_a;
    const int Cs = fc.channel_s;
    const int Catom = fc.channel_atom;
    const int H = fc.num_heads_diff;
    const int hd = Ca / H;

    const float sd2 = kSigmaData * kSigmaData;
    const float th2 = t_hat * t_hat;
    const float c_in = 1.0f / std::sqrt(th2 + sd2);
    const float c_skip = sd2 / (th2 + sd2);
    const float c_out = t_hat * kSigmaData / std::sqrt(sd2 + th2);

    const size_t n_xyz = static_cast<size_t>(N_batch) * L * 14 * 3;
    float* r_noisy = arena_.alloc<float>(n_xyz);
    scale_kernel<<<static_cast<unsigned>((n_xyz + 255) / 256), 256, 0, stream_>>>(d_x_noisy, r_noisy, c_in, n_xyz);

    // 1. AtomEncoder (FP32)
    float* c_raw = arena_.alloc<float>(static_cast<size_t>(L) * 14 * Catom);
    float* c_atom = arena_.alloc<float>(static_cast<size_t>(L) * 14 * Catom);
    float* r_proj = arena_.alloc<float>(static_cast<size_t>(N_batch) * L * 14 * Catom);
    float* q_atom = arena_.alloc<float>(static_cast<size_t>(N_batch) * L * 14 * Catom);

    linear_f32(cublas_, stream_, d_aatype, dw.enc_embed_w, nullptr, c_raw,
               L, 14 * Catom, kNumRestypes, /*fast_mode=*/false, weights_.fold_shadow, arena_);
    linear_f32(cublas_, stream_, r_noisy, dw.enc_in_w, nullptr, r_proj,
               N_batch * L * 14, Catom, 3, /*fast_mode=*/false, weights_.fold_shadow, arena_);
    {
        size_t tot_q = static_cast<size_t>(N_batch) * L * 14 * Catom;
        init_atom_qc_kernel<<<static_cast<unsigned>((tot_q + 255) / 256), 256, 0, stream_>>>(
            c_raw, r_proj, d_atom14_mask, c_atom, q_atom, N_batch, L, Catom);
    }

    run_atom_stack(cublas_, stream_, dw.enc_blocks, q_atom, c_atom,
                   d_enc_atom_bias, d_atom_attn_mask, N_batch, L,
                   /*fast_mode=*/false, weights_.fold_shadow, arena_);
    {
        size_t tot_q = static_cast<size_t>(N_batch) * L * 14 * Catom;
        mask_atom_batched_kernel<<<static_cast<unsigned>((tot_q + 255) / 256), 256, 0, stream_>>>(
            q_atom, d_atom14_mask, N_batch, L, Catom);
    }

    // 2. Atom -> Residue pooling + proj_s_to_a
    float* a = arena_.alloc<float>(static_cast<size_t>(N_batch) * L * Ca);
    {
        ArenaScope sp(arena_);
        float* q_proj = arena_.alloc<float>(static_cast<size_t>(N_batch) * L * 14 * Ca);
        float* s_ln = arena_.alloc<float>(static_cast<size_t>(L) * Cs);
        float* s_proj = arena_.alloc<float>(static_cast<size_t>(L) * Ca);
        linear_f32(cublas_, stream_, q_atom, dw.proj_q_to_a_w, nullptr, q_proj,
                   N_batch * L * 14, Ca, Catom, fast_mode_, weights_.fold_shadow, arena_);
        launch_layernorm_f32(d_s_cond, dw.proj_s_to_a_ln_w, nullptr, s_ln, L, Cs, 1e-5f, stream_);
        linear_f32(cublas_, stream_, s_ln, dw.proj_s_to_a_w, nullptr, s_proj,
                   L, Ca, Cs, /*fast_mode=*/false, weights_.fold_shadow, arena_);
        size_t tot_a = static_cast<size_t>(N_batch) * L * Ca;
        pool_atom_to_res_kernel<<<static_cast<unsigned>((tot_a + 255) / 256), 256, 0, stream_>>>(
            q_proj, s_proj, d_atom14_mask, a, N_batch, L, Ca);
    }

    // 3. 12-block DiffusionTransformerStack (c_a=768, c_cond=384, H=16, hd=48)
    {
        ArenaScope sd(arena_);
        const int rows_a = N_batch * L;
        const size_t tot_a = static_cast<size_t>(rows_a) * Ca;
        float* a_mod = arena_.alloc<float>(tot_a);
        float* attn_out = arena_.alloc<float>(tot_a);
        float* ada_g = arena_.alloc<float>(static_cast<size_t>(L) * Ca);
        size_t g_stride = (N_batch > 1) ? static_cast<size_t>(L) * Ca : 0;

        for (int b = 0; b < fc.diff_blocks; ++b) {
            const auto& bw = dw.dit_blocks[b];
            {
                ArenaScope ed(arena_);
                run_adaln_f32(cublas_, stream_, a, d_s_cond, bw.adaln_a, a_mod,
                              rows_a, L, Ca, Cs, fast_mode_, weights_.fold_shadow, arena_);
                float* q_l = arena_.alloc<float>(tot_a);
                float* k_l = arena_.alloc<float>(tot_a);
                float* v_l = arena_.alloc<float>(tot_a);
                float* g_l = arena_.alloc<float>(tot_a);
                linear_f32(cublas_, stream_, a_mod, bw.q_w, bw.q_b, q_l, rows_a, Ca, Ca, fast_mode_, weights_.fold_shadow, arena_);
                linear_f32(cublas_, stream_, a_mod, bw.k_w, nullptr, k_l, rows_a, Ca, Ca, fast_mode_, weights_.fold_shadow, arena_);
                linear_f32(cublas_, stream_, a_mod, bw.v_w, nullptr, v_l, rows_a, Ca, Ca, fast_mode_, weights_.fold_shadow, arena_);
                linear_f32(cublas_, stream_, a_mod, bw.g_w, nullptr, g_l, rows_a, Ca, Ca, fast_mode_, weights_.fold_shadow, arena_);

                float* q_h = arena_.alloc<float>(tot_a);
                float* k_h = arena_.alloc<float>(tot_a);
                float* v_h = arena_.alloc<float>(tot_a);
                split_heads_batched_kernel<<<static_cast<unsigned>((tot_a + 255) / 256), 256, 0, stream_>>>(
                    q_l, q_h, N_batch, L, H, hd);
                split_heads_batched_kernel<<<static_cast<unsigned>((tot_a + 255) / 256), 256, 0, stream_>>>(
                    k_l, k_h, N_batch, L, H, hd);
                split_heads_batched_kernel<<<static_cast<unsigned>((tot_a + 255) / 256), 256, 0, stream_>>>(
                    v_l, v_h, N_batch, L, H, hd);

                size_t scores_n = static_cast<size_t>(N_batch) * H * L * L;
                float* scores = arena_.alloc<float>(scores_n);
                float scale = 1.0f / std::sqrt(static_cast<float>(hd));
                gemm_batched_auto(
                    cublas_, stream_, false, true,
                    L, L, hd,
                    q_h, hd, static_cast<int64_t>(L) * hd, tot_a,
                    k_h, hd, static_cast<int64_t>(L) * hd, tot_a,
                    scores, L, static_cast<int64_t>(L) * L,
                    N_batch * H, scale, 0.0f, fast_mode_, weights_.fold_shadow, arena_);

                int threads = (L <= 64) ? 64 : ((L <= 128) ? 128 : 256);
                const float* bias_b = d_pair_bias_f32 + static_cast<size_t>(b) * H * L * L;
                dit_attn_mask_bias_softmax_kernel<<<static_cast<unsigned>(N_batch * H * L), threads, 0, stream_>>>(
                    scores, bias_b, d_seq_mask, N_batch, H, L);

                float* ctx_h = arena_.alloc<float>(tot_a);
                gemm_batched_auto(
                    cublas_, stream_, false, false,
                    L, hd, L,
                    scores, L, static_cast<int64_t>(L) * L, scores_n,
                    v_h, hd, static_cast<int64_t>(L) * hd, tot_a,
                    ctx_h, hd, static_cast<int64_t>(L) * hd,
                    N_batch * H, 1.0f, 0.0f, fast_mode_, weights_.fold_shadow, arena_);

                merge_heads_gate_batched_kernel<<<static_cast<unsigned>((tot_a + 255) / 256), 256, 0, stream_>>>(
                    ctx_h, g_l, a_mod, N_batch, L, H, hd);
                linear_f32(cublas_, stream_, a_mod, bw.o_w, nullptr, attn_out,
                           rows_a, Ca, Ca, fast_mode_, weights_.fold_shadow, arena_);
            }

            linear_f32(cublas_, stream_, d_s_cond, bw.ada_out_w, bw.ada_out_b, ada_g,
                       L, Ca, Cs, fast_mode_, weights_.fold_shadow, arena_);
            launch_sigmoid_mul_resadd(a, ada_g, attn_out, tot_a, stream_, g_stride);

            run_cond_transition_resadd(cublas_, stream_, a, d_s_cond, bw.trans,
                                       rows_a, L, fast_mode_, weights_.fold_shadow, arena_);
        }
    }

    // 4. proj_a_to_q residual into q_atom + AtomDecoder
    {
        ArenaScope sp(arena_);
        float* a_ln = arena_.alloc<float>(static_cast<size_t>(N_batch) * L * Ca);
        launch_layernorm_f32(a, dw.proj_a_to_q_ln_w, nullptr, a_ln, N_batch * L, Ca, 1e-5f, stream_);
        linear_f32(cublas_, stream_, a_ln, dw.proj_a_to_q_w, nullptr, q_atom,
                   N_batch * L, 14 * Catom, Ca, fast_mode_, weights_.fold_shadow, arena_, /*beta=*/1.0f);
    }

    run_atom_stack(cublas_, stream_, dw.dec_blocks, q_atom, c_atom,
                   d_dec_atom_bias, d_atom_attn_mask, N_batch, L,
                   /*fast_mode=*/false, weights_.fold_shadow, arena_);

    float* q_ln = arena_.alloc<float>(static_cast<size_t>(N_batch) * L * 14 * Catom);
    float* r_update = arena_.alloc<float>(n_xyz);
    launch_layernorm_f32(q_atom, dw.dec_out_ln_w, dw.dec_out_ln_b, q_ln, N_batch * L * 14, Catom, 1e-5f, stream_);
    linear_f32(cublas_, stream_, q_ln, dw.dec_out_w, nullptr, r_update,
               N_batch * L * 14, 3, Catom, /*fast_mode=*/false, weights_.fold_shadow, arena_);

    // 5. EDM combine
    edm_combine_kernel<<<static_cast<unsigned>((n_xyz + 255) / 256), 256, 0, stream_>>>(
        d_x_noisy, r_update, d_atom14_mask, d_x_out, c_skip, c_out, N_batch, L);
}

void AtlasFoldEngine::run_diffusion_sampling_gpu(const AtlasFoldFeatures& feat,
                                                 const SamplingParams& params,
                                                 const float* d_aatype,
                                                 const float* d_seq_rel_pos,
                                                 const float* d_seq_mask,
                                                 const float* d_atom14_mask,
                                                 const float* d_s,
                                                 const float* d_z,
                                                 float* d_coords_out) {
    ArenaScope sc(arena_);
    const auto& fc = weights_.fold_cfg;
    const int L = feat.L_pad;
    const int W = L / 4;
    const int N = std::max(1, params.num_samples);
    const int chunk_sz = (params.chunk_size > 0) ? std::min(N, params.chunk_size) : N;
    const int num_steps = (params.num_steps > 0)
                              ? params.num_steps
                              : (fc.is_multimer ? 200 : (feat.L_unpad <= 512 ? 20 : (feat.L_unpad <= 1024 ? 30 : 100)));

    float* d_pair_bias_f32 = arena_.alloc<float>(static_cast<size_t>(fc.diff_blocks) * fc.num_heads_diff * L * L);
    run_pair_conditioning_gpu(d_z, d_seq_rel_pos, L, d_pair_bias_f32);

    const size_t atom_bias_sz = static_cast<size_t>(fc.atom_blocks) * W * fc.num_heads_atom * 56 * 168;
    float* d_enc_atom_bias = arena_.alloc<float>(atom_bias_sz);
    float* d_dec_atom_bias = arena_.alloc<float>(atom_bias_sz);
    float* d_atom_attn_mask = arena_.alloc<float>(static_cast<size_t>(W) * 56 * 168);
    run_atom_rel_pos_gpu(feat, d_aatype, L, d_enc_atom_bias, d_dec_atom_bias, d_atom_attn_mask);

    std::vector<double> sigmas(num_steps + 1);
    double inv_rho = 1.0 / static_cast<double>(params.rho);
    double smax_p = std::pow(static_cast<double>(params.sigma_max), inv_rho);
    double smin_p = std::pow(static_cast<double>(params.sigma_min), inv_rho);
    for (int s = 0; s <= num_steps; ++s) {
        double frac = static_cast<double>(s) / static_cast<double>(num_steps);
        double v = smax_p + frac * (smin_p - smax_p);
        sigmas[s] = std::pow(v, static_cast<double>(params.rho)) * static_cast<double>(kSigmaData);
    }

    std::mt19937_64 rng(params.seed ^ 0x9e3779b97f4a7c15ULL);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    const size_t sample_xyz = static_cast<size_t>(L) * 14 * 3;
    std::vector<float> h_x(static_cast<size_t>(N) * sample_xyz, 0.0f);
    std::vector<float> h_x_noisy(static_cast<size_t>(N) * sample_xyz, 0.0f);
    std::vector<float> h_x_denoised(static_cast<size_t>(N) * sample_xyz, 0.0f);

    float s0 = static_cast<float>(sigmas[0]);
    for (int n = 0; n < N; ++n) {
        for (int a = 0; a < L * 14; ++a) {
            if (feat.atom14_mask[a] > 0.5f) {
                for (int d = 0; d < 3; ++d) {
                    h_x[(static_cast<size_t>(n) * L * 14 + a) * 3 + d] = s0 * normal(rng);
                }
            }
        }
    }

    float* d_s_cond = arena_.alloc<float>(static_cast<size_t>(L) * fc.channel_s);
    float* d_x_noisy_chunk = arena_.alloc<float>(static_cast<size_t>(chunk_sz) * sample_xyz);
    float* d_x_out_chunk = arena_.alloc<float>(static_cast<size_t>(chunk_sz) * sample_xyz);

    for (int step = 1; step <= num_steps; ++step) {
        random_augment_host(h_x, feat.atom14_mask, N, L, rng);

        double sigma_tm = sigmas[step - 1];
        double sigma_t = sigmas[step];
        double gamma = (sigma_t > static_cast<double>(params.gamma_min)) ? static_cast<double>(params.gamma_0) : 0.0;
        double t_hat_d = sigma_tm * (1.0 + gamma);
        float t_hat = static_cast<float>(t_hat_d);
        double noise_var = static_cast<double>(params.noise_scale) * static_cast<double>(params.noise_scale) *
                           (t_hat_d * t_hat_d - sigma_tm * sigma_tm);
        float noise_std = static_cast<float>(std::sqrt(std::max(0.0, noise_var)));

        for (int n = 0; n < N; ++n) {
            for (int a = 0; a < L * 14; ++a) {
                size_t base = (static_cast<size_t>(n) * L * 14 + a) * 3;
                if (feat.atom14_mask[a] > 0.5f) {
                    for (int d = 0; d < 3; ++d) {
                        h_x_noisy[base + d] = h_x[base + d] + noise_std * normal(rng);
                    }
                } else {
                    h_x_noisy[base + 0] = 0.0f;
                    h_x_noisy[base + 1] = 0.0f;
                    h_x_noisy[base + 2] = 0.0f;
                }
            }
        }

        float c_noise = 0.25f * std::log(std::max(t_hat / kSigmaData, 1e-20f));
        run_single_conditioning_gpu(d_s, d_aatype, L, c_noise, d_s_cond);

        for (int st = 0; st < N; st += chunk_sz) {
            int cur_n = std::min(chunk_sz, N - st);
            HIP_CHECK(hipMemcpyAsync(
                d_x_noisy_chunk,
                h_x_noisy.data() + static_cast<size_t>(st) * sample_xyz,
                static_cast<size_t>(cur_n) * sample_xyz * sizeof(float),
                hipMemcpyHostToDevice, stream_));

            run_diffusion_step_gpu(L, cur_n, d_aatype, d_seq_mask, d_atom14_mask,
                                   d_x_noisy_chunk, t_hat, d_s_cond,
                                   d_pair_bias_f32,
                                   d_enc_atom_bias, d_dec_atom_bias, d_atom_attn_mask,
                                   d_x_out_chunk);

            HIP_CHECK(hipMemcpyAsync(
                h_x_denoised.data() + static_cast<size_t>(st) * sample_xyz,
                d_x_out_chunk,
                static_cast<size_t>(cur_n) * sample_xyz * sizeof(float),
                hipMemcpyDeviceToHost, stream_));
        }
        HIP_CHECK(hipStreamSynchronize(stream_));

        float step_coeff = static_cast<float>(static_cast<double>(params.step_scale) * (sigma_t - t_hat_d) / t_hat_d);
        size_t tot_xyz = static_cast<size_t>(N) * sample_xyz;
        for (size_t i = 0; i < tot_xyz; ++i) {
            h_x[i] = h_x_noisy[i] + step_coeff * (h_x_noisy[i] - h_x_denoised[i]);
        }
    }

    HIP_CHECK(hipMemcpyAsync(d_coords_out, h_x.data(),
                             static_cast<size_t>(N) * sample_xyz * sizeof(float),
                             hipMemcpyHostToDevice, stream_));
}

}  // namespace atlasfold
}  // namespace vprot
