#include "atlasfold_engine.cuh"

#include <algorithm>
#include <cmath>
#include <vector>

namespace vprot {
namespace atlasfold {

namespace {

// Embed lookup: out[s, d] = embed_w[ids[s], d]
__global__ void lm_embed_lookup_kernel(const int32_t* __restrict__ ids,
                                       const float* __restrict__ embed_w,
                                       float* __restrict__ out,
                                       int S, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(S) * D;
    if (idx < total) {
        int s = static_cast<int>(idx / D);
        int d = static_cast<int>(idx % D);
        int tok = ids[s];
        out[idx] = embed_w[static_cast<size_t>(tok) * D + d];
    }
}

// Split QKV [S, 3*D] -> q_flat[S, D], k_flat[S, D], v_h[H, S, Dh]
__global__ void lm_split_qkv_kernel(const float* __restrict__ qkv,
                                    float* __restrict__ q_flat,
                                    float* __restrict__ k_flat,
                                    float* __restrict__ v_h,
                                    int S, int H, int Dh) {
    int D = H * Dh;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(S) * D;
    if (idx < total) {
        int s = static_cast<int>(idx / D);
        int c = static_cast<int>(idx % D);
        int h = c / Dh;
        int d = c % Dh;
        const float* row = qkv + static_cast<size_t>(s) * (3 * D);
        q_flat[idx] = row[c];
        k_flat[idx] = row[D + c];
        v_h[(static_cast<size_t>(h) * S + s) * Dh + d] = row[2 * D + c];
    }
}

// Apply NeoX RoPE using explicit pos_id[S] and transpose [S, H, Dh] -> [H, S, Dh]
__global__ void lm_rope_transpose_kernel(const float* __restrict__ q_in,
                                         const float* __restrict__ k_in,
                                         const int32_t* __restrict__ pos_id,
                                         float* __restrict__ q_out,
                                         float* __restrict__ k_out,
                                         int S, int H, int Dh, float rope_base) {
    int half = Dh / 2;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(S) * H * half;
    if (idx < total) {
        int d = static_cast<int>(idx % half);
        size_t tmp = idx / half;
        int h = static_cast<int>(tmp % H);
        int s = static_cast<int>(tmp / H);

        float pos = static_cast<float>(pos_id[s]);
        float inv_freq = powf(rope_base, -2.0f * static_cast<float>(d) / static_cast<float>(Dh));
        float angle = pos * inv_freq;
        float ca = cosf(angle);
        float sa = sinf(angle);

        size_t in_base = (static_cast<size_t>(s) * H + h) * Dh;
        size_t out_base = (static_cast<size_t>(h) * S + s) * Dh;

        float q0 = q_in[in_base + d];
        float q1 = q_in[in_base + d + half];
        q_out[out_base + d] = q0 * ca - q1 * sa;
        q_out[out_base + d + half] = q1 * ca + q0 * sa;

        float k0 = k_in[in_base + d];
        float k1 = k_in[in_base + d + half];
        k_out[out_base + d] = k0 * ca - k1 * sa;
        k_out[out_base + d + half] = k1 * ca + k0 * sa;
    }
}

// Mask pre-softmax logits a[H, S, S] using seq_id[i] == seq_id[j],
// simultaneously write clamped/scaled logits [S, S, H] for proj_lm_attn AND softmax in-place on a[H, S, S]!
__global__ void lm_mask_clamp_and_softmax_kernel(float* __restrict__ a_hss,     // [H, S, S] in/out (softmax probs)
                                                 float* __restrict__ clamped_ssh,// [S, S, H] out (clamped logits/100)
                                                 const int32_t* __restrict__ seq_id,
                                                 int H, int S) {
    int row_idx = blockIdx.x;  // h * S + i
    if (row_idx >= H * S) return;
    int h = row_idx / S;
    int i = row_idx % S;
    int32_t sid_i = seq_id[i];
    float* ar = a_hss + static_cast<size_t>(row_idx) * S;

    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;

    float mx = -INFINITY;
    for (int j = threadIdx.x; j < S; j += blockDim.x) {
        bool valid = (sid_i == seq_id[j]);
        float val = ar[j];
        float cl = 0.0f;
        if (valid && isfinite(val)) {
            cl = fminf(fmaxf(val, -100.0f), 100.0f) * 0.01f;
        }
        clamped_ssh[(static_cast<size_t>(i) * S + j) * H + h] = cl;
        float masked_val = valid ? val : -INFINITY;
        ar[j] = masked_val;
        mx = fmaxf(mx, masked_val);
    }
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffff, mx, off));
    if (lane == 0) smem[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        mx = (lane < nwarps) ? smem[lane] : -INFINITY;
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffff, mx, off));
        if (lane == 0) smem[0] = mx;
    }
    __syncthreads();
    mx = smem[0];
    __syncthreads();

    float sum = 0.0f;
    for (int j = threadIdx.x; j < S; j += blockDim.x) {
        float v = ar[j];
        float e = isfinite(v) ? expf(v - mx) : 0.0f;
        ar[j] = e;
        sum += e;
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        sum = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
        if (lane == 0) smem[0] = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    }
    __syncthreads();
    float inv = smem[0];
    for (int j = threadIdx.x; j < S; j += blockDim.x) {
        ar[j] *= inv;
    }
}

// Transpose attention context [H, S, Dh] -> [S, H*Dh]
__global__ void lm_merge_heads_kernel(const float* __restrict__ ctx_h,
                                      float* __restrict__ out,
                                      int S, int H, int Dh) {
    int D = H * Dh;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(S) * D;
    if (idx < total) {
        int s = static_cast<int>(idx / D);
        int c = static_cast<int>(idx % D);
        int h = c / Dh;
        int d = c % Dh;
        out[idx] = ctx_h[(static_cast<size_t>(h) * S + s) * Dh + d];
    }
}

// Fused LayerNorm(x) * w_layer accumulated into lm_emb
__global__ void lm_accum_ln_emb_kernel(const float* __restrict__ x,
                                       const float* __restrict__ ln_w,
                                       const float* __restrict__ ln_b,
                                       float* __restrict__ lm_emb,
                                       float layer_weight,
                                       int S, int D, float eps) {
    int s = blockIdx.x;
    if (s >= S) return;
    const float* xr = x + static_cast<size_t>(s) * D;
    float* er = lm_emb + static_cast<size_t>(s) * D;

    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) sum += xr[i];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        sum = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
        if (lane == 0) smem[0] = sum / static_cast<float>(D);
    }
    __syncthreads();
    float mean = smem[0];
    __syncthreads();

    float vsum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float d = xr[i] - mean;
        vsum += d * d;
    }
    for (int off = 16; off > 0; off >>= 1) vsum += __shfl_down_sync(0xffffffff, vsum, off);
    if (lane == 0) smem[wid] = vsum;
    __syncthreads();
    if (wid == 0) {
        vsum = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) vsum += __shfl_down_sync(0xffffffff, vsum, off);
        if (lane == 0) smem[0] = rsqrtf(vsum / static_cast<float>(D) + eps);
    }
    __syncthreads();
    float inv_std = smem[0];

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = (xr[i] - mean) * inv_std * ln_w[i] + ln_b[i];
        er[i] += layer_weight * v;
    }
}

// Gather sequence token embeddings: dst[i, d] = src[seq_tok_idx[i], d]
__global__ void gather_lm_emb_kernel(const float* __restrict__ src,
                                     const int32_t* __restrict__ seq_tok_idx,
                                     float* __restrict__ dst,
                                     int L, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * D;
    if (idx < total) {
        int i = static_cast<int>(idx / D);
        int d = static_cast<int>(idx % D);
        int si = seq_tok_idx[i];
        dst[idx] = src[static_cast<size_t>(si) * D + d];
    }
}

// Gather sequence token pair attention: dst[i, j, c] = src[seq_tok_idx[i], seq_tok_idx[j], c]
__global__ void gather_lm_attn_kernel(const float* __restrict__ src,
                                      const int32_t* __restrict__ seq_tok_idx,
                                      float* __restrict__ dst,
                                      int L, int S, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * L * C;
    if (idx < total) {
        int c = static_cast<int>(idx % C);
        size_t ij = idx / C;
        int i = static_cast<int>(ij / L);
        int j = static_cast<int>(ij % L);
        int si = seq_tok_idx[i];
        int sj = seq_tok_idx[j];
        dst[idx] = src[(static_cast<size_t>(si) * S + sj) * C + c];
    }
}

// Multimer intra-chain mask on z_lm: z_lm[i, j, c] *= (asym_id[i] == asym_id[j]) * pair_mask[i, j]
__global__ void mask_z_lm_intrachain_kernel(float* __restrict__ z_lm,
                                            const int32_t* __restrict__ asym_id,
                                            const float* __restrict__ pair_mask,
                                            int L, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * L * C;
    if (idx < total) {
        size_t ij = idx / C;
        int i = static_cast<int>(ij / L);
        int j = static_cast<int>(ij % L);
        float m = (asym_id[i] == asym_id[j]) ? pair_mask[ij] : 0.0f;
        z_lm[idx] *= m;
    }
}

}  // namespace

void AtlasFoldEngine::run_lm_embedder_gpu(const AtlasFoldFeatures& feat,
                                          const int32_t* d_lm_ids,
                                          const int32_t* d_lm_pos,
                                          const int32_t* d_lm_seq,
                                          const int32_t* d_seq_tok_idx,
                                          const float* d_seq_mask,
                                          const float* d_pair_mask,
                                          const int32_t* d_asym_id,
                                          float* d_s_lm,
                                          float* d_z_lm) {
    ArenaScope sc(arena_);
    const auto& lmc = weights_.lm_cfg;
    const auto& fc = weights_.fold_cfg;
    const auto& lw_all = weights_.lm_w;
    const auto& fw = weights_.fold_w;

    const int S = feat.lm_S;
    const int L = feat.L_pad;
    const int D = lmc.d_model;     // 2304
    const int H = lmc.n_heads;     // 36
    const int Dh = lmc.d_head;     // 64
    const int F = lmc.ffn_dim;     // 6144
    const int c_z = fc.channel_z;  // 128
    const int c_lm = fc.channel_lm;// 768
    const float eps = lmc.ln_eps;
    const float inv_res_scale = lmc.scale_residue
                                    ? (1.0f / std::sqrt(static_cast<float>(lmc.n_layers) / 36.0f))
                                    : 1.0f;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(Dh));

    // Compute softmax(lm_layer_weights) on host (49 floats)
    std::vector<float> h_lw(lmc.n_layers + 1);
    CUDA_CHECK(cudaMemcpyAsync(h_lw.data(), fw.lm_layer_weights,
                               h_lw.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    float mx = h_lw[0];
    for (float v : h_lw) mx = std::max(mx, v);
    double sum_w = 0.0;
    for (float& v : h_lw) {
        v = std::exp(v - mx);
        sum_w += v;
    }
    for (float& v : h_lw) v = static_cast<float>(v / sum_w);

    // Accumulators (never materialize [48, 36, S, S]!)
    float* d_lm_emb = arena_.alloc<float>(static_cast<size_t>(S) * D);
    float* d_lm_attn = arena_.alloc<float>(static_cast<size_t>(S) * S * c_z);
    CUDA_CHECK(cudaMemsetAsync(d_lm_emb, 0, static_cast<size_t>(S) * D * sizeof(float), stream_));
    CUDA_CHECK(cudaMemsetAsync(d_lm_attn, 0, static_cast<size_t>(S) * S * c_z * sizeof(float), stream_));

    // Working buffers for 48-layer AtlasLM-3B
    float* d_x = arena_.alloc<float>(static_cast<size_t>(S) * D);
    float* d_ln = arena_.alloc<float>(static_cast<size_t>(S) * D);
    float* d_qkv = arena_.alloc<float>(static_cast<size_t>(S) * 3 * D);
    float* d_q_flat = arena_.alloc<float>(static_cast<size_t>(S) * D);
    float* d_k_flat = arena_.alloc<float>(static_cast<size_t>(S) * D);
    float* d_q_ln = arena_.alloc<float>(static_cast<size_t>(S) * D);
    float* d_k_ln = arena_.alloc<float>(static_cast<size_t>(S) * D);
    float* d_q_h = arena_.alloc<float>(static_cast<size_t>(H) * S * Dh);
    float* d_k_h = arena_.alloc<float>(static_cast<size_t>(H) * S * Dh);
    float* d_v_h = arena_.alloc<float>(static_cast<size_t>(H) * S * Dh);
    float* d_a_hss = arena_.alloc<float>(static_cast<size_t>(H) * S * S);
    float* d_a_clamped = arena_.alloc<float>(static_cast<size_t>(S) * S * H);
    float* d_ctx_h = arena_.alloc<float>(static_cast<size_t>(H) * S * Dh);
    float* d_fc1 = arena_.alloc<float>(static_cast<size_t>(S) * 2 * F);
    float* d_swiglu = arena_.alloc<float>(static_cast<size_t>(S) * F);

    // Step 0: Embed lookup + accumulate layer 0 into lm_emb
    {
        size_t tot = static_cast<size_t>(S) * D;
        lm_embed_lookup_kernel<<<(tot + 255) / 256, 256, 0, stream_>>>(
            d_lm_ids, lw_all.embed_w, d_x, S, D);
        lm_accum_ln_emb_kernel<<<S, 256, 0, stream_>>>(
            d_x, fw.ln_lm_emb_w, fw.ln_lm_emb_b, d_lm_emb, h_lw[0], S, D, eps);
    }

    // 48 Transformer blocks
    for (int l = 0; l < lmc.n_layers; ++l) {
        const auto& lw = lw_all.layers[l];

        // 1. Attention LN + QKV projection
        launch_layernorm_f32(d_x, lw.attn_ln_w, lw.attn_ln_b, d_ln, S, D, eps, stream_);
        linear_native_bf16w(cublas_, stream_, d_ln, lw.qkv_w, nullptr, d_qkv,
                            S, 3 * D, D, fast_mode_, arena_);

        // 2. Split Q, K, V and apply Q/K LayerNorm (full D=2304, no bias)
        size_t tot_sd = static_cast<size_t>(S) * D;
        lm_split_qkv_kernel<<<(tot_sd + 255) / 256, 256, 0, stream_>>>(
            d_qkv, d_q_flat, d_k_flat, d_v_h, S, H, Dh);
        launch_layernorm_f32(d_q_flat, lw.q_ln_w, nullptr, d_q_ln, S, D, eps, stream_);
        launch_layernorm_f32(d_k_flat, lw.k_ln_w, nullptr, d_k_ln, S, D, eps, stream_);

        // 3. NeoX RoPE with explicit pos_id + transpose to [H, S, Dh]
        size_t tot_rope = static_cast<size_t>(S) * H * (Dh / 2);
        lm_rope_transpose_kernel<<<(tot_rope + 255) / 256, 256, 0, stream_>>>(
            d_q_ln, d_k_ln, d_lm_pos, d_q_h, d_k_h, S, H, Dh, lmc.rope_base);

        // 4. Pre-softmax attention logits: a[h, S, S] = (q_h @ k_h^T) * attn_scale
        // Row-major: C[S, S] = A[S, Dh] @ B[S, Dh]^T => col-major: C^T[S, S] = B^T @ A
        {
            float beta0 = 0.0f;
            if (fast_mode_) {
                ArenaScope asc(arena_);
                size_t n_q = static_cast<size_t>(H) * S * Dh;
                __nv_bfloat16* q_b = arena_.alloc<__nv_bfloat16>(n_q);
                __nv_bfloat16* k_b = arena_.alloc<__nv_bfloat16>(n_q);
                launch_cast_f32_to_bf16(d_q_h, q_b, n_q, stream_);
                launch_cast_f32_to_bf16(d_k_h, k_b, n_q, stream_);
                CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                    cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                    S, S, Dh, &attn_scale,
                    k_b, CUDA_R_16BF, Dh, static_cast<long long>(S) * Dh,
                    q_b, CUDA_R_16BF, Dh, static_cast<long long>(S) * Dh,
                    &beta0,
                    d_a_hss, CUDA_R_32F, S, static_cast<long long>(S) * S,
                    H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            } else {
                CUBLAS_CHECK(cublasSgemmStridedBatched(
                    cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                    S, S, Dh, &attn_scale,
                    d_k_h, Dh, static_cast<long long>(S) * Dh,
                    d_q_h, Dh, static_cast<long long>(S) * Dh,
                    &beta0,
                    d_a_hss, S, static_cast<long long>(S) * S,
                    H));
            }
        }

        // 5. Fused seq_id mask + clamp(-100,100)/100 -> d_a_clamped[S,S,H] + in-place softmax on d_a_hss
        {
            int threads = (S <= 64) ? 64 : ((S <= 128) ? 128 : 256);
            lm_mask_clamp_and_softmax_kernel<<<H * S, threads, 0, stream_>>>(
                d_a_hss, d_a_clamped, d_lm_seq, H, S);
        }

        // 6. On-the-fly accumulate lm_attn[S*S, 128] += proj_lm_attn[l](d_a_clamped[S*S, 36])
        linear_f32(cublas_, stream_, d_a_clamped, fw.proj_lm_attn_w[l], nullptr,
                   d_lm_attn, S * S, c_z, H, fast_mode_, weights_.fold_shadow, arena_, /*beta=*/1.0f);

        // 7. Attention context: ctx[h, S, Dh] = a_probs[h, S, S] @ v_h[h, S, Dh]
        // Row-major: C[S, Dh] = A[S, S] @ B[S, Dh] => col-major: C^T[Dh, S] = B_cm[Dh, S] @ A_cm[S, S]
        {
            float alpha1 = 1.0f, beta0 = 0.0f;
            if (fast_mode_) {
                ArenaScope asc(arena_);
                size_t n_a = static_cast<size_t>(H) * S * S;
                size_t n_v = static_cast<size_t>(H) * S * Dh;
                __nv_bfloat16* a_b = arena_.alloc<__nv_bfloat16>(n_a);
                __nv_bfloat16* v_b = arena_.alloc<__nv_bfloat16>(n_v);
                launch_cast_f32_to_bf16(d_a_hss, a_b, n_a, stream_);
                launch_cast_f32_to_bf16(d_v_h, v_b, n_v, stream_);
                CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                    cublas_, CUBLAS_OP_N, CUBLAS_OP_N,
                    Dh, S, S, &alpha1,
                    v_b, CUDA_R_16BF, Dh, static_cast<long long>(S) * Dh,
                    a_b, CUDA_R_16BF, S, static_cast<long long>(S) * S,
                    &beta0,
                    d_ctx_h, CUDA_R_32F, Dh, static_cast<long long>(S) * Dh,
                    H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            } else {
                CUBLAS_CHECK(cublasSgemmStridedBatched(
                    cublas_, CUBLAS_OP_N, CUBLAS_OP_N,
                    Dh, S, S, &alpha1,
                    d_v_h, Dh, static_cast<long long>(S) * Dh,
                    d_a_hss, S, static_cast<long long>(S) * S,
                    &beta0,
                    d_ctx_h, Dh, static_cast<long long>(S) * Dh,
                    H));
            }
        }

        // 8. Merge heads + out_proj + scaled residual add
        lm_merge_heads_kernel<<<(tot_sd + 255) / 256, 256, 0, stream_>>>(d_ctx_h, d_ln, S, H, Dh);
        linear_native_bf16w(cublas_, stream_, d_ln, lw.out_proj_w, nullptr, d_q_flat,
                            S, D, D, fast_mode_, arena_);
        launch_axpy_inplace(d_x, d_q_flat, inv_res_scale, tot_sd, stream_);

        // 9. FFN: LN -> fc1(2*F) -> SwiGLU -> fc2(D) + scaled residual add
        launch_layernorm_f32(d_x, lw.ffn_ln_w, lw.ffn_ln_b, d_ln, S, D, eps, stream_);
        linear_native_bf16w(cublas_, stream_, d_ln, lw.fc1_w, nullptr, d_fc1,
                            S, 2 * F, D, fast_mode_, arena_);
        launch_swiglu_f32(d_fc1, d_swiglu, S, F, stream_);
        linear_native_bf16w(cublas_, stream_, d_swiglu, lw.fc2_w, nullptr, d_q_flat,
                            S, D, F, fast_mode_, arena_);
        launch_axpy_inplace(d_x, d_q_flat, inv_res_scale, tot_sd, stream_);

        // 10. Accumulate weighted layernorm_lm_emb(x) into d_lm_emb
        lm_accum_ln_emb_kernel<<<S, 256, 0, stream_>>>(
            d_x, fw.ln_lm_emb_w, fw.ln_lm_emb_b, d_lm_emb, h_lw[l + 1], S, D, eps);
    }

    // Slice residue positions via seq_tok_idx: [S, D] -> [L, D] and [S, S, 128] -> [L, L, 128]
    float* d_emb_res = arena_.alloc<float>(static_cast<size_t>(L) * D);
    float* d_attn_res = arena_.alloc<float>(static_cast<size_t>(L) * L * c_z);
    {
        size_t tot_e = static_cast<size_t>(L) * D;
        gather_lm_emb_kernel<<<(tot_e + 255) / 256, 256, 0, stream_>>>(
            d_lm_emb, d_seq_tok_idx, d_emb_res, L, D);
        size_t tot_a = static_cast<size_t>(L) * L * c_z;
        gather_lm_attn_kernel<<<(tot_a + 255) / 256, 256, 0, stream_>>>(
            d_lm_attn, d_seq_tok_idx, d_attn_res, L, S, c_z);
    }

    // s_lm = lm_emb_to_s_lm(emb_res): LinearNoBias(2304, 768) -> ReLU -> LinearNoBias(768, 768)
    {
        float* d_tmp_s = arena_.alloc<float>(static_cast<size_t>(L) * c_lm);
        linear_f32(cublas_, stream_, d_emb_res, fw.lm_emb_to_s0_w, nullptr, d_tmp_s,
                   L, c_lm, D, fast_mode_, weights_.fold_shadow, arena_);
        launch_relu_inplace(d_tmp_s, static_cast<size_t>(L) * c_lm, stream_);
        linear_f32(cublas_, stream_, d_tmp_s, fw.lm_emb_to_s2_w, nullptr, d_s_lm,
                   L, c_lm, c_lm, fast_mode_, weights_.fold_shadow, arena_);
    }

    // z_lm = lm_attn_to_z_lm(attn_res): LN(128) -> LinearNoBias(128,128) -> ReLU -> LinearNoBias(128,128)
    {
        float* d_tmp_z = arena_.alloc<float>(static_cast<size_t>(L) * L * c_z);
        launch_layernorm_f32(d_attn_res, fw.lm_attn_to_z_ln_w, fw.lm_attn_to_z_ln_b,
                             d_tmp_z, L * L, c_z, eps, stream_);
        linear_f32(cublas_, stream_, d_tmp_z, fw.lm_attn_to_z1_w, nullptr, d_attn_res,
                   L * L, c_z, c_z, fast_mode_, weights_.fold_shadow, arena_);
        launch_relu_inplace(d_attn_res, static_cast<size_t>(L) * L * c_z, stream_);
        linear_f32(cublas_, stream_, d_attn_res, fw.lm_attn_to_z3_w, nullptr, d_z_lm,
                   L * L, c_z, c_z, fast_mode_, weights_.fold_shadow, arena_);
    }

    // Multimer extra intra-chain masking before lm_stack (model_multimer.py:570-574)
    if (fc.is_multimer) {
        launch_mask_rows_inplace(d_s_lm, d_seq_mask, L, c_lm, stream_);
        size_t tot_z = static_cast<size_t>(L) * L * c_z;
        mask_z_lm_intrachain_kernel<<<(tot_z + 255) / 256, 256, 0, stream_>>>(
            d_z_lm, d_asym_id, d_pair_mask, L, c_z);
    }

    // Run 4-block LMStack
    for (int b = 0; b < fc.lm_blocks; ++b) {
        run_pair_block_gpu(fw.lm_stack[b], d_s_lm, d_z_lm, d_seq_mask, d_pair_mask, L);
    }
}

}  // namespace atlasfold
}  // namespace vprot
