#include "atlasfold_metal_engine.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace vprot {
namespace atlasfold {

namespace {

struct EmbedParams {
    uint32_t T;
    uint32_t D;
    uint32_t vocab_size;
};

struct LmHeadParams {
    uint32_t S;
    uint32_t H;
    uint32_t Dh;
    float rope_base;
};

struct LmSoftmaxParams {
    uint32_t H;
    uint32_t S;
};

struct LmAccumParams {
    uint32_t S;
    uint32_t D;
    float layer_weight;
    float eps;
};

struct GatherLmParams {
    uint32_t L;
    uint32_t S;
    uint32_t C;
};

struct PairDimParams {
    uint32_t L;
    uint32_t C;
    int32_t accumulate;
};

}  // namespace

void AtlasFoldEngine::run_lm_embedder_gpu(const AtlasFoldFeatures& feat,
                                          const metal::MetalSlice& d_lm_ids,
                                          const metal::MetalSlice& d_lm_pos,
                                          const metal::MetalSlice& d_lm_seq,
                                          const metal::MetalSlice& d_seq_tok_idx,
                                          const metal::MetalSlice& d_seq_mask,
                                          const metal::MetalSlice& d_pair_mask,
                                          const metal::MetalSlice& d_asym_id,
                                          const metal::MetalSlice& d_s_lm,
                                          const metal::MetalSlice& d_z_lm) {
    metal::MetalArenaScope sc(arena_);
    const auto& lmc = weights_.lm_cfg;
    const auto& fc = weights_.fold_cfg;
    const auto& lw_all = weights_.lm_w;
    const auto& fw = weights_.fold_w;

    const int S = feat.lm_S;
    const int L = feat.L_pad;
    const int D = lmc.d_model;      // 2304
    const int H = lmc.n_heads;      // 36
    const int Dh = lmc.d_head;      // 64
    const int F = lmc.ffn_dim;      // 6144
    const int c_z = fc.channel_z;   // 128
    const int c_lm = fc.channel_lm; // 768
    const float eps = lmc.ln_eps;
    const float inv_res_scale = lmc.scale_residue
                                    ? (1.0f / std::sqrt(static_cast<float>(lmc.n_layers) / 36.0f))
                                    : 1.0f;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(Dh));
    const bool use_f16_attn = fast_mode_ && ((S & 3) == 0) && ((Dh & 3) == 0) && (S >= 16);

    // Compute softmax(lm_layer_weights) directly from shared unified memory
    const float* lw_ptr = fw.lm_layer_weights.ptr<float>();
    std::vector<float> h_lw(lmc.n_layers + 1);
    for (int i = 0; i <= lmc.n_layers; ++i) h_lw[i] = lw_ptr[i];
    float mx = h_lw[0];
    for (float v : h_lw) mx = std::max(mx, v);
    double sum_w = 0.0;
    for (float& v : h_lw) {
        v = std::exp(v - mx);
        sum_w += v;
    }
    for (float& v : h_lw) v = static_cast<float>(v / sum_w);

    const metal::MetalSlice empty_slice{};

    auto d_lm_emb = arena_.alloc<float>(static_cast<size_t>(S) * D);
    auto d_lm_attn = arena_.alloc<float>(static_cast<size_t>(S) * S * c_z);

    auto d_x = arena_.alloc<float>(static_cast<size_t>(S) * D);
    auto d_ln = arena_.alloc<float>(static_cast<size_t>(S) * D);
    auto d_qkv = arena_.alloc<float>(static_cast<size_t>(S) * 3 * D);
    auto d_q_flat = arena_.alloc<float>(static_cast<size_t>(S) * D);
    auto d_k_flat = arena_.alloc<float>(static_cast<size_t>(S) * D);
    auto d_q_ln = arena_.alloc<float>(static_cast<size_t>(S) * D);
    auto d_k_ln = arena_.alloc<float>(static_cast<size_t>(S) * D);
    auto d_q_h = arena_.alloc<float>(static_cast<size_t>(H) * S * Dh);
    auto d_k_h = arena_.alloc<float>(static_cast<size_t>(H) * S * Dh);
    auto d_v_h = arena_.alloc<float>(static_cast<size_t>(H) * S * Dh);
    auto d_a_hss = arena_.alloc<float>(static_cast<size_t>(H) * S * S);
    auto d_a_clamped = arena_.alloc<float>(static_cast<size_t>(S) * S * H);
    auto d_ctx_h = arena_.alloc<float>(static_cast<size_t>(H) * S * Dh);
    auto d_fc1 = arena_.alloc<float>(static_cast<size_t>(S) * 2 * F);
    auto d_swiglu = arena_.alloc<float>(static_cast<size_t>(S) * F);

    bool was_batched = ctx_.in_batch();
    if (!was_batched) ctx_.begin_batch();

    ctx_.fill_zero(d_lm_emb, static_cast<size_t>(S) * D * sizeof(float));
    ctx_.fill_zero(d_lm_attn, static_cast<size_t>(S) * S * c_z * sizeof(float));

    // Step 0: Embed lookup + accumulate layer 0 into lm_emb
    {
        EmbedParams ep{static_cast<uint32_t>(S), static_cast<uint32_t>(D),
                       static_cast<uint32_t>(lmc.vocab_size)};
        ctx_.dispatch_1d("plm_embed_lookup_f32",
                         static_cast<size_t>(S) * D, 256,
                         {{d_lm_ids, 0}, {lw_all.embed_w, 1}, {d_x, 2}}, &ep, sizeof(ep), 3);

        LmAccumParams ap{static_cast<uint32_t>(S), static_cast<uint32_t>(D), h_lw[0], eps};
        uint32_t threads = (D >= 2048) ? 512 : 256;
        ctx_.dispatch_grid("atlas_lm_accum_ln_emb_f32",
                           static_cast<uint32_t>(S), 1, 1, threads, 1, 1,
                           {{d_x, 0}, {fw.ln_lm_emb_w, 1}, {fw.ln_lm_emb_b, 2}, {d_lm_emb, 3}},
                           &ap, sizeof(ap), 4);
    }

    const size_t tot_sd = static_cast<size_t>(S) * D;
    const size_t tot_rope = static_cast<size_t>(S) * H * (Dh / 2);
    LmHeadParams hp{static_cast<uint32_t>(S), static_cast<uint32_t>(H),
                    static_cast<uint32_t>(Dh), lmc.rope_base};
    LmSoftmaxParams sp{static_cast<uint32_t>(H), static_cast<uint32_t>(S)};
    uint32_t sm_threads = (S <= 64) ? 64 : ((S <= 128) ? 128 : 256);
    uint32_t accum_threads = (D >= 2048) ? 512 : 256;

    // 48 Transformer blocks (commit every 6 layers to stay well under macOS GPU watchdog)
    for (int l = 0; l < lmc.n_layers; ++l) {
        const auto& lw = lw_all.layers[l];

        // 1. Attention LN + QKV projection
        run_layernorm(d_x, lw.attn_ln_w, lw.attn_ln_b, d_ln, S, D, eps);
        run_linear_lm(d_ln, lw.qkv_w, d_qkv, S, 3 * D, D, fast_mode_);

        // 2. Split Q, K, V and apply Q/K LayerNorm (full D=2304, no bias)
        ctx_.dispatch_1d("atlas_lm_split_qkv_f32", tot_sd, 256,
                         {{d_qkv, 0}, {d_q_flat, 1}, {d_k_flat, 2}, {d_v_h, 3}},
                         &hp, sizeof(hp), 4);
        run_layernorm(d_q_flat, lw.q_ln_w, empty_slice, d_q_ln, S, D, eps);
        run_layernorm(d_k_flat, lw.k_ln_w, empty_slice, d_k_ln, S, D, eps);

        // 3. NeoX RoPE with explicit pos_id + transpose to [H, S, Dh]
        ctx_.dispatch_1d("atlas_lm_rope_transpose_f32", tot_rope, 256,
                         {{d_q_ln, 0}, {d_k_ln, 1}, {d_lm_pos, 2}, {d_q_h, 3}, {d_k_h, 4}},
                         &hp, sizeof(hp), 5);

        // 4. Pre-softmax attention logits: a[h, S, S] = (q_h @ k_h^T) * attn_scale
        if (use_f16_attn) {
            metal::MetalArenaScope asc(arena_);
            size_t n_q = static_cast<size_t>(H) * S * Dh;
            auto q_h16 = arena_.alloc<uint16_t>(n_q);
            auto k_h16 = arena_.alloc<uint16_t>(n_q);
            ctx_.cast_f32_to_f16(d_q_h, q_h16, n_q);
            ctx_.cast_f32_to_f16(d_k_h, k_h16, n_q);
            ctx_.gemm_batched(H, false, true, S, S, Dh,
                              q_h16, static_cast<size_t>(S) * Dh,
                              k_h16, static_cast<size_t>(S) * Dh,
                              d_a_hss, static_cast<size_t>(S) * S,
                              attn_scale, 0.0f, true);
        } else {
            ctx_.gemm_batched(H, false, true, S, S, Dh,
                              d_q_h, static_cast<size_t>(S) * Dh,
                              d_k_h, static_cast<size_t>(S) * Dh,
                              d_a_hss, static_cast<size_t>(S) * S,
                              attn_scale, 0.0f, false);
        }

        // 5. Fused seq_id mask + clamp(-100,100)/100 -> d_a_clamped[S,S,H] + softmax on d_a_hss
        ctx_.dispatch_grid("atlas_lm_mask_clamp_softmax_f32",
                           static_cast<uint32_t>(H * S), 1, 1, sm_threads, 1, 1,
                           {{d_a_hss, 0}, {d_a_clamped, 1}, {d_lm_seq, 2}},
                           &sp, sizeof(sp), 3);

        // 6. On-the-fly accumulate lm_attn[S*S, 128] += proj_lm_attn[l](d_a_clamped[S*S, 36])
        run_linear(d_a_clamped, fw.proj_lm_attn_w[l], empty_slice,
                   d_lm_attn, S * S, c_z, H, fast_mode_, /*beta=*/1.0f);

        // 7. Attention context: ctx[h, S, Dh] = a_probs[h, S, S] @ v_h[h, S, Dh]
        if (use_f16_attn) {
            metal::MetalArenaScope asc(arena_);
            size_t n_a = static_cast<size_t>(H) * S * S;
            size_t n_v = static_cast<size_t>(H) * S * Dh;
            auto a_h16 = arena_.alloc<uint16_t>(n_a);
            auto v_h16 = arena_.alloc<uint16_t>(n_v);
            ctx_.cast_f32_to_f16(d_a_hss, a_h16, n_a);
            ctx_.cast_f32_to_f16(d_v_h, v_h16, n_v);
            ctx_.gemm_batched(H, false, false, S, Dh, S,
                              a_h16, static_cast<size_t>(S) * S,
                              v_h16, static_cast<size_t>(S) * Dh,
                              d_ctx_h, static_cast<size_t>(S) * Dh,
                              1.0f, 0.0f, true);
        } else {
            ctx_.gemm_batched(H, false, false, S, Dh, S,
                              d_a_hss, static_cast<size_t>(S) * S,
                              d_v_h, static_cast<size_t>(S) * Dh,
                              d_ctx_h, static_cast<size_t>(S) * Dh,
                              1.0f, 0.0f, false);
        }

        // 8. Merge heads + out_proj + scaled residual add
        ctx_.dispatch_1d("atlas_lm_merge_heads_f32", tot_sd, 256,
                         {{d_ctx_h, 0}, {d_ln, 1}}, &hp, sizeof(hp), 2);
        run_linear_lm(d_ln, lw.out_proj_w, d_q_flat, S, D, D, fast_mode_);
        run_axpy_inplace(d_x, d_q_flat, inv_res_scale, tot_sd);

        // 9. FFN: LN -> fc1(2*F) -> SwiGLU -> fc2(D) + scaled residual add
        run_layernorm(d_x, lw.ffn_ln_w, lw.ffn_ln_b, d_ln, S, D, eps);
        run_linear_lm(d_ln, lw.fc1_w, d_fc1, S, 2 * F, D, fast_mode_);
        run_swiglu(d_fc1, d_swiglu, S, F);
        run_linear_lm(d_swiglu, lw.fc2_w, d_q_flat, S, D, F, fast_mode_);
        run_axpy_inplace(d_x, d_q_flat, inv_res_scale, tot_sd);

        // 10. Accumulate weighted layernorm_lm_emb(x) into d_lm_emb
        LmAccumParams ap{static_cast<uint32_t>(S), static_cast<uint32_t>(D), h_lw[l + 1], eps};
        ctx_.dispatch_grid("atlas_lm_accum_ln_emb_f32",
                           static_cast<uint32_t>(S), 1, 1, accum_threads, 1, 1,
                           {{d_x, 0}, {fw.ln_lm_emb_w, 1}, {fw.ln_lm_emb_b, 2}, {d_lm_emb, 3}},
                           &ap, sizeof(ap), 4);

        // Periodic commit every 4 LM layers so macOS GPU watchdog never fires on 48-layer 3B LM
        if (((l + 1) % 4) == 0 && (l + 1) < lmc.n_layers) {
            ctx_.commit_and_wait();
            ++batch_stats_.hits;
            ctx_.begin_batch();
        }
    }

    // Slice residue positions via seq_tok_idx: [S, D] -> [L, D] and [S, S, 128] -> [L, L, 128]
    auto d_emb_res = arena_.alloc<float>(static_cast<size_t>(L) * D);
    auto d_attn_res = arena_.alloc<float>(static_cast<size_t>(L) * L * c_z);
    {
        GatherLmParams gp_e{static_cast<uint32_t>(L), static_cast<uint32_t>(S), static_cast<uint32_t>(D)};
        ctx_.dispatch_1d("atlas_gather_lm_emb_f32", static_cast<size_t>(L) * D, 256,
                         {{d_lm_emb, 0}, {d_seq_tok_idx, 1}, {d_emb_res, 2}},
                         &gp_e, sizeof(gp_e), 3);

        GatherLmParams gp_a{static_cast<uint32_t>(L), static_cast<uint32_t>(S), static_cast<uint32_t>(c_z)};
        ctx_.dispatch_1d("atlas_gather_lm_attn_f32", static_cast<size_t>(L) * L * c_z, 256,
                         {{d_lm_attn, 0}, {d_seq_tok_idx, 1}, {d_attn_res, 2}},
                         &gp_a, sizeof(gp_a), 3);
    }

    // s_lm = lm_emb_to_s_lm(emb_res): LinearNoBias(2304, 768) -> ReLU -> LinearNoBias(768, 768)
    {
        auto d_tmp_s = arena_.alloc<float>(static_cast<size_t>(L) * c_lm);
        run_linear(d_emb_res, fw.lm_emb_to_s0_w, empty_slice, d_tmp_s, L, c_lm, D, fast_mode_);
        run_relu_inplace(d_tmp_s, static_cast<size_t>(L) * c_lm);
        run_linear(d_tmp_s, fw.lm_emb_to_s2_w, empty_slice, d_s_lm, L, c_lm, c_lm, fast_mode_);
    }

    // z_lm = lm_attn_to_z_lm(attn_res): LN(128) -> LinearNoBias(128,128) -> ReLU -> LinearNoBias(128,128)
    {
        auto d_tmp_z = arena_.alloc<float>(static_cast<size_t>(L) * L * c_z);
        run_layernorm(d_attn_res, fw.lm_attn_to_z_ln_w, fw.lm_attn_to_z_ln_b,
                      d_tmp_z, L * L, c_z, eps);
        run_linear(d_tmp_z, fw.lm_attn_to_z1_w, empty_slice, d_attn_res, L * L, c_z, c_z, fast_mode_);
        run_relu_inplace(d_attn_res, static_cast<size_t>(L) * L * c_z);
        run_linear(d_attn_res, fw.lm_attn_to_z3_w, empty_slice, d_z_lm, L * L, c_z, c_z, fast_mode_);
    }

    // Multimer extra intra-chain masking before lm_stack
    if (fc.is_multimer) {
        run_mask_rows_inplace(d_s_lm, d_seq_mask, L, c_lm);
        PairDimParams pm{static_cast<uint32_t>(L), static_cast<uint32_t>(c_z), 0};
        ctx_.dispatch_1d("atlas_mask_z_lm_intrachain_f32",
                         static_cast<size_t>(L) * L * c_z, 256,
                         {{d_z_lm, 0}, {d_asym_id, 1}, {d_pair_mask, 2}},
                         &pm, sizeof(pm), 3);
    }

    // Flush LM projections before 4-block LMStack and commit every 2 blocks (watchdog-safe)
    ctx_.commit_and_wait();
    ++batch_stats_.hits;
    ctx_.begin_batch();
    for (int b = 0; b < fc.lm_blocks; ++b) {
        run_pair_block_gpu(fw.lm_stack[b], d_s_lm, d_z_lm, d_seq_mask, d_pair_mask, L);
        if (((b + 1) % 2) == 0 && (b + 1) < fc.lm_blocks) {
            ctx_.commit_and_wait();
            ++batch_stats_.hits;
            ctx_.begin_batch();
        }
    }

    if (!was_batched) {
        ctx_.commit_and_wait();
        ++batch_stats_.hits;
    }
}

}  // namespace atlasfold
}  // namespace vprot
