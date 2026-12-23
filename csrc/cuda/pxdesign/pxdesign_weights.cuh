#pragma once

#include "cuda_utils.cuh"
#include "flash_pair_attn.cuh"
#include "pxdesign_types.hpp"
#include "tc_ops.cuh"

#include <string>
#include <vector>

namespace vprot {
namespace pxdesign {

struct PxAdaLNWeights {
    const float* ln_s_w = nullptr;     // [c_s] (create_offset=False)
    const float* lin_s_w = nullptr;    // [c_a, c_s]
    const float* lin_s_b = nullptr;    // [c_a]
    const float* lin_nb_s_w = nullptr; // [c_a, c_s]
};

struct PxTransitionWeights {
    const float* ln_w = nullptr;  // [c_in]
    const float* ln_b = nullptr;  // [c_in]
    const float* a_w = nullptr;   // [n*c_in, c_in]
    const float* b_w = nullptr;   // [n*c_in, c_in]
    const float* out_w = nullptr; // [c_in, n*c_in]
};

struct PxCondTransitionWeights {
    PxAdaLNWeights adaln;
    const float* a1_w = nullptr;  // [2*c_a, c_a]
    const float* a2_w = nullptr;  // [2*c_a, c_a]
    const float* b_w = nullptr;   // [c_a, 2*c_a]
    const float* s_w = nullptr;   // [c_a, c_s]
    const float* s_b = nullptr;   // [c_a]
};

struct PxDiffBlockWeights {
    PxAdaLNWeights ln_a;
    bool has_ln_kv = false;
    PxAdaLNWeights ln_kv;

    const float* q_w = nullptr;      // [c_a, c_a]
    const float* q_b = nullptr;      // [c_a]
    const float* k_w = nullptr;      // [c_a, c_a]
    const float* v_w = nullptr;      // [c_a, c_a]
    const float* g_w = nullptr;      // [c_a, c_a]
    const float* o_w = nullptr;      // [c_a, c_a]
    const float* ln_z_w = nullptr;   // [c_z] (create_offset=False)
    const float* lin_z_w = nullptr;  // [n_heads, c_z]
    const float* a_last_w = nullptr; // [c_a, c_s]
    const float* a_last_b = nullptr; // [c_a]

    PxCondTransitionWeights trans;
};

struct PxAtomEncWeights {
    const float* ref_pos_w = nullptr;    // [128, 3]
    const float* ref_charge_w = nullptr; // [128, 1]
    const float* f_w = nullptr;          // [128, 385] (ref_mask:1 + ref_element:128 + ref_atom_name_chars:256)
    const float* d_w = nullptr;          // [16, 3]
    const float* invd_w = nullptr;       // [16, 1]
    const float* v_w = nullptr;          // [16, 1]

    bool has_coords = false;
    const float* ln_s_w = nullptr;       // [384]
    const float* lin_s_w = nullptr;      // [128, 384]
    const float* ln_z_w = nullptr;       // [128]
    const float* lin_z_w = nullptr;      // [16, 128]
    const float* lin_r_w = nullptr;      // [128, 3]

    const float* cl_w = nullptr;         // [16, 128]
    const float* cm_w = nullptr;         // [16, 128]
    const float* mlp1_w = nullptr;       // [16, 16]
    const float* mlp3_w = nullptr;       // [16, 16]
    const float* mlp5_w = nullptr;       // [16, 16]

    std::vector<PxDiffBlockWeights> blocks;
    const float* q_out_w = nullptr;      // [c_token, 128]
};

struct PxAtomDecWeights {
    const float* a_in_w = nullptr;       // [128, 768]
    const float* ln_q_w = nullptr;       // [128] (create_offset=False)
    const float* out_w = nullptr;        // [3, 128]
    std::vector<PxDiffBlockWeights> blocks;
};

struct PxDesignWeights {
    // design_condition_embedder
    PxAtomEncWeights emb_atom_enc;       // 3 blocks, c_token=384, has_coords=false
    const float* emb_input_map_w = nullptr; // [449, 430]
    const float* emb_input_map_b = nullptr; // [449]
    const float* cond_templ_emb = nullptr;  // [65, 128]

    // diffusion_module.diffusion_conditioning
    const float* relpe_w = nullptr;      // [128, 139]
    const float* dc_ln_z_w = nullptr;    // [256]
    const float* dc_lin_z_w = nullptr;   // [128, 256]
    PxTransitionWeights dc_trans_z[2];
    const float* dc_ln_s_w = nullptr;    // [833]
    const float* dc_lin_s_w = nullptr;   // [384, 833]
    const float* dc_fourier_w = nullptr; // [256]
    const float* dc_fourier_b = nullptr; // [256]
    const float* dc_ln_n_w = nullptr;    // [256]
    const float* dc_lin_n_w = nullptr;   // [384, 256]
    PxTransitionWeights dc_trans_s[2];

    // diffusion_module core
    PxAtomEncWeights diff_atom_enc;      // 4 blocks, c_token=768, has_coords=true
    const float* dm_ln_s_w = nullptr;    // [384]
    const float* dm_lin_s_w = nullptr;   // [768, 384]
    std::vector<PxDiffBlockWeights> diff_tok_blocks; // 16 blocks, c_a=768, c_s=384, c_z=128
    const float* dm_ln_a_w = nullptr;    // [768]
    PxAtomDecWeights diff_atom_dec;      // 4 blocks, c_token=768
};

inline PxAdaLNWeights bind_adaln(const WeightSlab& slab, const std::string& pfx) {
    PxAdaLNWeights w;
    w.ln_s_w = slab.f32(pfx + "layernorm_s.weight");
    w.lin_s_w = slab.f32(pfx + "linear_s.weight");
    w.lin_s_b = slab.f32(pfx + "linear_s.bias");
    w.lin_nb_s_w = slab.f32(pfx + "linear_nobias_s.weight");
    return w;
}

inline PxTransitionWeights bind_transition(const WeightSlab& slab, const std::string& pfx) {
    PxTransitionWeights w;
    w.ln_w = slab.f32(pfx + "layernorm1.weight");
    w.ln_b = slab.f32(pfx + "layernorm1.bias");
    w.a_w = slab.f32(pfx + "linear_no_bias_a.weight");
    w.b_w = slab.f32(pfx + "linear_no_bias_b.weight");
    w.out_w = slab.f32(pfx + "linear_no_bias.weight");
    return w;
}

inline PxDiffBlockWeights bind_diff_block(const WeightSlab& slab, const std::string& pfx, bool cross_mode) {
    PxDiffBlockWeights w;
    const std::string apb = pfx + "attention_pair_bias.";
    w.ln_a = bind_adaln(slab, apb + "layernorm_a.");
    w.has_ln_kv = cross_mode;
    if (cross_mode) {
        w.ln_kv = bind_adaln(slab, apb + "layernorm_kv.");
    }
    w.q_w = slab.f32(apb + "attention.linear_q.weight");
    w.q_b = slab.f32(apb + "attention.linear_q.bias");
    w.k_w = slab.f32(apb + "attention.linear_k.weight");
    w.v_w = slab.f32(apb + "attention.linear_v.weight");
    w.g_w = slab.f32(apb + "attention.linear_g.weight");
    w.o_w = slab.f32(apb + "attention.linear_o.weight");
    w.ln_z_w = slab.f32(apb + "layernorm_z.weight");
    w.lin_z_w = slab.f32(apb + "linear_nobias_z.weight");
    w.a_last_w = slab.f32(apb + "linear_a_last.weight");
    w.a_last_b = slab.f32(apb + "linear_a_last.bias");

    const std::string ctb = pfx + "conditioned_transition_block.";
    w.trans.adaln = bind_adaln(slab, ctb + "adaln.");
    w.trans.a1_w = slab.f32(ctb + "linear_nobias_a1.weight");
    w.trans.a2_w = slab.f32(ctb + "linear_nobias_a2.weight");
    w.trans.b_w = slab.f32(ctb + "linear_nobias_b.weight");
    w.trans.s_w = slab.f32(ctb + "linear_s.weight");
    w.trans.s_b = slab.f32(ctb + "linear_s.bias");
    return w;
}

inline PxAtomEncWeights bind_atom_enc(const WeightSlab& slab, const std::string& pfx,
                                      int n_blocks, bool has_coords) {
    PxAtomEncWeights w;
    w.has_coords = has_coords;
    w.ref_pos_w = slab.f32(pfx + "linear_no_bias_ref_pos.weight");
    w.ref_charge_w = slab.f32(pfx + "linear_no_bias_ref_charge.weight");
    w.f_w = slab.f32(pfx + "linear_no_bias_f.weight");
    w.d_w = slab.f32(pfx + "linear_no_bias_d.weight");
    w.invd_w = slab.f32(pfx + "linear_no_bias_invd.weight");
    w.v_w = slab.f32(pfx + "linear_no_bias_v.weight");
    if (has_coords) {
        w.ln_s_w = slab.f32(pfx + "layernorm_s.weight");
        w.lin_s_w = slab.f32(pfx + "linear_no_bias_s.weight");
        w.ln_z_w = slab.f32(pfx + "layernorm_z.weight");
        w.lin_z_w = slab.f32(pfx + "linear_no_bias_z.weight");
        w.lin_r_w = slab.f32(pfx + "linear_no_bias_r.weight");
    }
    w.cl_w = slab.f32(pfx + "linear_no_bias_cl.weight");
    w.cm_w = slab.f32(pfx + "linear_no_bias_cm.weight");
    w.mlp1_w = slab.f32(pfx + "small_mlp.1.weight");
    w.mlp3_w = slab.f32(pfx + "small_mlp.3.weight");
    w.mlp5_w = slab.f32(pfx + "small_mlp.5.weight");
    w.blocks.resize(static_cast<size_t>(n_blocks));
    for (int i = 0; i < n_blocks; ++i) {
        w.blocks[i] = bind_diff_block(
            slab,
            pfx + "atom_transformer.diffusion_transformer.blocks." + std::to_string(i) + ".",
            /*cross_mode=*/true);
    }
    w.q_out_w = slab.f32(pfx + "linear_no_bias_q.weight");
    return w;
}

inline PxDesignWeights bind_pxdesign_weights(const WeightSlab& slab, const PxDesignConfig& cfg) {
    PxDesignWeights w;
    w.emb_atom_enc = bind_atom_enc(
        slab, "design_condition_embedder.input_embedder.atom_attention_encoder.",
        cfg.emb_atom_blocks, /*has_coords=*/false);
    w.emb_input_map_w = slab.f32("design_condition_embedder.input_embedder.input_map.weight");
    w.emb_input_map_b = slab.f32("design_condition_embedder.input_embedder.input_map.bias");
    w.cond_templ_emb = slab.f32("design_condition_embedder.condition_template_embedder.embedder.weight");

    const std::string dc = "diffusion_module.diffusion_conditioning.";
    w.relpe_w = slab.f32(dc + "relpe.linear_no_bias.weight");
    w.dc_ln_z_w = slab.f32(dc + "layernorm_z.weight");
    w.dc_lin_z_w = slab.f32(dc + "linear_no_bias_z.weight");
    w.dc_trans_z[0] = bind_transition(slab, dc + "transition_z1.");
    w.dc_trans_z[1] = bind_transition(slab, dc + "transition_z2.");
    w.dc_ln_s_w = slab.f32(dc + "layernorm_s.weight");
    w.dc_lin_s_w = slab.f32(dc + "linear_no_bias_s.weight");
    w.dc_fourier_w = slab.f32(dc + "fourier_embedding.w");
    w.dc_fourier_b = slab.f32(dc + "fourier_embedding.b");
    w.dc_ln_n_w = slab.f32(dc + "layernorm_n.weight");
    w.dc_lin_n_w = slab.f32(dc + "linear_no_bias_n.weight");
    w.dc_trans_s[0] = bind_transition(slab, dc + "transition_s1.");
    w.dc_trans_s[1] = bind_transition(slab, dc + "transition_s2.");

    w.diff_atom_enc = bind_atom_enc(
        slab, "diffusion_module.atom_attention_encoder.",
        cfg.diff_atom_enc_blocks, /*has_coords=*/true);
    w.dm_ln_s_w = slab.f32("diffusion_module.layernorm_s.weight");
    w.dm_lin_s_w = slab.f32("diffusion_module.linear_no_bias_s.weight");

    w.diff_tok_blocks.resize(static_cast<size_t>(cfg.diff_tok_blocks));
    for (int i = 0; i < cfg.diff_tok_blocks; ++i) {
        w.diff_tok_blocks[i] = bind_diff_block(
            slab,
            "diffusion_module.diffusion_transformer.blocks." + std::to_string(i) + ".",
            /*cross_mode=*/false);
    }
    w.dm_ln_a_w = slab.f32("diffusion_module.layernorm_a.weight");

    const std::string dec = "diffusion_module.atom_attention_decoder.";
    w.diff_atom_dec.a_in_w = slab.f32(dec + "linear_no_bias_a.weight");
    w.diff_atom_dec.ln_q_w = slab.f32(dec + "layernorm_q.weight");
    w.diff_atom_dec.out_w = slab.f32(dec + "linear_no_bias_out.weight");
    w.diff_atom_dec.blocks.resize(static_cast<size_t>(cfg.diff_atom_dec_blocks));
    for (int i = 0; i < cfg.diff_atom_dec_blocks; ++i) {
        w.diff_atom_dec.blocks[i] = bind_diff_block(
            slab,
            dec + "atom_transformer.diffusion_transformer.blocks." + std::to_string(i) + ".",
            /*cross_mode=*/true);
    }
    return w;
}

inline void build_pxdesign_fast_caches(WeightSlab& slab, const PxDesignWeights& w,
                                       const PxDesignConfig& cfg,
                                       BF16Shadow& shadow, FusedAttnCache& attn_cache,
                                       cudaStream_t stream) {
    slab.build_bf16_shadow(stream);
    shadow.f32_base = slab.raw_f32_base();
    shadow.f32_count = slab.raw_f32_count();
    shadow.bf16_base = slab.raw_bf16_base();
    attn_cache.clear();
    // Register all 16 token DiffusionTransformer layers (cross_attention_mode=false, hd=48, H=16)
    // for zero-overhead fused FlashAttention-2 with pre-packed FP16 pair bias!
    for (int i = 0; i < cfg.diff_tok_blocks; ++i) {
        const auto& blk = w.diff_tok_blocks[i];
        attn_cache.add(blk.q_w, blk.k_w, blk.v_w, blk.g_w, blk.o_w, nullptr,
                       cfg.c_token_diff, cfg.c_token_diff, cfg.c_token_diff, 0, stream);
    }
}

}  // namespace pxdesign
}  // namespace vprot
