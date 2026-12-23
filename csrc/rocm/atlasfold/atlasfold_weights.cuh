#pragma once

#include "atlasfold_common.cuh"
#include "atlasfold_types.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace vprot {
namespace atlasfold {

struct AtlasLmLayerWeights {
    const float* attn_ln_w = nullptr;
    const float* attn_ln_b = nullptr;
    const __hip_bfloat16* qkv_w = nullptr;      // [3*D, D]
    const float* q_ln_w = nullptr;
    const float* k_ln_w = nullptr;
    const __hip_bfloat16* out_proj_w = nullptr; // [D, D]
    const float* ffn_ln_w = nullptr;
    const float* ffn_ln_b = nullptr;
    const __hip_bfloat16* fc1_w = nullptr;      // [2*F, D]
    const __hip_bfloat16* fc2_w = nullptr;      // [D, F]
};

struct AtlasLmWeights {
    const float* embed_w = nullptr;             // [vocab, D] FP32
    std::vector<AtlasLmLayerWeights> layers;
};

struct TransitionWeights {
    const float* ln_w = nullptr;
    const float* ln_b = nullptr;
    const float* w1 = nullptr;                  // [2*I, C]
    const float* w2 = nullptr;                  // [C, I]
    int C = 0;
    int I = 0;
};

struct TriMulWeights {
    const float* ln_in_w = nullptr;
    const float* ln_in_b = nullptr;
    const float* linear_in_w = nullptr;         // [2*C, C]
    const float* linear_g_in_w = nullptr;       // [2*C, C]
    const float* ln_out_w = nullptr;
    const float* ln_out_b = nullptr;
    const float* linear_out_w = nullptr;        // [C, C]
    const float* linear_g_out_w = nullptr;      // [C, C]
};

struct TriAttnWeights {
    const float* ln_w = nullptr;
    const float* ln_b = nullptr;
    const float* linear_bias_w = nullptr;       // [H, C]
    const float* linear_qkv_w = nullptr;        // [3*C, C]
    const float* linear_out_w = nullptr;        // [C, C]
    const float* linear_g_w = nullptr;          // [C, C]
};

struct PairwiseProdDiffWeights {
    const float* ln_w = nullptr;
    const float* ln_b = nullptr;
    const float* linear_in_w = nullptr;         // [2*Cz, Cs]
    const float* linear_in_b = nullptr;         // [2*Cz]
    const float* linear_out_w = nullptr;        // [Cz, 2*Cz]
};

struct SelfAttnPairBiasWeights {
    const float* p2s_ln_w = nullptr;
    const float* p2s_ln_b = nullptr;
    const float* p2s_w = nullptr;               // [H, Cz]
    const float* ln_a_w = nullptr;
    const float* ln_a_b = nullptr;
    const float* q_w = nullptr;                 // [Cs, Cs]
    const float* q_b = nullptr;                 // [Cs]
    const float* k_w = nullptr;                 // [Cs, Cs]
    const float* v_w = nullptr;                 // [Cs, Cs]
    const float* g_w = nullptr;                 // [Cs, Cs]
    const float* o_w = nullptr;                 // [Cs, Cs]
};

struct PairBlockWeights {
    bool has_single_to_pair = false;
    bool has_pair_to_single = false;
    int c_s = 0;
    int c_z = 128;
    int num_heads_attn = 8;
    int num_heads_tri = 4;

    PairwiseProdDiffWeights s2p;
    TriMulWeights tri_mul_out;
    TriMulWeights tri_mul_in;
    TriAttnWeights tri_attn_start;
    TriAttnWeights tri_attn_end;
    TransitionWeights trans_z;
    SelfAttnPairBiasWeights attn_s;
    TransitionWeights trans_s;
};

struct AdaLNWeights {
    const float* ln_cond_w = nullptr;
    const float* g_w = nullptr;                 // [Ca, Ccond]
    const float* g_b = nullptr;                 // [Ca]
    const float* bias_w = nullptr;              // [Ca, Ccond]
};

struct CondTransitionWeights {
    AdaLNWeights adaln;
    const float* swiglu_w = nullptr;            // [2*I, Ca]
    const float* g_w = nullptr;                 // [Ca, Ccond]
    const float* g_b = nullptr;                 // [Ca]
    const float* out_w = nullptr;               // [Ca, I]
    int c_a = 0;
    int c_cond = 0;
    int I = 0;
};

struct AtomBlockWeights {
    AdaLNWeights adaln_q;
    AdaLNWeights adaln_k;
    const float* q_w = nullptr;
    const float* q_b = nullptr;
    const float* k_w = nullptr;
    const float* v_w = nullptr;
    const float* g_w = nullptr;
    const float* o_w = nullptr;
    const float* ada_out_w = nullptr;
    const float* ada_out_b = nullptr;
    CondTransitionWeights trans;
};

struct DiTBlockWeights {
    AdaLNWeights adaln_a;
    const float* q_w = nullptr;                 // [768, 768]
    const float* q_b = nullptr;                 // [768]
    const float* k_w = nullptr;
    const float* v_w = nullptr;
    const float* g_w = nullptr;
    const float* o_w = nullptr;
    const float* ada_out_w = nullptr;           // [768, 384]
    const float* ada_out_b = nullptr;           // [768]
    CondTransitionWeights trans;
};

struct DiffusionHeadWeights {
    const float* atom_rel_pos = nullptr;        // [21, 14*14*4]
    const float* sc_ln_w = nullptr;
    const float* sc_lin_w = nullptr;
    const float* fourier_w = nullptr;
    const float* fourier_b = nullptr;
    const float* fourier_ln_w = nullptr;
    const float* fourier_lin_w = nullptr;
    TransitionWeights sc_trans[2];

    const float* pc_ln_w = nullptr;
    const float* pc_lin_w = nullptr;
    TransitionWeights pc_trans[2];
    const float* pc_bias_ln_w = nullptr;
    const float* pc_bias_lin_w = nullptr;

    const float* enc_embed_w = nullptr;
    const float* enc_in_w = nullptr;
    const float* enc_pair_bias_w = nullptr;
    std::vector<AtomBlockWeights> enc_blocks;

    const float* proj_q_to_a_w = nullptr;
    const float* proj_s_to_a_ln_w = nullptr;
    const float* proj_s_to_a_w = nullptr;

    std::vector<DiTBlockWeights> dit_blocks;

    const float* proj_a_to_q_ln_w = nullptr;
    const float* proj_a_to_q_w = nullptr;

    const float* dec_pair_bias_w = nullptr;
    std::vector<AtomBlockWeights> dec_blocks;
    const float* dec_out_ln_w = nullptr;
    const float* dec_out_ln_b = nullptr;
    const float* dec_out_w = nullptr;
};

struct TemplateModuleWeights {
    const float* linear_template_w = nullptr;
    const float* proj_z_ln_w = nullptr;
    const float* proj_z_ln_b = nullptr;
    const float* proj_z_w = nullptr;
    std::vector<PairBlockWeights> blocks;
    const float* ln_out_w = nullptr;
    const float* ln_out_b = nullptr;
    const float* linear_out_w = nullptr;
};

struct ConfidenceHeadWeights {
    bool is_multimer = false;
    const float* embed_aa_w = nullptr;
    const float* linear_dist_w = nullptr;
    const float* proj_s_ln_w = nullptr;
    const float* proj_s_ln_b = nullptr;
    const float* proj_s_w = nullptr;

    std::vector<PairBlockWeights> single_stack;
    std::vector<PairBlockWeights> pair_stack;
    std::vector<PairBlockWeights> shared_stack;

    const float* plddt_ln_w = nullptr;
    const float* plddt_ln_b = nullptr;
    const float* plddt_w = nullptr;
    const float* exp_res_ln_w = nullptr;
    const float* exp_res_ln_b = nullptr;
    const float* exp_res_w = nullptr;
    const float* pae_ln_w = nullptr;
    const float* pae_ln_b = nullptr;
    const float* pae_w = nullptr;
    const float* pde_ln_w = nullptr;
    const float* pde_ln_b = nullptr;
    const float* pde_w = nullptr;
};

struct AtlasFoldModelWeights {
    const float* lm_layer_weights = nullptr;
    const float* s_init_w = nullptr;
    const float* z_init_w = nullptr;
    const float* z_rel_pos_w = nullptr;
    const float* recycle_s_ln_w = nullptr;
    const float* recycle_s_ln_b = nullptr;
    const float* recycle_s_w = nullptr;
    const float* recycle_z_ln_w = nullptr;
    const float* recycle_z_ln_b = nullptr;
    const float* recycle_z_w = nullptr;

    const float* ln_lm_emb_w = nullptr;
    const float* ln_lm_emb_b = nullptr;
    const float* lm_emb_to_s0_w = nullptr;
    const float* lm_emb_to_s2_w = nullptr;
    std::vector<const float*> proj_lm_attn_w;
    const float* lm_attn_to_z_ln_w = nullptr;
    const float* lm_attn_to_z_ln_b = nullptr;
    const float* lm_attn_to_z1_w = nullptr;
    const float* lm_attn_to_z3_w = nullptr;

    std::vector<PairBlockWeights> lm_stack;
    const float* proj_s_lm_ln_w = nullptr;
    const float* proj_s_lm_ln_b = nullptr;
    const float* proj_s_lm_w = nullptr;
    const float* proj_z_lm_ln_w = nullptr;
    const float* proj_z_lm_ln_b = nullptr;
    const float* proj_z_lm_w = nullptr;

    std::vector<PairBlockWeights> main_stack;
    TemplateModuleWeights tmpl;
    const float* distogram_w = nullptr;
    DiffusionHeadWeights diff;
    ConfidenceHeadWeights conf;
};

struct AtlasFoldWeightsBundle {
    AtlasLMConfig lm_cfg;
    AtlasFoldConfig fold_cfg;
    NativeBf16Slab lm_slab;
    WeightSlab fold_slab;
    FoldLowShadow fold_shadow;

    AtlasLmWeights lm_w;
    AtlasFoldModelWeights fold_w;

    void release() {
        fold_shadow.clear();
        fold_slab.release();
        lm_slab.release();
    }

    void load(const std::string& lm_cudw_path,
              const std::string& fold_cudw_path,
              bool fast_mode,
              hipStream_t stream) {
        release();
        lm_slab.load(lm_cudw_path, stream);
        fold_slab.load(fold_cudw_path, stream);

        parse_lm_weights(stream);
        parse_fold_weights();

        if (fast_mode) {
            fold_shadow.use_fp16 = vprot::rocm_prefer_fp16_fast();
            if (fold_shadow.use_fp16) {
                fold_slab.build_fp16_shadow(stream);
                fold_shadow.fp16.f32_base = fold_slab.raw_f32_base();
                fold_shadow.fp16.f32_count = fold_slab.raw_f32_count();
                fold_shadow.fp16.fp16_base = fold_slab.raw_fp16_base();
            } else {
                fold_slab.build_bf16_shadow(stream);
                fold_shadow.bf16.f32_base = fold_slab.raw_f32_base();
                fold_shadow.bf16.f32_count = fold_slab.raw_f32_count();
                fold_shadow.bf16.bf16_base = fold_slab.raw_bf16_base();
            }
        }
        HIP_CHECK(hipStreamSynchronize(stream));
    }

private:
    void parse_lm_weights(hipStream_t stream) {
        if (lm_slab.has("plm_config")) {
            const auto& tv = lm_slab.get("plm_config");
            int32_t meta[8] = {0};
            HIP_CHECK(hipMemcpy(meta, tv.i32(), 8 * sizeof(int32_t), hipMemcpyDeviceToHost));
            lm_cfg.d_model = meta[0];
            lm_cfg.n_layers = meta[1];
            lm_cfg.n_heads = meta[2];
            lm_cfg.d_head = meta[3];
            lm_cfg.ffn_dim = meta[4];
            lm_cfg.vocab_size = meta[5];
            lm_cfg.scale_residue = (meta[6] != 0);
            lm_cfg.rope_base = (meta[7] > 0) ? static_cast<float>(meta[7]) : 10000.0f;
        }
        lm_w.embed_w = lm_slab.get_or_cast_f32("embed.weight", stream);
        lm_w.layers.resize(lm_cfg.n_layers);
        for (int l = 0; l < lm_cfg.n_layers; ++l) {
            std::string p = "transformer.blocks." + std::to_string(l) + ".";
            auto& lw = lm_w.layers[l];
            lw.attn_ln_w = lm_slab.get_or_cast_f32(p + "attn.layernorm_qkv.0.weight", stream);
            lw.attn_ln_b = lm_slab.get_or_cast_f32(p + "attn.layernorm_qkv.0.bias", stream);
            lw.qkv_w = lm_slab.bf16(p + "attn.layernorm_qkv.1.weight");
            lw.q_ln_w = lm_slab.get_or_cast_f32(p + "attn.q_ln.weight", stream);
            lw.k_ln_w = lm_slab.get_or_cast_f32(p + "attn.k_ln.weight", stream);
            lw.out_proj_w = lm_slab.bf16(p + "attn.out_proj.weight");
            lw.ffn_ln_w = lm_slab.get_or_cast_f32(p + "ffn.0.weight", stream);
            lw.ffn_ln_b = lm_slab.get_or_cast_f32(p + "ffn.0.bias", stream);
            lw.fc1_w = lm_slab.bf16(p + "ffn.1.weight");
            lw.fc2_w = lm_slab.bf16(p + "ffn.3.weight");
        }
    }

    TransitionWeights load_transition(const std::string& prefix, int C, int I) const {
        TransitionWeights t;
        t.C = C;
        t.I = I;
        t.ln_w = fold_slab.f32(prefix + ".0.weight");
        t.ln_b = fold_slab.f32(prefix + ".0.bias");
        t.w1 = fold_slab.f32(prefix + ".1.linear.weight");
        t.w2 = fold_slab.f32(prefix + ".2.weight");
        return t;
    }

    TriMulWeights load_trimul(const std::string& prefix) const {
        TriMulWeights m;
        m.ln_in_w = fold_slab.f32(prefix + ".layernorm_in.weight");
        m.ln_in_b = fold_slab.f32(prefix + ".layernorm_in.bias");
        m.linear_in_w = fold_slab.f32(prefix + ".linear_in.weight");
        m.linear_g_in_w = fold_slab.f32(prefix + ".linear_g_in.weight");
        m.ln_out_w = fold_slab.f32(prefix + ".layernorm_out.weight");
        m.ln_out_b = fold_slab.f32(prefix + ".layernorm_out.bias");
        m.linear_out_w = fold_slab.f32(prefix + ".linear_out.weight");
        m.linear_g_out_w = fold_slab.f32(prefix + ".linear_g_out.weight");
        return m;
    }

    TriAttnWeights load_triattn(const std::string& prefix) const {
        TriAttnWeights a;
        a.ln_w = fold_slab.f32(prefix + ".layernorm.weight");
        a.ln_b = fold_slab.f32(prefix + ".layernorm.bias");
        a.linear_bias_w = fold_slab.f32(prefix + ".linear_bias.weight");
        a.linear_qkv_w = fold_slab.f32(prefix + ".linear_qkv.weight");
        a.linear_out_w = fold_slab.f32(prefix + ".linear_out.weight");
        a.linear_g_w = fold_slab.f32(prefix + ".linear_g.weight");
        return a;
    }

    PairBlockWeights load_pair_block(const std::string& prefix,
                                     int c_s, int c_z, int num_heads_attn, int num_heads_tri,
                                     int trans_z_factor, bool has_s2p, bool has_p2s) const {
        PairBlockWeights b;
        b.has_single_to_pair = has_s2p;
        b.has_pair_to_single = has_p2s;
        b.c_s = c_s;
        b.c_z = c_z;
        b.num_heads_attn = num_heads_attn;
        b.num_heads_tri = num_heads_tri;

        if (has_s2p) {
            b.s2p.ln_w = fold_slab.f32(prefix + ".pairwise_prod_diff.layernorm.weight");
            b.s2p.ln_b = fold_slab.f32(prefix + ".pairwise_prod_diff.layernorm.bias");
            b.s2p.linear_in_w = fold_slab.f32(prefix + ".pairwise_prod_diff.linear_in.weight");
            b.s2p.linear_in_b = fold_slab.f32(prefix + ".pairwise_prod_diff.linear_in.bias");
            b.s2p.linear_out_w = fold_slab.f32(prefix + ".pairwise_prod_diff.linear_out.weight");
        }
        b.tri_mul_out = load_trimul(prefix + ".tri_mul_out");
        b.tri_mul_in = load_trimul(prefix + ".tri_mul_in");
        b.tri_attn_start = load_triattn(prefix + ".tri_attn_start");
        b.tri_attn_end = load_triattn(prefix + ".tri_attn_end");
        b.trans_z = load_transition(prefix + ".transition_z", c_z, c_z * trans_z_factor);

        if (has_p2s) {
            b.attn_s.p2s_ln_w = fold_slab.f32(prefix + ".pair_to_single_bias.0.weight");
            b.attn_s.p2s_ln_b = fold_slab.f32(prefix + ".pair_to_single_bias.0.bias");
            b.attn_s.p2s_w = fold_slab.f32(prefix + ".pair_to_single_bias.1.weight");
            b.attn_s.ln_a_w = fold_slab.f32(prefix + ".attention.layernorm_a.weight");
            b.attn_s.ln_a_b = fold_slab.f32(prefix + ".attention.layernorm_a.bias");
            b.attn_s.q_w = fold_slab.f32(prefix + ".attention.attn.linear_q.weight");
            b.attn_s.q_b = fold_slab.f32(prefix + ".attention.attn.linear_q.bias");
            b.attn_s.k_w = fold_slab.f32(prefix + ".attention.attn.linear_k.weight");
            b.attn_s.v_w = fold_slab.f32(prefix + ".attention.attn.linear_v.weight");
            b.attn_s.g_w = fold_slab.f32(prefix + ".attention.linear_g.weight");
            b.attn_s.o_w = fold_slab.f32(prefix + ".attention.linear_o.weight");
            b.trans_s = load_transition(prefix + ".transition_s", c_s, c_s * 4);
        }
        return b;
    }

    AdaLNWeights load_adaln(const std::string& prefix) const {
        AdaLNWeights a;
        a.ln_cond_w = fold_slab.f32(prefix + ".layernorm_cond.weight");
        a.g_w = fold_slab.f32(prefix + ".linear_g.weight");
        a.g_b = fold_slab.f32(prefix + ".linear_g.bias");
        a.bias_w = fold_slab.f32(prefix + ".linear_bias.weight");
        return a;
    }

    CondTransitionWeights load_cond_trans(const std::string& prefix, int c_a, int c_cond) const {
        CondTransitionWeights t;
        t.c_a = c_a;
        t.c_cond = c_cond;
        t.I = c_a * 2;
        t.adaln = load_adaln(prefix + ".adaln");
        t.swiglu_w = fold_slab.f32(prefix + ".swiglu.linear.weight");
        t.g_w = fold_slab.f32(prefix + ".linear_g.weight");
        t.g_b = fold_slab.f32(prefix + ".linear_g.bias");
        t.out_w = fold_slab.f32(prefix + ".linear_out.weight");
        return t;
    }

    AtomBlockWeights load_atom_block(const std::string& prefix) const {
        AtomBlockWeights b;
        b.adaln_q = load_adaln(prefix + ".attention.adaln_a_q");
        b.adaln_k = load_adaln(prefix + ".attention.adaln_a_k");
        b.q_w = fold_slab.f32(prefix + ".attention.attn.linear_q.weight");
        b.q_b = fold_slab.f32(prefix + ".attention.attn.linear_q.bias");
        b.k_w = fold_slab.f32(prefix + ".attention.attn.linear_k.weight");
        b.v_w = fold_slab.f32(prefix + ".attention.attn.linear_v.weight");
        b.g_w = fold_slab.f32(prefix + ".attention.linear_g.weight");
        b.o_w = fold_slab.f32(prefix + ".attention.linear_o.weight");
        b.ada_out_w = fold_slab.f32(prefix + ".attention.linear_ada_out.weight");
        b.ada_out_b = fold_slab.f32(prefix + ".attention.linear_ada_out.bias");
        b.trans = load_cond_trans(prefix + ".transition", 96, 96);
        return b;
    }

    void parse_fold_weights() {
        if (fold_slab.has("atlasfold_config")) {
            const auto& tv = fold_slab.get("atlasfold_config");
            int32_t meta[13] = {0};
            HIP_CHECK(hipMemcpy(meta, tv.i32(),
                                std::min<size_t>(13, tv.numel()) * sizeof(int32_t),
                                hipMemcpyDeviceToHost));
            fold_cfg.is_multimer = (meta[0] != 0);
            fold_cfg.channel_s = meta[1];
            fold_cfg.channel_z = meta[2];
            fold_cfg.channel_lm = meta[3];
            fold_cfg.lm_blocks = meta[4];
            fold_cfg.main_blocks = meta[5];
            fold_cfg.pair_only_blocks = meta[6];
            fold_cfg.diff_blocks = meta[7];
            fold_cfg.atom_blocks = meta[8];
            fold_cfg.conf_blocks = meta[9];
            fold_cfg.has_template = (meta[10] != 0);
            fold_cfg.has_pde = (meta[11] != 0);
            fold_cfg.tmpl_blocks = (meta[12] > 0) ? meta[12] : 2;
        } else {
            fold_cfg.is_multimer = fold_slab.has("confidence_head.pde_head.head.1.weight");
            fold_cfg.has_template = fold_slab.has("template_module.linear_template.weight");
            fold_cfg.has_pde = fold_cfg.is_multimer;
            fold_cfg.conf_blocks = fold_cfg.is_multimer ? 4 : 2;
        }

        auto& w = fold_w;
        w.lm_layer_weights = fold_slab.f32("lm_layer_weights");
        w.s_init_w = fold_slab.f32("s_init.weight");
        w.z_init_w = fold_slab.f32("z_init.weight");
        w.z_rel_pos_w = fold_slab.f32("z_rel_pos.weight");
        w.recycle_s_ln_w = fold_slab.f32("recycle_s.0.weight");
        w.recycle_s_ln_b = fold_slab.f32("recycle_s.0.bias");
        w.recycle_s_w = fold_slab.f32("recycle_s.1.weight");
        w.recycle_z_ln_w = fold_slab.f32("recycle_z.0.weight");
        w.recycle_z_ln_b = fold_slab.f32("recycle_z.0.bias");
        w.recycle_z_w = fold_slab.f32("recycle_z.1.weight");

        w.ln_lm_emb_w = fold_slab.f32("layernorm_lm_emb.weight");
        w.ln_lm_emb_b = fold_slab.f32("layernorm_lm_emb.bias");
        w.lm_emb_to_s0_w = fold_slab.f32("lm_emb_to_s_lm.0.weight");
        w.lm_emb_to_s2_w = fold_slab.f32("lm_emb_to_s_lm.2.weight");
        w.proj_lm_attn_w.resize(lm_cfg.n_layers);
        for (int i = 0; i < lm_cfg.n_layers; ++i) {
            w.proj_lm_attn_w[i] = fold_slab.f32("proj_lm_attn." + std::to_string(i) + ".weight");
        }
        w.lm_attn_to_z_ln_w = fold_slab.f32("lm_attn_to_z_lm.0.weight");
        w.lm_attn_to_z_ln_b = fold_slab.f32("lm_attn_to_z_lm.0.bias");
        w.lm_attn_to_z1_w = fold_slab.f32("lm_attn_to_z_lm.1.weight");
        w.lm_attn_to_z3_w = fold_slab.f32("lm_attn_to_z_lm.3.weight");

        w.lm_stack.resize(fold_cfg.lm_blocks);
        for (int i = 0; i < fold_cfg.lm_blocks; ++i) {
            w.lm_stack[i] = load_pair_block(
                "lm_stack.blocks." + std::to_string(i),
                fold_cfg.channel_lm, fold_cfg.channel_z,
                fold_cfg.num_heads_lm, fold_cfg.num_heads_tri, 4, true, true);
        }

        w.proj_s_lm_ln_w = fold_slab.f32("proj_s_lm.0.weight");
        w.proj_s_lm_ln_b = fold_slab.f32("proj_s_lm.0.bias");
        w.proj_s_lm_w = fold_slab.f32("proj_s_lm.1.weight");
        w.proj_z_lm_ln_w = fold_slab.f32("proj_z_lm.0.weight");
        w.proj_z_lm_ln_b = fold_slab.f32("proj_z_lm.0.bias");
        w.proj_z_lm_w = fold_slab.f32("proj_z_lm.1.weight");

        w.main_stack.resize(fold_cfg.main_blocks);
        for (int i = 0; i < fold_cfg.main_blocks; ++i) {
            bool p2s = (i >= fold_cfg.pair_only_blocks);
            w.main_stack[i] = load_pair_block(
                "main_stack.blocks." + std::to_string(i),
                fold_cfg.channel_s, fold_cfg.channel_z,
                fold_cfg.num_heads_main, fold_cfg.num_heads_tri, 4, false, p2s);
        }

        if (fold_cfg.has_template) {
            w.tmpl.linear_template_w = fold_slab.f32("template_module.linear_template.weight");
            w.tmpl.proj_z_ln_w = fold_slab.f32("template_module.proj_z.0.weight");
            w.tmpl.proj_z_ln_b = fold_slab.f32("template_module.proj_z.0.bias");
            w.tmpl.proj_z_w = fold_slab.f32("template_module.proj_z.1.weight");
            w.tmpl.blocks.resize(fold_cfg.tmpl_blocks);
            for (int i = 0; i < fold_cfg.tmpl_blocks; ++i) {
                w.tmpl.blocks[i] = load_pair_block(
                    "template_module.stack.blocks." + std::to_string(i),
                    0, fold_cfg.channel_tmpl, 0, fold_cfg.num_heads_tri, 2, false, false);
            }
            w.tmpl.ln_out_w = fold_slab.f32("template_module.layernorm_out.weight");
            w.tmpl.ln_out_b = fold_slab.f32("template_module.layernorm_out.bias");
            w.tmpl.linear_out_w = fold_slab.f32("template_module.linear_out.weight");
        }

        w.distogram_w = fold_slab.f32("distogram_head.linear.weight");

        auto& d = w.diff;
        d.atom_rel_pos = fold_slab.f32("atom_rel_pos_encoding.atom_rel_pos");
        d.sc_ln_w = fold_slab.f32("diffusion_head.single_conditioning.proj_single_cond.0.weight");
        d.sc_lin_w = fold_slab.f32("diffusion_head.single_conditioning.proj_single_cond.1.weight");
        d.fourier_w = fold_slab.f32("diffusion_head.single_conditioning.fourier_embed.w");
        d.fourier_b = fold_slab.f32("diffusion_head.single_conditioning.fourier_embed.b");
        d.fourier_ln_w = fold_slab.f32("diffusion_head.single_conditioning.layernorm_fourier.weight");
        d.fourier_lin_w = fold_slab.f32("diffusion_head.single_conditioning.linear_fourier.weight");
        d.sc_trans[0] = load_transition("diffusion_head.single_conditioning.transitions.0", 384, 768);
        d.sc_trans[1] = load_transition("diffusion_head.single_conditioning.transitions.1", 384, 768);

        d.pc_ln_w = fold_slab.f32("diffusion_head.pair_conditioning.layernorm.weight");
        d.pc_lin_w = fold_slab.f32("diffusion_head.pair_conditioning.linear.weight");
        d.pc_trans[0] = load_transition("diffusion_head.pair_conditioning.transitions.0", 128, 256);
        d.pc_trans[1] = load_transition("diffusion_head.pair_conditioning.transitions.1", 128, 256);
        d.pc_bias_ln_w = fold_slab.f32("diffusion_head.pair_conditioning.layernorm_bias.weight");
        d.pc_bias_lin_w = fold_slab.f32("diffusion_head.pair_conditioning.linear_bias.weight");

        d.enc_embed_w = fold_slab.f32("diffusion_head.score_model.atom_encoder.embedding_atoms.weight");
        d.enc_in_w = fold_slab.f32("diffusion_head.score_model.atom_encoder.linear_in.weight");
        d.enc_pair_bias_w = fold_slab.f32("diffusion_head.score_model.atom_encoder.stack.linear_pair_bais.weight");
        d.enc_blocks.resize(fold_cfg.atom_blocks);
        for (int i = 0; i < fold_cfg.atom_blocks; ++i) {
            d.enc_blocks[i] = load_atom_block(
                "diffusion_head.score_model.atom_encoder.stack.stack.blocks." + std::to_string(i));
        }

        d.proj_q_to_a_w = fold_slab.f32("diffusion_head.score_model.proj_q_to_a.0.weight");
        d.proj_s_to_a_ln_w = fold_slab.f32("diffusion_head.score_model.proj_s_to_a.0.weight");
        d.proj_s_to_a_w = fold_slab.f32("diffusion_head.score_model.proj_s_to_a.1.weight");

        d.dit_blocks.resize(fold_cfg.diff_blocks);
        for (int i = 0; i < fold_cfg.diff_blocks; ++i) {
            std::string p = "diffusion_head.score_model.diffusion_transformer.blocks." + std::to_string(i);
            auto& b = d.dit_blocks[i];
            b.adaln_a = load_adaln(p + ".attention.adaln_a");
            b.q_w = fold_slab.f32(p + ".attention.attn.linear_q.weight");
            b.q_b = fold_slab.f32(p + ".attention.attn.linear_q.bias");
            b.k_w = fold_slab.f32(p + ".attention.attn.linear_k.weight");
            b.v_w = fold_slab.f32(p + ".attention.attn.linear_v.weight");
            b.g_w = fold_slab.f32(p + ".attention.linear_g.weight");
            b.o_w = fold_slab.f32(p + ".attention.linear_o.weight");
            b.ada_out_w = fold_slab.f32(p + ".attention.linear_ada_out.weight");
            b.ada_out_b = fold_slab.f32(p + ".attention.linear_ada_out.bias");
            b.trans = load_cond_trans(p + ".transition", 768, 384);
        }

        d.proj_a_to_q_ln_w = fold_slab.f32("diffusion_head.score_model.proj_a_to_q.0.weight");
        d.proj_a_to_q_w = fold_slab.f32("diffusion_head.score_model.proj_a_to_q.1.weight");

        d.dec_pair_bias_w = fold_slab.f32("diffusion_head.score_model.atom_decoder.stack.linear_pair_bais.weight");
        d.dec_blocks.resize(fold_cfg.atom_blocks);
        for (int i = 0; i < fold_cfg.atom_blocks; ++i) {
            d.dec_blocks[i] = load_atom_block(
                "diffusion_head.score_model.atom_decoder.stack.stack.blocks." + std::to_string(i));
        }
        d.dec_out_ln_w = fold_slab.f32("diffusion_head.score_model.atom_decoder.linear_out.0.weight");
        d.dec_out_ln_b = fold_slab.f32("diffusion_head.score_model.atom_decoder.linear_out.0.bias");
        d.dec_out_w = fold_slab.f32("diffusion_head.score_model.atom_decoder.linear_out.1.weight");

        auto& c = w.conf;
        c.is_multimer = fold_cfg.is_multimer;
        c.embed_aa_w = fold_slab.f32("confidence_head.embed_aa.weight");
        c.linear_dist_w = fold_slab.f32("confidence_head.linear_distogram.weight");
        if (c.is_multimer) {
            c.proj_s_ln_w = fold_slab.f32("confidence_head.proj_s.0.weight");
            c.proj_s_ln_b = fold_slab.f32("confidence_head.proj_s.0.bias");
            c.proj_s_w = fold_slab.f32("confidence_head.proj_s.1.weight");
            c.shared_stack.resize(fold_cfg.conf_blocks);
            for (int i = 0; i < fold_cfg.conf_blocks; ++i) {
                c.shared_stack[i] = load_pair_block(
                    "confidence_head.stack.blocks." + std::to_string(i),
                    fold_cfg.channel_s, fold_cfg.channel_z,
                    fold_cfg.num_heads_main, fold_cfg.num_heads_tri, 4, false, true);
            }
            c.pde_ln_w = fold_slab.f32("confidence_head.pde_head.head.0.weight");
            c.pde_ln_b = fold_slab.f32("confidence_head.pde_head.head.0.bias");
            c.pde_w = fold_slab.f32("confidence_head.pde_head.head.1.weight");
        } else {
            c.single_stack.resize(fold_cfg.conf_blocks);
            c.pair_stack.resize(fold_cfg.conf_blocks);
            for (int i = 0; i < fold_cfg.conf_blocks; ++i) {
                c.single_stack[i] = load_pair_block(
                    "confidence_head.single_stack.blocks." + std::to_string(i),
                    fold_cfg.channel_s, fold_cfg.channel_z,
                    fold_cfg.num_heads_main, fold_cfg.num_heads_tri, 4, false, true);
                c.pair_stack[i] = load_pair_block(
                    "confidence_head.pair_stack.blocks." + std::to_string(i),
                    fold_cfg.channel_s, fold_cfg.channel_z,
                    fold_cfg.num_heads_main, fold_cfg.num_heads_tri, 4, false, false);
            }
        }
        c.plddt_ln_w = fold_slab.f32("confidence_head.plddt_head.head.0.weight");
        c.plddt_ln_b = fold_slab.f32("confidence_head.plddt_head.head.0.bias");
        c.plddt_w = fold_slab.f32("confidence_head.plddt_head.head.1.weight");
        c.exp_res_ln_w = fold_slab.f32("confidence_head.experimentally_resolved_head.head.0.weight");
        c.exp_res_ln_b = fold_slab.f32("confidence_head.experimentally_resolved_head.head.0.bias");
        c.exp_res_w = fold_slab.f32("confidence_head.experimentally_resolved_head.head.1.weight");
        c.pae_ln_w = fold_slab.f32("confidence_head.pae_head.head.0.weight");
        c.pae_ln_b = fold_slab.f32("confidence_head.pae_head.head.0.bias");
        c.pae_w = fold_slab.f32("confidence_head.pae_head.head.1.weight");
    }
};

}  // namespace atlasfold
}  // namespace vprot
