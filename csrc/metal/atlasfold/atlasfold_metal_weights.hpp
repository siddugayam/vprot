#pragma once

#include "atlasfold_types.hpp"
#include "cudw_reader.hpp"
#include "metal_ctx.hpp"

#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace vprot {
namespace atlasfold {

// ============================================================================
// Native BF16/FP32 Metal Weight Slab (for AtlasLM-3B: 5.84 GB lossless BF16)
// ============================================================================

struct MetalWeightPair {
    metal::MetalSlice f32;
    metal::MetalSlice f16;
    bool valid() const { return f32.valid(); }
};

struct LmMatrixRef {
    metal::MetalSlice slice;
    bool is_bf16 = true;
};

class NativeBf16MetalSlab {
public:
    NativeBf16MetalSlab() = default;
    ~NativeBf16MetalSlab() { release(); }

    NativeBf16MetalSlab(const NativeBf16MetalSlab&) = delete;
    NativeBf16MetalSlab& operator=(const NativeBf16MetalSlab&) = delete;

    void release() {
        f32_by_name_.clear();
        f32_aux_.clear();
        slab_.release();
    }

    void load(const std::string& path) {
        release();
        slab_.load(path);
    }

    bool has(const std::string& name) const { return slab_.has(name); }
    const metal::MetalTensorView& get(const std::string& name) const { return slab_.get(name); }

    LmMatrixRef matrix(const std::string& name) const {
        const auto& tv = slab_.get(name);
        if (tv.dtype == 1) return LmMatrixRef{tv.slice, true};
        if (tv.dtype == 0) return LmMatrixRef{tv.slice, false};
        throw std::runtime_error("Expected BF16 or FP32 matrix in NativeBf16MetalSlab: " + name);
    }

    // Cast small 1D / embedding tensors once to FP32 in shared Metal memory
    metal::MetalSlice get_or_cast_f32(const std::string& name) {
        auto it = f32_by_name_.find(name);
        if (it != f32_by_name_.end()) return it->second;
        const auto& tv = slab_.get(name);
        if (tv.dtype == 0) return tv.slice;
        if (tv.dtype != 1) {
            throw std::runtime_error("Cannot cast tensor dtype to FP32: " + name);
        }
        size_t n = static_cast<size_t>(tv.numel());
        auto buf = std::make_unique<metal::MetalBuffer>();
        buf->allocate(n * sizeof(float));
        const uint16_t* src = tv.slice.ptr<uint16_t>();
        float* dst = buf->data<float>();
        for (size_t i = 0; i < n; ++i) {
            uint32_t bits = static_cast<uint32_t>(src[i]) << 16;
            std::memcpy(&dst[i], &bits, sizeof(float));
        }
        metal::MetalSlice sl{buf->mtl_buf, buf->cpu_ptr, 0, n * sizeof(float)};
        f32_aux_.push_back(std::move(buf));
        f32_by_name_[name] = sl;
        return sl;
    }

    uint64_t total_bytes() const { return slab_.total_bytes(); }

private:
    metal::MetalWeightSlab slab_;
    std::vector<std::unique_ptr<metal::MetalBuffer>> f32_aux_;
    std::unordered_map<std::string, metal::MetalSlice> f32_by_name_;
};

// ============================================================================
// AtlasLM-3B & AtlasFold Weight Structs (Metal Slices)
// ============================================================================

struct AtlasLMLayerWeights {
    metal::MetalSlice attn_ln_w;
    metal::MetalSlice attn_ln_b;
    LmMatrixRef qkv_w;
    metal::MetalSlice q_ln_w;
    metal::MetalSlice k_ln_w;
    LmMatrixRef out_proj_w;
    metal::MetalSlice ffn_ln_w;
    metal::MetalSlice ffn_ln_b;
    LmMatrixRef fc1_w;
    LmMatrixRef fc2_w;
};

struct AtlasLMWeights {
    metal::MetalSlice embed_w;
    std::vector<AtlasLMLayerWeights> layers;
};

struct PairwiseProdDiffWeights {
    metal::MetalSlice ln_w, ln_b;
    MetalWeightPair linear_in_w;
    metal::MetalSlice linear_in_b;
    MetalWeightPair linear_out_w;
};

struct TriMulWeights {
    metal::MetalSlice ln_in_w, ln_in_b;
    MetalWeightPair linear_in_w;
    MetalWeightPair linear_g_in_w;
    metal::MetalSlice ln_out_w, ln_out_b;
    MetalWeightPair linear_out_w;
    MetalWeightPair linear_g_out_w;
};

struct TriAttnWeights {
    metal::MetalSlice ln_w, ln_b;
    MetalWeightPair linear_bias_w;
    MetalWeightPair linear_qkv_w;
    MetalWeightPair linear_out_w;
    MetalWeightPair linear_g_w;
};

struct TransitionWeights {
    metal::MetalSlice ln_w, ln_b;
    MetalWeightPair w1;
    MetalWeightPair w2;
    int C = 0;
    int I = 0;
};

struct PairSelfAttnWeights {
    metal::MetalSlice p2s_ln_w, p2s_ln_b;
    MetalWeightPair p2s_w;
    metal::MetalSlice ln_a_w, ln_a_b;
    MetalWeightPair q_w;
    metal::MetalSlice q_b;
    MetalWeightPair k_w, v_w, g_w, o_w;
};

struct PairBlockWeights {
    bool has_single_to_pair = false;
    bool has_pair_to_single = false;
    int c_s = 0;
    int c_z = 0;
    int num_heads_attn = 0;
    int num_heads_tri = 4;

    PairwiseProdDiffWeights s2p;
    TriMulWeights tri_mul_out;
    TriMulWeights tri_mul_in;
    TriAttnWeights tri_attn_start;
    TriAttnWeights tri_attn_end;
    TransitionWeights trans_z;
    PairSelfAttnWeights attn_s;
    TransitionWeights trans_s;
};

struct TemplateModuleWeights {
    MetalWeightPair linear_template_w;
    metal::MetalSlice proj_z_ln_w, proj_z_ln_b;
    MetalWeightPair proj_z_w;
    std::vector<PairBlockWeights> blocks;
    metal::MetalSlice ln_out_w, ln_out_b;
    MetalWeightPair linear_out_w;
};

struct AdaLNWeights {
    metal::MetalSlice ln_cond_w;
    MetalWeightPair g_w;
    metal::MetalSlice g_b;
    MetalWeightPair bias_w;
};

struct CondTransitionWeights {
    AdaLNWeights adaln;
    MetalWeightPair swiglu_w;
    MetalWeightPair g_w;
    metal::MetalSlice g_b;
    MetalWeightPair out_w;
    int c_a = 0;
    int c_cond = 0;
    int I = 0;
};

struct DiTBlockWeights {
    AdaLNWeights adaln_a;
    MetalWeightPair q_w;
    metal::MetalSlice q_b;
    MetalWeightPair k_w, v_w, g_w, o_w;
    MetalWeightPair ada_out_w;
    metal::MetalSlice ada_out_b;
    CondTransitionWeights trans;
};

struct AtomBlockWeights {
    AdaLNWeights adaln_q;
    AdaLNWeights adaln_k;
    MetalWeightPair q_w;
    metal::MetalSlice q_b;
    MetalWeightPair k_w, v_w, g_w, o_w;
    MetalWeightPair ada_out_w;
    metal::MetalSlice ada_out_b;
    CondTransitionWeights trans;
};

struct DiffusionHeadWeights {
    metal::MetalSlice sc_ln_w;
    MetalWeightPair sc_lin_w;
    metal::MetalSlice fourier_w, fourier_b, fourier_ln_w;
    MetalWeightPair fourier_lin_w;
    TransitionWeights sc_trans[2];

    metal::MetalSlice pc_ln_w;
    MetalWeightPair pc_lin_w;
    TransitionWeights pc_trans[2];
    metal::MetalSlice pc_bias_ln_w;
    MetalWeightPair pc_bias_lin_w;

    metal::MetalSlice atom_rel_pos;
    MetalWeightPair enc_embed_w;
    MetalWeightPair enc_in_w;
    MetalWeightPair enc_pair_bias_w;
    std::vector<AtomBlockWeights> enc_blocks;

    MetalWeightPair proj_q_to_a_w;
    metal::MetalSlice proj_s_to_a_ln_w;
    MetalWeightPair proj_s_to_a_w;
    std::vector<DiTBlockWeights> dit_blocks;
    metal::MetalSlice proj_a_to_q_ln_w;
    MetalWeightPair proj_a_to_q_w;

    MetalWeightPair dec_pair_bias_w;
    std::vector<AtomBlockWeights> dec_blocks;
    metal::MetalSlice dec_out_ln_w, dec_out_ln_b;
    MetalWeightPair dec_out_w;
};

struct ConfidenceHeadWeights {
    bool is_multimer = false;
    metal::MetalSlice proj_s_ln_w, proj_s_ln_b;
    MetalWeightPair proj_s_w;
    MetalWeightPair embed_aa_w;
    MetalWeightPair linear_dist_w;

    std::vector<PairBlockWeights> single_stack;
    std::vector<PairBlockWeights> pair_stack;
    std::vector<PairBlockWeights> shared_stack;

    metal::MetalSlice plddt_ln_w, plddt_ln_b;
    MetalWeightPair plddt_w;
    metal::MetalSlice exp_res_ln_w, exp_res_ln_b;
    MetalWeightPair exp_res_w;
    metal::MetalSlice pae_ln_w, pae_ln_b;
    MetalWeightPair pae_w;
    metal::MetalSlice pde_ln_w, pde_ln_b;
    MetalWeightPair pde_w;
};

struct AtlasFoldModelWeights {
    metal::MetalSlice lm_layer_weights;
    MetalWeightPair s_init_w;
    MetalWeightPair z_init_w;
    MetalWeightPair z_rel_pos_w;
    metal::MetalSlice recycle_s_ln_w, recycle_s_ln_b;
    MetalWeightPair recycle_s_w;
    metal::MetalSlice recycle_z_ln_w, recycle_z_ln_b;
    MetalWeightPair recycle_z_w;

    metal::MetalSlice ln_lm_emb_w, ln_lm_emb_b;
    MetalWeightPair lm_emb_to_s0_w, lm_emb_to_s2_w;
    std::vector<MetalWeightPair> proj_lm_attn_w;
    metal::MetalSlice lm_attn_to_z_ln_w, lm_attn_to_z_ln_b;
    MetalWeightPair lm_attn_to_z1_w, lm_attn_to_z3_w;

    std::vector<PairBlockWeights> lm_stack;
    metal::MetalSlice proj_s_lm_ln_w, proj_s_lm_ln_b;
    MetalWeightPair proj_s_lm_w;
    metal::MetalSlice proj_z_lm_ln_w, proj_z_lm_ln_b;
    MetalWeightPair proj_z_lm_w;

    std::vector<PairBlockWeights> main_stack;
    TemplateModuleWeights tmpl;
    MetalWeightPair distogram_w;

    DiffusionHeadWeights diff;
    ConfidenceHeadWeights conf;
};

// ============================================================================
// AtlasFoldMetalWeightStore
// ============================================================================

class AtlasFoldMetalWeightStore {
public:
    AtlasLMConfig lm_cfg;
    AtlasFoldConfig fold_cfg;
    AtlasLMWeights lm_w;
    AtlasFoldModelWeights fold_w;

    NativeBf16MetalSlab lm_slab;
    metal::MetalWeightSlab fold_slab;

    void release() {
        fold_slab.release();
        lm_slab.release();
    }

    void load(const std::string& lm_cudw_path,
              const std::string& fold_cudw_path,
              bool fast_mode) {
        release();
        lm_slab.load(lm_cudw_path);
        fold_slab.load(fold_cudw_path);
        if (fast_mode) {
            fold_slab.build_f16_shadow();
        }
        parse_lm_weights();
        parse_fold_weights(fast_mode);
    }

private:
    MetalWeightPair wp(const std::string& name, bool fast_mode) const {
        MetalWeightPair p;
        p.f32 = fold_slab.f32(name);
        if (fast_mode && fold_slab.has_f16()) {
            p.f16 = fold_slab.f16(name);
        }
        return p;
    }

    void parse_lm_weights() {
        if (lm_slab.has("plm_config")) {
            const auto& tv = lm_slab.get("plm_config");
            const int32_t* meta = tv.slice.ptr<int32_t>();
            lm_cfg.d_model = meta[0];
            lm_cfg.n_layers = meta[1];
            lm_cfg.n_heads = meta[2];
            lm_cfg.d_head = meta[3];
            lm_cfg.ffn_dim = meta[4];
            lm_cfg.vocab_size = meta[5];
            lm_cfg.scale_residue = (meta[6] != 0);
            lm_cfg.rope_base = (meta[7] > 0) ? static_cast<float>(meta[7]) : 10000.0f;
        }
        lm_w.embed_w = lm_slab.get_or_cast_f32("embed.weight");
        lm_w.layers.resize(lm_cfg.n_layers);
        for (int l = 0; l < lm_cfg.n_layers; ++l) {
            std::string p = "transformer.blocks." + std::to_string(l) + ".";
            auto& lw = lm_w.layers[l];
            lw.attn_ln_w = lm_slab.get_or_cast_f32(p + "attn.layernorm_qkv.0.weight");
            lw.attn_ln_b = lm_slab.get_or_cast_f32(p + "attn.layernorm_qkv.0.bias");
            lw.qkv_w = lm_slab.matrix(p + "attn.layernorm_qkv.1.weight");
            lw.q_ln_w = lm_slab.get_or_cast_f32(p + "attn.q_ln.weight");
            lw.k_ln_w = lm_slab.get_or_cast_f32(p + "attn.k_ln.weight");
            lw.out_proj_w = lm_slab.matrix(p + "attn.out_proj.weight");
            lw.ffn_ln_w = lm_slab.get_or_cast_f32(p + "ffn.0.weight");
            lw.ffn_ln_b = lm_slab.get_or_cast_f32(p + "ffn.0.bias");
            lw.fc1_w = lm_slab.matrix(p + "ffn.1.weight");
            lw.fc2_w = lm_slab.matrix(p + "ffn.3.weight");
        }
    }

    TransitionWeights load_transition(const std::string& prefix, int C, int I, bool fast_mode) const {
        TransitionWeights t;
        t.C = C;
        t.I = I;
        t.ln_w = fold_slab.f32(prefix + ".0.weight");
        t.ln_b = fold_slab.f32(prefix + ".0.bias");
        t.w1 = wp(prefix + ".1.linear.weight", fast_mode);
        t.w2 = wp(prefix + ".2.weight", fast_mode);
        return t;
    }

    TriMulWeights load_trimul(const std::string& prefix, bool fast_mode) const {
        TriMulWeights m;
        m.ln_in_w = fold_slab.f32(prefix + ".layernorm_in.weight");
        m.ln_in_b = fold_slab.f32(prefix + ".layernorm_in.bias");
        m.linear_in_w = wp(prefix + ".linear_in.weight", fast_mode);
        m.linear_g_in_w = wp(prefix + ".linear_g_in.weight", fast_mode);
        m.ln_out_w = fold_slab.f32(prefix + ".layernorm_out.weight");
        m.ln_out_b = fold_slab.f32(prefix + ".layernorm_out.bias");
        m.linear_out_w = wp(prefix + ".linear_out.weight", fast_mode);
        m.linear_g_out_w = wp(prefix + ".linear_g_out.weight", fast_mode);
        return m;
    }

    TriAttnWeights load_triattn(const std::string& prefix, bool fast_mode) const {
        TriAttnWeights a;
        a.ln_w = fold_slab.f32(prefix + ".layernorm.weight");
        a.ln_b = fold_slab.f32(prefix + ".layernorm.bias");
        a.linear_bias_w = wp(prefix + ".linear_bias.weight", fast_mode);
        a.linear_qkv_w = wp(prefix + ".linear_qkv.weight", fast_mode);
        a.linear_out_w = wp(prefix + ".linear_out.weight", fast_mode);
        a.linear_g_w = wp(prefix + ".linear_g.weight", fast_mode);
        return a;
    }

    PairBlockWeights load_pair_block(const std::string& prefix,
                                     int c_s, int c_z, int num_heads_attn, int num_heads_tri,
                                     int trans_z_factor, bool has_s2p, bool has_p2s,
                                     bool fast_mode) const {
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
            b.s2p.linear_in_w = wp(prefix + ".pairwise_prod_diff.linear_in.weight", fast_mode);
            b.s2p.linear_in_b = fold_slab.f32(prefix + ".pairwise_prod_diff.linear_in.bias");
            b.s2p.linear_out_w = wp(prefix + ".pairwise_prod_diff.linear_out.weight", fast_mode);
        }
        b.tri_mul_out = load_trimul(prefix + ".tri_mul_out", fast_mode);
        b.tri_mul_in = load_trimul(prefix + ".tri_mul_in", fast_mode);
        b.tri_attn_start = load_triattn(prefix + ".tri_attn_start", fast_mode);
        b.tri_attn_end = load_triattn(prefix + ".tri_attn_end", fast_mode);
        b.trans_z = load_transition(prefix + ".transition_z", c_z, c_z * trans_z_factor, fast_mode);

        if (has_p2s) {
            b.attn_s.p2s_ln_w = fold_slab.f32(prefix + ".pair_to_single_bias.0.weight");
            b.attn_s.p2s_ln_b = fold_slab.f32(prefix + ".pair_to_single_bias.0.bias");
            b.attn_s.p2s_w = wp(prefix + ".pair_to_single_bias.1.weight", fast_mode);
            b.attn_s.ln_a_w = fold_slab.f32(prefix + ".attention.layernorm_a.weight");
            b.attn_s.ln_a_b = fold_slab.f32(prefix + ".attention.layernorm_a.bias");
            b.attn_s.q_w = wp(prefix + ".attention.attn.linear_q.weight", fast_mode);
            b.attn_s.q_b = fold_slab.f32(prefix + ".attention.attn.linear_q.bias");
            b.attn_s.k_w = wp(prefix + ".attention.attn.linear_k.weight", fast_mode);
            b.attn_s.v_w = wp(prefix + ".attention.attn.linear_v.weight", fast_mode);
            b.attn_s.g_w = wp(prefix + ".attention.linear_g.weight", fast_mode);
            b.attn_s.o_w = wp(prefix + ".attention.linear_o.weight", fast_mode);
            b.trans_s = load_transition(prefix + ".transition_s", c_s, c_s * 4, fast_mode);
        }
        return b;
    }

    AdaLNWeights load_adaln(const std::string& prefix, bool fast_mode) const {
        AdaLNWeights a;
        a.ln_cond_w = fold_slab.f32(prefix + ".layernorm_cond.weight");
        a.g_w = wp(prefix + ".linear_g.weight", fast_mode);
        a.g_b = fold_slab.f32(prefix + ".linear_g.bias");
        a.bias_w = wp(prefix + ".linear_bias.weight", fast_mode);
        return a;
    }

    CondTransitionWeights load_cond_trans(const std::string& prefix, int c_a, int c_cond,
                                          bool fast_mode) const {
        CondTransitionWeights t;
        t.c_a = c_a;
        t.c_cond = c_cond;
        t.I = c_a * 2;
        t.adaln = load_adaln(prefix + ".adaln", fast_mode);
        t.swiglu_w = wp(prefix + ".swiglu.linear.weight", fast_mode);
        t.g_w = wp(prefix + ".linear_g.weight", fast_mode);
        t.g_b = fold_slab.f32(prefix + ".linear_g.bias");
        t.out_w = wp(prefix + ".linear_out.weight", fast_mode);
        return t;
    }

    AtomBlockWeights load_atom_block(const std::string& prefix, bool fast_mode) const {
        AtomBlockWeights b;
        b.adaln_q = load_adaln(prefix + ".attention.adaln_a_q", fast_mode);
        b.adaln_k = load_adaln(prefix + ".attention.adaln_a_k", fast_mode);
        b.q_w = wp(prefix + ".attention.attn.linear_q.weight", fast_mode);
        b.q_b = fold_slab.f32(prefix + ".attention.attn.linear_q.bias");
        b.k_w = wp(prefix + ".attention.attn.linear_k.weight", fast_mode);
        b.v_w = wp(prefix + ".attention.attn.linear_v.weight", fast_mode);
        b.g_w = wp(prefix + ".attention.linear_g.weight", fast_mode);
        b.o_w = wp(prefix + ".attention.linear_o.weight", fast_mode);
        b.ada_out_w = wp(prefix + ".attention.linear_ada_out.weight", fast_mode);
        b.ada_out_b = fold_slab.f32(prefix + ".attention.linear_ada_out.bias");
        b.trans = load_cond_trans(prefix + ".transition", 96, 96, fast_mode);
        return b;
    }

    void parse_fold_weights(bool fast_mode) {
        if (fold_slab.has("atlasfold_config")) {
            const auto& tv = fold_slab.get("atlasfold_config");
            const int32_t* meta = tv.slice.ptr<int32_t>();
            size_t n = static_cast<size_t>(tv.numel());
            if (n >= 12) {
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
                fold_cfg.tmpl_blocks = (n >= 13 && meta[12] > 0) ? meta[12] : 2;
            }
        } else {
            fold_cfg.is_multimer = fold_slab.has("confidence_head.pde_head.head.1.weight");
            fold_cfg.has_template = fold_slab.has("template_module.linear_template.weight");
            fold_cfg.has_pde = fold_cfg.is_multimer;
            fold_cfg.conf_blocks = fold_cfg.is_multimer ? 4 : 2;
        }

        auto& w = fold_w;
        w.lm_layer_weights = fold_slab.f32("lm_layer_weights");
        w.s_init_w = wp("s_init.weight", fast_mode);
        w.z_init_w = wp("z_init.weight", fast_mode);
        w.z_rel_pos_w = wp("z_rel_pos.weight", fast_mode);
        w.recycle_s_ln_w = fold_slab.f32("recycle_s.0.weight");
        w.recycle_s_ln_b = fold_slab.f32("recycle_s.0.bias");
        w.recycle_s_w = wp("recycle_s.1.weight", fast_mode);
        w.recycle_z_ln_w = fold_slab.f32("recycle_z.0.weight");
        w.recycle_z_ln_b = fold_slab.f32("recycle_z.0.bias");
        w.recycle_z_w = wp("recycle_z.1.weight", fast_mode);

        w.ln_lm_emb_w = fold_slab.f32("layernorm_lm_emb.weight");
        w.ln_lm_emb_b = fold_slab.f32("layernorm_lm_emb.bias");
        w.lm_emb_to_s0_w = wp("lm_emb_to_s_lm.0.weight", fast_mode);
        w.lm_emb_to_s2_w = wp("lm_emb_to_s_lm.2.weight", fast_mode);
        w.proj_lm_attn_w.resize(lm_cfg.n_layers);
        for (int i = 0; i < lm_cfg.n_layers; ++i) {
            w.proj_lm_attn_w[i] = wp("proj_lm_attn." + std::to_string(i) + ".weight", fast_mode);
        }
        w.lm_attn_to_z_ln_w = fold_slab.f32("lm_attn_to_z_lm.0.weight");
        w.lm_attn_to_z_ln_b = fold_slab.f32("lm_attn_to_z_lm.0.bias");
        w.lm_attn_to_z1_w = wp("lm_attn_to_z_lm.1.weight", fast_mode);
        w.lm_attn_to_z3_w = wp("lm_attn_to_z_lm.3.weight", fast_mode);

        w.lm_stack.resize(fold_cfg.lm_blocks);
        for (int i = 0; i < fold_cfg.lm_blocks; ++i) {
            w.lm_stack[i] = load_pair_block(
                "lm_stack.blocks." + std::to_string(i),
                fold_cfg.channel_lm, fold_cfg.channel_z,
                fold_cfg.num_heads_lm, fold_cfg.num_heads_tri, 4, true, true, fast_mode);
        }

        w.proj_s_lm_ln_w = fold_slab.f32("proj_s_lm.0.weight");
        w.proj_s_lm_ln_b = fold_slab.f32("proj_s_lm.0.bias");
        w.proj_s_lm_w = wp("proj_s_lm.1.weight", fast_mode);
        w.proj_z_lm_ln_w = fold_slab.f32("proj_z_lm.0.weight");
        w.proj_z_lm_ln_b = fold_slab.f32("proj_z_lm.0.bias");
        w.proj_z_lm_w = wp("proj_z_lm.1.weight", fast_mode);

        w.main_stack.resize(fold_cfg.main_blocks);
        for (int i = 0; i < fold_cfg.main_blocks; ++i) {
            bool p2s = (i >= fold_cfg.pair_only_blocks);
            w.main_stack[i] = load_pair_block(
                "main_stack.blocks." + std::to_string(i),
                fold_cfg.channel_s, fold_cfg.channel_z,
                fold_cfg.num_heads_main, fold_cfg.num_heads_tri, 4, false, p2s, fast_mode);
        }

        if (fold_cfg.has_template) {
            w.tmpl.linear_template_w = wp("template_module.linear_template.weight", fast_mode);
            w.tmpl.proj_z_ln_w = fold_slab.f32("template_module.proj_z.0.weight");
            w.tmpl.proj_z_ln_b = fold_slab.f32("template_module.proj_z.0.bias");
            w.tmpl.proj_z_w = wp("template_module.proj_z.1.weight", fast_mode);
            w.tmpl.blocks.resize(fold_cfg.tmpl_blocks);
            for (int i = 0; i < fold_cfg.tmpl_blocks; ++i) {
                w.tmpl.blocks[i] = load_pair_block(
                    "template_module.stack.blocks." + std::to_string(i),
                    0, fold_cfg.channel_tmpl, 0, fold_cfg.num_heads_tri, 2, false, false, fast_mode);
            }
            w.tmpl.ln_out_w = fold_slab.f32("template_module.layernorm_out.weight");
            w.tmpl.ln_out_b = fold_slab.f32("template_module.layernorm_out.bias");
            w.tmpl.linear_out_w = wp("template_module.linear_out.weight", fast_mode);
        }

        w.distogram_w = wp("distogram_head.linear.weight", fast_mode);

        auto& d = w.diff;
        d.atom_rel_pos = fold_slab.f32("atom_rel_pos_encoding.atom_rel_pos");
        d.sc_ln_w = fold_slab.f32("diffusion_head.single_conditioning.proj_single_cond.0.weight");
        d.sc_lin_w = wp("diffusion_head.single_conditioning.proj_single_cond.1.weight", fast_mode);
        d.fourier_w = fold_slab.f32("diffusion_head.single_conditioning.fourier_embed.w");
        d.fourier_b = fold_slab.f32("diffusion_head.single_conditioning.fourier_embed.b");
        d.fourier_ln_w = fold_slab.f32("diffusion_head.single_conditioning.layernorm_fourier.weight");
        d.fourier_lin_w = wp("diffusion_head.single_conditioning.linear_fourier.weight", fast_mode);
        d.sc_trans[0] = load_transition("diffusion_head.single_conditioning.transitions.0", 384, 768, fast_mode);
        d.sc_trans[1] = load_transition("diffusion_head.single_conditioning.transitions.1", 384, 768, fast_mode);

        d.pc_ln_w = fold_slab.f32("diffusion_head.pair_conditioning.layernorm.weight");
        d.pc_lin_w = wp("diffusion_head.pair_conditioning.linear.weight", fast_mode);
        d.pc_trans[0] = load_transition("diffusion_head.pair_conditioning.transitions.0", 128, 256, fast_mode);
        d.pc_trans[1] = load_transition("diffusion_head.pair_conditioning.transitions.1", 128, 256, fast_mode);
        d.pc_bias_ln_w = fold_slab.f32("diffusion_head.pair_conditioning.layernorm_bias.weight");
        d.pc_bias_lin_w = wp("diffusion_head.pair_conditioning.linear_bias.weight", fast_mode);

        d.enc_embed_w = wp("diffusion_head.score_model.atom_encoder.embedding_atoms.weight", fast_mode);
        d.enc_in_w = wp("diffusion_head.score_model.atom_encoder.linear_in.weight", fast_mode);
        d.enc_pair_bias_w = wp("diffusion_head.score_model.atom_encoder.stack.linear_pair_bais.weight", fast_mode);
        d.enc_blocks.resize(fold_cfg.atom_blocks);
        for (int i = 0; i < fold_cfg.atom_blocks; ++i) {
            d.enc_blocks[i] = load_atom_block(
                "diffusion_head.score_model.atom_encoder.stack.stack.blocks." + std::to_string(i), fast_mode);
        }

        d.proj_q_to_a_w = wp("diffusion_head.score_model.proj_q_to_a.0.weight", fast_mode);
        d.proj_s_to_a_ln_w = fold_slab.f32("diffusion_head.score_model.proj_s_to_a.0.weight");
        d.proj_s_to_a_w = wp("diffusion_head.score_model.proj_s_to_a.1.weight", fast_mode);

        d.dit_blocks.resize(fold_cfg.diff_blocks);
        for (int i = 0; i < fold_cfg.diff_blocks; ++i) {
            std::string p = "diffusion_head.score_model.diffusion_transformer.blocks." + std::to_string(i);
            auto& b = d.dit_blocks[i];
            b.adaln_a = load_adaln(p + ".attention.adaln_a", fast_mode);
            b.q_w = wp(p + ".attention.attn.linear_q.weight", fast_mode);
            b.q_b = fold_slab.f32(p + ".attention.attn.linear_q.bias");
            b.k_w = wp(p + ".attention.attn.linear_k.weight", fast_mode);
            b.v_w = wp(p + ".attention.attn.linear_v.weight", fast_mode);
            b.g_w = wp(p + ".attention.linear_g.weight", fast_mode);
            b.o_w = wp(p + ".attention.linear_o.weight", fast_mode);
            b.ada_out_w = wp(p + ".attention.linear_ada_out.weight", fast_mode);
            b.ada_out_b = fold_slab.f32(p + ".attention.linear_ada_out.bias");
            b.trans = load_cond_trans(p + ".transition", 768, 384, fast_mode);
        }

        d.proj_a_to_q_ln_w = fold_slab.f32("diffusion_head.score_model.proj_a_to_q.0.weight");
        d.proj_a_to_q_w = wp("diffusion_head.score_model.proj_a_to_q.1.weight", fast_mode);

        d.dec_pair_bias_w = wp("diffusion_head.score_model.atom_decoder.stack.linear_pair_bais.weight", fast_mode);
        d.dec_blocks.resize(fold_cfg.atom_blocks);
        for (int i = 0; i < fold_cfg.atom_blocks; ++i) {
            d.dec_blocks[i] = load_atom_block(
                "diffusion_head.score_model.atom_decoder.stack.stack.blocks." + std::to_string(i), fast_mode);
        }
        d.dec_out_ln_w = fold_slab.f32("diffusion_head.score_model.atom_decoder.linear_out.0.weight");
        d.dec_out_ln_b = fold_slab.f32("diffusion_head.score_model.atom_decoder.linear_out.0.bias");
        d.dec_out_w = wp("diffusion_head.score_model.atom_decoder.linear_out.1.weight", fast_mode);

        auto& c = w.conf;
        c.is_multimer = fold_cfg.is_multimer;
        c.embed_aa_w = wp("confidence_head.embed_aa.weight", fast_mode);
        c.linear_dist_w = wp("confidence_head.linear_distogram.weight", fast_mode);
        if (c.is_multimer) {
            c.proj_s_ln_w = fold_slab.f32("confidence_head.proj_s.0.weight");
            c.proj_s_ln_b = fold_slab.f32("confidence_head.proj_s.0.bias");
            c.proj_s_w = wp("confidence_head.proj_s.1.weight", fast_mode);
            c.shared_stack.resize(fold_cfg.conf_blocks);
            for (int i = 0; i < fold_cfg.conf_blocks; ++i) {
                c.shared_stack[i] = load_pair_block(
                    "confidence_head.stack.blocks." + std::to_string(i),
                    fold_cfg.channel_s, fold_cfg.channel_z,
                    fold_cfg.num_heads_main, fold_cfg.num_heads_tri, 4, false, true, fast_mode);
            }
            c.pde_ln_w = fold_slab.f32("confidence_head.pde_head.head.0.weight");
            c.pde_ln_b = fold_slab.f32("confidence_head.pde_head.head.0.bias");
            c.pde_w = wp("confidence_head.pde_head.head.1.weight", fast_mode);
        } else {
            c.single_stack.resize(fold_cfg.conf_blocks);
            c.pair_stack.resize(fold_cfg.conf_blocks);
            for (int i = 0; i < fold_cfg.conf_blocks; ++i) {
                c.single_stack[i] = load_pair_block(
                    "confidence_head.single_stack.blocks." + std::to_string(i),
                    fold_cfg.channel_s, fold_cfg.channel_z,
                    fold_cfg.num_heads_main, fold_cfg.num_heads_tri, 4, false, true, fast_mode);
                c.pair_stack[i] = load_pair_block(
                    "confidence_head.pair_stack.blocks." + std::to_string(i),
                    fold_cfg.channel_s, fold_cfg.channel_z,
                    fold_cfg.num_heads_main, fold_cfg.num_heads_tri, 4, false, false, fast_mode);
            }
        }
        c.plddt_ln_w = fold_slab.f32("confidence_head.plddt_head.head.0.weight");
        c.plddt_ln_b = fold_slab.f32("confidence_head.plddt_head.head.0.bias");
        c.plddt_w = wp("confidence_head.plddt_head.head.1.weight", fast_mode);
        c.exp_res_ln_w = fold_slab.f32("confidence_head.experimentally_resolved_head.head.0.weight");
        c.exp_res_ln_b = fold_slab.f32("confidence_head.experimentally_resolved_head.head.0.bias");
        c.exp_res_w = wp("confidence_head.experimentally_resolved_head.head.1.weight", fast_mode);
        c.pae_ln_w = fold_slab.f32("confidence_head.pae_head.head.0.weight");
        c.pae_ln_b = fold_slab.f32("confidence_head.pae_head.head.0.bias");
        c.pae_w = wp("confidence_head.pae_head.head.1.weight", fast_mode);
    }
};

}  // namespace atlasfold
}  // namespace vprot
