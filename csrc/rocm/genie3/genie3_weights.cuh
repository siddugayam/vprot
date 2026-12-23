#pragma once

#include "cuda_utils.cuh"
#include "genie3_types.hpp"
#include "hip_compat.hpp"
#include "tc_ops.cuh"

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace vprot {
namespace genie3 {

struct LinearWB {
    const float* w = nullptr; // [out_dim, in_dim] FP32
    const float* b = nullptr; // [out_dim] FP32 or nullptr
    const __half* w_fp16 = nullptr;
    const __hip_bfloat16* w_bf16 = nullptr;
    int out_dim = 0;
    int in_dim = 0;
};

struct LayerNormWB {
    const float* w = nullptr;
    const float* b = nullptr;
    int dim = 0;
};

struct TriMulWeights {
    LinearWB a_p, a_g, b_p, b_g, g, z;
    LayerNormWB ln_in, ln_out;
};

struct PairTransitionWeights {
    LayerNormWB ln;
    LinearWB l1; // [512, 128]
    LinearWB l2; // [128, 512]
};

struct StructTransitionWeights {
    LinearWB l1, l2, l3; // [384, 384]
    LayerNormWB ln;
};

struct ReducedIPAWeights {
    LinearWB q;   // [192, 384]
    LinearWB kv;  // [384, 384]
    LinearWB b;   // [12, 128]
    LinearWB out; // [384, 1728]
};

struct LatentBlockWeights {
    ReducedIPAWeights ipa;
    LayerNormWB ipa_ln;
    StructTransitionWeights ipa_trans;
    LinearWB linear_pi; // [128, 384] no bias
    LinearWB linear_pj; // [128, 384] no bias
    LinearWB linear_p;  // [128, 128] no bias
    TriMulWeights tri_mul_out;
    TriMulWeights tri_mul_in;
    PairTransitionWeights pair_trans;
};

struct FullIPAWeights {
    LinearWB q;       // [192, 384]
    LinearWB kv;      // [384, 384]
    LinearWB q_pts;   // [144, 384]
    LinearWB kv_pts;  // [432, 384]
    LinearWB b;       // [12, 128]
    LinearWB out;     // [384, 2112]
    const float* head_weights = nullptr; // [12]
    const float* gamma = nullptr;        // [12] = softplus(hw) * sqrt(1/(3*Pq*4.5))
};

struct StructureLayerWeights {
    FullIPAWeights ipa;
    LayerNormWB ipa_ln;
    StructTransitionWeights trans;
    LinearWB bb_update; // [6, 384]
};

class Genie3Weights {
public:
    Genie3Config cfg;
    LinearWB single_linear;        // [384, 1158] no bias
    LinearWB pair_zi;              // [128, 384] no bias
    LinearWB pair_zj;              // [128, 384] no bias
    LinearWB pair_relpos;          // [128, 139] no bias
    LinearWB pair_template;        // [128, 73] no bias
    LinearWB pair_cond_template;   // [128, 71] no bias
    std::vector<LatentBlockWeights> latent_blocks;
    LinearWB seq_l0, seq_l2, seq_l4; // [256,384], [256,256], [20,256] no bias
    std::vector<StructureLayerWeights> struct_layers;

    Genie3Weights() = default;
    ~Genie3Weights() { clear(); }
    Genie3Weights(const Genie3Weights&) = delete;
    Genie3Weights& operator=(const Genie3Weights&) = delete;

    void clear() {
        if (d_gamma_slab_) { (void)hipFree(d_gamma_slab_); d_gamma_slab_ = nullptr; }
        slab_.release();
        latent_blocks.clear();
        struct_layers.clear();
        loaded_ = false;
        fast_prepared_ = false;
        use_fp16_fast_ = false;
    }

    bool is_loaded() const { return loaded_; }
    bool is_fast_prepared() const { return fast_prepared_; }
    bool use_fp16_fast() const { return use_fp16_fast_; }

    void load(const std::string& path, bool prepare_fast, hipStream_t stream) {
        clear();
        slab_.load(path, stream);
        use_fp16_fast_ = vprot::rocm_prefer_fp16_fast();
        if (prepare_fast) {
            if (use_fp16_fast_) {
                slab_.build_fp16_shadow(stream);
            } else {
                slab_.build_bf16_shadow(stream);
            }
            fast_prepared_ = true;
        }

        if (slab_.has("meta.config")) {
            const auto& tv = slab_.get("meta.config");
            size_t cnt = tv.nbytes / sizeof(int32_t);
            std::vector<int32_t> meta(cnt);
            HIP_CHECK(hipMemcpyAsync(meta.data(), tv.d_ptr, tv.nbytes, hipMemcpyDeviceToHost, stream));
            HIP_CHECK(hipStreamSynchronize(stream));
            if (meta.size() >= 12) {
                cfg.c_s = meta[0];
                cfg.c_z = meta[1];
                cfg.n_pair_layers = meta[2];
                cfg.n_struct_layers = meta[3];
                cfg.n_global_token = meta[4];
                cfg.n_head_ipa = meta[5];
                cfg.c_hidden_ipa = meta[6];
                cfg.n_qk_point = meta[7];
                cfg.n_v_point = meta[8];
                cfg.n_timestep = meta[9];
                cfg.c_s_input = meta[10];
                cfg.c_seq_hidden = meta[11];
            }
        }
        if (cfg.c_s != 384 || cfg.c_z != 128 || cfg.n_head_ipa != 12 ||
            cfg.c_hidden_ipa != 16 || cfg.n_qk_point != 4 || cfg.n_v_point != 8) {
            throw std::runtime_error("Unsupported Genie 3 config dimensions in " + path);
        }

        auto get_lin = [&](const std::string& prefix, bool has_bias) -> LinearWB {
            LinearWB lw;
            const auto& tv = slab_.get(prefix + ".weight");
            if (tv.shape.size() != 2) {
                throw std::runtime_error("Expected 2D linear weight: " + prefix);
            }
            lw.out_dim = static_cast<int>(tv.shape[0]);
            lw.in_dim = static_cast<int>(tv.shape[1]);
            lw.w = tv.f32();
            if (slab_.has_fp16()) lw.w_fp16 = slab_.fp16(prefix + ".weight");
            if (slab_.has_bf16()) lw.w_bf16 = slab_.bf16(prefix + ".weight");
            if (has_bias) lw.b = slab_.f32(prefix + ".bias");
            return lw;
        };
        auto get_ln = [&](const std::string& prefix) -> LayerNormWB {
            LayerNormWB ln;
            const auto& tv = slab_.get(prefix + ".weight");
            ln.dim = static_cast<int>(tv.shape[0]);
            ln.w = tv.f32();
            ln.b = slab_.f32(prefix + ".bias");
            return ln;
        };
        auto get_trimul = [&](const std::string& prefix) -> TriMulWeights {
            TriMulWeights tm;
            tm.a_p = get_lin(prefix + ".linear_a_p", true);
            tm.a_g = get_lin(prefix + ".linear_a_g", true);
            tm.b_p = get_lin(prefix + ".linear_b_p", true);
            tm.b_g = get_lin(prefix + ".linear_b_g", true);
            tm.g   = get_lin(prefix + ".linear_g", true);
            tm.z   = get_lin(prefix + ".linear_z", true);
            tm.ln_in = get_ln(prefix + ".layer_norm_in");
            tm.ln_out = get_ln(prefix + ".layer_norm_out");
            return tm;
        };
        auto get_strans = [&](const std::string& prefix) -> StructTransitionWeights {
            StructTransitionWeights st;
            st.l1 = get_lin(prefix + ".layers.0.linear_1", true);
            st.l2 = get_lin(prefix + ".layers.0.linear_2", true);
            st.l3 = get_lin(prefix + ".layers.0.linear_3", true);
            st.ln = get_ln(prefix + ".layer_norm");
            return st;
        };

        single_linear = get_lin("single_feature_net.linear", false);
        pair_zi = get_lin("pair_feature_net.linear_zi", false);
        pair_zj = get_lin("pair_feature_net.linear_zj", false);
        pair_relpos = get_lin("pair_feature_net.relpos_embedder.linear_relpos", false);
        pair_template = get_lin("pair_feature_net.linear_template", false);
        pair_cond_template = get_lin("pair_feature_net.linear_cond_template", false);

        latent_blocks.resize(cfg.n_pair_layers);
        for (int l = 0; l < cfg.n_pair_layers; ++l) {
            std::string p = "pair_transform_net.net." + std::to_string(l);
            auto& b = latent_blocks[l];
            b.ipa.q = get_lin(p + ".ipa.linear_q", true);
            b.ipa.kv = get_lin(p + ".ipa.linear_kv", true);
            b.ipa.b = get_lin(p + ".ipa.linear_b", true);
            b.ipa.out = get_lin(p + ".ipa.linear_out", true);
            b.ipa_ln = get_ln(p + ".ipa_layer_norm");
            b.ipa_trans = get_strans(p + ".ipa_transition");
            b.linear_pi = get_lin(p + ".linear_pi", false);
            b.linear_pj = get_lin(p + ".linear_pj", false);
            b.linear_p = get_lin(p + ".linear_p", false);
            b.tri_mul_out = get_trimul(p + ".tri_mul_out");
            b.tri_mul_in = get_trimul(p + ".tri_mul_in");
            b.pair_trans.ln = get_ln(p + ".pair_transition.layer_norm");
            b.pair_trans.l1 = get_lin(p + ".pair_transition.linear_1", true);
            b.pair_trans.l2 = get_lin(p + ".pair_transition.linear_2", true);
        }

        seq_l0 = get_lin("sequence_net.net.0", false);
        seq_l2 = get_lin("sequence_net.net.2", false);
        seq_l4 = get_lin("sequence_net.net.4", false);

        std::vector<float> h_gammas(static_cast<size_t>(cfg.n_struct_layers) * cfg.n_head_ipa);
        const double pt_scale = std::sqrt(1.0 / (3.0 * (cfg.n_qk_point * 9.0 / 2.0)));
        std::vector<float> hw(cfg.n_head_ipa);

        struct_layers.resize(cfg.n_struct_layers);
        for (int l = 0; l < cfg.n_struct_layers; ++l) {
            std::string p = "structure_net.net." + std::to_string(l);
            auto& sl = struct_layers[l];
            sl.ipa.q = get_lin(p + ".ipa.linear_q", true);
            sl.ipa.kv = get_lin(p + ".ipa.linear_kv", true);
            sl.ipa.q_pts = get_lin(p + ".ipa.linear_q_points", true);
            sl.ipa.kv_pts = get_lin(p + ".ipa.linear_kv_points", true);
            sl.ipa.b = get_lin(p + ".ipa.linear_b", true);
            sl.ipa.out = get_lin(p + ".ipa.linear_out", true);
            sl.ipa.head_weights = slab_.f32(p + ".ipa.head_weights");
            HIP_CHECK(hipMemcpyAsync(hw.data(), sl.ipa.head_weights,
                                     cfg.n_head_ipa * sizeof(float),
                                     hipMemcpyDeviceToHost, stream));
            HIP_CHECK(hipStreamSynchronize(stream));
            for (int h = 0; h < cfg.n_head_ipa; ++h) {
                float x = hw[h];
                float sp = (x > 20.0f) ? x : std::log1pf(std::exp(x));
                h_gammas[static_cast<size_t>(l) * cfg.n_head_ipa + h] =
                    static_cast<float>(static_cast<double>(sp) * pt_scale);
            }
            sl.ipa_ln = get_ln(p + ".ipa_layer_norm");
            sl.trans = get_strans(p + ".transition");
            sl.bb_update = get_lin(p + ".bb_update.linear", true);
        }

        HIP_CHECK(hipMalloc(&d_gamma_slab_, h_gammas.size() * sizeof(float)));
        HIP_CHECK(hipMemcpyAsync(d_gamma_slab_, h_gammas.data(),
                                 h_gammas.size() * sizeof(float),
                                 hipMemcpyHostToDevice, stream));
        for (int l = 0; l < cfg.n_struct_layers; ++l) {
            struct_layers[l].ipa.gamma = d_gamma_slab_ + static_cast<size_t>(l) * cfg.n_head_ipa;
        }

        HIP_CHECK(hipStreamSynchronize(stream));
        loaded_ = true;
    }

private:
    WeightSlab slab_;
    float* d_gamma_slab_ = nullptr;
    bool loaded_ = false;
    bool fast_prepared_ = false;
    bool use_fp16_fast_ = false;
};

} // namespace genie3
} // namespace vprot
