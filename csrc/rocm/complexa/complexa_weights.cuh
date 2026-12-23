#pragma once

#include "complexa_types.hpp"
#include "cuda_utils.cuh"
#include "tc_ops.cuh"

#include <string>
#include <vector>

namespace vprot {
namespace complexa {

struct CxAdaLNWeights {
    const float* norm_cond_w = nullptr;
    const float* norm_cond_b = nullptr;
    const float* gamma_w = nullptr;
    const float* gamma_b = nullptr;
    const float* beta_w = nullptr;
};

struct CxOutputScaleWeights {
    const float* gamma_w = nullptr;
    const float* gamma_b = nullptr;
};

struct CxTransitionWeights {
    const float* swish_w = nullptr;
    const float* out_w = nullptr;
};

struct CxBlockWeights {
    CxAdaLNWeights attn_adaln;
    const float* node_norm_w = nullptr;
    const float* node_norm_b = nullptr;
    const float* qkv_w = nullptr;
    const float* qkv_b = nullptr;
    const float* q_ln_w = nullptr;
    const float* q_ln_b = nullptr;
    const float* k_ln_w = nullptr;
    const float* k_ln_b = nullptr;
    const float* g_w = nullptr;
    const float* g_b = nullptr;
    const float* out_w = nullptr;
    const float* out_b = nullptr;
    const float* pair_norm_w = nullptr;
    const float* pair_norm_b = nullptr;
    const float* to_bias_w = nullptr;
    CxOutputScaleWeights attn_scale;

    CxAdaLNWeights trans_adaln;
    CxTransitionWeights trans;
    CxOutputScaleWeights trans_scale;
};

struct CxFoldedPairBias {
    int nlayers = 0;
    int nheads = 0;
    int dim_pair = 0;
    float* d_w_f32 = nullptr;
    __half* d_w_fp16 = nullptr;
    __hip_bfloat16* d_w_bf16 = nullptr;
    float* d_b_f32 = nullptr;

    ~CxFoldedPairBias() { release(); }
    CxFoldedPairBias() = default;
    CxFoldedPairBias(const CxFoldedPairBias&) = delete;
    CxFoldedPairBias& operator=(const CxFoldedPairBias&) = delete;

    void release() {
        if (d_w_f32) { (void)hipFree(d_w_f32); d_w_f32 = nullptr; }
        if (d_w_fp16) { (void)hipFree(d_w_fp16); d_w_fp16 = nullptr; }
        if (d_w_bf16) { (void)hipFree(d_w_bf16); d_w_bf16 = nullptr; }
        if (d_b_f32) { (void)hipFree(d_b_f32); d_b_f32 = nullptr; }
        nlayers = nheads = dim_pair = 0;
    }

    void build(const std::vector<CxBlockWeights>& blocks, int H, int Dp, hipStream_t stream) {
        release();
        nlayers = static_cast<int>(blocks.size());
        nheads = H;
        dim_pair = Dp;
        int LH = nlayers * H;
        std::vector<float> h_w(static_cast<size_t>(LH) * Dp);
        std::vector<float> h_b(static_cast<size_t>(LH), 0.0f);
        std::vector<float> pn_w(static_cast<size_t>(Dp)), pn_b(static_cast<size_t>(Dp));
        std::vector<float> tb_w(static_cast<size_t>(H) * Dp);

        for (int l = 0; l < nlayers; ++l) {
            HIP_CHECK(hipMemcpy(pn_w.data(), blocks[l].pair_norm_w, Dp * sizeof(float), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(pn_b.data(), blocks[l].pair_norm_b, Dp * sizeof(float), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(tb_w.data(), blocks[l].to_bias_w, static_cast<size_t>(H) * Dp * sizeof(float), hipMemcpyDeviceToHost));
            for (int h = 0; h < H; ++h) {
                double bsum = 0.0;
                for (int c = 0; c < Dp; ++c) {
                    float wv = tb_w[static_cast<size_t>(h) * Dp + c];
                    h_w[static_cast<size_t>(l * H + h) * Dp + c] = wv * pn_w[c];
                    bsum += static_cast<double>(wv) * static_cast<double>(pn_b[c]);
                }
                h_b[static_cast<size_t>(l * H + h)] = static_cast<float>(bsum);
            }
        }
        HIP_CHECK(hipMalloc(&d_w_f32, h_w.size() * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_w_fp16, h_w.size() * sizeof(__half)));
        HIP_CHECK(hipMalloc(&d_w_bf16, h_w.size() * sizeof(__hip_bfloat16)));
        HIP_CHECK(hipMalloc(&d_b_f32, h_b.size() * sizeof(float)));
        HIP_CHECK(hipMemcpyAsync(d_w_f32, h_w.data(), h_w.size() * sizeof(float), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_b_f32, h_b.data(), h_b.size() * sizeof(float), hipMemcpyHostToDevice, stream));
        launch_cast_f32_to_fp16(d_w_f32, d_w_fp16, h_w.size(), stream);
        launch_cast_f32_to_bf16(d_w_f32, d_w_bf16, h_w.size(), stream);
        HIP_CHECK(hipStreamSynchronize(stream));
    }
};

struct ComplexaDenoiserWeights {
    const float* init_seq_w = nullptr;
    const float* cond_seq_w = nullptr;
    CxTransitionWeights trans_c1;
    CxTransitionWeights trans_c2;

    const float* pair_init_w = nullptr;
    const float* pair_init_ln_w = nullptr;
    const float* pair_init_ln_b = nullptr;
    const float* pair_cond_w = nullptr;
    const float* pair_cond_ln_w = nullptr;
    const float* pair_cond_ln_b = nullptr;
    CxAdaLNWeights pair_adaln;

    const float* concat_seq_w = nullptr;
    const float* concat_pair_w = nullptr;

    std::vector<CxBlockWeights> layers;

    const float* ca_ln_w = nullptr;
    const float* ca_ln_b = nullptr;
    const float* ca_w = nullptr;

    const float* lat_ln_w = nullptr;
    const float* lat_ln_b = nullptr;
    const float* lat_w = nullptr;
};

struct ComplexaDecoderWeights {
    const float* init_seq_w = nullptr;
    const float* pair_init_w = nullptr;
    CxTransitionWeights trans_c1;
    CxTransitionWeights trans_c2;

    std::vector<CxBlockWeights> layers;

    const float* logit_ln_w = nullptr;
    const float* logit_ln_b = nullptr;
    const float* logit_w = nullptr;

    const float* struct_ln_w = nullptr;
    const float* struct_ln_b = nullptr;
    const float* struct_w = nullptr;
};

inline CxAdaLNWeights bind_cx_adaln(const WeightSlab& slab, const std::string& pfx) {
    CxAdaLNWeights w;
    w.norm_cond_w = slab.f32(pfx + "norm_cond.weight");
    w.norm_cond_b = slab.f32(pfx + "norm_cond.bias");
    w.gamma_w = slab.f32(pfx + "to_gamma.0.weight");
    w.gamma_b = slab.f32(pfx + "to_gamma.0.bias");
    w.beta_w = slab.f32(pfx + "to_beta.weight");
    return w;
}

inline CxOutputScaleWeights bind_cx_scale(const WeightSlab& slab, const std::string& pfx) {
    CxOutputScaleWeights w;
    w.gamma_w = slab.f32(pfx + "to_adaln_zero_gamma.0.weight");
    w.gamma_b = slab.f32(pfx + "to_adaln_zero_gamma.0.bias");
    return w;
}

inline CxTransitionWeights bind_cx_trans(const WeightSlab& slab, const std::string& pfx) {
    CxTransitionWeights w;
    w.swish_w = slab.f32(pfx + "swish_linear.0.weight");
    w.out_w = slab.f32(pfx + "linear_out.weight");
    return w;
}

inline CxBlockWeights bind_cx_block(const WeightSlab& slab, const std::string& pfx) {
    CxBlockWeights w;
    const std::string m = pfx + "mhba.";
    w.attn_adaln = bind_cx_adaln(slab, m + "adaln.");
    w.node_norm_w = slab.f32(m + "mha.node_norm.weight");
    w.node_norm_b = slab.f32(m + "mha.node_norm.bias");
    w.qkv_w = slab.f32(m + "mha.to_qkv.weight");
    w.qkv_b = slab.f32(m + "mha.to_qkv.bias");
    w.q_ln_w = slab.f32(m + "mha.q_layer_norm.weight");
    w.q_ln_b = slab.f32(m + "mha.q_layer_norm.bias");
    w.k_ln_w = slab.f32(m + "mha.k_layer_norm.weight");
    w.k_ln_b = slab.f32(m + "mha.k_layer_norm.bias");
    w.g_w = slab.f32(m + "mha.to_g.weight");
    w.g_b = slab.f32(m + "mha.to_g.bias");
    w.out_w = slab.f32(m + "mha.to_out_node.weight");
    w.out_b = slab.f32(m + "mha.to_out_node.bias");
    w.pair_norm_w = slab.f32(m + "mha.pair_norm.weight");
    w.pair_norm_b = slab.f32(m + "mha.pair_norm.bias");
    w.to_bias_w = slab.f32(m + "mha.to_bias.weight");
    w.attn_scale = bind_cx_scale(slab, m + "scale_output.");

    const std::string t = pfx + "transition.";
    w.trans_adaln = bind_cx_adaln(slab, t + "adaln.");
    w.trans = bind_cx_trans(slab, t + "transition.");
    w.trans_scale = bind_cx_scale(slab, t + "scale_output.");
    return w;
}

inline ComplexaDenoiserWeights bind_denoiser_weights(const WeightSlab& slab, ComplexaDenoiserConfig& cfg) {
    ComplexaDenoiserWeights w;
    const auto& init_tv = slab.get("init_repr_factory.linear_out.weight");
    cfg.token_dim = static_cast<int>(init_tv.shape[0]);
    cfg.init_seq_in_dim = static_cast<int>(init_tv.shape[1]);

    const auto& cond_tv = slab.get("cond_factory.linear_out.weight");
    cfg.dim_cond = static_cast<int>(cond_tv.shape[0]);
    cfg.cond_seq_in_dim = static_cast<int>(cond_tv.shape[1]);

    const auto& pair_tv = slab.get("pair_repr_builder.init_repr_factory.linear_out.weight");
    cfg.pair_repr_dim = static_cast<int>(pair_tv.shape[0]);
    cfg.pair_init_in_dim = static_cast<int>(pair_tv.shape[1]);

    const auto& lat_tv = slab.get("local_latents_linear.1.weight");
    cfg.latent_dim = static_cast<int>(lat_tv.shape[0]);

    const auto& b0_tv = slab.get("transformer_layers.0.mhba.mha.to_bias.weight");
    cfg.nheads = static_cast<int>(b0_tv.shape[0]);

    int nl = 0;
    while (slab.has("transformer_layers." + std::to_string(nl) + ".mhba.mha.to_qkv.weight")) ++nl;
    cfg.nlayers = nl;

    w.init_seq_w = init_tv.f32();
    w.cond_seq_w = cond_tv.f32();
    w.trans_c1 = bind_cx_trans(slab, "transition_c_1.");
    w.trans_c2 = bind_cx_trans(slab, "transition_c_2.");

    w.pair_init_w = pair_tv.f32();
    w.pair_init_ln_w = slab.f32("pair_repr_builder.init_repr_factory.ln_out.weight");
    w.pair_init_ln_b = slab.f32("pair_repr_builder.init_repr_factory.ln_out.bias");
    w.pair_cond_w = slab.f32("pair_repr_builder.cond_factory.linear_out.weight");
    w.pair_cond_ln_w = slab.f32("pair_repr_builder.cond_factory.ln_out.weight");
    w.pair_cond_ln_b = slab.f32("pair_repr_builder.cond_factory.ln_out.bias");
    w.pair_adaln = bind_cx_adaln(slab, "pair_repr_builder.adaln.");

    cfg.has_concat = slab.has("concat_factory.linear_out.weight");
    if (cfg.has_concat) {
        const auto& ctv = slab.get("concat_factory.linear_out.weight");
        cfg.concat_seq_in_dim = static_cast<int>(ctv.shape[1]);
        w.concat_seq_w = ctv.f32();
    }
    cfg.has_concat_pair = slab.has("concat_pair_factory.linear_out.weight");
    if (cfg.has_concat_pair) {
        const auto& cptv = slab.get("concat_pair_factory.linear_out.weight");
        cfg.concat_pair_in_dim = static_cast<int>(cptv.shape[1]);
        w.concat_pair_w = cptv.f32();
    }

    w.layers.resize(static_cast<size_t>(cfg.nlayers));
    for (int l = 0; l < cfg.nlayers; ++l) {
        w.layers[l] = bind_cx_block(slab, "transformer_layers." + std::to_string(l) + ".");
    }

    w.ca_ln_w = slab.f32("ca_linear.0.weight");
    w.ca_ln_b = slab.f32("ca_linear.0.bias");
    w.ca_w = slab.f32("ca_linear.1.weight");

    w.lat_ln_w = slab.f32("local_latents_linear.0.weight");
    w.lat_ln_b = slab.f32("local_latents_linear.0.bias");
    w.lat_w = lat_tv.f32();
    return w;
}

inline ComplexaDecoderWeights bind_decoder_weights(const WeightSlab& slab, ComplexaDecoderConfig& cfg) {
    ComplexaDecoderWeights w;
    const auto& init_tv = slab.get("init_repr_factory.linear_out.weight");
    cfg.token_dim = static_cast<int>(init_tv.shape[0]);
    cfg.latent_dim = static_cast<int>(init_tv.shape[1]) - 3;

    const auto& pair_tv = slab.get("pair_rep_factory.linear_out.weight");
    cfg.pair_repr_dim = static_cast<int>(pair_tv.shape[0]);

    const auto& c1_tv = slab.get("transition_c_1.linear_out.weight");
    cfg.dim_cond = static_cast<int>(c1_tv.shape[0]);

    const auto& b0_tv = slab.get("transformer_layers.0.mhba.mha.to_bias.weight");
    cfg.nheads = static_cast<int>(b0_tv.shape[0]);

    int nl = 0;
    while (slab.has("transformer_layers." + std::to_string(nl) + ".mhba.mha.to_qkv.weight")) ++nl;
    cfg.nlayers = nl;

    w.init_seq_w = init_tv.f32();
    w.pair_init_w = pair_tv.f32();
    w.trans_c1 = bind_cx_trans(slab, "transition_c_1.");
    w.trans_c2 = bind_cx_trans(slab, "transition_c_2.");

    w.layers.resize(static_cast<size_t>(cfg.nlayers));
    for (int l = 0; l < cfg.nlayers; ++l) {
        w.layers[l] = bind_cx_block(slab, "transformer_layers." + std::to_string(l) + ".");
    }

    w.logit_ln_w = slab.f32("logit_linear.0.weight");
    w.logit_ln_b = slab.f32("logit_linear.0.bias");
    w.logit_w = slab.f32("logit_linear.1.weight");

    w.struct_ln_w = slab.f32("struct_linear.0.weight");
    w.struct_ln_b = slab.f32("struct_linear.0.bias");
    w.struct_w = slab.f32("struct_linear.1.weight");
    return w;
}

}  // namespace complexa
}  // namespace vprot
