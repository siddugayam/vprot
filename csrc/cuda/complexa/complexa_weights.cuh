#pragma once

#include "complexa_types.hpp"
#include "cuda_utils.cuh"
#include "tc_ops.cuh"

#include <string>
#include <vector>

namespace vprot {
namespace complexa {

struct CxAdaLNWeights {
    const float* norm_cond_w = nullptr; // [dim_cond]
    const float* norm_cond_b = nullptr; // [dim_cond]
    const float* gamma_w = nullptr;     // [dim, dim_cond]
    const float* gamma_b = nullptr;     // [dim]
    const float* beta_w = nullptr;      // [dim, dim_cond] (no bias)
};

struct CxOutputScaleWeights {
    const float* gamma_w = nullptr;     // [dim, dim_cond]
    const float* gamma_b = nullptr;     // [dim]
};

struct CxTransitionWeights {
    const float* swish_w = nullptr;     // [2 * dim_inner, dim]
    const float* out_w = nullptr;       // [dim, dim_inner]
};

struct CxBlockWeights {
    // mhba
    CxAdaLNWeights attn_adaln;
    const float* node_norm_w = nullptr; // [dim]
    const float* node_norm_b = nullptr; // [dim]
    const float* qkv_w = nullptr;       // [3 * dim, dim]
    const float* qkv_b = nullptr;       // [3 * dim]
    const float* q_ln_w = nullptr;      // [dim]
    const float* q_ln_b = nullptr;      // [dim]
    const float* k_ln_w = nullptr;      // [dim]
    const float* k_ln_b = nullptr;      // [dim]
    const float* g_w = nullptr;         // [dim, dim]
    const float* g_b = nullptr;         // [dim]
    const float* out_w = nullptr;       // [dim, dim]
    const float* out_b = nullptr;       // [dim]
    const float* pair_norm_w = nullptr; // [dim_pair]
    const float* pair_norm_b = nullptr; // [dim_pair]
    const float* to_bias_w = nullptr;   // [nheads, dim_pair]
    CxOutputScaleWeights attn_scale;

    // transition
    CxAdaLNWeights trans_adaln;
    CxTransitionWeights trans;
    CxOutputScaleWeights trans_scale;
};

// Pre-folded all-layer pair bias projection:
// Since update_pair_repr=False, z_hat = LayerNorm_no_affine(pair_rep) is shared across all L layers!
// bias[l, h] = z_hat @ (to_bias_w[l, h] * pair_norm_w[l])^T + dot(to_bias_w[l, h], pair_norm_b[l])
struct CxFoldedPairBias {
    int nlayers = 0;
    int nheads = 0;
    int dim_pair = 0;
    float* d_w_f32 = nullptr;          // [nlayers * nheads, dim_pair]
    __nv_bfloat16* d_w_bf16 = nullptr; // [nlayers * nheads, dim_pair]
    float* d_b_f32 = nullptr;          // [nlayers * nheads]

    ~CxFoldedPairBias() { release(); }
    CxFoldedPairBias() = default;
    CxFoldedPairBias(const CxFoldedPairBias&) = delete;
    CxFoldedPairBias& operator=(const CxFoldedPairBias&) = delete;

    void release() {
        if (d_w_f32) { cudaFree(d_w_f32); d_w_f32 = nullptr; }
        if (d_w_bf16) { cudaFree(d_w_bf16); d_w_bf16 = nullptr; }
        if (d_b_f32) { cudaFree(d_b_f32); d_b_f32 = nullptr; }
        nlayers = nheads = dim_pair = 0;
    }

    void build(const std::vector<CxBlockWeights>& blocks, int H, int Dp, cudaStream_t stream) {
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
            CUDA_CHECK(cudaMemcpy(pn_w.data(), blocks[l].pair_norm_w, Dp * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(pn_b.data(), blocks[l].pair_norm_b, Dp * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(tb_w.data(), blocks[l].to_bias_w, static_cast<size_t>(H) * Dp * sizeof(float), cudaMemcpyDeviceToHost));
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
        CUDA_CHECK(cudaMalloc(&d_w_f32, h_w.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_w_bf16, h_w.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_b_f32, h_b.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpyAsync(d_w_f32, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_b_f32, h_b.data(), h_b.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        launch_cast_f32_to_bf16(d_w_f32, d_w_bf16, h_w.size(), stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
};

struct ComplexaDenoiserWeights {
    const float* init_seq_w = nullptr;         // [token_dim, 302]
    const float* cond_seq_w = nullptr;         // [dim_cond, 512]
    CxTransitionWeights trans_c1;              // dim_cond -> 2*dim_cond -> dim_cond
    CxTransitionWeights trans_c2;

    const float* pair_init_w = nullptr;        // [pair_repr_dim, 219]
    const float* pair_init_ln_w = nullptr;     // [pair_repr_dim]
    const float* pair_init_ln_b = nullptr;     // [pair_repr_dim]
    const float* pair_cond_w = nullptr;        // [dim_cond, 512]
    const float* pair_cond_ln_w = nullptr;     // [dim_cond]
    const float* pair_cond_ln_b = nullptr;     // [dim_cond]
    CxAdaLNWeights pair_adaln;                 // dim=pair_repr_dim, dim_cond=dim_cond

    const float* concat_seq_w = nullptr;       // [token_dim, 505] (optional)
    const float* concat_pair_w = nullptr;      // [pair_repr_dim, 213] (optional)

    std::vector<CxBlockWeights> layers;        // [nlayers]

    const float* ca_ln_w = nullptr;            // [token_dim]
    const float* ca_ln_b = nullptr;            // [token_dim]
    const float* ca_w = nullptr;               // [3, token_dim]

    const float* lat_ln_w = nullptr;           // [token_dim]
    const float* lat_ln_b = nullptr;           // [token_dim]
    const float* lat_w = nullptr;              // [latent_dim, token_dim]
};

struct ComplexaDecoderWeights {
    const float* init_seq_w = nullptr;         // [token_dim, 3 + latent_dim]
    const float* pair_init_w = nullptr;        // [pair_repr_dim, 157]
    CxTransitionWeights trans_c1;
    CxTransitionWeights trans_c2;

    std::vector<CxBlockWeights> layers;        // [nlayers]

    const float* logit_ln_w = nullptr;         // [token_dim]
    const float* logit_ln_b = nullptr;         // [token_dim]
    const float* logit_w = nullptr;            // [20, token_dim]

    const float* struct_ln_w = nullptr;        // [token_dim]
    const float* struct_ln_b = nullptr;        // [token_dim]
    const float* struct_w = nullptr;           // [111, token_dim]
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
    // Auto-detect architecture dims from packed tensor shapes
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
