#pragma once

#include "metal_ctx.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace vprot {
namespace invfold {

// ESM-IF1 Alphabet (35 tokens, matching Alphabet.from_architecture("invariant_gvp")):
//   0: <null_0>, 1: <pad>, 2: <eos>, 3: <unk>,
//   4..30: L A G V S E R T I D P K Q N F Y M H W C X B U Z O . -
//   31: <null_1>, 32: <mask>, 33: <cath>, 34: <af2>
inline constexpr int ESM_IF1_VOCAB = 35;
inline constexpr int ESM_IF1_PAD_IDX = 1;
inline constexpr int ESM_IF1_EOS_IDX = 2;
inline constexpr int ESM_IF1_UNK_IDX = 3;
inline constexpr int ESM_IF1_MASK_IDX = 32;
inline constexpr int ESM_IF1_CATH_IDX = 33;
inline constexpr int ESM_IF1_AF2_IDX = 34;

inline constexpr const char* ESM_IF1_STD_AA = "LAGVSERTIDPKQNFYMHWCXBUZO.-";

inline int aa1_to_esm_if1(char c) {
    for (int i = 0; i < 27; ++i) {
        if (ESM_IF1_STD_AA[i] == c) return 4 + i;
    }
    return ESM_IF1_UNK_IDX;
}

inline char esm_if1_to_aa1(int idx) {
    if (idx >= 4 && idx < 31) return ESM_IF1_STD_AA[idx - 4];
    return 'X';
}

struct EsmIf1Config {
    int encoder_layers = 8;
    int decoder_layers = 8;
    int embed_dim = 512;
    int ffn_dim = 2048;
    int num_heads = 8;
    int vocab_size = 35;
    int gvp_layers = 4;
    int gvp_node_s = 1024;
    int gvp_node_v = 256;
    int gvp_edge_s = 32;
    int gvp_edge_v = 1;
    int top_k = 30;
    bool exact_fp32 = false;  // false = --fast (FP16 MPS / small-M simdgroup), true = --exact (strict IEEE FP32)
};

struct EsmIf1SampleOptions {
    float temperature = 1.0f;
    bool greedy = false;
    int bos_token = ESM_IF1_CATH_IDX;  // <cath> default (or <af2>)
    // Optional mask of banned tokens [35] (1.0f = omit, 0.0f = allow).
    float omit_tokens[ESM_IF1_VOCAB] = {0.0f};
};

class EsmIf1Engine {
public:
    EsmIf1Engine();
    ~EsmIf1Engine();

    EsmIf1Engine(const EsmIf1Engine&) = delete;
    EsmIf1Engine& operator=(const EsmIf1Engine&) = delete;

    void load_weights(const std::string& cudw_path, bool exact_fp32 = false);

    const EsmIf1Config& config() const { return cfg_; }
    metal::MetalMemStats vmm_stats() const { return scratch_.stats(); }
    size_t trim_scratch();
    std::string device_name() const { return ctx_.device_name(); }

    // Run full structural encoder (GVP-GNN + 8 Transformer encoder layers) on a single backbone.
    // coords_raw: [L_raw, 3, 3] (N, CA, C; NaN for missing atoms)
    // confidence_raw: optional [L_raw] in [0, 1] (nullptr -> all 1.0f)
    // Internally prepends & appends inf padding tokens (L_enc = L_raw + 2) matching CoordBatchConverter.
    void encode_backbone(int L_raw, const float* coords_raw, const float* confidence_raw = nullptr);

    // Copy cached encoder output [L_enc, D] to host for verification.
    void copy_encoder_out_to_host(std::vector<float>& out_full, int& L_enc_out) const;

    // Score a sequence (teacher-forcing full causal Transformer decoder forward).
    void score_sequence(const int32_t* target_tokens,
                        int bos_token,
                        float* logits_out,
                        float* nll_out,
                        double& ll_fullseq,
                        double& ll_withcoord);

    // Batched autoregressive sampling with incremental self-attn KV cache & static cross-attn KV cache.
    void sample_batched(int B,
                        const int32_t* partial_tokens,
                        const EsmIf1SampleOptions& opts,
                        const float* uniforms,
                        int32_t* sampled_tokens_out,
                        double* sampled_ll_out = nullptr);

private:
    struct LinearW {
        metal::MetalSlice w;
        metal::MetalSlice w16;
        metal::MetalSlice b;
    };

    struct GvpLayerWeights {
        LinearW msg_wh[3];
        LinearW msg_ws[3];
        LinearW msg_wv[3];
        LinearW msg_wg[2];
        metal::MetalSlice norm_w[2];
        metal::MetalSlice norm_b[2];
        LinearW ff_wh[2];
        LinearW ff_ws[2];
        LinearW ff_wv[2];
        LinearW ff_wg;
    };

    struct EncLayerWeights {
        metal::MetalSlice sa_ln_w, sa_ln_b;
        LinearW q, k, v, out;
        metal::MetalSlice ffn_ln_w, ffn_ln_b;
        LinearW fc1, fc2;
    };

    struct DecLayerWeights {
        metal::MetalSlice sa_ln_w, sa_ln_b;
        LinearW sa_q, sa_k, sa_v, sa_out;
        metal::MetalSlice ca_ln_w, ca_ln_b;
        LinearW ca_q, ca_k, ca_v, ca_out;
        metal::MetalSlice ffn_ln_w, ffn_ln_b;
        LinearW fc1, fc2;
    };

    LinearW load_linear(const std::string& w_name, const std::string& b_name = "");
    void resolve_weights();
    void linear_op(const metal::MetalSlice& X, const LinearW& W, const metal::MetalSlice& Y,
                   int M, int N, int K, int act = 0, float beta = 0.0f);
    void layernorm_op(const metal::MetalSlice& X, const metal::MetalSlice& gamma,
                      const metal::MetalSlice& beta, const metal::MetalSlice& Y,
                      int rows, int D, float eps = 1e-5f);
    void add_inplace_op(const metal::MetalSlice& dst, const metal::MetalSlice& src, size_t n);
    void run_gvp_module(int N_items, int si, int vi, int so, int vo, int h_dim,
                        const metal::MetalSlice& s_in, const metal::MetalSlice& v_in,
                        const LinearW& wh, const LinearW& ws,
                        const LinearW& wv, const LinearW* wg,
                        bool scalar_relu, bool vector_sigmoid,
                        const metal::MetalSlice& s_out, const metal::MetalSlice& v_out);

    EsmIf1Config cfg_;
    metal::MetalContext ctx_;
    metal::MetalWeightSlab slab_;
    metal::MetalArena scratch_;
    metal::MetalArena f16_scratch_;
    bool shader_loaded_ = false;
    bool shader_exact_ = true;

    // Resolved weight slices
    metal::MetalSlice enc_embed_tokens_;
    LinearW enc_dihed_;
    metal::MetalSlice enc_dihed_ln_g_, enc_dihed_ln_b_;
    LinearW enc_conf_;
    LinearW enc_gvp_in_;
    LinearW enc_gvp_out_;
    metal::MetalSlice enc_final_ln_w_, enc_final_ln_b_;

    // GVP graph embedding weights
    LinearW gvp_node_wh_, gvp_node_ws_, gvp_node_wv_;
    metal::MetalSlice gvp_node_ln_w_, gvp_node_ln_b_;
    LinearW gvp_edge_wh_, gvp_edge_ws_, gvp_edge_wv_;
    metal::MetalSlice gvp_edge_ln_w_, gvp_edge_ln_b_;
    LinearW gvp_conf_;

    std::vector<GvpLayerWeights> gvp_layers_;
    std::vector<EncLayerWeights> enc_layers_;
    std::vector<DecLayerWeights> dec_layers_;

    metal::MetalSlice dec_embed_tokens_;
    metal::MetalSlice dec_final_ln_w_, dec_final_ln_b_;
    LinearW dec_out_proj_;

    // Persistent encoded state in shared Metal memory
    int cached_L_raw_ = 0;
    int cached_L_enc_ = 0;
    int enc_cap_L_ = 0;
    std::vector<uint8_t> host_coord_mask_raw_;
    metal::MetalBuffer d_enc_out_;   // [L_enc, D]
    metal::MetalBuffer d_cross_k_;   // [dec_layers, H, L_enc, Dh]
    metal::MetalBuffer d_cross_v_;   // [dec_layers, H, L_enc, Dh]
};

}  // namespace invfold
}  // namespace vprot
