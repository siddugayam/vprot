#pragma once

#include "cuda_utils.cuh"
#include "graph_pool.cuh"
#include "tc_ops.cuh"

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
    bool exact_fp32 = false;  // false = --fast (FP16 on gfx908 / BF16 on gfx90a+), true = --exact (IEEE FP32)
};

struct EsmIf1SampleOptions {
    float temperature = 1.0f;
    bool greedy = false;
    int bos_token = ESM_IF1_CATH_IDX;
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
    VmmStats vmm_stats() const { return scratch_.stats(); }
    GraphPoolStats graph_stats() const { return graph_pool_.stats(); }
    size_t trim_scratch();

    void encode_backbone(int L_raw, const float* coords_raw, const float* confidence_raw = nullptr);

    void copy_encoder_out_to_host(std::vector<float>& out_full, int& L_enc_out) const;

    void score_sequence(const int32_t* target_tokens,
                        int bos_token,
                        float* logits_out,
                        float* nll_out,
                        double& ll_fullseq,
                        double& ll_withcoord);

    void sample_batched(int B,
                        const int32_t* partial_tokens,
                        const EsmIf1SampleOptions& opts,
                        const float* uniforms,
                        int32_t* sampled_tokens_out,
                        double* sampled_ll_out = nullptr);

private:
    struct GvpLayerWeights {
        const float* msg_wh[3] = {};
        const float* msg_ws_w[3] = {};
        const float* msg_ws_b[3] = {};
        const float* msg_wv[3] = {};
        const float* msg_wg_w[2] = {};
        const float* msg_wg_b[2] = {};
        const float* norm_w[2] = {};
        const float* norm_b[2] = {};
        const float* ff_wh[2] = {};
        const float* ff_ws_w[2] = {};
        const float* ff_ws_b[2] = {};
        const float* ff_wv[2] = {};
        const float* ff_wg_w = nullptr;
        const float* ff_wg_b = nullptr;
    };

    struct EncLayerWeights {
        const float* sa_ln_w = nullptr;
        const float* sa_ln_b = nullptr;
        const float* q_w = nullptr;
        const float* q_b = nullptr;
        const float* k_w = nullptr;
        const float* k_b = nullptr;
        const float* v_w = nullptr;
        const float* v_b = nullptr;
        const float* out_w = nullptr;
        const float* out_b = nullptr;
        const float* ffn_ln_w = nullptr;
        const float* ffn_ln_b = nullptr;
        const float* fc1_w = nullptr;
        const float* fc1_b = nullptr;
        const float* fc2_w = nullptr;
        const float* fc2_b = nullptr;
    };

    struct DecLayerWeights {
        const float* sa_ln_w = nullptr;
        const float* sa_ln_b = nullptr;
        const float* sa_q_w = nullptr;
        const float* sa_q_b = nullptr;
        const float* sa_k_w = nullptr;
        const float* sa_k_b = nullptr;
        const float* sa_v_w = nullptr;
        const float* sa_v_b = nullptr;
        const float* sa_out_w = nullptr;
        const float* sa_out_b = nullptr;

        const float* ca_ln_w = nullptr;
        const float* ca_ln_b = nullptr;
        const float* ca_q_w = nullptr;
        const float* ca_q_b = nullptr;
        const float* ca_k_w = nullptr;
        const float* ca_k_b = nullptr;
        const float* ca_v_w = nullptr;
        const float* ca_v_b = nullptr;
        const float* ca_out_w = nullptr;
        const float* ca_out_b = nullptr;

        const float* ffn_ln_w = nullptr;
        const float* ffn_ln_b = nullptr;
        const float* fc1_w = nullptr;
        const float* fc1_b = nullptr;
        const float* fc2_w = nullptr;
        const float* fc2_b = nullptr;
    };

    void resolve_weights();
    void linear_op(const float* X, const float* W, const float* b, float* Y,
                   int M, int N, int K, float beta = 0.0f);
    void run_gvp_module(int N_items, int si, int vi, int so, int vo, int h_dim,
                        const float* s_in, const float* v_in,
                        const float* wh, const float* ws_w, const float* ws_b,
                        const float* wv, const float* wg_w, const float* wg_b,
                        bool scalar_relu, bool vector_sigmoid,
                        float* s_out, float* v_out);

    EsmIf1Config cfg_;
    WeightSlab slab_;
    BF16Shadow bf16_;
    FP16Shadow fp16_;
    bool use_fp16_fast_ = false;
    cublasHandle_t cublas_ = nullptr;
    cudaStream_t stream_ = nullptr;
    DeviceArena scratch_;
    LruGraphPool graph_pool_;

    const float* enc_embed_tokens_ = nullptr;
    const float* enc_dihed_w_ = nullptr;
    const float* enc_dihed_b_ = nullptr;
    const float* enc_dihed_ln_g_ = nullptr;
    const float* enc_dihed_ln_b_ = nullptr;
    const float* enc_conf_w_ = nullptr;
    const float* enc_conf_b_ = nullptr;
    const float* enc_gvp_in_w_ = nullptr;
    const float* enc_gvp_in_b_ = nullptr;
    const float* enc_gvp_out_w_ = nullptr;
    const float* enc_gvp_out_b_ = nullptr;
    const float* enc_final_ln_w_ = nullptr;
    const float* enc_final_ln_b_ = nullptr;

    const float* gvp_node_wh_ = nullptr;
    const float* gvp_node_ws_w_ = nullptr;
    const float* gvp_node_ws_b_ = nullptr;
    const float* gvp_node_wv_ = nullptr;
    const float* gvp_node_ln_w_ = nullptr;
    const float* gvp_node_ln_b_ = nullptr;
    const float* gvp_edge_wh_ = nullptr;
    const float* gvp_edge_ws_w_ = nullptr;
    const float* gvp_edge_ws_b_ = nullptr;
    const float* gvp_edge_wv_ = nullptr;
    const float* gvp_edge_ln_w_ = nullptr;
    const float* gvp_edge_ln_b_ = nullptr;
    const float* gvp_conf_w_ = nullptr;
    const float* gvp_conf_b_ = nullptr;

    std::vector<GvpLayerWeights> gvp_layers_;
    std::vector<EncLayerWeights> enc_layers_;
    std::vector<DecLayerWeights> dec_layers_;

    const float* dec_embed_tokens_ = nullptr;
    const float* dec_final_ln_w_ = nullptr;
    const float* dec_final_ln_b_ = nullptr;
    const float* dec_out_proj_w_ = nullptr;

    int cached_L_raw_ = 0;
    int cached_L_enc_ = 0;
    int enc_cap_L_ = 0;
    std::vector<uint8_t> host_coord_mask_raw_;
    float* d_enc_out_ = nullptr;
    float* d_cross_k_ = nullptr;
    float* d_cross_v_ = nullptr;
};

}  // namespace invfold
}  // namespace vprot
