#pragma once

#include "metal_ctx.hpp"
#include "pdb_quiver.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace vprot {
namespace mpnn {

struct MpnnConfig {
    int hidden_dim = 128;
    int num_encoder_layers = 3;
    int num_decoder_layers = 3;
    int vocab = 21;
    int top_k = 48;
    int num_rbf = 16;
    int num_pos_emb = 16;
    int max_rel_pos = 32;
    float scale = 30.0f;
    metal::PrecisionMode precision = metal::PrecisionMode::Fast;
};

struct MpnnSampleOptions {
    float temperature = 1e-6f;
    float omit_AAs[21] = {0};
    float bias_AAs[21] = {0};
    bool greedy = false;
};

struct MultistateBackbone {
    int L = 0;
    const float* X = nullptr;              // [L * 12] (N, CA, C, O)
    const float* mask = nullptr;           // [L]
    const int32_t* residue_idx = nullptr;  // [L]
    const int32_t* chain_labels = nullptr; // [L]
    const int32_t* S_true = nullptr;       // [L]
    float weight = 1.0f;
};

struct MultistateResult {
    int B = 0;
    int G = 0;
    int num_states = 0;
    std::vector<int32_t> group_tokens;
    std::vector<float> group_probs;
    std::vector<std::vector<int32_t>> state_S;
    std::vector<std::vector<float>> state_scores;
    std::vector<float> combined_scores;
};

class ProteinMPNNEngine {
public:
    ProteinMPNNEngine();
    ~ProteinMPNNEngine();

    ProteinMPNNEngine(const ProteinMPNNEngine&) = delete;
    ProteinMPNNEngine& operator=(const ProteinMPNNEngine&) = delete;

    void load_weights(const std::string& cudw_path, const MpnnConfig& cfg = MpnnConfig());

    void encode_backbone(int L,
                         const float* X_host,
                         const float* mask_host,
                         const int32_t* residue_idx_host,
                         const int32_t* chain_labels_host);

    void forward_log_probs(int B,
                           const int32_t* S_host,
                           const int32_t* decoding_order_host,
                           float* out_log_probs_host);

    void sample_batched(int B,
                        const int32_t* S_true_host,
                        const float* chain_mask_eff_host,
                        const int32_t* decoding_order_host,
                        const MpnnSampleOptions& opts,
                        const float* uniforms_host,
                        int32_t* out_S_host,
                        float* out_probs_host,
                        float* out_logits_host = nullptr);

    MultistateResult sample_multistate(int B,
                                       const std::vector<MultistateBackbone>& states,
                                       const std::vector<std::vector<int32_t>>& tied_groups,
                                       const MpnnSampleOptions& opts,
                                       const int32_t* group_order_host = nullptr,
                                       const float* uniforms_host = nullptr);

    const MpnnConfig& config() const { return cfg_; }
    metal::MetalMemStats enc_vmm_stats() const { return enc_arena_.stats(); }
    metal::MetalMemStats dec_vmm_stats() const { return dec_arena_.stats(); }
    size_t trim_scratch() {
        enc_arena_.reset();
        dec_arena_.reset();
        f16_arena_.reset();
        enc_cap_L_ = 0;
        enc_cap_K_ = 0;
        return enc_arena_.trim_physical(0) + dec_arena_.trim_physical(0) + f16_arena_.trim_physical(0);
    }

    void copy_encoded_to_host(std::vector<float>& h_V,
                              std::vector<float>& h_E,
                              std::vector<int32_t>& E_idx) const;

    std::string device_name() const { return ctx_.device_name(); }

private:
    struct EncLayerW {
        metal::MetalSlice W1_w, W1_w16, W1_b;
        metal::MetalSlice W2_w, W2_w16, W2_b;
        metal::MetalSlice W3_w, W3_w16, W3_b;
        metal::MetalSlice W11_w, W11_w16, W11_b;
        metal::MetalSlice W12_w, W12_w16, W12_b;
        metal::MetalSlice W13_w, W13_w16, W13_b;
        metal::MetalSlice norm1_w, norm1_b;
        metal::MetalSlice norm2_w, norm2_b;
        metal::MetalSlice norm3_w, norm3_b;
        metal::MetalSlice dense_in_w, dense_in_w16, dense_in_b;
        metal::MetalSlice dense_out_w, dense_out_w16, dense_out_b;
    };

    struct DecLayerW {
        metal::MetalSlice W1_w, W1_w16, W1_b;
        metal::MetalSlice W2_w, W2_w16, W2_b;
        metal::MetalSlice W3_w, W3_w16, W3_b;
        metal::MetalSlice norm1_w, norm1_b;
        metal::MetalSlice norm2_w, norm2_b;
        metal::MetalSlice dense_in_w, dense_in_w16, dense_in_b;
        metal::MetalSlice dense_out_w, dense_out_w16, dense_out_b;
    };

    struct Weights {
        metal::MetalSlice pos_w, pos_b;
        metal::MetalSlice edge_emb_w, edge_emb_w16;
        metal::MetalSlice norm_edges_w, norm_edges_b;
        metal::MetalSlice W_e_w, W_e_w16, W_e_b;
        metal::MetalSlice W_s_w;
        metal::MetalSlice W_out_w, W_out_b;
        std::vector<EncLayerW> enc;
        std::vector<DecLayerW> dec;
    };

    size_t arena_budget_bytes() const;
    int choose_batch_chunk(int B, size_t per_seq_dec_bytes, size_t per_seq_f16_bytes, size_t extra_per_seq_bytes = 0) const;
    void ensure_enc_capacity(int L, int K);
    void ensure_parallel_dec_capacity(int B, int L, int K);
    void ensure_step_dec_capacity(int B, int L, int K);
    void forward_log_probs_chunk(int B,
                                 const int32_t* S_host,
                                 const int32_t* decoding_order_host,
                                 float* out_log_probs_host);
    void sample_batched_chunk(int B,
                              const int32_t* S_true_host,
                              const float* chain_mask_eff_host,
                              const int32_t* decoding_order_host,
                              const MpnnSampleOptions& opts,
                              const float* uniforms_host,
                              int32_t* out_S_host,
                              float* out_probs_host,
                              float* out_logits_host);
    MultistateResult sample_multistate_chunk(int B,
                                             const std::vector<MultistateBackbone>& states,
                                             const std::vector<std::vector<int32_t>>& tied_groups,
                                             const MpnnSampleOptions& opts,
                                             const int32_t* group_order_host,
                                             const float* uniforms_host);
    void run_linear(const metal::MetalSlice& x,
                    const metal::MetalSlice& w_f32,
                    const metal::MetalSlice* w_f16,
                    const metal::MetalSlice* b,
                    const metal::MetalSlice& y,
                    int M, int N, int K, bool with_gelu);
    void run_layernorm(const metal::MetalSlice& x,
                       const metal::MetalSlice& gamma,
                       const metal::MetalSlice& beta,
                       const metal::MetalSlice& y,
                       int rows, int D);
    void run_residual_layernorm(const metal::MetalSlice& a,
                                const metal::MetalSlice& b,
                                const metal::MetalSlice& gamma,
                                const metal::MetalSlice& beta,
                                const metal::MetalSlice* row_mask,
                                const metal::MetalSlice& y,
                                int rows, int D);
    void run_ffn_residual_ln(const metal::MetalSlice& h_in,
                             const metal::MetalSlice& w_in, const metal::MetalSlice& w_in16,
                             const metal::MetalSlice& b_in,
                             const metal::MetalSlice& w_out, const metal::MetalSlice& w_out16,
                             const metal::MetalSlice& b_out,
                             const metal::MetalSlice& ln_w, const metal::MetalSlice& ln_b,
                             const metal::MetalSlice* row_mask,
                             const metal::MetalSlice& scratch_ff,
                             const metal::MetalSlice& scratch_dh,
                             const metal::MetalSlice& h_out,
                             int rows, int H);

    MpnnConfig cfg_;
    metal::MetalContext ctx_;
    metal::MetalWeightSlab slab_;
    Weights w_{};

    int enc_L_ = 0;
    int enc_K_ = 0;
    int enc_cap_L_ = 0;
    int enc_cap_K_ = 0;
    metal::MetalArena enc_arena_;

    metal::MetalArena dec_arena_;
    metal::MetalArena f16_arena_;

    metal::MetalBuffer enc_h_V_buf_;
    metal::MetalBuffer enc_h_E_buf_;
    metal::MetalBuffer enc_E_idx_buf_;
    metal::MetalBuffer enc_mask_buf_;
};

}  // namespace mpnn
}  // namespace vprot
