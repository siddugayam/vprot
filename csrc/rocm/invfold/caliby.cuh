#pragma once

#include "cuda_utils.cuh"
#include "graph_pool.cuh"
#include "tc_ops.cuh"

#include <cstdint>
#include <string>
#include <vector>

namespace vprot {
namespace invfold {

inline constexpr int CALIBY_AF3_VOCAB = 32;
inline constexpr int CALIBY_POTTS_VOCAB = 22;
inline constexpr int CALIBY_AF3_UNK_IDX = 20;
inline constexpr int CALIBY_AF3_GAP_IDX = 31;
inline constexpr int CALIBY_POTTS_UNK_IDX = 20;
inline constexpr int CALIBY_POTTS_GAP_IDX = 21;

inline constexpr const char* CALIBY_AA20 = "ARNDCQEGHILKMFPSTWYV";

inline int aa1_to_caliby(char c) {
    for (int i = 0; i < 20; ++i) {
        if (CALIBY_AA20[i] == c) return i;
    }
    if (c == '-') return CALIBY_POTTS_GAP_IDX;
    return CALIBY_POTTS_UNK_IDX;
}

inline int aa3_to_caliby(const std::string& aa3) {
    static const char* kAA3[20] = {
        "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
        "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"
    };
    if (aa3 == "MSE") return 12;
    if (aa3 == "HID" || aa3 == "HIE" || aa3 == "HIP") return 8;
    if (aa3 == "CYX") return 4;
    for (int i = 0; i < 20; ++i) {
        if (aa3 == kAA3[i]) return i;
    }
    return CALIBY_POTTS_UNK_IDX;
}

inline char caliby_to_aa1(int idx) {
    if (idx >= 0 && idx < 20) return CALIBY_AA20[idx];
    if (idx == CALIBY_POTTS_GAP_IDX || idx == CALIBY_AF3_GAP_IDX) return '-';
    return 'X';
}

struct CalibyConfig {
    int n_channel = 128;
    int k_neighbors = 48;
    int n_layers = 3;
    int num_rbf = 16;
    int num_pos_emb = 16;
    int n_tokens = 32;
    int k_neighbors_potts = 48;
    int model_version = 0;
    bool ca_only = false;
    bool use_multichain_encoding = false;
    int potts_param_type = 1;
    int num_factors = 0;
    bool symmetric_J = true;
    bool has_W_out = true;
    bool scale_beta = false;
    int edge_in = 8481;
    bool exact_fp32 = false;  // false = --fast (FP16 on gfx908 / BF16 on gfx90a+), true = --exact (IEEE FP32)
};

struct CalibyStructureInput {
    int L = 0;
    std::vector<float> atom14_coords;
    std::vector<float> atom14_cond_mask;
    std::vector<int32_t> restype;
    std::vector<float> seq_cond_mask;
    std::vector<float> token_exists_mask;
    std::vector<int32_t> residue_index;
    std::vector<int32_t> asym_id;
};

struct CalibyPottsParams {
    int L = 0;
    int K = 0;
    std::vector<float> h;
    std::vector<float> J;
    std::vector<int32_t> edge_idx;
    std::vector<float> mask_i;
    std::vector<float> mask_ij;
    std::vector<float> logits;
};

struct CalibySampleOptions {
    int num_sweeps = 500;
    float temperature = 0.01f;
    float temperature_init = 1.0f;
    float annealing_fraction = 0.8f;
    float dlmc_dt = 0.1f;
    bool use_lcp_penalty = true;
    float lcp_entropy_min = 2.32f;
    int lcp_window = 30;
    bool greedy = false;
    int seed = 42;
    float omit_tokens[CALIBY_POTTS_VOCAB] = {0.0f};
};

class CalibyEngine {
public:
    CalibyEngine();
    ~CalibyEngine();

    CalibyEngine(const CalibyEngine&) = delete;
    CalibyEngine& operator=(const CalibyEngine&) = delete;

    void load_weights(const std::string& cudw_path, bool exact_fp32 = false);

    const CalibyConfig& config() const { return cfg_; }
    VmmStats vmm_stats() const { return scratch_.stats(); }
    GraphPoolStats graph_stats() const { return graph_pool_.stats(); }
    size_t trim_scratch();

    void predict_potts(const CalibyStructureInput& input, CalibyPottsParams& out_potts);

    void predict_potts_ensemble(const std::vector<CalibyStructureInput>& inputs, CalibyPottsParams& out_potts);

    void score_sequence(const CalibyPottsParams& potts,
                        const int32_t* seq_potts,
                        double& total_energy,
                        double& mean_ll,
                        std::vector<float>* U_i_out = nullptr);

    void sample_potts_dlmc(const CalibyPottsParams& potts,
                           int B,
                           const int32_t* init_seq_potts,
                           const float* design_mask,
                           const int32_t* asym_id,
                           const CalibySampleOptions& opts,
                           int32_t* sampled_seq_out,
                           double* sampled_energy_out,
                           double* sampled_ll_out = nullptr);

private:
    struct EncLayerW {
        const float* norm1_w = nullptr; const float* norm1_b = nullptr;
        const float* norm2_w = nullptr; const float* norm2_b = nullptr;
        const float* W1_w = nullptr;    const float* W1_b = nullptr;
        const float* W2_w = nullptr;    const float* W2_b = nullptr;
        const float* W3_w = nullptr;    const float* W3_b = nullptr;
        const float* dense_in_w = nullptr;  const float* dense_in_b = nullptr;
        const float* dense_out_w = nullptr; const float* dense_out_b = nullptr;
        const float* W11_w = nullptr;   const float* W11_b = nullptr;
        const float* W12_w = nullptr;   const float* W12_b = nullptr;
        const float* W13_w = nullptr;   const float* W13_b = nullptr;
        const float* norm3_w = nullptr; const float* norm3_b = nullptr;
    };

    struct DecLayerW {
        const float* norm1_w = nullptr; const float* norm1_b = nullptr;
        const float* norm2_w = nullptr; const float* norm2_b = nullptr;
        const float* W1_w = nullptr;    const float* W1_b = nullptr;
        const float* W2_w = nullptr;    const float* W2_b = nullptr;
        const float* W3_w = nullptr;    const float* W3_b = nullptr;
        const float* dense_in_w = nullptr;  const float* dense_in_b = nullptr;
        const float* dense_out_w = nullptr; const float* dense_out_b = nullptr;
        const float* W11_w = nullptr;   const float* W11_b = nullptr;
        const float* W12_w = nullptr;   const float* W12_b = nullptr;
        const float* W13_w = nullptr;   const float* W13_b = nullptr;
        const float* norm3_w = nullptr; const float* norm3_b = nullptr;
        bool has_edge_update = true;
    };

    void resolve_weights();
    void linear_op(const float* X, const float* W, const float* b, float* Y,
                   int M, int N, int K, float beta = 0.0f);

    CalibyConfig cfg_;
    WeightSlab slab_;
    BF16Shadow bf16_;
    FP16Shadow fp16_;
    bool use_fp16_fast_ = false;
    cublasHandle_t cublas_ = nullptr;
    cudaStream_t stream_ = nullptr;
    DeviceArena scratch_;
    LruGraphPool graph_pool_;

    const float* pos_lin_w_ = nullptr;
    const float* pos_lin_b_ = nullptr;
    const float* edge_emb_w_ = nullptr;
    const float* norm_edges_w_ = nullptr;
    const float* norm_edges_b_ = nullptr;
    const float* W_e_w_ = nullptr;
    const float* W_s_w_ = nullptr;
    std::vector<EncLayerW> enc_layers_;
    std::vector<DecLayerW> dec_layers_;

    float potts_scale_ = 1.0f;
    float potts_beta_ = 1.0f;
    const float* potts_W_h_w_ = nullptr;
    const float* potts_W_h_b_ = nullptr;
    const float* potts_W_J_w_ = nullptr;
    const float* potts_W_J_b_ = nullptr;
    const float* potts_W_Jl_w_ = nullptr;
    const float* potts_W_Jl_b_ = nullptr;
    const float* potts_W_Jr_w_ = nullptr;
    const float* potts_W_Jr_b_ = nullptr;
    const float* potts_W_h_bg_w_ = nullptr;
    const float* potts_W_h_bg_b_ = nullptr;
    const float* potts_W_J_bg_w_ = nullptr;
    const float* potts_W_J_bg_b_ = nullptr;

    const float* W_out_w_ = nullptr;
    const float* W_out_b_ = nullptr;
};

}  // namespace invfold
}  // namespace vprot
