#pragma once

#include "metal_ctx.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace vprot {
namespace invfold {

// Caliby AF3 token vocabulary (32 tokens):
//   0..19:  A R N D C Q E G H I L K M F P S T W Y V  (AF2/AF3 STANDARD_AA)
//   20:     UNK (X)
//   21..25: RNA (A, G, C, U, N)
//   26..30: DNA (DA, DG, DC, DT, DN)
//   31:     GAP (<G>)
// Reduced Potts vocabulary (22 tokens):
//   0..19:  A R N D C Q E G H I L K M F P S T W Y V
//   20:     UNK (X)
//   21:     GAP (<G>, maps to AF3 index 31)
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
    int model_version = 0;        // 0: 23x23 pairwise RBF (caliby.ckpt); 1: 5x5 + 4x10 RBF (v1)
    bool ca_only = false;
    bool use_multichain_encoding = false;
    int potts_param_type = 1;     // 0=linear, 1=factor, 2=score, 3=score_zsum, 4=score_scale
    int num_factors = 0;
    bool symmetric_J = true;
    bool has_W_out = true;
    bool scale_beta = false;
    int edge_in = 8481;
    bool exact_fp32 = false;      // false = --fast (FP16 MPS), true = --exact (strict IEEE FP32)
};

struct CalibyStructureInput {
    int L = 0;
    std::vector<float> atom14_coords;      // [L * 14 * 3]
    std::vector<float> atom14_cond_mask;   // [L * 14]
    std::vector<int32_t> restype;          // [L]
    std::vector<float> seq_cond_mask;      // [L]
    std::vector<float> token_exists_mask;  // [L]
    std::vector<int32_t> residue_index;    // [L]
    std::vector<int32_t> asym_id;          // [L]
};

struct CalibyPottsParams {
    int L = 0;
    int K = 0;
    std::vector<float> h;          // [L * 22]
    std::vector<float> J;          // [L * K * 22 * 22]
    std::vector<int32_t> edge_idx; // [L * K]
    std::vector<float> mask_i;     // [L]
    std::vector<float> mask_ij;    // [L * K]
    std::vector<float> logits;     // Optional W_out(h_V) [L * 32]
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
    metal::MetalMemStats vmm_stats() const { return scratch_.stats(); }
    size_t trim_scratch();
    std::string device_name() const { return ctx_.device_name(); }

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
    struct LinearW {
        metal::MetalSlice w;
        metal::MetalSlice w16;
        metal::MetalSlice b;
    };

    struct EncLayerW {
        metal::MetalSlice norm1_w, norm1_b;
        metal::MetalSlice norm2_w, norm2_b;
        LinearW W1, W2, W3;
        LinearW dense_in, dense_out;
        LinearW W11, W12, W13;
        metal::MetalSlice norm3_w, norm3_b;
        bool has_edge_update = false;
    };

    struct DecLayerW {
        metal::MetalSlice norm1_w, norm1_b;
        metal::MetalSlice norm2_w, norm2_b;
        LinearW W1, W2, W3;
        LinearW dense_in, dense_out;
        LinearW W11, W12, W13;
        metal::MetalSlice norm3_w, norm3_b;
        bool has_edge_update = true;
    };

    LinearW load_linear(const std::string& w_name, const std::string& b_name = "");
    void resolve_weights();
    void linear_op(const metal::MetalSlice& X, const LinearW& W, const metal::MetalSlice& Y,
                   int M, int N, int K, int act = 0, float beta = 0.0f);
    void layernorm_op(const metal::MetalSlice& X, const metal::MetalSlice& gamma,
                      const metal::MetalSlice& beta, const metal::MetalSlice& Y,
                      int rows, int D);
    void residual_layernorm_op(const metal::MetalSlice& a, const metal::MetalSlice& b,
                               const metal::MetalSlice& gamma, const metal::MetalSlice& beta,
                               const metal::MetalSlice* row_mask, const metal::MetalSlice& Y,
                               int rows, int D);

    CalibyConfig cfg_;
    metal::MetalContext ctx_;
    metal::MetalWeightSlab slab_;
    metal::MetalArena scratch_;
    metal::MetalArena f16_scratch_;
    bool shader_loaded_ = false;
    bool shader_exact_ = true;

    // Resolved weights
    metal::MetalSlice pos_lin_w_, pos_lin_b_;
    LinearW edge_emb_;
    metal::MetalSlice norm_edges_w_, norm_edges_b_;
    LinearW W_e_;
    metal::MetalSlice W_s_w_;
    std::vector<EncLayerW> enc_layers_;
    std::vector<DecLayerW> dec_layers_;

    float potts_scale_ = 1.0f;
    float potts_beta_ = 1.0f;
    LinearW potts_W_h_;
    LinearW potts_W_J_;
    LinearW potts_W_Jl_;
    LinearW potts_W_Jr_;
    LinearW potts_W_h_bg_;
    LinearW potts_W_J_bg_;
    LinearW W_out_;
};

}  // namespace invfold
}  // namespace vprot
