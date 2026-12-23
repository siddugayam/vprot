#pragma once

#include "cuda_utils.cuh"
#include "graph_pool.cuh"
#include "tc_ops.cuh"

#include <cstdint>
#include <string>
#include <vector>

namespace vprot {
namespace plm {

struct EsmcConfig {
    int hidden_size = 960;
    int num_layers = 30;
    int num_heads = 15;
    int head_dim = 64;
    int ffn_dim = 2560;
    int vocab_size = 64;
    bool scale_residue = true;
    float rope_base = 10000.0f;
    float ln_eps = 1e-5f;
};

struct EsmcScoreResult {
    std::string sequence;
    int length = 0;
    double sum_log_prob = 0.0;
    double mean_log_prob = 0.0;
    double perplexity = 0.0;
    std::vector<double> per_position_log_probs;
};

class EsmcTokenizer {
public:
    static constexpr int32_t kClsId = 0;
    static constexpr int32_t kPadId = 1;
    static constexpr int32_t kEosId = 2;
    static constexpr int32_t kUnkId = 3;
    static constexpr int32_t kChainBreakId = 31;
    static constexpr int32_t kMaskId = 32;

    static int32_t char_to_id(char c);
    static std::string id_to_token(int32_t id);
    static std::vector<int32_t> encode(const std::string& seq, bool add_special_tokens = true);
};

class EsmcEngine {
public:
    EsmcEngine();
    ~EsmcEngine();

    EsmcEngine(const EsmcEngine&) = delete;
    EsmcEngine& operator=(const EsmcEngine&) = delete;

    void load_weights(const std::string& cudw_path, bool fast_mode = true);

    const EsmcConfig& config() const { return cfg_; }
    bool fast_mode() const { return fast_mode_; }
    bool loaded() const { return loaded_; }

    void forward(const std::vector<int32_t>& ids,
                 const std::vector<int32_t>* seq_ids,
                 bool want_logits,
                 int capture_layer,
                 std::vector<float>& out_hidden,
                 std::vector<float>* out_logits = nullptr);

    std::vector<float> embed_sequence(const std::string& seq,
                                      int layer = -1,
                                      const std::string& pool = "mean",
                                      int* out_res_len = nullptr);

    EsmcScoreResult score_sequence(const std::string& seq, bool masked = false);

    size_t trim_scratch();
    VmmStats vmm_stats() const { return arena_.stats(); }
    GraphPoolStats graph_stats() const { return graph_pool_.stats(); }

private:
    struct LayerWeights {
        const float* attn_ln_w = nullptr;
        const float* attn_ln_b = nullptr;
        const float* qkv_w = nullptr;
        const float* q_ln_w = nullptr;
        const float* k_ln_w = nullptr;
        const float* out_proj_w = nullptr;
        const float* ffn_ln_w = nullptr;
        const float* ffn_ln_b = nullptr;
        const float* fc1_w = nullptr;
        const float* fc2_w = nullptr;
    };

    size_t estimate_scratch_bytes(int T, bool want_logits, bool has_seq_ids) const;
    void run_forward_kernels(int T,
                             const int32_t* d_ids,
                             const int32_t* d_seq_ids,
                             bool want_logits,
                             int capture_layer,
                             float* d_out_hidden,
                             float* d_out_logits);

    EsmcConfig cfg_;
    bool fast_mode_ = true;
    bool use_fp16_fast_ = false;
    bool loaded_ = false;

    WeightSlab weights_;
    BF16Shadow bf16_shadow_;
    FP16Shadow fp16_shadow_;

    const float* embed_w_ = nullptr;
    const float* final_norm_w_ = nullptr;
    const float* sh0_w_ = nullptr;
    const float* sh0_b_ = nullptr;
    const float* sh2_w_ = nullptr;
    const float* sh2_b_ = nullptr;
    const float* sh3_w_ = nullptr;
    const float* sh3_b_ = nullptr;
    std::vector<LayerWeights> layers_;

    hipStream_t stream_ = nullptr;
    rocblas_handle cublas_ = nullptr;

    DeviceArena arena_;
    LruGraphPool graph_pool_{16};
    uint64_t last_arena_epoch_ = 0;
};

}  // namespace plm
}  // namespace vprot
