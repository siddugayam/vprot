#pragma once

#include "cuda_utils.cuh"
#include "graph_pool.cuh"
#include "tc_ops.cuh"

#include <cstdint>
#include <string>
#include <vector>

namespace vprot {
namespace plm {

struct ProGen2Config {
    int embed_dim = 1024;
    int n_layer = 12;
    int n_head = 16;
    int head_dim = 64;
    int inner_dim = 4096;
    int rotary_dim = 32;
    int vocab_size = 32;
    int n_positions = 1024;
    float rope_base = 10000.0f;
    float ln_eps = 1e-5f;
};

struct ProGen2ScoreResult {
    std::string sequence;
    int length = 0;
    double sum_log_prob = 0.0;
    double mean_log_prob = 0.0;
    double perplexity = 0.0;
    std::vector<double> per_position_log_probs;
};

struct ProGen2GenerateOptions {
    std::string prompt = "1";
    int max_new_tokens = 128;
    int num_samples = 1;
    float temperature = 1.0f;
    float top_p = 0.95f;
    int top_k = 0;
    int seed = 42;
    bool greedy = false;
    bool stop_on_terminal = true;
};

struct ProGen2GenerateSample {
    int sample_idx = 0;
    std::string sequence;
    std::string raw_text;
    std::vector<int32_t> token_ids;
    int num_generated = 0;
    double sum_log_prob = 0.0;
    double mean_log_prob = 0.0;
    double perplexity = 0.0;
};

class ProGen2Tokenizer {
public:
    static constexpr int32_t kPadId = 0;
    static constexpr int32_t kBosId = 1;
    static constexpr int32_t kEosId = 2;
    static constexpr int32_t kDirNId = 3;
    static constexpr int32_t kDirCId = 4;
    static constexpr int32_t kActiveVocab = 30;

    static int32_t char_to_id(char c);
    static std::string id_to_token(int32_t id);
    static std::vector<int32_t> encode(const std::string& text);
    static std::string decode(const std::vector<int32_t>& ids, bool skip_special = false);
    static std::string strip_to_aa(const std::string& raw);
};

class ProGen2Engine {
public:
    ProGen2Engine();
    ~ProGen2Engine();

    ProGen2Engine(const ProGen2Engine&) = delete;
    ProGen2Engine& operator=(const ProGen2Engine&) = delete;

    void load_weights(const std::string& cudw_path, bool fast_mode = true);

    const ProGen2Config& config() const { return cfg_; }
    bool fast_mode() const { return fast_mode_; }
    bool loaded() const { return loaded_; }

    void forward(const std::vector<int32_t>& ids,
                 bool want_logits,
                 int capture_layer,
                 std::vector<float>& out_hidden,
                 std::vector<float>* out_logits = nullptr);

    std::vector<float> embed_sequence(const std::string& seq,
                                      int layer = -1,
                                      const std::string& pool = "mean",
                                      bool add_bos_eos = true,
                                      int* out_len = nullptr);

    ProGen2ScoreResult score_sequence(const std::string& seq,
                                      bool bidirectional = false,
                                      bool add_bos_eos = true);

    std::vector<ProGen2GenerateSample> generate(const ProGen2GenerateOptions& opts);

    void verify_kv_greedy(const std::vector<int32_t>& prompt_ids,
                          int num_steps,
                          std::vector<int32_t>& out_gen_ids,
                          std::vector<float>& out_step_logits);

    size_t trim_scratch();
    VmmStats vmm_stats() const { return arena_.stats(); }
    GraphPoolStats graph_stats() const { return graph_pool_.stats(); }

private:
    struct LayerWeights {
        const float* ln_1_w = nullptr;
        const float* ln_1_b = nullptr;
        const float* qkv_w = nullptr;
        const float* out_proj_w = nullptr;
        const float* fc_in_w = nullptr;
        const float* fc_in_b = nullptr;
        const float* fc_out_w = nullptr;
        const float* fc_out_b = nullptr;
    };

    size_t estimate_scratch_bytes(int T, bool want_logits) const;
    void ensure_kv_cache(int max_len);
    void release_kv_cache();

    void run_step_kernels(int T,
                          int pos_offset,
                          const int32_t* d_ids,
                          bool want_logits,
                          int capture_layer,
                          bool use_kv_cache,
                          float* d_out_hidden,
                          float* d_out_logits);

    ProGen2ScoreResult score_single_direction(const std::string& raw_text, const std::string& orig_seq);

    ProGen2Config cfg_;
    bool fast_mode_ = true;
    bool use_fp16_fast_ = false;
    bool loaded_ = false;

    WeightSlab weights_;
    BF16Shadow bf16_shadow_;
    FP16Shadow fp16_shadow_;

    const float* wte_w_ = nullptr;
    const float* ln_f_w_ = nullptr;
    const float* ln_f_b_ = nullptr;
    const float* lm_head_w_ = nullptr;
    const float* lm_head_b_ = nullptr;
    std::vector<LayerWeights> layers_;

    hipStream_t stream_ = nullptr;
    rocblas_handle cublas_ = nullptr;

    float* d_kv_cache_ = nullptr;
    int kv_max_len_ = 0;

    DeviceArena arena_;
    LruGraphPool graph_pool_{16};
    uint64_t last_arena_epoch_ = 0;
};

}  // namespace plm
}  // namespace vprot
