#pragma once

#include "metal_ctx.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace vprot {
namespace plm {

#ifndef VPROT_PLM_BATCH_STATS_DEFINED
#define VPROT_PLM_BATCH_STATS_DEFINED
struct PlmBatchStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
};
#endif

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
    std::string sequence;   // Stripped of direction/special tokens ('1', '2', <|eos|>)
    std::string raw_text;   // Full decoded prompt + generated text
    std::vector<int32_t> token_ids;
    int num_generated = 0;
    double sum_log_prob = 0.0;
    double mean_log_prob = 0.0;
    double perplexity = 0.0;
};

// Exact ProGen2 tokenizer (hugohrban/progen2-small/tokenizer.json):
//   0:<|pad|>  1:<|bos|>  2:<|eos|>  3:'1'  4:'2'
//   5..29: A B C D E F G H I K L M N O P Q R S T U V W X Y Z (25 chars, alphabetical omitting J)
class ProGen2Tokenizer {
public:
    static constexpr int32_t kPadId = 0;
    static constexpr int32_t kBosId = 1;
    static constexpr int32_t kEosId = 2;
    static constexpr int32_t kDirNId = 3;  // '1'
    static constexpr int32_t kDirCId = 4;  // '2'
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
    std::string device_name() const { return ctx_.device_name(); }

    // Full causal forward pass (prefill) on token IDs [T].
    // capture_layer: -1 or n_layer -> post ln_f; 0 -> wte embed; 1..n_layer-1 -> post block (k-1).
    void forward(const std::vector<int32_t>& ids,
                 bool want_logits,
                 int capture_layer,
                 std::vector<float>& out_hidden,
                 std::vector<float>* out_logits = nullptr);

    // Embed protein sequence. pool: "mean", "last", "none".
    // Wraps with "1" + seq + "2" when add_bos_eos=true (excluding wrapper tokens in pooling unless none).
    std::vector<float> embed_sequence(const std::string& seq,
                                      int layer = -1,
                                      const std::string& pool = "mean",
                                      bool add_bos_eos = true,
                                      int* out_len = nullptr);

    // Causal autoregressive log-likelihood scoring.
    // Wraps sequence as "1" + seq + "2" when add_bos_eos=true (unless already starting with '1'/'2').
    // If bidirectional=true, averages forward ("1"+seq+"2") and reverse ("2"+rev(seq)+"1").
    ProGen2ScoreResult score_sequence(const std::string& seq,
                                      bool bidirectional = false,
                                      bool add_bos_eos = true);

    // Autoregressive generation with persistent incremental KV cache.
    std::vector<ProGen2GenerateSample> generate(const ProGen2GenerateOptions& opts);

    // Deterministic KV-cache step verification helper: prefills prompt, then runs `num_steps`
    // greedy KV-cache decode steps and returns generated token IDs + per-step logits [num_steps * V].
    void verify_kv_greedy(const std::vector<int32_t>& prompt_ids,
                          int num_steps,
                          std::vector<int32_t>& out_gen_ids,
                          std::vector<float>& out_step_logits);

    size_t trim_scratch();
    metal::MetalMemStats vmm_stats() const { return arena_.stats(); }
    PlmBatchStats graph_stats() const { return batch_stats_; }

private:
    struct LayerWeights {
        metal::MetalSlice ln_1_w;
        metal::MetalSlice ln_1_b;
        metal::MetalSlice qkv_w;      // Canonical [Q; K; V] de-interleaved [3*E, E]
        metal::MetalSlice qkv_w16;
        metal::MetalSlice out_proj_w;
        metal::MetalSlice out_proj_w16;
        metal::MetalSlice fc_in_w;
        metal::MetalSlice fc_in_w16;
        metal::MetalSlice fc_in_b;
        metal::MetalSlice fc_out_w;
        metal::MetalSlice fc_out_w16;
        metal::MetalSlice fc_out_b;
    };

    size_t estimate_scratch_bytes(int T, bool want_logits) const;
    void ensure_kv_cache(int max_len);
    void release_kv_cache();

    void run_step_kernels(int T,
                          int pos_offset,
                          const metal::MetalSlice& d_ids,
                          bool want_logits,
                          int capture_layer,
                          bool use_kv_cache,
                          const metal::MetalSlice& d_out_hidden,
                          const metal::MetalSlice& d_out_logits);

    ProGen2ScoreResult score_single_direction(const std::string& raw_text, const std::string& orig_seq);

    ProGen2Config cfg_;
    bool fast_mode_ = true;
    bool loaded_ = false;
    bool shader_registered_ = false;
    bool shader_exact_math_ = false;

    metal::MetalContext ctx_;
    metal::MetalWeightSlab weights_;
    metal::MetalArena arena_;

    metal::MetalSlice wte_w_;
    metal::MetalSlice ln_f_w_;
    metal::MetalSlice ln_f_b_;
    metal::MetalSlice lm_head_w_;
    metal::MetalSlice lm_head_w16_;
    metal::MetalSlice lm_head_b_;
    std::vector<LayerWeights> layers_;

    // Persistent KV cache: [n_layer][2][n_head][kv_max_len_][head_dim] FP32
    metal::MetalBuffer kv_cache_buf_;
    int kv_max_len_ = 0;

    PlmBatchStats batch_stats_{};
};

}  // namespace plm
}  // namespace vprot
