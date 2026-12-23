#pragma once

#include "cuda_utils.cuh"
#include "graph_pool.cuh"
#include "tc_ops.cuh"

#include <cublas_v2.h>
#include <cuda_runtime.h>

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

// Exact Biohub / EvolutionaryScale ESM-C sequence tokenizer (esm/utils/constants/esm3.py).
// Vocab (33 active tokens, 64 padded embedding rows):
//   0:<cls> 1:<pad> 2:<eos> 3:<unk>
//   4..23: L A G V S E R T I D P K Q N F Y M H W C
//   24..30: X B U Z O . -
//   31:|  32:<mask> (also accepts '_')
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

    // Run full forward pass on token IDs [T] (optional chain seq_ids [T]).
    // capture_layer: -1 or num_layers -> post-final-LN; 0 -> embed; 1..num_layers-1 -> post block (k-1).
    // out_hidden: [T * D] float32; out_logits (if want_logits): [T * V] float32.
    void forward(const std::vector<int32_t>& ids,
                 const std::vector<int32_t>* seq_ids,
                 bool want_logits,
                 int capture_layer,
                 std::vector<float>& out_hidden,
                 std::vector<float>* out_logits = nullptr);

    // Convenience: embed a protein sequence (auto-wraps <cls>...<eos>).
    // pool: "mean" (over residue tokens 1..L), "cls" (token 0), "none" (per-token [L, D] excluding cls/eos).
    // Returns flattened float vector: [D] for mean/cls, [L * D] for none.
    std::vector<float> embed_sequence(const std::string& seq,
                                      int layer = -1,
                                      const std::string& pool = "mean",
                                      int* out_res_len = nullptr);

    // Score a protein sequence using sequence_head logits.
    // masked=false: fast single-pass unmasked log-probabilities over residues 1..L.
    // masked=true:  exact masked-marginal pseudo-log-likelihood (masks each residue position in turn).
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
    bool loaded_ = false;

    WeightSlab weights_;
    BF16Shadow bf16_shadow_;

    const float* embed_w_ = nullptr;
    const float* final_norm_w_ = nullptr;
    const float* sh0_w_ = nullptr;
    const float* sh0_b_ = nullptr;
    const float* sh2_w_ = nullptr;
    const float* sh2_b_ = nullptr;
    const float* sh3_w_ = nullptr;
    const float* sh3_b_ = nullptr;
    std::vector<LayerWeights> layers_;

    cudaStream_t stream_ = nullptr;
    cublasHandle_t cublas_ = nullptr;
    void* d_cublas_ws_ = nullptr;
    static constexpr size_t kCublasWsBytes = 32ULL << 20;

    DeviceArena arena_;
    LruGraphPool graph_pool_{16};
    uint64_t last_arena_epoch_ = 0;
};

}  // namespace plm
}  // namespace vprot
