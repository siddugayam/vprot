#pragma once

#include "metal_ctx.hpp"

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

#ifndef VPROT_PLM_BATCH_STATS_DEFINED
#define VPROT_PLM_BATCH_STATS_DEFINED
struct PlmBatchStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
};
#endif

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
    std::string device_name() const { return ctx_.device_name(); }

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
    metal::MetalMemStats vmm_stats() const { return arena_.stats(); }
    PlmBatchStats graph_stats() const { return batch_stats_; }

private:
    struct LayerWeights {
        metal::MetalSlice attn_ln_w;
        metal::MetalSlice attn_ln_b;
        metal::MetalSlice qkv_w;
        metal::MetalSlice qkv_w16;
        metal::MetalSlice q_ln_w;
        metal::MetalSlice k_ln_w;
        metal::MetalSlice out_proj_w;
        metal::MetalSlice out_proj_w16;
        metal::MetalSlice ffn_ln_w;
        metal::MetalSlice ffn_ln_b;
        metal::MetalSlice fc1_w;
        metal::MetalSlice fc1_w16;
        metal::MetalSlice fc2_w;
        metal::MetalSlice fc2_w16;
    };

    size_t estimate_scratch_bytes(int T, bool want_logits, bool has_seq_ids) const;
    void run_forward_kernels(int T,
                             const metal::MetalSlice& d_ids,
                             const metal::MetalSlice& d_seq_ids,
                             bool want_logits,
                             int capture_layer,
                             const metal::MetalSlice& d_out_hidden,
                             const metal::MetalSlice& d_out_logits);

    EsmcConfig cfg_;
    bool fast_mode_ = true;
    bool loaded_ = false;
    bool shader_registered_ = false;
    bool shader_exact_math_ = false;

    metal::MetalContext ctx_;
    metal::MetalWeightSlab weights_;
    metal::MetalArena arena_;

    metal::MetalSlice embed_w_;
    metal::MetalSlice final_norm_w_;
    metal::MetalSlice sh0_w_, sh0_w16_, sh0_b_;
    metal::MetalSlice sh2_w_, sh2_b_;
    metal::MetalSlice sh3_w_, sh3_w16_, sh3_b_;
    std::vector<LayerWeights> layers_;

    PlmBatchStats batch_stats_{};
};

}  // namespace plm
}  // namespace vprot
