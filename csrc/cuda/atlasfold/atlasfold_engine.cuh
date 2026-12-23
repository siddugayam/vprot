#pragma once

#include "atlasfold_common.cuh"
#include "atlasfold_types.hpp"
#include "atlasfold_weights.cuh"
#include "graph_pool.cuh"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

namespace vprot {
namespace atlasfold {

struct VerifyLmOut {
    int L_pad = 0;
    int c_lm = 768;
    int c_z = 128;
    std::vector<float> s_lm;  // [L_pad, 768]
    std::vector<float> z_lm;  // [L_pad, L_pad, 128]
};

struct VerifyTrunkOut {
    int L_pad = 0;
    int c_s = 384;
    int c_z = 128;
    int dist_bins = 64;
    std::vector<float> s;          // [L_pad, 384]
    std::vector<float> z;          // [L_pad, L_pad, 128]
    std::vector<float> distogram;  // [L_pad, L_pad, 64]
};

struct VerifyConfidenceOut {
    int L_pad = 0;
    std::vector<float> plddt_logits;  // [L_pad, 50]
    std::vector<float> exp_res_logits;// [L_pad, 37]
    std::vector<float> pae_logits;    // [L_pad, L_pad, 64]
    std::vector<float> pde_logits;    // [L_pad, L_pad, 64] (multimer only)
    std::vector<float> plddt;         // [L_pad]
    std::vector<float> pae;           // [L_pad, L_pad]
    std::vector<float> pde;           // [L_pad, L_pad] (multimer only)
    float ptm = 0.0f;
    float iptm = 0.0f;
};

class AtlasFoldEngine {
public:
    AtlasFoldEngine();
    ~AtlasFoldEngine();

    AtlasFoldEngine(const AtlasFoldEngine&) = delete;
    AtlasFoldEngine& operator=(const AtlasFoldEngine&) = delete;

    void load_weights(const std::string& lm_cudw_path,
                      const std::string& fold_cudw_path,
                      bool fast_mode);

    bool is_loaded() const { return loaded_; }
    bool is_fast_mode() const { return fast_mode_; }
    bool is_multimer() const { return weights_.fold_cfg.is_multimer; }
    const AtlasFoldConfig& fold_config() const { return weights_.fold_cfg; }
    const AtlasLMConfig& lm_config() const { return weights_.lm_cfg; }

    // End-to-end structure prediction (monomer or multimer)
    FoldResult fold(const AtlasFoldFeatures& feat, const SamplingParams& params);

    // Stage-by-stage deterministic verification entry points (for strict FP32 oracle parity)
    VerifyLmOut verify_lm(const AtlasFoldFeatures& feat,
                          const std::vector<uint8_t>* mlm_mask_opt = nullptr);

    VerifyTrunkOut verify_trunk(const AtlasFoldFeatures& feat,
                                int num_recycles = 0,
                                float mlm_prob = 0.0f,
                                uint64_t seed = 42);

    std::vector<float> verify_diffusion_step(const AtlasFoldFeatures& feat,
                                             const std::vector<float>& s_host,
                                             const std::vector<float>& z_host,
                                             const std::vector<float>& x_noisy_host,
                                             float t_hat);

    VerifyConfidenceOut verify_confidence(const AtlasFoldFeatures& feat,
                                          const std::vector<float>& s_host,
                                          const std::vector<float>& z_host,
                                          const std::vector<float>& coords_host);

    // Server / VMM management
    size_t trim_scratch(size_t keep_bytes = 0);
    VmmStats vmm_stats() const { return arena_.stats(); }
    GraphPoolStats graph_stats() const { return graph_pool_.stats(); }

    // Internal GPU runners (implemented across atlaslm_runner.cu, atlasfold_trunk.cu, atlasfold_diffusion.cu)
    void run_lm_embedder_gpu(const AtlasFoldFeatures& feat,
                             const int32_t* d_lm_ids,
                             const int32_t* d_lm_pos,
                             const int32_t* d_lm_seq,
                             const int32_t* d_seq_tok_idx,
                             const float* d_seq_mask,
                             const float* d_pair_mask,
                             const int32_t* d_asym_id,
                             float* d_s_lm,  // [L_pad, 768]
                             float* d_z_lm); // [L_pad, L_pad, 128]

    void run_pair_block_gpu(const PairBlockWeights& bw,
                            float* d_s,              // [L_pad, c_s] or nullptr
                            float* d_z,              // [L_pad, L_pad, c_z]
                            const float* d_seq_mask, // [L_pad]
                            const float* d_pair_mask,// [L_pad, L_pad]
                            int L_pad);

    void run_template_module_gpu(const AtlasFoldFeatures& feat,
                                 const float* d_z,         // [L_pad, L_pad, 128]
                                 const float* d_seq_mask,  // [L_pad]
                                 const float* d_pair_mask, // [L_pad, L_pad]
                                 const int32_t* d_asym_id, // [L_pad]
                                 float* d_z_out);          // [L_pad, L_pad, 128]

    void run_trunk_gpu(const AtlasFoldFeatures& feat,
                       int num_recycles,
                       float mlm_prob,
                       uint64_t seed,
                       const float* d_aatype,
                       const float* d_seq_rel_pos,
                       const float* d_seq_mask,
                       const float* d_pair_mask,
                       const int32_t* d_asym_id,
                       const int32_t* d_seq_tok_idx,
                       const int32_t* d_lm_pos,
                       const int32_t* d_lm_seq,
                       float* d_s_out,
                       float* d_z_out,
                       double* lm_ms_out = nullptr,
                       double* trunk_ms_out = nullptr);

    void run_distogram_head_gpu(const float* d_z, int L_pad, float* d_logits);

    void run_pair_conditioning_gpu(const float* d_z,           // [L_pad, L_pad, 128]
                                   const float* d_seq_rel_pos, // [L_pad, L_pad, 73]
                                   int L_pad,
                                   float* d_pair_bias_f32,     // [12, 16, L_pad, L_pad]
                                   __half* d_pair_bias_h16);   // [12, 16, L_pad, L_pad8] or nullptr

    void run_atom_rel_pos_gpu(const AtlasFoldFeatures& feat,
                              const float* d_aatype,
                              int L_pad,
                              float* d_enc_atom_bias,  // [3, W, 2, 56, 168]
                              float* d_dec_atom_bias,  // [3, W, 2, 56, 168]
                              float* d_atom_attn_mask);// [W, 56, 168]

    void run_single_conditioning_gpu(const float* d_s,       // [L_pad, 384]
                                     const float* d_aatype,  // [L_pad, 21]
                                     int L_pad,
                                     float c_noise,
                                     float* d_s_cond);       // [L_pad, 384]

    void run_diffusion_step_gpu(int L_pad, int N_batch,
                                const float* d_aatype,         // [L_pad, 21]
                                const float* d_seq_mask,       // [L_pad]
                                const float* d_atom14_mask,    // [L_pad, 14]
                                const float* d_x_noisy,        // [N_batch, L_pad, 14, 3]
                                float t_hat,
                                const float* d_s_cond,         // [L_pad, 384]
                                const float* d_pair_bias_f32,  // [12, 16, L_pad, L_pad]
                                const __half* d_pair_bias_h16, // [12, 16, L_pad, L_pad8] or nullptr
                                const float* d_enc_atom_bias,  // [3, W, 2, 56, 168]
                                const float* d_dec_atom_bias,  // [3, W, 2, 56, 168]
                                const float* d_atom_attn_mask, // [W, 56, 168]
                                float* d_x_out);               // [N_batch, L_pad, 14, 3]

    void run_diffusion_sampling_gpu(const AtlasFoldFeatures& feat,
                                    const SamplingParams& params,
                                    const float* d_aatype,
                                    const float* d_seq_rel_pos,
                                    const float* d_seq_mask,
                                    const float* d_atom14_mask,
                                    const float* d_s,
                                    const float* d_z,
                                    float* d_coords_out); // [N, L_pad, 14, 3]

    void run_confidence_head_gpu(const AtlasFoldFeatures& feat,
                                 int N_samples,
                                 const float* d_aatype,
                                 const float* d_seq_mask,
                                 const float* d_pair_mask,
                                 const int32_t* d_pseudo_beta,
                                 const float* d_s,
                                 const float* d_z,
                                 const float* d_coords,       // [N, L_pad, 14, 3]
                                 float* d_plddt_logits_out,   // [N, L_pad, 50]
                                 float* d_exp_res_logits_out, // [N, L_pad, 37]
                                 float* d_pae_logits_out,     // [N, L_pad, L_pad, 64]
                                 float* d_pde_logits_out);    // [N, L_pad, L_pad, 64] or nullptr

    cublasHandle_t cublas() const { return cublas_; }
    cudaStream_t stream() const { return stream_; }
    DeviceArena& arena() { return arena_; }
    const AtlasFoldWeightStore& weights() const { return weights_; }
    LruGraphPool& graph_pool() { return graph_pool_; }

private:
    static constexpr size_t kCublasWsBytes = 32ULL << 20;

    void check_graph_epoch();
    void ensure_scratch_for_length(int L_pad, int lm_S, int N_chunk);

    cudaStream_t stream_ = nullptr;
    cublasHandle_t cublas_ = nullptr;
    void* d_cublas_ws_ = nullptr;
    DeviceArena arena_;
    LruGraphPool graph_pool_{16};
    uint64_t last_arena_epoch_ = 0;

    AtlasFoldWeightStore weights_;
    bool loaded_ = false;
    bool fast_mode_ = true;
};

}  // namespace atlasfold
}  // namespace vprot
