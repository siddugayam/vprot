#pragma once

#include "atlasfold_common.cuh"
#include "atlasfold_types.hpp"
#include "atlasfold_weights.cuh"
#include "graph_pool.cuh"
#include "hip_arena.hpp"
#include "hip_compat.hpp"

#include <rocblas/rocblas.h>
#include <cstdint>
#include <string>
#include <vector>

namespace vprot {
namespace atlasfold {

struct VerifyLmOut {
    int L_pad = 0;
    int c_lm = 0;
    int c_z = 0;
    std::vector<float> s_lm;
    std::vector<float> z_lm;
};

struct VerifyTrunkOut {
    int L_pad = 0;
    int c_s = 0;
    int c_z = 0;
    int dist_bins = 0;
    std::vector<float> s;
    std::vector<float> z;
    std::vector<float> distogram;
};

struct VerifyConfidenceOut {
    int L_pad = 0;
    std::vector<float> plddt_logits;
    std::vector<float> exp_res_logits;
    std::vector<float> pae_logits;
    std::vector<float> pde_logits;
    std::vector<float> plddt;
    std::vector<float> pae;
    std::vector<float> pde;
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
                      bool fast_mode = true);

    bool is_loaded() const { return loaded_; }
    bool is_multimer() const { return weights_.fold_cfg.is_multimer; }
    bool is_fast_mode() const { return fast_mode_; }
    const AtlasFoldConfig& fold_config() const { return weights_.fold_cfg; }
    const AtlasLMConfig& lm_config() const { return weights_.lm_cfg; }

    FoldResult fold(const AtlasFoldFeatures& feat, const SamplingParams& params);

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

    size_t trim_scratch(size_t keep_bytes = 0);
    VmmStats vmm_stats() const { return arena_.stats(); }
    GraphPoolStats graph_stats() const { return graph_pool_.stats(); }

private:
    void ensure_scratch_for_length(int L_pad, int lm_S, int N_chunk);
    void check_graph_epoch();

    void run_lm_embedder_gpu(const AtlasFoldFeatures& feat,
                             const int32_t* d_lm_ids,
                             const int32_t* d_lm_pos,
                             const int32_t* d_lm_seq,
                             const int32_t* d_seq_tok_idx,
                             const float* d_seq_mask,
                             const float* d_pair_mask,
                             const int32_t* d_asym_id,
                             float* d_s_lm,
                             float* d_z_lm);

    void run_pair_block_gpu(const PairBlockWeights& bw,
                            float* d_s,
                            float* d_z,
                            const float* d_seq_mask,
                            const float* d_pair_mask,
                            int L);

    void run_template_module_gpu(const AtlasFoldFeatures& feat,
                                 const float* d_z,
                                 const float* d_seq_mask,
                                 const float* d_pair_mask,
                                 const int32_t* d_asym_id,
                                 float* d_z_out);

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

    void run_distogram_head_gpu(const float* d_z, int L, float* d_logits);

    void run_pair_conditioning_gpu(const float* d_z,
                                   const float* d_seq_rel_pos,
                                   int L,
                                   float* d_pair_bias_f32);

    void run_atom_rel_pos_gpu(const AtlasFoldFeatures& feat,
                              const float* d_aatype,
                              int L,
                              float* d_enc_atom_bias,
                              float* d_dec_atom_bias,
                              float* d_atom_attn_mask);

    void run_single_conditioning_gpu(const float* d_s,
                                     const float* d_aatype,
                                     int L,
                                     float c_noise,
                                     float* d_s_cond);

    void run_diffusion_step_gpu(int L, int N_batch,
                                const float* d_aatype,
                                const float* d_seq_mask,
                                const float* d_atom14_mask,
                                const float* d_x_noisy,
                                float t_hat,
                                const float* d_s_cond,
                                const float* d_pair_bias_f32,
                                const float* d_enc_atom_bias,
                                const float* d_dec_atom_bias,
                                const float* d_atom_attn_mask,
                                float* d_x_out);

    void run_diffusion_sampling_gpu(const AtlasFoldFeatures& feat,
                                    const SamplingParams& params,
                                    const float* d_aatype,
                                    const float* d_seq_rel_pos,
                                    const float* d_seq_mask,
                                    const float* d_atom14_mask,
                                    const float* d_s,
                                    const float* d_z,
                                    float* d_coords_out);

    void run_confidence_head_gpu(const AtlasFoldFeatures& feat,
                                 int N_samples,
                                 const float* d_aatype,
                                 const float* d_seq_mask,
                                 const float* d_pair_mask,
                                 const int32_t* d_pseudo_beta,
                                 const float* d_s,
                                 const float* d_z,
                                 const float* d_coords,
                                 float* d_plddt_logits_out,
                                 float* d_exp_res_logits_out,
                                 float* d_pae_logits_out,
                                 float* d_pde_logits_out);

    hipStream_t stream_ = nullptr;
    rocblas_handle cublas_ = nullptr;

    AtlasFoldWeightsBundle weights_;
    DeviceArena arena_;
    LruGraphPool graph_pool_;
    uint64_t last_arena_epoch_ = 0;

    bool loaded_ = false;
    bool fast_mode_ = true;
};

}  // namespace atlasfold
}  // namespace vprot
