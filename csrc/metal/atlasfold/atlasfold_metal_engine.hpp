#pragma once

#include "atlasfold_metal_weights.hpp"
#include "atlasfold_types.hpp"
#include "metal_ctx.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace vprot {
namespace atlasfold {

struct AtlasBatchStats {
    size_t entries = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
};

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
    std::string device_name() const { return ctx_.device_name(); }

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
    metal::MetalMemStats vmm_stats() const { return arena_.stats(); }
    AtlasBatchStats graph_stats() const { return batch_stats_; }

    // Shared GPU primitive dispatchers (reusing PLM_METAL_MSL + ATLASFOLD_METAL_MSL)
    void run_layernorm(const metal::MetalSlice& x,
                       const metal::MetalSlice& gamma,
                       const metal::MetalSlice& beta,
                       const metal::MetalSlice& y,
                       int rows, int C, float eps = 1e-5f);

    void run_swiglu(const metal::MetalSlice& in,
                    const metal::MetalSlice& out,
                    int rows, int H);

    void run_linear(const metal::MetalSlice& X,
                    const MetalWeightPair& W,
                    const metal::MetalSlice& bias,
                    const metal::MetalSlice& Y,
                    int M, int N, int K,
                    bool allow_fast,
                    float beta = 0.0f);

    void run_linear_lm(const metal::MetalSlice& X,
                       const LmMatrixRef& W,
                       const metal::MetalSlice& Y,
                       int M, int N, int K,
                       bool allow_fast,
                       float beta = 0.0f);

    void run_axpy_inplace(const metal::MetalSlice& y, const metal::MetalSlice& x, float alpha, size_t n);
    void run_relu_inplace(const metal::MetalSlice& x, size_t n);
    void run_sigmoid_mul_resadd(const metal::MetalSlice& y, const metal::MetalSlice& g,
                                const metal::MetalSlice& x, size_t n, size_t g_stride = 0);
    void run_mask_rows_inplace(const metal::MetalSlice& x, const metal::MetalSlice& mask, int rows, int C);
    void run_build_pair_mask(const metal::MetalSlice& seq_mask, const metal::MetalSlice& pair_mask, int L);
    void run_outer_sum(const metal::MetalSlice& a, const metal::MetalSlice& b,
                       const metal::MetalSlice& z, int L, int C, bool accumulate);
    void run_adaln_combine(const metal::MetalSlice& a_norm, const metal::MetalSlice& g,
                           const metal::MetalSlice& bias, const metal::MetalSlice& out,
                           int rows, int C, int cond_rows);

    // Sub-stage GPU runners
    void run_lm_embedder_gpu(const AtlasFoldFeatures& feat,
                             const metal::MetalSlice& d_lm_ids,
                             const metal::MetalSlice& d_lm_pos,
                             const metal::MetalSlice& d_lm_seq,
                             const metal::MetalSlice& d_seq_tok_idx,
                             const metal::MetalSlice& d_seq_mask,
                             const metal::MetalSlice& d_pair_mask,
                             const metal::MetalSlice& d_asym_id,
                             const metal::MetalSlice& d_s_lm,
                             const metal::MetalSlice& d_z_lm);

    void run_pair_block_gpu(const PairBlockWeights& bw,
                            const metal::MetalSlice& d_s,
                            const metal::MetalSlice& d_z,
                            const metal::MetalSlice& d_seq_mask,
                            const metal::MetalSlice& d_pair_mask,
                            int L_pad);

    void run_template_module_gpu(const AtlasFoldFeatures& feat,
                                 const metal::MetalSlice& d_z,
                                 const metal::MetalSlice& d_seq_mask,
                                 const metal::MetalSlice& d_pair_mask,
                                 const metal::MetalSlice& d_asym_id,
                                 const metal::MetalSlice& d_z_out);

    void run_trunk_gpu(const AtlasFoldFeatures& feat,
                       int num_recycles,
                       float mlm_prob,
                       uint64_t seed,
                       const metal::MetalSlice& d_aatype,
                       const metal::MetalSlice& d_seq_rel_pos,
                       const metal::MetalSlice& d_seq_mask,
                       const metal::MetalSlice& d_pair_mask,
                       const metal::MetalSlice& d_asym_id,
                       const metal::MetalSlice& d_seq_tok_idx,
                       const metal::MetalSlice& d_lm_pos,
                       const metal::MetalSlice& d_lm_seq,
                       const metal::MetalSlice& d_s_out,
                       const metal::MetalSlice& d_z_out,
                       double* lm_ms_out = nullptr,
                       double* trunk_ms_out = nullptr);

    void run_distogram_head_gpu(const metal::MetalSlice& d_z, int L_pad, const metal::MetalSlice& d_logits);

    void run_pair_conditioning_gpu(const metal::MetalSlice& d_z,
                                   const metal::MetalSlice& d_seq_rel_pos,
                                   int L_pad,
                                   const metal::MetalSlice& d_pair_bias_f32);

    void run_atom_rel_pos_gpu(const AtlasFoldFeatures& feat,
                              const metal::MetalSlice& d_aatype,
                              int L_pad,
                              const metal::MetalSlice& d_enc_atom_bias,
                              const metal::MetalSlice& d_dec_atom_bias,
                              const metal::MetalSlice& d_atom_attn_mask);

    void run_single_conditioning_gpu(const metal::MetalSlice& d_s,
                                     const metal::MetalSlice& d_aatype,
                                     int L_pad,
                                     float c_noise,
                                     const metal::MetalSlice& d_s_cond);

    void run_diffusion_step_gpu(int L_pad, int N_batch,
                                const metal::MetalSlice& d_aatype,
                                const metal::MetalSlice& d_seq_mask,
                                const metal::MetalSlice& d_atom14_mask,
                                const metal::MetalSlice& d_x_noisy,
                                float t_hat,
                                const metal::MetalSlice& d_s_cond,
                                const metal::MetalSlice& d_pair_bias_f32,
                                const metal::MetalSlice& d_enc_atom_bias,
                                const metal::MetalSlice& d_dec_atom_bias,
                                const metal::MetalSlice& d_atom_attn_mask,
                                const metal::MetalSlice& d_x_out);

    void run_diffusion_sampling_gpu(const AtlasFoldFeatures& feat,
                                    const SamplingParams& params,
                                    const metal::MetalSlice& d_aatype,
                                    const metal::MetalSlice& d_seq_rel_pos,
                                    const metal::MetalSlice& d_seq_mask,
                                    const metal::MetalSlice& d_atom14_mask,
                                    const metal::MetalSlice& d_s,
                                    const metal::MetalSlice& d_z,
                                    const metal::MetalSlice& d_coords_out);

    void run_confidence_head_gpu(const AtlasFoldFeatures& feat,
                                 int N_samples,
                                 const metal::MetalSlice& d_aatype,
                                 const metal::MetalSlice& d_seq_mask,
                                 const metal::MetalSlice& d_pair_mask,
                                 const metal::MetalSlice& d_pseudo_beta,
                                 const metal::MetalSlice& d_s,
                                 const metal::MetalSlice& d_z,
                                 const metal::MetalSlice& d_coords,
                                 const metal::MetalSlice& d_plddt_logits_out,
                                 const metal::MetalSlice& d_exp_res_logits_out,
                                 const metal::MetalSlice& d_pae_logits_out,
                                 const metal::MetalSlice& d_pde_logits_out);

    metal::MetalContext& ctx() { return ctx_; }
    metal::MetalArena& arena() { return arena_; }
    const AtlasFoldMetalWeightStore& weights() const { return weights_; }

private:
    void ensure_scratch_for_length(int L_pad, int lm_S, int N_chunk);

    metal::MetalContext ctx_;
    metal::MetalArena arena_;
    AtlasFoldMetalWeightStore weights_;
    AtlasBatchStats batch_stats_{};
    bool loaded_ = false;
    bool fast_mode_ = true;
    bool shaders_registered_ = false;
    bool shaders_exact_math_ = false;
};

}  // namespace atlasfold
}  // namespace vprot
