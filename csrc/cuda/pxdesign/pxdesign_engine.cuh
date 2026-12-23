#pragma once

#include "cuda_utils.cuh"
#include "flash_pair_attn.cuh"
#include "graph_pool.cuh"
#include "pxdesign_ops.cuh"
#include "pxdesign_types.hpp"
#include "pxdesign_weights.cuh"
#include "tc_ops.cuh"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

namespace vprot {
namespace pxdesign {

class PxDesignEngine {
public:
    PxDesignEngine();
    ~PxDesignEngine();

    PxDesignEngine(const PxDesignEngine&) = delete;
    PxDesignEngine& operator=(const PxDesignEngine&) = delete;

    void load_weights(const std::string& cudw_path,
                      const PxDesignConfig& cfg = PxDesignConfig{},
                      bool fast_mode = true);

    void set_fast_mode(bool fast_mode);
    bool is_fast_mode() const { return fast_mode_; }
    const PxDesignConfig& config() const { return cfg_; }

    // Precompute DesignConditionEmbedder + step-invariant DiffusionConditioning & Atom conditioning.
    // Populates dbg->s_inputs, dbg->z_trunk, dbg->pair_z when dbg != nullptr.
    void prepare_condition(const PxDesignHostInputs& in, PxDesignDebugDump* dbg = nullptr);

    // Run a single denoising step x_denoised = DiffusionModule(x_noisy, t_hat) for B_samp samples.
    // x_noisy_host: [B_samp, N_atom, 3]; x_denoised_host: [B_samp, N_atom, 3].
    void denoise_step(int B_samp,
                      const float* x_noisy_host,
                      float t_hat,
                      std::vector<float>& x_denoised_host,
                      bool use_cuda_graph = false);

    // Run full EDM sampling loop on GPU (Philox4x32-10 RNG, centre_random_augmentation,
    // piecewise_65 eta schedule, batched in chunks of params.batch_chunk).
    // Writes [params.n_sample, N_atom, 3] into coords_out.
    void sample_batched(const PxDesignSamplerParams& params,
                        std::vector<float>& coords_out,
                        bool use_cuda_graph = true);

    // Reclaim transient VMM scratch & conditioning pages while keeping weights resident.
    size_t trim_scratch();

    VmmStats vmm_stats() const;
    GraphPoolStats diff_graph_stats() const { return graph_pool_.stats(); }
    int cur_n_atom() const { return cur_n_atom_; }
    int cur_n_token() const { return cur_n_token_; }

private:
    void ensure_io_buffers(int B_samp, int N_atom);
    void run_denoise_step_body(int B_samp);
    void run_denoise_step_on_device(int B_samp, bool use_cuda_graph);
    void precompute_atom_block_cond(const PxDiffBlockWeights& blk,
                                    const float* d_c_l,
                                    int N_atom,
                                    PxPrecomputedAtomBlockCond& out);

    cublasHandle_t cublas_ = nullptr;
    cudaStream_t stream_ = nullptr;

    PxDesignConfig cfg_;
    WeightSlab slab_;
    PxDesignWeights w_;
    BF16Shadow bf16_shadow_;
    FusedAttnCache attn_cache_;
    bool fast_mode_ = true;
    bool fast_caches_ready_ = false;

    DeviceArena cond_arena_;
    DeviceArena scratch_arena_;
    LruGraphPool graph_pool_{16};

    // Current conditioned design state (allocated inside cond_arena_)
    int cur_n_atom_ = 0;
    int cur_n_token_ = 0;
    int cur_k_win_ = 0;
    int cur_n_pad8_ = 0;
    bool cond_ready_ = false;

    int32_t* d_atom_to_tok_ = nullptr; // [N_atom]
    int32_t* d_tok_off_ = nullptr;     // [N_token + 1]
    int32_t* d_tok_idx_ = nullptr;     // [N_atom]

    float* d_s_base_ = nullptr;        // [N_token, 384]
    float* d_pair_z_ = nullptr;        // [N_token, N_token, 128]
    float* d_c_l_ = nullptr;           // [N_atom, 128]
    float* d_p_lm_ = nullptr;          // [K_win, 32, 128, 16]
    float* d_mask_k_ = nullptr;        // [K_win, 128]

    std::vector<float*> d_enc_bias_;   // 4 x [K_win, 32, 128, 4]
    std::vector<float*> d_dec_bias_;   // 4 x [K_win, 32, 128, 4]
    std::vector<PxPrecomputedAtomBlockCond> enc_pre_;
    std::vector<PxPrecomputedAtomBlockCond> dec_pre_;

    std::vector<float*> d_tok_bias_f32_; // 16 x [N_token, N_token, 16]
    std::vector<__half*> d_tok_bias_h16_;// 16 x [16, N_token, N_pad8]

    // Fixed I/O buffers for CUDA Graph-safe denoise step
    float* d_x_noisy_ = nullptr;
    float* d_x_denoised_ = nullptr;
    float* d_x_cur_ = nullptr;
    float* d_t_hat_ = nullptr; // [1]
    size_t io_cap_elems_ = 0;
    uint64_t io_epoch_ = 0;
};

}  // namespace pxdesign
}  // namespace vprot
