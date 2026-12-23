#pragma once

#include "cuda_utils.cuh"
#include "graph_pool.cuh"
#include "pxdesign_ops.cuh"
#include "pxdesign_types.hpp"
#include "pxdesign_weights.cuh"
#include "tc_ops.cuh"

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

    void prepare_condition(const PxDesignHostInputs& in, PxDesignDebugDump* dbg = nullptr);

    void denoise_step(int B_samp,
                      const float* x_noisy_host,
                      float t_hat,
                      std::vector<float>& x_denoised_host,
                      bool use_cuda_graph = false);

    void sample_batched(const PxDesignSamplerParams& params,
                        std::vector<float>& coords_out,
                        bool use_cuda_graph = true);

    size_t trim_scratch();

    VmmStats vmm_stats() const;
    GraphPoolStats diff_graph_stats() const { return graph_pool_.stats(); }
    int cur_n_atom() const { return cur_n_atom_; }
    int cur_n_token() const { return cur_n_token_; }

private:
    void ensure_io_buffers(int B_samp, int N_atom);
    void run_denoise_step_body(int B_samp);
    template <typename LowT>
    void run_denoise_step_body_tc(int B_samp, const typename PxLowTraits<LowT>::ShadowT& sh);
    void run_denoise_step_on_device(int B_samp, bool use_cuda_graph);
    void precompute_atom_block_cond(const PxDiffBlockWeights& blk,
                                    const float* d_c_l,
                                    int N_atom,
                                    PxPrecomputedAtomBlockCond& out);

    rocblas_handle cublas_ = nullptr;
    hipStream_t stream_ = nullptr;

    PxDesignConfig cfg_;
    WeightSlab slab_;
    PxDesignWeights w_;
    FP16Shadow fp16_shadow_;
    BF16Shadow bf16_shadow_;
    bool fast_mode_ = true;
    bool use_fp16_fast_ = true;
    bool fast_caches_ready_ = false;

    DeviceArena cond_arena_;
    DeviceArena scratch_arena_;
    LruGraphPool graph_pool_{16};

    int cur_n_atom_ = 0;
    int cur_n_token_ = 0;
    int cur_k_win_ = 0;
    bool cond_ready_ = false;

    int32_t* d_atom_to_tok_ = nullptr;
    int32_t* d_tok_off_ = nullptr;
    int32_t* d_tok_idx_ = nullptr;

    float* d_s_base_ = nullptr;
    float* d_pair_z_ = nullptr;
    float* d_c_l_ = nullptr;
    float* d_p_lm_ = nullptr;
    float* d_mask_k_ = nullptr;

    std::vector<float*> d_enc_bias_;
    std::vector<float*> d_dec_bias_;
    std::vector<PxPrecomputedAtomBlockCond> enc_pre_;
    std::vector<PxPrecomputedAtomBlockCond> dec_pre_;

    std::vector<float*> d_tok_bias_f32_;

    float* d_x_noisy_ = nullptr;
    float* d_x_denoised_ = nullptr;
    float* d_x_cur_ = nullptr;
    float* d_t_hat_ = nullptr;
    size_t io_cap_elems_ = 0;
    uint64_t io_epoch_ = 0;
};

}  // namespace pxdesign
}  // namespace vprot
