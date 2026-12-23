#pragma once

#include "metal_ctx.hpp"
#include "pxdesign_types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace vprot {
namespace pxdesign {

struct PxWeightMat {
    metal::MetalSlice f32;
    metal::MetalSlice f16;
    const metal::MetalSlice* f16_ptr() const { return f16.valid() ? &f16 : nullptr; }
};

struct PxAdaLNWeightsMetal {
    metal::MetalSlice ln_s_w;      // [c_s]
    PxWeightMat lin_s_w;           // [c_a, c_s]
    metal::MetalSlice lin_s_b;     // [c_a]
    PxWeightMat lin_nb_s_w;        // [c_a, c_s]
};

struct PxTransitionWeightsMetal {
    metal::MetalSlice ln_w;        // [c_in]
    metal::MetalSlice ln_b;        // [c_in]
    PxWeightMat a_w;               // [n*c_in, c_in]
    PxWeightMat b_w;               // [n*c_in, c_in]
    PxWeightMat out_w;             // [c_in, n*c_in]
};

struct PxCondTransitionWeightsMetal {
    PxAdaLNWeightsMetal adaln;
    PxWeightMat a1_w;              // [2*c_a, c_a]
    PxWeightMat a2_w;              // [2*c_a, c_a]
    PxWeightMat b_w;               // [c_a, 2*c_a]
    PxWeightMat s_w;               // [c_a, c_s]
    metal::MetalSlice s_b;         // [c_a]
};

struct PxDiffBlockWeightsMetal {
    PxAdaLNWeightsMetal ln_a;
    bool has_ln_kv = false;
    PxAdaLNWeightsMetal ln_kv;

    PxWeightMat q_w;               // [c_a, c_a]
    metal::MetalSlice q_b;         // [c_a]
    PxWeightMat k_w;               // [c_a, c_a]
    PxWeightMat v_w;               // [c_a, c_a]
    PxWeightMat g_w;               // [c_a, c_a]
    PxWeightMat o_w;               // [c_a, c_a]
    metal::MetalSlice ln_z_w;      // [c_z]
    PxWeightMat lin_z_w;           // [n_heads, c_z]
    PxWeightMat a_last_w;          // [c_a, c_s]
    metal::MetalSlice a_last_b;    // [c_a]

    PxCondTransitionWeightsMetal trans;
};

struct PxAtomEncWeightsMetal {
    PxWeightMat ref_pos_w;         // [128, 3]
    PxWeightMat ref_charge_w;      // [128, 1]
    PxWeightMat f_w;               // [128, 385]
    metal::MetalSlice d_w;         // [16, 3]
    metal::MetalSlice invd_w;      // [16, 1]
    metal::MetalSlice v_w;         // [16, 1]

    bool has_coords = false;
    metal::MetalSlice ln_s_w;      // [384]
    PxWeightMat lin_s_w;           // [128, 384]
    metal::MetalSlice ln_z_w;      // [128]
    PxWeightMat lin_z_w;           // [16, 128]
    PxWeightMat lin_r_w;           // [128, 3]

    PxWeightMat cl_w;              // [16, 128]
    PxWeightMat cm_w;              // [16, 128]
    PxWeightMat mlp1_w;            // [16, 16]
    PxWeightMat mlp3_w;            // [16, 16]
    PxWeightMat mlp5_w;            // [16, 16]

    std::vector<PxDiffBlockWeightsMetal> blocks;
    PxWeightMat q_out_w;           // [c_token, 128]
};

struct PxAtomDecWeightsMetal {
    PxWeightMat a_in_w;            // [128, 768]
    metal::MetalSlice ln_q_w;      // [128]
    PxWeightMat out_w;             // [3, 128]
    std::vector<PxDiffBlockWeightsMetal> blocks;
};

struct PxDesignWeightsMetal {
    // design_condition_embedder
    PxAtomEncWeightsMetal emb_atom_enc;
    PxWeightMat emb_input_map_w;   // [449, 430]
    metal::MetalSlice emb_input_map_b; // [449]
    metal::MetalSlice cond_templ_emb;  // [65, 128]

    // diffusion_module.diffusion_conditioning
    PxWeightMat relpe_w;           // [128, 139]
    metal::MetalSlice dc_ln_z_w;   // [256]
    PxWeightMat dc_lin_z_w;        // [128, 256]
    PxTransitionWeightsMetal dc_trans_z[2];
    metal::MetalSlice dc_ln_s_w;   // [833]
    PxWeightMat dc_lin_s_w;        // [384, 833]
    metal::MetalSlice dc_fourier_w;// [256]
    metal::MetalSlice dc_fourier_b;// [256]
    metal::MetalSlice dc_ln_n_w;   // [256]
    PxWeightMat dc_lin_n_w;        // [384, 256]
    PxTransitionWeightsMetal dc_trans_s[2];

    // diffusion_module core
    PxAtomEncWeightsMetal diff_atom_enc;
    metal::MetalSlice dm_ln_s_w;   // [384]
    PxWeightMat dm_lin_s_w;        // [768, 384]
    std::vector<PxDiffBlockWeightsMetal> diff_tok_blocks;
    metal::MetalSlice dm_ln_a_w;   // [768]
    PxAtomDecWeightsMetal diff_atom_dec;
};

struct PxPrecomputedAtomBlockCondMetal {
    metal::MetalSlice a_scale;     // [N_atom, 128]
    metal::MetalSlice a_bias;      // [N_atom, 128]
    metal::MetalSlice kv_scale;    // [N_atom, 128]
    metal::MetalSlice kv_bias;     // [N_atom, 128]
    metal::MetalSlice attn_gate;   // [N_atom, 128]
    metal::MetalSlice tr_scale;    // [N_atom, 128]
    metal::MetalSlice tr_bias;     // [N_atom, 128]
    metal::MetalSlice tr_gate;     // [N_atom, 128]
};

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
    std::string device_name() const { return ctx_.device_name(); }

    // Precompute DesignConditionEmbedder + step-invariant DiffusionConditioning & Atom conditioning.
    // Always runs in strict IEEE FP32 (MTLMathModeSafe).
    void prepare_condition(const PxDesignHostInputs& in, PxDesignDebugDump* dbg = nullptr);

    // Run a single denoising step x_denoised = DiffusionModule(x_noisy, t_hat) for B_samp samples.
    void denoise_step(int B_samp,
                      const float* x_noisy_host,
                      float t_hat,
                      std::vector<float>& x_denoised_host,
                      bool use_cuda_graph = false);

    // Run full EDM sampling loop on Metal GPU (Philox4x32-10 RNG, centre_random_augmentation,
    // piecewise_65 eta schedule, batched in chunks of params.batch_chunk).
    void sample_batched(const PxDesignSamplerParams& params,
                        std::vector<float>& coords_out,
                        bool use_cuda_graph = true);

    // Reclaim transient scratch & conditioning buffers while keeping weights resident.
    size_t trim_scratch();

    metal::MetalMemStats vmm_stats() const;
    int cur_n_atom() const { return cur_n_atom_; }
    int cur_n_token() const { return cur_n_token_; }

private:
    void bind_weights_from_slab();
    void ensure_io_buffers(int B_samp, int N_atom);
    void run_layernorm(const metal::MetalSlice& X, const metal::MetalSlice& W,
                       const metal::MetalSlice& B, const metal::MetalSlice& Y,
                       int rows, int C);
    void run_linear(const metal::MetalSlice& A, const PxWeightMat& W,
                    const metal::MetalSlice* bias, const metal::MetalSlice& Y,
                    int M, int N, int K, metal::PrecisionMode pm,
                    int act = 0, float beta = 0.0f);
    void run_transition(const metal::MetalSlice& X, const PxTransitionWeightsMetal& w,
                        const metal::MetalSlice& Y, int rows, int C, int mult,
                        metal::PrecisionMode pm, float beta_out = 1.0f);
    void run_adaln(const metal::MetalSlice& a, const metal::MetalSlice& s,
                   const PxAdaLNWeightsMetal& w, const metal::MetalSlice& out,
                   int rows, int c_a, int c_s, metal::PrecisionMode pm,
                   int cond_rows = 0,
                   const metal::MetalSlice* pre_scale = nullptr,
                   const metal::MetalSlice* pre_bias = nullptr);
    void run_cond_transition(const metal::MetalSlice& a, const metal::MetalSlice& s,
                             const PxCondTransitionWeightsMetal& w,
                             int rows, int c_a, int c_s, metal::PrecisionMode pm,
                             int cond_rows = 0,
                             const PxPrecomputedAtomBlockCondMetal* pre = nullptr);
    void run_diff_block(const metal::MetalSlice& a, const metal::MetalSlice& s,
                        const metal::MetalSlice& bias, const metal::MetalSlice& mask_k,
                        const PxDiffBlockWeightsMetal& w,
                        int N_seq, int c_a, int c_s, int n_heads,
                        bool windowed_atom, int B_samp, metal::PrecisionMode pm,
                        const PxPrecomputedAtomBlockCondMetal* pre = nullptr);
    void precompute_atom_block_cond(const PxDiffBlockWeightsMetal& blk,
                                    const metal::MetalSlice& d_c_l,
                                    int N_atom,
                                    PxPrecomputedAtomBlockCondMetal& out);
    void run_denoise_step_body(int B_samp, float t_hat);

    metal::MetalContext ctx_;
    PxDesignConfig cfg_;
    metal::MetalWeightSlab slab_;
    PxDesignWeightsMetal w_;
    bool fast_mode_ = true;
    bool shaders_exact_ = true;

    metal::MetalArena cond_arena_;
    metal::MetalArena scratch_arena_;
    metal::MetalArena io_arena_;

    int cur_n_atom_ = 0;
    int cur_n_token_ = 0;
    int cur_k_win_ = 0;
    bool cond_ready_ = false;

    metal::MetalSlice d_atom_to_tok_{};
    metal::MetalSlice d_tok_off_{};
    metal::MetalSlice d_tok_idx_{};

    metal::MetalSlice d_s_base_{};
    metal::MetalSlice d_pair_z_{};
    metal::MetalSlice d_c_l_{};
    metal::MetalSlice d_p_lm_{};
    metal::MetalSlice d_mask_k_{};

    std::vector<metal::MetalSlice> d_enc_bias_;
    std::vector<metal::MetalSlice> d_dec_bias_;
    std::vector<PxPrecomputedAtomBlockCondMetal> enc_pre_;
    std::vector<PxPrecomputedAtomBlockCondMetal> dec_pre_;
    std::vector<metal::MetalSlice> d_tok_bias_;

    metal::MetalSlice d_x_noisy_{};
    metal::MetalSlice d_x_denoised_{};
    metal::MetalSlice d_x_cur_{};
    size_t io_cap_elems_ = 0;
};

}  // namespace pxdesign
}  // namespace vprot
