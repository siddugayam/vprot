#pragma once

#include "complexa_types.hpp"
#include "metal_ctx.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace vprot {
namespace complexa {

struct ComplexaGraphStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
};

struct CxAdaLNWeights {
    metal::MetalSlice norm_cond_w;
    metal::MetalSlice norm_cond_b;
    metal::MetalSlice gamma_w;
    metal::MetalSlice gamma_b;
    metal::MetalSlice beta_w;
};

struct CxOutputScaleWeights {
    metal::MetalSlice gamma_w;
    metal::MetalSlice gamma_b;
};

struct CxTransitionWeights {
    int dim_inner = 0;
    metal::MetalSlice swish_w;
    metal::MetalSlice swish_w16;
    metal::MetalSlice out_w;
    metal::MetalSlice out_w16;
};

struct CxBlockWeights {
    CxAdaLNWeights attn_adaln;
    metal::MetalSlice node_norm_w;
    metal::MetalSlice node_norm_b;
    metal::MetalSlice qkv_w;
    metal::MetalSlice qkv_w16;
    metal::MetalSlice qkv_b;
    metal::MetalSlice q_ln_w;
    metal::MetalSlice q_ln_b;
    metal::MetalSlice k_ln_w;
    metal::MetalSlice k_ln_b;
    metal::MetalSlice g_w;
    metal::MetalSlice g_w16;
    metal::MetalSlice g_b;
    metal::MetalSlice out_w;
    metal::MetalSlice out_w16;
    metal::MetalSlice out_b;
    metal::MetalSlice pair_norm_w;
    metal::MetalSlice pair_norm_b;
    metal::MetalSlice to_bias_w;
    CxOutputScaleWeights attn_scale;

    CxAdaLNWeights trans_adaln;
    CxTransitionWeights trans;
    CxOutputScaleWeights trans_scale;
};

// Pre-folded all-layer pair bias projection:
// Since update_pair_repr=False, z_hat = LayerNorm_no_affine(pair_rep) is shared across all L layers.
// bias[l, h] = z_hat @ (to_bias_w[l, h] * pair_norm_w[l])^T + dot(to_bias_w[l, h], pair_norm_b[l])
struct CxFoldedPairBias {
    int nlayers = 0;
    int nheads = 0;
    int dim_pair = 0;
    metal::MetalBuffer w_f32;
    metal::MetalBuffer w_f16;
    metal::MetalBuffer b_f32;

    void release();
    void build(const std::vector<CxBlockWeights>& blocks, int H, int Dp);

    metal::MetalSlice w_f32_slice() const {
        return metal::MetalSlice{w_f32.mtl_buf, w_f32.cpu_ptr, 0, w_f32.bytes};
    }
    metal::MetalSlice w_f16_slice() const {
        return metal::MetalSlice{w_f16.mtl_buf, w_f16.cpu_ptr, 0, w_f16.bytes};
    }
    metal::MetalSlice b_f32_slice() const {
        return metal::MetalSlice{b_f32.mtl_buf, b_f32.cpu_ptr, 0, b_f32.bytes};
    }
};

struct ComplexaDenoiserWeights {
    metal::MetalSlice init_seq_w;
    metal::MetalSlice init_seq_w16;
    metal::MetalSlice cond_seq_w;
    CxTransitionWeights trans_c1;
    CxTransitionWeights trans_c2;

    metal::MetalSlice pair_init_w;
    metal::MetalSlice pair_init_w16;
    metal::MetalSlice pair_init_ln_w;
    metal::MetalSlice pair_init_ln_b;
    metal::MetalSlice pair_cond_w;
    metal::MetalSlice pair_cond_ln_w;
    metal::MetalSlice pair_cond_ln_b;
    CxAdaLNWeights pair_adaln;

    metal::MetalSlice concat_seq_w;
    metal::MetalSlice concat_pair_w;
    metal::MetalSlice concat_pair_w16;

    std::vector<CxBlockWeights> layers;

    metal::MetalSlice ca_ln_w;
    metal::MetalSlice ca_ln_b;
    metal::MetalSlice ca_w;

    metal::MetalSlice lat_ln_w;
    metal::MetalSlice lat_ln_b;
    metal::MetalSlice lat_w;
};

struct ComplexaDecoderWeights {
    metal::MetalSlice init_seq_w;
    metal::MetalSlice pair_init_w;
    metal::MetalSlice pair_init_w16;
    CxTransitionWeights trans_c1;
    CxTransitionWeights trans_c2;

    std::vector<CxBlockWeights> layers;

    metal::MetalSlice logit_ln_w;
    metal::MetalSlice logit_ln_b;
    metal::MetalSlice logit_w;

    metal::MetalSlice struct_ln_w;
    metal::MetalSlice struct_ln_b;
    metal::MetalSlice struct_w;
};

class ComplexaEngine {
public:
    ComplexaEngine();
    ~ComplexaEngine();

    ComplexaEngine(const ComplexaEngine&) = delete;
    ComplexaEngine& operator=(const ComplexaEngine&) = delete;

    // Load denoiser (`complexa_binder.cudw`) and optional AE decoder (`complexa_ae.cudw`).
    void load_weights(const std::string& denoiser_cudw,
                      const std::string& ae_cudw = "",
                      bool fast_mode = true);

    void set_fast_mode(bool fast_mode);
    bool is_fast_mode() const { return fast_mode_; }
    bool has_decoder() const { return has_decoder_; }
    const ComplexaDenoiserConfig& denoiser_config() const { return dn_cfg_; }
    const ComplexaDecoderConfig& decoder_config() const { return dec_cfg_; }

    // Precompute step-invariant target conditioning (target_seq_rep, lower_right_pair, binder idx_emb).
    // Pass target.N_target == 0 for unconditional monomer generation.
    void prepare_target(const ComplexaTargetInputs& target, int N_binder);

    // Run a single denoising step: (xt_ca, xt_lat, xsc_ca, xsc_lat, t_ca, t_lat, has_sc) -> (v_ca, v_lat).
    void denoise_step(int B,
                      const float* xt_ca_host,
                      const float* xt_lat_host,
                      const float* xsc_ca_host,
                      const float* xsc_lat_host,
                      float t_ca,
                      float t_lat,
                      bool has_sc,
                      ComplexaDebugDump& out,
                      bool use_cuda_graph = false);

    // Decode (ca_nm [B, N, 3], z_lat [B, N, 8]) -> Atom37 coors_nm [B, N, 37, 3] + seq_logits [B, N, 20].
    void decode(int B, int N,
                const float* ca_nm_host,
                const float* z_lat_host,
                ComplexaDecodeOutput& out,
                bool use_cuda_graph = false);

    // Run full product-space SDE/ODE flow-matching rollout on GPU, optionally decoding via AE.
    void sample_and_decode(int N_binder,
                           const ComplexaSamplerParams& params,
                           std::vector<float>& out_ca_nm,
                           std::vector<float>& out_latents,
                           ComplexaDecodeOutput* out_decoded = nullptr,
                           bool use_cuda_graph = true,
                           const float* init_ca_host = nullptr,
                           const float* init_lat_host = nullptr);

    // Reclaim transient scratch allocations while keeping denoiser + AE weights resident.
    size_t trim_scratch();

    metal::MetalMemStats vmm_stats() const;
    ComplexaGraphStats graph_stats() const { return ComplexaGraphStats{}; }
    std::string device_name() const { return ctx_.device_name(); }
    int cur_n_binder() const { return cur_n_binder_; }
    int cur_n_target() const { return cur_n_target_; }

private:
    void ensure_shaders_registered();
    void bind_f16_views();
    void ensure_denoise_io(int B, int N_binder);
    void ensure_decode_io(int B, int N);

    void linear_f32in(int M, int N, int K,
                      const metal::MetalSlice& A,
                      const metal::MetalSlice& W_f32,
                      const metal::MetalSlice* W_f16,
                      const metal::MetalSlice* bias,
                      const metal::MetalSlice& Y,
                      bool force_f32_weights = false);

    void linear_f16in(int M, int N, int K,
                      const metal::MetalSlice& A_f16,
                      const metal::MetalSlice& W_f16,
                      const metal::MetalSlice* bias,
                      const metal::MetalSlice& Y);

    void compute_two_class_adaln_params(const metal::MetalSlice& cond2,
                                        const CxAdaLNWeights& w,
                                        const metal::MetalSlice& gamma_lin2,
                                        const metal::MetalSlice& beta2,
                                        int dim, int dim_cond);

    void run_transition_c_f32(const metal::MetalSlice& x,
                              const CxTransitionWeights& w,
                              const metal::MetalSlice& y,
                              int rows, int dim);

    void compute_all_layer_biases(const metal::MetalSlice& pair_rep,
                                  const CxFoldedPairBias& folded,
                                  const metal::MetalSlice& all_bias_out,
                                  int total_pairs);

    void run_cx_block(const metal::MetalSlice& x,
                      const metal::MetalSlice& all_bias,
                      const metal::MetalSlice& cond2,
                      const CxBlockWeights& w,
                      int B, int N_ext, int N_binder, int D, int H, int dim_cond,
                      int bias_stride_h, int bias_head_off);

    void run_denoise_body(int B, float t_ca, float t_lat, bool has_sc);
    void run_decode_body(int B, int N);

    metal::MetalContext ctx_;
    bool shaders_registered_ = false;
    bool shaders_exact_math_ = true;

    ComplexaDenoiserConfig dn_cfg_;
    ComplexaDecoderConfig dec_cfg_;

    metal::MetalWeightSlab dn_slab_;
    ComplexaDenoiserWeights dn_w_;
    CxFoldedPairBias dn_folded_bias_;

    bool has_decoder_ = false;
    metal::MetalWeightSlab dec_slab_;
    ComplexaDecoderWeights dec_w_;
    CxFoldedPairBias dec_folded_bias_;

    bool fast_mode_ = true;
    metal::PrecisionMode mode_ = metal::PrecisionMode::Fast;
    bool fast_caches_ready_ = false;

    metal::MetalArena cond_arena_;
    metal::MetalArena scratch_arena_;

    // Prepared target / binder conditioning state (allocated inside cond_arena_)
    int cur_n_binder_ = 0;
    int cur_n_target_ = 0;
    bool target_ready_ = false;

    metal::MetalSlice d_idx_emb_;
    metal::MetalSlice d_target_seq_rep_;
    metal::MetalSlice d_target_lr_pair_;
    metal::MetalSlice d_target_bb4_;
    metal::MetalSlice d_target_has_cb_;
    metal::MetalSlice d_target_hs_;

    // Persistent I/O buffers for denoiser
    metal::MetalBuffer d_xt_ca_;
    metal::MetalBuffer d_xt_lat_;
    metal::MetalBuffer d_xsc_ca_;
    metal::MetalBuffer d_xsc_lat_;
    metal::MetalBuffer d_v_ca_;
    metal::MetalBuffer d_v_lat_;
    size_t dn_io_cap_bn_ = 0;

    // Persistent I/O buffers for decoder
    metal::MetalBuffer d_dec_ca_;
    metal::MetalBuffer d_dec_lat_;
    metal::MetalBuffer d_dec_coors_;
    metal::MetalBuffer d_dec_logits_;
    size_t dec_io_cap_bn_ = 0;
};

}  // namespace complexa
}  // namespace vprot
