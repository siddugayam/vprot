#pragma once

#include "complexa_dit.cuh"
#include "complexa_types.hpp"
#include "complexa_weights.cuh"
#include "cuda_utils.cuh"
#include "graph_pool.cuh"
#include "tc_ops.cuh"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

namespace vprot {
namespace complexa {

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
                      const float* xt_ca_host,      // [B, N_binder, 3]
                      const float* xt_lat_host,     // [B, N_binder, 8]
                      const float* xsc_ca_host,     // [B, N_binder, 3] or nullptr
                      const float* xsc_lat_host,    // [B, N_binder, 8] or nullptr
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

    // Reclaim transient VMM physical pages while keeping denoiser + AE weights resident.
    size_t trim_scratch();

    VmmStats vmm_stats() const;
    GraphPoolStats graph_stats() const { return graph_pool_.stats(); }
    int cur_n_binder() const { return cur_n_binder_; }
    int cur_n_target() const { return cur_n_target_; }

private:
    void ensure_denoise_io(int B, int N_binder);
    void ensure_decode_io(int B, int N);
    void run_denoise_body(int B);
    void run_denoise_on_device(int B, bool use_cuda_graph);
    void run_decode_body(int B, int N);
    void run_decode_on_device(int B, int N, bool use_cuda_graph);

    cublasHandle_t cublas_ = nullptr;
    cudaStream_t stream_ = nullptr;

    ComplexaDenoiserConfig dn_cfg_;
    ComplexaDecoderConfig dec_cfg_;

    WeightSlab dn_slab_;
    ComplexaDenoiserWeights dn_w_;
    BF16Shadow dn_bf16_;
    CxFoldedPairBias dn_folded_bias_;

    bool has_decoder_ = false;
    WeightSlab dec_slab_;
    ComplexaDecoderWeights dec_w_;
    BF16Shadow dec_bf16_;
    CxFoldedPairBias dec_folded_bias_;

    bool fast_mode_ = true;
    bool fast_caches_ready_ = false;

    DeviceArena cond_arena_;
    DeviceArena scratch_arena_;
    LruGraphPool graph_pool_{16};

    // Prepared target / binder conditioning state (allocated inside cond_arena_)
    int cur_n_binder_ = 0;
    int cur_n_target_ = 0;
    bool target_ready_ = false;

    float* d_idx_emb_ = nullptr;        // [N_binder, 256]
    float* d_target_seq_rep_ = nullptr; // [N_target, 768]
    float* d_target_lr_pair_ = nullptr; // [N_target, N_target, 256]
    float* d_target_bb4_ = nullptr;     // [N_target, 4, 3]
    uint8_t* d_target_has_cb_ = nullptr;// [N_target]
    float* d_target_hs_ = nullptr;      // [N_target]

    // Fixed graph-safe I/O buffers for denoiser
    float* d_xt_ca_ = nullptr;
    float* d_xt_lat_ = nullptr;
    float* d_xsc_ca_ = nullptr;
    float* d_xsc_lat_ = nullptr;
    float* d_v_ca_ = nullptr;
    float* d_v_lat_ = nullptr;
    float* d_t_pair_ = nullptr;     // [2] = {t_ca, t_lat}
    int32_t* d_has_sc_ = nullptr;   // [1]
    size_t dn_io_cap_bn_ = 0;
    uint64_t dn_io_epoch_ = 0;

    // Fixed graph-safe I/O buffers for decoder
    float* d_dec_ca_ = nullptr;
    float* d_dec_lat_ = nullptr;
    float* d_dec_coors_ = nullptr;  // [B, N, 37, 3]
    float* d_dec_logits_ = nullptr; // [B, N, 20]
    size_t dec_io_cap_bn_ = 0;
    uint64_t dec_io_epoch_ = 0;
};

}  // namespace complexa
}  // namespace vprot
