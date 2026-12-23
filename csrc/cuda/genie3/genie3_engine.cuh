#pragma once

#include "cuda_utils.cuh"
#include "genie3_frames.cuh"
#include "genie3_ipa.cuh"
#include "genie3_types.hpp"
#include "genie3_weights.cuh"
#include "graph_pool.cuh"
#include "vmm_arena.cuh"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cstdint>
#include <string>
#include <vector>

namespace vprot {
namespace genie3 {

struct Genie3DebugDump {
    std::vector<float> fi_rots;    // [B, N, 9]
    std::vector<float> fi_trans;   // [B, N, 3]
    std::vector<float> noisy_q;    // [B, N, N, 4]
    std::vector<float> si_init;    // [B, N, 384]
    std::vector<float> zij_init;   // [B, N, N, 128]
    std::vector<float> si_latent;  // [B, N, 384]
    std::vector<float> zij_latent; // [B, N, N, 128]
    std::vector<float> ai_out;     // [B, N, 20]
    std::vector<float> xl_out;     // [B, N, 3]
};

struct Genie3SampleResult {
    std::vector<float> coords;          // [n_designs * N * 3]
    std::vector<int32_t> pred_restypes; // [n_designs * N] (if predict_sequence, else empty)
    std::vector<std::string> pdbs;      // [n_designs]
    std::vector<std::string> sequences; // [n_designs]
    double cond_ms = 0.0;
    double sample_ms = 0.0;
};

class Genie3Engine {
public:
    Genie3Engine();
    ~Genie3Engine();

    Genie3Engine(const Genie3Engine&) = delete;
    Genie3Engine& operator=(const Genie3Engine&) = delete;

    void load_weights(const std::string& weights_path, bool fast_mode);
    void prepare_condition(const Genie3HostFeatures& feat);

    // Single denoiser forward step: xl [B, N, 3], t_int in [1..1000]
    // Outputs xl_out [B, N, 3] and ai_out [B, N, 20] on host (+ optional debug dump)
    void denoise_step_host(
        int B,
        const float* h_xl,
        int t_int,
        std::vector<float>& h_xl_out,
        std::vector<float>& h_ai_out,
        bool use_graph = true,
        Genie3DebugDump* dbg = nullptr);

    // Full DDIM / DDPM rollout (supports batched B > 1 and optional external noise trace for oracle verification)
    // If ext_init_xl is non-null: [B_tot * N * 3] initial noise.
    // If ext_step_noise is non-null: [(n_sample_step - 1) * B_tot * N * 3] step noises.
    Genie3SampleResult sample(
        const Genie3HostFeatures& feat,
        const Genie3SamplerParams& params,
        const float* ext_init_xl = nullptr,
        const float* ext_step_noise = nullptr);

    // Reclaim VMM scratch physical memory + clear cached CUDA Graphs. Returns reclaimed MiB.
    double trim();

    bool is_fast_mode() const { return fast_mode_; }
    const Genie3Config& config() const { return weights_.cfg; }
    GraphPoolStats graph_stats() const { return graph_pool_.stats(); }
    VmmStats vmm_stats() const;

private:
    struct ScheduleHost {
        std::vector<float> betas;
        std::vector<float> alphas;
        std::vector<float> alphas_cumprod;
        std::vector<float> one_minus_ac;
        std::vector<float> sqrt_betas;
        std::vector<float> sqrt_alphas;
        std::vector<float> sqrt_ac;
        std::vector<float> sqrt_1m_ac;
    };

    void init_schedule();
    void ensure_cusolver_work(int chunk_M);
    void run_rot_to_quat_cusolver(const float* d_frames, float* d_quats, int B, int N);

    void ensure_graph_io_buffers(int B, int N);
    void run_denoiser_body_ops(int B, int N, Genie3DebugDump* dbg = nullptr);
    void run_denoiser_device(int B, const float* d_xl_in, int t_int,
                             bool use_graph, Genie3DebugDump* dbg = nullptr);

    void run_sequence_decoding_device(
        int B, const float* d_xl_clean, const Genie3SamplerParams& params,
        uint64_t seed, std::vector<int32_t>& h_restypes_out);

    cudaStream_t stream_ = nullptr;
    cublasHandle_t cublas_ = nullptr;
    cusolverDnHandle_t cusolver_ = nullptr;
    syevjInfo_t syevj_params_ = nullptr;

    Genie3Weights weights_;
    bool fast_mode_ = true;
    ScheduleHost sched_;

    DeviceArena cond_arena_;
    DeviceArena scratch_arena_;
    LruGraphPool graph_pool_;
    uint64_t cond_epoch_ = 0;

    // Persistent cuSOLVER batched 4x4 workspace (chunk <= 31291)
    int cusolver_max_M_ = 0;
    int cusolver_lwork_ = 0;
    float* d_cusolver_K_ = nullptr;
    float* d_cusolver_W_ = nullptr;
    float* d_cusolver_work_ = nullptr;
    int* d_cusolver_info_ = nullptr;

    // Conditioned static device buffers (allocated from cond_arena_)
    int cur_N_ = 0;
    int32_t* d_token_mask_ = nullptr;
    int32_t* d_token_index_ = nullptr;
    int32_t* d_residue_index_ = nullptr;
    int32_t* d_asym_id_ = nullptr;
    int32_t* d_sym_id_ = nullptr;
    int32_t* d_entity_id_ = nullptr;
    int32_t* d_is_atomized_ = nullptr;
    int32_t* d_gt_restype_idx_ = nullptr;
    int32_t* d_atom_type_idx_ = nullptr;
    int32_t* d_atom_symbol_idx_ = nullptr;
    int32_t* d_gt_atom_mask_ = nullptr;
    float*   d_gt_atom_positions_ = nullptr;
    int32_t* d_token_struct_mask_ = nullptr;
    int32_t* d_token_struct_frame_mask_ = nullptr;
    int32_t* d_token_frame_lindex_ = nullptr;
    int32_t* d_token_frame_rindex_ = nullptr;
    int32_t* d_token_frame_cindex_adj_ = nullptr;
    int32_t* d_token_frame_lindex_adj_ = nullptr;
    int32_t* d_token_frame_rindex_adj_ = nullptr;
    int32_t* d_cond_group_ = nullptr;
    int32_t* d_cond_seq_mask_ = nullptr;
    int32_t* d_cond_struct_mask_ = nullptr;
    int32_t* d_cond_struct_frame_mask_ = nullptr;
    int32_t* d_cond_interface_mask_ = nullptr;

    float* d_token_mask_f32_g_ = nullptr;     // [N + G] (first G=10 are 1.0f)
    float* d_token_pair_mask_f32_g_ = nullptr;// [(N + G)^2]
    float* d_struct_frame_mask_f32_ = nullptr;// [N]
    float* d_z_static_ = nullptr;             // [N * N * 128]

    // Fixed-address graph I/O buffers (reallocated only when (B, N) grows; cleared on trim)
    int io_cap_B_ = 0;
    int io_cap_N_ = 0;
    int32_t* d_t_int_ = nullptr;       // [1]
    float* d_io_frames_ = nullptr;     // [B * N * 12]
    float* d_io_frames_work_ = nullptr;// [B * N * 12] (mutated by StructureNet)
    float* d_io_quats_ = nullptr;      // [B * N * N * 4]
    float* d_io_xl_out_ = nullptr;     // [B * N * 3]
    float* d_io_ai_out_ = nullptr;     // [B * N * 20]
    uint64_t io_epoch_ = 0;
};

} // namespace genie3
} // namespace vprot
