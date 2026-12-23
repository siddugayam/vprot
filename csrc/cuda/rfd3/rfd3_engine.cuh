#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

#include "graph_pool.cuh"
#include "rfd3_types.hpp"
#include "rfd3_weights.cuh"
#include "vmm_arena.cuh"

namespace vprot {
namespace rfd3 {

// Cached per-design TokenInitializer outputs (resident in cond_arena_)
struct Rfd3InitCache {
    int I = 0;
    int L = 0;
    int n_chains = 1;
    int k_atom = 0;
    int k_tok = 0;

    // Initializer outputs
    float* d_S_I = nullptr;           // [I, 384]
    float* d_Z_II = nullptr;          // [I, I, 128]
    float* d_Q_L_init = nullptr;      // [L, 128]
    float* d_C_L = nullptr;           // [L, 128]
    float* d_P_LL = nullptr;          // [L, L, 16]
    float* d_S_I_downcast = nullptr;  // [I, 384] cached downcast_c(C_L, S_I)

    // Static topology / mask tensors needed during diffusion
    int32_t* d_atom_to_token = nullptr;       // [L]
    int32_t* d_ca_idx = nullptr;              // [I]
    int32_t* d_csr_offsets = nullptr;         // [I + 1]
    int32_t* d_csr_indices = nullptr;         // [L]
    int32_t* d_atom_chain_id = nullptr;       // [L]
    int32_t* d_tok_chain_id = nullptr;        // [I]
    int32_t* d_tok_arange = nullptr;          // [I]
    uint8_t* d_is_fixed_atom = nullptr;       // [L]
    uint8_t* d_is_fixed_tok = nullptr;        // [I]
    uint8_t* d_atom_forced_mask = nullptr;    // [L, L] (build_index_mask for <=3 chains, or base_mask for >3)
    uint8_t* d_tok_forced_mask = nullptr;     // [I, I]
    float* d_coord_to_be_noised = nullptr;    // [L, 3]

    // Optional symmetry GPU arrays
    bool has_symmetry = false;
    bool held_motif = false;
    int32_t* d_asu_src_atom = nullptr;        // [L]
    int32_t* d_sym_transform_id = nullptr;    // [L]
    float* d_sym_R = nullptr;                 // [n_sym, 9]
    float* d_sym_t = nullptr;                 // [n_sym, 3]
};

struct Rfd3InitOutputsHost {
    std::vector<float> S_I;      // [I, 384]
    std::vector<float> Z_II;     // [I, I, 128]
    std::vector<float> Q_L_init; // [L, 128]
    std::vector<float> C_L;      // [L, 128]
    std::vector<float> P_LL;     // [L, L, 16]
};

struct Rfd3StepOutputsHost {
    std::vector<float> X_L;              // [B, L, 3]
    std::vector<float> sequence_logits;  // [B, I, 32]
    std::vector<int32_t> sequence_indices; // [B, I]
};

struct Rfd3DesignResult {
    int n_designs = 0;
    int I = 0;
    int L = 0;
    std::vector<float> X_L;                // [n_designs, L, 3]
    std::vector<float> sequence_logits;    // [n_designs, I, 32]
    std::vector<int32_t> sequence_indices; // [n_designs, I]
    std::vector<std::string> sequences;
    std::vector<std::string> pdbs;
    std::vector<std::string> cifs;
    std::vector<Rfd3DesignMetrics> metrics;
    double elapsed_ms = 0.0;
};

class Rfd3Engine {
public:
    explicit Rfd3Engine(const Rfd3RuntimeConfig& cfg = Rfd3RuntimeConfig{});
    ~Rfd3Engine();

    Rfd3Engine(const Rfd3Engine&) = delete;
    Rfd3Engine& operator=(const Rfd3Engine&) = delete;

    void load_weights(const std::string& cudw_path);

    // Run TokenInitializer once and optionally copy outputs to host (for oracle verification)
    void prepare_design(const Rfd3Features& feat,
                        bool prepare_cfg_ref,
                        Rfd3InitOutputsHost* host_init_out = nullptr);

    // Run a single RFD3DiffusionModule forward step at scalar time t (with n_recycle iterations)
    Rfd3StepOutputsHost run_single_step(const float* h_X_noisy,  // [B, L, 3]
                                        int B,
                                        float t,
                                        int n_recycle = 2,
                                        bool use_ref_cache = false);

    // Run full EDM sampling rollout (optionally with host-supplied initial & step unit Gaussian noise for oracle parity)
    Rfd3DesignResult run_design(const Rfd3Features& feat,
                                const Rfd3SamplerConfig& scfg,
                                const float* h_init_unit_noise = nullptr,       // [B, L, 3] or nullptr
                                const float* h_step_unit_noise = nullptr,       // [steps-1, B, L, 3] or nullptr
                                const std::vector<float>* custom_schedule = nullptr);

    // Reclaim VMM physical memory and clear CUDA Graph cache
    size_t trim();

    bool vmm_active() const { return scratch_arena_.vmm_active() || cond_arena_.vmm_active(); }
    double vmm_mapped_mb() const {
        return static_cast<double>(scratch_arena_.mapped_bytes() + cond_arena_.mapped_bytes()) /
               (1024.0 * 1024.0);
    }
    const Rfd3RuntimeConfig& config() const { return cfg_; }
    GraphPoolStats graph_stats() const { return graph_pool_.stats(); }

private:
    void init_cache_for_features(const Rfd3Features& feat,
                                 Rfd3InitCache& cache,
                                 Rfd3InitOutputsHost* host_out);

    void run_transition(const TransitionW& tw,
                        const float* x, float* residual_dst,
                        int rows, int c, int n_mult,
                        float* tmp_norm, float* tmp_a, float* tmp_b,
                        __nv_bfloat16* bf16_buf);

    void run_adaln(const AdaLnW& aw,
                   const float* a, const float* s, float* out,
                   int rows, int c_a, int c_s,
                   float* tmp_snorm, float* tmp_gain, float* tmp_bias,
                   __nv_bfloat16* bf16_buf);

    void run_cond_transition(const CondTransitionW& tw,
                             const float* a, const float* s, float* residual_dst,
                             int rows, int c_a, int c_s,
                             float* tmp_snorm, float* tmp_gain, float* tmp_bias,
                             float* tmp_h, float* tmp_u, float* tmp_v,
                             float* tmp_out,
                             __nv_bfloat16* bf16_buf);

    void run_downcast(const DowncastW& dw,
                      const float* q_atoms,     // [B, L, c_kv]
                      const float* a_toks,      // [B, I, c_q]
                      const float* s_toks,      // [B, I, c_s] or nullptr
                      float* out_toks,          // [B, I, c_q] (may alias a_toks)
                      int B, int I, int L,
                      const int32_t* d_csr_offsets,
                      const int32_t* d_csr_indices,
                      float* scratch_ptr,
                      __nv_bfloat16* bf16_buf);

    void run_upcast(const GcaW& gw,
                    const float* q_atoms,       // [B, L, 128]
                    const float* a_toks,        // [B, I, 768]
                    float* out_atoms,           // [B, L, 128] (may alias q_atoms)
                    int B, int I, int L,
                    const int32_t* d_tok_idx,
                    float* scratch_ptr,
                    __nv_bfloat16* bf16_buf);

    void run_pairformer_block(const PairformerBlockW& pw,
                              float* s_i,       // [B, I, 384] in-place
                              float* z_ii,      // [B, I, I, 128] in-place
                              int B, int I,
                              float* scratch_ptr,
                              __nv_bfloat16* bf16_buf);

    void run_local_attn_block(const LocalAttnBlockW& bw,
                              float* x,             // [B, N, c_a] in-place
                              const float* cond_s,  // [B, N, c_s]
                              const float* pair_p,  // [L, L, 16] (if atom) or [B, I, I, 128] (if token)
                              const int32_t* indices,// [B, N, K]
                              int B, int N, int K,
                              int c_a, int c_s, int c_pair, int n_head,
                              bool is_atom_level,
                              float* scratch_ptr,
                              __nv_bfloat16* bf16_buf);

    void execute_diffusion_module_device(const Rfd3InitCache& cache,
                                         const float* d_X_noisy,  // [B, L, 3]
                                         const float* d_t_scalar, // [1]
                                         float* d_X_out,          // [B, L, 3]
                                         float* d_seq_logits,     // [B, I, 32]
                                         int32_t* d_seq_indices,  // [B, I]
                                         int B,
                                         int n_recycle,
                                         bool allow_graph);

    void record_diffusion_body(const Rfd3InitCache& cache,
                               const float* d_X_noisy,
                               const float* d_t_scalar,
                               float* d_X_out,
                               float* d_seq_logits,
                               int32_t* d_seq_indices,
                               int B,
                               int n_recycle,
                               size_t scratch_base_offset);

    size_t estimate_step_scratch_bytes(int B, int I, int L) const;

    Rfd3RuntimeConfig cfg_;
    Rfd3Weights weights_;
    cublasHandle_t cublas_ = nullptr;
    cudaStream_t stream_ = nullptr;

    VmmArena cond_arena_;
    VmmArena scratch_arena_;
    LruGraphPool graph_pool_;

    Rfd3InitCache main_cache_;
    Rfd3InitCache ref_cache_;
    bool has_main_cache_ = false;
    bool has_ref_cache_ = false;

    // Fixed device buffers for CUDA Graph step I/O (in cond_arena_ or dedicated small cudaMalloc)
    float* d_t_scalar_ = nullptr;
    float* d_step_x_in_ = nullptr;
    float* d_step_x_out_ = nullptr;
    float* d_step_seq_logits_ = nullptr;
    int32_t* d_step_seq_idx_ = nullptr;
    size_t step_io_cap_bl_ = 0;
    size_t step_io_cap_bi_ = 0;
};

}  // namespace rfd3
}  // namespace vprot
