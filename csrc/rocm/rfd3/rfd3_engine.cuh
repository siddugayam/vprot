#pragma once

#include "graph_pool.cuh"
#include "hip_compat.hpp"
#include "rfd3_types.hpp"
#include "rfd3_weights.cuh"
#include "vmm_arena.cuh"

#include <cstdint>
#include <string>
#include <vector>

namespace vprot {
namespace rfd3 {

struct Rfd3InitCache {
    int I = 0;
    int L = 0;
    int n_chains = 1;
    int k_atom = 0;
    int k_tok = 0;

    float* d_S_I = nullptr;
    float* d_Z_II = nullptr;
    float* d_Q_L_init = nullptr;
    float* d_C_L = nullptr;
    float* d_P_LL = nullptr;
    float* d_S_I_downcast = nullptr;

    int32_t* d_atom_to_token = nullptr;
    int32_t* d_ca_idx = nullptr;
    int32_t* d_csr_offsets = nullptr;
    int32_t* d_csr_indices = nullptr;
    int32_t* d_atom_chain_id = nullptr;
    int32_t* d_tok_chain_id = nullptr;
    int32_t* d_tok_arange = nullptr;
    uint8_t* d_is_fixed_atom = nullptr;
    uint8_t* d_is_fixed_tok = nullptr;
    uint8_t* d_atom_forced_mask = nullptr;
    uint8_t* d_tok_forced_mask = nullptr;
    float* d_coord_to_be_noised = nullptr;

    bool has_symmetry = false;
    bool held_motif = false;
    int32_t* d_asu_src_atom = nullptr;
    int32_t* d_sym_transform_id = nullptr;
    float* d_sym_R = nullptr;
    float* d_sym_t = nullptr;
};

struct Rfd3InitOutputsHost {
    std::vector<float> S_I;
    std::vector<float> Z_II;
    std::vector<float> Q_L_init;
    std::vector<float> C_L;
    std::vector<float> P_LL;
};

struct Rfd3StepOutputsHost {
    std::vector<float> X_L;
    std::vector<float> sequence_logits;
    std::vector<int32_t> sequence_indices;
};

struct Rfd3DesignResult {
    int n_designs = 0;
    int I = 0;
    int L = 0;
    std::vector<float> X_L;
    std::vector<float> sequence_logits;
    std::vector<int32_t> sequence_indices;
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

    void prepare_design(const Rfd3Features& feat,
                        bool prepare_cfg_ref,
                        Rfd3InitOutputsHost* host_init_out = nullptr);

    Rfd3StepOutputsHost run_single_step(const float* h_X_noisy,
                                        int B,
                                        float t,
                                        int n_recycle = 2,
                                        bool use_ref_cache = false);

    Rfd3DesignResult run_design(const Rfd3Features& feat,
                                const Rfd3SamplerConfig& scfg,
                                const float* h_init_unit_noise = nullptr,
                                const float* h_step_unit_noise = nullptr,
                                const std::vector<float>* custom_schedule = nullptr);

    size_t trim();

    bool vmm_active() const { return scratch_arena_.vmm_active() || cond_arena_.vmm_active(); }
    double vmm_mapped_mb() const {
        return static_cast<double>(scratch_arena_.mapped_bytes() + cond_arena_.mapped_bytes()) /
               (1024.0 * 1024.0);
    }
    const Rfd3RuntimeConfig& config() const { return cfg_; }
    GraphPoolStats graph_stats() const { return graph_pool_.stats(); }

private:
    static size_t estimate_cond_bytes_for_features(const Rfd3Features& feat);

    void init_cache_for_features(const Rfd3Features& feat,
                                 Rfd3InitCache& cache,
                                 Rfd3InitOutputsHost* host_out);

    void run_transition(const TransitionW& tw,
                        const float* x, float* residual_dst,
                        int rows, int c, int n_mult,
                        float* tmp_norm, float* tmp_a, float* tmp_b,
                        void* low_buf);

    void run_adaln(const AdaLnW& aw,
                   const float* a, const float* s, float* out,
                   int rows, int c_a, int c_s,
                   float* tmp_snorm, float* tmp_gain, float* tmp_bias,
                   void* low_buf);

    void run_cond_transition(const CondTransitionW& tw,
                             const float* a, const float* s, float* residual_dst,
                             int rows, int c_a, int c_s,
                             float* tmp_snorm, float* tmp_gain, float* tmp_bias,
                             float* tmp_h, float* tmp_u, float* tmp_v,
                             float* tmp_out,
                             void* low_buf);

    void run_downcast(const DowncastW& dw,
                      const float* q_atoms,
                      const float* a_toks,
                      const float* s_toks,
                      float* out_toks,
                      int B, int I, int L,
                      const int32_t* d_csr_offsets,
                      const int32_t* d_csr_indices,
                      float* scratch_ptr,
                      void* low_buf);

    void run_upcast(const GcaW& gw,
                    const float* q_atoms,
                    const float* a_toks,
                    float* out_atoms,
                    int B, int I, int L,
                    const int32_t* d_tok_idx,
                    float* scratch_ptr,
                    void* low_buf);

    void run_pairformer_block(const PairformerBlockW& pw,
                              float* s_i,
                              float* z_ii,
                              int B, int I,
                              float* scratch_ptr,
                              void* low_buf);

    void run_local_attn_block(const LocalAttnBlockW& bw,
                              float* x,
                              const float* cond_s,
                              const float* pair_p,
                              const int32_t* indices,
                              int B, int N, int K,
                              int c_a, int c_s, int c_pair, int n_head,
                              bool is_atom_level,
                              float* scratch_ptr,
                              void* low_buf);

    void execute_diffusion_module_device(const Rfd3InitCache& cache,
                                         const float* d_X_noisy,
                                         const float* d_t_scalar,
                                         float* d_X_out,
                                         float* d_seq_logits,
                                         int32_t* d_seq_indices,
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
    bool use_fp16_fast_ = true;
    rocblas_handle cublas_ = nullptr;
    hipStream_t stream_ = nullptr;

    VmmArena cond_arena_;
    VmmArena scratch_arena_;
    LruGraphPool graph_pool_;

    Rfd3InitCache main_cache_;
    Rfd3InitCache ref_cache_;
    bool has_main_cache_ = false;
    bool has_ref_cache_ = false;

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
