#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "metal_ctx.hpp"
#include "rfd3_types.hpp"

namespace vprot {
namespace rfd3 {

// Matches CUDA GraphPoolStats interface for CLI / --serve reporting parity.
struct Rfd3GraphStats {
    size_t entries = 0;
    size_t hits = 0;
};

struct LinearW {
    metal::MetalSlice w_f32;
    metal::MetalSlice w_f16;
    metal::MetalSlice bias;
    int out_dim = 0;
    int in_dim = 0;
};

struct TransitionW {
    metal::MetalSlice ln_w;
    LinearW linear_1;
    LinearW linear_2;
    LinearW linear_3;
};

struct AdaLnW {
    metal::MetalSlice ln_s_w;
    LinearW to_gain;
    LinearW to_bias;
};

struct CondTransitionW {
    AdaLnW ada_ln;
    LinearW linear_1;
    LinearW linear_2;
    LinearW linear_3;
    LinearW linear_out_proj;
};

struct GcaW {
    metal::MetalSlice ln_q_w;
    metal::MetalSlice ln_kv_w;
    LinearW to_q;
    LinearW to_k;
    LinearW to_v;
    LinearW to_g;
    metal::MetalSlice q_norm_w;
    metal::MetalSlice k_norm_w;
    LinearW to_out;
};

struct DowncastW {
    GcaW gca;
    bool has_process_s = false;
    metal::MetalSlice proc_s_ln;
    LinearW proc_s_lin;
};

struct PairformerBlockW {
    TransitionW z_transition;
    TransitionW s_transition;
    metal::MetalSlice attn_ln_0;
    metal::MetalSlice attn_ln_1;
    LinearW to_q;
    LinearW to_k;
    metal::MetalSlice to_k_ln;
    LinearW to_v;
    metal::MetalSlice to_v_ln;
    LinearW to_b;
    LinearW to_g;
    LinearW to_a;
};

struct LocalAttnBlockW {
    AdaLnW ada_ln_1;
    LinearW to_q;
    LinearW to_k;
    LinearW to_v;
    LinearW to_g;
    LinearW to_b;
    metal::MetalSlice ln_q;
    metal::MetalSlice ln_k;
    LinearW to_o;
    LinearW linear_out_proj;
    CondTransitionW transition;
};

struct Atom1dEmbedderW {
    LinearW ref_atom_name_chars;
    LinearW ref_element;
    LinearW ref_charge;
    LinearW ref_mask;
    LinearW ref_is_motif_fixed_coord;
    LinearW ref_is_motif_unindexed;
    LinearW has_zero_occupancy;
    LinearW ref_pos;
    LinearW ref_atomwise_rasa;
    LinearW active_donor;
    LinearW active_acceptor;
    LinearW is_atom_level_hotspot;
};

struct Token1dEmbedderW {
    LinearW ref_motif_token_type;
    LinearW restype;
    LinearW ref_plddt;
    LinearW is_non_loopy;
};

class Rfd3WeightsMetal {
public:
    // --- TokenInitializer ---
    Token1dEmbedderW ti_token_1d;
    Atom1dEmbedderW ti_atom_1d_1;
    Atom1dEmbedderW ti_atom_1d_2;
    TransitionW ti_trans_post_token;
    DowncastW ti_downcast_atom;
    TransitionW ti_trans_post_atom;
    metal::MetalSlice ti_proc_s_init_ln;
    LinearW ti_proc_s_init_lin;

    LinearW ti_to_z_init_i;
    LinearW ti_to_z_init_j;
    LinearW ti_rpe1;
    LinearW ti_rpe2;
    LinearW ti_proc_token_bonds;
    LinearW ti_ref_pos_tok_inv_dist;
    LinearW ti_ref_pos_tok_valid_mask;
    PairformerBlockW ti_pairformer[kInitPairformerBlocks];
    metal::MetalSlice ti_proc_z_init_ln;
    LinearW ti_proc_z_init_lin;
    TransitionW ti_trans_1[2];

    metal::MetalSlice ti_proc_s_trunk_ln;
    LinearW ti_proc_s_trunk_lin;
    LinearW ti_motif_pos_out_proj;
    LinearW ti_motif_pos_valid_mask;
    LinearW ti_ref_pos_inv_dist;
    LinearW ti_ref_pos_valid_mask;
    LinearW ti_proc_single_l;
    LinearW ti_proc_single_m;
    metal::MetalSlice ti_proc_z_ln;
    LinearW ti_proc_z_lin;
    LinearW ti_pair_mlp[3];
    LinearW ti_proc_pll;
    LinearW ti_proj_pll;

    // --- RFD3DiffusionModule ---
    LinearW dm_process_a;
    LinearW dm_process_r;
    DowncastW dm_downcast_c;
    DowncastW dm_downcast_q;
    metal::MetalSlice dm_fourier_w[2];
    metal::MetalSlice dm_fourier_b[2];
    metal::MetalSlice dm_proc_n_ln[2];
    LinearW dm_proc_n_lin[2];
    metal::MetalSlice dm_proc_c_ln;
    LinearW dm_proc_c_lin;

    LocalAttnBlockW dm_encoder[kEncoderBlocks];

    // DiffusionTokenEncoder
    TransitionW dm_dte_trans_1[2];
    metal::MetalSlice dm_dte_proc_z_ln;
    LinearW dm_dte_proc_z_lin;
    TransitionW dm_dte_trans_2[2];
    PairformerBlockW dm_dte_pairformer[kDiffPairformerBlocks];

    // LocalTokenTransformer (18 blocks)
    LocalAttnBlockW dm_transformer[kTransformerBlocks];

    // CompactStreamingDecoder (3 blocks)
    GcaW dm_decoder_upcast[kDecoderBlocks];
    LocalAttnBlockW dm_decoder_atom[kDecoderBlocks];
    DowncastW dm_decoder_downcast;

    // Heads
    metal::MetalSlice dm_to_r_update_ln;
    LinearW dm_to_r_update_lin;
    LinearW dm_seq_head;
    metal::MetalSlice dm_seq_valid_mask;

    void load(const std::string& cudw_path, bool build_f16_shadow);
    void release() { slab_.release(); }

private:
    metal::MetalSlice get_f32(const std::string& name, const std::vector<int64_t>& exp_shape) const;
    LinearW get_linear(const std::string& prefix, int out_d, int in_d, bool has_bias = false) const;
    TransitionW get_transition(const std::string& p, int c, int n) const;
    AdaLnW get_adaln(const std::string& p, int c_a, int c_s) const;
    CondTransitionW get_cond_transition(const std::string& p, int c_a, int c_s) const;
    GcaW get_gca(const std::string& p, int c_q, int c_kv) const;
    DowncastW get_downcast(const std::string& p, int c_q, int c_kv, int c_s) const;
    PairformerBlockW get_pairformer(const std::string& p) const;
    LocalAttnBlockW get_local_attn_block(const std::string& p, int c_a, int c_s, int c_pair, int n_head) const;
    Atom1dEmbedderW get_atom_1d(const std::string& p, int out_c) const;
    void bind_all_weights();

    metal::MetalWeightSlab slab_;
};

// Cached per-design TokenInitializer outputs (resident in dedicated MetalArena)
struct Rfd3InitCache {
    int I = 0;
    int L = 0;
    int n_chains = 1;
    int k_atom = 0;
    int k_tok = 0;

    metal::MetalSlice d_S_I;
    metal::MetalSlice d_Z_II;
    metal::MetalSlice d_Q_L_init;
    metal::MetalSlice d_C_L;
    metal::MetalSlice d_P_LL;
    metal::MetalSlice d_S_I_downcast;

    metal::MetalSlice d_atom_to_token;
    metal::MetalSlice d_ca_idx;
    metal::MetalSlice d_csr_offsets;
    metal::MetalSlice d_csr_indices;
    metal::MetalSlice d_atom_chain_id;
    metal::MetalSlice d_tok_chain_id;
    metal::MetalSlice d_tok_arange;
    metal::MetalSlice d_is_fixed_atom;
    metal::MetalSlice d_is_fixed_tok;
    metal::MetalSlice d_atom_forced_mask;
    metal::MetalSlice d_tok_forced_mask;
    metal::MetalSlice d_coord_to_be_noised;

    bool has_symmetry = false;
    bool held_motif = false;
    metal::MetalSlice d_asu_src_atom;
    metal::MetalSlice d_sym_transform_id;
    metal::MetalSlice d_sym_R;
    metal::MetalSlice d_sym_t;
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
    ~Rfd3Engine() = default;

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

    bool vmm_active() const { return false; }
    double vmm_mapped_mb() const {
        size_t total = main_cond_arena_.stats().physical_mapped_bytes +
                       ref_cond_arena_.stats().physical_mapped_bytes +
                       scratch_arena_.stats().physical_mapped_bytes +
                       f16_scratch_arena_.stats().physical_mapped_bytes;
        return static_cast<double>(total) / (1024.0 * 1024.0);
    }
    const Rfd3RuntimeConfig& config() const { return cfg_; }
    Rfd3GraphStats graph_stats() const { return Rfd3GraphStats{}; }
    std::string device_name() const { return ctx_.device_name(); }

private:
    metal::PrecisionMode active_mode() const {
        return cfg_.exact_fp32 ? metal::PrecisionMode::Exact : metal::PrecisionMode::Fast;
    }

    void linear_op(const metal::MetalSlice& x,
                   const LinearW& w,
                   const metal::MetalSlice& y,
                   int M,
                   float beta = 0.0f,
                   bool apply_bias = true);

    void rmsnorm_op(const metal::MetalSlice& x,
                    const metal::MetalSlice& w,
                    const metal::MetalSlice& y,
                    int rows, int cols);

    void init_cache_for_features(const Rfd3Features& feat,
                                 metal::MetalArena& cond_arena,
                                 Rfd3InitCache& cache,
                                 Rfd3InitOutputsHost* host_out);

    void run_transition(const TransitionW& tw,
                        const metal::MetalSlice& x,
                        const metal::MetalSlice& residual_dst,
                        int rows, int c, int n_mult,
                        metal::MetalArena& work_arena);

    void run_adaln(const AdaLnW& aw,
                   const metal::MetalSlice& a,
                   const metal::MetalSlice& s,
                   const metal::MetalSlice& out,
                   int rows, int c_a, int c_s,
                   const metal::MetalSlice& tmp_snorm,
                   const metal::MetalSlice& tmp_gain,
                   const metal::MetalSlice& tmp_bias);

    void run_cond_transition(const CondTransitionW& tw,
                             const metal::MetalSlice& a,
                             const metal::MetalSlice& s,
                             const metal::MetalSlice& residual_dst,
                             int rows, int c_a, int c_s,
                             metal::MetalArena& work_arena);

    void run_downcast(const DowncastW& dw,
                      const metal::MetalSlice& q_atoms,
                      const metal::MetalSlice& a_toks,
                      const metal::MetalSlice* s_toks,
                      const metal::MetalSlice& out_toks,
                      int B, int I, int L,
                      const metal::MetalSlice& d_csr_offsets,
                      const metal::MetalSlice& d_csr_indices,
                      metal::MetalArena& work_arena);

    void run_upcast(const GcaW& gw,
                    const metal::MetalSlice& q_atoms,
                    const metal::MetalSlice& a_toks,
                    const metal::MetalSlice& out_atoms,
                    int B, int I, int L,
                    const metal::MetalSlice& d_tok_idx,
                    metal::MetalArena& work_arena);

    void run_pairformer_block(const PairformerBlockW& pw,
                              const metal::MetalSlice& s_i,
                              const metal::MetalSlice& z_ii,
                              int B, int I,
                              metal::MetalArena& work_arena);

    void run_local_attn_block(const LocalAttnBlockW& bw,
                              const metal::MetalSlice& x,
                              const metal::MetalSlice& cond_s,
                              const metal::MetalSlice& pair_p,
                              const metal::MetalSlice& indices,
                              int B, int N, int K,
                              int c_a, int c_s, int c_pair, int n_head,
                              bool is_atom_level,
                              metal::MetalArena& work_arena);

    void run_diffusion_module_device(const Rfd3InitCache& cache,
                                     const metal::MetalSlice& d_X_noisy,
                                     float t_val,
                                     const metal::MetalSlice& d_X_out,
                                     const metal::MetalSlice& d_seq_logits,
                                     const metal::MetalSlice& d_seq_indices,
                                     int B,
                                     int n_recycle);

    size_t estimate_step_scratch_bytes(int B, int I, int L) const;
    size_t estimate_step_f16_bytes(int B, int I, int L) const;

    Rfd3RuntimeConfig cfg_;
    metal::MetalContext ctx_;
    Rfd3WeightsMetal weights_;

    metal::MetalArena main_cond_arena_;
    metal::MetalArena ref_cond_arena_;
    metal::MetalArena scratch_arena_;
    metal::MetalArena f16_scratch_arena_;

    Rfd3InitCache main_cache_;
    Rfd3InitCache ref_cache_;
    bool has_main_cache_ = false;
    bool has_ref_cache_ = false;
};

}  // namespace rfd3
}  // namespace vprot
