#pragma once

#include "genie3_types.hpp"
#include "metal_ctx.hpp"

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

struct Genie3GraphStats {
    uint64_t entries = 0;
    uint64_t hits = 0;
};

class Genie3Engine {
public:
    Genie3Engine();
    ~Genie3Engine();

    Genie3Engine(const Genie3Engine&) = delete;
    Genie3Engine& operator=(const Genie3Engine&) = delete;

    void load_weights(const std::string& weights_path, bool fast_mode);
    void prepare_condition(const Genie3HostFeatures& feat);

    void denoise_step_host(
        int B,
        const float* h_xl,
        int t_int,
        std::vector<float>& h_xl_out,
        std::vector<float>& h_ai_out,
        bool use_graph = true,
        Genie3DebugDump* dbg = nullptr);

    Genie3SampleResult sample(
        const Genie3HostFeatures& feat,
        const Genie3SamplerParams& params,
        const float* ext_init_xl = nullptr,
        const float* ext_step_noise = nullptr);

    double trim();

    bool is_fast_mode() const { return fast_mode_; }
    const Genie3Config& config() const { return cfg_; }
    Genie3GraphStats graph_stats() const { return graph_stats_; }
    metal::MetalMemStats vmm_stats() const;
    std::string device_name() const { return ctx_.device_name(); }

private:
    struct LinearWB {
        metal::MetalSlice w;
        metal::MetalSlice w16;
        metal::MetalSlice b;
        int out_dim = 0;
        int in_dim = 0;
    };

    struct LayerNormWB {
        metal::MetalSlice w;
        metal::MetalSlice b;
        int dim = 0;
    };

    struct TriMulWeights {
        LinearWB a_p, a_g, b_p, b_g, g, z;
        LayerNormWB ln_in, ln_out;
    };

    struct PairTransitionWeights {
        LayerNormWB ln;
        LinearWB l1, l2;
    };

    struct StructTransitionWeights {
        LinearWB l1, l2, l3;
        LayerNormWB ln;
    };

    struct ReducedIPAWeights {
        LinearWB q, kv, b, out;
    };

    struct LatentBlockWeights {
        ReducedIPAWeights ipa;
        LayerNormWB ipa_ln;
        StructTransitionWeights ipa_trans;
        LinearWB linear_pi, linear_pj, linear_p;
        TriMulWeights tri_mul_out, tri_mul_in;
        PairTransitionWeights pair_trans;
    };

    struct FullIPAWeights {
        LinearWB q, kv, q_pts, kv_pts, b, out;
        metal::MetalSlice gamma;  // [12]
    };

    struct StructureLayerWeights {
        FullIPAWeights ipa;
        LayerNormWB ipa_ln;
        StructTransitionWeights trans;
        LinearWB bb_update;
    };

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

    LinearWB load_lin(const std::string& prefix, bool has_bias);
    LayerNormWB load_ln(const std::string& prefix);
    TriMulWeights load_trimul(const std::string& prefix);
    StructTransitionWeights load_strans(const std::string& prefix);
    void init_schedule();
    void ensure_io_buffers(int B, int N);

    void linear_op(const metal::MetalSlice& X, const LinearWB& lw, const metal::MetalSlice& Y,
                   size_t M, int act = 0, float beta = 0.0f, bool apply_bias = true);
    void layernorm_op(const metal::MetalSlice& X, const LayerNormWB& ln,
                      const metal::MetalSlice& Y, size_t rows);
    void add_inplace_op(const metal::MetalSlice& dst, const metal::MetalSlice& src, size_t n);
    void run_trimul_resadd(const metal::MetalSlice& d_z, const metal::MetalSlice& d_pair_mask,
                           const TriMulWeights& tm, int B, int N, bool outgoing);
    void run_pair_transition_resadd(const metal::MetalSlice& d_z, const metal::MetalSlice& d_pair_mask,
                                    const PairTransitionWeights& pt, int B, int N);
    void run_structure_transition(const metal::MetalSlice& d_s, const StructTransitionWeights& st,
                                  size_t rows);
    void run_reduced_ipa_resadd(const metal::MetalSlice& d_s, const metal::MetalSlice& d_z,
                                const metal::MetalSlice& d_mask, const ReducedIPAWeights& w,
                                int B, int N);
    void run_full_ipa_resadd(const metal::MetalSlice& d_s, const metal::MetalSlice& d_z,
                             const metal::MetalSlice& d_frames, const metal::MetalSlice& d_frame_mask,
                             const FullIPAWeights& w, int B, int N);

    void build_single_features_host(int t_val, float* dst_n_1158);
    void compute_frenet_and_quats_host(int B, int N,
                                       const float* coords,
                                       const int32_t* c_idx,
                                       const int32_t* l_idx,
                                       const int32_t* r_idx,
                                       const int32_t* tok_mask,
                                       const int32_t* trn_mask,
                                       const int32_t* rot_mask,
                                       float* frames_out,
                                       float* quats_out);

    void run_denoiser_step_batched(int B, const float* h_xl_in, int t_int,
                                   bool enqueue_only_body, Genie3DebugDump* dbg = nullptr);
    void run_sequence_decoding(int B, const float* h_xl_clean, const Genie3SamplerParams& params,
                               uint64_t seed, std::vector<int32_t>& h_restypes_out);

    metal::MetalContext ctx_;
    metal::MetalWeightSlab slab_;
    metal::MetalBuffer gamma_buf_;
    Genie3Config cfg_;
    bool loaded_ = false;
    bool fast_mode_ = true;
    bool shader_loaded_ = false;
    bool shader_exact_ = true;
    ScheduleHost sched_;
    Genie3GraphStats graph_stats_;

    // Weights
    LinearWB single_linear_;
    LinearWB pair_zi_, pair_zj_, pair_relpos_, pair_template_, pair_cond_template_;
    std::vector<LatentBlockWeights> latent_blocks_;
    LinearWB seq_l0_, seq_l2_, seq_l4_;
    std::vector<StructureLayerWeights> struct_layers_;

    // Arenas & persistent buffers
    metal::MetalArena cond_arena_;
    metal::MetalArena scratch_arena_;
    metal::MetalArena f16_arena_;

    // Condition host mirror + Metal slices
    int cur_N_ = 0;
    Genie3HostFeatures host_feat_;
    std::vector<float> single_feat_static_; // [N * 1158] static columns (t_val cols updated per step)

    metal::MetalSlice d_token_mask_;
    metal::MetalSlice d_token_index_;
    metal::MetalSlice d_residue_index_;
    metal::MetalSlice d_asym_id_;
    metal::MetalSlice d_sym_id_;
    metal::MetalSlice d_entity_id_;
    metal::MetalSlice d_gt_atom_mask_;
    metal::MetalSlice d_token_struct_mask_;
    metal::MetalSlice d_token_struct_frame_mask_;
    metal::MetalSlice d_cond_group_;
    metal::MetalSlice d_cond_struct_mask_;
    metal::MetalSlice d_cond_struct_frame_mask_;

    metal::MetalSlice d_token_mask_f32_g_;
    metal::MetalSlice d_token_pair_mask_f32_g_;
    metal::MetalSlice d_struct_frame_mask_f32_;
    metal::MetalSlice d_z_static_;

    // Persistent I/O buffers
    int io_cap_B_ = 0;
    int io_cap_N_ = 0;
    metal::MetalBuffer d_io_s_in_1_;      // [N * 1158]
    metal::MetalBuffer d_io_frames_;      // [B * N * 12]
    metal::MetalBuffer d_io_frames_work_; // [B * N * 12]
    metal::MetalBuffer d_io_quats_;       // [B * N * N * 4]
    metal::MetalBuffer d_io_xl_out_;      // [B * N * 3]
    metal::MetalBuffer d_io_ai_out_;      // [B * N * 20]
};

}  // namespace genie3
}  // namespace vprot
