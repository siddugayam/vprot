#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace vprot {
namespace complexa {

struct ComplexaDenoiserConfig {
    int nlayers = 14;
    int token_dim = 768;
    int nheads = 12;
    int dim_cond = 256;
    int pair_repr_dim = 256;
    int latent_dim = 8;

    int idx_emb_dim = 256;
    int t_emb_dim = 256;
    int seq_sep_dim = 127;
    int xt_pair_dist_dim = 30;
    float xt_pair_dist_min = 0.1f;
    float xt_pair_dist_max = 3.0f;
    int x_sc_pair_dist_dim = 30;
    float x_sc_pair_dist_min = 0.1f;
    float x_sc_pair_dist_max = 3.0f;

    int init_seq_in_dim = 302;
    int cond_seq_in_dim = 512;
    int pair_init_in_dim = 219;
    int pair_cond_in_dim = 512;
    int concat_seq_in_dim = 505;
    int concat_pair_in_dim = 213;
    bool has_concat = true;
    bool has_concat_pair = true;
};

struct ComplexaDecoderConfig {
    int nlayers = 12;
    int token_dim = 768;
    int nheads = 12;
    int dim_cond = 128;
    int pair_repr_dim = 256;
    int latent_dim = 8;
    int seq_sep_dim = 127;
    int ca_pair_dist_dim = 30;
    float ca_pair_dist_min = 0.1f;
    float ca_pair_dist_max = 3.0f;
    bool abs_coors = false; // False => outputs relative to CA, then + ca_coors_nm
};

struct ModalitySamplerParams {
    std::string schedule_mode = "log";  // log | power | uniform
    float schedule_p = 2.0f;
    std::string gt_mode = "1/t";        // 1/t | tan | 1-t/t
    float gt_p = 1.0f;
    std::string sampling_mode = "sc";   // sc | vf | vf_ss | vf_ss_sc_sn
    float sc_scale_noise = 0.1f;
    float sc_scale_score = 1.0f;
    float t_lim_ode = 0.98f;
    float t_lim_ode_below = 0.02f;
    bool center_every_step = false;
};

struct ComplexaSamplerParams {
    int n_steps = 400;
    int n_samples = 1;
    int batch_chunk = 8;
    bool self_cond = true;
    uint64_t seed = 42;
    ModalitySamplerParams bb_ca;
    ModalitySamplerParams local_latents;

    ComplexaSamplerParams() {
        bb_ca.schedule_mode = "log";
        bb_ca.schedule_p = 2.0f;
        bb_ca.gt_mode = "1/t";
        bb_ca.gt_p = 1.0f;
        bb_ca.sampling_mode = "sc";
        bb_ca.sc_scale_noise = 0.1f;
        bb_ca.sc_scale_score = 1.0f;
        bb_ca.t_lim_ode = 0.98f;
        bb_ca.t_lim_ode_below = 0.02f;

        local_latents.schedule_mode = "power";
        local_latents.schedule_p = 2.0f;
        local_latents.gt_mode = "tan";
        local_latents.gt_p = 1.0f;
        local_latents.sampling_mode = "sc";
        local_latents.sc_scale_noise = 0.1f;
        local_latents.sc_scale_score = 1.0f;
        local_latents.t_lim_ode = 0.98f;
        local_latents.t_lim_ode_below = 0.02f;
    }
};

// Target protein conditioning inputs (all coordinates in NANOMETERS, centered on target!)
struct ComplexaTargetInputs {
    int N_target = 0;                       // 0 for unconditional monomer generation
    std::vector<float> x_target;            // [N_target, 37, 3] in nm (centered!)
    std::vector<uint8_t> target_mask;       // [N_target, 37] (0 or 1)
    std::vector<int32_t> seq_target;        // [N_target] (0..19 OpenFold AA index)
    std::vector<int32_t> target_chains;     // [N_target] (>= 1; binder is chain 0)
    std::vector<int32_t> target_pdb_idx;    // [N_target]
    std::vector<float> target_hotspot_mask; // [N_target] (0.0 or 1.0)
    // Optional precomputed target_concat_feats [N_target, 505] for exact oracle fixture replay
    std::vector<float> precomputed_concat_feats;
    // Original target center in Angstroms (for optional restoring when writing complex PDBs)
    float center_ang[3] = {0.0f, 0.0f, 0.0f};
    std::vector<std::string> orig_chain_names;
};

struct ComplexaDecodeOutput {
    int B = 0;
    int N = 0;
    std::vector<float> coors_nm;      // [B, N, 37, 3] in nm
    std::vector<float> seq_logits;    // [B, N, 20]
    std::vector<int32_t> aatype_max;  // [B, N] (0..19)
    std::vector<std::string> sequences; // [B]
};

struct ComplexaDebugDump {
    std::vector<float> v_ca;          // [B, N_binder, 3]
    std::vector<float> v_latents;     // [B, N_binder, 8]
};

}  // namespace complexa
}  // namespace vprot
