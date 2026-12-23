#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace vprot {
namespace pxdesign {

struct PxDesignConfig {
    int c_s = 384;
    int c_z = 128;
    int c_s_inputs = 449;
    int c_atom = 128;
    int c_atompair = 16;
    int c_token_emb = 384;
    int c_token_diff = 768;
    int c_noise = 256;

    int emb_atom_blocks = 3;
    int emb_atom_heads = 4;

    int diff_atom_enc_blocks = 4;
    int diff_atom_enc_heads = 4;

    int diff_tok_blocks = 16;
    int diff_tok_heads = 16;

    int diff_atom_dec_blocks = 4;
    int diff_atom_dec_heads = 4;

    int n_queries = 32;
    int n_keys = 128;
    int r_max = 32;
    int s_max = 2;
    int relpe_in_dim = 139;      // 2*(r_max+1) + 2*(r_max+1) + 1 + 2*(s_max+1)
    int emb_in_map_dim = 430;    // 384 + 36 + 1 + 1 + 4 + 4
    int cond_templ_bins = 65;    // 64 + 1
    float sigma_data = 16.0f;
};

struct PxDesignSamplerParams {
    int n_step = 400;
    int n_sample = 1;
    int batch_chunk = 8;         // max concurrent samples per GPU diffusion batch
    float s_max = 160.0f;
    float s_min = 4e-4f;
    float rho = 7.0f;
    float sigma_data = 16.0f;
    float gamma0 = 1.0f;
    float gamma_min = 0.01f;
    float noise_scale_lambda = 1.003f;
    std::string eta_type = "piecewise_65";  // const | linear | poly | cos | piecewise | piecewise_65 | piecewise_70
    float eta_min = 1.0f;
    float eta_max = 2.5f;
    bool centre_augment = true;
    uint64_t seed = 42;
};

struct PxDesignAtomMeta {
    std::string chain_id = "A";
    int32_t res_id = 1;
    std::string res_name = "GLY";
    std::string atom_name = "CA";
    std::string element = "C";
    bool is_designed = false;
};

struct PxDesignHostInputs {
    int N_atom = 0;   // unpadded true atom count (engine internally pads windows to ceil(N_atom/32)*32)
    int N_token = 0;

    // Atom-level features
    std::vector<float> ref_pos;              // [N_atom, 3]
    std::vector<float> ref_charge;           // [N_atom]
    std::vector<float> ref_mask;             // [N_atom]
    std::vector<float> ref_element;          // [N_atom, 128]
    std::vector<float> ref_atom_name_chars;  // [N_atom, 256]
    std::vector<int32_t> ref_space_uid;      // [N_atom]
    std::vector<int32_t> atom_to_token_idx;  // [N_atom]

    // Token-level features
    std::vector<float> restype;              // [N_token, 36]
    std::vector<float> plddt;                // [N_token]
    std::vector<float> hotspot;              // [N_token]
    std::vector<float> add_feat1;            // [N_token, 4] (defaults to [1,0,0,0])
    std::vector<float> add_feat2;            // [N_token, 4] (defaults to [1,0,0,0])
    std::vector<int32_t> asym_id;            // [N_token]
    std::vector<int32_t> residue_index;      // [N_token]
    std::vector<int32_t> entity_id;          // [N_token]
    std::vector<int32_t> sym_id;             // [N_token]
    std::vector<int32_t> token_index;        // [N_token]

    // Pairwise conditioning features
    std::vector<int32_t> conditional_templ;       // [N_token, N_token] (0..63)
    std::vector<int32_t> conditional_templ_mask;  // [N_token, N_token] (0 or 1)

    // Optional atom metadata for PDB writing
    std::vector<PxDesignAtomMeta> atom_meta;
};

struct PxDesignDebugDump {
    std::vector<float> s_inputs;   // [N_token, 449]
    std::vector<float> z_trunk;    // [N_token, N_token, 128]
    std::vector<float> pair_z;     // [N_token, N_token, 128]
    std::vector<float> x_denoised; // [B_samp, N_atom, 3]
};

}  // namespace pxdesign
}  // namespace vprot
