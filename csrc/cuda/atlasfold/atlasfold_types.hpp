#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace vprot {
namespace atlasfold {

// ============================================================================
// Constants & Residue Tables (exact match to atlasfold/common/residue_constants.py)
// ============================================================================

constexpr int kNumRestypes = 21;
constexpr int kNumAtom14 = 14;
constexpr int kRelPosRMax = 32;
constexpr int kRelPosSMax = 2;
constexpr int kSeqRelPosDim = 2 * kRelPosRMax + 2 * kRelPosSMax + 5;  // 73
constexpr int kAtomRelPosMaxR = 4;
constexpr int kAtomWindowSize = 4;  // Lq = 4 residues = 56 atoms, Lk = 12 residues = 168 atoms
constexpr int kAtomRelPosDim = 2 * kAtomRelPosMaxR + 2 + 4;  // 14
constexpr float kSigmaData = 16.0f;

// AtlasLM alphabet (ESM-3 / ESM-C vocabulary)
constexpr int32_t kLmBosIdx = 0;
constexpr int32_t kLmPadIdx = 1;
constexpr int32_t kLmEosIdx = 2;
constexpr int32_t kLmUnkIdx = 3;
constexpr int32_t kLmMaskIdx = 32;

inline int32_t aa_to_restype_idx(char c) {
    // restypes = ["A","R","N","D","C","Q","E","G","H","I","L","K","M","F","P","S","T","W","Y","V","X"]
    switch (static_cast<char>(std::toupper(static_cast<unsigned char>(c)))) {
        case 'A': return 0;
        case 'R': return 1;
        case 'N': return 2;
        case 'D': return 3;
        case 'C': return 4;
        case 'Q': return 5;
        case 'E': return 6;
        case 'G': return 7;
        case 'H': return 8;
        case 'I': return 9;
        case 'L': return 10;
        case 'K': return 11;
        case 'M': return 12;
        case 'F': return 13;
        case 'P': return 14;
        case 'S': return 15;
        case 'T': return 16;
        case 'W': return 17;
        case 'Y': return 18;
        case 'V': return 19;
        default:  return 20;  // X
    }
}

inline char restype_idx_to_aa1(int idx) {
    static constexpr char kAA1[21] = {
        'A', 'R', 'N', 'D', 'C', 'Q', 'E', 'G', 'H', 'I',
        'L', 'K', 'M', 'F', 'P', 'S', 'T', 'W', 'Y', 'V', 'X'
    };
    return (idx >= 0 && idx < 21) ? kAA1[idx] : 'X';
}

inline const char* restype_idx_to_aa3(int idx) {
    static constexpr const char* kAA3[21] = {
        "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
        "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "UNK"
    };
    return (idx >= 0 && idx < 21) ? kAA3[idx] : "UNK";
}

inline int32_t aa_to_lm_idx(char c) {
    // VOCAB = ["<cls>","<pad>","<eos>","<unk>",
    //          'L','A','G','V','S','E','R','T','I','D','P','K','Q','N','F','Y','M','H','W','C',
    //          'X','B','U','Z','O','.','-','|', "<mask>"]
    switch (static_cast<char>(std::toupper(static_cast<unsigned char>(c)))) {
        case 'L': return 4;
        case 'A': return 5;
        case 'G': return 6;
        case 'V': return 7;
        case 'S': return 8;
        case 'E': return 9;
        case 'R': return 10;
        case 'T': return 11;
        case 'I': return 12;
        case 'D': return 13;
        case 'P': return 14;
        case 'K': return 15;
        case 'Q': return 16;
        case 'N': return 17;
        case 'F': return 18;
        case 'Y': return 19;
        case 'M': return 20;
        case 'H': return 21;
        case 'W': return 22;
        case 'C': return 23;
        case 'X': return 24;
        default:  return 24;  // X (sanitized sequence only has restypes + X)
    }
}

inline bool is_lm_aa_idx(int32_t tok) {
    return tok >= 4 && tok <= 31;
}

inline int restype_num_atoms(int aa_idx) {
    static constexpr int kNumAtoms[21] = {
        5,  // ALA
        11, // ARG
        8,  // ASN
        8,  // ASP
        6,  // CYS
        9,  // GLN
        9,  // GLU
        4,  // GLY
        10, // HIS
        8,  // ILE
        8,  // LEU
        9,  // LYS
        8,  // MET
        11, // PHE
        7,  // PRO
        6,  // SER
        7,  // THR
        14, // TRP
        12, // TYR
        7,  // VAL
        5   // UNK
    };
    return (aa_idx >= 0 && aa_idx < 21) ? kNumAtoms[aa_idx] : 5;
}

inline const char* restype_atom14_name(int aa_idx, int atom_i) {
    static constexpr const char* kAtomNames[21][14] = {
        {"N", "CA", "C", "O", "CB", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr},                                  // ALA
        {"N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2", nullptr, nullptr, nullptr},                                                 // ARG
        {"N", "CA", "C", "O", "CB", "CG", "OD1", "ND2", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr},                                        // ASN
        {"N", "CA", "C", "O", "CB", "CG", "OD1", "OD2", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr},                                        // ASP
        {"N", "CA", "C", "O", "CB", "SG", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr},                                    // CYS
        {"N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "NE2", nullptr, nullptr, nullptr, nullptr, nullptr},                                           // GLN
        {"N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2", nullptr, nullptr, nullptr, nullptr, nullptr},                                           // GLU
        {"N", "CA", "C", "O", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr},                              // GLY
        {"N", "CA", "C", "O", "CB", "CG", "ND1", "CD2", "CE1", "NE2", nullptr, nullptr, nullptr, nullptr},                                            // HIS
        {"N", "CA", "C", "O", "CB", "CG1", "CG2", "CD1", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr},                                       // ILE
        {"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr},                                        // LEU
        {"N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ", nullptr, nullptr, nullptr, nullptr, nullptr},                                             // LYS
        {"N", "CA", "C", "O", "CB", "CG", "SD", "CE", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr},                                          // MET
        {"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", nullptr, nullptr, nullptr},                                               // PHE
        {"N", "CA", "C", "O", "CB", "CG", "CD", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr},                                       // PRO
        {"N", "CA", "C", "O", "CB", "OG", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr},                                    // SER
        {"N", "CA", "C", "O", "CB", "OG1", "CG2", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr},                                      // THR
        {"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"},                                                    // TRP
        {"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH", nullptr, nullptr},                                                  // TYR
        {"N", "CA", "C", "O", "CB", "CG1", "CG2", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr},                                      // VAL
        {"N", "CA", "C", "O", "CB", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr},                                  // UNK
    };
    if (aa_idx < 0 || aa_idx >= 21 || atom_i < 0 || atom_i >= 14) return nullptr;
    return kAtomNames[aa_idx][atom_i];
}

// ============================================================================
// Model Configs
// ============================================================================

struct AtlasLMConfig {
    int d_model = 2304;
    int n_layers = 48;
    int n_heads = 36;
    int d_head = 64;
    int ffn_dim = 6144;
    int vocab_size = 64;
    bool scale_residue = true;
    float rope_base = 10000.0f;
    float ln_eps = 1e-5f;
};

struct AtlasFoldConfig {
    bool is_multimer = false;
    int channel_s = 384;
    int channel_z = 128;
    int channel_lm = 768;
    int lm_blocks = 4;
    int main_blocks = 48;
    int pair_only_blocks = 36;
    int diff_blocks = 12;
    int atom_blocks = 3;
    int conf_blocks = 2;  // 2 for monomer (single_stack & pair_stack), 4 for multimer (shared stack)
    bool has_template = false;
    bool has_pde = false;
    int tmpl_blocks = 2;
    int channel_tmpl = 64;
    int channel_a = 768;
    int channel_atom = 96;
    int dim_fourier = 256;
    int num_heads_lm = 16;
    int num_heads_main = 16;
    int num_heads_tri = 4;
    int num_heads_diff = 16;
    int num_heads_atom = 2;
    int num_distogram_bins = 64;
    int num_plddt_bins = 50;
    int num_pae_bins = 64;
    int num_pde_bins = 64;
    float max_pae_error = 32.0f;
    float max_pde_error = 32.0f;
    float ln_eps = 1e-5f;
};

// ============================================================================
// Inputs, Features & Outputs
// ============================================================================

struct ChainInput {
    std::string name;      // chain label e.g. "A"
    std::string sequence;  // 1-letter AA sequence
    int entity_id = 0;     // 0 = auto-assign by identical sequence
    int asym_id = 0;       // 0 = auto-assign 1..C
    int sym_id = 0;        // 0 = auto-assign within entity
};

struct TemplateFeaturesHost {
    int T = 0;
    int L_pad = 0;
    std::vector<float> template_mask;        // [T] (0 or 1)
    std::vector<float> aatype;               // [T, L_pad, 21]
    std::vector<float> pseudo_beta;          // [T, L_pad, 3]
    std::vector<float> pseudo_beta_mask;     // [T, L_pad] (0 or 1)
    std::vector<float> backbone_coords;      // [T, L_pad, 3, 3] (N, CA, C)
    std::vector<float> backbone_frame_mask;  // [T, L_pad] (0 or 1)
};

struct AtlasFoldFeatures {
    int L_unpad = 0;
    int L_pad = 0;
    int lm_S = 0;
    std::vector<ChainInput> chains;

    std::vector<int32_t> aatype_int;       // [L_pad]
    std::vector<float> aatype_onehot;      // [L_pad, 21]
    std::vector<float> seq_mask;           // [L_pad] (0.0 or 1.0)
    std::vector<float> atom14_mask;        // [L_pad, 14] (0.0 or 1.0)
    std::vector<int32_t> pseudo_beta_idx;  // [L_pad] (1 for G, 4 otherwise, 0 for pad)
    std::vector<int32_t> res_idx;          // [L_pad] (1..L_c per chain, 0 for pad)
    std::vector<int32_t> asym_id;          // [L_pad] (1..C, 0 for pad)
    std::vector<int32_t> entity_id;        // [L_pad] (1..E, 0 for pad)
    std::vector<int32_t> sym_id;           // [L_pad] (1..S, 0 for pad)

    std::vector<int32_t> lm_input_ids;     // [lm_S]
    std::vector<int32_t> lm_pos_id;        // [lm_S]
    std::vector<int32_t> lm_seq_id;        // [lm_S]
    std::vector<int32_t> seq_tok_idx;      // [L_pad]

    std::vector<float> seq_rel_pos;        // [L_pad, L_pad, 73]
    TemplateFeaturesHost templates;        // optional (T=0 if none)
};

struct SamplingParams {
    int num_recycles = -1;       // <0 => model default (4 monomer, 10 multimer)
    int num_steps = -1;          // <0 => model default (20/30/100 monomer, 200 multimer)
    int num_samples = 1;
    uint64_t seed = 42;
    float mlm_prob = 0.15f;      // 0.0 for deterministic trunk
    float sigma_min = 0.0004f;
    float sigma_max = 160.0f;
    float rho = 7.0f;
    float gamma_0 = 0.8f;
    float gamma_min = 1.0f;
    float noise_scale = 1.003f;
    float step_scale = 1.5f;
    int chunk_size = 5;
};

struct FoldResult {
    int L = 0;          // unpadded residue length
    int N = 0;          // num_samples
    bool is_multimer = false;
    std::vector<ChainInput> chains;

    std::vector<float> coords;          // [N, L, 14, 3]
    std::vector<float> plddt;           // [N, L] (in [0, 1])
    std::vector<float> pae;             // [N, L, L]
    std::vector<float> pde;             // [N, L, L] (empty for monomer)
    std::vector<float> ptm;             // [N]
    std::vector<float> iptm;            // [N]
    std::vector<float> mean_plddt;      // [N]
    std::vector<float> ranking_score;   // [N] (0.8*iptm + 0.2*ptm for multimer, ptm for monomer)

    double lm_ms = 0.0;
    double trunk_ms = 0.0;
    double diffusion_ms = 0.0;
    double confidence_ms = 0.0;
    double total_ms = 0.0;
};

// ============================================================================
// Featurization (100% match to atlasfold/common/featurize.py & rel_pos_encoding.py)
// ============================================================================

inline std::string default_chain_name(int idx) {
    std::string out;
    int n = idx;
    while (true) {
        out.insert(out.begin(), static_cast<char>('A' + (n % 26)));
        n /= 26;
        if (n == 0) break;
    }
    return out;
}

inline std::vector<ChainInput> parse_sequence_spec(const std::string& spec) {
    std::vector<ChainInput> chains;
    size_t start = 0;
    int cid = 0;
    while (start <= spec.size()) {
        size_t pos = spec.find(':', start);
        std::string part = (pos == std::string::npos) ? spec.substr(start) : spec.substr(start, pos - start);
        std::string cleaned;
        cleaned.reserve(part.size());
        for (char c : part) {
            if (!std::isspace(static_cast<unsigned char>(c))) {
                char u = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
                int r = aa_to_restype_idx(u);
                cleaned.push_back(restype_idx_to_aa1(r));
            }
        }
        if (!cleaned.empty()) {
            ChainInput ci;
            ci.name = default_chain_name(cid++);
            ci.sequence = std::move(cleaned);
            chains.push_back(std::move(ci));
        }
        if (pos == std::string::npos) break;
        start = pos + 1;
    }
    if (chains.empty()) {
        throw std::runtime_error("Empty sequence specification");
    }
    // Auto-assign entity_id, asym_id, sym_id identically to ProteinMultimer.__post_init__
    std::unordered_map<std::string, int> seq_to_eid;
    std::unordered_map<std::string, int> seq_to_sym;
    int next_eid = 1;
    for (size_t i = 0; i < chains.size(); ++i) {
        auto& c = chains[i];
        auto it = seq_to_eid.find(c.sequence);
        if (it == seq_to_eid.end()) {
            seq_to_eid[c.sequence] = next_eid++;
        }
        c.entity_id = seq_to_eid[c.sequence];
        c.asym_id = static_cast<int>(i) + 1;
        c.sym_id = ++seq_to_sym[c.sequence];
    }
    return chains;
}

inline AtlasFoldFeatures featurize_chains(const std::vector<ChainInput>& input_chains,
                                          int pad_multiple = 4,
                                          int force_L_pad = 0) {
    if (input_chains.empty()) {
        throw std::runtime_error("featurize_chains requires at least one chain");
    }
    AtlasFoldFeatures f;
    f.chains = input_chains;

    // Auto-fill entity_id / asym_id / sym_id if unset
    std::unordered_map<std::string, int> seq_to_eid;
    std::unordered_map<std::string, int> seq_to_sym;
    int next_eid = 1;
    for (size_t i = 0; i < f.chains.size(); ++i) {
        auto& c = f.chains[i];
        if (c.name.empty()) c.name = default_chain_name(static_cast<int>(i));
        for (char& ch : c.sequence) {
            ch = restype_idx_to_aa1(aa_to_restype_idx(ch));
        }
        if (c.entity_id <= 0) {
            auto it = seq_to_eid.find(c.sequence);
            if (it == seq_to_eid.end()) seq_to_eid[c.sequence] = next_eid++;
            c.entity_id = seq_to_eid[c.sequence];
        }
        if (c.asym_id <= 0) c.asym_id = static_cast<int>(i) + 1;
        if (c.sym_id <= 0) c.sym_id = ++seq_to_sym[c.sequence];
    }

    int L_total = 0;
    int S_total = 0;
    for (const auto& c : f.chains) {
        L_total += static_cast<int>(c.sequence.size());
        S_total += static_cast<int>(c.sequence.size()) + 2;
    }
    if (L_total == 0) {
        throw std::runtime_error("Total sequence length is zero");
    }
    if (pad_multiple < 4 || (pad_multiple % 4) != 0) pad_multiple = 4;

    f.L_unpad = L_total;
    f.L_pad = ((L_total + pad_multiple - 1) / pad_multiple) * pad_multiple;
    if (force_L_pad > f.L_pad) {
        if ((force_L_pad % 4) != 0) {
            throw std::runtime_error("force_L_pad must be a multiple of 4");
        }
        f.L_pad = force_L_pad;
    }
    f.lm_S = ((S_total + pad_multiple - 1) / pad_multiple) * pad_multiple;

    // Allocate zero-padded arrays (exact match to featurize.py constant_values=0)
    f.aatype_int.assign(f.L_pad, 0);
    f.aatype_onehot.assign(static_cast<size_t>(f.L_pad) * kNumRestypes, 0.0f);
    f.seq_mask.assign(f.L_pad, 0.0f);
    f.atom14_mask.assign(static_cast<size_t>(f.L_pad) * kNumAtom14, 0.0f);
    f.pseudo_beta_idx.assign(f.L_pad, 0);
    f.res_idx.assign(f.L_pad, 0);
    f.asym_id.assign(f.L_pad, 0);
    f.entity_id.assign(f.L_pad, 0);
    f.sym_id.assign(f.L_pad, 0);
    f.seq_tok_idx.assign(f.L_pad, 0);

    f.lm_input_ids.assign(f.lm_S, 0);
    f.lm_pos_id.assign(f.lm_S, 0);
    f.lm_seq_id.assign(f.lm_S, 0);

    int res_cursor = 0;
    int lm_cursor = 0;
    for (const auto& c : f.chains) {
        int lc = static_cast<int>(c.sequence.size());
        // BOS token
        f.lm_input_ids[lm_cursor] = kLmBosIdx;
        f.lm_pos_id[lm_cursor] = 0;
        f.lm_seq_id[lm_cursor] = c.asym_id;

        for (int i = 0; i < lc; ++i) {
            char aa = c.sequence[i];
            int r_idx = aa_to_restype_idx(aa);
            int g = res_cursor + i;
            f.aatype_int[g] = r_idx;
            f.aatype_onehot[static_cast<size_t>(g) * kNumRestypes + r_idx] = 1.0f;
            f.seq_mask[g] = 1.0f;
            int nat = restype_num_atoms(r_idx);
            for (int a = 0; a < nat; ++a) {
                f.atom14_mask[static_cast<size_t>(g) * kNumAtom14 + a] = 1.0f;
            }
            f.pseudo_beta_idx[g] = (r_idx == 7) ? 1 : 4;  // GLY -> CA(1), others -> CB(4)
            f.res_idx[g] = i + 1;
            f.asym_id[g] = c.asym_id;
            f.entity_id[g] = c.entity_id;
            f.sym_id[g] = c.sym_id;
            f.seq_tok_idx[g] = lm_cursor + 1 + i;

            f.lm_input_ids[lm_cursor + 1 + i] = aa_to_lm_idx(aa);
            f.lm_pos_id[lm_cursor + 1 + i] = i + 1;
            f.lm_seq_id[lm_cursor + 1 + i] = c.asym_id;
        }

        // EOS token
        f.lm_input_ids[lm_cursor + 1 + lc] = kLmEosIdx;
        f.lm_pos_id[lm_cursor + 1 + lc] = lc + 1;
        f.lm_seq_id[lm_cursor + 1 + lc] = c.asym_id;

        res_cursor += lc;
        lm_cursor += lc + 2;
    }

    // Compute RelativePositionEncoding [L_pad, L_pad, 73] (exact match to rel_pos_encoding.py)
    f.seq_rel_pos.assign(static_cast<size_t>(f.L_pad) * f.L_pad * kSeqRelPosDim, 0.0f);
    for (int i = 0; i < f.L_pad; ++i) {
        for (int j = 0; j < f.L_pad; ++j) {
            float* out = f.seq_rel_pos.data() +
                         (static_cast<size_t>(i) * f.L_pad + j) * kSeqRelPosDim;
            bool same_chain = (f.asym_id[i] == f.asym_id[j]);
            int rel_pos = f.res_idx[i] - f.res_idx[j] + kRelPosRMax;
            if (rel_pos < 0) rel_pos = 0;
            if (rel_pos > 2 * kRelPosRMax) rel_pos = 2 * kRelPosRMax;
            int rp_bin = same_chain ? rel_pos : (2 * kRelPosRMax + 1);
            out[rp_bin] = 1.0f;

            bool same_entity = (f.entity_id[i] == f.entity_id[j]);
            out[2 * kRelPosRMax + 2] = same_entity ? 1.0f : 0.0f;

            int rel_chain = f.sym_id[i] - f.sym_id[j] + kRelPosSMax;
            if (rel_chain < 0) rel_chain = 0;
            if (rel_chain > 2 * kRelPosSMax) rel_chain = 2 * kRelPosSMax;
            int rc_bin = same_entity ? rel_chain : (2 * kRelPosSMax + 1);
            out[2 * kRelPosRMax + 3 + rc_bin] = 1.0f;
        }
    }

    return f;
}

// ============================================================================
// Structure Writers (PDB & mmCIF)
// ============================================================================

inline std::string write_pdb_string(const FoldResult& res, int sample_idx,
                                    const std::string& title = "ATLASFOLD PREDICTION") {
    if (sample_idx < 0 || sample_idx >= res.N) {
        throw std::out_of_range("write_pdb_string: sample_idx out of range");
    }
    std::ostringstream oss;
    oss << "HEADER    " << title << "\n";
    int atom_serial = 1;
    int res_global = 0;
    const float* coords_s = res.coords.data() + static_cast<size_t>(sample_idx) * res.L * 14 * 3;
    const float* plddt_s = res.plddt.data() + static_cast<size_t>(sample_idx) * res.L;

    for (const auto& chain : res.chains) {
        char ch_id = chain.name.empty() ? 'A' : chain.name[0];
        int lc = static_cast<int>(chain.sequence.size());
        for (int i = 0; i < lc; ++i) {
            int g = res_global + i;
            int aa = aa_to_restype_idx(chain.sequence[i]);
            const char* res3 = restype_idx_to_aa3(aa);
            int nat = restype_num_atoms(aa);
            float bfac = plddt_s[g] * 100.0f;
            for (int a = 0; a < nat; ++a) {
                const char* aname = restype_atom14_name(aa, a);
                if (!aname) continue;
                const float* xyz = coords_s + (static_cast<size_t>(g) * 14 + a) * 3;
                char line[128];
                std::string aname_fmt = (std::strlen(aname) < 4) ? (std::string(" ") + aname) : std::string(aname);
                while (aname_fmt.size() < 4) aname_fmt.push_back(' ');
                char elem = aname[0];
                std::snprintf(
                    line, sizeof(line),
                    "ATOM  %5d %4s %3s %c%4d    %8.3f%8.3f%8.3f  1.00%6.2f          %2c\n",
                    atom_serial % 100000, aname_fmt.c_str(), res3, ch_id, (i + 1) % 10000,
                    xyz[0], xyz[1], xyz[2], bfac, elem);
                oss << line;
                ++atom_serial;
            }
        }
        oss << "TER\n";
        res_global += lc;
    }
    oss << "END\n";
    return oss.str();
}

inline std::string write_mmcif_string(const FoldResult& res, int sample_idx,
                                      const std::string& entry_id = "atlasfold_pred") {
    if (sample_idx < 0 || sample_idx >= res.N) {
        throw std::out_of_range("write_mmcif_string: sample_idx out of range");
    }
    std::ostringstream oss;
    oss << "data_" << entry_id << "\n#\n";
    oss << "_entry.id " << entry_id << "\n#\n";
    oss << "loop_\n"
           "_atom_site.group_PDB\n"
           "_atom_site.id\n"
           "_atom_site.type_symbol\n"
           "_atom_site.label_atom_id\n"
           "_atom_site.label_alt_id\n"
           "_atom_site.label_comp_id\n"
           "_atom_site.label_asym_id\n"
           "_atom_site.label_entity_id\n"
           "_atom_site.label_seq_id\n"
           "_atom_site.pdbx_PDB_ins_code\n"
           "_atom_site.Cartn_x\n"
           "_atom_site.Cartn_y\n"
           "_atom_site.Cartn_z\n"
           "_atom_site.occupancy\n"
           "_atom_site.B_iso_or_equiv\n"
           "_atom_site.auth_seq_id\n"
           "_atom_site.auth_comp_id\n"
           "_atom_site.auth_asym_id\n"
           "_atom_site.auth_atom_id\n"
           "_atom_site.pdbx_PDB_model_num\n";

    int atom_serial = 1;
    int res_global = 0;
    const float* coords_s = res.coords.data() + static_cast<size_t>(sample_idx) * res.L * 14 * 3;
    const float* plddt_s = res.plddt.data() + static_cast<size_t>(sample_idx) * res.L;

    for (size_t ci = 0; ci < res.chains.size(); ++ci) {
        const auto& chain = res.chains[ci];
        std::string label_asym = default_chain_name(static_cast<int>(ci));
        std::string auth_asym = chain.name.empty() ? label_asym : chain.name;
        int eid = chain.entity_id > 0 ? chain.entity_id : 1;
        int lc = static_cast<int>(chain.sequence.size());
        for (int i = 0; i < lc; ++i) {
            int g = res_global + i;
            int aa = aa_to_restype_idx(chain.sequence[i]);
            const char* res3 = restype_idx_to_aa3(aa);
            int nat = restype_num_atoms(aa);
            float bfac = plddt_s[g] * 100.0f;
            for (int a = 0; a < nat; ++a) {
                const char* aname = restype_atom14_name(aa, a);
                if (!aname) continue;
                const float* xyz = coords_s + (static_cast<size_t>(g) * 14 + a) * 3;
                char line[256];
                std::snprintf(
                    line, sizeof(line),
                    "ATOM %d %c %s . %s %s %d %d ? %.3f %.3f %.3f 1.00 %.2f %d %s %s %s 1\n",
                    atom_serial, aname[0], aname, res3, label_asym.c_str(), eid, i + 1,
                    xyz[0], xyz[1], xyz[2], bfac, i + 1, res3, auth_asym.c_str(), aname);
                oss << line;
                ++atom_serial;
            }
        }
        res_global += lc;
    }
    oss << "#\n";
    return oss.str();
}

}  // namespace atlasfold
}  // namespace vprot
