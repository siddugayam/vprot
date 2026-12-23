#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "serve_ipc.hpp"

namespace vprot {
namespace rfd3 {

// ============================================================================
// RFdiffusion3 Architecture Constants (verified from rfd3_latest.ckpt)
// ============================================================================
constexpr int kCs = 384;
constexpr int kCz = 128;
constexpr int kCToken = 768;
constexpr int kCAtom = 128;
constexpr int kCAtomPair = 16;
constexpr int kCTEmbed = 256;
constexpr int kRMax = 32;
constexpr int kSMax = 2;
constexpr int kNumTokPosBins = 2 * kRMax + 3;  // 67
constexpr int kRpeInDim = 2 * kNumTokPosBins + (2 * kSMax + 2) + 1;  // 141
constexpr int kDistoBins = 65;
constexpr int kRestypeDim = 32;
constexpr int kAtom1dDim = 398;
constexpr int kToken1dDim = 37;
constexpr int kEncoderBlocks = 3;
constexpr int kTransformerBlocks = 18;
constexpr int kDecoderBlocks = 3;
constexpr int kUpcastNSplit = 3;
constexpr int kInitPairformerBlocks = 2;
constexpr int kDiffPairformerBlocks = 2;
constexpr int kAtomAttnKeys = 128;
constexpr int kAtomSeqNeigh = 2;
constexpr int kTokenAttnKeys = 128;
constexpr int kTokenSeqNeigh = 32;
constexpr float kSigmaData = 16.0f;
constexpr float kRmsNormEps = 1.1920928955078125e-7f;  // FLT_EPSILON == torch.nn.RMSNorm default fp32 eps

// AF3 32-class residue alphabet (indices 0..19 standard AAs, 20 UNK, 21..24 RNA, 25 X, 26..29 DNA, 30 DX, 31 <G>)
inline const char* af3_resname3(int idx) {
    static const char* kNames[32] = {
        "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
        "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
        "UNK", "A",   "G",   "C",   "U",   "N",   "DA",  "DG",  "DC",  "DT",
        "DN",  "GAP"
    };
    if (idx < 0 || idx >= 32) return "UNK";
    return kNames[idx];
}

inline char af3_resname1(int idx) {
    static const char kOne[33] = "ARNDCQEGHILKMFPSTWYVXAGCUNAGTCN-";
    if (idx < 0 || idx >= 32) return 'X';
    return kOne[idx];
}

inline int resname3_to_af3(const std::string& raw) {
    std::string s;
    for (char c : raw) {
        if (!std::isspace(static_cast<unsigned char>(c))) {
            s.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
        }
    }
    static const std::map<std::string, int> kMap = {
        {"ALA", 0}, {"ARG", 1}, {"ASN", 2}, {"ASP", 3}, {"CYS", 4},
        {"GLN", 5}, {"GLU", 6}, {"GLY", 7}, {"HIS", 8}, {"ILE", 9},
        {"LEU", 10}, {"LYS", 11}, {"MET", 12}, {"PHE", 13}, {"PRO", 14},
        {"SER", 15}, {"THR", 16}, {"TRP", 17}, {"TYR", 18}, {"VAL", 19},
        {"UNK", 20}, {"MSE", 12}, {"HID", 8}, {"HIE", 8}, {"HIP", 8},
        {"A", 21}, {"G", 22}, {"C", 23}, {"U", 24}, {"DA", 26}, {"DG", 27},
        {"DC", 28}, {"DT", 29}
    };
    auto it = kMap.find(s);
    return (it == kMap.end()) ? 20 : it->second;
}

inline int element_to_atomic_number(const std::string& raw) {
    std::string s;
    for (char c : raw) {
        if (!std::isspace(static_cast<unsigned char>(c))) {
            s.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
        }
    }
    if (s == "H") return 1;
    if (s == "C") return 6;
    if (s == "N") return 7;
    if (s == "O") return 8;
    if (s == "F") return 9;
    if (s == "NA") return 11;
    if (s == "MG") return 12;
    if (s == "P") return 15;
    if (s == "S") return 16;
    if (s == "CL") return 17;
    if (s == "K") return 19;
    if (s == "CA") return 20;
    if (s == "MN") return 25;
    if (s == "FE") return 26;
    if (s == "CO") return 27;
    if (s == "NI") return 28;
    if (s == "CU") return 29;
    if (s == "ZN") return 30;
    if (s == "SE") return 34;
    if (s == "BR") return 35;
    if (s == "I") return 53;
    return 6;  // default carbon
}

// Atom14 canonical heavy atom names for standard amino acids (matched to AF3/AtomWorks)
inline const std::vector<std::string>& std_aa_atom14_names(int aa_idx) {
    static const std::vector<std::vector<std::string>> kTable = {
        {"N", "CA", "C", "O", "CB"},                                                                   // 0 ALA
        {"N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"},                             // 1 ARG
        {"N", "CA", "C", "O", "CB", "CG", "OD1", "ND2"},                                               // 2 ASN
        {"N", "CA", "C", "O", "CB", "CG", "OD1", "OD2"},                                               // 3 ASP
        {"N", "CA", "C", "O", "CB", "SG"},                                                             // 4 CYS
        {"N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "NE2"},                                         // 5 GLN
        {"N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2"},                                         // 6 GLU
        {"N", "CA", "C", "O"},                                                                         // 7 GLY
        {"N", "CA", "C", "O", "CB", "CG", "ND1", "CD2", "CE1", "NE2"},                                 // 8 HIS
        {"N", "CA", "C", "O", "CB", "CG1", "CG2", "CD1"},                                              // 9 ILE
        {"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2"},                                               // 10 LEU
        {"N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ"},                                           // 11 LYS
        {"N", "CA", "C", "O", "CB", "CG", "SD", "CE"},                                                 // 12 MET
        {"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"},                           // 13 PHE
        {"N", "CA", "C", "O", "CB", "CG", "CD"},                                                       // 14 PRO
        {"N", "CA", "C", "O", "CB", "OG"},                                                             // 15 SER
        {"N", "CA", "C", "O", "CB", "OG1", "CG2"},                                                     // 16 THR
        {"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"},     // 17 TRP
        {"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"},                     // 18 TYR
        {"N", "CA", "C", "O", "CB", "CG1", "CG2"},                                                     // 19 VAL
        {"N", "CA", "C", "O", "CB", "CG", "CD", "CE", "CZ", "O1", "O2", "N1", "N2", "S1"},             // 20 UNK (14 virtual slots)
    };
    if (aa_idx < 0 || aa_idx > 20) return kTable[20];
    return kTable[aa_idx];
}

// ============================================================================
// Runtime Configuration & Sampler Hyperparameters
// ============================================================================
struct Rfd3RuntimeConfig {
    bool exact_fp32 = false;      // false = default --fast (BF16 TC), true = --exact (strict FP32 pedantic)
    bool use_cuda_graphs = true;  // CUDA Graph capture/replay for diffusion step
};

struct Rfd3SamplerConfig {
    int num_timesteps = 100;      // Matches rfd3_latest.ckpt train_cfg (override via --steps 200)
    int n_recycle = 2;            // Matches rfd3_latest.ckpt n_recycle=2
    int n_designs = 1;            // Diffusion batch size D
    uint64_t seed = 42;
    float min_t = 0.0f;
    float max_t = 1.0f;
    float sigma_data = 16.0f;
    float s_min = 4e-4f;
    float s_max = 160.0f;
    float p = 7.0f;
    float gamma_0 = 0.8f;         // train_cfg default 0.8 (or 0.6 in edm.yaml)
    float gamma_min = 1.0f;
    float noise_scale = 1.003f;
    float step_scale = 1.5f;
    bool use_cfg = false;
    float cfg_scale = 1.5f;
    float cfg_t_max = -1.0f;      // < 0 means None (apply CFG at all steps)
    bool use_symmetry = false;
    float sym_step_frac = 0.9f;
    bool partial_diffusion = false;
    float partial_t = -1.0f;
};

// ============================================================================
// Symmetry Metadata (Point Groups C_n / D_n / arbitrary transforms)
// ============================================================================
struct Rfd3SymmetryData {
    bool active = false;
    std::string sym_id;
    int num_transforms = 0;
    std::vector<float> transforms_R;  // [num_transforms, 9] row-major 3x3 (applied as x @ R + t)
    std::vector<float> transforms_t;  // [num_transforms, 3]
    std::vector<int32_t> sym_entity_id;     // [L] (-1 = FIXED_ENTITY_ID)
    std::vector<int32_t> sym_transform_id;  // [L] (-1 = FIXED_TRANSFORM_ID)
    std::vector<uint8_t> is_sym_asu;        // [L]
};

// ============================================================================
// Complete RFD3 Featurized Input Representation (Host-side)
// ============================================================================
struct Rfd3Features {
    int I = 0;  // Number of tokens
    int L = 0;  // Number of atoms

    // Token-level 1D features (sum = 37)
    // Order matches rfd3_latest.ckpt: ref_motif_token_type(3), restype(32), ref_plddt(1), is_non_loopy(1)
    std::vector<float> ref_motif_token_type;                 // [I, 3]
    std::vector<float> restype;                              // [I, 32]
    std::vector<float> ref_plddt;                            // [I]
    std::vector<float> is_non_loopy;                         // [I]

    // Token-level index / RPE / pair features
    std::vector<int32_t> asym_id;                            // [I]
    std::vector<int32_t> entity_id;                          // [I]
    std::vector<int32_t> residue_index;                      // [I]
    std::vector<int32_t> token_index;                        // [I]
    std::vector<int32_t> sym_id;                             // [I]
    std::vector<int32_t> cyclic_asym_ids;                    // [0 or 1]
    std::vector<uint8_t> unindexing_pair_mask;               // [I, I]
    std::vector<float> token_bonds;                          // [I, I]
    std::vector<uint8_t> is_motif_token_with_fully_fixed_coord;  // [I]
    std::vector<uint8_t> is_motif_token_unindexed;           // [I]

    // Atom-level 1D features (sum = 398)
    // ref_atom_name_chars(256), ref_element(128), ref_charge(1), ref_mask(1),
    // ref_is_motif_atom_with_fixed_coord(1), ref_is_motif_atom_unindexed(1),
    // has_zero_occupancy(1), ref_pos(3), ref_atomwise_rasa(3),
    // active_donor(1), active_acceptor(1), is_atom_level_hotspot(1)
    std::vector<float> ref_atom_name_chars;                  // [L, 256]
    std::vector<float> ref_element;                          // [L, 128]
    std::vector<float> ref_charge;                           // [L]
    std::vector<float> ref_mask;                             // [L]
    std::vector<float> ref_is_motif_atom_with_fixed_coord;   // [L]
    std::vector<float> ref_is_motif_atom_unindexed;          // [L]
    std::vector<float> has_zero_occupancy;                   // [L]
    std::vector<float> ref_pos;                              // [L, 3]
    std::vector<float> ref_atomwise_rasa;                    // [L, 3]
    std::vector<float> active_donor;                         // [L]
    std::vector<float> active_acceptor;                      // [L]
    std::vector<float> is_atom_level_hotspot;                // [L]

    // Atom-level topology & coordinate conditioning
    std::vector<int32_t> atom_to_token_map;                  // [L] in [0..I-1]
    std::vector<int32_t> ref_space_uid;                      // [L]
    std::vector<uint8_t> is_ca;                              // [L] (exactly I ones, one per token)
    std::vector<int32_t> ca_atom_indices;                    // [I] atom index of representative CA per token
    std::vector<uint8_t> is_motif_atom_with_fixed_coord;     // [L]
    std::vector<uint8_t> is_motif_atom_with_fixed_seq;       // [L]
    std::vector<uint8_t> is_motif_atom_unindexed;            // [L]
    std::vector<float> motif_pos;                            // [L, 3]
    std::vector<float> coord_to_be_noised;                   // [L, 3] (motif coords for fixed atoms, 0 elsewhere)

    // Precomputed CSR mapping: token t -> atoms in atom_csr_indices[atom_csr_offsets[t]..atom_csr_offsets[t+1])
    std::vector<int32_t> atom_csr_offsets;                   // [I + 1]
    std::vector<int32_t> atom_csr_indices;                   // [L]

    // Atom names & chain labels for PDB/CIF output
    std::vector<std::string> atom_names;                     // [L]
    std::vector<std::string> atom_elements;                  // [L]
    std::vector<char> token_chain_chars;                     // [I]

    // Optional symmetry metadata
    Rfd3SymmetryData symmetry;

    void build_derived_indices() {
        ca_atom_indices.clear();
        ca_atom_indices.reserve(I);
        for (int l = 0; l < L; ++l) {
            if (is_ca[l]) ca_atom_indices.push_back(l);
        }
        if (static_cast<int>(ca_atom_indices.size()) != I) {
            throw std::runtime_error(
                "Rfd3Features: sum(is_ca)=" + std::to_string(ca_atom_indices.size()) +
                " != I=" + std::to_string(I));
        }

        // Build deterministic CSR of atoms per token preserving atom order
        std::vector<int32_t> counts(I, 0);
        for (int l = 0; l < L; ++l) {
            int t = atom_to_token_map[l];
            if (t < 0 || t >= I) {
                throw std::runtime_error("Rfd3Features: atom_to_token_map out of range");
            }
            counts[t]++;
        }
        atom_csr_offsets.assign(I + 1, 0);
        for (int t = 0; t < I; ++t) {
            atom_csr_offsets[t + 1] = atom_csr_offsets[t] + counts[t];
        }
        atom_csr_indices.assign(L, 0);
        std::vector<int32_t> cursor = atom_csr_offsets;
        for (int l = 0; l < L; ++l) {
            int t = atom_to_token_map[l];
            atom_csr_indices[cursor[t]++] = l;
        }

        if (static_cast<int>(atom_names.size()) != L) {
            atom_names.resize(L);
            for (int l = 0; l < L; ++l) {
                // Decode from ref_atom_name_chars (4 chars x 64 ASCII + 32)
                std::string nm;
                for (int ch = 0; ch < 4; ++ch) {
                    int best = 0;
                    float bv = -1.0f;
                    for (int k = 0; k < 64; ++k) {
                        float v = ref_atom_name_chars[static_cast<size_t>(l) * 256 + ch * 64 + k];
                        if (v > bv) { bv = v; best = k; }
                    }
                    if (bv > 0.5f) {
                        char c = static_cast<char>(best + 32);
                        if (c != ' ') nm.push_back(c);
                    }
                }
                atom_names[l] = nm.empty() ? (is_ca[l] ? "CA" : "C") : nm;
            }
        }
        if (static_cast<int>(atom_elements.size()) != L) {
            atom_elements.resize(L);
            for (int l = 0; l < L; ++l) {
                int z = 6;
                float bv = -1.0f;
                for (int k = 0; k < 128; ++k) {
                    float v = ref_element[static_cast<size_t>(l) * 128 + k];
                    if (v > bv) { bv = v; z = k; }
                }
                if (z == 7) atom_elements[l] = "N";
                else if (z == 8) atom_elements[l] = "O";
                else if (z == 16) atom_elements[l] = "S";
                else if (z == 15) atom_elements[l] = "P";
                else if (z == 1) atom_elements[l] = "H";
                else atom_elements[l] = "C";
            }
        }
        if (static_cast<int>(token_chain_chars.size()) != I) {
            token_chain_chars.resize(I);
            for (int i = 0; i < I; ++i) {
                int cid = asym_id[i];
                token_chain_chars[i] = static_cast<char>('A' + (cid >= 0 ? (cid % 26) : 0));
            }
        }
    }

    int count_unique_chains() const {
        std::vector<int32_t> uniq = asym_id;
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        return static_cast<int>(uniq.size());
    }
};

// ============================================================================
// CFG Feature Stripping (exact match to rfd3/model/cfg_utils.py::strip_f)
// ============================================================================
inline Rfd3Features strip_features_for_cfg(const Rfd3Features& src) {
    int tok_crop = src.I;
    int atom_crop = src.L;
    bool has_unindexed = false;
    for (int l = 0; l < src.L; ++l) {
        if (src.is_motif_atom_unindexed[l]) {
            atom_crop = l;
            has_unindexed = true;
            break;
        }
    }
    if (has_unindexed) {
        for (int i = 0; i < src.I; ++i) {
            if (src.is_motif_token_unindexed[i]) {
                tok_crop = i;
                break;
            }
        }
    }

    Rfd3Features dst;
    dst.I = tok_crop;
    dst.L = atom_crop;

    auto slice1d_f = [](const std::vector<float>& v, int n, int stride) {
        return std::vector<float>(v.begin(), v.begin() + static_cast<size_t>(n) * stride);
    };
    auto slice1d_i = [](const std::vector<int32_t>& v, int n) {
        return std::vector<int32_t>(v.begin(), v.begin() + n);
    };
    auto slice1d_u = [](const std::vector<uint8_t>& v, int n) {
        return std::vector<uint8_t>(v.begin(), v.begin() + n);
    };

    dst.ref_motif_token_type = slice1d_f(src.ref_motif_token_type, tok_crop, 3);
    dst.restype = slice1d_f(src.restype, tok_crop, 32);
    dst.ref_plddt = slice1d_f(src.ref_plddt, tok_crop, 1);
    dst.is_non_loopy = slice1d_f(src.is_non_loopy, tok_crop, 1);

    dst.asym_id = slice1d_i(src.asym_id, tok_crop);
    dst.entity_id = slice1d_i(src.entity_id, tok_crop);
    dst.residue_index = slice1d_i(src.residue_index, tok_crop);
    dst.token_index = slice1d_i(src.token_index, tok_crop);
    dst.sym_id = slice1d_i(src.sym_id, tok_crop);
    dst.cyclic_asym_ids = src.cyclic_asym_ids;
    dst.is_motif_token_with_fully_fixed_coord = slice1d_u(src.is_motif_token_with_fully_fixed_coord, tok_crop);
    dst.is_motif_token_unindexed = slice1d_u(src.is_motif_token_unindexed, tok_crop);

    dst.unindexing_pair_mask.resize(static_cast<size_t>(tok_crop) * tok_crop);
    dst.token_bonds.resize(static_cast<size_t>(tok_crop) * tok_crop);
    for (int i = 0; i < tok_crop; ++i) {
        for (int j = 0; j < tok_crop; ++j) {
            dst.unindexing_pair_mask[static_cast<size_t>(i) * tok_crop + j] =
                src.unindexing_pair_mask[static_cast<size_t>(i) * src.I + j];
            dst.token_bonds[static_cast<size_t>(i) * tok_crop + j] =
                src.token_bonds[static_cast<size_t>(i) * src.I + j];
        }
    }

    dst.ref_atom_name_chars = slice1d_f(src.ref_atom_name_chars, atom_crop, 256);
    dst.ref_element = slice1d_f(src.ref_element, atom_crop, 128);
    dst.ref_charge = slice1d_f(src.ref_charge, atom_crop, 1);
    dst.ref_mask = slice1d_f(src.ref_mask, atom_crop, 1);
    dst.ref_is_motif_atom_with_fixed_coord = slice1d_f(src.ref_is_motif_atom_with_fixed_coord, atom_crop, 1);
    dst.ref_is_motif_atom_unindexed = slice1d_f(src.ref_is_motif_atom_unindexed, atom_crop, 1);
    dst.has_zero_occupancy = slice1d_f(src.has_zero_occupancy, atom_crop, 1);
    dst.ref_pos = slice1d_f(src.ref_pos, atom_crop, 3);

    // CFG stripped conditioning features: ref_atomwise_rasa, active_donor, active_acceptor -> 0
    dst.ref_atomwise_rasa.assign(static_cast<size_t>(atom_crop) * 3, 0.0f);
    dst.active_donor.assign(atom_crop, 0.0f);
    dst.active_acceptor.assign(atom_crop, 0.0f);
    dst.is_atom_level_hotspot = slice1d_f(src.is_atom_level_hotspot, atom_crop, 1);

    dst.atom_to_token_map = slice1d_i(src.atom_to_token_map, atom_crop);
    dst.ref_space_uid = slice1d_i(src.ref_space_uid, atom_crop);
    dst.is_ca = slice1d_u(src.is_ca, atom_crop);
    dst.is_motif_atom_with_fixed_coord = slice1d_u(src.is_motif_atom_with_fixed_coord, atom_crop);
    dst.is_motif_atom_with_fixed_seq = slice1d_u(src.is_motif_atom_with_fixed_seq, atom_crop);
    dst.is_motif_atom_unindexed = slice1d_u(src.is_motif_atom_unindexed, atom_crop);
    dst.motif_pos = slice1d_f(src.motif_pos, atom_crop, 3);
    dst.coord_to_be_noised = slice1d_f(src.coord_to_be_noised, atom_crop, 3);

    dst.build_derived_indices();
    return dst;
}

// ============================================================================
// Binary Fixture Loader (for exact FP32 oracle parity against Python RFD3)
// ============================================================================
namespace detail {

template <typename T>
inline std::vector<T> read_raw_bin(const std::string& path, size_t expected_count) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open binary fixture file: " + path);
    f.seekg(0, std::ios::end);
    size_t sz = static_cast<size_t>(f.tellg());
    f.seekg(0, std::ios::beg);
    if (sz != expected_count * sizeof(T)) {
        throw std::runtime_error("Size mismatch in " + path + ": got " + std::to_string(sz) +
                                 " bytes, expected " + std::to_string(expected_count * sizeof(T)));
    }
    std::vector<T> out(expected_count);
    if (expected_count > 0) {
        f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(sz));
    }
    return out;
}

template <typename T>
inline bool try_read_raw_bin(const std::string& path, std::vector<T>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    size_t sz = static_cast<size_t>(f.tellg());
    f.seekg(0, std::ios::beg);
    if (sz % sizeof(T) != 0) return false;
    out.resize(sz / sizeof(T));
    if (sz > 0) {
        f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(sz));
    }
    return static_cast<bool>(f);
}

template <typename T>
inline void write_raw_bin(const std::string& path, const T* data, size_t count) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot write binary file: " + path);
    if (count > 0) {
        f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count * sizeof(T)));
    }
}

inline std::string read_text_file(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open text file: " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

}  // namespace detail

inline Rfd3Features load_features_from_fixture_dir(const std::string& dir) {
    std::string meta_txt = detail::read_text_file(dir + "/meta.json");
    vprot::serve::JsonValue meta = vprot::serve::parse_json(meta_txt);

    Rfd3Features feat;
    feat.I = meta.get_int("I", 0);
    feat.L = meta.get_int("L", 0);
    if (feat.I <= 0 || feat.L <= 0) {
        throw std::runtime_error("Invalid I/L in fixture meta.json: " + dir);
    }
    const size_t I = static_cast<size_t>(feat.I);
    const size_t L = static_cast<size_t>(feat.L);

    feat.ref_motif_token_type = detail::read_raw_bin<float>(dir + "/ref_motif_token_type.bin", I * 3);
    feat.restype = detail::read_raw_bin<float>(dir + "/restype.bin", I * 32);
    feat.ref_plddt = detail::read_raw_bin<float>(dir + "/ref_plddt.bin", I);
    feat.is_non_loopy = detail::read_raw_bin<float>(dir + "/is_non_loopy.bin", I);

    feat.asym_id = detail::read_raw_bin<int32_t>(dir + "/asym_id.bin", I);
    feat.entity_id = detail::read_raw_bin<int32_t>(dir + "/entity_id.bin", I);
    feat.residue_index = detail::read_raw_bin<int32_t>(dir + "/residue_index.bin", I);
    feat.token_index = detail::read_raw_bin<int32_t>(dir + "/token_index.bin", I);
    feat.sym_id = detail::read_raw_bin<int32_t>(dir + "/sym_id.bin", I);
    detail::try_read_raw_bin<int32_t>(dir + "/cyclic_asym_ids.bin", feat.cyclic_asym_ids);
    feat.unindexing_pair_mask = detail::read_raw_bin<uint8_t>(dir + "/unindexing_pair_mask.bin", I * I);
    feat.token_bonds = detail::read_raw_bin<float>(dir + "/token_bonds.bin", I * I);
    feat.is_motif_token_with_fully_fixed_coord =
        detail::read_raw_bin<uint8_t>(dir + "/is_motif_token_with_fully_fixed_coord.bin", I);
    if (!detail::try_read_raw_bin<uint8_t>(dir + "/is_motif_token_unindexed.bin",
                                           feat.is_motif_token_unindexed)) {
        feat.is_motif_token_unindexed.assign(I, 0);
    }

    feat.ref_atom_name_chars = detail::read_raw_bin<float>(dir + "/ref_atom_name_chars.bin", L * 256);
    feat.ref_element = detail::read_raw_bin<float>(dir + "/ref_element.bin", L * 128);
    feat.ref_charge = detail::read_raw_bin<float>(dir + "/ref_charge.bin", L);
    feat.ref_mask = detail::read_raw_bin<float>(dir + "/ref_mask.bin", L);
    feat.ref_is_motif_atom_with_fixed_coord =
        detail::read_raw_bin<float>(dir + "/ref_is_motif_atom_with_fixed_coord.bin", L);
    feat.ref_is_motif_atom_unindexed =
        detail::read_raw_bin<float>(dir + "/ref_is_motif_atom_unindexed.bin", L);
    feat.has_zero_occupancy = detail::read_raw_bin<float>(dir + "/has_zero_occupancy.bin", L);
    feat.ref_pos = detail::read_raw_bin<float>(dir + "/ref_pos.bin", L * 3);
    feat.ref_atomwise_rasa = detail::read_raw_bin<float>(dir + "/ref_atomwise_rasa.bin", L * 3);
    feat.active_donor = detail::read_raw_bin<float>(dir + "/active_donor.bin", L);
    feat.active_acceptor = detail::read_raw_bin<float>(dir + "/active_acceptor.bin", L);
    feat.is_atom_level_hotspot = detail::read_raw_bin<float>(dir + "/is_atom_level_hotspot.bin", L);

    feat.atom_to_token_map = detail::read_raw_bin<int32_t>(dir + "/atom_to_token_map.bin", L);
    feat.ref_space_uid = detail::read_raw_bin<int32_t>(dir + "/ref_space_uid.bin", L);
    feat.is_ca = detail::read_raw_bin<uint8_t>(dir + "/is_ca.bin", L);
    feat.is_motif_atom_with_fixed_coord =
        detail::read_raw_bin<uint8_t>(dir + "/is_motif_atom_with_fixed_coord.bin", L);
    feat.is_motif_atom_with_fixed_seq =
        detail::read_raw_bin<uint8_t>(dir + "/is_motif_atom_with_fixed_seq.bin", L);
    if (!detail::try_read_raw_bin<uint8_t>(dir + "/is_motif_atom_unindexed.bin",
                                           feat.is_motif_atom_unindexed)) {
        feat.is_motif_atom_unindexed.assign(L, 0);
    }
    feat.motif_pos = detail::read_raw_bin<float>(dir + "/motif_pos.bin", L * 3);
    if (!detail::try_read_raw_bin<float>(dir + "/coord_to_be_noised.bin", feat.coord_to_be_noised)) {
        feat.coord_to_be_noised = feat.motif_pos;
    }

    // Optional symmetry metadata
    if (meta.get_bool("has_symmetry", false)) {
        feat.symmetry.active = true;
        feat.symmetry.sym_id = meta.get_string("symmetry_id", "");
        feat.symmetry.num_transforms = meta.get_int("num_sym_transforms", 0);
        feat.symmetry.transforms_R = detail::read_raw_bin<float>(
            dir + "/sym_transforms_R.bin", static_cast<size_t>(feat.symmetry.num_transforms) * 9);
        feat.symmetry.transforms_t = detail::read_raw_bin<float>(
            dir + "/sym_transforms_t.bin", static_cast<size_t>(feat.symmetry.num_transforms) * 3);
        feat.symmetry.sym_entity_id = detail::read_raw_bin<int32_t>(dir + "/sym_entity_id.bin", L);
        feat.symmetry.sym_transform_id = detail::read_raw_bin<int32_t>(dir + "/sym_transform_id.bin", L);
        feat.symmetry.is_sym_asu = detail::read_raw_bin<uint8_t>(dir + "/is_sym_asu.bin", L);
    }

    feat.build_derived_indices();
    return feat;
}

// ============================================================================
// Native PDB Parser & All-Atom RFD3 Featurizer (Unconditional, Motif, Binder, Symmetry)
// ============================================================================
struct ParsedPdbAtom {
    std::string name;
    std::string resname;
    std::string element;
    char chain = 'A';
    int resseq = 1;
    float x = 0.0f, y = 0.0f, z = 0.0f;
    float occ = 1.0f;
    bool is_het = false;
};

struct ParsedPdbResidue {
    char chain = 'A';
    int resseq = 1;
    std::string resname;
    bool is_het = false;
    std::vector<ParsedPdbAtom> atoms;
};

inline std::vector<ParsedPdbResidue> parse_pdb_text(const std::string& pdb_text) {
    std::vector<ParsedPdbResidue> residues;
    std::map<std::tuple<char, int, bool>, size_t> res_map;
    std::istringstream iss(pdb_text);
    std::string line;
    while (std::getline(iss, line)) {
        if (line.size() < 54) continue;
        bool is_atom = (line.compare(0, 6, "ATOM  ") == 0);
        bool is_het = (line.compare(0, 6, "HETATM") == 0);
        if (!is_atom && !is_het) continue;

        auto trim = [](std::string s) {
            size_t a = s.find_first_not_of(" \t\r\n");
            if (a == std::string::npos) return std::string{};
            size_t b = s.find_last_not_of(" \t\r\n");
            return s.substr(a, b - a + 1);
        };

        ParsedPdbAtom atom;
        atom.name = trim(line.substr(12, 4));
        atom.resname = trim(line.substr(17, 3));
        atom.chain = line[21];
        if (atom.chain == ' ') atom.chain = 'A';
        atom.resseq = std::stoi(trim(line.substr(22, 4)));
        atom.x = std::stof(trim(line.substr(30, 8)));
        atom.y = std::stof(trim(line.substr(38, 8)));
        atom.z = std::stof(trim(line.substr(46, 8)));
        if (line.size() >= 60) {
            std::string occ_s = trim(line.substr(54, 6));
            if (!occ_s.empty()) atom.occ = std::stof(occ_s);
        }
        if (line.size() >= 78) {
            atom.element = trim(line.substr(76, 2));
        }
        if (atom.element.empty() && !atom.name.empty()) {
            for (char c : atom.name) {
                if (std::isalpha(static_cast<unsigned char>(c))) {
                    atom.element.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
                    break;
                }
            }
        }
        // Skip hydrogens
        if (atom.element == "H" || atom.element == "D") continue;
        atom.is_het = is_het;

        auto key = std::make_tuple(atom.chain, atom.resseq, is_het);
        auto it = res_map.find(key);
        if (it == res_map.end()) {
            res_map[key] = residues.size();
            ParsedPdbResidue r;
            r.chain = atom.chain;
            r.resseq = atom.resseq;
            r.resname = atom.resname;
            r.is_het = is_het;
            residues.push_back(std::move(r));
            it = res_map.find(key);
        }
        residues[it->second].atoms.push_back(std::move(atom));
    }
    return residues;
}

inline void encode_atom_name_chars(const std::string& name, float* out256) {
    std::memset(out256, 0, 256 * sizeof(float));
    std::string padded = name;
    if (padded.size() > 4) padded = padded.substr(0, 4);
    while (padded.size() < 4) padded.push_back(' ');
    for (int i = 0; i < 4; ++i) {
        int code = static_cast<unsigned char>(padded[i]) - 32;
        if (code < 0) code = 0;
        if (code >= 64) code = 63;
        out256[i * 64 + code] = 1.0f;
    }
}

// Generate C_n or D_n point-group rotation matrices (row-major, applied as x @ R + t)
inline void build_point_group_transforms(const std::string& sym_id,
                                         std::vector<float>& R_out,
                                         std::vector<float>& t_out,
                                         int& n_transforms) {
    std::string s;
    for (char c : sym_id) {
        if (!std::isspace(static_cast<unsigned char>(c))) {
            s.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
        }
    }
    R_out.clear();
    t_out.clear();
    n_transforms = 0;
    if (s.size() < 2) return;
    char kind = s[0];
    int order = std::stoi(s.substr(1));
    if (order < 1 || order > 24) {
        throw std::runtime_error("Unsupported symmetry order in: " + sym_id);
    }

    constexpr double kPi = 3.14159265358979323846;
    auto push_mat = [&](double r00, double r01, double r02,
                        double r10, double r11, double r12,
                        double r20, double r21, double r22) {
        R_out.push_back(static_cast<float>(r00)); R_out.push_back(static_cast<float>(r01)); R_out.push_back(static_cast<float>(r02));
        R_out.push_back(static_cast<float>(r10)); R_out.push_back(static_cast<float>(r11)); R_out.push_back(static_cast<float>(r12));
        R_out.push_back(static_cast<float>(r20)); R_out.push_back(static_cast<float>(r21)); R_out.push_back(static_cast<float>(r22));
        t_out.push_back(0.0f); t_out.push_back(0.0f); t_out.push_back(0.0f);
        ++n_transforms;
    };

    if (kind == 'C') {
        for (int k = 0; k < order; ++k) {
            double ang = 2.0 * kPi * k / order;
            double c = std::cos(ang), sn = std::sin(ang);
            push_mat(c, sn, 0.0, -sn, c, 0.0, 0.0, 0.0, 1.0);
        }
    } else if (kind == 'D') {
        for (int k = 0; k < order; ++k) {
            double ang = 2.0 * kPi * k / order;
            double c = std::cos(ang), sn = std::sin(ang);
            push_mat(c, sn, 0.0, -sn, c, 0.0, 0.0, 0.0, 1.0);
        }
        // Dihedral 180-deg flip around X combined with C_n rotations
        for (int k = 0; k < order; ++k) {
            double ang = 2.0 * kPi * k / order;
            double c = std::cos(ang), sn = std::sin(ang);
            push_mat(c, -sn, 0.0, -sn, -c, 0.0, 0.0, 0.0, -1.0);
        }
    } else {
        throw std::runtime_error("Unsupported symmetry group (expected C<n> or D<n>): " + sym_id);
    }
}

struct Rfd3DesignSpec {
    std::string contig;       // e.g. "80" or "A1-50/0 60" or "20-20/A10-25/20-20"
    std::string input_pdb;    // path or inline PDB content
    std::string symmetry;     // e.g. "C3", "D2", or ""
    std::vector<std::pair<char, int>> hotspots;  // (chain, resseq)
};

// Build RFD3 features directly from a contig spec + optional input PDB + optional symmetry
inline Rfd3Features build_features_from_spec(const Rfd3DesignSpec& spec) {
    // Parse input PDB if provided
    std::vector<ParsedPdbResidue> pdb_res;
    std::map<std::pair<char, int>, const ParsedPdbResidue*> pdb_lookup;
    if (!spec.input_pdb.empty()) {
        std::string text;
        if (spec.input_pdb.find("ATOM  ") != std::string::npos ||
            spec.input_pdb.find("HETATM") != std::string::npos) {
            text = spec.input_pdb;
        } else {
            text = detail::read_text_file(spec.input_pdb);
        }
        pdb_res = parse_pdb_text(text);
        for (const auto& r : pdb_res) {
            pdb_lookup[{r.chain, r.resseq}] = &r;
        }
    }

    std::map<std::pair<char, int>, bool> hotspot_set;
    for (const auto& hs : spec.hotspots) hotspot_set[hs] = true;

    struct TokenBuild {
        bool is_motif = false;
        int aa_idx = 20;  // UNK for diffused protein residues
        int asym_id = 0;
        int entity_id = 0;
        int sym_id = 0;
        int res_idx = 0;
        char chain_char = 'A';
        bool is_hotspot = false;
        const ParsedPdbResidue* src_res = nullptr;
    };

    std::vector<TokenBuild> asu_tokens;
    std::string contig = spec.contig.empty() ? "64" : spec.contig;

    // Split contig by whitespace / comma into chains; within a chain split by '/'
    int cur_chain = 0;
    int cur_res_in_chain = 0;
    std::string cur_seg;
    auto flush_chain = [&](const std::string& chain_spec) {
        if (chain_spec.empty()) return;
        std::stringstream ss(chain_spec);
        std::string item;
        bool added_any = false;
        while (std::getline(ss, item, '/')) {
            if (item.empty()) continue;
            if (item == "0") {
                if (added_any) {
                    ++cur_chain;
                    cur_res_in_chain = 0;
                    added_any = false;
                }
                continue;
            }
            if (std::isalpha(static_cast<unsigned char>(item[0]))) {
                // Motif range like A1-50 or A10
                char ch = item[0];
                std::string rest = item.substr(1);
                int r_start = 0, r_end = 0;
                size_t dash = rest.find('-');
                if (dash == std::string::npos) {
                    r_start = r_end = std::stoi(rest);
                } else {
                    r_start = std::stoi(rest.substr(0, dash));
                    r_end = std::stoi(rest.substr(dash + 1));
                }
                for (int r = r_start; r <= r_end; ++r) {
                    auto it = pdb_lookup.find({ch, r});
                    if (it == pdb_lookup.end()) {
                        throw std::runtime_error("Contig residue " + std::string(1, ch) +
                                                 std::to_string(r) + " not found in input PDB");
                    }
                    TokenBuild tb;
                    tb.is_motif = true;
                    tb.aa_idx = resname3_to_af3(it->second->resname);
                    tb.asym_id = cur_chain;
                    tb.entity_id = cur_chain;
                    tb.sym_id = 0;
                    tb.res_idx = cur_res_in_chain++;
                    tb.chain_char = static_cast<char>('A' + (cur_chain % 26));
                    tb.is_hotspot = hotspot_set.count({ch, r}) > 0;
                    tb.src_res = it->second;
                    asu_tokens.push_back(tb);
                    added_any = true;
                }
            } else {
                // Diffused length like "80" or "60-80" (deterministic midpoint when range given)
                size_t dash = item.find('-');
                int len = 0;
                if (dash == std::string::npos) {
                    len = std::stoi(item);
                } else {
                    int lo = std::stoi(item.substr(0, dash));
                    int hi = std::stoi(item.substr(dash + 1));
                    len = (lo + hi) / 2;
                }
                for (int k = 0; k < len; ++k) {
                    TokenBuild tb;
                    tb.is_motif = false;
                    tb.aa_idx = 20;  // UNK
                    tb.asym_id = cur_chain;
                    tb.entity_id = cur_chain;
                    tb.sym_id = 0;
                    tb.res_idx = cur_res_in_chain++;
                    tb.chain_char = static_cast<char>('A' + (cur_chain % 26));
                    asu_tokens.push_back(tb);
                    added_any = true;
                }
            }
        }
        if (added_any) {
            ++cur_chain;
            cur_res_in_chain = 0;
        }
    };

    // Split on spaces or commas
    std::string tok_buf;
    for (char c : contig) {
        if (c == ' ' || c == ',' || c == ';') {
            flush_chain(tok_buf);
            tok_buf.clear();
        } else {
            tok_buf.push_back(c);
        }
    }
    flush_chain(tok_buf);

    if (asu_tokens.empty()) {
        throw std::runtime_error("Empty contig specification: " + contig);
    }

    // Center motif coordinates if any motif atoms exist
    double mx = 0.0, my = 0.0, mz = 0.0;
    size_t m_cnt = 0;
    for (const auto& tb : asu_tokens) {
        if (tb.is_motif && tb.src_res) {
            for (const auto& a : tb.src_res->atoms) {
                mx += a.x; my += a.y; mz += a.z; ++m_cnt;
            }
        }
    }
    if (m_cnt > 0) {
        mx /= static_cast<double>(m_cnt);
        my /= static_cast<double>(m_cnt);
        mz /= static_cast<double>(m_cnt);
    }

    // Symmetry expansion if requested
    std::vector<float> sym_R, sym_t;
    int n_sym = 1;
    bool has_sym = !spec.symmetry.empty();
    if (has_sym) {
        build_point_group_transforms(spec.symmetry, sym_R, sym_t, n_sym);
    }

    // Expand tokens across symmetry copies
    std::vector<TokenBuild> all_tokens;
    std::vector<int> token_sym_copy;
    all_tokens.reserve(asu_tokens.size() * static_cast<size_t>(n_sym));
    token_sym_copy.reserve(asu_tokens.size() * static_cast<size_t>(n_sym));
    int n_asu_chains = std::max(1, cur_chain);
    for (int s = 0; s < n_sym; ++s) {
        for (const auto& tb : asu_tokens) {
            TokenBuild cpy = tb;
            cpy.asym_id = tb.asym_id + s * n_asu_chains;
            cpy.entity_id = tb.entity_id;  // same entity across symmetry mates
            cpy.sym_id = s;
            cpy.chain_char = static_cast<char>('A' + (cpy.asym_id % 26));
            all_tokens.push_back(cpy);
            token_sym_copy.push_back(s);
        }
    }

    Rfd3Features feat;
    feat.I = static_cast<int>(all_tokens.size());
    const int I = feat.I;

    feat.ref_motif_token_type.assign(static_cast<size_t>(I) * 3, 0.0f);
    feat.restype.assign(static_cast<size_t>(I) * 32, 0.0f);
    feat.ref_plddt.assign(I, 0.0f);
    feat.is_non_loopy.assign(I, 0.0f);
    feat.asym_id.resize(I);
    feat.entity_id.resize(I);
    feat.residue_index.resize(I);
    feat.token_index.resize(I);
    feat.sym_id.resize(I);
    feat.unindexing_pair_mask.assign(static_cast<size_t>(I) * I, 0);
    feat.token_bonds.assign(static_cast<size_t>(I) * I, 0.0f);
    feat.is_motif_token_with_fully_fixed_coord.assign(I, 0);
    feat.is_motif_token_unindexed.assign(I, 0);
    feat.token_chain_chars.resize(I);

    // Populate token features & atoms
    for (int i = 0; i < I; ++i) {
        const auto& tb = all_tokens[i];
        int sym_copy = token_sym_copy[i];
        feat.asym_id[i] = tb.asym_id;
        feat.entity_id[i] = tb.entity_id;
        feat.residue_index[i] = tb.res_idx;
        feat.token_index[i] = i;
        feat.sym_id[i] = tb.sym_id;
        feat.token_chain_chars[i] = tb.chain_char;
        feat.restype[static_cast<size_t>(i) * 32 + tb.aa_idx] = 1.0f;
        // ref_motif_token_type: [0]=diffused, [1]=motif_indexed, [2]=motif_unindexed
        feat.ref_motif_token_type[static_cast<size_t>(i) * 3 + (tb.is_motif ? 1 : 0)] = 1.0f;
        feat.is_motif_token_with_fully_fixed_coord[i] = tb.is_motif ? 1 : 0;

        auto push_atom = [&](const std::string& aname,
                             const std::string& elem,
                             float x, float y, float z,
                             bool fixed_coord, bool fixed_seq, bool is_ca_flag,
                             bool hotspot_flag) {
            int l = feat.L++;
            feat.ref_atom_name_chars.resize(static_cast<size_t>(feat.L) * 256, 0.0f);
            encode_atom_name_chars(aname, feat.ref_atom_name_chars.data() + static_cast<size_t>(l) * 256);

            feat.ref_element.resize(static_cast<size_t>(feat.L) * 128, 0.0f);
            int znum = element_to_atomic_number(elem);
            if (znum >= 0 && znum < 128) {
                feat.ref_element[static_cast<size_t>(l) * 128 + znum] = 1.0f;
            }
            feat.ref_charge.push_back(0.0f);
            feat.ref_mask.push_back(1.0f);
            feat.ref_is_motif_atom_with_fixed_coord.push_back(fixed_coord ? 1.0f : 0.0f);
            feat.ref_is_motif_atom_unindexed.push_back(0.0f);
            feat.has_zero_occupancy.push_back(0.0f);

            // Apply symmetry transform to motif coords if applicable
            float rx = x, ry = y, rz = z;
            if (has_sym && fixed_coord) {
                const float* R = &sym_R[sym_copy * 9];
                const float* T = &sym_t[sym_copy * 3];
                rx = x * R[0] + y * R[3] + z * R[6] + T[0];
                ry = x * R[1] + y * R[4] + z * R[7] + T[1];
                rz = x * R[2] + y * R[5] + z * R[8] + T[2];
            }
            feat.ref_pos.push_back(fixed_coord ? rx : 0.0f);
            feat.ref_pos.push_back(fixed_coord ? ry : 0.0f);
            feat.ref_pos.push_back(fixed_coord ? rz : 0.0f);
            feat.motif_pos.push_back(fixed_coord ? rx : 0.0f);
            feat.motif_pos.push_back(fixed_coord ? ry : 0.0f);
            feat.motif_pos.push_back(fixed_coord ? rz : 0.0f);
            feat.coord_to_be_noised.push_back(fixed_coord ? rx : 0.0f);
            feat.coord_to_be_noised.push_back(fixed_coord ? ry : 0.0f);
            feat.coord_to_be_noised.push_back(fixed_coord ? rz : 0.0f);

            feat.ref_atomwise_rasa.push_back(0.0f);
            feat.ref_atomwise_rasa.push_back(0.0f);
            feat.ref_atomwise_rasa.push_back(0.0f);
            feat.active_donor.push_back(0.0f);
            feat.active_acceptor.push_back(0.0f);
            feat.is_atom_level_hotspot.push_back(hotspot_flag ? 1.0f : 0.0f);

            feat.atom_to_token_map.push_back(i);
            feat.ref_space_uid.push_back(i);
            feat.is_ca.push_back(is_ca_flag ? 1 : 0);
            feat.is_motif_atom_with_fixed_coord.push_back(fixed_coord ? 1 : 0);
            feat.is_motif_atom_with_fixed_seq.push_back(fixed_seq ? 1 : 0);
            feat.is_motif_atom_unindexed.push_back(0);
            feat.atom_names.push_back(aname);
            feat.atom_elements.push_back(elem);

            if (has_sym) {
                feat.symmetry.sym_entity_id.push_back(fixed_coord ? -1 : tb.entity_id);
                feat.symmetry.sym_transform_id.push_back(fixed_coord ? -1 : sym_copy);
                feat.symmetry.is_sym_asu.push_back((!fixed_coord && sym_copy == 0) ? 1 : 0);
            }
        };

        if (tb.is_motif && tb.src_res) {
            bool found_ca = false;
            int first_atom_idx = feat.L;
            for (const auto& a : tb.src_res->atoms) {
                bool is_ca_a = (a.name == "CA");
                if (is_ca_a) found_ca = true;
                push_atom(a.name, a.element,
                          static_cast<float>(a.x - mx),
                          static_cast<float>(a.y - my),
                          static_cast<float>(a.z - mz),
                          true, true, is_ca_a, tb.is_hotspot);
            }
            if (!found_ca && feat.L > first_atom_idx) {
                feat.is_ca[first_atom_idx] = 1;
            }
        } else {
            // Diffused protein residue: 14-atom UNK frame (N, CA, C, O + 10 virtual sidechain slots)
            const auto& names = std_aa_atom14_names(20);
            for (int a = 0; a < 14; ++a) {
                std::string elem = "C";
                if (a == 0) elem = "N";
                else if (a == 3) elem = "O";
                push_atom(names[a], elem, 0.0f, 0.0f, 0.0f,
                          false, false, (a == 1), false);
            }
        }
    }

    if (has_sym) {
        feat.symmetry.active = true;
        feat.symmetry.sym_id = spec.symmetry;
        feat.symmetry.num_transforms = n_sym;
        feat.symmetry.transforms_R = std::move(sym_R);
        feat.symmetry.transforms_t = std::move(sym_t);
    }

    feat.build_derived_indices();
    return feat;
}

// ============================================================================
// Structure Writers (PDB & mmCIF) + Geometry Metrics
// ============================================================================
struct Rfd3DesignMetrics {
    int design_idx = 0;
    int n_tokens = 0;
    int n_atoms = 0;
    float mean_seq_entropy = 0.0f;
    float ca_rg = 0.0f;
    int clashes = 0;
};

inline Rfd3DesignMetrics compute_design_metrics(
    int design_idx,
    const Rfd3Features& feat,
    const float* coords_L3,       // [L, 3]
    const float* seq_logits_I32   // [I, 32] (may be nullptr)
) {
    Rfd3DesignMetrics m;
    m.design_idx = design_idx;
    m.n_tokens = feat.I;
    m.n_atoms = feat.L;

    // CA radius of gyration & CA-CA clash count (< 2.5 A for |i-j| > 1)
    double cx = 0.0, cy = 0.0, cz = 0.0;
    for (int i = 0; i < feat.I; ++i) {
        int l = feat.ca_atom_indices[i];
        cx += coords_L3[l * 3 + 0];
        cy += coords_L3[l * 3 + 1];
        cz += coords_L3[l * 3 + 2];
    }
    cx /= std::max(1, feat.I);
    cy /= std::max(1, feat.I);
    cz /= std::max(1, feat.I);
    double rg2 = 0.0;
    for (int i = 0; i < feat.I; ++i) {
        int l = feat.ca_atom_indices[i];
        double dx = coords_L3[l * 3 + 0] - cx;
        double dy = coords_L3[l * 3 + 1] - cy;
        double dz = coords_L3[l * 3 + 2] - cz;
        rg2 += dx * dx + dy * dy + dz * dz;
    }
    m.ca_rg = static_cast<float>(std::sqrt(rg2 / std::max(1, feat.I)));

    int clashes = 0;
    for (int i = 0; i < feat.I; ++i) {
        int li = feat.ca_atom_indices[i];
        for (int j = i + 2; j < feat.I; ++j) {
            int lj = feat.ca_atom_indices[j];
            float dx = coords_L3[li * 3 + 0] - coords_L3[lj * 3 + 0];
            float dy = coords_L3[li * 3 + 1] - coords_L3[lj * 3 + 1];
            float dz = coords_L3[li * 3 + 2] - coords_L3[lj * 3 + 2];
            if (dx * dx + dy * dy + dz * dz < 6.25f) {  // 2.5 A
                ++clashes;
            }
        }
    }
    m.clashes = clashes;

    if (seq_logits_I32) {
        double ent_sum = 0.0;
        for (int i = 0; i < feat.I; ++i) {
            const float* row = seq_logits_I32 + static_cast<size_t>(i) * 32;
            float mx = row[0];
            for (int k = 1; k < 32; ++k) mx = std::max(mx, row[k]);
            double s = 0.0;
            double p[32];
            for (int k = 0; k < 32; ++k) {
                p[k] = std::exp(static_cast<double>(row[k] - mx));
                s += p[k];
            }
            double ent = 0.0;
            for (int k = 0; k < 32; ++k) {
                double pk = p[k] / s;
                ent -= pk * std::log(pk + 1e-10);
            }
            ent_sum += ent;
        }
        m.mean_seq_entropy = static_cast<float>(ent_sum / std::max(1, feat.I));
    }
    return m;
}

inline std::string decode_sequence_string(const Rfd3Features& feat, const int32_t* seq_indices_I) {
    std::string seq;
    seq.reserve(feat.I);
    for (int i = 0; i < feat.I; ++i) {
        int idx = seq_indices_I ? seq_indices_I[i] : 20;
        // Preserve fixed motif sequence
        if (feat.is_motif_token_with_fully_fixed_coord[i]) {
            int best = 20;
            float bv = -1.0f;
            for (int k = 0; k < 32; ++k) {
                float v = feat.restype[static_cast<size_t>(i) * 32 + k];
                if (v > bv) { bv = v; best = k; }
            }
            idx = best;
        }
        seq.push_back(af3_resname1(idx));
    }
    return seq;
}

inline std::string format_pdb(const Rfd3Features& feat,
                              const float* coords_L3,
                              const int32_t* seq_indices_I) {
    std::ostringstream oss;
    int serial = 1;
    for (int i = 0; i < feat.I; ++i) {
        int aa = seq_indices_I ? seq_indices_I[i] : 20;
        if (feat.is_motif_token_with_fully_fixed_coord[i]) {
            int best = 20;
            float bv = -1.0f;
            for (int k = 0; k < 32; ++k) {
                float v = feat.restype[static_cast<size_t>(i) * 32 + k];
                if (v > bv) { bv = v; best = k; }
            }
            aa = best;
        }
        const char* res3 = af3_resname3(aa);
        char chain = feat.token_chain_chars[i];
        int resseq = feat.residue_index[i] + 1;
        int a0 = feat.atom_csr_offsets[i];
        int a1 = feat.atom_csr_offsets[i + 1];
        const auto& canonical_names = std_aa_atom14_names(aa);
        bool is_diffused_14 = (!feat.is_motif_token_with_fully_fixed_coord[i] && (a1 - a0) == 14 && aa < 20);
        int n_keep = is_diffused_14 ? static_cast<int>(canonical_names.size()) : (a1 - a0);
        for (int k = 0; k < n_keep; ++k) {
            int l = feat.atom_csr_indices[a0 + k];
            std::string aname = is_diffused_14 ? canonical_names[k] : feat.atom_names[l];
            std::string elem = feat.atom_elements[l];
            if (is_diffused_14 && !aname.empty()) {
                elem = std::string(1, aname[0]);
            }
            char name_field[5];
            if (aname.size() < 4) {
                std::snprintf(name_field, sizeof(name_field), " %-3s", aname.c_str());
            } else {
                std::snprintf(name_field, sizeof(name_field), "%-4.4s", aname.c_str());
            }
            char line[128];
            std::snprintf(line, sizeof(line),
                          "ATOM  %5d %4s %3s %c%4d    %8.3f%8.3f%8.3f  1.00  0.00          %2s\n",
                          serial % 100000, name_field, res3, chain, resseq % 10000,
                          coords_L3[l * 3 + 0], coords_L3[l * 3 + 1], coords_L3[l * 3 + 2],
                          elem.c_str());
            oss << line;
            ++serial;
        }
    }
    oss << "END\n";
    return oss.str();
}

inline std::string format_mmcif(const Rfd3Features& feat,
                                const float* coords_L3,
                                const int32_t* seq_indices_I,
                                const std::string& entry_id = "rfd3_design") {
    std::ostringstream oss;
    oss << "data_" << entry_id << "\n#\n"
        << "loop_\n"
        << "_atom_site.group_PDB\n"
        << "_atom_site.id\n"
        << "_atom_site.type_symbol\n"
        << "_atom_site.label_atom_id\n"
        << "_atom_site.label_comp_id\n"
        << "_atom_site.label_asym_id\n"
        << "_atom_site.label_seq_id\n"
        << "_atom_site.Cartn_x\n"
        << "_atom_site.Cartn_y\n"
        << "_atom_site.Cartn_z\n"
        << "_atom_site.occupancy\n"
        << "_atom_site.B_iso_or_equiv\n"
        << "_atom_site.auth_asym_id\n"
        << "_atom_site.auth_seq_id\n"
        << "_atom_site.pdbx_PDB_model_num\n";
    int serial = 1;
    oss << std::fixed << std::setprecision(3);
    for (int i = 0; i < feat.I; ++i) {
        int aa = seq_indices_I ? seq_indices_I[i] : 20;
        if (feat.is_motif_token_with_fully_fixed_coord[i]) {
            int best = 20;
            float bv = -1.0f;
            for (int k = 0; k < 32; ++k) {
                float v = feat.restype[static_cast<size_t>(i) * 32 + k];
                if (v > bv) { bv = v; best = k; }
            }
            aa = best;
        }
        const char* res3 = af3_resname3(aa);
        char chain = feat.token_chain_chars[i];
        int resseq = feat.residue_index[i] + 1;
        int a0 = feat.atom_csr_offsets[i];
        int a1 = feat.atom_csr_offsets[i + 1];
        const auto& canonical_names = std_aa_atom14_names(aa);
        bool is_diffused_14 = (!feat.is_motif_token_with_fully_fixed_coord[i] && (a1 - a0) == 14 && aa < 20);
        int n_keep = is_diffused_14 ? static_cast<int>(canonical_names.size()) : (a1 - a0);
        for (int k = 0; k < n_keep; ++k) {
            int l = feat.atom_csr_indices[a0 + k];
            std::string aname = is_diffused_14 ? canonical_names[k] : feat.atom_names[l];
            std::string elem = feat.atom_elements[l];
            if (is_diffused_14 && !aname.empty()) elem = std::string(1, aname[0]);
            oss << "ATOM " << serial++ << " " << elem << " " << aname << " " << res3 << " "
                << chain << " " << resseq << " "
                << coords_L3[l * 3 + 0] << " " << coords_L3[l * 3 + 1] << " " << coords_L3[l * 3 + 2]
                << " 1.00 0.00 " << chain << " " << resseq << " 1\n";
        }
    }
    oss << "#\n";
    return oss.str();
}

}  // namespace rfd3
}  // namespace vprot
