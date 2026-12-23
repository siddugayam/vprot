#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "serve_ipc.hpp"

namespace vprot {
namespace genie3 {

// ============================================================================
// Protein Constants (exact match to genie3/generation/np/protein_constants.py)
// ============================================================================

inline constexpr int kNumRestypes = 20;
inline constexpr int kNumAtomTypes = 37;
inline constexpr int kNumAtomSymbols = 4;
inline constexpr int kCaAtomIdx = 1;  // ATOM_TYPES[1] == "CA"
inline constexpr int kCSymbolIdx = 1; // ATOM_SYMBOLS[1] == "C"

inline const std::array<const char*, kNumAtomTypes>& atom_types_table() {
    static const std::array<const char*, kNumAtomTypes> tbl = {
        "N",   "CA",  "C",   "O",   "CB",  "CG",  "CG1", "CG2", "OG",  "OG1",
        "SG",  "CD",  "CD1", "CD2", "ND1", "ND2", "OD1", "OD2", "SD",  "CE",
        "CE1", "CE2", "CE3", "NE",  "NE1", "NE2", "OE1", "OE2", "CH2", "NH1",
        "NH2", "OH",  "CZ",  "CZ2", "CZ3", "NZ",  "OXT"
    };
    return tbl;
}

inline const std::array<const char*, kNumAtomSymbols>& atom_symbols_table() {
    static const std::array<const char*, kNumAtomSymbols> tbl = {"N", "C", "O", "S"};
    return tbl;
}

inline const std::array<const char*, kNumRestypes>& protein_restypes_table() {
    static const std::array<const char*, kNumRestypes> tbl = {
        "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
        "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"
    };
    return tbl;
}

inline const char* protein_restype_1letter() {
    return "ARNDCQEGHILKMFPSTWYV";
}

inline int find_restype_idx(const std::string& name3) {
    const auto& tbl = protein_restypes_table();
    for (int i = 0; i < kNumRestypes; ++i) {
        if (name3 == tbl[i]) return i;
    }
    return -1;
}

inline int find_atom_type_idx(const std::string& atom_name) {
    const auto& tbl = atom_types_table();
    for (int i = 0; i < kNumAtomTypes; ++i) {
        if (atom_name == tbl[i]) return i;
    }
    return -1;
}

inline int find_atom_symbol_idx(char sym) {
    switch (sym) {
        case 'N': return 0;
        case 'C': return 1;
        case 'O': return 2;
        case 'S': return 3;
        default: return -1;
    }
}

inline const std::vector<std::string>& aa_atom_names(const std::string& resname) {
    static const std::unordered_map<std::string, std::vector<std::string>> tbl = {
        {"ALA", {"N", "CA", "C", "O", "CB"}},
        {"ARG", {"N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"}},
        {"ASN", {"N", "CA", "C", "O", "CB", "CG", "OD1", "ND2"}},
        {"ASP", {"N", "CA", "C", "O", "CB", "CG", "OD1", "OD2"}},
        {"CYS", {"N", "CA", "C", "O", "CB", "SG"}},
        {"GLN", {"N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "NE2"}},
        {"GLU", {"N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2"}},
        {"GLY", {"N", "CA", "C", "O"}},
        {"HIS", {"N", "CA", "C", "O", "CB", "CG", "ND1", "CD2", "CE1", "NE2"}},
        {"ILE", {"N", "CA", "C", "O", "CB", "CG1", "CG2", "CD1"}},
        {"LEU", {"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2"}},
        {"LYS", {"N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ"}},
        {"MET", {"N", "CA", "C", "O", "CB", "CG", "SD", "CE"}},
        {"PHE", {"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"}},
        {"PRO", {"N", "CA", "C", "O", "CB", "CG", "CD"}},
        {"SER", {"N", "CA", "C", "O", "CB", "OG"}},
        {"THR", {"N", "CA", "C", "O", "CB", "OG1", "CG2"}},
        {"TRP", {"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"}},
        {"TYR", {"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"}},
        {"VAL", {"N", "CA", "C", "O", "CB", "CG1", "CG2"}},
        {"UNK", {"N", "CA", "C", "O"}},
    };
    auto it = tbl.find(resname);
    if (it != tbl.end()) return it->second;
    return tbl.at("UNK");
}

// ============================================================================
// Configuration & Sampler Parameters
// ============================================================================

struct Genie3Config {
    int c_s = 384;
    int c_z = 128;
    int c_s_input = 1158;
    int n_pair_layers = 5;
    int n_struct_layers = 8;
    int n_global_token = 10;
    int n_head_ipa = 12;
    int c_hidden_ipa = 16;
    int n_qk_point = 4;
    int n_v_point = 8;
    int n_timestep = 1000;
    int c_seq_hidden = 256;
    int max_n_res = 256;
    int max_n_chain = 4;
    int max_rel_index = 32;
    int max_rel_chain = 2;
    int dist_no_bins = 65;
    float dist_bin_min = 0.0f;
    float dist_bin_max = 32.0f;
};

struct Genie3SamplerParams {
    std::string sampler = "ddim";  // "ddim" or "ddpm"
    int n_sample_step = 100;
    float direction_scale = 0.8f;  // uncond=0.8, motif=0.1, binder=0.0
    float eta = 1.0f;
    float noise_scale = 1.0f;
    int n_designs = 1;
    int batch_size = 0;            // 0 -> auto (min(n_designs, 8))
    bool predict_sequence = false;
    std::string seq_decoding_order = "all"; // all|max_entropy|min_entropy|random
    float seq_temperature = 0.1f;
    uint64_t seed = 42;
    bool use_graph = true;
};

// ============================================================================
// Per-Token Host Feature Struct (exact mirror of Genie 3 np_features)
// ============================================================================

struct Genie3HostFeatures {
    int N = 0;
    std::vector<int32_t> token_mask;               // [N]
    std::vector<int32_t> token_index;              // [N]
    std::vector<int32_t> residue_index;            // [N]
    std::vector<int32_t> asym_id;                  // [N]
    std::vector<int32_t> sym_id;                   // [N]
    std::vector<int32_t> entity_id;                // [N]
    std::vector<int32_t> is_atomized;              // [N]
    std::vector<int32_t> gt_restype_idx;           // [N], -1 for zero/UNK, 0..19
    std::vector<int32_t> atom_type_idx;            // [N], -1 for zero, 0..36
    std::vector<int32_t> atom_symbol_idx;          // [N], -1 for zero, 0..3
    std::vector<int32_t> gt_atom_mask;             // [N]
    std::vector<float> gt_atom_positions;          // [N * 3]
    std::vector<int32_t> token_struct_mask;        // [N]
    std::vector<int32_t> token_struct_frame_mask;  // [N]
    std::vector<int32_t> token_frame_lindex;       // [N]
    std::vector<int32_t> token_frame_rindex;       // [N]
    std::vector<int32_t> token_frame_cindex_adj;   // [N]
    std::vector<int32_t> token_frame_lindex_adj;   // [N]
    std::vector<int32_t> token_frame_rindex_adj;   // [N]
    std::vector<int32_t> cond_group;               // [N]
    std::vector<int32_t> cond_seq_mask;            // [N]
    std::vector<int32_t> cond_struct_mask;         // [N]
    std::vector<int32_t> cond_struct_frame_mask;   // [N]
    std::vector<int32_t> cond_interface_mask;      // [N]
};

// ============================================================================
// Internal helpers for featurization & PDB I/O
// ============================================================================

namespace detail {

inline std::string trim_str(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

template <typename T>
inline std::vector<T> read_raw_bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Failed to open binary file: " + path);
    std::streamsize sz = f.tellg();
    if (sz < 0 || (sz % static_cast<std::streamsize>(sizeof(T))) != 0) {
        throw std::runtime_error("Invalid binary file size: " + path);
    }
    f.seekg(0, std::ios::beg);
    std::vector<T> out(static_cast<size_t>(sz) / sizeof(T));
    if (!out.empty() && !f.read(reinterpret_cast<char*>(out.data()), sz)) {
        throw std::runtime_error("Failed to read binary file: " + path);
    }
    return out;
}

inline void update_chain_frame_indices(Genie3HostFeatures& f) {
    const int N = f.N;
    std::vector<int32_t> ca_idx;
    for (int i = 0; i < N; ++i) {
        if (f.atom_type_idx[i] == kCaAtomIdx) ca_idx.push_back(i);
    }
    std::unordered_map<int32_t, int> ca_pos;
    for (size_t j = 0; j < ca_idx.size(); ++j) ca_pos[ca_idx[j]] = static_cast<int>(j);

    f.token_frame_lindex.assign(N, -1);
    f.token_frame_rindex.assign(N, -1);
    f.token_frame_cindex_adj.resize(N);
    f.token_frame_lindex_adj.resize(N);
    f.token_frame_rindex_adj.resize(N);

    for (int i = 0; i < N; ++i) {
        if (f.atom_type_idx[i] == kCaAtomIdx) {
            int j = ca_pos.at(i);
            if (j > 0) f.token_frame_lindex[i] = ca_idx[j - 1];
            if (j + 1 < static_cast<int>(ca_idx.size())) f.token_frame_rindex[i] = ca_idx[j + 1];
        } else {
            if (i > 0 && f.residue_index[i - 1] == f.residue_index[i]) {
                f.token_frame_lindex[i] = i - 1;
            }
            if (i + 1 < N && f.residue_index[i] == f.residue_index[i + 1]) {
                f.token_frame_rindex[i] = i + 1;
            }
        }
    }

    for (int i = 0; i < N; ++i) {
        f.token_frame_cindex_adj[i] = i;
        f.token_frame_lindex_adj[i] = f.token_frame_lindex[i];
        f.token_frame_rindex_adj[i] = f.token_frame_rindex[i];
    }

    for (int i = 0; i < N; ++i) {
        bool has_frame = (f.token_frame_lindex[i] != -1) && (f.token_frame_rindex[i] != -1);
        if (!has_frame) {
            if (f.atom_type_idx[i] == kCaAtomIdx) {
                int j = ca_pos.at(i);
                if (j == 0 && f.token_frame_rindex[i] != -1) {
                    int r = f.token_frame_rindex[i];
                    f.token_frame_lindex_adj[i] = f.token_frame_lindex[r];
                    f.token_frame_rindex_adj[i] = f.token_frame_rindex[r];
                    f.token_frame_cindex_adj[i] = r;
                } else if (f.token_frame_lindex[i] != -1) {
                    int l = f.token_frame_lindex[i];
                    f.token_frame_lindex_adj[i] = f.token_frame_lindex[l];
                    f.token_frame_rindex_adj[i] = f.token_frame_rindex[l];
                    f.token_frame_cindex_adj[i] = l;
                }
            } else if (i > 0) {
                f.token_frame_lindex_adj[i] = f.token_frame_lindex_adj[i - 1];
                f.token_frame_rindex_adj[i] = f.token_frame_rindex_adj[i - 1];
                f.token_frame_cindex_adj[i] = f.token_frame_cindex_adj[i - 1];
            }
        }
    }

    f.token_struct_mask = f.gt_atom_mask;
    f.token_struct_frame_mask.assign(N, 0);
    for (int i = 0; i < N; ++i) {
        int c = f.token_frame_cindex_adj[i];
        int l = f.token_frame_lindex_adj[i];
        int r = f.token_frame_rindex_adj[i];
        if (c >= 0 && l >= 0 && r >= 0 &&
            f.gt_atom_mask[c] && f.gt_atom_mask[l] && f.gt_atom_mask[r]) {
            f.token_struct_frame_mask[i] = 1;
        }
    }

    f.cond_struct_frame_mask.assign(N, 0);
    for (int i = 0; i < N; ++i) {
        int l = f.token_frame_lindex[i];
        int r = f.token_frame_rindex[i];
        if (l >= 0 && r >= 0 &&
            f.cond_struct_mask[i] && f.cond_struct_mask[l] && f.cond_struct_mask[r]) {
            f.cond_struct_frame_mask[i] = 1;
        }
    }
}

inline void apply_token_index_offset(Genie3HostFeatures& f, int32_t off) {
    for (int i = 0; i < f.N; ++i) {
        f.token_index[i] += off;
        if (f.token_frame_lindex[i] != -1) f.token_frame_lindex[i] += off;
        if (f.token_frame_rindex[i] != -1) f.token_frame_rindex[i] += off;
        if (f.token_frame_cindex_adj[i] != -1) f.token_frame_cindex_adj[i] += off;
        if (f.token_frame_lindex_adj[i] != -1) f.token_frame_lindex_adj[i] += off;
        if (f.token_frame_rindex_adj[i] != -1) f.token_frame_rindex_adj[i] += off;
    }
}

inline Genie3HostFeatures concat_features(const std::vector<Genie3HostFeatures>& parts) {
    Genie3HostFeatures out;
    for (const auto& p : parts) {
        out.N += p.N;
        auto app = [](auto& dst, const auto& src) {
            dst.insert(dst.end(), src.begin(), src.end());
        };
        app(out.token_mask, p.token_mask);
        app(out.token_index, p.token_index);
        app(out.residue_index, p.residue_index);
        app(out.asym_id, p.asym_id);
        app(out.sym_id, p.sym_id);
        app(out.entity_id, p.entity_id);
        app(out.is_atomized, p.is_atomized);
        app(out.gt_restype_idx, p.gt_restype_idx);
        app(out.atom_type_idx, p.atom_type_idx);
        app(out.atom_symbol_idx, p.atom_symbol_idx);
        app(out.gt_atom_mask, p.gt_atom_mask);
        app(out.gt_atom_positions, p.gt_atom_positions);
        app(out.token_struct_mask, p.token_struct_mask);
        app(out.token_struct_frame_mask, p.token_struct_frame_mask);
        app(out.token_frame_lindex, p.token_frame_lindex);
        app(out.token_frame_rindex, p.token_frame_rindex);
        app(out.token_frame_cindex_adj, p.token_frame_cindex_adj);
        app(out.token_frame_lindex_adj, p.token_frame_lindex_adj);
        app(out.token_frame_rindex_adj, p.token_frame_rindex_adj);
        app(out.cond_group, p.cond_group);
        app(out.cond_seq_mask, p.cond_seq_mask);
        app(out.cond_struct_mask, p.cond_struct_mask);
        app(out.cond_struct_frame_mask, p.cond_struct_frame_mask);
        app(out.cond_interface_mask, p.cond_interface_mask);
    }
    return out;
}

inline void center_ca(Genie3HostFeatures& f, const std::string& mode) {
    double cx = 0.0, cy = 0.0, cz = 0.0;
    int cnt = 0;
    for (int i = 0; i < f.N; ++i) {
        if (!f.gt_atom_mask[i] || f.atom_type_idx[i] != kCaAtomIdx) continue;
        if (mode == "first" && f.asym_id[i] != 0) continue;
        if (mode == "nonfirst" && f.asym_id[i] <= 0) continue;
        cx += f.gt_atom_positions[i * 3 + 0];
        cy += f.gt_atom_positions[i * 3 + 1];
        cz += f.gt_atom_positions[i * 3 + 2];
        ++cnt;
    }
    if (cnt == 0) return;
    float mx = static_cast<float>(cx / cnt);
    float my = static_cast<float>(cy / cnt);
    float mz = static_cast<float>(cz / cnt);
    for (int i = 0; i < f.N; ++i) {
        if (f.gt_atom_mask[i]) {
            f.gt_atom_positions[i * 3 + 0] -= mx;
            f.gt_atom_positions[i * 3 + 1] -= my;
            f.gt_atom_positions[i * 3 + 2] -= mz;
        } else {
            f.gt_atom_positions[i * 3 + 0] = 0.0f;
            f.gt_atom_positions[i * 3 + 1] = 0.0f;
            f.gt_atom_positions[i * 3 + 2] = 0.0f;
        }
    }
}

struct ParsedAtom {
    std::string name;
    char symbol = 'C';
    float x = 0.0f, y = 0.0f, z = 0.0f;
};

struct ParsedResidue {
    std::string name;
    int index = 0;
    std::unordered_map<std::string, ParsedAtom> atoms;
};

struct ParsedChain {
    char id = 'A';
    std::vector<ParsedResidue> residues;
};

inline std::vector<ParsedChain> parse_pdb_text_or_file(const std::string& path_or_text) {
    std::string text;
    if (path_or_text.find('\n') != std::string::npos ||
        path_or_text.rfind("ATOM", 0) == 0 ||
        path_or_text.rfind("REMARK", 0) == 0 ||
        path_or_text.rfind("HEADER", 0) == 0) {
        text = path_or_text;
    } else {
        std::ifstream ifs(path_or_text);
        if (!ifs) throw std::runtime_error("Failed to open PDB file: " + path_or_text);
        std::ostringstream oss;
        oss << ifs.rdbuf();
        text = oss.str();
    }

    std::vector<ParsedChain> chains;
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
        if (line.size() < 54 || line.compare(0, 4, "ATOM") != 0) continue;
        char alt = line[16];
        if (alt != ' ' && alt != 'A') continue;
        std::string atom_name = trim_str(line.substr(12, 4));
        std::string res_name = trim_str(line.substr(17, 3));
        char chain_id = line[21];
        int res_idx = std::stoi(trim_str(line.substr(22, 4)));
        float x = std::stof(line.substr(30, 8));
        float y = std::stof(line.substr(38, 8));
        float z = std::stof(line.substr(46, 8));
        char sym = atom_name.empty() ? 'C' : atom_name[0];
        if (line.size() >= 78) {
            std::string e = trim_str(line.substr(76, 2));
            if (!e.empty()) sym = e[0];
        }

        if (chains.empty() || chains.back().id != chain_id) {
            chains.push_back(ParsedChain{chain_id, {}});
        }
        auto& ch = chains.back();
        if (ch.residues.empty() || ch.residues.back().index != res_idx) {
            ch.residues.push_back(ParsedResidue{res_name, res_idx, {}});
        }
        ch.residues.back().atoms[atom_name] = ParsedAtom{atom_name, sym, x, y, z};
    }
    if (chains.empty()) {
        throw std::runtime_error("No ATOM records found in PDB input");
    }
    return chains;
}

inline Genie3HostFeatures build_chain_features(
    const ParsedChain& chain,
    int asym_id, int sym_id, int entity_id,
    const std::vector<int>& res_cond_group,
    const std::vector<int>& res_atomize,
    const std::vector<int>& res_inc_bb,
    const std::vector<int>& res_inc_sc,
    const std::vector<int>& res_iface,
    int token_index_offset) {
    Genie3HostFeatures f;
    if (chain.residues.empty()) return f;
    int res_offset = 1 - chain.residues[0].index;

    for (size_t i = 0; i < chain.residues.size(); ++i) {
        const auto& res = chain.residues[i];
        int ridx = find_restype_idx(res.name);
        const std::string& canonical = (ridx >= 0) ? std::string(protein_restypes_table()[ridx]) : std::string("UNK");
        const auto& atom_list = aa_atom_names(canonical);
        bool is_cond = res_cond_group[i] > 0;
        bool atomize = is_cond && (res_atomize[i] != 0) && (ridx >= 0);

        auto push_atom = [&](const std::string& aname, int cond_struct_flag) {
            f.token_mask.push_back(1);
            f.token_index.push_back(f.N);
            f.residue_index.push_back(res.index + res_offset);
            f.asym_id.push_back(asym_id);
            f.sym_id.push_back(sym_id);
            f.entity_id.push_back(entity_id);
            f.is_atomized.push_back(atomize ? 1 : 0);
            f.gt_restype_idx.push_back(ridx);
            f.atom_type_idx.push_back(find_atom_type_idx(aname));
            auto ait = res.atoms.find(aname);
            if (ait != res.atoms.end()) {
                f.atom_symbol_idx.push_back(find_atom_symbol_idx(ait->second.symbol));
                f.gt_atom_mask.push_back(1);
                f.gt_atom_positions.push_back(ait->second.x);
                f.gt_atom_positions.push_back(ait->second.y);
                f.gt_atom_positions.push_back(ait->second.z);
                f.cond_struct_mask.push_back(cond_struct_flag ? 1 : 0);
            } else {
                f.atom_symbol_idx.push_back(-1);
                f.gt_atom_mask.push_back(0);
                f.gt_atom_positions.push_back(0.0f);
                f.gt_atom_positions.push_back(0.0f);
                f.gt_atom_positions.push_back(0.0f);
                f.cond_struct_mask.push_back(0);
            }
            f.cond_group.push_back(is_cond ? res_cond_group[i] : 0);
            f.cond_seq_mask.push_back(is_cond ? 1 : 0);
            f.cond_interface_mask.push_back(is_cond ? res_iface[i] : 0);
            ++f.N;
        };

        // Always add CA first (atom_list[1])
        push_atom("CA", is_cond ? res_inc_bb[i] : 0);
        // Sidechain atoms (indices 4..) if atomized
        if (atomize && atom_list.size() > 4) {
            for (size_t a = 4; a < atom_list.size(); ++a) {
                push_atom(atom_list[a], res_inc_sc[i]);
            }
        }
    }

    update_chain_frame_indices(f);
    if (token_index_offset != 0) apply_token_index_offset(f, token_index_offset);
    return f;
}

} // namespace detail

// ============================================================================
// Public Featurizers (Unconditional, Binder, Motif, Binary Fixture)
// ============================================================================

inline Genie3HostFeatures build_unconditional_features(int length) {
    if (length < 3) {
        throw std::runtime_error("Genie 3 requires length >= 3 (got " + std::to_string(length) + ")");
    }
    Genie3HostFeatures f;
    f.N = length;
    f.token_mask.assign(length, 1);
    f.token_index.resize(length);
    f.residue_index.resize(length);
    for (int i = 0; i < length; ++i) {
        f.token_index[i] = i;
        f.residue_index[i] = i + 1;
    }
    f.asym_id.assign(length, 0);
    f.sym_id.assign(length, 0);
    f.entity_id.assign(length, 0);
    f.is_atomized.assign(length, 0);
    f.gt_restype_idx.assign(length, -1);
    f.atom_type_idx.assign(length, kCaAtomIdx);
    f.atom_symbol_idx.assign(length, kCSymbolIdx);
    f.gt_atom_mask.assign(length, 1);
    f.gt_atom_positions.assign(static_cast<size_t>(length) * 3, 0.0f);
    f.cond_group.assign(length, 0);
    f.cond_seq_mask.assign(length, 0);
    f.cond_struct_mask.assign(length, 0);
    f.cond_struct_frame_mask.assign(length, 0);
    f.cond_interface_mask.assign(length, 0);

    detail::update_chain_frame_indices(f);
    return f;
}

inline std::unordered_map<char, std::unordered_set<int>> parse_hotspots_spec(
    const std::vector<std::string>& hotspots) {
    std::unordered_map<char, std::unordered_set<int>> out;
    for (const auto& raw : hotspots) {
        std::string s = detail::trim_str(raw);
        if (s.empty()) continue;
        // Accepts "A42", "A:42", "A42-45"
        char ch = s[0];
        size_t pos = 1;
        if (pos < s.size() && s[pos] == ':') ++pos;
        std::string rest = s.substr(pos);
        size_t dash = rest.find('-');
        if (dash == std::string::npos) {
            out[ch].insert(std::stoi(rest));
        } else {
            int a = std::stoi(rest.substr(0, dash));
            int b = std::stoi(rest.substr(dash + 1));
            for (int r = a; r <= b; ++r) out[ch].insert(r);
        }
    }
    return out;
}

inline Genie3HostFeatures build_binder_features(
    const std::string& target_pdb_or_path,
    int binder_length,
    const std::vector<std::string>& hotspots,
    bool atom14 = true) {
    Genie3HostFeatures binder = build_unconditional_features(binder_length);
    int chain_offset = 1;
    int token_offset = binder.N;
    int cond_group_offset = 0;

    auto chains = detail::parse_pdb_text_or_file(target_pdb_or_path);
    auto hs_map = parse_hotspots_spec(hotspots);

    std::vector<Genie3HostFeatures> parts;
    parts.push_back(std::move(binder));

    for (size_t ci = 0; ci < chains.size(); ++ci) {
        const auto& ch = chains[ci];
        int nr = static_cast<int>(ch.residues.size());
        std::vector<int> cg(nr, 1 + cond_group_offset);
        std::vector<int> iface(nr, 0);
        std::vector<int> atomize(nr, 0);
        std::vector<int> inc_bb(nr, 1);
        std::vector<int> inc_sc(nr, 0);
        auto it = hs_map.find(ch.id);
        for (int r = 0; r < nr; ++r) {
            if (it != hs_map.end() && it->second.count(ch.residues[r].index)) {
                iface[r] = 1;
                atomize[r] = atom14 ? 1 : 0;
                inc_sc[r] = atom14 ? 1 : 0;
            }
        }
        auto cf = detail::build_chain_features(
            ch,
            static_cast<int>(ci) + chain_offset,
            0,
            static_cast<int>(ci) + chain_offset,
            cg, atomize, inc_bb, inc_sc, iface, token_offset);
        token_offset += cf.N;
        parts.push_back(std::move(cf));
    }

    Genie3HostFeatures full = detail::concat_features(parts);
    detail::center_ca(full, "nonfirst");
    return full;
}

// Build motif scaffolding features from a PDB (with motif segments) and a contig string
// like "15,A10-20,20,A35-45,15" (scaffold integer lengths + chain:start-end motif ranges,
// optionally with group suffix like "A10-20:2" for multi-group motifs).
inline Genie3HostFeatures build_motif_features(
    const std::string& motif_pdb_or_path,
    const std::string& contig,
    bool atom14 = true) {
    auto chains = detail::parse_pdb_text_or_file(motif_pdb_or_path);
    std::unordered_map<char, const detail::ParsedChain*> chain_map;
    for (const auto& ch : chains) chain_map[ch.id] = &ch;

    Genie3HostFeatures f;
    int total_res = 0;

    std::istringstream iss(contig);
    std::string seg;
    while (std::getline(iss, seg, ',')) {
        seg = detail::trim_str(seg);
        if (seg.empty()) continue;
        bool is_num = std::all_of(seg.begin(), seg.end(), [](unsigned char c) { return std::isdigit(c); });
        if (is_num) {
            int n_scaf = std::stoi(seg);
            for (int k = 0; k < n_scaf; ++k) {
                ++total_res;
                f.token_mask.push_back(1);
                f.token_index.push_back(f.N);
                f.residue_index.push_back(total_res);
                f.asym_id.push_back(0);
                f.sym_id.push_back(0);
                f.entity_id.push_back(0);
                f.is_atomized.push_back(0);
                f.gt_restype_idx.push_back(-1);
                f.atom_type_idx.push_back(kCaAtomIdx);
                f.atom_symbol_idx.push_back(kCSymbolIdx);
                f.gt_atom_mask.push_back(1);
                f.gt_atom_positions.push_back(0.0f);
                f.gt_atom_positions.push_back(0.0f);
                f.gt_atom_positions.push_back(0.0f);
                f.cond_group.push_back(0);
                f.cond_seq_mask.push_back(0);
                f.cond_struct_mask.push_back(0);
                f.cond_interface_mask.push_back(0);
                ++f.N;
            }
        } else {
            // Format: "<Chain><Start>-<End>[:<group_id>]"
            int group_id = 1;
            size_t colon = seg.find(':');
            if (colon != std::string::npos) {
                group_id = std::stoi(seg.substr(colon + 1));
                seg = seg.substr(0, colon);
            }
            char ch_id = seg[0];
            size_t dash = seg.find('-', 1);
            int rstart = std::stoi(seg.substr(1, dash == std::string::npos ? std::string::npos : dash - 1));
            int rend = (dash == std::string::npos) ? rstart : std::stoi(seg.substr(dash + 1));
            auto cit = chain_map.find(ch_id);
            if (cit == chain_map.end()) {
                throw std::runtime_error(std::string("Motif chain not found in PDB: ") + ch_id);
            }
            for (const auto& res : cit->second->residues) {
                if (res.index < rstart || res.index > rend) continue;
                ++total_res;
                int ridx = find_restype_idx(res.name);
                const std::string& canonical = (ridx >= 0) ? std::string(protein_restypes_table()[ridx]) : std::string("UNK");
                const auto& atom_list = aa_atom_names(canonical);
                bool do_atomize = atom14 && (ridx >= 0);

                auto push_motif_atom = [&](const std::string& aname) {
                    f.token_mask.push_back(1);
                    f.token_index.push_back(f.N);
                    f.residue_index.push_back(total_res);
                    f.asym_id.push_back(0);
                    f.sym_id.push_back(0);
                    f.entity_id.push_back(0);
                    f.is_atomized.push_back(do_atomize ? 1 : 0);
                    f.gt_restype_idx.push_back(ridx);
                    f.atom_type_idx.push_back(find_atom_type_idx(aname));
                    auto ait = res.atoms.find(aname);
                    if (ait != res.atoms.end()) {
                        f.atom_symbol_idx.push_back(find_atom_symbol_idx(ait->second.symbol));
                        f.gt_atom_mask.push_back(1);
                        f.gt_atom_positions.push_back(ait->second.x);
                        f.gt_atom_positions.push_back(ait->second.y);
                        f.gt_atom_positions.push_back(ait->second.z);
                        f.cond_struct_mask.push_back(1);
                    } else {
                        f.atom_symbol_idx.push_back(-1);
                        f.gt_atom_mask.push_back(0);
                        f.gt_atom_positions.push_back(0.0f);
                        f.gt_atom_positions.push_back(0.0f);
                        f.gt_atom_positions.push_back(0.0f);
                        f.cond_struct_mask.push_back(0);
                    }
                    f.cond_group.push_back(group_id);
                    f.cond_seq_mask.push_back(ridx >= 0 ? 1 : 0);
                    f.cond_interface_mask.push_back(0);
                    ++f.N;
                };

                push_motif_atom("CA");
                if (do_atomize && atom_list.size() > 4) {
                    for (size_t a = 4; a < atom_list.size(); ++a) {
                        push_motif_atom(atom_list[a]);
                    }
                }
            }
        }
    }
    detail::update_chain_frame_indices(f);
    return f;
}

inline Genie3HostFeatures load_genie3_fixture(const std::string& dir) {
    Genie3HostFeatures f;
    f.token_mask = detail::read_raw_bin<int32_t>(dir + "/token_mask.i32");
    f.N = static_cast<int>(f.token_mask.size());
    f.token_index = detail::read_raw_bin<int32_t>(dir + "/token_index.i32");
    f.residue_index = detail::read_raw_bin<int32_t>(dir + "/residue_index.i32");
    f.asym_id = detail::read_raw_bin<int32_t>(dir + "/asym_id.i32");
    f.sym_id = detail::read_raw_bin<int32_t>(dir + "/sym_id.i32");
    f.entity_id = detail::read_raw_bin<int32_t>(dir + "/entity_id.i32");
    f.is_atomized = detail::read_raw_bin<int32_t>(dir + "/is_atomized.i32");
    f.gt_restype_idx = detail::read_raw_bin<int32_t>(dir + "/gt_restype_idx.i32");
    f.atom_type_idx = detail::read_raw_bin<int32_t>(dir + "/atom_type_idx.i32");
    f.atom_symbol_idx = detail::read_raw_bin<int32_t>(dir + "/atom_symbol_idx.i32");
    f.gt_atom_mask = detail::read_raw_bin<int32_t>(dir + "/gt_atom_mask.i32");
    f.gt_atom_positions = detail::read_raw_bin<float>(dir + "/gt_atom_positions.f32");
    f.token_struct_mask = detail::read_raw_bin<int32_t>(dir + "/token_struct_mask.i32");
    f.token_struct_frame_mask = detail::read_raw_bin<int32_t>(dir + "/token_struct_frame_mask.i32");
    f.token_frame_lindex = detail::read_raw_bin<int32_t>(dir + "/token_frame_lindex.i32");
    f.token_frame_rindex = detail::read_raw_bin<int32_t>(dir + "/token_frame_rindex.i32");
    f.token_frame_cindex_adj = detail::read_raw_bin<int32_t>(dir + "/token_frame_cindex_adj.i32");
    f.token_frame_lindex_adj = detail::read_raw_bin<int32_t>(dir + "/token_frame_lindex_adj.i32");
    f.token_frame_rindex_adj = detail::read_raw_bin<int32_t>(dir + "/token_frame_rindex_adj.i32");
    f.cond_group = detail::read_raw_bin<int32_t>(dir + "/cond_group.i32");
    f.cond_seq_mask = detail::read_raw_bin<int32_t>(dir + "/cond_seq_mask.i32");
    f.cond_struct_mask = detail::read_raw_bin<int32_t>(dir + "/cond_struct_mask.i32");
    f.cond_struct_frame_mask = detail::read_raw_bin<int32_t>(dir + "/cond_struct_frame_mask.i32");
    f.cond_interface_mask = detail::read_raw_bin<int32_t>(dir + "/cond_interface_mask.i32");
    return f;
}

// Format generated coordinates into Genie 3 PDB string (matching save_np_features_to_pdb)
inline std::string format_genie3_pdb(
    const Genie3HostFeatures& f,
    const float* coords,          // [N * 3]
    const int32_t* pred_restype = nullptr) { // optional [N] (-1 or 0..19)
    double cx = 0.0, cy = 0.0, cz = 0.0;
    int cnt = 0;
    for (int i = 0; i < f.N; ++i) {
        if (f.gt_atom_mask[i] && f.atom_type_idx[i] == kCaAtomIdx) {
            cx += coords[i * 3 + 0];
            cy += coords[i * 3 + 1];
            cz += coords[i * 3 + 2];
            ++cnt;
        }
    }
    if (cnt > 0) { cx /= cnt; cy /= cnt; cz /= cnt; }

    const auto& atbl = atom_types_table();
    const auto& stbl = atom_symbols_table();
    const auto& rtbl = protein_restypes_table();

    std::ostringstream oss;
    char buf[96];
    for (int i = 0; i < f.N; ++i) {
        if (!f.gt_atom_mask[i]) continue;
        const char* aname = (f.atom_type_idx[i] >= 0 && f.atom_type_idx[i] < kNumAtomTypes)
            ? atbl[f.atom_type_idx[i]] : "CA";
        const char* asym = (f.atom_symbol_idx[i] >= 0 && f.atom_symbol_idx[i] < kNumAtomSymbols)
            ? stbl[f.atom_symbol_idx[i]] : "C";
        int ridx = pred_restype ? pred_restype[i] : f.gt_restype_idx[i];
        const char* rname = (ridx >= 0 && ridx < kNumRestypes) ? rtbl[ridx] : "ALA";
        char chain_ch = static_cast<char>('A' + (f.asym_id[i] % 26));
        char grp_ch = (f.cond_group[i] > 0) ? static_cast<char>('A' + (f.cond_group[i] - 1) % 26) : ' ';
        double x = coords[i * 3 + 0] - cx;
        double y = coords[i * 3 + 1] - cy;
        double z = coords[i * 3 + 2] - cz;
        std::snprintf(
            buf, sizeof(buf),
            "ATOM  %5d  %-3s %3s %c%4d    %8.3f%8.3f%8.3f  1.00  0.00      %c    %s\n",
            i + 1, aname, rname, chain_ch, f.residue_index[i], x, y, z, grp_ch, asym);
        oss << buf;
    }
    oss << "END\n";
    return oss.str();
}

// Extract 1-letter sequence string per CA token (chains separated by ':')
inline std::string extract_sequence_string(
    const Genie3HostFeatures& f,
    const int32_t* pred_restype = nullptr) {
    const char* aa1 = protein_restype_1letter();
    std::string seq;
    int prev_chain = -1;
    for (int i = 0; i < f.N; ++i) {
        if (!f.gt_atom_mask[i] || f.atom_type_idx[i] != kCaAtomIdx) continue;
        if (prev_chain != -1 && f.asym_id[i] != prev_chain) seq.push_back(':');
        prev_chain = f.asym_id[i];
        int ridx = pred_restype ? pred_restype[i] : f.gt_restype_idx[i];
        seq.push_back((ridx >= 0 && ridx < kNumRestypes) ? aa1[ridx] : 'A');
    }
    return seq;
}

} // namespace genie3
} // namespace vprot
