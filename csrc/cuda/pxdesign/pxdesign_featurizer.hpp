#pragma once

#include "pxdesign_types.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vprot {
namespace pxdesign {

namespace detail {

inline std::string trim_ws(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

inline std::string to_upper(std::string s) {
    for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return s;
}

template <typename T>
inline std::vector<T> read_raw_bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Failed to open binary file: " + path);
    std::streamoff pos = f.tellg();
    if (pos < 0) throw std::runtime_error("Failed to determine file size: " + path);
    size_t nbytes = static_cast<size_t>(pos);
    if (nbytes > (1ULL << 30)) throw std::runtime_error("Binary file exceeds 1 GiB limit: " + path);
    if (nbytes % sizeof(T) != 0) {
        throw std::runtime_error("Binary file size not divisible by element size: " + path);
    }
    f.seekg(0, std::ios::beg);
    std::vector<T> out(nbytes / sizeof(T));
    if (nbytes > 0) {
        f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(nbytes));
        if (!f) throw std::runtime_error("Short read on binary file: " + path);
    }
    return out;
}

inline int restype_name_to_idx(const std::string& res_raw) {
    static const std::unordered_map<std::string, int> kMap = {
        {"ALA", 0},  {"ARG", 1},  {"ASN", 2},  {"ASP", 3},  {"CYS", 4},
        {"GLN", 5},  {"GLU", 6},  {"GLY", 7},  {"HIS", 8},  {"ILE", 9},
        {"LEU", 10}, {"LYS", 11}, {"MET", 12}, {"PHE", 13}, {"PRO", 14},
        {"SER", 15}, {"THR", 16}, {"TRP", 17}, {"TYR", 18}, {"VAL", 19},
        {"UNK", 20}, {"A", 21},   {"G", 22},   {"C", 23},   {"U", 24},
        {"N", 25},   {"DA", 26},  {"DG", 27},  {"DC", 28},  {"DT", 29},
        {"DN", 30},  {"-", 31},   {"XPB", 32}, {"XPA", 33}, {"RBB", 34},
        {"RAA", 35},
    };
    std::string k = to_upper(trim_ws(res_raw));
    auto it = kMap.find(k);
    if (it != kMap.end()) return it->second;
    if (k == "MSE") return 12; // selenomethionine -> MET
    if (k == "HID" || k == "HIE" || k == "HIP") return 8;
    return 20; // UNK
}

inline int element_symbol_to_z0(const std::string& elem_raw, const std::string& atom_name) {
    static const std::unordered_map<std::string, int> kElem = {
        {"H", 0},   {"HE", 1},  {"LI", 2},  {"BE", 3},  {"B", 4},   {"C", 5},   {"N", 6},   {"O", 7},
        {"F", 8},   {"NE", 9},  {"NA", 10}, {"MG", 11}, {"AL", 12}, {"SI", 13}, {"P", 14},  {"S", 15},
        {"CL", 16}, {"AR", 17}, {"K", 18},  {"CA", 19}, {"MN", 24}, {"FE", 25}, {"CO", 26}, {"NI", 27},
        {"CU", 28}, {"ZN", 29}, {"SE", 33}, {"BR", 34}, {"I", 52},
    };
    std::string e = to_upper(trim_ws(elem_raw));
    auto it = kElem.find(e);
    if (it != kElem.end()) return it->second;
    std::string a = to_upper(trim_ws(atom_name));
    if (!a.empty()) {
        std::string first1(1, a[0]);
        auto it1 = kElem.find(first1);
        if (it1 != kElem.end()) return it1->second;
    }
    return 5; // default C
}

inline void encode_atom_name_chars(const std::string& atom_name, float* dst256) {
    for (int i = 0; i < 256; ++i) dst256[i] = 0.0f;
    std::string padded = atom_name;
    if (padded.size() > 4) padded.resize(4);
    while (padded.size() < 4) padded.push_back(' ');
    for (int pos = 0; pos < 4; ++pos) {
        int code = static_cast<unsigned char>(padded[pos]) - 32;
        if (code >= 0 && code < 64) {
            dst256[pos * 64 + code] = 1.0f;
        }
    }
}

// Parse hotspot string like "A:42,A:45,B:12" or "42,45" (empty chain matches first target chain)
inline std::set<std::pair<std::string, int>> parse_hotspots(const std::string& spec,
                                                            const std::string& default_chain) {
    std::set<std::pair<std::string, int>> out;
    if (spec.empty()) return out;
    std::stringstream ss(spec);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        tok = trim_ws(tok);
        if (tok.empty()) continue;
        auto colon = tok.find(':');
        if (colon != std::string::npos) {
            std::string ch = trim_ws(tok.substr(0, colon));
            int rid = std::stoi(trim_ws(tok.substr(colon + 1)));
            out.insert({ch, rid});
        } else if (!tok.empty() && std::isalpha(static_cast<unsigned char>(tok[0]))) {
            std::string ch(1, tok[0]);
            int rid = std::stoi(trim_ws(tok.substr(1)));
            out.insert({ch, rid});
        } else {
            out.insert({default_chain, std::stoi(tok)});
        }
    }
    return out;
}

inline std::set<std::string> parse_chain_filter(const std::string& spec) {
    std::set<std::string> out;
    if (spec.empty()) return out;
    std::stringstream ss(spec);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        tok = trim_ws(tok);
        if (!tok.empty()) out.insert(tok);
    }
    return out;
}

}  // namespace detail

// Load exact binary fixture directory (written by tests/oracle_pxdesign.py)
inline PxDesignHostInputs load_pxdesign_fixture(const std::string& dir) {
    PxDesignHostInputs in;
    std::ifstream mf(dir + "/meta.txt");
    if (!mf) throw std::runtime_error("Missing meta.txt in fixture dir: " + dir);
    std::string key;
    while (mf >> key) {
        if (key == "N_atom") mf >> in.N_atom;
        else if (key == "N_token") mf >> in.N_token;
        else {
            std::string dummy;
            std::getline(mf, dummy);
        }
    }
    if (in.N_atom <= 0 || in.N_token <= 0) {
        throw std::runtime_error("Invalid N_atom/N_token in " + dir + "/meta.txt");
    }

    in.ref_pos = detail::read_raw_bin<float>(dir + "/ref_pos.f32");
    in.ref_charge = detail::read_raw_bin<float>(dir + "/ref_charge.f32");
    in.ref_mask = detail::read_raw_bin<float>(dir + "/ref_mask.f32");
    in.ref_element = detail::read_raw_bin<float>(dir + "/ref_element.f32");
    in.ref_atom_name_chars = detail::read_raw_bin<float>(dir + "/ref_atom_name_chars.f32");
    in.ref_space_uid = detail::read_raw_bin<int32_t>(dir + "/ref_space_uid.i32");
    in.atom_to_token_idx = detail::read_raw_bin<int32_t>(dir + "/atom_to_token_idx.i32");

    in.restype = detail::read_raw_bin<float>(dir + "/restype.f32");
    in.plddt = detail::read_raw_bin<float>(dir + "/plddt.f32");
    in.hotspot = detail::read_raw_bin<float>(dir + "/hotspot.f32");
    in.add_feat1 = detail::read_raw_bin<float>(dir + "/add_feat1.f32");
    in.add_feat2 = detail::read_raw_bin<float>(dir + "/add_feat2.f32");
    in.asym_id = detail::read_raw_bin<int32_t>(dir + "/asym_id.i32");
    in.residue_index = detail::read_raw_bin<int32_t>(dir + "/residue_index.i32");
    in.entity_id = detail::read_raw_bin<int32_t>(dir + "/entity_id.i32");
    in.sym_id = detail::read_raw_bin<int32_t>(dir + "/sym_id.i32");
    in.token_index = detail::read_raw_bin<int32_t>(dir + "/token_index.i32");

    in.conditional_templ = detail::read_raw_bin<int32_t>(dir + "/conditional_templ.i32");
    in.conditional_templ_mask = detail::read_raw_bin<int32_t>(dir + "/conditional_templ_mask.i32");

    // Populate synthetic atom_meta if optional atoms.tsv is absent
    in.atom_meta.resize(static_cast<size_t>(in.N_atom));
    std::ifstream af(dir + "/atoms.tsv");
    if (af) {
        for (int i = 0; i < in.N_atom; ++i) {
            int is_des = 0;
            if (!(af >> in.atom_meta[i].chain_id >> in.atom_meta[i].res_id >>
                  in.atom_meta[i].res_name >> in.atom_meta[i].atom_name >>
                  in.atom_meta[i].element >> is_des)) {
                break;
            }
            in.atom_meta[i].is_designed = (is_des != 0);
        }
    } else {
        for (int i = 0; i < in.N_atom; ++i) {
            int t = in.atom_to_token_idx[i];
            in.atom_meta[i].chain_id = std::string(1, static_cast<char>('A' + (in.asym_id[t] % 26)));
            in.atom_meta[i].res_id = in.residue_index[t] + 1;
            in.atom_meta[i].res_name = "GLY";
            in.atom_meta[i].atom_name = "CA";
            in.atom_meta[i].element = "C";
            in.atom_meta[i].is_designed = (in.restype[static_cast<size_t>(t) * 36 + 32] > 0.5f);
        }
    }
    return in;
}

// Standalone native C++ PDB + binder-length featurizer (zero Python dependencies!)
inline PxDesignHostInputs featurize_pdb_for_pxdesign(
    const std::string& target_pdb_path,
    int binder_length,
    const std::string& hotspots_spec = "",
    const std::string& chains_spec = "") {
    if (binder_length <= 0 || binder_length > 2048) {
        throw std::runtime_error("binder_length must be in [1, 2048]");
    }

    struct RawAtom {
        std::string name;
        std::string elem;
        float x, y, z;
    };
    struct RawResidue {
        std::string chain_id;
        int res_id = 0;
        std::string res_name;
        std::vector<RawAtom> atoms;
        float rep_x = 0.0f, rep_y = 0.0f, rep_z = 0.0f;
        bool has_rep = false;
    };

    auto chain_filter = detail::parse_chain_filter(chains_spec);
    std::vector<RawResidue> target_residues;
    std::map<std::tuple<std::string, int, char>, size_t> res_map;
    std::set<std::string> used_chains;

    if (!target_pdb_path.empty()) {
        std::ifstream pf(target_pdb_path);
        if (!pf) throw std::runtime_error("Failed to open target PDB: " + target_pdb_path);
        std::string line;
        while (std::getline(pf, line)) {
            if (line.size() < 54) continue;
            if (line.compare(0, 6, "ATOM  ") != 0) continue;
            char alt = line[16];
            if (alt != ' ' && alt != 'A') continue;
            std::string aname = detail::trim_ws(line.substr(12, 4));
            std::string rname = detail::trim_ws(line.substr(17, 3));
            std::string ch = detail::trim_ws(line.substr(21, 1));
            if (ch.empty()) ch = "A";
            if (!chain_filter.empty() && !chain_filter.count(ch)) continue;
            int rid = std::stoi(detail::trim_ws(line.substr(22, 4)));
            char icode = line[26];
            float x = std::stof(line.substr(30, 8));
            float y = std::stof(line.substr(38, 8));
            float z = std::stof(line.substr(46, 8));
            std::string elem = (line.size() >= 78) ? detail::trim_ws(line.substr(76, 2)) : "";
            if (elem.empty() && !aname.empty()) elem = std::string(1, aname[0]);
            if (detail::to_upper(elem) == "H" || (!aname.empty() && aname[0] == 'H')) continue;

            used_chains.insert(ch);
            auto key = std::make_tuple(ch, rid, icode);
            auto it = res_map.find(key);
            if (it == res_map.end()) {
                size_t idx = target_residues.size();
                res_map[key] = idx;
                RawResidue rr;
                rr.chain_id = ch;
                rr.res_id = rid;
                rr.res_name = rname;
                target_residues.push_back(std::move(rr));
                it = res_map.find(key);
            }
            auto& res = target_residues[it->second];
            res.atoms.push_back(RawAtom{aname, elem, x, y, z});
            if (aname == "CB" || (aname == "CA" && !res.has_rep)) {
                res.rep_x = x;
                res.rep_y = y;
                res.rep_z = z;
                res.has_rep = true;
            }
        }
    }

    // Pick binder chain letter not already used by target
    std::string binder_chain = "B";
    for (char c = 'A'; c <= 'Z'; ++c) {
        std::string s(1, c);
        if (!used_chains.count(s)) {
            binder_chain = s;
            break;
        }
    }
    std::string default_hs_chain = target_residues.empty() ? "A" : target_residues[0].chain_id;
    auto hotspot_set = detail::parse_hotspots(hotspots_spec, default_hs_chain);

    // Ideal backbone local conformer for xpb (N, CA, C, O centered at 0)
    static constexpr const char* kBbNames[4] = {"N", "CA", "C", "O"};
    static constexpr const char* kBbElems[4] = {"N", "C", "C", "O"};
    static constexpr float kBbRefPos[4][3] = {
        {-1.458f,  0.000f,  0.000f},
        { 0.000f,  0.000f,  0.000f},
        { 0.528f,  1.426f,  0.000f},
        { 1.727f,  1.653f,  0.000f},
    };
    float bb_cx = 0.0f, bb_cy = 0.0f, bb_cz = 0.0f;
    for (int k = 0; k < 4; ++k) {
        bb_cx += kBbRefPos[k][0] * 0.25f;
        bb_cy += kBbRefPos[k][1] * 0.25f;
        bb_cz += kBbRefPos[k][2] * 0.25f;
    }

    PxDesignHostInputs in;
    const int n_target = static_cast<int>(target_residues.size());
    in.N_token = n_target + binder_length;
    int n_atom = binder_length * 4;
    for (const auto& r : target_residues) n_atom += static_cast<int>(r.atoms.size());
    in.N_atom = n_atom;

    in.ref_pos.assign(static_cast<size_t>(n_atom) * 3, 0.0f);
    in.ref_charge.assign(static_cast<size_t>(n_atom), 0.0f);
    in.ref_mask.assign(static_cast<size_t>(n_atom), 1.0f);
    in.ref_element.assign(static_cast<size_t>(n_atom) * 128, 0.0f);
    in.ref_atom_name_chars.assign(static_cast<size_t>(n_atom) * 256, 0.0f);
    in.ref_space_uid.assign(static_cast<size_t>(n_atom), 0);
    in.atom_to_token_idx.assign(static_cast<size_t>(n_atom), 0);
    in.atom_meta.reserve(static_cast<size_t>(n_atom));

    in.restype.assign(static_cast<size_t>(in.N_token) * 36, 0.0f);
    in.plddt.assign(static_cast<size_t>(in.N_token), 0.0f);
    in.hotspot.assign(static_cast<size_t>(in.N_token), 0.0f);
    in.add_feat1.assign(static_cast<size_t>(in.N_token) * 4, 0.0f);
    in.add_feat2.assign(static_cast<size_t>(in.N_token) * 4, 0.0f);
    in.asym_id.assign(static_cast<size_t>(in.N_token), 0);
    in.residue_index.assign(static_cast<size_t>(in.N_token), 0);
    in.entity_id.assign(static_cast<size_t>(in.N_token), 0);
    in.sym_id.assign(static_cast<size_t>(in.N_token), 0);
    in.token_index.assign(static_cast<size_t>(in.N_token), 0);

    std::unordered_map<std::string, int32_t> chain_to_asym;
    int32_t next_asym = 0;
    int atom_cursor = 0;

    // 1. Target tokens & atoms
    for (int t = 0; t < n_target; ++t) {
        const auto& r = target_residues[t];
        auto cit = chain_to_asym.find(r.chain_id);
        if (cit == chain_to_asym.end()) {
            chain_to_asym[r.chain_id] = next_asym++;
            cit = chain_to_asym.find(r.chain_id);
        }
        int32_t aid = cit->second;
        in.asym_id[t] = aid;
        in.entity_id[t] = aid;
        in.sym_id[t] = 0;
        in.residue_index[t] = r.res_id;
        in.token_index[t] = t;
        int rt = detail::restype_name_to_idx(r.res_name);
        in.restype[static_cast<size_t>(t) * 36 + rt] = 1.0f;
        in.add_feat1[static_cast<size_t>(t) * 4 + 0] = 1.0f;
        in.add_feat2[static_cast<size_t>(t) * 4 + 0] = 1.0f;
        if (hotspot_set.count({r.chain_id, r.res_id})) {
            in.hotspot[t] = 1.0f;
        }

        // Mean-center residue coordinates for ref_pos
        float cx = 0.0f, cy = 0.0f, cz = 0.0f;
        for (const auto& a : r.atoms) {
            cx += a.x;
            cy += a.y;
            cz += a.z;
        }
        float inv_n = r.atoms.empty() ? 0.0f : (1.0f / static_cast<float>(r.atoms.size()));
        cx *= inv_n;
        cy *= inv_n;
        cz *= inv_n;

        for (const auto& a : r.atoms) {
            int ai = atom_cursor++;
            in.ref_pos[static_cast<size_t>(ai) * 3 + 0] = a.x - cx;
            in.ref_pos[static_cast<size_t>(ai) * 3 + 1] = a.y - cy;
            in.ref_pos[static_cast<size_t>(ai) * 3 + 2] = a.z - cz;
            int z0 = detail::element_symbol_to_z0(a.elem, a.name);
            in.ref_element[static_cast<size_t>(ai) * 128 + z0] = 1.0f;
            detail::encode_atom_name_chars(a.name, &in.ref_atom_name_chars[static_cast<size_t>(ai) * 256]);
            in.ref_space_uid[ai] = t;
            in.atom_to_token_idx[ai] = t;
            in.atom_meta.push_back(PxDesignAtomMeta{
                r.chain_id, r.res_id, r.res_name, a.name, a.elem, false});
        }
    }

    // 2. Designed binder tokens (restype 32 = xpb, 4 backbone atoms N, CA, C, O)
    int32_t binder_asym = next_asym++;
    for (int b = 0; b < binder_length; ++b) {
        int t = n_target + b;
        in.asym_id[t] = binder_asym;
        in.entity_id[t] = binder_asym;
        in.sym_id[t] = 0;
        in.residue_index[t] = b + 1;
        in.token_index[t] = t;
        in.restype[static_cast<size_t>(t) * 36 + 32] = 1.0f; // xpb
        in.add_feat1[static_cast<size_t>(t) * 4 + 0] = 1.0f;
        in.add_feat2[static_cast<size_t>(t) * 4 + 0] = 1.0f;

        for (int k = 0; k < 4; ++k) {
            int ai = atom_cursor++;
            in.ref_pos[static_cast<size_t>(ai) * 3 + 0] = kBbRefPos[k][0] - bb_cx;
            in.ref_pos[static_cast<size_t>(ai) * 3 + 1] = kBbRefPos[k][1] - bb_cy;
            in.ref_pos[static_cast<size_t>(ai) * 3 + 2] = kBbRefPos[k][2] - bb_cz;
            int z0 = detail::element_symbol_to_z0(kBbElems[k], kBbNames[k]);
            in.ref_element[static_cast<size_t>(ai) * 128 + z0] = 1.0f;
            detail::encode_atom_name_chars(kBbNames[k], &in.ref_atom_name_chars[static_cast<size_t>(ai) * 256]);
            in.ref_space_uid[ai] = t;
            in.atom_to_token_idx[ai] = t;
            in.atom_meta.push_back(PxDesignAtomMeta{
                binder_chain, b + 1, "GLY", kBbNames[k], kBbElems[k], true});
        }
    }

    // 3. Exact 64-bin conditional template distogram ([2.0, 22.0] A, 63 boundaries)
    size_t NN = static_cast<size_t>(in.N_token) * in.N_token;
    in.conditional_templ.assign(NN, 0);
    in.conditional_templ_mask.assign(NN, 0);
    float bounds[63];
    for (int b = 0; b < 63; ++b) {
        bounds[b] = 2.0f + (20.0f * static_cast<float>(b)) / 62.0f;
    }
    for (int i = 0; i < n_target; ++i) {
        if (!target_residues[i].has_rep) continue;
        for (int j = 0; j < n_target; ++j) {
            if (!target_residues[j].has_rep) continue;
            float dx = target_residues[i].rep_x - target_residues[j].rep_x;
            float dy = target_residues[i].rep_y - target_residues[j].rep_y;
            float dz = target_residues[i].rep_z - target_residues[j].rep_z;
            float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
            int bin = 0;
            while (bin < 63 && dist > bounds[bin]) ++bin;
            size_t idx = static_cast<size_t>(i) * in.N_token + j;
            in.conditional_templ[idx] = bin;
            in.conditional_templ_mask[idx] = 1;
        }
    }
    return in;
}

// Write generated coordinates [N_atom, 3] to a standard PDB file
inline void write_pxdesign_pdb(const std::string& path,
                               const std::vector<PxDesignAtomMeta>& meta,
                               const float* coords) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Failed to open PDB for writing: " + path);
    int serial = 1;
    for (size_t i = 0; i < meta.size(); ++i) {
        const auto& m = meta[i];
        char aname[5] = "    ";
        if (m.atom_name.size() < 4) {
            aname[0] = ' ';
            for (size_t k = 0; k < m.atom_name.size(); ++k) aname[k + 1] = m.atom_name[k];
        } else {
            for (size_t k = 0; k < 4; ++k) aname[k] = m.atom_name[k];
        }
        char ch = m.chain_id.empty() ? 'A' : m.chain_id[0];
        char buf[128];
        std::snprintf(
            buf, sizeof(buf),
            "ATOM  %5d %4s %3s %c%4d    %8.3f%8.3f%8.3f  1.00%6.2f          %2s\n",
            serial % 100000,
            aname,
            m.res_name.substr(0, 3).c_str(),
            ch,
            m.res_id % 10000,
            coords[i * 3 + 0],
            coords[i * 3 + 1],
            coords[i * 3 + 2],
            m.is_designed ? 1.00f : 0.00f,
            m.element.substr(0, 2).c_str());
        out << buf;
        ++serial;
    }
    out << "END\n";
    if (!out) throw std::runtime_error("Failed to flush PDB file: " + path);
}

}  // namespace pxdesign
}  // namespace vprot
