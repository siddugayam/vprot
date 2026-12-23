#pragma once

#include "pdb_quiver.hpp"
#include "rfdiff_engine.cuh"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vprot {
namespace rfdiff1 {

// RoseTTAFold / RFdiffusion 22-class AA alphabet: "ARNDCQEGHILKMFPSTWYVXM"
inline int aa3_to_rf(const std::string& aa3) {
    static const std::unordered_map<std::string, int> kMap = {
        {"ALA", 0},  {"ARG", 1},  {"ASN", 2},  {"ASP", 3},  {"CYS", 4},
        {"GLN", 5},  {"GLU", 6},  {"GLY", 7},  {"HIS", 8},  {"ILE", 9},
        {"LEU", 10}, {"LYS", 11}, {"MET", 12}, {"MSE", 12}, {"PHE", 13},
        {"PRO", 14}, {"SER", 15}, {"THR", 16}, {"TRP", 17}, {"TYR", 18},
        {"VAL", 19}, {"UNK", 20}, {"GAP", 20}, {"MAS", 21},
    };
    auto it = kMap.find(aa3);
    return (it != kMap.end()) ? it->second : 20;
}

inline const char* rf_to_aa3(int idx) {
    static const char* kAA3[22] = {
        "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY",
        "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER",
        "THR", "TRP", "TYR", "VAL", "GLY", "GLY",
    };
    if (idx < 0 || idx >= 22) return "GLY";
    return kAA3[idx];
}

struct ParsedPdb {
    std::vector<std::array<std::array<float, 3>, 3>> xyz_bb; // [N, 3, 3] (N, CA, C)
    std::vector<std::array<float, 3>> xyz_o;                 // [N, 3] (O, NaN if absent)
    std::vector<int32_t> seq_rf;                             // [N] (0..21)
    std::vector<std::pair<char, int>> pdb_idx;               // [N] (chain, resnum)
    std::map<std::pair<char, int>, int> idx_lookup;

    int length() const { return static_cast<int>(seq_rf.size()); }
    bool empty() const { return seq_rf.empty(); }
};

inline ParsedPdb parse_pdb_lines_general(const std::vector<std::string>& lines) {
    ParsedPdb out;
    float nanv = std::numeric_limits<float>::quiet_NaN();

    // Pass 1: collect residues by CA atoms (matching RFdiffusion parsers.py:parse_pdb)
    for (const auto& l : lines) {
        if (l.compare(0, 6, "ENDMDL") == 0) break;
        if (l.size() < 54 || l.compare(0, 4, "ATOM") != 0) continue;
        char alt = l[16];
        if (alt != ' ' && alt != 'A' && alt != '1') continue;
        std::string aname = l.substr(12, 4);
        size_t first = aname.find_first_not_of(' ');
        if (first == std::string::npos) continue;
        aname = aname.substr(first, aname.find_last_not_of(' ') - first + 1);
        if (aname != "CA") continue;

        char ch = l[21];
        int resno = 0;
        try {
            resno = std::stoi(l.substr(22, 4));
        } catch (...) {
            continue;
        }
        std::pair<char, int> key{ch, resno};
        if (out.idx_lookup.count(key)) continue;
        int id = static_cast<int>(out.seq_rf.size());
        out.idx_lookup[key] = id;
        out.pdb_idx.push_back(key);
        out.seq_rf.push_back(aa3_to_rf(l.substr(17, 3)));
        out.xyz_bb.push_back({{{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}}});
        out.xyz_o.push_back({nanv, nanv, nanv});
    }

    // Pass 2: fill N, CA, C, O coordinates
    for (const auto& l : lines) {
        if (l.compare(0, 6, "ENDMDL") == 0) break;
        if (l.size() < 54 || l.compare(0, 4, "ATOM") != 0) continue;
        char alt = l[16];
        if (alt != ' ' && alt != 'A' && alt != '1') continue;
        std::string aname = l.substr(12, 4);
        size_t first = aname.find_first_not_of(' ');
        if (first == std::string::npos) continue;
        aname = aname.substr(first, aname.find_last_not_of(' ') - first + 1);
        int aidx = -1;
        if (aname == "N") aidx = 0;
        else if (aname == "CA") aidx = 1;
        else if (aname == "C") aidx = 2;
        else if (aname == "O") aidx = 3;
        else continue;

        char ch = l[21];
        int resno = 0;
        float x = 0.0f, y = 0.0f, z = 0.0f;
        try {
            resno = std::stoi(l.substr(22, 4));
            x = std::stof(l.substr(30, 8));
            y = std::stof(l.substr(38, 8));
            z = std::stof(l.substr(46, 8));
        } catch (...) {
            continue;
        }
        auto it = out.idx_lookup.find({ch, resno});
        if (it == out.idx_lookup.end()) continue;
        if (aidx < 3) out.xyz_bb[it->second][aidx] = {x, y, z};
        else out.xyz_o[it->second] = {x, y, z};
    }

    return out;
}

inline ParsedPdb parse_pdb_file_general(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("RFdiff1: failed to open PDB: " + path);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(f, line)) lines.push_back(line);
    return parse_pdb_lines_general(lines);
}

inline std::vector<std::string> split_string(const std::string& s, char delim) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, delim)) {
        size_t b = tok.find_first_not_of(" \t\r\n");
        if (b == std::string::npos) continue;
        size_t e = tok.find_last_not_of(" \t\r\n");
        out.push_back(tok.substr(b, e - b + 1));
    }
    return out;
}

inline std::vector<std::string> split_ws(const std::string& s) {
    std::vector<std::string> out;
    std::istringstream iss(s);
    std::string tok;
    while (iss >> tok) out.push_back(tok);
    return out;
}

struct ContigMapResult {
    int L = 0;
    int binderlen = 0; // len(inpaint)
    std::string sampled_mask_str;
    std::vector<std::pair<char, int>> ref; // ('_', -1) for diffused/inpainted positions
    std::vector<std::pair<char, int>> hal; // output (chain, 1-based resnum)
    std::vector<int32_t> rf;               // RoseTTAFold residue indices with +200 chain breaks
    std::vector<uint8_t> inpaint_str;      // 1 = fixed structure (motif/target), 0 = diffused
    std::vector<uint8_t> inpaint_seq;      // 1 = fixed sequence, 0 = masked (21)
    std::vector<int> ref_idx0;             // 0-based index in parsed PDB for each mapped residue
    std::vector<int> hal_idx0;             // 0-based index in output complex for each mapped residue
    std::vector<char> chain_idx;           // output PDB chain letter per residue
    std::vector<int32_t> idx_pdb;          // output PDB residue number per residue
};

namespace detail {

inline bool is_alpha_char(char c) {
    return std::isalpha(static_cast<unsigned char>(c)) != 0;
}

inline std::pair<int, int> parse_int_range(const std::string& s) {
    size_t dash = s.find('-');
    if (dash == std::string::npos) {
        int v = std::stoi(s);
        return {v, v};
    }
    int lo = std::stoi(s.substr(0, dash));
    int hi = std::stoi(s.substr(dash + 1));
    if (lo > hi) throw std::runtime_error("Invalid range '" + s + "' (lo > hi)");
    return {lo, hi};
}

inline std::tuple<char, int, int> parse_chain_range(const std::string& subcon) {
    if (subcon.size() < 2 || !is_alpha_char(subcon[0])) {
        throw std::runtime_error("Invalid chain contig token: " + subcon);
    }
    char ch = subcon[0];
    auto [lo, hi] = parse_int_range(subcon.substr(1));
    return {ch, lo, hi};
}

inline bool is_receptor_block(const std::vector<std::string>& subcons) {
    if (subcons.size() < 2) return false;
    if (subcons.back() != "0") return false;
    for (size_t i = 0; i + 1 < subcons.size(); ++i) {
        if (subcons[i].empty() || !is_alpha_char(subcons[i][0])) return false;
    }
    return true;
}

inline std::vector<std::pair<char, int>> parse_residue_spec_list(const std::string& spec) {
    // Accepts slash- or comma-separated tokens like "A10-15/A20" or "A30,A33,A68"
    std::vector<std::pair<char, int>> res;
    if (spec.empty()) return res;
    std::string norm = spec;
    for (char& c : norm) {
        if (c == ',' || c == ' ' || c == ';') c = '/';
    }
    for (const auto& tok : split_string(norm, '/')) {
        if (tok.empty()) continue;
        auto [ch, lo, hi] = parse_chain_range(tok);
        for (int r = lo; r <= hi; ++r) res.emplace_back(ch, r);
    }
    return res;
}

} // namespace detail

// Exact C++ port of RosettaCommons/RFdiffusion/rfdiffusion/contigs.py:ContigMap
inline ContigMapResult build_contig_map(const std::string& contig_spec,
                                        const ParsedPdb* parsed_pdb,
                                        uint64_t seed,
                                        const std::string& length_spec = "",
                                        const std::string& inpaint_seq_spec = "",
                                        const std::string& inpaint_str_spec = "") {
    if (contig_spec.empty()) {
        throw std::runtime_error("RFdiff1: contig specification cannot be empty");
    }

    int len_lo = -1, len_hi = -1;
    if (!length_spec.empty()) {
        auto [lo, hi] = detail::parse_int_range(length_spec);
        len_lo = lo;
        len_hi = hi;
    }

    // Normalize brackets if user passed "[A1-100/0 50-80]"
    std::string cleaned = contig_spec;
    while (!cleaned.empty() && (cleaned.front() == '[' || cleaned.front() == ' ' || cleaned.front() == '\'' || cleaned.front() == '"'))
        cleaned.erase(cleaned.begin());
    while (!cleaned.empty() && (cleaned.back() == ']' || cleaned.back() == ' ' || cleaned.back() == '\'' || cleaned.back() == '"'))
        cleaned.pop_back();

    std::mt19937_64 rng(seed);
    std::vector<std::string> sampled_mask;
    int n_inpaint_chains = 0;

    for (int attempt = 0; attempt < 100000; ++attempt) {
        auto contig_list = split_ws(cleaned);
        if (contig_list.empty()) throw std::runtime_error("RFdiff1: empty contig string");

        // Allow receptor chain to be last without trailing /0 (matching contigs.py:180)
        {
            auto last_subs = split_string(contig_list.back(), '/');
            bool all_alpha = !last_subs.empty();
            for (const auto& sub : last_subs) {
                if (sub.empty() || !detail::is_alpha_char(sub[0])) {
                    all_alpha = false;
                    break;
                }
            }
            if (all_alpha) contig_list.back() += "/0";
        }

        sampled_mask.clear();
        int sampled_len = 0;
        n_inpaint_chains = 0;

        for (const auto& con : contig_list) {
            auto subcons = split_string(con, '/');
            if (detail::is_receptor_block(subcons)) {
                sampled_mask.push_back(con);
            } else {
                ++n_inpaint_chains;
                std::vector<std::string> sub_out;
                for (const auto& sub : subcons) {
                    if (sub.empty()) continue;
                    if (detail::is_alpha_char(sub[0])) {
                        auto [ch, lo, hi] = detail::parse_chain_range(sub);
                        sub_out.push_back(std::string(1, ch) + std::to_string(lo) + "-" + std::to_string(hi));
                        sampled_len += (hi - lo + 1);
                    } else if (sub == "0") {
                        sub_out.push_back("0");
                    } else {
                        auto [lo, hi] = detail::parse_int_range(sub);
                        std::uniform_int_distribution<int> dist(lo, hi);
                        int chosen = (lo == hi) ? lo : dist(rng);
                        sub_out.push_back(std::to_string(chosen) + "-" + std::to_string(chosen));
                        sampled_len += chosen;
                    }
                }
                std::string joined;
                for (size_t k = 0; k < sub_out.size(); ++k) {
                    if (k > 0) joined += "/";
                    joined += sub_out[k];
                }
                sampled_mask.push_back(joined);
            }
        }

        if (len_lo < 0 || (sampled_len >= len_lo && sampled_len <= len_hi)) {
            break;
        }
        if (attempt == 99999) {
            throw std::runtime_error("RFdiff1: contig string incompatible with length range " + length_spec);
        }
    }

    static const std::string kChainOrder = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    char receptor_chain = kChainOrder[std::min<size_t>(n_inpaint_chains, kChainOrder.size() - 1)];

    std::vector<std::pair<char, int>> receptor, inpaint, receptor_hal, inpaint_hal;
    int receptor_idx = 1, inpaint_idx = 1, inpaint_chain_idx = -1;
    std::vector<std::pair<int, int>> receptor_breaks, inpaint_breaks;
    std::vector<int> rec_bounds, inp_bounds;

    for (const auto& con : sampled_mask) {
        auto subcons = split_string(con, '/');
        if (detail::is_receptor_block(subcons)) {
            subcons.pop_back(); // drop trailing "0"
            for (size_t idx = 0; idx < subcons.size(); ++idx) {
                auto [ch, lo, hi] = detail::parse_chain_range(subcons[idx]);
                for (int r = lo; r <= hi; ++r) {
                    receptor.emplace_back(ch, r);
                    receptor_hal.emplace_back(receptor_chain, receptor_idx++);
                }
                if (idx + 1 < subcons.size()) {
                    auto [nch, nlo, nhi] = detail::parse_chain_range(subcons[idx + 1]);
                    (void)nch; (void)nhi;
                    int jump = nlo - hi - 1;
                    receptor_breaks.emplace_back(receptor_idx - 1, jump);
                } else {
                    receptor_breaks.emplace_back(receptor_idx - 1, 200);
                }
            }
            rec_bounds.push_back(static_cast<int>(receptor.size()));
        } else {
            ++inpaint_chain_idx;
            char ch_out = kChainOrder[std::min<size_t>(inpaint_chain_idx, kChainOrder.size() - 1)];
            for (const auto& sub : subcons) {
                if (sub == "0" || sub.empty()) continue;
                if (detail::is_alpha_char(sub[0])) {
                    auto [ch, lo, hi] = detail::parse_chain_range(sub);
                    for (int r = lo; r <= hi; ++r) {
                        inpaint.emplace_back(ch, r);
                        inpaint_hal.emplace_back(ch_out, inpaint_idx++);
                    }
                } else {
                    auto [n_res, n_hi] = detail::parse_int_range(sub);
                    (void)n_hi;
                    for (int k = 0; k < n_res; ++k) {
                        inpaint.emplace_back('_', -1);
                        inpaint_hal.emplace_back(ch_out, inpaint_idx++);
                    }
                }
            }
            inpaint_breaks.emplace_back(inpaint_idx - 1, 200);
            inp_bounds.push_back(static_cast<int>(inpaint.size()));
        }
    }

    if (!inpaint_hal.empty()) {
        int last_inp = inpaint_hal.back().second;
        for (auto& rh : receptor_hal) rh.second += last_inp;
    }

    int n_inp = static_cast<int>(inpaint.size());
    int n_rec = static_cast<int>(receptor.size());
    std::vector<int32_t> inpaint_rf(n_inp), receptor_rf(n_rec);
    for (int i = 0; i < n_inp; ++i) inpaint_rf[i] = i;
    for (int i = 0; i < n_rec; ++i) receptor_rf[i] = n_inp + 200 + i;

    for (size_t k = 0; k + 1 < inpaint_breaks.size(); ++k) {
        int pos = inpaint_breaks[k].first;
        int jump = inpaint_breaks[k].second;
        for (auto& r : receptor_rf) r += 200;
        for (int i = pos; i < n_inp; ++i) inpaint_rf[i] += jump;
    }
    for (size_t k = 0; k + 1 < receptor_breaks.size(); ++k) {
        int pos = receptor_breaks[k].first;
        int jump = receptor_breaks[k].second;
        for (int i = pos; i < n_rec; ++i) receptor_rf[i] += jump;
    }

    ContigMapResult res;
    res.binderlen = n_inp;
    for (size_t k = 0; k < sampled_mask.size(); ++k) {
        if (k > 0) res.sampled_mask_str += " ";
        res.sampled_mask_str += sampled_mask[k];
    }

    res.ref = inpaint;
    res.ref.insert(res.ref.end(), receptor.begin(), receptor.end());
    res.hal = inpaint_hal;
    res.hal.insert(res.hal.end(), receptor_hal.begin(), receptor_hal.end());
    res.rf = inpaint_rf;
    res.rf.insert(res.rf.end(), receptor_rf.begin(), receptor_rf.end());
    res.L = static_cast<int>(res.ref.size());

    res.inpaint_str.resize(res.L);
    res.inpaint_seq.resize(res.L);
    for (int i = 0; i < res.L; ++i) {
        uint8_t fixed = (res.ref[i].first == '_') ? 0 : 1;
        res.inpaint_str[i] = fixed;
        res.inpaint_seq[i] = fixed;
    }

    // Apply explicit inpaint_seq / inpaint_str overrides (masking specified motif positions)
    if (!inpaint_seq_spec.empty()) {
        for (const auto& pair : detail::parse_residue_spec_list(inpaint_seq_spec)) {
            for (int i = 0; i < res.L; ++i) {
                if (res.ref[i] == pair) res.inpaint_seq[i] = 0;
            }
        }
    }
    if (!inpaint_str_spec.empty()) {
        for (const auto& pair : detail::parse_residue_spec_list(inpaint_str_spec)) {
            for (int i = 0; i < res.L; ++i) {
                if (res.ref[i] == pair) res.inpaint_str[i] = 0;
            }
        }
    }

    // Resolve ref_idx0 / hal_idx0 against parsed PDB
    for (int i = 0; i < res.L; ++i) {
        if (res.ref[i].first == '_') continue;
        if (!parsed_pdb || parsed_pdb->empty()) {
            throw std::runtime_error("RFdiff1: contig references PDB residue " +
                                     std::string(1, res.ref[i].first) + std::to_string(res.ref[i].second) +
                                     " but no input PDB was provided");
        }
        auto it = parsed_pdb->idx_lookup.find(res.ref[i]);
        if (it == parsed_pdb->idx_lookup.end()) {
            throw std::runtime_error("RFdiff1: contig residue " + std::string(1, res.ref[i].first) +
                                     std::to_string(res.ref[i].second) + " not found in input PDB");
        }
        res.hal_idx0.push_back(i);
        res.ref_idx0.push_back(it->second);
    }

    // Assign output chain IDs and residue numbers matching model_runners.py:362-406
    std::vector<int> bounds = inp_bounds;
    int inp_last = inp_bounds.empty() ? 0 : inp_bounds.back();
    for (int rb : rec_bounds) bounds.push_back(rb + inp_last);

    std::set<char> used_chains;
    for (const auto& p : res.ref) {
        if (p.first != '_') used_chains.insert(p.first);
    }
    std::vector<char> avail_chains;
    for (char c : kChainOrder) {
        if (!used_chains.count(c)) avail_chains.push_back(c);
    }

    int first_res = 0;
    size_t avail_ptr = 0;
    for (int last_res : bounds) {
        bool has_diffused = false;
        std::set<char> chs;
        for (int i = first_res; i < last_res; ++i) {
            if (res.ref[i].first == '_') has_diffused = true;
            else chs.insert(res.ref[i].first);
        }
        if (has_diffused) {
            char cid = 'A';
            if (chs.empty()) {
                cid = (avail_ptr < avail_chains.size()) ? avail_chains[avail_ptr++] : 'A';
            } else {
                cid = *chs.begin();
            }
            for (int i = first_res; i < last_res; ++i) {
                res.chain_idx.push_back(cid);
                res.idx_pdb.push_back((i - first_res) + 1);
            }
        } else {
            char cid = chs.empty() ? 'A' : *chs.begin();
            for (int i = first_res; i < last_res; ++i) {
                res.chain_idx.push_back(cid);
                res.idx_pdb.push_back(res.ref[i].second);
            }
        }
        first_res = last_res;
    }

    return res;
}

inline std::vector<float> build_hotspot_mask(const ContigMapResult& cmap,
                                             const std::string& hotspots_spec) {
    std::vector<float> mask(cmap.L, 0.0f);
    if (hotspots_spec.empty()) return mask;
    auto hs = detail::parse_residue_spec_list(hotspots_spec);
    std::set<std::pair<char, int>> hs_set(hs.begin(), hs.end());
    for (int i = 0; i < cmap.L; ++i) {
        if (cmap.ref[i].first != '_' && hs_set.count(cmap.ref[i])) {
            mask[i] = 1.0f;
        }
    }
    return mask;
}

// Compute exact RFdiffusion backbone torsion alpha_t [L, 30] from N, CA, C backbone
// matching rfdiffusion/util.py:get_torsions (idealized N/C -> omega, phi, psi=0/nan)
inline void compute_rfdiff1_alpha_t_host(const float* xyz_bb,     // [L, 3, 3]
                                         const float* seq_onehot, // [L, 22]
                                         int L,
                                         std::vector<float>& alpha_t) {
    alpha_t.assign(static_cast<size_t>(L) * 30, 0.0f);

    std::vector<double> id_xyz(static_cast<size_t>(L) * 9, 0.0);
    for (int i = 0; i < L; ++i) {
        const float* x = xyz_bb + i * 9;
        double nx = x[0], ny = x[1], nz = x[2];
        double cax = x[3], cay = x[4], caz = x[5];
        double cx = x[6], cy = x[7], cz = x[8];

        double v1[3] = {cx - cax, cy - cay, cz - caz};
        double v2[3] = {nx - cax, ny - cay, nz - caz};
        double n1 = std::sqrt(v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2]) + 1e-8;
        double e1[3] = {v1[0] / n1, v1[1] / n1, v1[2] / n1};
        double d12 = e1[0] * v2[0] + e1[1] * v2[1] + e1[2] * v2[2];
        double u2[3] = {v2[0] - d12 * e1[0], v2[1] - d12 * e1[1], v2[2] - d12 * e1[2]};
        double n2 = std::sqrt(u2[0] * u2[0] + u2[1] * u2[1] + u2[2] * u2[2]) + 1e-8;
        double e2[3] = {u2[0] / n2, u2[1] / n2, u2[2] / n2};

        constexpr double Nx = -0.5272, Ny = 1.3593, Cx = 1.5233;
        id_xyz[i * 9 + 0] = e1[0] * Nx + e2[0] * Ny + cax;
        id_xyz[i * 9 + 1] = e1[1] * Nx + e2[1] * Ny + cay;
        id_xyz[i * 9 + 2] = e1[2] * Nx + e2[2] * Ny + caz;
        id_xyz[i * 9 + 3] = cax;
        id_xyz[i * 9 + 4] = cay;
        id_xyz[i * 9 + 5] = caz;
        id_xyz[i * 9 + 6] = e1[0] * Cx + cax;
        id_xyz[i * 9 + 7] = e1[1] * Cx + cay;
        id_xyz[i * 9 + 8] = e1[2] * Cx + caz;
    }

    auto th_dih = [](const double a[3], const double b[3],
                     const double c[3], const double d[3],
                     float& out_cos, float& out_sin) {
        double x0[3] = {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
        double x1[3] = {c[0] - b[0], c[1] - b[1], c[2] - b[2]};
        double x2[3] = {d[0] - c[0], d[1] - c[1], d[2] - c[2]};
        auto nrm = [](const double v[3]) {
            return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + 1e-8);
        };
        auto dot = [](const double u[3], const double v[3]) {
            return u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
        };
        double nx1 = nrm(x1);
        double u1[3] = {x1[0] / nx1, x1[1] / nx1, x1[2] / nx1};
        double d01 = dot(x0, u1), d21 = dot(x2, u1);
        double v[3] = {x0[0] - d01 * u1[0], x0[1] - d01 * u1[1], x0[2] - d01 * u1[2]};
        double w[3] = {x2[0] - d21 * u1[0], x2[1] - d21 * u1[1], x2[2] - d21 * u1[2]};
        double nv = nrm(v), nw = nrm(w);
        double vn[3] = {v[0] / nv, v[1] / nv, v[2] / nv};
        double wn[3] = {w[0] / nw, w[1] / nw, w[2] / nw};
        double cs = dot(vn, wn);
        double cr[3] = {
            u1[1] * vn[2] - u1[2] * vn[1],
            u1[2] * vn[0] - u1[0] * vn[2],
            u1[0] * vn[1] - u1[1] * vn[0],
        };
        double sn = dot(cr, wn);
        out_cos = static_cast<float>(cs);
        out_sin = static_cast<float>(sn);
    };

    static constexpr int kNumChi[22] = {
        0, 4, 2, 2, 2, 3, 3, 0, 3, 2, 2, 4, 3, 2, 3, 2, 2, 2, 3, 1, 0, 0
    };

    for (int i = 0; i < L; ++i) {
        int aa = 20;
        float best = -1.0f;
        for (int c = 0; c < 21; ++c) {
            float v = seq_onehot[i * 22 + c];
            if (c == 20) v = std::max(v, seq_onehot[i * 22 + 21]);
            if (v > best) { best = v; aa = c; }
        }
        float* row = alpha_t.data() + i * 30;
        // omega
        if (i + 1 < L) {
            float cs, sn;
            th_dih(&id_xyz[i * 9 + 3], &id_xyz[i * 9 + 6],
                   &id_xyz[(i + 1) * 9 + 0], &id_xyz[(i + 1) * 9 + 3], cs, sn);
            row[0] = cs; row[1] = sn; row[2] = 1.0f;
        } else {
            row[0] = 1.0f; row[1] = 0.0f; row[2] = 0.0f;
        }
        // phi
        if (i > 0) {
            float cs, sn;
            th_dih(&id_xyz[(i - 1) * 9 + 6], &id_xyz[i * 9 + 0],
                   &id_xyz[i * 9 + 3], &id_xyz[i * 9 + 6], cs, sn);
            row[3] = cs; row[4] = sn; row[5] = 1.0f;
        } else {
            row[3] = 1.0f; row[4] = 0.0f; row[5] = 0.0f;
        }
        // psi + chi1..4 + cb_bend + cb_twist + cg_bend: masked when sidechains/O absent
        for (int k = 2; k < 10; ++k) {
            row[k * 3 + 0] = 1.0f;
            row[k * 3 + 1] = 0.0f;
            row[k * 3 + 2] = 0.0f;
        }
        (void)kNumChi[aa];
    }
}

struct RFdiff1Init {
    ContigMapResult cmap;
    std::vector<float> xyz_true_bb;   // [L, 3, 3] centered at motif CoM
    std::vector<float> xyz_init_bb;   // [L, 3, 3] forward-noised x_T
    std::vector<float> seq_T_onehot;  // [L, 22]
    std::vector<float> hotspots;      // [L]
};

// Build initial x_T, seq_T, and motif-centered xyz_true matching RFdiffusion Sampler.sample_init
inline RFdiff1Init build_rfdiff1_init(const std::string& contig_spec,
                                      const ParsedPdb* parsed_pdb,
                                      const std::string& hotspots_spec,
                                      const rfantibody::ReverseDiffuserParams& diff_params,
                                      uint64_t seed,
                                      const std::string& length_spec = "",
                                      const std::string& inpaint_seq_spec = "",
                                      const std::string& inpaint_str_spec = "") {
    RFdiff1Init init;
    init.cmap = build_contig_map(contig_spec, parsed_pdb, seed, length_spec, inpaint_seq_spec, inpaint_str_spec);
    int L = init.cmap.L;
    init.hotspots = build_hotspot_mask(init.cmap, hotspots_spec);

    // Ideal backbone coordinates (N, CA, C) matching rfdiffusion/chemical.py:INIT_CRDS[:3]
    constexpr float kInitBB[3][3] = {
        {-0.5272f, 1.3593f, 0.0f},
        {0.0f, 0.0f, 0.0f},
        {1.5233f, 0.0f, 0.0f},
    };

    init.xyz_true_bb.assign(static_cast<size_t>(L) * 9, 0.0f);
    init.seq_T_onehot.assign(static_cast<size_t>(L) * 22, 0.0f);

    // Populate motif coordinates & compute motif CA CoM
    double com[3] = {0.0, 0.0, 0.0};
    int motif_cnt = 0;
    for (size_t k = 0; k < init.cmap.hal_idx0.size(); ++k) {
        int hi = init.cmap.hal_idx0[k];
        int ri = init.cmap.ref_idx0[k];
        for (int a = 0; a < 3; ++a) {
            for (int c = 0; c < 3; ++c) {
                init.xyz_true_bb[hi * 9 + a * 3 + c] = parsed_pdb->xyz_bb[ri][a][c];
            }
        }
        if (init.cmap.inpaint_str[hi]) {
            for (int c = 0; c < 3; ++c) com[c] += parsed_pdb->xyz_bb[ri][1][c];
            ++motif_cnt;
        }
    }
    if (motif_cnt > 0) {
        for (int c = 0; c < 3; ++c) com[c] /= motif_cnt;
    }

    // Center motif at origin; initialize diffused residues at ideal origin frame
    for (int i = 0; i < L; ++i) {
        if (init.cmap.inpaint_str[i]) {
            for (int a = 0; a < 3; ++a) {
                for (int c = 0; c < 3; ++c) {
                    init.xyz_true_bb[i * 9 + a * 3 + c] -= static_cast<float>(com[c]);
                }
            }
        } else {
            for (int a = 0; a < 3; ++a) {
                for (int c = 0; c < 3; ++c) {
                    init.xyz_true_bb[i * 9 + a * 3 + c] = kInitBB[a][c];
                }
            }
        }
    }

    // Build initial sequence one-hot [L, 22] (mask token 21 where inpaint_seq == 0)
    std::vector<int32_t> seq_idx(L, 21);
    for (size_t k = 0; k < init.cmap.hal_idx0.size(); ++k) {
        int hi = init.cmap.hal_idx0[k];
        int ri = init.cmap.ref_idx0[k];
        if (init.cmap.inpaint_seq[hi]) {
            seq_idx[hi] = parsed_pdb->seq_rf[ri];
        }
    }
    for (int i = 0; i < L; ++i) {
        int aa = (seq_idx[i] >= 0 && seq_idx[i] < 22) ? seq_idx[i] : 21;
        init.seq_T_onehot[i * 22 + aa] = 1.0f;
    }

    // Forward diffuse non-motif positions to t = T:
    //   CA ~ N(0, (1 - alphabar_T) / crd_scale^2 * I_3) (with alphabar_T ~ 0 -> std = 1/crd_scale)
    //   Rotation R ~ Haar uniform SO(3) (via normalized Gaussian quaternion)
    int T = diff_params.T;
    double b0 = diff_params.b_0 * (200.0 / T);
    double bT = diff_params.b_T * (200.0 / T);
    double alphabar = 1.0;
    for (int step = 0; step < T; ++step) {
        double beta = b0 + (bT - b0) * (T > 1 ? static_cast<double>(step) / (T - 1) : 0.0);
        alphabar *= (1.0 - beta);
    }
    double ca_std = std::sqrt(std::max(0.0, 1.0 - alphabar)) / diff_params.crd_scale;

    std::mt19937_64 rng(seed ^ 0x517cc1b727220a95ULL);
    std::normal_distribution<double> n01(0.0, 1.0);

    init.xyz_init_bb = init.xyz_true_bb;
    for (int i = 0; i < L; ++i) {
        if (init.cmap.inpaint_str[i]) continue;
        // Sample uniform SO(3) rotation from 4D Gaussian quaternion
        double q0 = n01(rng), q1 = n01(rng), q2 = n01(rng), q3 = n01(rng);
        double qn = std::sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3) + 1e-12;
        q0 /= qn; q1 /= qn; q2 /= qn; q3 /= qn;
        double R[3][3] = {
            {1 - 2 * (q2 * q2 + q3 * q3), 2 * (q1 * q2 - q0 * q3),     2 * (q1 * q3 + q0 * q2)},
            {2 * (q1 * q2 + q0 * q3),     1 - 2 * (q1 * q1 + q3 * q3), 2 * (q2 * q3 - q0 * q1)},
            {2 * (q1 * q3 - q0 * q2),     2 * (q2 * q3 + q0 * q1),     1 - 2 * (q1 * q1 + q2 * q2)},
        };
        double ca[3] = {ca_std * n01(rng), ca_std * n01(rng), ca_std * n01(rng)};
        for (int a = 0; a < 3; ++a) {
            double lx = kInitBB[a][0], ly = kInitBB[a][1], lz = kInitBB[a][2];
            init.xyz_init_bb[i * 9 + a * 3 + 0] = static_cast<float>(R[0][0] * lx + R[0][1] * ly + R[0][2] * lz + ca[0]);
            init.xyz_init_bb[i * 9 + a * 3 + 1] = static_cast<float>(R[1][0] * lx + R[1][1] * ly + R[1][2] * lz + ca[1]);
            init.xyz_init_bb[i * 9 + a * 3 + 2] = static_cast<float>(R[2][0] * lx + R[2][1] * ly + R[2][2] * lz + ca[2]);
        }
    }

    return init;
}

// Reconstruct carbonyl O from backbone N, CA, C (and next N on same chain) and format PDB text
inline std::string format_rfdiff1_pdb(const float* xyz_bb,
                                      const float* seq_onehot,
                                      const ContigMapResult& cmap,
                                      const float* plddt = nullptr) {
    int L = cmap.L;
    std::ostringstream oss;
    char buf[128];
    int serial = 1;

    for (int i = 0; i < L; ++i) {
        if (i > 0 && cmap.chain_idx[i] != cmap.chain_idx[i - 1]) {
            oss << "TER\n";
        }
        int aa = 7; // GLY default for masked/poly-G backbone
        if (cmap.inpaint_seq[i]) {
            float best = -1.0f;
            for (int c = 0; c < 20; ++c) {
                if (seq_onehot[i * 22 + c] > best) {
                    best = seq_onehot[i * 22 + c];
                    aa = c;
                }
            }
        }
        const char* aa3 = rf_to_aa3(aa);
        float bf = plddt ? (plddt[i] * 100.0f) : 0.0f;

        const float* x = xyz_bb + i * 9;
        // Reconstruct O atom
        double ox, oy, oz;
        if (i + 1 < L && cmap.chain_idx[i] == cmap.chain_idx[i + 1]) {
            const float* xn = xyz_bb + (i + 1) * 9;
            double v1[3] = {x[3] - x[6], x[4] - x[7], x[5] - x[8]};   // CA_i - C_i
            double v2[3] = {xn[0] - x[6], xn[1] - x[7], xn[2] - x[8]}; // N_{i+1} - C_i
            double n1 = std::sqrt(v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2]) + 1e-8;
            double n2 = std::sqrt(v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2]) + 1e-8;
            double d[3] = {-(v1[0] / n1 + v2[0] / n2), -(v1[1] / n1 + v2[1] / n2), -(v1[2] / n1 + v2[2] / n2)};
            double nd = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) + 1e-8;
            ox = x[6] + 1.231 * d[0] / nd;
            oy = x[7] + 1.231 * d[1] / nd;
            oz = x[8] + 1.231 * d[2] / nd;
        } else {
            double v1[3] = {x[6] - x[3], x[7] - x[4], x[8] - x[5]};
            double v2[3] = {x[0] - x[3], x[1] - x[4], x[2] - x[5]};
            double n1 = std::sqrt(v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2]) + 1e-8;
            double e1[3] = {v1[0] / n1, v1[1] / n1, v1[2] / n1};
            double dot12 = e1[0] * v2[0] + e1[1] * v2[1] + e1[2] * v2[2];
            double u2[3] = {v2[0] - dot12 * e1[0], v2[1] - dot12 * e1[1], v2[2] - dot12 * e1[2]};
            double n2 = std::sqrt(u2[0] * u2[0] + u2[1] * u2[1] + u2[2] * u2[2]) + 1e-8;
            double e2[3] = {u2[0] / n2, u2[1] / n2, u2[2] / n2};
            ox = x[6] + 0.625 * e1[0] - 1.060 * e2[0];
            oy = x[7] + 0.625 * e1[1] - 1.060 * e2[1];
            oz = x[8] + 0.625 * e1[2] - 1.060 * e2[2];
        }

        static const char* kAnames[4] = {" N  ", " CA ", " C  ", " O  "};
        static const char kElems[4] = {'N', 'C', 'C', 'O'};
        double coords[4][3] = {
            {x[0], x[1], x[2]},
            {x[3], x[4], x[5]},
            {x[6], x[7], x[8]},
            {ox, oy, oz},
        };
        for (int a = 0; a < 4; ++a) {
            std::snprintf(
                buf, sizeof(buf),
                "ATOM  %5d %4s %3s %c%4d    %8.3f%8.3f%8.3f%6.2f%6.2f           %c\n",
                serial++, kAnames[a], aa3, cmap.chain_idx[i], cmap.idx_pdb[i],
                coords[a][0], coords[a][1], coords[a][2], 1.00f, bf, kElems[a]);
            oss << buf;
        }
    }
    oss << "END\n";
    return oss.str();
}

} // namespace rfdiff1
} // namespace vprot
