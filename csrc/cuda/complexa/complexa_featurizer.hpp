#pragma once

#include "complexa_types.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vprot {
namespace complexa {

// OpenFold / AF2 canonical 20-AA order (0..19)
static constexpr const char* kOpenFoldAA1 = "ARNDCQEGHILKMFPSTWYV";
static constexpr const char* kOpenFoldAA3[20] = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
};

// OpenFold canonical 37-atom order
static constexpr const char* kAtom37Names[37] = {
    "N",   "CA",  "C",   "CB",  "O",   "CG",  "CG1", "CG2", "OG",  "OG1",
    "SG",  "CD",  "CD1", "CD2", "ND1", "ND2", "OD1", "OD2", "SD",  "CE",
    "CE1", "CE2", "CE3", "NE",  "NE1", "NE2", "OE1", "OE2", "CH2", "NH1",
    "NH2", "OH",  "CZ",  "CZ2", "CZ3", "NZ",  "OXT",
};

static constexpr const char* kAtom37Elem[37] = {
    "N", "C", "C", "C", "O", "C", "C", "C", "O", "O",
    "S", "C", "C", "C", "N", "N", "O", "O", "S", "C",
    "C", "C", "C", "N", "N", "N", "O", "O", "C", "N",
    "N", "O", "C", "C", "C", "N", "O",
};

// OpenFold RESTYPE_ATOM37_MASK [20][37] (excluding OXT=36)
inline const std::array<std::array<uint8_t, 37>, 20>& restype_atom37_mask() {
    static const std::array<std::array<uint8_t, 37>, 20> kMask = []() {
        std::array<std::array<uint8_t, 37>, 20> m{};
        auto set_atoms = [&](int aa, std::initializer_list<int> idxs) {
            for (int idx : idxs) m[aa][idx] = 1;
        };
        set_atoms(0,  {0,1,2,3,4});                                         // ALA
        set_atoms(1,  {0,1,2,3,4,5,11,23,29,30,32});                        // ARG
        set_atoms(2,  {0,1,2,3,4,5,15,16});                                 // ASN
        set_atoms(3,  {0,1,2,3,4,5,16,17});                                 // ASP
        set_atoms(4,  {0,1,2,3,4,10});                                      // CYS
        set_atoms(5,  {0,1,2,3,4,5,11,25,26});                              // GLN
        set_atoms(6,  {0,1,2,3,4,5,11,26,27});                              // GLU
        set_atoms(7,  {0,1,2,4});                                           // GLY
        set_atoms(8,  {0,1,2,3,4,5,13,14,20,25});                           // HIS
        set_atoms(9,  {0,1,2,3,4,6,7,12});                                  // ILE
        set_atoms(10, {0,1,2,3,4,5,12,13});                                 // LEU
        set_atoms(11, {0,1,2,3,4,5,11,19,35});                              // LYS
        set_atoms(12, {0,1,2,3,4,5,18,19});                                 // MET
        set_atoms(13, {0,1,2,3,4,5,12,13,20,21,32});                        // PHE
        set_atoms(14, {0,1,2,3,4,5,11});                                    // PRO
        set_atoms(15, {0,1,2,3,4,8});                                       // SER
        set_atoms(16, {0,1,2,3,4,7,9});                                     // THR
        set_atoms(17, {0,1,2,3,4,5,12,13,21,22,24,28,33,34});               // TRP
        set_atoms(18, {0,1,2,3,4,5,12,13,20,21,31,32});                     // TYR
        set_atoms(19, {0,1,2,3,4,6,7});                                     // VAL
        return m;
    }();
    return kMask;
}

// OpenFold chi_angles_atoms[20][4][4] as atom37 indices (-1 = unused chi)
inline const std::array<std::array<std::array<int, 4>, 4>, 20>& openfold_chi_atoms() {
    static const std::array<std::array<std::array<int, 4>, 4>, 20> kChi = []() {
        std::array<std::array<std::array<int, 4>, 4>, 20> c;
        for (auto& r : c) for (auto& k : r) k = {-1, -1, -1, -1};
        // ARG (1): N-CA-CB-CG, CA-CB-CG-CD, CB-CG-CD-NE, CG-CD-NE-CZ
        c[1][0] = {0,1,3,5};  c[1][1] = {1,3,5,11}; c[1][2] = {3,5,11,23}; c[1][3] = {5,11,23,32};
        // ASN (2): N-CA-CB-CG, CA-CB-CG-OD1
        c[2][0] = {0,1,3,5};  c[2][1] = {1,3,5,16};
        // ASP (3): N-CA-CB-CG, CA-CB-CG-OD1
        c[3][0] = {0,1,3,5};  c[3][1] = {1,3,5,16};
        // CYS (4): N-CA-CB-SG
        c[4][0] = {0,1,3,10};
        // GLN (5): N-CA-CB-CG, CA-CB-CG-CD, CB-CG-CD-OE1
        c[5][0] = {0,1,3,5};  c[5][1] = {1,3,5,11}; c[5][2] = {3,5,11,26};
        // GLU (6): N-CA-CB-CG, CA-CB-CG-CD, CB-CG-CD-OE1
        c[6][0] = {0,1,3,5};  c[6][1] = {1,3,5,11}; c[6][2] = {3,5,11,26};
        // HIS (8): N-CA-CB-CG, CA-CB-CG-ND1
        c[8][0] = {0,1,3,5};  c[8][1] = {1,3,5,14};
        // ILE (9): N-CA-CB-CG1, CA-CB-CG1-CD1
        c[9][0] = {0,1,3,6};  c[9][1] = {1,3,6,12};
        // LEU (10): N-CA-CB-CG, CA-CB-CG-CD1
        c[10][0] = {0,1,3,5}; c[10][1] = {1,3,5,12};
        // LYS (11): N-CA-CB-CG, CA-CB-CG-CD, CB-CG-CD-CE, CG-CD-CE-NZ
        c[11][0] = {0,1,3,5}; c[11][1] = {1,3,5,11}; c[11][2] = {3,5,11,19}; c[11][3] = {5,11,19,35};
        // MET (12): N-CA-CB-CG, CA-CB-CG-SD, CB-CG-SD-CE
        c[12][0] = {0,1,3,5}; c[12][1] = {1,3,5,18}; c[12][2] = {3,5,18,19};
        // PHE (13): N-CA-CB-CG, CA-CB-CG-CD1
        c[13][0] = {0,1,3,5}; c[13][1] = {1,3,5,12};
        // PRO (14): N-CA-CB-CG, CA-CB-CG-CD
        c[14][0] = {0,1,3,5}; c[14][1] = {1,3,5,11};
        // SER (15): N-CA-CB-OG
        c[15][0] = {0,1,3,8};
        // THR (16): N-CA-CB-OG1
        c[16][0] = {0,1,3,9};
        // TRP (17): N-CA-CB-CG, CA-CB-CG-CD1
        c[17][0] = {0,1,3,5}; c[17][1] = {1,3,5,12};
        // TYR (18): N-CA-CB-CG, CA-CB-CG-CD1
        c[18][0] = {0,1,3,5}; c[18][1] = {1,3,5,12};
        // VAL (19): N-CA-CB-CG1
        c[19][0] = {0,1,3,6};
        return c;
    }();
    return kChi;
}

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
    if (pos < 0) throw std::runtime_error("Failed to stat file: " + path);
    size_t nbytes = static_cast<size_t>(pos);
    if (nbytes > (1ULL << 30)) throw std::runtime_error("File exceeds 1 GiB limit: " + path);
    if (nbytes % sizeof(T) != 0) throw std::runtime_error("File size not divisible by element size: " + path);
    f.seekg(0, std::ios::beg);
    std::vector<T> out(nbytes / sizeof(T));
    if (nbytes > 0) {
        f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(nbytes));
        if (!f) throw std::runtime_error("Short read on " + path);
    }
    return out;
}

inline int aa3_to_idx(const std::string& r3) {
    static const std::unordered_map<std::string, int> kMap = {
        {"ALA", 0},  {"ARG", 1},  {"ASN", 2},  {"ASP", 3},  {"CYS", 4},
        {"GLN", 5},  {"GLU", 6},  {"GLY", 7},  {"HIS", 8},  {"ILE", 9},
        {"LEU", 10}, {"LYS", 11}, {"MET", 12}, {"PHE", 13}, {"PRO", 14},
        {"SER", 15}, {"THR", 16}, {"TRP", 17}, {"TYR", 18}, {"VAL", 19},
        {"MSE", 12}, {"HID", 8},  {"HIE", 8},  {"HIP", 8},
    };
    auto it = kMap.find(to_upper(trim_ws(r3)));
    return (it != kMap.end()) ? it->second : 0;
}

inline int atom_name_to_37(const std::string& aname) {
    static const std::unordered_map<std::string, int> kMap = []() {
        std::unordered_map<std::string, int> m;
        for (int i = 0; i < 37; ++i) m[kAtom37Names[i]] = i;
        return m;
    }();
    auto it = kMap.find(to_upper(trim_ws(aname)));
    return (it != kMap.end()) ? it->second : -1;
}

struct Vec3d {
    double x = 0, y = 0, z = 0;
};
inline Vec3d operator-(const Vec3d& a, const Vec3d& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline double dot3(const Vec3d& a, const Vec3d& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3d cross3(const Vec3d& a, const Vec3d& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double norm3(const Vec3d& a) { return std::sqrt(dot3(a, a)); }
inline Vec3d norm_unit(const Vec3d& a) {
    double n = std::max(norm3(a), 1e-8);
    return {a.x / n, a.y / n, a.z / n};
}

// Exact match to proteinfoundation/utils/angle_utils.py:signed_dihedral_angle
inline double signed_dihedral(const Vec3d& a, const Vec3d& b, const Vec3d& c, const Vec3d& d) {
    Vec3d b0 = b - a;
    Vec3d b1 = c - b;
    Vec3d b2 = d - c;
    Vec3d n1 = norm_unit(cross3(b0, b1));
    Vec3d n2 = norm_unit(cross3(b1, b2));
    double cos_a = dot3(n1, n2);
    Vec3d c12 = cross3(n1, n2);
    double sin_mag = norm3(c12);
    double sdot = dot3(c12, b1);
    double sign = (sdot > 0.0) ? 1.0 : ((sdot < 0.0) ? -1.0 : 0.0);
    return std::atan2(sign * sin_mag, cos_a);
}

inline int bucketize_linspace(double val, double lo, double hi, int n_limits) {
    // Matches torch.bucketize(val, torch.linspace(lo, hi, n_limits)) (right=False: lim[i-1] < val <= lim[i])
    int bin = 0;
    for (int k = 0; k < n_limits; ++k) {
        double lim = (n_limits == 1) ? lo : (lo + (hi - lo) * static_cast<double>(k) / static_cast<double>(n_limits - 1));
        if (val > lim) ++bin;
        else break;
    }
    return bin;
}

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
            out.insert({trim_ws(tok.substr(0, colon)), std::stoi(trim_ws(tok.substr(colon + 1)))});
        } else if (std::isalpha(static_cast<unsigned char>(tok[0]))) {
            out.insert({std::string(1, tok[0]), std::stoi(trim_ws(tok.substr(1)))});
        } else {
            out.insert({default_chain, std::stoi(tok)});
        }
    }
    return out;
}

inline std::set<std::string> parse_chains(const std::string& spec) {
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

// Compute exact TargetConcatSeqFeat [N_target, 505]:
//   coords_abs(148) + seq_onehot(20) + mask(37) + hotspot(1) + coords_rel(148)
//   + sidechain_angles(88) + bb_torsions(63) = 505
inline std::vector<float> compute_target_concat_feats(const ComplexaTargetInputs& tgt) {
    const int Nt = tgt.N_target;
    if (Nt <= 0) return {};
    if (static_cast<int>(tgt.precomputed_concat_feats.size()) == Nt * 505) {
        return tgt.precomputed_concat_feats;
    }

    std::vector<float> out(static_cast<size_t>(Nt) * 505, 0.0f);
    const auto& chi_tbl = openfold_chi_atoms();
    constexpr double kPi = 3.14159265358979323846;

    auto get_v3 = [&](int i, int a) -> detail::Vec3d {
        size_t off = (static_cast<size_t>(i) * 37 + a) * 3;
        return {tgt.x_target[off + 0], tgt.x_target[off + 1], tgt.x_target[off + 2]};
    };

    for (int i = 0; i < Nt; ++i) {
        float* row = out.data() + static_cast<size_t>(i) * 505;
        const float* xyz = tgt.x_target.data() + static_cast<size_t>(i) * 37 * 3;
        const uint8_t* msk = tgt.target_mask.data() + static_cast<size_t>(i) * 37;
        float cax = xyz[1 * 3 + 0] * (msk[1] ? 1.0f : 0.0f);
        float cay = xyz[1 * 3 + 1] * (msk[1] ? 1.0f : 0.0f);
        float caz = xyz[1 * 3 + 2] * (msk[1] ? 1.0f : 0.0f);

        // 0..147: coords_abs (111 coords + 37 mask)
        for (int a = 0; a < 37; ++a) {
            float m = msk[a] ? 1.0f : 0.0f;
            row[a * 3 + 0] = xyz[a * 3 + 0] * m;
            row[a * 3 + 1] = xyz[a * 3 + 1] * m;
            row[a * 3 + 2] = xyz[a * 3 + 2] * m;
            row[111 + a] = m;
        }
        // 148..167: seq one-hot (20)
        int aa = tgt.seq_target[i];
        if (aa >= 0 && aa < 20) row[148 + aa] = 1.0f;
        // 168..204: target_mask (37)
        for (int a = 0; a < 37; ++a) row[168 + a] = msk[a] ? 1.0f : 0.0f;
        // 205: hotspot (1)
        row[205] = tgt.target_hotspot_mask[i];
        // 206..353: coords_rel (111 rel coords + 37 mask)
        for (int a = 0; a < 37; ++a) {
            float m = msk[a] ? 1.0f : 0.0f;
            row[206 + a * 3 + 0] = (xyz[a * 3 + 0] - cax) * m;
            row[206 + a * 3 + 1] = (xyz[a * 3 + 1] - cay) * m;
            row[206 + a * 3 + 2] = (xyz[a * 3 + 2] - caz) * m;
            row[206 + 111 + a] = m;
        }
        // 354..441: sidechain chi1..chi4 (4*21 + 4 = 88)
        if (aa >= 0 && aa < 20) {
            for (int k = 0; k < 4; ++k) {
                const auto& quad = chi_tbl[aa][k];
                bool valid = (quad[0] >= 0) && msk[quad[0]] && msk[quad[1]] && msk[quad[2]] && msk[quad[3]];
                if (valid) {
                    double ang = detail::signed_dihedral(
                        get_v3(i, quad[0]), get_v3(i, quad[1]), get_v3(i, quad[2]), get_v3(i, quad[3]));
                    int bin = detail::bucketize_linspace(ang, -kPi, kPi, 20);
                    row[354 + k * 21 + bin] = 1.0f;
                    row[354 + 84 + k] = 1.0f;
                }
            }
        }
        // 442..504: bb torsions psi, omega, phi (3*21 = 63)
        double psi = 0.0, omega = 0.0, phi = 0.0;
        if (i + 1 < Nt) {
            psi = detail::signed_dihedral(get_v3(i, 0), get_v3(i, 1), get_v3(i, 2), get_v3(i + 1, 0));
            omega = detail::signed_dihedral(get_v3(i, 1), get_v3(i, 2), get_v3(i + 1, 0), get_v3(i + 1, 1));
            phi = detail::signed_dihedral(get_v3(i, 2), get_v3(i + 1, 0), get_v3(i + 1, 1), get_v3(i + 1, 2));
        }
        row[442 + 0 * 21 + detail::bucketize_linspace(psi, -kPi, kPi, 20)] = 1.0f;
        row[442 + 1 * 21 + detail::bucketize_linspace(omega, -kPi, kPi, 20)] = 1.0f;
        row[442 + 2 * 21 + detail::bucketize_linspace(phi, -kPi, kPi, 20)] = 1.0f;
    }
    return out;
}

// Standalone native C++ PDB parser for target protein conditioning (nm, all-atom centered)
inline ComplexaTargetInputs load_target_pdb_for_complexa(
    const std::string& pdb_path,
    const std::string& hotspots_spec = "",
    const std::string& chains_spec = "") {
    ComplexaTargetInputs tgt;
    if (pdb_path.empty()) return tgt;

    std::ifstream pf(pdb_path);
    if (!pf) throw std::runtime_error("Failed to open target PDB: " + pdb_path);

    auto chain_filter = detail::parse_chains(chains_spec);
    struct RawRes {
        std::string chain;
        int res_id = 0;
        int aa = 0;
        float xyz_ang[37][3] = {};
        uint8_t mask[37] = {};
    };
    std::vector<RawRes> residues;
    std::map<std::tuple<std::string, int, char>, size_t> res_map;
    std::unordered_map<std::string, int32_t> chain_ids;
    int32_t next_chain = 1; // binder is chain 0

    std::string line;
    while (std::getline(pf, line)) {
        if (line.size() < 54 || line.compare(0, 6, "ATOM  ") != 0) continue;
        char alt = line[16];
        if (alt != ' ' && alt != 'A') continue;
        std::string aname = detail::trim_ws(line.substr(12, 4));
        std::string rname = detail::trim_ws(line.substr(17, 3));
        std::string ch = detail::trim_ws(line.substr(21, 1));
        if (ch.empty()) ch = "A";
        if (!chain_filter.empty() && !chain_filter.count(ch)) continue;
        int a37 = detail::atom_name_to_37(aname);
        if (a37 < 0 || a37 == 36) continue; // skip H and OXT

        int rid = std::stoi(detail::trim_ws(line.substr(22, 4)));
        char icode = line[26];
        float x = std::stof(line.substr(30, 8));
        float y = std::stof(line.substr(38, 8));
        float z = std::stof(line.substr(46, 8));

        auto key = std::make_tuple(ch, rid, icode);
        auto it = res_map.find(key);
        if (it == res_map.end()) {
            size_t idx = residues.size();
            res_map[key] = idx;
            RawRes rr;
            rr.chain = ch;
            rr.res_id = rid;
            rr.aa = detail::aa3_to_idx(rname);
            residues.push_back(rr);
            it = res_map.find(key);
            if (!chain_ids.count(ch)) {
                chain_ids[ch] = next_chain++;
                tgt.orig_chain_names.push_back(ch);
            }
        }
        auto& r = residues[it->second];
        r.xyz_ang[a37][0] = x;
        r.xyz_ang[a37][1] = y;
        r.xyz_ang[a37][2] = z;
        r.mask[a37] = 1;
    }

    // Filter out any residue missing CA
    std::vector<RawRes> clean;
    clean.reserve(residues.size());
    for (const auto& r : residues) {
        if (r.mask[1]) clean.push_back(r);
    }
    if (clean.empty()) throw std::runtime_error("No valid residues with CA found in " + pdb_path);

    std::string def_chain = clean[0].chain;
    auto hs_set = detail::parse_hotspots(hotspots_spec, def_chain);

    // Center on all masked atoms (matching CoordsTensorCenteringTransform data_mode="all-atom")
    double sx = 0.0, sy = 0.0, sz = 0.0;
    size_t cnt = 0;
    for (const auto& r : clean) {
        for (int a = 0; a < 37; ++a) {
            if (r.mask[a]) {
                sx += r.xyz_ang[a][0];
                sy += r.xyz_ang[a][1];
                sz += r.xyz_ang[a][2];
                ++cnt;
            }
        }
    }
    double cx = cnt ? (sx / cnt) : 0.0;
    double cy = cnt ? (sy / cnt) : 0.0;
    double cz = cnt ? (sz / cnt) : 0.0;
    tgt.center_ang[0] = static_cast<float>(cx);
    tgt.center_ang[1] = static_cast<float>(cy);
    tgt.center_ang[2] = static_cast<float>(cz);

    const int Nt = static_cast<int>(clean.size());
    tgt.N_target = Nt;
    tgt.x_target.assign(static_cast<size_t>(Nt) * 37 * 3, 0.0f);
    tgt.target_mask.assign(static_cast<size_t>(Nt) * 37, 0);
    tgt.seq_target.resize(static_cast<size_t>(Nt));
    tgt.target_chains.resize(static_cast<size_t>(Nt));
    tgt.target_pdb_idx.resize(static_cast<size_t>(Nt));
    tgt.target_hotspot_mask.assign(static_cast<size_t>(Nt), 0.0f);

    for (int i = 0; i < Nt; ++i) {
        const auto& r = clean[i];
        tgt.seq_target[i] = r.aa;
        tgt.target_chains[i] = chain_ids[r.chain];
        tgt.target_pdb_idx[i] = r.res_id;
        if (hs_set.count({r.chain, r.res_id})) tgt.target_hotspot_mask[i] = 1.0f;
        for (int a = 0; a < 37; ++a) {
            tgt.target_mask[static_cast<size_t>(i) * 37 + a] = r.mask[a];
            if (r.mask[a]) {
                size_t off = (static_cast<size_t>(i) * 37 + a) * 3;
                tgt.x_target[off + 0] = static_cast<float>((r.xyz_ang[a][0] - cx) * 0.1);
                tgt.x_target[off + 1] = static_cast<float>((r.xyz_ang[a][1] - cy) * 0.1);
                tgt.x_target[off + 2] = static_cast<float>((r.xyz_ang[a][2] - cz) * 0.1);
            }
        }
    }
    return tgt;
}

// Write Atom37 binder + optional target complex PDB (coordinates converted nm -> Angstrom!)
inline void write_complexa_pdb(const std::string& path,
                               int N_binder,
                               const float* binder_coors_nm, // [N_binder, 37, 3]
                               const int32_t* binder_aatype, // [N_binder]
                               const ComplexaTargetInputs* target = nullptr,
                               bool restore_target_center = false) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Failed to open PDB for writing: " + path);
    const auto& a37_mask = restype_atom37_mask();
    float ox = (target && restore_target_center) ? target->center_ang[0] : 0.0f;
    float oy = (target && restore_target_center) ? target->center_ang[1] : 0.0f;
    float oz = (target && restore_target_center) ? target->center_ang[2] : 0.0f;

    int serial = 1;
    auto emit_atom = [&](const char* aname_s, const char* rname_s, char ch, int rid,
                         float x_a, float y_a, float z_a, float bfac, const char* elem_s) {
        char an[5] = "    ";
        size_t len = std::strlen(aname_s);
        if (len < 4) {
            an[0] = ' ';
            for (size_t k = 0; k < len; ++k) an[k + 1] = aname_s[k];
        } else {
            for (size_t k = 0; k < 4; ++k) an[k] = aname_s[k];
        }
        char buf[128];
        std::snprintf(buf, sizeof(buf),
                      "ATOM  %5d %4s %3s %c%4d    %8.3f%8.3f%8.3f  1.00%6.2f          %2s\n",
                      serial % 100000, an, rname_s, ch, rid % 10000, x_a, y_a, z_a, bfac, elem_s);
        out << buf;
        ++serial;
    };

    // Chain A: designed binder
    for (int i = 0; i < N_binder; ++i) {
        int aa = std::clamp(binder_aatype[i], 0, 19);
        for (int a = 0; a < 37; ++a) {
            if (!a37_mask[aa][a]) continue;
            size_t off = (static_cast<size_t>(i) * 37 + a) * 3;
            emit_atom(kAtom37Names[a], kOpenFoldAA3[aa], 'A', i + 1,
                      binder_coors_nm[off + 0] * 10.0f + ox,
                      binder_coors_nm[off + 1] * 10.0f + oy,
                      binder_coors_nm[off + 2] * 10.0f + oz,
                      1.00f, kAtom37Elem[a]);
        }
    }
    if (target && target->N_target > 0) {
        out << "TER\n";
        for (int i = 0; i < target->N_target; ++i) {
            int aa = std::clamp(target->seq_target[i], 0, 19);
            char ch = static_cast<char>('B' + ((std::max(1, target->target_chains[i]) - 1) % 25));
            for (int a = 0; a < 37; ++a) {
                if (!target->target_mask[static_cast<size_t>(i) * 37 + a]) continue;
                size_t off = (static_cast<size_t>(i) * 37 + a) * 3;
                emit_atom(kAtom37Names[a], kOpenFoldAA3[aa], ch, target->target_pdb_idx[i],
                          target->x_target[off + 0] * 10.0f + ox,
                          target->x_target[off + 1] * 10.0f + oy,
                          target->x_target[off + 2] * 10.0f + oz,
                          target->target_hotspot_mask[i], kAtom37Elem[a]);
            }
        }
    }
    out << "END\n";
    if (!out) throw std::runtime_error("Failed to flush PDB file: " + path);
}

}  // namespace complexa
}  // namespace vprot
