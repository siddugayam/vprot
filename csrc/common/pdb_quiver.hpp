#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vprot {

// ProteinMPNN alphabet: "ACDEFGHIKLMNPQRSTVWYX" (indices 0..20)
inline constexpr const char* MPNN_ALPHABET = "ACDEFGHIKLMNPQRSTVWYX";

// RoseTTAFold / RFantibody alphabet: "ARNDCQEGHILKMFPSTWYVX" (indices 0..20)
inline constexpr const char* RF_ALPHABET = "ARNDCQEGHILKMFPSTWYVX";

inline int aa3_to_mpnn(const std::string& aa3) {
    static const std::unordered_map<std::string, int> kMap = {
        {"ALA", 0},  {"CYS", 1},  {"ASP", 2},  {"GLU", 3},  {"PHE", 4},
        {"GLY", 5},  {"HIS", 6},  {"ILE", 7},  {"LYS", 8},  {"LEU", 9},
        {"MET", 10}, {"ASN", 11}, {"PRO", 12}, {"GLN", 13}, {"ARG", 14},
        {"SER", 15}, {"THR", 16}, {"VAL", 17}, {"TRP", 18}, {"TYR", 19},
        {"UNK", 20}, {"GAP", 20}, {"MSE", 10},
        {"HID", 6},  {"HIE", 6},  {"HIP", 6},  {"CYX", 1},
    };
    auto it = kMap.find(aa3);
    return it == kMap.end() ? 20 : it->second;
}

inline int aa1_to_mpnn(char c) {
    for (int i = 0; i < 21; ++i) {
        if (MPNN_ALPHABET[i] == c) return i;
    }
    return 20;
}

inline std::string mpnn_to_aa3(int idx) {
    static const char* kAA3[21] = {
        "ALA", "CYS", "ASP", "GLU", "PHE",
        "GLY", "HIS", "ILE", "LYS", "LEU",
        "MET", "ASN", "PRO", "GLN", "ARG",
        "SER", "THR", "VAL", "TRP", "TYR",
        "UNK"
    };
    if (idx < 0 || idx >= 21) return "UNK";
    return kAA3[idx];
}

struct BackbonePose {
    std::string tag;
    // Per-residue backbone atoms [L][4][3]: N, CA, C, O (NaN if missing)
    std::vector<std::array<std::array<float, 3>, 4>> xyz;
    std::vector<int32_t> seq_mpnn; // 0..20 in MPNN_ALPHABET
    std::vector<char> chain;       // 'H', 'L', 'T', etc.
    std::vector<int32_t> resnum;   // PDB residue number
    // CDR 1-indexed positions (matching RFantibody Pose.cdr_dict)
    std::map<std::string, std::vector<int32_t>> cdr_dict;

    int length() const { return static_cast<int>(seq_mpnn.size()); }
};

// Parse PDB lines matching RFantibody's Pose.from_pdblines() + REMARK PDBinfo-LABEL
inline std::string strip_trailing_cr(const std::string& s) {
    return (!s.empty() && s.back() == '\r') ? s.substr(0, s.size() - 1) : s;
}

inline BackbonePose parse_hlt_pdblines(const std::vector<std::string>& lines,
                                       const std::string& tag = "") {
    BackbonePose pose;
    pose.tag = tag;
    for (const char* name : {"H1", "H2", "H3", "L1", "L2", "L3"}) {
        pose.cdr_dict[name] = {};
    }

    // First pass: collect residues by CA atoms (handling altlocs and insertion codes)
    struct ResKey {
        char ch;
        int resno;
        char icode;
        bool operator<(const ResKey& o) const {
            if (ch != o.ch) return ch < o.ch;
            if (resno != o.resno) return resno < o.resno;
            return icode < o.icode;
        }
    };
    std::map<ResKey, int> lookup;
    for (const auto& raw_line : lines) {
        std::string line = strip_trailing_cr(raw_line);
        if (line.compare(0, 6, "ENDMDL") == 0) break;
        if (line.size() < 54) continue;
        if (line.compare(0, 4, "ATOM") != 0) continue;
        char alt = line[16];
        if (alt != ' ' && alt != 'A' && alt != '1') continue;
        std::string aname = line.substr(12, 4);
        size_t first_ns = aname.find_first_not_of(" \t");
        if (first_ns == std::string::npos) continue;
        aname = aname.substr(first_ns, aname.find_last_not_of(" \t") - first_ns + 1);
        if (aname != "N" && aname != "CA" && aname != "C" && aname != "O") continue;

        char ch = line[21];
        int resno = 0;
        try {
            resno = std::stoi(line.substr(22, 4));
        } catch (...) {
            continue;
        }
        char icode = line[26];
        std::string aa3 = line.substr(17, 3);
        ResKey key{ch, resno, icode};
        if (lookup.find(key) != lookup.end()) continue;
        int idx = static_cast<int>(pose.seq_mpnn.size());
        lookup[key] = idx;
        pose.seq_mpnn.push_back(aa3_to_mpnn(aa3));
        pose.chain.push_back(ch);
        pose.resnum.push_back(resno);
        float nanv = std::numeric_limits<float>::quiet_NaN();
        std::array<std::array<float, 3>, 4> atoms;
        for (int a = 0; a < 4; ++a) atoms[a] = {nanv, nanv, nanv};
        pose.xyz.push_back(atoms);
    }

    // Second pass: fill N, CA, C, O and parse REMARK PDBinfo-LABEL
    for (const auto& raw_line : lines) {
        std::string line = strip_trailing_cr(raw_line);
        if (line.compare(0, 6, "ENDMDL") == 0) break;
        if (line.rfind("REMARK PDBinfo-LABEL:", 0) == 0) {
            std::istringstream iss(line.substr(21));
            int resi1 = 0;
            std::string loop;
            if (iss >> resi1 >> loop) {
                for (char& c : loop) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
                if (pose.cdr_dict.count(loop)) {
                    pose.cdr_dict[loop].push_back(resi1);
                }
            }
            continue;
        }
        if (line.size() < 54 || line.compare(0, 4, "ATOM") != 0) continue;
        char alt = line[16];
        if (alt != ' ' && alt != 'A' && alt != '1') continue;
        std::string aname = line.substr(12, 4);
        size_t first_ns = aname.find_first_not_of(" \t");
        if (first_ns == std::string::npos) continue;
        aname = aname.substr(first_ns, aname.find_last_not_of(" \t") - first_ns + 1);
        int aidx = -1;
        if (aname == "N") aidx = 0;
        else if (aname == "CA") aidx = 1;
        else if (aname == "C") aidx = 2;
        else if (aname == "O") aidx = 3;
        else continue;

        char ch = line[21];
        int resno = 0;
        float x = 0.0f, y = 0.0f, z = 0.0f;
        try {
            resno = std::stoi(line.substr(22, 4));
            x = std::stof(line.substr(30, 8));
            y = std::stof(line.substr(38, 8));
            z = std::stof(line.substr(46, 8));
        } catch (...) {
            continue;
        }
        char icode = line[26];
        auto it = lookup.find(ResKey{ch, resno, icode});
        if (it == lookup.end()) continue;
        pose.xyz[it->second][aidx] = {x, y, z};
    }

    return pose;
}

inline BackbonePose parse_hlt_pdb(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Failed to open PDB: " + path);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(f, line)) lines.push_back(line);
    // Extract basename without .pdb
    size_t slash = path.find_last_of('/');
    std::string base = (slash == std::string::npos) ? path : path.substr(slash + 1);
    size_t dot = base.find_last_of('.');
    if (dot != std::string::npos) base = base.substr(0, dot);
    return parse_hlt_pdblines(lines, base);
}

inline std::vector<std::string> pose_to_pdblines(const BackbonePose& pose) {
    std::vector<std::string> out;
    out.reserve(pose.length() * 4 + 32);
    static const char* kAtomNames[4] = {" N  ", " CA ", " C  ", " O  "};
    int ctr = 1;
    char buf[128];
    for (int i = 0; i < pose.length(); ++i) {
        std::string aa3 = mpnn_to_aa3(pose.seq_mpnn[i]);
        for (int a = 0; a < 4; ++a) {
            float x = pose.xyz[i][a][0], y = pose.xyz[i][a][1], z = pose.xyz[i][a][2];
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
            int serial = ((ctr - 1) % 99999) + 1;
            ++ctr;
            int resseq = (i % 9999) + 1;
            std::snprintf(
                buf, sizeof(buf),
                "%-6s%5d %4s %3s %c%4d    %8.3f%8.3f%8.3f%6.2f%6.2f\n",
                "ATOM", serial, kAtomNames[a], aa3.c_str(), pose.chain[i],
                resseq, x, y, z,
                1.00f, 0.00f);
            out.emplace_back(buf);
        }
    }
    out.emplace_back("TER\n");
    for (const char* loop : {"H1", "H2", "H3", "L1", "L2", "L3"}) {
        auto it = pose.cdr_dict.find(loop);
        if (it == pose.cdr_dict.end()) continue;
        for (int resi1 : it->second) {
            std::snprintf(buf, sizeof(buf), "REMARK PDBinfo-LABEL:%5d %s\n", resi1, loop);
            out.emplace_back(buf);
        }
    }
    return out;
}

// Streaming native C++ Quiver (.qv) reader/writer matching rfantibody/util/quiver.py
struct QuiverRecord {
    std::string tag;
    std::string score_str;
    std::vector<std::string> pdblines;
};

inline std::vector<QuiverRecord> read_quiver(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Failed to open Quiver file: " + path);
    std::vector<QuiverRecord> records;
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("QV_TAG ", 0) == 0) {
            QuiverRecord rec;
            std::istringstream iss(line.substr(7));
            iss >> rec.tag;
            records.push_back(std::move(rec));
        } else if (line.rfind("QV_SCORE ", 0) == 0) {
            if (!records.empty()) {
                size_t p1 = line.find(' ', 9);
                if (p1 != std::string::npos) {
                    records.back().score_str = line.substr(p1 + 1);
                }
            }
        } else if (!records.empty() && !line.empty()) {
            records.back().pdblines.push_back(line);
        }
    }
    return records;
}

inline void write_quiver(const std::string& path, const std::vector<QuiverRecord>& records) {
    std::ofstream f(path);
    if (!f) throw std::runtime_error("Failed to write Quiver file: " + path);
    for (const auto& rec : records) {
        f << "QV_TAG " << rec.tag << "\n";
        if (!rec.score_str.empty()) {
            f << "QV_SCORE " << rec.tag << " " << rec.score_str << "\n";
        }
        for (const auto& l : rec.pdblines) {
            f << l;
            if (l.empty() || l.back() != '\n') f << "\n";
        }
        f << "\n";
    }
}

} // namespace vprot
