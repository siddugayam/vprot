#include "caliby_metal.hpp"
#include "pdb_quiver.hpp"
#include "serve_ipc.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace vprot;
using namespace vprot::invfold;

namespace {

template <typename T>
std::vector<T> read_raw_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Failed to open raw file: " + path);
    size_t nbytes = static_cast<size_t>(f.tellg());
    f.seekg(0, std::ios::beg);
    std::vector<T> data(nbytes / sizeof(T));
    f.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(nbytes));
    return data;
}

template <typename T>
void write_raw_file(const std::string& path, const std::vector<T>& data) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to write raw file: " + path);
    f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(T)));
}

std::vector<std::string> split_lines(const std::string& text) {
    std::vector<std::string> lines;
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) lines.push_back(line);
    return lines;
}

std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    size_t start = 0;
    while (start < s.size()) {
        size_t c = s.find(',', start);
        if (c == std::string::npos) c = s.size();
        std::string tok = s.substr(start, c - start);
        if (!tok.empty()) out.push_back(tok);
        start = c + 1;
    }
    return out;
}

CalibyStructureInput pose_to_caliby_input(const BackbonePose& pose,
                                          const std::vector<float>* seq_cond_override = nullptr) {
    int L = pose.length();
    if (L <= 0) throw std::runtime_error("Parsed PDB has zero residues");
    CalibyStructureInput inp;
    inp.L = L;
    inp.atom14_coords.assign(static_cast<size_t>(L) * 14 * 3, 0.0f);
    inp.atom14_cond_mask.assign(static_cast<size_t>(L) * 14, 0.0f);
    inp.restype.assign(L, CALIBY_AF3_UNK_IDX);
    inp.seq_cond_mask.assign(L, 0.0f);
    inp.token_exists_mask.assign(L, 0.0f);
    inp.residue_index.assign(L, 0);
    inp.asym_id.assign(L, 0);

    int cur_asym = 0;
    int cur_res_in_chain = 0;
    char prev_ch = pose.chain[0];
    for (int i = 0; i < L; ++i) {
        if (i > 0 && pose.chain[i] != prev_ch) {
            ++cur_asym;
            cur_res_in_chain = 0;
            prev_ch = pose.chain[i];
        }
        inp.asym_id[i] = cur_asym;
        inp.residue_index[i] = cur_res_in_chain++;
        char aa1 = MPNN_ALPHABET[pose.seq_mpnn[i]];
        inp.restype[i] = aa1_to_caliby(aa1);
        if (seq_cond_override && static_cast<int>(seq_cond_override->size()) == L) {
            inp.seq_cond_mask[i] = (*seq_cond_override)[i];
        }

        bool ca_valid = std::isfinite(pose.xyz[i][1][0]) &&
                        std::isfinite(pose.xyz[i][1][1]) &&
                        std::isfinite(pose.xyz[i][1][2]);
        inp.token_exists_mask[i] = ca_valid ? 1.0f : 0.0f;
        for (int a = 0; a < 4; ++a) {
            float x = pose.xyz[i][a][0];
            float y = pose.xyz[i][a][1];
            float z = pose.xyz[i][a][2];
            if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
                inp.atom14_coords[(i * 14 + a) * 3 + 0] = x;
                inp.atom14_coords[(i * 14 + a) * 3 + 1] = y;
                inp.atom14_coords[(i * 14 + a) * 3 + 2] = z;
                inp.atom14_cond_mask[i * 14 + a] = ca_valid ? 1.0f : 0.0f;
            }
        }
    }
    return inp;
}

void build_design_mask_from_req(const BackbonePose& pose,
                                const std::string& chains_spec,
                                const std::string& design_pos_spec,
                                std::vector<float>& design_mask) {
    int L = pose.length();
    if (chains_spec.empty() && design_pos_spec.empty()) {
        design_mask.assign(L, 1.0f);
        return;
    }
    design_mask.assign(L, 0.0f);
    if (!chains_spec.empty()) {
        auto chs = split_csv(chains_spec);
        for (int i = 0; i < L; ++i) {
            for (const auto& c : chs) {
                if (!c.empty() && pose.chain[i] == c[0]) {
                    design_mask[i] = 1.0f;
                    break;
                }
            }
        }
    }
    if (!design_pos_spec.empty()) {
        for (const auto& tok : split_csv(design_pos_spec)) {
            size_t dash = tok.find('-');
            if (dash != std::string::npos) {
                int lo = std::stoi(tok.substr(0, dash));
                int hi = std::stoi(tok.substr(dash + 1));
                for (int r = lo; r <= hi; ++r) {
                    if (r >= 1 && r <= L) design_mask[r - 1] = 1.0f;
                }
            } else {
                int r = std::stoi(tok);
                if (r >= 1 && r <= L) design_mask[r - 1] = 1.0f;
            }
        }
    }
}

void print_usage() {
    printf(
        "Usage (Apple Silicon Metal backend):\n"
        "  vprot-caliby verify --weights <caliby.cudw> --fixture-dir <dir> --L <L> [--exact|--fast]\n"
        "  vprot-caliby score  --weights <caliby.cudw> --pdb <in.pdb> [--seq SEQ] [--exact|--fast]\n"
        "  vprot-caliby design --weights <caliby.cudw> --pdb <in.pdb> [--num-seqs 1] [--temp 0.01] [--sweeps 500] [--seed 42] [--omit \"\"] [--no-lcp] [--greedy] [--exact|--fast]\n"
        "  vprot-caliby serve  --weights <caliby.cudw> [--fast|--exact] [--model-name vprot-caliby]\n");
}

int run_verify(int argc, char** argv) {
    std::string weights_path, fix_dir;
    int L = 0;
    bool exact_fp32 = true;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
        else if (a == "--fixture-dir" && i + 1 < argc) fix_dir = argv[++i];
        else if (a == "--L" && i + 1 < argc) L = std::atoi(argv[++i]);
        else if (a == "--exact") exact_fp32 = true;
        else if (a == "--fast") exact_fp32 = false;
    }
    if (weights_path.empty() || fix_dir.empty() || L <= 0) {
        fprintf(stderr, "verify requires --weights, --fixture-dir, --L\n");
        return 1;
    }

    CalibyStructureInput inp;
    inp.L = L;
    inp.atom14_coords = read_raw_file<float>(fix_dir + "/atom14_coords.f32");
    inp.atom14_cond_mask = read_raw_file<float>(fix_dir + "/atom14_cond_mask.f32");
    inp.restype = read_raw_file<int32_t>(fix_dir + "/restype.i32");
    inp.seq_cond_mask = read_raw_file<float>(fix_dir + "/seq_cond_mask.f32");
    inp.token_exists_mask = read_raw_file<float>(fix_dir + "/token_exists_mask.f32");
    inp.residue_index = read_raw_file<int32_t>(fix_dir + "/residue_index.i32");
    inp.asym_id = read_raw_file<int32_t>(fix_dir + "/asym_id.i32");

    CalibyEngine eng;
    eng.load_weights(weights_path, exact_fp32);

    auto t0 = std::chrono::high_resolution_clock::now();
    CalibyPottsParams potts;
    eng.predict_potts(inp, potts);

    write_raw_file(fix_dir + "/cu_h.f32", potts.h);
    write_raw_file(fix_dir + "/cu_J.f32", potts.J);
    write_raw_file(fix_dir + "/cu_edge_idx.i32", potts.edge_idx);
    if (!potts.logits.empty()) {
        write_raw_file(fix_dir + "/cu_logits.f32", potts.logits);
    }

    std::vector<int32_t> seq_potts(L);
    for (int i = 0; i < L; ++i) {
        int r = inp.restype[i];
        seq_potts[i] = (r >= 0 && r < 21) ? r : (r == CALIBY_AF3_GAP_IDX ? CALIBY_POTTS_GAP_IDX : CALIBY_POTTS_UNK_IDX);
    }
    double U = 0.0, mean_ll = 0.0;
    std::vector<float> U_i;
    eng.score_sequence(potts, seq_potts.data(), U, mean_ll, &U_i);
    write_raw_file(fix_dir + "/cu_U_i.f32", U_i);

    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    printf("vprot-caliby verify (%s, %s): L=%d, K=%d, U=%.6f, mean_ll=%.6f, elapsed=%.2f ms\n",
           exact_fp32 ? "exact" : "fast", eng.device_name().c_str(), L, potts.K, U, mean_ll, ms);
    return 0;
}

int run_score(int argc, char** argv) {
    std::string weights_path, pdb_path, seq_override;
    bool exact_fp32 = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
        else if (a == "--pdb" && i + 1 < argc) pdb_path = argv[++i];
        else if (a == "--seq" && i + 1 < argc) seq_override = argv[++i];
        else if (a == "--exact") exact_fp32 = true;
        else if (a == "--fast") exact_fp32 = false;
    }
    if (weights_path.empty() || pdb_path.empty()) {
        fprintf(stderr, "score requires --weights and --pdb\n");
        return 1;
    }
    auto pose = parse_hlt_pdb(pdb_path);
    auto inp = pose_to_caliby_input(pose);
    int L = inp.L;
    std::vector<int32_t> seq_potts(L);
    if (!seq_override.empty()) {
        if (static_cast<int>(seq_override.size()) != L) {
            fprintf(stderr, "Sequence length %zu does not match structure length %d\n", seq_override.size(), L);
            return 1;
        }
        for (int i = 0; i < L; ++i) seq_potts[i] = aa1_to_caliby(seq_override[i]);
    } else {
        for (int i = 0; i < L; ++i) seq_potts[i] = inp.restype[i];
    }

    CalibyEngine eng;
    eng.load_weights(weights_path, exact_fp32);
    auto t0 = std::chrono::high_resolution_clock::now();
    CalibyPottsParams potts;
    eng.predict_potts(inp, potts);
    double U = 0.0, mean_ll = 0.0;
    eng.score_sequence(potts, seq_potts.data(), U, mean_ll);
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    printf("L=%d U=%.6f ll=%.6f score=%.6f elapsed_ms=%.2f\n", L, U, mean_ll, -mean_ll, ms);
    return 0;
}

int run_design(int argc, char** argv) {
    std::string weights_path, pdb_path, omit_str;
    int num_seqs = 1, sweeps = 500, seed = 42;
    float temp = 0.01f;
    bool use_lcp = true, greedy = false, exact_fp32 = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
        else if (a == "--pdb" && i + 1 < argc) pdb_path = argv[++i];
        else if (a == "--num-seqs" && i + 1 < argc) num_seqs = std::atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temp = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--sweeps" && i + 1 < argc) sweeps = std::atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::atoi(argv[++i]);
        else if (a == "--omit" && i + 1 < argc) omit_str = argv[++i];
        else if (a == "--no-lcp") use_lcp = false;
        else if (a == "--greedy") greedy = true;
        else if (a == "--exact") exact_fp32 = true;
        else if (a == "--fast") exact_fp32 = false;
    }
    if (weights_path.empty() || pdb_path.empty()) {
        fprintf(stderr, "design requires --weights and --pdb\n");
        return 1;
    }
    auto pose = parse_hlt_pdb(pdb_path);
    auto inp = pose_to_caliby_input(pose);
    int L = inp.L;

    CalibyEngine eng;
    eng.load_weights(weights_path, exact_fp32);
    auto t0 = std::chrono::high_resolution_clock::now();
    CalibyPottsParams potts;
    eng.predict_potts(inp, potts);

    CalibySampleOptions opts;
    opts.num_sweeps = sweeps;
    opts.temperature = temp;
    opts.use_lcp_penalty = use_lcp;
    opts.greedy = greedy;
    opts.seed = seed;
    for (char c : omit_str) {
        int idx = aa1_to_caliby(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
        if (idx >= 0 && idx < CALIBY_POTTS_VOCAB) opts.omit_tokens[idx] = 1.0f;
    }

    std::vector<int32_t> sampled(static_cast<size_t>(num_seqs) * L);
    std::vector<double> energies(num_seqs, 0.0);
    std::vector<double> lls(num_seqs, 0.0);
    eng.sample_potts_dlmc(potts, num_seqs, inp.restype.data(), nullptr, inp.asym_id.data(),
                          opts, sampled.data(), energies.data(), lls.data());
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    for (int b = 0; b < num_seqs; ++b) {
        std::string seq(L, 'X');
        int match = 0;
        for (int i = 0; i < L; ++i) {
            int aa = sampled[static_cast<size_t>(b) * L + i];
            seq[i] = caliby_to_aa1(aa);
            if (aa == inp.restype[i]) ++match;
        }
        printf(">sample_%d energy=%.5f score=%.5f seqid=%.4f elapsed_ms=%.2f\n%s\n",
               b, energies[b], -lls[b], static_cast<double>(match) / L, ms, seq.c_str());
    }
    return 0;
}

int run_serve(int argc, char** argv) {
    using namespace vprot::serve;
    std::string weights_path;
    std::string model_name = "vprot-caliby";
    bool exact_fp32 = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
        else if (a == "--model-name" && i + 1 < argc) model_name = argv[++i];
        else if (a == "--exact") exact_fp32 = true;
        else if (a == "--fast") exact_fp32 = false;
    }
    if (weights_path.empty()) {
        fprintf(stderr, "serve requires --weights <caliby.cudw>\n");
        return 1;
    }

    CalibyEngine eng;
    eng.load_weights(weights_path, exact_fp32);

    auto vs = eng.vmm_stats();
    std::string extra = std::string("\"precision\":") + json_escape(exact_fp32 ? "exact" : "fast") +
                        ",\"backend\":\"metal\",\"device\":" + json_escape(eng.device_name());
    emit_ready_banner(model_name, vs.vmm_active, vs.physical_mapped_bytes / (1024.0 * 1024.0), extra);

    uint64_t req_count = 0;
    std::string line;
    bool overflow = false;
    while (read_json_line(std::cin, line, overflow)) {
        if (overflow) {
            if (!emit_error_reply("", "Request line exceeds 64 MiB limit")) break;
            continue;
        }
        if (line.empty()) continue;
        std::string req_id;
        try {
            JsonValue req = parse_json(line);
            req_id = req.get_id_string("id");
            std::string op = req.get_string("op", "design");

            if (op == "quit") {
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id) << ",\"ok\":true,\"event\":\"bye\"}";
                emit_json_line(oss.str());
                break;
            }
            if (op == "ping") {
                double used_mb = 0, free_mb = 0, total_mb = 0;
                query_vram_mb(used_mb, free_mb, total_mb);
                auto s = eng.vmm_stats();
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"model\":" << json_escape(model_name)
                    << ",\"precision\":" << json_escape(exact_fp32 ? "exact" : "fast")
                    << ",\"backend\":\"metal\",\"device\":" << json_escape(eng.device_name())
                    << ",\"requests\":" << req_count
                    << ",\"vmm_active\":" << (s.vmm_active ? "true" : "false")
                    << ",\"vmm_mapped_mb\":" << fmt_double(s.physical_mapped_bytes / (1024.0 * 1024.0), 2)
                    << ",\"vram_used_mb\":" << fmt_double(used_mb, 2)
                    << ",\"vram_free_mb\":" << fmt_double(free_mb, 2)
                    << ",\"vram_total_mb\":" << fmt_double(total_mb, 2) << "}";
                emit_json_line(oss.str());
                continue;
            }
            if (op == "trim") {
                size_t reclaimed = eng.trim_scratch();
                double used_mb = 0, free_mb = 0, total_mb = 0;
                query_vram_mb(used_mb, free_mb, total_mb);
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"reclaimed_mb\":" << fmt_double(reclaimed / (1024.0 * 1024.0), 2)
                    << ",\"vram_used_mb\":" << fmt_double(used_mb, 2) << "}";
                emit_json_line(oss.str());
                continue;
            }

            if (op == "design" || op == "score") {
                auto t0 = std::chrono::high_resolution_clock::now();
                std::vector<BackbonePose> poses;
                if (req.has("pdbs") && req.at("pdbs").is_array() && !req.at("pdbs").arr.empty()) {
                    const auto& arr = req.at("pdbs").arr;
                    if (arr.size() > 64) throw std::runtime_error("pdbs ensemble exceeds maximum 64 conformers");
                    for (size_t m = 0; m < arr.size(); ++m) {
                        if (!arr[m].is_string()) throw std::runtime_error("pdbs entries must be strings");
                        const std::string& p = arr[m].str;
                        if (p.find('\n') != std::string::npos) {
                            poses.push_back(parse_hlt_pdblines(split_lines(p), "conf_" + std::to_string(m)));
                        } else {
                            poses.push_back(parse_hlt_pdb(p));
                        }
                    }
                } else if (req.has("pdb") && req.at("pdb").is_string() && !req.at("pdb").str.empty()) {
                    poses.push_back(parse_hlt_pdblines(split_lines(req.at("pdb").str), "inline"));
                } else if (req.has("pdb_path") && req.at("pdb_path").is_string() && !req.at("pdb_path").str.empty()) {
                    poses.push_back(parse_hlt_pdb(req.at("pdb_path").str));
                } else {
                    throw std::runtime_error("vprot-caliby " + op + " requires 'pdb', 'pdb_path', or 'pdbs'");
                }

                int L = poses[0].length();
                if (L <= 0 || L > 4096) throw std::runtime_error("Invalid structure length L");
                std::vector<float> design_mask;
                build_design_mask_from_req(poses[0],
                                           req.get_string("chains_to_design", ""),
                                           req.get_string("design_positions", ""),
                                           design_mask);
                int num_designable = 0;
                std::vector<float> seq_cond_mask(L, 0.0f);
                for (int i = 0; i < L; ++i) {
                    if (design_mask[i] > 0.5f) {
                        ++num_designable;
                        seq_cond_mask[i] = 0.0f;
                    } else {
                        seq_cond_mask[i] = 1.0f;
                    }
                }

                std::vector<CalibyStructureInput> inputs;
                inputs.reserve(poses.size());
                for (const auto& ps : poses) {
                    inputs.push_back(pose_to_caliby_input(ps, op == "design" ? &seq_cond_mask : nullptr));
                }

                CalibyPottsParams potts;
                eng.predict_potts_ensemble(inputs, potts);

                std::string native_seq(L, 'X');
                for (int i = 0; i < L; ++i) native_seq[i] = caliby_to_aa1(inputs[0].restype[i]);

                if (op == "score") {
                    std::string seq = req.get_string("seq", req.get_string("sequence", native_seq));
                    if (static_cast<int>(seq.size()) != L) {
                        throw std::runtime_error("Sequence length does not match structure length");
                    }
                    std::vector<int32_t> sp(L);
                    for (int i = 0; i < L; ++i) sp[i] = aa1_to_caliby(seq[i]);
                    double U = 0.0, mean_ll = 0.0;
                    eng.score_sequence(potts, sp.data(), U, mean_ll);
                    auto t1 = std::chrono::high_resolution_clock::now();
                    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                    std::ostringstream oss;
                    oss << "{\"id\":" << json_escape(req_id)
                        << ",\"ok\":true,\"L\":" << L
                        << ",\"seq\":" << json_escape(seq)
                        << ",\"score\":" << fmt_double(-mean_ll, 6)
                        << ",\"energy\":" << fmt_double(U, 5)
                        << ",\"ll\":" << fmt_double(mean_ll, 6)
                        << ",\"elapsed_ms\":" << fmt_double(ms, 3) << "}";
                    ++req_count;
                    emit_json_line(oss.str());
                    continue;
                }

                int num_seqs = req.get_int("num_seqs", 1);
                float temp = static_cast<float>(req.get_double("temp", 0.01));
                int sweeps = req.get_int("sweeps", 500);
                int seed = req.get_int("seed", 42);
                bool greedy = req.get_bool("greedy", false);
                bool use_lcp = req.get_bool("use_lcp", true);
                std::string omit_str = req.get_string("omit", "");
                if (num_seqs < 1 || num_seqs > 512) throw std::runtime_error("num_seqs must be in [1, 512]");
                if (!greedy && !(temp > 0.0f)) throw std::runtime_error("temp must be > 0 when greedy=false");

                CalibySampleOptions opts;
                opts.num_sweeps = sweeps;
                opts.temperature = temp;
                opts.use_lcp_penalty = use_lcp;
                opts.greedy = greedy;
                opts.seed = seed;
                for (char c : omit_str) {
                    int idx = aa1_to_caliby(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
                    if (idx >= 0 && idx < CALIBY_POTTS_VOCAB) opts.omit_tokens[idx] = 1.0f;
                }

                std::vector<int32_t> sampled(static_cast<size_t>(num_seqs) * L);
                std::vector<double> energies(num_seqs, 0.0);
                std::vector<double> lls(num_seqs, 0.0);
                eng.sample_potts_dlmc(potts, num_seqs, inputs[0].restype.data(), design_mask.data(),
                                      inputs[0].asym_id.data(), opts, sampled.data(), energies.data(), lls.data());
                auto t1 = std::chrono::high_resolution_clock::now();
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"L\":" << L
                    << ",\"num_designable\":" << num_designable
                    << ",\"num_seqs\":" << num_seqs
                    << ",\"temperature\":" << fmt_double(temp, 6)
                    << ",\"elapsed_ms\":" << fmt_double(ms, 3)
                    << ",\"native_seq\":" << json_escape(native_seq)
                    << ",\"sequences\":[";
                for (int b = 0; b < num_seqs; ++b) {
                    std::string out_seq(L, 'X');
                    int match = 0;
                    for (int i = 0; i < L; ++i) {
                        int aa = sampled[static_cast<size_t>(b) * L + i];
                        out_seq[i] = caliby_to_aa1(aa);
                        if (design_mask[i] > 0.5f && aa == inputs[0].restype[i]) ++match;
                    }
                    double seqid = num_designable > 0 ? static_cast<double>(match) / num_designable : 1.0;
                    if (b > 0) oss << ",";
                    oss << "{\"sample\":" << b
                        << ",\"seq\":" << json_escape(out_seq)
                        << ",\"score\":" << fmt_double(-lls[b], 5)
                        << ",\"energy\":" << fmt_double(energies[b], 5)
                        << ",\"seqid\":" << fmt_double(seqid, 5) << "}";
                }
                oss << "]}";
                ++req_count;
                emit_json_line(oss.str());
                continue;
            }
            emit_error_reply(req_id, "Unknown op for vprot-caliby daemon: " + op);
        } catch (const std::exception& e) {
            emit_error_reply(req_id, e.what());
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }
    std::string cmd = argv[1];
    try {
        if (cmd == "verify") return run_verify(argc, argv);
        if (cmd == "score") return run_score(argc, argv);
        if (cmd == "design") return run_design(argc, argv);
        if (cmd == "serve" || cmd == "--serve") return run_serve(argc, argv);
        print_usage();
        return 1;
    } catch (const std::exception& e) {
        fprintf(stderr, "vprot-caliby error: %s\n", e.what());
        return 1;
    }
}
