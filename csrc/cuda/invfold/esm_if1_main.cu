#include "esm_if1.cuh"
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
#include <limits>
#include <random>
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

// Extract N, CA, C coordinates and native sequence (for optional single chain or multichain concatenation).
// For multichain (chain == '\0' and multiple chains present), matches ESM-IF1 multichain_util:
// joins chains with 10-residue NaN span breaks (or single chain if chain specified).
void extract_esm_if1_coords(const BackbonePose& pose,
                            char target_chain,
                            bool multichain_breaks,
                            std::vector<float>& coords_out,
                            std::string& native_seq_out,
                            int& target_len_out,
                            std::vector<int>& chain_indices_out) {
    coords_out.clear();
    native_seq_out.clear();
    chain_indices_out.clear();

    std::vector<char> chains_order;
    for (char c : pose.chain) {
        if (std::find(chains_order.begin(), chains_order.end(), c) == chains_order.end()) {
            chains_order.push_back(c);
        }
    }
    if (chains_order.empty()) throw std::runtime_error("PDB has no residues");

    std::vector<char> selected;
    if (target_chain != '\0') {
        selected.push_back(target_chain);
        if (multichain_breaks) {
            for (char c : chains_order) {
                if (c != target_chain) selected.push_back(c);
            }
        }
    } else {
        selected = chains_order;
    }

    float nanv = std::numeric_limits<float>::quiet_NaN();
    target_len_out = 0;
    for (size_t ci = 0; ci < selected.size(); ++ci) {
        char ch = selected[ci];
        if (ci > 0 && multichain_breaks) {
            // 10-residue NaN span separator matching esm.inverse_folding.multichain_util.concatenate_coords
            for (int pad = 0; pad < 10; ++pad) {
                for (int k = 0; k < 9; ++k) coords_out.push_back(nanv);
                native_seq_out.push_back('X');
            }
        }
        int cnt_ch = 0;
        for (int i = 0; i < pose.length(); ++i) {
            if (pose.chain[i] != ch) continue;
            for (int a = 0; a < 3; ++a) {
                coords_out.push_back(pose.xyz[i][a][0]);
                coords_out.push_back(pose.xyz[i][a][1]);
                coords_out.push_back(pose.xyz[i][a][2]);
            }
            native_seq_out.push_back(MPNN_ALPHABET[pose.seq_mpnn[i]]);
            if (ci == 0) chain_indices_out.push_back(static_cast<int>(native_seq_out.size()) - 1);
            ++cnt_ch;
        }
        if (ci == 0) target_len_out = cnt_ch;
    }
    if (!multichain_breaks) {
        target_len_out = static_cast<int>(native_seq_out.size());
        chain_indices_out.resize(target_len_out);
        for (int i = 0; i < target_len_out; ++i) chain_indices_out[i] = i;
    }
}

void set_standard_aa_filter(EsmIf1SampleOptions& opts, const std::string& omit_str, bool allow_special = false) {
    // Allow only standard 20 amino acids (indices 4..23 in ESM-IF1 alphabet) by default when designing!
    for (int v = 0; v < ESM_IF1_VOCAB; ++v) opts.omit_tokens[v] = 0.0f;
    if (!allow_special) {
        for (int v = 0; v < 4; ++v) opts.omit_tokens[v] = 1.0f;
        for (int v = 24; v < ESM_IF1_VOCAB; ++v) opts.omit_tokens[v] = 1.0f;
    }
    for (char c : omit_str) {
        int idx = aa1_to_esm_if1(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
        if (idx >= 0 && idx < ESM_IF1_VOCAB) opts.omit_tokens[idx] = 1.0f;
    }
}

void print_usage() {
    printf(
        "Usage:\n"
        "  vprot-esm-if1 verify --weights <esm_if1.cudw> --fixture-dir <dir> --L <L> [--exact|--fast] [--temp 1.0] [--greedy]\n"
        "  vprot-esm-if1 score  --weights <esm_if1.cudw> --pdb <in.pdb> [--chain A] [--seq SEQ] [--exact|--fast]\n"
        "  vprot-esm-if1 design --weights <esm_if1.cudw> --pdb <in.pdb> [--chain A] [--num-seqs 1] [--temp 1.0] [--seed 42] [--greedy] [--omit \"\"] [--exact|--fast]\n"
        "  vprot-esm-if1 serve  --weights <esm_if1.cudw> [--fast|--exact] [--model-name vprot-esm-if1]\n");
}

int run_verify(int argc, char** argv) {
    std::string weights_path, fix_dir;
    int L = 0;
    bool exact_fp32 = true;
    bool greedy = true;
    float temp = 1.0f;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
        else if (a == "--fixture-dir" && i + 1 < argc) fix_dir = argv[++i];
        else if (a == "--L" && i + 1 < argc) L = std::atoi(argv[++i]);
        else if (a == "--exact") exact_fp32 = true;
        else if (a == "--fast") exact_fp32 = false;
        else if (a == "--greedy") greedy = true;
        else if (a == "--temp" && i + 1 < argc) temp = static_cast<float>(std::atof(argv[++i]));
    }
    if (weights_path.empty() || fix_dir.empty() || L <= 0) {
        fprintf(stderr, "verify requires --weights, --fixture-dir, --L\n");
        return 1;
    }

    auto coords = read_raw_file<float>(fix_dir + "/coords.f32");
    auto target_tokens = read_raw_file<int32_t>(fix_dir + "/target_tokens.i32");
    std::vector<float> conf;
    {
        std::ifstream fc(fix_dir + "/confidence.f32", std::ios::binary);
        if (fc) conf = read_raw_file<float>(fix_dir + "/confidence.f32");
    }

    EsmIf1Engine eng;
    eng.load_weights(weights_path, exact_fp32);

    auto t0 = std::chrono::high_resolution_clock::now();
    eng.encode_backbone(L, coords.data(), conf.empty() ? nullptr : conf.data());

    std::vector<float> enc_out;
    int L_enc = 0;
    eng.copy_encoder_out_to_host(enc_out, L_enc);
    write_raw_file(fix_dir + "/cu_encoder_out.f32", enc_out);

    std::vector<float> logits(static_cast<size_t>(L) * ESM_IF1_VOCAB);
    std::vector<float> nll(L);
    double ll_full = 0.0, ll_coord = 0.0;
    eng.score_sequence(target_tokens.data(), ESM_IF1_CATH_IDX, logits.data(), nll.data(), ll_full, ll_coord);
    write_raw_file(fix_dir + "/cu_logits.f32", logits);
    write_raw_file(fix_dir + "/cu_nll.f32", nll);

    EsmIf1SampleOptions opts;
    opts.temperature = temp;
    opts.greedy = greedy;
    // Match raw upstream sample (unrestricted vocab) for greedy parity check
    std::vector<int32_t> sampled(L);
    double sampled_ll = 0.0;
    eng.sample_batched(1, nullptr, opts, nullptr, sampled.data(), &sampled_ll);
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    write_raw_file(fix_dir + "/cu_greedy_tokens.i32", sampled);

    printf("vprot-esm-if1 verify (%s): L=%d, ll_full=%.6f, ll_withcoord=%.6f, greedy_ll=%.6f, elapsed=%.2f ms\n",
           exact_fp32 ? "exact" : "fast", L, ll_full, ll_coord, sampled_ll, ms);
    return 0;
}

int run_score(int argc, char** argv) {
    std::string weights_path, pdb_path, seq_override;
    char chain = '\0';
    bool exact_fp32 = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
        else if (a == "--pdb" && i + 1 < argc) pdb_path = argv[++i];
        else if (a == "--chain" && i + 1 < argc) chain = argv[++i][0];
        else if (a == "--seq" && i + 1 < argc) seq_override = argv[++i];
        else if (a == "--exact") exact_fp32 = true;
        else if (a == "--fast") exact_fp32 = false;
    }
    if (weights_path.empty() || pdb_path.empty()) {
        fprintf(stderr, "score requires --weights and --pdb\n");
        return 1;
    }
    auto pose = parse_hlt_pdb(pdb_path);
    std::vector<float> coords;
    std::string native_seq;
    int tlen = 0;
    std::vector<int> cidx;
    extract_esm_if1_coords(pose, chain, false, coords, native_seq, tlen, cidx);
    std::string seq = seq_override.empty() ? native_seq : seq_override;
    int L = static_cast<int>(coords.size() / 9);
    if (static_cast<int>(seq.size()) != L) {
        fprintf(stderr, "Sequence length %zu does not match structure length %d\n", seq.size(), L);
        return 1;
    }
    std::vector<int32_t> toks(L);
    for (int i = 0; i < L; ++i) toks[i] = aa1_to_esm_if1(seq[i]);

    EsmIf1Engine eng;
    eng.load_weights(weights_path, exact_fp32);
    auto t0 = std::chrono::high_resolution_clock::now();
    eng.encode_backbone(L, coords.data());
    double ll_full = 0.0, ll_coord = 0.0;
    eng.score_sequence(toks.data(), ESM_IF1_CATH_IDX, nullptr, nullptr, ll_full, ll_coord);
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    printf("L=%d ll=%.6f ll_withcoord=%.6f perplexity=%.4f elapsed_ms=%.2f\n",
           L, ll_full, ll_coord, std::exp(-ll_full), ms);
    return 0;
}

int run_design(int argc, char** argv) {
    std::string weights_path, pdb_path, omit_str;
    char chain = '\0';
    int num_seqs = 1, seed = 42;
    float temp = 1.0f;
    bool greedy = false, exact_fp32 = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
        else if (a == "--pdb" && i + 1 < argc) pdb_path = argv[++i];
        else if (a == "--chain" && i + 1 < argc) chain = argv[++i][0];
        else if (a == "--num-seqs" && i + 1 < argc) num_seqs = std::atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temp = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--seed" && i + 1 < argc) seed = std::atoi(argv[++i]);
        else if (a == "--omit" && i + 1 < argc) omit_str = argv[++i];
        else if (a == "--greedy") greedy = true;
        else if (a == "--exact") exact_fp32 = true;
        else if (a == "--fast") exact_fp32 = false;
    }
    if (weights_path.empty() || pdb_path.empty()) {
        fprintf(stderr, "design requires --weights and --pdb\n");
        return 1;
    }
    auto pose = parse_hlt_pdb(pdb_path);
    std::vector<float> coords;
    std::string native_seq;
    int tlen = 0;
    std::vector<int> cidx;
    extract_esm_if1_coords(pose, chain, false, coords, native_seq, tlen, cidx);
    int L = static_cast<int>(coords.size() / 9);

    EsmIf1Engine eng;
    eng.load_weights(weights_path, exact_fp32);
    auto t0 = std::chrono::high_resolution_clock::now();
    eng.encode_backbone(L, coords.data());

    EsmIf1SampleOptions opts;
    opts.temperature = temp;
    opts.greedy = greedy || (temp <= 1e-5f);
    set_standard_aa_filter(opts, omit_str);

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    std::vector<float> uniforms(static_cast<size_t>(num_seqs) * L);
    for (auto& u : uniforms) u = ud(rng);

    std::vector<int32_t> sampled(static_cast<size_t>(num_seqs) * L);
    std::vector<double> lls(num_seqs, 0.0);
    eng.sample_batched(num_seqs, nullptr, opts, opts.greedy ? nullptr : uniforms.data(), sampled.data(), lls.data());
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    for (int b = 0; b < num_seqs; ++b) {
        std::string seq(L, 'X');
        int match = 0;
        for (int i = 0; i < L; ++i) {
            seq[i] = esm_if1_to_aa1(sampled[static_cast<size_t>(b) * L + i]);
            if (seq[i] == native_seq[i]) ++match;
        }
        printf(">sample_%d score=%.5f ll=%.5f seqid=%.4f elapsed_ms=%.2f\n%s\n",
               b, -lls[b], lls[b], static_cast<double>(match) / L, ms, seq.c_str());
    }
    return 0;
}

int run_serve(int argc, char** argv) {
    using namespace vprot::serve;
    std::string weights_path;
    std::string model_name = "vprot-esm-if1";
    bool exact_fp32 = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
        else if (a == "--model-name" && i + 1 < argc) model_name = argv[++i];
        else if (a == "--exact") exact_fp32 = true;
        else if (a == "--fast") exact_fp32 = false;
    }
    if (weights_path.empty()) {
        fprintf(stderr, "serve requires --weights <esm_if1.cudw>\n");
        return 1;
    }

    EsmIf1Engine eng;
    eng.load_weights(weights_path, exact_fp32);

    auto vs = eng.vmm_stats();
    std::string extra = std::string("\"precision\":") + json_escape(exact_fp32 ? "exact" : "fast");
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
                BackbonePose pose;
                if (req.has("pdb") && req.at("pdb").is_string() && !req.at("pdb").str.empty()) {
                    pose = parse_hlt_pdblines(split_lines(req.at("pdb").str), "inline");
                } else if (req.has("pdb_path") && req.at("pdb_path").is_string() && !req.at("pdb_path").str.empty()) {
                    pose = parse_hlt_pdb(req.at("pdb_path").str);
                } else {
                    throw std::runtime_error("vprot-esm-if1 " + op + " requires 'pdb' or 'pdb_path'");
                }
                std::string chain_str = req.get_string("chain", req.get_string("chains_to_design", ""));
                char ch = chain_str.empty() ? '\0' : chain_str[0];
                bool multichain_ctx = req.get_bool("multichain_backbone", false);

                std::vector<float> coords;
                std::string native_seq;
                int tlen = 0;
                std::vector<int> cidx;
                extract_esm_if1_coords(pose, ch, multichain_ctx, coords, native_seq, tlen, cidx);
                int L = static_cast<int>(coords.size() / 9);
                if (L <= 0 || L > 4096) throw std::runtime_error("Invalid structure length L");

                eng.encode_backbone(L, coords.data());

                if (op == "score") {
                    std::string seq = req.get_string("seq", req.get_string("sequence", native_seq));
                    if (static_cast<int>(seq.size()) != L) {
                        throw std::runtime_error("Sequence length does not match structure length");
                    }
                    std::vector<int32_t> toks(L);
                    for (int i = 0; i < L; ++i) toks[i] = aa1_to_esm_if1(seq[i]);
                    double ll_full = 0.0, ll_coord = 0.0;
                    eng.score_sequence(toks.data(), ESM_IF1_CATH_IDX, nullptr, nullptr, ll_full, ll_coord);
                    auto t1 = std::chrono::high_resolution_clock::now();
                    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                    std::ostringstream oss;
                    oss << "{\"id\":" << json_escape(req_id)
                        << ",\"ok\":true,\"L\":" << L
                        << ",\"seq\":" << json_escape(seq)
                        << ",\"ll\":" << fmt_double(ll_full, 6)
                        << ",\"ll_withcoord\":" << fmt_double(ll_coord, 6)
                        << ",\"score\":" << fmt_double(-ll_full, 6)
                        << ",\"perplexity\":" << fmt_double(std::exp(-ll_full), 5)
                        << ",\"elapsed_ms\":" << fmt_double(ms, 3) << "}";
                    ++req_count;
                    emit_json_line(oss.str());
                    continue;
                }

                int num_seqs = req.get_int("num_seqs", 1);
                float temp = static_cast<float>(req.get_double("temp", 1.0));
                int seed = req.get_int("seed", 42);
                bool greedy = req.get_bool("greedy", temp <= 1e-5f);
                std::string omit_str = req.get_string("omit", "");
                if (num_seqs < 1 || num_seqs > 512) throw std::runtime_error("num_seqs must be in [1, 512]");
                if (!greedy && !(temp > 0.0f)) throw std::runtime_error("temp must be > 0 when greedy=false");

                EsmIf1SampleOptions opts;
                opts.temperature = temp;
                opts.greedy = greedy;
                set_standard_aa_filter(opts, omit_str);

                std::mt19937 rng(seed);
                std::uniform_real_distribution<float> ud(0.0f, 1.0f);
                std::vector<float> uniforms(static_cast<size_t>(num_seqs) * L);
                for (auto& u : uniforms) u = ud(rng);

                std::vector<int32_t> sampled(static_cast<size_t>(num_seqs) * L);
                std::vector<double> lls(num_seqs, 0.0);
                eng.sample_batched(num_seqs, nullptr, opts, opts.greedy ? nullptr : uniforms.data(),
                                   sampled.data(), lls.data());
                auto t1 = std::chrono::high_resolution_clock::now();
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"L\":" << tlen
                    << ",\"num_seqs\":" << num_seqs
                    << ",\"temperature\":" << fmt_double(temp, 6)
                    << ",\"elapsed_ms\":" << fmt_double(ms, 3)
                    << ",\"native_seq\":" << json_escape(native_seq.substr(0, tlen))
                    << ",\"sequences\":[";
                for (int b = 0; b < num_seqs; ++b) {
                    std::string out_seq(tlen, 'X');
                    int match = 0;
                    for (int i = 0; i < tlen; ++i) {
                        char aa = esm_if1_to_aa1(sampled[static_cast<size_t>(b) * L + i]);
                        out_seq[i] = aa;
                        if (aa == native_seq[i]) ++match;
                    }
                    double seqid = tlen > 0 ? static_cast<double>(match) / tlen : 1.0;
                    if (b > 0) oss << ",";
                    oss << "{\"sample\":" << b
                        << ",\"seq\":" << json_escape(out_seq)
                        << ",\"score\":" << fmt_double(-lls[b], 5)
                        << ",\"ll\":" << fmt_double(lls[b], 5)
                        << ",\"seqid\":" << fmt_double(seqid, 5) << "}";
                }
                oss << "]}";
                ++req_count;
                emit_json_line(oss.str());
                continue;
            }
            emit_error_reply(req_id, "Unknown op for vprot-esm-if1 daemon: " + op);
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
        fprintf(stderr, "vprot-esm-if1 error: %s\n", e.what());
        return 1;
    }
}
