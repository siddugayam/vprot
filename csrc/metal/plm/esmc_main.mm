#include "esmc_engine.hpp"
#include "serve_ipc.hpp"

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
using namespace vprot::plm;

namespace {

template <typename T>
std::vector<T> read_raw_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        fprintf(stderr, "Failed to open %s\n", path.c_str());
        std::exit(EXIT_FAILURE);
    }
    size_t nbytes = static_cast<size_t>(f.tellg());
    f.seekg(0, std::ios::beg);
    std::vector<T> data(nbytes / sizeof(T));
    f.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(nbytes));
    return data;
}

template <typename T>
void write_raw_file(const std::string& path, const std::vector<T>& data) {
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        fprintf(stderr, "Failed to write %s\n", path.c_str());
        std::exit(EXIT_FAILURE);
    }
    f.write(reinterpret_cast<const char*>(data.data()),
            static_cast<std::streamsize>(data.size() * sizeof(T)));
}

bool file_exists(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return static_cast<bool>(f);
}

std::vector<std::pair<std::string, std::string>> read_fasta(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Failed to open FASTA: " + path);
    std::vector<std::pair<std::string, std::string>> out;
    std::string line, cur_name, cur_seq;
    while (std::getline(f, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line.empty()) continue;
        if (line[0] == '>') {
            if (!cur_seq.empty()) out.emplace_back(cur_name, cur_seq);
            cur_name = line.substr(1);
            cur_seq.clear();
        } else {
            cur_seq += line;
        }
    }
    if (!cur_seq.empty()) out.emplace_back(cur_name, cur_seq);
    return out;
}

void write_float_array_json(std::ostringstream& oss, const float* data, size_t n) {
    oss << "[";
    for (size_t i = 0; i < n; ++i) {
        if (i > 0) oss << ",";
        oss << vprot::serve::fmt_double(static_cast<double>(data[i]), 6);
    }
    oss << "]";
}

void write_double_array_json(std::ostringstream& oss, const std::vector<double>& v) {
    oss << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i > 0) oss << ",";
        oss << vprot::serve::fmt_double(v[i], 6);
    }
    oss << "]";
}

void print_usage() {
    printf(
        "Usage (Apple Silicon Metal backend):\n"
        "  vprot-esmc embed  --weights <w.cudw> (--seq <SEQ> | --fasta <in.fa>) [--layer -1] [--pool mean|cls|none] [--fast|--exact] [--out-json <out.json>]\n"
        "  vprot-esmc score  --weights <w.cudw> (--seq <SEQ> | --fasta <in.fa>) [--masked] [--fast|--exact] [--out-json <out.json>]\n"
        "  vprot-esmc verify --weights <w.cudw> --fixture-dir <dir> [--fast|--exact]\n"
        "  vprot-esmc bench  --weights <w.cudw> [--L 256] [--iters 20] [--fast|--exact]\n"
        "  vprot-esmc serve  --weights <w.cudw> [--fast|--exact] [--model-name vprot-esmc]\n");
}

int run_verify(int argc, char** argv) {
    std::string weights_path, fix_dir;
    bool fast_mode = false;  // verify defaults to --exact unless --fast passed
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
        else if (a == "--fixture-dir" && i + 1 < argc) fix_dir = argv[++i];
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
    }
    if (weights_path.empty() || fix_dir.empty()) {
        fprintf(stderr, "verify requires --weights and --fixture-dir\n");
        return 1;
    }

    auto ids = read_raw_file<int32_t>(fix_dir + "/input_ids.i32");
    std::vector<int32_t> seq_ids;
    const std::vector<int32_t>* seq_ids_ptr = nullptr;
    if (file_exists(fix_dir + "/seq_ids.i32")) {
        seq_ids = read_raw_file<int32_t>(fix_dir + "/seq_ids.i32");
        seq_ids_ptr = &seq_ids;
    }
    int capture_layer = -1;
    if (file_exists(fix_dir + "/layer.i32")) {
        auto lv = read_raw_file<int32_t>(fix_dir + "/layer.i32");
        if (!lv.empty()) capture_layer = lv[0];
    }

    EsmcEngine eng;
    eng.load_weights(weights_path, fast_mode);

    std::vector<float> hidden, logits;
    auto t0 = std::chrono::high_resolution_clock::now();
    eng.forward(ids, seq_ids_ptr, true, capture_layer, hidden, &logits);
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::string tag = fast_mode ? "fast" : "exact";
    write_raw_file(fix_dir + "/cu_" + tag + "_hidden.f32", hidden);
    write_raw_file(fix_dir + "/cu_" + tag + "_logits.f32", logits);

    printf("[vprot-esmc verify] mode=%s T=%zu D=%d V=%d layer=%d elapsed=%.3f ms (%s)\n",
           tag.c_str(), ids.size(), eng.config().hidden_size, eng.config().vocab_size,
           capture_layer, ms, eng.device_name().c_str());
    return 0;
}

int run_bench(int argc, char** argv) {
    std::string weights_path;
    int L = 256, iters = 20;
    bool fast_mode = true;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
        else if (a == "--L" && i + 1 < argc) L = std::atoi(argv[++i]);
        else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
    }
    if (weights_path.empty() || L <= 0 || iters <= 0) {
        print_usage();
        return 1;
    }

    EsmcEngine eng;
    eng.load_weights(weights_path, fast_mode);

    std::string seq(L, 'A');
    const char* aa = "LAGVSERTIDPKQNFYMHWC";
    for (int i = 0; i < L; ++i) seq[i] = aa[i % 20];
    auto ids = EsmcTokenizer::encode(seq, true);

    std::vector<float> hidden, logits;
    // Warmup
    eng.forward(ids, nullptr, true, -1, hidden, &logits);
    eng.forward(ids, nullptr, true, -1, hidden, &logits);

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < iters; ++it) {
        eng.forward(ids, nullptr, true, -1, hidden, &logits);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    auto gs = eng.graph_stats();
    printf("[vprot-esmc bench] mode=%s L=%d (T=%zu) D=%d layers=%d -> %.3f ms/seq (%.1f seq/s, batches=%llu, %s)\n",
           fast_mode ? "fast" : "exact", L, ids.size(), eng.config().hidden_size,
           eng.config().num_layers, ms, 1000.0 / ms,
           static_cast<unsigned long long>(gs.hits), eng.device_name().c_str());
    return 0;
}

int run_embed_cli(int argc, char** argv) {
    std::string weights_path, seq_arg, fasta_path, out_json;
    std::string pool = "mean";
    int layer = -1;
    bool fast_mode = true;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
        else if (a == "--seq" && i + 1 < argc) seq_arg = argv[++i];
        else if (a == "--fasta" && i + 1 < argc) fasta_path = argv[++i];
        else if (a == "--layer" && i + 1 < argc) layer = std::atoi(argv[++i]);
        else if (a == "--pool" && i + 1 < argc) pool = argv[++i];
        else if (a == "--out-json" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
    }
    if (weights_path.empty() || (seq_arg.empty() && fasta_path.empty())) {
        print_usage();
        return 1;
    }

    std::vector<std::string> seqs;
    if (!seq_arg.empty()) seqs.push_back(seq_arg);
    if (!fasta_path.empty()) {
        for (const auto& kv : read_fasta(fasta_path)) seqs.push_back(kv.second);
    }

    EsmcEngine eng;
    eng.load_weights(weights_path, fast_mode);
    int D = eng.config().hidden_size;

    auto t0 = std::chrono::high_resolution_clock::now();
    std::ostringstream oss;
    oss << "{\"ok\":true,\"model\":\"vprot-esmc\",\"hidden_size\":" << D
        << ",\"layer\":" << layer << ",\"pool\":" << vprot::serve::json_escape(pool)
        << ",\"embeddings\":[";
    std::vector<int> lengths;
    for (size_t i = 0; i < seqs.size(); ++i) {
        int L = 0;
        auto emb = eng.embed_sequence(seqs[i], layer, pool, &L);
        lengths.push_back(L);
        if (i > 0) oss << ",";
        if (pool == "none") {
            oss << "[";
            for (int r = 0; r < L; ++r) {
                if (r > 0) oss << ",";
                write_float_array_json(oss, emb.data() + static_cast<size_t>(r) * D, D);
            }
            oss << "]";
        } else {
            write_float_array_json(oss, emb.data(), emb.size());
        }
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    oss << "],\"lengths\":[";
    for (size_t i = 0; i < lengths.size(); ++i) {
        if (i > 0) oss << ",";
        oss << lengths[i];
    }
    oss << "],\"elapsed_ms\":" << vprot::serve::fmt_double(ms, 3) << "}";

    if (!out_json.empty()) {
        std::ofstream f(out_json);
        f << oss.str() << "\n";
        printf("[vprot-esmc embed] %zu sequences in %.2f ms -> %s\n", seqs.size(), ms, out_json.c_str());
    } else {
        printf("%s\n", oss.str().c_str());
    }
    return 0;
}

int run_score_cli(int argc, char** argv) {
    std::string weights_path, seq_arg, fasta_path, out_json;
    bool masked = false, fast_mode = true;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
        else if (a == "--seq" && i + 1 < argc) seq_arg = argv[++i];
        else if (a == "--fasta" && i + 1 < argc) fasta_path = argv[++i];
        else if (a == "--masked") masked = true;
        else if (a == "--out-json" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
    }
    if (weights_path.empty() || (seq_arg.empty() && fasta_path.empty())) {
        print_usage();
        return 1;
    }

    std::vector<std::string> seqs;
    if (!seq_arg.empty()) seqs.push_back(seq_arg);
    if (!fasta_path.empty()) {
        for (const auto& kv : read_fasta(fasta_path)) seqs.push_back(kv.second);
    }

    EsmcEngine eng;
    eng.load_weights(weights_path, fast_mode);
    auto t0 = std::chrono::high_resolution_clock::now();
    std::ostringstream oss;
    oss << "{\"ok\":true,\"model\":\"vprot-esmc\",\"masked\":" << (masked ? "true" : "false")
        << ",\"scores\":[";
    for (size_t i = 0; i < seqs.size(); ++i) {
        auto sc = eng.score_sequence(seqs[i], masked);
        if (i > 0) oss << ",";
        oss << "{\"sequence\":" << vprot::serve::json_escape(sc.sequence)
            << ",\"length\":" << sc.length
            << ",\"mean_log_prob\":" << vprot::serve::fmt_double(sc.mean_log_prob, 6)
            << ",\"sum_log_prob\":" << vprot::serve::fmt_double(sc.sum_log_prob, 6)
            << ",\"perplexity\":" << vprot::serve::fmt_double(sc.perplexity, 6)
            << ",\"per_position_log_probs\":";
        write_double_array_json(oss, sc.per_position_log_probs);
        oss << "}";
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    oss << "],\"elapsed_ms\":" << vprot::serve::fmt_double(ms, 3) << "}";

    if (!out_json.empty()) {
        std::ofstream f(out_json);
        f << oss.str() << "\n";
        printf("[vprot-esmc score] %zu sequences in %.2f ms -> %s\n", seqs.size(), ms, out_json.c_str());
    } else {
        printf("%s\n", oss.str().c_str());
    }
    return 0;
}

std::vector<std::string> extract_sequences_from_req(const vprot::serve::JsonValue& req, bool& was_single) {
    std::vector<std::string> seqs;
    was_single = false;
    if (req.has("sequences") && req.at("sequences").is_array()) {
        for (const auto& v : req.at("sequences").arr) {
            if (!v.is_string()) throw std::runtime_error("'sequences' entries must be strings");
            seqs.push_back(v.str);
        }
    } else if (req.has("sequence")) {
        std::string s = req.get_string("sequence", "");
        if (!s.empty()) seqs.push_back(s);
        was_single = true;
    }
    if (seqs.empty()) throw std::runtime_error("Request requires non-empty 'sequence' or 'sequences'");
    if (seqs.size() > 256) throw std::runtime_error("Maximum 256 sequences per request");
    return seqs;
}

int run_serve(int argc, char** argv) {
    using namespace vprot::serve;
    std::string weights_path;
    std::string model_name = "vprot-esmc";
    bool fast_mode = true;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
        else if (a == "--model-name" && i + 1 < argc) model_name = argv[++i];
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
    }
    if (weights_path.empty()) {
        fprintf(stderr, "vprot-esmc serve requires --weights <file.cudw>\n");
        return 1;
    }

    EsmcEngine eng;
    eng.load_weights(weights_path, fast_mode);
    const auto& cfg = eng.config();
    auto vs = eng.vmm_stats();

    std::ostringstream extra;
    extra << "\"hidden_size\":" << cfg.hidden_size
          << ",\"num_layers\":" << cfg.num_layers
          << ",\"num_heads\":" << cfg.num_heads
          << ",\"vocab_size\":" << cfg.vocab_size
          << ",\"precision\":" << json_escape(fast_mode ? "fast" : "exact")
          << ",\"backend\":\"metal\"";
    emit_ready_banner(model_name, vs.vmm_active,
                      vs.physical_mapped_bytes / (1024.0 * 1024.0), extra.str());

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
            std::string op = req.get_string("op", "embed");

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
                auto gs = eng.graph_stats();
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"model\":" << json_escape(model_name)
                    << ",\"requests\":" << req_count
                    << ",\"vmm_active\":" << (s.vmm_active ? "true" : "false")
                    << ",\"vmm_mapped_mb\":" << fmt_double(s.physical_mapped_bytes / (1024.0 * 1024.0), 2)
                    << ",\"vram_used_mb\":" << fmt_double(used_mb, 2)
                    << ",\"vram_free_mb\":" << fmt_double(free_mb, 2)
                    << ",\"vram_total_mb\":" << fmt_double(total_mb, 2)
                    << ",\"graph_hits\":" << gs.hits
                    << ",\"graph_misses\":" << gs.misses << "}";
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
            if (op == "embed") {
                auto t0 = std::chrono::high_resolution_clock::now();
                bool was_single = false;
                auto seqs = extract_sequences_from_req(req, was_single);
                int layer = req.get_int("layer", -1);
                std::string pool = req.get_string("pool", "mean");
                int D = cfg.hidden_size;

                std::vector<std::vector<float>> embs(seqs.size());
                std::vector<int> lengths(seqs.size(), 0);
                for (size_t i = 0; i < seqs.size(); ++i) {
                    embs[i] = eng.embed_sequence(seqs[i], layer, pool, &lengths[i]);
                }
                auto t1 = std::chrono::high_resolution_clock::now();
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

                auto write_one_emb = [&](std::ostringstream& os, size_t idx) {
                    if (pool == "none") {
                        int L = lengths[idx];
                        os << "[";
                        for (int r = 0; r < L; ++r) {
                            if (r > 0) os << ",";
                            write_float_array_json(os, embs[idx].data() + static_cast<size_t>(r) * D, D);
                        }
                        os << "]";
                    } else {
                        write_float_array_json(os, embs[idx].data(), embs[idx].size());
                    }
                };

                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"model\":" << json_escape(model_name)
                    << ",\"hidden_size\":" << D
                    << ",\"layer\":" << layer
                    << ",\"pool\":" << json_escape(pool)
                    << ",\"embeddings\":[";
                for (size_t i = 0; i < seqs.size(); ++i) {
                    if (i > 0) oss << ",";
                    write_one_emb(oss, i);
                }
                oss << "]";
                if (was_single) {
                    oss << ",\"embedding\":";
                    write_one_emb(oss, 0);
                }
                oss << ",\"lengths\":[";
                for (size_t i = 0; i < lengths.size(); ++i) {
                    if (i > 0) oss << ",";
                    oss << lengths[i];
                }
                oss << "],\"elapsed_ms\":" << fmt_double(ms, 3) << "}";
                ++req_count;
                if (!emit_json_line(oss.str())) break;
                continue;
            }
            if (op == "score") {
                auto t0 = std::chrono::high_resolution_clock::now();
                bool was_single = false;
                auto seqs = extract_sequences_from_req(req, was_single);
                bool masked = req.get_bool("masked", false);

                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"model\":" << json_escape(model_name)
                    << ",\"masked\":" << (masked ? "true" : "false")
                    << ",\"scores\":[";
                for (size_t i = 0; i < seqs.size(); ++i) {
                    auto sc = eng.score_sequence(seqs[i], masked);
                    if (i > 0) oss << ",";
                    oss << "{\"sequence\":" << json_escape(sc.sequence)
                        << ",\"length\":" << sc.length
                        << ",\"mean_log_prob\":" << fmt_double(sc.mean_log_prob, 6)
                        << ",\"sum_log_prob\":" << fmt_double(sc.sum_log_prob, 6)
                        << ",\"perplexity\":" << fmt_double(sc.perplexity, 6)
                        << ",\"per_position_log_probs\":";
                    write_double_array_json(oss, sc.per_position_log_probs);
                    oss << "}";
                }
                auto t1 = std::chrono::high_resolution_clock::now();
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                oss << "],\"elapsed_ms\":" << fmt_double(ms, 3) << "}";
                ++req_count;
                if (!emit_json_line(oss.str())) break;
                continue;
            }
            emit_error_reply(req_id, "Unknown op for vprot-esmc daemon: " + op);
        } catch (const std::exception& e) {
            if (!emit_error_reply(req_id, e.what())) break;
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
    if (cmd == "--help" || cmd == "-h" || cmd == "help") {
        print_usage();
        return 0;
    }
    try {
        if (cmd == "embed") return run_embed_cli(argc, argv);
        if (cmd == "score") return run_score_cli(argc, argv);
        if (cmd == "verify") return run_verify(argc, argv);
        if (cmd == "bench") return run_bench(argc, argv);
        if (cmd == "serve" || cmd == "--serve") return run_serve(argc, argv);
    } catch (const std::exception& e) {
        fprintf(stderr, "[vprot-esmc] Fatal error: %s\n", e.what());
        return 1;
    }
    print_usage();
    return 1;
}
