#include "genie3_metal.hpp"
#include "serve_ipc.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace vprot::genie3;

namespace {

std::string require_arg(int& i, int argc, char** argv, const std::string& flag) {
    if (i + 1 >= argc) throw std::runtime_error("Missing value for flag: " + flag);
    return argv[++i];
}

template <typename T>
void write_raw_bin(const std::string& path, const std::vector<T>& v) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to open for writing: " + path);
    if (!v.empty()) {
        f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(T)));
    }
    if (!f) throw std::runtime_error("Failed to write: " + path);
}

std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    std::istringstream iss(s);
    std::string tok;
    while (std::getline(iss, tok, ',')) {
        tok = vprot::genie3::detail::trim_str(tok);
        if (!tok.empty()) out.push_back(tok);
    }
    return out;
}

float default_direction_scale(const std::string& mode) {
    if (mode == "binder") return 0.0f;
    if (mode == "motif") return 0.1f;
    return 0.8f;
}

void print_usage() {
    fprintf(stderr,
            "vprot-genie3 — Native Apple Silicon Metal Genie 3 (V1Denoiser) Protein Structure Diffusion Engine\n"
            "Subcommands:\n"
            "  design  --weights <genie3_v1.cudw> [--mode uncond|motif|binder] [--length 100]\n"
            "          [--target-pdb <pdb>] [--hotspots A42,A45] [--motif-pdb <pdb> --contig <str>]\n"
            "          [--fixture <dir>] [--steps 100] [--n-designs 4] [--batch-size 0]\n"
            "          [--direction-scale <auto>] [--eta 1.0] [--noise-scale 1.0] [--sampler ddim|ddpm]\n"
            "          [--predict-sequence] [--seq-order all|max_entropy|min_entropy|random]\n"
            "          [--seed 42] [--out-dir genie3_out] [--fast | --exact] [--no-graph]\n"
            "  verify  --weights <genie3_v1.cudw> --fixture <dir> --out <dir>\n"
            "          [--t-int 500] [--rollout-steps 0] [--direction-scale 0.8] [--eta 0.0]\n"
            "          [--fast | --exact] [--graph]\n"
            "  bench   --weights <genie3_v1.cudw> [--length 100] [--steps 100]\n"
            "          [--n-designs 4] [--batch-size 4] [--fast | --exact] [--no-graph]\n"
            "  serve   --weights <genie3_v1.cudw> [--fast | --exact]\n");
}

int run_design(int argc, char** argv) {
    std::string weights, mode = "uncond", target_pdb, motif_pdb, contig, hotspots_str;
    std::string fixture_dir, out_dir = "genie3_out";
    int length = 100;
    bool fast_mode = true;
    bool dir_scale_set = false;
    bool atom14 = true;
    Genie3SamplerParams sp;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights") weights = require_arg(i, argc, argv, a);
        else if (a == "--mode") mode = require_arg(i, argc, argv, a);
        else if (a == "--length" || a == "--binder-length") length = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--target-pdb" || a == "--target") target_pdb = require_arg(i, argc, argv, a);
        else if (a == "--motif-pdb") motif_pdb = require_arg(i, argc, argv, a);
        else if (a == "--contig") contig = require_arg(i, argc, argv, a);
        else if (a == "--hotspots") hotspots_str = require_arg(i, argc, argv, a);
        else if (a == "--fixture") fixture_dir = require_arg(i, argc, argv, a);
        else if (a == "--out-dir") out_dir = require_arg(i, argc, argv, a);
        else if (a == "--steps") sp.n_sample_step = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--n-designs" || a == "--num-designs" || a == "--num-samples") {
            sp.n_designs = std::stoi(require_arg(i, argc, argv, a));
        }
        else if (a == "--batch-size") sp.batch_size = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--direction-scale") {
            sp.direction_scale = std::stof(require_arg(i, argc, argv, a));
            dir_scale_set = true;
        }
        else if (a == "--eta") sp.eta = std::stof(require_arg(i, argc, argv, a));
        else if (a == "--noise-scale") sp.noise_scale = std::stof(require_arg(i, argc, argv, a));
        else if (a == "--sampler") sp.sampler = require_arg(i, argc, argv, a);
        else if (a == "--predict-sequence") sp.predict_sequence = true;
        else if (a == "--seq-order") sp.seq_decoding_order = require_arg(i, argc, argv, a);
        else if (a == "--calpha") atom14 = false;
        else if (a == "--seed") sp.seed = std::stoull(require_arg(i, argc, argv, a));
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
        else if (a == "--no-graph") sp.use_graph = false;
        else throw std::runtime_error("Unknown argument: " + a);
    }
    if (weights.empty()) throw std::runtime_error("Missing --weights");
    if (!dir_scale_set) sp.direction_scale = default_direction_scale(mode);

    auto t0 = std::chrono::high_resolution_clock::now();
    Genie3HostFeatures feat;
    if (!fixture_dir.empty()) {
        feat = load_genie3_fixture(fixture_dir);
    } else if (mode == "binder") {
        if (target_pdb.empty()) throw std::runtime_error("binder mode requires --target-pdb");
        feat = build_binder_features(target_pdb, length, split_csv(hotspots_str), atom14);
    } else if (mode == "motif") {
        if (motif_pdb.empty() || contig.empty()) {
            throw std::runtime_error("motif mode requires --motif-pdb and --contig");
        }
        feat = build_motif_features(motif_pdb, contig, atom14);
    } else {
        feat = build_unconditional_features(length);
    }

    Genie3Engine eng;
    eng.load_weights(weights, fast_mode);
    auto t1 = std::chrono::high_resolution_clock::now();
    Genie3SampleResult res = eng.sample(feat, sp);
    auto t2 = std::chrono::high_resolution_clock::now();

    std::filesystem::create_directories(out_dir);
    for (int d = 0; d < sp.n_designs; ++d) {
        char fname[64];
        std::snprintf(fname, sizeof(fname), "design_%04d.pdb", d);
        std::ofstream ofs(out_dir + "/" + fname);
        ofs << res.pdbs[d];
    }

    double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double total_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    printf("[vprot-genie3] design (%s, %s, mode=%s): N=%d designs=%d steps=%d | "
           "load=%.1fms cond=%.1fms sample=%.1fms (%.2fms/step) total=%.1fms -> %s\n",
           fast_mode ? "fp16-fast" : "fp32-exact", eng.device_name().c_str(), mode.c_str(),
           feat.N, sp.n_designs, sp.n_sample_step, load_ms, res.cond_ms, res.sample_ms,
           res.sample_ms / std::max(1, sp.n_sample_step), total_ms, out_dir.c_str());
    return 0;
}

int run_verify(int argc, char** argv) {
    std::string weights, fixture_dir, out_dir;
    int t_int = 500;
    int rollout_steps = 0;
    float direction_scale = 0.8f;
    float eta = 0.0f;
    float noise_scale = 1.0f;
    bool fast_mode = false;
    bool use_graph = false;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights") weights = require_arg(i, argc, argv, a);
        else if (a == "--fixture") fixture_dir = require_arg(i, argc, argv, a);
        else if (a == "--out") out_dir = require_arg(i, argc, argv, a);
        else if (a == "--t-int") t_int = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--rollout-steps") rollout_steps = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--direction-scale") direction_scale = std::stof(require_arg(i, argc, argv, a));
        else if (a == "--eta") eta = std::stof(require_arg(i, argc, argv, a));
        else if (a == "--noise-scale") noise_scale = std::stof(require_arg(i, argc, argv, a));
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
        else if (a == "--graph") use_graph = true;
        else throw std::runtime_error("Unknown argument: " + a);
    }
    if (weights.empty() || fixture_dir.empty() || out_dir.empty()) {
        throw std::runtime_error("verify requires --weights, --fixture, --out");
    }

    Genie3HostFeatures feat = load_genie3_fixture(fixture_dir);
    auto xl_in = vprot::genie3::detail::read_raw_bin<float>(fixture_dir + "/xl_in.f32");
    if (xl_in.size() % (static_cast<size_t>(feat.N) * 3) != 0) {
        throw std::runtime_error("xl_in.f32 size not a multiple of N*3");
    }
    int B = static_cast<int>(xl_in.size() / (static_cast<size_t>(feat.N) * 3));

    Genie3Engine eng;
    eng.load_weights(weights, fast_mode);
    std::filesystem::create_directories(out_dir);

    if (rollout_steps > 0) {
        std::vector<float> step_noise;
        std::string sn_path = fixture_dir + "/step_noise.f32";
        if (std::filesystem::exists(sn_path)) {
            step_noise = vprot::genie3::detail::read_raw_bin<float>(sn_path);
        }
        Genie3SamplerParams sp;
        sp.sampler = "ddim";
        sp.n_sample_step = rollout_steps;
        sp.direction_scale = direction_scale;
        sp.eta = eta;
        sp.noise_scale = noise_scale;
        sp.n_designs = B;
        sp.batch_size = B;
        sp.use_graph = use_graph;

        auto t0 = std::chrono::high_resolution_clock::now();
        Genie3SampleResult res = eng.sample(
            feat, sp, xl_in.data(), step_noise.empty() ? nullptr : step_noise.data());
        auto t1 = std::chrono::high_resolution_clock::now();
        write_raw_bin(out_dir + "/rollout_xl.f32", res.coords);
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        printf("[vprot-genie3] verify-rollout (%s, %s, graph=%d): N=%d B=%d steps=%d | %.2fms -> %s\n",
               fast_mode ? "fp16-fast" : "fp32-exact", eng.device_name().c_str(), use_graph ? 1 : 0,
               feat.N, B, rollout_steps, ms, out_dir.c_str());
        return 0;
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    eng.prepare_condition(feat);
    auto t1 = std::chrono::high_resolution_clock::now();

    std::vector<float> xl_out, ai_out;
    Genie3DebugDump dbg;
    Genie3DebugDump* dbg_ptr = use_graph ? nullptr : &dbg;
    eng.denoise_step_host(B, xl_in.data(), t_int, xl_out, ai_out, use_graph, dbg_ptr);
    auto t2 = std::chrono::high_resolution_clock::now();

    write_raw_bin(out_dir + "/xl_out.f32", xl_out);
    write_raw_bin(out_dir + "/ai_out.f32", ai_out);
    if (dbg_ptr) {
        write_raw_bin(out_dir + "/fi_rots.f32", dbg.fi_rots);
        write_raw_bin(out_dir + "/fi_trans.f32", dbg.fi_trans);
        write_raw_bin(out_dir + "/noisy_q.f32", dbg.noisy_q);
        write_raw_bin(out_dir + "/si_init.f32", dbg.si_init);
        write_raw_bin(out_dir + "/zij_init.f32", dbg.zij_init);
        write_raw_bin(out_dir + "/si_latent.f32", dbg.si_latent);
        write_raw_bin(out_dir + "/zij_latent.f32", dbg.zij_latent);
    }

    double cond_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double step_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    printf("[vprot-genie3] verify (%s, %s, graph=%d): N=%d B=%d t=%d | cond=%.2fms step=%.2fms -> %s\n",
           fast_mode ? "fp16-fast" : "fp32-exact", eng.device_name().c_str(), use_graph ? 1 : 0,
           feat.N, B, t_int, cond_ms, step_ms, out_dir.c_str());
    return 0;
}

int run_bench(int argc, char** argv) {
    std::string weights;
    int length = 100;
    bool fast_mode = true;
    Genie3SamplerParams sp;
    sp.n_sample_step = 100;
    sp.n_designs = 4;
    sp.batch_size = 4;
    sp.direction_scale = 0.8f;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights") weights = require_arg(i, argc, argv, a);
        else if (a == "--length") length = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--steps") sp.n_sample_step = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--n-designs" || a == "--num-samples") sp.n_designs = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--batch-size") sp.batch_size = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
        else if (a == "--no-graph") sp.use_graph = false;
        else throw std::runtime_error("Unknown argument: " + a);
    }
    if (weights.empty()) throw std::runtime_error("bench requires --weights");

    Genie3HostFeatures feat = build_unconditional_features(length);
    Genie3Engine eng;
    eng.load_weights(weights, fast_mode);
    eng.prepare_condition(feat);

    int Bw = std::min(sp.batch_size > 0 ? sp.batch_size : sp.n_designs, sp.n_designs);
    std::vector<float> dummy_x(static_cast<size_t>(Bw) * feat.N * 3, 0.1f);
    std::vector<float> dummy_xl, dummy_ai;
    eng.denoise_step_host(Bw, dummy_x.data(), 500, dummy_xl, dummy_ai, sp.use_graph);

    auto t0 = std::chrono::high_resolution_clock::now();
    Genie3SampleResult res = eng.sample(feat, sp);
    auto t1 = std::chrono::high_resolution_clock::now();

    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    auto gs = eng.graph_stats();
    auto vs = eng.vmm_stats();
    printf("[vprot-genie3] bench (%s, %s): N=%d designs=%d B=%d steps=%d | "
           "total=%.1fms (%.2fms/design, %.2fms/step) | steps_run=%llu mem_mapped=%.1fMiB\n",
           fast_mode ? "fp16-fast" : "fp32-exact", eng.device_name().c_str(),
           feat.N, sp.n_designs, Bw, sp.n_sample_step,
           ms, ms / sp.n_designs, res.sample_ms / sp.n_sample_step,
           static_cast<unsigned long long>(gs.hits),
           vs.physical_mapped_bytes / (1024.0 * 1024.0));
    return 0;
}

int run_serve(int argc, char** argv) {
    using namespace vprot::serve;
    std::string weights;
    std::string model_name = "vprot-genie3";
    bool fast_mode = true;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights") weights = require_arg(i, argc, argv, a);
        else if (a == "--model-name") model_name = require_arg(i, argc, argv, a);
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
        else throw std::runtime_error("Unknown serve argument: " + a);
    }
    if (weights.empty()) {
        fprintf(stderr, "Usage: vprot-genie3 serve --weights <genie3_v1.cudw> [--fast|--exact]\n");
        return 1;
    }

    Genie3Engine eng;
    eng.load_weights(weights, fast_mode);

    auto vs0 = eng.vmm_stats();
    std::string mode_str = fast_mode ? "fp16-fast" : "fp32-exact";
    emit_ready_banner(
        model_name,
        vs0.vmm_active,
        vs0.physical_mapped_bytes / (1024.0 * 1024.0),
        "\"mode\":" + json_escape(mode_str) + ",\"backend\":\"metal\",\"device\":" + json_escape(eng.device_name()));

    uint64_t requests = 0;
    std::string line;
    bool overflow = false;
    while (read_json_line(std::cin, line, overflow)) {
        if (overflow) {
            emit_error_reply("", "JSON request line exceeded maximum size");
            continue;
        }
        if (vprot::genie3::detail::trim_str(line).empty()) continue;

        std::string req_id;
        try {
            JsonValue req = parse_json(line);
            req_id = req.get_id_string("id");
            std::string op = req.get_string("op");

            if (op == "quit") {
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id) << ",\"ok\":true,\"event\":\"bye\"}";
                emit_json_line(oss.str());
                break;
            } else if (op == "ping") {
                auto vs = eng.vmm_stats();
                auto gs = eng.graph_stats();
                double used_mb = 0, free_mb = 0, total_mb = 0;
                query_vram_mb(used_mb, free_mb, total_mb);
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"model\":" << json_escape(model_name)
                    << ",\"mode\":" << json_escape(mode_str)
                    << ",\"backend\":\"metal\",\"device\":" << json_escape(eng.device_name())
                    << ",\"requests\":" << requests
                    << ",\"vmm_active\":" << (vs.vmm_active ? "true" : "false")
                    << ",\"vmm_mapped_mb\":" << fmt_double(vs.physical_mapped_bytes / (1024.0 * 1024.0), 2)
                    << ",\"graph_entries\":" << gs.entries
                    << ",\"graph_hits\":" << gs.hits
                    << ",\"vram_used_mb\":" << fmt_double(used_mb, 2)
                    << ",\"vram_free_mb\":" << fmt_double(free_mb, 2)
                    << ",\"vram_total_mb\":" << fmt_double(total_mb, 2) << "}";
                emit_json_line(oss.str());
            } else if (op == "trim") {
                double reclaimed_mb = eng.trim();
                auto vs = eng.vmm_stats();
                double used_mb = 0, free_mb = 0, total_mb = 0;
                query_vram_mb(used_mb, free_mb, total_mb);
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"reclaimed_mb\":" << fmt_double(reclaimed_mb, 2)
                    << ",\"vmm_mapped_mb\":" << fmt_double(vs.physical_mapped_bytes / (1024.0 * 1024.0), 2)
                    << ",\"vram_used_mb\":" << fmt_double(used_mb, 2)
                    << ",\"vram_free_mb\":" << fmt_double(free_mb, 2) << "}";
                emit_json_line(oss.str());
            } else if (op == "design") {
                auto t0 = std::chrono::high_resolution_clock::now();
                std::string mode = req.get_string("mode", "uncond");
                int length = req.has("length") ? req.get_int("length", 100)
                                               : req.get_int("binder_length", 100);
                std::string target_pdb = req.get_string("target_pdb", "");
                std::string motif_pdb = req.get_string("motif_pdb", "");
                std::string contig = req.get_string("contig", "");
                bool atom14 = req.get_string("prot_rep_mode", "atom14") != "calpha";

                std::vector<std::string> hotspots;
                if (req.has("hotspots")) {
                    const auto& hv = req.at("hotspots");
                    if (hv.is_string()) {
                        hotspots = split_csv(hv.str);
                    } else if (hv.is_array()) {
                        for (const auto& item : hv.arr) {
                            if (item.is_string()) hotspots.push_back(item.str);
                        }
                    }
                }

                Genie3SamplerParams sp;
                sp.sampler = req.get_string("sampler", "ddim");
                sp.n_sample_step = req.get_int("steps", 100);
                if (req.has("n_designs")) sp.n_designs = req.get_int("n_designs", 1);
                else if (req.has("num_designs")) sp.n_designs = req.get_int("num_designs", 1);
                else sp.n_designs = req.get_int("num_samples", 1);
                sp.batch_size = req.get_int("batch_size", 0);
                sp.eta = static_cast<float>(req.get_double("eta", 1.0));
                sp.noise_scale = static_cast<float>(req.get_double("noise_scale", 1.0));
                if (req.has("direction_scale") && !req.at("direction_scale").is_null()) {
                    sp.direction_scale = static_cast<float>(req.get_double("direction_scale"));
                } else {
                    sp.direction_scale = default_direction_scale(mode);
                }
                sp.predict_sequence = req.get_bool("predict_sequence", false);
                sp.seq_decoding_order = req.get_string("seq_order", "all");
                sp.seed = static_cast<uint64_t>(req.get_int64("seed", 42));
                sp.use_graph = req.get_bool("use_graph", true);

                Genie3HostFeatures feat;
                if (req.has("fixture_dir") && !req.get_string("fixture_dir").empty()) {
                    feat = load_genie3_fixture(req.get_string("fixture_dir"));
                } else if (mode == "binder" || (!target_pdb.empty() && mode != "motif")) {
                    if (target_pdb.empty()) throw std::runtime_error("binder mode requires target_pdb");
                    feat = build_binder_features(target_pdb, length, hotspots, atom14);
                } else if (mode == "motif") {
                    if (motif_pdb.empty() || contig.empty()) {
                        throw std::runtime_error("motif mode requires motif_pdb and contig");
                    }
                    feat = build_motif_features(motif_pdb, contig, atom14);
                } else {
                    feat = build_unconditional_features(length);
                }

                Genie3SampleResult res = eng.sample(feat, sp);
                auto t1 = std::chrono::high_resolution_clock::now();
                double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                ++requests;

                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"model\":" << json_escape(model_name)
                    << ",\"mode\":" << json_escape(mode)
                    << ",\"n_token\":" << feat.N
                    << ",\"steps\":" << sp.n_sample_step
                    << ",\"cond_ms\":" << fmt_double(res.cond_ms, 2)
                    << ",\"sample_ms\":" << fmt_double(res.sample_ms, 2)
                    << ",\"elapsed_ms\":" << fmt_double(elapsed_ms, 2)
                    << ",\"pdbs\":[";
                for (size_t i = 0; i < res.pdbs.size(); ++i) {
                    if (i > 0) oss << ",";
                    oss << json_escape(res.pdbs[i]);
                }
                oss << "],\"sequences\":[";
                for (size_t i = 0; i < res.sequences.size(); ++i) {
                    if (i > 0) oss << ",";
                    oss << json_escape(res.sequences[i]);
                }
                oss << "]}";
                emit_json_line(oss.str());
            } else {
                emit_error_reply(req_id, "Unknown op: " + op);
            }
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
        if (cmd == "design") return run_design(argc, argv);
        if (cmd == "verify") return run_verify(argc, argv);
        if (cmd == "bench")  return run_bench(argc, argv);
        if (cmd == "serve" || cmd == "--serve") return run_serve(argc, argv);
        if (cmd == "-h" || cmd == "--help") {
            print_usage();
            return 0;
        }
        throw std::runtime_error("Unknown subcommand: " + cmd);
    } catch (const std::exception& e) {
        fprintf(stderr, "[vprot-genie3] ERROR: %s\n", e.what());
        return 1;
    }
}
