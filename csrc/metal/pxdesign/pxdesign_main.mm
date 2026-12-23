#include "pxdesign_featurizer.hpp"
#include "pxdesign_metal.hpp"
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

using namespace vprot::pxdesign;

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

void print_usage() {
    fprintf(stderr,
            "vprot-pxdesign — Native Apple Silicon Metal ByteDance PXDesign Binder Diffusion Engine\n"
            "Subcommands:\n"
            "  design  --weights <pxdesign.cudw> (--target <target.pdb> --binder-length <L> | --fixture <dir>)\n"
            "          [--hotspots A:42,A:45] [--chains A] [--num-samples 8] [--batch-size 4]\n"
            "          [--steps 400] [--eta-type piecewise_65] [--seed 42] [--out-dir out]\n"
            "          [--fast | --exact] [--no-graph]\n"
            "  verify  --weights <pxdesign.cudw> --fixture <dir> --out <dir> [--t-hat 16.0]\n"
            "          [--fast | --exact] [--graph]\n"
            "  bench   --weights <pxdesign.cudw> (--fixture <dir> | --target <pdb> --binder-length <L>)\n"
            "          [--steps 400] [--num-samples 4] [--batch-size 4] [--fast | --exact] [--no-graph]\n"
            "  serve   --weights <pxdesign.cudw> [--fast | --exact]\n");
}

int run_design(int argc, char** argv) {
    std::string weights, target_pdb, fixture_dir, hotspots, chains, out_dir = "pxdesign_out";
    int binder_len = 80;
    bool fast_mode = true;
    bool use_graph = true;
    PxDesignSamplerParams sp;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights") weights = require_arg(i, argc, argv, a);
        else if (a == "--target") target_pdb = require_arg(i, argc, argv, a);
        else if (a == "--fixture") fixture_dir = require_arg(i, argc, argv, a);
        else if (a == "--binder-length") binder_len = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--hotspots") hotspots = require_arg(i, argc, argv, a);
        else if (a == "--chains") chains = require_arg(i, argc, argv, a);
        else if (a == "--out-dir") out_dir = require_arg(i, argc, argv, a);
        else if (a == "--num-samples" || a == "--num-designs") sp.n_sample = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--batch-size") sp.batch_chunk = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--steps") sp.n_step = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--eta-type") sp.eta_type = require_arg(i, argc, argv, a);
        else if (a == "--eta-min") sp.eta_min = std::stof(require_arg(i, argc, argv, a));
        else if (a == "--eta-max") sp.eta_max = std::stof(require_arg(i, argc, argv, a));
        else if (a == "--gamma0") sp.gamma0 = std::stof(require_arg(i, argc, argv, a));
        else if (a == "--gamma-min") sp.gamma_min = std::stof(require_arg(i, argc, argv, a));
        else if (a == "--noise-scale") sp.noise_scale_lambda = std::stof(require_arg(i, argc, argv, a));
        else if (a == "--seed") sp.seed = std::stoull(require_arg(i, argc, argv, a));
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
        else if (a == "--graph") use_graph = true;
        else if (a == "--no-graph") use_graph = false;
        else if (a == "--no-augment") sp.centre_augment = false;
        else throw std::runtime_error("Unknown argument: " + a);
    }
    if (weights.empty()) throw std::runtime_error("Missing --weights");
    if (fixture_dir.empty() && target_pdb.empty() && binder_len <= 0) {
        throw std::runtime_error("Provide either --fixture <dir> or --target <pdb> --binder-length <L>");
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    PxDesignHostInputs in = fixture_dir.empty()
        ? featurize_pdb_for_pxdesign(target_pdb, binder_len, hotspots, chains)
        : load_pxdesign_fixture(fixture_dir);

    PxDesignEngine eng;
    eng.load_weights(weights, PxDesignConfig{}, fast_mode);
    auto t1 = std::chrono::high_resolution_clock::now();
    eng.prepare_condition(in);
    auto t2 = std::chrono::high_resolution_clock::now();

    std::vector<float> coords;
    eng.sample_batched(sp, coords, use_graph);
    auto t3 = std::chrono::high_resolution_clock::now();

    std::filesystem::create_directories(out_dir);
    size_t stride = static_cast<size_t>(in.N_atom) * 3;
    for (int s = 0; s < sp.n_sample; ++s) {
        char fname[64];
        std::snprintf(fname, sizeof(fname), "design_%04d.pdb", s);
        write_pxdesign_pdb(out_dir + "/" + fname, in.atom_meta, coords.data() + static_cast<size_t>(s) * stride);
    }

    double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double cond_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    double edm_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    printf("[vprot-pxdesign metal] design (%s, %s): N_tok=%d N_atom=%d samples=%d steps=%d | "
           "load=%.1fms cond=%.1fms edm=%.1fms (%.2fms/step) -> %s\n",
           fast_mode ? "f16-fast" : "fp32-exact", eng.device_name().c_str(),
           in.N_token, in.N_atom, sp.n_sample, sp.n_step,
           load_ms, cond_ms, edm_ms, edm_ms / std::max(1, sp.n_step), out_dir.c_str());
    return 0;
}

int run_verify(int argc, char** argv) {
    std::string weights, fixture_dir, out_dir;
    float t_hat = 16.0f;
    bool fast_mode = false;
    bool use_graph = false;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights") weights = require_arg(i, argc, argv, a);
        else if (a == "--fixture") fixture_dir = require_arg(i, argc, argv, a);
        else if (a == "--out") out_dir = require_arg(i, argc, argv, a);
        else if (a == "--t-hat") t_hat = std::stof(require_arg(i, argc, argv, a));
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
        else if (a == "--graph") use_graph = true;
        else if (a == "--no-graph") use_graph = false;
        else throw std::runtime_error("Unknown argument: " + a);
    }
    if (weights.empty() || fixture_dir.empty() || out_dir.empty()) {
        throw std::runtime_error("verify requires --weights, --fixture, --out");
    }

    PxDesignHostInputs in = load_pxdesign_fixture(fixture_dir);
    auto x_noisy = vprot::pxdesign::detail::read_raw_bin<float>(fixture_dir + "/x_noisy.f32");
    if (x_noisy.size() % (static_cast<size_t>(in.N_atom) * 3) != 0) {
        throw std::runtime_error("x_noisy.f32 size not a multiple of N_atom*3");
    }
    int B_samp = static_cast<int>(x_noisy.size() / (static_cast<size_t>(in.N_atom) * 3));

    PxDesignEngine eng;
    eng.load_weights(weights, PxDesignConfig{}, fast_mode);

    auto t0 = std::chrono::high_resolution_clock::now();
    PxDesignDebugDump dbg;
    eng.prepare_condition(in, &dbg);
    auto t1 = std::chrono::high_resolution_clock::now();
    eng.denoise_step(B_samp, x_noisy.data(), t_hat, dbg.x_denoised, use_graph);
    auto t2 = std::chrono::high_resolution_clock::now();

    std::filesystem::create_directories(out_dir);
    write_raw_bin(out_dir + "/s_inputs.f32", dbg.s_inputs);
    write_raw_bin(out_dir + "/z_trunk.f32", dbg.z_trunk);
    write_raw_bin(out_dir + "/pair_z.f32", dbg.pair_z);
    write_raw_bin(out_dir + "/x_denoised.f32", dbg.x_denoised);

    double cond_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double step_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    printf("[vprot-pxdesign metal] verify (%s, %s): N_tok=%d N_atom=%d B=%d t_hat=%.4f | cond=%.2fms step=%.2fms -> %s\n",
           fast_mode ? "f16-fast" : "fp32-exact", eng.device_name().c_str(),
           in.N_token, in.N_atom, B_samp, t_hat, cond_ms, step_ms, out_dir.c_str());
    return 0;
}

int run_bench(int argc, char** argv) {
    std::string weights, target_pdb, fixture_dir;
    int binder_len = 80;
    bool fast_mode = true;
    bool use_graph = true;
    PxDesignSamplerParams sp;
    sp.n_step = 400;
    sp.n_sample = 4;
    sp.batch_chunk = 4;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights") weights = require_arg(i, argc, argv, a);
        else if (a == "--target") target_pdb = require_arg(i, argc, argv, a);
        else if (a == "--fixture") fixture_dir = require_arg(i, argc, argv, a);
        else if (a == "--binder-length") binder_len = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--steps") sp.n_step = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--num-samples") sp.n_sample = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--batch-size") sp.batch_chunk = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
        else if (a == "--graph") use_graph = true;
        else if (a == "--no-graph") use_graph = false;
        else throw std::runtime_error("Unknown argument: " + a);
    }
    if (weights.empty()) throw std::runtime_error("bench requires --weights");

    PxDesignHostInputs in = fixture_dir.empty()
        ? featurize_pdb_for_pxdesign(target_pdb, binder_len)
        : load_pxdesign_fixture(fixture_dir);

    PxDesignEngine eng;
    eng.load_weights(weights, PxDesignConfig{}, fast_mode);
    eng.prepare_condition(in);

    // Warmup 1 step
    std::vector<float> dummy_x(static_cast<size_t>(std::min(sp.batch_chunk, sp.n_sample)) * in.N_atom * 3, 0.0f);
    std::vector<float> dummy_out;
    eng.denoise_step(std::min(sp.batch_chunk, sp.n_sample), dummy_x.data(), 16.0f, dummy_out, use_graph);

    auto t0 = std::chrono::high_resolution_clock::now();
    std::vector<float> coords;
    eng.sample_batched(sp, coords, use_graph);
    auto t1 = std::chrono::high_resolution_clock::now();

    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    auto vs = eng.vmm_stats();
    printf("[vprot-pxdesign metal] bench (%s, %s): N_tok=%d N_atom=%d samples=%d B=%d steps=%d | "
           "total=%.1fms (%.2fms/sample, %.2fms/step) | arena=%.1fMiB\n",
           fast_mode ? "f16-fast" : "fp32-exact", eng.device_name().c_str(),
           in.N_token, in.N_atom, sp.n_sample, sp.batch_chunk, sp.n_step,
           ms, ms / sp.n_sample, ms / sp.n_step,
           vs.physical_mapped_bytes / (1024.0 * 1024.0));
    return 0;
}

int run_serve(int argc, char** argv) {
    using namespace vprot::serve;
    std::string weights;
    bool fast_mode = true;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights") weights = require_arg(i, argc, argv, a);
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
        else throw std::runtime_error("Unknown serve argument: " + a);
    }
    if (weights.empty()) {
        fprintf(stderr, "Usage: vprot-pxdesign serve --weights <pxdesign_v0.1.0.cudw> [--fast|--exact]\n");
        return 1;
    }

    PxDesignEngine eng;
    eng.load_weights(weights, PxDesignConfig{}, fast_mode);

    auto vs = eng.vmm_stats();
    emit_ready_banner("pxdesign", vs.vmm_active, vs.physical_mapped_bytes / (1024.0 * 1024.0),
                      std::string("\"mode\":") + json_escape(fast_mode ? "f16-fast" : "fp32-exact"));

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
            if (op == "quit" || op == "shutdown") {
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
                    << ",\"ok\":true,\"model\":\"pxdesign\",\"requests\":" << req_count
                    << ",\"mode\":" << json_escape(eng.is_fast_mode() ? "f16-fast" : "fp32-exact")
                    << ",\"vmm_active\":" << (s.vmm_active ? "true" : "false")
                    << ",\"vmm_mapped_mb\":" << fmt_double(s.physical_mapped_bytes / (1024.0 * 1024.0), 2)
                    << ",\"graph_hits\":0,\"graph_misses\":0"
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
            if (op == "design") {
                std::string target_pdb = req.get_string("target_pdb", "");
                std::string fixture_dir = req.get_string("fixture_dir", "");
                std::string out_dir = req.get_string("out_dir", "");
                std::string hotspots = req.get_string("hotspots", "");
                std::string chains = req.get_string("chains", "");
                int binder_length = req.get_int("binder_length", 80);
                bool use_graph = req.get_bool("use_cuda_graph", true);

                PxDesignSamplerParams sp;
                sp.n_sample = req.get_int("num_designs", req.get_int("num_samples", 1));
                sp.batch_chunk = req.get_int("batch_size", std::min(std::max(1, sp.n_sample), 8));
                sp.n_step = req.get_int("steps", 400);
                sp.eta_type = req.get_string("eta_type", "piecewise_65");
                sp.eta_min = static_cast<float>(req.get_double("eta_min", 1.0));
                sp.eta_max = static_cast<float>(req.get_double("eta_max", 2.5));
                sp.gamma0 = static_cast<float>(req.get_double("gamma0", 1.0));
                sp.gamma_min = static_cast<float>(req.get_double("gamma_min", 0.01));
                sp.noise_scale_lambda = static_cast<float>(req.get_double("noise_scale_lambda", 1.003));
                sp.centre_augment = req.get_bool("centre_augment", true);
                sp.seed = static_cast<uint64_t>(req.get_int64("seed", 42));

                if (out_dir.empty()) throw std::runtime_error("pxdesign design requires out_dir");
                if (fixture_dir.empty() && target_pdb.empty() && binder_length <= 0) {
                    throw std::runtime_error("pxdesign design requires fixture_dir or target_pdb + binder_length");
                }
                if (sp.n_step < 1 || sp.n_step > 2000) throw std::runtime_error("steps must be in [1, 2000]");
                if (sp.n_sample < 1 || sp.n_sample > 256) throw std::runtime_error("num_designs must be in [1, 256]");
                if (sp.batch_chunk < 1 || sp.batch_chunk > 64) throw std::runtime_error("batch_size must be in [1, 64]");

                std::filesystem::create_directories(out_dir);
                auto t0 = std::chrono::high_resolution_clock::now();
                PxDesignHostInputs in = fixture_dir.empty()
                    ? featurize_pdb_for_pxdesign(target_pdb, binder_length, hotspots, chains)
                    : load_pxdesign_fixture(fixture_dir);

                eng.prepare_condition(in);
                auto t1 = std::chrono::high_resolution_clock::now();
                std::vector<float> coords;
                eng.sample_batched(sp, coords, use_graph);
                auto t2 = std::chrono::high_resolution_clock::now();

                std::vector<std::string> pdb_paths;
                pdb_paths.reserve(static_cast<size_t>(sp.n_sample));
                size_t stride = static_cast<size_t>(in.N_atom) * 3;
                for (int s = 0; s < sp.n_sample; ++s) {
                    char fname[64];
                    std::snprintf(fname, sizeof(fname), "design_%04d.pdb", s);
                    std::string p = out_dir + "/" + fname;
                    write_pxdesign_pdb(p, in.atom_meta, coords.data() + static_cast<size_t>(s) * stride);
                    pdb_paths.push_back(std::move(p));
                }

                double cond_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                double edm_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
                ++req_count;

                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"model\":\"pxdesign\""
                    << ",\"mode\":" << json_escape(eng.is_fast_mode() ? "f16-fast" : "fp32-exact")
                    << ",\"n_token\":" << in.N_token
                    << ",\"n_atom\":" << in.N_atom
                    << ",\"num_designs\":" << sp.n_sample
                    << ",\"steps\":" << sp.n_step
                    << ",\"cond_ms\":" << fmt_double(cond_ms, 2)
                    << ",\"edm_ms\":" << fmt_double(edm_ms, 2)
                    << ",\"pdb_paths\":[";
                for (size_t k = 0; k < pdb_paths.size(); ++k) {
                    if (k > 0) oss << ",";
                    oss << json_escape(pdb_paths[k]);
                }
                oss << "]}";
                if (!emit_json_line(oss.str())) break;
                continue;
            }
            emit_error_reply(req_id, "Unknown op: " + op);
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
    std::string sub = argv[1];
    try {
        if (sub == "design") return run_design(argc, argv);
        if (sub == "verify") return run_verify(argc, argv);
        if (sub == "bench") return run_bench(argc, argv);
        if (sub == "serve" || sub == "--serve") return run_serve(argc, argv);
        if (sub == "-h" || sub == "--help") {
            print_usage();
            return 0;
        }
        fprintf(stderr, "Unknown subcommand: %s\n", sub.c_str());
        print_usage();
        return 1;
    } catch (const std::exception& e) {
        fprintf(stderr, "[vprot-pxdesign] ERROR: %s\n", e.what());
        return 1;
    }
}
