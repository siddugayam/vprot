#include "complexa_engine.hpp"
#include "complexa_featurizer.hpp"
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

using namespace vprot::complexa;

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
        f.write(reinterpret_cast<const char*>(v.data()),
                static_cast<std::streamsize>(v.size() * sizeof(T)));
    }
    if (!f) throw std::runtime_error("Write failed for " + path);
}

void print_usage() {
    fprintf(stderr,
            "vprot-complexa — Native Apple Silicon Metal Proteina-Complexa Binder Flow-Matching Engine\n"
            "Subcommands:\n"
            "  design  --weights <complexa_binder.cudw> --ae <complexa_ae.cudw>\n"
            "          [--target <target.pdb>] [--hotspots A:56,A:115] [--chains A]\n"
            "          --binder-length <L> [--num-designs 4] [--batch-size 4] [--steps 400]\n"
            "          [--sampling-mode sc|vf] [--no-self-cond] [--seed 42] [--out-dir out]\n"
            "          [--fast | --exact] [--no-graph]\n"
            "  decode  --weights <complexa_binder.cudw> --ae <complexa_ae.cudw>\n"
            "          --ca-nm <ca.f32> --z-lat <z.f32> --n-res <N> [--batch-size 1] --out-dir <dir>\n"
            "          [--fast | --exact]\n"
            "  verify  --weights <complexa_binder.cudw> --ae <complexa_ae.cudw>\n"
            "          --fixture <dir> --out <dir> [--fast | --exact] [--graph]\n"
            "  bench   --weights <complexa_binder.cudw> --ae <complexa_ae.cudw>\n"
            "          [--target <target.pdb>] --binder-length <L> [--steps 50] [--num-designs 4]\n"
            "          [--batch-size 4] [--fast | --exact] [--no-graph]\n"
            "  serve   --weights <complexa_binder.cudw> --ae <complexa_ae.cudw> [--fast | --exact]\n");
}

ComplexaTargetInputs load_target_fixture(const std::string& dir, int& out_n_binder, int& out_B) {
    ComplexaTargetInputs tgt;
    std::ifstream mf(dir + "/meta.txt");
    if (!mf) throw std::runtime_error("Missing meta.txt in fixture dir: " + dir);
    std::string k;
    while (mf >> k) {
        if (k == "N_binder") mf >> out_n_binder;
        else if (k == "N_target") mf >> tgt.N_target;
        else if (k == "B") mf >> out_B;
        else {
            std::string dummy;
            std::getline(mf, dummy);
        }
    }
    if (tgt.N_target > 0) {
        tgt.x_target = detail::read_raw_bin<float>(dir + "/x_target.f32");
        tgt.target_mask = detail::read_raw_bin<uint8_t>(dir + "/target_mask.u8");
        tgt.seq_target = detail::read_raw_bin<int32_t>(dir + "/seq_target.i32");
        tgt.target_chains = detail::read_raw_bin<int32_t>(dir + "/target_chains.i32");
        tgt.target_pdb_idx = detail::read_raw_bin<int32_t>(dir + "/target_pdb_idx.i32");
        tgt.target_hotspot_mask = detail::read_raw_bin<float>(dir + "/target_hotspot_mask.f32");
        std::string pre_path = dir + "/target_concat_feats.f32";
        if (std::filesystem::exists(pre_path)) {
            tgt.precomputed_concat_feats = detail::read_raw_bin<float>(pre_path);
        }
    }
    return tgt;
}

int run_design(int argc, char** argv) {
    std::string weights, ae_weights, target_pdb, hotspots, chains, out_dir = "complexa_out";
    int binder_len = 80;
    bool fast_mode = true;
    bool use_graph = true;
    ComplexaSamplerParams sp;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights") weights = require_arg(i, argc, argv, a);
        else if (a == "--ae") ae_weights = require_arg(i, argc, argv, a);
        else if (a == "--target") target_pdb = require_arg(i, argc, argv, a);
        else if (a == "--hotspots") hotspots = require_arg(i, argc, argv, a);
        else if (a == "--chains") chains = require_arg(i, argc, argv, a);
        else if (a == "--binder-length") binder_len = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--out-dir") out_dir = require_arg(i, argc, argv, a);
        else if (a == "--num-designs" || a == "--n-designs" || a == "--num-samples")
            sp.n_samples = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--batch-size") sp.batch_chunk = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--steps") sp.n_steps = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--sampling-mode") {
            std::string m = require_arg(i, argc, argv, a);
            sp.bb_ca.sampling_mode = m;
            sp.local_latents.sampling_mode = m;
        } else if (a == "--no-self-cond") sp.self_cond = false;
        else if (a == "--seed") sp.seed = std::stoull(require_arg(i, argc, argv, a));
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
        else if (a == "--no-graph") use_graph = false;
        else throw std::runtime_error("Unknown argument: " + a);
    }
    if (weights.empty() || ae_weights.empty()) {
        throw std::runtime_error("design requires --weights <denoiser.cudw> and --ae <ae.cudw>");
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    ComplexaTargetInputs tgt = target_pdb.empty()
        ? ComplexaTargetInputs{}
        : load_target_pdb_for_complexa(target_pdb, hotspots, chains);

    ComplexaEngine eng;
    eng.load_weights(weights, ae_weights, fast_mode);
    auto t1 = std::chrono::high_resolution_clock::now();
    eng.prepare_target(tgt, binder_len);
    auto t2 = std::chrono::high_resolution_clock::now();

    std::vector<float> ca_nm, latents;
    ComplexaDecodeOutput dec;
    eng.sample_and_decode(binder_len, sp, ca_nm, latents, &dec, use_graph);
    auto t3 = std::chrono::high_resolution_clock::now();

    std::filesystem::create_directories(out_dir);
    for (int s = 0; s < sp.n_samples; ++s) {
        char fname[64];
        std::snprintf(fname, sizeof(fname), "design_%04d.pdb", s);
        write_complexa_pdb(out_dir + "/" + fname, binder_len,
                           dec.coors_nm.data() + static_cast<size_t>(s) * static_cast<size_t>(binder_len) * 111u,
                           dec.aatype_max.data() + static_cast<size_t>(s) * static_cast<size_t>(binder_len),
                           tgt.N_target > 0 ? &tgt : nullptr);
    }

    double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double prep_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    double gen_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    printf("[vprot-complexa] design (%s, %s): N_b=%d N_t=%d samples=%d steps=%d | "
           "load=%.1fms prep=%.1fms flow+ae=%.1fms (%.2fms/sample) -> %s\n",
           fast_mode ? "fp16-fast" : "fp32-exact", eng.device_name().c_str(),
           binder_len, tgt.N_target, sp.n_samples, sp.n_steps,
           load_ms, prep_ms, gen_ms, gen_ms / std::max(1, sp.n_samples), out_dir.c_str());
    return 0;
}

int run_decode_cli(int argc, char** argv) {
    std::string weights, ae_weights, ca_file, z_file, out_dir = "complexa_dec";
    int n_res = 0, B = 1;
    bool fast_mode = true;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights") weights = require_arg(i, argc, argv, a);
        else if (a == "--ae") ae_weights = require_arg(i, argc, argv, a);
        else if (a == "--ca-nm") ca_file = require_arg(i, argc, argv, a);
        else if (a == "--z-lat") z_file = require_arg(i, argc, argv, a);
        else if (a == "--n-res") n_res = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--batch-size") B = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--out-dir") out_dir = require_arg(i, argc, argv, a);
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
        else throw std::runtime_error("Unknown argument: " + a);
    }
    if (weights.empty() || ae_weights.empty() || ca_file.empty() || z_file.empty() || n_res <= 0) {
        throw std::runtime_error("decode requires --weights, --ae, --ca-nm, --z-lat, --n-res");
    }
    auto ca = detail::read_raw_bin<float>(ca_file);
    auto z = detail::read_raw_bin<float>(z_file);

    ComplexaEngine eng;
    eng.load_weights(weights, ae_weights, fast_mode);
    ComplexaDecodeOutput dec;
    eng.decode(B, n_res, ca.data(), z.data(), dec, false);
    std::filesystem::create_directories(out_dir);
    for (int b = 0; b < B; ++b) {
        char fname[64];
        std::snprintf(fname, sizeof(fname), "decoded_%04d.pdb", b);
        write_complexa_pdb(out_dir + "/" + fname, n_res,
                           dec.coors_nm.data() + static_cast<size_t>(b) * static_cast<size_t>(n_res) * 111u,
                           dec.aatype_max.data() + static_cast<size_t>(b) * static_cast<size_t>(n_res), nullptr);
    }
    printf("[vprot-complexa] decode (%s, %s): B=%d N=%d seq0=%s -> %s\n",
           fast_mode ? "fp16-fast" : "fp32-exact", eng.device_name().c_str(),
           B, n_res, dec.sequences[0].c_str(), out_dir.c_str());
    return 0;
}

int run_verify(int argc, char** argv) {
    std::string weights, ae_weights, fixture_dir, out_dir;
    bool fast_mode = false;
    bool use_graph = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights") weights = require_arg(i, argc, argv, a);
        else if (a == "--ae") ae_weights = require_arg(i, argc, argv, a);
        else if (a == "--fixture") fixture_dir = require_arg(i, argc, argv, a);
        else if (a == "--out") out_dir = require_arg(i, argc, argv, a);
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
        else if (a == "--graph") use_graph = true;
        else throw std::runtime_error("Unknown argument: " + a);
    }
    if (weights.empty() || ae_weights.empty() || fixture_dir.empty() || out_dir.empty()) {
        throw std::runtime_error("verify requires --weights, --ae, --fixture, --out");
    }

    int N_b = 0, B = 1;
    ComplexaTargetInputs tgt = load_target_fixture(fixture_dir, N_b, B);
    auto xt_ca = detail::read_raw_bin<float>(fixture_dir + "/xt_ca.f32");
    auto xt_lat = detail::read_raw_bin<float>(fixture_dir + "/xt_lat.f32");
    auto xsc_ca = detail::read_raw_bin<float>(fixture_dir + "/xsc_ca.f32");
    auto xsc_lat = detail::read_raw_bin<float>(fixture_dir + "/xsc_lat.f32");
    auto dec_ca = detail::read_raw_bin<float>(fixture_dir + "/dec_ca.f32");
    auto dec_lat = detail::read_raw_bin<float>(fixture_dir + "/dec_lat.f32");

    ComplexaEngine eng;
    eng.load_weights(weights, ae_weights, fast_mode);
    eng.prepare_target(tgt, N_b);

    std::filesystem::create_directories(out_dir);

    // 1. Single-step denoiser with self-conditioning (t_ca=0.4, t_lat=0.25)
    ComplexaDebugDump d_sc;
    eng.denoise_step(B, xt_ca.data(), xt_lat.data(), xsc_ca.data(), xsc_lat.data(),
                     0.4f, 0.25f, true, d_sc, use_graph);
    write_raw_bin(out_dir + "/v_ca_sc.f32", d_sc.v_ca);
    write_raw_bin(out_dir + "/v_lat_sc.f32", d_sc.v_latents);

    // 2. Single-step denoiser without self-conditioning (step 0: t_ca=0.0, t_lat=0.0)
    ComplexaDebugDump d_nosc;
    eng.denoise_step(B, xt_ca.data(), xt_lat.data(), nullptr, nullptr,
                     0.0f, 0.0f, false, d_nosc, use_graph);
    write_raw_bin(out_dir + "/v_ca_nosc.f32", d_nosc.v_ca);
    write_raw_bin(out_dir + "/v_lat_nosc.f32", d_nosc.v_latents);

    // 3. Frozen AE decoder verification
    ComplexaDecodeOutput dec;
    eng.decode(B, N_b, dec_ca.data(), dec_lat.data(), dec, use_graph);
    write_raw_bin(out_dir + "/dec_coors_nm.f32", dec.coors_nm);
    write_raw_bin(out_dir + "/dec_logits.f32", dec.seq_logits);

    // 4. Deterministic 10-step ODE rollout (sampling_mode="vf", self_cond=true) from xt_ca/xt_lat
    ComplexaSamplerParams ode_sp;
    ode_sp.n_steps = 10;
    ode_sp.n_samples = B;
    ode_sp.batch_chunk = B;
    ode_sp.self_cond = true;
    ode_sp.bb_ca.sampling_mode = "vf";
    ode_sp.local_latents.sampling_mode = "vf";
    std::vector<float> ode_ca, ode_lat;
    eng.sample_and_decode(N_b, ode_sp, ode_ca, ode_lat, nullptr, use_graph, xt_ca.data(), xt_lat.data());
    write_raw_bin(out_dir + "/ode10_ca.f32", ode_ca);
    write_raw_bin(out_dir + "/ode10_lat.f32", ode_lat);

    printf("[vprot-complexa] verify (%s, %s, graph=%d): B=%d N_b=%d N_t=%d -> %s\n",
           fast_mode ? "fp16-fast" : "fp32-exact", eng.device_name().c_str(),
           use_graph ? 1 : 0, B, N_b, tgt.N_target, out_dir.c_str());
    return 0;
}

int run_bench(int argc, char** argv) {
    std::string weights, ae_weights, target_pdb;
    int binder_len = 80;
    bool fast_mode = true, use_graph = true;
    ComplexaSamplerParams sp;
    sp.n_steps = 50;
    sp.n_samples = 4;
    sp.batch_chunk = 4;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights") weights = require_arg(i, argc, argv, a);
        else if (a == "--ae") ae_weights = require_arg(i, argc, argv, a);
        else if (a == "--target") target_pdb = require_arg(i, argc, argv, a);
        else if (a == "--binder-length") binder_len = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--steps") sp.n_steps = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--num-designs" || a == "--num-samples") sp.n_samples = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--batch-size") sp.batch_chunk = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
        else if (a == "--no-graph") use_graph = false;
        else throw std::runtime_error("Unknown argument: " + a);
    }
    if (weights.empty() || ae_weights.empty()) throw std::runtime_error("bench requires --weights and --ae");

    ComplexaTargetInputs tgt = target_pdb.empty() ? ComplexaTargetInputs{} : load_target_pdb_for_complexa(target_pdb);
    ComplexaEngine eng;
    eng.load_weights(weights, ae_weights, fast_mode);
    eng.prepare_target(tgt, binder_len);

    // Warmup 1 step
    int wb = std::min(sp.batch_chunk, sp.n_samples);
    std::vector<float> z_ca(static_cast<size_t>(wb) * static_cast<size_t>(binder_len) * 3u, 0.0f);
    std::vector<float> z_lat(static_cast<size_t>(wb) * static_cast<size_t>(binder_len) * static_cast<size_t>(eng.denoiser_config().latent_dim), 0.0f);
    ComplexaDebugDump d;
    eng.denoise_step(wb, z_ca.data(), z_lat.data(), nullptr, nullptr, 0.5f, 0.5f, false, d, use_graph);

    auto t0 = std::chrono::high_resolution_clock::now();
    std::vector<float> ca_nm, lat;
    ComplexaDecodeOutput dec;
    eng.sample_and_decode(binder_len, sp, ca_nm, lat, &dec, use_graph);
    auto t1 = std::chrono::high_resolution_clock::now();

    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    auto gs = eng.graph_stats();
    auto vs = eng.vmm_stats();
    printf("[vprot-complexa] bench (%s, %s, graph=%d): N_b=%d N_t=%d samples=%d B=%d steps=%d | "
           "total=%.1fms (%.2fms/sample, %.2fms/step) | graph_hits=%llu vmm_mapped=%.1fMiB\n",
           fast_mode ? "fp16-fast" : "fp32-exact", eng.device_name().c_str(), use_graph ? 1 : 0,
           binder_len, tgt.N_target, sp.n_samples, sp.batch_chunk, sp.n_steps,
           ms, ms / sp.n_samples, ms / sp.n_steps,
           static_cast<unsigned long long>(gs.hits),
           vs.physical_mapped_bytes / (1024.0 * 1024.0));
    return 0;
}

int run_serve(int argc, char** argv) {
    using namespace vprot::serve;
    std::string weights, ae_weights;
    bool fast_mode = true;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights") weights = require_arg(i, argc, argv, a);
        else if (a == "--ae") ae_weights = require_arg(i, argc, argv, a);
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
        else throw std::runtime_error("Unknown serve argument: " + a);
    }
    if (weights.empty() || ae_weights.empty()) {
        fprintf(stderr, "Usage: vprot-complexa serve --weights <complexa_binder.cudw> --ae <complexa_ae.cudw> [--fast|--exact]\n");
        return 1;
    }

    ComplexaEngine eng;
    eng.load_weights(weights, ae_weights, fast_mode);

    auto vs = eng.vmm_stats();
    emit_ready_banner("complexa", vs.vmm_active, vs.physical_mapped_bytes / (1024.0 * 1024.0),
                      std::string("\"mode\":") + json_escape(fast_mode ? "fp16-fast" : "fp32-exact") +
                      ",\"backend\":\"metal\"");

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
                auto gs = eng.graph_stats();
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"model\":\"complexa\",\"requests\":" << req_count
                    << ",\"mode\":" << json_escape(eng.is_fast_mode() ? "fp16-fast" : "fp32-exact")
                    << ",\"backend\":\"metal\""
                    << ",\"vmm_active\":" << (s.vmm_active ? "true" : "false")
                    << ",\"vmm_mapped_mb\":" << fmt_double(s.physical_mapped_bytes / (1024.0 * 1024.0), 2)
                    << ",\"graph_hits\":" << gs.hits
                    << ",\"graph_misses\":" << gs.misses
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
                std::string hotspots = req.get_string("hotspots", "");
                std::string chains = req.get_string("chains", "");
                std::string out_dir = req.get_string("out_dir", "");
                int binder_len = req.get_int("binder_length", 80);
                bool use_graph = req.get_bool("use_cuda_graph", true);

                ComplexaSamplerParams sp;
                sp.n_samples = req.get_int("n_designs", req.get_int("num_designs", 1));
                sp.batch_chunk = req.get_int("batch_size", std::min(std::max(1, sp.n_samples), 8));
                sp.n_steps = req.get_int("steps", 400);
                std::string smode = req.get_string("sampling_mode", "sc");
                sp.bb_ca.sampling_mode = smode;
                sp.local_latents.sampling_mode = smode;
                sp.self_cond = req.get_bool("self_cond", true);
                sp.seed = static_cast<uint64_t>(req.get_int64("seed", 42));

                if (out_dir.empty()) throw std::runtime_error("complexa design requires out_dir");
                if (binder_len <= 0 || binder_len > 1024) throw std::runtime_error("binder_length must be in [1, 1024]");
                if (sp.n_steps < 1 || sp.n_steps > 2000) throw std::runtime_error("steps must be in [1, 2000]");
                if (sp.n_samples < 1 || sp.n_samples > 256) throw std::runtime_error("n_designs must be in [1, 256]");

                std::filesystem::create_directories(out_dir);
                auto t0 = std::chrono::high_resolution_clock::now();
                ComplexaTargetInputs tgt = target_pdb.empty()
                    ? ComplexaTargetInputs{}
                    : load_target_pdb_for_complexa(target_pdb, hotspots, chains);
                eng.prepare_target(tgt, binder_len);
                std::vector<float> ca_nm, lat;
                ComplexaDecodeOutput dec;
                eng.sample_and_decode(binder_len, sp, ca_nm, lat, &dec, use_graph);
                auto t1 = std::chrono::high_resolution_clock::now();

                std::vector<std::string> pdbs;
                for (int s = 0; s < sp.n_samples; ++s) {
                    char fname[64];
                    std::snprintf(fname, sizeof(fname), "design_%04d.pdb", s);
                    std::string p = out_dir + "/" + fname;
                    write_complexa_pdb(p, binder_len,
                                       dec.coors_nm.data() + static_cast<size_t>(s) * static_cast<size_t>(binder_len) * 111u,
                                       dec.aatype_max.data() + static_cast<size_t>(s) * static_cast<size_t>(binder_len),
                                       tgt.N_target > 0 ? &tgt : nullptr);
                    pdbs.push_back(std::move(p));
                }

                double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                ++req_count;
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"model\":\"complexa\""
                    << ",\"mode\":" << json_escape(eng.is_fast_mode() ? "fp16-fast" : "fp32-exact")
                    << ",\"n_binder\":" << binder_len
                    << ",\"n_target\":" << tgt.N_target
                    << ",\"n_designs\":" << sp.n_samples
                    << ",\"steps\":" << sp.n_steps
                    << ",\"elapsed_ms\":" << fmt_double(elapsed_ms, 2)
                    << ",\"pdbs\":[";
                for (size_t k = 0; k < pdbs.size(); ++k) {
                    if (k > 0) oss << ",";
                    oss << json_escape(pdbs[k]);
                }
                oss << "],\"sequences\":[";
                for (size_t k = 0; k < dec.sequences.size(); ++k) {
                    if (k > 0) oss << ",";
                    oss << json_escape(dec.sequences[k]);
                }
                oss << "]}";
                if (!emit_json_line(oss.str())) break;
                continue;
            }
            if (op == "decode") {
                std::string ca_file = req.get_string("ca_nm_file", "");
                std::string z_file = req.get_string("z_latent_file", "");
                std::string out_dir = req.get_string("out_dir", "");
                int n_res = req.get_int("n_res", 0);
                int B = req.get_int("batch_size", 1);
                if (ca_file.empty() || z_file.empty() || out_dir.empty() || n_res <= 0 || B <= 0) {
                    throw std::runtime_error("decode requires ca_nm_file, z_latent_file, out_dir, n_res > 0, batch_size > 0");
                }
                std::filesystem::create_directories(out_dir);
                auto ca = detail::read_raw_bin<float>(ca_file);
                auto z = detail::read_raw_bin<float>(z_file);
                auto t0 = std::chrono::high_resolution_clock::now();
                ComplexaDecodeOutput dec;
                eng.decode(B, n_res, ca.data(), z.data(), dec, false);
                auto t1 = std::chrono::high_resolution_clock::now();

                std::vector<std::string> pdbs;
                for (int b = 0; b < B; ++b) {
                    char fname[64];
                    std::snprintf(fname, sizeof(fname), "decoded_%04d.pdb", b);
                    std::string p = out_dir + "/" + fname;
                    write_complexa_pdb(p, n_res,
                                       dec.coors_nm.data() + static_cast<size_t>(b) * static_cast<size_t>(n_res) * 111u,
                                       dec.aatype_max.data() + static_cast<size_t>(b) * static_cast<size_t>(n_res), nullptr);
                    pdbs.push_back(std::move(p));
                }
                double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                ++req_count;
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"model\":\"complexa\",\"n_res\":" << n_res
                    << ",\"batch_size\":" << B
                    << ",\"elapsed_ms\":" << fmt_double(elapsed_ms, 2)
                    << ",\"pdbs\":[";
                for (size_t k = 0; k < pdbs.size(); ++k) {
                    if (k > 0) oss << ",";
                    oss << json_escape(pdbs[k]);
                }
                oss << "],\"sequences\":[";
                for (size_t k = 0; k < dec.sequences.size(); ++k) {
                    if (k > 0) oss << ",";
                    oss << json_escape(dec.sequences[k]);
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
        if (sub == "decode") return run_decode_cli(argc, argv);
        if (sub == "verify") return run_verify(argc, argv);
        if (sub == "bench") return run_bench(argc, argv);
        if (sub == "serve") return run_serve(argc, argv);
        if (sub == "-h" || sub == "--help") {
            print_usage();
            return 0;
        }
        fprintf(stderr, "Unknown subcommand: %s\n", sub.c_str());
        print_usage();
        return 1;
    } catch (const std::exception& e) {
        fprintf(stderr, "[vprot-complexa] ERROR: %s\n", e.what());
        return 1;
    }
}
