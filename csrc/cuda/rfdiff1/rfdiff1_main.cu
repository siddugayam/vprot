#include "contig_map.hpp"
#include "rfdiff1_engine.cuh"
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
#include <string>
#include <vector>

using namespace vprot;
using namespace vprot::rfdiff1;
using namespace vprot::rfantibody;
using namespace vprot::serve;

namespace {

template <typename T>
std::vector<T> read_raw(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) {
        throw std::runtime_error("Failed to open binary fixture: " + p);
    }
    size_t n = static_cast<size_t>(f.tellg());
    f.seekg(0, std::ios::beg);
    std::vector<T> out(n / sizeof(T));
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(n));
    return out;
}

std::vector<std::string> split_lines(const std::string& text) {
    std::vector<std::string> out;
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        out.push_back(std::move(line));
    }
    return out;
}

struct StepData {
    std::vector<float> msa_latent, msa_full, seq_oh, xyz_in, t1d, t2d, xyz_t_ca, alpha_t;
    std::vector<int32_t> idx;
};

StepData load_step(const std::string& dir, const std::string& prefix) {
    StepData d;
    d.msa_latent = read_raw<float>(dir + "/" + prefix + "_msa_latent.f32");
    d.msa_full = read_raw<float>(dir + "/" + prefix + "_msa_full.f32");
    d.seq_oh = read_raw<float>(dir + "/" + prefix + "_seq_onehot.f32");
    d.xyz_in = read_raw<float>(dir + "/" + prefix + "_xyz_in_bb.f32");
    d.idx = read_raw<int32_t>(dir + "/" + prefix + "_idx.i32");
    d.t1d = read_raw<float>(dir + "/" + prefix + "_t1d.f32");
    d.t2d = read_raw<float>(dir + "/" + prefix + "_t2d.f32");
    d.xyz_t_ca = read_raw<float>(dir + "/" + prefix + "_xyz_t_ca.f32");
    d.alpha_t = read_raw<float>(dir + "/" + prefix + "_alpha_t.f32");
    return d;
}

RFdiffStepInputs as_inputs(const StepData& d, int L, const uint8_t* motif_mask) {
    RFdiffStepInputs in{};
    in.L = L;
    in.msa_latent = d.msa_latent.data();
    in.msa_full = d.msa_full.data();
    in.seq_onehot = d.seq_oh.data();
    in.xyz_in_bb = d.xyz_in.data();
    in.idx = d.idx.data();
    in.t1d = d.t1d.data();
    in.t2d = d.t2d.data();
    in.xyz_t_ca = d.xyz_t_ca.data();
    in.alpha_t = d.alpha_t.data();
    in.msa_prev = nullptr;
    in.motif_mask = motif_mask;
    return in;
}

int run_verify(int argc, char** argv) {
    std::string weights_path, fix_dir, out_dir;
    int L = 0;
    bool fast_mode = true, use_graph = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
        else if (a == "--fixture-dir" && i + 1 < argc) fix_dir = argv[++i];
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--L" && i + 1 < argc) L = std::atoi(argv[++i]);
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
        else if (a == "--cuda-graph") use_graph = true;
        else throw std::runtime_error("Unknown verify flag: " + a);
    }
    if (weights_path.empty() || fix_dir.empty() || L <= 0) {
        throw std::runtime_error("verify requires --weights, --fixture-dir, and --L");
    }

    RFdiff1Engine eng;
    auto t0 = std::chrono::high_resolution_clock::now();
    eng.load_weights(weights_path, fast_mode);
    auto t1 = std::chrono::high_resolution_clock::now();
    printf("[vprot-rfdiff1] Loaded %s (%s, d_t1d=%d, d_t2d=%d) in %.1f ms\n",
           weights_path.c_str(), fast_mode ? "bf16-fast" : "fp32-exact",
           eng.config().d_t1d, eng.config().d_t2d,
           std::chrono::duration<double, std::milli>(t1 - t0).count());

    auto diff_mask = read_raw<uint8_t>(fix_dir + "/diffusion_mask.u8");
    auto s50 = load_step(fix_dir, "s50");
    std::string dump_dir = out_dir.empty() ? fix_dir : out_dir;

    RFdiffDebugDump dbg50{dump_dir, "s50", false};
    auto ts0 = std::chrono::high_resolution_clock::now();
    auto out50 = eng.forward_step(as_inputs(s50, L, diff_mask.data()), false, &dbg50);
    auto ts1 = std::chrono::high_resolution_clock::now();
    printf("[vprot-rfdiff1] step t=50 (%s, eager): mean_pLDDT=%.6f in %.1f ms\n",
           fast_mode ? "bf16-fast" : "fp32-exact", out50.mean_plddt,
           std::chrono::duration<double, std::milli>(ts1 - ts0).count());

    std::string s49_check = fix_dir + "/s49_xyz_in_bb.f32";
    if (std::filesystem::exists(s49_check)) {
        auto s49 = load_step(fix_dir, "s49");
        RFdiffDebugDump dbg49{dump_dir, "s49", false};
        auto ts2 = std::chrono::high_resolution_clock::now();
        auto out49 = eng.forward_step(as_inputs(s49, L, diff_mask.data()), false, &dbg49);
        auto ts3 = std::chrono::high_resolution_clock::now();
        printf("[vprot-rfdiff1] step t=49 (%s, eager, selfcond): mean_pLDDT=%.6f in %.1f ms\n",
               fast_mode ? "bf16-fast" : "fp32-exact", out49.mean_plddt,
               std::chrono::duration<double, std::milli>(ts3 - ts2).count());

        auto out49_g = eng.forward_step(as_inputs(s49, L, diff_mask.data()), true, nullptr);
        float max_gdiff = 0.0f;
        for (size_t i = 0; i < out49.px0_bb.size(); ++i) {
            max_gdiff = std::max(max_gdiff, std::fabs(out49.px0_bb[i] - out49_g.px0_bb[i]));
        }
        printf("[vprot-rfdiff1] CUDA Graph vs eager max_abs(px0_bb)=%.3e\n", max_gdiff);

        // Also dump GPU 44-dim xyz_to_t2d from s50 px0 for verification against upstream s49_t2d
        int t2d_dim = eng.config().d_t2d;
        float *d_px0 = nullptr, *d_t2d_buf = nullptr;
        size_t t2d_cnt = static_cast<size_t>(L) * L * t2d_dim;
        CUDA_CHECK(cudaMalloc(&d_px0, static_cast<size_t>(L) * 9 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_t2d_buf, t2d_cnt * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_px0, out50.px0_bb.data(), static_cast<size_t>(L) * 9 * sizeof(float), cudaMemcpyHostToDevice));
        compute_xyz_to_t2d_general_gpu(d_px0, d_t2d_buf, L, t2d_dim, eng.stream());
        std::vector<float> h_t2d(t2d_cnt);
        CUDA_CHECK(cudaMemcpyAsync(h_t2d.data(), d_t2d_buf, t2d_cnt * sizeof(float), cudaMemcpyDeviceToHost, eng.stream()));
        CUDA_CHECK(cudaStreamSynchronize(eng.stream()));
        std::ofstream tf(dump_dir + "/cu_s49_t2d.f32", std::ios::binary);
        tf.write(reinterpret_cast<const char*>(h_t2d.data()), static_cast<std::streamsize>(t2d_cnt * sizeof(float)));
        CUDA_CHECK(cudaFree(d_px0));
        CUDA_CHECK(cudaFree(d_t2d_buf));
    } else if (use_graph) {
        auto out50_g = eng.forward_step(as_inputs(s50, L, diff_mask.data()), true, nullptr);
        float max_gdiff = 0.0f;
        for (size_t i = 0; i < out50.px0_bb.size(); ++i) {
            max_gdiff = std::max(max_gdiff, std::fabs(out50.px0_bb[i] - out50_g.px0_bb[i]));
        }
        printf("[vprot-rfdiff1] CUDA Graph vs eager max_abs(px0_bb)=%.3e\n", max_gdiff);
    }
    return 0;
}

int run_design_cli(int argc, char** argv) {
    std::string weights_path, contig, pdb_path, hotspots, inpaint_seq, inpaint_str, length_spec;
    std::string out_dir, out_pdb;
    int num_designs = 1, steps = 50;
    uint64_t seed = 42;
    float noise_ca = 1.0f, noise_frame = 1.0f;
    bool fast_mode = true, use_graph = true;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
        else if (a == "--contig" && i + 1 < argc) contig = argv[++i];
        else if (a == "--pdb" && i + 1 < argc) pdb_path = argv[++i];
        else if (a == "--hotspots" && i + 1 < argc) hotspots = argv[++i];
        else if (a == "--inpaint-seq" && i + 1 < argc) inpaint_seq = argv[++i];
        else if (a == "--inpaint-str" && i + 1 < argc) inpaint_str = argv[++i];
        else if (a == "--length" && i + 1 < argc) length_spec = argv[++i];
        else if (a == "--num-designs" && i + 1 < argc) num_designs = std::atoi(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) steps = std::atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = static_cast<uint64_t>(std::stoull(argv[++i]));
        else if (a == "--noise-scale-ca" && i + 1 < argc) noise_ca = std::stof(argv[++i]);
        else if (a == "--noise-scale-frame" && i + 1 < argc) noise_frame = std::stof(argv[++i]);
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--out-pdb" && i + 1 < argc) out_pdb = argv[++i];
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
        else if (a == "--cuda-graph") use_graph = true;
        else if (a == "--no-cuda-graph") use_graph = false;
        else throw std::runtime_error("Unknown design flag: " + a);
    }
    if (weights_path.empty() || contig.empty()) {
        throw std::runtime_error("design requires --weights and --contig");
    }

    RFdiff1Engine eng;
    eng.load_weights(weights_path, fast_mode);
    ParsedPdb parsed;
    if (!pdb_path.empty()) parsed = parse_pdb_file_general(pdb_path);

    if (!out_dir.empty()) std::filesystem::create_directories(out_dir);

    ReverseDiffuserParams dparams{};
    dparams.T = steps;
    dparams.noise_scale_ca = noise_ca;
    dparams.noise_scale_frame = noise_frame;

    for (int d = 0; d < num_designs; ++d) {
        uint64_t dseed = seed + static_cast<uint64_t>(d) * 7919ULL;
        auto init = build_rfdiff1_init(contig, parsed.empty() ? nullptr : &parsed,
                                       hotspots, dparams, dseed, length_spec, inpaint_seq, inpaint_str);
        auto t0 = std::chrono::high_resolution_clock::now();
        auto traj = eng.sample_trajectory(
            init.xyz_init_bb.data(), init.seq_T_onehot.data(),
            init.cmap.rf.data(), init.cmap.inpaint_str.data(),
            init.hotspots.data(), init.cmap.L, dparams, dseed, use_graph);
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::string pdb_text = format_rfdiff1_pdb(
            traj.final_bb.data(), init.seq_T_onehot.data(), init.cmap, traj.plddt.data());
        std::string dst;
        if (!out_pdb.empty() && num_designs == 1) {
            dst = out_pdb;
        } else if (!out_dir.empty()) {
            dst = out_dir + "/design_" + std::to_string(d) + ".pdb";
        }
        if (!dst.empty()) {
            std::ofstream of(dst);
            if (!of || !(of << pdb_text)) throw std::runtime_error("Failed to write " + dst);
        }
        printf("[vprot-rfdiff1] design %d: L=%d contig='%s' mean_pLDDT=%.4f elapsed=%.1f ms%s\n",
               d, init.cmap.L, init.cmap.sampled_mask_str.c_str(), traj.mean_plddt, ms,
               dst.empty() ? "" : (" -> " + dst).c_str());
    }
    return 0;
}

int run_bench(int argc, char** argv) {
    std::string weights_path;
    int L = 100, steps = 50;
    bool fast_mode = true, use_graph = true;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
        else if (a == "--L" && i + 1 < argc) L = std::atoi(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) steps = std::atoi(argv[++i]);
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
        else if (a == "--cuda-graph") use_graph = true;
        else if (a == "--no-cuda-graph") use_graph = false;
        else throw std::runtime_error("Unknown bench flag: " + a);
    }
    if (weights_path.empty() || L <= 0) throw std::runtime_error("bench requires --weights and --L");

    RFdiff1Engine eng;
    eng.load_weights(weights_path, fast_mode);
    ReverseDiffuserParams dparams{};
    dparams.T = steps;
    std::string contig = std::to_string(L) + "-" + std::to_string(L);
    auto init = build_rfdiff1_init(contig, nullptr, "", dparams, 42);

    // Warmup 1 step
    ReverseDiffuserParams warm_p = dparams;
    warm_p.T = 2;
    (void)eng.sample_trajectory(init.xyz_init_bb.data(), init.seq_T_onehot.data(),
                                init.cmap.rf.data(), init.cmap.inpaint_str.data(),
                                init.hotspots.data(), L, warm_p, 42, use_graph);
    CUDA_CHECK(cudaDeviceSynchronize());

    auto t0 = std::chrono::high_resolution_clock::now();
    auto res = eng.sample_trajectory(init.xyz_init_bb.data(), init.seq_T_onehot.data(),
                                     init.cmap.rf.data(), init.cmap.inpaint_str.data(),
                                     init.hotspots.data(), L, dparams, 42, use_graph);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    printf("[vprot-rfdiff1] bench (%s, L=%d, steps=%d, cuda_graph=%s): %.1f ms total (%.2f ms/step), mean_pLDDT=%.4f\n",
           fast_mode ? "bf16-fast" : "fp32-exact", L, steps, use_graph ? "ON" : "OFF",
           ms, ms / steps, res.mean_plddt);
    return 0;
}

int run_serve(int argc, char** argv) {
    std::string weights_path;
    std::string model_name = "vprot-rfdiff1";
    bool fast_mode = true;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
        else if (a == "--model-name" && i + 1 < argc) model_name = argv[++i];
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
        else throw std::runtime_error("Unknown serve flag: " + a);
    }
    if (weights_path.empty()) {
        throw std::runtime_error("vprot-rfdiff1 serve requires --weights <path.cudw>");
    }

    RFdiff1Engine eng;
    eng.load_weights(weights_path, fast_mode);
    auto vs = eng.vmm_stats();
    std::ostringstream extra;
    extra << "\"precision\":" << json_escape(fast_mode ? "fast" : "exact")
          << ",\"d_t1d\":" << eng.config().d_t1d
          << ",\"d_t2d\":" << eng.config().d_t2d;
    emit_ready_banner(model_name, vs.vmm_active, vs.physical_mapped_bytes / (1024.0 * 1024.0), extra.str());

    std::string line;
    bool overflow = false;
    uint64_t req_count = 0;
    while (read_json_line(std::cin, line, overflow)) {
        if (overflow) {
            emit_error_reply("", "Request line exceeds 64 MiB limit");
            continue;
        }
        if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
        std::string req_id;
        try {
            JsonValue req = parse_json(line);
            req_id = req.get_id_string("id");
            std::string op = req.get_string("op", "");

            if (op == "quit" || op == "shutdown") {
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id) << ",\"ok\":true,\"event\":\"bye\"}";
                emit_json_line(oss.str());
                break;
            }
            if (op == "ping") {
                double used_mb = 0, free_mb = 0, total_mb = 0;
                query_vram_mb(used_mb, free_mb, total_mb);
                auto g = eng.graph_stats();
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"model\":" << json_escape(model_name)
                    << ",\"precision\":" << json_escape(eng.fast_mode() ? "fast" : "exact")
                    << ",\"d_t1d\":" << eng.config().d_t1d
                    << ",\"d_t2d\":" << eng.config().d_t2d
                    << ",\"requests\":" << req_count
                    << ",\"graph_hits\":" << g.hits
                    << ",\"vram_used_mb\":" << fmt_double(used_mb, 2)
                    << ",\"vram_free_mb\":" << fmt_double(free_mb, 2) << "}";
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
                auto t0 = std::chrono::high_resolution_clock::now();
                std::string contig = req.get_string("contig", "");
                std::string pdb_text = req.get_string("pdb", "");
                std::string pdb_path = req.get_string("pdb_path", "");
                std::string inpaint_seq = req.get_string("inpaint_seq", "");
                std::string inpaint_str = req.get_string("inpaint_str", "");
                std::string length_spec = req.get_string("length", "");
                std::string out_dir = req.get_string("out_dir", "");
                int num_designs = req.get_int("num_designs", 1);
                int steps = req.get_int("steps", 50);
                uint64_t seed = static_cast<uint64_t>(req.get_int64("seed", 42));
                float noise_ca = static_cast<float>(req.get_double("noise_scale_ca", 1.0));
                float noise_frame = static_cast<float>(req.get_double("noise_scale_frame", 1.0));
                bool use_graph = req.get_bool("use_cuda_graph", true);
                bool return_pdb = req.get_bool("return_pdb", out_dir.empty());

                // Hotspots may be a string ("A30,A33") or a JSON array of strings (["A30","A33"])
                std::string hotspots;
                if (req.has("hotspots") && !req.at("hotspots").is_null()) {
                    const auto& hv = req.at("hotspots");
                    if (hv.is_string()) {
                        hotspots = hv.str;
                    } else if (hv.is_array()) {
                        for (size_t k = 0; k < hv.arr.size(); ++k) {
                            if (!hv.arr[k].is_string()) {
                                throw std::runtime_error("hotspots array elements must be strings");
                            }
                            if (k > 0) hotspots += ",";
                            hotspots += hv.arr[k].str;
                        }
                    } else {
                        throw std::runtime_error("hotspots must be a string or array of strings");
                    }
                }

                if (contig.empty()) throw std::runtime_error("rfdiff1 design requires 'contig'");
                if (num_designs < 1 || num_designs > 128) throw std::runtime_error("num_designs must be in [1, 128]");
                if (steps < 2 || steps > 200) throw std::runtime_error("steps must be in [2, 200]");

                ParsedPdb parsed;
                if (!pdb_text.empty()) parsed = parse_pdb_lines_general(split_lines(pdb_text));
                else if (!pdb_path.empty()) parsed = parse_pdb_file_general(pdb_path);

                if (!out_dir.empty()) std::filesystem::create_directories(out_dir);

                ReverseDiffuserParams dparams{};
                dparams.T = steps;
                dparams.noise_scale_ca = noise_ca;
                dparams.noise_scale_frame = noise_frame;

                std::ostringstream designs_json;
                designs_json << "[";
                int last_L = 0;
                for (int d = 0; d < num_designs; ++d) {
                    uint64_t dseed = seed + static_cast<uint64_t>(d) * 7919ULL;
                    auto init = build_rfdiff1_init(contig, parsed.empty() ? nullptr : &parsed,
                                                   hotspots, dparams, dseed, length_spec, inpaint_seq, inpaint_str);
                    if (init.cmap.L <= 0 || init.cmap.L > 2048) {
                        throw std::runtime_error("rfdiff1 design length L must be in [1, 2048]");
                    }
                    last_L = init.cmap.L;
                    auto traj = eng.sample_trajectory(
                        init.xyz_init_bb.data(), init.seq_T_onehot.data(),
                        init.cmap.rf.data(), init.cmap.inpaint_str.data(),
                        init.hotspots.data(), init.cmap.L, dparams, dseed, use_graph);

                    std::string out_pdb_text = format_rfdiff1_pdb(
                        traj.final_bb.data(), init.seq_T_onehot.data(), init.cmap, traj.plddt.data());
                    std::string out_path;
                    if (!out_dir.empty()) {
                        out_path = out_dir + "/design_" + std::to_string(d) + ".pdb";
                        std::ofstream of(out_path);
                        if (!of || !(of << out_pdb_text)) {
                            throw std::runtime_error("Cannot write design PDB: " + out_path);
                        }
                    }

                    if (d > 0) designs_json << ",";
                    designs_json << "{\"index\":" << d
                                 << ",\"L\":" << init.cmap.L
                                 << ",\"mean_plddt\":" << fmt_double(traj.mean_plddt, 5)
                                 << ",\"contig_sampled\":" << json_escape(init.cmap.sampled_mask_str);
                    if (!out_path.empty()) designs_json << ",\"out_pdb\":" << json_escape(out_path);
                    if (return_pdb) designs_json << ",\"pdb\":" << json_escape(out_pdb_text);
                    designs_json << "}";
                }
                designs_json << "]";

                auto t1 = std::chrono::high_resolution_clock::now();
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                auto g = eng.graph_stats();

                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"model\":" << json_escape(model_name)
                    << ",\"L\":" << last_L
                    << ",\"num_designs\":" << num_designs
                    << ",\"elapsed_ms\":" << fmt_double(ms, 2)
                    << ",\"graph_hits\":" << g.hits
                    << ",\"designs\":" << designs_json.str() << "}";
                ++req_count;
                emit_json_line(oss.str());
                continue;
            }
            emit_error_reply(req_id, "Unknown op for rfdiff1 daemon: " + op);
        } catch (const std::exception& e) {
            emit_error_reply(req_id, e.what());
        }
    }
    return 0;
}

int run_contig_test(int argc, char** argv) {
    // Pure CPU test hook for contig parsing without GPU init
    std::string contig, pdb_path, hotspots, inpaint_seq, length_spec;
    uint64_t seed = 42;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--contig" && i + 1 < argc) contig = argv[++i];
        else if (a == "--pdb" && i + 1 < argc) pdb_path = argv[++i];
        else if (a == "--hotspots" && i + 1 < argc) hotspots = argv[++i];
        else if (a == "--inpaint-seq" && i + 1 < argc) inpaint_seq = argv[++i];
        else if (a == "--length" && i + 1 < argc) length_spec = argv[++i];
        else if (a == "--seed" && i + 1 < argc) seed = static_cast<uint64_t>(std::stoull(argv[++i]));
    }
    ParsedPdb parsed;
    if (!pdb_path.empty()) parsed = parse_pdb_file_general(pdb_path);
    auto cmap = build_contig_map(contig, parsed.empty() ? nullptr : &parsed, seed, length_spec, inpaint_seq);
    auto hs = build_hotspot_mask(cmap, hotspots);
    int n_fixed = 0, n_hs = 0;
    for (auto v : cmap.inpaint_str) n_fixed += v;
    for (auto v : hs) if (v > 0.5f) ++n_hs;
    printf("{\"L\":%d,\"binderlen\":%d,\"fixed\":%d,\"hotspots\":%d,\"sampled\":\"%s\",\"rf_first\":%d,\"rf_last\":%d}\n",
           cmap.L, cmap.binderlen, n_fixed, n_hs, cmap.sampled_mask_str.c_str(),
           cmap.rf.empty() ? -1 : cmap.rf.front(),
           cmap.rf.empty() ? -1 : cmap.rf.back());
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string cmd = (argc >= 2) ? argv[1] : "";
        if (cmd == "design") return run_design_cli(argc, argv);
        if (cmd == "verify") return run_verify(argc, argv);
        if (cmd == "bench") return run_bench(argc, argv);
        if (cmd == "serve" || cmd == "--serve") return run_serve(argc, argv);
        if (cmd == "contig-test") return run_contig_test(argc, argv);
        fprintf(stderr,
                "vprot-rfdiff1: Native zero-DGL CUDA general RFdiffusion v1 engine\n"
                "Subcommands:\n"
                "  design       Generate unconditional, binder, or motif-scaffolded backbones\n"
                "  verify       Single-step & self-cond oracle parity dump\n"
                "  bench        Multi-step denoising latency benchmark\n"
                "  serve        Resident JSON-over-stdio daemon\n"
                "  contig-test  CPU-only contigmap parser test\n");
        return (cmd == "-h" || cmd == "--help") ? 0 : 1;
    } catch (const std::exception& e) {
        fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
}
