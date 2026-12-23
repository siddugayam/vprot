#include <sys/stat.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "rfd3_metal.hpp"
#include "rfd3_types.hpp"
#include "serve_ipc.hpp"

using namespace vprot::rfd3;
using namespace vprot::serve;

namespace {

void ensure_dir(const std::string& path) {
    if (path.empty()) return;
    std::string cur;
    for (size_t i = 0; i < path.size(); ++i) {
        cur.push_back(path[i]);
        if (path[i] == '/' && cur.size() > 1) {
            ::mkdir(cur.c_str(), 0755);
        }
    }
    ::mkdir(cur.c_str(), 0755);
}

std::vector<std::pair<char, int>> parse_hotspots_str(const std::string& s) {
    std::vector<std::pair<char, int>> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        size_t a = item.find_first_not_of(" \t\r\n");
        if (a == std::string::npos) continue;
        size_t b = item.find_last_not_of(" \t\r\n");
        item = item.substr(a, b - a + 1);
        if (item.size() >= 2 && std::isalpha(static_cast<unsigned char>(item[0]))) {
            out.emplace_back(item[0], std::stoi(item.substr(1)));
        }
    }
    return out;
}

void print_usage() {
    std::cerr
        << "Usage:\n"
        << "  vprot-rfd3 design --weights <cudw> [--contig <str>] [--input-pdb <pdb>] [--hotspots A10,A12]\n"
        << "                    [--fixture-dir <dir>] [--out-dir <dir>] [--n-designs 1] [--steps 100]\n"
        << "                    [--seed 42] [--symmetry C3] [--cfg-scale 1.0] [--n-recycle 2]\n"
        << "                    [--fast | --exact] [--no-graph]\n"
        << "  vprot-rfd3 verify --weights <cudw> --fixture-dir <dir> --out-dir <dir>\n"
        << "                    [--mode init|step|rollout|all] [--fast | --exact] [--no-graph]\n"
        << "  vprot-rfd3 bench  --weights <cudw> [--length 100] [--steps 100] [--n-designs 1]\n"
        << "                    [--fast | --exact] [--no-graph]\n"
        << "  vprot-rfd3 serve  --weights <cudw> [--fast | --exact] [--no-graph] [--model-name vprot-rfd3]\n";
}

int cmd_verify(const std::string& weights_path,
               const std::string& fixture_dir,
               const std::string& out_dir,
               const std::string& mode,
               const Rfd3RuntimeConfig& rcfg) {
    ensure_dir(out_dir);
    Rfd3Engine engine(rcfg);
    engine.load_weights(weights_path);

    Rfd3Features feat = load_features_from_fixture_dir(fixture_dir);
    std::string meta_txt = detail::read_text_file(fixture_dir + "/meta.json");
    JsonValue meta = parse_json(meta_txt);
    bool use_cfg = meta.get_bool("use_cfg", false);

    Rfd3InitOutputsHost init_out;
    engine.prepare_design(feat, use_cfg, &init_out);

    if (mode == "init" || mode == "all") {
        detail::write_raw_bin(out_dir + "/init_S_I.bin", init_out.S_I.data(), init_out.S_I.size());
        detail::write_raw_bin(out_dir + "/init_Z_II.bin", init_out.Z_II.data(), init_out.Z_II.size());
        detail::write_raw_bin(out_dir + "/init_Q_L_init.bin", init_out.Q_L_init.data(), init_out.Q_L_init.size());
        detail::write_raw_bin(out_dir + "/init_C_L.bin", init_out.C_L.data(), init_out.C_L.size());
        detail::write_raw_bin(out_dir + "/init_P_LL.bin", init_out.P_LL.data(), init_out.P_LL.size());
    }

    if (mode == "step" || mode == "all") {
        int B = meta.get_int("B", 1);
        int n_recycle = meta.get_int("n_recycle", 2);
        std::vector<float> step_ts;
        if (meta.has("step_ts") && meta.at("step_ts").is_array()) {
            for (const auto& v : meta.at("step_ts").arr) {
                step_ts.push_back(static_cast<float>(v.num));
            }
        } else {
            step_ts.push_back(static_cast<float>(meta.get_double("t", 16.0)));
        }
        std::vector<float> x_noisy = detail::read_raw_bin<float>(
            fixture_dir + "/step_X_noisy.bin", static_cast<size_t>(B) * feat.L * 3);

        for (size_t ti = 0; ti < step_ts.size(); ++ti) {
            auto t0 = std::chrono::steady_clock::now();
            Rfd3StepOutputsHost sout = engine.run_single_step(x_noisy.data(), B, step_ts[ti], n_recycle, false);
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::string suf = (step_ts.size() == 1) ? "" : ("_" + std::to_string(ti));
            detail::write_raw_bin(out_dir + "/step_X_out" + suf + ".bin", sout.X_L.data(), sout.X_L.size());
            detail::write_raw_bin(out_dir + "/step_seq_logits" + suf + ".bin", sout.sequence_logits.data(), sout.sequence_logits.size());
            detail::write_raw_bin(out_dir + "/step_seq_indices" + suf + ".bin", sout.sequence_indices.data(), sout.sequence_indices.size());
            std::cerr << "[vprot-rfd3 verify] step" << suf << " t=" << step_ts[ti]
                      << " B=" << B << " I=" << feat.I << " L=" << feat.L
                      << " elapsed_ms=" << ms << "\n";
        }
    }

    if (mode == "rollout" || mode == "all") {
        std::vector<float> sched;
        if (detail::try_read_raw_bin<float>(fixture_dir + "/rollout_schedule.bin", sched) && sched.size() >= 2) {
            int B = meta.get_int("B", 1);
            int n_steps = static_cast<int>(sched.size()) - 1;
            std::vector<float> init_eps = detail::read_raw_bin<float>(
                fixture_dir + "/rollout_init_eps.bin", static_cast<size_t>(B) * feat.L * 3);
            std::vector<float> step_eps = detail::read_raw_bin<float>(
                fixture_dir + "/rollout_step_eps.bin", static_cast<size_t>(n_steps) * B * feat.L * 3);

            Rfd3SamplerConfig scfg;
            scfg.n_designs = B;
            scfg.num_timesteps = static_cast<int>(sched.size());
            scfg.n_recycle = meta.get_int("n_recycle", 2);
            scfg.gamma_0 = static_cast<float>(meta.get_double("gamma_0", 0.8));
            scfg.gamma_min = static_cast<float>(meta.get_double("gamma_min", 1.0));
            scfg.noise_scale = static_cast<float>(meta.get_double("noise_scale", 1.003));
            scfg.step_scale = static_cast<float>(meta.get_double("step_scale", 1.5));
            scfg.use_cfg = use_cfg;
            scfg.cfg_scale = static_cast<float>(meta.get_double("cfg_scale", 1.5));
            scfg.use_symmetry = feat.symmetry.active;
            scfg.sym_step_frac = static_cast<float>(meta.get_double("sym_step_frac", 0.9));

            Rfd3DesignResult dres = engine.run_design(feat, scfg, init_eps.data(), step_eps.data(), &sched);
            detail::write_raw_bin(out_dir + "/rollout_X_out.bin", dres.X_L.data(), dres.X_L.size());
            detail::write_raw_bin(out_dir + "/rollout_seq_logits.bin", dres.sequence_logits.data(), dres.sequence_logits.size());
            detail::write_raw_bin(out_dir + "/rollout_seq_indices.bin", dres.sequence_indices.data(), dres.sequence_indices.size());
            std::cerr << "[vprot-rfd3 verify] rollout steps=" << n_steps
                      << " elapsed_ms=" << dres.elapsed_ms << "\n";
        }
    }

    return 0;
}

int cmd_serve(const std::string& weights_path,
              const std::string& model_name,
              const Rfd3RuntimeConfig& rcfg) {
    Rfd3Engine engine(rcfg);
    engine.load_weights(weights_path);

    std::string extra = std::string("\"precision\":") + json_escape(rcfg.exact_fp32 ? "exact" : "fast") +
                        ",\"backend\":\"metal\",\"graphs\":" + (rcfg.use_cuda_graphs ? "true" : "false");
    emit_ready_banner(model_name, engine.vmm_active(), engine.vmm_mapped_mb(), extra);

    std::string line;
    bool overflow = false;
    while (read_json_line(std::cin, line, overflow)) {
        if (overflow) {
            emit_error_reply("", "Request line exceeds 64 MiB limit");
            continue;
        }
        size_t first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) continue;

        std::string req_id;
        try {
            JsonValue req = parse_json(line);
            req_id = req.get_id_string("id");
            std::string op = req.get_string("op", "");

            if (op == "ping") {
                double used_mb = 0, free_mb = 0, total_mb = 0;
                query_vram_mb(used_mb, free_mb, total_mb);
                auto gs = engine.graph_stats();
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"model\":" << json_escape(model_name)
                    << ",\"vmm_active\":" << (engine.vmm_active() ? "true" : "false")
                    << ",\"vmm_mapped_mb\":" << fmt_double(engine.vmm_mapped_mb(), 2)
                    << ",\"vram_used_mb\":" << fmt_double(used_mb, 2)
                    << ",\"vram_free_mb\":" << fmt_double(free_mb, 2)
                    << ",\"graph_entries\":" << gs.entries
                    << ",\"graph_hits\":" << gs.hits << "}";
                emit_json_line(oss.str());
            } else if (op == "trim") {
                size_t reclaimed = engine.trim();
                double used_mb = 0, free_mb = 0, total_mb = 0;
                query_vram_mb(used_mb, free_mb, total_mb);
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"reclaimed_mb\":" << fmt_double(static_cast<double>(reclaimed) / (1024.0 * 1024.0), 2)
                    << ",\"vmm_mapped_mb\":" << fmt_double(engine.vmm_mapped_mb(), 2)
                    << ",\"vram_used_mb\":" << fmt_double(used_mb, 2)
                    << ",\"vram_free_mb\":" << fmt_double(free_mb, 2) << "}";
                emit_json_line(oss.str());
            } else if (op == "quit") {
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id) << ",\"ok\":true,\"event\":\"bye\"}";
                emit_json_line(oss.str());
                break;
            } else if (op == "design") {
                std::string fixture_dir = req.get_string("fixture_dir", "");
                Rfd3Features feat;
                Rfd3SamplerConfig scfg;
                scfg.n_designs = std::max(1, req.get_int("n_designs", 1));
                scfg.num_timesteps = std::max(2, req.get_int("steps", 100));
                scfg.seed = static_cast<uint64_t>(req.get_int64("seed", 42));
                scfg.n_recycle = std::max(1, req.get_int("n_recycle", 2));
                scfg.cfg_scale = static_cast<float>(req.get_double("cfg_scale", 1.0));
                scfg.use_cfg = req.get_bool("use_cfg", std::fabs(scfg.cfg_scale - 1.0f) > 1e-6f);

                if (!fixture_dir.empty()) {
                    feat = load_features_from_fixture_dir(fixture_dir);
                    scfg.use_symmetry = feat.symmetry.active;
                } else {
                    Rfd3DesignSpec dspec;
                    dspec.contig = req.get_string("contig", "");
                    dspec.input_pdb = req.get_string("input_pdb", "");
                    dspec.symmetry = req.get_string("symmetry", "");
                    if (req.has("spec_json")) {
                        const auto& sj = req.at("spec_json");
                        JsonValue parsed_spec;
                        if (sj.is_string() && !sj.str.empty()) {
                            parsed_spec = parse_json(sj.str);
                        } else if (sj.is_object()) {
                            parsed_spec = sj;
                        }
                        if (parsed_spec.is_object()) {
                            if (dspec.contig.empty()) dspec.contig = parsed_spec.get_string("contig", "");
                            if (dspec.input_pdb.empty()) dspec.input_pdb = parsed_spec.get_string("input", "");
                            if (dspec.symmetry.empty() && parsed_spec.has("symmetry")) {
                                const auto& symv = parsed_spec.at("symmetry");
                                if (symv.is_string()) dspec.symmetry = symv.str;
                                else if (symv.is_object()) dspec.symmetry = symv.get_string("id", "");
                            }
                        }
                    }
                    if (req.has("hotspots")) {
                        const auto& hsv = req.at("hotspots");
                        if (hsv.is_string()) {
                            dspec.hotspots = parse_hotspots_str(hsv.str);
                        } else if (hsv.is_array()) {
                            for (const auto& el : hsv.arr) {
                                if (el.is_string() && el.str.size() >= 2) {
                                    dspec.hotspots.emplace_back(el.str[0], std::stoi(el.str.substr(1)));
                                }
                            }
                        }
                    }
                    if (dspec.contig.empty()) {
                        int len = req.get_int("length", 64);
                        dspec.contig = std::to_string(len);
                    }
                    feat = build_features_from_spec(dspec);
                    scfg.use_symmetry = !dspec.symmetry.empty();
                }

                Rfd3DesignResult dres = engine.run_design(feat, scfg);

                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"model\":" << json_escape(model_name)
                    << ",\"n_designs\":" << dres.n_designs
                    << ",\"n_tokens\":" << dres.I
                    << ",\"n_atoms\":" << dres.L
                    << ",\"pdbs\":[";
                for (size_t i = 0; i < dres.pdbs.size(); ++i) {
                    if (i) oss << ",";
                    oss << json_escape(dres.pdbs[i]);
                }
                oss << "],\"cifs\":[";
                for (size_t i = 0; i < dres.cifs.size(); ++i) {
                    if (i) oss << ",";
                    oss << json_escape(dres.cifs[i]);
                }
                oss << "],\"sequences\":[";
                for (size_t i = 0; i < dres.sequences.size(); ++i) {
                    if (i) oss << ",";
                    oss << json_escape(dres.sequences[i]);
                }
                oss << "],\"metrics\":[";
                for (size_t i = 0; i < dres.metrics.size(); ++i) {
                    if (i) oss << ",";
                    const auto& m = dres.metrics[i];
                    oss << "{\"design\":" << m.design_idx
                        << ",\"n_tokens\":" << m.n_tokens
                        << ",\"n_atoms\":" << m.n_atoms
                        << ",\"mean_seq_entropy\":" << fmt_double(m.mean_seq_entropy, 4)
                        << ",\"ca_rg\":" << fmt_double(m.ca_rg, 3)
                        << ",\"clashes\":" << m.clashes << "}";
                }
                oss << "],\"elapsed_ms\":" << fmt_double(dres.elapsed_ms, 2) << "}";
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

    std::string subcmd = argv[1];
    int arg_start = 2;
    if (subcmd == "--serve") {
        subcmd = "serve";
    } else if (subcmd == "-h" || subcmd == "--help") {
        print_usage();
        return 0;
    }

    std::string weights_path;
    std::string fixture_dir;
    std::string out_dir = ".";
    std::string input_pdb;
    std::string contig = "64";
    std::string hotspots_str;
    std::string symmetry;
    std::string verify_mode = "all";
    std::string model_name = "vprot-rfd3";
    int n_designs = 1;
    int steps = 100;
    int n_recycle = 2;
    int bench_len = 100;
    uint64_t seed = 42;
    float cfg_scale = 1.0f;
    Rfd3RuntimeConfig rcfg;

    for (int i = arg_start; i < argc; ++i) {
        std::string a = argv[i];
        auto next_val = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + flag);
            return argv[++i];
        };
        if (a == "--weights") weights_path = next_val(a);
        else if (a == "--fixture-dir") fixture_dir = next_val(a);
        else if (a == "--out-dir") out_dir = next_val(a);
        else if (a == "--input-pdb") input_pdb = next_val(a);
        else if (a == "--contig") contig = next_val(a);
        else if (a == "--hotspots") hotspots_str = next_val(a);
        else if (a == "--symmetry") symmetry = next_val(a);
        else if (a == "--mode") verify_mode = next_val(a);
        else if (a == "--model-name") model_name = next_val(a);
        else if (a == "--n-designs") n_designs = std::stoi(next_val(a));
        else if (a == "--steps") steps = std::stoi(next_val(a));
        else if (a == "--n-recycle") n_recycle = std::stoi(next_val(a));
        else if (a == "--length") bench_len = std::stoi(next_val(a));
        else if (a == "--seed") seed = std::stoull(next_val(a));
        else if (a == "--cfg-scale") cfg_scale = std::stof(next_val(a));
        else if (a == "--exact") rcfg.exact_fp32 = true;
        else if (a == "--fast") rcfg.exact_fp32 = false;
        else if (a == "--no-graph") rcfg.use_cuda_graphs = false;
        else if (a == "--serve") subcmd = "serve";
        else if (a == "-h" || a == "--help") { print_usage(); return 0; }
        else {
            std::cerr << "Unknown argument: " << a << "\n";
            return 1;
        }
    }

    if (weights_path.empty()) {
        std::cerr << "Error: --weights <path.cudw> is required\n";
        return 1;
    }

    try {
        if (subcmd == "verify") {
            if (fixture_dir.empty()) {
                std::cerr << "Error: --fixture-dir is required for verify\n";
                return 1;
            }
            return cmd_verify(weights_path, fixture_dir, out_dir, verify_mode, rcfg);
        } else if (subcmd == "serve") {
            return cmd_serve(weights_path, model_name, rcfg);
        } else if (subcmd == "design" || subcmd == "bench") {
            Rfd3Engine engine(rcfg);
            engine.load_weights(weights_path);

            Rfd3Features feat;
            Rfd3SamplerConfig scfg;
            scfg.n_designs = std::max(1, n_designs);
            scfg.num_timesteps = std::max(2, steps);
            scfg.n_recycle = std::max(1, n_recycle);
            scfg.seed = seed;
            scfg.cfg_scale = cfg_scale;
            scfg.use_cfg = std::fabs(cfg_scale - 1.0f) > 1e-6f;

            if (subcmd == "bench") {
                Rfd3DesignSpec dspec;
                dspec.contig = std::to_string(bench_len);
                feat = build_features_from_spec(dspec);
            } else if (!fixture_dir.empty()) {
                feat = load_features_from_fixture_dir(fixture_dir);
                scfg.use_symmetry = feat.symmetry.active;
            } else {
                Rfd3DesignSpec dspec;
                dspec.contig = contig;
                dspec.input_pdb = input_pdb;
                dspec.symmetry = symmetry;
                dspec.hotspots = parse_hotspots_str(hotspots_str);
                feat = build_features_from_spec(dspec);
                scfg.use_symmetry = !symmetry.empty();
            }

            Rfd3DesignResult dres = engine.run_design(feat, scfg);
            if (subcmd == "design") {
                ensure_dir(out_dir);
                for (int b = 0; b < dres.n_designs; ++b) {
                    std::ofstream fp(out_dir + "/design_" + std::to_string(b) + ".pdb");
                    fp << dres.pdbs[b];
                    std::ofstream fc(out_dir + "/design_" + std::to_string(b) + ".cif");
                    fc << dres.cifs[b];
                }
            }
            auto gs = engine.graph_stats();
            std::cout << "[vprot-rfd3 " << subcmd << "] mode=" << (rcfg.exact_fp32 ? "exact" : "fast")
                      << " backend=metal"
                      << " B=" << dres.n_designs << " I=" << dres.I << " L=" << dres.L
                      << " steps=" << scfg.num_timesteps
                      << " elapsed_ms=" << fmt_double(dres.elapsed_ms, 2)
                      << " vmm_mb=" << fmt_double(engine.vmm_mapped_mb(), 2)
                      << " graph_hits=" << gs.hits << "\n";
            if (!dres.metrics.empty()) {
                const auto& m = dres.metrics[0];
                std::cout << "  design_0: ca_rg=" << fmt_double(m.ca_rg, 2)
                          << " clashes=" << m.clashes
                          << " seq_ent=" << fmt_double(m.mean_seq_entropy, 3)
                          << " seq=" << dres.sequences[0].substr(0, 40)
                          << (dres.sequences[0].size() > 40 ? "..." : "") << "\n";
            }
            return 0;
        } else {
            std::cerr << "Unknown subcommand: " << subcmd << "\n";
            print_usage();
            return 1;
        }
    } catch (const std::exception& e) {
        std::cerr << "Fatal error: " << e.what() << "\n";
        return 1;
    }
}
