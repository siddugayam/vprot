#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "ef2inv_engine.cuh"
#include "serve_ipc.hpp"

using namespace vprot::ef2inv;

namespace {

std::string require_arg(int& i, int argc, char** argv, const std::string& flag) {
    if (i + 1 >= argc) throw std::runtime_error("Missing value for " + flag);
    return std::string(argv[++i]);
}

template <typename T>
std::vector<T> read_bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open binary file: " + path);
    size_t nbytes = static_cast<size_t>(f.tellg());
    f.seekg(0, std::ios::beg);
    std::vector<T> out(nbytes / sizeof(T));
    if (nbytes > 0) f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(nbytes));
    return out;
}

template <typename T>
void write_bin(const std::string& path, const std::vector<T>& v) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot write binary file: " + path);
    if (!v.empty()) f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(T)));
}

std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(item);
    }
    return out;
}

void apply_normalized_sgd_step_cli(
    std::vector<float>& logits,
    const std::vector<float>& g_struct,
    const std::vector<float>& g_plm,
    const std::vector<float>& grad_mask,
    int L_b, float plm_weight, float lr, float temperature) {
    auto normalize_grad = [&](const std::vector<float>& g) -> std::vector<float> {
        std::vector<float> out(static_cast<size_t>(L_b) * 20, 0.0f);
        double norm_sq = 0.0;
        int eff_L = 0;
        for (int i = 0; i < L_b; ++i) {
            double row_sq = 0.0;
            for (int a = 0; a < 20; ++a) {
                size_t k = static_cast<size_t>(i) * 20 + a;
                float mg = g[k] * grad_mask[k];
                out[k] = mg;
                row_sq += static_cast<double>(mg) * mg;
            }
            if (row_sq > 0.0) ++eff_L;
            norm_sq += row_sq;
        }
        double scale = std::sqrt(static_cast<double>(eff_L)) / (std::sqrt(norm_sq) + 1e-7);
        for (size_t k = 0; k < out.size(); ++k) {
            out[k] = static_cast<float>(out[k] * scale) * grad_mask[k];
        }
        return out;
    };
    auto ns = normalize_grad(g_struct);
    auto np = normalize_grad(g_plm);
    float step_lr = lr * temperature;
    for (size_t k = 0; k < logits.size(); ++k) {
        logits[k] -= step_lr * (ns[k] + plm_weight * np[k]);
    }
}

void print_help() {
    std::printf(
        "vprot-ef2inv — Native Apple Silicon Metal Differentiable ESMFold2 Binder Hallucination Engine\n"
        "Subcommands:\n"
        "  design    --esmc <esmc.cudw> --ef2 <ef2.cudw> [--ef2-alt <ef2_alt.cudw>]\n"
        "            --target <seq|pd-l1|cd45|ctla4|egfr|pdgfr> [--hotspots Y39,M98]\n"
        "            [--prompt minibinder|trastuzumab_framework_vhvl|...] [--binder-seq <###/AA>]\n"
        "            [--binder-len 80] [--steps 150] [--loops 1] [--lr 0.1] [--temp-min 0.01]\n"
        "            [--plm-weight 0.15] [--lm-passes 4] [--lm-dropout 0.5] [--seed 0]\n"
        "            [--compat-drop-rope-grad] [--cf-ef2 <bin>] [--out-dir out] [--fast | --exact]\n"
        "  verify    --esmc <esmc.cudw> --ef2 <ef2.cudw> --fixture <dir> --out <dir>\n"
        "            [--compat-drop-rope-grad] [--fast | --exact]\n"
        "  gradcheck --esmc <esmc.cudw> --ef2 <ef2.cudw> --fixture <dir>\n"
        "            [--probes 12] [--eps 1e-3] [--exact]\n"
        "  bench     --esmc <esmc.cudw> --ef2 <ef2.cudw> [--target pd-l1] [--binder-len 60]\n"
        "            [--steps 10] [--lm-passes 4] [--fast | --exact]\n"
        "  serve     --esmc <esmc.cudw> --ef2 <ef2.cudw> [--ef2-alt <ef2_alt.cudw>]\n"
        "            [--cf-ef2 <bin>] [--fast | --exact]\n"
        "  selftest  Run synthetic zero-weight forward+backward finite-difference self-test\n");
}

int run_design_cli(int argc, char** argv) {
    std::string esmc_path, ef2_path, ef2_alt_path;
    Ef2InvDesignParams p;
    p.target_sequence = "pd-l1";
    bool fast_mode = true;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--esmc") esmc_path = require_arg(i, argc, argv, a);
        else if (a == "--ef2") ef2_path = require_arg(i, argc, argv, a);
        else if (a == "--ef2-alt") ef2_alt_path = require_arg(i, argc, argv, a);
        else if (a == "--target") p.target_sequence = require_arg(i, argc, argv, a);
        else if (a == "--hotspots") p.hotspots = split_csv(require_arg(i, argc, argv, a));
        else if (a == "--prompt") p.prompt = require_arg(i, argc, argv, a);
        else if (a == "--binder-seq") p.binder_sequence = require_arg(i, argc, argv, a);
        else if (a == "--binder-len") p.binder_len = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--steps") p.steps = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--loops") p.num_loops = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--lr") p.learning_rate = std::stof(require_arg(i, argc, argv, a));
        else if (a == "--temp-min") p.temperature_min = std::stof(require_arg(i, argc, argv, a));
        else if (a == "--plm-weight") p.plm_weight = std::stof(require_arg(i, argc, argv, a));
        else if (a == "--lm-passes") p.lm_mask_passes = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--lm-dropout") p.lm_dropout = std::stof(require_arg(i, argc, argv, a));
        else if (a == "--seed") p.seed = std::stoull(require_arg(i, argc, argv, a));
        else if (a == "--compat-drop-rope-grad") p.compat_drop_rope_grad = true;
        else if (a == "--cf-ef2") p.cf_ef2_bin = require_arg(i, argc, argv, a);
        else if (a == "--out-dir") p.out_dir = require_arg(i, argc, argv, a);
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
        else throw std::runtime_error("Unknown arg: " + a);
    }
    if (esmc_path.empty() || ef2_path.empty()) throw std::runtime_error("design requires --esmc and --ef2");
    Ef2InvEngine eng;
    eng.load_weights(esmc_path, ef2_path, ef2_alt_path, fast_mode);
    auto res = eng.design(p);
    std::printf("[vprot-ef2inv] design (metal-%s): steps=%zu best_loss=%.4f iptm_proxy=%.4f elapsed=%.1fms seq=%s\n",
                fast_mode ? "fast" : "exact", res.trajectory.size(),
                res.best_loss, res.best_iptm_proxy, res.elapsed_ms, res.best_binder_sequence.c_str());
    return 0;
}

struct FixtureMeta {
    std::string target_seq;
    std::string binder_seq;
    std::string binder_prompt;
    float temperature = 0.5f;
    int n_passes = 4;
    int num_loops = 1;
    int traj_steps = 0;
    float plm_weight = 0.15f;
    float lr = 0.1f;
    float temp_min = 0.01f;
    std::vector<int> hotspots;
};

FixtureMeta read_fixture_meta(const std::string& dir) {
    std::ifstream f(dir + "/meta.txt");
    if (!f) throw std::runtime_error("Cannot open " + dir + "/meta.txt");
    FixtureMeta m;
    std::string key;
    while (f >> key) {
        if (key == "target_seq") f >> m.target_seq;
        else if (key == "binder_seq") f >> m.binder_seq;
        else if (key == "binder_prompt") f >> m.binder_prompt;
        else if (key == "temperature") f >> m.temperature;
        else if (key == "n_passes") f >> m.n_passes;
        else if (key == "num_loops") f >> m.num_loops;
        else if (key == "traj_steps") f >> m.traj_steps;
        else if (key == "plm_weight") f >> m.plm_weight;
        else if (key == "lr") f >> m.lr;
        else if (key == "temp_min") f >> m.temp_min;
        else if (key == "hotspots") {
            std::string hs;
            f >> hs;
            if (hs != "none") {
                for (const auto& s : split_csv(hs)) m.hotspots.push_back(std::stoi(s));
            }
        }
    }
    return m;
}

int run_verify_cli(int argc, char** argv) {
    std::string esmc_path, ef2_path, fixture_dir, out_dir;
    bool fast_mode = false;
    bool compat_drop_rope = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--esmc") esmc_path = require_arg(i, argc, argv, a);
        else if (a == "--ef2") ef2_path = require_arg(i, argc, argv, a);
        else if (a == "--fixture") fixture_dir = require_arg(i, argc, argv, a);
        else if (a == "--out") out_dir = require_arg(i, argc, argv, a);
        else if (a == "--compat-drop-rope-grad") compat_drop_rope = true;
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
        else throw std::runtime_error("Unknown arg: " + a);
    }
    if (esmc_path.empty() || ef2_path.empty() || fixture_dir.empty() || out_dir.empty()) {
        throw std::runtime_error("verify requires --esmc, --ef2, --fixture, --out");
    }

    auto meta = read_fixture_meta(fixture_dir);
    auto logits = read_bin<float>(fixture_dir + "/logits.f32");
    auto plm_masks = read_bin<uint8_t>(fixture_dir + "/plm_masks.u8");

    Ef2InvEngine eng;
    eng.load_weights(esmc_path, ef2_path, "", fast_mode);
    std::filesystem::create_directories(out_dir);

    Ef2InvLossWeights lw;
    Ef2InvVerifyOutput vout;
    eng.verify_step(meta.target_seq, meta.binder_seq, logits, meta.temperature,
                    meta.hotspots, plm_masks, meta.n_passes, meta.num_loops,
                    /*lm_dropout=*/0.0f, compat_drop_rope, lw, vout);

    write_bin(out_dir + "/distogram.f32", vout.distogram_logits);
    write_bin(out_dir + "/struct_grad.f32", vout.structure_grad);
    write_bin(out_dir + "/plm_grad.f32", vout.plm_grad);
    {
        std::ofstream lf(out_dir + "/losses.txt");
        lf << std::setprecision(9)
           << "intra_contact " << vout.losses.intra_contact << "\n"
           << "inter_contact " << vout.losses.inter_contact << "\n"
           << "glob " << vout.losses.glob << "\n"
           << "epitope " << vout.losses.epitope << "\n"
           << "struct_total " << vout.losses.struct_total << "\n"
           << "plm_loss " << vout.losses.plm_loss << "\n"
           << "iptm_proxy " << vout.losses.distogram_iptm_proxy << "\n";
    }

    if (meta.traj_steps > 0 && std::filesystem::exists(fixture_dir + "/traj_masks.u8")) {
        auto traj_masks = read_bin<uint8_t>(fixture_dir + "/traj_masks.u8");
        int L_b = static_cast<int>(meta.binder_seq.size());
        std::vector<float> cur_logits = logits;
        std::vector<float> gmask(static_cast<size_t>(L_b) * 20, 1.0f);
        for (int i = 0; i < L_b; ++i) {
            if (!meta.binder_prompt.empty() && meta.binder_prompt[i] != '#') {
                for (int a = 0; a < 20; ++a) gmask[i * 20 + a] = 0.0f;
            }
            gmask[i * 20 + FT_CYS_IDX] = 0.0f;
        }
        size_t mask_stride = static_cast<size_t>(meta.n_passes) * L_b;
        for (int s = 0; s < meta.traj_steps; ++s) {
            double frac = static_cast<double>(s + 1) / static_cast<double>(meta.traj_steps);
            double rem = 0.5 * (1.0 + std::cos(3.14159265358979323846 * frac));
            float T_cur = static_cast<float>(meta.temp_min + (1.0 - meta.temp_min) * rem);
            std::string cur_b(L_b, 'A');
            for (int i = 0; i < L_b; ++i) {
                int best = 0;
                for (int a = 1; a < 20; ++a) {
                    if (cur_logits[i * 20 + a] > cur_logits[i * 20 + best]) best = a;
                }
                cur_b[i] = FT_AA_20[best];
            }
            std::vector<uint8_t> smask(traj_masks.begin() + s * mask_stride,
                                       traj_masks.begin() + (s + 1) * mask_stride);
            Ef2InvVerifyOutput sv;
            eng.verify_step(meta.target_seq, cur_b, cur_logits, T_cur,
                            meta.hotspots, smask, meta.n_passes, meta.num_loops,
                            0.0f, compat_drop_rope, lw, sv);
            apply_normalized_sgd_step_cli(cur_logits, sv.structure_grad, sv.plm_grad, gmask,
                                          L_b, meta.plm_weight, meta.lr, T_cur);
        }
        write_bin(out_dir + "/traj_logits.f32", cur_logits);
    }

    std::printf("[vprot-ef2inv] verify (metal-%s, drop_rope=%d): L_t=%zu L_b=%zu struct=%.5f plm=%.5f -> %s\n",
                fast_mode ? "fast" : "exact", compat_drop_rope ? 1 : 0,
                meta.target_seq.size(), meta.binder_seq.size(),
                vout.losses.struct_total, vout.losses.plm_loss, out_dir.c_str());
    return 0;
}

int run_gradcheck_cli(int argc, char** argv) {
    std::string esmc_path, ef2_path, fixture_dir;
    int probes = 12;
    float eps = 1e-3f;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--esmc") esmc_path = require_arg(i, argc, argv, a);
        else if (a == "--ef2") ef2_path = require_arg(i, argc, argv, a);
        else if (a == "--fixture") fixture_dir = require_arg(i, argc, argv, a);
        else if (a == "--probes") probes = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--eps") eps = std::stof(require_arg(i, argc, argv, a));
        else if (a == "--exact") {}
        else throw std::runtime_error("Unknown arg: " + a);
    }
    auto meta = read_fixture_meta(fixture_dir);
    auto logits = read_bin<float>(fixture_dir + "/logits.f32");
    auto plm_masks = read_bin<uint8_t>(fixture_dir + "/plm_masks.u8");

    Ef2InvEngine eng;
    eng.load_weights(esmc_path, ef2_path, "", /*fast_mode=*/false);
    Ef2InvLossWeights lw;
    auto rep = eng.run_gradcheck(meta.target_seq, meta.binder_seq, logits, meta.temperature,
                                 meta.hotspots, plm_masks, meta.n_passes, meta.num_loops,
                                 false, lw, probes, eps);
    std::printf("[vprot-ef2inv] gradcheck (metal): struct_cos=%.8f struct_max_rel=%.3e | plm_cos=%.8f plm_max_rel=%.3e -> %s\n",
                rep.struct_cos, rep.struct_max_rel_err, rep.plm_cos, rep.plm_max_rel_err,
                rep.passed ? "PASS" : "FAIL");
    return rep.passed ? 0 : 1;
}

int run_bench_cli(int argc, char** argv) {
    std::string esmc_path, ef2_path;
    Ef2InvDesignParams p;
    p.target_sequence = "pd-l1";
    p.binder_len = 60;
    p.steps = 10;
    p.lm_mask_passes = 4;
    p.hotspots = {"Y39", "M98"};
    bool fast_mode = true;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--esmc") esmc_path = require_arg(i, argc, argv, a);
        else if (a == "--ef2") ef2_path = require_arg(i, argc, argv, a);
        else if (a == "--target") p.target_sequence = require_arg(i, argc, argv, a);
        else if (a == "--binder-len") p.binder_len = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--steps") p.steps = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--lm-passes") p.lm_mask_passes = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
        else throw std::runtime_error("Unknown arg: " + a);
    }
    Ef2InvEngine eng;
    eng.load_weights(esmc_path, ef2_path, "", fast_mode);
    Ef2InvDesignParams wp = p;
    wp.steps = 1;
    eng.design(wp);
    auto res = eng.design(p);
    std::printf("[vprot-ef2inv] bench (metal-%s): L_t=%zu L_b=%d steps=%d | total=%.1fms (%.2fms/step) | "
                "loss=%.4f iptm_proxy=%.4f vmm_mapped=%.1fMiB\n",
                fast_mode ? "fast" : "exact",
                res.target_sequence.size(), p.binder_len, p.steps,
                res.elapsed_ms, res.elapsed_ms / std::max(1, p.steps),
                res.best_loss, res.best_iptm_proxy, eng.vmm_mapped_mb());
    return 0;
}

int run_serve_cli(int argc, char** argv) {
    std::string esmc_path, ef2_path, ef2_alt_path, cf_ef2_bin;
    bool fast_mode = true;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--esmc") esmc_path = require_arg(i, argc, argv, a);
        else if (a == "--ef2") ef2_path = require_arg(i, argc, argv, a);
        else if (a == "--ef2-alt") ef2_alt_path = require_arg(i, argc, argv, a);
        else if (a == "--cf-ef2") cf_ef2_bin = require_arg(i, argc, argv, a);
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
        else throw std::runtime_error("Unknown arg: " + a);
    }
    if (esmc_path.empty() || ef2_path.empty()) throw std::runtime_error("serve requires --esmc and --ef2");

    vprot::serve::init_serve_stdio();
    Ef2InvEngine eng;
    eng.load_weights(esmc_path, ef2_path, ef2_alt_path, fast_mode);
    const auto& inf = eng.info();

    {
        std::ostringstream oss;
        oss << "{\"event\":\"ready\",\"ok\":true,\"model\":\"ef2inv\""
            << ",\"backend\":\"metal\""
            << ",\"precision\":\"" << (fast_mode ? "fp32-fast" : "fp32") << "\""
            << ",\"vmm_active\":" << (eng.vmm_active() ? "true" : "false")
            << ",\"esmc_layers\":" << inf.esmc_layers
            << ",\"esmc_dim\":" << inf.esmc_dim
            << ",\"trunk_blocks\":" << inf.trunk_blocks
            << ",\"pair_dim\":" << inf.pair_dim << "}";
        vprot::serve::emit_json_line(oss.str());
    }

    std::string line;
    bool overflow = false;
    while (vprot::serve::read_json_line(std::cin, line, overflow)) {
        if (overflow) {
            vprot::serve::emit_error_reply("", "Request line exceeded max_bytes");
            continue;
        }
        if (line.empty()) continue;
        std::string req_id;
        try {
            auto req = vprot::serve::parse_json(line);
            req_id = req.get_id_string("id");
            std::string op = req.get_string("op");

            if (op == "ping") {
                std::ostringstream oss;
                oss << "{\"id\":" << vprot::serve::json_escape(req_id)
                    << ",\"ok\":true,\"model\":\"ef2inv\""
                    << ",\"vmm_active\":" << (eng.vmm_active() ? "true" : "false")
                    << ",\"vmm_mapped_mb\":" << std::fixed << std::setprecision(2) << eng.vmm_mapped_mb() << "}";
                vprot::serve::emit_json_line(oss.str());
            } else if (op == "trim") {
                double reclaimed = eng.trim_scratch();
                std::ostringstream oss;
                oss << "{\"id\":" << vprot::serve::json_escape(req_id)
                    << ",\"ok\":true,\"reclaimed_mb\":" << std::fixed << std::setprecision(2) << reclaimed << "}";
                vprot::serve::emit_json_line(oss.str());
            } else if (op == "quit") {
                std::ostringstream oss;
                oss << "{\"id\":" << vprot::serve::json_escape(req_id) << ",\"ok\":true,\"bye\":true}";
                vprot::serve::emit_json_line(oss.str());
                break;
            } else if (op == "design") {
                Ef2InvDesignParams p;
                p.target_sequence = req.get_string("target_sequence", "pd-l1");
                p.prompt = req.get_string("prompt", "minibinder");
                p.binder_sequence = req.get_string("binder_sequence", "");
                p.binder_len = req.get_int("binder_len", 80);
                p.steps = req.get_int("steps", 150);
                p.num_loops = req.get_int("num_loops", 1);
                p.seed = static_cast<uint64_t>(req.get_int64("seed", 0));
                p.learning_rate = static_cast<float>(req.get_double("lr", 0.1));
                p.temperature_min = static_cast<float>(req.get_double("temp_min", 0.01));
                p.plm_weight = static_cast<float>(req.get_double("plm_weight", -1.0));
                p.lm_mask_passes = req.get_int("lm_passes", 4);
                p.lm_dropout = static_cast<float>(req.get_double("lm_dropout", 0.5));
                p.compat_drop_rope_grad = req.get_bool("compat_drop_rope_grad", false);
                p.out_dir = req.get_string("out_dir", "");
                p.cf_ef2_bin = req.get_string("cf_ef2", cf_ef2_bin);
                if (req.has("hotspots")) {
                    const auto& hv = req.at("hotspots");
                    if (hv.is_array()) {
                        for (const auto& item : hv.arr) {
                            if (item.is_string()) p.hotspots.push_back(item.str);
                        }
                    } else if (hv.is_string()) {
                        p.hotspots = split_csv(hv.str);
                    }
                }
                auto res = eng.design(p);
                const auto& last = res.trajectory.empty() ? Ef2InvStepLosses{} : res.trajectory.back();
                std::ostringstream oss;
                oss << "{\"id\":" << vprot::serve::json_escape(req_id)
                    << ",\"ok\":true"
                    << ",\"best_sequence\":" << vprot::serve::json_escape(res.best_complex_sequence)
                    << ",\"binder_sequence\":" << vprot::serve::json_escape(res.best_binder_sequence)
                    << ",\"best_loss\":" << std::fixed << std::setprecision(5) << res.best_loss
                    << ",\"distogram_iptm_proxy\":" << std::fixed << std::setprecision(5) << res.best_iptm_proxy
                    << ",\"pdb\":" << vprot::serve::json_escape(res.pdb_path)
                    << ",\"critics\":[]"
                    << ",\"trajectory_summary\":{\"steps\":" << res.trajectory.size()
                    << ",\"final_struct_loss\":" << last.struct_total
                    << ",\"final_plm_loss\":" << last.plm_loss
                    << ",\"final_total_loss\":" << last.total_loss << "}"
                    << ",\"elapsed_ms\":" << std::fixed << std::setprecision(2) << res.elapsed_ms << "}";
                vprot::serve::emit_json_line(oss.str());
            } else {
                vprot::serve::emit_error_reply(req_id, "Unknown op: " + op);
            }
        } catch (const std::exception& e) {
            vprot::serve::emit_error_reply(req_id, e.what());
        }
    }
    return 0;
}

// ============================================================================
// Synthetic Zero-Weight Forward + Backward Finite-Difference Self-Test
// ============================================================================

struct SynthTensor {
    std::vector<int64_t> shape;
    std::vector<float> data;
    uint32_t dtype = 0;  // 0=f32, 1=bf16
};

void write_synth_cudw(const std::string& path, const std::map<std::string, SynthTensor>& tensors) {
    auto align16 = [](uint64_t x) { return (x + 15ULL) & ~15ULL; };
    struct Rec {
        std::string name;
        std::vector<int64_t> shape;
        uint32_t dtype;
        uint64_t offset;
        std::vector<uint8_t> raw;
    };
    std::vector<Rec> recs;
    uint64_t off = 0;
    for (const auto& [name, t] : tensors) {
        off = align16(off);
        Rec r;
        r.name = name;
        r.shape = t.shape;
        r.dtype = t.dtype;
        r.offset = off;
        if (t.dtype == 0) {
            r.raw.resize(t.data.size() * sizeof(float));
            std::memcpy(r.raw.data(), t.data.data(), r.raw.size());
        } else {
            r.raw.resize(t.data.size() * sizeof(uint16_t));
            uint16_t* dst = reinterpret_cast<uint16_t*>(r.raw.data());
            for (size_t i = 0; i < t.data.size(); ++i) {
                uint32_t u = 0;
                std::memcpy(&u, &t.data[i], 4);
                uint32_t lsb = (u >> 16) & 1u;
                dst[i] = static_cast<uint16_t>((u + 0x7fffu + lsb) >> 16);
            }
        }
        off += r.raw.size();
        recs.push_back(std::move(r));
    }
    uint64_t slab_bytes = align16(off);

    std::vector<uint8_t> hdr;
    auto push_bytes = [&](const void* p, size_t n) {
        const uint8_t* b = reinterpret_cast<const uint8_t*>(p);
        hdr.insert(hdr.end(), b, b + n);
    };
    const char magic[4] = {'C', 'U', 'D', 'W'};
    push_bytes(magic, 4);
    uint32_t ver = 1, nten = static_cast<uint32_t>(recs.size()), flags = 0;
    push_bytes(&ver, 4);
    push_bytes(&nten, 4);
    push_bytes(&flags, 4);
    for (const auto& r : recs) {
        uint32_t nl = static_cast<uint32_t>(r.name.size());
        push_bytes(&nl, 4);
        push_bytes(r.name.data(), nl);
        uint32_t nd = static_cast<uint32_t>(r.shape.size());
        push_bytes(&nd, 4);
        for (int64_t d : r.shape) push_bytes(&d, 8);
        uint64_t nb = r.raw.size();
        push_bytes(&r.dtype, 4);
        push_bytes(&r.offset, 8);
        push_bytes(&nb, 8);
    }
    uint64_t data_offset = align16(hdr.size() + 8);
    push_bytes(&data_offset, 8);
    hdr.resize(data_offset, 0);

    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot create synthetic CUDW: " + path);
    f.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
    uint64_t cur = 0;
    for (const auto& r : recs) {
        if (r.offset > cur) {
            std::vector<uint8_t> z(r.offset - cur, 0);
            f.write(reinterpret_cast<const char*>(z.data()), static_cast<std::streamsize>(z.size()));
            cur = r.offset;
        }
        f.write(reinterpret_cast<const char*>(r.raw.data()), static_cast<std::streamsize>(r.raw.size()));
        cur += r.raw.size();
    }
    if (slab_bytes > cur) {
        std::vector<uint8_t> z(slab_bytes - cur, 0);
        f.write(reinterpret_cast<const char*>(z.data()), static_cast<std::streamsize>(z.size()));
    }
}

int run_selftest_cli() {
    std::mt19937 rng(12345);
    auto rand_t = [&](std::vector<int64_t> sh, float std_dev, float mean = 0.0f, uint32_t dt = 0) {
        size_t n = 1;
        for (auto d : sh) n *= static_cast<size_t>(d);
        SynthTensor t;
        t.shape = std::move(sh);
        t.dtype = dt;
        t.data.resize(n);
        std::normal_distribution<float> dist(mean, std_dev);
        for (size_t i = 0; i < n; ++i) t.data[i] = dist(rng);
        return t;
    };

    const int C = 128, F = 256, V = 64, n_esmc = 2;
    const int P = 64, B = 128, Ca = 64, Ct = 64, atom_h = 64, n_atom = 2, n_blk = 2, pf = 2;
    const int Si = Ct + 2 * FT_NUM_RES_TYPES + 1;  // 131
    const int S = n_esmc + 1;

    std::map<std::string, SynthTensor> esmc_t;
    esmc_t["embed/weights"] = rand_t({V, C}, 0.25f);
    for (int l = 0; l < n_esmc; ++l) {
        std::string b = "blocks/" + std::to_string(l);
        esmc_t[b + "/attn_norm/scale"] = rand_t({C}, 0.1f, 1.0f);
        esmc_t[b + "/attn_norm/offset"] = rand_t({C}, 0.05f);
        // Exercise BF16-packed 2D tensor decoding path on layer 1!
        uint32_t wdt = (l == 1) ? 1u : 0u;
        esmc_t[b + "/qkv/weights"] = rand_t({C, 3 * C}, 0.15f, 0.0f, wdt);
        esmc_t[b + "/q_norm/scale"] = rand_t({C}, 0.1f, 1.0f);
        esmc_t[b + "/k_norm/scale"] = rand_t({C}, 0.1f, 1.0f);
        esmc_t[b + "/attn_out/weights"] = rand_t({C, C}, 0.15f, 0.0f, wdt);
        esmc_t[b + "/ffn_norm/scale"] = rand_t({C}, 0.1f, 1.0f);
        esmc_t[b + "/ffn_norm/offset"] = rand_t({C}, 0.05f);
        esmc_t[b + "/fc1/weights"] = rand_t({C, 2 * F}, 0.12f, 0.0f, wdt);
        esmc_t[b + "/fc2/weights"] = rand_t({F, C}, 0.12f, 0.0f, wdt);
    }
    esmc_t["final_norm/scale"] = rand_t({C}, 0.1f, 1.0f);
    esmc_t["head/dense/weights"] = rand_t({C, C}, 0.15f);
    esmc_t["head/dense/bias"] = rand_t({C}, 0.05f);
    esmc_t["head/norm/scale"] = rand_t({C}, 0.1f, 1.0f);
    esmc_t["head/norm/offset"] = rand_t({C}, 0.05f);
    esmc_t["head/out/weights"] = rand_t({C, V}, 0.15f);
    esmc_t["head/out/bias"] = rand_t({V}, 0.05f);

    std::map<std::string, SynthTensor> ef2_t;
    ef2_t["lm/combine"] = rand_t({S}, 0.2f);
    ef2_t["lm/norm/scale"] = rand_t({C}, 0.1f, 1.0f);
    ef2_t["lm/norm/offset"] = rand_t({C}, 0.05f);
    ef2_t["lm/projection/weights"] = rand_t({C, P}, 0.15f);
    ef2_t["lm/downproject/weights"] = rand_t({P, P}, 0.15f);
    ef2_t["lm/downproject/bias"] = rand_t({P}, 0.05f);
    ef2_t["lm/pair_mlp_1/weights"] = rand_t({2 * P, P}, 0.15f);
    ef2_t["lm/pair_mlp_1/bias"] = rand_t({P}, 0.05f);
    ef2_t["lm/pair_mlp_2/weights"] = rand_t({P, P}, 0.15f);
    ef2_t["lm/pair_mlp_2/bias"] = rand_t({P}, 0.05f);
    ef2_t["lm/pair_norm/scale"] = rand_t({P}, 0.1f, 1.0f);
    ef2_t["lm/pair_norm/offset"] = rand_t({P}, 0.05f);

    ef2_t["atom/linear"] = rand_t({389, Ca}, 0.1f);
    ef2_t["atom/norm/scale"] = rand_t({Ca}, 0.1f, 1.0f);
    ef2_t["atom/norm/offset"] = rand_t({Ca}, 0.05f);
    ef2_t["atom/toToken"] = rand_t({Ca, Ct}, 0.15f);
    for (int b = 0; b < n_atom; ++b) {
        std::string p = "atom/blocks/" + std::to_string(b);
        ef2_t[p + "/adaln"] = rand_t({Ca, 6 * Ca}, 0.1f);
        ef2_t[p + "/qkv"] = rand_t({Ca, 3 * Ca}, 0.15f);
        ef2_t[p + "/attnGate"] = rand_t({Ca, Ca}, 0.15f);
        ef2_t[p + "/attnOut"] = rand_t({Ca, Ca}, 0.15f);
        ef2_t[p + "/ffnUp"] = rand_t({Ca, 2 * atom_h}, 0.15f);
        ef2_t[p + "/ffnDown"] = rand_t({atom_h, Ca}, 0.15f);
    }

    ef2_t["featuriser/zInit1"] = rand_t({Si, P}, 0.2f);
    ef2_t["featuriser/zInit2"] = rand_t({Si, P}, 0.2f);
    ef2_t["featuriser/relPos"] = rand_t({139, P}, 0.15f);
    ef2_t["featuriser/tokenBonds"] = rand_t({P}, 0.1f);
    ef2_t["recycle/norm/scale"] = rand_t({P}, 0.1f, 1.0f);
    ef2_t["recycle/norm/offset"] = rand_t({P}, 0.05f);
    ef2_t["recycle/projection"] = rand_t({P, P}, 0.15f);

    for (int b = 0; b < n_blk; ++b) {
        for (const char* sub : {"triangleMultiplicationOutgoing", "triangleMultiplicationIncoming"}) {
            std::string p = "blocks/" + std::to_string(b) + "/" + sub;
            ef2_t[p + "/leftNormInputScale"] = rand_t({P}, 0.1f, 1.0f);
            ef2_t[p + "/leftNormInputOffset"] = rand_t({P}, 0.05f);
            ef2_t[p + "/centerNormScale"] = rand_t({P}, 0.1f, 1.0f);
            ef2_t[p + "/centerNormOffset"] = rand_t({P}, 0.05f);
            ef2_t[p + "/projection"] = rand_t({P, 2 * P}, 0.15f);
            ef2_t[p + "/gate"] = rand_t({P, 2 * P}, 0.15f);
            ef2_t[p + "/outputProjection"] = rand_t({P, P}, 0.15f);
            ef2_t[p + "/gatingLinear"] = rand_t({P, P}, 0.15f);
        }
        std::string tp = "blocks/" + std::to_string(b) + "/pairTransition";
        ef2_t[tp + "/inputLayerNormScale"] = rand_t({P}, 0.1f, 1.0f);
        ef2_t[tp + "/inputLayerNormOffset"] = rand_t({P}, 0.05f);
        ef2_t[tp + "/transition1"] = rand_t({P, 2 * pf * P}, 0.15f);
        ef2_t[tp + "/transition2"] = rand_t({pf * P, P}, 0.15f);
    }
    ef2_t["distogram/weights"] = rand_t({P, B}, 0.15f);
    ef2_t["distogram/bias"] = rand_t({B}, 0.05f);

    std::string tmp_dir = "/tmp/vprot_ef2inv_selftest";
    std::filesystem::create_directories(tmp_dir);
    std::string esmc_path = tmp_dir + "/synth_esmc.cudw";
    std::string ef2_path = tmp_dir + "/synth_ef2.cudw";
    write_synth_cudw(esmc_path, esmc_t);
    write_synth_cudw(ef2_path, ef2_t);

    bool ok = true;
    try {
        std::string target_seq = "AFTVTVPKDLYVVEYG";
        std::string binder_seq = "EVQLVESGAAWGQGTL";
        int L_b = static_cast<int>(binder_seq.size());
        std::vector<float> logits(static_cast<size_t>(L_b) * 20);
        std::normal_distribution<float> ldist(0.0f, 0.35f);
        for (float& v : logits) v = ldist(rng);
        std::vector<int> hotspots = {2, 10};
        int n_passes = 2;
        std::vector<uint8_t> plm_masks(static_cast<size_t>(n_passes) * L_b, 0);
        plm_masks[1] = 1;
        plm_masks[5] = 1;
        plm_masks[L_b + 3] = 1;
        plm_masks[L_b + 11] = 1;

        Ef2InvEngine eng;
        eng.load_weights(esmc_path, ef2_path, "", /*fast_mode=*/false);
        Ef2InvLossWeights lw;

        auto rep = eng.run_gradcheck(target_seq, binder_seq, logits, 0.7f, hotspots,
                                     plm_masks, n_passes, /*num_loops=*/1,
                                     /*compat_drop_rope_grad=*/false, lw, 16, 2e-3f);
        std::printf("[selftest] exact FD gradcheck: struct_cos=%.8f struct_max_rel=%.3e | plm_cos=%.8f plm_max_rel=%.3e -> %s\n",
                    rep.struct_cos, rep.struct_max_rel_err, rep.plm_cos, rep.plm_max_rel_err,
                    rep.passed ? "PASS" : "FAIL");
        if (!rep.passed || rep.struct_cos < 0.9999 || rep.plm_cos < 0.9999) ok = false;

        // Verify --compat-drop-rope-grad actually alters plm_grad vs exact RoPE backward
        Ef2InvVerifyOutput v_exact, v_drop;
        eng.verify_step(target_seq, binder_seq, logits, 0.7f, hotspots, plm_masks, n_passes, 1, 0.0f, false, lw, v_exact);
        eng.verify_step(target_seq, binder_seq, logits, 0.7f, hotspots, plm_masks, n_passes, 1, 0.0f, true, lw, v_drop);
        double diff_norm = 0.0;
        for (size_t i = 0; i < v_exact.plm_grad.size(); ++i) {
            double d = static_cast<double>(v_exact.plm_grad[i]) - static_cast<double>(v_drop.plm_grad[i]);
            diff_norm += d * d;
        }
        diff_norm = std::sqrt(diff_norm);
        std::printf("[selftest] compat-drop-rope-grad delta L2=%.4e (expected > 0)\n", diff_norm);
        if (!(diff_norm > 1e-6)) ok = false;

        // Verify --fast mode design loop + vmm_active + trim_scratch
        Ef2InvEngine eng_fast;
        eng_fast.load_weights(esmc_path, ef2_path, "", /*fast_mode=*/true);
        Ef2InvDesignParams dp;
        dp.target_sequence = target_seq;
        dp.binder_len = 14;
        dp.hotspots = {"F2", "Y11"};
        dp.steps = 3;
        dp.lm_mask_passes = 2;
        dp.seed = 7;
        auto dres = eng_fast.design(dp);
        double reclaimed = eng_fast.trim_scratch();
        std::printf("[selftest] fast design ok: seq=%s best_loss=%.4f vmm_active=%d reclaimed=%.1fMiB\n",
                    dres.best_binder_sequence.c_str(), dres.best_loss, eng_fast.vmm_active() ? 1 : 0, reclaimed);
        if (!eng_fast.vmm_active() || reclaimed <= 0.0 || dres.best_binder_sequence.size() != 14) ok = false;
    } catch (...) {
        std::filesystem::remove_all(tmp_dir);
        throw;
    }
    std::filesystem::remove_all(tmp_dir);
    return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2 || std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h") {
            print_help();
            return 0;
        }
        std::string cmd = argv[1];
        if (cmd == "design") return run_design_cli(argc, argv);
        if (cmd == "verify") return run_verify_cli(argc, argv);
        if (cmd == "gradcheck") return run_gradcheck_cli(argc, argv);
        if (cmd == "bench") return run_bench_cli(argc, argv);
        if (cmd == "serve") return run_serve_cli(argc, argv);
        if (cmd == "selftest") return run_selftest_cli();
        throw std::runtime_error("Unknown subcommand: " + cmd);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[vprot-ef2inv] ERROR: %s\n", e.what());
        return 1;
    }
}
