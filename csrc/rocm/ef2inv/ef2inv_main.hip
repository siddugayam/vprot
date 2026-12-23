#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "ef2inv_engine.cuh"
#include "hip_compat.hpp"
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
        "vprot-ef2inv — Native ROCm/HIP Differentiable ESMFold2 Binder Hallucination Engine\n"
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
        "            [--cf-ef2 <bin>] [--fast | --exact]\n");
}

const char* fast_mode_label(bool fast_mode) {
    if (!fast_mode) return "fp32-exact";
    return vprot::rocm_prefer_fp16_fast() ? "fp16-fast" : "bf16-fast";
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
    std::printf("[vprot-ef2inv] design (%s): steps=%zu best_loss=%.4f iptm_proxy=%.4f elapsed=%.1fms seq=%s\n",
                fast_mode_label(fast_mode), res.trajectory.size(),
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

    std::printf("[vprot-ef2inv] verify (%s, drop_rope=%d): L_t=%zu L_b=%zu struct=%.5f plm=%.5f -> %s\n",
                fast_mode_label(fast_mode), compat_drop_rope ? 1 : 0,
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
    std::printf("[vprot-ef2inv] gradcheck: struct_cos=%.8f struct_max_rel=%.3e | plm_cos=%.8f plm_max_rel=%.3e -> %s\n",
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
    std::printf("[vprot-ef2inv] bench (%s): L_t=%zu L_b=%d steps=%d | total=%.1fms (%.2fms/step) | "
                "loss=%.4f iptm_proxy=%.4f vmm_mapped=%.1fMiB\n",
                fast_mode_label(fast_mode),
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
        const char* prec = !fast_mode ? "fp32" : (vprot::rocm_prefer_fp16_fast() ? "fp16" : "bf16");
        std::ostringstream oss;
        oss << "{\"event\":\"ready\",\"ok\":true,\"model\":\"ef2inv\""
            << ",\"precision\":\"" << prec << "\""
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
        throw std::runtime_error("Unknown subcommand: " + cmd);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[vprot-ef2inv] ERROR: %s\n", e.what());
        return 1;
    }
}
