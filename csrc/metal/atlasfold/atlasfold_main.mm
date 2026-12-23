#include "atlasfold_metal_engine.hpp"
#include "serve_ipc.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace vprot::atlasfold;
using namespace vprot::serve;

namespace {

void write_bin_f32(const std::string& path, const std::vector<float>& v) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to open output file: " + path);
    if (!v.empty()) {
        f.write(reinterpret_cast<const char*>(v.data()),
                static_cast<std::streamsize>(v.size() * sizeof(float)));
    }
}

std::vector<float> read_bin_f32(const std::string& path, size_t expected_count = 0) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Failed to open binary input file: " + path);
    std::streamsize sz = f.tellg();
    if (sz < 0 || (sz % sizeof(float)) != 0) {
        throw std::runtime_error("Invalid float32 binary file size: " + path);
    }
    size_t count = static_cast<size_t>(sz) / sizeof(float);
    if (expected_count > 0 && count != expected_count) {
        throw std::runtime_error("Unexpected float32 count in " + path + ": got " +
                                 std::to_string(count) + ", expected " + std::to_string(expected_count));
    }
    f.seekg(0, std::ios::beg);
    std::vector<float> out(count);
    if (count > 0) {
        f.read(reinterpret_cast<char*>(out.data()), sz);
    }
    return out;
}

std::vector<uint8_t> read_bin_u8(const std::string& path, size_t expected_count = 0) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Failed to open uint8 binary file: " + path);
    std::streamsize sz = f.tellg();
    if (sz < 0) throw std::runtime_error("Invalid uint8 binary file: " + path);
    size_t count = static_cast<size_t>(sz);
    if (expected_count > 0 && count != expected_count) {
        throw std::runtime_error("Unexpected uint8 count in " + path + ": got " +
                                 std::to_string(count) + ", expected " + std::to_string(expected_count));
    }
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> out(count);
    if (count > 0) {
        f.read(reinterpret_cast<char*>(out.data()), sz);
    }
    return out;
}

void load_template_dir(const std::string& tmpl_dir, int L_pad, TemplateFeaturesHost& tf) {
    std::ifstream mf(tmpl_dir + "/meta.txt");
    if (!mf) throw std::runtime_error("Failed to open template meta.txt in: " + tmpl_dir);
    int T = 0;
    mf >> T;
    if (T <= 0) return;
    tf.T = T;
    tf.L_pad = L_pad;
    tf.template_mask = read_bin_f32(tmpl_dir + "/template_mask.bin", static_cast<size_t>(T));
    tf.aatype = read_bin_f32(tmpl_dir + "/aatype.bin", static_cast<size_t>(T) * L_pad * 21);
    tf.pseudo_beta = read_bin_f32(tmpl_dir + "/pseudo_beta.bin", static_cast<size_t>(T) * L_pad * 3);
    tf.pseudo_beta_mask = read_bin_f32(tmpl_dir + "/pseudo_beta_mask.bin", static_cast<size_t>(T) * L_pad);
    tf.backbone_coords = read_bin_f32(tmpl_dir + "/backbone_coords.bin", static_cast<size_t>(T) * L_pad * 9);
    tf.backbone_frame_mask = read_bin_f32(tmpl_dir + "/backbone_frame_mask.bin", static_cast<size_t>(T) * L_pad);
}

void write_text_file(const std::string& path, const std::string& content) {
    std::ofstream f(path);
    if (!f) throw std::runtime_error("Failed to write output file: " + path);
    f << content;
}

int pick_best_sample(const FoldResult& res) {
    int best = 0;
    for (int i = 1; i < res.N; ++i) {
        if (res.ranking_score[i] > res.ranking_score[best]) best = i;
    }
    return best;
}

void print_usage() {
    std::cerr
        << "Usage (Apple Silicon Metal backend):\n"
        << "  vprot-atlasfold monomer --lm <atlaslm_3b.cudw> --weights <atlasfold_monomer.cudw> --seq <SEQ> [options]\n"
        << "  vprot-atlasfold multimer --lm <atlaslm_3b.cudw> --weights <atlasfold_multimer.cudw> --seq <A:B[:...]> [options]\n"
        << "  vprot-atlasfold verify --lm <lm.cudw> --weights <fold.cudw> --stage <lm|trunk|diffusion_step|confidence|all> --seq <SEQ> [options]\n"
        << "  vprot-atlasfold bench --lm <lm.cudw> --weights <fold.cudw> --seq <SEQ> [options]\n"
        << "  vprot-atlasfold serve --lm <lm.cudw> --weights <fold.cudw> [--mode monomer|multimer] [--fast|--exact] [--model-name vprot-atlasfold]\n"
        << "\nOptions:\n"
        << "  --fast | --exact         Precision mode (default: --fast)\n"
        << "  --num-recycles <int>     Number of trunk recycles (default: 4 monomer, 10 multimer)\n"
        << "  --num-steps <int>        Number of EDM diffusion steps (default: 20/30/100 monomer, 200 multimer)\n"
        << "  --num-samples <int>      Number of sampled structures (default: 1)\n"
        << "  --mlm-prob <float>       Stochastic MLM masking probability per recycle (default: 0.15; 0.0 for verify)\n"
        << "  --seed <uint64>          RNG seed (default: 42)\n"
        << "  --out-dir <dir>          Output directory for CIF/PDB/summary or verify tensors\n"
        << "  --format <cif|pdb>       Output structure format (default: cif)\n"
        << "  --template-dir <dir>     Optional binary template features directory (multimer)\n";
}

std::vector<ChainInput> parse_json_chains(const JsonValue& req) {
    if (req.has("sequences") && req.at("sequences").is_array() && !req.at("sequences").arr.empty()) {
        std::vector<ChainInput> chains;
        const auto& arr = req.at("sequences").arr;
        for (size_t i = 0; i < arr.size(); ++i) {
            ChainInput ci;
            if (arr[i].is_string()) {
                ci.name = default_chain_name(static_cast<int>(i));
                ci.sequence = arr[i].str;
            } else if (arr[i].is_object()) {
                ci.sequence = arr[i].get_string("sequence", "");
                ci.name = arr[i].get_string("id", arr[i].get_string("chain_id", default_chain_name(static_cast<int>(i))));
                ci.entity_id = arr[i].get_int("entity_id", 0);
                ci.asym_id = arr[i].get_int("asym_id", 0);
                ci.sym_id = arr[i].get_int("sym_id", 0);
            } else {
                throw std::runtime_error("'sequences' entries must be strings or objects");
            }
            if (ci.sequence.empty()) {
                throw std::runtime_error("Empty sequence in 'sequences' array");
            }
            chains.push_back(std::move(ci));
        }
        return chains;
    }
    if (req.has("sequence") && req.at("sequence").is_string()) {
        return parse_sequence_spec(req.at("sequence").str);
    }
    throw std::runtime_error("Missing required 'sequence' or 'sequences' field");
}

int run_serve_loop(AtlasFoldEngine& engine,
                   const std::string& model_name,
                   const std::string& mode_override) {
    const std::string mode_str = !mode_override.empty()
                                     ? mode_override
                                     : (engine.is_multimer() ? "multimer" : "monomer");
    const std::string prec_str = engine.is_fast_mode() ? "fast" : "exact";
    auto vs = engine.vmm_stats();
    std::ostringstream extra;
    extra << "\"mode\":" << json_escape(mode_str)
          << ",\"precision\":" << json_escape(prec_str)
          << ",\"backend\":\"metal\"";
    emit_ready_banner(model_name, vs.vmm_active,
                      vs.physical_mapped_bytes / (1024.0 * 1024.0), extra.str());

    std::string line;
    bool overflow = false;
    while (read_json_line(std::cin, line, overflow)) {
        if (overflow) {
            emit_error_reply("", "JSON request line exceeded maximum size limit");
            continue;
        }
        if (line.empty()) continue;

        std::string req_id;
        try {
            JsonValue req = parse_json(line);
            req_id = req.get_id_string("id");
            std::string op = req.get_string("op", "");

            if (op == "ping") {
                double used_mb = 0, free_mb = 0, total_mb = 0;
                query_vram_mb(used_mb, free_mb, total_mb);
                auto st = engine.vmm_stats();
                auto gs = engine.graph_stats();
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"model\":" << json_escape(model_name)
                    << ",\"mode\":" << json_escape(mode_str)
                    << ",\"precision\":" << json_escape(prec_str)
                    << ",\"vmm_active\":" << (st.vmm_active ? "true" : "false")
                    << ",\"vmm_mapped_mb\":" << fmt_double(st.physical_mapped_bytes / (1024.0 * 1024.0), 2)
                    << ",\"vram_used_mb\":" << fmt_double(used_mb, 2)
                    << ",\"vram_free_mb\":" << fmt_double(free_mb, 2)
                    << ",\"vram_total_mb\":" << fmt_double(total_mb, 2)
                    << ",\"graph_entries\":" << gs.entries
                    << ",\"graph_hits\":" << gs.hits
                    << "}";
                emit_json_line(oss.str());
            } else if (op == "trim") {
                size_t keep_mb = static_cast<size_t>(std::max(0, req.get_int("keep_mb", 0)));
                size_t reclaimed = engine.trim_scratch(keep_mb << 20);
                double used_mb = 0, free_mb = 0, total_mb = 0;
                query_vram_mb(used_mb, free_mb, total_mb);
                auto st = engine.vmm_stats();
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"reclaimed_mb\":" << fmt_double(reclaimed / (1024.0 * 1024.0), 2)
                    << ",\"vmm_mapped_mb\":" << fmt_double(st.physical_mapped_bytes / (1024.0 * 1024.0), 2)
                    << ",\"vram_used_mb\":" << fmt_double(used_mb, 2)
                    << ",\"vram_free_mb\":" << fmt_double(free_mb, 2)
                    << "}";
                emit_json_line(oss.str());
            } else if (op == "quit" || op == "shutdown") {
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id) << ",\"ok\":true,\"event\":\"bye\"}";
                emit_json_line(oss.str());
                break;
            } else if (op == "fold") {
                std::vector<ChainInput> chains = parse_json_chains(req);
                AtlasFoldFeatures feat = featurize_chains(chains, 4);

                SamplingParams sp;
                if (req.has("num_recycles") && !req.at("num_recycles").is_null()) {
                    sp.num_recycles = req.get_int("num_recycles", -1);
                }
                if (req.has("num_steps") && !req.at("num_steps").is_null()) {
                    sp.num_steps = req.get_int("num_steps", -1);
                }
                sp.num_samples = std::max(1, req.get_int("num_samples", 1));
                sp.mlm_prob = static_cast<float>(req.get_double("mlm_prob", 0.0));
                sp.seed = static_cast<uint64_t>(req.get_int64("seed", 42));
                bool return_pae = req.get_bool("return_pae", false);
                std::string tmpl_dir = req.get_string("template_dir", "");
                if (!tmpl_dir.empty()) {
                    load_template_dir(tmpl_dir, feat.L_pad, feat.templates);
                }

                FoldResult res = engine.fold(feat, sp);
                int best_idx = pick_best_sample(res);
                std::vector<std::string> cifs(res.N);
                for (int i = 0; i < res.N; ++i) {
                    cifs[i] = write_mmcif_string(res, i, "atlasfold_s" + std::to_string(i));
                }

                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true"
                    << ",\"model\":" << json_escape(model_name)
                    << ",\"mode\":" << json_escape(mode_str)
                    << ",\"length\":" << res.L
                    << ",\"num_samples\":" << res.N
                    << ",\"best_idx\":" << best_idx
                    << ",\"best_cif\":" << json_escape(cifs[best_idx])
                    << ",\"cifs\":[";
                for (int i = 0; i < res.N; ++i) {
                    if (i > 0) oss << ",";
                    oss << json_escape(cifs[i]);
                }
                oss << "]"
                    << ",\"avg_plddt\":" << fmt_double(res.mean_plddt[best_idx], 4)
                    << ",\"ptm\":" << fmt_double(res.ptm[best_idx], 4)
                    << ",\"iptm\":" << fmt_double(res.iptm[best_idx], 4)
                    << ",\"ranking_score\":" << fmt_double(res.ranking_score[best_idx], 4)
                    << ",\"samples\":[";
                for (int i = 0; i < res.N; ++i) {
                    if (i > 0) oss << ",";
                    oss << "{\"sample\":" << i
                        << ",\"avg_plddt\":" << fmt_double(res.mean_plddt[i], 4)
                        << ",\"ptm\":" << fmt_double(res.ptm[i], 4)
                        << ",\"iptm\":" << fmt_double(res.iptm[i], 4)
                        << ",\"ranking_score\":" << fmt_double(res.ranking_score[i], 4)
                        << "}";
                }
                oss << "]";
                if (return_pae) {
                    oss << ",\"pae\":[";
                    const float* pae_b = res.pae.data() + static_cast<size_t>(best_idx) * res.L * res.L;
                    for (int i = 0; i < res.L; ++i) {
                        if (i > 0) oss << ",";
                        oss << "[";
                        for (int j = 0; j < res.L; ++j) {
                            if (j > 0) oss << ",";
                            oss << fmt_double(pae_b[static_cast<size_t>(i) * res.L + j], 2);
                        }
                        oss << "]";
                    }
                    oss << "]";
                }
                oss << ",\"elapsed_ms\":" << fmt_double(res.total_ms, 2)
                    << "}";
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
    int arg_start = 2;
    if (cmd == "--serve") {
        cmd = "serve";
    } else if (cmd == "-h" || cmd == "--help" || cmd == "help") {
        print_usage();
        return 0;
    }

    std::string lm_path;
    std::string weights_path;
    std::string seq_spec;
    std::string out_dir;
    std::string in_dir;
    std::string tmpl_dir;
    std::string stage = "all";
    std::string mode_override;
    std::string model_name = "vprot-atlasfold";
    std::string format = "cif";
    bool fast_mode = true;
    int num_recycles = -1;
    int num_steps = -1;
    int num_samples = 1;
    int bench_iters = 3;
    float mlm_prob = (cmd == "verify") ? 0.0f : 0.15f;
    float t_hat = 1.0f;
    uint64_t seed = 42;
    int force_l_pad = 0;

    for (int i = arg_start; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + flag);
            return argv[++i];
        };
        if (a == "--lm") lm_path = need(a);
        else if (a == "--weights") weights_path = need(a);
        else if (a == "--seq" || a == "--sequence") seq_spec = need(a);
        else if (a == "--out-dir") out_dir = need(a);
        else if (a == "--in-dir") in_dir = need(a);
        else if (a == "--template-dir") tmpl_dir = need(a);
        else if (a == "--stage") stage = need(a);
        else if (a == "--mode") mode_override = need(a);
        else if (a == "--model-name") model_name = need(a);
        else if (a == "--format") format = need(a);
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
        else if (a == "--serve") cmd = "serve";
        else if (a == "--num-recycles") num_recycles = std::stoi(need(a));
        else if (a == "--num-steps") num_steps = std::stoi(need(a));
        else if (a == "--num-samples") num_samples = std::stoi(need(a));
        else if (a == "--iters") bench_iters = std::stoi(need(a));
        else if (a == "--mlm-prob") mlm_prob = std::stof(need(a));
        else if (a == "--t-hat") t_hat = std::stof(need(a));
        else if (a == "--seed") seed = std::stoull(need(a));
        else if (a == "--pad-len") force_l_pad = std::stoi(need(a));
        else {
            std::cerr << "Unknown argument: " << a << "\n";
            print_usage();
            return 1;
        }
    }

    try {
        if (lm_path.empty() || weights_path.empty()) {
            throw std::runtime_error("Both --lm and --weights paths are required");
        }

        AtlasFoldEngine engine;
        engine.load_weights(lm_path, weights_path, fast_mode);

        if (cmd == "serve") {
            return run_serve_loop(engine, model_name, mode_override);
        }

        if (seq_spec.empty()) {
            throw std::runtime_error("--seq is required for " + cmd);
        }
        std::vector<ChainInput> chains = parse_sequence_spec(seq_spec);
        AtlasFoldFeatures feat = featurize_chains(chains, 4, force_l_pad);
        if (!tmpl_dir.empty()) {
            load_template_dir(tmpl_dir, feat.L_pad, feat.templates);
        }

        if (cmd == "monomer" || cmd == "multimer") {
            SamplingParams sp;
            sp.num_recycles = num_recycles;
            sp.num_steps = num_steps;
            sp.num_samples = std::max(1, num_samples);
            sp.mlm_prob = mlm_prob;
            sp.seed = seed;

            FoldResult res = engine.fold(feat, sp);
            int best = pick_best_sample(res);
            fprintf(stderr,
                    "[vprot-atlasfold] mode=%s precision=%s L=%d (L_pad=%d) N=%d | "
                    "lm=%.1fms trunk=%.1fms diff=%.1fms conf=%.1fms total=%.1fms | "
                    "best=%d plddt=%.4f ptm=%.4f iptm=%.4f rank=%.4f (%s)\n",
                    engine.is_multimer() ? "multimer" : "monomer",
                    fast_mode ? "fast" : "exact",
                    res.L, feat.L_pad, res.N,
                    res.lm_ms, res.trunk_ms, res.diffusion_ms, res.confidence_ms, res.total_ms,
                    best, res.mean_plddt[best], res.ptm[best], res.iptm[best], res.ranking_score[best],
                    engine.device_name().c_str());

            if (!out_dir.empty()) {
                fs::create_directories(out_dir);
                for (int i = 0; i < res.N; ++i) {
                    std::string ext = (format == "pdb") ? ".pdb" : ".cif";
                    std::string p = out_dir + "/sample_" + std::to_string(i) + ext;
                    std::string text = (format == "pdb")
                                           ? write_pdb_string(res, i)
                                           : write_mmcif_string(res, i, "atlasfold_s" + std::to_string(i));
                    write_text_file(p, text);
                }
                std::ostringstream oss;
                oss << "{\"mode\":" << json_escape(engine.is_multimer() ? "multimer" : "monomer")
                    << ",\"precision\":" << json_escape(fast_mode ? "fast" : "exact")
                    << ",\"length\":" << res.L
                    << ",\"num_samples\":" << res.N
                    << ",\"best_idx\":" << best
                    << ",\"avg_plddt\":" << fmt_double(res.mean_plddt[best], 4)
                    << ",\"ptm\":" << fmt_double(res.ptm[best], 4)
                    << ",\"iptm\":" << fmt_double(res.iptm[best], 4)
                    << ",\"ranking_score\":" << fmt_double(res.ranking_score[best], 4)
                    << ",\"total_ms\":" << fmt_double(res.total_ms, 2)
                    << "}\n";
                write_text_file(out_dir + "/summary.json", oss.str());
            }
            return 0;
        }

        if (cmd == "verify") {
            if (out_dir.empty()) throw std::runtime_error("--out-dir is required for verify");
            fs::create_directories(out_dir);

            if (stage == "lm") {
                std::vector<uint8_t> mlm_mask;
                const std::vector<uint8_t>* mask_ptr = nullptr;
                if (!in_dir.empty() && fs::exists(in_dir + "/mlm_mask.bin")) {
                    mlm_mask = read_bin_u8(in_dir + "/mlm_mask.bin", feat.lm_S);
                    mask_ptr = &mlm_mask;
                }
                auto out = engine.verify_lm(feat, mask_ptr);
                write_bin_f32(out_dir + "/s_lm.bin", out.s_lm);
                write_bin_f32(out_dir + "/z_lm.bin", out.z_lm);
                fprintf(stderr, "[verify:lm] L_pad=%d lm_S=%d done (%s)\n",
                        feat.L_pad, feat.lm_S, engine.device_name().c_str());
            } else if (stage == "trunk") {
                int r = (num_recycles >= 0) ? num_recycles : 0;
                auto out = engine.verify_trunk(feat, r, mlm_prob, seed);
                write_bin_f32(out_dir + "/s.bin", out.s);
                write_bin_f32(out_dir + "/z.bin", out.z);
                write_bin_f32(out_dir + "/distogram.bin", out.distogram);
                fprintf(stderr, "[verify:trunk] L_pad=%d recycles=%d done (%s)\n",
                        feat.L_pad, r, engine.device_name().c_str());
            } else if (stage == "diffusion_step") {
                if (in_dir.empty()) throw std::runtime_error("--in-dir required for verify diffusion_step");
                const auto& fc = engine.fold_config();
                auto s_h = read_bin_f32(in_dir + "/s.bin", static_cast<size_t>(feat.L_pad) * fc.channel_s);
                auto z_h = read_bin_f32(in_dir + "/z.bin", static_cast<size_t>(feat.L_pad) * feat.L_pad * fc.channel_z);
                auto x_h = read_bin_f32(in_dir + "/x_noisy.bin", static_cast<size_t>(feat.L_pad) * 14 * 3);
                auto x_out = engine.verify_diffusion_step(feat, s_h, z_h, x_h, t_hat);
                write_bin_f32(out_dir + "/x_denoised.bin", x_out);
                fprintf(stderr, "[verify:diffusion_step] L_pad=%d t_hat=%.4f done (%s)\n",
                        feat.L_pad, t_hat, engine.device_name().c_str());
            } else if (stage == "confidence") {
                if (in_dir.empty()) throw std::runtime_error("--in-dir required for verify confidence");
                const auto& fc = engine.fold_config();
                auto s_h = read_bin_f32(in_dir + "/s.bin", static_cast<size_t>(feat.L_pad) * fc.channel_s);
                auto z_h = read_bin_f32(in_dir + "/z.bin", static_cast<size_t>(feat.L_pad) * feat.L_pad * fc.channel_z);
                auto c_h = read_bin_f32(in_dir + "/coords.bin", static_cast<size_t>(feat.L_pad) * 14 * 3);
                auto out = engine.verify_confidence(feat, s_h, z_h, c_h);
                write_bin_f32(out_dir + "/plddt_logits.bin", out.plddt_logits);
                write_bin_f32(out_dir + "/pae_logits.bin", out.pae_logits);
                write_bin_f32(out_dir + "/plddt.bin", out.plddt);
                write_bin_f32(out_dir + "/pae.bin", out.pae);
                if (!out.pde_logits.empty()) {
                    write_bin_f32(out_dir + "/pde_logits.bin", out.pde_logits);
                    write_bin_f32(out_dir + "/pde.bin", out.pde);
                }
                std::ostringstream oss;
                oss << "{\"ptm\":" << fmt_double(out.ptm, 6)
                    << ",\"iptm\":" << fmt_double(out.iptm, 6) << "}\n";
                write_text_file(out_dir + "/metrics.json", oss.str());
                fprintf(stderr, "[verify:confidence] L_pad=%d ptm=%.6f iptm=%.6f done (%s)\n",
                        feat.L_pad, out.ptm, out.iptm, engine.device_name().c_str());
            } else {
                throw std::runtime_error("Unknown verify --stage: " + stage);
            }
            return 0;
        }

        if (cmd == "bench") {
            SamplingParams sp;
            sp.num_recycles = (num_recycles >= 0) ? num_recycles : 4;
            sp.num_steps = (num_steps > 0) ? num_steps : 20;
            sp.num_samples = std::max(1, num_samples);
            sp.mlm_prob = 0.0f;
            sp.seed = seed;

            auto warm = engine.fold(feat, sp);
            (void)warm;
            double sum_tot = 0.0, sum_lm = 0.0, sum_tr = 0.0, sum_df = 0.0, sum_cf = 0.0;
            for (int it = 0; it < bench_iters; ++it) {
                auto r = engine.fold(feat, sp);
                sum_tot += r.total_ms;
                sum_lm += r.lm_ms;
                sum_tr += r.trunk_ms;
                sum_df += r.diffusion_ms;
                sum_cf += r.confidence_ms;
            }
            auto gs = engine.graph_stats();
            auto vs = engine.vmm_stats();
            printf("{\"mode\":\"%s\",\"precision\":\"%s\",\"L\":%d,\"L_pad\":%d,"
                   "\"recycles\":%d,\"steps\":%d,\"samples\":%d,\"iters\":%d,"
                   "\"avg_total_ms\":%.2f,\"avg_lm_ms\":%.2f,\"avg_trunk_ms\":%.2f,"
                   "\"avg_diffusion_ms\":%.2f,\"avg_confidence_ms\":%.2f,"
                   "\"vmm_mapped_mb\":%.2f,\"graph_hits\":%llu,\"graph_entries\":%zu}\n",
                   engine.is_multimer() ? "multimer" : "monomer",
                   fast_mode ? "fast" : "exact",
                   feat.L_unpad, feat.L_pad, sp.num_recycles, sp.num_steps, sp.num_samples, bench_iters,
                   sum_tot / bench_iters, sum_lm / bench_iters, sum_tr / bench_iters,
                   sum_df / bench_iters, sum_cf / bench_iters,
                   vs.physical_mapped_bytes / (1024.0 * 1024.0),
                   static_cast<unsigned long long>(gs.hits), gs.entries);
            return 0;
        }

        throw std::runtime_error("Unknown command: " + cmd);
    } catch (const std::exception& e) {
        std::cerr << "[vprot-atlasfold] ERROR: " << e.what() << "\n";
        return 1;
    }
}
