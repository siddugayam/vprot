#include "mosaic_engine.hpp"
#include "serve_ipc.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace vprot::mosaic;
using namespace vprot::serve;

namespace {

inline std::string json_quote(const std::string& s) {
  return json_escape(s);
}

inline std::string json_number(double v) {
  if (!std::isfinite(v)) return "null";
  std::ostringstream oss;
  oss << std::setprecision(9) << v;
  return oss.str();
}

std::string default_bundle_path() {
  const char* env = std::getenv("VPROT_MOSAIC_BUNDLE");
  if (env && *env) return std::string(env);
  const std::vector<std::string> candidates = {
      "weights/mosaic/af3am-boltz2",
  };
  for (const auto& c : candidates) {
    if (fs::exists(c)) return c;
  }
  return candidates[0];
}

std::string resolve_target_sequence(const std::string& arg) {
  if (arg.empty() || arg == "barstar" || arg == "1brs" || arg == "1BRS") {
    return std::string(kDefaultBarstarSeq);
  }
  std::string out;
  out.reserve(arg.size());
  for (char c : arg) {
    if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
    if (c >= 'A' && c <= 'Z') out.push_back(c);
  }
  if (out.empty()) throw std::runtime_error("Empty target sequence");
  return out;
}

void print_usage() {
  std::cerr
      << "vprot-mosaic — Native C++/CUDA Differentiable Minibinder Design Engine (Boltz-2 / AF3-lineage)\n\n"
      << "Usage:\n"
      << "  vprot-mosaic design [options]\n"
      << "  vprot-mosaic verify [options]\n"
      << "  vprot-mosaic bench  [options]\n"
      << "  vprot-mosaic serve  [--bundle DIR] [--family boltz2|openbind0|protenix2] [--fast|--exact] [--det]\n\n"
      << "Common options:\n"
      << "  --bundle DIR          LocalFold/af3-any-model weight bundle (default: weights/mosaic/af3am-boltz2)\n"
      << "  --family NAME         boltz2 (default), openbind0, protenix2, af3\n"
      << "  --fast                BF16 Tensor Core mode (default)\n"
      << "  --exact               Strict IEEE FP32 CUBLAS_PEDANTIC_MATH mode\n"
      << "  --det                 Bitwise deterministic mode (FixedSum/FxScope)\n\n"
      << "Design options:\n"
      << "  --target SEQ|barstar  Target amino-acid sequence or 'barstar' (1BRS chain D, 89 aa)\n"
      << "  --binder-length N     Binder length in residues (default: 80)\n"
      << "  --epitope SPEC        1-based target epitope positions/ranges e.g. 12,15,40-48\n"
      << "  --steps N             Stage 1 simplex_APGM steps (default: 75)\n"
      << "  --steps2 N            Stage 2 simplex_APGM steps (default: 50)\n"
      << "  --stepsize F          Stage 1 stepsize (default: 0.1)\n"
      << "  --stepsize2 F         Stage 2 stepsize (default: 0.5)\n"
      << "  --scale F             Stage 1 simplex scale (default: 1.0)\n"
      << "  --scale2 F            Stage 2 simplex scale (default: 1.5)\n"
      << "  --momentum F          Stage 1 momentum (default: 0.0)\n"
      << "  --recycles N          Boltz-2 trunk recycling steps (default: 1)\n"
      << "  --seed N              PRNG seed (default: 0)\n"
      << "  --w-bt F              BinderTargetContact weight (default: 2.0)\n"
      << "  --w-within F          WithinBinderContact weight (default: 1.0)\n"
      << "  --w-rg F              DistogramRadiusOfGyration weight (default: 0.0)\n"
      << "  --w-helix F           HelixLoss weight (default: 0.0)\n"
      << "  --w-plddt F           PLDDTLoss weight (default: 0.0)\n"
      << "  --w-pae F             BinderTargetPAE weight (default: 0.0)\n"
      << "  --w-iptm F            IPTMLoss weight (default: 0.0)\n"
      << "  --out-dir DIR         Optional directory to write design.json & binder.fasta\n"
      << "  --verbose             Print per-step metrics to stderr\n";
}

void write_design_outputs(const std::string& out_dir, const DesignResult& r) {
  if (out_dir.empty()) return;
  fs::create_directories(out_dir);
  {
    std::ofstream fa(fs::path(out_dir) / "binder.fasta");
    fa << ">vprot_mosaic_binder loss=" << std::fixed << std::setprecision(4) << r.best_loss << "\n"
       << r.binder_sequence << "\n";
  }
  {
    std::ofstream js(fs::path(out_dir) / "design.json");
    js << "{"
       << "\"binder_sequence\":" << json_quote(r.binder_sequence)
       << ",\"target_sequence\":" << json_quote(r.target_sequence)
       << ",\"best_loss\":" << json_number(r.best_loss)
       << ",\"final_loss\":" << json_number(r.final_loss)
       << ",\"bt_contact_loss\":" << json_number(r.best_metrics.bt_contact)
       << ",\"within_contact_loss\":" << json_number(r.best_metrics.within_contact)
       << ",\"rg_loss\":" << json_number(r.best_metrics.rg_loss)
       << ",\"helix_loss\":" << json_number(r.best_metrics.helix_loss)
       << ",\"distogram_iptm_proxy\":" << json_number(r.best_metrics.distogram_iptm_proxy)
       << ",\"mean_plddt\":" << json_number(r.best_metrics.mean_plddt)
       << ",\"mean_iptm\":" << json_number(r.best_metrics.mean_iptm)
       << ",\"steps_completed\":" << r.steps_completed
       << ",\"elapsed_ms\":" << json_number(r.elapsed_ms)
       << "}\n";
  }
}

int run_serve(MosaicEngine& engine) {
  init_serve_stdio();
  const ModelInfo inf = engine.info();
  const VmmStats vst = engine.vmm_stats();
  {
    std::ostringstream extra;
    extra << "\"ok\":true"
          << ",\"family\":" << json_quote(inf.family)
          << ",\"precision\":" << json_quote(engine.fast_bf16() ? "bf16" : "fp32")
          << ",\"msa_blocks\":" << inf.msa_blocks
          << ",\"pairformer_blocks\":" << inf.pairformer_blocks
          << ",\"pair_dim\":" << inf.pair_dim
          << ",\"single_dim\":" << inf.single_dim;
    emit_ready_banner("vprot-mosaic", vst.active, vst.mapped_bytes / (1024.0 * 1024.0), extra.str());
  }

  std::string line;
  while (std::getline(std::cin, line)) {
    // Skip empty lines
    bool all_ws = true;
    for (char c : line) {
      if (!std::isspace(static_cast<unsigned char>(c))) {
        all_ws = false;
        break;
      }
    }
    if (all_ws) continue;

    std::string req_id;
    try {
      JsonValue req = JsonParser(line).parse();
      if (!req.is_object()) {
        emit_error_reply("", "Request must be a JSON object");
        continue;
      }
      req_id = req.get_id_string("id");
      std::string op = req.get_string("op");
      if (op.empty()) {
        emit_error_reply(req_id, "Missing 'op' field");
        continue;
      }

      if (op == "ping") {
        VmmStats st = engine.vmm_stats();
        std::ostringstream os;
        os << "{\"id\":" << json_quote(req_id)
           << ",\"ok\":true"
           << ",\"model\":\"vprot-mosaic\""
           << ",\"family\":" << json_quote(inf.family)
           << ",\"vmm_active\":" << (st.active ? "true" : "false")
           << ",\"vmm_mapped_mb\":" << json_number(st.mapped_bytes / (1024.0 * 1024.0))
           << "}";
        emit_json_line(os.str());
      } else if (op == "trim") {
        size_t reclaimed = engine.trim();
        std::ostringstream os;
        os << "{\"id\":" << json_quote(req_id)
           << ",\"ok\":true"
           << ",\"reclaimed_mb\":" << json_number(reclaimed / (1024.0 * 1024.0))
           << "}";
        emit_json_line(os.str());
      } else if (op == "quit") {
        std::ostringstream os;
        os << "{\"id\":" << json_quote(req_id) << ",\"ok\":true,\"bye\":true}";
        emit_json_line(os.str());
        break;
      } else if (op == "design") {
        DesignConfig cfg{};
        cfg.target_sequence = resolve_target_sequence(req.get_string("target_sequence", "barstar"));
        cfg.binder_length = req.get_int("binder_length", 80);
        if (cfg.binder_length <= 0) throw std::runtime_error("binder_length must be > 0");
        std::string ep_str = req.get_string("epitope", "");
        if (!ep_str.empty()) {
          cfg.epitope_0based = parse_epitope_spec(ep_str, static_cast<int>(cfg.target_sequence.size()));
        }
        cfg.steps1 = req.get_int("steps", 75);
        cfg.steps2 = req.get_int("steps2", 50);
        cfg.stepsize1 = static_cast<float>(req.get_double("stepsize", 0.1));
        cfg.stepsize2 = static_cast<float>(req.get_double("stepsize2", 0.5));
        cfg.scale1 = static_cast<float>(req.get_double("scale", 1.0));
        cfg.scale2 = static_cast<float>(req.get_double("scale2", 1.5));
        cfg.momentum1 = static_cast<float>(req.get_double("momentum", 0.0));
        cfg.momentum2 = static_cast<float>(req.get_double("momentum2", 0.0));
        cfg.recycles = req.get_int("recycles", 1);
        cfg.seed = req.get_int("seed", 0);
        cfg.loss.w_bt_contact = static_cast<float>(req.get_double("w_bt_contact", 2.0));
        cfg.loss.w_within_contact = static_cast<float>(req.get_double("w_within_contact", 1.0));
        cfg.loss.w_rg = static_cast<float>(req.get_double("w_rg", 0.0));
        cfg.loss.w_helix = static_cast<float>(req.get_double("w_helix", 0.0));
        cfg.loss.w_plddt = static_cast<float>(req.get_double("w_plddt", 0.0));
        cfg.loss.w_within_pae = static_cast<float>(req.get_double("w_within_pae", 0.0));
        cfg.loss.w_bt_pae = static_cast<float>(req.get_double("w_pae", req.get_double("w_bt_pae", 0.0)));
        cfg.loss.w_iptm = static_cast<float>(req.get_double("w_iptm", 0.0));
        cfg.out_dir = req.get_string("out_dir", "");

        if (req.has("fast")) engine.set_precision(req.get_bool("fast", engine.fast_bf16()));
        if (req.has("deterministic")) engine.set_deterministic(req.get_bool("deterministic", engine.deterministic()));

        DesignResult r = engine.design(cfg);
        write_design_outputs(cfg.out_dir, r);

        std::ostringstream os;
        os << "{\"id\":" << json_quote(req_id)
           << ",\"ok\":true"
           << ",\"binder_sequence\":" << json_quote(r.binder_sequence)
           << ",\"target_sequence\":" << json_quote(r.target_sequence)
           << ",\"best_loss\":" << json_number(r.best_loss)
           << ",\"final_loss\":" << json_number(r.final_loss)
           << ",\"bt_contact_loss\":" << json_number(r.best_metrics.bt_contact)
           << ",\"within_contact_loss\":" << json_number(r.best_metrics.within_contact)
           << ",\"rg_loss\":" << json_number(r.best_metrics.rg_loss)
           << ",\"helix_loss\":" << json_number(r.best_metrics.helix_loss)
           << ",\"distogram_iptm_proxy\":" << json_number(r.best_metrics.distogram_iptm_proxy)
           << ",\"mean_plddt\":" << json_number(r.best_metrics.mean_plddt)
           << ",\"mean_iptm\":" << json_number(r.best_metrics.mean_iptm)
           << ",\"steps_completed\":" << r.steps_completed
           << ",\"elapsed_ms\":" << json_number(r.elapsed_ms)
           << "}";
        emit_json_line(os.str());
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
  if (argc < 2 || std::strcmp(argv[1], "-h") == 0 || std::strcmp(argv[1], "--help") == 0) {
    print_usage();
    return argc < 2 ? 1 : 0;
  }

  std::string cmd = argv[1];
  std::string bundle = default_bundle_path();
  std::string family = "boltz2";
  bool fast_bf16 = true;
  bool deterministic = false;

  DesignConfig dcfg{};
  std::string epitope_spec;
  int verify_binder_len = 24;
  std::string verify_target;
  int bench_warmup = 1;
  int bench_iters = 3;
  bool json_out = false;

  auto need = [&](int& i, const char* flag) -> std::string {
    if (i + 1 >= argc) {
      std::cerr << "Missing value for " << flag << "\n";
      std::exit(2);
    }
    return std::string(argv[++i]);
  };

  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--bundle") bundle = need(i, "--bundle");
    else if (a == "--family") family = need(i, "--family");
    else if (a == "--fast") fast_bf16 = true;
    else if (a == "--exact") fast_bf16 = false;
    else if (a == "--det" || a == "--deterministic") deterministic = true;
    else if (a == "--no-det") deterministic = false;
    else if (a == "--target") {
      std::string t = need(i, "--target");
      dcfg.target_sequence = resolve_target_sequence(t);
      verify_target = dcfg.target_sequence;
    } else if (a == "--binder-length") {
      int lb = std::stoi(need(i, "--binder-length"));
      dcfg.binder_length = lb;
      verify_binder_len = lb;
    } else if (a == "--epitope") epitope_spec = need(i, "--epitope");
    else if (a == "--steps") dcfg.steps1 = std::stoi(need(i, "--steps"));
    else if (a == "--steps2") dcfg.steps2 = std::stoi(need(i, "--steps2"));
    else if (a == "--stepsize") dcfg.stepsize1 = std::stof(need(i, "--stepsize"));
    else if (a == "--stepsize2") dcfg.stepsize2 = std::stof(need(i, "--stepsize2"));
    else if (a == "--scale") dcfg.scale1 = std::stof(need(i, "--scale"));
    else if (a == "--scale2") dcfg.scale2 = std::stof(need(i, "--scale2"));
    else if (a == "--momentum") dcfg.momentum1 = std::stof(need(i, "--momentum"));
    else if (a == "--momentum2") dcfg.momentum2 = std::stof(need(i, "--momentum2"));
    else if (a == "--recycles") dcfg.recycles = std::stoi(need(i, "--recycles"));
    else if (a == "--seed") dcfg.seed = std::stoi(need(i, "--seed"));
    else if (a == "--w-bt") dcfg.loss.w_bt_contact = std::stof(need(i, "--w-bt"));
    else if (a == "--w-within") dcfg.loss.w_within_contact = std::stof(need(i, "--w-within"));
    else if (a == "--w-rg") dcfg.loss.w_rg = std::stof(need(i, "--w-rg"));
    else if (a == "--w-helix") dcfg.loss.w_helix = std::stof(need(i, "--w-helix"));
    else if (a == "--w-plddt") dcfg.loss.w_plddt = std::stof(need(i, "--w-plddt"));
    else if (a == "--w-within-pae") dcfg.loss.w_within_pae = std::stof(need(i, "--w-within-pae"));
    else if (a == "--w-pae" || a == "--w-bt-pae") dcfg.loss.w_bt_pae = std::stof(need(i, "--w-pae"));
    else if (a == "--w-iptm") dcfg.loss.w_iptm = std::stof(need(i, "--w-iptm"));
    else if (a == "--out-dir") dcfg.out_dir = need(i, "--out-dir");
    else if (a == "--warmup") bench_warmup = std::stoi(need(i, "--warmup"));
    else if (a == "--iters") bench_iters = std::stoi(need(i, "--iters"));
    else if (a == "--verbose") dcfg.verbose = true;
    else if (a == "--json") json_out = true;
    else {
      std::cerr << "Unknown option: " << a << "\n";
      return 2;
    }
  }

  try {
    MosaicEngine engine;
    engine.load_bundle(bundle, family);
    engine.set_precision(fast_bf16);
    engine.set_deterministic(deterministic);

    if (cmd == "serve") {
      return run_serve(engine);
    }

    if (cmd == "design") {
      if (!epitope_spec.empty()) {
        dcfg.epitope_0based = parse_epitope_spec(epitope_spec, static_cast<int>(dcfg.target_sequence.size()));
      }
      DesignResult r = engine.design(dcfg);
      write_design_outputs(dcfg.out_dir, r);
      if (json_out) {
        std::cout << "{"
                  << "\"binder_sequence\":" << json_quote(r.binder_sequence)
                  << ",\"target_sequence\":" << json_quote(r.target_sequence)
                  << ",\"best_loss\":" << json_number(r.best_loss)
                  << ",\"final_loss\":" << json_number(r.final_loss)
                  << ",\"bt_contact_loss\":" << json_number(r.best_metrics.bt_contact)
                  << ",\"within_contact_loss\":" << json_number(r.best_metrics.within_contact)
                  << ",\"rg_loss\":" << json_number(r.best_metrics.rg_loss)
                  << ",\"helix_loss\":" << json_number(r.best_metrics.helix_loss)
                  << ",\"distogram_iptm_proxy\":" << json_number(r.best_metrics.distogram_iptm_proxy)
                  << ",\"mean_plddt\":" << json_number(r.best_metrics.mean_plddt)
                  << ",\"mean_iptm\":" << json_number(r.best_metrics.mean_iptm)
                  << ",\"steps_completed\":" << r.steps_completed
                  << ",\"elapsed_ms\":" << json_number(r.elapsed_ms)
                  << "}\n";
      } else {
        std::cout << "[vprot-mosaic] Design complete (" << r.steps_completed << " steps, "
                  << std::fixed << std::setprecision(1) << r.elapsed_ms << " ms, "
                  << (fast_bf16 ? "BF16 --fast" : "FP32 --exact") << ")\n"
                  << "  best_loss            : " << std::setprecision(5) << r.best_loss << "\n"
                  << "  final_loss           : " << r.final_loss << "\n"
                  << "  bt_contact_loss      : " << r.best_metrics.bt_contact << "\n"
                  << "  within_contact_loss  : " << r.best_metrics.within_contact << "\n"
                  << "  distogram_iptm_proxy : " << r.best_metrics.distogram_iptm_proxy << "\n"
                  << "  binder_sequence      : " << r.binder_sequence << "\n";
      }
      return 0;
    }

    if (cmd == "verify") {
      VerifyReport rep = engine.verify(verify_binder_len, verify_target, dcfg.recycles, true);
      if (json_out) {
        std::cout << "{"
                  << "\"trunk_pair_rel_rms\":" << json_number(rep.trunk_pair_rel_rms)
                  << ",\"trunk_single_rel_rms\":" << json_number(rep.trunk_single_rel_rms)
                  << ",\"distogram_rel_rms\":" << json_number(rep.distogram_rel_rms)
                  << ",\"loss_fd_max_rel_err\":" << json_number(rep.loss_fd_max_rel_err)
                  << ",\"pssm_grad_cosine\":" << json_number(rep.pssm_grad_cosine)
                  << ",\"pssm_grad_max_abs_err\":" << json_number(rep.pssm_grad_max_abs_err)
                  << ",\"det_diff_bits\":" << rep.det_diff_bits
                  << ",\"bf16_grad_cosine\":" << json_number(rep.bf16_grad_cosine)
                  << ",\"passed\":" << (rep.passed ? "true" : "false")
                  << "}\n";
      } else {
        std::cout << "[vprot-mosaic] Verify Report:\n"
                  << "  trunk_pair_rel_rms   : " << std::scientific << std::setprecision(3) << rep.trunk_pair_rel_rms << "\n"
                  << "  trunk_single_rel_rms : " << rep.trunk_single_rel_rms << "\n"
                  << "  distogram_rel_rms    : " << rep.distogram_rel_rms << "\n"
                  << "  loss_fd_max_rel_err  : " << rep.loss_fd_max_rel_err << "\n"
                  << "  pssm_grad_cosine     : " << std::fixed << std::setprecision(6) << rep.pssm_grad_cosine << "\n"
                  << "  pssm_grad_max_abs_err: " << std::scientific << std::setprecision(3) << rep.pssm_grad_max_abs_err << "\n"
                  << "  det_diff_bits        : " << rep.det_diff_bits << "\n"
                  << "  bf16_grad_cosine     : " << std::fixed << std::setprecision(6) << rep.bf16_grad_cosine << "\n"
                  << "  STATUS               : " << (rep.passed ? "PASS" : "FAIL") << "\n";
      }
      return rep.passed ? 0 : 1;
    }

    if (cmd == "bench") {
      BenchReport b = engine.bench(dcfg.binder_length, dcfg.target_sequence, dcfg.recycles, bench_warmup, bench_iters);
      if (json_out) {
        std::cout << "{"
                  << "\"binder_length\":" << b.binder_length
                  << ",\"target_length\":" << b.target_length
                  << ",\"total_tokens\":" << b.total_tokens
                  << ",\"recycles\":" << b.recycles
                  << ",\"precision\":" << json_quote(b.fast_bf16 ? "bf16" : "fp32")
                  << ",\"iters\":" << b.iters
                  << ",\"mean_step_ms\":" << json_number(b.mean_step_ms)
                  << ",\"mean_fwd_ms\":" << json_number(b.mean_fwd_ms)
                  << ",\"mean_bwd_ms\":" << json_number(b.mean_bwd_ms)
                  << ",\"vmm_mapped_mb\":" << json_number(b.vmm_mapped_mb)
                  << "}\n";
      } else {
        std::cout << "[vprot-mosaic] Bench (" << b.binder_length << "+" << b.target_length
                  << "=" << b.total_tokens << " tokens, recycles=" << b.recycles << ", "
                  << (b.fast_bf16 ? "BF16 --fast" : "FP32 --exact") << "):\n"
                  << "  mean_step_ms  : " << std::fixed << std::setprecision(2) << b.mean_step_ms << " ms\n"
                  << "  mean_fwd_ms   : " << b.mean_fwd_ms << " ms\n"
                  << "  mean_bwd_ms   : " << b.mean_bwd_ms << " ms\n"
                  << "  vmm_mapped_mb : " << b.vmm_mapped_mb << " MiB\n";
      }
      return 0;
    }

    std::cerr << "Unknown command: " << cmd << "\n";
    print_usage();
    return 2;
  } catch (const std::exception& e) {
    std::cerr << "[vprot-mosaic] ERROR: " << e.what() << "\n";
    return 1;
  }
}
