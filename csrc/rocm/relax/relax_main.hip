// vprot-relax: Native AMD ROCm / HIP Amber99SB GPU relaxation (wrapping omm-relax)
// with one-shot CLI and persistent resident `--serve` JSON-over-stdio daemon mode.
#include "hip_compat.hpp"
#include "pipeline.h"
#include "serve_ipc.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>

using namespace omm_relax;
using namespace vprot::serve;

namespace {

int run_serve_loop() {
    hipError_t init_err = hipFree(nullptr);
    if (init_err != hipSuccess) {
        fprintf(stderr, "vprot-relax: HIP init failed: %s\n", hipGetErrorString(init_err));
        return 1;
    }
    emit_ready_banner("relax", false, 0.0);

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
            std::string op = req.get_string("op", "relax");

            if (op == "quit") {
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id) << ",\"ok\":true,\"event\":\"bye\"}";
                emit_json_line(oss.str());
                break;
            }
            if (op == "ping" || op == "trim") {
                double used_mb = 0, free_mb = 0, total_mb = 0;
                query_vram_mb(used_mb, free_mb, total_mb);
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"model\":\"relax\",\"requests\":" << req_count
                    << ",\"reclaimed_mb\":0.00"
                    << ",\"vram_used_mb\":" << fmt_double(used_mb, 2)
                    << ",\"vram_free_mb\":" << fmt_double(free_mb, 2)
                    << ",\"vram_total_mb\":" << fmt_double(total_mb, 2) << "}";
                if (!emit_json_line(oss.str())) break;
                continue;
            }
            if (op != "relax") {
                if (!emit_error_reply(req_id, "Unknown op for relax daemon: " + op)) break;
                continue;
            }

            std::string pdb_text = req.get_string("pdb", "");
            std::string pdb_path = req.get_string("pdb_path", "");
            std::string out_path = req.get_string("out_path", "");
            if (pdb_text.empty()) {
                if (pdb_path.empty()) {
                    if (!emit_error_reply(req_id, "relax requires 'pdb' or 'pdb_path'")) break;
                    continue;
                }
                std::ifstream f(pdb_path);
                if (!f) {
                    if (!emit_error_reply(req_id, "Cannot read pdb_path: " + pdb_path)) break;
                    continue;
                }
                pdb_text.assign((std::istreambuf_iterator<char>(f)), {});
            }

            RelaxOptions opt;
            opt.maxOuter = req.get_int("max_outer", opt.maxOuter);
            opt.maxIterations = req.get_int("max_iterations", opt.maxIterations);
            opt.tolerance = req.get_double("tolerance", opt.tolerance);
            int64_t seed_i64 = req.get_int64("seed", static_cast<int64_t>(opt.seed));
            if (opt.maxOuter < 1 || opt.maxOuter > 20) {
                throw std::runtime_error("max_outer must be in [1, 20]");
            }
            if (opt.maxIterations < 0 || opt.maxIterations > 100000) {
                throw std::runtime_error("max_iterations must be in [0, 100000]");
            }
            if (!(opt.tolerance > 0.0) || opt.tolerance > 1e6) {
                throw std::runtime_error("tolerance must be in (0, 1e6]");
            }
            if (seed_i64 < 0) {
                throw std::runtime_error("seed must be >= 0");
            }
            opt.seed = static_cast<unsigned long>(seed_i64);

            bool return_pdb = req.get_bool("return_pdb", out_path.empty());

            auto t0 = std::chrono::steady_clock::now();
            RelaxResult r = relaxProtein(readPdb(pdb_text), opt);
            const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::string relaxed_text = writePdb(r.relaxed);

            if (!out_path.empty()) {
                std::ofstream of(out_path);
                if (!of) {
                    if (!emit_error_reply(req_id, "Cannot write out_path: " + out_path)) break;
                    continue;
                }
                of << relaxed_text;
                if (!of) {
                    if (!emit_error_reply(req_id, "Failed writing out_path: " + out_path)) break;
                    continue;
                }
            }

            ++req_count;
            std::ostringstream oss;
            oss << "{\"id\":" << json_escape(req_id)
                << ",\"ok\":true"
                << ",\"initial_energy\":" << fmt_double(r.einit, 4)
                << ",\"final_energy\":" << fmt_double(r.efinal, 4)
                << ",\"rmsd\":" << fmt_double(r.rmsd, 4)
                << ",\"passes\":" << r.passes
                << ",\"evaluations\":" << r.evaluations
                << ",\"residues_with_violations\":" << r.violatingResidues
                << ",\"excluded\":" << r.excluded
                << ",\"seconds\":" << fmt_double(dt, 4)
                << ",\"elapsed_ms\":" << fmt_double(dt * 1000.0, 2);
            if (!out_path.empty()) {
                oss << ",\"out_path\":" << json_escape(out_path);
            }
            if (return_pdb) {
                oss << ",\"relaxed_pdb\":" << json_escape(relaxed_text);
            }
            oss << "}";
            if (!emit_json_line(oss.str())) break;
        } catch (const std::exception& e) {
            if (!emit_error_reply(req_id, e.what())) break;
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string in, out;
        RelaxOptions opt;
        bool serve = false;
        for (int i = 1; i < argc; i++) {
            std::string a = argv[i];
            auto val = [&](const char* k) {
                size_t m = strlen(k);
                return a.compare(0, m, k) == 0 ? a.substr(m) : std::string();
            };
            if (a == "--help" || a == "-h") {
                printf("usage:\n"
                       "  vprot-relax --pdb=<in.pdb> --out=<out.pdb> [--max-outer=3] [--max-iterations=0] [--tolerance=9.99976] [--seed=0]\n"
                       "  vprot-relax --serve\n");
                return 0;
            }
            if (a == "--serve" || a == "serve") serve = true;
            else if (!val("--pdb=").empty()) in = val("--pdb=");
            else if (!val("--out=").empty()) out = val("--out=");
            else if (!val("--max-outer=").empty()) opt.maxOuter = std::stoi(val("--max-outer="));
            else if (!val("--seed=").empty()) opt.seed = std::stoul(val("--seed="));
            else if (!val("--max-iterations=").empty()) opt.maxIterations = std::stoi(val("--max-iterations="));
            else if (!val("--tolerance=").empty()) opt.tolerance = std::stod(val("--tolerance="));
            else {
                fprintf(stderr, "Error: vprot-relax: unknown argument %s (--help)\n", argv[i]);
                return 1;
            }
        }
        if (serve) {
            return run_serve_loop();
        }
        if (in.empty() || out.empty()) {
            fprintf(stderr, "usage: vprot-relax --pdb=<in.pdb> --out=<out.pdb> [--max-outer=3] [--max-iterations=0] [--tolerance=9.99976] [--seed=0]\n");
            return 1;
        }
        std::ifstream f(in);
        if (!f) {
            fprintf(stderr, "vprot-relax: cannot read %s\n", in.c_str());
            return 1;
        }
        std::string text((std::istreambuf_iterator<char>(f)), {});
        auto t0 = std::chrono::steady_clock::now();
        RelaxResult r = relaxProtein(readPdb(text), opt);
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::ofstream of(out);
        if (!of || !(of << writePdb(r.relaxed))) {
            fprintf(stderr, "vprot-relax: cannot write %s\n", out.c_str());
            return 1;
        }
        printf("{\"initial_energy\": %.4f, \"final_energy\": %.4f, \"rmsd\": %.4f, \"passes\": %d, \"evaluations\": %d, \"residues_with_violations\": %d, \"excluded\": %d, \"seconds\": %.3f}\n",
               r.einit, r.efinal, r.rmsd, r.passes, r.evaluations, r.violatingResidues, r.excluded, dt);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "Error: vprot-relax: %s\n", e.what());
        return 1;
    }
}
