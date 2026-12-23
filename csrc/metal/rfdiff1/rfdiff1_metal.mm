#include "rfdiff1_metal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <unordered_map>

namespace vprot {
namespace metal {
extern const char* RFDIFF1_METAL_MSL;
}  // namespace metal
}  // namespace vprot

namespace vprot {
namespace rfdiff1 {

using namespace vprot::metal;

void register_rfdiff1_metal_shaders(MetalContext& ctx, bool exact_math) {
    ctx.register_source("rfdiff1_metal", vprot::metal::RFDIFF1_METAL_MSL, exact_math);
}

rfantibody::RFdiffConfig detect_rfdiff1_config(const std::string& cudw_path) {
    std::ifstream f(cudw_path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("RFdiff1: failed to open CUDW weights: " + cudw_path);
    }
    CudwManifest manifest = parse_cudw_stream(f, cudw_path);
    std::unordered_map<std::string, std::vector<int64_t>> shapes;
    shapes.reserve(manifest.tensors.size());
    for (const auto& t : manifest.tensors) {
        shapes.emplace(t.name, t.shape);
    }

    rfantibody::RFdiffConfig cfg{};
    auto need = [&](const std::string& key) -> const std::vector<int64_t>& {
        auto it = shapes.find(key);
        if (it == shapes.end()) {
            throw std::runtime_error("RFdiff1: missing expected tensor '" + key + "' in " + cudw_path);
        }
        return it->second;
    };

    const auto& emb_t1d_s = need("templ_emb.emb_t1d.weight");
    const auto& emb_s = need("templ_emb.emb.weight");
    if (emb_t1d_s.size() != 2 || emb_s.size() != 2) {
        throw std::runtime_error("RFdiff1: unexpected template embedding weight rank");
    }
    cfg.d_templ = static_cast<int>(emb_s[0]);
    cfg.d_t1d = static_cast<int>(emb_t1d_s[1]) - 30;
    cfg.d_t2d = static_cast<int>(emb_s[1]) - 2 * cfg.d_t1d;
    if (cfg.d_t1d < 22 || cfg.d_t2d < 44) {
        throw std::runtime_error("RFdiff1: invalid inferred template dims d_t1d=" +
                                 std::to_string(cfg.d_t1d) + ", d_t2d=" + std::to_string(cfg.d_t2d));
    }

    cfg.d_msa = static_cast<int>(need("latent_emb.emb.weight")[0]);
    cfg.d_msa_full = static_cast<int>(need("full_emb.emb.weight")[0]);
    cfg.d_pair = static_cast<int>(need("latent_emb.emb_left.weight")[1]);

    int n_extra = 0, n_main = 0;
    while (shapes.count("simulator.extra_block." + std::to_string(n_extra) + ".msa2msa.ff.norm.weight")) {
        ++n_extra;
    }
    while (shapes.count("simulator.main_block." + std::to_string(n_main) + ".msa2msa.ff.norm.weight")) {
        ++n_main;
    }
    if (n_extra > 0) cfg.n_extra_block = n_extra;
    if (n_main > 0) cfg.n_main_block = n_main;

    return cfg;
}

void compute_xyz_to_t2d_general_metal(MetalContext& ctx,
                                      const MetalSlice& d_xyz_bb,
                                      const MetalSlice& d_t2d_out,
                                      int L,
                                      int d_t2d,
                                      MetalArena& scratch) {
    MetalArenaScope sc(scratch);
    MetalSlice d_cb = scratch.alloc<float>(static_cast<size_t>(L) * 3);
    rfantibody::rf_get_cb(ctx, d_xyz_bb, d_cb, L, 3);
    struct {
        uint32_t L;
        uint32_t d_t2d;
    } params{static_cast<uint32_t>(L), static_cast<uint32_t>(d_t2d)};
    ctx.dispatch_1d("rfdiff1_xyz_to_t2d_general_kernel",
                    static_cast<size_t>(L) * static_cast<size_t>(L),
                    256,
                    {{d_xyz_bb, 0}, {d_cb, 1}, {d_t2d_out, 2}},
                    &params, sizeof(params), 3);
}

RFdiff1Engine::RFdiff1Engine() {
    register_rfdiff1_metal_shaders(engine_.ctx(), true);
    rf1_shaders_loaded_ = true;
    rf1_shaders_exact_ = true;
}

RFdiff1Engine::~RFdiff1Engine() {
    free_t2d_buffers();
}

size_t RFdiff1Engine::free_t2d_buffers() {
    size_t reclaimed = t2d_arena_.trim_physical(0);
    t2d_cap_L_ = 0;
    t2d_cap_D_ = 0;
    t2d_base_offset_ = 0;
    d_px0_tmp_ = MetalSlice{};
    d_t2d_tmp_ = MetalSlice{};
    return reclaimed;
}

void RFdiff1Engine::ensure_t2d_buffers(int L, int d_t2d) {
    if (L <= t2d_cap_L_ && d_t2d <= t2d_cap_D_ && d_px0_tmp_.valid() && d_t2d_tmp_.valid()) {
        return;
    }
    size_t px0_bytes = static_cast<size_t>(L) * 9 * sizeof(float);
    size_t t2d_bytes = static_cast<size_t>(L) * static_cast<size_t>(L) * static_cast<size_t>(d_t2d) * sizeof(float);
    size_t cb_bytes = static_cast<size_t>(L) * 3 * sizeof(float);
    t2d_arena_.reserve(px0_bytes + t2d_bytes + cb_bytes + 4096);
    t2d_arena_.reset();
    d_px0_tmp_ = t2d_arena_.alloc<float>(static_cast<size_t>(L) * 9);
    d_t2d_tmp_ = t2d_arena_.alloc<float>(static_cast<size_t>(L) * static_cast<size_t>(L) * static_cast<size_t>(d_t2d));
    t2d_base_offset_ = t2d_arena_.used();
    t2d_cap_L_ = L;
    t2d_cap_D_ = d_t2d;
}

void RFdiff1Engine::load_weights(const std::string& cudw_path, bool fast_mode) {
    rfantibody::RFdiffConfig cfg = detect_rfdiff1_config(cudw_path);
    engine_.load_weights(cudw_path, cfg, fast_mode);
    bool want_exact = !fast_mode;
    if (!rf1_shaders_loaded_ || rf1_shaders_exact_ != want_exact) {
        register_rfdiff1_metal_shaders(engine_.ctx(), want_exact);
        rf1_shaders_loaded_ = true;
        rf1_shaders_exact_ = want_exact;
    }
}

void RFdiff1Engine::set_fast_mode(bool enabled) {
    engine_.set_fast_mode(enabled);
    bool want_exact = !enabled;
    if (!rf1_shaders_loaded_ || rf1_shaders_exact_ != want_exact) {
        rfantibody::register_rf_metal_shaders(engine_.ctx(), want_exact);
        register_rfdiff1_metal_shaders(engine_.ctx(), want_exact);
        rf1_shaders_loaded_ = true;
        rf1_shaders_exact_ = want_exact;
    }
}

size_t RFdiff1Engine::trim_scratch() {
    size_t reclaimed = free_t2d_buffers();
    return reclaimed + engine_.trim_scratch();
}

RFdiff1TrajectoryOutput RFdiff1Engine::sample_trajectory(const float* xyz_init_bb,
                                                         const float* seq_init_onehot,
                                                         const int32_t* idx_rf,
                                                         const uint8_t* diffusion_mask,
                                                         const float* hotspots,
                                                         int L,
                                                         const rfantibody::ReverseDiffuserParams& diff_params,
                                                         uint64_t seed,
                                                         bool use_cuda_graph) {
    const auto& cfg = engine_.config();
    int d_t1d = cfg.d_t1d;
    int d_t2d = cfg.d_t2d;
    int T = diff_params.T;
    size_t LL = static_cast<size_t>(L) * static_cast<size_t>(L);

    ensure_t2d_buffers(L, d_t2d);

    bool has_motif = false;
    if (diffusion_mask) {
        for (int i = 0; i < L; ++i) {
            if (diffusion_mask[i]) {
                has_motif = true;
                break;
            }
        }
    }

    // Constant MSA inputs matching RosettaCommons/RFdiffusion/rfdiffusion/inference/model_runners.py:599-612
    std::vector<float> msa_lat(static_cast<size_t>(L) * 48, 0.0f);
    std::vector<float> msa_full(static_cast<size_t>(L) * 25, 0.0f);
    for (int i = 0; i < L; ++i) {
        for (int c = 0; c < 22; ++c) {
            float v = seq_init_onehot[i * 22 + c];
            msa_lat[i * 48 + c] = v;
            msa_lat[i * 48 + 22 + c] = v;
            msa_full[i * 25 + c] = v;
        }
    }
    if (L > 0) {
        msa_lat[0 * 48 + 46] = 1.0f;
        msa_lat[(L - 1) * 48 + 47] = 1.0f;
        msa_full[0 * 25 + 23] = 1.0f;
        msa_full[(L - 1) * 25 + 24] = 1.0f;
    }

    // Build constant 21-class sequence for t1d (mapping mask token 21 -> 20)
    std::vector<float> seq_t1d_21(static_cast<size_t>(L) * 21, 0.0f);
    for (int i = 0; i < L; ++i) {
        for (int c = 0; c < 21; ++c) {
            seq_t1d_21[i * 21 + c] = seq_init_onehot[i * 22 + c];
        }
        if (seq_init_onehot[i * 22 + 21] > 0.5f) {
            seq_t1d_21[i * 21 + 20] = 1.0f;
        }
    }

    std::vector<float> x_t(xyz_init_bb, xyz_init_bb + static_cast<size_t>(L) * 9);
    std::vector<float> x_t_next(static_cast<size_t>(L) * 9);
    std::vector<float> t1d(static_cast<size_t>(L) * d_t1d, 0.0f);
    std::vector<float> t2d(LL * d_t2d, 0.0f);
    std::vector<float> xyz_t_ca(static_cast<size_t>(L) * 3, 0.0f);
    std::vector<float> alpha_t(static_cast<size_t>(L) * 30, 0.0f);
    std::vector<uint8_t> dmask_vec(L, 0);
    if (diffusion_mask) {
        dmask_vec.assign(diffusion_mask, diffusion_mask + L);
    }

    RFdiff1TrajectoryOutput result;
    for (int t = T; t >= 1; --t) {
        float timestep = 1.0f - static_cast<float>(t) / static_cast<float>(T);
        for (int i = 0; i < L; ++i) {
            float* r = t1d.data() + static_cast<size_t>(i) * d_t1d;
            for (int c = 0; c < d_t1d; ++c) r[c] = 0.0f;
            for (int c = 0; c < 21; ++c) r[c] = seq_t1d_21[i * 21 + c];
            r[21] = dmask_vec[i] ? 1.0f : timestep;
            if (d_t1d >= 24 && hotspots) {
                r[22] = 0.0f;
                r[23] = hotspots[i];
            } else if (d_t1d == 23 && hotspots) {
                r[22] = hotspots[i];
            }
        }

        compute_rfdiff1_alpha_t_host(x_t.data(), seq_init_onehot, L, alpha_t);

        rfantibody::RFdiffStepInputs in{};
        in.L = L;
        in.msa_latent = msa_lat.data();
        in.msa_full = msa_full.data();
        in.seq_onehot = seq_init_onehot;
        in.xyz_in_bb = x_t.data();
        in.idx = idx_rf;
        in.t1d = t1d.data();
        in.t2d = t2d.data();
        in.xyz_t_ca = xyz_t_ca.data();
        in.alpha_t = alpha_t.data();
        in.msa_prev = nullptr; // SelfConditioning never passes msa_prev
        in.motif_mask = dmask_vec.data();

        auto step_out = engine_.forward_step(in, use_cuda_graph, nullptr);

        if (t > 1) {
            // Update SelfConditioning template from px0 on Metal GPU (unified memory)
            std::memcpy(d_px0_tmp_.ptr<float>(), step_out.px0_bb.data(),
                        static_cast<size_t>(L) * 9 * sizeof(float));
            t2d_arena_.set_used(t2d_base_offset_);
            engine_.ctx().begin_batch();
            compute_xyz_to_t2d_general_metal(engine_.ctx(), d_px0_tmp_, d_t2d_tmp_, L, d_t2d, t2d_arena_);
            engine_.ctx().commit_and_wait();
            std::memcpy(t2d.data(), d_t2d_tmp_.ptr<float>(), LL * static_cast<size_t>(d_t2d) * sizeof(float));

            for (int i = 0; i < L; ++i) {
                xyz_t_ca[i * 3 + 0] = step_out.px0_bb[i * 9 + 3];
                xyz_t_ca[i * 3 + 1] = step_out.px0_bb[i * 9 + 4];
                xyz_t_ca[i * 3 + 2] = step_out.px0_bb[i * 9 + 5];
            }

            // Center px0 at origin for unconditional design (no motif anchor)
            std::vector<float> px0_step = step_out.px0_bb;
            if (!has_motif && L > 0) {
                double com[3] = {0.0, 0.0, 0.0};
                for (int i = 0; i < L; ++i) {
                    com[0] += px0_step[i * 9 + 3];
                    com[1] += px0_step[i * 9 + 4];
                    com[2] += px0_step[i * 9 + 5];
                }
                com[0] /= L;
                com[1] /= L;
                com[2] /= L;
                for (int i = 0; i < L; ++i) {
                    for (int a = 0; a < 3; ++a) {
                        px0_step[i * 9 + a * 3 + 0] -= static_cast<float>(com[0]);
                        px0_step[i * 9 + a * 3 + 1] -= static_cast<float>(com[1]);
                        px0_step[i * 9 + a * 3 + 2] -= static_cast<float>(com[2]);
                    }
                }
            }

            rfantibody::reverse_diffusion_step_host(
                x_t.data(), px0_step.data(), dmask_vec.data(), L, t, diff_params,
                seed ^ (static_cast<uint64_t>(t) * 0x9e3779b97f4a7c15ULL),
                x_t_next.data());
            x_t.swap(x_t_next);
        } else {
            result.final_bb = std::move(step_out.px0_bb);
            result.plddt = std::move(step_out.plddt);
            result.mean_plddt = step_out.mean_plddt;
        }
    }

    return result;
}

}  // namespace rfdiff1
}  // namespace vprot
