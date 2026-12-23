#include "rfdiff1_engine.cuh"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <unordered_map>

namespace vprot {
namespace rfdiff1 {

namespace {

__device__ inline float dev_dot3_r1(float ax, float ay, float az, float bx, float by, float bz) {
    return ax * bx + ay * by + az * bz;
}

__device__ inline float dev_dih_r1(float ax, float ay, float az,
                                   float bx, float by, float bz,
                                   float cx, float cy, float cz,
                                   float dx, float dy, float dz) {
    float b0x = ax - bx, b0y = ay - by, b0z = az - bz;
    float b1x = cx - bx, b1y = cy - by, b1z = cz - bz;
    float b2x = dx - cx, b2y = dy - cy, b2z = dz - cz;
    float n1 = sqrtf(b1x * b1x + b1y * b1y + b1z * b1z) + 1e-8f;
    b1x /= n1; b1y /= n1; b1z /= n1;
    float d01 = dev_dot3_r1(b0x, b0y, b0z, b1x, b1y, b1z);
    float d21 = dev_dot3_r1(b2x, b2y, b2z, b1x, b1y, b1z);
    float vx = b0x - d01 * b1x, vy = b0y - d01 * b1y, vz = b0z - d01 * b1z;
    float wx = b2x - d21 * b1x, wy = b2y - d21 * b1y, wz = b2z - d21 * b1z;
    float x = dev_dot3_r1(vx, vy, vz, wx, wy, wz);
    float crx = b1y * vz - b1z * vy;
    float cry = b1z * vx - b1x * vz;
    float crz = b1x * vy - b1y * vx;
    float y = dev_dot3_r1(crx, cry, crz, wx, wy, wz);
    return atan2f(y, x);
}

__device__ inline float dev_ang_r1(float ax, float ay, float az,
                                   float bx, float by, float bz,
                                   float cx, float cy, float cz) {
    float vx = ax - bx, vy = ay - by, vz = az - bz;
    float wx = cx - bx, wy = cy - by, wz = cz - bz;
    float nv = sqrtf(vx * vx + vy * vy + vz * vz) + 1e-8f;
    float nw = sqrtf(wx * wx + wy * wy + wz * wz) + 1e-8f;
    float cs = dev_dot3_r1(vx / nv, vy / nv, vz / nv, wx / nw, wy / nw, wz / nw);
    cs = fminf(fmaxf(cs, -1.0f), 1.0f);
    return acosf(cs);
}

__global__ void xyz_to_t2d_general_kernel(const float* __restrict__ xyz, // [L, 3, 3]
                                          const float* __restrict__ cb,  // [L, 3]
                                          float* __restrict__ t2d,       // [L, L, d_t2d]
                                          int L,
                                          int d_t2d) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= L * L) return;
    int i = p / L;
    int j = p % L;
    float* out = t2d + static_cast<size_t>(p) * d_t2d;
    for (int c = 0; c < d_t2d; ++c) out[c] = 0.0f;

    float cbi_x = cb[i * 3 + 0], cbi_y = cb[i * 3 + 1], cbi_z = cb[i * 3 + 2];
    float cbj_x = cb[j * 3 + 0], cbj_y = cb[j * 3 + 1], cbj_z = cb[j * 3 + 2];
    float dx = cbi_x - cbj_x, dy = cbi_y - cbj_y, dz = cbi_z - cbj_z;
    float d = (i == j) ? 999.9f : sqrtf(dx * dx + dy * dy + dz * dz);
    if (isnan(d) || d >= 20.0f) d = 999.9f;

    int bin = 36;
    if (d < 20.0f) {
        for (int k = 0; k < 36; ++k) {
            if (d <= 2.5f + 0.5f * static_cast<float>(k)) {
                bin = k;
                break;
            }
        }
    }
    out[bin] = 1.0f;

    if (d < 20.0f) {
        const float* xi = xyz + i * 9;
        const float* xj = xyz + j * 9;
        float omega = dev_dih_r1(xi[3], xi[4], xi[5], cbi_x, cbi_y, cbi_z, cbj_x, cbj_y, cbj_z, xj[3], xj[4], xj[5]);
        float theta = dev_dih_r1(xi[0], xi[1], xi[2], xi[3], xi[4], xi[5], cbi_x, cbi_y, cbi_z, cbj_x, cbj_y, cbj_z);
        float phi = dev_ang_r1(xi[3], xi[4], xi[5], cbi_x, cbi_y, cbi_z, cbj_x, cbj_y, cbj_z);
        out[37] = isnan(omega) ? 0.0f : sinf(omega);
        out[38] = isnan(theta) ? 0.0f : sinf(theta);
        out[39] = isnan(phi) ? 0.0f : sinf(phi);
        out[40] = isnan(omega) ? 0.0f : cosf(omega);
        out[41] = isnan(theta) ? 0.0f : cosf(theta);
        out[42] = isnan(phi) ? 0.0f : cosf(phi);
    }
    if (d_t2d > 43) out[43] = 1.0f;
}

} // namespace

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

void compute_xyz_to_t2d_general_gpu(const float* d_xyz_bb,
                                    float* d_t2d_out,
                                    int L,
                                    int d_t2d,
                                    cudaStream_t stream) {
    float* d_cb = nullptr;
    HIP_CHECK(hipMalloc(&d_cb, static_cast<size_t>(L) * 3 * sizeof(float)));
    rfantibody::rf_get_cb_kernel<<<(L + 255) / 256, 256, 0, stream>>>(d_xyz_bb, d_cb, L, 3);
    xyz_to_t2d_general_kernel<<<(L * L + 255) / 256, 256, 0, stream>>>(d_xyz_bb, d_cb, d_t2d_out, L, d_t2d);
    HIP_CHECK(hipStreamSynchronize(stream));
    HIP_CHECK(hipFree(d_cb));
}

RFdiff1Engine::~RFdiff1Engine() {
    free_t2d_buffers();
}

void RFdiff1Engine::free_t2d_buffers() {
    if (d_px0_tmp_) { (void)hipFree(d_px0_tmp_); d_px0_tmp_ = nullptr; }
    if (d_t2d_tmp_) { (void)hipFree(d_t2d_tmp_); d_t2d_tmp_ = nullptr; }
    t2d_cap_L_ = 0;
    t2d_cap_D_ = 0;
}

void RFdiff1Engine::ensure_t2d_buffers(int L, int d_t2d) {
    if (L <= t2d_cap_L_ && d_t2d <= t2d_cap_D_ && d_px0_tmp_ && d_t2d_tmp_) return;
    free_t2d_buffers();
    HIP_CHECK(hipMalloc(&d_px0_tmp_, static_cast<size_t>(L) * 9 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_t2d_tmp_, static_cast<size_t>(L) * L * d_t2d * sizeof(float)));
    t2d_cap_L_ = L;
    t2d_cap_D_ = d_t2d;
}

void RFdiff1Engine::load_weights(const std::string& cudw_path, bool fast_mode) {
    rfantibody::RFdiffConfig cfg = detect_rfdiff1_config(cudw_path);
    engine_.load_weights(cudw_path, cfg, fast_mode);
}

size_t RFdiff1Engine::trim_scratch() {
    free_t2d_buffers();
    return engine_.trim_scratch();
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
    size_t LL = static_cast<size_t>(L) * L;

    // Guard short trajectories (e.g. smoke tests with T < 15) where unscaled
    // beta_T = b_T * (200 / T) >= 1.0 would make sqrt(1 - beta_t) = NaN in
    // reverse_diffusion_step_host. Leaves standard T >= 15 trajectories bit-exact.
    rfantibody::ReverseDiffuserParams eff_diff_params = diff_params;
    if (T > 0) {
        double raw_bT = static_cast<double>(eff_diff_params.b_T) * (200.0 / static_cast<double>(T));
        if (raw_bT >= 0.99) {
            double scale = 0.95 / raw_bT;
            eff_diff_params.b_0 = static_cast<float>(eff_diff_params.b_0 * scale);
            eff_diff_params.b_T = static_cast<float>(eff_diff_params.b_T * scale);
        }
    }

    ensure_t2d_buffers(L, d_t2d);

    bool has_motif = false;
    if (diffusion_mask) {
        for (int i = 0; i < L; ++i) {
            if (diffusion_mask[i]) { has_motif = true; break; }
        }
    }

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
        in.msa_prev = nullptr;
        in.motif_mask = dmask_vec.data();

        auto step_out = engine_.forward_step(in, use_cuda_graph, nullptr);

        if (t > 1) {
            HIP_CHECK(hipMemcpyAsync(d_px0_tmp_, step_out.px0_bb.data(),
                                     static_cast<size_t>(L) * 9 * sizeof(float),
                                     hipMemcpyHostToDevice, engine_.stream()));
            compute_xyz_to_t2d_general_gpu(d_px0_tmp_, d_t2d_tmp_, L, d_t2d, engine_.stream());
            HIP_CHECK(hipMemcpyAsync(t2d.data(), d_t2d_tmp_,
                                     LL * d_t2d * sizeof(float),
                                     hipMemcpyDeviceToHost, engine_.stream()));
            HIP_CHECK(hipStreamSynchronize(engine_.stream()));

            for (int i = 0; i < L; ++i) {
                xyz_t_ca[i * 3 + 0] = step_out.px0_bb[i * 9 + 3];
                xyz_t_ca[i * 3 + 1] = step_out.px0_bb[i * 9 + 4];
                xyz_t_ca[i * 3 + 2] = step_out.px0_bb[i * 9 + 5];
            }

            std::vector<float> px0_step = step_out.px0_bb;
            if (!has_motif && L > 0) {
                double com[3] = {0.0, 0.0, 0.0};
                for (int i = 0; i < L; ++i) {
                    com[0] += px0_step[i * 9 + 3];
                    com[1] += px0_step[i * 9 + 4];
                    com[2] += px0_step[i * 9 + 5];
                }
                com[0] /= L; com[1] /= L; com[2] /= L;
                for (int i = 0; i < L; ++i) {
                    for (int a = 0; a < 3; ++a) {
                        px0_step[i * 9 + a * 3 + 0] -= static_cast<float>(com[0]);
                        px0_step[i * 9 + a * 3 + 1] -= static_cast<float>(com[1]);
                        px0_step[i * 9 + a * 3 + 2] -= static_cast<float>(com[2]);
                    }
                }
            }

            rfantibody::reverse_diffusion_step_host(
                x_t.data(), px0_step.data(), dmask_vec.data(), L, t, eff_diff_params,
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

} // namespace rfdiff1
} // namespace vprot
