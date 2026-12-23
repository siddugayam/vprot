#include "genie3_metal.hpp"

#include <dispatch/dispatch.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>

extern "C" {
void ssyevd_(char* jobz, char* uplo, int* n, float* a, int* lda,
             float* w, float* work, int* lwork, int* iwork, int* liwork, int* info);
}

namespace vprot {
namespace metal {
extern const char* GENIE3_METAL_MSL;
}  // namespace metal
}  // namespace vprot

namespace vprot {
namespace genie3 {

using namespace vprot::metal;

namespace {

inline MetalSlice as_slice(const MetalBuffer& b) {
    return MetalSlice{b.mtl_buf, b.cpu_ptr, 0, b.bytes};
}

inline size_t align16(size_t n) {
    return (n + 15u) & ~size_t(15u);
}

struct LayerNormParams {
    uint32_t rows;
    uint32_t D;
    float eps;
    int32_t has_gamma;
    int32_t has_beta;
    int32_t has_mask;
};

struct ElemParams {
    uint64_t total;
    uint64_t cond_stride;
};

struct PhiloxParams {
    uint64_t n;
    uint64_t seed;
    uint64_t subseq;
};

struct PairStaticParams {
    int32_t N;
};

struct AssemblePairParams {
    int32_t B;
    int32_t N;
    int32_t G;
};

struct PadSliceParams {
    int32_t B;
    int32_t N;
    int32_t G;
    int32_t C;
};

struct MaskDimsParams {
    int32_t B;
    int32_t N;
    int32_t C;
};

struct TotParams {
    uint64_t tot;
};

struct IpaPairTermParams {
    int32_t B;
    int32_t N;
    int32_t Fw;
    int32_t pair_offset;
};

struct IpaDimsParams {
    int32_t B;
    int32_t N;
};

struct BnParams {
    uint64_t BN;
};

struct DdimStepParams {
    int32_t B;
    int32_t N;
    float sqrt_ac_s;
    float sqrt_1m_ac_s;
    float sqrt_ac_t;
    float dir_coeff;
    float noise_coeff;
    int32_t has_noise;
    int32_t is_final;
};

struct DdpmStepParams {
    int32_t B;
    int32_t N;
    float inv_sqrt_alpha_s;
    float w_z;
    float noise_coeff;
    int32_t has_noise;
    int32_t is_final;
};

struct NoiseT1Params {
    int32_t B;
    int32_t N;
    float sqrt_ac1;
    float sqrt_1m_ac1;
};

inline float sinusoidal_elem_host(int v, int max_n, int D, int d) {
    constexpr double kPi = 3.14159265358979323846;
    if ((d & 1) == 0) {
        double div = std::pow(static_cast<double>(max_n), (2.0 * d) / static_cast<double>(D));
        return static_cast<float>(std::cos(static_cast<double>(v) * kPi / div));
    } else {
        double div = std::pow(static_cast<double>(max_n), (2.0 * (d + 1)) / static_cast<double>(D));
        return static_cast<float>(std::sin(static_cast<double>(v) * kPi / div));
    }
}

inline void normalize3_eps_host(float x, float y, float z, float& ox, float& oy, float& oz) {
    #pragma STDC FP_CONTRACT OFF
    float n = std::sqrt((x * x + y * y) + z * z);
    float d = std::max(n, 1e-12f);
    ox = x / d;
    oy = y / d;
    oz = z / d;
}

inline float cross_elem_host(float a1, float b2, float a2, float b1) {
    return std::fmaf(a1, b2, -(a2 * b1));
}

}  // namespace

// ============================================================================
// Lifecycle, Schedule & Weight Loading
// ============================================================================

Genie3Engine::Genie3Engine() = default;
Genie3Engine::~Genie3Engine() = default;

void Genie3Engine::init_schedule() {
    const int T = cfg_.n_timestep;  // 1000
    const int steps = T + 1;        // 1001
    constexpr double kPi = 3.14159265358979323846;

    std::vector<double> ac_raw(steps);
    for (int i = 0; i < steps; ++i) {
        double c = std::cos((static_cast<double>(i) / static_cast<double>(steps)) * kPi * 0.5);
        ac_raw[i] = c * c;
    }
    double ac0 = ac_raw[0];
    for (int i = 0; i < steps; ++i) ac_raw[i] /= ac0;

    sched_.betas.resize(steps);
    sched_.betas[0] = 0.0f;
    for (int i = 0; i < T; ++i) {
        double b = 1.0 - (ac_raw[i + 1] / ac_raw[i]);
        b = std::max(0.0, std::min(0.999, b));
        sched_.betas[i + 1] = static_cast<float>(b);
    }

    sched_.alphas.resize(steps);
    sched_.alphas_cumprod.resize(steps);
    sched_.one_minus_ac.resize(steps);
    sched_.sqrt_betas.resize(steps);
    sched_.sqrt_alphas.resize(steps);
    sched_.sqrt_ac.resize(steps);
    sched_.sqrt_1m_ac.resize(steps);

    double cum = 1.0;
    for (int i = 0; i < steps; ++i) {
        float a = 1.0f - sched_.betas[i];
        sched_.alphas[i] = a;
        cum *= static_cast<double>(a);
        float ac = static_cast<float>(cum);
        sched_.alphas_cumprod[i] = ac;
        sched_.one_minus_ac[i] = 1.0f - ac;
        sched_.sqrt_betas[i] = std::sqrt(sched_.betas[i]);
        sched_.sqrt_alphas[i] = std::sqrt(a);
        sched_.sqrt_ac[i] = std::sqrt(ac);
        sched_.sqrt_1m_ac[i] = std::sqrt(1.0f - ac);
    }
}

Genie3Engine::LinearWB Genie3Engine::load_lin(const std::string& prefix, bool has_bias) {
    LinearWB lw;
    const auto& tv = slab_.get(prefix + ".weight");
    if (tv.shape.size() != 2) {
        throw std::runtime_error("Expected 2D linear weight: " + prefix);
    }
    lw.out_dim = static_cast<int>(tv.shape[0]);
    lw.in_dim = static_cast<int>(tv.shape[1]);
    lw.w = tv.slice;
    if (fast_mode_ && slab_.has_f16()) {
        lw.w16 = slab_.f16(prefix + ".weight");
    }
    if (has_bias) {
        lw.b = slab_.f32(prefix + ".bias");
    }
    return lw;
}

Genie3Engine::LayerNormWB Genie3Engine::load_ln(const std::string& prefix) {
    LayerNormWB ln;
    const auto& tv = slab_.get(prefix + ".weight");
    ln.dim = static_cast<int>(tv.shape[0]);
    ln.w = tv.slice;
    ln.b = slab_.f32(prefix + ".bias");
    return ln;
}

Genie3Engine::TriMulWeights Genie3Engine::load_trimul(const std::string& prefix) {
    TriMulWeights tm;
    tm.a_p = load_lin(prefix + ".linear_a_p", true);
    tm.a_g = load_lin(prefix + ".linear_a_g", true);
    tm.b_p = load_lin(prefix + ".linear_b_p", true);
    tm.b_g = load_lin(prefix + ".linear_b_g", true);
    tm.g = load_lin(prefix + ".linear_g", true);
    tm.z = load_lin(prefix + ".linear_z", true);
    tm.ln_in = load_ln(prefix + ".layer_norm_in");
    tm.ln_out = load_ln(prefix + ".layer_norm_out");
    return tm;
}

Genie3Engine::StructTransitionWeights Genie3Engine::load_strans(const std::string& prefix) {
    StructTransitionWeights st;
    st.l1 = load_lin(prefix + ".layers.0.linear_1", true);
    st.l2 = load_lin(prefix + ".layers.0.linear_2", true);
    st.l3 = load_lin(prefix + ".layers.0.linear_3", true);
    st.ln = load_ln(prefix + ".layer_norm");
    return st;
}

void Genie3Engine::load_weights(const std::string& weights_path, bool fast_mode) {
    fast_mode_ = fast_mode;
    bool exact_math = !fast_mode_;

    if (!shader_loaded_ || shader_exact_ != exact_math) {
        ctx_.register_source("genie3_metal", GENIE3_METAL_MSL, exact_math);
        shader_loaded_ = true;
        shader_exact_ = exact_math;
    }

    slab_.load(weights_path);
    if (fast_mode_) {
        slab_.build_f16_shadow();
    }

    cfg_ = Genie3Config{};
    if (slab_.has("meta.config")) {
        const auto& tv = slab_.get("meta.config");
        const int32_t* meta = tv.slice.ptr<int32_t>();
        int64_t cnt = tv.numel();
        if (cnt >= 12) {
            cfg_.c_s = meta[0];
            cfg_.c_z = meta[1];
            cfg_.n_pair_layers = meta[2];
            cfg_.n_struct_layers = meta[3];
            cfg_.n_global_token = meta[4];
            cfg_.n_head_ipa = meta[5];
            cfg_.c_hidden_ipa = meta[6];
            cfg_.n_qk_point = meta[7];
            cfg_.n_v_point = meta[8];
            cfg_.n_timestep = meta[9];
            cfg_.c_s_input = meta[10];
            cfg_.c_seq_hidden = meta[11];
        }
    }
    if (cfg_.c_s != 384 || cfg_.c_z != 128 || cfg_.n_head_ipa != 12 ||
        cfg_.c_hidden_ipa != 16 || cfg_.n_qk_point != 4 || cfg_.n_v_point != 8) {
        throw std::runtime_error("Unsupported Genie 3 config dimensions in " + weights_path);
    }

    single_linear_ = load_lin("single_feature_net.linear", false);
    pair_zi_ = load_lin("pair_feature_net.linear_zi", false);
    pair_zj_ = load_lin("pair_feature_net.linear_zj", false);
    pair_relpos_ = load_lin("pair_feature_net.relpos_embedder.linear_relpos", false);
    pair_template_ = load_lin("pair_feature_net.linear_template", false);
    pair_cond_template_ = load_lin("pair_feature_net.linear_cond_template", false);

    latent_blocks_.resize(cfg_.n_pair_layers);
    for (int l = 0; l < cfg_.n_pair_layers; ++l) {
        std::string p = "pair_transform_net.net." + std::to_string(l);
        auto& b = latent_blocks_[l];
        b.ipa.q = load_lin(p + ".ipa.linear_q", true);
        b.ipa.kv = load_lin(p + ".ipa.linear_kv", true);
        b.ipa.b = load_lin(p + ".ipa.linear_b", true);
        b.ipa.out = load_lin(p + ".ipa.linear_out", true);
        b.ipa_ln = load_ln(p + ".ipa_layer_norm");
        b.ipa_trans = load_strans(p + ".ipa_transition");
        b.linear_pi = load_lin(p + ".linear_pi", false);
        b.linear_pj = load_lin(p + ".linear_pj", false);
        b.linear_p = load_lin(p + ".linear_p", false);
        b.tri_mul_out = load_trimul(p + ".tri_mul_out");
        b.tri_mul_in = load_trimul(p + ".tri_mul_in");
        b.pair_trans.ln = load_ln(p + ".pair_transition.layer_norm");
        b.pair_trans.l1 = load_lin(p + ".pair_transition.linear_1", true);
        b.pair_trans.l2 = load_lin(p + ".pair_transition.linear_2", true);
    }

    seq_l0_ = load_lin("sequence_net.net.0", false);
    seq_l2_ = load_lin("sequence_net.net.2", false);
    seq_l4_ = load_lin("sequence_net.net.4", false);

    gamma_buf_.allocate(static_cast<size_t>(cfg_.n_struct_layers) * cfg_.n_head_ipa * sizeof(float));
    float* gptr = gamma_buf_.data<float>();
    const double pt_scale = std::sqrt(1.0 / (3.0 * (cfg_.n_qk_point * 9.0 / 2.0)));

    struct_layers_.resize(cfg_.n_struct_layers);
    for (int l = 0; l < cfg_.n_struct_layers; ++l) {
        std::string p = "structure_net.net." + std::to_string(l);
        auto& sl = struct_layers_[l];
        sl.ipa.q = load_lin(p + ".ipa.linear_q", true);
        sl.ipa.kv = load_lin(p + ".ipa.linear_kv", true);
        sl.ipa.q_pts = load_lin(p + ".ipa.linear_q_points", true);
        sl.ipa.kv_pts = load_lin(p + ".ipa.linear_kv_points", true);
        sl.ipa.b = load_lin(p + ".ipa.linear_b", true);
        sl.ipa.out = load_lin(p + ".ipa.linear_out", true);
        const float* hw = slab_.f32(p + ".ipa.head_weights").ptr<float>();
        for (int h = 0; h < cfg_.n_head_ipa; ++h) {
            float x = hw[h];
            float sp = (x > 20.0f) ? x : std::log1pf(std::exp(x));
            gptr[static_cast<size_t>(l) * cfg_.n_head_ipa + h] =
                static_cast<float>(static_cast<double>(sp) * pt_scale);
        }
        sl.ipa.gamma = as_slice(gamma_buf_).subslice(
            static_cast<size_t>(l) * cfg_.n_head_ipa * sizeof(float),
            static_cast<size_t>(cfg_.n_head_ipa) * sizeof(float));
        sl.ipa_ln = load_ln(p + ".ipa_layer_norm");
        sl.trans = load_strans(p + ".transition");
        sl.bb_update = load_lin(p + ".bb_update.linear", true);
    }

    init_schedule();
    loaded_ = true;
}

MetalMemStats Genie3Engine::vmm_stats() const {
    MetalMemStats c = cond_arena_.stats();
    MetalMemStats s = scratch_arena_.stats();
    MetalMemStats f = f16_arena_.stats();
    MetalMemStats out{};
    out.vmm_active = false;
    out.virtual_reserved_bytes = c.virtual_reserved_bytes + s.virtual_reserved_bytes + f.virtual_reserved_bytes;
    out.physical_mapped_bytes = c.physical_mapped_bytes + s.physical_mapped_bytes + f.physical_mapped_bytes;
    out.high_water_bytes = c.high_water_bytes + s.high_water_bytes + f.high_water_bytes;
    out.used_bytes = c.used_bytes + s.used_bytes + f.used_bytes;
    return out;
}

double Genie3Engine::trim() {
    cur_N_ = 0;
    size_t freed_extra = 0;
    if (io_cap_B_ > 0 && io_cap_N_ > 0) {
        freed_extra += d_io_s_in_1_.bytes + d_io_frames_.bytes + d_io_frames_work_.bytes +
                       d_io_quats_.bytes + d_io_xl_out_.bytes + d_io_ai_out_.bytes;
        d_io_s_in_1_.release();
        d_io_frames_.release();
        d_io_frames_work_.release();
        d_io_quats_.release();
        d_io_xl_out_.release();
        d_io_ai_out_.release();
        io_cap_B_ = 0;
        io_cap_N_ = 0;
    }
    cond_arena_.reset();
    scratch_arena_.reset();
    f16_arena_.reset();
    size_t reclaimed = cond_arena_.trim_physical(0) + scratch_arena_.trim_physical(0) +
                       f16_arena_.trim_physical(0) + freed_extra;
    return static_cast<double>(reclaimed) / (1024.0 * 1024.0);
}

// ============================================================================
// Primitive Dispatch Helpers
// ============================================================================

void Genie3Engine::linear_op(const MetalSlice& X, const LinearWB& lw, const MetalSlice& Y,
                             size_t M, int act, float beta, bool apply_bias) {
    if (M == 0) return;
    PrecisionMode mode = fast_mode_ ? PrecisionMode::Fast : PrecisionMode::Exact;
    const MetalSlice* b_ptr = (apply_bias && lw.b.valid()) ? &lw.b : nullptr;
    ctx_.linear(static_cast<int>(M), lw.out_dim, lw.in_dim, X, lw.w,
                (fast_mode_ && lw.w16.valid()) ? &lw.w16 : nullptr,
                b_ptr, Y, mode,
                fast_mode_ ? &f16_arena_ : nullptr,
                act, beta);
}

void Genie3Engine::layernorm_op(const MetalSlice& X, const LayerNormWB& ln,
                                const MetalSlice& Y, size_t rows) {
    if (rows == 0) return;
    uint32_t threads = (ln.dim <= 128) ? 128u : 256u;
    LayerNormParams p{
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(ln.dim),
        1e-5f,
        ln.w.valid() ? 1 : 0,
        ln.b.valid() ? 1 : 0,
        0,
    };
    ctx_.dispatch_grid("layernorm_f32_kernel",
                       static_cast<uint32_t>(rows), 1, 1,
                       threads, 1, 1,
                       {{X, 0}, {ln.w, 1}, {ln.b, 2}, {Y, 3}},
                       &p, sizeof(p), 4,
                       align16(threads * sizeof(float)));
}

void Genie3Engine::add_inplace_op(const MetalSlice& dst, const MetalSlice& src, size_t n) {
    ElemParams p{static_cast<uint64_t>(n), 0};
    ctx_.dispatch_1d("add_inplace_kernel", n, 256, {{dst, 0}, {src, 1}}, &p, sizeof(p), 2);
}

void Genie3Engine::run_trimul_resadd(const MetalSlice& d_z, const MetalSlice& d_pair_mask,
                                     const TriMulWeights& tm, int B, int N, bool outgoing) {
    MetalArenaScope sc(scratch_arena_);
    const int C = 128;
    const size_t NN = static_cast<size_t>(N) * N;
    const size_t BNN = static_cast<size_t>(B) * NN;
    const size_t tot = BNN * C;

    MetalSlice z_ln = scratch_arena_.alloc<float>(tot);
    MetalSlice ap = scratch_arena_.alloc<float>(tot);
    MetalSlice ag = scratch_arena_.alloc<float>(tot);
    MetalSlice bp = scratch_arena_.alloc<float>(tot);
    MetalSlice bg = scratch_arena_.alloc<float>(tot);
    MetalSlice C_c = scratch_arena_.alloc<float>(tot);

    layernorm_op(d_z, tm.ln_in, z_ln, BNN);
    linear_op(z_ln, tm.a_p, ap, BNN);
    linear_op(z_ln, tm.a_g, ag, BNN);
    linear_op(z_ln, tm.b_p, bp, BNN);
    linear_op(z_ln, tm.b_g, bg, BNN);

    MaskDimsParams md{B, N, C};
    bool use_f16_bmm = fast_mode_ && (N >= 32) && ((N & 1) == 0);
    if (use_f16_bmm) {
        MetalSlice A_c = scratch_arena_.alloc<uint16_t>(tot);
        MetalSlice B_c = scratch_arena_.alloc<uint16_t>(tot);
        ctx_.dispatch_1d("genie3_trimul_gate_transpose_f16_kernel", tot, 256,
                         {{ap, 0}, {ag, 1}, {bp, 2}, {bg, 3}, {d_pair_mask, 4}, {A_c, 5}, {B_c, 6}},
                         &md, sizeof(md), 7);
        // Outgoing: C = A @ B^T (transA=false, transB=true)
        // Incoming: C = A^T @ B (transA=true, transB=false)
        ctx_.gemm_batched(B * C, !outgoing, outgoing, N, N, N,
                          A_c, NN, B_c, NN, C_c, NN, 1.0f, 0.0f, true);
    } else {
        MetalSlice A_c = scratch_arena_.alloc<float>(tot);
        MetalSlice B_c = scratch_arena_.alloc<float>(tot);
        ctx_.dispatch_1d("genie3_trimul_gate_transpose_f32_kernel", tot, 256,
                         {{ap, 0}, {ag, 1}, {bp, 2}, {bg, 3}, {d_pair_mask, 4}, {A_c, 5}, {B_c, 6}},
                         &md, sizeof(md), 7);
        ctx_.gemm_batched(B * C, !outgoing, outgoing, N, N, N,
                          A_c, NN, B_c, NN, C_c, NN, 1.0f, 0.0f, false);
    }

    // Reuse ap/ag/bp/bg
    ctx_.dispatch_1d("genie3_trimul_untranspose_kernel", tot, 256,
                     {{C_c, 0}, {ap, 1}}, &md, sizeof(md), 2);
    layernorm_op(ap, tm.ln_out, ag, BNN);
    linear_op(ag, tm.z, bp, BNN);
    linear_op(z_ln, tm.g, bg, BNN);
    TotParams tp{static_cast<uint64_t>(tot)};
    ctx_.dispatch_1d("genie3_trimul_out_gate_resadd_kernel", tot, 256,
                     {{d_z, 0}, {bp, 1}, {bg, 2}}, &tp, sizeof(tp), 3);
}

void Genie3Engine::run_pair_transition_resadd(const MetalSlice& d_z, const MetalSlice& d_pair_mask,
                                              const PairTransitionWeights& pt, int B, int N) {
    MetalArenaScope sc(scratch_arena_);
    const size_t BNN = static_cast<size_t>(B) * N * N;
    const size_t tot = BNN * 128;

    MetalSlice z_ln = scratch_arena_.alloc<float>(BNN * 128);
    MetalSlice h = scratch_arena_.alloc<float>(BNN * 512);
    MetalSlice out = scratch_arena_.alloc<float>(BNN * 128);

    layernorm_op(d_z, pt.ln, z_ln, BNN);
    linear_op(z_ln, pt.l1, h, BNN, 1);  // fused bias + ReLU
    linear_op(h, pt.l2, out, BNN);
    add_inplace_op(d_z, out, tot);

    MaskDimsParams md{B, N, 128};
    ctx_.dispatch_1d("genie3_mask_pair_f32_kernel", tot, 256,
                     {{d_z, 0}, {d_pair_mask, 1}}, &md, sizeof(md), 2);
}

void Genie3Engine::run_structure_transition(const MetalSlice& d_s, const StructTransitionWeights& st,
                                            size_t rows) {
    MetalArenaScope sc(scratch_arena_);
    const int C = 384;
    MetalSlice h1 = scratch_arena_.alloc<float>(rows * C);
    MetalSlice h2 = scratch_arena_.alloc<float>(rows * C);

    linear_op(d_s, st.l1, h1, rows, 1);           // fused bias + ReLU
    linear_op(h1, st.l2, h2, rows, 1);            // fused bias + ReLU
    linear_op(h2, st.l3, d_s, rows, 0, 1.0f);     // d_s += l3(h2)
    layernorm_op(d_s, st.ln, d_s, rows);
}

void Genie3Engine::run_reduced_ipa_resadd(const MetalSlice& d_s, const MetalSlice& d_z,
                                          const MetalSlice& d_mask, const ReducedIPAWeights& w,
                                          int B, int N) {
    MetalArenaScope sc(scratch_arena_);
    const size_t BN = static_cast<size_t>(B) * N;
    const size_t BNN = BN * N;

    MetalSlice d_q = scratch_arena_.alloc<float>(BN * 192);
    MetalSlice d_kv = scratch_arena_.alloc<float>(BN * 384);
    MetalSlice d_b = scratch_arena_.alloc<float>(BNN * 12);
    MetalSlice d_att = scratch_arena_.alloc<float>(BN * 12 * N);
    MetalSlice d_cat = scratch_arena_.alloc<float>(BN * 1728);

    linear_op(d_s, w.q, d_q, BN);
    linear_op(d_s, w.kv, d_kv, BN);
    linear_op(d_z, w.b, d_b, BNN);

    IpaDimsParams idp{B, N};
    size_t n_warps = BN * 12;
    uint32_t groups = static_cast<uint32_t>((n_warps + 3) / 4);
    ctx_.dispatch_grid("genie3_reduced_ipa_attn_kernel", groups, 1, 1, 128, 1, 1,
                       {{d_q, 0}, {d_kv, 1}, {d_b, 2}, {d_mask, 3}, {d_att, 4}},
                       &idp, sizeof(idp), 5);
    ctx_.dispatch_grid("genie3_reduced_ipa_v_out_kernel", groups, 1, 1, 128, 1, 1,
                       {{d_att, 0}, {d_kv, 1}, {d_cat, 2}},
                       &idp, sizeof(idp), 3);

    IpaPairTermParams ptp{B, N, 1728, 192};
    ctx_.dispatch_grid("genie3_ipa_pair_term_kernel", static_cast<uint32_t>(BN), 1, 1, 128, 1, 1,
                       {{d_att, 0}, {d_z, 1}, {d_cat, 2}},
                       &ptp, sizeof(ptp), 3);

    linear_op(d_cat, w.out, d_s, BN, 0, 1.0f);
}

void Genie3Engine::run_full_ipa_resadd(const MetalSlice& d_s, const MetalSlice& d_z,
                                       const MetalSlice& d_frames, const MetalSlice& d_frame_mask,
                                       const FullIPAWeights& w, int B, int N) {
    MetalArenaScope sc(scratch_arena_);
    const size_t BN = static_cast<size_t>(B) * N;
    const size_t BNN = BN * N;

    MetalSlice d_q = scratch_arena_.alloc<float>(BN * 192);
    MetalSlice d_kv = scratch_arena_.alloc<float>(BN * 384);
    MetalSlice d_q_raw = scratch_arena_.alloc<float>(BN * 144);
    MetalSlice d_kv_raw = scratch_arena_.alloc<float>(BN * 432);
    MetalSlice d_q_pts = scratch_arena_.alloc<float>(BN * 144);
    MetalSlice d_k_pts = scratch_arena_.alloc<float>(BN * 144);
    MetalSlice d_v_pts = scratch_arena_.alloc<float>(BN * 288);
    MetalSlice d_b = scratch_arena_.alloc<float>(BNN * 12);
    MetalSlice d_att = scratch_arena_.alloc<float>(BN * 12 * N);
    MetalSlice d_cat = scratch_arena_.alloc<float>(BN * 2112);

    linear_op(d_s, w.q, d_q, BN);
    linear_op(d_s, w.kv, d_kv, BN);
    linear_op(d_s, w.q_pts, d_q_raw, BN);
    linear_op(d_s, w.kv_pts, d_kv_raw, BN);
    linear_op(d_z, w.b, d_b, BNN);

    BnParams bnp{static_cast<uint64_t>(BN)};
    ctx_.dispatch_grid("genie3_ipa_transform_points_kernel", static_cast<uint32_t>(BN), 1, 1, 192, 1, 1,
                       {{d_q_raw, 0}, {d_kv_raw, 1}, {d_frames, 2}, {d_q_pts, 3}, {d_k_pts, 4}, {d_v_pts, 5}},
                       &bnp, sizeof(bnp), 6);

    IpaDimsParams idp{B, N};
    size_t n_warps = BN * 12;
    uint32_t groups = static_cast<uint32_t>((n_warps + 3) / 4);
    ctx_.dispatch_grid("genie3_full_ipa_attn_kernel", groups, 1, 1, 128, 1, 1,
                       {{d_q, 0}, {d_kv, 1}, {d_q_pts, 2}, {d_k_pts, 3}, {d_b, 4},
                        {w.gamma, 5}, {d_frame_mask, 6}, {d_att, 7}},
                       &idp, sizeof(idp), 8);
    ctx_.dispatch_grid("genie3_full_ipa_scalar_point_out_kernel", groups, 1, 1, 128, 1, 1,
                       {{d_att, 0}, {d_kv, 1}, {d_v_pts, 2}, {d_frames, 3}, {d_cat, 4}},
                       &idp, sizeof(idp), 5);

    IpaPairTermParams ptp{B, N, 2112, 576};
    ctx_.dispatch_grid("genie3_ipa_pair_term_kernel", static_cast<uint32_t>(BN), 1, 1, 128, 1, 1,
                       {{d_att, 0}, {d_z, 1}, {d_cat, 2}},
                       &ptp, sizeof(ptp), 3);

    linear_op(d_cat, w.out, d_s, BN, 0, 1.0f);
}

// ============================================================================
// Exact Host Frenet Frames + Accelerate ssyevd_ Quaternions (Bit-exact w/ PyTorch)
// ============================================================================

void Genie3Engine::compute_frenet_and_quats_host(
    int B, int N,
    const float* coords,
    const int32_t* c_idx,
    const int32_t* l_idx,
    const int32_t* r_idx,
    const int32_t* tok_mask,
    const int32_t* trn_mask,
    const int32_t* rot_mask,
    float* frames_out,
    float* quats_out) {
    // 1. Frenet-Serret rigid frames [B, N, 12]
    for (int b = 0; b < B; ++b) {
        const float* x = coords + static_cast<size_t>(b) * N * 3;
        for (int i = 0; i < N; ++i) {
            float* fo = frames_out + (static_cast<size_t>(b) * N + i) * 12;
            float tm = (trn_mask[i] != 0) ? 1.0f : 0.0f;
            fo[9] = x[i * 3 + 0] * tm;
            fo[10] = x[i * 3 + 1] * tm;
            fo[11] = x[i * 3 + 2] * tm;
            if (tok_mask[i] == 0 || rot_mask[i] == 0) {
                for (int k = 0; k < 9; ++k) fo[k] = 0.0f;
                continue;
            }
            int ci = c_idx ? c_idx[i] : i;
            int li = l_idx[i];
            int ri = r_idx[i];
            if (ci < 0) ci += N;
            if (li < 0) li += N;
            if (ri < 0) ri += N;

            float clx = x[ci * 3 + 0] - x[li * 3 + 0];
            float cly = x[ci * 3 + 1] - x[li * 3 + 1];
            float clz = x[ci * 3 + 2] - x[li * 3 + 2];

            float crx = x[ci * 3 + 0] - x[ri * 3 + 0];
            float cry = x[ci * 3 + 1] - x[ri * 3 + 1];
            float crz = x[ci * 3 + 2] - x[ri * 3 + 2];

            float tx, ty, tz;
            normalize3_eps_host(clx, cly, clz, tx, ty, tz);

            float bx_raw = cross_elem_host(cly, crz, clz, cry);
            float by_raw = cross_elem_host(clz, crx, clx, crz);
            float bz_raw = cross_elem_host(clx, cry, cly, crx);
            float bx, by, bz;
            normalize3_eps_host(bx_raw, by_raw, bz_raw, bx, by, bz);

            float nx_raw = cross_elem_host(ty, bz, tz, by);
            float ny_raw = cross_elem_host(tz, bx, tx, bz);
            float nz_raw = cross_elem_host(tx, by, ty, bx);
            float nx, ny, nz;
            normalize3_eps_host(nx_raw, ny_raw, nz_raw, nx, ny, nz);

            fo[0] = tx; fo[1] = bx; fo[2] = nx;
            fo[3] = ty; fo[4] = by; fo[5] = ny;
            fo[6] = tz; fo[7] = bz; fo[8] = nz;
        }
    }

    // 2. Parallel Bar-Itzhack 4x4 symmetric eigh via Apple Accelerate ssyevd_('V', 'L')
    // Matches torch.linalg.eigh on macOS arm64 bit-for-bit (0 sign flips, 0.000e+00 max diff).
    const size_t BN = static_cast<size_t>(B) * N;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(BN, q, ^(size_t bi) {
        int b = static_cast<int>(bi / static_cast<size_t>(N));
        const float* Ri = frames_out + bi * 12;
        const float* frames_b = frames_out + static_cast<size_t>(b) * N * 12;
        float* q_row = quats_out + bi * N * 4;

        char jobz = 'V';
        char uplo = 'L';
        int n = 4, lda = 4, lwork = 64, liwork = 32, info = 0;
        float a[16], w[4], work[64];
        int iwork[32];
        constexpr float kThird = 1.0f / 3.0f;

        for (int j = 0; j < N; ++j) {
            const float* Rj = frames_b + static_cast<size_t>(j) * 12;
            float xx = std::fmaf(Rj[6], Ri[6], std::fmaf(Rj[3], Ri[3], Rj[0] * Ri[0]));
            float xy = std::fmaf(Rj[6], Ri[7], std::fmaf(Rj[3], Ri[4], Rj[0] * Ri[1]));
            float xz = std::fmaf(Rj[6], Ri[8], std::fmaf(Rj[3], Ri[5], Rj[0] * Ri[2]));

            float yx = std::fmaf(Rj[7], Ri[6], std::fmaf(Rj[4], Ri[3], Rj[1] * Ri[0]));
            float yy = std::fmaf(Rj[7], Ri[7], std::fmaf(Rj[4], Ri[4], Rj[1] * Ri[1]));
            float yz = std::fmaf(Rj[7], Ri[8], std::fmaf(Rj[4], Ri[5], Rj[1] * Ri[2]));

            float zx = std::fmaf(Rj[8], Ri[6], std::fmaf(Rj[5], Ri[3], Rj[2] * Ri[0]));
            float zy = std::fmaf(Rj[8], Ri[7], std::fmaf(Rj[5], Ri[4], Rj[2] * Ri[1]));
            float zz = std::fmaf(Rj[8], Ri[8], std::fmaf(Rj[5], Ri[5], Rj[2] * Ri[2]));

            float k00 = kThird * (xx + yy + zz);
            float k01 = kThird * (zy - yz);
            float k02 = kThird * (xz - zx);
            float k03 = kThird * (yx - xy);
            float k11 = kThird * (xx - yy - zz);
            float k12 = kThird * (xy + yx);
            float k13 = kThird * (xz + zx);
            float k22 = kThird * (yy - xx - zz);
            float k23 = kThird * (yz + zy);
            float k33 = kThird * (zz - xx - yy);

            a[0]  = k00; a[1]  = k01; a[2]  = k02; a[3]  = k03;
            a[4]  = k01; a[5]  = k11; a[6]  = k12; a[7]  = k13;
            a[8]  = k02; a[9]  = k12; a[10] = k22; a[11] = k23;
            a[12] = k03; a[13] = k13; a[14] = k23; a[15] = k33;

            ssyevd_(&jobz, &uplo, &n, a, &lda, w, work, &lwork, iwork, &liwork, &info);
            float* dst = q_row + static_cast<size_t>(j) * 4;
            dst[0] = a[12];
            dst[1] = a[13];
            dst[2] = a[14];
            dst[3] = a[15];
        }
    });
}

void Genie3Engine::build_single_features_host(int t_val, float* dst_n_1158) {
    const int N = cur_N_;
    std::memcpy(dst_n_1158, single_feat_static_.data(), static_cast<size_t>(N) * 1158 * sizeof(float));
    float t_enc[512];
    for (int d = 0; d < 512; ++d) {
        t_enc[d] = sinusoidal_elem_host(t_val, cfg_.n_timestep, 512, d);
    }
    for (int i = 0; i < N; ++i) {
        std::memcpy(dst_n_1158 + static_cast<size_t>(i) * 1158 + 576, t_enc, 512 * sizeof(float));
    }
}

// ============================================================================
// Step-Invariant Condition Preparation
// ============================================================================

void Genie3Engine::prepare_condition(const Genie3HostFeatures& feat) {
    if (!loaded_) {
        throw std::runtime_error("Genie3Engine::prepare_condition called before load_weights");
    }
    const int N = feat.N;
    if (N < 3) {
        throw std::runtime_error("Genie 3 requires N >= 3 tokens");
    }
    const int G = cfg_.n_global_token;
    const int N_g = N + G;

    cond_arena_.reset();
    cur_N_ = N;
    host_feat_ = feat;

    // Precompute static single-feature columns [N, 1158] in exact double precision
    single_feat_static_.assign(static_cast<size_t>(N) * 1158, 0.0f);
    for (int i = 0; i < N; ++i) {
        float* row = single_feat_static_.data() + static_cast<size_t>(i) * 1158;
        for (int c = 0; c < 256; ++c) row[c] = sinusoidal_elem_host(feat.token_index[i], cfg_.max_n_res, 256, c);
        for (int c = 0; c < 256; ++c) row[256 + c] = sinusoidal_elem_host(feat.residue_index[i], cfg_.max_n_res, 256, c);
        for (int c = 0; c < 64; ++c) row[512 + c] = sinusoidal_elem_host(feat.asym_id[i], cfg_.max_n_chain, 64, c);
        if (feat.cond_seq_mask[i] != 0 && feat.gt_restype_idx[i] >= 0 && feat.gt_restype_idx[i] < 20) {
            row[1088 + feat.gt_restype_idx[i]] = 1.0f;
        }
        if (feat.atom_type_idx[i] >= 0 && feat.atom_type_idx[i] < 37) {
            row[1108 + feat.atom_type_idx[i]] = 1.0f;
        }
        if (feat.atom_symbol_idx[i] >= 0 && feat.atom_symbol_idx[i] < 4) {
            row[1145 + feat.atom_symbol_idx[i]] = 1.0f;
        }
        row[1149] = static_cast<float>(feat.is_atomized[i]);
        row[1150] = static_cast<float>(feat.token_mask[i]);
        row[1151] = static_cast<float>(feat.token_struct_mask[i]);
        row[1152] = static_cast<float>(feat.token_struct_frame_mask[i]);
        row[1153] = (feat.cond_group[i] > 0) ? 1.0f : 0.0f;
        row[1154] = static_cast<float>(feat.cond_seq_mask[i]);
        row[1155] = static_cast<float>(feat.cond_struct_mask[i]);
        row[1156] = static_cast<float>(feat.cond_struct_frame_mask[i]);
        row[1157] = static_cast<float>(feat.cond_interface_mask[i]);
    }

    size_t cond_need = (static_cast<size_t>(N) * N * 128 + static_cast<size_t>(N_g) * N_g + N * 32) * sizeof(float)
                     + (2ULL << 20);
    cond_arena_.reserve(cond_need);

    auto upload_i32 = [&](const std::vector<int32_t>& h) -> MetalSlice {
        MetalSlice s = cond_arena_.alloc<int32_t>(h.size());
        std::memcpy(s.ptr<int32_t>(), h.data(), h.size() * sizeof(int32_t));
        return s;
    };

    d_token_mask_ = upload_i32(feat.token_mask);
    d_token_index_ = upload_i32(feat.token_index);
    d_residue_index_ = upload_i32(feat.residue_index);
    d_asym_id_ = upload_i32(feat.asym_id);
    d_sym_id_ = upload_i32(feat.sym_id);
    d_entity_id_ = upload_i32(feat.entity_id);
    d_gt_atom_mask_ = upload_i32(feat.gt_atom_mask);
    d_token_struct_mask_ = upload_i32(feat.token_struct_mask);
    d_token_struct_frame_mask_ = upload_i32(feat.token_struct_frame_mask);
    d_cond_group_ = upload_i32(feat.cond_group);
    d_cond_struct_mask_ = upload_i32(feat.cond_struct_mask);
    d_cond_struct_frame_mask_ = upload_i32(feat.cond_struct_frame_mask);

    d_token_mask_f32_g_ = cond_arena_.alloc<float>(static_cast<size_t>(N_g));
    d_token_pair_mask_f32_g_ = cond_arena_.alloc<float>(static_cast<size_t>(N_g) * N_g);
    d_struct_frame_mask_f32_ = cond_arena_.alloc<float>(static_cast<size_t>(N));
    d_z_static_ = cond_arena_.alloc<float>(static_cast<size_t>(N) * N * 128);

    // Fill masks directly in unified memory
    float* m_g = d_token_mask_f32_g_.ptr<float>();
    float* pm_g = d_token_pair_mask_f32_g_.ptr<float>();
    float* sfm = d_struct_frame_mask_f32_.ptr<float>();
    for (int i = 0; i < N; ++i) sfm[i] = (feat.token_struct_frame_mask[i] != 0) ? 1.0f : 0.0f;
    for (int i = 0; i < N_g; ++i) m_g[i] = (i < G) ? 1.0f : ((feat.token_mask[i - G] != 0) ? 1.0f : 0.0f);
    for (int i = 0; i < N_g; ++i) {
        for (int j = 0; j < N_g; ++j) {
            pm_g[static_cast<size_t>(i) * N_g + j] = m_g[i] * m_g[j];
        }
    }

    // Compute conditional frames & conditional quaternions on CPU (exact Accelerate ssyevd_)
    std::vector<float> cond_xl(static_cast<size_t>(N) * 3, 0.0f);
    for (int i = 0; i < N; ++i) {
        if (feat.cond_struct_mask[i] != 0) {
            cond_xl[i * 3 + 0] = feat.gt_atom_positions[i * 3 + 0];
            cond_xl[i * 3 + 1] = feat.gt_atom_positions[i * 3 + 1];
            cond_xl[i * 3 + 2] = feat.gt_atom_positions[i * 3 + 2];
        }
    }

    scratch_arena_.reserve((static_cast<size_t>(N) * N * 4 + static_cast<size_t>(N) * 12) * sizeof(float) + (1ULL << 20));
    MetalArenaScope sc(scratch_arena_);
    MetalSlice d_cond_frames = scratch_arena_.alloc<float>(static_cast<size_t>(N) * 12);
    MetalSlice d_cond_quats = scratch_arena_.alloc<float>(static_cast<size_t>(N) * N * 4);

    compute_frenet_and_quats_host(
        1, N, cond_xl.data(),
        nullptr, feat.token_frame_lindex.data(), feat.token_frame_rindex.data(),
        feat.token_mask.data(), feat.cond_struct_mask.data(), feat.cond_struct_frame_mask.data(),
        d_cond_frames.ptr<float>(), d_cond_quats.ptr<float>());

    PairStaticParams psp{N};
    ctx_.begin_batch();
    ctx_.dispatch_grid("genie3_precompute_pair_static_kernel",
                       static_cast<uint32_t>(N * N), 1, 1,
                       128, 1, 1,
                       {{d_asym_id_, 0}, {d_sym_id_, 1}, {d_entity_id_, 2},
                        {d_token_index_, 3}, {d_residue_index_, 4},
                        {d_cond_group_, 5}, {d_cond_struct_mask_, 6}, {d_cond_struct_frame_mask_, 7},
                        {d_cond_frames, 8}, {d_cond_quats, 9},
                        {pair_relpos_.w, 10}, {pair_cond_template_.w, 11},
                        {d_z_static_, 12}},
                       &psp, sizeof(psp), 13);
    ctx_.commit_and_wait();
}

// ============================================================================
// Denoiser Core
// ============================================================================

void Genie3Engine::ensure_io_buffers(int B, int N) {
    if (B <= io_cap_B_ && N <= io_cap_N_) return;
    io_cap_B_ = std::max(B, io_cap_B_);
    io_cap_N_ = std::max(N, io_cap_N_);
    size_t BN = static_cast<size_t>(io_cap_B_) * io_cap_N_;
    size_t BNN = BN * io_cap_N_;
    d_io_s_in_1_.allocate(static_cast<size_t>(io_cap_N_) * 1158 * sizeof(float));
    d_io_frames_.allocate(BN * 12 * sizeof(float));
    d_io_frames_work_.allocate(BN * 12 * sizeof(float));
    d_io_quats_.allocate(BNN * 4 * sizeof(float));
    d_io_xl_out_.allocate(BN * 3 * sizeof(float));
    d_io_ai_out_.allocate(BN * 20 * sizeof(float));
}

void Genie3Engine::run_denoiser_step_batched(int B, const float* h_xl_in, int t_int,
                                             bool enqueue_only_body, Genie3DebugDump* dbg) {
    const int N = cur_N_;
    const int G = cfg_.n_global_token;
    const int N_g = N + G;
    const size_t BN = static_cast<size_t>(B) * N;
    const size_t BNg = static_cast<size_t>(B) * N_g;
    const size_t BNg2 = BNg * N_g;
    const size_t BNN = BN * N;

    ensure_io_buffers(B, N);

    // 1. CPU pre-step: Frenet frames + Accelerate ssyevd_ quaternions + double sinusoidal single features
    compute_frenet_and_quats_host(
        B, N, h_xl_in,
        host_feat_.token_frame_cindex_adj.data(),
        host_feat_.token_frame_lindex_adj.data(),
        host_feat_.token_frame_rindex_adj.data(),
        host_feat_.token_mask.data(),
        host_feat_.token_mask.data(),
        host_feat_.token_mask.data(),
        d_io_frames_.data<float>(),
        d_io_quats_.data<float>());

    int32_t t_eff = static_cast<int32_t>(
        (static_cast<float>(t_int) / static_cast<float>(cfg_.n_timestep)) *
        static_cast<float>(cfg_.n_timestep));
    build_single_features_host(t_eff, d_io_s_in_1_.data<float>());

    if (dbg) {
        dbg->fi_rots.resize(BN * 9);
        dbg->fi_trans.resize(BN * 3);
        const float* fp = d_io_frames_.data<float>();
        for (size_t i = 0; i < BN; ++i) {
            std::memcpy(dbg->fi_rots.data() + i * 9, fp + i * 12, 9 * sizeof(float));
            std::memcpy(dbg->fi_trans.data() + i * 3, fp + i * 12 + 9, 3 * sizeof(float));
        }
        dbg->noisy_q.resize(BNN * 4);
        std::memcpy(dbg->noisy_q.data(), d_io_quats_.data<float>(), BNN * 4 * sizeof(float));
    }

    // 2. Enqueue entire denoiser body in ONE Metal command buffer
    if (!enqueue_only_body) {
        ctx_.begin_batch();
    }

    MetalArenaScope sc(scratch_arena_);
    MetalSlice io_s_in_1 = as_slice(d_io_s_in_1_);
    MetalSlice io_frames = as_slice(d_io_frames_);
    MetalSlice io_frames_work = as_slice(d_io_frames_work_);
    MetalSlice io_quats = as_slice(d_io_quats_);
    MetalSlice io_xl_out = as_slice(d_io_xl_out_);
    MetalSlice io_ai_out = as_slice(d_io_ai_out_);

    // 2.1 V1SingleFeatureNet ([N, 1158] -> [N, 384] -> broadcast/mask/pad to [B, N, 384] & [B, N_g, 384])
    MetalSlice d_si_raw_1 = scratch_arena_.alloc<float>(static_cast<size_t>(N) * 384);
    MetalSlice d_si_init = scratch_arena_.alloc<float>(BN * 384);
    MetalSlice d_si_g = scratch_arena_.alloc<float>(BNg * 384);
    linear_op(io_s_in_1, single_linear_, d_si_raw_1, static_cast<size_t>(N));
    {
        PadSliceParams psp{B, N, G, 384};
        ctx_.dispatch_1d("genie3_broadcast_mask_pad_single_kernel", BNg * 384, 256,
                         {{d_si_raw_1, 0}, {d_token_mask_, 1}, {d_si_init, 2}, {d_si_g, 3}},
                         &psp, sizeof(psp), 4);
    }

    // 2.2 V1PairFeatureNet -> directly into global-padded d_zij_g [B, N_g, N_g, 128]
    MetalSlice d_zij_g = scratch_arena_.alloc<float>(BNg2 * 128);
    {
        MetalArenaScope sc_p(scratch_arena_);
        MetalSlice d_zi = scratch_arena_.alloc<float>(BN * 128);
        MetalSlice d_zj = scratch_arena_.alloc<float>(BN * 128);
        linear_op(d_si_init, pair_zi_, d_zi, BN);
        linear_op(d_si_init, pair_zj_, d_zj, BN);

        AssemblePairParams app{B, N, G};
        ctx_.dispatch_grid("genie3_assemble_noisy_pair_padded_kernel",
                           static_cast<uint32_t>(BNg2), 1, 1,
                           128, 1, 1,
                           {{d_zi, 0}, {d_zj, 1}, {d_z_static_, 2}, {io_frames, 3}, {io_quats, 4},
                            {pair_template_.w, 5}, {d_token_mask_, 6}, {d_token_struct_mask_, 7},
                            {d_token_struct_frame_mask_, 8}, {d_cond_group_, 9},
                            {d_cond_struct_mask_, 10}, {d_cond_struct_frame_mask_, 11},
                            {d_zij_g, 12}},
                           &app, sizeof(app), 13);
    }

    MetalSlice d_dbg_z_init{};
    if (dbg) {
        d_dbg_z_init = scratch_arena_.alloc<float>(BNN * 128);
        PadSliceParams psp{B, N, G, 128};
        ctx_.dispatch_1d("genie3_slice_global_pair_kernel", BNN * 128, 256,
                         {{d_zij_g, 0}, {d_dbg_z_init, 1}}, &psp, sizeof(psp), 2);
    }

    // 2.3 LatentTransformer (5 blocks on N_g = N + 10)
    for (int l = 0; l < cfg_.n_pair_layers; ++l) {
        const auto& blk = latent_blocks_[l];

        run_reduced_ipa_resadd(d_si_g, d_zij_g, d_token_mask_f32_g_, blk.ipa, B, N_g);
        layernorm_op(d_si_g, blk.ipa_ln, d_si_g, BNg);
        run_structure_transition(d_si_g, blk.ipa_trans, BNg);
        {
            MaskDimsParams md{B, N_g, 384};
            ctx_.dispatch_1d("genie3_mask_single_f32_kernel", BNg * 384, 256,
                             {{d_si_g, 0}, {d_token_mask_f32_g_, 1}}, &md, sizeof(md), 2);
        }

        // Single -> Pair
        {
            MetalArenaScope sc_sp(scratch_arena_);
            MetalSlice d_pi = scratch_arena_.alloc<float>(BNg * 128);
            MetalSlice d_pj = scratch_arena_.alloc<float>(BNg * 128);
            MetalSlice d_pip = scratch_arena_.alloc<float>(BNg * 128);
            MetalSlice d_pjp = scratch_arena_.alloc<float>(BNg * 128);
            linear_op(d_si_g, blk.linear_pi, d_pi, BNg);
            linear_op(d_si_g, blk.linear_pj, d_pj, BNg);
            linear_op(d_pi, blk.linear_p, d_pip, BNg);
            linear_op(d_pj, blk.linear_p, d_pjp, BNg);
            MaskDimsParams md{B, N_g, 128};
            ctx_.dispatch_1d("genie3_add_outer_sum_to_pair_kernel", BNg2 * 128, 256,
                             {{d_zij_g, 0}, {d_pip, 1}, {d_pjp, 2}}, &md, sizeof(md), 3);
        }

        // TriMulOut + TriMulIn + PairTransition
        run_trimul_resadd(d_zij_g, d_token_pair_mask_f32_g_, blk.tri_mul_out, B, N_g, true);
        run_trimul_resadd(d_zij_g, d_token_pair_mask_f32_g_, blk.tri_mul_in, B, N_g, false);
        run_pair_transition_resadd(d_zij_g, d_token_pair_mask_f32_g_, blk.pair_trans, B, N_g);
    }

    // 2.4 Drop leading G=10 global tokens
    MetalSlice d_si = scratch_arena_.alloc<float>(BN * 384);
    MetalSlice d_zij = scratch_arena_.alloc<float>(BNN * 128);
    {
        PadSliceParams psp_s{B, N, G, 384};
        ctx_.dispatch_1d("genie3_slice_global_single_kernel", BN * 384, 256,
                         {{d_si_g, 0}, {d_si, 1}}, &psp_s, sizeof(psp_s), 2);
        PadSliceParams psp_p{B, N, G, 128};
        ctx_.dispatch_1d("genie3_slice_global_pair_kernel", BNN * 128, 256,
                         {{d_zij_g, 0}, {d_zij, 1}}, &psp_p, sizeof(psp_p), 2);
    }

    // 2.5 SequenceNet: 384 -> 256 (ReLU) -> 256 (ReLU) -> 20 (all bias=False)
    {
        MetalArenaScope sc_seq(scratch_arena_);
        MetalSlice h1 = scratch_arena_.alloc<float>(BN * 256);
        MetalSlice h2 = scratch_arena_.alloc<float>(BN * 256);
        linear_op(d_si, seq_l0_, h1, BN, 1, 0.0f, false);
        linear_op(h1, seq_l2_, h2, BN, 1, 0.0f, false);
        linear_op(h2, seq_l4_, io_ai_out, BN, 0, 0.0f, false);
    }

    MetalSlice d_dbg_si_lat{};
    if (dbg) {
        d_dbg_si_lat = scratch_arena_.alloc<float>(BN * 384);
        ctx_.copy(d_dbg_si_lat, d_si, BN * 384 * sizeof(float));
    }

    // 2.6 StructureNet (8 layers of Full IPA + LN + StructureTransition + BackboneUpdate)
    ctx_.copy(io_frames_work, io_frames, BN * 12 * sizeof(float));
    MetalSlice d_bb_params = scratch_arena_.alloc<float>(BN * 6);
    BnParams bnp{static_cast<uint64_t>(BN)};
    for (int l = 0; l < cfg_.n_struct_layers; ++l) {
        const auto& sl = struct_layers_[l];
        run_full_ipa_resadd(d_si, d_zij, io_frames_work, d_struct_frame_mask_f32_, sl.ipa, B, N);
        layernorm_op(d_si, sl.ipa_ln, d_si, BN);
        run_structure_transition(d_si, sl.trans, BN);
        linear_op(d_si, sl.bb_update, d_bb_params, BN);
        ctx_.dispatch_1d("genie3_backbone_update_compose_kernel", BN, 256,
                         {{d_bb_params, 0}, {io_frames_work, 1}}, &bnp, sizeof(bnp), 2);
    }

    ctx_.dispatch_1d("genie3_extract_frame_trans_kernel", BN, 256,
                     {{io_frames_work, 0}, {io_xl_out, 1}}, &bnp, sizeof(bnp), 2);

    if (!enqueue_only_body) {
        ctx_.commit_and_wait();
        if (dbg) {
            dbg->si_init.resize(BN * 384);
            dbg->zij_init.resize(BNN * 128);
            dbg->si_latent.resize(BN * 384);
            dbg->zij_latent.resize(BNN * 128);
            std::memcpy(dbg->si_init.data(), d_si_init.ptr<float>(), BN * 384 * sizeof(float));
            std::memcpy(dbg->zij_init.data(), d_dbg_z_init.ptr<float>(), BNN * 128 * sizeof(float));
            std::memcpy(dbg->si_latent.data(), d_dbg_si_lat.ptr<float>(), BN * 384 * sizeof(float));
            std::memcpy(dbg->zij_latent.data(), d_zij.ptr<float>(), BNN * 128 * sizeof(float));
        }
    }
    ++graph_stats_.hits;
}

void Genie3Engine::denoise_step_host(
    int B, const float* h_xl, int t_int,
    std::vector<float>& h_xl_out, std::vector<float>& h_ai_out,
    bool /*use_graph*/, Genie3DebugDump* dbg) {
    const int N = cur_N_;
    const int N_g = N + cfg_.n_global_token;
    const size_t BN = static_cast<size_t>(B) * N;
    const size_t BNg2 = static_cast<size_t>(B) * N_g * N_g;

    size_t est_scratch = (BNg2 * 128 * 11 + BNg2 * 12 + static_cast<size_t>(B) * N_g * 8192) * sizeof(float)
                       + (16ULL << 20);
    scratch_arena_.reserve(est_scratch);
    if (fast_mode_) {
        size_t max_f16 = std::max({BNg2 * 512, BN * 2112, static_cast<size_t>(N) * 1158});
        f16_arena_.reserve(max_f16 * sizeof(uint16_t) + 131072);
    }

    run_denoiser_step_batched(B, h_xl, t_int, false, dbg);

    h_xl_out.resize(BN * 3);
    h_ai_out.resize(BN * 20);
    std::memcpy(h_xl_out.data(), d_io_xl_out_.data<float>(), BN * 3 * sizeof(float));
    std::memcpy(h_ai_out.data(), d_io_ai_out_.data<float>(), BN * 20 * sizeof(float));

    if (dbg) {
        dbg->xl_out = h_xl_out;
        dbg->ai_out = h_ai_out;
    }
}

// ============================================================================
// Sequence Decoding (DDIMSampler._sample_sequence)
// ============================================================================

void Genie3Engine::run_sequence_decoding(
    int B, const float* h_xl_clean, const Genie3SamplerParams& params,
    uint64_t seed, std::vector<int32_t>& h_restypes_out) {
    const int N = cur_N_;
    const size_t BN = static_cast<size_t>(B) * N;

    // Generate t=1 noised coordinates using exact Philox RNG kernel
    std::vector<float> h_xl_t1(BN * 3);
    {
        MetalArenaScope sc(scratch_arena_);
        MetalSlice d_x0 = scratch_arena_.alloc<float>(BN * 3);
        MetalSlice d_noise = scratch_arena_.alloc<float>(BN * 3);
        MetalSlice d_t1 = scratch_arena_.alloc<float>(BN * 3);
        std::memcpy(d_x0.ptr<float>(), h_xl_clean, BN * 3 * sizeof(float));

        PhiloxParams pp{static_cast<uint64_t>(BN * 3), seed, 99999ULL};
        NoiseT1Params np{B, N, sched_.sqrt_ac[1], sched_.sqrt_1m_ac[1]};
        ctx_.begin_batch();
        ctx_.dispatch_1d("genie3_fill_randn_philox_kernel", (BN * 3 + 3) / 4, 256,
                         {{d_noise, 0}}, &pp, sizeof(pp), 1);
        ctx_.dispatch_1d("genie3_add_noise_t1_kernel", BN * 3, 256,
                         {{d_x0, 0}, {d_noise, 1}, {d_gt_atom_mask_, 2}, {d_t1, 3}},
                         &np, sizeof(np), 4);
        ctx_.commit_and_wait();
        std::memcpy(h_xl_t1.data(), d_t1.ptr<float>(), BN * 3 * sizeof(float));
    }

    const auto& orig_rt = host_feat_.gt_restype_idx;
    const auto& orig_csm = host_feat_.cond_seq_mask;
    const auto& atom_mask = host_feat_.gt_atom_mask;
    h_restypes_out.assign(BN, -1);

    if (params.seq_decoding_order == "all" || B > 1) {
        run_denoiser_step_batched(B, h_xl_t1.data(), 1, false, nullptr);
        const float* h_logits = d_io_ai_out_.data<float>();
        for (int b = 0; b < B; ++b) {
            for (int i = 0; i < N; ++i) {
                if (!atom_mask[i]) { h_restypes_out[b * N + i] = -1; continue; }
                if (orig_csm[i]) { h_restypes_out[b * N + i] = orig_rt[i]; continue; }
                const float* lg = h_logits + (static_cast<size_t>(b) * N + i) * kNumRestypes;
                int best = 0;
                for (int r = 1; r < kNumRestypes; ++r) {
                    if (lg[r] > lg[best]) best = r;
                }
                h_restypes_out[b * N + i] = best;
            }
        }
        return;
    }

    // Autoregressive single-sample decoding
    std::vector<float> saved_static = single_feat_static_;
    std::vector<int32_t> cur_rt = orig_rt;
    std::vector<int32_t> cur_csm = orig_csm;
    std::mt19937_64 rng(seed ^ 0x51a7c3ULL);
    std::normal_distribution<float> ndist(0.0f, 1.0f);

    for (int iter = 0; iter < N; ++iter) {
        int remaining = 0;
        for (int i = 0; i < N; ++i) if (!cur_csm[i] && atom_mask[i]) ++remaining;
        if (remaining == 0) break;

        for (int i = 0; i < N; ++i) {
            float* row = single_feat_static_.data() + static_cast<size_t>(i) * 1158;
            for (int r = 0; r < 20; ++r) row[1088 + r] = 0.0f;
            if (cur_csm[i] != 0 && cur_rt[i] >= 0 && cur_rt[i] < 20) {
                row[1088 + cur_rt[i]] = 1.0f;
            }
            row[1154] = static_cast<float>(cur_csm[i]);
        }

        run_denoiser_step_batched(1, h_xl_t1.data(), 1, false, nullptr);
        const float* h_logits = d_io_ai_out_.data<float>();

        int sel = -1;
        float best_score = (params.seq_decoding_order == "max_entropy") ? -1e30f : 1e30f;
        int sel_aa = 0;
        for (int i = 0; i < N; ++i) {
            if (cur_csm[i] || !atom_mask[i]) continue;
            const float* lg = h_logits + static_cast<size_t>(i) * kNumRestypes;
            float invT = 1.0f / std::max(params.seq_temperature, 1e-4f);
            float mx = lg[0] * invT;
            int argm = 0;
            for (int r = 1; r < kNumRestypes; ++r) {
                float v = lg[r] * invT;
                if (v > mx) { mx = v; argm = r; }
            }
            float sum = 0.0f;
            float p[kNumRestypes];
            for (int r = 0; r < kNumRestypes; ++r) {
                p[r] = std::exp(lg[r] * invT - mx);
                sum += p[r];
            }
            float ent = 0.0f;
            for (int r = 0; r < kNumRestypes; ++r) {
                float pr = p[r] / sum;
                ent -= pr * std::log(pr + 1e-10f);
            }
            float sc_val = (params.seq_decoding_order == "random") ? ndist(rng) : ent;
            bool better = (params.seq_decoding_order == "max_entropy") ? (sc_val > best_score) : (sc_val < best_score);
            if (better) {
                best_score = sc_val;
                sel = i;
                sel_aa = argm;
            }
        }
        if (sel < 0) break;
        cur_rt[sel] = sel_aa;
        cur_csm[sel] = 1;
    }

    for (int i = 0; i < N; ++i) h_restypes_out[i] = atom_mask[i] ? cur_rt[i] : -1;
    single_feat_static_ = std::move(saved_static);
}

// ============================================================================
// Full Batched DDIM / DDPM Rollout
// ============================================================================

Genie3SampleResult Genie3Engine::sample(
    const Genie3HostFeatures& feat,
    const Genie3SamplerParams& params,
    const float* ext_init_xl,
    const float* ext_step_noise) {
    Genie3SampleResult res;
    auto t0 = std::chrono::high_resolution_clock::now();
    prepare_condition(feat);
    auto t1 = std::chrono::high_resolution_clock::now();
    res.cond_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    const int N = feat.N;
    const int N_g = N + cfg_.n_global_token;
    const int n_designs = std::max(1, params.n_designs);
    const int batch_cap = (params.batch_size > 0) ? params.batch_size : std::min(n_designs, 8);
    const int T = cfg_.n_timestep;
    const bool is_ddpm = (params.sampler == "ddpm");
    const int n_steps = is_ddpm ? T : std::max(1, params.n_sample_step);
    const int step_size = is_ddpm ? 1 : std::max(1, T / n_steps);

    std::vector<int> steps;
    for (int s = 1; s <= T; s += step_size) steps.push_back(s);
    std::reverse(steps.begin(), steps.end());

    res.coords.resize(static_cast<size_t>(n_designs) * N * 3);
    if (params.predict_sequence) {
        res.pred_restypes.resize(static_cast<size_t>(n_designs) * N);
    }

    auto t_s0 = std::chrono::high_resolution_clock::now();
    for (int d0 = 0; d0 < n_designs; d0 += batch_cap) {
        int B = std::min(batch_cap, n_designs - d0);
        size_t BN = static_cast<size_t>(B) * N;
        size_t BN3 = BN * 3;
        size_t BNg2 = static_cast<size_t>(B) * N_g * N_g;
        uint64_t chunk_seed = params.seed + static_cast<uint64_t>(d0) * 1000003ULL;

        // Pre-reserve scratch & f16 arenas ONCE for entire chunk (zero reallocation during steps)
        size_t est_scratch = (BN3 * 4 + BNg2 * 128 * 11 + BNg2 * 12 + static_cast<size_t>(B) * N_g * 8192) * sizeof(float)
                           + (16ULL << 20);
        scratch_arena_.reserve(est_scratch);
        if (fast_mode_) {
            size_t max_f16 = std::max({BNg2 * 512, BN * 2112, static_cast<size_t>(N) * 1158});
            f16_arena_.reserve(max_f16 * sizeof(uint16_t) + 131072);
        }

        MetalArenaScope sc(scratch_arena_);
        MetalSlice d_xs = scratch_arena_.alloc<float>(BN3);
        MetalSlice d_xt = scratch_arena_.alloc<float>(BN3);
        MetalSlice d_noise = scratch_arena_.alloc<float>(BN3);

        if (ext_init_xl) {
            std::memcpy(d_xs.ptr<float>(), ext_init_xl + static_cast<size_t>(d0) * N * 3, BN3 * sizeof(float));
        } else {
            PhiloxParams pp{static_cast<uint64_t>(BN3), chunk_seed, 0ULL};
            ctx_.begin_batch();
            ctx_.dispatch_1d("genie3_fill_randn_philox_kernel", (BN3 + 3) / 4, 256,
                             {{d_xs, 0}}, &pp, sizeof(pp), 1);
            ctx_.commit_and_wait();
        }

        for (size_t si = 0; si < steps.size(); ++si) {
            int s = steps[si];
            bool is_final = is_ddpm ? (s == 1) : ((s - step_size) <= 0);

            if (!is_final && ext_step_noise) {
                size_t step_off = si * static_cast<size_t>(n_designs) * N * 3
                                + static_cast<size_t>(d0) * N * 3;
                std::memcpy(d_noise.ptr<float>(), ext_step_noise + step_off, BN3 * sizeof(float));
            }

            // Open ONE command buffer for denoiser body + reverse step
            ctx_.begin_batch();
            run_denoiser_step_batched(B, d_xs.ptr<float>(), s, true, nullptr);

            if (!is_final && !ext_step_noise) {
                PhiloxParams pp{static_cast<uint64_t>(BN3), chunk_seed, static_cast<uint64_t>(si + 1)};
                ctx_.dispatch_1d("genie3_fill_randn_philox_kernel", (BN3 + 3) / 4, 256,
                                 {{d_noise, 0}}, &pp, sizeof(pp), 1);
            }

            MetalSlice io_xl_out = as_slice(d_io_xl_out_);
            MetalSlice noise_bind = is_final ? MetalSlice{} : d_noise;
            if (is_ddpm) {
                float inv_sqrt_a = 1.0f / sched_.sqrt_alphas[s];
                float w_z = (1.0f - sched_.alphas[s]) / sched_.sqrt_1m_ac[s];
                float n_coeff = params.noise_scale * sched_.sqrt_betas[s];
                DdpmStepParams dp{B, N, inv_sqrt_a, w_z, n_coeff, is_final ? 0 : 1, is_final ? 1 : 0};
                ctx_.dispatch_1d("genie3_ddpm_step_kernel", BN3, 256,
                                 {{d_xs, 0}, {io_xl_out, 1}, {noise_bind, 2}, {d_gt_atom_mask_, 3}, {d_xt, 4}},
                                 &dp, sizeof(dp), 5);
            } else {
                float sqrt_ac_t = 0.0f, dir_coeff = 0.0f, noise_coeff = 0.0f;
                if (!is_final) {
                    int t_prev = s - step_size;
                    double ac_t = sched_.alphas_cumprod[t_prev];
                    double ac_s = sched_.alphas_cumprod[s];
                    double sigma = std::sqrt(((1.0 - ac_t) / (1.0 - ac_s)) * (1.0 - ac_s / ac_t))
                                 * static_cast<double>(params.eta);
                    double dir_var = std::max(0.0, 1.0 - ac_t - sigma * sigma);
                    sqrt_ac_t = sched_.sqrt_ac[t_prev];
                    dir_coeff = static_cast<float>(static_cast<double>(params.direction_scale) * std::sqrt(dir_var));
                    noise_coeff = static_cast<float>(static_cast<double>(params.noise_scale) * sigma);
                }
                DdimStepParams dp{
                    B, N, sched_.sqrt_ac[s], sched_.sqrt_1m_ac[s],
                    sqrt_ac_t, dir_coeff, noise_coeff,
                    is_final ? 0 : 1, is_final ? 1 : 0,
                };
                ctx_.dispatch_1d("genie3_ddim_step_kernel", BN3, 256,
                                 {{d_xs, 0}, {io_xl_out, 1}, {noise_bind, 2}, {d_gt_atom_mask_, 3}, {d_xt, 4}},
                                 &dp, sizeof(dp), 5);
            }
            ctx_.commit_and_wait();
            std::swap(d_xs, d_xt);
        }

        std::memcpy(res.coords.data() + static_cast<size_t>(d0) * N * 3, d_xs.ptr<float>(), BN3 * sizeof(float));

        if (params.predict_sequence) {
            std::vector<int32_t> chunk_rt;
            run_sequence_decoding(B, d_xs.ptr<float>(), params, chunk_seed, chunk_rt);
            std::copy(chunk_rt.begin(), chunk_rt.end(),
                      res.pred_restypes.begin() + static_cast<size_t>(d0) * N);
        }
    }
    auto t_s1 = std::chrono::high_resolution_clock::now();
    res.sample_ms = std::chrono::duration<double, std::milli>(t_s1 - t_s0).count();

    res.pdbs.reserve(n_designs);
    res.sequences.reserve(n_designs);
    for (int d = 0; d < n_designs; ++d) {
        const float* cptr = res.coords.data() + static_cast<size_t>(d) * N * 3;
        const int32_t* rptr = params.predict_sequence
            ? (res.pred_restypes.data() + static_cast<size_t>(d) * N) : nullptr;
        res.pdbs.push_back(format_genie3_pdb(feat, cptr, rptr));
        res.sequences.push_back(extract_sequence_string(feat, rptr));
    }

    return res;
}

}  // namespace genie3
}  // namespace vprot
