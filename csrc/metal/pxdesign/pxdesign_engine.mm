#include "pxdesign_metal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace vprot {
namespace metal {
extern const char* PXDESIGN_METAL_MSL;
}  // namespace metal
}  // namespace vprot

namespace vprot {
namespace pxdesign {

using namespace vprot::metal;

namespace {

constexpr float kPxLnEps = 1e-5f;
constexpr float kPxLocalInf = 1e10f;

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

struct PxSizeParams {
    uint64_t total;
};

struct PxRowsDParams {
    uint32_t rows;
    uint32_t D;
};

struct PxConcat2Params {
    uint32_t rows;
    uint32_t Da;
    uint32_t Db;
};

struct PxCondTemplParams {
    uint32_t NN;
    uint32_t c_z;
};

struct PxRelpeParams {
    uint32_t N;
    int32_t r_max;
    int32_t s_max;
};

struct PxAtomPairInitParams {
    int32_t K_win;
    int32_t N_atom;
    int32_t N_token;
    int32_t c_ap;
    int32_t has_z2p;
    int32_t has_mask_k;
};

struct PxPoolParams {
    int32_t B_samp;
    int32_t N_atom;
    int32_t N_token;
    int32_t D;
};

struct PxBcastTokAtomParams {
    int32_t B_samp;
    int32_t N_atom;
    int32_t N_token;
    int32_t D;
    int32_t accumulate;
};

struct PxBcastBatchParams {
    int32_t B_samp;
    int32_t N_rows;
    int32_t D;
};

struct PxFourierParams {
    float t_hat;
    float sigma_data;
    uint32_t D;
};

struct PxScaleParams {
    uint64_t total;
    float t_hat;
    float sigma_data;
};

struct PxAttnWinParams {
    int32_t B_samp;
    int32_t N_atom;
    int32_t H;
    int32_t hd;
    float inf_val;
};

struct PxAttnGlobParams {
    int32_t B_samp;
    int32_t N_tok;
    int32_t H;
    int32_t hd;
};

struct PxRngStepParams {
    uint64_t total;
    uint64_t seed;
    float scale;
    uint32_t stream_id;
};

struct PxAugParams {
    int32_t B_samp;
    int32_t N_atom;
    uint64_t seed;
    uint32_t step_id;
};

struct PxEulerParams {
    uint64_t total;
    float coeff;
};

PxWeightMat bind_mat(const MetalWeightSlab& s, const std::string& key) {
    PxWeightMat m{};
    m.f32 = s.f32(key);
    if (s.has_f16()) m.f16 = s.f16(key);
    return m;
}

PxAdaLNWeightsMetal bind_adaln(const MetalWeightSlab& s, const std::string& pfx) {
    PxAdaLNWeightsMetal w{};
    w.ln_s_w = s.f32(pfx + "layernorm_s.weight");
    w.lin_s_w = bind_mat(s, pfx + "linear_s.weight");
    w.lin_s_b = s.f32(pfx + "linear_s.bias");
    w.lin_nb_s_w = bind_mat(s, pfx + "linear_nobias_s.weight");
    return w;
}

PxTransitionWeightsMetal bind_transition(const MetalWeightSlab& s, const std::string& pfx) {
    PxTransitionWeightsMetal w{};
    w.ln_w = s.f32(pfx + "layernorm1.weight");
    w.ln_b = s.f32(pfx + "layernorm1.bias");
    w.a_w = bind_mat(s, pfx + "linear_no_bias_a.weight");
    w.b_w = bind_mat(s, pfx + "linear_no_bias_b.weight");
    w.out_w = bind_mat(s, pfx + "linear_no_bias.weight");
    return w;
}

PxDiffBlockWeightsMetal bind_diff_block(const MetalWeightSlab& s, const std::string& pfx, bool cross_mode) {
    PxDiffBlockWeightsMetal w{};
    const std::string apb = pfx + "attention_pair_bias.";
    w.ln_a = bind_adaln(s, apb + "layernorm_a.");
    w.has_ln_kv = cross_mode;
    if (cross_mode) {
        w.ln_kv = bind_adaln(s, apb + "layernorm_kv.");
    }
    w.q_w = bind_mat(s, apb + "attention.linear_q.weight");
    w.q_b = s.f32(apb + "attention.linear_q.bias");
    w.k_w = bind_mat(s, apb + "attention.linear_k.weight");
    w.v_w = bind_mat(s, apb + "attention.linear_v.weight");
    w.g_w = bind_mat(s, apb + "attention.linear_g.weight");
    w.o_w = bind_mat(s, apb + "attention.linear_o.weight");
    w.ln_z_w = s.f32(apb + "layernorm_z.weight");
    w.lin_z_w = bind_mat(s, apb + "linear_nobias_z.weight");
    w.a_last_w = bind_mat(s, apb + "linear_a_last.weight");
    w.a_last_b = s.f32(apb + "linear_a_last.bias");

    const std::string ctb = pfx + "conditioned_transition_block.";
    w.trans.adaln = bind_adaln(s, ctb + "adaln.");
    w.trans.a1_w = bind_mat(s, ctb + "linear_nobias_a1.weight");
    w.trans.a2_w = bind_mat(s, ctb + "linear_nobias_a2.weight");
    w.trans.b_w = bind_mat(s, ctb + "linear_nobias_b.weight");
    w.trans.s_w = bind_mat(s, ctb + "linear_s.weight");
    w.trans.s_b = s.f32(ctb + "linear_s.bias");
    return w;
}

PxAtomEncWeightsMetal bind_atom_enc(const MetalWeightSlab& s, const std::string& pfx,
                                    int n_blocks, bool has_coords) {
    PxAtomEncWeightsMetal w{};
    w.has_coords = has_coords;
    w.ref_pos_w = bind_mat(s, pfx + "linear_no_bias_ref_pos.weight");
    w.ref_charge_w = bind_mat(s, pfx + "linear_no_bias_ref_charge.weight");
    w.f_w = bind_mat(s, pfx + "linear_no_bias_f.weight");
    w.d_w = s.f32(pfx + "linear_no_bias_d.weight");
    w.invd_w = s.f32(pfx + "linear_no_bias_invd.weight");
    w.v_w = s.f32(pfx + "linear_no_bias_v.weight");
    if (has_coords) {
        w.ln_s_w = s.f32(pfx + "layernorm_s.weight");
        w.lin_s_w = bind_mat(s, pfx + "linear_no_bias_s.weight");
        w.ln_z_w = s.f32(pfx + "layernorm_z.weight");
        w.lin_z_w = bind_mat(s, pfx + "linear_no_bias_z.weight");
        w.lin_r_w = bind_mat(s, pfx + "linear_no_bias_r.weight");
    }
    w.cl_w = bind_mat(s, pfx + "linear_no_bias_cl.weight");
    w.cm_w = bind_mat(s, pfx + "linear_no_bias_cm.weight");
    w.mlp1_w = bind_mat(s, pfx + "small_mlp.1.weight");
    w.mlp3_w = bind_mat(s, pfx + "small_mlp.3.weight");
    w.mlp5_w = bind_mat(s, pfx + "small_mlp.5.weight");
    w.blocks.resize(static_cast<size_t>(n_blocks));
    for (int i = 0; i < n_blocks; ++i) {
        w.blocks[i] = bind_diff_block(
            s,
            pfx + "atom_transformer.diffusion_transformer.blocks." + std::to_string(i) + ".",
            /*cross_mode=*/true);
    }
    w.q_out_w = bind_mat(s, pfx + "linear_no_bias_q.weight");
    return w;
}

float eval_eta_schedule(const PxDesignSamplerParams& p, int step_t, int T) {
    float frac = static_cast<float>(step_t) / static_cast<float>(std::max(1, T));
    if (p.eta_type == "const") return p.eta_max;
    if (p.eta_type == "linear") return p.eta_min + (p.eta_max - p.eta_min) * frac;
    if (p.eta_type == "poly") return p.eta_min + (p.eta_max - p.eta_min) * (frac * frac);
    if (p.eta_type == "cos") {
        constexpr float kPi = 3.14159265358979323846f;
        return p.eta_min + 0.5f * (p.eta_max - p.eta_min) * (1.0f - std::cos(kPi * frac));
    }
    if (p.eta_type == "piecewise") return (frac < 0.5f) ? p.eta_min : p.eta_max;
    if (p.eta_type == "piecewise_70") return (frac < 0.70f) ? p.eta_min : p.eta_max;
    return (frac < 0.65f) ? p.eta_min : p.eta_max;
}

}  // namespace

// ============================================================================
// PxDesignEngine Lifecycle
// ============================================================================

PxDesignEngine::PxDesignEngine() {
    ctx_.register_source("pxdesign_metal", vprot::metal::PXDESIGN_METAL_MSL, true);
    shaders_exact_ = true;
}

PxDesignEngine::~PxDesignEngine() = default;

void PxDesignEngine::bind_weights_from_slab() {
    w_.emb_atom_enc = bind_atom_enc(
        slab_, "design_condition_embedder.input_embedder.atom_attention_encoder.",
        cfg_.emb_atom_blocks, /*has_coords=*/false);
    w_.emb_input_map_w = bind_mat(slab_, "design_condition_embedder.input_embedder.input_map.weight");
    w_.emb_input_map_b = slab_.f32("design_condition_embedder.input_embedder.input_map.bias");
    w_.cond_templ_emb = slab_.f32("design_condition_embedder.condition_template_embedder.embedder.weight");

    const std::string dc = "diffusion_module.diffusion_conditioning.";
    w_.relpe_w = bind_mat(slab_, dc + "relpe.linear_no_bias.weight");
    w_.dc_ln_z_w = slab_.f32(dc + "layernorm_z.weight");
    w_.dc_lin_z_w = bind_mat(slab_, dc + "linear_no_bias_z.weight");
    w_.dc_trans_z[0] = bind_transition(slab_, dc + "transition_z1.");
    w_.dc_trans_z[1] = bind_transition(slab_, dc + "transition_z2.");
    w_.dc_ln_s_w = slab_.f32(dc + "layernorm_s.weight");
    w_.dc_lin_s_w = bind_mat(slab_, dc + "linear_no_bias_s.weight");
    w_.dc_fourier_w = slab_.f32(dc + "fourier_embedding.w");
    w_.dc_fourier_b = slab_.f32(dc + "fourier_embedding.b");
    w_.dc_ln_n_w = slab_.f32(dc + "layernorm_n.weight");
    w_.dc_lin_n_w = bind_mat(slab_, dc + "linear_no_bias_n.weight");
    w_.dc_trans_s[0] = bind_transition(slab_, dc + "transition_s1.");
    w_.dc_trans_s[1] = bind_transition(slab_, dc + "transition_s2.");

    w_.diff_atom_enc = bind_atom_enc(
        slab_, "diffusion_module.atom_attention_encoder.",
        cfg_.diff_atom_enc_blocks, /*has_coords=*/true);
    w_.dm_ln_s_w = slab_.f32("diffusion_module.layernorm_s.weight");
    w_.dm_lin_s_w = bind_mat(slab_, "diffusion_module.linear_no_bias_s.weight");

    w_.diff_tok_blocks.resize(static_cast<size_t>(cfg_.diff_tok_blocks));
    for (int i = 0; i < cfg_.diff_tok_blocks; ++i) {
        w_.diff_tok_blocks[i] = bind_diff_block(
            slab_,
            "diffusion_module.diffusion_transformer.blocks." + std::to_string(i) + ".",
            /*cross_mode=*/false);
    }
    w_.dm_ln_a_w = slab_.f32("diffusion_module.layernorm_a.weight");

    const std::string dec = "diffusion_module.atom_attention_decoder.";
    w_.diff_atom_dec.a_in_w = bind_mat(slab_, dec + "linear_no_bias_a.weight");
    w_.diff_atom_dec.ln_q_w = slab_.f32(dec + "layernorm_q.weight");
    w_.diff_atom_dec.out_w = bind_mat(slab_, dec + "linear_no_bias_out.weight");
    w_.diff_atom_dec.blocks.resize(static_cast<size_t>(cfg_.diff_atom_dec_blocks));
    for (int i = 0; i < cfg_.diff_atom_dec_blocks; ++i) {
        w_.diff_atom_dec.blocks[i] = bind_diff_block(
            slab_,
            dec + "atom_transformer.diffusion_transformer.blocks." + std::to_string(i) + ".",
            /*cross_mode=*/true);
    }
}

void PxDesignEngine::load_weights(const std::string& cudw_path,
                                  const PxDesignConfig& cfg,
                                  bool fast_mode) {
    cond_ready_ = false;
    cfg_ = cfg;
    fast_mode_ = fast_mode;
    bool want_exact = !fast_mode;
    if (shaders_exact_ != want_exact) {
        ctx_.register_source("pxdesign_metal", vprot::metal::PXDESIGN_METAL_MSL, want_exact);
        shaders_exact_ = want_exact;
    }

    slab_.load(cudw_path);
    if (fast_mode) {
        slab_.build_f16_shadow();
    }
    bind_weights_from_slab();
    scratch_arena_.reserve(2ULL << 20);
}

void PxDesignEngine::set_fast_mode(bool fast_mode) {
    fast_mode_ = fast_mode;
    bool want_exact = !fast_mode;
    if (shaders_exact_ != want_exact) {
        ctx_.register_source("pxdesign_metal", vprot::metal::PXDESIGN_METAL_MSL, want_exact);
        shaders_exact_ = want_exact;
    }
    if (fast_mode_ && slab_.num_tensors() > 0 && !slab_.has_f16()) {
        slab_.build_f16_shadow();
        bind_weights_from_slab();
    }
}

void PxDesignEngine::ensure_io_buffers(int B_samp, int N_atom) {
    size_t need = static_cast<size_t>(B_samp) * static_cast<size_t>(N_atom) * 3;
    if (need > io_cap_elems_) {
        io_arena_.reserve(need * 3 * sizeof(float) + 4096);
        io_arena_.reset();
        d_x_noisy_ = io_arena_.alloc<float>(need);
        d_x_denoised_ = io_arena_.alloc<float>(need);
        d_x_cur_ = io_arena_.alloc<float>(need);
        io_cap_elems_ = need;
    }
    const size_t n_tok = static_cast<size_t>(std::max(1, cur_n_token_));
    const size_t n_at = static_cast<size_t>(std::max(1, N_atom));
    const size_t bs = static_cast<size_t>(std::max(1, B_samp));
    size_t atom_peak = bs * (n_at * static_cast<size_t>(cfg_.c_atom) * 16ULL +
                             n_at * static_cast<size_t>(cfg_.c_token_diff) * 4ULL) * sizeof(float);
    size_t tok_peak = bs * (n_tok * static_cast<size_t>(cfg_.c_token_diff) * 24ULL) * sizeof(float);
    size_t step_scratch_need = std::max(atom_peak, tok_peak) + (32ULL << 20);
    scratch_arena_.reserve(step_scratch_need);
}

// ============================================================================
// Metal Primitive & Block Runners
// ============================================================================

void PxDesignEngine::run_layernorm(const MetalSlice& X, const MetalSlice& W,
                                   const MetalSlice& B, const MetalSlice& Y,
                                   int rows, int C) {
    if (rows <= 0) return;
    uint32_t threads = (C <= 64) ? 64u : ((C <= 128) ? 128u : 256u);
    LayerNormParams p{
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(C),
        kPxLnEps,
        W.valid() ? 1 : 0,
        B.valid() ? 1 : 0,
        0,
    };
    ctx_.dispatch_grid("layernorm_f32_kernel",
                       static_cast<uint32_t>(rows), 1, 1,
                       threads, 1, 1,
                       {{X, 0}, {W, 1}, {B, 2}, {Y, 3}},
                       &p, sizeof(p), 4,
                       threads * sizeof(float));
}

void PxDesignEngine::run_linear(const MetalSlice& A, const PxWeightMat& W,
                                const MetalSlice* bias, const MetalSlice& Y,
                                int M, int N, int K, PrecisionMode pm,
                                int act, float beta) {
    ctx_.linear(M, N, K, A, W.f32, W.f16_ptr(), bias, Y, pm, &scratch_arena_, act, beta);
}

void PxDesignEngine::run_transition(const MetalSlice& X, const PxTransitionWeightsMetal& w,
                                    const MetalSlice& Y, int rows, int C, int mult,
                                    PrecisionMode pm, float beta_out) {
    MetalArenaScope sc(scratch_arena_);
    int H = C * mult;
    auto x_ln = scratch_arena_.alloc<float>(static_cast<size_t>(rows) * C);
    auto a = scratch_arena_.alloc<float>(static_cast<size_t>(rows) * H);
    auto b = scratch_arena_.alloc<float>(static_cast<size_t>(rows) * H);
    auto mid = scratch_arena_.alloc<float>(static_cast<size_t>(rows) * H);

    run_layernorm(X, w.ln_w, w.ln_b, x_ln, rows, C);
    run_linear(x_ln, w.a_w, nullptr, a, rows, H, C, pm);
    run_linear(x_ln, w.b_w, nullptr, b, rows, H, C, pm);
    size_t tot = static_cast<size_t>(rows) * H;
    CommonSwiGluPairParams sp{static_cast<uint64_t>(tot)};
    ctx_.dispatch_1d("swiglu_pair_f32_kernel", tot, 256,
                     {{a, 0}, {b, 1}, {mid, 2}}, &sp, sizeof(sp), 3);
    run_linear(mid, w.out_w, nullptr, Y, rows, C, H, pm, 0, beta_out);
}

void PxDesignEngine::run_adaln(const MetalSlice& a, const MetalSlice& s,
                               const PxAdaLNWeightsMetal& w, const MetalSlice& out,
                               int rows, int c_a, int c_s, PrecisionMode pm,
                               int cond_rows,
                               const MetalSlice* pre_scale,
                               const MetalSlice* pre_bias) {
    MetalArenaScope sc(scratch_arena_);
    int s_rows = (cond_rows > 0) ? cond_rows : rows;
    auto a_norm = scratch_arena_.alloc<float>(static_cast<size_t>(rows) * c_a);
    run_layernorm(a, MetalSlice{}, MetalSlice{}, a_norm, rows, c_a);

    MetalSlice s_scale = (pre_scale && pre_scale->valid()) ? *pre_scale : MetalSlice{};
    MetalSlice s_bias = (pre_bias && pre_bias->valid()) ? *pre_bias : MetalSlice{};
    if (!s_scale.valid() || !s_bias.valid()) {
        auto s_norm = scratch_arena_.alloc<float>(static_cast<size_t>(s_rows) * c_s);
        s_scale = scratch_arena_.alloc<float>(static_cast<size_t>(s_rows) * c_a);
        s_bias = scratch_arena_.alloc<float>(static_cast<size_t>(s_rows) * c_a);
        run_layernorm(s, w.ln_s_w, MetalSlice{}, s_norm, s_rows, c_s);
        run_linear(s_norm, w.lin_s_w, &w.lin_s_b, s_scale, s_rows, c_a, c_s, pm);
        run_linear(s_norm, w.lin_nb_s_w, nullptr, s_bias, s_rows, c_a, c_s, pm);
    }

    size_t total = static_cast<size_t>(rows) * static_cast<size_t>(c_a);
    size_t cstride = (s_rows < rows) ? (static_cast<size_t>(s_rows) * static_cast<size_t>(c_a)) : 0;
    ElemParams ep{static_cast<uint64_t>(total), static_cast<uint64_t>(cstride)};
    ctx_.dispatch_1d("adaln_combine_kernel", total, 256,
                     {{a_norm, 0}, {s_scale, 1}, {s_bias, 2}, {out, 3}}, &ep, sizeof(ep), 4);
}

void PxDesignEngine::run_cond_transition(const MetalSlice& a, const MetalSlice& s,
                                         const PxCondTransitionWeightsMetal& w,
                                         int rows, int c_a, int c_s, PrecisionMode pm,
                                         int cond_rows,
                                         const PxPrecomputedAtomBlockCondMetal* pre) {
    MetalArenaScope sc(scratch_arena_);
    int s_rows = (cond_rows > 0) ? cond_rows : rows;
    int H = 2 * c_a;
    auto a_mod = scratch_arena_.alloc<float>(static_cast<size_t>(rows) * c_a);
    run_adaln(a, s, w.adaln, a_mod, rows, c_a, c_s, pm, s_rows,
              pre ? &pre->tr_scale : nullptr, pre ? &pre->tr_bias : nullptr);

    auto a1 = scratch_arena_.alloc<float>(static_cast<size_t>(rows) * H);
    auto a2 = scratch_arena_.alloc<float>(static_cast<size_t>(rows) * H);
    auto mid = scratch_arena_.alloc<float>(static_cast<size_t>(rows) * H);
    auto b_out = scratch_arena_.alloc<float>(static_cast<size_t>(rows) * c_a);

    run_linear(a_mod, w.a1_w, nullptr, a1, rows, H, c_a, pm);
    run_linear(a_mod, w.a2_w, nullptr, a2, rows, H, c_a, pm);
    size_t tot_h = static_cast<size_t>(rows) * H;
    CommonSwiGluPairParams sp{static_cast<uint64_t>(tot_h)};
    ctx_.dispatch_1d("swiglu_pair_f32_kernel", tot_h, 256,
                     {{a1, 0}, {a2, 1}, {mid, 2}}, &sp, sizeof(sp), 3);
    run_linear(mid, w.b_w, nullptr, b_out, rows, c_a, H, pm);

    MetalSlice gate = (pre && pre->tr_gate.valid()) ? pre->tr_gate : MetalSlice{};
    if (!gate.valid()) {
        gate = scratch_arena_.alloc<float>(static_cast<size_t>(s_rows) * c_a);
        run_linear(s, w.s_w, &w.s_b, gate, s_rows, c_a, c_s, pm);
    }
    size_t tot_a = static_cast<size_t>(rows) * c_a;
    size_t cstride = (s_rows < rows) ? (static_cast<size_t>(s_rows) * c_a) : 0;
    ElemParams ep{static_cast<uint64_t>(tot_a), static_cast<uint64_t>(cstride)};
    ctx_.dispatch_1d("sigmoid_gate_resadd_kernel", tot_a, 256,
                     {{a, 0}, {gate, 1}, {b_out, 2}}, &ep, sizeof(ep), 3);
}

void PxDesignEngine::run_diff_block(const MetalSlice& a, const MetalSlice& s,
                                    const MetalSlice& bias, const MetalSlice& mask_k,
                                    const PxDiffBlockWeightsMetal& w,
                                    int N_seq, int c_a, int c_s, int n_heads,
                                    bool windowed_atom, int B_samp, PrecisionMode pm,
                                    const PxPrecomputedAtomBlockCondMetal* pre) {
    MetalArenaScope sc(scratch_arena_);
    int rows_q = B_samp * N_seq;
    int hd = c_a / n_heads;

    {
        MetalArenaScope sa(scratch_arena_);
        auto a_mod = scratch_arena_.alloc<float>(static_cast<size_t>(rows_q) * c_a);
        run_adaln(a, s, w.ln_a, a_mod, rows_q, c_a, c_s, pm, N_seq,
                  pre ? &pre->a_scale : nullptr, pre ? &pre->a_bias : nullptr);

        MetalSlice kv_src = a_mod;
        if (w.has_ln_kv) {
            kv_src = scratch_arena_.alloc<float>(static_cast<size_t>(rows_q) * c_a);
            run_adaln(a_mod, s, w.ln_kv, kv_src, rows_q, c_a, c_s, pm, N_seq,
                      pre ? &pre->kv_scale : nullptr, pre ? &pre->kv_bias : nullptr);
        }

        auto Q = scratch_arena_.alloc<float>(static_cast<size_t>(rows_q) * c_a);
        auto K = scratch_arena_.alloc<float>(static_cast<size_t>(rows_q) * c_a);
        auto V = scratch_arena_.alloc<float>(static_cast<size_t>(rows_q) * c_a);
        auto G = scratch_arena_.alloc<float>(static_cast<size_t>(rows_q) * c_a);
        auto O = scratch_arena_.alloc<float>(static_cast<size_t>(rows_q) * c_a);

        run_linear(a_mod, w.q_w, &w.q_b, Q, rows_q, c_a, c_a, pm);
        run_linear(kv_src, w.k_w, nullptr, K, rows_q, c_a, c_a, pm);
        run_linear(kv_src, w.v_w, nullptr, V, rows_q, c_a, c_a, pm);
        run_linear(a_mod, w.g_w, nullptr, G, rows_q, c_a, c_a, pm);

        if (windowed_atom) {
            PxAttnWinParams ap{B_samp, N_seq, n_heads, hd, kPxLocalInf};
            ctx_.dispatch_grid("px_attn_windowed_gated_f32_kernel",
                               static_cast<uint32_t>(rows_q), static_cast<uint32_t>(n_heads), 1,
                               32, 1, 1,
                               {{Q, 0}, {K, 1}, {V, 2}, {G, 3}, {bias, 4}, {mask_k, 5}, {O, 6}},
                               &ap, sizeof(ap), 7);
        } else {
            PxAttnGlobParams ap{B_samp, N_seq, n_heads, hd};
            ctx_.dispatch_grid("px_attn_global_gated_f32_kernel",
                               static_cast<uint32_t>(rows_q), static_cast<uint32_t>(n_heads), 1,
                               32, 1, 1,
                               {{Q, 0}, {K, 1}, {V, 2}, {G, 3}, {bias, 4}, {O, 5}},
                               &ap, sizeof(ap), 6);
        }

        auto O_proj = scratch_arena_.alloc<float>(static_cast<size_t>(rows_q) * c_a);
        run_linear(O, w.o_w, nullptr, O_proj, rows_q, c_a, c_a, pm);

        MetalSlice out_gate = (pre && pre->attn_gate.valid()) ? pre->attn_gate : MetalSlice{};
        if (!out_gate.valid()) {
            out_gate = scratch_arena_.alloc<float>(static_cast<size_t>(N_seq) * c_a);
            run_linear(s, w.a_last_w, &w.a_last_b, out_gate, N_seq, c_a, c_s, pm);
        }
        size_t tot_q = static_cast<size_t>(rows_q) * c_a;
        size_t cstride = (B_samp > 1) ? (static_cast<size_t>(N_seq) * c_a) : 0;
        ElemParams ep{static_cast<uint64_t>(tot_q), static_cast<uint64_t>(cstride)};
        ctx_.dispatch_1d("sigmoid_gate_resadd_kernel", tot_q, 256,
                         {{a, 0}, {out_gate, 1}, {O_proj, 2}}, &ep, sizeof(ep), 3);
    }

    run_cond_transition(a, s, w.trans, rows_q, c_a, c_s, pm, N_seq, pre);
}

void PxDesignEngine::precompute_atom_block_cond(const PxDiffBlockWeightsMetal& blk,
                                                const MetalSlice& d_c_l,
                                                int N_atom,
                                                PxPrecomputedAtomBlockCondMetal& out) {
    const int c_a = cfg_.c_atom;
    const size_t n_el = static_cast<size_t>(N_atom) * c_a;
    out.a_scale = cond_arena_.alloc<float>(n_el);
    out.a_bias = cond_arena_.alloc<float>(n_el);
    out.kv_scale = cond_arena_.alloc<float>(n_el);
    out.kv_bias = cond_arena_.alloc<float>(n_el);
    out.attn_gate = cond_arena_.alloc<float>(n_el);
    out.tr_scale = cond_arena_.alloc<float>(n_el);
    out.tr_bias = cond_arena_.alloc<float>(n_el);
    out.tr_gate = cond_arena_.alloc<float>(n_el);

    MetalArenaScope sc(scratch_arena_);
    auto s_norm = scratch_arena_.alloc<float>(n_el);

    // layernorm_a
    run_layernorm(d_c_l, blk.ln_a.ln_s_w, MetalSlice{}, s_norm, N_atom, c_a);
    run_linear(s_norm, blk.ln_a.lin_s_w, &blk.ln_a.lin_s_b, out.a_scale, N_atom, c_a, c_a, PrecisionMode::Exact);
    run_linear(s_norm, blk.ln_a.lin_nb_s_w, nullptr, out.a_bias, N_atom, c_a, c_a, PrecisionMode::Exact);

    // layernorm_kv
    run_layernorm(d_c_l, blk.ln_kv.ln_s_w, MetalSlice{}, s_norm, N_atom, c_a);
    run_linear(s_norm, blk.ln_kv.lin_s_w, &blk.ln_kv.lin_s_b, out.kv_scale, N_atom, c_a, c_a, PrecisionMode::Exact);
    run_linear(s_norm, blk.ln_kv.lin_nb_s_w, nullptr, out.kv_bias, N_atom, c_a, c_a, PrecisionMode::Exact);

    // attention output gate
    run_linear(d_c_l, blk.a_last_w, &blk.a_last_b, out.attn_gate, N_atom, c_a, c_a, PrecisionMode::Exact);

    // conditioned transition adaln + output gate
    run_layernorm(d_c_l, blk.trans.adaln.ln_s_w, MetalSlice{}, s_norm, N_atom, c_a);
    run_linear(s_norm, blk.trans.adaln.lin_s_w, &blk.trans.adaln.lin_s_b, out.tr_scale, N_atom, c_a, c_a, PrecisionMode::Exact);
    run_linear(s_norm, blk.trans.adaln.lin_nb_s_w, nullptr, out.tr_bias, N_atom, c_a, c_a, PrecisionMode::Exact);
    run_linear(d_c_l, blk.trans.s_w, &blk.trans.s_b, out.tr_gate, N_atom, c_a, c_a, PrecisionMode::Exact);
}

// ============================================================================
// Step-Invariant Conditioning (Strict IEEE FP32, Runs Once per Design)
// ============================================================================

void PxDesignEngine::prepare_condition(const PxDesignHostInputs& in, PxDesignDebugDump* dbg) {
    if (in.N_atom <= 0 || in.N_token <= 0) {
        throw std::runtime_error("PxDesignEngine::prepare_condition: invalid N_atom or N_token");
    }
    const int N_atom = in.N_atom;
    const int N_token = in.N_token;
    const int K_win = (N_atom + cfg_.n_queries - 1) / cfg_.n_queries;
    const size_t NN = static_cast<size_t>(N_token) * static_cast<size_t>(N_token);
    const size_t n_pairs = static_cast<size_t>(K_win) * 32ULL * 128ULL;

    // Ensure exact math shaders are active during strict FP32 conditioning
    bool prev_shaders_exact = shaders_exact_;
    if (!shaders_exact_) {
        ctx_.register_source("pxdesign_metal", vprot::metal::PXDESIGN_METAL_MSL, true);
        shaders_exact_ = true;
    }

    cur_n_atom_ = N_atom;
    cur_n_token_ = N_token;
    cur_k_win_ = K_win;
    cond_arena_.reset();
    scratch_arena_.reset();

    const size_t cond_bytes =
        (static_cast<size_t>(N_atom) * (2ULL + 128ULL + 64ULL * 128ULL) +
         static_cast<size_t>(N_token) * (1ULL + 384ULL) +
         NN * (128ULL + 16ULL * 16ULL) +
         n_pairs * (16ULL + 8ULL * 4ULL) +
         static_cast<size_t>(K_win) * 128ULL) * sizeof(float) +
        (16ULL << 20);
    const size_t cond_scratch_bytes =
        (static_cast<size_t>(N_atom) * (1280ULL + 768ULL) +
         NN * 1400ULL +
         n_pairs * 80ULL) * sizeof(float) +
        (48ULL << 20);
    cond_arena_.reserve(cond_bytes);
    scratch_arena_.reserve(cond_scratch_bytes);

    // Deterministic CSR token->atom list on host
    std::vector<std::vector<int32_t>> tok_lists(static_cast<size_t>(N_token));
    for (int a = 0; a < N_atom; ++a) {
        int t = in.atom_to_token_idx[a];
        if (t >= 0 && t < N_token) tok_lists[t].push_back(a);
    }
    std::vector<int32_t> h_tok_off(static_cast<size_t>(N_token) + 1, 0);
    std::vector<int32_t> h_tok_idx;
    h_tok_idx.reserve(static_cast<size_t>(N_atom));
    for (int t = 0; t < N_token; ++t) {
        h_tok_off[t] = static_cast<int32_t>(h_tok_idx.size());
        for (int32_t a : tok_lists[t]) h_tok_idx.push_back(a);
    }
    h_tok_off[N_token] = static_cast<int32_t>(h_tok_idx.size());

    d_atom_to_tok_ = cond_arena_.alloc<int32_t>(static_cast<size_t>(N_atom));
    d_tok_off_ = cond_arena_.alloc<int32_t>(static_cast<size_t>(N_token) + 1);
    d_tok_idx_ = cond_arena_.alloc<int32_t>(static_cast<size_t>(N_atom));
    d_s_base_ = cond_arena_.alloc<float>(static_cast<size_t>(N_token) * cfg_.c_s);
    d_pair_z_ = cond_arena_.alloc<float>(NN * cfg_.c_z);
    d_c_l_ = cond_arena_.alloc<float>(static_cast<size_t>(N_atom) * cfg_.c_atom);
    d_p_lm_ = cond_arena_.alloc<float>(n_pairs * cfg_.c_atompair);
    d_mask_k_ = cond_arena_.alloc<float>(static_cast<size_t>(K_win) * 128);

    d_enc_bias_.resize(static_cast<size_t>(cfg_.diff_atom_enc_blocks));
    d_dec_bias_.resize(static_cast<size_t>(cfg_.diff_atom_dec_blocks));
    enc_pre_.resize(static_cast<size_t>(cfg_.diff_atom_enc_blocks));
    dec_pre_.resize(static_cast<size_t>(cfg_.diff_atom_dec_blocks));
    for (int b = 0; b < cfg_.diff_atom_enc_blocks; ++b) {
        d_enc_bias_[b] = cond_arena_.alloc<float>(n_pairs * cfg_.diff_atom_enc_heads);
    }
    for (int b = 0; b < cfg_.diff_atom_dec_blocks; ++b) {
        d_dec_bias_[b] = cond_arena_.alloc<float>(n_pairs * cfg_.diff_atom_dec_heads);
    }
    d_tok_bias_.resize(static_cast<size_t>(cfg_.diff_tok_blocks));
    for (int l = 0; l < cfg_.diff_tok_blocks; ++l) {
        d_tok_bias_[l] = cond_arena_.alloc<float>(NN * cfg_.diff_tok_heads);
    }

    std::memcpy(d_atom_to_tok_.ptr<int32_t>(), in.atom_to_token_idx.data(),
                static_cast<size_t>(N_atom) * sizeof(int32_t));
    std::memcpy(d_tok_off_.ptr<int32_t>(), h_tok_off.data(), h_tok_off.size() * sizeof(int32_t));
    std::memcpy(d_tok_idx_.ptr<int32_t>(), h_tok_idx.data(), h_tok_idx.size() * sizeof(int32_t));

    MetalArenaScope sc(scratch_arena_);
    auto d_ref_pos = scratch_arena_.alloc<float>(static_cast<size_t>(N_atom) * 3);
    auto d_ref_charge = scratch_arena_.alloc<float>(static_cast<size_t>(N_atom));
    auto d_ref_mask = scratch_arena_.alloc<float>(static_cast<size_t>(N_atom));
    auto d_ref_elem = scratch_arena_.alloc<float>(static_cast<size_t>(N_atom) * 128);
    auto d_ref_chars = scratch_arena_.alloc<float>(static_cast<size_t>(N_atom) * 256);
    auto d_ref_uid = scratch_arena_.alloc<int32_t>(static_cast<size_t>(N_atom));

    auto d_restype = scratch_arena_.alloc<float>(static_cast<size_t>(N_token) * 36);
    auto d_plddt = scratch_arena_.alloc<float>(static_cast<size_t>(N_token));
    auto d_hotspot = scratch_arena_.alloc<float>(static_cast<size_t>(N_token));
    auto d_add1 = scratch_arena_.alloc<float>(static_cast<size_t>(N_token) * 4);
    auto d_add2 = scratch_arena_.alloc<float>(static_cast<size_t>(N_token) * 4);
    auto d_asym = scratch_arena_.alloc<int32_t>(static_cast<size_t>(N_token));
    auto d_residx = scratch_arena_.alloc<int32_t>(static_cast<size_t>(N_token));
    auto d_ent = scratch_arena_.alloc<int32_t>(static_cast<size_t>(N_token));
    auto d_sym = scratch_arena_.alloc<int32_t>(static_cast<size_t>(N_token));
    auto d_tokidx = scratch_arena_.alloc<int32_t>(static_cast<size_t>(N_token));
    auto d_ctempl = scratch_arena_.alloc<int32_t>(NN);
    auto d_cmask = scratch_arena_.alloc<int32_t>(NN);

    std::memcpy(d_ref_pos.ptr<float>(), in.ref_pos.data(), static_cast<size_t>(N_atom) * 3 * sizeof(float));
    std::memcpy(d_ref_charge.ptr<float>(), in.ref_charge.data(), static_cast<size_t>(N_atom) * sizeof(float));
    std::memcpy(d_ref_mask.ptr<float>(), in.ref_mask.data(), static_cast<size_t>(N_atom) * sizeof(float));
    std::memcpy(d_ref_elem.ptr<float>(), in.ref_element.data(), static_cast<size_t>(N_atom) * 128 * sizeof(float));
    std::memcpy(d_ref_chars.ptr<float>(), in.ref_atom_name_chars.data(), static_cast<size_t>(N_atom) * 256 * sizeof(float));
    std::memcpy(d_ref_uid.ptr<int32_t>(), in.ref_space_uid.data(), static_cast<size_t>(N_atom) * sizeof(int32_t));

    std::memcpy(d_restype.ptr<float>(), in.restype.data(), static_cast<size_t>(N_token) * 36 * sizeof(float));
    std::memcpy(d_plddt.ptr<float>(), in.plddt.data(), static_cast<size_t>(N_token) * sizeof(float));
    std::memcpy(d_hotspot.ptr<float>(), in.hotspot.data(), static_cast<size_t>(N_token) * sizeof(float));
    std::memcpy(d_add1.ptr<float>(), in.add_feat1.data(), static_cast<size_t>(N_token) * 4 * sizeof(float));
    std::memcpy(d_add2.ptr<float>(), in.add_feat2.data(), static_cast<size_t>(N_token) * 4 * sizeof(float));
    std::memcpy(d_asym.ptr<int32_t>(), in.asym_id.data(), static_cast<size_t>(N_token) * sizeof(int32_t));
    std::memcpy(d_residx.ptr<int32_t>(), in.residue_index.data(), static_cast<size_t>(N_token) * sizeof(int32_t));
    std::memcpy(d_ent.ptr<int32_t>(), in.entity_id.data(), static_cast<size_t>(N_token) * sizeof(int32_t));
    std::memcpy(d_sym.ptr<int32_t>(), in.sym_id.data(), static_cast<size_t>(N_token) * sizeof(int32_t));
    std::memcpy(d_tokidx.ptr<int32_t>(), in.token_index.data(), static_cast<size_t>(N_token) * sizeof(int32_t));
    std::memcpy(d_ctempl.ptr<int32_t>(), in.conditional_templ.data(), NN * sizeof(int32_t));
    std::memcpy(d_cmask.ptr<int32_t>(), in.conditional_templ_mask.data(), NN * sizeof(int32_t));

    auto d_asinh_charge = scratch_arena_.alloc<float>(static_cast<size_t>(N_atom));
    auto d_atom_f = scratch_arena_.alloc<float>(static_cast<size_t>(N_atom) * 385);
    auto d_s_inputs = scratch_arena_.alloc<float>(static_cast<size_t>(N_token) * cfg_.c_s_inputs);
    auto d_z_trunk = scratch_arena_.alloc<float>(NN * cfg_.c_z);

    ctx_.begin_batch();

    {
        PxSizeParams sp{static_cast<uint64_t>(N_atom)};
        ctx_.dispatch_1d("px_arcsinh_f32_kernel", static_cast<size_t>(N_atom), 256,
                         {{d_ref_charge, 0}, {d_asinh_charge, 1}}, &sp, sizeof(sp), 2);
        uint32_t na_u = static_cast<uint32_t>(N_atom);
        ctx_.dispatch_1d("px_concat_atom_f_kernel", static_cast<size_t>(N_atom) * 385, 256,
                         {{d_ref_mask, 0}, {d_ref_elem, 1}, {d_ref_chars, 2}, {d_atom_f, 3}},
                         &na_u, sizeof(na_u), 4);
    }

    // 1a. ConditionTemplateEmbedder -> d_z_trunk [N, N, 128]
    {
        PxCondTemplParams tp{static_cast<uint32_t>(NN), static_cast<uint32_t>(cfg_.c_z)};
        ctx_.dispatch_1d("px_embed_cond_templ_kernel", NN * cfg_.c_z, 256,
                         {{d_ctempl, 0}, {d_cmask, 1}, {w_.cond_templ_emb, 2}, {d_z_trunk, 3}},
                         &tp, sizeof(tp), 4);
    }

    // 1b. InputFeatureEmbedderDesign (3-block AtomAttentionEncoder, has_coords=false, c_token=384)
    {
        MetalArenaScope se(scratch_arena_);
        const auto& ew = w_.emb_atom_enc;
        auto c_emb = scratch_arena_.alloc<float>(static_cast<size_t>(N_atom) * cfg_.c_atom);
        run_linear(d_ref_pos, ew.ref_pos_w, nullptr, c_emb, N_atom, cfg_.c_atom, 3, PrecisionMode::Exact, 0, 0.0f);
        run_linear(d_asinh_charge, ew.ref_charge_w, nullptr, c_emb, N_atom, cfg_.c_atom, 1, PrecisionMode::Exact, 0, 1.0f);
        run_linear(d_atom_f, ew.f_w, nullptr, c_emb, N_atom, cfg_.c_atom, 385, PrecisionMode::Exact, 0, 1.0f);
        {
            PxRowsDParams rp{static_cast<uint32_t>(N_atom), static_cast<uint32_t>(cfg_.c_atom)};
            ctx_.dispatch_1d("px_mul_row_mask_f32_kernel", static_cast<size_t>(N_atom) * cfg_.c_atom, 256,
                             {{c_emb, 0}, {d_ref_mask, 1}}, &rp, sizeof(rp), 2);
        }

        auto c_relu = scratch_arena_.alloc<float>(static_cast<size_t>(N_atom) * cfg_.c_atom);
        auto cl_p = scratch_arena_.alloc<float>(static_cast<size_t>(N_atom) * cfg_.c_atompair);
        auto cm_p = scratch_arena_.alloc<float>(static_cast<size_t>(N_atom) * cfg_.c_atompair);
        {
            PxSizeParams sp{static_cast<uint64_t>(N_atom) * cfg_.c_atom};
            ctx_.dispatch_1d("px_relu_f32_kernel", static_cast<size_t>(N_atom) * cfg_.c_atom, 256,
                             {{c_emb, 0}, {c_relu, 1}}, &sp, sizeof(sp), 2);
        }
        run_linear(c_relu, ew.cl_w, nullptr, cl_p, N_atom, cfg_.c_atompair, cfg_.c_atom, PrecisionMode::Exact);
        run_linear(c_relu, ew.cm_w, nullptr, cm_p, N_atom, cfg_.c_atompair, cfg_.c_atom, PrecisionMode::Exact);

        auto p_emb = scratch_arena_.alloc<float>(n_pairs * cfg_.c_atompair);
        {
            PxAtomPairInitParams ap{K_win, N_atom, N_token, cfg_.c_atompair, 0, 1};
            ctx_.dispatch_1d("px_atom_pair_init_kernel", n_pairs, 256,
                             {{d_ref_pos, 0}, {d_ref_uid, 1}, {d_atom_to_tok_, 2},
                              {ew.d_w, 3}, {ew.invd_w, 4}, {ew.v_w, 5},
                              {MetalSlice{}, 6}, {cl_p, 7}, {cm_p, 8},
                              {p_emb, 9}, {d_mask_k_, 10}},
                             &ap, sizeof(ap), 11);
        }

        // small_mlp: p += W5(ReLU(W3(ReLU(W1(ReLU(p))))))
        {
            MetalArenaScope sm(scratch_arena_);
            size_t ptot = n_pairs * cfg_.c_atompair;
            auto t1 = scratch_arena_.alloc<float>(ptot);
            auto t2 = scratch_arena_.alloc<float>(ptot);
            PxSizeParams sp{static_cast<uint64_t>(ptot)};
            ctx_.dispatch_1d("px_relu_f32_kernel", ptot, 256, {{p_emb, 0}, {t1, 1}}, &sp, sizeof(sp), 2);
            run_linear(t1, ew.mlp1_w, nullptr, t2, static_cast<int>(n_pairs), cfg_.c_atompair, cfg_.c_atompair,
                       PrecisionMode::Exact, /*act=*/1, 0.0f);
            run_linear(t2, ew.mlp3_w, nullptr, t1, static_cast<int>(n_pairs), cfg_.c_atompair, cfg_.c_atompair,
                       PrecisionMode::Exact, /*act=*/1, 0.0f);
            run_linear(t1, ew.mlp5_w, nullptr, p_emb, static_cast<int>(n_pairs), cfg_.c_atompair, cfg_.c_atompair,
                       PrecisionMode::Exact, /*act=*/0, /*beta=*/1.0f);
        }

        auto q_emb = scratch_arena_.alloc<float>(static_cast<size_t>(N_atom) * cfg_.c_atom);
        ctx_.copy(q_emb, c_emb, static_cast<size_t>(N_atom) * cfg_.c_atom * sizeof(float));

        auto p_ln = scratch_arena_.alloc<float>(n_pairs * cfg_.c_atompair);
        auto bias = scratch_arena_.alloc<float>(n_pairs * cfg_.emb_atom_heads);
        for (int b = 0; b < cfg_.emb_atom_blocks; ++b) {
            const auto& blk = ew.blocks[b];
            run_layernorm(p_emb, blk.ln_z_w, MetalSlice{}, p_ln, static_cast<int>(n_pairs), cfg_.c_atompair);
            run_linear(p_ln, blk.lin_z_w, nullptr, bias, static_cast<int>(n_pairs), cfg_.emb_atom_heads,
                       cfg_.c_atompair, PrecisionMode::Exact);
            run_diff_block(q_emb, c_emb, bias, d_mask_k_, blk,
                           N_atom, cfg_.c_atom, cfg_.c_atom, cfg_.emb_atom_heads,
                           /*windowed_atom=*/true, /*B_samp=*/1, PrecisionMode::Exact, nullptr);
        }

        auto q_proj = scratch_arena_.alloc<float>(static_cast<size_t>(N_atom) * cfg_.c_token_emb);
        auto a_emb = scratch_arena_.alloc<float>(static_cast<size_t>(N_token) * cfg_.c_token_emb);
        run_linear(q_emb, ew.q_out_w, nullptr, q_proj, N_atom, cfg_.c_token_emb, cfg_.c_atom, PrecisionMode::Exact);
        {
            PxPoolParams pp{1, N_atom, N_token, cfg_.c_token_emb};
            ctx_.dispatch_1d("px_atom_to_tok_mean_pool_kernel",
                             static_cast<size_t>(N_token) * cfg_.c_token_emb, 256,
                             {{q_proj, 0}, {d_tok_off_, 1}, {d_tok_idx_, 2}, {a_emb, 3}},
                             &pp, sizeof(pp), 4);
        }

        auto cat430 = scratch_arena_.alloc<float>(static_cast<size_t>(N_token) * cfg_.emb_in_map_dim);
        {
            uint32_t nt_u = static_cast<uint32_t>(N_token);
            ctx_.dispatch_1d("px_concat_emb_inputs_kernel",
                             static_cast<size_t>(N_token) * cfg_.emb_in_map_dim, 256,
                             {{a_emb, 0}, {d_restype, 1}, {d_plddt, 2}, {d_hotspot, 3},
                              {d_add1, 4}, {d_add2, 5}, {cat430, 6}},
                             &nt_u, sizeof(nt_u), 7);
        }
        run_linear(cat430, w_.emb_input_map_w, &w_.emb_input_map_b, d_s_inputs,
                   N_token, cfg_.c_s_inputs, cfg_.emb_in_map_dim, PrecisionMode::Exact);
    }

    // 2. DiffusionConditioning Static Part -> d_pair_z_, d_s_base_, d_tok_bias_[16]
    {
        MetalArenaScope sd(scratch_arena_);
        auto rel_feat = scratch_arena_.alloc<float>(NN * cfg_.relpe_in_dim);
        {
            PxRelpeParams rp{static_cast<uint32_t>(N_token), cfg_.r_max, cfg_.s_max};
            ctx_.dispatch_1d("px_relpe_features_kernel", NN, 256,
                             {{d_asym, 0}, {d_residx, 1}, {d_ent, 2}, {d_sym, 3}, {d_tokidx, 4}, {rel_feat, 5}},
                             &rp, sizeof(rp), 6);
        }
        auto rel_z = scratch_arena_.alloc<float>(NN * cfg_.c_z);
        run_linear(rel_feat, w_.relpe_w, nullptr, rel_z, static_cast<int>(NN), cfg_.c_z,
                   cfg_.relpe_in_dim, PrecisionMode::Exact);

        auto z_cat = scratch_arena_.alloc<float>(NN * (2 * cfg_.c_z));
        {
            PxConcat2Params cp{static_cast<uint32_t>(NN), static_cast<uint32_t>(cfg_.c_z),
                               static_cast<uint32_t>(cfg_.c_z)};
            ctx_.dispatch_1d("px_concat2_f32_kernel", NN * (2 * cfg_.c_z), 256,
                             {{d_z_trunk, 0}, {rel_z, 1}, {z_cat, 2}}, &cp, sizeof(cp), 3);
        }
        auto z_ln = scratch_arena_.alloc<float>(NN * (2 * cfg_.c_z));
        run_layernorm(z_cat, w_.dc_ln_z_w, MetalSlice{}, z_ln, static_cast<int>(NN), 2 * cfg_.c_z);
        run_linear(z_ln, w_.dc_lin_z_w, nullptr, d_pair_z_, static_cast<int>(NN), cfg_.c_z,
                   2 * cfg_.c_z, PrecisionMode::Exact);
        run_transition(d_pair_z_, w_.dc_trans_z[0], d_pair_z_, static_cast<int>(NN), cfg_.c_z, 2,
                       PrecisionMode::Exact, 1.0f);
        run_transition(d_pair_z_, w_.dc_trans_z[1], d_pair_z_, static_cast<int>(NN), cfg_.c_z, 2,
                       PrecisionMode::Exact, 1.0f);

        const int c_scat = cfg_.c_s + cfg_.c_s_inputs;
        auto s_zeros = scratch_arena_.alloc<float>(static_cast<size_t>(N_token) * cfg_.c_s);
        ctx_.fill_zero(s_zeros, static_cast<size_t>(N_token) * cfg_.c_s * sizeof(float));
        auto s_cat = scratch_arena_.alloc<float>(static_cast<size_t>(N_token) * c_scat);
        {
            PxConcat2Params cp{static_cast<uint32_t>(N_token), static_cast<uint32_t>(cfg_.c_s),
                               static_cast<uint32_t>(cfg_.c_s_inputs)};
            ctx_.dispatch_1d("px_concat2_f32_kernel", static_cast<size_t>(N_token) * c_scat, 256,
                             {{s_zeros, 0}, {d_s_inputs, 1}, {s_cat, 2}}, &cp, sizeof(cp), 3);
        }
        auto s_ln = scratch_arena_.alloc<float>(static_cast<size_t>(N_token) * c_scat);
        run_layernorm(s_cat, w_.dc_ln_s_w, MetalSlice{}, s_ln, N_token, c_scat);
        run_linear(s_ln, w_.dc_lin_s_w, nullptr, d_s_base_, N_token, cfg_.c_s, c_scat, PrecisionMode::Exact);

        auto pz_ln = scratch_arena_.alloc<float>(NN * cfg_.c_z);
        for (int l = 0; l < cfg_.diff_tok_blocks; ++l) {
            const auto& blk = w_.diff_tok_blocks[l];
            run_layernorm(d_pair_z_, blk.ln_z_w, MetalSlice{}, pz_ln, static_cast<int>(NN), cfg_.c_z);
            run_linear(pz_ln, blk.lin_z_w, nullptr, d_tok_bias_[l], static_cast<int>(NN),
                       cfg_.diff_tok_heads, cfg_.c_z, PrecisionMode::Exact);
        }
    }

    // 3. DiffusionModule Step-Invariant Atom Conditioning -> d_c_l_, d_p_lm_, biases, enc_pre_, dec_pre_
    {
        MetalArenaScope sa(scratch_arena_);
        const auto& dw = w_.diff_atom_enc;
        run_linear(d_ref_pos, dw.ref_pos_w, nullptr, d_c_l_, N_atom, cfg_.c_atom, 3, PrecisionMode::Exact, 0, 0.0f);
        run_linear(d_asinh_charge, dw.ref_charge_w, nullptr, d_c_l_, N_atom, cfg_.c_atom, 1, PrecisionMode::Exact, 0, 1.0f);
        run_linear(d_atom_f, dw.f_w, nullptr, d_c_l_, N_atom, cfg_.c_atom, 385, PrecisionMode::Exact, 0, 1.0f);
        {
            PxRowsDParams rp{static_cast<uint32_t>(N_atom), static_cast<uint32_t>(cfg_.c_atom)};
            ctx_.dispatch_1d("px_mul_row_mask_f32_kernel", static_cast<size_t>(N_atom) * cfg_.c_atom, 256,
                             {{d_c_l_, 0}, {d_ref_mask, 1}}, &rp, sizeof(rp), 2);
        }

        auto pz_ln = scratch_arena_.alloc<float>(NN * cfg_.c_z);
        auto z2p = scratch_arena_.alloc<float>(NN * cfg_.c_atompair);
        run_layernorm(d_pair_z_, dw.ln_z_w, MetalSlice{}, pz_ln, static_cast<int>(NN), cfg_.c_z);
        run_linear(pz_ln, dw.lin_z_w, nullptr, z2p, static_cast<int>(NN), cfg_.c_atompair,
                   cfg_.c_z, PrecisionMode::Exact);

        auto c_relu = scratch_arena_.alloc<float>(static_cast<size_t>(N_atom) * cfg_.c_atom);
        auto cl_p = scratch_arena_.alloc<float>(static_cast<size_t>(N_atom) * cfg_.c_atompair);
        auto cm_p = scratch_arena_.alloc<float>(static_cast<size_t>(N_atom) * cfg_.c_atompair);
        {
            PxSizeParams sp{static_cast<uint64_t>(N_atom) * cfg_.c_atom};
            ctx_.dispatch_1d("px_relu_f32_kernel", static_cast<size_t>(N_atom) * cfg_.c_atom, 256,
                             {{d_c_l_, 0}, {c_relu, 1}}, &sp, sizeof(sp), 2);
        }
        run_linear(c_relu, dw.cl_w, nullptr, cl_p, N_atom, cfg_.c_atompair, cfg_.c_atom, PrecisionMode::Exact);
        run_linear(c_relu, dw.cm_w, nullptr, cm_p, N_atom, cfg_.c_atompair, cfg_.c_atom, PrecisionMode::Exact);

        {
            PxAtomPairInitParams ap{K_win, N_atom, N_token, cfg_.c_atompair, 1, 1};
            ctx_.dispatch_1d("px_atom_pair_init_kernel", n_pairs, 256,
                             {{d_ref_pos, 0}, {d_ref_uid, 1}, {d_atom_to_tok_, 2},
                              {dw.d_w, 3}, {dw.invd_w, 4}, {dw.v_w, 5},
                              {z2p, 6}, {cl_p, 7}, {cm_p, 8},
                              {d_p_lm_, 9}, {d_mask_k_, 10}},
                             &ap, sizeof(ap), 11);
        }

        // small_mlp on d_p_lm_
        {
            MetalArenaScope sm(scratch_arena_);
            size_t ptot = n_pairs * cfg_.c_atompair;
            auto t1 = scratch_arena_.alloc<float>(ptot);
            auto t2 = scratch_arena_.alloc<float>(ptot);
            PxSizeParams sp{static_cast<uint64_t>(ptot)};
            ctx_.dispatch_1d("px_relu_f32_kernel", ptot, 256, {{d_p_lm_, 0}, {t1, 1}}, &sp, sizeof(sp), 2);
            run_linear(t1, dw.mlp1_w, nullptr, t2, static_cast<int>(n_pairs), cfg_.c_atompair, cfg_.c_atompair,
                       PrecisionMode::Exact, /*act=*/1, 0.0f);
            run_linear(t2, dw.mlp3_w, nullptr, t1, static_cast<int>(n_pairs), cfg_.c_atompair, cfg_.c_atompair,
                       PrecisionMode::Exact, /*act=*/1, 0.0f);
            run_linear(t1, dw.mlp5_w, nullptr, d_p_lm_, static_cast<int>(n_pairs), cfg_.c_atompair, cfg_.c_atompair,
                       PrecisionMode::Exact, /*act=*/0, /*beta=*/1.0f);
        }

        auto p_ln = scratch_arena_.alloc<float>(n_pairs * cfg_.c_atompair);
        for (int b = 0; b < cfg_.diff_atom_enc_blocks; ++b) {
            const auto& blk = dw.blocks[b];
            run_layernorm(d_p_lm_, blk.ln_z_w, MetalSlice{}, p_ln, static_cast<int>(n_pairs), cfg_.c_atompair);
            run_linear(p_ln, blk.lin_z_w, nullptr, d_enc_bias_[b], static_cast<int>(n_pairs),
                       cfg_.diff_atom_enc_heads, cfg_.c_atompair, PrecisionMode::Exact);
            precompute_atom_block_cond(blk, d_c_l_, N_atom, enc_pre_[b]);
        }
        for (int b = 0; b < cfg_.diff_atom_dec_blocks; ++b) {
            const auto& blk = w_.diff_atom_dec.blocks[b];
            run_layernorm(d_p_lm_, blk.ln_z_w, MetalSlice{}, p_ln, static_cast<int>(n_pairs), cfg_.c_atompair);
            run_linear(p_ln, blk.lin_z_w, nullptr, d_dec_bias_[b], static_cast<int>(n_pairs),
                       cfg_.diff_atom_dec_heads, cfg_.c_atompair, PrecisionMode::Exact);
            precompute_atom_block_cond(blk, d_c_l_, N_atom, dec_pre_[b]);
        }
    }

    ctx_.commit_and_wait();

    if (dbg) {
        dbg->s_inputs.assign(d_s_inputs.ptr<float>(),
                             d_s_inputs.ptr<float>() + static_cast<size_t>(N_token) * cfg_.c_s_inputs);
        dbg->z_trunk.assign(d_z_trunk.ptr<float>(), d_z_trunk.ptr<float>() + NN * cfg_.c_z);
        dbg->pair_z.assign(d_pair_z_.ptr<float>(), d_pair_z_.ptr<float>() + NN * cfg_.c_z);
    }

    cond_ready_ = true;

    if (shaders_exact_ != prev_shaders_exact) {
        ctx_.register_source("pxdesign_metal", vprot::metal::PXDESIGN_METAL_MSL, prev_shaders_exact);
        shaders_exact_ = prev_shaders_exact;
    }
}

// ============================================================================
// Single Diffusion Denoising Step (Batched into Active Command Buffer)
// ============================================================================

void PxDesignEngine::run_denoise_step_body(int B_samp, float t_hat) {
    MetalArenaScope sc(scratch_arena_);
    const int N_atom = cur_n_atom_;
    const int N_token = cur_n_token_;
    const int rows_a = B_samp * N_atom;
    const int rows_t = B_samp * N_token;
    const PrecisionMode pm = fast_mode_ ? PrecisionMode::Fast : PrecisionMode::Exact;

    // 1. Dynamic time conditioning -> s_single [N_token, 384]
    auto s_single = scratch_arena_.alloc<float>(static_cast<size_t>(N_token) * cfg_.c_s);
    {
        MetalArenaScope st(scratch_arena_);
        auto f_emb = scratch_arena_.alloc<float>(cfg_.c_noise);
        auto f_ln = scratch_arena_.alloc<float>(cfg_.c_noise);
        auto n_vec = scratch_arena_.alloc<float>(cfg_.c_s);

        PxFourierParams fp{t_hat, cfg_.sigma_data, static_cast<uint32_t>(cfg_.c_noise)};
        ctx_.dispatch_1d("px_fourier_embed_kernel", static_cast<size_t>(cfg_.c_noise), 256,
                         {{w_.dc_fourier_w, 0}, {w_.dc_fourier_b, 1}, {f_emb, 2}},
                         &fp, sizeof(fp), 3);
        run_layernorm(f_emb, w_.dc_ln_n_w, MetalSlice{}, f_ln, 1, cfg_.c_noise);
        run_linear(f_ln, w_.dc_lin_n_w, nullptr, n_vec, 1, cfg_.c_s, cfg_.c_noise, PrecisionMode::Exact);

        PxRowsDParams rp{static_cast<uint32_t>(N_token), static_cast<uint32_t>(cfg_.c_s)};
        ctx_.dispatch_1d("px_add_bcast_vec_kernel", static_cast<size_t>(N_token) * cfg_.c_s, 256,
                         {{d_s_base_, 0}, {n_vec, 1}, {s_single, 2}}, &rp, sizeof(rp), 3);
        run_transition(s_single, w_.dc_trans_s[0], s_single, N_token, cfg_.c_s, 2, pm, 1.0f);
        run_transition(s_single, w_.dc_trans_s[1], s_single, N_token, cfg_.c_s, 2, pm, 1.0f);
    }

    // 2. Scale noisy coordinates: r_noisy = x_noisy / sqrt(sigma_data^2 + t_hat^2)
    auto r_noisy = scratch_arena_.alloc<float>(static_cast<size_t>(rows_a) * 3);
    {
        size_t tot = static_cast<size_t>(rows_a) * 3;
        PxScaleParams sp{static_cast<uint64_t>(tot), t_hat, cfg_.sigma_data};
        ctx_.dispatch_1d("px_scale_f32_kernel", tot, 256,
                         {{d_x_noisy_, 0}, {r_noisy, 1}}, &sp, sizeof(sp), 2);
    }

    // 3. Atom Attention Encoder (4 blocks, cross_attention_mode=true, precomputed cond)
    auto q_l = scratch_arena_.alloc<float>(static_cast<size_t>(rows_a) * cfg_.c_atom);
    run_linear(r_noisy, w_.diff_atom_enc.lin_r_w, nullptr, q_l, rows_a, cfg_.c_atom, 3, PrecisionMode::Exact);
    {
        PxBcastBatchParams bp{B_samp, N_atom, cfg_.c_atom};
        ctx_.dispatch_1d("px_add_bcast_batch_f32_kernel", static_cast<size_t>(rows_a) * cfg_.c_atom, 256,
                         {{d_c_l_, 0}, {q_l, 1}}, &bp, sizeof(bp), 2);
    }
    for (int b = 0; b < cfg_.diff_atom_enc_blocks; ++b) {
        const auto& blk = w_.diff_atom_enc.blocks[b];
        run_diff_block(q_l, d_c_l_, d_enc_bias_[b], d_mask_k_, blk,
                       N_atom, cfg_.c_atom, cfg_.c_atom, cfg_.diff_atom_enc_heads,
                       /*windowed_atom=*/true, B_samp, pm, &enc_pre_[b]);
    }

    // Aggregate atoms -> tokens: a_token = mean_pool(ReLU(W_q(q_l))) + W_s(LN_s(s_single))
    auto a_token = scratch_arena_.alloc<float>(static_cast<size_t>(rows_t) * cfg_.c_token_diff);
    {
        MetalArenaScope sp(scratch_arena_);
        auto q_proj = scratch_arena_.alloc<float>(static_cast<size_t>(rows_a) * cfg_.c_token_diff);
        run_linear(q_l, w_.diff_atom_enc.q_out_w, nullptr, q_proj, rows_a, cfg_.c_token_diff, cfg_.c_atom, pm);
        PxPoolParams pp{B_samp, N_atom, N_token, cfg_.c_token_diff};
        ctx_.dispatch_1d("px_atom_to_tok_mean_pool_kernel",
                         static_cast<size_t>(rows_t) * cfg_.c_token_diff, 256,
                         {{q_proj, 0}, {d_tok_off_, 1}, {d_tok_idx_, 2}, {a_token, 3}},
                         &pp, sizeof(pp), 4);

        auto s_ln = scratch_arena_.alloc<float>(static_cast<size_t>(N_token) * cfg_.c_s);
        auto s_add = scratch_arena_.alloc<float>(static_cast<size_t>(N_token) * cfg_.c_token_diff);
        run_layernorm(s_single, w_.dm_ln_s_w, MetalSlice{}, s_ln, N_token, cfg_.c_s);
        run_linear(s_ln, w_.dm_lin_s_w, nullptr, s_add, N_token, cfg_.c_token_diff, cfg_.c_s, pm);
        PxBcastBatchParams bp{B_samp, N_token, cfg_.c_token_diff};
        ctx_.dispatch_1d("px_add_bcast_batch_f32_kernel",
                         static_cast<size_t>(rows_t) * cfg_.c_token_diff, 256,
                         {{s_add, 0}, {a_token, 1}}, &bp, sizeof(bp), 2);
    }

    // 4. Token DiffusionTransformer (16 blocks, cross_attention_mode=false)
    for (int l = 0; l < cfg_.diff_tok_blocks; ++l) {
        const auto& blk = w_.diff_tok_blocks[l];
        run_diff_block(a_token, s_single, d_tok_bias_[l], MetalSlice{}, blk,
                       N_token, cfg_.c_token_diff, cfg_.c_s, cfg_.diff_tok_heads,
                       /*windowed_atom=*/false, B_samp, pm, nullptr);
    }

    // 5. Output token LayerNorm -> Atom Attention Decoder (4 blocks)
    {
        MetalArenaScope sd(scratch_arena_);
        auto a_ln = scratch_arena_.alloc<float>(static_cast<size_t>(rows_t) * cfg_.c_token_diff);
        auto a_proj = scratch_arena_.alloc<float>(static_cast<size_t>(rows_t) * cfg_.c_atom);
        run_layernorm(a_token, w_.dm_ln_a_w, MetalSlice{}, a_ln, rows_t, cfg_.c_token_diff);
        run_linear(a_ln, w_.diff_atom_dec.a_in_w, nullptr, a_proj, rows_t, cfg_.c_atom, cfg_.c_token_diff, pm);
        // q_l holds q_skip; accumulate broadcast(a_proj) directly into q_l
        PxBcastTokAtomParams bp{B_samp, N_atom, N_token, cfg_.c_atom, 1};
        ctx_.dispatch_1d("px_broadcast_tok_to_atom_kernel",
                         static_cast<size_t>(rows_a) * cfg_.c_atom, 256,
                         {{a_proj, 0}, {d_atom_to_tok_, 1}, {q_l, 2}}, &bp, sizeof(bp), 3);
    }

    for (int b = 0; b < cfg_.diff_atom_dec_blocks; ++b) {
        const auto& blk = w_.diff_atom_dec.blocks[b];
        run_diff_block(q_l, d_c_l_, d_dec_bias_[b], d_mask_k_, blk,
                       N_atom, cfg_.c_atom, cfg_.c_atom, cfg_.diff_atom_dec_heads,
                       /*windowed_atom=*/true, B_samp, pm, &dec_pre_[b]);
    }

    // Final LN_q -> W_out -> EDM rescale into d_x_denoised_
    auto q_norm = scratch_arena_.alloc<float>(static_cast<size_t>(rows_a) * cfg_.c_atom);
    auto r_update = scratch_arena_.alloc<float>(static_cast<size_t>(rows_a) * 3);
    run_layernorm(q_l, w_.diff_atom_dec.ln_q_w, MetalSlice{}, q_norm, rows_a, cfg_.c_atom);
    run_linear(q_norm, w_.diff_atom_dec.out_w, nullptr, r_update, rows_a, 3, cfg_.c_atom, PrecisionMode::Exact);

    size_t tot_xyz = static_cast<size_t>(rows_a) * 3;
    PxScaleParams ep{static_cast<uint64_t>(tot_xyz), t_hat, cfg_.sigma_data};
    ctx_.dispatch_1d("px_edm_denoise_out_kernel", tot_xyz, 256,
                     {{d_x_noisy_, 0}, {r_update, 1}, {d_x_denoised_, 2}}, &ep, sizeof(ep), 3);
}

void PxDesignEngine::denoise_step(int B_samp,
                                  const float* x_noisy_host,
                                  float t_hat,
                                  std::vector<float>& x_denoised_host,
                                  bool /*use_cuda_graph*/) {
    if (!cond_ready_) {
        throw std::runtime_error("PxDesignEngine::denoise_step called before prepare_condition");
    }
    if (B_samp <= 0) throw std::runtime_error("B_samp must be > 0");
    ensure_io_buffers(B_samp, cur_n_atom_);

    size_t tot = static_cast<size_t>(B_samp) * static_cast<size_t>(cur_n_atom_) * 3;
    std::memcpy(d_x_noisy_.ptr<float>(), x_noisy_host, tot * sizeof(float));

    ctx_.begin_batch();
    run_denoise_step_body(B_samp, t_hat);
    ctx_.commit_and_wait();

    x_denoised_host.assign(d_x_denoised_.ptr<float>(), d_x_denoised_.ptr<float>() + tot);
}

// ============================================================================
// Full Metal GPU EDM Sampling Loop (Algorithm 18 + piecewise_65 eta schedule)
// ============================================================================

void PxDesignEngine::sample_batched(const PxDesignSamplerParams& params,
                                    std::vector<float>& coords_out,
                                    bool /*use_cuda_graph*/) {
    if (!cond_ready_) {
        throw std::runtime_error("PxDesignEngine::sample_batched called before prepare_condition");
    }
    if (params.n_step <= 0 || params.n_sample <= 0) {
        throw std::runtime_error("PxDesignSamplerParams: n_step and n_sample must be > 0");
    }

    const int n_step = params.n_step;
    const int T = n_step + 1;
    std::vector<float> sched(static_cast<size_t>(T), 0.0f);
    double inv_rho = 1.0 / static_cast<double>(params.rho);
    double smax_r = std::pow(static_cast<double>(params.s_max), inv_rho);
    double smin_r = std::pow(static_cast<double>(params.s_min), inv_rho);
    for (int i = 0; i < n_step; ++i) {
        double frac = static_cast<double>(i) / static_cast<double>(n_step);
        double val = static_cast<double>(params.sigma_data) *
                     std::pow(smax_r + frac * (smin_r - smax_r), static_cast<double>(params.rho));
        sched[i] = static_cast<float>(val);
    }
    sched[n_step] = 0.0f;

    const size_t sample_stride = static_cast<size_t>(cur_n_atom_) * 3;
    coords_out.resize(static_cast<size_t>(params.n_sample) * sample_stride);

    int chunk_max = std::max(1, params.batch_chunk);
    int done = 0;
    while (done < params.n_sample) {
        int cur_b = std::min(chunk_max, params.n_sample - done);
        ensure_io_buffers(cur_b, cur_n_atom_);
        size_t tot = static_cast<size_t>(cur_b) * sample_stride;
        size_t n4 = (tot + 3) / 4;
        uint64_t chunk_seed = params.seed + static_cast<uint64_t>(done) * 0x9E3779B97F4A7C15ULL;

        ctx_.begin_batch();
        {
            PxRngStepParams rp{static_cast<uint64_t>(tot), chunk_seed, sched[0], static_cast<uint32_t>(done)};
            ctx_.dispatch_1d("px_init_noise_kernel", n4, 256, {{d_x_cur_, 0}}, &rp, sizeof(rp), 1);
        }
        ctx_.commit_and_wait();

        for (int step_t = 0; step_t < n_step; ++step_t) {
            ctx_.begin_batch();
            if (params.centre_augment) {
                PxAugParams ap{cur_b, cur_n_atom_, chunk_seed, static_cast<uint32_t>(step_t)};
                ctx_.dispatch_grid("px_centre_random_aug_kernel",
                                   static_cast<uint32_t>(cur_b), 1, 1,
                                   256, 1, 1,
                                   {{d_x_cur_, 0}}, &ap, sizeof(ap), 1);
            }

            float c_tau_last = sched[step_t];
            float c_tau = sched[step_t + 1];
            float gamma = (c_tau > params.gamma_min) ? params.gamma0 : 0.0f;
            float t_hat = c_tau_last * (gamma + 1.0f);
            float delta_nl = std::sqrt(std::max(0.0f, t_hat * t_hat - c_tau_last * c_tau_last));
            float noise_scale = params.noise_scale_lambda * delta_nl;

            if (noise_scale > 0.0f) {
                PxRngStepParams np{static_cast<uint64_t>(tot), chunk_seed, noise_scale,
                                   static_cast<uint32_t>(step_t)};
                ctx_.dispatch_1d("px_add_noise_step_kernel", n4, 256,
                                 {{d_x_cur_, 0}, {d_x_noisy_, 1}}, &np, sizeof(np), 2);
            } else {
                ctx_.copy(d_x_noisy_, d_x_cur_, tot * sizeof(float));
            }

            run_denoise_step_body(cur_b, t_hat);

            float eta = eval_eta_schedule(params, step_t, T);
            float coeff = (t_hat > 0.0f) ? (eta * (c_tau - t_hat) / t_hat) : 0.0f;
            PxEulerParams ep{static_cast<uint64_t>(tot), coeff};
            ctx_.dispatch_1d("px_edm_euler_step_kernel", tot, 256,
                             {{d_x_noisy_, 0}, {d_x_denoised_, 1}, {d_x_cur_, 2}},
                             &ep, sizeof(ep), 3);
            ctx_.commit_and_wait();
        }

        std::memcpy(coords_out.data() + static_cast<size_t>(done) * sample_stride,
                    d_x_cur_.ptr<float>(), tot * sizeof(float));
        done += cur_b;
    }
}

size_t PxDesignEngine::trim_scratch() {
    cond_ready_ = false;
    cond_arena_.reset();
    scratch_arena_.reset();
    io_arena_.reset();
    io_cap_elems_ = 0;
    d_x_noisy_ = MetalSlice{};
    d_x_denoised_ = MetalSlice{};
    d_x_cur_ = MetalSlice{};
    return cond_arena_.trim_physical(0) + scratch_arena_.trim_physical(0) + io_arena_.trim_physical(0);
}

MetalMemStats PxDesignEngine::vmm_stats() const {
    MetalMemStats a = cond_arena_.stats();
    MetalMemStats b = scratch_arena_.stats();
    MetalMemStats c = io_arena_.stats();
    MetalMemStats out{};
    out.vmm_active = a.vmm_active || b.vmm_active || c.vmm_active;
    out.virtual_reserved_bytes = a.virtual_reserved_bytes + b.virtual_reserved_bytes + c.virtual_reserved_bytes;
    out.physical_mapped_bytes = a.physical_mapped_bytes + b.physical_mapped_bytes + c.physical_mapped_bytes;
    out.high_water_bytes = a.high_water_bytes + b.high_water_bytes + c.high_water_bytes;
    out.used_bytes = a.used_bytes + b.used_bytes + c.used_bytes;
    return out;
}

}  // namespace pxdesign
}  // namespace vprot
