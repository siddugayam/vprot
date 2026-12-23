#include "complexa_engine.hpp"
#include "complexa_featurizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace vprot {
namespace metal {
extern const char* COMPLEXA_METAL_MSL;
}  // namespace metal
}  // namespace vprot

namespace vprot {
namespace complexa {

using metal::MetalArena;
using metal::MetalArenaScope;
using metal::MetalBuffer;
using metal::MetalContext;
using metal::MetalMemStats;
using metal::MetalSlice;
using metal::MetalWeightSlab;
using metal::PrecisionMode;

namespace {

constexpr float kCxLnEps = 1e-5f;

inline MetalSlice buf_slice(const MetalBuffer& b) {
    return MetalSlice{b.mtl_buf, b.cpu_ptr, 0, b.bytes};
}

inline uint16_t f32_to_f16_bits(float f) {
    __fp16 h = static_cast<__fp16>(f);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

inline uint32_t ln_threads_for_dim(int D) {
    if (D <= 128) return 128;
    if (D >= 2048) return 512;
    return 256;
}

// Parameter structs mirroring complexa_metal.metal byte-for-byte
struct CxTimeEmbedParams {
    float t_ca;
    float t_lat;
    uint32_t edim;
};

struct CxIdxEmbedParams {
    uint32_t N;
    uint32_t edim;
};

struct CxBinderSeqParams {
    uint32_t B;
    uint32_t N_b;
    uint32_t latent_dim;
    uint32_t idx_emb_dim;
    uint32_t out_dim;
    int32_t has_sc;
};

struct CxBinderPairParams {
    uint32_t B;
    uint32_t N_b;
    int32_t has_sc;
};

struct CxUpperRightPairParams {
    uint32_t B;
    uint32_t N_b;
    uint32_t N_t;
};

struct CxLowerRightPairParams {
    uint32_t N_t;
};

struct CxConcatSeqsParams {
    uint32_t B;
    uint32_t N_b;
    uint32_t N_t;
    uint32_t D;
};

struct CxDecoderSeqParams {
    uint32_t B;
    uint32_t N;
    uint32_t latent_dim;
};

struct CxSliceBinderParams {
    uint32_t B;
    uint32_t N_ext;
    uint32_t N_binder;
    uint32_t D;
};

struct CxDecoderPostParams {
    uint32_t B;
    uint32_t N;
    int32_t abs_coors;
};

struct CxBiasParams {
    uint64_t rows;
    uint32_t cols;
};

struct CxLnParams {
    uint32_t rows;
    uint32_t D;
    float eps;
    int32_t has_gamma;
    int32_t has_beta;
};

struct CxTwoClassAdaLnParams {
    uint32_t rows;
    uint32_t N_ext;
    uint32_t N_binder;
    uint32_t D;
    float eps;
};

struct CxPairBcastAdaLnParams {
    uint32_t rows;
    uint32_t Dp;
    float eps;
};

struct CxQkvLnParams {
    uint32_t rows;
    uint32_t D;
    float eps;
};

struct CxAttnPairBiasParams {
    uint32_t B;
    uint32_t N;
    uint32_t H;
    uint32_t hd;
    uint32_t bias_stride_h;
    uint32_t bias_head_off;
    float scale;
};

struct CxFillNormalParams {
    uint64_t total;
    uint64_t seed;
    uint32_t stream_id;
    uint32_t tag;
};

struct CxZeroComParams {
    uint32_t B;
    uint32_t N;
};

struct CxFlowStepParams {
    uint64_t total;
    uint64_t seed;
    float t;
    float dt;
    float gt;
    float sc_scale_noise;
    float t_lim_ode;
    int32_t mode_code;
    int32_t write_xsc;
    uint32_t step_id;
    uint32_t mod_tag;
};

// Dispatch helpers
void dispatch_layernorm(MetalContext& ctx,
                        const MetalSlice& x,
                        const MetalSlice& gamma,
                        const MetalSlice& beta,
                        const MetalSlice& y,
                        int rows, int D, float eps, bool out_f16) {
    if (rows <= 0 || D <= 0) return;
    CxLnParams p{
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(D),
        eps,
        gamma.valid() ? 1 : 0,
        beta.valid() ? 1 : 0,
    };
    ctx.dispatch_grid(out_f16 ? "cx_layernorm_f16_kernel" : "cx_layernorm_f32_kernel",
                      static_cast<uint32_t>(rows), 1, 1,
                      ln_threads_for_dim(D), 1, 1,
                      {{x, 0}, {gamma, 1}, {beta, 2}, {y, 3}},
                      &p, sizeof(p), 4);
}

void dispatch_two_class_adaln(MetalContext& ctx,
                              const MetalSlice& x,
                              const MetalSlice& gamma_lin2,
                              const MetalSlice& beta2,
                              const MetalSlice& out,
                              int rows, int N_ext, int N_binder, int D,
                              float eps, bool out_f16) {
    if (rows <= 0 || D <= 0) return;
    CxTwoClassAdaLnParams p{
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(N_ext),
        static_cast<uint32_t>(N_binder),
        static_cast<uint32_t>(D),
        eps,
    };
    ctx.dispatch_grid(out_f16 ? "cx_two_class_adaln_f16_kernel" : "cx_two_class_adaln_f32_kernel",
                      static_cast<uint32_t>(rows), 1, 1,
                      ln_threads_for_dim(D), 1, 1,
                      {{x, 0}, {gamma_lin2, 1}, {beta2, 2}, {out, 3}},
                      &p, sizeof(p), 4);
}

void dispatch_two_class_scale_resadd(MetalContext& ctx,
                                     const MetalSlice& x,
                                     const MetalSlice& delta,
                                     const MetalSlice& gate_lin2,
                                     int rows, int N_ext, int N_binder, int D) {
    if (rows <= 0 || D <= 0) return;
    CxTwoClassAdaLnParams p{
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(N_ext),
        static_cast<uint32_t>(N_binder),
        static_cast<uint32_t>(D),
        0.0f,
    };
    ctx.dispatch_1d("cx_two_class_scale_resadd_kernel",
                    static_cast<size_t>(rows) * static_cast<size_t>(D), 256,
                    {{x, 0}, {delta, 1}, {gate_lin2, 2}},
                    &p, sizeof(p), 3);
}

void dispatch_swiglu_chunk(MetalContext& ctx,
                           const MetalSlice& inp,
                           const MetalSlice& out,
                           int rows, int H, bool out_f16) {
    if (rows <= 0 || H <= 0) return;
    metal::CommonSwiGluSplitParams p{static_cast<uint64_t>(rows), static_cast<uint32_t>(H), 0};
    ctx.dispatch_1d(out_f16 ? "swiglu_split_f16_kernel" : "swiglu_split_f32_kernel",
                    static_cast<size_t>(rows) * static_cast<size_t>(H), 256,
                    {{inp, 0}, {out, 1}},
                    &p, sizeof(p), 2);
}

void dispatch_attn_pair_bias(MetalContext& ctx,
                             const MetalSlice& Q,
                             const MetalSlice& K,
                             const MetalSlice& V,
                             const MetalSlice& G,
                             const MetalSlice& all_bias,
                             const MetalSlice& O,
                             int B, int N, int H, int hd,
                             int bias_stride_h, int bias_head_off,
                             bool out_f16) {
    CxAttnPairBiasParams p{
        static_cast<uint32_t>(B),
        static_cast<uint32_t>(N),
        static_cast<uint32_t>(H),
        static_cast<uint32_t>(hd),
        static_cast<uint32_t>(bias_stride_h),
        static_cast<uint32_t>(bias_head_off),
        1.0f / std::sqrt(static_cast<float>(hd)),
    };
    const char* kname = nullptr;
    int BK = 32;
    if (hd <= 64) {
        BK = 32;
        kname = out_f16 ? "cx_attn_pair_bias_d64_f16" : "cx_attn_pair_bias_d64_f32";
    } else if (hd <= 128) {
        BK = 16;
        kname = out_f16 ? "cx_attn_pair_bias_d128_f16" : "cx_attn_pair_bias_d128_f32";
    } else if (hd <= 256) {
        BK = 8;
        kname = out_f16 ? "cx_attn_pair_bias_d256_f16" : "cx_attn_pair_bias_d256_f32";
    } else {
        throw std::runtime_error("Complexa attention supports head_dim <= 256");
    }
    size_t smem = 2ULL * static_cast<size_t>(BK) * static_cast<size_t>(hd) * sizeof(float);
    uint32_t gx = static_cast<uint32_t>((N + 3) / 4);
    ctx.dispatch_grid(kname, gx, static_cast<uint32_t>(H), static_cast<uint32_t>(B),
                      128, 1, 1,
                      {{Q, 0}, {K, 1}, {V, 2}, {G, 3}, {all_bias, 4}, {O, 5}},
                      &p, sizeof(p), 6, smem);
}

// Weight binding helpers (exact mirror of csrc/cuda/complexa/complexa_weights.cuh)
CxAdaLNWeights bind_cx_adaln(const MetalWeightSlab& slab, const std::string& pfx) {
    CxAdaLNWeights w;
    w.norm_cond_w = slab.f32(pfx + "norm_cond.weight");
    w.norm_cond_b = slab.f32(pfx + "norm_cond.bias");
    w.gamma_w = slab.f32(pfx + "to_gamma.0.weight");
    w.gamma_b = slab.f32(pfx + "to_gamma.0.bias");
    w.beta_w = slab.f32(pfx + "to_beta.weight");
    return w;
}

CxOutputScaleWeights bind_cx_scale(const MetalWeightSlab& slab, const std::string& pfx) {
    CxOutputScaleWeights w;
    w.gamma_w = slab.f32(pfx + "to_adaln_zero_gamma.0.weight");
    w.gamma_b = slab.f32(pfx + "to_adaln_zero_gamma.0.bias");
    return w;
}

CxTransitionWeights bind_cx_trans(const MetalWeightSlab& slab, const std::string& pfx) {
    CxTransitionWeights w;
    const auto& out_tv = slab.get(pfx + "linear_out.weight");
    w.dim_inner = static_cast<int>(out_tv.shape[1]);
    w.swish_w = slab.f32(pfx + "swish_linear.0.weight");
    w.out_w = out_tv.slice;
    if (slab.has_f16()) {
        w.swish_w16 = slab.f16(pfx + "swish_linear.0.weight");
        w.out_w16 = slab.f16(pfx + "linear_out.weight");
    }
    return w;
}

CxBlockWeights bind_cx_block(const MetalWeightSlab& slab, const std::string& pfx) {
    CxBlockWeights w;
    const std::string m = pfx + "mhba.";
    w.attn_adaln = bind_cx_adaln(slab, m + "adaln.");
    w.node_norm_w = slab.f32(m + "mha.node_norm.weight");
    w.node_norm_b = slab.f32(m + "mha.node_norm.bias");
    w.qkv_w = slab.f32(m + "mha.to_qkv.weight");
    w.qkv_b = slab.f32(m + "mha.to_qkv.bias");
    w.q_ln_w = slab.f32(m + "mha.q_layer_norm.weight");
    w.q_ln_b = slab.f32(m + "mha.q_layer_norm.bias");
    w.k_ln_w = slab.f32(m + "mha.k_layer_norm.weight");
    w.k_ln_b = slab.f32(m + "mha.k_layer_norm.bias");
    w.g_w = slab.f32(m + "mha.to_g.weight");
    w.g_b = slab.f32(m + "mha.to_g.bias");
    w.out_w = slab.f32(m + "mha.to_out_node.weight");
    w.out_b = slab.f32(m + "mha.to_out_node.bias");
    w.pair_norm_w = slab.f32(m + "mha.pair_norm.weight");
    w.pair_norm_b = slab.f32(m + "mha.pair_norm.bias");
    w.to_bias_w = slab.f32(m + "mha.to_bias.weight");
    w.attn_scale = bind_cx_scale(slab, m + "scale_output.");

    if (slab.has_f16()) {
        w.qkv_w16 = slab.f16(m + "mha.to_qkv.weight");
        w.g_w16 = slab.f16(m + "mha.to_g.weight");
        w.out_w16 = slab.f16(m + "mha.to_out_node.weight");
    }

    const std::string t = pfx + "transition.";
    w.trans_adaln = bind_cx_adaln(slab, t + "adaln.");
    w.trans = bind_cx_trans(slab, t + "transition.");
    w.trans_scale = bind_cx_scale(slab, t + "scale_output.");
    return w;
}

ComplexaDenoiserWeights bind_denoiser_weights(const MetalWeightSlab& slab, ComplexaDenoiserConfig& cfg) {
    ComplexaDenoiserWeights w;
    const auto& init_tv = slab.get("init_repr_factory.linear_out.weight");
    cfg.token_dim = static_cast<int>(init_tv.shape[0]);
    cfg.init_seq_in_dim = static_cast<int>(init_tv.shape[1]);

    const auto& cond_tv = slab.get("cond_factory.linear_out.weight");
    cfg.dim_cond = static_cast<int>(cond_tv.shape[0]);
    cfg.cond_seq_in_dim = static_cast<int>(cond_tv.shape[1]);

    const auto& pair_tv = slab.get("pair_repr_builder.init_repr_factory.linear_out.weight");
    cfg.pair_repr_dim = static_cast<int>(pair_tv.shape[0]);
    cfg.pair_init_in_dim = static_cast<int>(pair_tv.shape[1]);

    const auto& lat_tv = slab.get("local_latents_linear.1.weight");
    cfg.latent_dim = static_cast<int>(lat_tv.shape[0]);

    const auto& b0_tv = slab.get("transformer_layers.0.mhba.mha.to_bias.weight");
    cfg.nheads = static_cast<int>(b0_tv.shape[0]);

    int nl = 0;
    while (slab.has("transformer_layers." + std::to_string(nl) + ".mhba.mha.to_qkv.weight")) ++nl;
    cfg.nlayers = nl;

    w.init_seq_w = init_tv.slice;
    w.cond_seq_w = cond_tv.slice;
    w.trans_c1 = bind_cx_trans(slab, "transition_c_1.");
    w.trans_c2 = bind_cx_trans(slab, "transition_c_2.");

    w.pair_init_w = pair_tv.slice;
    w.pair_init_ln_w = slab.f32("pair_repr_builder.init_repr_factory.ln_out.weight");
    w.pair_init_ln_b = slab.f32("pair_repr_builder.init_repr_factory.ln_out.bias");
    w.pair_cond_w = slab.f32("pair_repr_builder.cond_factory.linear_out.weight");
    w.pair_cond_ln_w = slab.f32("pair_repr_builder.cond_factory.ln_out.weight");
    w.pair_cond_ln_b = slab.f32("pair_repr_builder.cond_factory.ln_out.bias");
    w.pair_adaln = bind_cx_adaln(slab, "pair_repr_builder.adaln.");

    cfg.has_concat = slab.has("concat_factory.linear_out.weight");
    if (cfg.has_concat) {
        const auto& ctv = slab.get("concat_factory.linear_out.weight");
        cfg.concat_seq_in_dim = static_cast<int>(ctv.shape[1]);
        w.concat_seq_w = ctv.slice;
    }
    cfg.has_concat_pair = slab.has("concat_pair_factory.linear_out.weight");
    if (cfg.has_concat_pair) {
        const auto& cptv = slab.get("concat_pair_factory.linear_out.weight");
        cfg.concat_pair_in_dim = static_cast<int>(cptv.shape[1]);
        w.concat_pair_w = cptv.slice;
    }

    w.layers.resize(static_cast<size_t>(cfg.nlayers));
    for (int l = 0; l < cfg.nlayers; ++l) {
        w.layers[l] = bind_cx_block(slab, "transformer_layers." + std::to_string(l) + ".");
    }

    w.ca_ln_w = slab.f32("ca_linear.0.weight");
    w.ca_ln_b = slab.f32("ca_linear.0.bias");
    w.ca_w = slab.f32("ca_linear.1.weight");

    w.lat_ln_w = slab.f32("local_latents_linear.0.weight");
    w.lat_ln_b = slab.f32("local_latents_linear.0.bias");
    w.lat_w = lat_tv.slice;
    return w;
}

ComplexaDecoderWeights bind_decoder_weights(const MetalWeightSlab& slab, ComplexaDecoderConfig& cfg) {
    ComplexaDecoderWeights w;
    const auto& init_tv = slab.get("init_repr_factory.linear_out.weight");
    cfg.token_dim = static_cast<int>(init_tv.shape[0]);
    cfg.latent_dim = static_cast<int>(init_tv.shape[1]) - 3;

    const auto& pair_tv = slab.get("pair_rep_factory.linear_out.weight");
    cfg.pair_repr_dim = static_cast<int>(pair_tv.shape[0]);

    const auto& c1_tv = slab.get("transition_c_1.linear_out.weight");
    cfg.dim_cond = static_cast<int>(c1_tv.shape[0]);

    const auto& b0_tv = slab.get("transformer_layers.0.mhba.mha.to_bias.weight");
    cfg.nheads = static_cast<int>(b0_tv.shape[0]);

    int nl = 0;
    while (slab.has("transformer_layers." + std::to_string(nl) + ".mhba.mha.to_qkv.weight")) ++nl;
    cfg.nlayers = nl;

    w.init_seq_w = init_tv.slice;
    w.pair_init_w = pair_tv.slice;
    w.trans_c1 = bind_cx_trans(slab, "transition_c_1.");
    w.trans_c2 = bind_cx_trans(slab, "transition_c_2.");

    w.layers.resize(static_cast<size_t>(cfg.nlayers));
    for (int l = 0; l < cfg.nlayers; ++l) {
        w.layers[l] = bind_cx_block(slab, "transformer_layers." + std::to_string(l) + ".");
    }

    w.logit_ln_w = slab.f32("logit_linear.0.weight");
    w.logit_ln_b = slab.f32("logit_linear.0.bias");
    w.logit_w = slab.f32("logit_linear.1.weight");

    w.struct_ln_w = slab.f32("struct_linear.0.weight");
    w.struct_ln_b = slab.f32("struct_linear.0.bias");
    w.struct_w = slab.f32("struct_linear.1.weight");
    return w;
}

std::vector<float> build_flow_schedule(const ModalitySamplerParams& p, int nsteps) {
    std::vector<float> ts(static_cast<size_t>(nsteps) + 1, 0.0f);
    if (p.schedule_mode == "uniform") {
        for (int i = 0; i <= nsteps; ++i) ts[i] = static_cast<float>(i) / static_cast<float>(nsteps);
    } else if (p.schedule_mode == "power") {
        for (int i = 0; i <= nsteps; ++i) {
            double u = static_cast<double>(i) / static_cast<double>(nsteps);
            ts[i] = static_cast<float>(std::pow(u, static_cast<double>(p.schedule_p)));
        }
    } else {
        // "log": 1 - logspace(-p1, 0, nsteps+1).flip(0), normalized to [0, 1]
        double p1 = static_cast<double>(p.schedule_p);
        double max_v = 1.0 - std::pow(10.0, -p1);
        for (int i = 0; i <= nsteps; ++i) {
            double u = static_cast<double>(i) / static_cast<double>(nsteps);
            double v = 1.0 - std::pow(10.0, -p1 * u);
            ts[i] = static_cast<float>(v / max_v);
        }
    }
    ts[0] = 0.0f;
    ts[nsteps] = 1.0f;
    return ts;
}

std::vector<float> build_gt_schedule(const ModalitySamplerParams& p, const std::vector<float>& ts) {
    int nsteps = static_cast<int>(ts.size()) - 1;
    std::vector<float> gt(static_cast<size_t>(nsteps), 0.0f);
    constexpr double kHalfPi = 1.57079632679489661923;
    constexpr double kEps = 1e-2;
    for (int i = 0; i < nsteps; ++i) {
        double t = std::clamp(static_cast<double>(ts[i]), 0.0, 1.0 - 1e-5);
        double g = 0.0;
        if (p.gt_mode == "1-t/t") {
            g = (1.0 - t) / (t + kEps);
        } else if (p.gt_mode == "tan") {
            double arg = (1.0 - t) * kHalfPi;
            g = kHalfPi * std::sin(arg) / (std::cos(arg) + kEps);
        } else {
            g = 1.0 / (t + kEps);
        }
        gt[i] = static_cast<float>(g);
    }
    return gt;
}

}  // namespace

// ============================================================================
// CxFoldedPairBias
// ============================================================================

void CxFoldedPairBias::release() {
    w_f32.release();
    w_f16.release();
    b_f32.release();
    nlayers = nheads = dim_pair = 0;
}

void CxFoldedPairBias::build(const std::vector<CxBlockWeights>& blocks, int H, int Dp) {
    release();
    nlayers = static_cast<int>(blocks.size());
    nheads = H;
    dim_pair = Dp;
    int LH = nlayers * H;
    size_t w_count = static_cast<size_t>(LH) * static_cast<size_t>(Dp);

    w_f32.allocate(w_count * sizeof(float));
    w_f16.allocate(w_count * sizeof(uint16_t));
    b_f32.allocate(static_cast<size_t>(LH) * sizeof(float));

    float* wf = w_f32.data<float>();
    uint16_t* wh = w_f16.data<uint16_t>();
    float* bf = b_f32.data<float>();

    for (int l = 0; l < nlayers; ++l) {
        const float* pn_w = blocks[l].pair_norm_w.ptr<float>();
        const float* pn_b = blocks[l].pair_norm_b.ptr<float>();
        const float* tb_w = blocks[l].to_bias_w.ptr<float>();
        for (int h = 0; h < H; ++h) {
            double bsum = 0.0;
            size_t row_off = static_cast<size_t>(l * H + h) * static_cast<size_t>(Dp);
            for (int c = 0; c < Dp; ++c) {
                float wv = tb_w[static_cast<size_t>(h) * static_cast<size_t>(Dp) + c];
                float folded = wv * pn_w[c];
                wf[row_off + c] = folded;
                wh[row_off + c] = f32_to_f16_bits(folded);
                bsum += static_cast<double>(wv) * static_cast<double>(pn_b[c]);
            }
            bf[static_cast<size_t>(l * H + h)] = static_cast<float>(bsum);
        }
    }
}

// ============================================================================
// ComplexaEngine Lifecycle & Weight Binding
// ============================================================================

ComplexaEngine::ComplexaEngine() = default;
ComplexaEngine::~ComplexaEngine() = default;

void ComplexaEngine::ensure_shaders_registered() {
    bool exact_math = !fast_mode_;
    if (!shaders_registered_ || shaders_exact_math_ != exact_math) {
        ctx_.register_source("complexa_metal", metal::COMPLEXA_METAL_MSL, exact_math);
        shaders_registered_ = true;
        shaders_exact_math_ = exact_math;
    }
}

void ComplexaEngine::bind_f16_views() {
    if (dn_slab_.has_f16()) {
        dn_w_.init_seq_w16 = dn_slab_.f16("init_repr_factory.linear_out.weight");
        dn_w_.pair_init_w16 = dn_slab_.f16("pair_repr_builder.init_repr_factory.linear_out.weight");
        if (dn_cfg_.has_concat_pair) {
            dn_w_.concat_pair_w16 = dn_slab_.f16("concat_pair_factory.linear_out.weight");
        }
        for (int l = 0; l < dn_cfg_.nlayers; ++l) {
            std::string pfx = "transformer_layers." + std::to_string(l) + ".";
            dn_w_.layers[l].qkv_w16 = dn_slab_.f16(pfx + "mhba.mha.to_qkv.weight");
            dn_w_.layers[l].g_w16 = dn_slab_.f16(pfx + "mhba.mha.to_g.weight");
            dn_w_.layers[l].out_w16 = dn_slab_.f16(pfx + "mhba.mha.to_out_node.weight");
            dn_w_.layers[l].trans.swish_w16 = dn_slab_.f16(pfx + "transition.transition.swish_linear.0.weight");
            dn_w_.layers[l].trans.out_w16 = dn_slab_.f16(pfx + "transition.transition.linear_out.weight");
        }
    }
    if (has_decoder_ && dec_slab_.has_f16()) {
        dec_w_.pair_init_w16 = dec_slab_.f16("pair_rep_factory.linear_out.weight");
        for (int l = 0; l < dec_cfg_.nlayers; ++l) {
            std::string pfx = "transformer_layers." + std::to_string(l) + ".";
            dec_w_.layers[l].qkv_w16 = dec_slab_.f16(pfx + "mhba.mha.to_qkv.weight");
            dec_w_.layers[l].g_w16 = dec_slab_.f16(pfx + "mhba.mha.to_g.weight");
            dec_w_.layers[l].out_w16 = dec_slab_.f16(pfx + "mhba.mha.to_out_node.weight");
            dec_w_.layers[l].trans.swish_w16 = dec_slab_.f16(pfx + "transition.transition.swish_linear.0.weight");
            dec_w_.layers[l].trans.out_w16 = dec_slab_.f16(pfx + "transition.transition.linear_out.weight");
        }
    }
}

void ComplexaEngine::load_weights(const std::string& denoiser_cudw,
                                  const std::string& ae_cudw,
                                  bool fast_mode) {
    target_ready_ = false;
    fast_caches_ready_ = false;

    dn_slab_.load(denoiser_cudw);
    dn_cfg_ = ComplexaDenoiserConfig{};
    dn_w_ = bind_denoiser_weights(dn_slab_, dn_cfg_);
    dn_folded_bias_.build(dn_w_.layers, dn_cfg_.nheads, dn_cfg_.pair_repr_dim);

    has_decoder_ = !ae_cudw.empty();
    if (has_decoder_) {
        dec_slab_.load(ae_cudw);
        dec_cfg_ = ComplexaDecoderConfig{};
        dec_w_ = bind_decoder_weights(dec_slab_, dec_cfg_);
        dec_folded_bias_.build(dec_w_.layers, dec_cfg_.nheads, dec_cfg_.pair_repr_dim);
    } else {
        dec_slab_.release();
        dec_folded_bias_.release();
    }

    set_fast_mode(fast_mode);
    scratch_arena_.reserve(2ULL << 20);
}

void ComplexaEngine::set_fast_mode(bool fast_mode) {
    fast_mode_ = fast_mode;
    mode_ = fast_mode ? PrecisionMode::Fast : PrecisionMode::Exact;
    ensure_shaders_registered();
    if (fast_mode_ && !fast_caches_ready_ && dn_slab_.num_tensors() > 0) {
        dn_slab_.build_f16_shadow();
        if (has_decoder_) {
            dec_slab_.build_f16_shadow();
        }
        bind_f16_views();
        fast_caches_ready_ = true;
    }
}

void ComplexaEngine::ensure_denoise_io(int B, int N_binder) {
    size_t bn = static_cast<size_t>(B) * static_cast<size_t>(N_binder);
    if (bn > dn_io_cap_bn_) {
        d_xt_ca_.allocate(bn * 3 * sizeof(float));
        d_xt_lat_.allocate(bn * static_cast<size_t>(dn_cfg_.latent_dim) * sizeof(float));
        d_xsc_ca_.allocate(bn * 3 * sizeof(float));
        d_xsc_lat_.allocate(bn * static_cast<size_t>(dn_cfg_.latent_dim) * sizeof(float));
        d_v_ca_.allocate(bn * 3 * sizeof(float));
        d_v_lat_.allocate(bn * static_cast<size_t>(dn_cfg_.latent_dim) * sizeof(float));
        dn_io_cap_bn_ = bn;
    }

    const size_t n_ext = static_cast<size_t>(N_binder + cur_n_target_);
    const size_t bs = static_cast<size_t>(B);
    const size_t pair_tot = bs * n_ext * n_ext;
    const size_t seq_tot = bs * n_ext;
    const size_t need_scratch =
        (pair_tot * static_cast<size_t>(dn_cfg_.pair_repr_dim * 4 + dn_cfg_.nlayers * dn_cfg_.nheads + 320) +
         seq_tot * static_cast<size_t>(dn_cfg_.token_dim * 24)) * sizeof(float) +
        (64ULL << 20);
    scratch_arena_.reserve(need_scratch);
}

void ComplexaEngine::ensure_decode_io(int B, int N) {
    size_t bn = static_cast<size_t>(B) * static_cast<size_t>(N);
    if (bn > dec_io_cap_bn_) {
        d_dec_ca_.allocate(bn * 3 * sizeof(float));
        d_dec_lat_.allocate(bn * static_cast<size_t>(dec_cfg_.latent_dim) * sizeof(float));
        d_dec_coors_.allocate(bn * 37 * 3 * sizeof(float));
        d_dec_logits_.allocate(bn * 20 * sizeof(float));
        dec_io_cap_bn_ = bn;
    }

    const size_t bs = static_cast<size_t>(B);
    const size_t n = static_cast<size_t>(N);
    const size_t pair_tot = bs * n * n;
    const size_t seq_tot = bs * n;
    const size_t need_scratch =
        (pair_tot * static_cast<size_t>(dec_cfg_.pair_repr_dim * 4 + dec_cfg_.nlayers * dec_cfg_.nheads + 256) +
         seq_tot * static_cast<size_t>(dec_cfg_.token_dim * 24)) * sizeof(float) +
        (64ULL << 20);
    scratch_arena_.reserve(need_scratch);
}

// ============================================================================
// Shared Linear & DiT Block Building Helpers
// ============================================================================

void ComplexaEngine::linear_f32in(int M, int N, int K,
                                  const MetalSlice& A,
                                  const MetalSlice& W_f32,
                                  const MetalSlice* W_f16,
                                  const MetalSlice* bias,
                                  const MetalSlice& Y,
                                  bool force_f32_weights) {
    const MetalSlice* w16 = (!force_f32_weights && fast_mode_ && W_f16 && W_f16->valid()) ? W_f16 : nullptr;
    ctx_.linear(M, N, K, A, W_f32, w16, bias, Y, mode_, &scratch_arena_);
}

void ComplexaEngine::linear_f16in(int M, int N, int K,
                                  const MetalSlice& A_f16,
                                  const MetalSlice& W_f16,
                                  const MetalSlice* bias,
                                  const MetalSlice& Y) {
    ctx_.gemm_nt(M, N, K, A_f16, W_f16, Y, 1.0f, 0.0f, true);
    if (bias && bias->valid()) {
        CxBiasParams p{static_cast<uint64_t>(M), static_cast<uint32_t>(N)};
        ctx_.dispatch_1d("cx_add_bias_f32_kernel",
                         static_cast<size_t>(M) * static_cast<size_t>(N), 256,
                         {{Y, 0}, {*bias, 1}}, &p, sizeof(p), 2);
    }
}

void ComplexaEngine::compute_two_class_adaln_params(const MetalSlice& cond2,
                                                    const CxAdaLNWeights& w,
                                                    const MetalSlice& gamma_lin2,
                                                    const MetalSlice& beta2,
                                                    int dim, int dim_cond) {
    MetalArenaScope sc(scratch_arena_);
    MetalSlice c_norm = scratch_arena_.alloc<float>(static_cast<size_t>(2) * static_cast<size_t>(dim_cond));
    dispatch_layernorm(ctx_, cond2, w.norm_cond_w, w.norm_cond_b, c_norm, 2, dim_cond, kCxLnEps, false);
    linear_f32in(2, dim, dim_cond, c_norm, w.gamma_w, nullptr, &w.gamma_b, gamma_lin2, true);
    linear_f32in(2, dim, dim_cond, c_norm, w.beta_w, nullptr, nullptr, beta2, true);
}

void ComplexaEngine::run_transition_c_f32(const MetalSlice& x,
                                          const CxTransitionWeights& w,
                                          const MetalSlice& y,
                                          int rows, int dim) {
    MetalArenaScope sc(scratch_arena_);
    int H = w.dim_inner;
    MetalSlice sw_in = scratch_arena_.alloc<float>(static_cast<size_t>(rows) * static_cast<size_t>(2 * H));
    MetalSlice sw_out = scratch_arena_.alloc<float>(static_cast<size_t>(rows) * static_cast<size_t>(H));
    linear_f32in(rows, 2 * H, dim, x, w.swish_w, nullptr, nullptr, sw_in, true);
    dispatch_swiglu_chunk(ctx_, sw_in, sw_out, rows, H, false);
    linear_f32in(rows, dim, H, sw_out, w.out_w, nullptr, nullptr, y, true);
}

void ComplexaEngine::compute_all_layer_biases(const MetalSlice& pair_rep,
                                              const CxFoldedPairBias& folded,
                                              const MetalSlice& all_bias_out,
                                              int total_pairs) {
    MetalArenaScope sc(scratch_arena_);
    int LH = folded.nlayers * folded.nheads;
    int Dp = folded.dim_pair;
    MetalSlice empty{};
    MetalSlice bias = folded.b_f32_slice();
    bool use_f16 = fast_mode_ && (total_pairs > 16) && ((Dp % 4) == 0) && ((LH % 4) == 0);
    if (use_f16) {
        MetalSlice z_hat = scratch_arena_.alloc<uint16_t>(static_cast<size_t>(total_pairs) * static_cast<size_t>(Dp));
        dispatch_layernorm(ctx_, pair_rep, empty, empty, z_hat, total_pairs, Dp, kCxLnEps, true);
        linear_f16in(total_pairs, LH, Dp, z_hat, folded.w_f16_slice(), &bias, all_bias_out);
    } else {
        MetalSlice z_hat = scratch_arena_.alloc<float>(static_cast<size_t>(total_pairs) * static_cast<size_t>(Dp));
        dispatch_layernorm(ctx_, pair_rep, empty, empty, z_hat, total_pairs, Dp, kCxLnEps, false);
        linear_f32in(total_pairs, LH, Dp, z_hat, folded.w_f32_slice(), nullptr, &bias, all_bias_out, true);
    }
}

void ComplexaEngine::run_cx_block(const MetalSlice& x,
                                  const MetalSlice& all_bias,
                                  const MetalSlice& cond2,
                                  const CxBlockWeights& w,
                                  int B, int N_ext, int N_binder, int D, int H, int dim_cond,
                                  int bias_stride_h, int bias_head_off) {
    const int rows = B * N_ext;
    const int hd = D / H;
    const size_t row_d = static_cast<size_t>(rows) * static_cast<size_t>(D);
    const bool use_f16_proj = fast_mode_ && (rows > 16) && ((D % 4) == 0) && w.qkv_w16.valid();

    // 1. MultiHeadBiasedAttentionADALN_MM
    {
        MetalArenaScope sa(scratch_arena_);
        MetalSlice gamma2 = scratch_arena_.alloc<float>(static_cast<size_t>(2 * D));
        MetalSlice beta2 = scratch_arena_.alloc<float>(static_cast<size_t>(2 * D));
        MetalSlice out_g2 = scratch_arena_.alloc<float>(static_cast<size_t>(2 * D));
        compute_two_class_adaln_params(cond2, w.attn_adaln, gamma2, beta2, D, dim_cond);
        linear_f32in(2, D, dim_cond, cond2, w.attn_scale.gamma_w, nullptr, &w.attn_scale.gamma_b, out_g2, true);

        MetalSlice x_ad = scratch_arena_.alloc<float>(row_d);
        dispatch_two_class_adaln(ctx_, x, gamma2, beta2, x_ad, rows, N_ext, N_binder, D, kCxLnEps, false);

        MetalSlice qkv = scratch_arena_.alloc<float>(row_d * 3u);
        MetalSlice G = scratch_arena_.alloc<float>(row_d);
        if (use_f16_proj) {
            MetalSlice x_nn_f16 = scratch_arena_.alloc<uint16_t>(row_d);
            dispatch_layernorm(ctx_, x_ad, w.node_norm_w, w.node_norm_b, x_nn_f16, rows, D, kCxLnEps, true);
            linear_f16in(rows, 3 * D, D, x_nn_f16, w.qkv_w16, &w.qkv_b, qkv);
            linear_f16in(rows, D, D, x_nn_f16, w.g_w16, &w.g_b, G);
        } else {
            MetalSlice x_nn = scratch_arena_.alloc<float>(row_d);
            dispatch_layernorm(ctx_, x_ad, w.node_norm_w, w.node_norm_b, x_nn, rows, D, kCxLnEps, false);
            linear_f32in(rows, 3 * D, D, x_nn, w.qkv_w, &w.qkv_w16, &w.qkv_b, qkv);
            linear_f32in(rows, D, D, x_nn, w.g_w, &w.g_w16, &w.g_b, G);
        }

        MetalSlice Q = scratch_arena_.alloc<float>(row_d);
        MetalSlice K = scratch_arena_.alloc<float>(row_d);
        MetalSlice V = scratch_arena_.alloc<float>(row_d);
        CxQkvLnParams qkv_p{static_cast<uint32_t>(rows), static_cast<uint32_t>(D), kCxLnEps};
        ctx_.dispatch_grid("cx_qkv_qkln_f32_kernel",
                           static_cast<uint32_t>(rows), 1, 1,
                           ln_threads_for_dim(D), 1, 1,
                           {{qkv, 0}, {w.q_ln_w, 1}, {w.q_ln_b, 2}, {w.k_ln_w, 3}, {w.k_ln_b, 4},
                            {Q, 5}, {K, 6}, {V, 7}},
                           &qkv_p, sizeof(qkv_p), 8);

        MetalSlice O_proj = scratch_arena_.alloc<float>(row_d);
        if (use_f16_proj) {
            MetalSlice O_f16 = scratch_arena_.alloc<uint16_t>(row_d);
            dispatch_attn_pair_bias(ctx_, Q, K, V, G, all_bias, O_f16,
                                    B, N_ext, H, hd, bias_stride_h, bias_head_off, true);
            linear_f16in(rows, D, D, O_f16, w.out_w16, &w.out_b, O_proj);
        } else {
            MetalSlice O_f32 = scratch_arena_.alloc<float>(row_d);
            dispatch_attn_pair_bias(ctx_, Q, K, V, G, all_bias, O_f32,
                                    B, N_ext, H, hd, bias_stride_h, bias_head_off, false);
            linear_f32in(rows, D, D, O_f32, w.out_w, &w.out_w16, &w.out_b, O_proj);
        }
        dispatch_two_class_scale_resadd(ctx_, x, O_proj, out_g2, rows, N_ext, N_binder, D);
    }

    // 2. TransitionADALN
    {
        MetalArenaScope st(scratch_arena_);
        MetalSlice gamma2 = scratch_arena_.alloc<float>(static_cast<size_t>(2 * D));
        MetalSlice beta2 = scratch_arena_.alloc<float>(static_cast<size_t>(2 * D));
        MetalSlice out_g2 = scratch_arena_.alloc<float>(static_cast<size_t>(2 * D));
        compute_two_class_adaln_params(cond2, w.trans_adaln, gamma2, beta2, D, dim_cond);
        linear_f32in(2, D, dim_cond, cond2, w.trans_scale.gamma_w, nullptr, &w.trans_scale.gamma_b, out_g2, true);

        int H_in = w.trans.dim_inner;
        MetalSlice sw_in = scratch_arena_.alloc<float>(static_cast<size_t>(rows) * static_cast<size_t>(2 * H_in));
        MetalSlice tr_out = scratch_arena_.alloc<float>(row_d);
        bool use_f16_tr = use_f16_proj && ((H_in % 4) == 0) && w.trans.swish_w16.valid() && w.trans.out_w16.valid();
        if (use_f16_tr) {
            MetalSlice x_ad_f16 = scratch_arena_.alloc<uint16_t>(row_d);
            dispatch_two_class_adaln(ctx_, x, gamma2, beta2, x_ad_f16, rows, N_ext, N_binder, D, kCxLnEps, true);
            linear_f16in(rows, 2 * H_in, D, x_ad_f16, w.trans.swish_w16, nullptr, sw_in);
            MetalSlice sw_out_f16 = scratch_arena_.alloc<uint16_t>(static_cast<size_t>(rows) * static_cast<size_t>(H_in));
            dispatch_swiglu_chunk(ctx_, sw_in, sw_out_f16, rows, H_in, true);
            linear_f16in(rows, D, H_in, sw_out_f16, w.trans.out_w16, nullptr, tr_out);
        } else {
            MetalSlice x_ad = scratch_arena_.alloc<float>(row_d);
            dispatch_two_class_adaln(ctx_, x, gamma2, beta2, x_ad, rows, N_ext, N_binder, D, kCxLnEps, false);
            linear_f32in(rows, 2 * H_in, D, x_ad, w.trans.swish_w, &w.trans.swish_w16, nullptr, sw_in);
            MetalSlice sw_out = scratch_arena_.alloc<float>(static_cast<size_t>(rows) * static_cast<size_t>(H_in));
            dispatch_swiglu_chunk(ctx_, sw_in, sw_out, rows, H_in, false);
            linear_f32in(rows, D, H_in, sw_out, w.trans.out_w, &w.trans.out_w16, nullptr, tr_out);
        }
        dispatch_two_class_scale_resadd(ctx_, x, tr_out, out_g2, rows, N_ext, N_binder, D);
    }
}

// ============================================================================
// Step-Invariant Target Conditioning (Hoisted Once per Design in Strict FP32)
// ============================================================================

void ComplexaEngine::prepare_target(const ComplexaTargetInputs& target, int N_binder) {
    if (N_binder <= 0) throw std::runtime_error("N_binder must be > 0");
    if (target.N_target > 0 && (!dn_cfg_.has_concat || !dn_cfg_.has_concat_pair)) {
        throw std::runtime_error("Loaded denoiser checkpoint does not contain target concat weights");
    }

    ensure_shaders_registered();
    cur_n_binder_ = N_binder;
    cur_n_target_ = target.N_target;
    cond_arena_.reset();
    scratch_arena_.reset();

    const size_t nt = static_cast<size_t>(cur_n_target_);
    const size_t nb = static_cast<size_t>(cur_n_binder_);
    const size_t cond_bytes =
        (nb * static_cast<size_t>(dn_cfg_.idx_emb_dim) +
         nt * static_cast<size_t>(dn_cfg_.token_dim + 16) +
         nt * nt * static_cast<size_t>(dn_cfg_.pair_repr_dim)) * sizeof(float) +
        (16ULL << 20);
    const size_t tmp_bytes =
        (nt * 512ULL + nt * nt * 256ULL) * sizeof(float) + (32ULL << 20);
    cond_arena_.reserve(cond_bytes);
    scratch_arena_.reserve(tmp_bytes);

    d_idx_emb_ = cond_arena_.alloc<float>(nb * static_cast<size_t>(dn_cfg_.idx_emb_dim));
    d_target_seq_rep_ = MetalSlice{};
    d_target_lr_pair_ = MetalSlice{};
    d_target_bb4_ = MetalSlice{};
    d_target_has_cb_ = MetalSlice{};
    d_target_hs_ = MetalSlice{};

    // Prepare host data into shared Metal buffers before batching GPU work
    MetalArenaScope sc(scratch_arena_);
    MetalSlice d_concat_in{};
    MetalSlice d_pdb_idx{};
    MetalSlice d_chains{};
    if (cur_n_target_ > 0) {
        d_target_seq_rep_ = cond_arena_.alloc<float>(nt * static_cast<size_t>(dn_cfg_.token_dim));
        d_target_lr_pair_ = cond_arena_.alloc<float>(nt * nt * static_cast<size_t>(dn_cfg_.pair_repr_dim));
        d_target_bb4_ = cond_arena_.alloc<float>(nt * 12u);
        d_target_has_cb_ = cond_arena_.alloc<uint8_t>(nt);
        d_target_hs_ = cond_arena_.alloc<float>(nt);

        float* bb4_ptr = d_target_bb4_.ptr<float>();
        uint8_t* cb_ptr = d_target_has_cb_.ptr<uint8_t>();
        for (size_t i = 0; i < nt; ++i) {
            cb_ptr[i] = target.target_mask[i * 37u + 3u];
            for (int a = 0; a < 4; ++a) {
                float m = target.target_mask[i * 37u + static_cast<size_t>(a)] ? 1.0f : 0.0f;
                for (int c = 0; c < 3; ++c) {
                    bb4_ptr[i * 12u + static_cast<size_t>(a * 3 + c)] =
                        target.x_target[(i * 37u + static_cast<size_t>(a)) * 3u + static_cast<size_t>(c)] * m;
                }
            }
        }
        std::memcpy(d_target_hs_.ptr<float>(), target.target_hotspot_mask.data(), nt * sizeof(float));

        std::vector<float> h_concat = compute_target_concat_feats(target);
        d_concat_in = scratch_arena_.alloc<float>(h_concat.size());
        std::memcpy(d_concat_in.ptr<float>(), h_concat.data(), h_concat.size() * sizeof(float));

        d_pdb_idx = scratch_arena_.alloc<int32_t>(nt);
        d_chains = scratch_arena_.alloc<int32_t>(nt);
        std::memcpy(d_pdb_idx.ptr<int32_t>(), target.target_pdb_idx.data(), nt * sizeof(int32_t));
        std::memcpy(d_chains.ptr<int32_t>(), target.target_chains.data(), nt * sizeof(int32_t));
    }

    ctx_.begin_batch();
    {
        CxIdxEmbedParams ip{static_cast<uint32_t>(N_binder), static_cast<uint32_t>(dn_cfg_.idx_emb_dim)};
        ctx_.dispatch_1d("cx_idx_embed_kernel",
                         nb * static_cast<size_t>(dn_cfg_.idx_emb_dim), 256,
                         {{d_idx_emb_, 0}}, &ip, sizeof(ip), 1);
    }

    if (cur_n_target_ > 0) {
        // Strict FP32 for step-invariant target projections (matches CUDA prepare_target)
        ctx_.gemm_nt(cur_n_target_, dn_cfg_.token_dim, dn_cfg_.concat_seq_in_dim,
                     d_concat_in, dn_w_.concat_seq_w, d_target_seq_rep_, 1.0f, 0.0f, false);

        size_t nt2 = nt * nt;
        MetalSlice d_lr_raw = scratch_arena_.alloc<float>(nt2 * static_cast<size_t>(dn_cfg_.concat_pair_in_dim));
        CxLowerRightPairParams lrp{static_cast<uint32_t>(cur_n_target_)};
        ctx_.dispatch_1d("cx_build_lower_right_pair_feats_kernel",
                         nt2, 256,
                         {{d_target_bb4_, 0}, {d_target_has_cb_, 1}, {d_pdb_idx, 2},
                          {d_chains, 3}, {d_target_hs_, 4}, {d_lr_raw, 5}},
                         &lrp, sizeof(lrp), 6);
        ctx_.gemm_nt(static_cast<int>(nt2), dn_cfg_.pair_repr_dim, dn_cfg_.concat_pair_in_dim,
                     d_lr_raw, dn_w_.concat_pair_w, d_target_lr_pair_, 1.0f, 0.0f, false);
    }
    ctx_.commit_and_wait();
    target_ready_ = true;
}

// ============================================================================
// Denoiser Forward Body (14L LocalLatentsTransformer)
// ============================================================================

void ComplexaEngine::run_denoise_body(int B, float t_ca, float t_lat, bool has_sc) {
    MetalArenaScope sc(scratch_arena_);
    const int N_b = cur_n_binder_;
    const int N_t = cur_n_target_;
    const int N_ext = N_b + N_t;
    const int D = dn_cfg_.token_dim;
    const int Dp = dn_cfg_.pair_repr_dim;
    const int Dc = dn_cfg_.dim_cond;
    const int H = dn_cfg_.nheads;
    const int L = dn_cfg_.nlayers;

    MetalSlice s_xt_ca = buf_slice(d_xt_ca_);
    MetalSlice s_xt_lat = buf_slice(d_xt_lat_);
    MetalSlice s_xsc_ca = buf_slice(d_xsc_ca_);
    MetalSlice s_xsc_lat = buf_slice(d_xsc_lat_);
    MetalSlice s_v_ca = buf_slice(d_v_ca_);
    MetalSlice s_v_lat = buf_slice(d_v_lat_);

    // 1. Two-class conditioning vector cond2 [2, Dc]: row 0 = binder c(t_ca, t_lat), row 1 = zeros (target)
    MetalSlice t_emb512 = scratch_arena_.alloc<float>(static_cast<size_t>(dn_cfg_.cond_seq_in_dim));
    {
        CxTimeEmbedParams tp{t_ca, t_lat, static_cast<uint32_t>(dn_cfg_.t_emb_dim)};
        ctx_.dispatch_1d("cx_time_embed_pair_kernel",
                         static_cast<size_t>(dn_cfg_.cond_seq_in_dim), 256,
                         {{t_emb512, 0}}, &tp, sizeof(tp), 1);
    }

    MetalSlice cond2 = scratch_arena_.alloc<float>(static_cast<size_t>(2 * Dc));
    ctx_.fill_zero(cond2, static_cast<size_t>(2 * Dc) * sizeof(float));
    {
        MetalArenaScope st(scratch_arena_);
        MetalSlice c0 = scratch_arena_.alloc<float>(static_cast<size_t>(Dc));
        MetalSlice c1 = scratch_arena_.alloc<float>(static_cast<size_t>(Dc));
        linear_f32in(1, Dc, dn_cfg_.cond_seq_in_dim, t_emb512, dn_w_.cond_seq_w, nullptr, nullptr, c0, true);
        run_transition_c_f32(c0, dn_w_.trans_c1, c1, 1, Dc);
        run_transition_c_f32(c1, dn_w_.trans_c2, cond2, 1, Dc);
    }

    // 2. Initial sequence representation -> seqs [B, N_ext, D]
    MetalSlice seqs = scratch_arena_.alloc<float>(static_cast<size_t>(B) * static_cast<size_t>(N_ext) * static_cast<size_t>(D));
    {
        MetalArenaScope ss(scratch_arena_);
        size_t tot_raw = static_cast<size_t>(B) * static_cast<size_t>(N_b) * static_cast<size_t>(dn_cfg_.init_seq_in_dim);
        MetalSlice raw_seq = scratch_arena_.alloc<float>(tot_raw);
        CxBinderSeqParams bsp{
            static_cast<uint32_t>(B),
            static_cast<uint32_t>(N_b),
            static_cast<uint32_t>(dn_cfg_.latent_dim),
            static_cast<uint32_t>(dn_cfg_.idx_emb_dim),
            static_cast<uint32_t>(dn_cfg_.init_seq_in_dim),
            has_sc ? 1 : 0,
        };
        ctx_.dispatch_1d("cx_build_binder_seq_feats_kernel", tot_raw, 256,
                         {{s_xt_ca, 0}, {s_xt_lat, 1}, {s_xsc_ca, 2}, {s_xsc_lat, 3},
                          {d_idx_emb_, 4}, {raw_seq, 5}},
                         &bsp, sizeof(bsp), 6);

        MetalSlice binder_s = (N_t > 0)
            ? scratch_arena_.alloc<float>(static_cast<size_t>(B) * static_cast<size_t>(N_b) * static_cast<size_t>(D))
            : seqs;
        linear_f32in(B * N_b, D, dn_cfg_.init_seq_in_dim,
                     raw_seq, dn_w_.init_seq_w, &dn_w_.init_seq_w16, nullptr, binder_s);

        if (N_t > 0) {
            size_t tot_ext = static_cast<size_t>(B) * static_cast<size_t>(N_ext) * static_cast<size_t>(D);
            CxConcatSeqsParams cp{
                static_cast<uint32_t>(B),
                static_cast<uint32_t>(N_b),
                static_cast<uint32_t>(N_t),
                static_cast<uint32_t>(D),
            };
            ctx_.dispatch_1d("cx_concat_seqs_kernel", tot_ext, 256,
                             {{binder_s, 0}, {d_target_seq_rep_, 1}, {seqs, 2}},
                             &cp, sizeof(cp), 3);
        }
    }

    // 3. Pair representation -> fused all-layer biases [B, N_ext, N_ext, L * H]
    MetalSlice all_bias = scratch_arena_.alloc<float>(
        static_cast<size_t>(B) * static_cast<size_t>(N_ext) * static_cast<size_t>(N_ext) * static_cast<size_t>(L * H));
    {
        MetalArenaScope sp(scratch_arena_);
        int nb2 = B * N_b * N_b;
        MetalSlice pair_raw = scratch_arena_.alloc<float>(
            static_cast<size_t>(nb2) * static_cast<size_t>(dn_cfg_.pair_init_in_dim));
        CxBinderPairParams bpp{
            static_cast<uint32_t>(B),
            static_cast<uint32_t>(N_b),
            has_sc ? 1 : 0,
        };
        ctx_.dispatch_1d("cx_build_binder_pair_feats_kernel", static_cast<size_t>(nb2), 256,
                         {{s_xt_ca, 0}, {s_xsc_ca, 1}, {pair_raw, 2}},
                         &bpp, sizeof(bpp), 3);

        MetalSlice ul_pair = scratch_arena_.alloc<float>(static_cast<size_t>(nb2) * static_cast<size_t>(Dp));
        MetalSlice ul_tmp = scratch_arena_.alloc<float>(static_cast<size_t>(nb2) * static_cast<size_t>(Dp));
        linear_f32in(nb2, Dp, dn_cfg_.pair_init_in_dim,
                     pair_raw, dn_w_.pair_init_w, &dn_w_.pair_init_w16, nullptr, ul_tmp);
        dispatch_layernorm(ctx_, ul_tmp, dn_w_.pair_init_ln_w, dn_w_.pair_init_ln_b,
                           ul_pair, nb2, Dp, kCxLnEps, false);

        // PairReprBuilder AdaLN (single broadcast row from t_emb512)
        MetalSlice pc_raw = scratch_arena_.alloc<float>(static_cast<size_t>(Dc));
        MetalSlice pc_ln = scratch_arena_.alloc<float>(static_cast<size_t>(Dc));
        MetalSlice pc_nc = scratch_arena_.alloc<float>(static_cast<size_t>(Dc));
        MetalSlice p_gam = scratch_arena_.alloc<float>(static_cast<size_t>(Dp));
        MetalSlice p_bet = scratch_arena_.alloc<float>(static_cast<size_t>(Dp));
        linear_f32in(1, Dc, dn_cfg_.pair_cond_in_dim, t_emb512, dn_w_.pair_cond_w, nullptr, nullptr, pc_raw, true);
        dispatch_layernorm(ctx_, pc_raw, dn_w_.pair_cond_ln_w, dn_w_.pair_cond_ln_b, pc_ln, 1, Dc, kCxLnEps, false);
        dispatch_layernorm(ctx_, pc_ln, dn_w_.pair_adaln.norm_cond_w, dn_w_.pair_adaln.norm_cond_b,
                           pc_nc, 1, Dc, kCxLnEps, false);
        linear_f32in(1, Dp, Dc, pc_nc, dn_w_.pair_adaln.gamma_w, nullptr, &dn_w_.pair_adaln.gamma_b, p_gam, true);
        linear_f32in(1, Dp, Dc, pc_nc, dn_w_.pair_adaln.beta_w, nullptr, nullptr, p_bet, true);

        CxPairBcastAdaLnParams pbp{static_cast<uint32_t>(nb2), static_cast<uint32_t>(Dp), kCxLnEps};
        ctx_.dispatch_grid("cx_pair_bcast_adaln_f32_kernel",
                           static_cast<uint32_t>(nb2), 1, 1,
                           ln_threads_for_dim(Dp), 1, 1,
                           {{ul_pair, 0}, {p_gam, 1}, {p_bet, 2}},
                           &pbp, sizeof(pbp), 3);

        MetalSlice pair_final = ul_pair;
        if (N_t > 0) {
            int ur_pairs = B * N_b * N_t;
            MetalSlice ur_raw = scratch_arena_.alloc<float>(
                static_cast<size_t>(ur_pairs) * static_cast<size_t>(dn_cfg_.concat_pair_in_dim));
            CxUpperRightPairParams urp{
                static_cast<uint32_t>(B),
                static_cast<uint32_t>(N_b),
                static_cast<uint32_t>(N_t),
            };
            ctx_.dispatch_1d("cx_build_upper_right_pair_feats_kernel", static_cast<size_t>(ur_pairs), 256,
                             {{s_xt_ca, 0}, {d_target_bb4_, 1}, {d_target_has_cb_, 2},
                              {d_target_hs_, 3}, {ur_raw, 4}},
                             &urp, sizeof(urp), 5);
            MetalSlice ur_proj = scratch_arena_.alloc<float>(static_cast<size_t>(ur_pairs) * static_cast<size_t>(Dp));
            linear_f32in(ur_pairs, Dp, dn_cfg_.concat_pair_in_dim,
                         ur_raw, dn_w_.concat_pair_w, &dn_w_.concat_pair_w16, nullptr, ur_proj);

            size_t tot_ep = static_cast<size_t>(B) * static_cast<size_t>(N_ext) * static_cast<size_t>(N_ext) * static_cast<size_t>(Dp);
            MetalSlice ext_pair = scratch_arena_.alloc<float>(tot_ep);
            CxConcatSeqsParams ap{
                static_cast<uint32_t>(B),
                static_cast<uint32_t>(N_b),
                static_cast<uint32_t>(N_t),
                static_cast<uint32_t>(Dp),
            };
            ctx_.dispatch_1d("cx_assemble_ext_pair_kernel", tot_ep, 256,
                             {{ul_pair, 0}, {ur_proj, 1}, {d_target_lr_pair_, 2}, {ext_pair, 3}},
                             &ap, sizeof(ap), 4);
            pair_final = ext_pair;
        }

        compute_all_layer_biases(pair_final, dn_folded_bias_, all_bias, B * N_ext * N_ext);
    }

    // 4. Run 14 sequential MultiheadAttnAndTransition layers
    for (int l = 0; l < L; ++l) {
        run_cx_block(seqs, all_bias, cond2, dn_w_.layers[l],
                     B, N_ext, N_b, D, H, Dc, L * H, l * H);
    }

    // 5. Slice binder tokens [B, N_b, D] -> output heads (ca_linear & local_latents_linear)
    MetalSlice binder_out = seqs;
    if (N_t > 0) {
        size_t tot_sl = static_cast<size_t>(B) * static_cast<size_t>(N_b) * static_cast<size_t>(D);
        MetalSlice sliced = scratch_arena_.alloc<float>(tot_sl);
        CxSliceBinderParams slp{
            static_cast<uint32_t>(B),
            static_cast<uint32_t>(N_ext),
            static_cast<uint32_t>(N_b),
            static_cast<uint32_t>(D),
        };
        ctx_.dispatch_1d("cx_slice_binder_kernel", tot_sl, 256,
                         {{seqs, 0}, {sliced, 1}}, &slp, sizeof(slp), 2);
        binder_out = sliced;
    }

    int rows_b = B * N_b;
    MetalSlice ln_ca = scratch_arena_.alloc<float>(static_cast<size_t>(rows_b) * static_cast<size_t>(D));
    MetalSlice ln_lat = scratch_arena_.alloc<float>(static_cast<size_t>(rows_b) * static_cast<size_t>(D));
    dispatch_layernorm(ctx_, binder_out, dn_w_.ca_ln_w, dn_w_.ca_ln_b, ln_ca, rows_b, D, kCxLnEps, false);
    dispatch_layernorm(ctx_, binder_out, dn_w_.lat_ln_w, dn_w_.lat_ln_b, ln_lat, rows_b, D, kCxLnEps, false);
    linear_f32in(rows_b, 3, D, ln_ca, dn_w_.ca_w, nullptr, nullptr, s_v_ca, true);
    linear_f32in(rows_b, dn_cfg_.latent_dim, D, ln_lat, dn_w_.lat_w, nullptr, nullptr, s_v_lat, true);
}

void ComplexaEngine::denoise_step(int B,
                                  const float* xt_ca_host,
                                  const float* xt_lat_host,
                                  const float* xsc_ca_host,
                                  const float* xsc_lat_host,
                                  float t_ca,
                                  float t_lat,
                                  bool has_sc,
                                  ComplexaDebugDump& out,
                                  bool use_cuda_graph) {
    (void)use_cuda_graph;
    if (!target_ready_) throw std::runtime_error("denoise_step called before prepare_target");
    if (B <= 0) throw std::runtime_error("B must be > 0");
    ensure_denoise_io(B, cur_n_binder_);

    size_t bn = static_cast<size_t>(B) * static_cast<size_t>(cur_n_binder_);
    std::memcpy(d_xt_ca_.data<float>(), xt_ca_host, bn * 3 * sizeof(float));
    std::memcpy(d_xt_lat_.data<float>(), xt_lat_host, bn * static_cast<size_t>(dn_cfg_.latent_dim) * sizeof(float));
    if (has_sc && xsc_ca_host && xsc_lat_host) {
        std::memcpy(d_xsc_ca_.data<float>(), xsc_ca_host, bn * 3 * sizeof(float));
        std::memcpy(d_xsc_lat_.data<float>(), xsc_lat_host, bn * static_cast<size_t>(dn_cfg_.latent_dim) * sizeof(float));
    } else {
        std::memset(d_xsc_ca_.data<float>(), 0, bn * 3 * sizeof(float));
        std::memset(d_xsc_lat_.data<float>(), 0, bn * static_cast<size_t>(dn_cfg_.latent_dim) * sizeof(float));
    }

    ctx_.begin_batch();
    run_denoise_body(B, t_ca, t_lat, has_sc);
    ctx_.commit_and_wait();

    out.v_ca.resize(bn * 3);
    out.v_latents.resize(bn * static_cast<size_t>(dn_cfg_.latent_dim));
    std::memcpy(out.v_ca.data(), d_v_ca_.data<float>(), out.v_ca.size() * sizeof(float));
    std::memcpy(out.v_latents.data(), d_v_lat_.data<float>(), out.v_latents.size() * sizeof(float));
}

// ============================================================================
// Frozen AE Decoder Forward Body (12L DecoderTransformer)
// ============================================================================

void ComplexaEngine::run_decode_body(int B, int N) {
    MetalArenaScope sc(scratch_arena_);
    const int D = dec_cfg_.token_dim;
    const int Dp = dec_cfg_.pair_repr_dim;
    const int Dc = dec_cfg_.dim_cond;
    const int H = dec_cfg_.nheads;
    const int L = dec_cfg_.nlayers;

    MetalSlice s_dec_ca = buf_slice(d_dec_ca_);
    MetalSlice s_dec_lat = buf_slice(d_dec_lat_);
    MetalSlice s_dec_coors = buf_slice(d_dec_coors_);
    MetalSlice s_dec_logits = buf_slice(d_dec_logits_);

    // Decoder feats_cond_seq is empty -> c = 0 identically (cond2 = zeros[2, Dc])
    MetalSlice cond2 = scratch_arena_.alloc<float>(static_cast<size_t>(2 * Dc));
    ctx_.fill_zero(cond2, static_cast<size_t>(2 * Dc) * sizeof(float));

    // 1. Initial seqs [B, N, D]
    MetalSlice seqs = scratch_arena_.alloc<float>(static_cast<size_t>(B) * static_cast<size_t>(N) * static_cast<size_t>(D));
    {
        MetalArenaScope ss(scratch_arena_);
        int in_d = 3 + dec_cfg_.latent_dim;
        size_t tot = static_cast<size_t>(B) * static_cast<size_t>(N) * static_cast<size_t>(in_d);
        MetalSlice raw_s = scratch_arena_.alloc<float>(tot);
        CxDecoderSeqParams dsp{
            static_cast<uint32_t>(B),
            static_cast<uint32_t>(N),
            static_cast<uint32_t>(dec_cfg_.latent_dim),
        };
        ctx_.dispatch_1d("cx_build_decoder_seq_feats_kernel", tot, 256,
                         {{s_dec_ca, 0}, {s_dec_lat, 1}, {raw_s, 2}},
                         &dsp, sizeof(dsp), 3);
        linear_f32in(B * N, D, in_d, raw_s, dec_w_.init_seq_w, nullptr, nullptr, seqs, true);
    }

    // 2. Pair repr [B, N, N, Dp] -> all 12 layers' biases in ONE pass
    MetalSlice all_bias = scratch_arena_.alloc<float>(
        static_cast<size_t>(B) * static_cast<size_t>(N) * static_cast<size_t>(N) * static_cast<size_t>(L * H));
    {
        MetalArenaScope sp(scratch_arena_);
        int n2 = B * N * N;
        MetalSlice raw_p = scratch_arena_.alloc<float>(static_cast<size_t>(n2) * 157u);
        CxDecoderSeqParams dpp{
            static_cast<uint32_t>(B),
            static_cast<uint32_t>(N),
            static_cast<uint32_t>(dec_cfg_.latent_dim),
        };
        ctx_.dispatch_1d("cx_build_decoder_pair_feats_kernel", static_cast<size_t>(n2), 256,
                         {{s_dec_ca, 0}, {raw_p, 1}}, &dpp, sizeof(dpp), 2);
        MetalSlice pair_rep = scratch_arena_.alloc<float>(static_cast<size_t>(n2) * static_cast<size_t>(Dp));
        linear_f32in(n2, Dp, 157, raw_p, dec_w_.pair_init_w, &dec_w_.pair_init_w16, nullptr, pair_rep);
        compute_all_layer_biases(pair_rep, dec_folded_bias_, all_bias, n2);
    }

    // 3. Run 12 sequential MultiheadAttnAndTransition layers
    for (int l = 0; l < L; ++l) {
        run_cx_block(seqs, all_bias, cond2, dec_w_.layers[l],
                     B, N, N, D, H, Dc, L * H, l * H);
    }

    // 4. Logit & Atom37 structure heads
    int rows = B * N;
    MetalSlice ln_l = scratch_arena_.alloc<float>(static_cast<size_t>(rows) * static_cast<size_t>(D));
    MetalSlice ln_s = scratch_arena_.alloc<float>(static_cast<size_t>(rows) * static_cast<size_t>(D));
    dispatch_layernorm(ctx_, seqs, dec_w_.logit_ln_w, dec_w_.logit_ln_b, ln_l, rows, D, kCxLnEps, false);
    dispatch_layernorm(ctx_, seqs, dec_w_.struct_ln_w, dec_w_.struct_ln_b, ln_s, rows, D, kCxLnEps, false);
    linear_f32in(rows, 20, D, ln_l, dec_w_.logit_w, nullptr, nullptr, s_dec_logits, true);
    linear_f32in(rows, 111, D, ln_s, dec_w_.struct_w, nullptr, nullptr, s_dec_coors, true);

    CxDecoderPostParams post_p{
        static_cast<uint32_t>(B),
        static_cast<uint32_t>(N),
        dec_cfg_.abs_coors ? 1 : 0,
    };
    ctx_.dispatch_1d("cx_decoder_rel_to_abs_kernel",
                     static_cast<size_t>(rows) * 111u, 256,
                     {{s_dec_coors, 0}, {s_dec_ca, 1}},
                     &post_p, sizeof(post_p), 2);
}

void ComplexaEngine::decode(int B, int N,
                            const float* ca_nm_host,
                            const float* z_lat_host,
                            ComplexaDecodeOutput& out,
                            bool use_cuda_graph) {
    (void)use_cuda_graph;
    if (!has_decoder_) throw std::runtime_error("AE decoder weights not loaded");
    if (B <= 0 || N <= 0) throw std::runtime_error("decode requires B > 0 and N > 0");
    ensure_decode_io(B, N);

    size_t bn = static_cast<size_t>(B) * static_cast<size_t>(N);
    std::memcpy(d_dec_ca_.data<float>(), ca_nm_host, bn * 3 * sizeof(float));
    std::memcpy(d_dec_lat_.data<float>(), z_lat_host, bn * static_cast<size_t>(dec_cfg_.latent_dim) * sizeof(float));

    ctx_.begin_batch();
    run_decode_body(B, N);
    ctx_.commit_and_wait();

    out.B = B;
    out.N = N;
    out.coors_nm.resize(bn * 37 * 3);
    out.seq_logits.resize(bn * 20);
    std::memcpy(out.coors_nm.data(), d_dec_coors_.data<float>(), out.coors_nm.size() * sizeof(float));
    std::memcpy(out.seq_logits.data(), d_dec_logits_.data<float>(), out.seq_logits.size() * sizeof(float));

    out.aatype_max.resize(bn);
    out.sequences.assign(static_cast<size_t>(B), std::string(static_cast<size_t>(N), 'A'));
    for (int b = 0; b < B; ++b) {
        for (int i = 0; i < N; ++i) {
            const float* lp = out.seq_logits.data() + (static_cast<size_t>(b) * static_cast<size_t>(N) + static_cast<size_t>(i)) * 20u;
            int best = 0;
            for (int k = 1; k < 20; ++k) {
                if (lp[k] > lp[best]) best = k;
            }
            out.aatype_max[static_cast<size_t>(b) * static_cast<size_t>(N) + static_cast<size_t>(i)] = best;
            out.sequences[static_cast<size_t>(b)][static_cast<size_t>(i)] = kOpenFoldAA1[best];
        }
    }
}

// ============================================================================
// Full Product-Space Flow-Matching Rollout + Optional AE Decode
// ============================================================================

void ComplexaEngine::sample_and_decode(int N_binder,
                                       const ComplexaSamplerParams& params,
                                       std::vector<float>& out_ca_nm,
                                       std::vector<float>& out_latents,
                                       ComplexaDecodeOutput* out_decoded,
                                       bool use_cuda_graph,
                                       const float* init_ca_host,
                                       const float* init_lat_host) {
    if (!target_ready_ || cur_n_binder_ != N_binder) {
        throw std::runtime_error("sample_and_decode: call prepare_target(..., N_binder) first");
    }
    if (params.n_steps <= 0 || params.n_samples <= 0) {
        throw std::runtime_error("n_steps and n_samples must be > 0");
    }

    auto ts_ca = build_flow_schedule(params.bb_ca, params.n_steps);
    auto ts_lat = build_flow_schedule(params.local_latents, params.n_steps);
    auto gt_ca = build_gt_schedule(params.bb_ca, ts_ca);
    auto gt_lat = build_gt_schedule(params.local_latents, ts_lat);

    int mode_ca = (params.bb_ca.sampling_mode == "vf") ? 0 : 1;
    int mode_lat = (params.local_latents.sampling_mode == "vf") ? 0 : 1;

    const size_t ca_stride = static_cast<size_t>(N_binder) * 3u;
    const size_t lat_stride = static_cast<size_t>(N_binder) * static_cast<size_t>(dn_cfg_.latent_dim);
    out_ca_nm.resize(static_cast<size_t>(params.n_samples) * ca_stride);
    out_latents.resize(static_cast<size_t>(params.n_samples) * lat_stride);

    int chunk_max = std::max(1, params.batch_chunk);
    int done = 0;
    while (done < params.n_samples) {
        int cur_b = std::min(chunk_max, params.n_samples - done);
        ensure_denoise_io(cur_b, N_binder);

        MetalSlice s_xt_ca = buf_slice(d_xt_ca_);
        MetalSlice s_xt_lat = buf_slice(d_xt_lat_);
        MetalSlice s_xsc_ca = buf_slice(d_xsc_ca_);
        MetalSlice s_xsc_lat = buf_slice(d_xsc_lat_);
        MetalSlice s_v_ca = buf_slice(d_v_ca_);
        MetalSlice s_v_lat = buf_slice(d_v_lat_);

        size_t tot_ca = static_cast<size_t>(cur_b) * ca_stride;
        size_t tot_lat = static_cast<size_t>(cur_b) * lat_stride;
        uint64_t chunk_seed = params.seed + static_cast<uint64_t>(done) * 0x9E3779B97F4A7C15ULL;

        if (init_ca_host && init_lat_host) {
            std::memcpy(d_xt_ca_.data<float>(),
                        init_ca_host + static_cast<size_t>(done) * ca_stride,
                        tot_ca * sizeof(float));
            std::memcpy(d_xt_lat_.data<float>(),
                        init_lat_host + static_cast<size_t>(done) * lat_stride,
                        tot_lat * sizeof(float));
        }

        std::memset(d_xsc_ca_.data<float>(), 0, tot_ca * sizeof(float));
        std::memset(d_xsc_lat_.data<float>(), 0, tot_lat * sizeof(float));

        if (!init_ca_host || !init_lat_host) {
            ctx_.begin_batch();
            size_t n4_ca = (tot_ca + 3u) / 4u;
            size_t n4_lat = (tot_lat + 3u) / 4u;
            CxFillNormalParams fp_ca{tot_ca, chunk_seed, static_cast<uint32_t>(done), 0x1001u};
            ctx_.dispatch_1d("cx_fill_normal_kernel", n4_ca, 256,
                             {{s_xt_ca, 0}}, &fp_ca, sizeof(fp_ca), 1);
            if (cur_n_target_ == 0) {
                CxZeroComParams zcp{static_cast<uint32_t>(cur_b), static_cast<uint32_t>(N_binder)};
                ctx_.dispatch_grid("cx_zero_com_3d_kernel",
                                   static_cast<uint32_t>(cur_b), 1, 1,
                                   256, 1, 1,
                                   {{s_xt_ca, 0}}, &zcp, sizeof(zcp), 1);
            }
            CxFillNormalParams fp_lat{tot_lat, chunk_seed, static_cast<uint32_t>(done), 0x1002u};
            ctx_.dispatch_1d("cx_fill_normal_kernel", n4_lat, 256,
                             {{s_xt_lat, 0}}, &fp_lat, sizeof(fp_lat), 1);
            ctx_.commit_and_wait();
        }

        // Batch steps into small command-buffer chunks (4 steps/CB) to minimize sync overhead
        // while staying well clear of macOS GPU watchdog timeouts on large designs.
        constexpr int kStepsPerCommit = 4;
        for (int step_base = 0; step_base < params.n_steps; step_base += kStepsPerCommit) {
            int step_end = std::min(params.n_steps, step_base + kStepsPerCommit);
            ctx_.begin_batch();
            for (int step = step_base; step < step_end; ++step) {
                bool hsc = (step > 0 && params.self_cond);
                run_denoise_body(cur_b, ts_ca[step], ts_lat[step], hsc);

                float dt_ca = ts_ca[step + 1] - ts_ca[step];
                float dt_lat = ts_lat[step + 1] - ts_lat[step];
                size_t n4_ca = (tot_ca + 3u) / 4u;
                size_t n4_lat = (tot_lat + 3u) / 4u;

                CxFlowStepParams fsp_ca{
                    tot_ca, chunk_seed,
                    ts_ca[step], dt_ca, gt_ca[step],
                    params.bb_ca.sc_scale_noise, params.bb_ca.t_lim_ode,
                    mode_ca, params.self_cond ? 1 : 0,
                    static_cast<uint32_t>(step), 0x2001u,
                };
                ctx_.dispatch_1d("cx_flow_step_kernel", n4_ca, 256,
                                 {{s_xt_ca, 0}, {s_v_ca, 1}, {s_xsc_ca, 2}},
                                 &fsp_ca, sizeof(fsp_ca), 3);
                if (params.bb_ca.center_every_step) {
                    CxZeroComParams zcp{static_cast<uint32_t>(cur_b), static_cast<uint32_t>(N_binder)};
                    ctx_.dispatch_grid("cx_zero_com_3d_kernel",
                                       static_cast<uint32_t>(cur_b), 1, 1,
                                       256, 1, 1,
                                       {{s_xt_ca, 0}}, &zcp, sizeof(zcp), 1);
                }

                CxFlowStepParams fsp_lat{
                    tot_lat, chunk_seed,
                    ts_lat[step], dt_lat, gt_lat[step],
                    params.local_latents.sc_scale_noise, params.local_latents.t_lim_ode,
                    mode_lat, params.self_cond ? 1 : 0,
                    static_cast<uint32_t>(step), 0x2002u,
                };
                ctx_.dispatch_1d("cx_flow_step_kernel", n4_lat, 256,
                                 {{s_xt_lat, 0}, {s_v_lat, 1}, {s_xsc_lat, 2}},
                                 &fsp_lat, sizeof(fsp_lat), 3);
            }
            ctx_.commit_and_wait();
        }

        std::memcpy(out_ca_nm.data() + static_cast<size_t>(done) * ca_stride,
                    d_xt_ca_.data<float>(), tot_ca * sizeof(float));
        std::memcpy(out_latents.data() + static_cast<size_t>(done) * lat_stride,
                    d_xt_lat_.data<float>(), tot_lat * sizeof(float));
        done += cur_b;
    }

    if (out_decoded && has_decoder_) {
        out_decoded->B = params.n_samples;
        out_decoded->N = N_binder;
        out_decoded->coors_nm.resize(static_cast<size_t>(params.n_samples) * static_cast<size_t>(N_binder) * 37u * 3u);
        out_decoded->seq_logits.resize(static_cast<size_t>(params.n_samples) * static_cast<size_t>(N_binder) * 20u);
        out_decoded->aatype_max.resize(static_cast<size_t>(params.n_samples) * static_cast<size_t>(N_binder));
        out_decoded->sequences.resize(static_cast<size_t>(params.n_samples));

        int dec_done = 0;
        while (dec_done < params.n_samples) {
            int cur_b = std::min(chunk_max, params.n_samples - dec_done);
            ComplexaDecodeOutput chunk_out;
            decode(cur_b, N_binder,
                   out_ca_nm.data() + static_cast<size_t>(dec_done) * ca_stride,
                   out_latents.data() + static_cast<size_t>(dec_done) * lat_stride,
                   chunk_out, use_cuda_graph);
            std::copy(chunk_out.coors_nm.begin(), chunk_out.coors_nm.end(),
                      out_decoded->coors_nm.begin() +
                          static_cast<ptrdiff_t>(static_cast<size_t>(dec_done) * static_cast<size_t>(N_binder) * 111u));
            std::copy(chunk_out.seq_logits.begin(), chunk_out.seq_logits.end(),
                      out_decoded->seq_logits.begin() +
                          static_cast<ptrdiff_t>(static_cast<size_t>(dec_done) * static_cast<size_t>(N_binder) * 20u));
            std::copy(chunk_out.aatype_max.begin(), chunk_out.aatype_max.end(),
                      out_decoded->aatype_max.begin() +
                          static_cast<ptrdiff_t>(static_cast<size_t>(dec_done) * static_cast<size_t>(N_binder)));
            for (int k = 0; k < cur_b; ++k) {
                out_decoded->sequences[static_cast<size_t>(dec_done + k)] = std::move(chunk_out.sequences[static_cast<size_t>(k)]);
            }
            dec_done += cur_b;
        }
    }
}

size_t ComplexaEngine::trim_scratch() {
    target_ready_ = false;
    cond_arena_.reset();
    scratch_arena_.reset();
    return cond_arena_.trim_physical(0) + scratch_arena_.trim_physical(0);
}

MetalMemStats ComplexaEngine::vmm_stats() const {
    MetalMemStats a = cond_arena_.stats();
    MetalMemStats b = scratch_arena_.stats();
    MetalMemStats out = b;
    out.vmm_active = a.vmm_active || b.vmm_active;
    out.virtual_reserved_bytes = a.virtual_reserved_bytes + b.virtual_reserved_bytes;
    out.physical_mapped_bytes = a.physical_mapped_bytes + b.physical_mapped_bytes;
    out.used_bytes = a.used_bytes + b.used_bytes;
    out.high_water_bytes = a.high_water_bytes + b.high_water_bytes;
    return out;
}

}  // namespace complexa
}  // namespace vprot
