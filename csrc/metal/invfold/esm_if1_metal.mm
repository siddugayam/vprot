#include "esm_if1_metal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace vprot {
namespace metal {
extern const char* ESM_IF1_METAL_MSL;
}  // namespace metal
}  // namespace vprot

namespace vprot {
namespace invfold {

using namespace vprot::metal;

namespace {

inline MetalSlice as_slice(const MetalBuffer& b) {
    return MetalSlice{b.mtl_buf, b.cpu_ptr, 0, b.bytes};
}

inline size_t align16(size_t n) {
    return (n + 15u) & ~size_t(15u);
}

// Kernel parameter structs matching esm_if1_metal.metal & common_ops.metal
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

struct TransposeNC3Params {
    int32_t N;
    int32_t C;
};

struct GvpNormCatParams {
    int32_t N;
    int32_t si;
    int32_t h_dim;
    float eps;
};

struct GvpTransposeGateParams {
    int32_t N;
    int32_t vo;
    int32_t apply_sigmoid;
    int32_t use_gate_logits;
    float eps;
};

struct GvpVecLnParams {
    int32_t N;
    int32_t nv;
    float eps;
};

struct GvpGatherEdgeParams {
    int32_t e_start;
    int32_t count;
    int32_t ns;
    int32_t nv;
    int32_t es;
    int32_t ev;
};

struct GvpCsrAggrParams {
    int32_t L;
    int32_t ns;
    int32_t nv;
};

struct DihedNormParams {
    int32_t L;
    int32_t D;
    float eps;
};

struct EncTokPosParams {
    int32_t L;
    int32_t D;
    int32_t mask_idx;
    int32_t pad_idx;
};

struct DecEmbedFullParams {
    int32_t L;
    int32_t D;
    int32_t pad_idx;
};

struct DecEmbedStepParams {
    int32_t B;
    int32_t step_t;
    int32_t D;
    int32_t pad_idx;
};

struct SplitMergeHeadsParams {
    int32_t L;
    int32_t H;
    int32_t Dh;
    float scale;
};

struct AttnSoftmaxParams {
    int32_t H;
    int32_t Tq;
    int32_t Tk;
    int32_t causal;
};

struct WriteKvCacheParams {
    int32_t B;
    int32_t H;
    int32_t max_T;
    int32_t Dh;
    int32_t step_t;
};

struct IncAttnParams {
    int32_t B;
    int32_t H;
    int32_t Dh;
    int32_t kv_len;
    int32_t kv_stride_t;
    int32_t broadcast_kv_batch;
    float scale;
};

// ============================================================================
// CPU Structural Featurization Helpers (Exact match to facebookresearch/esm)
// ============================================================================

struct Vec3 {
    float x, y, z;
};

inline Vec3 vsub(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 vadd(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 vmul(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline float vdot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 vcross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline Vec3 vnorm_util(Vec3 a) {
    float n = std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z + 1e-8f);
    Vec3 r{a.x / n, a.y / n, a.z / n};
    if (!std::isfinite(r.x)) r.x = 0.0f;
    if (!std::isfinite(r.y)) r.y = 0.0f;
    if (!std::isfinite(r.z)) r.z = 0.0f;
    return r;
}
inline Vec3 vnorm_f(Vec3 a) {
    float n = std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
    if (n < 1e-12f) n = 1e-12f;
    return {a.x / n, a.y / n, a.z / n};
}

void compute_dihedrals_host(const std::vector<Vec3>& coords_flat, int L, bool use_f_norm,
                            std::vector<float>& out6) {
    int n_pts = 3 * L;
    std::vector<Vec3> U(n_pts - 1);
    for (int i = 0; i < n_pts - 1; ++i) {
        Vec3 d = vsub(coords_flat[i + 1], coords_flat[i]);
        U[i] = use_f_norm ? vnorm_f(d) : vnorm_util(d);
    }
    int n_ang = n_pts - 3;
    std::vector<float> D(3 * L, 0.0f);
    constexpr float eps = 1e-7f;
    for (int i = 0; i < n_ang; ++i) {
        Vec3 u2 = U[i], u1 = U[i + 1], u0 = U[i + 2];
        Vec3 n2 = use_f_norm ? vnorm_f(vcross(u2, u1)) : vnorm_util(vcross(u2, u1));
        Vec3 n1 = use_f_norm ? vnorm_f(vcross(u1, u0)) : vnorm_util(vcross(u1, u0));
        float cosD = vdot(n2, n1);
        if (cosD < -1.0f + eps) cosD = -1.0f + eps;
        if (cosD > 1.0f - eps) cosD = 1.0f - eps;
        float sgn_val = vdot(u2, n1);
        float sgn = (sgn_val > 0.0f) ? 1.0f : ((sgn_val < 0.0f) ? -1.0f : 0.0f);
        D[i + 1] = sgn * std::acos(cosD);
    }
    out6.resize(static_cast<size_t>(L) * 6);
    for (int i = 0; i < L; ++i) {
        out6[i * 6 + 0] = std::cos(D[i * 3 + 0]);
        out6[i * 6 + 1] = std::cos(D[i * 3 + 1]);
        out6[i * 6 + 2] = std::cos(D[i * 3 + 2]);
        out6[i * 6 + 3] = std::sin(D[i * 3 + 0]);
        out6[i * 6 + 4] = std::sin(D[i * 3 + 1]);
        out6[i * 6 + 5] = std::sin(D[i * 3 + 2]);
    }
}

inline void rbf_16(float val, float vmin, float vmax, float* out) {
    float std_v = (vmax - vmin) / 16.0f;
    float step = (vmax - vmin) / 15.0f;
    for (int b = 0; b < 16; ++b) {
        float c = vmin + b * step;
        float z = (val - c) / std_v;
        out[b] = std::exp(-(z * z));
    }
}

}  // namespace

// ============================================================================
// EsmIf1Engine Implementation (Apple Silicon Metal)
// ============================================================================

EsmIf1Engine::EsmIf1Engine() = default;
EsmIf1Engine::~EsmIf1Engine() = default;

size_t EsmIf1Engine::trim_scratch() {
    scratch_.reset();
    f16_scratch_.reset();
    return scratch_.trim_physical(0) + f16_scratch_.trim_physical(0);
}

EsmIf1Engine::LinearW EsmIf1Engine::load_linear(const std::string& w_name, const std::string& b_name) {
    LinearW lw;
    lw.w = slab_.f32(w_name);
    if (!cfg_.exact_fp32 && slab_.has_f16()) {
        lw.w16 = slab_.f16(w_name);
    }
    if (!b_name.empty()) {
        lw.b = slab_.f32(b_name);
    }
    return lw;
}

void EsmIf1Engine::load_weights(const std::string& cudw_path, bool exact_fp32) {
    slab_.load(cudw_path);
    cfg_.exact_fp32 = exact_fp32;

    if (!shader_loaded_ || shader_exact_ != exact_fp32) {
        ctx_.register_source("esm_if1_metal", ESM_IF1_METAL_MSL, exact_fp32);
        shader_loaded_ = true;
        shader_exact_ = exact_fp32;
    }

    if (slab_.has("meta.config")) {
        const auto& tv = slab_.get("meta.config");
        const int32_t* meta = tv.slice.ptr<int32_t>();
        int64_t n = tv.numel();
        if (n >= 12) {
            cfg_.encoder_layers = meta[0];
            cfg_.decoder_layers = meta[1];
            cfg_.embed_dim = meta[2];
            cfg_.ffn_dim = meta[3];
            cfg_.num_heads = meta[4];
            cfg_.vocab_size = meta[5];
            cfg_.gvp_layers = meta[6];
            cfg_.gvp_node_s = meta[7];
            cfg_.gvp_node_v = meta[8];
            cfg_.gvp_edge_s = meta[9];
            cfg_.gvp_edge_v = meta[10];
            cfg_.top_k = meta[11];
        }
    }

    if (!exact_fp32) {
        slab_.build_f16_shadow();
    }

    resolve_weights();
}

void EsmIf1Engine::resolve_weights() {
    enc_embed_tokens_ = slab_.f32("encoder.embed_tokens.weight");
    enc_dihed_ = load_linear("encoder.embed_dihedrals.node_embedding.weight",
                             "encoder.embed_dihedrals.node_embedding.bias");
    enc_dihed_ln_g_ = slab_.f32("encoder.embed_dihedrals.norm_nodes.gain");
    enc_dihed_ln_b_ = slab_.f32("encoder.embed_dihedrals.norm_nodes.bias");
    enc_conf_ = load_linear("encoder.embed_confidence.weight", "encoder.embed_confidence.bias");
    enc_gvp_in_ = load_linear("encoder.embed_gvp_input_features.weight",
                              "encoder.embed_gvp_input_features.bias");
    enc_gvp_out_ = load_linear("encoder.embed_gvp_output.weight", "encoder.embed_gvp_output.bias");
    enc_final_ln_w_ = slab_.f32("encoder.layer_norm.weight");
    enc_final_ln_b_ = slab_.f32("encoder.layer_norm.bias");

    gvp_node_wh_ = load_linear("encoder.gvp_encoder.embed_graph.embed_node.0.wh.weight");
    gvp_node_ws_ = load_linear("encoder.gvp_encoder.embed_graph.embed_node.0.ws.weight",
                               "encoder.gvp_encoder.embed_graph.embed_node.0.ws.bias");
    gvp_node_wv_ = load_linear("encoder.gvp_encoder.embed_graph.embed_node.0.wv.weight");
    gvp_node_ln_w_ = slab_.f32("encoder.gvp_encoder.embed_graph.embed_node.1.scalar_norm.weight");
    gvp_node_ln_b_ = slab_.f32("encoder.gvp_encoder.embed_graph.embed_node.1.scalar_norm.bias");

    gvp_edge_wh_ = load_linear("encoder.gvp_encoder.embed_graph.embed_edge.0.wh.weight");
    gvp_edge_ws_ = load_linear("encoder.gvp_encoder.embed_graph.embed_edge.0.ws.weight",
                               "encoder.gvp_encoder.embed_graph.embed_edge.0.ws.bias");
    gvp_edge_wv_ = load_linear("encoder.gvp_encoder.embed_graph.embed_edge.0.wv.weight");
    gvp_edge_ln_w_ = slab_.f32("encoder.gvp_encoder.embed_graph.embed_edge.1.scalar_norm.weight");
    gvp_edge_ln_b_ = slab_.f32("encoder.gvp_encoder.embed_graph.embed_edge.1.scalar_norm.bias");

    gvp_conf_ = load_linear("encoder.gvp_encoder.embed_graph.embed_confidence.weight",
                            "encoder.gvp_encoder.embed_graph.embed_confidence.bias");

    gvp_layers_.resize(cfg_.gvp_layers);
    for (int l = 0; l < cfg_.gvp_layers; ++l) {
        std::string p = "encoder.gvp_encoder.encoder_layers." + std::to_string(l) + ".";
        auto& g = gvp_layers_[l];
        for (int m = 0; m < 3; ++m) {
            std::string mp = p + "conv.message_func." + std::to_string(m) + ".";
            g.msg_wh[m] = load_linear(mp + "wh.weight");
            g.msg_ws[m] = load_linear(mp + "ws.weight", mp + "ws.bias");
            g.msg_wv[m] = load_linear(mp + "wv.weight");
            if (m < 2) {
                g.msg_wg[m] = load_linear(mp + "wg.weight", mp + "wg.bias");
            }
        }
        g.norm_w[0] = slab_.f32(p + "norm.0.scalar_norm.weight");
        g.norm_b[0] = slab_.f32(p + "norm.0.scalar_norm.bias");
        g.norm_w[1] = slab_.f32(p + "norm.1.scalar_norm.weight");
        g.norm_b[1] = slab_.f32(p + "norm.1.scalar_norm.bias");
        for (int f = 0; f < 2; ++f) {
            std::string fp = p + "ff_func." + std::to_string(f) + ".";
            g.ff_wh[f] = load_linear(fp + "wh.weight");
            g.ff_ws[f] = load_linear(fp + "ws.weight", fp + "ws.bias");
            g.ff_wv[f] = load_linear(fp + "wv.weight");
        }
        g.ff_wg = load_linear(p + "ff_func.0.wg.weight", p + "ff_func.0.wg.bias");
    }

    enc_layers_.resize(cfg_.encoder_layers);
    for (int l = 0; l < cfg_.encoder_layers; ++l) {
        std::string p = "encoder.layers." + std::to_string(l) + ".";
        auto& e = enc_layers_[l];
        e.sa_ln_w = slab_.f32(p + "self_attn_layer_norm.weight");
        e.sa_ln_b = slab_.f32(p + "self_attn_layer_norm.bias");
        e.q = load_linear(p + "self_attn.q_proj.weight", p + "self_attn.q_proj.bias");
        e.k = load_linear(p + "self_attn.k_proj.weight", p + "self_attn.k_proj.bias");
        e.v = load_linear(p + "self_attn.v_proj.weight", p + "self_attn.v_proj.bias");
        e.out = load_linear(p + "self_attn.out_proj.weight", p + "self_attn.out_proj.bias");
        e.ffn_ln_w = slab_.f32(p + "final_layer_norm.weight");
        e.ffn_ln_b = slab_.f32(p + "final_layer_norm.bias");
        e.fc1 = load_linear(p + "fc1.weight", p + "fc1.bias");
        e.fc2 = load_linear(p + "fc2.weight", p + "fc2.bias");
    }

    dec_layers_.resize(cfg_.decoder_layers);
    for (int l = 0; l < cfg_.decoder_layers; ++l) {
        std::string p = "decoder.layers." + std::to_string(l) + ".";
        auto& d = dec_layers_[l];
        d.sa_ln_w = slab_.f32(p + "self_attn_layer_norm.weight");
        d.sa_ln_b = slab_.f32(p + "self_attn_layer_norm.bias");
        d.sa_q = load_linear(p + "self_attn.q_proj.weight", p + "self_attn.q_proj.bias");
        d.sa_k = load_linear(p + "self_attn.k_proj.weight", p + "self_attn.k_proj.bias");
        d.sa_v = load_linear(p + "self_attn.v_proj.weight", p + "self_attn.v_proj.bias");
        d.sa_out = load_linear(p + "self_attn.out_proj.weight", p + "self_attn.out_proj.bias");

        d.ca_ln_w = slab_.f32(p + "encoder_attn_layer_norm.weight");
        d.ca_ln_b = slab_.f32(p + "encoder_attn_layer_norm.bias");
        d.ca_q = load_linear(p + "encoder_attn.q_proj.weight", p + "encoder_attn.q_proj.bias");
        d.ca_k = load_linear(p + "encoder_attn.k_proj.weight", p + "encoder_attn.k_proj.bias");
        d.ca_v = load_linear(p + "encoder_attn.v_proj.weight", p + "encoder_attn.v_proj.bias");
        d.ca_out = load_linear(p + "encoder_attn.out_proj.weight", p + "encoder_attn.out_proj.bias");

        d.ffn_ln_w = slab_.f32(p + "final_layer_norm.weight");
        d.ffn_ln_b = slab_.f32(p + "final_layer_norm.bias");
        d.fc1 = load_linear(p + "fc1.weight", p + "fc1.bias");
        d.fc2 = load_linear(p + "fc2.weight", p + "fc2.bias");
    }

    dec_embed_tokens_ = slab_.f32("decoder.embed_tokens.weight");
    dec_final_ln_w_ = slab_.f32("decoder.layer_norm.weight");
    dec_final_ln_b_ = slab_.f32("decoder.layer_norm.bias");
    dec_out_proj_ = load_linear("decoder.output_projection.weight");
}

void EsmIf1Engine::linear_op(const MetalSlice& X, const LinearW& W, const MetalSlice& Y,
                             int M, int N, int K, int act, float beta) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    PrecisionMode mode = cfg_.exact_fp32 ? PrecisionMode::Exact : PrecisionMode::Fast;
    ctx_.linear(M, N, K, X, W.w,
                W.w16.valid() ? &W.w16 : nullptr,
                W.b.valid() ? &W.b : nullptr,
                Y, mode,
                cfg_.exact_fp32 ? nullptr : &f16_scratch_,
                act, beta);
}

void EsmIf1Engine::layernorm_op(const MetalSlice& X, const MetalSlice& gamma,
                                const MetalSlice& beta, const MetalSlice& Y,
                                int rows, int D, float eps) {
    uint32_t threads = 32;
    while (static_cast<int>(threads) < D && threads < 512) threads <<= 1;
    LayerNormParams p{
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(D),
        eps,
        gamma.valid() ? 1 : 0,
        beta.valid() ? 1 : 0,
        0,
    };
    ctx_.dispatch_grid("layernorm_f32_kernel",
                       static_cast<uint32_t>(rows), 1, 1,
                       threads, 1, 1,
                       {{X, 0}, {gamma, 1}, {beta, 2}, {Y, 3}},
                       &p, sizeof(p), 4,
                       align16(threads * sizeof(float)));
}

void EsmIf1Engine::add_inplace_op(const MetalSlice& dst, const MetalSlice& src, size_t n) {
    ElemParams p{static_cast<uint64_t>(n), 0};
    ctx_.dispatch_1d("add_inplace_kernel", n, 256, {{dst, 0}, {src, 1}}, &p, sizeof(p), 2);
}

void EsmIf1Engine::run_gvp_module(int N_items, int si, int vi, int so, int vo, int h_dim,
                                  const MetalSlice& s_in, const MetalSlice& v_in,
                                  const LinearW& wh, const LinearW& ws,
                                  const LinearW& wv, const LinearW* wg,
                                  bool scalar_relu, bool vector_sigmoid,
                                  const MetalSlice& s_out, const MetalSlice& v_out) {
    MetalArenaScope sc(scratch_);
    MetalSlice vt = scratch_.alloc<float>(static_cast<size_t>(N_items) * 3 * vi);
    MetalSlice vh = scratch_.alloc<float>(static_cast<size_t>(N_items) * 3 * h_dim);
    MetalSlice sv_cat = scratch_.alloc<float>(static_cast<size_t>(N_items) * (si + h_dim));

    TransposeNC3Params tp{N_items, vi};
    ctx_.dispatch_1d("esm_if1_transpose_n_c_3_to_n_3_c_kernel",
                     static_cast<size_t>(N_items) * vi * 3, 256,
                     {{v_in, 0}, {vt, 1}}, &tp, sizeof(tp), 2);

    linear_op(vt, wh, vh, 3 * N_items, h_dim, vi);

    GvpNormCatParams np{N_items, si, h_dim, 1e-8f};
    ctx_.dispatch_grid("esm_if1_gvp_norm_cat_kernel",
                       static_cast<uint32_t>(N_items), 1, 1,
                       256, 1, 1,
                       {{s_in, 0}, {vh, 1}, {sv_cat, 2}}, &np, sizeof(np), 3);

    linear_op(sv_cat, ws, s_out, N_items, so, si + h_dim, scalar_relu ? 1 : 0);

    if (vo > 0) {
        MetalSlice vv = scratch_.alloc<float>(static_cast<size_t>(N_items) * 3 * vo);
        linear_op(vh, wv, vv, 3 * N_items, vo, h_dim);
        MetalSlice gate_logits{};
        bool use_gate = vector_sigmoid && (wg != nullptr && wg->w.valid());
        if (use_gate) {
            gate_logits = scratch_.alloc<float>(static_cast<size_t>(N_items) * vo);
            linear_op(s_out, *wg, gate_logits, N_items, vo, so);
        }
        GvpTransposeGateParams gp{N_items, vo, vector_sigmoid ? 1 : 0, use_gate ? 1 : 0, 1e-8f};
        ctx_.dispatch_1d("esm_if1_gvp_transpose_and_gate_kernel",
                         static_cast<size_t>(N_items) * vo, 256,
                         {{vv, 0}, {gate_logits, 1}, {v_out, 2}}, &gp, sizeof(gp), 3);
    }
}

void EsmIf1Engine::encode_backbone(int L_raw, const float* coords_raw, const float* confidence_raw) {
    if (L_raw <= 0 || L_raw > 4096) {
        throw std::runtime_error("EsmIf1Engine::encode_backbone: L_raw must be in [1, 4096]");
    }
    int L = L_raw + 2;
    cached_L_raw_ = L_raw;
    cached_L_enc_ = L;
    host_coord_mask_raw_.assign(L_raw, 0);

    // 1. Build padded coords (with nan_to_num -> 0.0f), coord_mask, confidence, local frames R
    std::vector<Vec3> coords_flat(static_cast<size_t>(L) * 3, Vec3{0.0f, 0.0f, 0.0f});
    std::vector<uint8_t> coord_mask(L, 0);
    std::vector<float> conf(L, 0.0f);

    for (int i = 0; i < L_raw; ++i) {
        bool valid = true;
        for (int a = 0; a < 3; ++a) {
            for (int d = 0; d < 3; ++d) {
                float v = coords_raw[(i * 3 + a) * 3 + d];
                if (!std::isfinite(v)) valid = false;
            }
        }
        coord_mask[i + 1] = valid ? 1 : 0;
        host_coord_mask_raw_[i] = valid ? 1 : 0;
        float cf = confidence_raw ? confidence_raw[i] : 1.0f;
        conf[i + 1] = valid ? cf : 0.0f;
        for (int a = 0; a < 3; ++a) {
            float x = coords_raw[(i * 3 + a) * 3 + 0];
            float y = coords_raw[(i * 3 + a) * 3 + 1];
            float z = coords_raw[(i * 3 + a) * 3 + 2];
            coords_flat[(i + 1) * 3 + a] = {
                std::isfinite(x) ? x : 0.0f,
                std::isfinite(y) ? y : 0.0f,
                std::isfinite(z) ? z : 0.0f,
            };
        }
    }

    // 2. Compute DihedralFeatures input (F.normalize) & GVP node features (util.normalize)
    std::vector<float> h_dihed_in, h_gvp_dihed;
    compute_dihedrals_host(coords_flat, L, true, h_dihed_in);
    compute_dihedrals_host(coords_flat, L, false, h_gvp_dihed);

    std::vector<float> h_node_s(static_cast<size_t>(L) * 7, 0.0f);
    std::vector<float> h_node_v(static_cast<size_t>(L) * 9, 0.0f);
    std::vector<float> h_R(static_cast<size_t>(L) * 9, 0.0f);
    std::vector<float> h_gvp_in15(static_cast<size_t>(L) * 15, 0.0f);
    std::vector<float> h_conf_rbf(static_cast<size_t>(L) * 16, 0.0f);

    const float s13 = std::sqrt(1.0f / 3.0f);
    const float s23 = std::sqrt(2.0f / 3.0f);
    for (int i = 0; i < L; ++i) {
        Vec3 N = coords_flat[i * 3 + 0];
        Vec3 CA = coords_flat[i * 3 + 1];
        Vec3 C = coords_flat[i * 3 + 2];

        Vec3 v1 = vsub(C, CA);
        Vec3 v2 = vsub(N, CA);
        Vec3 e1 = vnorm_util(v1);
        Vec3 u2 = vsub(v2, vmul(e1, vdot(e1, v2)));
        Vec3 e2 = vnorm_util(u2);
        Vec3 e3 = vcross(e1, e2);
        h_R[i * 9 + 0] = e1.x; h_R[i * 9 + 1] = e1.y; h_R[i * 9 + 2] = e1.z;
        h_R[i * 9 + 3] = e2.x; h_R[i * 9 + 4] = e2.y; h_R[i * 9 + 5] = e2.z;
        h_R[i * 9 + 6] = e3.x; h_R[i * 9 + 7] = e3.y; h_R[i * 9 + 8] = e3.z;

        for (int k = 0; k < 6; ++k) {
            h_node_s[i * 7 + k] = h_gvp_dihed[i * 6 + k];
            h_gvp_in15[i * 15 + k] = h_gvp_dihed[i * 6 + k];
        }
        h_node_s[i * 7 + 6] = static_cast<float>(coord_mask[i]);

        Vec3 fwd{0.0f, 0.0f, 0.0f};
        Vec3 bwd{0.0f, 0.0f, 0.0f};
        if (i + 1 < L) fwd = vnorm_util(vsub(coords_flat[(i + 1) * 3 + 1], CA));
        if (i > 0) bwd = vnorm_util(vsub(coords_flat[(i - 1) * 3 + 1], CA));
        Vec3 cn = vnorm_util(vsub(C, CA));
        Vec3 nn = vnorm_util(vsub(N, CA));
        Vec3 bis = vnorm_util(vadd(cn, nn));
        Vec3 perp = vnorm_util(vcross(cn, nn));
        Vec3 sc = vsub(vmul(bis, -s13), vmul(perp, s23));

        Vec3 vecs[3] = {fwd, bwd, sc};
        for (int m = 0; m < 3; ++m) {
            h_node_v[i * 9 + m * 3 + 0] = vecs[m].x;
            h_node_v[i * 9 + m * 3 + 1] = vecs[m].y;
            h_node_v[i * 9 + m * 3 + 2] = vecs[m].z;
            h_gvp_in15[i * 15 + 6 + m * 3 + 0] = vdot(vecs[m], e1);
            h_gvp_in15[i * 15 + 6 + m * 3 + 1] = vdot(vecs[m], e2);
            h_gvp_in15[i * 15 + 6 + m * 3 + 2] = vdot(vecs[m], e3);
        }

        rbf_16(conf[i], 0.0f, 1.0f, h_conf_rbf.data() + i * 16);
    }

    // 3. Build kNN graph + edge features + deterministic CSR incoming-edge list
    int K = std::min(cfg_.top_k, L);
    std::vector<int32_t> h_edge_src;
    std::vector<int32_t> h_edge_dst;
    std::vector<float> h_edge_s;
    std::vector<float> h_edge_v;
    h_edge_src.reserve(static_cast<size_t>(L) * K);
    h_edge_dst.reserve(static_cast<size_t>(L) * K);
    h_edge_s.reserve(static_cast<size_t>(L) * K * 34);
    h_edge_v.reserve(static_cast<size_t>(L) * K * 3);

    float pos_freq[8];
    for (int m = 0; m < 8; ++m) {
        pos_freq[m] = std::exp(static_cast<float>(2 * m) * (-std::log(10000.0f) / 16.0f));
    }

    std::vector<std::pair<float, int>> dist_row(L);
    for (int i = 0; i < L; ++i) {
        if (!coord_mask[i]) continue;
        Vec3 cai = coords_flat[i * 3 + 1];
        for (int j = 0; j < L; ++j) {
            if (coord_mask[j]) {
                Vec3 d = vsub(cai, coords_flat[j * 3 + 1]);
                dist_row[j] = {std::sqrt(vdot(d, d) + 1e-8f), j};
            } else {
                dist_row[j] = {1e8f + static_cast<float>(std::abs(i - j)) * 1e6f, j};
            }
        }
        std::stable_sort(dist_row.begin(), dist_row.end(),
                         [](const auto& a, const auto& b) { return a.first < b.first; });
        for (int m = 0; m < K; ++m) {
            float dist = dist_row[m].first;
            int j = dist_row[m].second;
            if (dist >= 5e7f) continue;
            h_edge_src.push_back(i);
            h_edge_dst.push_back(j);

            float es_row[34];
            rbf_16(dist, 0.0f, 20.0f, es_row);
            float diff_idx = static_cast<float>(i - j);
            for (int f = 0; f < 8; ++f) {
                float ang = diff_idx * pos_freq[f];
                es_row[16 + f] = std::cos(ang);
                es_row[24 + f] = std::sin(ang);
            }
            es_row[32] = 0.0f;
            es_row[33] = 0.0f;
            h_edge_s.insert(h_edge_s.end(), es_row, es_row + 34);

            Vec3 ev = vnorm_util(vsub(cai, coords_flat[j * 3 + 1]));
            h_edge_v.push_back(ev.x);
            h_edge_v.push_back(ev.y);
            h_edge_v.push_back(ev.z);
        }
    }

    int E = static_cast<int>(h_edge_src.size());
    std::vector<std::vector<int32_t>> incoming(L);
    for (int e = 0; e < E; ++e) incoming[h_edge_dst[e]].push_back(e);
    std::vector<int32_t> h_row_ptr(L + 1, 0);
    std::vector<int32_t> h_in_edges(E);
    for (int i = 0; i < L; ++i) {
        h_row_ptr[i + 1] = h_row_ptr[i] + static_cast<int32_t>(incoming[i].size());
        std::copy(incoming[i].begin(), incoming[i].end(), h_in_edges.begin() + h_row_ptr[i]);
    }

    // 4. Allocate/grow persistent encoder outputs + cross-attention KV cache
    int D = cfg_.embed_dim;
    int H = cfg_.num_heads;
    int Dh = D / H;
    int ns = cfg_.gvp_node_s;  // 1024
    int nv = cfg_.gvp_node_v;  // 256
    int es = cfg_.gvp_edge_s;  // 32
    int ev = cfg_.gvp_edge_v;  // 1

    if (L > enc_cap_L_) {
        enc_cap_L_ = std::max(L, 256);
        d_enc_out_.allocate(static_cast<size_t>(enc_cap_L_) * D * sizeof(float));
        size_t kv_sz = static_cast<size_t>(cfg_.decoder_layers) * H * enc_cap_L_ * Dh * sizeof(float);
        d_cross_k_.allocate(kv_sz);
        d_cross_v_.allocate(kv_sz);
    }

    // Reserve scratch arenas generously before allocating slices
    constexpr int kTileE = 2048;
    int tile_cap = std::min(std::max(1, E), kTileE);
    size_t base_elems =
        static_cast<size_t>(L) * (62 + ns + nv * 3 + 1) +
        static_cast<size_t>(std::max(1, E)) * (34 + 3 + es + ev * 3 + 3);
    size_t gvp_scope_elems =
        static_cast<size_t>(std::max(1, E)) * (ns + nv * 3) +
        static_cast<size_t>(L) * (5 * ns + 9 * nv) +
        static_cast<size_t>(tile_cap) * (4 * ns + es + (4 * nv + ev) * 3) +
        std::max(
            static_cast<size_t>(tile_cap) * (6 * (2 * nv + ev) + 2 * ns + es + 2 * nv + ev + 4 * nv),
            static_cast<size_t>(L) * (12 * nv + 4 * ns + 2 * nv + 4 * nv));
    size_t tr_scope_elems =
        static_cast<size_t>(L) * (5 * D + cfg_.ffn_dim) +
        static_cast<size_t>(H) * (4 * L * Dh + static_cast<size_t>(L) * L);
    size_t peak_bytes = (base_elems + std::max(gvp_scope_elems, tr_scope_elems)) * sizeof(float) + (4ULL << 20);
    scratch_.reserve(peak_bytes);

    if (!cfg_.exact_fp32) {
        size_t max_f16_elems = std::max({
            static_cast<size_t>(tile_cap) * std::max(3 * (2 * nv + ev), 2 * ns + es + 2 * nv + ev),
            static_cast<size_t>(L) * std::max({4 * ns + 2 * nv, ns + 3 * nv, cfg_.ffn_dim}),
            static_cast<size_t>(std::max(1, E)) * 35,
        });
        f16_scratch_.reserve(max_f16_elems * sizeof(uint16_t) + 65536);
    }

    // 5. Run GVP-GNN + Transformer Encoder inside a single batched command buffer
    MetalArenaScope sc(scratch_);

    MetalSlice d_node_s_in = scratch_.alloc<float>(static_cast<size_t>(L) * 7);
    MetalSlice d_node_v_in = scratch_.alloc<float>(static_cast<size_t>(L) * 9);
    MetalSlice d_conf_rbf = scratch_.alloc<float>(static_cast<size_t>(L) * 16);
    MetalSlice d_R = scratch_.alloc<float>(static_cast<size_t>(L) * 9);
    MetalSlice d_dihed_in = scratch_.alloc<float>(static_cast<size_t>(L) * 6);
    MetalSlice d_gvp_in15 = scratch_.alloc<float>(static_cast<size_t>(L) * 15);
    MetalSlice d_edge_s_in = scratch_.alloc<float>(std::max<size_t>(1, static_cast<size_t>(E) * 34));
    MetalSlice d_edge_v_in = scratch_.alloc<float>(std::max<size_t>(1, static_cast<size_t>(E) * 3));

    MetalSlice d_node_s = scratch_.alloc<float>(static_cast<size_t>(L) * ns);
    MetalSlice d_node_v = scratch_.alloc<float>(static_cast<size_t>(L) * nv * 3);
    MetalSlice d_edge_s = scratch_.alloc<float>(std::max<size_t>(1, static_cast<size_t>(E) * es));
    MetalSlice d_edge_v = scratch_.alloc<float>(std::max<size_t>(1, static_cast<size_t>(E) * ev * 3));
    MetalSlice d_edge_src = scratch_.alloc<int32_t>(std::max(1, E));
    MetalSlice d_edge_dst = scratch_.alloc<int32_t>(std::max(1, E));
    MetalSlice d_row_ptr = scratch_.alloc<int32_t>(L + 1);
    MetalSlice d_in_edges = scratch_.alloc<int32_t>(std::max(1, E));

    // Populate shared buffers on CPU BEFORE beginning GPU batch
    std::memcpy(d_node_s_in.ptr<float>(), h_node_s.data(), h_node_s.size() * sizeof(float));
    std::memcpy(d_node_v_in.ptr<float>(), h_node_v.data(), h_node_v.size() * sizeof(float));
    std::memcpy(d_conf_rbf.ptr<float>(), h_conf_rbf.data(), h_conf_rbf.size() * sizeof(float));
    std::memcpy(d_R.ptr<float>(), h_R.data(), h_R.size() * sizeof(float));
    std::memcpy(d_dihed_in.ptr<float>(), h_dihed_in.data(), h_dihed_in.size() * sizeof(float));
    std::memcpy(d_gvp_in15.ptr<float>(), h_gvp_in15.data(), h_gvp_in15.size() * sizeof(float));
    std::memcpy(d_row_ptr.ptr<int32_t>(), h_row_ptr.data(), (L + 1) * sizeof(int32_t));
    if (E > 0) {
        std::memcpy(d_edge_s_in.ptr<float>(), h_edge_s.data(), h_edge_s.size() * sizeof(float));
        std::memcpy(d_edge_v_in.ptr<float>(), h_edge_v.data(), h_edge_v.size() * sizeof(float));
        std::memcpy(d_edge_src.ptr<int32_t>(), h_edge_src.data(), E * sizeof(int32_t));
        std::memcpy(d_edge_dst.ptr<int32_t>(), h_edge_dst.data(), E * sizeof(int32_t));
        std::memcpy(d_in_edges.ptr<int32_t>(), h_in_edges.data(), E * sizeof(int32_t));
    }

    MetalSlice enc_out_s = as_slice(d_enc_out_);
    MetalSlice cross_k_s = as_slice(d_cross_k_);
    MetalSlice cross_v_s = as_slice(d_cross_v_);

    ctx_.begin_batch();

    // GVP embed_node
    run_gvp_module(L, 7, 3, ns, nv, std::max(3, nv),
                   d_node_s_in, d_node_v_in,
                   gvp_node_wh_, gvp_node_ws_, gvp_node_wv_, nullptr,
                   false, false, d_node_s, d_node_v);
    layernorm_op(d_node_s, gvp_node_ln_w_, gvp_node_ln_b_, d_node_s, L, ns, 1e-5f);
    {
        GvpVecLnParams vp{L, nv, 1e-4f};
        ctx_.dispatch_grid("esm_if1_gvp_vector_layernorm_kernel",
                           static_cast<uint32_t>(L), 1, 1,
                           256, 1, 1,
                           {{d_node_v, 0}}, &vp, sizeof(vp), 1,
                           align16(512 * sizeof(float)));
    }
    linear_op(d_conf_rbf, gvp_conf_, d_node_s, L, ns, 16, 0, 1.0f);  // beta=1 adds in place

    // GVP embed_edge
    if (E > 0) {
        run_gvp_module(E, 34, 1, es, ev, 1,
                       d_edge_s_in, d_edge_v_in,
                       gvp_edge_wh_, gvp_edge_ws_, gvp_edge_wv_, nullptr,
                       false, false, d_edge_s, d_edge_v);
        layernorm_op(d_edge_s, gvp_edge_ln_w_, gvp_edge_ln_b_, d_edge_s, E, es, 1e-5f);
        GvpVecLnParams vp{E, ev, 1e-4f};
        ctx_.dispatch_grid("esm_if1_gvp_vector_layernorm_kernel",
                           static_cast<uint32_t>(E), 1, 1,
                           32, 1, 1,
                           {{d_edge_v, 0}}, &vp, sizeof(vp), 1,
                           align16(64 * sizeof(float)));
    }

    // GVPConvLayers (4 layers)
    {
        MetalArenaScope sc_gvp(scratch_);
        MetalSlice d_msg_s_all = scratch_.alloc<float>(std::max<size_t>(1, static_cast<size_t>(E) * ns));
        MetalSlice d_msg_v_all = scratch_.alloc<float>(std::max<size_t>(1, static_cast<size_t>(E) * nv * 3));
        MetalSlice d_dh_s = scratch_.alloc<float>(static_cast<size_t>(L) * ns);
        MetalSlice d_dh_v = scratch_.alloc<float>(static_cast<size_t>(L) * nv * 3);
        MetalSlice d_ff_s = scratch_.alloc<float>(static_cast<size_t>(L) * (4 * ns));
        MetalSlice d_ff_v = scratch_.alloc<float>(static_cast<size_t>(L) * (2 * nv) * 3);

        MetalSlice d_in_s = scratch_.alloc<float>(static_cast<size_t>(tile_cap) * (2 * ns + es));
        MetalSlice d_in_v = scratch_.alloc<float>(static_cast<size_t>(tile_cap) * (2 * nv + ev) * 3);
        MetalSlice d_m0_s = scratch_.alloc<float>(static_cast<size_t>(tile_cap) * ns);
        MetalSlice d_m0_v = scratch_.alloc<float>(static_cast<size_t>(tile_cap) * nv * 3);
        MetalSlice d_m1_s = scratch_.alloc<float>(static_cast<size_t>(tile_cap) * ns);
        MetalSlice d_m1_v = scratch_.alloc<float>(static_cast<size_t>(tile_cap) * nv * 3);

        size_t tot_ns = static_cast<size_t>(L) * ns;
        size_t tot_nv = static_cast<size_t>(L) * nv * 3;

        for (int l = 0; l < cfg_.gvp_layers; ++l) {
            const auto& g = gvp_layers_[l];
            for (int e0 = 0; e0 < E; e0 += kTileE) {
                int cnt = std::min(kTileE, E - e0);
                GvpGatherEdgeParams gp{e0, cnt, ns, nv, es, ev};
                ctx_.dispatch_grid("esm_if1_gvp_gather_edge_inputs_kernel",
                                   static_cast<uint32_t>(cnt), 1, 1,
                                   256, 1, 1,
                                   {{d_node_s, 0}, {d_node_v, 1}, {d_edge_s, 2}, {d_edge_v, 3},
                                    {d_edge_src, 4}, {d_edge_dst, 5}, {d_in_s, 6}, {d_in_v, 7}},
                                   &gp, sizeof(gp), 8);

                run_gvp_module(cnt, 2 * ns + es, 2 * nv + ev, ns, nv, 2 * nv + ev,
                               d_in_s, d_in_v,
                               g.msg_wh[0], g.msg_ws[0], g.msg_wv[0], &g.msg_wg[0],
                               true, true, d_m0_s, d_m0_v);
                run_gvp_module(cnt, ns, nv, ns, nv, nv,
                               d_m0_s, d_m0_v,
                               g.msg_wh[1], g.msg_ws[1], g.msg_wv[1], &g.msg_wg[1],
                               true, true, d_m1_s, d_m1_v);

                MetalSlice out_msg_s = d_msg_s_all.subslice(
                    static_cast<size_t>(e0) * ns * sizeof(float),
                    static_cast<size_t>(cnt) * ns * sizeof(float));
                MetalSlice out_msg_v = d_msg_v_all.subslice(
                    static_cast<size_t>(e0) * nv * 3 * sizeof(float),
                    static_cast<size_t>(cnt) * nv * 3 * sizeof(float));
                run_gvp_module(cnt, ns, nv, ns, nv, nv,
                               d_m1_s, d_m1_v,
                               g.msg_wh[2], g.msg_ws[2], g.msg_wv[2], nullptr,
                               false, false, out_msg_s, out_msg_v);
            }

            // Deterministic CSR mean aggregation
            GvpCsrAggrParams ap{L, ns, nv};
            ctx_.dispatch_grid("esm_if1_gvp_csr_mean_aggr_kernel",
                               static_cast<uint32_t>(L), 1, 1,
                               256, 1, 1,
                               {{d_msg_s_all, 0}, {d_msg_v_all, 1}, {d_row_ptr, 2},
                                {d_in_edges, 3}, {d_dh_s, 4}, {d_dh_v, 5}},
                               &ap, sizeof(ap), 6);

            // Residual + norm[0]
            add_inplace_op(d_node_s, d_dh_s, tot_ns);
            add_inplace_op(d_node_v, d_dh_v, tot_nv);
            layernorm_op(d_node_s, g.norm_w[0], g.norm_b[0], d_node_s, L, ns, 1e-5f);
            {
                GvpVecLnParams vp{L, nv, 1e-4f};
                ctx_.dispatch_grid("esm_if1_gvp_vector_layernorm_kernel",
                                   static_cast<uint32_t>(L), 1, 1,
                                   256, 1, 1,
                                   {{d_node_v, 0}}, &vp, sizeof(vp), 1,
                                   align16(512 * sizeof(float)));
            }

            // Pointwise FF
            run_gvp_module(L, ns, nv, 4 * ns, 2 * nv, 2 * nv,
                           d_node_s, d_node_v,
                           g.ff_wh[0], g.ff_ws[0], g.ff_wv[0], &g.ff_wg,
                           true, true, d_ff_s, d_ff_v);
            run_gvp_module(L, 4 * ns, 2 * nv, ns, nv, 2 * nv,
                           d_ff_s, d_ff_v,
                           g.ff_wh[1], g.ff_ws[1], g.ff_wv[1], nullptr,
                           false, false, d_dh_s, d_dh_v);

            // Residual + norm[1]
            add_inplace_op(d_node_s, d_dh_s, tot_ns);
            add_inplace_op(d_node_v, d_dh_v, tot_nv);
            layernorm_op(d_node_s, g.norm_w[1], g.norm_b[1], d_node_s, L, ns, 1e-5f);
            {
                GvpVecLnParams vp{L, nv, 1e-4f};
                ctx_.dispatch_grid("esm_if1_gvp_vector_layernorm_kernel",
                                   static_cast<uint32_t>(L), 1, 1,
                                   256, 1, 1,
                                   {{d_node_v, 0}}, &vp, sizeof(vp), 1,
                                   align16(512 * sizeof(float)));
            }
        }
    }

    // 6. Combine all 5 encoder input embedding components into d_enc_out_ [L, D]
    {
        MetalArenaScope sc_emb(scratch_);
        MetalSlice d_gvp_out_cat = scratch_.alloc<float>(static_cast<size_t>(L) * (ns + 3 * nv));
        MetalSlice d_tmp = scratch_.alloc<float>(static_cast<size_t>(L) * D);
        size_t tot_LD = static_cast<size_t>(L) * D;

        // Component 1: dihedrals
        linear_op(d_dihed_in, enc_dihed_, enc_out_s, L, D, 6);
        {
            DihedNormParams dp{L, D, 1e-6f};
            ctx_.dispatch_grid("esm_if1_dihedral_normalize_kernel",
                               static_cast<uint32_t>(L), 1, 1,
                               256, 1, 1,
                               {{enc_out_s, 0}, {enc_dihed_ln_g_, 1}, {enc_dihed_ln_b_, 2}},
                               &dp, sizeof(dp), 3,
                               align16(256 * sizeof(float)));
        }

        // Component 2: gvp_out
        {
            GvpCsrAggrParams rp{L, ns, nv};
            ctx_.dispatch_grid("esm_if1_rotate_and_cat_gvp_out_kernel",
                               static_cast<uint32_t>(L), 1, 1,
                               256, 1, 1,
                               {{d_node_s, 0}, {d_node_v, 1}, {d_R, 2}, {d_gvp_out_cat, 3}},
                               &rp, sizeof(rp), 4);
        }
        linear_op(d_gvp_out_cat, enc_gvp_out_, d_tmp, L, D, ns + 3 * nv);
        add_inplace_op(enc_out_s, d_tmp, tot_LD);

        // Component 3: confidence
        linear_op(d_conf_rbf, enc_conf_, d_tmp, L, D, 16);
        add_inplace_op(enc_out_s, d_tmp, tot_LD);

        // Component 4: gvp_input_features
        linear_op(d_gvp_in15, enc_gvp_in_, d_tmp, L, D, 15);
        add_inplace_op(enc_out_s, d_tmp, tot_LD);

        // Component 5: embed_tokens(<mask>) * sqrt(D) + embed_positions
        {
            EncTokPosParams ep{L, D, ESM_IF1_MASK_IDX, ESM_IF1_PAD_IDX};
            ctx_.dispatch_grid("esm_if1_add_enc_tokens_and_pos_kernel",
                               static_cast<uint32_t>(L), 1, 1,
                               256, 1, 1,
                               {{enc_out_s, 0}, {enc_embed_tokens_, 1}},
                               &ep, sizeof(ep), 2);
        }
    }

    // 7. Transformer Encoder (8 layers, Pre-LN, MHA + ReLU FFN)
    {
        MetalArenaScope sc_tr(scratch_);
        MetalSlice d_ln = scratch_.alloc<float>(static_cast<size_t>(L) * D);
        MetalSlice d_q_lin = scratch_.alloc<float>(static_cast<size_t>(L) * D);
        MetalSlice d_k_lin = scratch_.alloc<float>(static_cast<size_t>(L) * D);
        MetalSlice d_v_lin = scratch_.alloc<float>(static_cast<size_t>(L) * D);
        MetalSlice d_q = scratch_.alloc<float>(static_cast<size_t>(H) * L * Dh);
        MetalSlice d_k = scratch_.alloc<float>(static_cast<size_t>(H) * L * Dh);
        MetalSlice d_v = scratch_.alloc<float>(static_cast<size_t>(H) * L * Dh);
        MetalSlice d_scores = scratch_.alloc<float>(static_cast<size_t>(H) * L * L);
        MetalSlice d_ctx = scratch_.alloc<float>(static_cast<size_t>(H) * L * Dh);
        MetalSlice d_attn = scratch_.alloc<float>(static_cast<size_t>(L) * D);
        MetalSlice d_ff = scratch_.alloc<float>(static_cast<size_t>(L) * cfg_.ffn_dim);

        float q_scale = 1.0f / std::sqrt(static_cast<float>(Dh));
        size_t tot_LD = static_cast<size_t>(L) * D;
        uint32_t sm_threads = 128;
        while (static_cast<int>(sm_threads) < L && sm_threads < 512) sm_threads <<= 1;

        SplitMergeHeadsParams sp_q{L, H, Dh, q_scale};
        SplitMergeHeadsParams sp_1{L, H, Dh, 1.0f};
        AttnSoftmaxParams sm_p{H, L, L, 0};

        for (int l = 0; l < cfg_.encoder_layers; ++l) {
            const auto& e = enc_layers_[l];
            layernorm_op(enc_out_s, e.sa_ln_w, e.sa_ln_b, d_ln, L, D, 1e-5f);
            linear_op(d_ln, e.q, d_q_lin, L, D, D);
            linear_op(d_ln, e.k, d_k_lin, L, D, D);
            linear_op(d_ln, e.v, d_v_lin, L, D, D);

            ctx_.dispatch_1d("esm_if1_split_heads_kernel", tot_LD, 256,
                             {{d_q_lin, 0}, {d_q, 1}}, &sp_q, sizeof(sp_q), 2);
            ctx_.dispatch_1d("esm_if1_split_heads_kernel", tot_LD, 256,
                             {{d_k_lin, 0}, {d_k, 1}}, &sp_1, sizeof(sp_1), 2);
            ctx_.dispatch_1d("esm_if1_split_heads_kernel", tot_LD, 256,
                             {{d_v_lin, 0}, {d_v, 1}}, &sp_1, sizeof(sp_1), 2);

            // Batched Q @ K^T -> [H, L, L]
            ctx_.gemm_batched(H, false, true, L, L, Dh,
                              d_q, static_cast<size_t>(L) * Dh,
                              d_k, static_cast<size_t>(L) * Dh,
                              d_scores, static_cast<size_t>(L) * L,
                              1.0f, 0.0f, false);

            ctx_.dispatch_grid("esm_if1_attn_softmax_kernel",
                               static_cast<uint32_t>(H * L), 1, 1,
                               sm_threads, 1, 1,
                               {{d_scores, 0}}, &sm_p, sizeof(sm_p), 1,
                               align16(sm_threads * sizeof(float)));

            // Batched P @ V -> [H, L, Dh]
            ctx_.gemm_batched(H, false, false, L, Dh, L,
                              d_scores, static_cast<size_t>(L) * L,
                              d_v, static_cast<size_t>(L) * Dh,
                              d_ctx, static_cast<size_t>(L) * Dh,
                              1.0f, 0.0f, false);

            ctx_.dispatch_1d("esm_if1_merge_heads_kernel", tot_LD, 256,
                             {{d_ctx, 0}, {d_attn, 1}}, &sp_1, sizeof(sp_1), 2);
            linear_op(d_attn, e.out, d_ln, L, D, D);
            add_inplace_op(enc_out_s, d_ln, tot_LD);

            // FFN
            layernorm_op(enc_out_s, e.ffn_ln_w, e.ffn_ln_b, d_ln, L, D, 1e-5f);
            linear_op(d_ln, e.fc1, d_ff, L, cfg_.ffn_dim, D, 1);  // fused ReLU
            linear_op(d_ff, e.fc2, d_ln, L, D, cfg_.ffn_dim);
            add_inplace_op(enc_out_s, d_ln, tot_LD);
        }

        // Final encoder LayerNorm
        layernorm_op(enc_out_s, enc_final_ln_w_, enc_final_ln_b_, enc_out_s, L, D, 1e-5f);

        // Precompute static cross-attention K and V for every decoder layer: [dec_layers, H, L, Dh]
        size_t layer_kv_bytes = static_cast<size_t>(H) * L * Dh * sizeof(float);
        for (int l = 0; l < cfg_.decoder_layers; ++l) {
            const auto& dec = dec_layers_[l];
            linear_op(enc_out_s, dec.ca_k, d_k_lin, L, D, D);
            linear_op(enc_out_s, dec.ca_v, d_v_lin, L, D, D);
            MetalSlice dst_k = cross_k_s.subslice(static_cast<size_t>(l) * layer_kv_bytes, layer_kv_bytes);
            MetalSlice dst_v = cross_v_s.subslice(static_cast<size_t>(l) * layer_kv_bytes, layer_kv_bytes);
            ctx_.dispatch_1d("esm_if1_split_heads_kernel", tot_LD, 256,
                             {{d_k_lin, 0}, {dst_k, 1}}, &sp_1, sizeof(sp_1), 2);
            ctx_.dispatch_1d("esm_if1_split_heads_kernel", tot_LD, 256,
                             {{d_v_lin, 0}, {dst_v, 1}}, &sp_1, sizeof(sp_1), 2);
        }
    }

    ctx_.commit_and_wait();
}

void EsmIf1Engine::copy_encoder_out_to_host(std::vector<float>& out_full, int& L_enc_out) const {
    L_enc_out = cached_L_enc_;
    out_full.resize(static_cast<size_t>(cached_L_enc_) * cfg_.embed_dim);
    std::memcpy(out_full.data(), d_enc_out_.data<float>(), out_full.size() * sizeof(float));
}

void EsmIf1Engine::score_sequence(const int32_t* target_tokens,
                                  int bos_token,
                                  float* logits_out,
                                  float* nll_out,
                                  double& ll_fullseq,
                                  double& ll_withcoord) {
    if (cached_L_raw_ <= 0) {
        throw std::runtime_error("EsmIf1Engine::score_sequence called before encode_backbone");
    }
    int L_raw = cached_L_raw_;
    int L_enc = cached_L_enc_;
    int D = cfg_.embed_dim;
    int H = cfg_.num_heads;
    int Dh = D / H;
    int V = cfg_.vocab_size;

    size_t max_L = static_cast<size_t>(std::max(L_raw, L_enc));
    size_t peak_elems =
        static_cast<size_t>(L_raw) * (1 + 6 * D + cfg_.ffn_dim + V) +
        static_cast<size_t>(H) * (4 * static_cast<size_t>(L_raw) * Dh + static_cast<size_t>(L_raw) * max_L);
    scratch_.reserve(peak_elems * sizeof(float) + (1ULL << 20));
    if (!cfg_.exact_fp32) {
        f16_scratch_.reserve(static_cast<size_t>(L_raw) * std::max(D, cfg_.ffn_dim) * sizeof(uint16_t) + 65536);
    }

    MetalArenaScope sc(scratch_);
    MetalSlice d_prev = scratch_.alloc<int32_t>(L_raw);
    int32_t* p_prev = d_prev.ptr<int32_t>();
    p_prev[0] = bos_token;
    for (int i = 1; i < L_raw; ++i) p_prev[i] = target_tokens[i - 1];

    MetalSlice d_x = scratch_.alloc<float>(static_cast<size_t>(L_raw) * D);
    MetalSlice d_ln = scratch_.alloc<float>(static_cast<size_t>(L_raw) * D);
    MetalSlice d_q_lin = scratch_.alloc<float>(static_cast<size_t>(L_raw) * D);
    MetalSlice d_k_lin = scratch_.alloc<float>(static_cast<size_t>(L_raw) * D);
    MetalSlice d_v_lin = scratch_.alloc<float>(static_cast<size_t>(L_raw) * D);
    MetalSlice d_q = scratch_.alloc<float>(static_cast<size_t>(H) * L_raw * Dh);
    MetalSlice d_k = scratch_.alloc<float>(static_cast<size_t>(H) * L_raw * Dh);
    MetalSlice d_v = scratch_.alloc<float>(static_cast<size_t>(H) * L_raw * Dh);
    MetalSlice d_scores = scratch_.alloc<float>(static_cast<size_t>(H) * L_raw * max_L);
    MetalSlice d_ctx = scratch_.alloc<float>(static_cast<size_t>(H) * L_raw * Dh);
    MetalSlice d_attn = scratch_.alloc<float>(static_cast<size_t>(L_raw) * D);
    MetalSlice d_ff = scratch_.alloc<float>(static_cast<size_t>(L_raw) * cfg_.ffn_dim);
    MetalSlice d_logits = scratch_.alloc<float>(static_cast<size_t>(L_raw) * V);

    MetalSlice cross_k_s = as_slice(d_cross_k_);
    MetalSlice cross_v_s = as_slice(d_cross_v_);
    size_t layer_kv_bytes = static_cast<size_t>(H) * L_enc * Dh * sizeof(float);

    float q_scale = 1.0f / std::sqrt(static_cast<float>(Dh));
    size_t tot_LD = static_cast<size_t>(L_raw) * D;
    uint32_t sm_sa_threads = 128;
    while (static_cast<int>(sm_sa_threads) < L_raw && sm_sa_threads < 512) sm_sa_threads <<= 1;
    uint32_t sm_ca_threads = 128;
    while (static_cast<int>(sm_ca_threads) < L_enc && sm_ca_threads < 512) sm_ca_threads <<= 1;

    DecEmbedFullParams ep{L_raw, D, ESM_IF1_PAD_IDX};
    SplitMergeHeadsParams sp_q{L_raw, H, Dh, q_scale};
    SplitMergeHeadsParams sp_1{L_raw, H, Dh, 1.0f};
    AttnSoftmaxParams sm_sa_p{H, L_raw, L_raw, 1};
    AttnSoftmaxParams sm_ca_p{H, L_raw, L_enc, 0};

    ctx_.begin_batch();

    ctx_.dispatch_grid("esm_if1_decoder_embed_full_kernel",
                       static_cast<uint32_t>(L_raw), 1, 1,
                       256, 1, 1,
                       {{d_prev, 0}, {dec_embed_tokens_, 1}, {d_x, 2}},
                       &ep, sizeof(ep), 3);

    for (int l = 0; l < cfg_.decoder_layers; ++l) {
        const auto& dec = dec_layers_[l];

        // 1. Causal self-attention
        layernorm_op(d_x, dec.sa_ln_w, dec.sa_ln_b, d_ln, L_raw, D, 1e-5f);
        linear_op(d_ln, dec.sa_q, d_q_lin, L_raw, D, D);
        linear_op(d_ln, dec.sa_k, d_k_lin, L_raw, D, D);
        linear_op(d_ln, dec.sa_v, d_v_lin, L_raw, D, D);
        ctx_.dispatch_1d("esm_if1_split_heads_kernel", tot_LD, 256,
                         {{d_q_lin, 0}, {d_q, 1}}, &sp_q, sizeof(sp_q), 2);
        ctx_.dispatch_1d("esm_if1_split_heads_kernel", tot_LD, 256,
                         {{d_k_lin, 0}, {d_k, 1}}, &sp_1, sizeof(sp_1), 2);
        ctx_.dispatch_1d("esm_if1_split_heads_kernel", tot_LD, 256,
                         {{d_v_lin, 0}, {d_v, 1}}, &sp_1, sizeof(sp_1), 2);

        ctx_.gemm_batched(H, false, true, L_raw, L_raw, Dh,
                          d_q, static_cast<size_t>(L_raw) * Dh,
                          d_k, static_cast<size_t>(L_raw) * Dh,
                          d_scores, static_cast<size_t>(L_raw) * L_raw,
                          1.0f, 0.0f, false);

        ctx_.dispatch_grid("esm_if1_attn_softmax_kernel",
                           static_cast<uint32_t>(H * L_raw), 1, 1,
                           sm_sa_threads, 1, 1,
                           {{d_scores, 0}}, &sm_sa_p, sizeof(sm_sa_p), 1,
                           align16(sm_sa_threads * sizeof(float)));

        ctx_.gemm_batched(H, false, false, L_raw, Dh, L_raw,
                          d_scores, static_cast<size_t>(L_raw) * L_raw,
                          d_v, static_cast<size_t>(L_raw) * Dh,
                          d_ctx, static_cast<size_t>(L_raw) * Dh,
                          1.0f, 0.0f, false);

        ctx_.dispatch_1d("esm_if1_merge_heads_kernel", tot_LD, 256,
                         {{d_ctx, 0}, {d_attn, 1}}, &sp_1, sizeof(sp_1), 2);
        linear_op(d_attn, dec.sa_out, d_ln, L_raw, D, D);
        add_inplace_op(d_x, d_ln, tot_LD);

        // 2. Cross-attention (reuses precomputed static K/V)
        layernorm_op(d_x, dec.ca_ln_w, dec.ca_ln_b, d_ln, L_raw, D, 1e-5f);
        linear_op(d_ln, dec.ca_q, d_q_lin, L_raw, D, D);
        ctx_.dispatch_1d("esm_if1_split_heads_kernel", tot_LD, 256,
                         {{d_q_lin, 0}, {d_q, 1}}, &sp_q, sizeof(sp_q), 2);

        MetalSlice ck = cross_k_s.subslice(static_cast<size_t>(l) * layer_kv_bytes, layer_kv_bytes);
        MetalSlice cv = cross_v_s.subslice(static_cast<size_t>(l) * layer_kv_bytes, layer_kv_bytes);

        ctx_.gemm_batched(H, false, true, L_raw, L_enc, Dh,
                          d_q, static_cast<size_t>(L_raw) * Dh,
                          ck, static_cast<size_t>(L_enc) * Dh,
                          d_scores, static_cast<size_t>(L_raw) * L_enc,
                          1.0f, 0.0f, false);

        ctx_.dispatch_grid("esm_if1_attn_softmax_kernel",
                           static_cast<uint32_t>(H * L_raw), 1, 1,
                           sm_ca_threads, 1, 1,
                           {{d_scores, 0}}, &sm_ca_p, sizeof(sm_ca_p), 1,
                           align16(sm_ca_threads * sizeof(float)));

        ctx_.gemm_batched(H, false, false, L_raw, Dh, L_enc,
                          d_scores, static_cast<size_t>(L_raw) * L_enc,
                          cv, static_cast<size_t>(L_enc) * Dh,
                          d_ctx, static_cast<size_t>(L_raw) * Dh,
                          1.0f, 0.0f, false);

        ctx_.dispatch_1d("esm_if1_merge_heads_kernel", tot_LD, 256,
                         {{d_ctx, 0}, {d_attn, 1}}, &sp_1, sizeof(sp_1), 2);
        linear_op(d_attn, dec.ca_out, d_ln, L_raw, D, D);
        add_inplace_op(d_x, d_ln, tot_LD);

        // 3. FFN
        layernorm_op(d_x, dec.ffn_ln_w, dec.ffn_ln_b, d_ln, L_raw, D, 1e-5f);
        linear_op(d_ln, dec.fc1, d_ff, L_raw, cfg_.ffn_dim, D, 1);  // fused ReLU
        linear_op(d_ff, dec.fc2, d_ln, L_raw, D, cfg_.ffn_dim);
        add_inplace_op(d_x, d_ln, tot_LD);
    }

    // Final decoder LN + output projection [L_raw, V]
    layernorm_op(d_x, dec_final_ln_w_, dec_final_ln_b_, d_ln, L_raw, D, 1e-5f);
    linear_op(d_ln, dec_out_proj_, d_logits, L_raw, V, D);

    ctx_.commit_and_wait();

    const float* h_logits = d_logits.ptr<float>();
    if (logits_out) {
        std::memcpy(logits_out, h_logits, static_cast<size_t>(L_raw) * V * sizeof(float));
    }

    double sum_nll = 0.0;
    double sum_nll_coord = 0.0;
    int n_valid = 0;
    int n_coord = 0;
    for (int i = 0; i < L_raw; ++i) {
        const float* row = h_logits + static_cast<size_t>(i) * V;
        float mx = row[0];
        for (int v = 1; v < V; ++v) if (row[v] > mx) mx = row[v];
        double lse = 0.0;
        for (int v = 0; v < V; ++v) lse += std::exp(static_cast<double>(row[v] - mx));
        double log_z = mx + std::log(lse);
        int tgt = target_tokens[i];
        double nll = (tgt >= 0 && tgt < V) ? (log_z - static_cast<double>(row[tgt])) : 0.0;
        if (nll_out) nll_out[i] = static_cast<float>(nll);
        if (tgt != ESM_IF1_PAD_IDX) {
            sum_nll += nll;
            ++n_valid;
        }
        if (host_coord_mask_raw_[i]) {
            sum_nll_coord += nll;
            ++n_coord;
        }
    }
    ll_fullseq = (n_valid > 0) ? (-sum_nll / n_valid) : 0.0;
    ll_withcoord = (n_coord > 0) ? (-sum_nll_coord / n_coord) : 0.0;
}

void EsmIf1Engine::sample_batched(int B,
                                  const int32_t* partial_tokens,
                                  const EsmIf1SampleOptions& opts,
                                  const float* uniforms,
                                  int32_t* sampled_tokens_out,
                                  double* sampled_ll_out) {
    if (cached_L_raw_ <= 0) {
        throw std::runtime_error("EsmIf1Engine::sample_batched called before encode_backbone");
    }
    if (B <= 0 || B > 512) {
        throw std::runtime_error("EsmIf1Engine::sample_batched: B must be in [1, 512]");
    }
    int L_raw = cached_L_raw_;
    int L_enc = cached_L_enc_;
    int D = cfg_.embed_dim;
    int H = cfg_.num_heads;
    int Dh = D / H;
    int V = cfg_.vocab_size;

    size_t kv_layer_elems = static_cast<size_t>(B) * H * L_raw * Dh;
    size_t peak_elems =
        static_cast<size_t>(B) * (1 + 6 * D + cfg_.ffn_dim + V) +
        2 * static_cast<size_t>(cfg_.decoder_layers) * kv_layer_elems;
    scratch_.reserve(peak_elems * sizeof(float) + (1ULL << 20));
    if (!cfg_.exact_fp32) {
        f16_scratch_.reserve(static_cast<size_t>(B) * std::max(D, cfg_.ffn_dim) * sizeof(uint16_t) + 65536);
    }

    MetalArenaScope sc(scratch_);
    MetalSlice d_cur_tok = scratch_.alloc<int32_t>(B);
    MetalSlice d_x = scratch_.alloc<float>(static_cast<size_t>(B) * D);
    MetalSlice d_ln = scratch_.alloc<float>(static_cast<size_t>(B) * D);
    MetalSlice d_q = scratch_.alloc<float>(static_cast<size_t>(B) * D);
    MetalSlice d_k = scratch_.alloc<float>(static_cast<size_t>(B) * D);
    MetalSlice d_v = scratch_.alloc<float>(static_cast<size_t>(B) * D);
    MetalSlice d_attn = scratch_.alloc<float>(static_cast<size_t>(B) * D);
    MetalSlice d_ff = scratch_.alloc<float>(static_cast<size_t>(B) * cfg_.ffn_dim);
    MetalSlice d_logits = scratch_.alloc<float>(static_cast<size_t>(B) * V);
    MetalSlice d_sa_k_cache = scratch_.alloc<float>(static_cast<size_t>(cfg_.decoder_layers) * kv_layer_elems);
    MetalSlice d_sa_v_cache = scratch_.alloc<float>(static_cast<size_t>(cfg_.decoder_layers) * kv_layer_elems);

    MetalSlice cross_k_s = as_slice(d_cross_k_);
    MetalSlice cross_v_s = as_slice(d_cross_v_);
    size_t cross_layer_bytes = static_cast<size_t>(H) * L_enc * Dh * sizeof(float);
    size_t sa_layer_bytes = kv_layer_elems * sizeof(float);

    std::vector<int32_t> h_cur_tok(B, opts.bos_token);
    std::vector<double> sum_ll(B, 0.0);

    float q_scale = 1.0f / std::sqrt(static_cast<float>(Dh));
    size_t tot_BD = static_cast<size_t>(B) * D;
    uint32_t attn_threads = 128;

    for (int t = 0; t < L_raw; ++t) {
        std::memcpy(d_cur_tok.ptr<int32_t>(), h_cur_tok.data(), B * sizeof(int32_t));

        int sa_len = t + 1;
        size_t sa_smem = align16(static_cast<size_t>(sa_len + attn_threads) * sizeof(float));
        size_t ca_smem = align16(static_cast<size_t>(L_enc + attn_threads) * sizeof(float));

        ctx_.begin_batch();

        DecEmbedStepParams ep{B, t, D, ESM_IF1_PAD_IDX};
        ctx_.dispatch_grid("esm_if1_decoder_embed_step_kernel",
                           static_cast<uint32_t>(B), 1, 1,
                           256, 1, 1,
                           {{d_cur_tok, 0}, {dec_embed_tokens_, 1}, {d_x, 2}},
                           &ep, sizeof(ep), 3);

        WriteKvCacheParams wkp{B, H, L_raw, Dh, t};
        IncAttnParams sa_p{B, H, Dh, sa_len, L_raw, 0, q_scale};
        IncAttnParams ca_p{B, H, Dh, L_enc, L_enc, 1, q_scale};

        for (int l = 0; l < cfg_.decoder_layers; ++l) {
            const auto& dec = dec_layers_[l];
            MetalSlice kc = d_sa_k_cache.subslice(static_cast<size_t>(l) * sa_layer_bytes, sa_layer_bytes);
            MetalSlice vc = d_sa_v_cache.subslice(static_cast<size_t>(l) * sa_layer_bytes, sa_layer_bytes);

            // 1. Incremental self-attention
            layernorm_op(d_x, dec.sa_ln_w, dec.sa_ln_b, d_ln, B, D, 1e-5f);
            linear_op(d_ln, dec.sa_q, d_q, B, D, D);
            linear_op(d_ln, dec.sa_k, d_k, B, D, D);
            linear_op(d_ln, dec.sa_v, d_v, B, D, D);
            ctx_.dispatch_1d("esm_if1_write_kv_cache_kernel", tot_BD, 256,
                             {{d_k, 0}, {d_v, 1}, {kc, 2}, {vc, 3}}, &wkp, sizeof(wkp), 4);
            ctx_.dispatch_grid("esm_if1_incremental_attn_kernel",
                               static_cast<uint32_t>(B * H), 1, 1,
                               attn_threads, 1, 1,
                               {{d_q, 0}, {kc, 1}, {vc, 2}, {d_attn, 3}},
                               &sa_p, sizeof(sa_p), 4, sa_smem);
            linear_op(d_attn, dec.sa_out, d_ln, B, D, D);
            add_inplace_op(d_x, d_ln, tot_BD);

            // 2. Cross-attention using precomputed static K/V
            layernorm_op(d_x, dec.ca_ln_w, dec.ca_ln_b, d_ln, B, D, 1e-5f);
            linear_op(d_ln, dec.ca_q, d_q, B, D, D);
            MetalSlice ck = cross_k_s.subslice(static_cast<size_t>(l) * cross_layer_bytes, cross_layer_bytes);
            MetalSlice cv = cross_v_s.subslice(static_cast<size_t>(l) * cross_layer_bytes, cross_layer_bytes);
            ctx_.dispatch_grid("esm_if1_incremental_attn_kernel",
                               static_cast<uint32_t>(B * H), 1, 1,
                               attn_threads, 1, 1,
                               {{d_q, 0}, {ck, 1}, {cv, 2}, {d_attn, 3}},
                               &ca_p, sizeof(ca_p), 4, ca_smem);
            linear_op(d_attn, dec.ca_out, d_ln, B, D, D);
            add_inplace_op(d_x, d_ln, tot_BD);

            // 3. FFN
            layernorm_op(d_x, dec.ffn_ln_w, dec.ffn_ln_b, d_ln, B, D, 1e-5f);
            linear_op(d_ln, dec.fc1, d_ff, B, cfg_.ffn_dim, D, 1);  // fused ReLU
            linear_op(d_ff, dec.fc2, d_ln, B, D, cfg_.ffn_dim);
            add_inplace_op(d_x, d_ln, tot_BD);
        }

        layernorm_op(d_x, dec_final_ln_w_, dec_final_ln_b_, d_ln, B, D, 1e-5f);
        linear_op(d_ln, dec_out_proj_, d_logits, B, V, D);

        ctx_.commit_and_wait();

        const float* h_logits = d_logits.ptr<float>();
        bool fixed = (partial_tokens != nullptr && partial_tokens[t] != ESM_IF1_MASK_IDX);
        float inv_temp = (opts.temperature > 1e-6f) ? (1.0f / opts.temperature) : 1.0f;

        for (int b = 0; b < B; ++b) {
            const float* row = h_logits + static_cast<size_t>(b) * V;
            float raw_mx = row[0];
            for (int v = 1; v < V; ++v) if (row[v] > raw_mx) raw_mx = row[v];
            double raw_sum = 0.0;
            for (int v = 0; v < V; ++v) raw_sum += std::exp(static_cast<double>(row[v] - raw_mx));
            double raw_lse = raw_mx + std::log(raw_sum);

            int chosen = 4;  // 'L' fallback
            if (fixed) {
                chosen = partial_tokens[t];
            } else if (opts.greedy || uniforms == nullptr) {
                float best = -1e30f;
                for (int v = 0; v < V; ++v) {
                    if (opts.omit_tokens[v] > 0.5f) continue;
                    if (row[v] > best) {
                        best = row[v];
                        chosen = v;
                    }
                }
            } else {
                float mx = -1e30f;
                for (int v = 0; v < V; ++v) {
                    if (opts.omit_tokens[v] > 0.5f) continue;
                    float lv = row[v] * inv_temp;
                    if (lv > mx) mx = lv;
                }
                double probs[ESM_IF1_VOCAB];
                double psum = 0.0;
                for (int v = 0; v < V; ++v) {
                    if (opts.omit_tokens[v] > 0.5f) {
                        probs[v] = 0.0;
                    } else {
                        probs[v] = std::exp(static_cast<double>(row[v] * inv_temp - mx));
                        psum += probs[v];
                    }
                }
                double u = static_cast<double>(uniforms[static_cast<size_t>(b) * L_raw + t]) * psum;
                double cdf = 0.0;
                chosen = 4;
                for (int v = 0; v < V; ++v) {
                    if (probs[v] <= 0.0) continue;
                    chosen = v;
                    cdf += probs[v];
                    if (cdf >= u) break;
                }
            }
            sampled_tokens_out[static_cast<size_t>(b) * L_raw + t] = chosen;
            h_cur_tok[b] = chosen;
            sum_ll[b] += static_cast<double>(row[chosen]) - raw_lse;
        }
    }

    if (sampled_ll_out) {
        for (int b = 0; b < B; ++b) {
            sampled_ll_out[b] = (L_raw > 0) ? (sum_ll[b] / L_raw) : 0.0;
        }
    }
}

}  // namespace invfold
}  // namespace vprot
