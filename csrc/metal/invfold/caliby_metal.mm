#include "caliby_metal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace vprot {
namespace metal {
extern const char* CALIBY_METAL_MSL;
}  // namespace metal
}  // namespace vprot

namespace vprot {
namespace invfold {

using namespace vprot::metal;

namespace {

constexpr float kLnEps = 1e-5f;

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

struct CalibyEdgeTileParams {
    int32_t L;
    int32_t K;
    int32_t e_start;
    int32_t count;
    int32_t num_pos;
    int32_t num_rbf;
    int32_t edge_in;
    int32_t model_version;
    int32_t ca_only;
};

struct CalibyEmbedSeqParams {
    int32_t L;
    int32_t C;
    int32_t n_tokens;
};

struct CalibyGraphDimsParams {
    int32_t L;
    int32_t K;
    int32_t C;
};

struct CalibySumMsgParams {
    int32_t L;
    int32_t K;
    int32_t C;
    int32_t has_mask;
    float inv_scale;
};

struct CalibyScaleRowsParams {
    int32_t rows;
    int32_t cols;
    float scale;
};

struct CalibyMatmulS32Params {
    int32_t E;
    int32_t S;
};

struct CalibyZeroSumParams {
    int32_t count;
    int32_t S;
};

struct CalibySymSliceJParams {
    int32_t E;
    int32_t symmetric_J;
};

struct CalibySliceHParams {
    int32_t L;
};

struct PottsEnergyParams {
    int32_t B;
    int32_t L;
    int32_t K;
};

struct LcpCountsParams {
    int32_t B;
    int32_t L;
    int32_t w;
    int32_t min_N;
};

struct LcpGradParams {
    int32_t B;
    int32_t L;
    int32_t w;
    float exp_ent_min;
};

struct DlmcStepParams {
    int32_t B;
    int32_t L;
    float inv_T;
    float dt;
    int32_t greedy;
    uint32_t seed;
    uint32_t step;
};

}  // namespace

// ============================================================================
// CalibyEngine Implementation (Apple Silicon Metal)
// ============================================================================

CalibyEngine::CalibyEngine() = default;
CalibyEngine::~CalibyEngine() = default;

size_t CalibyEngine::trim_scratch() {
    scratch_.reset();
    f16_scratch_.reset();
    return scratch_.trim_physical(0) + f16_scratch_.trim_physical(0);
}

CalibyEngine::LinearW CalibyEngine::load_linear(const std::string& w_name, const std::string& b_name) {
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

void CalibyEngine::load_weights(const std::string& cudw_path, bool exact_fp32) {
    slab_.load(cudw_path);
    cfg_.exact_fp32 = exact_fp32;

    if (!shader_loaded_ || shader_exact_ != exact_fp32) {
        ctx_.register_source("caliby_metal", CALIBY_METAL_MSL, exact_fp32);
        shader_loaded_ = true;
        shader_exact_ = exact_fp32;
    }

    if (slab_.has("meta.config")) {
        const auto& tv = slab_.get("meta.config");
        const int32_t* meta = tv.slice.ptr<int32_t>();
        int64_t n = tv.numel();
        if (n >= 16) {
            cfg_.n_channel = meta[0];
            cfg_.k_neighbors = meta[1];
            cfg_.n_layers = meta[2];
            cfg_.num_rbf = meta[3];
            cfg_.num_pos_emb = meta[4];
            cfg_.n_tokens = meta[5];
            cfg_.k_neighbors_potts = meta[6];
            cfg_.model_version = meta[7];
            cfg_.ca_only = (meta[8] != 0);
            cfg_.use_multichain_encoding = (meta[9] != 0);
            cfg_.potts_param_type = meta[10];
            cfg_.num_factors = meta[11];
            cfg_.symmetric_J = (meta[12] != 0);
            cfg_.has_W_out = (meta[13] != 0);
            cfg_.scale_beta = (meta[14] != 0);
            cfg_.edge_in = meta[15];
        }
    }

    if (!exact_fp32) {
        slab_.build_f16_shadow();
    }

    resolve_weights();
}

void CalibyEngine::resolve_weights() {
    pos_lin_w_ = slab_.f32("token_features.embeddings.linear.weight");
    pos_lin_b_ = slab_.f32("token_features.embeddings.linear.bias");
    edge_emb_ = load_linear("token_features.edge_embedding.weight");
    norm_edges_w_ = slab_.f32("token_features.norm_edges.weight");
    norm_edges_b_ = slab_.f32("token_features.norm_edges.bias");
    W_e_ = load_linear("W_e.weight");
    W_s_w_ = slab_.f32("W_s.weight");

    enc_layers_.resize(cfg_.n_layers);
    for (int l = 0; l < cfg_.n_layers; ++l) {
        std::string p = "encoder_layers." + std::to_string(l) + ".";
        auto& e = enc_layers_[l];
        e.norm1_w = slab_.f32(p + "norm1.weight");
        e.norm1_b = slab_.f32(p + "norm1.bias");
        e.norm2_w = slab_.f32(p + "norm2.weight");
        e.norm2_b = slab_.f32(p + "norm2.bias");
        e.W1 = load_linear(p + "W1.weight", p + "W1.bias");
        e.W2 = load_linear(p + "W2.weight", p + "W2.bias");
        e.W3 = load_linear(p + "W3.weight", p + "W3.bias");
        e.dense_in = load_linear(p + "dense.W_in.weight", p + "dense.W_in.bias");
        e.dense_out = load_linear(p + "dense.W_out.weight", p + "dense.W_out.bias");
        e.has_edge_update = slab_.has(p + "W11.weight");
        if (e.has_edge_update) {
            e.W11 = load_linear(p + "W11.weight", p + "W11.bias");
            e.W12 = load_linear(p + "W12.weight", p + "W12.bias");
            e.W13 = load_linear(p + "W13.weight", p + "W13.bias");
            e.norm3_w = slab_.f32(p + "norm3.weight");
            e.norm3_b = slab_.f32(p + "norm3.bias");
        }
    }

    dec_layers_.resize(cfg_.n_layers);
    for (int l = 0; l < cfg_.n_layers; ++l) {
        std::string p = "decoder_layers." + std::to_string(l) + ".";
        auto& d = dec_layers_[l];
        d.norm1_w = slab_.f32(p + "norm1.weight");
        d.norm1_b = slab_.f32(p + "norm1.bias");
        d.norm2_w = slab_.f32(p + "norm2.weight");
        d.norm2_b = slab_.f32(p + "norm2.bias");
        d.W1 = load_linear(p + "W1.weight", p + "W1.bias");
        d.W2 = load_linear(p + "W2.weight", p + "W2.bias");
        d.W3 = load_linear(p + "W3.weight", p + "W3.bias");
        d.dense_in = load_linear(p + "dense.W_in.weight", p + "dense.W_in.bias");
        d.dense_out = load_linear(p + "dense.W_out.weight", p + "dense.W_out.bias");
        d.has_edge_update = slab_.has(p + "W11.weight");
        if (d.has_edge_update) {
            d.W11 = load_linear(p + "W11.weight", p + "W11.bias");
            d.W12 = load_linear(p + "W12.weight", p + "W12.bias");
            d.W13 = load_linear(p + "W13.weight", p + "W13.bias");
            d.norm3_w = slab_.f32(p + "norm3.weight");
            d.norm3_b = slab_.f32(p + "norm3.bias");
        }
    }

    if (slab_.has("decoder_S_potts.log_scale")) {
        float ls = slab_.f32("decoder_S_potts.log_scale").ptr<float>()[0];
        potts_scale_ = std::exp(ls);
    }
    if (cfg_.scale_beta && slab_.has("decoder_S_potts.log_beta")) {
        float lb = slab_.f32("decoder_S_potts.log_beta").ptr<float>()[0];
        potts_beta_ = std::exp(lb);
    } else {
        potts_beta_ = 1.0f;
    }

    potts_W_h_ = load_linear("decoder_S_potts.W_h.weight", "decoder_S_potts.W_h.bias");
    if (slab_.has("decoder_S_potts.W_J.weight")) {
        potts_W_J_ = load_linear("decoder_S_potts.W_J.weight", "decoder_S_potts.W_J.bias");
    }
    if (slab_.has("decoder_S_potts.W_J_left.weight")) {
        potts_W_Jl_ = load_linear("decoder_S_potts.W_J_left.weight", "decoder_S_potts.W_J_left.bias");
        potts_W_Jr_ = load_linear("decoder_S_potts.W_J_right.weight", "decoder_S_potts.W_J_right.bias");
    }
    if (slab_.has("decoder_S_potts.W_h_bg.weight")) {
        potts_W_h_bg_ = load_linear("decoder_S_potts.W_h_bg.weight", "decoder_S_potts.W_h_bg.bias");
        potts_W_J_bg_ = load_linear("decoder_S_potts.W_J_bg.weight", "decoder_S_potts.W_J_bg.bias");
    }

    if (cfg_.has_W_out && slab_.has("W_out.weight")) {
        W_out_ = load_linear("W_out.weight", "W_out.bias");
    }
}

void CalibyEngine::linear_op(const MetalSlice& X, const LinearW& W, const MetalSlice& Y,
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

void CalibyEngine::layernorm_op(const MetalSlice& X, const MetalSlice& gamma,
                                const MetalSlice& beta, const MetalSlice& Y,
                                int rows, int D) {
    uint32_t threads = 128;
    while (static_cast<int>(threads) < D && threads < 512) threads <<= 1;
    LayerNormParams p{
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(D),
        kLnEps,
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

void CalibyEngine::residual_layernorm_op(const MetalSlice& a, const MetalSlice& b,
                                         const MetalSlice& gamma, const MetalSlice& beta,
                                         const MetalSlice* row_mask, const MetalSlice& Y,
                                         int rows, int D) {
    uint32_t threads = 128;
    while (static_cast<int>(threads) < D && threads < 512) threads <<= 1;
    bool has_mask = (row_mask != nullptr && row_mask->valid());
    LayerNormParams p{
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(D),
        kLnEps,
        gamma.valid() ? 1 : 0,
        beta.valid() ? 1 : 0,
        has_mask ? 1 : 0,
    };
    MetalSlice mask_s = has_mask ? *row_mask : MetalSlice{};
    ctx_.dispatch_grid("residual_layernorm_f32_kernel",
                       static_cast<uint32_t>(rows), 1, 1,
                       threads, 1, 1,
                       {{a, 0}, {b, 1}, {gamma, 2}, {beta, 3}, {mask_s, 4}, {Y, 5}},
                       &p, sizeof(p), 6,
                       align16(threads * sizeof(float)));
}

void CalibyEngine::predict_potts(const CalibyStructureInput& input, CalibyPottsParams& out_potts) {
    int L = input.L;
    if (L <= 0 || L > 4096) {
        throw std::runtime_error("CalibyEngine::predict_potts: L must be in [1, 4096]");
    }
    int K = std::min(cfg_.k_neighbors, L);
    int K_p = std::min(cfg_.k_neighbors_potts, K);
    int C = cfg_.n_channel;
    int S = cfg_.n_tokens;

    // 1. Prepare host X14 (replace unconditioned atoms with CA), virtual Cb (if v1), KNN graph, masks, reverse edges
    std::vector<float> h_X14(static_cast<size_t>(L) * 14 * 3, 0.0f);
    std::vector<float> h_Cb(static_cast<size_t>(L) * 3, 0.0f);
    std::vector<float> mask_CA(L, 0.0f);

    for (int i = 0; i < L; ++i) {
        float cax = input.atom14_coords[(i * 14 + 1) * 3 + 0];
        float cay = input.atom14_coords[(i * 14 + 1) * 3 + 1];
        float caz = input.atom14_coords[(i * 14 + 1) * 3 + 2];
        mask_CA[i] = input.atom14_cond_mask[i * 14 + 1];
        for (int a = 0; a < 14; ++a) {
            bool cond = (input.atom14_cond_mask[i * 14 + a] > 0.5f);
            h_X14[(i * 14 + a) * 3 + 0] = cond ? input.atom14_coords[(i * 14 + a) * 3 + 0] : cax;
            h_X14[(i * 14 + a) * 3 + 1] = cond ? input.atom14_coords[(i * 14 + a) * 3 + 1] : cay;
            h_X14[(i * 14 + a) * 3 + 2] = cond ? input.atom14_coords[(i * 14 + a) * 3 + 2] : caz;
        }
        if (cfg_.model_version >= 1) {
            float bx = h_X14[(i * 14 + 1) * 3 + 0] - h_X14[(i * 14 + 0) * 3 + 0];
            float by = h_X14[(i * 14 + 1) * 3 + 1] - h_X14[(i * 14 + 0) * 3 + 1];
            float bz = h_X14[(i * 14 + 1) * 3 + 2] - h_X14[(i * 14 + 0) * 3 + 2];
            float cx = h_X14[(i * 14 + 2) * 3 + 0] - h_X14[(i * 14 + 1) * 3 + 0];
            float cy = h_X14[(i * 14 + 2) * 3 + 1] - h_X14[(i * 14 + 1) * 3 + 1];
            float cz = h_X14[(i * 14 + 2) * 3 + 2] - h_X14[(i * 14 + 1) * 3 + 2];
            float ax = by * cz - bz * cy;
            float ay = bz * cx - bx * cz;
            float az = bx * cy - by * cx;
            h_Cb[i * 3 + 0] = -0.58273431f * ax + 0.56802827f * bx - 0.54067466f * cx + h_X14[(i * 14 + 1) * 3 + 0];
            h_Cb[i * 3 + 1] = -0.58273431f * ay + 0.56802827f * by - 0.54067466f * cy + h_X14[(i * 14 + 1) * 3 + 1];
            h_Cb[i * 3 + 2] = -0.58273431f * az + 0.56802827f * bz - 0.54067466f * cz + h_X14[(i * 14 + 1) * 3 + 2];
        }
    }

    // KNN on CA coordinates matching TokenFeatures._dist (eps=1e-6)
    std::vector<int32_t> h_E_idx(static_cast<size_t>(L) * K);
    std::vector<float> h_D_row(L);
    std::vector<std::pair<float, int>> pairs(L);
    for (int i = 0; i < L; ++i) {
        float cax = h_X14[(i * 14 + 1) * 3 + 0];
        float cay = h_X14[(i * 14 + 1) * 3 + 1];
        float caz = h_X14[(i * 14 + 1) * 3 + 2];
        float d_max = 0.0f;
        for (int j = 0; j < L; ++j) {
            float m2 = mask_CA[i] * mask_CA[j];
            float dx = cax - h_X14[(j * 14 + 1) * 3 + 0];
            float dy = cay - h_X14[(j * 14 + 1) * 3 + 1];
            float dz = caz - h_X14[(j * 14 + 1) * 3 + 2];
            float d = m2 * std::sqrt(dx * dx + dy * dy + dz * dz + 1e-6f);
            h_D_row[j] = d;
            if (d > d_max) d_max = d;
        }
        for (int j = 0; j < L; ++j) {
            float m2 = mask_CA[i] * mask_CA[j];
            pairs[j] = {h_D_row[j] + (1.0f - m2) * d_max, j};
        }
        std::stable_sort(pairs.begin(), pairs.end(),
                         [](const auto& a, const auto& b) { return a.first < b.first; });
        for (int k = 0; k < K; ++k) h_E_idx[static_cast<size_t>(i) * K + k] = pairs[k].second;
    }

    // Effective residue_index and chain labels matching TokenFeatures.forward
    std::vector<int32_t> h_eff_res(L);
    std::vector<int32_t> h_ch_lbl(L, 0);
    int32_t max_res = 0;
    for (int i = 0; i < L; ++i) max_res = std::max(max_res, input.residue_index[i]);
    int32_t span = max_res + 100 + 1;
    for (int i = 0; i < L; ++i) {
        if (!cfg_.use_multichain_encoding) {
            h_eff_res[i] = input.residue_index[i] + input.asym_id[i] * span;
            h_ch_lbl[i] = 0;
        } else {
            h_eff_res[i] = input.residue_index[i];
            h_ch_lbl[i] = input.asym_id[i];
        }
    }

    // Masked restype tokens for W_s (unconditioned positions get GAP = 31)
    std::vector<int32_t> h_tok(L);
    for (int i = 0; i < L; ++i) {
        h_tok[i] = (input.seq_cond_mask[i] > 0.5f) ? input.restype[i] : CALIBY_AF3_GAP_IDX;
    }

    std::vector<float> h_mask_2d(static_cast<size_t>(L) * K);
    std::vector<float> h_mask_J(static_cast<size_t>(L) * K_p);
    std::vector<int32_t> h_rev_edge(static_cast<size_t>(L) * K_p, -1);
    std::vector<float> h_mask_ji(static_cast<size_t>(L) * K_p, 0.0f);

    for (int i = 0; i < L; ++i) {
        for (int k = 0; k < K; ++k) {
            int j = h_E_idx[static_cast<size_t>(i) * K + k];
            h_mask_2d[static_cast<size_t>(i) * K + k] = input.token_exists_mask[i] * input.token_exists_mask[j];
        }
    }
    for (int i = 0; i < L; ++i) {
        for (int k = 0; k < K_p; ++k) {
            size_t e_p = static_cast<size_t>(i) * K_p + k;
            int j = h_E_idx[static_cast<size_t>(i) * K + k];
            float mij = h_mask_2d[static_cast<size_t>(i) * K + k];
            h_mask_J[e_p] = (j != i ? 1.0f : 0.0f) * mij;
            int found_kj = -1;
            for (int kj = 0; kj < K_p; ++kj) {
                if (h_E_idx[static_cast<size_t>(j) * K + kj] == i) {
                    found_kj = kj;
                    break;
                }
            }
            if (found_kj >= 0) {
                h_rev_edge[e_p] = j * K_p + found_kj;
                h_mask_ji[e_p] = mij * h_mask_2d[static_cast<size_t>(j) * K + found_kj];
            } else {
                h_rev_edge[e_p] = -1;
                h_mask_ji[e_p] = 0.0f;
            }
        }
    }

    // 2. Reserve scratch arenas
    int E_tot = L * K;
    int E_p = L * K_p;
    constexpr int kTileE = 1024;
    int tile_cap = std::min(E_tot, kTileE);

    size_t base_elems =
        static_cast<size_t>(L) * (42 + 3 + 4 + 2 * C) +
        static_cast<size_t>(E_tot) * (2 + 5 * C) +
        static_cast<size_t>(E_p) * 3;
    size_t tile_elems = static_cast<size_t>(tile_cap) * cfg_.edge_in;
    size_t dec_elems = static_cast<size_t>(E_tot) * (9 * C) + static_cast<size_t>(L) * (5 * C);
    size_t potts_elems =
        static_cast<size_t>(L) * (2 * S + CALIBY_POTTS_VOCAB) +
        static_cast<size_t>(E_p) * (3 * S * S + 484 + 3 * C);
    size_t peak_bytes = (base_elems + std::max({tile_elems, dec_elems, potts_elems})) * sizeof(float) + (4ULL << 20);
    scratch_.reserve(peak_bytes);

    if (!cfg_.exact_fp32) {
        size_t max_f16_elems = std::max({
            static_cast<size_t>(tile_cap) * cfg_.edge_in,
            static_cast<size_t>(E_tot) * (5 * C),
            static_cast<size_t>(L) * (4 * C),
        });
        f16_scratch_.reserve(max_f16_elems * sizeof(uint16_t) + 65536);
    }

    // 3. Allocate shared buffers and upload host inputs BEFORE starting GPU batch
    MetalArenaScope sc(scratch_);
    MetalSlice d_X14 = scratch_.alloc<float>(h_X14.size());
    MetalSlice d_Cb = scratch_.alloc<float>(h_Cb.size());
    MetalSlice d_E_idx = scratch_.alloc<int32_t>(E_tot);
    MetalSlice d_eff_res = scratch_.alloc<int32_t>(L);
    MetalSlice d_ch_lbl = scratch_.alloc<int32_t>(L);
    MetalSlice d_tok = scratch_.alloc<int32_t>(L);
    MetalSlice d_mask_i = scratch_.alloc<float>(L);
    MetalSlice d_mask_2d = scratch_.alloc<float>(E_tot);
    MetalSlice d_mask_J = scratch_.alloc<float>(E_p);
    MetalSlice d_rev_edge = scratch_.alloc<int32_t>(E_p);
    MetalSlice d_mask_ji = scratch_.alloc<float>(E_p);

    std::memcpy(d_X14.ptr<float>(), h_X14.data(), h_X14.size() * sizeof(float));
    if (cfg_.model_version >= 1) {
        std::memcpy(d_Cb.ptr<float>(), h_Cb.data(), h_Cb.size() * sizeof(float));
    }
    std::memcpy(d_E_idx.ptr<int32_t>(), h_E_idx.data(), E_tot * sizeof(int32_t));
    std::memcpy(d_eff_res.ptr<int32_t>(), h_eff_res.data(), L * sizeof(int32_t));
    std::memcpy(d_ch_lbl.ptr<int32_t>(), h_ch_lbl.data(), L * sizeof(int32_t));
    std::memcpy(d_tok.ptr<int32_t>(), h_tok.data(), L * sizeof(int32_t));
    std::memcpy(d_mask_i.ptr<float>(), input.token_exists_mask.data(), L * sizeof(float));
    std::memcpy(d_mask_2d.ptr<float>(), h_mask_2d.data(), E_tot * sizeof(float));
    std::memcpy(d_mask_J.ptr<float>(), h_mask_J.data(), E_p * sizeof(float));
    std::memcpy(d_rev_edge.ptr<int32_t>(), h_rev_edge.data(), E_p * sizeof(int32_t));
    std::memcpy(d_mask_ji.ptr<float>(), h_mask_ji.data(), E_p * sizeof(float));

    MetalSlice d_h_S = scratch_.alloc<float>(static_cast<size_t>(L) * C);
    MetalSlice d_h_V = scratch_.alloc<float>(static_cast<size_t>(L) * C);
    MetalSlice d_h_E = scratch_.alloc<float>(static_cast<size_t>(E_tot) * C);
    MetalSlice d_h_E_tmp = scratch_.alloc<float>(static_cast<size_t>(E_tot) * C);

    ctx_.begin_batch();

    // Embed sequence tokens -> h_S and initial h_V = h_S
    size_t tot_LC = static_cast<size_t>(L) * C;
    {
        CalibyEmbedSeqParams ep{L, C, cfg_.n_tokens};
        ctx_.dispatch_1d("caliby_embed_seq_kernel", tot_LC, 256,
                         {{d_tok, 0}, {W_s_w_, 1}, {d_h_S, 2}}, &ep, sizeof(ep), 3);
        ctx_.copy(d_h_V, d_h_S, tot_LC * sizeof(float));
    }

    // TokenFeatures tiled edge_embedding + norm_edges + W_e
    {
        MetalArenaScope sc_tile(scratch_);
        MetalSlice d_tile = scratch_.alloc<float>(static_cast<size_t>(tile_cap) * cfg_.edge_in);
        for (int e0 = 0; e0 < E_tot; e0 += kTileE) {
            int cnt = std::min(kTileE, E_tot - e0);
            CalibyEdgeTileParams tp{
                L, K, e0, cnt, cfg_.num_pos_emb, cfg_.num_rbf, cfg_.edge_in,
                cfg_.model_version, cfg_.ca_only ? 1 : 0,
            };
            ctx_.dispatch_grid("caliby_build_edge_tile_kernel",
                               static_cast<uint32_t>(cnt), 1, 1,
                               256, 1, 1,
                               {{d_X14, 0}, {d_Cb, 1}, {d_E_idx, 2}, {d_eff_res, 3},
                                {d_ch_lbl, 4}, {pos_lin_w_, 5}, {pos_lin_b_, 6}, {d_tile, 7}},
                               &tp, sizeof(tp), 8);
            MetalSlice dst_e = d_h_E_tmp.subslice(
                static_cast<size_t>(e0) * C * sizeof(float),
                static_cast<size_t>(cnt) * C * sizeof(float));
            linear_op(d_tile, edge_emb_, dst_e, cnt, C, cfg_.edge_in);
        }
    }
    layernorm_op(d_h_E_tmp, norm_edges_w_, norm_edges_b_, d_h_E_tmp, E_tot, C);
    linear_op(d_h_E_tmp, W_e_, d_h_E, E_tot, C, C);

    CalibyGraphDimsParams gd{L, K, C};

    // 4. Encoder layers
    {
        MetalArenaScope sc_enc(scratch_);
        MetalSlice d_h_EV = scratch_.alloc<float>(static_cast<size_t>(E_tot) * (3 * C));
        MetalSlice d_msg = scratch_.alloc<float>(static_cast<size_t>(E_tot) * C);
        MetalSlice d_msg2 = scratch_.alloc<float>(static_cast<size_t>(E_tot) * C);
        MetalSlice d_dh = scratch_.alloc<float>(static_cast<size_t>(L) * C);
        MetalSlice d_ff = scratch_.alloc<float>(static_cast<size_t>(L) * (4 * C));

        CalibySumMsgParams smp{L, K, C, 1, 1.0f / 30.0f};

        for (int l = 0; l < cfg_.n_layers; ++l) {
            const auto& enc = enc_layers_[l];
            ctx_.dispatch_grid("caliby_cat_enc_ev_kernel",
                               static_cast<uint32_t>(E_tot), 1, 1,
                               128, 1, 1,
                               {{d_h_V, 0}, {d_h_E, 1}, {d_E_idx, 2}, {d_h_EV, 3}},
                               &gd, sizeof(gd), 4);
            linear_op(d_h_EV, enc.W1, d_msg, E_tot, C, 3 * C, 2);   // fused bias + GELU
            linear_op(d_msg, enc.W2, d_msg2, E_tot, C, C, 2);       // fused bias + GELU
            linear_op(d_msg2, enc.W3, d_msg, E_tot, C, C, 0);

            ctx_.dispatch_grid("caliby_sum_messages_kernel",
                               static_cast<uint32_t>(L), 1, 1,
                               128, 1, 1,
                               {{d_msg, 0}, {d_mask_2d, 1}, {d_dh, 2}},
                               &smp, sizeof(smp), 3);
            residual_layernorm_op(d_h_V, d_dh, enc.norm1_w, enc.norm1_b, nullptr, d_h_V, L, C);

            // Position-wise FFN
            linear_op(d_h_V, enc.dense_in, d_ff, L, 4 * C, C, 2);
            linear_op(d_ff, enc.dense_out, d_dh, L, C, 4 * C, 0);
            residual_layernorm_op(d_h_V, d_dh, enc.norm2_w, enc.norm2_b, &d_mask_i, d_h_V, L, C);

            // Edge update
            if (enc.has_edge_update) {
                ctx_.dispatch_grid("caliby_cat_enc_ev_kernel",
                                   static_cast<uint32_t>(E_tot), 1, 1,
                                   128, 1, 1,
                                   {{d_h_V, 0}, {d_h_E, 1}, {d_E_idx, 2}, {d_h_EV, 3}},
                                   &gd, sizeof(gd), 4);
                linear_op(d_h_EV, enc.W11, d_msg, E_tot, C, 3 * C, 2);
                linear_op(d_msg, enc.W12, d_msg2, E_tot, C, C, 2);
                linear_op(d_msg2, enc.W13, d_msg, E_tot, C, C, 0);
                residual_layernorm_op(d_h_E, d_msg, enc.norm3_w, enc.norm3_b, nullptr, d_h_E, E_tot, C);
            }
        }
    }

    // 5. Decoder layers (edge_dim = 3*C = 384)
    MetalSlice d_h_ESV = scratch_.alloc<float>(static_cast<size_t>(E_tot) * (3 * C));
    ctx_.dispatch_grid("caliby_build_h_esv_kernel",
                       static_cast<uint32_t>(E_tot), 1, 1,
                       128, 1, 1,
                       {{d_h_E, 0}, {d_h_S, 1}, {d_h_V, 2}, {d_E_idx, 3}, {d_h_ESV, 4}},
                       &gd, sizeof(gd), 5);
    {
        MetalArenaScope sc_dec(scratch_);
        MetalSlice d_h_EV = scratch_.alloc<float>(static_cast<size_t>(E_tot) * (5 * C));
        MetalSlice d_msg = scratch_.alloc<float>(static_cast<size_t>(E_tot) * (3 * C));
        MetalSlice d_msg2 = scratch_.alloc<float>(static_cast<size_t>(E_tot) * C);
        MetalSlice d_dh = scratch_.alloc<float>(static_cast<size_t>(L) * C);
        MetalSlice d_ff = scratch_.alloc<float>(static_cast<size_t>(L) * (4 * C));

        CalibySumMsgParams smp_nomask{L, K, C, 0, 1.0f / 30.0f};
        MetalSlice empty_mask{};

        for (int l = 0; l < cfg_.n_layers; ++l) {
            const auto& dec = dec_layers_[l];
            ctx_.dispatch_grid("caliby_cat_dec_node_kernel",
                               static_cast<uint32_t>(E_tot), 1, 1,
                               256, 1, 1,
                               {{d_h_V, 0}, {d_h_ESV, 1}, {d_h_EV, 2}},
                               &gd, sizeof(gd), 3);
            linear_op(d_h_EV, dec.W1, d_msg, E_tot, C, 4 * C, 2);
            linear_op(d_msg, dec.W2, d_msg2, E_tot, C, C, 2);
            linear_op(d_msg2, dec.W3, d_msg, E_tot, C, C, 0);

            ctx_.dispatch_grid("caliby_sum_messages_kernel",
                               static_cast<uint32_t>(L), 1, 1,
                               128, 1, 1,
                               {{d_msg, 0}, {empty_mask, 1}, {d_dh, 2}},
                               &smp_nomask, sizeof(smp_nomask), 3);
            residual_layernorm_op(d_h_V, d_dh, dec.norm1_w, dec.norm1_b, nullptr, d_h_V, L, C);

            // Position-wise FFN
            linear_op(d_h_V, dec.dense_in, d_ff, L, 4 * C, C, 2);
            linear_op(d_ff, dec.dense_out, d_dh, L, C, 4 * C, 0);
            residual_layernorm_op(d_h_V, d_dh, dec.norm2_w, dec.norm2_b, &d_mask_i, d_h_V, L, C);

            // Edge update on h_ESV [L, K, 3*C]
            if (dec.has_edge_update) {
                ctx_.dispatch_grid("caliby_cat_dec_edge_kernel",
                                   static_cast<uint32_t>(E_tot), 1, 1,
                                   256, 1, 1,
                                   {{d_h_V, 0}, {d_h_ESV, 1}, {d_E_idx, 2}, {d_h_EV, 3}},
                                   &gd, sizeof(gd), 4);
                linear_op(d_h_EV, dec.W11, d_msg, E_tot, C, 5 * C, 2);
                linear_op(d_msg, dec.W12, d_msg2, E_tot, C, C, 2);
                linear_op(d_msg2, dec.W13, d_msg, E_tot, 3 * C, C, 0);
                residual_layernorm_op(d_h_ESV, d_msg, dec.norm3_w, dec.norm3_b, nullptr, d_h_ESV, E_tot, 3 * C);
            }
        }
    }

    // 6. GraphPotts head
    MetalSlice d_h_full = scratch_.alloc<float>(static_cast<size_t>(L) * S);
    MetalSlice d_J_full = scratch_.alloc<float>(static_cast<size_t>(E_p) * S * S);
    MetalSlice d_h_potts = scratch_.alloc<float>(static_cast<size_t>(L) * CALIBY_POTTS_VOCAB);
    MetalSlice d_J_potts = scratch_.alloc<float>(static_cast<size_t>(E_p) * CALIBY_POTTS_VOCAB * CALIBY_POTTS_VOCAB);

    MetalSlice d_h_ESV_p = d_h_ESV;
    if (K_p < K) {
        d_h_ESV_p = scratch_.alloc<float>(static_cast<size_t>(E_p) * (3 * C));
        size_t row_bytes = static_cast<size_t>(K_p) * (3 * C) * sizeof(float);
        for (int i = 0; i < L; ++i) {
            MetalSlice dst_r = d_h_ESV_p.subslice(static_cast<size_t>(i) * row_bytes, row_bytes);
            MetalSlice src_r = d_h_ESV.subslice(static_cast<size_t>(i) * K * (3 * C) * sizeof(float), row_bytes);
            ctx_.copy(dst_r, src_r, row_bytes);
        }
    }

    linear_op(d_h_V, potts_W_h_, d_h_full, L, S, C);
    {
        CalibyScaleRowsParams sp{L, S, potts_scale_};
        ctx_.dispatch_1d("caliby_scale_rows_kernel", static_cast<size_t>(L) * S, 256,
                         {{d_h_full, 0}, {d_mask_i, 1}}, &sp, sizeof(sp), 2);
    }

    if (cfg_.potts_param_type == 1) {  // "factor"
        MetalArenaScope sc_p(scratch_);
        MetalSlice d_Jl = scratch_.alloc<float>(static_cast<size_t>(E_p) * S * S);
        MetalSlice d_Jr = scratch_.alloc<float>(static_cast<size_t>(E_p) * S * S);
        linear_op(d_h_ESV_p, potts_W_Jl_, d_Jl, E_p, S * S, 3 * C);
        linear_op(d_h_ESV_p, potts_W_Jr_, d_Jr, E_p, S * S, 3 * C);
        CalibyScaleRowsParams spJ{E_p, S * S, potts_scale_};
        size_t tot_J = static_cast<size_t>(E_p) * S * S;
        ctx_.dispatch_1d("caliby_scale_rows_kernel", tot_J, 256, {{d_Jl, 0}, {d_mask_J, 1}}, &spJ, sizeof(spJ), 2);
        ctx_.dispatch_1d("caliby_scale_rows_kernel", tot_J, 256, {{d_Jr, 0}, {d_mask_J, 1}}, &spJ, sizeof(spJ), 2);

        if (S <= 32) {
            CalibyMatmulS32Params mp{E_p, S};
            ctx_.dispatch_grid("caliby_batched_matmul_s32_kernel",
                               static_cast<uint32_t>(E_p), 1, 1,
                               256, 1, 1,
                               {{d_Jl, 0}, {d_Jr, 1}, {d_J_full, 2}}, &mp, sizeof(mp), 3);
        } else {
            ctx_.gemm_batched(E_p, false, false, S, S, S,
                              d_Jl, static_cast<size_t>(S) * S,
                              d_Jr, static_cast<size_t>(S) * S,
                              d_J_full, static_cast<size_t>(S) * S,
                              1.0f, 0.0f, false);
        }

        // Zero-sum gauge
        CalibyZeroSumParams zsh{L, S};
        ctx_.dispatch_grid("caliby_zero_sum_h_kernel",
                           static_cast<uint32_t>(L), 1, 1,
                           32, 1, 1,
                           {{d_h_full, 0}}, &zsh, sizeof(zsh), 1);
        CalibyZeroSumParams zsJ{E_p, S};
        ctx_.dispatch_grid("caliby_zero_sum_J_kernel",
                           static_cast<uint32_t>(E_p), 1, 1,
                           128, 1, 1,
                           {{d_J_full, 0}}, &zsJ, sizeof(zsJ), 1);
    } else if (cfg_.potts_param_type == 0) {  // "linear"
        linear_op(d_h_ESV_p, potts_W_J_, d_J_full, E_p, S * S, 3 * C);
        CalibyScaleRowsParams spJ{E_p, S * S, potts_scale_};
        ctx_.dispatch_1d("caliby_scale_rows_kernel", static_cast<size_t>(E_p) * S * S, 256,
                         {{d_J_full, 0}, {d_mask_J, 1}}, &spJ, sizeof(spJ), 2);
    } else {
        ctx_.commit_and_wait();
        throw std::runtime_error("Unsupported Caliby Potts parameterization id: " + std::to_string(cfg_.potts_param_type));
    }

    // Symmetrize J + slice 32 -> 22
    {
        CalibySliceHParams shp{L};
        ctx_.dispatch_grid("caliby_slice_h_kernel",
                           static_cast<uint32_t>(L), 1, 1,
                           32, 1, 1,
                           {{d_h_full, 0}, {d_h_potts, 1}}, &shp, sizeof(shp), 2);
        CalibySymSliceJParams sjp{E_p, cfg_.symmetric_J ? 1 : 0};
        ctx_.dispatch_grid("caliby_symmetrize_and_slice_J_kernel",
                           static_cast<uint32_t>(E_p), 1, 1,
                           256, 1, 1,
                           {{d_J_full, 0}, {d_rev_edge, 1}, {d_mask_ji, 2}, {d_J_potts, 3}},
                           &sjp, sizeof(sjp), 4);
    }

    // Optional W_out(h_V) logits
    MetalSlice d_logits{};
    if (cfg_.has_W_out && W_out_.w.valid()) {
        d_logits = scratch_.alloc<float>(static_cast<size_t>(L) * S);
        linear_op(d_h_V, W_out_, d_logits, L, S, C);
    }

    ctx_.commit_and_wait();

    // Copy outputs from shared unified memory
    out_potts.L = L;
    out_potts.K = K_p;
    out_potts.h.resize(static_cast<size_t>(L) * CALIBY_POTTS_VOCAB);
    out_potts.J.resize(static_cast<size_t>(E_p) * CALIBY_POTTS_VOCAB * CALIBY_POTTS_VOCAB);
    out_potts.edge_idx.resize(E_p);
    out_potts.mask_i = input.token_exists_mask;
    out_potts.mask_ij.resize(E_p);
    for (int i = 0; i < L; ++i) {
        for (int k = 0; k < K_p; ++k) {
            out_potts.edge_idx[static_cast<size_t>(i) * K_p + k] = h_E_idx[static_cast<size_t>(i) * K + k];
            out_potts.mask_ij[static_cast<size_t>(i) * K_p + k] = h_mask_2d[static_cast<size_t>(i) * K + k];
        }
    }

    std::memcpy(out_potts.h.data(), d_h_potts.ptr<float>(), out_potts.h.size() * sizeof(float));
    std::memcpy(out_potts.J.data(), d_J_potts.ptr<float>(), out_potts.J.size() * sizeof(float));
    if (d_logits.valid()) {
        out_potts.logits.resize(static_cast<size_t>(L) * S);
        std::memcpy(out_potts.logits.data(), d_logits.ptr<float>(), out_potts.logits.size() * sizeof(float));
    }

    if (cfg_.scale_beta && potts_beta_ != 1.0f) {
        for (auto& v : out_potts.h) v *= potts_beta_;
        for (auto& v : out_potts.J) v *= potts_beta_;
    }
}

void CalibyEngine::predict_potts_ensemble(const std::vector<CalibyStructureInput>& inputs,
                                          CalibyPottsParams& out_potts) {
    if (inputs.empty()) throw std::runtime_error("predict_potts_ensemble requires >= 1 structure");
    if (inputs.size() == 1) {
        predict_potts(inputs[0], out_potts);
        return;
    }
    int M = static_cast<int>(inputs.size());
    int L = inputs[0].L;
    for (int m = 1; m < M; ++m) {
        if (inputs[m].L != L) {
            throw std::runtime_error("All ensemble conformers must have identical residue length L");
        }
    }

    out_potts.L = L;
    out_potts.K = L;
    out_potts.h.assign(static_cast<size_t>(L) * 22, 0.0f);
    out_potts.J.assign(static_cast<size_t>(L) * L * 484, 0.0f);
    out_potts.edge_idx.resize(static_cast<size_t>(L) * L);
    out_potts.mask_i.assign(L, 1.0f);
    out_potts.mask_ij.assign(static_cast<size_t>(L) * L, 0.0f);
    for (int i = 0; i < L; ++i) {
        for (int j = 0; j < L; ++j) out_potts.edge_idx[static_cast<size_t>(i) * L + j] = j;
    }

    std::vector<int> node_counts(L, 0);
    std::vector<int> edge_counts(static_cast<size_t>(L) * L, 0);
    CalibyPottsParams single;
    for (int m = 0; m < M; ++m) {
        predict_potts(inputs[m], single);
        for (int i = 0; i < L; ++i) {
            if (single.mask_i[i] > 0.5f) ++node_counts[i];
            for (int a = 0; a < 22; ++a) {
                out_potts.h[static_cast<size_t>(i) * 22 + a] += single.h[static_cast<size_t>(i) * 22 + a];
            }
            for (int k = 0; k < single.K; ++k) {
                int j = single.edge_idx[static_cast<size_t>(i) * single.K + k];
                if (single.mask_ij[static_cast<size_t>(i) * single.K + k] > 0.5f) {
                    ++edge_counts[static_cast<size_t>(i) * L + j];
                }
                const float* src_J = single.J.data() + (static_cast<size_t>(i) * single.K + k) * 484;
                float* dst_J = out_potts.J.data() + (static_cast<size_t>(i) * L + j) * 484;
                for (int ab = 0; ab < 484; ++ab) dst_J[ab] += src_J[ab];
            }
        }
    }

    float inv_M = 1.0f / static_cast<float>(M);
    for (auto& v : out_potts.h) v *= inv_M;
    for (auto& v : out_potts.J) v *= inv_M;
    for (int i = 0; i < L; ++i) out_potts.mask_i[i] = (node_counts[i] == M) ? 1.0f : 0.0f;
    for (int i = 0; i < L; ++i) {
        for (int j = 0; j < L; ++j) {
            size_t idx = static_cast<size_t>(i) * L + j;
            out_potts.mask_ij[idx] = (edge_counts[idx] > 0 && out_potts.mask_i[i] > 0.5f && out_potts.mask_i[j] > 0.5f) ? 1.0f : 0.0f;
        }
    }
}

void CalibyEngine::score_sequence(const CalibyPottsParams& potts,
                                  const int32_t* seq_potts,
                                  double& total_energy,
                                  double& mean_ll,
                                  std::vector<float>* U_i_out) {
    int L = potts.L;
    int K = potts.K;
    std::vector<float> U_i(static_cast<size_t>(L) * 22, 0.0f);
    double sum_U = 0.0;
    double sum_ll = 0.0;
    int valid_cnt = 0;

    for (int i = 0; i < L; ++i) {
        float mi = potts.mask_i[i];
        for (int a = 0; a < 22; ++a) {
            double acc = static_cast<double>(mi * potts.h[static_cast<size_t>(i) * 22 + a]);
            for (int k = 0; k < K; ++k) {
                size_t e = static_cast<size_t>(i) * K + k;
                float mij = potts.mask_ij[e];
                if (mij > 0.0f) {
                    int j = potts.edge_idx[e];
                    int sj = seq_potts[j];
                    acc += static_cast<double>(mij * potts.J[(e * 22 + a) * 22 + sj]);
                }
            }
            U_i[static_cast<size_t>(i) * 22 + a] = static_cast<float>(acc);
        }
        if (mi > 0.0f) {
            int si = seq_potts[i];
            float h_si = mi * potts.h[static_cast<size_t>(i) * 22 + si];
            float u_si = U_i[static_cast<size_t>(i) * 22 + si];
            float j_si = u_si - h_si;
            sum_U += static_cast<double>(u_si - 0.5f * j_si);

            float mx = -U_i[static_cast<size_t>(i) * 22 + 0];
            for (int a = 1; a < 22; ++a) {
                float v = -U_i[static_cast<size_t>(i) * 22 + a];
                if (v > mx) mx = v;
            }
            double se = 0.0;
            for (int a = 0; a < 22; ++a) {
                se += std::exp(static_cast<double>(-U_i[static_cast<size_t>(i) * 22 + a] - mx));
            }
            sum_ll += static_cast<double>(-u_si - mx) - std::log(se);
            ++valid_cnt;
        }
    }
    total_energy = sum_U;
    mean_ll = (valid_cnt > 0) ? (sum_ll / valid_cnt) : 0.0;
    if (U_i_out) *U_i_out = std::move(U_i);
}

void CalibyEngine::sample_potts_dlmc(const CalibyPottsParams& potts,
                                     int B,
                                     const int32_t* init_seq_potts,
                                     const float* design_mask,
                                     const int32_t* asym_id,
                                     const CalibySampleOptions& opts,
                                     int32_t* sampled_seq_out,
                                     double* sampled_energy_out,
                                     double* sampled_ll_out) {
    if (B <= 0 || B > 512) {
        throw std::runtime_error("CalibyEngine::sample_potts_dlmc: B must be in [1, 512]");
    }
    int L = potts.L;
    int K = potts.K;

    // 1. Apply sampling mask and banned tokens to h
    std::vector<float> h_masked = potts.h;
    float h_max = -1e30f;
    for (float v : h_masked) if (v > h_max) h_max = v;
    float h_num_zero = h_max + 1e3f * std::max(1.0f, opts.temperature);

    std::vector<uint8_t> h_mut(L, 0);
    std::vector<int32_t> h_S_init(static_cast<size_t>(B) * L, 0);
    std::mt19937 rng(opts.seed);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);

    for (int i = 0; i < L; ++i) {
        bool free_pos = (design_mask == nullptr) || (design_mask[i] > 0.5f);
        int allowed_cnt = 0;
        int single_aa = init_seq_potts[i];
        bool allowed[22];
        for (int a = 0; a < 22; ++a) {
            if (a >= 20 || opts.omit_tokens[a] > 0.5f) {
                allowed[a] = false;
            } else if (free_pos) {
                allowed[a] = true;
            } else {
                allowed[a] = (a == init_seq_potts[i]);
            }
            if (allowed[a]) {
                ++allowed_cnt;
                single_aa = a;
            }
        }
        if (allowed_cnt == 0) {
            int orig = std::clamp(init_seq_potts[i], 0, 21);
            allowed[orig] = true;
            allowed_cnt = 1;
            single_aa = orig;
        }
        h_mut[i] = (allowed_cnt > 1 && potts.mask_i[i] > 0.5f) ? 1 : 0;

        for (int a = 0; a < 22; ++a) {
            if (!allowed[a]) h_masked[static_cast<size_t>(i) * 22 + a] = h_num_zero;
        }

        for (int b = 0; b < B; ++b) {
            if (!h_mut[i]) {
                h_S_init[static_cast<size_t>(b) * L + i] = single_aa;
            } else if (opts.greedy) {
                int best = 0;
                float best_l = -1e30f;
                for (int a = 0; a < 22; ++a) {
                    if (!allowed[a]) continue;
                    float lv = -potts.h[static_cast<size_t>(i) * 22 + a];
                    if (lv > best_l) { best_l = lv; best = a; }
                }
                h_S_init[static_cast<size_t>(b) * L + i] = best;
            } else {
                float mx = -1e30f;
                for (int a = 0; a < 22; ++a) {
                    if (allowed[a]) mx = std::max(mx, -potts.h[static_cast<size_t>(i) * 22 + a]);
                }
                double probs[22];
                double psum = 0.0;
                for (int a = 0; a < 22; ++a) {
                    probs[a] = allowed[a] ? std::exp(static_cast<double>(-potts.h[static_cast<size_t>(i) * 22 + a] - mx)) : 0.0;
                    psum += probs[a];
                }
                double u = static_cast<double>(ud(rng)) * psum;
                double cdf = 0.0;
                int chosen = single_aa;
                for (int a = 0; a < 22; ++a) {
                    if (!allowed[a]) continue;
                    chosen = a;
                    cdf += probs[a];
                    if (cdf >= u) break;
                }
                h_S_init[static_cast<size_t>(b) * L + i] = chosen;
            }
        }
    }

    // Chain IDs for LCP complexity penalty (renumbered >= 1, 0 where masked)
    std::vector<int32_t> h_C_chain(L, 1);
    int32_t min_asym = 0;
    if (asym_id) {
        min_asym = asym_id[0];
        for (int i = 1; i < L; ++i) min_asym = std::min(min_asym, asym_id[i]);
    }
    for (int i = 0; i < L; ++i) {
        int32_t cid = asym_id ? (asym_id[i] - min_asym + 1) : 1;
        h_C_chain[i] = (potts.mask_i[i] > 0.5f) ? cid : 0;
    }

    // 2. Reserve scratch and upload Potts tensors
    int BL = B * L;
    size_t peak_bytes =
        (h_masked.size() + potts.h.size() + potts.J.size() +
         potts.edge_idx.size() + potts.mask_ij.size() +
         static_cast<size_t>(L) * 3 +
         static_cast<size_t>(BL) * (2 + 44)) * sizeof(float) + (2ULL << 20);
    scratch_.reserve(peak_bytes);

    MetalArenaScope sc(scratch_);
    MetalSlice d_h = scratch_.alloc<float>(h_masked.size());
    MetalSlice d_h_orig = scratch_.alloc<float>(potts.h.size());
    MetalSlice d_J = scratch_.alloc<float>(potts.J.size());
    MetalSlice d_E_idx = scratch_.alloc<int32_t>(potts.edge_idx.size());
    MetalSlice d_mask_i = scratch_.alloc<float>(L);
    MetalSlice d_mask_ij = scratch_.alloc<float>(potts.mask_ij.size());
    MetalSlice d_mut = scratch_.alloc<uint8_t>(L);
    MetalSlice d_C_chain = scratch_.alloc<int32_t>(L);
    MetalSlice d_S = scratch_.alloc<int32_t>(static_cast<size_t>(BL));
    MetalSlice d_U_i = scratch_.alloc<float>(static_cast<size_t>(BL) * 22);
    MetalSlice d_N_counts = scratch_.alloc<float>(static_cast<size_t>(BL) * 22);
    MetalSlice d_cov_mask = scratch_.alloc<uint8_t>(static_cast<size_t>(BL));

    std::memcpy(d_h.ptr<float>(), h_masked.data(), h_masked.size() * sizeof(float));
    std::memcpy(d_h_orig.ptr<float>(), potts.h.data(), potts.h.size() * sizeof(float));
    std::memcpy(d_J.ptr<float>(), potts.J.data(), potts.J.size() * sizeof(float));
    std::memcpy(d_E_idx.ptr<int32_t>(), potts.edge_idx.data(), potts.edge_idx.size() * sizeof(int32_t));
    std::memcpy(d_mask_i.ptr<float>(), potts.mask_i.data(), L * sizeof(float));
    std::memcpy(d_mask_ij.ptr<float>(), potts.mask_ij.data(), potts.mask_ij.size() * sizeof(float));
    std::memcpy(d_mut.ptr<uint8_t>(), h_mut.data(), L * sizeof(uint8_t));
    std::memcpy(d_C_chain.ptr<int32_t>(), h_C_chain.data(), L * sizeof(int32_t));
    std::memcpy(d_S.ptr<int32_t>(), h_S_init.data(), h_S_init.size() * sizeof(int32_t));

    int num_sweeps = std::max(1, opts.num_sweeps);
    int n_anneal = static_cast<int>(opts.annealing_fraction * num_sweeps);
    int w_eff = std::min(opts.lcp_window, L);
    int min_N = static_cast<int>(0.9f * static_cast<float>(w_eff));
    float exp_ent_min = std::exp(opts.lcp_entropy_min);

    PottsEnergyParams pep{B, L, K};
    LcpCountsParams lcp_c{B, L, w_eff, min_N};
    LcpGradParams lcp_g{B, L, w_eff, exp_ent_min};

    ctx_.begin_batch();

    for (int step = 0; step < num_sweeps; ++step) {
        float T_i;
        if (n_anneal > 1 && step < n_anneal) {
            float frac = static_cast<float>(step) / static_cast<float>(n_anneal - 1);
            T_i = opts.temperature_init + frac * (opts.temperature - opts.temperature_init);
        } else {
            T_i = opts.temperature;
        }
        float inv_T = 1.0f / std::max(T_i, 1e-6f);

        ctx_.dispatch_grid("caliby_potts_local_energy_kernel",
                           static_cast<uint32_t>(BL), 1, 1,
                           32, 1, 1,
                           {{d_S, 0}, {d_h, 1}, {d_J, 2}, {d_E_idx, 3},
                            {d_mask_i, 4}, {d_mask_ij, 5}, {d_U_i, 6}},
                           &pep, sizeof(pep), 7);

        if (opts.use_lcp_penalty && L >= 2) {
            ctx_.dispatch_1d("caliby_lcp_counts_kernel", static_cast<size_t>(BL), 64,
                             {{d_S, 0}, {d_C_chain, 1}, {d_N_counts, 2}, {d_cov_mask, 3}},
                             &lcp_c, sizeof(lcp_c), 4);
            ctx_.dispatch_grid("caliby_lcp_add_grad_kernel",
                               static_cast<uint32_t>(BL), 1, 1,
                               32, 1, 1,
                               {{d_S, 0}, {d_C_chain, 1}, {d_N_counts, 2},
                                {d_cov_mask, 3}, {d_U_i, 4}},
                               &lcp_g, sizeof(lcp_g), 5);
        }

        DlmcStepParams dsp{
            B, L, inv_T, opts.dlmc_dt, opts.greedy ? 1 : 0,
            static_cast<uint32_t>(opts.seed), static_cast<uint32_t>(step),
        };
        ctx_.dispatch_1d("caliby_potts_dlmc_step_kernel", static_cast<size_t>(BL), 256,
                         {{d_S, 0}, {d_U_i, 1}, {d_mut, 2}},
                         &dsp, sizeof(dsp), 3);
    }

    // Final exact energy & pseudolikelihood under unmasked h_orig
    ctx_.dispatch_grid("caliby_potts_local_energy_kernel",
                       static_cast<uint32_t>(BL), 1, 1,
                       32, 1, 1,
                       {{d_S, 0}, {d_h_orig, 1}, {d_J, 2}, {d_E_idx, 3},
                        {d_mask_i, 4}, {d_mask_ij, 5}, {d_U_i, 6}},
                       &pep, sizeof(pep), 7);

    ctx_.commit_and_wait();

    const int32_t* S_res = d_S.ptr<int32_t>();
    const float* U_res = d_U_i.ptr<float>();
    std::memcpy(sampled_seq_out, S_res, static_cast<size_t>(BL) * sizeof(int32_t));

    // Exact double-precision final energy and mean log-pseudolikelihood on CPU (unified memory)
    for (int b = 0; b < B; ++b) {
        double sum_U = 0.0;
        double sum_ll = 0.0;
        int valid_cnt = 0;
        for (int i = 0; i < L; ++i) {
            if (potts.mask_i[i] <= 0.0f) continue;
            int si = S_res[static_cast<size_t>(b) * L + i];
            const float* ui = U_res + (static_cast<size_t>(b) * L + i) * 22;
            float h_si = potts.mask_i[i] * potts.h[static_cast<size_t>(i) * 22 + si];
            float u_si = ui[si];
            float j_si = u_si - h_si;
            sum_U += static_cast<double>(u_si - 0.5f * j_si);

            float mx = -ui[0];
            for (int a = 1; a < 22; ++a) if (-ui[a] > mx) mx = -ui[a];
            double se = 0.0;
            for (int a = 0; a < 22; ++a) se += std::exp(static_cast<double>(-ui[a] - mx));
            sum_ll += static_cast<double>(-u_si - mx) - std::log(se);
            ++valid_cnt;
        }
        if (sampled_energy_out) sampled_energy_out[b] = sum_U;
        if (sampled_ll_out) sampled_ll_out[b] = (valid_cnt > 0) ? (sum_ll / valid_cnt) : 0.0;
    }
}

}  // namespace invfold
}  // namespace vprot
