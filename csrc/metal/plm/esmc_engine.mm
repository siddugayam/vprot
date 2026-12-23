#include "esmc_engine.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace vprot {
namespace metal {
extern const char* PLM_METAL_MSL;
}  // namespace metal
}  // namespace vprot

namespace vprot {
namespace plm {

namespace {

// Host utility: compute log-softmax of logits row [V] in float64 for exact scoring
inline double log_softmax_at(const float* logits, int V, int target_id) {
    float max_v = logits[0];
    for (int i = 1; i < V; ++i) {
        if (logits[i] > max_v) max_v = logits[i];
    }
    double sum_exp = 0.0;
    for (int i = 0; i < V; ++i) {
        sum_exp += std::exp(static_cast<double>(logits[i] - max_v));
    }
    double lse = static_cast<double>(max_v) + std::log(sum_exp);
    return static_cast<double>(logits[target_id]) - lse;
}

struct EmbedParams {
    uint32_t T;
    uint32_t D;
    uint32_t vocab_size;
};

struct PlmLayerNormParams {
    uint32_t rows;
    uint32_t D;
    uint32_t ldx;
    uint32_t ldy;
    uint32_t x_col_off;
    float eps;
    int32_t has_gamma;
    int32_t has_beta;
};

struct RopeNeoxParams {
    uint32_t T;
    uint32_t num_heads;
    uint32_t head_dim;
    uint32_t row_stride;
    uint32_t col_off;
    int32_t pos_offset;
    float rope_base;
};

struct PlmBiasParams {
    uint32_t rows;
    uint32_t cols;
    int32_t has_bias;
};

struct PlmSmallLinearParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    int32_t has_bias;
    float alpha;
    float beta;
};

struct TransposeHeadParams {
    uint32_t T;
    uint32_t num_heads;
    uint32_t head_dim;
    uint32_t row_stride;
    uint32_t col_off;
};

struct AttnSoftmaxParams {
    uint32_t T_q;
    uint32_t T_k;
    uint32_t total_rows;
    int32_t pos_offset;
    int32_t has_seq_ids;
    float scale;
};

struct FlashAttnParams {
    uint32_t T_q;
    uint32_t T_k;
    uint32_t num_heads;
    uint32_t head_dim;
    uint32_t q_row_stride;
    uint32_t k_row_stride;
    uint32_t v_row_stride;
    uint32_t o_row_stride;
    uint32_t q_col_off;
    uint32_t k_col_off;
    uint32_t v_col_off;
    int32_t pos_offset;
    int32_t has_seq_ids;
    float scale;
};

void dispatch_layernorm(metal::MetalContext& ctx,
                        const metal::MetalSlice& x,
                        const metal::MetalSlice& gamma,
                        const metal::MetalSlice& beta,
                        const metal::MetalSlice& y,
                        int rows, int D, int ldx, int ldy, int x_col_off,
                        float eps, bool out_f16) {
    if (rows <= 0 || D <= 0) return;
    PlmLayerNormParams p{
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(D),
        static_cast<uint32_t>(ldx > 0 ? ldx : D),
        static_cast<uint32_t>(ldy > 0 ? ldy : D),
        static_cast<uint32_t>(x_col_off),
        eps,
        gamma.valid() ? 1 : 0,
        beta.valid() ? 1 : 0,
    };
    uint32_t threads = 256;
    if (D <= 128) threads = 128;
    else if (D >= 2048) threads = 512;
    ctx.dispatch_grid(out_f16 ? "plm_layernorm_strided_f16" : "plm_layernorm_strided_f32",
                      static_cast<uint32_t>(rows), 1, 1,
                      threads, 1, 1,
                      {{x, 0}, {gamma, 1}, {beta, 2}, {y, 3}},
                      &p, sizeof(p), 4);
}

void dispatch_add_bias(metal::MetalContext& ctx,
                       const metal::MetalSlice& y,
                       const metal::MetalSlice& bias,
                       int rows, int cols) {
    if (!bias.valid() || rows <= 0 || cols <= 0) return;
    PlmBiasParams p{static_cast<uint32_t>(rows), static_cast<uint32_t>(cols), 1};
    ctx.dispatch_1d("plm_add_bias_f32",
                    static_cast<size_t>(rows) * static_cast<size_t>(cols), 256,
                    {{y, 0}, {bias, 1}}, &p, sizeof(p), 2);
}

void dispatch_small_linear_f16w(metal::MetalContext& ctx,
                                const metal::MetalSlice& A_f32,
                                const metal::MetalSlice& W_f16,
                                const metal::MetalSlice& bias,
                                const metal::MetalSlice& Y_f32,
                                int M, int N, int K,
                                float alpha, float beta) {
    PlmSmallLinearParams p{
        static_cast<uint32_t>(M),
        static_cast<uint32_t>(N),
        static_cast<uint32_t>(K),
        bias.valid() ? 1 : 0,
        alpha,
        beta,
    };
    uint32_t gx = static_cast<uint32_t>((N + 3) / 4);
    ctx.dispatch_grid("plm_linear_small_m_f16w",
                      gx, static_cast<uint32_t>(M), 1,
                      128, 1, 1,
                      {{A_f32, 0}, {W_f16, 1}, {bias, 2}, {Y_f32, 3}},
                      &p, sizeof(p), 4);
}

void dispatch_flash_attn_bidir(metal::MetalContext& ctx,
                               const metal::MetalSlice& Q,
                               const metal::MetalSlice& K,
                               const metal::MetalSlice& V,
                               const metal::MetalSlice& seq_ids,
                               const metal::MetalSlice& O,
                               int T, int H, int D_h,
                               int q_stride, int k_stride, int v_stride, int o_stride,
                               int q_off, int k_off, int v_off,
                               float scale, bool out_f16) {
    FlashAttnParams p{
        static_cast<uint32_t>(T),
        static_cast<uint32_t>(T),
        static_cast<uint32_t>(H),
        static_cast<uint32_t>(D_h),
        static_cast<uint32_t>(q_stride),
        static_cast<uint32_t>(k_stride),
        static_cast<uint32_t>(v_stride),
        static_cast<uint32_t>(o_stride),
        static_cast<uint32_t>(q_off),
        static_cast<uint32_t>(k_off),
        static_cast<uint32_t>(v_off),
        0,
        seq_ids.valid() ? 1 : 0,
        scale,
    };
    const char* kname = nullptr;
    int BK = 32;
    if (D_h <= 64) {
        BK = 32;
        kname = out_f16 ? "plm_flash_bidir_d64_f16" : "plm_flash_bidir_d64_f32";
    } else if (D_h <= 128) {
        BK = 16;
        kname = out_f16 ? "plm_flash_bidir_d128_f16" : "plm_flash_bidir_d128_f32";
    } else if (D_h <= 256) {
        BK = 8;
        kname = out_f16 ? "plm_flash_bidir_d256_f16" : "plm_flash_bidir_d256_f32";
    } else {
        throw std::runtime_error("plm_flash_attn supports head_dim <= 256");
    }
    size_t smem = 2ULL * static_cast<size_t>(BK) * static_cast<size_t>(D_h) * sizeof(float);
    uint32_t gx = static_cast<uint32_t>((T + 3) / 4);
    ctx.dispatch_grid(kname, gx, static_cast<uint32_t>(H), 1,
                      128, 1, 1,
                      {{Q, 0}, {K, 1}, {V, 2}, {seq_ids, 3}, {O, 4}},
                      &p, sizeof(p), 5, smem);
}

}  // namespace

// ============================================================================
// EsmcTokenizer
// ============================================================================

int32_t EsmcTokenizer::char_to_id(char c) {
    switch (static_cast<char>(std::toupper(static_cast<unsigned char>(c)))) {
        case 'L': return 4;
        case 'A': return 5;
        case 'G': return 6;
        case 'V': return 7;
        case 'S': return 8;
        case 'E': return 9;
        case 'R': return 10;
        case 'T': return 11;
        case 'I': return 12;
        case 'D': return 13;
        case 'P': return 14;
        case 'K': return 15;
        case 'Q': return 16;
        case 'N': return 17;
        case 'F': return 18;
        case 'Y': return 19;
        case 'M': return 20;
        case 'H': return 21;
        case 'W': return 22;
        case 'C': return 23;
        case 'X': return 24;
        case 'B': return 25;
        case 'U': return 26;
        case 'Z': return 27;
        case 'O': return 28;
        case '.': return 29;
        case '-': return 30;
        case '|': return 31;
        case '_': return 32;
        default: return kUnkId;
    }
}

std::string EsmcTokenizer::id_to_token(int32_t id) {
    static const char* kVocab[33] = {
        "<cls>", "<pad>", "<eos>", "<unk>",
        "L", "A", "G", "V", "S", "E", "R", "T", "I", "D", "P", "K",
        "Q", "N", "F", "Y", "M", "H", "W", "C", "X", "B", "U", "Z",
        "O", ".", "-", "|", "<mask>"
    };
    if (id >= 0 && id < 33) return kVocab[id];
    return "<unk>";
}

std::vector<int32_t> EsmcTokenizer::encode(const std::string& seq, bool add_special_tokens) {
    std::vector<int32_t> ids;
    ids.reserve(seq.size() + 2);
    if (add_special_tokens) ids.push_back(kClsId);

    size_t i = 0;
    while (i < seq.size()) {
        if (seq[i] == '<') {
            if (seq.compare(i, 5, "<cls>") == 0) { ids.push_back(kClsId); i += 5; continue; }
            if (seq.compare(i, 5, "<pad>") == 0) { ids.push_back(kPadId); i += 5; continue; }
            if (seq.compare(i, 5, "<eos>") == 0) { ids.push_back(kEosId); i += 5; continue; }
            if (seq.compare(i, 5, "<unk>") == 0) { ids.push_back(kUnkId); i += 5; continue; }
            if (seq.compare(i, 6, "<mask>") == 0) { ids.push_back(kMaskId); i += 6; continue; }
        }
        char c = seq[i++];
        if (std::isspace(static_cast<unsigned char>(c))) continue;
        ids.push_back(char_to_id(c));
    }

    if (add_special_tokens) ids.push_back(kEosId);
    return ids;
}

// ============================================================================
// EsmcEngine (Apple Silicon Metal)
// ============================================================================

EsmcEngine::EsmcEngine() = default;

EsmcEngine::~EsmcEngine() {
    arena_.release();
    weights_.release();
}

void EsmcEngine::load_weights(const std::string& cudw_path, bool fast_mode) {
    arena_.trim_physical(0);
    weights_.load(cudw_path);
    fast_mode_ = fast_mode;

    bool exact_math = !fast_mode_;
    if (!shader_registered_ || shader_exact_math_ != exact_math) {
        ctx_.register_source("plm_metal", metal::PLM_METAL_MSL, exact_math);
        shader_registered_ = true;
        shader_exact_math_ = exact_math;
    }

    if (fast_mode_) {
        weights_.build_f16_shadow();
    }

    if (weights_.has("plm_config")) {
        const auto& tv = weights_.get("plm_config");
        if (tv.numel() < 8) {
            throw std::runtime_error("Invalid plm_config tensor in ESM-C CUDW");
        }
        const int32_t* meta = tv.slice.ptr<int32_t>();
        cfg_.hidden_size = meta[0];
        cfg_.num_layers = meta[1];
        cfg_.num_heads = meta[2];
        cfg_.head_dim = meta[3];
        cfg_.ffn_dim = meta[4];
        cfg_.vocab_size = meta[5];
        cfg_.scale_residue = (meta[6] != 0);
        cfg_.rope_base = (meta[7] > 0) ? static_cast<float>(meta[7]) : 10000.0f;
    } else {
        const auto& emb = weights_.get("embed.weight");
        cfg_.vocab_size = static_cast<int>(emb.shape[0]);
        cfg_.hidden_size = static_cast<int>(emb.shape[1]);
        cfg_.head_dim = 64;
        cfg_.num_heads = cfg_.hidden_size / cfg_.head_dim;
        int nl = 0;
        while (weights_.has("transformer.blocks." + std::to_string(nl) + ".attn.out_proj.weight")) {
            ++nl;
        }
        cfg_.num_layers = nl;
        cfg_.ffn_dim = static_cast<int>(weights_.get("transformer.blocks.0.ffn.3.weight").shape[1]);
        cfg_.scale_residue = true;
        cfg_.rope_base = 10000.0f;
    }

    if (cfg_.num_layers <= 0 || cfg_.hidden_size <= 0 || cfg_.num_heads * cfg_.head_dim != cfg_.hidden_size) {
        throw std::runtime_error("Invalid ESM-C architecture dimensions in CUDW");
    }

    embed_w_ = weights_.f32("embed.weight");
    final_norm_w_ = weights_.f32("transformer.norm.weight");
    sh0_w_ = weights_.f32("sequence_head.0.weight");
    sh0_b_ = weights_.f32("sequence_head.0.bias");
    sh2_w_ = weights_.f32("sequence_head.2.weight");
    sh2_b_ = weights_.f32("sequence_head.2.bias");
    sh3_w_ = weights_.f32("sequence_head.3.weight");
    sh3_b_ = weights_.f32("sequence_head.3.bias");
    if (fast_mode_) {
        sh0_w16_ = weights_.f16("sequence_head.0.weight");
        sh3_w16_ = weights_.f16("sequence_head.3.weight");
    } else {
        sh0_w16_ = metal::MetalSlice{};
        sh3_w16_ = metal::MetalSlice{};
    }

    layers_.resize(cfg_.num_layers);
    for (int l = 0; l < cfg_.num_layers; ++l) {
        std::string p = "transformer.blocks." + std::to_string(l) + ".";
        auto& lw = layers_[l];
        lw.attn_ln_w = weights_.f32(p + "attn.layernorm_qkv.0.weight");
        lw.attn_ln_b = weights_.f32(p + "attn.layernorm_qkv.0.bias");
        lw.qkv_w = weights_.f32(p + "attn.layernorm_qkv.1.weight");
        lw.q_ln_w = weights_.f32(p + "attn.q_ln.weight");
        lw.k_ln_w = weights_.f32(p + "attn.k_ln.weight");
        lw.out_proj_w = weights_.f32(p + "attn.out_proj.weight");
        lw.ffn_ln_w = weights_.f32(p + "ffn.0.weight");
        lw.ffn_ln_b = weights_.f32(p + "ffn.0.bias");
        lw.fc1_w = weights_.f32(p + "ffn.1.weight");
        lw.fc2_w = weights_.f32(p + "ffn.3.weight");
        if (fast_mode_) {
            lw.qkv_w16 = weights_.f16(p + "attn.layernorm_qkv.1.weight");
            lw.out_proj_w16 = weights_.f16(p + "attn.out_proj.weight");
            lw.fc1_w16 = weights_.f16(p + "ffn.1.weight");
            lw.fc2_w16 = weights_.f16(p + "ffn.3.weight");
        } else {
            lw.qkv_w16 = metal::MetalSlice{};
            lw.out_proj_w16 = metal::MetalSlice{};
            lw.fc1_w16 = metal::MetalSlice{};
            lw.fc2_w16 = metal::MetalSlice{};
        }
    }

    arena_.reserve(64ULL << 20);
    loaded_ = true;
}

size_t EsmcEngine::estimate_scratch_bytes(int T, bool want_logits, bool has_seq_ids) const {
    size_t t = static_cast<size_t>(T);
    size_t D = static_cast<size_t>(cfg_.hidden_size);
    size_t F = static_cast<size_t>(cfg_.ffn_dim);
    size_t V = static_cast<size_t>(cfg_.vocab_size);
    size_t H = static_cast<size_t>(cfg_.num_heads);

    size_t bytes = 0;
    bytes += t * sizeof(int32_t) + 256;                        // d_ids
    if (has_seq_ids) bytes += t * sizeof(int32_t) + 256;       // d_seq_ids
    bytes += t * D * sizeof(float) + 256;                      // d_out_hidden
    if (want_logits) bytes += t * V * sizeof(float) + 256;     // d_out_logits

    bytes += t * D * sizeof(float) + 256;                      // x
    bytes += t * (3 * D) * sizeof(float) + 256;                // qkv
    bytes += t * D * sizeof(float) + 256;                      // q_buf
    bytes += t * D * sizeof(float) + 256;                      // k_buf
    bytes += t * (2 * F) * sizeof(float) + 256;                // fc1_out
    bytes += t * std::max(D, F) * sizeof(float) + 256;         // work_f32
    bytes += t * std::max(D, F) * sizeof(uint16_t) + 256;      // work_f16

    if (!fast_mode_) {
        // Exact attention transposed Q/K/V/ctx [H, T, D_h] + scores [hg, T, T]
        bytes += 4ULL * (t * D * sizeof(float) + 256);
        size_t full_scores = H * t * t * sizeof(float);
        size_t capped_scores = std::min(full_scores, std::max(size_t(256ULL << 20), t * t * sizeof(float)));
        bytes += capped_scores + 4096;
    }
    return bytes + (4ULL << 20);
}

void EsmcEngine::run_forward_kernels(int T,
                                     const metal::MetalSlice& d_ids,
                                     const metal::MetalSlice& d_seq_ids,
                                     bool want_logits,
                                     int capture_layer,
                                     const metal::MetalSlice& d_out_hidden,
                                     const metal::MetalSlice& d_out_logits) {
    metal::MetalArenaScope sc(arena_);
    const int D = cfg_.hidden_size;
    const int H = cfg_.num_heads;
    const int D_h = cfg_.head_dim;
    const int F = cfg_.ffn_dim;
    const int V = cfg_.vocab_size;
    const float eps = cfg_.ln_eps;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D_h));
    const float inv_res_scale = cfg_.scale_residue
                                    ? (1.0f / std::sqrt(static_cast<float>(cfg_.num_layers) / 36.0f))
                                    : 1.0f;
    const bool use_small_m = fast_mode_ && (T <= 16);
    const bool use_f16_mps = fast_mode_ && (T > 16) && ((D & 3) == 0) && ((F & 3) == 0);

    auto x = arena_.alloc<float>(static_cast<size_t>(T) * D);
    auto qkv = arena_.alloc<float>(static_cast<size_t>(T) * 3 * D);
    auto q_buf = arena_.alloc<float>(static_cast<size_t>(T) * D);
    auto k_buf = arena_.alloc<float>(static_cast<size_t>(T) * D);
    auto fc1_out = arena_.alloc<float>(static_cast<size_t>(T) * 2 * F);
    auto work_f32 = arena_.alloc<float>(static_cast<size_t>(T) * std::max(D, F));
    metal::MetalSlice work_f16 = use_f16_mps
                                     ? arena_.alloc<uint16_t>(static_cast<size_t>(T) * std::max(D, F))
                                     : metal::MetalSlice{};

    // 1. Token embedding lookup
    {
        EmbedParams ep{static_cast<uint32_t>(T), static_cast<uint32_t>(D), static_cast<uint32_t>(V)};
        ctx_.dispatch_1d("plm_embed_lookup_f32",
                         static_cast<size_t>(T) * static_cast<size_t>(D), 256,
                         {{d_ids, 0}, {embed_w_, 1}, {x, 2}}, &ep, sizeof(ep), 3);
    }
    if (capture_layer == 0 && d_out_hidden.valid()) {
        ctx_.copy(d_out_hidden, x, static_cast<size_t>(T) * D * sizeof(float));
    }

    // Exact attention scratch allocated once outside layer loop
    int exact_hg = H;
    metal::MetalSlice q_h, k_h, v_h, ctx_h, d_scores;
    if (!fast_mode_) {
        q_h = arena_.alloc<float>(static_cast<size_t>(T) * D);
        k_h = arena_.alloc<float>(static_cast<size_t>(T) * D);
        v_h = arena_.alloc<float>(static_cast<size_t>(T) * D);
        ctx_h = arena_.alloc<float>(static_cast<size_t>(T) * D);
        size_t one_head_bytes = static_cast<size_t>(T) * T * sizeof(float);
        while (exact_hg > 1 && static_cast<size_t>(exact_hg) * one_head_bytes > (256ULL << 20)) {
            exact_hg = (exact_hg + 1) / 2;
        }
        d_scores = arena_.alloc<float>(static_cast<size_t>(exact_hg) * T * T);
    }

    const metal::MetalSlice empty_slice{};

    // 2. Transformer blocks
    for (int l = 0; l < cfg_.num_layers; ++l) {
        const auto& lw = layers_[l];

        // 2a. Pre-LN + QKV projection
        if (use_f16_mps) {
            dispatch_layernorm(ctx_, x, lw.attn_ln_w, lw.attn_ln_b, work_f16, T, D, D, D, 0, eps, true);
            ctx_.gemm_nt(T, 3 * D, D, work_f16, lw.qkv_w16, qkv, 1.0f, 0.0f, true);
        } else if (use_small_m) {
            dispatch_layernorm(ctx_, x, lw.attn_ln_w, lw.attn_ln_b, work_f32, T, D, D, D, 0, eps, false);
            dispatch_small_linear_f16w(ctx_, work_f32, lw.qkv_w16, empty_slice, qkv, T, 3 * D, D, 1.0f, 0.0f);
        } else {
            dispatch_layernorm(ctx_, x, lw.attn_ln_w, lw.attn_ln_b, work_f32, T, D, D, D, 0, eps, false);
            ctx_.gemm_nt(T, 3 * D, D, work_f32, lw.qkv_w, qkv, 1.0f, 0.0f, false);
        }

        // 2b. Full-width QK LayerNorm (no bias) + NeoX split-half RoPE
        dispatch_layernorm(ctx_, qkv, lw.q_ln_w, empty_slice, q_buf, T, D, 3 * D, D, 0, eps, false);
        dispatch_layernorm(ctx_, qkv, lw.k_ln_w, empty_slice, k_buf, T, D, 3 * D, D, D, eps, false);
        {
            RopeNeoxParams rp{
                static_cast<uint32_t>(T), static_cast<uint32_t>(H), static_cast<uint32_t>(D_h),
                static_cast<uint32_t>(D), 0, 0, cfg_.rope_base
            };
            size_t total = static_cast<size_t>(T) * H * (D_h / 2);
            ctx_.dispatch_1d("plm_rope_neox_f32", total, 256, {{q_buf, 0}}, &rp, sizeof(rp), 1);
            ctx_.dispatch_1d("plm_rope_neox_f32", total, 256, {{k_buf, 0}}, &rp, sizeof(rp), 1);
        }

        // 2c. Multi-head self-attention + output projection + scaled residual
        if (use_f16_mps) {
            dispatch_flash_attn_bidir(ctx_, q_buf, k_buf, qkv, d_seq_ids, work_f16,
                                      T, H, D_h, D, D, 3 * D, D, 0, 0, 2 * D, attn_scale, true);
            ctx_.gemm_nt(T, D, D, work_f16, lw.out_proj_w16, x, inv_res_scale, 1.0f, true);
        } else if (use_small_m) {
            dispatch_flash_attn_bidir(ctx_, q_buf, k_buf, qkv, d_seq_ids, work_f32,
                                      T, H, D_h, D, D, 3 * D, D, 0, 0, 2 * D, attn_scale, false);
            dispatch_small_linear_f16w(ctx_, work_f32, lw.out_proj_w16, empty_slice, x,
                                       T, D, D, inv_res_scale, 1.0f);
        } else {
            size_t total_elems = static_cast<size_t>(T) * H * D_h;
            TransposeHeadParams tp_qk{static_cast<uint32_t>(T), static_cast<uint32_t>(H),
                                      static_cast<uint32_t>(D_h), static_cast<uint32_t>(D), 0};
            TransposeHeadParams tp_v{static_cast<uint32_t>(T), static_cast<uint32_t>(H),
                                     static_cast<uint32_t>(D_h), static_cast<uint32_t>(3 * D),
                                     static_cast<uint32_t>(2 * D)};
            ctx_.dispatch_1d("plm_transpose_thd_to_htd_f32", total_elems, 256,
                             {{q_buf, 0}, {q_h, 1}}, &tp_qk, sizeof(tp_qk), 2);
            ctx_.dispatch_1d("plm_transpose_thd_to_htd_f32", total_elems, 256,
                             {{k_buf, 0}, {k_h, 1}}, &tp_qk, sizeof(tp_qk), 2);
            ctx_.dispatch_1d("plm_transpose_thd_to_htd_f32", total_elems, 256,
                             {{qkv, 0}, {v_h, 1}}, &tp_v, sizeof(tp_v), 2);

            size_t head_stride_elems = static_cast<size_t>(T) * D_h;
            size_t head_stride_bytes = head_stride_elems * sizeof(float);
            size_t score_stride_elems = static_cast<size_t>(T) * T;

            for (int h0 = 0; h0 < H; h0 += exact_hg) {
                int g = std::min(exact_hg, H - h0);
                size_t byte_off = static_cast<size_t>(h0) * head_stride_bytes;
                size_t chunk_bytes = static_cast<size_t>(g) * head_stride_bytes;
                auto q_sub = q_h.subslice(byte_off, chunk_bytes);
                auto k_sub = k_h.subslice(byte_off, chunk_bytes);
                auto v_sub = v_h.subslice(byte_off, chunk_bytes);
                auto c_sub = ctx_h.subslice(byte_off, chunk_bytes);

                ctx_.gemm_batched(g, false, true, T, T, D_h,
                                  q_sub, head_stride_elems,
                                  k_sub, head_stride_elems,
                                  d_scores, score_stride_elems,
                                  1.0f, 0.0f, false);

                uint32_t total_rows = static_cast<uint32_t>(g * T);
                AttnSoftmaxParams sp{
                    static_cast<uint32_t>(T), static_cast<uint32_t>(T), total_rows,
                    0, d_seq_ids.valid() ? 1 : 0, attn_scale
                };
                uint32_t blocks = (total_rows + 7u) / 8u;
                ctx_.dispatch_grid("plm_attn_softmax_bidir_f32", blocks, 1, 1,
                                   256, 1, 1,
                                   {{d_scores, 0}, {d_seq_ids, 1}}, &sp, sizeof(sp), 2);

                ctx_.gemm_batched(g, false, false, T, D_h, T,
                                  d_scores, score_stride_elems,
                                  v_sub, head_stride_elems,
                                  c_sub, head_stride_elems,
                                  1.0f, 0.0f, false);
            }

            ctx_.dispatch_1d("plm_transpose_htd_to_thd_f32", total_elems, 256,
                             {{ctx_h, 0}, {work_f32, 1}}, &tp_qk, sizeof(tp_qk), 2);
            ctx_.gemm_nt(T, D, D, work_f32, lw.out_proj_w, x, inv_res_scale, 1.0f, false);
        }

        // 2d. SwiGLU FFN + scaled residual (canonical common_ops.metal kernels)
        metal::CommonSwiGluSplitParams sgp{static_cast<uint64_t>(T), static_cast<uint32_t>(F), 1};
        size_t ffn_total = static_cast<size_t>(T) * F;
        if (use_f16_mps) {
            dispatch_layernorm(ctx_, x, lw.ffn_ln_w, lw.ffn_ln_b, work_f16, T, D, D, D, 0, eps, true);
            ctx_.gemm_nt(T, 2 * F, D, work_f16, lw.fc1_w16, fc1_out, 1.0f, 0.0f, true);
            ctx_.dispatch_1d("swiglu_split_f16_kernel", ffn_total, 256,
                             {{fc1_out, 0}, {work_f16, 1}}, &sgp, sizeof(sgp), 2);
            ctx_.gemm_nt(T, D, F, work_f16, lw.fc2_w16, x, inv_res_scale, 1.0f, true);
        } else if (use_small_m) {
            dispatch_layernorm(ctx_, x, lw.ffn_ln_w, lw.ffn_ln_b, work_f32, T, D, D, D, 0, eps, false);
            dispatch_small_linear_f16w(ctx_, work_f32, lw.fc1_w16, empty_slice, fc1_out, T, 2 * F, D, 1.0f, 0.0f);
            ctx_.dispatch_1d("swiglu_split_f32_kernel", ffn_total, 256,
                             {{fc1_out, 0}, {work_f32, 1}}, &sgp, sizeof(sgp), 2);
            dispatch_small_linear_f16w(ctx_, work_f32, lw.fc2_w16, empty_slice, x,
                                       T, D, F, inv_res_scale, 1.0f);
        } else {
            dispatch_layernorm(ctx_, x, lw.ffn_ln_w, lw.ffn_ln_b, work_f32, T, D, D, D, 0, eps, false);
            ctx_.gemm_nt(T, 2 * F, D, work_f32, lw.fc1_w, fc1_out, 1.0f, 0.0f, false);
            ctx_.dispatch_1d("swiglu_split_f32_kernel", ffn_total, 256,
                             {{fc1_out, 0}, {work_f32, 1}}, &sgp, sizeof(sgp), 2);
            ctx_.gemm_nt(T, D, F, work_f32, lw.fc2_w, x, inv_res_scale, 1.0f, false);
        }

        if (capture_layer == l + 1 && capture_layer < cfg_.num_layers && d_out_hidden.valid()) {
            ctx_.copy(d_out_hidden, x, static_cast<size_t>(T) * D * sizeof(float));
        }
    }

    // 3. Final LayerNorm (no bias)
    metal::MetalSlice last_norm =
        (capture_layer < 0 || capture_layer >= cfg_.num_layers) && d_out_hidden.valid()
            ? d_out_hidden
            : q_buf;
    dispatch_layernorm(ctx_, x, final_norm_w_, empty_slice, last_norm, T, D, D, D, 0, eps, false);

    // 4. Optional Sequence Head (Linear -> exact GELU -> LayerNorm -> Linear)
    if (want_logits && d_out_logits.valid()) {
        PlmBiasParams bp{static_cast<uint32_t>(T), static_cast<uint32_t>(D), 1};
        if (use_f16_mps && ((V & 3) == 0)) {
            ctx_.cast_f32_to_f16(last_norm, work_f16, static_cast<size_t>(T) * D);
            ctx_.gemm_nt(T, D, D, work_f16, sh0_w16_, k_buf, 1.0f, 0.0f, true);
            ctx_.dispatch_1d("plm_add_bias_gelu_exact_f32", static_cast<size_t>(T) * D, 256,
                             {{k_buf, 0}, {sh0_b_, 1}}, &bp, sizeof(bp), 2);
            dispatch_layernorm(ctx_, k_buf, sh2_w_, sh2_b_, work_f16, T, D, D, D, 0, eps, true);
            ctx_.gemm_nt(T, V, D, work_f16, sh3_w16_, d_out_logits, 1.0f, 0.0f, true);
            dispatch_add_bias(ctx_, d_out_logits, sh3_b_, T, V);
        } else if (use_small_m) {
            dispatch_small_linear_f16w(ctx_, last_norm, sh0_w16_, empty_slice, k_buf, T, D, D, 1.0f, 0.0f);
            ctx_.dispatch_1d("plm_add_bias_gelu_exact_f32", static_cast<size_t>(T) * D, 256,
                             {{k_buf, 0}, {sh0_b_, 1}}, &bp, sizeof(bp), 2);
            dispatch_layernorm(ctx_, k_buf, sh2_w_, sh2_b_, work_f32, T, D, D, D, 0, eps, false);
            dispatch_small_linear_f16w(ctx_, work_f32, sh3_w16_, sh3_b_, d_out_logits, T, V, D, 1.0f, 0.0f);
        } else {
            ctx_.gemm_nt(T, D, D, last_norm, sh0_w_, k_buf, 1.0f, 0.0f, false);
            ctx_.dispatch_1d("plm_add_bias_gelu_exact_f32", static_cast<size_t>(T) * D, 256,
                             {{k_buf, 0}, {sh0_b_, 1}}, &bp, sizeof(bp), 2);
            dispatch_layernorm(ctx_, k_buf, sh2_w_, sh2_b_, work_f32, T, D, D, D, 0, eps, false);
            ctx_.gemm_nt(T, V, D, work_f32, sh3_w_, d_out_logits, 1.0f, 0.0f, false);
            dispatch_add_bias(ctx_, d_out_logits, sh3_b_, T, V);
        }
    }
}

void EsmcEngine::forward(const std::vector<int32_t>& ids,
                         const std::vector<int32_t>* seq_ids,
                         bool want_logits,
                         int capture_layer,
                         std::vector<float>& out_hidden,
                         std::vector<float>* out_logits) {
    if (!loaded_) throw std::runtime_error("EsmcEngine::forward called before load_weights");
    int T = static_cast<int>(ids.size());
    if (T <= 0) throw std::runtime_error("EsmcEngine::forward requires non-empty token ids");
    if (seq_ids && static_cast<int>(seq_ids->size()) != T) {
        throw std::runtime_error("EsmcEngine::forward seq_ids length mismatch");
    }

    int norm_layer = (capture_layer < 0 || capture_layer >= cfg_.num_layers) ? cfg_.num_layers : capture_layer;
    bool has_seq_ids = (seq_ids != nullptr);

    size_t need = estimate_scratch_bytes(T, want_logits, has_seq_ids);
    arena_.reserve(need);
    arena_.reset();

    auto d_ids = arena_.alloc<int32_t>(static_cast<size_t>(T));
    metal::MetalSlice d_seq_ids = has_seq_ids ? arena_.alloc<int32_t>(static_cast<size_t>(T)) : metal::MetalSlice{};
    auto d_out_hidden = arena_.alloc<float>(static_cast<size_t>(T) * cfg_.hidden_size);
    metal::MetalSlice d_out_logits = want_logits
                                         ? arena_.alloc<float>(static_cast<size_t>(T) * cfg_.vocab_size)
                                         : metal::MetalSlice{};

    std::memcpy(d_ids.ptr<int32_t>(), ids.data(), static_cast<size_t>(T) * sizeof(int32_t));
    if (has_seq_ids) {
        std::memcpy(d_seq_ids.ptr<int32_t>(), seq_ids->data(), static_cast<size_t>(T) * sizeof(int32_t));
    }

    ctx_.begin_batch();
    run_forward_kernels(T, d_ids, d_seq_ids, want_logits, norm_layer, d_out_hidden, d_out_logits);
    ctx_.commit_and_wait();
    ++batch_stats_.hits;

    out_hidden.resize(static_cast<size_t>(T) * cfg_.hidden_size);
    std::memcpy(out_hidden.data(), d_out_hidden.ptr<float>(), out_hidden.size() * sizeof(float));
    if (want_logits && out_logits) {
        out_logits->resize(static_cast<size_t>(T) * cfg_.vocab_size);
        std::memcpy(out_logits->data(), d_out_logits.ptr<float>(), out_logits->size() * sizeof(float));
    }
}

std::vector<float> EsmcEngine::embed_sequence(const std::string& seq,
                                              int layer,
                                              const std::string& pool,
                                              int* out_res_len) {
    auto ids = EsmcTokenizer::encode(seq, true);
    int T = static_cast<int>(ids.size());
    int L = std::max(0, T - 2);
    if (out_res_len) *out_res_len = L;

    std::vector<float> hidden;
    forward(ids, nullptr, false, layer, hidden, nullptr);
    int D = cfg_.hidden_size;

    if (pool == "cls") {
        return std::vector<float>(hidden.begin(), hidden.begin() + D);
    }
    if (pool == "none") {
        if (L == 0) return {};
        return std::vector<float>(hidden.begin() + D, hidden.begin() + static_cast<size_t>(L + 1) * D);
    }
    if (pool == "mean") {
        std::vector<float> avg(D, 0.0f);
        if (L == 0) return avg;
        for (int i = 1; i <= L; ++i) {
            const float* row = hidden.data() + static_cast<size_t>(i) * D;
            for (int d = 0; d < D; ++d) avg[d] += row[d];
        }
        float inv = 1.0f / static_cast<float>(L);
        for (int d = 0; d < D; ++d) avg[d] *= inv;
        return avg;
    }
    throw std::runtime_error("Unknown ESM-C pool mode: " + pool + " (expected mean|cls|none)");
}

EsmcScoreResult EsmcEngine::score_sequence(const std::string& seq, bool masked) {
    auto ids = EsmcTokenizer::encode(seq, true);
    int T = static_cast<int>(ids.size());
    int L = std::max(0, T - 2);

    EsmcScoreResult res;
    res.sequence = seq;
    res.length = L;
    res.per_position_log_probs.resize(L, 0.0);
    if (L == 0) return res;

    std::vector<float> hidden, logits;
    int V = cfg_.vocab_size;

    if (!masked) {
        forward(ids, nullptr, true, -1, hidden, &logits);
        for (int i = 0; i < L; ++i) {
            int pos = i + 1;
            double lp = log_softmax_at(logits.data() + static_cast<size_t>(pos) * V, V, ids[pos]);
            res.per_position_log_probs[i] = lp;
            res.sum_log_prob += lp;
        }
    } else {
        std::vector<int32_t> masked_ids = ids;
        for (int i = 0; i < L; ++i) {
            int pos = i + 1;
            int32_t orig = masked_ids[pos];
            masked_ids[pos] = EsmcTokenizer::kMaskId;
            forward(masked_ids, nullptr, true, -1, hidden, &logits);
            double lp = log_softmax_at(logits.data() + static_cast<size_t>(pos) * V, V, orig);
            res.per_position_log_probs[i] = lp;
            res.sum_log_prob += lp;
            masked_ids[pos] = orig;
        }
    }

    res.mean_log_prob = res.sum_log_prob / static_cast<double>(L);
    res.perplexity = std::exp(-res.mean_log_prob);
    return res;
}

size_t EsmcEngine::trim_scratch() {
    arena_.reset();
    return arena_.trim_physical(0);
}

}  // namespace plm
}  // namespace vprot
