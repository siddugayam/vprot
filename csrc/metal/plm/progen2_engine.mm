#include "progen2_engine.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>

namespace vprot {
namespace metal {
extern const char* PLM_METAL_MSL;
}  // namespace metal
}  // namespace vprot

namespace vprot {
namespace plm {

namespace {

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

struct RopeInterleavedParams {
    uint32_t T;
    uint32_t num_heads;
    uint32_t head_dim;
    uint32_t rotary_dim;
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

struct WriteKvParams {
    uint32_t T;
    uint32_t num_heads;
    uint32_t head_dim;
    uint32_t kv_in_stride;
    uint32_t k_col_off;
    uint32_t v_col_off;
    uint32_t max_len;
    int32_t pos_offset;
};

struct DecodeAttnParams {
    uint32_t total_len;
    uint32_t max_len;
    uint32_t head_dim;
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

void dispatch_flash_attn_causal(metal::MetalContext& ctx,
                                const metal::MetalSlice& qkv,
                                const metal::MetalSlice& O,
                                int T, int H, int D_h, int E,
                                float scale, bool out_f16) {
    FlashAttnParams p{
        static_cast<uint32_t>(T),
        static_cast<uint32_t>(T),
        static_cast<uint32_t>(H),
        static_cast<uint32_t>(D_h),
        static_cast<uint32_t>(3 * E),
        static_cast<uint32_t>(3 * E),
        static_cast<uint32_t>(3 * E),
        static_cast<uint32_t>(E),
        0,
        static_cast<uint32_t>(E),
        static_cast<uint32_t>(2 * E),
        0,
        0,
        scale,
    };
    const char* kname = nullptr;
    int BK = 32;
    if (D_h <= 64) {
        BK = 32;
        kname = out_f16 ? "plm_flash_causal_d64_f16" : "plm_flash_causal_d64_f32";
    } else if (D_h <= 128) {
        BK = 16;
        kname = out_f16 ? "plm_flash_causal_d128_f16" : "plm_flash_causal_d128_f32";
    } else if (D_h <= 256) {
        BK = 8;
        kname = out_f16 ? "plm_flash_causal_d256_f16" : "plm_flash_causal_d256_f32";
    } else {
        throw std::runtime_error("plm_flash_attn supports head_dim <= 256");
    }
    size_t smem = 2ULL * static_cast<size_t>(BK) * static_cast<size_t>(D_h) * sizeof(float);
    uint32_t gx = static_cast<uint32_t>((T + 3) / 4);
    metal::MetalSlice empty_slice{};
    ctx.dispatch_grid(kname, gx, static_cast<uint32_t>(H), 1,
                      128, 1, 1,
                      {{qkv, 0}, {qkv, 1}, {qkv, 2}, {empty_slice, 3}, {O, 4}},
                      &p, sizeof(p), 5, smem);
}

void dispatch_decode_attn_kv(metal::MetalContext& ctx,
                             const metal::MetalSlice& Q,
                             const metal::MetalSlice& K_cache,
                             const metal::MetalSlice& V_cache,
                             const metal::MetalSlice& O,
                             int total_len, int max_len, int num_heads, int head_dim,
                             float scale) {
    DecodeAttnParams p{
        static_cast<uint32_t>(total_len),
        static_cast<uint32_t>(max_len),
        static_cast<uint32_t>(head_dim),
        scale,
    };
    const char* kname = nullptr;
    if (head_dim <= 64) kname = "plm_decode_attn_d64_f32";
    else if (head_dim <= 128) kname = "plm_decode_attn_d128_f32";
    else if (head_dim <= 256) kname = "plm_decode_attn_d256_f32";
    else throw std::runtime_error("plm_decode_attn_kv supports head_dim <= 256");

    ctx.dispatch_grid(kname, static_cast<uint32_t>(num_heads), 1, 1,
                      128, 1, 1,
                      {{Q, 0}, {K_cache, 1}, {V_cache, 2}, {O, 3}},
                      &p, sizeof(p), 4);
}

int32_t sample_next_token(const float* logits, int V, float temperature,
                          float top_p, int top_k, bool greedy, std::mt19937& rng,
                          double* out_log_prob) {
    int active_v = std::min(V, ProGen2Tokenizer::kActiveVocab);
    if (greedy || temperature <= 1e-6f) {
        int best = 0;
        float best_v = logits[0];
        for (int i = 1; i < active_v; ++i) {
            if (logits[i] > best_v) {
                best_v = logits[i];
                best = i;
            }
        }
        if (out_log_prob) *out_log_prob = log_softmax_at(logits, V, best);
        return best;
    }

    std::vector<std::pair<double, int>> items(active_v);
    float max_l = logits[0];
    for (int i = 1; i < active_v; ++i) {
        if (logits[i] > max_l) max_l = logits[i];
    }
    double sum_p = 0.0;
    for (int i = 0; i < active_v; ++i) {
        double p = std::exp(static_cast<double>(logits[i] - max_l) / static_cast<double>(temperature));
        items[i] = {p, i};
        sum_p += p;
    }
    for (auto& it : items) it.first /= sum_p;

    std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
    });

    int keep = active_v;
    if (top_k > 0 && top_k < keep) keep = top_k;
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        int cut = 1;
        for (int i = 0; i < keep; ++i) {
            cum += items[i].first;
            cut = i + 1;
            if (cum >= static_cast<double>(top_p)) break;
        }
        keep = cut;
    }

    double keep_sum = 0.0;
    for (int i = 0; i < keep; ++i) keep_sum += items[i].first;
    std::uniform_real_distribution<double> ud(0.0, keep_sum);
    double r = ud(rng);
    double acc = 0.0;
    int chosen = items[0].second;
    for (int i = 0; i < keep; ++i) {
        acc += items[i].first;
        if (r <= acc) {
            chosen = items[i].second;
            break;
        }
    }
    if (out_log_prob) *out_log_prob = log_softmax_at(logits, V, chosen);
    return chosen;
}

}  // namespace

// ============================================================================
// ProGen2Tokenizer
// ============================================================================

int32_t ProGen2Tokenizer::char_to_id(char c) {
    if (c == '1') return kDirNId;
    if (c == '2') return kDirCId;
    char u = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    switch (u) {
        case 'A': return 5;
        case 'B': return 6;
        case 'C': return 7;
        case 'D': return 8;
        case 'E': return 9;
        case 'F': return 10;
        case 'G': return 11;
        case 'H': return 12;
        case 'I': return 13;
        case 'K': return 14;
        case 'L': return 15;
        case 'M': return 16;
        case 'N': return 17;
        case 'O': return 18;
        case 'P': return 19;
        case 'Q': return 20;
        case 'R': return 21;
        case 'S': return 22;
        case 'T': return 23;
        case 'U': return 24;
        case 'V': return 25;
        case 'W': return 26;
        case 'X': return 27;
        case 'Y': return 28;
        case 'Z': return 29;
        default: return 27;  // 'X' fallback for unknown characters
    }
}

std::string ProGen2Tokenizer::id_to_token(int32_t id) {
    static const char* kVocab[30] = {
        "<|pad|>", "<|bos|>", "<|eos|>", "1", "2",
        "A", "B", "C", "D", "E", "F", "G", "H", "I", "K",
        "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U",
        "V", "W", "X", "Y", "Z"
    };
    if (id >= 0 && id < 30) return kVocab[id];
    return "";
}

std::vector<int32_t> ProGen2Tokenizer::encode(const std::string& text) {
    std::vector<int32_t> ids;
    ids.reserve(text.size());
    size_t i = 0;
    while (i < text.size()) {
        if (text[i] == '<') {
            if (text.compare(i, 7, "<|pad|>") == 0) { ids.push_back(kPadId); i += 7; continue; }
            if (text.compare(i, 7, "<|bos|>") == 0) { ids.push_back(kBosId); i += 7; continue; }
            if (text.compare(i, 7, "<|eos|>") == 0) { ids.push_back(kEosId); i += 7; continue; }
        }
        char c = text[i++];
        if (std::isspace(static_cast<unsigned char>(c))) continue;
        ids.push_back(char_to_id(c));
    }
    return ids;
}

std::string ProGen2Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) {
    std::string out;
    out.reserve(ids.size());
    for (int32_t id : ids) {
        if (skip_special && (id == kPadId || id == kBosId || id == kEosId || id == kDirNId || id == kDirCId)) {
            continue;
        }
        out += id_to_token(id);
    }
    return out;
}

std::string ProGen2Tokenizer::strip_to_aa(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    for (char c : raw) {
        if (c >= 'A' && c <= 'Z' && c != 'J') out.push_back(c);
    }
    return out;
}

// ============================================================================
// ProGen2Engine (Apple Silicon Metal)
// ============================================================================

ProGen2Engine::ProGen2Engine() = default;

ProGen2Engine::~ProGen2Engine() {
    release_kv_cache();
    arena_.release();
    weights_.release();
}

void ProGen2Engine::release_kv_cache() {
    kv_cache_buf_.release();
    kv_max_len_ = 0;
}

void ProGen2Engine::ensure_kv_cache(int max_len) {
    if (kv_cache_buf_.valid() && kv_max_len_ >= max_len) return;
    release_kv_cache();
    int alloc_len = std::max(max_len, 256);
    size_t elems = static_cast<size_t>(cfg_.n_layer) * 2ULL *
                   static_cast<size_t>(cfg_.n_head) *
                   static_cast<size_t>(alloc_len) *
                   static_cast<size_t>(cfg_.head_dim);
    kv_cache_buf_.allocate(elems * sizeof(float));
    kv_max_len_ = alloc_len;
}

void ProGen2Engine::load_weights(const std::string& cudw_path, bool fast_mode) {
    release_kv_cache();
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
            throw std::runtime_error("Invalid plm_config tensor in ProGen2 CUDW");
        }
        const int32_t* meta = tv.slice.ptr<int32_t>();
        cfg_.embed_dim = meta[0];
        cfg_.n_layer = meta[1];
        cfg_.n_head = meta[2];
        cfg_.head_dim = meta[3];
        cfg_.inner_dim = meta[4];
        cfg_.rotary_dim = meta[5];
        cfg_.vocab_size = meta[6];
        cfg_.n_positions = meta[7];
    } else {
        throw std::runtime_error("ProGen2 CUDW requires self-describing 'plm_config' tensor");
    }

    if (cfg_.n_layer <= 0 || cfg_.embed_dim <= 0 ||
        cfg_.n_head * cfg_.head_dim != cfg_.embed_dim ||
        cfg_.rotary_dim <= 0 || cfg_.rotary_dim > cfg_.head_dim) {
        throw std::runtime_error("Invalid ProGen2 architecture dimensions in CUDW");
    }

    wte_w_ = weights_.f32("transformer.wte.weight");
    ln_f_w_ = weights_.f32("transformer.ln_f.weight");
    ln_f_b_ = weights_.f32("transformer.ln_f.bias");
    lm_head_w_ = weights_.f32("lm_head.weight");
    lm_head_b_ = weights_.f32("lm_head.bias");
    lm_head_w16_ = fast_mode_ ? weights_.f16("lm_head.weight") : metal::MetalSlice{};

    layers_.resize(cfg_.n_layer);
    for (int l = 0; l < cfg_.n_layer; ++l) {
        std::string p = "transformer.h." + std::to_string(l) + ".";
        auto& lw = layers_[l];
        lw.ln_1_w = weights_.f32(p + "ln_1.weight");
        lw.ln_1_b = weights_.f32(p + "ln_1.bias");
        lw.qkv_w = weights_.f32(p + "attn.qkv_proj.weight");
        lw.out_proj_w = weights_.f32(p + "attn.out_proj.weight");
        lw.fc_in_w = weights_.f32(p + "mlp.fc_in.weight");
        lw.fc_in_b = weights_.f32(p + "mlp.fc_in.bias");
        lw.fc_out_w = weights_.f32(p + "mlp.fc_out.weight");
        lw.fc_out_b = weights_.f32(p + "mlp.fc_out.bias");
        if (fast_mode_) {
            lw.qkv_w16 = weights_.f16(p + "attn.qkv_proj.weight");
            lw.out_proj_w16 = weights_.f16(p + "attn.out_proj.weight");
            lw.fc_in_w16 = weights_.f16(p + "mlp.fc_in.weight");
            lw.fc_out_w16 = weights_.f16(p + "mlp.fc_out.weight");
        } else {
            lw.qkv_w16 = metal::MetalSlice{};
            lw.out_proj_w16 = metal::MetalSlice{};
            lw.fc_in_w16 = metal::MetalSlice{};
            lw.fc_out_w16 = metal::MetalSlice{};
        }
    }

    arena_.reserve(64ULL << 20);
    loaded_ = true;
}

size_t ProGen2Engine::estimate_scratch_bytes(int T, bool want_logits) const {
    size_t t = static_cast<size_t>(T);
    size_t E = static_cast<size_t>(cfg_.embed_dim);
    size_t I = static_cast<size_t>(cfg_.inner_dim);
    size_t V = static_cast<size_t>(cfg_.vocab_size);
    size_t H = static_cast<size_t>(cfg_.n_head);

    size_t bytes = 0;
    bytes += t * sizeof(int32_t) + 256;                        // d_ids
    bytes += t * E * sizeof(float) + 256;                      // d_out_hidden
    if (want_logits) bytes += t * V * sizeof(float) + 256;     // d_out_logits

    bytes += t * E * sizeof(float) + 256;                      // x
    bytes += t * E * sizeof(float) + 256;                      // h_ln
    bytes += t * (3 * E) * sizeof(float) + 256;                // qkv
    bytes += t * I * sizeof(float) + 256;                      // mlp_h
    bytes += t * E * sizeof(float) + 256;                      // ctx_f32
    bytes += t * E * sizeof(uint16_t) + 256;                   // h_f16
    bytes += t * std::max(E, I) * sizeof(uint16_t) + 256;      // work_f16

    if (!fast_mode_) {
        bytes += 4ULL * (t * E * sizeof(float) + 256);         // q_h, k_h, v_h, ctx_h
        size_t full_scores = H * t * t * sizeof(float);
        size_t capped_scores = std::min(full_scores, std::max(size_t(256ULL << 20), t * t * sizeof(float)));
        bytes += capped_scores + 4096;
    }
    return bytes + (4ULL << 20);
}

void ProGen2Engine::run_step_kernels(int T,
                                     int pos_offset,
                                     const metal::MetalSlice& d_ids,
                                     bool want_logits,
                                     int capture_layer,
                                     bool use_kv_cache,
                                     const metal::MetalSlice& d_out_hidden,
                                     const metal::MetalSlice& d_out_logits) {
    metal::MetalArenaScope sc(arena_);
    const int E = cfg_.embed_dim;
    const int H = cfg_.n_head;
    const int D_h = cfg_.head_dim;
    const int I = cfg_.inner_dim;
    const int V = cfg_.vocab_size;
    const int rot_dim = cfg_.rotary_dim;
    const float eps = cfg_.ln_eps;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D_h));

    const bool is_decode_step = (use_kv_cache && T == 1 && pos_offset > 0);
    const bool use_small_m = fast_mode_ && (T <= 16);
    const bool use_f16_mps = fast_mode_ && (T > 16) && ((E & 3) == 0) && ((I & 3) == 0);

    auto x = arena_.alloc<float>(static_cast<size_t>(T) * E);
    metal::MetalSlice h_ln = use_f16_mps ? metal::MetalSlice{} : arena_.alloc<float>(static_cast<size_t>(T) * E);
    metal::MetalSlice h_f16 = use_f16_mps ? arena_.alloc<uint16_t>(static_cast<size_t>(T) * E) : metal::MetalSlice{};
    auto qkv = arena_.alloc<float>(static_cast<size_t>(T) * 3 * E);
    auto mlp_h = arena_.alloc<float>(static_cast<size_t>(T) * I);
    metal::MetalSlice ctx_f32 = use_f16_mps ? metal::MetalSlice{} : arena_.alloc<float>(static_cast<size_t>(T) * E);
    metal::MetalSlice work_f16 = use_f16_mps
                                     ? arena_.alloc<uint16_t>(static_cast<size_t>(T) * std::max(E, I))
                                     : metal::MetalSlice{};

    // 1. Embedding lookup
    {
        EmbedParams ep{static_cast<uint32_t>(T), static_cast<uint32_t>(E), static_cast<uint32_t>(V)};
        ctx_.dispatch_1d("plm_embed_lookup_f32",
                         static_cast<size_t>(T) * static_cast<size_t>(E), 256,
                         {{d_ids, 0}, {wte_w_, 1}, {x, 2}}, &ep, sizeof(ep), 3);
    }
    if (capture_layer == 0 && d_out_hidden.valid()) {
        ctx_.copy(d_out_hidden, x, static_cast<size_t>(T) * E * sizeof(float));
    }

    // Exact attention scratch for prefill
    int exact_hg = H;
    metal::MetalSlice q_h, k_h, v_h, ctx_h, d_scores;
    if (!fast_mode_ && !is_decode_step) {
        q_h = arena_.alloc<float>(static_cast<size_t>(T) * E);
        k_h = arena_.alloc<float>(static_cast<size_t>(T) * E);
        v_h = arena_.alloc<float>(static_cast<size_t>(T) * E);
        ctx_h = arena_.alloc<float>(static_cast<size_t>(T) * E);
        size_t one_head_bytes = static_cast<size_t>(T) * T * sizeof(float);
        while (exact_hg > 1 && static_cast<size_t>(exact_hg) * one_head_bytes > (256ULL << 20)) {
            exact_hg = (exact_hg + 1) / 2;
        }
        d_scores = arena_.alloc<float>(static_cast<size_t>(exact_hg) * T * T);
    }

    size_t kv_half_bytes = static_cast<size_t>(H) * kv_max_len_ * D_h * sizeof(float);
    size_t kv_layer_bytes = 2ULL * kv_half_bytes;
    metal::MetalSlice kv_root{};
    if (use_kv_cache) {
        kv_root = metal::MetalSlice{kv_cache_buf_.mtl_buf, kv_cache_buf_.cpu_ptr, 0, kv_cache_buf_.bytes};
    }

    const metal::MetalSlice empty_slice{};

    // 2. GPT-J parallel attention + MLP transformer blocks
    for (int l = 0; l < cfg_.n_layer; ++l) {
        const auto& lw = layers_[l];

        // 2a. Shared pre-LayerNorm (ln_1) + QKV projection
        if (use_f16_mps) {
            dispatch_layernorm(ctx_, x, lw.ln_1_w, lw.ln_1_b, h_f16, T, E, E, E, 0, eps, true);
            ctx_.gemm_nt(T, 3 * E, E, h_f16, lw.qkv_w16, qkv, 1.0f, 0.0f, true);
        } else if (use_small_m) {
            dispatch_layernorm(ctx_, x, lw.ln_1_w, lw.ln_1_b, h_ln, T, E, E, E, 0, eps, false);
            dispatch_small_linear_f16w(ctx_, h_ln, lw.qkv_w16, empty_slice, qkv, T, 3 * E, E, 1.0f, 0.0f);
        } else {
            dispatch_layernorm(ctx_, x, lw.ln_1_w, lw.ln_1_b, h_ln, T, E, E, E, 0, eps, false);
            ctx_.gemm_nt(T, 3 * E, E, h_ln, lw.qkv_w, qkv, 1.0f, 0.0f, false);
        }

        // 2b. Partial interleaved GPT-J RoPE on Q (col_off=0) and K (col_off=E)
        {
            size_t total = static_cast<size_t>(T) * H * (rot_dim / 2);
            RopeInterleavedParams rpq{
                static_cast<uint32_t>(T), static_cast<uint32_t>(H), static_cast<uint32_t>(D_h),
                static_cast<uint32_t>(rot_dim), static_cast<uint32_t>(3 * E), 0,
                pos_offset, cfg_.rope_base
            };
            RopeInterleavedParams rpk = rpq;
            rpk.col_off = static_cast<uint32_t>(E);
            ctx_.dispatch_1d("plm_rope_interleaved_f32", total, 256, {{qkv, 0}}, &rpq, sizeof(rpq), 1);
            ctx_.dispatch_1d("plm_rope_interleaved_f32", total, 256, {{qkv, 0}}, &rpk, sizeof(rpk), 1);
        }

        // 2c. Optional KV cache write
        metal::MetalSlice k_cache_l, v_cache_l;
        if (use_kv_cache) {
            size_t loff = static_cast<size_t>(l) * kv_layer_bytes;
            k_cache_l = kv_root.subslice(loff, kv_half_bytes);
            v_cache_l = kv_root.subslice(loff + kv_half_bytes, kv_half_bytes);
            WriteKvParams wp{
                static_cast<uint32_t>(T), static_cast<uint32_t>(H), static_cast<uint32_t>(D_h),
                static_cast<uint32_t>(3 * E), static_cast<uint32_t>(E), static_cast<uint32_t>(2 * E),
                static_cast<uint32_t>(kv_max_len_), pos_offset
            };
            size_t total_kv = static_cast<size_t>(T) * H * D_h;
            ctx_.dispatch_1d("plm_write_kv_cache_f32", total_kv, 256,
                             {{qkv, 0}, {k_cache_l, 1}, {v_cache_l, 2}}, &wp, sizeof(wp), 3);
        }

        // 2d. Causal attention + out_proj residual
        if (is_decode_step) {
            int total_len = pos_offset + 1;
            dispatch_decode_attn_kv(ctx_, qkv, k_cache_l, v_cache_l, ctx_f32,
                                    total_len, kv_max_len_, H, D_h, attn_scale);
            if (fast_mode_) {
                dispatch_small_linear_f16w(ctx_, ctx_f32, lw.out_proj_w16, empty_slice, x,
                                           T, E, E, 1.0f, 1.0f);
            } else {
                ctx_.gemm_nt(T, E, E, ctx_f32, lw.out_proj_w, x, 1.0f, 1.0f, false);
            }
        } else if (use_f16_mps) {
            dispatch_flash_attn_causal(ctx_, qkv, work_f16, T, H, D_h, E, attn_scale, true);
            ctx_.gemm_nt(T, E, E, work_f16, lw.out_proj_w16, x, 1.0f, 1.0f, true);
        } else if (use_small_m) {
            dispatch_flash_attn_causal(ctx_, qkv, ctx_f32, T, H, D_h, E, attn_scale, false);
            dispatch_small_linear_f16w(ctx_, ctx_f32, lw.out_proj_w16, empty_slice, x,
                                       T, E, E, 1.0f, 1.0f);
        } else {
            size_t total_elems = static_cast<size_t>(T) * H * D_h;
            TransposeHeadParams tp_q{static_cast<uint32_t>(T), static_cast<uint32_t>(H),
                                     static_cast<uint32_t>(D_h), static_cast<uint32_t>(3 * E), 0};
            TransposeHeadParams tp_k{static_cast<uint32_t>(T), static_cast<uint32_t>(H),
                                     static_cast<uint32_t>(D_h), static_cast<uint32_t>(3 * E),
                                     static_cast<uint32_t>(E)};
            TransposeHeadParams tp_v{static_cast<uint32_t>(T), static_cast<uint32_t>(H),
                                     static_cast<uint32_t>(D_h), static_cast<uint32_t>(3 * E),
                                     static_cast<uint32_t>(2 * E)};
            TransposeHeadParams tp_out{static_cast<uint32_t>(T), static_cast<uint32_t>(H),
                                       static_cast<uint32_t>(D_h), static_cast<uint32_t>(E), 0};
            ctx_.dispatch_1d("plm_transpose_thd_to_htd_f32", total_elems, 256,
                             {{qkv, 0}, {q_h, 1}}, &tp_q, sizeof(tp_q), 2);
            ctx_.dispatch_1d("plm_transpose_thd_to_htd_f32", total_elems, 256,
                             {{qkv, 0}, {k_h, 1}}, &tp_k, sizeof(tp_k), 2);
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
                    0, 0, attn_scale
                };
                uint32_t blocks = (total_rows + 7u) / 8u;
                ctx_.dispatch_grid("plm_attn_softmax_causal_f32", blocks, 1, 1,
                                   256, 1, 1,
                                   {{d_scores, 0}, {empty_slice, 1}}, &sp, sizeof(sp), 2);

                ctx_.gemm_batched(g, false, false, T, D_h, T,
                                  d_scores, score_stride_elems,
                                  v_sub, head_stride_elems,
                                  c_sub, head_stride_elems,
                                  1.0f, 0.0f, false);
            }

            ctx_.dispatch_1d("plm_transpose_htd_to_thd_f32", total_elems, 256,
                             {{ctx_h, 0}, {ctx_f32, 1}}, &tp_out, sizeof(tp_out), 2);
            ctx_.gemm_nt(T, E, E, ctx_f32, lw.out_proj_w, x, 1.0f, 1.0f, false);
        }

        // 2e. Parallel MLP branch on the SAME h_ln / h_f16, accumulated directly into x
        PlmBiasParams mlp_bp{static_cast<uint32_t>(T), static_cast<uint32_t>(I), 1};
        size_t mlp_total = static_cast<size_t>(T) * I;
        if (use_f16_mps) {
            ctx_.gemm_nt(T, I, E, h_f16, lw.fc_in_w16, mlp_h, 1.0f, 0.0f, true);
            ctx_.dispatch_1d("plm_add_bias_gelu_new_f16", mlp_total, 256,
                             {{mlp_h, 0}, {lw.fc_in_b, 1}, {work_f16, 2}}, &mlp_bp, sizeof(mlp_bp), 3);
            ctx_.gemm_nt(T, E, I, work_f16, lw.fc_out_w16, x, 1.0f, 1.0f, true);
            dispatch_add_bias(ctx_, x, lw.fc_out_b, T, E);
        } else if (use_small_m) {
            dispatch_small_linear_f16w(ctx_, h_ln, lw.fc_in_w16, empty_slice, mlp_h, T, I, E, 1.0f, 0.0f);
            ctx_.dispatch_1d("plm_add_bias_gelu_new_f32", mlp_total, 256,
                             {{mlp_h, 0}, {lw.fc_in_b, 1}, {mlp_h, 2}}, &mlp_bp, sizeof(mlp_bp), 3);
            dispatch_small_linear_f16w(ctx_, mlp_h, lw.fc_out_w16, lw.fc_out_b, x, T, E, I, 1.0f, 1.0f);
        } else {
            ctx_.gemm_nt(T, I, E, h_ln, lw.fc_in_w, mlp_h, 1.0f, 0.0f, false);
            ctx_.dispatch_1d("plm_add_bias_gelu_new_f32", mlp_total, 256,
                             {{mlp_h, 0}, {lw.fc_in_b, 1}, {mlp_h, 2}}, &mlp_bp, sizeof(mlp_bp), 3);
            ctx_.gemm_nt(T, E, I, mlp_h, lw.fc_out_w, x, 1.0f, 1.0f, false);
            dispatch_add_bias(ctx_, x, lw.fc_out_b, T, E);
        }

        if (capture_layer == l + 1 && capture_layer < cfg_.n_layer && d_out_hidden.valid()) {
            ctx_.copy(d_out_hidden, x, static_cast<size_t>(T) * E * sizeof(float));
        }
    }

    // 3. Final LayerNorm (ln_f)
    metal::MetalSlice last_norm =
        (capture_layer < 0 || capture_layer >= cfg_.n_layer) && d_out_hidden.valid()
            ? d_out_hidden
            : qkv;
    dispatch_layernorm(ctx_, x, ln_f_w_, ln_f_b_, last_norm, T, E, E, E, 0, eps, false);

    // 4. Optional LM head (Linear with bias -> [T, V])
    if (want_logits && d_out_logits.valid()) {
        if (use_f16_mps && ((V & 3) == 0)) {
            ctx_.cast_f32_to_f16(last_norm, h_f16, static_cast<size_t>(T) * E);
            ctx_.gemm_nt(T, V, E, h_f16, lm_head_w16_, d_out_logits, 1.0f, 0.0f, true);
            dispatch_add_bias(ctx_, d_out_logits, lm_head_b_, T, V);
        } else if (use_small_m) {
            dispatch_small_linear_f16w(ctx_, last_norm, lm_head_w16_, lm_head_b_, d_out_logits,
                                       T, V, E, 1.0f, 0.0f);
        } else {
            ctx_.gemm_nt(T, V, E, last_norm, lm_head_w_, d_out_logits, 1.0f, 0.0f, false);
            dispatch_add_bias(ctx_, d_out_logits, lm_head_b_, T, V);
        }
    }
}

void ProGen2Engine::forward(const std::vector<int32_t>& ids,
                            bool want_logits,
                            int capture_layer,
                            std::vector<float>& out_hidden,
                            std::vector<float>* out_logits) {
    if (!loaded_) throw std::runtime_error("ProGen2Engine::forward called before load_weights");
    int T = static_cast<int>(ids.size());
    if (T <= 0) throw std::runtime_error("ProGen2Engine::forward requires non-empty token ids");

    int norm_layer = (capture_layer < 0 || capture_layer >= cfg_.n_layer) ? cfg_.n_layer : capture_layer;

    size_t need = estimate_scratch_bytes(T, want_logits);
    arena_.reserve(need);
    arena_.reset();

    auto d_ids = arena_.alloc<int32_t>(static_cast<size_t>(T));
    auto d_out_hidden = arena_.alloc<float>(static_cast<size_t>(T) * cfg_.embed_dim);
    metal::MetalSlice d_out_logits = want_logits
                                         ? arena_.alloc<float>(static_cast<size_t>(T) * cfg_.vocab_size)
                                         : metal::MetalSlice{};

    std::memcpy(d_ids.ptr<int32_t>(), ids.data(), static_cast<size_t>(T) * sizeof(int32_t));

    ctx_.begin_batch();
    run_step_kernels(T, 0, d_ids, want_logits, norm_layer, false, d_out_hidden, d_out_logits);
    ctx_.commit_and_wait();
    ++batch_stats_.hits;

    out_hidden.resize(static_cast<size_t>(T) * cfg_.embed_dim);
    std::memcpy(out_hidden.data(), d_out_hidden.ptr<float>(), out_hidden.size() * sizeof(float));
    if (want_logits && out_logits) {
        out_logits->resize(static_cast<size_t>(T) * cfg_.vocab_size);
        std::memcpy(out_logits->data(), d_out_logits.ptr<float>(), out_logits->size() * sizeof(float));
    }
}

std::vector<float> ProGen2Engine::embed_sequence(const std::string& seq,
                                                 int layer,
                                                 const std::string& pool,
                                                 bool add_bos_eos,
                                                 int* out_len) {
    std::string text = seq;
    bool wrapped = false;
    if (add_bos_eos && !text.empty() && text[0] != '1' && text[0] != '2') {
        text = "1" + text + "2";
        wrapped = true;
    }
    auto ids = ProGen2Tokenizer::encode(text);
    int T = static_cast<int>(ids.size());
    int start_idx = (wrapped && T >= 2) ? 1 : 0;
    int end_idx = (wrapped && T >= 2) ? (T - 1) : T;
    int L = std::max(0, end_idx - start_idx);
    if (out_len) *out_len = L;

    std::vector<float> hidden;
    forward(ids, false, layer, hidden, nullptr);
    int E = cfg_.embed_dim;

    if (pool == "last") {
        int last_pos = std::max(0, T - 1);
        return std::vector<float>(hidden.begin() + static_cast<size_t>(last_pos) * E,
                                  hidden.begin() + static_cast<size_t>(last_pos + 1) * E);
    }
    if (pool == "none") {
        if (L == 0) return {};
        return std::vector<float>(hidden.begin() + static_cast<size_t>(start_idx) * E,
                                  hidden.begin() + static_cast<size_t>(end_idx) * E);
    }
    if (pool == "mean") {
        std::vector<float> avg(E, 0.0f);
        if (L == 0) return avg;
        for (int i = start_idx; i < end_idx; ++i) {
            const float* row = hidden.data() + static_cast<size_t>(i) * E;
            for (int d = 0; d < E; ++d) avg[d] += row[d];
        }
        float inv = 1.0f / static_cast<float>(L);
        for (int d = 0; d < E; ++d) avg[d] *= inv;
        return avg;
    }
    throw std::runtime_error("Unknown ProGen2 pool mode: " + pool + " (expected mean|last|none)");
}

ProGen2ScoreResult ProGen2Engine::score_single_direction(const std::string& raw_text,
                                                         const std::string& orig_seq) {
    auto ids = ProGen2Tokenizer::encode(raw_text);
    int T = static_cast<int>(ids.size());
    ProGen2ScoreResult res;
    res.sequence = orig_seq;
    if (T < 2) return res;

    std::vector<float> hidden, logits;
    forward(ids, true, -1, hidden, &logits);
    int V = cfg_.vocab_size;

    res.length = T - 1;
    res.per_position_log_probs.resize(T - 1);
    for (int t = 0; t < T - 1; ++t) {
        double lp = log_softmax_at(logits.data() + static_cast<size_t>(t) * V, V, ids[t + 1]);
        res.per_position_log_probs[t] = lp;
        res.sum_log_prob += lp;
    }
    res.mean_log_prob = res.sum_log_prob / static_cast<double>(T - 1);
    res.perplexity = std::exp(-res.mean_log_prob);
    return res;
}

ProGen2ScoreResult ProGen2Engine::score_sequence(const std::string& seq,
                                                 bool bidirectional,
                                                 bool add_bos_eos) {
    std::string fwd_text = seq;
    if (add_bos_eos && !fwd_text.empty() && fwd_text[0] != '1' && fwd_text[0] != '2') {
        fwd_text = "1" + fwd_text + "2";
    }
    auto fwd = score_single_direction(fwd_text, seq);
    if (!bidirectional) return fwd;

    std::string core = ProGen2Tokenizer::strip_to_aa(seq);
    std::string rev_core(core.rbegin(), core.rend());
    std::string rev_text = "2" + rev_core + "1";
    auto rev = score_single_direction(rev_text, seq);

    ProGen2ScoreResult avg;
    avg.sequence = seq;
    avg.length = fwd.length;
    avg.sum_log_prob = 0.5 * (fwd.sum_log_prob + rev.sum_log_prob);
    avg.mean_log_prob = 0.5 * (fwd.mean_log_prob + rev.mean_log_prob);
    avg.perplexity = std::exp(-avg.mean_log_prob);
    avg.per_position_log_probs = fwd.per_position_log_probs;
    return avg;
}

std::vector<ProGen2GenerateSample> ProGen2Engine::generate(const ProGen2GenerateOptions& opts) {
    if (!loaded_) throw std::runtime_error("ProGen2Engine::generate called before load_weights");
    if (opts.num_samples < 1 || opts.num_samples > 256) {
        throw std::runtime_error("num_samples must be in [1, 256]");
    }
    if (opts.max_new_tokens < 1) {
        throw std::runtime_error("max_new_tokens must be >= 1");
    }

    std::string prompt = opts.prompt.empty() ? "1" : opts.prompt;
    auto prompt_ids = ProGen2Tokenizer::encode(prompt);
    if (prompt_ids.empty()) prompt_ids.push_back(ProGen2Tokenizer::kDirNId);

    int P = static_cast<int>(prompt_ids.size());
    int max_total = P + opts.max_new_tokens;
    int32_t terminal_dir = (prompt_ids[0] == ProGen2Tokenizer::kDirCId)
                               ? ProGen2Tokenizer::kDirNId
                               : ProGen2Tokenizer::kDirCId;

    ensure_kv_cache(max_total);
    arena_.reserve(estimate_scratch_bytes(std::max(P, 1), true));

    std::mt19937 rng(opts.seed);
    std::vector<ProGen2GenerateSample> results;
    results.reserve(opts.num_samples);
    std::vector<float> host_logits(cfg_.vocab_size);
    const metal::MetalSlice empty_slice{};

    for (int s = 0; s < opts.num_samples; ++s) {
        ProGen2GenerateSample samp;
        samp.sample_idx = s;
        samp.token_ids = prompt_ids;

        // 1. Prefill prompt and populate KV cache [0..P-1]
        arena_.reset();
        auto d_ids = arena_.alloc<int32_t>(static_cast<size_t>(P));
        auto d_logits_prefill = arena_.alloc<float>(static_cast<size_t>(P) * cfg_.vocab_size);
        std::memcpy(d_ids.ptr<int32_t>(), prompt_ids.data(), static_cast<size_t>(P) * sizeof(int32_t));

        ctx_.begin_batch();
        run_step_kernels(P, 0, d_ids, true, cfg_.n_layer, true, empty_slice, d_logits_prefill);
        ctx_.commit_and_wait();
        ++batch_stats_.hits;

        std::memcpy(host_logits.data(),
                    d_logits_prefill.ptr<float>() + static_cast<size_t>(P - 1) * cfg_.vocab_size,
                    static_cast<size_t>(cfg_.vocab_size) * sizeof(float));

        // 2. Autoregressive incremental decode loop
        double sum_lp = 0.0;
        int n_gen = 0;
        for (int step = 0; step < opts.max_new_tokens; ++step) {
            double lp = 0.0;
            int32_t next_id = sample_next_token(
                host_logits.data(), cfg_.vocab_size,
                opts.temperature, opts.top_p, opts.top_k, opts.greedy, rng, &lp);
            samp.token_ids.push_back(next_id);
            sum_lp += lp;
            ++n_gen;

            if (opts.stop_on_terminal &&
                (next_id == ProGen2Tokenizer::kEosId || next_id == terminal_dir)) {
                break;
            }
            if (step + 1 == opts.max_new_tokens) break;

            int pos = P + step;
            arena_.reset();
            auto d_tok = arena_.alloc<int32_t>(1);
            auto d_logits_step = arena_.alloc<float>(static_cast<size_t>(cfg_.vocab_size));
            *d_tok.ptr<int32_t>() = next_id;

            ctx_.begin_batch();
            run_step_kernels(1, pos, d_tok, true, cfg_.n_layer, true, empty_slice, d_logits_step);
            ctx_.commit_and_wait();
            ++batch_stats_.hits;

            std::memcpy(host_logits.data(), d_logits_step.ptr<float>(),
                        static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
        }

        samp.num_generated = n_gen;
        samp.sum_log_prob = sum_lp;
        samp.mean_log_prob = (n_gen > 0) ? (sum_lp / static_cast<double>(n_gen)) : 0.0;
        samp.perplexity = (n_gen > 0) ? std::exp(-samp.mean_log_prob) : 1.0;
        samp.raw_text = ProGen2Tokenizer::decode(samp.token_ids, false);
        samp.sequence = ProGen2Tokenizer::decode(samp.token_ids, true);
        results.push_back(std::move(samp));
    }

    return results;
}

void ProGen2Engine::verify_kv_greedy(const std::vector<int32_t>& prompt_ids,
                                     int num_steps,
                                     std::vector<int32_t>& out_gen_ids,
                                     std::vector<float>& out_step_logits) {
    if (!loaded_) throw std::runtime_error("ProGen2Engine::verify_kv_greedy called before load_weights");
    int P = static_cast<int>(prompt_ids.size());
    if (P <= 0 || num_steps <= 0) throw std::runtime_error("Invalid prompt/num_steps");

    ensure_kv_cache(P + num_steps);
    arena_.reserve(estimate_scratch_bytes(std::max(P, 1), true));

    int V = cfg_.vocab_size;
    out_gen_ids.clear();
    out_gen_ids.reserve(num_steps);
    out_step_logits.resize(static_cast<size_t>(num_steps) * V);
    std::vector<float> cur_logits(V);
    const metal::MetalSlice empty_slice{};

    // Prefill prompt into KV cache
    arena_.reset();
    auto d_ids = arena_.alloc<int32_t>(static_cast<size_t>(P));
    auto d_logits_prefill = arena_.alloc<float>(static_cast<size_t>(P) * V);
    std::memcpy(d_ids.ptr<int32_t>(), prompt_ids.data(), static_cast<size_t>(P) * sizeof(int32_t));

    ctx_.begin_batch();
    run_step_kernels(P, 0, d_ids, true, cfg_.n_layer, true, empty_slice, d_logits_prefill);
    ctx_.commit_and_wait();
    ++batch_stats_.hits;

    std::memcpy(cur_logits.data(),
                d_logits_prefill.ptr<float>() + static_cast<size_t>(P - 1) * V,
                static_cast<size_t>(V) * sizeof(float));

    for (int step = 0; step < num_steps; ++step) {
        std::memcpy(out_step_logits.data() + static_cast<size_t>(step) * V,
                    cur_logits.data(), static_cast<size_t>(V) * sizeof(float));
        int best = 0;
        for (int i = 1; i < V; ++i) {
            if (cur_logits[i] > cur_logits[best]) best = i;
        }
        out_gen_ids.push_back(best);
        if (step + 1 == num_steps) break;

        int pos = P + step;
        arena_.reset();
        auto d_tok = arena_.alloc<int32_t>(1);
        auto d_logits_step = arena_.alloc<float>(static_cast<size_t>(V));
        *d_tok.ptr<int32_t>() = best;

        ctx_.begin_batch();
        run_step_kernels(1, pos, d_tok, true, cfg_.n_layer, true, empty_slice, d_logits_step);
        ctx_.commit_and_wait();
        ++batch_stats_.hits;

        std::memcpy(cur_logits.data(), d_logits_step.ptr<float>(),
                    static_cast<size_t>(V) * sizeof(float));
    }
}

size_t ProGen2Engine::trim_scratch() {
    size_t kv_reclaimed = kv_cache_buf_.bytes;
    release_kv_cache();
    arena_.reset();
    return kv_reclaimed + arena_.trim_physical(0);
}

}  // namespace plm
}  // namespace vprot
