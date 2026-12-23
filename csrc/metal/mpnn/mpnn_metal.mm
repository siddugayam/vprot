#include "mpnn_metal.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace vprot {
namespace metal {
extern const char* MPNN_METAL_MSL;
}  // namespace metal
}  // namespace vprot

namespace vprot {
namespace mpnn {

using namespace vprot::metal;

namespace {

constexpr float kLnEps = 1e-5f;

inline MetalSlice as_slice(const MetalBuffer& b) {
    return MetalSlice{b.mtl_buf, b.cpu_ptr, 0, b.bytes};
}

struct LayerNormParams {
    uint32_t rows;
    uint32_t D;
    float eps;
    int32_t has_gamma;
    int32_t has_beta;
    int32_t has_mask;
};

struct MpnnCbParams {
    int32_t L;
};

struct MpnnKnnParams {
    int32_t L;
    int32_t K;
};

struct MpnnShapeParams {
    int32_t B;
    int32_t L;
    int32_t K;
    int32_t H;
    int32_t t_;
    int32_t has_mask;
    float inv_scale;
    float inv_temp;
};

struct MpnnSampleStepParams {
    float inv_temp;
    int32_t greedy;
    int32_t has_uniforms;
    int32_t has_all_logits;
    int32_t t_;
    int32_t B;
    int32_t L;
    int32_t H;
};

struct MpnnAccumParams {
    float scale;
    int32_t B;
};

struct MpnnMultistateChooseParams {
    float inv_temp;
    int32_t greedy;
    int32_t has_uniforms;
    int32_t g;
    int32_t B;
    int32_t G;
};

}  // namespace

ProteinMPNNEngine::ProteinMPNNEngine() {
    ctx_.register_source("mpnn_metal", MPNN_METAL_MSL, true);
}

ProteinMPNNEngine::~ProteinMPNNEngine() = default;

void ProteinMPNNEngine::load_weights(const std::string& cudw_path, const MpnnConfig& cfg) {
    cfg_ = cfg;
    slab_.load(cudw_path);
    bool build_f16 = (cfg_.precision == PrecisionMode::Fast);
    if (build_f16) {
        slab_.build_f16_shadow();
    }

    auto f16_or_empty = [&](const std::string& name) -> MetalSlice {
        return build_f16 ? slab_.f16(name) : MetalSlice{};
    };

    w_.pos_w = slab_.f32("features.embeddings.linear.weight");
    w_.pos_b = slab_.f32("features.embeddings.linear.bias");
    w_.edge_emb_w = slab_.f32("features.edge_embedding.weight");
    w_.edge_emb_w16 = f16_or_empty("features.edge_embedding.weight");
    w_.norm_edges_w = slab_.f32("features.norm_edges.weight");
    w_.norm_edges_b = slab_.f32("features.norm_edges.bias");
    w_.W_e_w = slab_.f32("W_e.weight");
    w_.W_e_w16 = f16_or_empty("W_e.weight");
    w_.W_e_b = slab_.f32("W_e.bias");
    w_.W_s_w = slab_.f32("W_s.weight");
    w_.W_out_w = slab_.f32("W_out.weight");
    w_.W_out_b = slab_.f32("W_out.bias");

    w_.enc.resize(cfg_.num_encoder_layers);
    for (int l = 0; l < cfg_.num_encoder_layers; ++l) {
        std::string p = "encoder_layers." + std::to_string(l) + ".";
        auto& e = w_.enc[l];
        e.W1_w = slab_.f32(p + "W1.weight");
        e.W1_w16 = f16_or_empty(p + "W1.weight");
        e.W1_b = slab_.f32(p + "W1.bias");
        e.W2_w = slab_.f32(p + "W2.weight");
        e.W2_w16 = f16_or_empty(p + "W2.weight");
        e.W2_b = slab_.f32(p + "W2.bias");
        e.W3_w = slab_.f32(p + "W3.weight");
        e.W3_w16 = f16_or_empty(p + "W3.weight");
        e.W3_b = slab_.f32(p + "W3.bias");
        e.W11_w = slab_.f32(p + "W11.weight");
        e.W11_w16 = f16_or_empty(p + "W11.weight");
        e.W11_b = slab_.f32(p + "W11.bias");
        e.W12_w = slab_.f32(p + "W12.weight");
        e.W12_w16 = f16_or_empty(p + "W12.weight");
        e.W12_b = slab_.f32(p + "W12.bias");
        e.W13_w = slab_.f32(p + "W13.weight");
        e.W13_w16 = f16_or_empty(p + "W13.weight");
        e.W13_b = slab_.f32(p + "W13.bias");
        e.norm1_w = slab_.f32(p + "norm1.weight");
        e.norm1_b = slab_.f32(p + "norm1.bias");
        e.norm2_w = slab_.f32(p + "norm2.weight");
        e.norm2_b = slab_.f32(p + "norm2.bias");
        e.norm3_w = slab_.f32(p + "norm3.weight");
        e.norm3_b = slab_.f32(p + "norm3.bias");
        e.dense_in_w = slab_.f32(p + "dense.W_in.weight");
        e.dense_in_w16 = f16_or_empty(p + "dense.W_in.weight");
        e.dense_in_b = slab_.f32(p + "dense.W_in.bias");
        e.dense_out_w = slab_.f32(p + "dense.W_out.weight");
        e.dense_out_w16 = f16_or_empty(p + "dense.W_out.weight");
        e.dense_out_b = slab_.f32(p + "dense.W_out.bias");
    }

    w_.dec.resize(cfg_.num_decoder_layers);
    for (int l = 0; l < cfg_.num_decoder_layers; ++l) {
        std::string p = "decoder_layers." + std::to_string(l) + ".";
        auto& d = w_.dec[l];
        d.W1_w = slab_.f32(p + "W1.weight");
        d.W1_w16 = f16_or_empty(p + "W1.weight");
        d.W1_b = slab_.f32(p + "W1.bias");
        d.W2_w = slab_.f32(p + "W2.weight");
        d.W2_w16 = f16_or_empty(p + "W2.weight");
        d.W2_b = slab_.f32(p + "W2.bias");
        d.W3_w = slab_.f32(p + "W3.weight");
        d.W3_w16 = f16_or_empty(p + "W3.weight");
        d.W3_b = slab_.f32(p + "W3.bias");
        d.norm1_w = slab_.f32(p + "norm1.weight");
        d.norm1_b = slab_.f32(p + "norm1.bias");
        d.norm2_w = slab_.f32(p + "norm2.weight");
        d.norm2_b = slab_.f32(p + "norm2.bias");
        d.dense_in_w = slab_.f32(p + "dense.W_in.weight");
        d.dense_in_w16 = f16_or_empty(p + "dense.W_in.weight");
        d.dense_in_b = slab_.f32(p + "dense.W_in.bias");
        d.dense_out_w = slab_.f32(p + "dense.W_out.weight");
        d.dense_out_w16 = f16_or_empty(p + "dense.W_out.weight");
        d.dense_out_b = slab_.f32(p + "dense.W_out.bias");
    }
}

size_t ProteinMPNNEngine::arena_budget_bytes() const {
    size_t max_buf = ctx_.max_buffer_length();
    if (max_buf == 0) max_buf = 1ULL << 31;
    size_t rec_ws = ctx_.recommended_working_set_bytes();
    if (rec_ws == 0) rec_ws = max_buf;

    size_t hard_cap = (max_buf / 8) * 7;
    if (const char* env = std::getenv("VPROT_METAL_MAX_ARENA_BYTES")) {
        char* end = nullptr;
        unsigned long long parsed = std::strtoull(env, &end, 10);
        if (end && end != env && parsed > 0) {
            return std::min(static_cast<size_t>(parsed), hard_cap);
        }
    }
    size_t budget = std::min(max_buf / 2, rec_ws / 3);
    budget = std::max<size_t>(budget, 64ULL << 20);
    return std::min(budget, hard_cap);
}

int ProteinMPNNEngine::choose_batch_chunk(int B,
                                          size_t per_seq_dec_bytes,
                                          size_t per_seq_f16_bytes,
                                          size_t extra_per_seq_bytes) const {
    if (B <= 1) return B;
    constexpr size_t kDecPad = 262144;
    constexpr size_t kF16Pad = 65536;
    size_t max_buf = ctx_.max_buffer_length();
    if (max_buf == 0) max_buf = 1ULL << 31;
    size_t hard_single = (max_buf / 16) * 15;

    size_t budget = arena_budget_bytes();
    size_t fixed_pad = kDecPad + kF16Pad;
    size_t avail = (budget > fixed_pad) ? (budget - fixed_pad) : 0;
    size_t per_seq_total = per_seq_dec_bytes + per_seq_f16_bytes + extra_per_seq_bytes;

    size_t max_b = static_cast<size_t>(B);
    if (per_seq_total > 0) {
        max_b = std::min(max_b, avail / per_seq_total);
    }
    if (per_seq_dec_bytes > 0 && hard_single > kDecPad) {
        max_b = std::min(max_b, (hard_single - kDecPad) / per_seq_dec_bytes);
    }
    if (per_seq_f16_bytes > 0 && hard_single > kF16Pad) {
        max_b = std::min(max_b, (hard_single - kF16Pad) / per_seq_f16_bytes);
    }
    return static_cast<int>(std::clamp<size_t>(max_b, 1, static_cast<size_t>(B)));
}

void ProteinMPNNEngine::ensure_enc_capacity(int L, int K) {
    if (L <= enc_cap_L_ && K <= enc_cap_K_) return;
    int H = cfg_.hidden_dim;
    enc_h_V_buf_.allocate(static_cast<size_t>(L) * H * sizeof(float));
    enc_h_E_buf_.allocate(static_cast<size_t>(L) * K * H * sizeof(float));
    enc_E_idx_buf_.allocate(static_cast<size_t>(L) * K * sizeof(int32_t));
    enc_mask_buf_.allocate(static_cast<size_t>(L) * sizeof(float));

    size_t scratch_floats =
        static_cast<size_t>(L) * 12 +
        static_cast<size_t>(L) * 3 +
        static_cast<size_t>(L) * L +
        static_cast<size_t>(L) * K * 2 +
        static_cast<size_t>(L) * 2 +
        static_cast<size_t>(L) * K * 416 +
        static_cast<size_t>(L) * K * H * 3 +
        static_cast<size_t>(L) * H * 8 +
        8192;
    enc_arena_.reserve(scratch_floats * sizeof(float) + 131072);
    f16_arena_.reserve(static_cast<size_t>(L) * K * 416 * sizeof(uint16_t) + 65536);
    enc_cap_L_ = L;
    enc_cap_K_ = K;
}

void ProteinMPNNEngine::ensure_parallel_dec_capacity(int B, int L, int K) {
    int H = cfg_.hidden_dim;
    size_t BL = static_cast<size_t>(B) * L;
    size_t BLK = BL * std::max(K, 1);
    size_t scratch_floats =
        BL * (4 + 42 + 8 * static_cast<size_t>(H)) +
        BLK * (6 * static_cast<size_t>(H)) +
        8192;
    dec_arena_.reserve(scratch_floats * sizeof(float) + 262144);
    if (cfg_.precision == PrecisionMode::Fast) {
        f16_arena_.reserve(BLK * (4 * static_cast<size_t>(H)) * sizeof(uint16_t) + 65536);
    }
}

void ProteinMPNNEngine::ensure_step_dec_capacity(int B, int L, int K) {
    int H = cfg_.hidden_dim;
    size_t BL = static_cast<size_t>(B) * L;
    size_t BK = static_cast<size_t>(B) * std::max(K, 1);
    size_t scratch_floats =
        BL * (48 + static_cast<size_t>(cfg_.num_decoder_layers + 2) * H) +
        BK * (6 * static_cast<size_t>(H)) +
        static_cast<size_t>(B) * (8 * static_cast<size_t>(H) + 32) +
        8192;
    dec_arena_.reserve(scratch_floats * sizeof(float) + 262144);
    if (cfg_.precision == PrecisionMode::Fast) {
        f16_arena_.reserve(BK * (4 * static_cast<size_t>(H)) * sizeof(uint16_t) + 65536);
    }
}

void ProteinMPNNEngine::run_linear(const MetalSlice& x,
                                   const MetalSlice& w_f32,
                                   const MetalSlice* w_f16,
                                   const MetalSlice* b,
                                   const MetalSlice& y,
                                   int M, int N, int K, bool with_gelu) {
    ctx_.linear(M, N, K, x, w_f32, w_f16, b, y, cfg_.precision,
                (cfg_.precision == PrecisionMode::Fast) ? &f16_arena_ : nullptr,
                with_gelu ? 2 : 0, 0.0f);
}

void ProteinMPNNEngine::run_layernorm(const MetalSlice& x,
                                      const MetalSlice& gamma,
                                      const MetalSlice& beta,
                                      const MetalSlice& y,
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
                       {{x, 0}, {gamma, 1}, {beta, 2}, {y, 3}},
                       &p, sizeof(p), 4,
                       threads * sizeof(float));
}

void ProteinMPNNEngine::run_residual_layernorm(const MetalSlice& a,
                                               const MetalSlice& b,
                                               const MetalSlice& gamma,
                                               const MetalSlice& beta,
                                               const MetalSlice* row_mask,
                                               const MetalSlice& y,
                                               int rows, int D) {
    uint32_t threads = 128;
    while (static_cast<int>(threads) < D && threads < 512) threads <<= 1;
    MetalSlice mask_s = (row_mask && row_mask->valid()) ? *row_mask : MetalSlice{};
    LayerNormParams p{
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(D),
        kLnEps,
        gamma.valid() ? 1 : 0,
        beta.valid() ? 1 : 0,
        mask_s.valid() ? 1 : 0,
    };
    ctx_.dispatch_grid("residual_layernorm_f32_kernel",
                       static_cast<uint32_t>(rows), 1, 1,
                       threads, 1, 1,
                       {{a, 0}, {b, 1}, {gamma, 2}, {beta, 3}, {mask_s, 4}, {y, 5}},
                       &p, sizeof(p), 6,
                       threads * sizeof(float));
}

void ProteinMPNNEngine::run_ffn_residual_ln(const MetalSlice& h_in,
                                            const MetalSlice& w_in, const MetalSlice& w_in16,
                                            const MetalSlice& b_in,
                                            const MetalSlice& w_out, const MetalSlice& w_out16,
                                            const MetalSlice& b_out,
                                            const MetalSlice& ln_w, const MetalSlice& ln_b,
                                            const MetalSlice* row_mask,
                                            const MetalSlice& scratch_ff,
                                            const MetalSlice& scratch_dh,
                                            const MetalSlice& h_out,
                                            int rows, int H) {
    run_linear(h_in, w_in, &w_in16, &b_in, scratch_ff, rows, 4 * H, H, true);
    run_linear(scratch_ff, w_out, &w_out16, &b_out, scratch_dh, rows, H, 4 * H, false);
    run_residual_layernorm(h_in, scratch_dh, ln_w, ln_b, row_mask, h_out, rows, H);
}

void ProteinMPNNEngine::encode_backbone(int L,
                                        const float* X_host,
                                        const float* mask_host,
                                        const int32_t* residue_idx_host,
                                        const int32_t* chain_labels_host) {
    int K = std::min(cfg_.top_k, L);
    int H = cfg_.hidden_dim;
    ensure_enc_capacity(L, K);
    enc_arena_.reset();
    f16_arena_.reset();

    auto d_X = enc_arena_.alloc<float>(static_cast<size_t>(L) * 12);
    auto d_Cb = enc_arena_.alloc<float>(static_cast<size_t>(L) * 3);
    auto d_res_idx = enc_arena_.alloc<int32_t>(L);
    auto d_chain_lbl = enc_arena_.alloc<int32_t>(L);
    auto d_D_work = enc_arena_.alloc<float>(static_cast<size_t>(L) * L);
    auto d_D_nb = enc_arena_.alloc<float>(static_cast<size_t>(L) * K);
    auto d_mask_attend = enc_arena_.alloc<float>(static_cast<size_t>(L) * K);
    auto d_E_raw = enc_arena_.alloc<float>(static_cast<size_t>(L) * K * 416);
    auto d_E_tmp = enc_arena_.alloc<float>(static_cast<size_t>(L) * K * H);
    auto d_E_norm = enc_arena_.alloc<float>(static_cast<size_t>(L) * K * H);
    auto d_msg1 = enc_arena_.alloc<float>(static_cast<size_t>(L) * K * H);
    auto d_dh = enc_arena_.alloc<float>(static_cast<size_t>(L) * H);
    auto d_hV_tmp = enc_arena_.alloc<float>(static_cast<size_t>(L) * H);
    auto d_ff = enc_arena_.alloc<float>(static_cast<size_t>(L) * 4 * H);

    auto s_hV = as_slice(enc_h_V_buf_);
    auto s_hE = as_slice(enc_h_E_buf_);
    auto s_E_idx = as_slice(enc_E_idx_buf_);
    auto s_mask = as_slice(enc_mask_buf_);

    // Zero-copy host writes directly into shared unified-memory Metal buffers
    std::memcpy(d_X.cpu_ptr, X_host, static_cast<size_t>(L) * 12 * sizeof(float));
    std::memcpy(s_mask.cpu_ptr, mask_host, static_cast<size_t>(L) * sizeof(float));
    std::memcpy(d_res_idx.cpu_ptr, residue_idx_host, static_cast<size_t>(L) * sizeof(int32_t));
    std::memcpy(d_chain_lbl.cpu_ptr, chain_labels_host, static_cast<size_t>(L) * sizeof(int32_t));

    ctx_.begin_batch();

    // 1. ProteinFeatures
    MpnnCbParams cbp{L};
    ctx_.dispatch_1d("mpnn_compute_cb_kernel", L, 256, {{d_X, 0}, {d_Cb, 1}}, &cbp, sizeof(cbp), 2);

    MpnnKnnParams knnp{L, K};
    ctx_.dispatch_grid("mpnn_knn_ca_kernel", static_cast<uint32_t>(L), 1, 1, 256, 1, 1,
                       {{d_X, 0}, {s_mask, 1}, {d_D_work, 2}, {d_D_nb, 3}, {s_E_idx, 4}, {d_mask_attend, 5}},
                       &knnp, sizeof(knnp), 6);

    ctx_.dispatch_1d("mpnn_build_edge_features_kernel", static_cast<size_t>(L) * K, 256,
                     {{d_X, 0}, {d_Cb, 1}, {d_D_nb, 2}, {s_E_idx, 3}, {d_res_idx, 4},
                      {d_chain_lbl, 5}, {w_.pos_w, 6}, {w_.pos_b, 7}, {d_E_raw, 8}},
                     &knnp, sizeof(knnp), 9);

    int LK = L * K;
    run_linear(d_E_raw, w_.edge_emb_w, &w_.edge_emb_w16, nullptr, d_E_tmp, LK, H, 416, false);
    run_layernorm(d_E_tmp, w_.norm_edges_w, w_.norm_edges_b, d_E_norm, LK, H);

    ctx_.fill_zero(s_hV, static_cast<size_t>(L) * H * sizeof(float));
    run_linear(d_E_norm, w_.W_e_w, &w_.W_e_w16, &w_.W_e_b, s_hE, LK, H, H, false);

    // 2. Encoder layers
    auto d_hEV = d_E_raw;
    float inv_scale = 1.0f / cfg_.scale;
    for (int l = 0; l < cfg_.num_encoder_layers; ++l) {
        const auto& e = w_.enc[l];
        MpnnShapeParams sp{1, L, K, H, 0, 1, inv_scale, 0.0f};

        ctx_.dispatch_1d("mpnn_gather_enc_hEV_kernel", static_cast<size_t>(LK) * H, 256,
                         {{s_hV, 0}, {s_hE, 1}, {s_E_idx, 2}, {d_hEV, 3}},
                         &sp, sizeof(sp), 4);
        run_linear(d_hEV, e.W1_w, &e.W1_w16, &e.W1_b, d_msg1, LK, H, 3 * H, true);
        run_linear(d_msg1, e.W2_w, &e.W2_w16, &e.W2_b, d_E_tmp, LK, H, H, true);
        run_linear(d_E_tmp, e.W3_w, &e.W3_w16, &e.W3_b, d_msg1, LK, H, H, false);

        ctx_.dispatch_1d("mpnn_sum_messages_kernel", static_cast<size_t>(L) * H, 256,
                         {{d_msg1, 0}, {d_mask_attend, 1}, {d_dh, 2}},
                         &sp, sizeof(sp), 3);
        run_residual_layernorm(s_hV, d_dh, e.norm1_w, e.norm1_b, nullptr, d_hV_tmp, L, H);

        run_ffn_residual_ln(d_hV_tmp,
                            e.dense_in_w, e.dense_in_w16, e.dense_in_b,
                            e.dense_out_w, e.dense_out_w16, e.dense_out_b,
                            e.norm2_w, e.norm2_b, &s_mask,
                            d_ff, d_dh, s_hV, L, H);

        ctx_.dispatch_1d("mpnn_gather_enc_hEV_kernel", static_cast<size_t>(LK) * H, 256,
                         {{s_hV, 0}, {s_hE, 1}, {s_E_idx, 2}, {d_hEV, 3}},
                         &sp, sizeof(sp), 4);
        run_linear(d_hEV, e.W11_w, &e.W11_w16, &e.W11_b, d_msg1, LK, H, 3 * H, true);
        run_linear(d_msg1, e.W12_w, &e.W12_w16, &e.W12_b, d_E_tmp, LK, H, H, true);
        run_linear(d_E_tmp, e.W13_w, &e.W13_w16, &e.W13_b, d_msg1, LK, H, H, false);

        run_residual_layernorm(s_hE, d_msg1, e.norm3_w, e.norm3_b, nullptr, d_E_norm, LK, H);
        ctx_.copy(s_hE, d_E_norm, static_cast<size_t>(LK) * H * sizeof(float));
    }

    ctx_.commit_and_wait();
    enc_L_ = L;
    enc_K_ = K;
}

void ProteinMPNNEngine::copy_encoded_to_host(std::vector<float>& h_V,
                                             std::vector<float>& h_E,
                                             std::vector<int32_t>& E_idx) const {
    int L = enc_L_;
    int K = enc_K_;
    int H = cfg_.hidden_dim;
    h_V.resize(static_cast<size_t>(L) * H);
    h_E.resize(static_cast<size_t>(L) * K * H);
    E_idx.resize(static_cast<size_t>(L) * K);
    std::memcpy(h_V.data(), enc_h_V_buf_.cpu_ptr, h_V.size() * sizeof(float));
    std::memcpy(h_E.data(), enc_h_E_buf_.cpu_ptr, h_E.size() * sizeof(float));
    std::memcpy(E_idx.data(), enc_E_idx_buf_.cpu_ptr, E_idx.size() * sizeof(int32_t));
}

void ProteinMPNNEngine::forward_log_probs(int B,
                                          const int32_t* S_host,
                                          const int32_t* decoding_order_host,
                                          float* out_log_probs_host) {
    if (B <= 0 || enc_L_ <= 0) return;
    int L = enc_L_;
    int K = std::max(enc_K_, 1);
    int H = cfg_.hidden_dim;
    size_t per_b_dec =
        (static_cast<size_t>(L) * (46 + 8 * static_cast<size_t>(H)) +
         static_cast<size_t>(L) * K * (6 * static_cast<size_t>(H))) *
        sizeof(float);
    size_t per_b_f16 = (cfg_.precision == PrecisionMode::Fast)
                           ? (static_cast<size_t>(L) * K * 4 * static_cast<size_t>(H) * sizeof(uint16_t))
                           : 0;
    int B_chunk = choose_batch_chunk(B, per_b_dec, per_b_f16);
    size_t max_blk_b = static_cast<size_t>(INT_MAX / std::max(L * K, 1));
    if (max_blk_b > 0 && static_cast<size_t>(B_chunk) > max_blk_b) {
        B_chunk = static_cast<int>(max_blk_b);
    }
    for (int b0 = 0; b0 < B; b0 += B_chunk) {
        int b_cur = std::min(B_chunk, B - b0);
        size_t off = static_cast<size_t>(b0) * L;
        forward_log_probs_chunk(b_cur,
                                S_host + off,
                                decoding_order_host + off,
                                out_log_probs_host + off * 21);
    }
}

void ProteinMPNNEngine::forward_log_probs_chunk(int B,
                                                const int32_t* S_host,
                                                const int32_t* decoding_order_host,
                                                float* out_log_probs_host) {
    int L = enc_L_;
    int K = enc_K_;
    int H = cfg_.hidden_dim;
    ensure_parallel_dec_capacity(B, L, K);
    dec_arena_.reset();
    f16_arena_.reset();

    size_t BL = static_cast<size_t>(B) * L;
    size_t BLK = BL * K;

    auto d_S = dec_arena_.alloc<int32_t>(BL);
    auto d_order = dec_arena_.alloc<int32_t>(BL);
    auto d_rank = dec_arena_.alloc<int32_t>(BL);
    auto d_mask_b = dec_arena_.alloc<float>(BL);
    auto d_hS = dec_arena_.alloc<float>(BL * H);
    auto d_hV = dec_arena_.alloc<float>(BL * H);
    auto d_hV_tmp = dec_arena_.alloc<float>(BL * H);
    auto d_dh = dec_arena_.alloc<float>(BL * H);
    auto d_ff = dec_arena_.alloc<float>(BL * 4 * H);
    auto d_hEV = dec_arena_.alloc<float>(BLK * 4 * H);
    auto d_msg1 = dec_arena_.alloc<float>(BLK * H);
    auto d_msg2 = dec_arena_.alloc<float>(BLK * H);
    auto d_logits = dec_arena_.alloc<float>(BL * 21);
    auto d_log_probs = dec_arena_.alloc<float>(BL * 21);

    std::memcpy(d_S.cpu_ptr, S_host, BL * sizeof(int32_t));
    std::memcpy(d_order.cpu_ptr, decoding_order_host, BL * sizeof(int32_t));

    auto s_hV_enc = as_slice(enc_h_V_buf_);
    auto s_hE_enc = as_slice(enc_h_E_buf_);
    auto s_E_idx = as_slice(enc_E_idx_buf_);
    auto s_mask = as_slice(enc_mask_buf_);

    ctx_.begin_batch();

    MpnnShapeParams sp{B, L, K, H, 0, 0, 1.0f / cfg_.scale, 0.0f};
    ctx_.dispatch_1d("mpnn_compute_rank_kernel", BL, 256, {{d_order, 0}, {d_rank, 1}}, &sp, sizeof(sp), 2);
    ctx_.dispatch_1d("mpnn_embed_seq_kernel", BL * H, 256, {{d_S, 0}, {w_.W_s_w, 1}, {d_hS, 2}}, &sp, sizeof(sp), 3);
    ctx_.dispatch_1d("mpnn_broadcast_hV_kernel", BL * H, 256, {{s_hV_enc, 0}, {d_hV, 1}}, &sp, sizeof(sp), 2);
    ctx_.dispatch_1d("mpnn_broadcast_mask_kernel", BL, 256, {{s_mask, 0}, {d_mask_b, 1}}, &sp, sizeof(sp), 2);

    MpnnShapeParams sum_p{1, static_cast<int32_t>(BL), K, H, 0, 0, 1.0f / cfg_.scale, 0.0f};
    for (int l = 0; l < cfg_.num_decoder_layers; ++l) {
        const auto& d = w_.dec[l];
        ctx_.dispatch_1d("mpnn_gather_dec_parallel_hEV_kernel", BLK * H, 256,
                         {{d_hV, 0}, {s_hV_enc, 1}, {s_hE_enc, 2}, {d_hS, 3},
                          {s_E_idx, 4}, {s_mask, 5}, {d_rank, 6}, {d_hEV, 7}},
                         &sp, sizeof(sp), 8);
        run_linear(d_hEV, d.W1_w, &d.W1_w16, &d.W1_b, d_msg1, static_cast<int>(BLK), H, 4 * H, true);
        run_linear(d_msg1, d.W2_w, &d.W2_w16, &d.W2_b, d_msg2, static_cast<int>(BLK), H, H, true);
        run_linear(d_msg2, d.W3_w, &d.W3_w16, &d.W3_b, d_msg1, static_cast<int>(BLK), H, H, false);

        ctx_.dispatch_1d("mpnn_sum_messages_kernel", BL * H, 256,
                         {{d_msg1, 0}, {MetalSlice{}, 1}, {d_dh, 2}},
                         &sum_p, sizeof(sum_p), 3);
        run_residual_layernorm(d_hV, d_dh, d.norm1_w, d.norm1_b, nullptr, d_hV_tmp, static_cast<int>(BL), H);

        run_ffn_residual_ln(d_hV_tmp,
                            d.dense_in_w, d.dense_in_w16, d.dense_in_b,
                            d.dense_out_w, d.dense_out_w16, d.dense_out_b,
                            d.norm2_w, d.norm2_b, &d_mask_b,
                            d_ff, d_dh, d_hV, static_cast<int>(BL), H);
    }

    run_linear(d_hV, w_.W_out_w, nullptr, &w_.W_out_b, d_logits, static_cast<int>(BL), 21, H, false);
    ctx_.dispatch_1d("mpnn_log_softmax_21_kernel", BL, 256,
                     {{d_logits, 0}, {d_log_probs, 1}}, &sum_p, sizeof(sum_p), 2);

    ctx_.commit_and_wait();
    std::memcpy(out_log_probs_host, d_log_probs.cpu_ptr, BL * 21 * sizeof(float));
}

void ProteinMPNNEngine::sample_batched(int B,
                                       const int32_t* S_true_host,
                                       const float* chain_mask_eff_host,
                                       const int32_t* decoding_order_host,
                                       const MpnnSampleOptions& opts,
                                       const float* uniforms_host,
                                       int32_t* out_S_host,
                                       float* out_probs_host,
                                       float* out_logits_host) {
    if (B <= 0 || enc_L_ <= 0) return;
    int L = enc_L_;
    int K = std::max(enc_K_, 1);
    int H = cfg_.hidden_dim;
    size_t per_b_dec =
        (static_cast<size_t>(L) * (48 + static_cast<size_t>(cfg_.num_decoder_layers + 2) * H) +
         static_cast<size_t>(K) * 6 * static_cast<size_t>(H) +
         8 * static_cast<size_t>(H) + 32) *
        sizeof(float);
    size_t per_b_f16 = (cfg_.precision == PrecisionMode::Fast)
                           ? (static_cast<size_t>(K) * 4 * static_cast<size_t>(H) * sizeof(uint16_t))
                           : 0;
    int B_chunk = choose_batch_chunk(B, per_b_dec, per_b_f16);
    for (int b0 = 0; b0 < B; b0 += B_chunk) {
        int b_cur = std::min(B_chunk, B - b0);
        size_t off = static_cast<size_t>(b0) * L;
        sample_batched_chunk(b_cur,
                             S_true_host + off,
                             chain_mask_eff_host + off,
                             decoding_order_host + off,
                             opts,
                             uniforms_host ? (uniforms_host + off) : nullptr,
                             out_S_host + off,
                             out_probs_host ? (out_probs_host + off * 21) : nullptr,
                             out_logits_host ? (out_logits_host + off * 21) : nullptr);
    }
}

void ProteinMPNNEngine::sample_batched_chunk(int B,
                                             const int32_t* S_true_host,
                                             const float* chain_mask_eff_host,
                                             const int32_t* decoding_order_host,
                                             const MpnnSampleOptions& opts,
                                             const float* uniforms_host,
                                             int32_t* out_S_host,
                                             float* out_probs_host,
                                             float* out_logits_host) {
    int L = enc_L_;
    int K = enc_K_;
    int H = cfg_.hidden_dim;
    ensure_step_dec_capacity(B, L, K);
    dec_arena_.reset();
    f16_arena_.reset();

    size_t BL = static_cast<size_t>(B) * L;
    int n_dec = cfg_.num_decoder_layers;

    auto d_S_true = dec_arena_.alloc<int32_t>(BL);
    auto d_S_out = dec_arena_.alloc<int32_t>(BL);
    auto d_order = dec_arena_.alloc<int32_t>(BL);
    auto d_rank = dec_arena_.alloc<int32_t>(BL);
    auto d_cm = dec_arena_.alloc<float>(BL);
    auto d_omit = dec_arena_.alloc<float>(21);
    auto d_bias = dec_arena_.alloc<float>(21);
    MetalSlice d_uniforms = uniforms_host ? dec_arena_.alloc<float>(BL) : MetalSlice{};
    auto d_hS = dec_arena_.alloc<float>(BL * H);
    auto d_all_probs = dec_arena_.alloc<float>(BL * 21);
    MetalSlice d_all_logits = out_logits_host ? dec_arena_.alloc<float>(BL * 21) : MetalSlice{};

    std::vector<MetalSlice> d_hV_stack(n_dec + 1);
    for (int l = 0; l <= n_dec; ++l) {
        d_hV_stack[l] = dec_arena_.alloc<float>(BL * H);
    }

    int BK = B * K;
    auto d_hEV_t = dec_arena_.alloc<float>(static_cast<size_t>(BK) * 4 * H);
    auto d_msg1 = dec_arena_.alloc<float>(static_cast<size_t>(BK) * H);
    auto d_msg2 = dec_arena_.alloc<float>(static_cast<size_t>(BK) * H);
    auto d_hV_t = dec_arena_.alloc<float>(static_cast<size_t>(B) * H);
    auto d_hV_tmp = dec_arena_.alloc<float>(static_cast<size_t>(B) * H);
    auto d_hV_new = dec_arena_.alloc<float>(static_cast<size_t>(B) * H);
    auto d_dh = dec_arena_.alloc<float>(static_cast<size_t>(B) * H);
    auto d_ff = dec_arena_.alloc<float>(static_cast<size_t>(B) * 4 * H);
    auto d_mask_t = dec_arena_.alloc<float>(B);
    auto d_logits_t = dec_arena_.alloc<float>(static_cast<size_t>(B) * 21);

    std::memcpy(d_S_true.cpu_ptr, S_true_host, BL * sizeof(int32_t));
    std::memcpy(d_cm.cpu_ptr, chain_mask_eff_host, BL * sizeof(float));
    std::memcpy(d_order.cpu_ptr, decoding_order_host, BL * sizeof(int32_t));
    std::memcpy(d_omit.cpu_ptr, opts.omit_AAs, 21 * sizeof(float));
    std::memcpy(d_bias.cpu_ptr, opts.bias_AAs, 21 * sizeof(float));
    if (d_uniforms.valid()) {
        std::memcpy(d_uniforms.cpu_ptr, uniforms_host, BL * sizeof(float));
    }

    auto s_hV_enc = as_slice(enc_h_V_buf_);
    auto s_hE_enc = as_slice(enc_h_E_buf_);
    auto s_E_idx = as_slice(enc_E_idx_buf_);
    auto s_mask = as_slice(enc_mask_buf_);

    ctx_.begin_batch();

    ctx_.fill_zero(d_S_out, BL * sizeof(int32_t));
    ctx_.fill_zero(d_hS, BL * H * sizeof(float));
    ctx_.fill_zero(d_all_probs, BL * 21 * sizeof(float));

    MpnnShapeParams sp_init{B, L, K, H, 0, 0, 1.0f / cfg_.scale, 0.0f};
    ctx_.dispatch_1d("mpnn_broadcast_hV_kernel", BL * H, 256,
                     {{s_hV_enc, 0}, {d_hV_stack[0], 1}}, &sp_init, sizeof(sp_init), 2);
    for (int l = 1; l <= n_dec; ++l) {
        ctx_.fill_zero(d_hV_stack[l], BL * H * sizeof(float));
    }
    ctx_.dispatch_1d("mpnn_compute_rank_kernel", BL, 256,
                     {{d_order, 0}, {d_rank, 1}}, &sp_init, sizeof(sp_init), 2);

    float inv_scale = 1.0f / cfg_.scale;
    float inv_temp = 1.0f / std::max(opts.temperature, 1e-8f);
    bool use_greedy = opts.greedy || (uniforms_host == nullptr);

    MpnnShapeParams sum_b{1, B, K, H, 0, 0, inv_scale, 0.0f};

    for (int t_ = 0; t_ < L; ++t_) {
        MpnnShapeParams sp_t{B, L, K, H, t_, 0, inv_scale, inv_temp};
        for (int l = 0; l < n_dec; ++l) {
            const auto& d = w_.dec[l];
            ctx_.dispatch_1d("mpnn_gather_dec_step_hEV_kernel", static_cast<size_t>(BK) * H, 256,
                             {{d_hV_stack[l], 0}, {s_hV_enc, 1}, {s_hE_enc, 2}, {d_hS, 3},
                              {s_E_idx, 4}, {s_mask, 5}, {d_order, 6}, {d_rank, 7},
                              {d_hEV_t, 8}, {d_hV_t, 9}, {d_mask_t, 10}},
                             &sp_t, sizeof(sp_t), 11);

            run_linear(d_hEV_t, d.W1_w, &d.W1_w16, &d.W1_b, d_msg1, BK, H, 4 * H, true);
            run_linear(d_msg1, d.W2_w, &d.W2_w16, &d.W2_b, d_msg2, BK, H, H, true);
            run_linear(d_msg2, d.W3_w, &d.W3_w16, &d.W3_b, d_msg1, BK, H, H, false);

            ctx_.dispatch_1d("mpnn_sum_messages_kernel", static_cast<size_t>(B) * H, 256,
                             {{d_msg1, 0}, {MetalSlice{}, 1}, {d_dh, 2}},
                             &sum_b, sizeof(sum_b), 3);
            run_residual_layernorm(d_hV_t, d_dh, d.norm1_w, d.norm1_b, nullptr, d_hV_tmp, B, H);

            run_ffn_residual_ln(d_hV_tmp,
                                d.dense_in_w, d.dense_in_w16, d.dense_in_b,
                                d.dense_out_w, d.dense_out_w16, d.dense_out_b,
                                d.norm2_w, d.norm2_b, &d_mask_t,
                                d_ff, d_dh, d_hV_new, B, H);

            ctx_.dispatch_1d("mpnn_scatter_hV_step_kernel", static_cast<size_t>(B) * H, 256,
                             {{d_hV_new, 0}, {d_order, 1}, {d_hV_stack[l + 1], 2}},
                             &sp_t, sizeof(sp_t), 3);
        }

        run_linear(d_hV_new, w_.W_out_w, nullptr, &w_.W_out_b, d_logits_t, B, 21, H, false);
        MpnnSampleStepParams ssp{
            inv_temp,
            use_greedy ? 1 : 0,
            d_uniforms.valid() ? 1 : 0,
            d_all_logits.valid() ? 1 : 0,
            t_, B, L, H,
        };
        ctx_.dispatch_1d("mpnn_sample_step_kernel", static_cast<size_t>(B), 64,
                         {{d_logits_t, 0}, {d_S_true, 1}, {d_cm, 2}, {s_mask, 3},
                          {d_order, 4}, {d_omit, 5}, {d_bias, 6}, {d_uniforms, 7},
                          {w_.W_s_w, 8}, {d_S_out, 9}, {d_hS, 10}, {d_all_probs, 11},
                          {d_all_logits, 12}},
                         &ssp, sizeof(ssp), 13);
    }

    ctx_.commit_and_wait();

    std::memcpy(out_S_host, d_S_out.cpu_ptr, BL * sizeof(int32_t));
    if (out_probs_host) {
        std::memcpy(out_probs_host, d_all_probs.cpu_ptr, BL * 21 * sizeof(float));
    }
    if (out_logits_host) {
        std::memcpy(out_logits_host, d_all_logits.cpu_ptr, BL * 21 * sizeof(float));
    }
}

MultistateResult ProteinMPNNEngine::sample_multistate(
    int B,
    const std::vector<MultistateBackbone>& states,
    const std::vector<std::vector<int32_t>>& tied_groups,
    const MpnnSampleOptions& opts,
    const int32_t* group_order_host,
    const float* uniforms_host) {
    int num_states = static_cast<int>(states.size());
    int G = static_cast<int>(tied_groups.size());
    int H = cfg_.hidden_dim;
    int n_dec = cfg_.num_decoder_layers;
    if (B <= 0 || num_states <= 0) {
        throw std::invalid_argument("sample_multistate requires B > 0 and num_states > 0");
    }
    for (int g = 0; g < G; ++g) {
        if (static_cast<int>(tied_groups[g].size()) != num_states) {
            throw std::invalid_argument("Each tied_group must have length == states.size()");
        }
        for (int s = 0; s < num_states; ++s) {
            int pos = tied_groups[g][s];
            if (pos < 0 || pos >= states[s].L) {
                throw std::out_of_range("tied_groups position out of bounds for state " + std::to_string(s));
            }
        }
    }
    for (int s = 0; s < num_states; ++s) {
        if (states[s].L <= 0) throw std::invalid_argument("State length L must be > 0");
        for (int i = 0; i < states[s].L; ++i) {
            if (states[s].S_true[i] < 0 || states[s].S_true[i] >= 21) {
                throw std::out_of_range("S_true value out of [0, 20] in state " + std::to_string(s));
            }
        }
    }
    if (group_order_host && G > 0) {
        std::vector<uint8_t> seen(G);
        for (int b = 0; b < B; ++b) {
            std::fill(seen.begin(), seen.end(), 0);
            for (int g = 0; g < G; ++g) {
                int gid = group_order_host[static_cast<size_t>(b) * G + g];
                if (gid < 0 || gid >= G || seen[gid]) {
                    throw std::invalid_argument("group_order_host must be a valid permutation of [0, G-1]");
                }
                seen[gid] = 1;
            }
        }
    }

    int max_est_K = 1;
    size_t per_b_states_bytes = 0;
    for (int s = 0; s < num_states; ++s) {
        max_est_K = std::max(max_est_K, std::min(cfg_.top_k, states[s].L));
        per_b_states_bytes +=
            static_cast<size_t>(states[s].L) *
            (3 * sizeof(int32_t) + static_cast<size_t>(n_dec + 2) * H * sizeof(float));
    }
    size_t per_b_dec =
        (static_cast<size_t>(max_est_K) * 6 * static_cast<size_t>(H) +
         8 * static_cast<size_t>(H) + 64 +
         static_cast<size_t>(std::max(G, 1)) * 23) *
        sizeof(float);
    size_t per_b_f16 = (cfg_.precision == PrecisionMode::Fast)
                           ? (static_cast<size_t>(max_est_K) * 4 * static_cast<size_t>(H) * sizeof(uint16_t))
                           : 0;
    int B_chunk = choose_batch_chunk(B, per_b_dec, per_b_f16, per_b_states_bytes);
    if (B_chunk >= B) {
        return sample_multistate_chunk(B, states, tied_groups, opts, group_order_host, uniforms_host);
    }

    MultistateResult combined;
    combined.B = B;
    combined.G = G;
    combined.num_states = num_states;
    combined.group_tokens.resize(static_cast<size_t>(B) * G);
    combined.group_probs.resize(static_cast<size_t>(B) * G * 21);
    combined.state_S.resize(num_states);
    for (int s = 0; s < num_states; ++s) {
        combined.state_S[s].resize(static_cast<size_t>(B) * states[s].L);
    }
    combined.state_scores.assign(num_states, std::vector<float>(B, 0.0f));
    combined.combined_scores.assign(B, 0.0f);

    for (int b0 = 0; b0 < B; b0 += B_chunk) {
        int b_cur = std::min(B_chunk, B - b0);
        size_t goff = static_cast<size_t>(b0) * G;
        auto sub = sample_multistate_chunk(b_cur,
                                           states,
                                           tied_groups,
                                           opts,
                                           group_order_host ? (group_order_host + goff) : nullptr,
                                           uniforms_host ? (uniforms_host + goff) : nullptr);
        if (G > 0) {
            std::memcpy(combined.group_tokens.data() + goff,
                        sub.group_tokens.data(),
                        static_cast<size_t>(b_cur) * G * sizeof(int32_t));
            std::memcpy(combined.group_probs.data() + goff * 21,
                        sub.group_probs.data(),
                        static_cast<size_t>(b_cur) * G * 21 * sizeof(float));
        }
        for (int s = 0; s < num_states; ++s) {
            size_t soff = static_cast<size_t>(b0) * states[s].L;
            std::memcpy(combined.state_S[s].data() + soff,
                        sub.state_S[s].data(),
                        static_cast<size_t>(b_cur) * states[s].L * sizeof(int32_t));
            std::memcpy(combined.state_scores[s].data() + b0,
                        sub.state_scores[s].data(),
                        static_cast<size_t>(b_cur) * sizeof(float));
        }
        std::memcpy(combined.combined_scores.data() + b0,
                    sub.combined_scores.data(),
                    static_cast<size_t>(b_cur) * sizeof(float));
    }
    return combined;
}

MultistateResult ProteinMPNNEngine::sample_multistate_chunk(
    int B,
    const std::vector<MultistateBackbone>& states,
    const std::vector<std::vector<int32_t>>& tied_groups,
    const MpnnSampleOptions& opts,
    const int32_t* group_order_host,
    const float* uniforms_host) {
    int num_states = static_cast<int>(states.size());
    int G = static_cast<int>(tied_groups.size());
    int H = cfg_.hidden_dim;
    int n_dec = cfg_.num_decoder_layers;

    std::vector<int> active_orig_gids;
    std::vector<std::vector<int32_t>> active_groups;
    std::vector<uint8_t> is_active_gid(G, 0);
    active_orig_gids.reserve(G);
    active_groups.reserve(G);
    for (int g = 0; g < G; ++g) {
        bool all_valid = true;
        for (int s = 0; s < num_states; ++s) {
            if (states[s].mask[tied_groups[g][s]] <= 0.5f) {
                all_valid = false;
                break;
            }
        }
        if (all_valid) {
            is_active_gid[g] = 1;
            active_orig_gids.push_back(g);
            active_groups.push_back(tied_groups[g]);
        }
    }
    int G_act = static_cast<int>(active_groups.size());
    std::vector<int32_t> orig_to_act(G, -1);
    for (int ag = 0; ag < G_act; ++ag) orig_to_act[active_orig_gids[ag]] = ag;
    std::vector<int32_t> act_order(static_cast<size_t>(B) * std::max(G_act, 1), 0);
    std::vector<float> act_uniforms;
    if (uniforms_host && G_act > 0) act_uniforms.resize(static_cast<size_t>(B) * G_act);
    for (int b = 0; b < B; ++b) {
        int dst_i = 0;
        for (int g = 0; g < G; ++g) {
            int gid = group_order_host ? group_order_host[static_cast<size_t>(b) * G + g] : g;
            if (!is_active_gid[gid]) continue;
            act_order[static_cast<size_t>(b) * G_act + dst_i] = orig_to_act[gid];
            if (uniforms_host) {
                act_uniforms[static_cast<size_t>(b) * G_act + dst_i] = uniforms_host[static_cast<size_t>(b) * G + g];
            }
            ++dst_i;
        }
    }

    struct OwnedState {
        int L = 0, K = 0, n_fixed = 0;
        float weight = 1.0f;
        MetalBuffer hV_enc, hE_enc, E_idx, mask;
        MetalBuffer S_true, is_fixed, S_out, order, rank, hS;
        std::vector<MetalBuffer> hV_stack;
        std::vector<int32_t> h_order;
    };

    std::vector<OwnedState> owned(num_states);
    int max_K = 0;
    for (int s = 0; s < num_states; ++s) {
        const auto& st = states[s];
        if (st.L <= 0) throw std::invalid_argument("State length L must be > 0");
        encode_backbone(st.L, st.X, st.mask, st.residue_idx, st.chain_labels);

        auto& os = owned[s];
        os.L = st.L;
        os.K = enc_K_;
        os.weight = st.weight;
        max_K = std::max(max_K, os.K);
        size_t L = static_cast<size_t>(os.L);
        size_t BL = static_cast<size_t>(B) * L;

        os.hV_enc.allocate(L * H * sizeof(float));
        os.hE_enc.allocate(L * os.K * H * sizeof(float));
        os.E_idx.allocate(L * os.K * sizeof(int32_t));
        os.mask.allocate(L * sizeof(float));
        std::memcpy(os.hV_enc.cpu_ptr, enc_h_V_buf_.cpu_ptr, L * H * sizeof(float));
        std::memcpy(os.hE_enc.cpu_ptr, enc_h_E_buf_.cpu_ptr, L * os.K * H * sizeof(float));
        std::memcpy(os.E_idx.cpu_ptr, enc_E_idx_buf_.cpu_ptr, L * os.K * sizeof(int32_t));
        std::memcpy(os.mask.cpu_ptr, enc_mask_buf_.cpu_ptr, L * sizeof(float));

        std::vector<uint8_t> h_is_fixed(os.L, 1);
        for (int ag = 0; ag < G_act; ++ag) {
            int pos = active_groups[ag][s];
            if (h_is_fixed[pos] == 0) {
                throw std::invalid_argument("Duplicate residue in tied_groups for state " + std::to_string(s));
            }
            h_is_fixed[pos] = 0;
        }
        std::vector<int32_t> fixed_positions;
        fixed_positions.reserve(os.L);
        for (int i = 0; i < os.L; ++i) {
            if (h_is_fixed[i]) fixed_positions.push_back(i);
        }
        os.n_fixed = static_cast<int>(fixed_positions.size());

        os.h_order.resize(BL);
        for (int b = 0; b < B; ++b) {
            int32_t* dst = os.h_order.data() + static_cast<size_t>(b) * os.L;
            for (int i = 0; i < os.n_fixed; ++i) dst[i] = fixed_positions[i];
            for (int ag = 0; ag < G_act; ++ag) {
                int aid = act_order[static_cast<size_t>(b) * G_act + ag];
                dst[os.n_fixed + ag] = active_groups[aid][s];
            }
        }

        os.S_true.allocate(L * sizeof(int32_t));
        os.is_fixed.allocate(L * sizeof(uint8_t));
        os.S_out.allocate(BL * sizeof(int32_t));
        os.order.allocate(BL * sizeof(int32_t));
        os.rank.allocate(BL * sizeof(int32_t));
        os.hS.allocate(BL * H * sizeof(float));
        os.hV_stack.resize(n_dec + 1);
        for (int l = 0; l <= n_dec; ++l) {
            os.hV_stack[l].allocate(BL * H * sizeof(float));
        }

        std::memcpy(os.S_true.cpu_ptr, st.S_true, L * sizeof(int32_t));
        std::memcpy(os.is_fixed.cpu_ptr, h_is_fixed.data(), L * sizeof(uint8_t));
        std::memcpy(os.order.cpu_ptr, os.h_order.data(), BL * sizeof(int32_t));
        std::memset(os.S_out.cpu_ptr, 0, BL * sizeof(int32_t));
        std::memset(os.hS.cpu_ptr, 0, BL * H * sizeof(float));
        for (int l = 1; l <= n_dec; ++l) {
            std::memset(os.hV_stack[l].cpu_ptr, 0, BL * H * sizeof(float));
        }
    }

    int max_BK = B * std::max(max_K, 1);
    size_t multistate_floats =
        static_cast<size_t>(max_BK) * (6 * static_cast<size_t>(H)) +
        static_cast<size_t>(B) * (8 * static_cast<size_t>(H) + 64) +
        static_cast<size_t>(B) * static_cast<size_t>(std::max(G_act, 1)) * 23 +
        8192;
    dec_arena_.reserve(multistate_floats * sizeof(float) + 262144);
    if (cfg_.precision == PrecisionMode::Fast) {
        f16_arena_.reserve(static_cast<size_t>(max_BK) * (4 * static_cast<size_t>(H)) * sizeof(uint16_t) + 65536);
    }
    dec_arena_.reset();
    f16_arena_.reset();
    auto d_hEV_t = dec_arena_.alloc<float>(static_cast<size_t>(max_BK) * 4 * H);
    auto d_msg1 = dec_arena_.alloc<float>(static_cast<size_t>(max_BK) * H);
    auto d_msg2 = dec_arena_.alloc<float>(static_cast<size_t>(max_BK) * H);
    auto d_hV_t = dec_arena_.alloc<float>(static_cast<size_t>(B) * H);
    auto d_hV_tmp = dec_arena_.alloc<float>(static_cast<size_t>(B) * H);
    auto d_hV_new = dec_arena_.alloc<float>(static_cast<size_t>(B) * H);
    auto d_dh = dec_arena_.alloc<float>(static_cast<size_t>(B) * H);
    auto d_ff = dec_arena_.alloc<float>(static_cast<size_t>(B) * 4 * H);
    auto d_mask_t = dec_arena_.alloc<float>(B);
    auto d_logits_s = dec_arena_.alloc<float>(static_cast<size_t>(B) * 21);
    auto d_logits_acc = dec_arena_.alloc<float>(static_cast<size_t>(B) * 21);
    auto d_omit = dec_arena_.alloc<float>(21);
    auto d_bias = dec_arena_.alloc<float>(21);
    auto d_chosen = dec_arena_.alloc<int32_t>(B);
    size_t BG_act = static_cast<size_t>(B) * std::max(G_act, 1);
    auto d_group_tokens = dec_arena_.alloc<int32_t>(BG_act);
    auto d_group_probs = dec_arena_.alloc<float>(BG_act * 21);
    MetalSlice d_uniforms = (!act_uniforms.empty()) ? dec_arena_.alloc<float>(BG_act) : MetalSlice{};

    std::memcpy(d_omit.cpu_ptr, opts.omit_AAs, 21 * sizeof(float));
    std::memcpy(d_bias.cpu_ptr, opts.bias_AAs, 21 * sizeof(float));
    if (d_uniforms.valid()) {
        std::memcpy(d_uniforms.cpu_ptr, act_uniforms.data(),
                    static_cast<size_t>(B) * G_act * sizeof(float));
    }

    float inv_scale = 1.0f / cfg_.scale;
    float inv_temp = 1.0f / std::max(opts.temperature, 1e-8f);
    bool use_greedy = opts.greedy || (uniforms_host == nullptr);

    ctx_.begin_batch();

    for (int s = 0; s < num_states; ++s) {
        auto& os = owned[s];
        size_t BL = static_cast<size_t>(B) * os.L;
        MpnnShapeParams sp_s{B, os.L, os.K, H, 0, 0, inv_scale, inv_temp};
        ctx_.dispatch_1d("mpnn_compute_rank_kernel", BL, 256,
                         {{as_slice(os.order), 0}, {as_slice(os.rank), 1}}, &sp_s, sizeof(sp_s), 2);
        ctx_.dispatch_1d("mpnn_broadcast_hV_kernel", BL * H, 256,
                         {{as_slice(os.hV_enc), 0}, {as_slice(os.hV_stack[0]), 1}}, &sp_s, sizeof(sp_s), 2);
        ctx_.dispatch_1d("mpnn_init_fixed_state_kernel", BL * H, 256,
                         {{as_slice(os.S_true), 0}, {as_slice(os.is_fixed), 1},
                          {w_.W_s_w, 2}, {as_slice(os.S_out), 3}, {as_slice(os.hS), 4}},
                         &sp_s, sizeof(sp_s), 5);
    }

    for (int ag = 0; ag < G_act; ++ag) {
        ctx_.fill_zero(d_logits_acc, static_cast<size_t>(B) * 21 * sizeof(float));
        for (int s = 0; s < num_states; ++s) {
            auto& os = owned[s];
            int t_ = os.n_fixed + ag;
            int BK = B * os.K;
            MpnnShapeParams sp_t{B, os.L, os.K, H, t_, 0, inv_scale, inv_temp};
            MpnnShapeParams sum_b{1, B, os.K, H, 0, 0, inv_scale, 0.0f};
            for (int l = 0; l < n_dec; ++l) {
                const auto& d = w_.dec[l];
                ctx_.dispatch_1d("mpnn_gather_dec_step_hEV_kernel", static_cast<size_t>(BK) * H, 256,
                                 {{as_slice(os.hV_stack[l]), 0}, {as_slice(os.hV_enc), 1},
                                  {as_slice(os.hE_enc), 2}, {as_slice(os.hS), 3},
                                  {as_slice(os.E_idx), 4}, {as_slice(os.mask), 5},
                                  {as_slice(os.order), 6}, {as_slice(os.rank), 7},
                                  {d_hEV_t, 8}, {d_hV_t, 9}, {d_mask_t, 10}},
                                 &sp_t, sizeof(sp_t), 11);

                run_linear(d_hEV_t, d.W1_w, &d.W1_w16, &d.W1_b, d_msg1, BK, H, 4 * H, true);
                run_linear(d_msg1, d.W2_w, &d.W2_w16, &d.W2_b, d_msg2, BK, H, H, true);
                run_linear(d_msg2, d.W3_w, &d.W3_w16, &d.W3_b, d_msg1, BK, H, H, false);

                ctx_.dispatch_1d("mpnn_sum_messages_kernel", static_cast<size_t>(B) * H, 256,
                                 {{d_msg1, 0}, {MetalSlice{}, 1}, {d_dh, 2}},
                                 &sum_b, sizeof(sum_b), 3);
                run_residual_layernorm(d_hV_t, d_dh, d.norm1_w, d.norm1_b, nullptr, d_hV_tmp, B, H);

                run_ffn_residual_ln(d_hV_tmp,
                                    d.dense_in_w, d.dense_in_w16, d.dense_in_b,
                                    d.dense_out_w, d.dense_out_w16, d.dense_out_b,
                                    d.norm2_w, d.norm2_b, &d_mask_t,
                                    d_ff, d_dh, d_hV_new, B, H);

                ctx_.dispatch_1d("mpnn_scatter_hV_step_kernel", static_cast<size_t>(B) * H, 256,
                                 {{d_hV_new, 0}, {as_slice(os.order), 1}, {as_slice(os.hV_stack[l + 1]), 2}},
                                 &sp_t, sizeof(sp_t), 3);
            }

            run_linear(d_hV_new, w_.W_out_w, nullptr, &w_.W_out_b, d_logits_s, B, 21, H, false);
            MpnnAccumParams ap{(os.weight * inv_temp) / static_cast<float>(num_states), B};
            ctx_.dispatch_1d("mpnn_accum_weighted_logits_kernel", static_cast<size_t>(B) * 21, 256,
                             {{d_logits_s, 0}, {d_logits_acc, 1}}, &ap, sizeof(ap), 2);
        }

        MpnnMultistateChooseParams cp{
            inv_temp,
            use_greedy ? 1 : 0,
            d_uniforms.valid() ? 1 : 0,
            ag, B, G_act,
        };
        ctx_.dispatch_1d("mpnn_multistate_choose_token_kernel", static_cast<size_t>(B), 64,
                         {{d_logits_acc, 0}, {d_omit, 1}, {d_bias, 2}, {d_uniforms, 3},
                          {d_chosen, 4}, {d_group_tokens, 5}, {d_group_probs, 6}},
                         &cp, sizeof(cp), 7);

        for (int s = 0; s < num_states; ++s) {
            auto& os = owned[s];
            int t_ = os.n_fixed + ag;
            MpnnShapeParams sp_t{B, os.L, os.K, H, t_, 0, inv_scale, inv_temp};
            ctx_.dispatch_1d("mpnn_scatter_chosen_token_kernel", static_cast<size_t>(B) * H, 256,
                             {{d_chosen, 0}, {as_slice(os.order), 1}, {w_.W_s_w, 2},
                              {as_slice(os.S_out), 3}, {as_slice(os.hS), 4}},
                             &sp_t, sizeof(sp_t), 5);
        }
    }

    ctx_.commit_and_wait();

    MultistateResult res;
    res.B = B;
    res.G = G;
    res.num_states = num_states;
    res.group_tokens.assign(static_cast<size_t>(B) * G, 0);
    res.group_probs.assign(static_cast<size_t>(B) * G * 21, 0.0f);
    res.state_S.resize(num_states);
    res.state_scores.assign(num_states, std::vector<float>(B, 0.0f));
    res.combined_scores.assign(B, 0.0f);

    std::vector<int32_t> h_act_tokens(static_cast<size_t>(B) * G_act);
    std::vector<float> h_act_probs(static_cast<size_t>(B) * G_act * 21);
    if (G_act > 0) {
        std::memcpy(h_act_tokens.data(), d_group_tokens.cpu_ptr, h_act_tokens.size() * sizeof(int32_t));
        std::memcpy(h_act_probs.data(), d_group_probs.cpu_ptr, h_act_probs.size() * sizeof(float));
    }
    for (int s = 0; s < num_states; ++s) {
        size_t BL = static_cast<size_t>(B) * owned[s].L;
        res.state_S[s].resize(BL);
        std::memcpy(res.state_S[s].data(), owned[s].S_out.cpu_ptr, BL * sizeof(int32_t));
    }

    for (int b = 0; b < B; ++b) {
        int act_step = 0;
        for (int g = 0; g < G; ++g) {
            int gid = group_order_host ? group_order_host[static_cast<size_t>(b) * G + g] : g;
            if (!is_active_gid[gid]) {
                res.group_tokens[static_cast<size_t>(b) * G + g] = states[0].S_true[tied_groups[gid][0]];
            } else {
                res.group_tokens[static_cast<size_t>(b) * G + g] =
                    h_act_tokens[static_cast<size_t>(b) * G_act + act_step];
                const float* psrc = h_act_probs.data() + (static_cast<size_t>(b) * G_act + act_step) * 21;
                float* pdst = res.group_probs.data() + (static_cast<size_t>(b) * G + g) * 21;
                for (int v = 0; v < 21; ++v) pdst[v] = psrc[v];
                ++act_step;
            }
        }
    }

    float sum_w = 0.0f;
    for (int s = 0; s < num_states; ++s) sum_w += owned[s].weight;
    if (sum_w <= 0.0f) sum_w = static_cast<float>(num_states);

    for (int s = 0; s < num_states; ++s) {
        const auto& st = states[s];
        auto& os = owned[s];
        ensure_enc_capacity(os.L, os.K);
        size_t L = static_cast<size_t>(os.L);
        std::memcpy(enc_h_V_buf_.cpu_ptr, os.hV_enc.cpu_ptr, L * H * sizeof(float));
        std::memcpy(enc_h_E_buf_.cpu_ptr, os.hE_enc.cpu_ptr, L * os.K * H * sizeof(float));
        std::memcpy(enc_E_idx_buf_.cpu_ptr, os.E_idx.cpu_ptr, L * os.K * sizeof(int32_t));
        std::memcpy(enc_mask_buf_.cpu_ptr, os.mask.cpu_ptr, L * sizeof(float));
        enc_L_ = os.L;
        enc_K_ = os.K;

        std::vector<float> lp(static_cast<size_t>(B) * os.L * 21);
        forward_log_probs(B, res.state_S[s].data(), os.h_order.data(), lp.data());

        for (int b = 0; b < B; ++b) {
            double nll_sum = 0.0;
            int cnt = 0;
            for (int g = 0; g < G; ++g) {
                int pos = tied_groups[g][s];
                if (st.mask[pos] > 0.5f) {
                    int aa = res.state_S[s][static_cast<size_t>(b) * os.L + pos];
                    nll_sum -= static_cast<double>(lp[(static_cast<size_t>(b) * os.L + pos) * 21 + aa]);
                    ++cnt;
                }
            }
            float sc = cnt > 0 ? static_cast<float>(nll_sum / cnt) : 0.0f;
            res.state_scores[s][b] = sc;
            res.combined_scores[b] += (os.weight / sum_w) * sc;
        }
    }
    return res;
}

}  // namespace mpnn
}  // namespace vprot
