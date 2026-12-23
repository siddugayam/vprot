#include "atlasfold_metal_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

namespace vprot {
namespace metal {
extern const char* PLM_METAL_MSL;
extern const char* ATLASFOLD_METAL_MSL;
}  // namespace metal
}  // namespace vprot

namespace vprot {
namespace atlasfold {

namespace {

struct CountParams {
    uint64_t n;
};

struct AlphaCountParams {
    uint64_t n;
    float alpha;
};

struct StrideCountParams {
    uint64_t n;
    uint64_t g_stride;
};

struct RowColParams {
    uint32_t rows;
    uint32_t cols;
};

struct PairDimParams {
    uint32_t L;
    uint32_t C;
    int32_t accumulate;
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

struct AdaLnCombineParams {
    uint32_t rows;
    uint32_t C;
    uint32_t cond_rows;
};

struct TriAttnParams {
    uint32_t L;
    uint32_t H;
    uint32_t hd;
    uint32_t i_offset;
    uint32_t i_count;
};

struct BatchedHeadParams {
    uint32_t M_batches;
    uint32_t Seq;
    uint32_t H;
    uint32_t hd;
};

struct SelfAttnSoftmaxParams {
    uint32_t N;
    uint32_t H;
    uint32_t L;
};

}  // namespace

// ============================================================================
// Lifecycle & Shared Primitive Dispatchers
// ============================================================================

AtlasFoldEngine::AtlasFoldEngine() = default;

AtlasFoldEngine::~AtlasFoldEngine() {
    arena_.release();
    weights_.release();
}

void AtlasFoldEngine::load_weights(const std::string& lm_cudw_path,
                                   const std::string& fold_cudw_path,
                                   bool fast_mode) {
    arena_.trim_physical(0);
    fast_mode_ = fast_mode;
    bool exact_math = !fast_mode_;
    if (!shaders_registered_ || shaders_exact_math_ != exact_math) {
        ctx_.register_source("plm_metal", metal::PLM_METAL_MSL, exact_math);
        ctx_.register_source("atlasfold_metal", metal::ATLASFOLD_METAL_MSL, exact_math);
        shaders_registered_ = true;
        shaders_exact_math_ = exact_math;
    }
    weights_.load(lm_cudw_path, fold_cudw_path, fast_mode_);
    arena_.reserve(128ULL << 20);
    loaded_ = true;
}

size_t AtlasFoldEngine::trim_scratch(size_t keep_bytes) {
    arena_.reset();
    return arena_.trim_physical(keep_bytes);
}

void AtlasFoldEngine::ensure_scratch_for_length(int L_pad, int lm_S, int N_chunk) {
    size_t L = static_cast<size_t>(L_pad);
    size_t S = static_cast<size_t>(lm_S);
    size_t N = static_cast<size_t>(std::max(1, N_chunk));
    size_t est = 0;
    // LM working set + 113 MiB BF16->FP32 cast buffer in exact mode
    est += S * S * 128 * sizeof(float) + S * S * 36 * 2 * sizeof(float) + (160ULL << 20);
    // Trunk + Diffusion working set (with TriAttn capped at 128 MiB)
    est += L * L * 128 * 14 * sizeof(float) + (128ULL << 20);
    est += N * L * 14 * 96 * 12 * sizeof(float);
    est += (64ULL << 20);
    arena_.reserve(est);
}

void AtlasFoldEngine::run_layernorm(const metal::MetalSlice& x,
                                    const metal::MetalSlice& gamma,
                                    const metal::MetalSlice& beta,
                                    const metal::MetalSlice& y,
                                    int rows, int C, float eps) {
    if (rows <= 0 || C <= 0) return;
    PlmLayerNormParams p{
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(C),
        static_cast<uint32_t>(C),
        static_cast<uint32_t>(C),
        0,
        eps,
        gamma.valid() ? 1 : 0,
        beta.valid() ? 1 : 0,
    };
    uint32_t threads = (C <= 128) ? 128 : ((C >= 2048) ? 512 : 256);
    ctx_.dispatch_grid("plm_layernorm_strided_f32",
                       static_cast<uint32_t>(rows), 1, 1,
                       threads, 1, 1,
                       {{x, 0}, {gamma, 1}, {beta, 2}, {y, 3}},
                       &p, sizeof(p), 4);
}

void AtlasFoldEngine::run_swiglu(const metal::MetalSlice& in,
                                 const metal::MetalSlice& out,
                                 int rows, int H) {
    size_t total = static_cast<size_t>(rows) * H;
    if (total == 0) return;
    metal::CommonSwiGluSplitParams p{static_cast<uint64_t>(rows), static_cast<uint32_t>(H), 1};
    ctx_.dispatch_1d("swiglu_split_f32_kernel", total, 256,
                     {{in, 0}, {out, 1}}, &p, sizeof(p), 2);
}

void AtlasFoldEngine::run_linear(const metal::MetalSlice& X,
                                 const MetalWeightPair& W,
                                 const metal::MetalSlice& bias,
                                 const metal::MetalSlice& Y,
                                 int M, int N, int K,
                                 bool allow_fast,
                                 float beta) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    bool use_fast = allow_fast && fast_mode_ && W.f16.valid();
    if (use_fast && M <= 16) {
        PlmSmallLinearParams p{
            static_cast<uint32_t>(M), static_cast<uint32_t>(N), static_cast<uint32_t>(K),
            bias.valid() ? 1 : 0, 1.0f, beta
        };
        uint32_t gx = static_cast<uint32_t>((N + 3) / 4);
        ctx_.dispatch_grid("plm_linear_small_m_f16w",
                           gx, static_cast<uint32_t>(M), 1, 128, 1, 1,
                           {{X, 0}, {W.f16, 1}, {bias, 2}, {Y, 3}},
                           &p, sizeof(p), 4);
        return;
    }

    bool use_f16_mps = use_fast && ((N & 3) == 0) && ((K & 3) == 0) && (N >= 128) && (K >= 128);
    if (use_f16_mps) {
        metal::MetalArenaScope sc(arena_);
        auto X_f16 = arena_.alloc<uint16_t>(static_cast<size_t>(M) * K);
        ctx_.cast_f32_to_f16(X, X_f16, static_cast<size_t>(M) * K);
        ctx_.gemm_nt(M, N, K, X_f16, W.f16, Y, 1.0f, beta, true);
    } else {
        ctx_.gemm_nt(M, N, K, X, W.f32, Y, 1.0f, beta, false);
    }

    if (bias.valid()) {
        PlmBiasParams bp{static_cast<uint32_t>(M), static_cast<uint32_t>(N), 1};
        ctx_.dispatch_1d("plm_add_bias_f32",
                         static_cast<size_t>(M) * N, 256,
                         {{Y, 0}, {bias, 1}}, &bp, sizeof(bp), 2);
    }
}

void AtlasFoldEngine::run_linear_lm(const metal::MetalSlice& X,
                                    const LmMatrixRef& W,
                                    const metal::MetalSlice& Y,
                                    int M, int N, int K,
                                    bool allow_fast,
                                    float beta) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (!W.is_bf16) {
        if (allow_fast && fast_mode_ && ((N & 3) == 0) && ((K & 3) == 0) && M > 16) {
            metal::MetalArenaScope sc(arena_);
            size_t nx = static_cast<size_t>(M) * K;
            size_t nw = static_cast<size_t>(N) * K;
            auto X_f16 = arena_.alloc<uint16_t>(nx);
            auto W_f16 = arena_.alloc<uint16_t>(nw);
            ctx_.cast_f32_to_f16(X, X_f16, nx);
            ctx_.cast_f32_to_f16(W.slice, W_f16, nw);
            ctx_.gemm_nt(M, N, K, X_f16, W_f16, Y, 1.0f, beta, true);
        } else {
            ctx_.gemm_nt(M, N, K, X, W.slice, Y, 1.0f, beta, false);
        }
        return;
    }

    metal::MetalArenaScope sc(arena_);
    size_t nw = static_cast<size_t>(N) * K;
    CountParams cp{static_cast<uint64_t>(nw)};
    if (allow_fast && fast_mode_ && ((N & 3) == 0) && ((K & 3) == 0)) {
        auto W_f16 = arena_.alloc<uint16_t>(nw);
        ctx_.dispatch_1d("atlas_cast_bf16_to_f16", nw, 256,
                         {{W.slice, 0}, {W_f16, 1}}, &cp, sizeof(cp), 2);
        if (M <= 16) {
            PlmSmallLinearParams sp{
                static_cast<uint32_t>(M), static_cast<uint32_t>(N), static_cast<uint32_t>(K),
                0, 1.0f, beta
            };
            metal::MetalSlice empty{};
            uint32_t gx = static_cast<uint32_t>((N + 3) / 4);
            ctx_.dispatch_grid("plm_linear_small_m_f16w",
                               gx, static_cast<uint32_t>(M), 1, 128, 1, 1,
                               {{X, 0}, {W_f16, 1}, {empty, 2}, {Y, 3}},
                               &sp, sizeof(sp), 4);
        } else {
            size_t nx = static_cast<size_t>(M) * K;
            auto X_f16 = arena_.alloc<uint16_t>(nx);
            ctx_.cast_f32_to_f16(X, X_f16, nx);
            ctx_.gemm_nt(M, N, K, X_f16, W_f16, Y, 1.0f, beta, true);
        }
    } else {
        auto W_f32 = arena_.alloc<float>(nw);
        ctx_.dispatch_1d("atlas_cast_bf16_to_f32", nw, 256,
                         {{W.slice, 0}, {W_f32, 1}}, &cp, sizeof(cp), 2);
        ctx_.gemm_nt(M, N, K, X, W_f32, Y, 1.0f, beta, false);
    }
}

void AtlasFoldEngine::run_axpy_inplace(const metal::MetalSlice& y, const metal::MetalSlice& x,
                                       float alpha, size_t n) {
    if (n == 0) return;
    AlphaCountParams p{static_cast<uint64_t>(n), alpha};
    ctx_.dispatch_1d("atlas_axpy_inplace_f32", n, 256, {{y, 0}, {x, 1}}, &p, sizeof(p), 2);
}

void AtlasFoldEngine::run_relu_inplace(const metal::MetalSlice& x, size_t n) {
    if (n == 0) return;
    CountParams p{static_cast<uint64_t>(n)};
    ctx_.dispatch_1d("atlas_relu_inplace_f32", n, 256, {{x, 0}}, &p, sizeof(p), 1);
}

void AtlasFoldEngine::run_sigmoid_mul_resadd(const metal::MetalSlice& y, const metal::MetalSlice& g,
                                             const metal::MetalSlice& x, size_t n, size_t g_stride) {
    if (n == 0) return;
    StrideCountParams p{static_cast<uint64_t>(n), static_cast<uint64_t>(g_stride)};
    ctx_.dispatch_1d("atlas_sigmoid_mul_resadd_f32", n, 256,
                     {{y, 0}, {g, 1}, {x, 2}}, &p, sizeof(p), 3);
}

void AtlasFoldEngine::run_mask_rows_inplace(const metal::MetalSlice& x, const metal::MetalSlice& mask,
                                            int rows, int C) {
    size_t total = static_cast<size_t>(rows) * C;
    if (total == 0) return;
    RowColParams p{static_cast<uint32_t>(rows), static_cast<uint32_t>(C)};
    ctx_.dispatch_1d("atlas_mask_rows_inplace_f32", total, 256,
                     {{x, 0}, {mask, 1}}, &p, sizeof(p), 2);
}

void AtlasFoldEngine::run_build_pair_mask(const metal::MetalSlice& seq_mask,
                                          const metal::MetalSlice& pair_mask, int L) {
    size_t total = static_cast<size_t>(L) * L;
    if (total == 0) return;
    PairDimParams p{static_cast<uint32_t>(L), 1, 0};
    ctx_.dispatch_1d("atlas_build_pair_mask_f32", total, 256,
                     {{seq_mask, 0}, {pair_mask, 1}}, &p, sizeof(p), 2);
}

void AtlasFoldEngine::run_outer_sum(const metal::MetalSlice& a, const metal::MetalSlice& b,
                                    const metal::MetalSlice& z, int L, int C, bool accumulate) {
    size_t total = static_cast<size_t>(L) * L * C;
    if (total == 0) return;
    PairDimParams p{static_cast<uint32_t>(L), static_cast<uint32_t>(C), accumulate ? 1 : 0};
    ctx_.dispatch_1d("atlas_outer_sum_f32", total, 256,
                     {{a, 0}, {b, 1}, {z, 2}}, &p, sizeof(p), 3);
}

void AtlasFoldEngine::run_adaln_combine(const metal::MetalSlice& a_norm,
                                        const metal::MetalSlice& g,
                                        const metal::MetalSlice& bias,
                                        const metal::MetalSlice& out,
                                        int rows, int C, int cond_rows) {
    size_t total = static_cast<size_t>(rows) * C;
    if (total == 0) return;
    AdaLnCombineParams p{static_cast<uint32_t>(rows), static_cast<uint32_t>(C),
                         static_cast<uint32_t>(cond_rows)};
    ctx_.dispatch_1d("atlas_adaln_combine_f32", total, 256,
                     {{a_norm, 0}, {g, 1}, {bias, 2}, {out, 3}}, &p, sizeof(p), 4);
}

// ============================================================================
// PairBlock: PairwiseProdDiff, TriMul, TriAttn, Transition, PairSelfAttn
// ============================================================================

namespace {

void run_trimul_metal(AtlasFoldEngine& eng,
                      const metal::MetalSlice& d_z,
                      const metal::MetalSlice& d_pair_mask,
                      const TriMulWeights& w, int L, int C, bool outgoing) {
    metal::MetalArenaScope sc(eng.arena());
    const int LL = L * L;
    const size_t tot = static_cast<size_t>(LL) * C;
    const metal::MetalSlice empty{};

    auto z_ln = eng.arena().alloc<float>(tot);
    eng.run_layernorm(d_z, w.ln_in_w, w.ln_in_b, z_ln, LL, C, 1e-5f);
    eng.run_mask_rows_inplace(z_ln, d_pair_mask, LL, C);

    auto lin_in = eng.arena().alloc<float>(tot * 2);
    auto g_in = eng.arena().alloc<float>(tot * 2);
    auto g_out = eng.arena().alloc<float>(tot);
    eng.run_linear(z_ln, w.linear_in_w, empty, lin_in, LL, 2 * C, C, true);
    eng.run_linear(z_ln, w.linear_g_in_w, empty, g_in, LL, 2 * C, C, true);
    eng.run_linear(z_ln, w.linear_g_out_w, empty, g_out, LL, C, C, true);

    auto out_cll = eng.arena().alloc<float>(tot);
    PairDimParams pd{static_cast<uint32_t>(L), static_cast<uint32_t>(C), 0};
    bool use_f16 = eng.is_fast_mode() && ((L & 3) == 0) && (L >= 16);
    if (use_f16) {
        auto a_cll = eng.arena().alloc<uint16_t>(tot);
        auto b_cll = eng.arena().alloc<uint16_t>(tot);
        eng.ctx().dispatch_1d("atlas_trimul_split_ab_f16", tot, 256,
                              {{lin_in, 0}, {g_in, 1}, {a_cll, 2}, {b_cll, 3}},
                              &pd, sizeof(pd), 4);
        eng.ctx().gemm_batched(C, !outgoing, outgoing, L, L, L,
                               a_cll, static_cast<size_t>(LL),
                               b_cll, static_cast<size_t>(LL),
                               out_cll, static_cast<size_t>(LL),
                               1.0f, 0.0f, true);
    } else {
        auto a_cll = eng.arena().alloc<float>(tot);
        auto b_cll = eng.arena().alloc<float>(tot);
        eng.ctx().dispatch_1d("atlas_trimul_split_ab_f32", tot, 256,
                              {{lin_in, 0}, {g_in, 1}, {a_cll, 2}, {b_cll, 3}},
                              &pd, sizeof(pd), 4);
        eng.ctx().gemm_batched(C, !outgoing, outgoing, L, L, L,
                               a_cll, static_cast<size_t>(LL),
                               b_cll, static_cast<size_t>(LL),
                               out_cll, static_cast<size_t>(LL),
                               1.0f, 0.0f, false);
    }

    eng.ctx().dispatch_1d("atlas_transpose_cll_to_llc_f32", tot, 256,
                          {{out_cll, 0}, {z_ln, 1}}, &pd, sizeof(pd), 2);
    eng.run_layernorm(z_ln, w.ln_out_w, w.ln_out_b, z_ln, LL, C, 1e-5f);
    auto proj = eng.arena().alloc<float>(tot);
    eng.run_linear(z_ln, w.linear_out_w, empty, proj, LL, C, C, true);
    eng.run_sigmoid_mul_resadd(d_z, g_out, proj, tot);
}

void run_triattn_metal(AtlasFoldEngine& eng,
                       const metal::MetalSlice& d_z,
                       const metal::MetalSlice& d_pair_mask,
                       const TriAttnWeights& w, int L, int C, int H, bool starting) {
    metal::MetalArenaScope sc(eng.arena());
    const int LL = L * L;
    const int hd = C / H;
    const size_t tot = static_cast<size_t>(LL) * C;
    const metal::MetalSlice empty{};

    auto z_in = eng.arena().alloc<float>(tot);
    metal::MetalSlice mask_in = d_pair_mask;
    PairDimParams pd_c{static_cast<uint32_t>(L), static_cast<uint32_t>(C), 0};
    if (starting) {
        eng.run_layernorm(d_z, w.ln_w, w.ln_b, z_in, LL, C, 1e-5f);
    } else {
        auto z_t = eng.arena().alloc<float>(tot);
        eng.ctx().dispatch_1d("atlas_transpose_ij_llc_f32", tot, 256,
                              {{d_z, 0}, {z_t, 1}}, &pd_c, sizeof(pd_c), 2);
        eng.run_layernorm(z_t, w.ln_w, w.ln_b, z_in, LL, C, 1e-5f);
        auto m_t = eng.arena().alloc<float>(static_cast<size_t>(LL));
        PairDimParams pd_1{static_cast<uint32_t>(L), 1, 0};
        eng.ctx().dispatch_1d("atlas_transpose_ij_llc_f32", static_cast<size_t>(LL), 256,
                              {{d_pair_mask, 0}, {m_t, 1}}, &pd_1, sizeof(pd_1), 2);
        mask_in = m_t;
    }

    auto qkv = eng.arena().alloc<float>(tot * 3);
    auto bias = eng.arena().alloc<float>(static_cast<size_t>(LL) * H);
    auto g = eng.arena().alloc<float>(tot);
    eng.run_linear(z_in, w.linear_qkv_w, empty, qkv, LL, 3 * C, C, true);
    eng.run_linear(z_in, w.linear_bias_w, empty, bias, LL, H, C, true);
    eng.run_linear(z_in, w.linear_g_w, empty, g, LL, C, C, true);

    auto q_buf = eng.arena().alloc<float>(tot);
    auto k_buf = eng.arena().alloc<float>(tot);
    auto v_buf = eng.arena().alloc<float>(tot);
    TriAttnParams tp{static_cast<uint32_t>(L), static_cast<uint32_t>(H),
                     static_cast<uint32_t>(hd), 0, static_cast<uint32_t>(L)};
    eng.ctx().dispatch_1d("atlas_triattn_unpack_qkv_f32", tot, 256,
                          {{qkv, 0}, {q_buf, 1}, {k_buf, 2}, {v_buf, 3}},
                          &tp, sizeof(tp), 4);

    // Chunk over i so scores buffer stays <= 128 MiB even for L >= 512
    size_t one_i_bytes = static_cast<size_t>(H) * LL * sizeof(float);
    int chunk_i = L;
    if (one_i_bytes > 0 && static_cast<size_t>(L) * one_i_bytes > (128ULL << 20)) {
        chunk_i = std::max(1, static_cast<int>((128ULL << 20) / one_i_bytes));
    }
    auto scores = eng.arena().alloc<float>(static_cast<size_t>(chunk_i) * H * LL);
    auto ctx = eng.arena().alloc<float>(tot);

    float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    uint32_t sm_threads = (L <= 64) ? 64 : ((L <= 128) ? 128 : 256);
    bool use_f16 = eng.is_fast_mode() && ((L & 3) == 0) && ((hd & 3) == 0) && (L >= 32);

    size_t row_i_elems = static_cast<size_t>(H) * L * hd;
    size_t row_i_bytes = row_i_elems * sizeof(float);

    for (int i0 = 0; i0 < L; i0 += chunk_i) {
        int gi = std::min(chunk_i, L - i0);
        size_t boff = static_cast<size_t>(i0) * row_i_bytes;
        size_t cbytes = static_cast<size_t>(gi) * row_i_bytes;
        auto q_sub = q_buf.subslice(boff, cbytes);
        auto k_sub = k_buf.subslice(boff, cbytes);
        auto v_sub = v_buf.subslice(boff, cbytes);
        auto c_sub = ctx.subslice(boff, cbytes);

        if (use_f16) {
            metal::MetalArenaScope fsc(eng.arena());
            size_t n_qkv = static_cast<size_t>(gi) * row_i_elems;
            size_t n_sc = static_cast<size_t>(gi) * H * LL;
            auto q16 = eng.arena().alloc<uint16_t>(n_qkv);
            auto k16 = eng.arena().alloc<uint16_t>(n_qkv);
            eng.ctx().cast_f32_to_f16(q_sub, q16, n_qkv);
            eng.ctx().cast_f32_to_f16(k_sub, k16, n_qkv);
            eng.ctx().gemm_batched(gi * H, false, true, L, L, hd,
                                   q16, static_cast<size_t>(L) * hd,
                                   k16, static_cast<size_t>(L) * hd,
                                   scores, static_cast<size_t>(LL),
                                   scale, 0.0f, true);

            TriAttnParams sm_p{static_cast<uint32_t>(L), static_cast<uint32_t>(H),
                               static_cast<uint32_t>(hd), static_cast<uint32_t>(i0),
                               static_cast<uint32_t>(gi)};
            eng.ctx().dispatch_grid("atlas_triattn_mask_bias_softmax_f32",
                                    static_cast<uint32_t>(gi * H * L), 1, 1, sm_threads, 1, 1,
                                    {{scores, 0}, {bias, 1}, {mask_in, 2}},
                                    &sm_p, sizeof(sm_p), 3);

            auto s16 = eng.arena().alloc<uint16_t>(n_sc);
            auto v16 = eng.arena().alloc<uint16_t>(n_qkv);
            eng.ctx().cast_f32_to_f16(scores, s16, n_sc);
            eng.ctx().cast_f32_to_f16(v_sub, v16, n_qkv);
            eng.ctx().gemm_batched(gi * H, false, false, L, hd, L,
                                   s16, static_cast<size_t>(LL),
                                   v16, static_cast<size_t>(L) * hd,
                                   c_sub, static_cast<size_t>(L) * hd,
                                   1.0f, 0.0f, true);
        } else {
            eng.ctx().gemm_batched(gi * H, false, true, L, L, hd,
                                   q_sub, static_cast<size_t>(L) * hd,
                                   k_sub, static_cast<size_t>(L) * hd,
                                   scores, static_cast<size_t>(LL),
                                   scale, 0.0f, false);

            TriAttnParams sm_p{static_cast<uint32_t>(L), static_cast<uint32_t>(H),
                               static_cast<uint32_t>(hd), static_cast<uint32_t>(i0),
                               static_cast<uint32_t>(gi)};
            eng.ctx().dispatch_grid("atlas_triattn_mask_bias_softmax_f32",
                                    static_cast<uint32_t>(gi * H * L), 1, 1, sm_threads, 1, 1,
                                    {{scores, 0}, {bias, 1}, {mask_in, 2}},
                                    &sm_p, sizeof(sm_p), 3);

            eng.ctx().gemm_batched(gi * H, false, false, L, hd, L,
                                   scores, static_cast<size_t>(LL),
                                   v_sub, static_cast<size_t>(L) * hd,
                                   c_sub, static_cast<size_t>(L) * hd,
                                   1.0f, 0.0f, false);
        }
    }

    eng.ctx().dispatch_1d("atlas_triattn_merge_gate_f32", tot, 256,
                          {{ctx, 0}, {g, 1}, {z_in, 2}}, &tp, sizeof(tp), 3);
    if (starting) {
        eng.run_linear(z_in, w.linear_out_w, empty, d_z, LL, C, C, true, /*beta=*/1.0f);
    } else {
        auto out_t = eng.arena().alloc<float>(tot);
        eng.run_linear(z_in, w.linear_out_w, empty, out_t, LL, C, C, true, /*beta=*/0.0f);
        eng.ctx().dispatch_1d("atlas_add_transposed_ij_llc_f32", tot, 256,
                              {{out_t, 0}, {d_z, 1}}, &pd_c, sizeof(pd_c), 2);
    }
}

void run_transition_metal(AtlasFoldEngine& eng,
                          const metal::MetalSlice& d_x,
                          const TransitionWeights& w, int rows) {
    metal::MetalArenaScope sc(eng.arena());
    const metal::MetalSlice empty{};
    auto x_ln = eng.arena().alloc<float>(static_cast<size_t>(rows) * w.C);
    auto h2 = eng.arena().alloc<float>(static_cast<size_t>(rows) * 2 * w.I);
    auto h = eng.arena().alloc<float>(static_cast<size_t>(rows) * w.I);
    eng.run_layernorm(d_x, w.ln_w, w.ln_b, x_ln, rows, w.C, 1e-5f);
    eng.run_linear(x_ln, w.w1, empty, h2, rows, 2 * w.I, w.C, true);
    eng.run_swiglu(h2, h, rows, w.I);
    eng.run_linear(h, w.w2, empty, d_x, rows, w.C, w.I, true, /*beta=*/1.0f);
}

}  // namespace

void AtlasFoldEngine::run_pair_block_gpu(const PairBlockWeights& bw,
                                         const metal::MetalSlice& d_s,
                                         const metal::MetalSlice& d_z,
                                         const metal::MetalSlice& d_seq_mask,
                                         const metal::MetalSlice& d_pair_mask,
                                         int L) {
    metal::MetalArenaScope sc(arena_);
    const int LL = L * L;
    const int Cz = bw.c_z;
    const int Cs = bw.c_s;
    const metal::MetalSlice empty{};

    // Step 1: Single-to-Pair (PairwiseProdDiff, LMStack only)
    if (bw.has_single_to_pair && d_s.valid()) {
        metal::MetalArenaScope s1(arena_);
        auto s_ln = arena_.alloc<float>(static_cast<size_t>(L) * Cs);
        auto s_proj = arena_.alloc<float>(static_cast<size_t>(L) * 2 * Cz);
        auto pd = arena_.alloc<float>(static_cast<size_t>(LL) * 2 * Cz);
        run_layernorm(d_s, bw.s2p.ln_w, bw.s2p.ln_b, s_ln, L, Cs, 1e-5f);
        run_linear(s_ln, bw.s2p.linear_in_w, bw.s2p.linear_in_b, s_proj, L, 2 * Cz, Cs, true);
        PairDimParams pp{static_cast<uint32_t>(L), static_cast<uint32_t>(Cz), 0};
        ctx_.dispatch_1d("atlas_pairwise_prod_diff_f32",
                         static_cast<size_t>(LL) * Cz, 256,
                         {{s_proj, 0}, {pd, 1}}, &pp, sizeof(pp), 2);
        run_linear(pd, bw.s2p.linear_out_w, empty, d_z, LL, Cz, 2 * Cz, true, /*beta=*/1.0f);
    }

    // Step 2: Pair-to-Pair
    run_trimul_metal(*this, d_z, d_pair_mask, bw.tri_mul_out, L, Cz, true);
    run_trimul_metal(*this, d_z, d_pair_mask, bw.tri_mul_in, L, Cz, false);
    run_triattn_metal(*this, d_z, d_pair_mask, bw.tri_attn_start, L, Cz, bw.num_heads_tri, true);
    run_triattn_metal(*this, d_z, d_pair_mask, bw.tri_attn_end, L, Cz, bw.num_heads_tri, false);
    run_transition_metal(*this, d_z, bw.trans_z, LL);
    run_mask_rows_inplace(d_z, d_pair_mask, LL, Cz);

    // Step 3: Pair-to-Single
    if (bw.has_pair_to_single && d_s.valid()) {
        metal::MetalArenaScope s3(arena_);
        const int H = bw.num_heads_attn;
        const int hd = Cs / H;
        const size_t tot_s = static_cast<size_t>(L) * Cs;

        auto z_ln = arena_.alloc<float>(static_cast<size_t>(LL) * Cz);
        auto pair_bias = arena_.alloc<float>(static_cast<size_t>(LL) * H);
        run_layernorm(d_z, bw.attn_s.p2s_ln_w, bw.attn_s.p2s_ln_b, z_ln, LL, Cz, 1e-5f);
        run_linear(z_ln, bw.attn_s.p2s_w, empty, pair_bias, LL, H, Cz, true);

        auto s_ln = arena_.alloc<float>(tot_s);
        auto q_raw = arena_.alloc<float>(tot_s);
        auto k_raw = arena_.alloc<float>(tot_s);
        auto v_raw = arena_.alloc<float>(tot_s);
        auto g_raw = arena_.alloc<float>(tot_s);
        run_layernorm(d_s, bw.attn_s.ln_a_w, bw.attn_s.ln_a_b, s_ln, L, Cs, 1e-5f);
        run_linear(s_ln, bw.attn_s.q_w, bw.attn_s.q_b, q_raw, L, Cs, Cs, true);
        run_linear(s_ln, bw.attn_s.k_w, empty, k_raw, L, Cs, Cs, true);
        run_linear(s_ln, bw.attn_s.v_w, empty, v_raw, L, Cs, Cs, true);
        run_linear(s_ln, bw.attn_s.g_w, empty, g_raw, L, Cs, Cs, true);

        auto q_h = arena_.alloc<float>(tot_s);
        auto k_h = arena_.alloc<float>(tot_s);
        auto v_h = arena_.alloc<float>(tot_s);
        BatchedHeadParams bhp{1, static_cast<uint32_t>(L), static_cast<uint32_t>(H),
                              static_cast<uint32_t>(hd)};
        ctx_.dispatch_1d("atlas_split_heads_batched_f32", tot_s, 256,
                         {{q_raw, 0}, {q_h, 1}}, &bhp, sizeof(bhp), 2);
        ctx_.dispatch_1d("atlas_split_heads_batched_f32", tot_s, 256,
                         {{k_raw, 0}, {k_h, 1}}, &bhp, sizeof(bhp), 2);
        ctx_.dispatch_1d("atlas_split_heads_batched_f32", tot_s, 256,
                         {{v_raw, 0}, {v_h, 1}}, &bhp, sizeof(bhp), 2);

        auto scores = arena_.alloc<float>(static_cast<size_t>(H) * LL);
        auto ctx_h = arena_.alloc<float>(tot_s);
        float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        ctx_.gemm_batched(H, false, true, L, L, hd,
                          q_h, static_cast<size_t>(L) * hd,
                          k_h, static_cast<size_t>(L) * hd,
                          scores, static_cast<size_t>(LL),
                          scale, 0.0f, false);

        SelfAttnSoftmaxParams sp{1, static_cast<uint32_t>(H), static_cast<uint32_t>(L)};
        uint32_t sm_threads = (L <= 64) ? 64 : ((L <= 128) ? 128 : 256);
        ctx_.dispatch_grid("atlas_self_attn_mask_bias_softmax_f32",
                           static_cast<uint32_t>(H * L), 1, 1, sm_threads, 1, 1,
                           {{scores, 0}, {pair_bias, 1}, {d_seq_mask, 2}},
                           &sp, sizeof(sp), 3);

        ctx_.gemm_batched(H, false, false, L, hd, L,
                          scores, static_cast<size_t>(LL),
                          v_h, static_cast<size_t>(L) * hd,
                          ctx_h, static_cast<size_t>(L) * hd,
                          1.0f, 0.0f, false);

        ctx_.dispatch_1d("atlas_merge_heads_gate_batched_f32", tot_s, 256,
                         {{ctx_h, 0}, {g_raw, 1}, {s_ln, 2}}, &bhp, sizeof(bhp), 3);
        run_linear(s_ln, bw.attn_s.o_w, empty, d_s, L, Cs, Cs, true, /*beta=*/1.0f);

        run_transition_metal(*this, d_s, bw.trans_s, L);
        run_mask_rows_inplace(d_s, d_seq_mask, L, Cs);
    }
}

void AtlasFoldEngine::run_template_module_gpu(const AtlasFoldFeatures& feat,
                                              const metal::MetalSlice& d_z,
                                              const metal::MetalSlice& d_seq_mask,
                                              const metal::MetalSlice& d_pair_mask,
                                              const metal::MetalSlice& d_asym_id,
                                              const metal::MetalSlice& d_z_out) {
    const int L = feat.L_pad;
    const int LL = L * L;
    const int Cz = weights_.fold_cfg.channel_z;
    const int Ct = weights_.fold_cfg.channel_tmpl;  // 64

    if (!weights_.fold_cfg.has_template || feat.templates.T <= 0) {
        ctx_.fill_zero(d_z_out, static_cast<size_t>(LL) * Cz * sizeof(float));
        return;
    }

    // Flush any pending GPU batch BEFORE writing template host tensors into MetalArena
    // (prevents CPU memcpy aliasing uncommitted arena slices from prior scopes).
    bool was_batched = ctx_.in_batch();
    if (was_batched) {
        ctx_.commit_and_wait();
        ++batch_stats_.hits;
    }

    metal::MetalArenaScope sc(arena_);
    const auto& tw = weights_.fold_w.tmpl;
    const auto& tf = feat.templates;
    const int T = tf.T;
    const metal::MetalSlice empty{};

    auto d_t_aa = arena_.alloc<float>(static_cast<size_t>(T) * L * 21);
    auto d_t_pb = arena_.alloc<float>(static_cast<size_t>(T) * L * 3);
    auto d_t_pbm = arena_.alloc<float>(static_cast<size_t>(T) * L);
    auto d_t_bb = arena_.alloc<float>(static_cast<size_t>(T) * L * 9);
    auto d_t_bbm = arena_.alloc<float>(static_cast<size_t>(T) * L);
    std::memcpy(d_t_aa.ptr<float>(), tf.aatype.data(), static_cast<size_t>(T) * L * 21 * sizeof(float));
    std::memcpy(d_t_pb.ptr<float>(), tf.pseudo_beta.data(), static_cast<size_t>(T) * L * 3 * sizeof(float));
    std::memcpy(d_t_pbm.ptr<float>(), tf.pseudo_beta_mask.data(), static_cast<size_t>(T) * L * sizeof(float));
    std::memcpy(d_t_bb.ptr<float>(), tf.backbone_coords.data(), static_cast<size_t>(T) * L * 9 * sizeof(float));
    std::memcpy(d_t_bbm.ptr<float>(), tf.backbone_frame_mask.data(), static_cast<size_t>(T) * L * sizeof(float));

    ctx_.begin_batch();
    auto z_ln = arena_.alloc<float>(static_cast<size_t>(LL) * Cz);
    auto z_proj = arena_.alloc<float>(static_cast<size_t>(LL) * Ct);
    run_layernorm(d_z, tw.proj_z_ln_w, tw.proj_z_ln_b, z_ln, LL, Cz, 1e-5f);
    run_linear(z_ln, tw.proj_z_w, empty, z_proj, LL, Ct, Cz, true);

    auto u = arena_.alloc<float>(static_cast<size_t>(LL) * Ct);
    ctx_.fill_zero(u, static_cast<size_t>(LL) * Ct * sizeof(float));

    auto a_i = arena_.alloc<float>(static_cast<size_t>(LL) * 86);
    auto v = arena_.alloc<float>(static_cast<size_t>(LL) * Ct);
    float n_valid_t = 0.0f;
    PairDimParams pp{static_cast<uint32_t>(L), 86, 0};

    for (int t = 0; t < T; ++t) {
        float tmask = tf.template_mask[t];
        n_valid_t += tmask;

        auto aa_t = d_t_aa.subslice(static_cast<size_t>(t) * L * 21 * sizeof(float), static_cast<size_t>(L) * 21 * sizeof(float));
        auto pb_t = d_t_pb.subslice(static_cast<size_t>(t) * L * 3 * sizeof(float), static_cast<size_t>(L) * 3 * sizeof(float));
        auto pbm_t = d_t_pbm.subslice(static_cast<size_t>(t) * L * sizeof(float), static_cast<size_t>(L) * sizeof(float));
        auto bb_t = d_t_bb.subslice(static_cast<size_t>(t) * L * 9 * sizeof(float), static_cast<size_t>(L) * 9 * sizeof(float));
        auto bbm_t = d_t_bbm.subslice(static_cast<size_t>(t) * L * sizeof(float), static_cast<size_t>(L) * sizeof(float));

        ctx_.dispatch_1d("atlas_template_pair_features_f32", static_cast<size_t>(LL), 256,
                         {{aa_t, 0}, {pb_t, 1}, {pbm_t, 2}, {bb_t, 3}, {bbm_t, 4},
                          {d_pair_mask, 5}, {d_asym_id, 6}, {a_i, 7}},
                         &pp, sizeof(pp), 8);

        ctx_.copy(v, z_proj, static_cast<size_t>(LL) * Ct * sizeof(float));
        run_linear(a_i, tw.linear_template_w, empty, v, LL, Ct, 86, true, /*beta=*/1.0f);

        for (size_t b = 0; b < tw.blocks.size(); ++b) {
            run_pair_block_gpu(tw.blocks[b], empty, v, d_seq_mask, d_pair_mask, L);
        }
        run_layernorm(v, tw.ln_out_w, tw.ln_out_b, v, LL, Ct, 1e-5f);
        if (tmask > 0.0f) {
            run_axpy_inplace(u, v, tmask, static_cast<size_t>(LL) * Ct);
        }
        if (t + 1 < T) {
            ctx_.commit_and_wait();
            ++batch_stats_.hits;
            ctx_.begin_batch();
        }
    }

    float inv_n = 1.0f / std::max(n_valid_t, 1.0f);
    run_relu_inplace(u, static_cast<size_t>(LL) * Ct);
    if (inv_n != 1.0f) {
        auto u_scaled = arena_.alloc<float>(static_cast<size_t>(LL) * Ct);
        ctx_.fill_zero(u_scaled, static_cast<size_t>(LL) * Ct * sizeof(float));
        run_axpy_inplace(u_scaled, u, inv_n, static_cast<size_t>(LL) * Ct);
        run_linear(u_scaled, tw.linear_out_w, empty, d_z_out, LL, Cz, Ct, true);
    } else {
        run_linear(u, tw.linear_out_w, empty, d_z_out, LL, Cz, Ct, true);
    }
    ctx_.commit_and_wait();
    ++batch_stats_.hits;
    if (was_batched) {
        ctx_.begin_batch();
    }
}

void AtlasFoldEngine::run_trunk_gpu(const AtlasFoldFeatures& feat,
                                    int num_recycles,
                                    float mlm_prob,
                                    uint64_t seed,
                                    const metal::MetalSlice& d_aatype,
                                    const metal::MetalSlice& d_seq_rel_pos,
                                    const metal::MetalSlice& d_seq_mask,
                                    const metal::MetalSlice& d_pair_mask,
                                    const metal::MetalSlice& d_asym_id,
                                    const metal::MetalSlice& d_seq_tok_idx,
                                    const metal::MetalSlice& d_lm_pos,
                                    const metal::MetalSlice& d_lm_seq,
                                    const metal::MetalSlice& d_s_out,
                                    const metal::MetalSlice& d_z_out,
                                    double* lm_ms_out,
                                    double* trunk_ms_out) {
    metal::MetalArenaScope sc(arena_);
    const auto& fc = weights_.fold_cfg;
    const auto& fw = weights_.fold_w;
    const int L = feat.L_pad;
    const int LL = L * L;
    const int Cs = fc.channel_s;
    const int Cz = fc.channel_z;
    const int Clm = fc.channel_lm;
    const metal::MetalSlice empty{};

    auto d_s_prev = arena_.alloc<float>(static_cast<size_t>(L) * Cs);
    auto d_z_prev = arena_.alloc<float>(static_cast<size_t>(LL) * Cz);
    auto d_s_base = arena_.alloc<float>(static_cast<size_t>(L) * Cs);
    auto d_z_base = arena_.alloc<float>(static_cast<size_t>(LL) * Cz);

    // Precompute static base s_base and z_base
    {
        ctx_.begin_batch();
        ctx_.fill_zero(d_s_prev, static_cast<size_t>(L) * Cs * sizeof(float));
        ctx_.fill_zero(d_z_prev, static_cast<size_t>(LL) * Cz * sizeof(float));
        metal::MetalArenaScope sb(arena_);
        run_linear(d_aatype, fw.s_init_w, empty, d_s_base, L, Cs, kNumRestypes, true);
        auto z_ab = arena_.alloc<float>(static_cast<size_t>(L) * 2 * Cz);
        run_linear(d_aatype, fw.z_init_w, empty, z_ab, L, 2 * Cz, kNumRestypes, true);
        PairDimParams pp{static_cast<uint32_t>(L), static_cast<uint32_t>(Cz), 0};
        ctx_.dispatch_1d("atlas_z_init_outer_f32", static_cast<size_t>(LL) * Cz, 256,
                         {{z_ab, 0}, {d_z_base, 1}}, &pp, sizeof(pp), 2);
        run_linear(d_seq_rel_pos, fw.z_rel_pos_w, empty, d_z_base, LL, Cz, kSeqRelPosDim, true, /*beta=*/1.0f);
        ctx_.commit_and_wait();
        ++batch_stats_.hits;
    }

    auto d_s_lm = arena_.alloc<float>(static_cast<size_t>(L) * Clm);
    auto d_z_lm = arena_.alloc<float>(static_cast<size_t>(LL) * Cz);
    auto d_s_lm_proj = arena_.alloc<float>(static_cast<size_t>(L) * Cs);
    auto d_z_lm_proj = arena_.alloc<float>(static_cast<size_t>(LL) * Cz);
    auto d_lm_ids = arena_.alloc<int32_t>(static_cast<size_t>(feat.lm_S));

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::vector<int32_t> h_ids_masked(feat.lm_S);

    double total_lm_ms = 0.0;
    double total_trunk_ms = 0.0;
    bool cached_det_lm = false;

    for (int r = 0; r <= num_recycles; ++r) {
        // 1. Run LM embedder
        if (!cached_det_lm) {
            auto t0 = std::chrono::steady_clock::now();
            h_ids_masked = feat.lm_input_ids;
            if (mlm_prob > 0.0f) {
                for (int i = 0; i < feat.lm_S; ++i) {
                    if (u01(rng) < mlm_prob && is_lm_aa_idx(h_ids_masked[i])) {
                        h_ids_masked[i] = kLmMaskIdx;
                    }
                }
            }
            std::memcpy(d_lm_ids.ptr<int32_t>(), h_ids_masked.data(),
                        static_cast<size_t>(feat.lm_S) * sizeof(int32_t));

            run_lm_embedder_gpu(feat, d_lm_ids, d_lm_pos, d_lm_seq, d_seq_tok_idx,
                                d_seq_mask, d_pair_mask, d_asym_id, d_s_lm, d_z_lm);

            {
                metal::MetalArenaScope sp(arena_);
                ctx_.begin_batch();
                auto slm_ln = arena_.alloc<float>(static_cast<size_t>(L) * Clm);
                auto zlm_ln = arena_.alloc<float>(static_cast<size_t>(LL) * Cz);
                run_layernorm(d_s_lm, fw.proj_s_lm_ln_w, fw.proj_s_lm_ln_b, slm_ln, L, Clm, 1e-5f);
                run_linear(slm_ln, fw.proj_s_lm_w, empty, d_s_lm_proj, L, Cs, Clm, true);
                run_layernorm(d_z_lm, fw.proj_z_lm_ln_w, fw.proj_z_lm_ln_b, zlm_ln, LL, Cz, 1e-5f);
                run_linear(zlm_ln, fw.proj_z_lm_w, empty, d_z_lm_proj, LL, Cz, Cz, true);
                ctx_.commit_and_wait();
                ++batch_stats_.hits;
            }
            auto t1 = std::chrono::steady_clock::now();
            total_lm_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (mlm_prob <= 0.0f) cached_det_lm = true;
        }

        // 2. Trunk recycle body
        auto t2 = std::chrono::steady_clock::now();
        {
            metal::MetalArenaScope rb(arena_);
            ctx_.begin_batch();
            ctx_.copy(d_s_out, d_s_base, static_cast<size_t>(L) * Cs * sizeof(float));
            ctx_.copy(d_z_out, d_z_base, static_cast<size_t>(LL) * Cz * sizeof(float));
            {
                metal::MetalArenaScope rc(arena_);
                auto sp_ln = arena_.alloc<float>(static_cast<size_t>(L) * Cs);
                auto zp_ln = arena_.alloc<float>(static_cast<size_t>(LL) * Cz);
                run_layernorm(d_s_prev, fw.recycle_s_ln_w, fw.recycle_s_ln_b, sp_ln, L, Cs, 1e-5f);
                run_linear(sp_ln, fw.recycle_s_w, empty, d_s_out, L, Cs, Cs, true, /*beta=*/1.0f);
                run_layernorm(d_z_prev, fw.recycle_z_ln_w, fw.recycle_z_ln_b, zp_ln, LL, Cz, 1e-5f);
                run_linear(zp_ln, fw.recycle_z_w, empty, d_z_out, LL, Cz, Cz, true, /*beta=*/1.0f);
            }
            run_axpy_inplace(d_s_out, d_s_lm_proj, 1.0f, static_cast<size_t>(L) * Cs);
            run_axpy_inplace(d_z_out, d_z_lm_proj, 1.0f, static_cast<size_t>(LL) * Cz);

            if (fc.has_template && feat.templates.T > 0) {
                auto d_z_tmpl = arena_.alloc<float>(static_cast<size_t>(LL) * Cz);
                run_template_module_gpu(feat, d_z_out, d_seq_mask, d_pair_mask, d_asym_id, d_z_tmpl);
                run_axpy_inplace(d_z_out, d_z_tmpl, 1.0f, static_cast<size_t>(LL) * Cz);
            }

            // Periodic commit every 4 main_stack blocks to stay well under macOS GPU watchdog
            for (int b = 0; b < fc.main_blocks; ++b) {
                run_pair_block_gpu(fw.main_stack[b], d_s_out, d_z_out, d_seq_mask, d_pair_mask, L);
                if (((b + 1) % 4) == 0 && (b + 1) < fc.main_blocks) {
                    ctx_.commit_and_wait();
                    ++batch_stats_.hits;
                    ctx_.begin_batch();
                }
            }
            ctx_.copy(d_s_prev, d_s_out, static_cast<size_t>(L) * Cs * sizeof(float));
            ctx_.copy(d_z_prev, d_z_out, static_cast<size_t>(LL) * Cz * sizeof(float));
            ctx_.commit_and_wait();
            ++batch_stats_.hits;
        }
        auto t3 = std::chrono::steady_clock::now();
        total_trunk_ms += std::chrono::duration<double, std::milli>(t3 - t2).count();
    }

    if (lm_ms_out) *lm_ms_out = total_lm_ms;
    if (trunk_ms_out) *trunk_ms_out = total_trunk_ms;
}

void AtlasFoldEngine::run_distogram_head_gpu(const metal::MetalSlice& d_z, int L,
                                             const metal::MetalSlice& d_logits) {
    metal::MetalArenaScope sc(arena_);
    const int LL = L * L;
    const int Cz = weights_.fold_cfg.channel_z;
    const int B = weights_.fold_cfg.num_distogram_bins;
    const metal::MetalSlice empty{};
    bool was_batched = ctx_.in_batch();
    if (!was_batched) ctx_.begin_batch();

    auto raw = arena_.alloc<float>(static_cast<size_t>(LL) * B);
    run_linear(d_z, weights_.fold_w.distogram_w, empty, raw, LL, B, Cz, true);
    PairDimParams pp{static_cast<uint32_t>(L), static_cast<uint32_t>(B), 0};
    ctx_.dispatch_1d("atlas_symmetrize_pair_f32", static_cast<size_t>(LL) * B, 256,
                     {{raw, 0}, {d_logits, 1}}, &pp, sizeof(pp), 2);

    if (!was_batched) {
        ctx_.commit_and_wait();
        ++batch_stats_.hits;
    }
}

void AtlasFoldEngine::run_confidence_head_gpu(const AtlasFoldFeatures& feat,
                                              int N_samples,
                                              const metal::MetalSlice& d_aatype,
                                              const metal::MetalSlice& d_seq_mask,
                                              const metal::MetalSlice& d_pair_mask,
                                              const metal::MetalSlice& d_pseudo_beta,
                                              const metal::MetalSlice& d_s,
                                              const metal::MetalSlice& d_z,
                                              const metal::MetalSlice& d_coords,
                                              const metal::MetalSlice& d_plddt_logits_out,
                                              const metal::MetalSlice& d_exp_res_logits_out,
                                              const metal::MetalSlice& d_pae_logits_out,
                                              const metal::MetalSlice& d_pde_logits_out) {
    metal::MetalArenaScope sc(arena_);
    const auto& fc = weights_.fold_cfg;
    const auto& cw = weights_.fold_w.conf;
    const int L = feat.L_pad;
    const int LL = L * L;
    const int Cs = fc.channel_s;
    const int Cz = fc.channel_z;
    const metal::MetalSlice empty{};

    auto s_base = arena_.alloc<float>(static_cast<size_t>(L) * Cs);
    auto z_base = arena_.alloc<float>(static_cast<size_t>(LL) * Cz);

    ctx_.begin_batch();
    if (cw.is_multimer) {
        metal::MetalArenaScope sp(arena_);
        auto s_ln = arena_.alloc<float>(static_cast<size_t>(L) * Cs);
        run_layernorm(d_s, cw.proj_s_ln_w, cw.proj_s_ln_b, s_ln, L, Cs, 1e-5f);
        run_linear(s_ln, cw.proj_s_w, empty, s_base, L, Cs, Cs, true);
    } else {
        ctx_.copy(s_base, d_s, static_cast<size_t>(L) * Cs * sizeof(float));
    }
    ctx_.copy(z_base, d_z, static_cast<size_t>(LL) * Cz * sizeof(float));
    {
        metal::MetalArenaScope sa(arena_);
        auto aa_emb = arena_.alloc<float>(static_cast<size_t>(L) * Cz);
        run_linear(d_aatype, cw.embed_aa_w, empty, aa_emb, L, Cz, kNumRestypes, true);
        run_outer_sum(aa_emb, aa_emb, z_base, L, Cz, /*accumulate=*/true);
    }
    ctx_.commit_and_wait();
    ++batch_stats_.hits;

    auto disto = arena_.alloc<float>(static_cast<size_t>(LL) * 39);
    auto s_cur = arena_.alloc<float>(static_cast<size_t>(L) * Cs);
    auto z_cur = arena_.alloc<float>(static_cast<size_t>(LL) * Cz);
    auto z_cur2 = arena_.alloc<float>(static_cast<size_t>(LL) * Cz);
    auto s_ln_h = arena_.alloc<float>(static_cast<size_t>(L) * Cs);
    auto z_ln_h = arena_.alloc<float>(static_cast<size_t>(LL) * Cz);

    PairDimParams pp_dist{static_cast<uint32_t>(L), 39, 0};
    PairDimParams pp_sym{static_cast<uint32_t>(L), static_cast<uint32_t>(Cz), 0};

    for (int n = 0; n < N_samples; ++n) {
        ctx_.begin_batch();
        auto coords_n = d_coords.subslice(static_cast<size_t>(n) * L * 14 * 3 * sizeof(float),
                                          static_cast<size_t>(L) * 14 * 3 * sizeof(float));
        ctx_.dispatch_1d("atlas_confidence_cbeta_distogram_f32", static_cast<size_t>(LL), 256,
                         {{coords_n, 0}, {d_pseudo_beta, 1}, {disto, 2}},
                         &pp_dist, sizeof(pp_dist), 3);

        ctx_.copy(s_cur, s_base, static_cast<size_t>(L) * Cs * sizeof(float));
        ctx_.copy(z_cur, z_base, static_cast<size_t>(LL) * Cz * sizeof(float));
        run_linear(disto, cw.linear_dist_w, empty, z_cur, LL, Cz, 39, true, /*beta=*/1.0f);

        metal::MetalSlice z_final = z_cur;
        if (cw.is_multimer) {
            for (size_t b = 0; b < cw.shared_stack.size(); ++b) {
                run_pair_block_gpu(cw.shared_stack[b], s_cur, z_cur, d_seq_mask, d_pair_mask, L);
                if (((b + 1) % 2) == 0 && (b + 1) < cw.shared_stack.size()) {
                    ctx_.commit_and_wait();
                    ++batch_stats_.hits;
                    ctx_.begin_batch();
                }
            }
        } else {
            ctx_.copy(z_cur2, z_cur, static_cast<size_t>(LL) * Cz * sizeof(float));
            for (size_t b = 0; b < cw.single_stack.size(); ++b) {
                run_pair_block_gpu(cw.single_stack[b], s_cur, z_cur, d_seq_mask, d_pair_mask, L);
            }
            ctx_.commit_and_wait();
            ++batch_stats_.hits;
            ctx_.begin_batch();
            for (size_t b = 0; b < cw.pair_stack.size(); ++b) {
                run_pair_block_gpu(cw.pair_stack[b], empty, z_cur2, d_seq_mask, d_pair_mask, L);
            }
            z_final = z_cur2;
        }

        // Confidence heads run in FP32 (matching upstream `autocast(enabled=False)`)
        auto plddt_out = d_plddt_logits_out.subslice(
            static_cast<size_t>(n) * L * fc.num_plddt_bins * sizeof(float),
            static_cast<size_t>(L) * fc.num_plddt_bins * sizeof(float));
        run_layernorm(s_cur, cw.plddt_ln_w, cw.plddt_ln_b, s_ln_h, L, Cs, 1e-5f);
        run_linear(s_ln_h, cw.plddt_w, empty, plddt_out, L, fc.num_plddt_bins, Cs, /*allow_fast=*/false);

        auto exp_out = d_exp_res_logits_out.subslice(
            static_cast<size_t>(n) * L * 37 * sizeof(float),
            static_cast<size_t>(L) * 37 * sizeof(float));
        run_layernorm(s_cur, cw.exp_res_ln_w, cw.exp_res_ln_b, s_ln_h, L, Cs, 1e-5f);
        run_linear(s_ln_h, cw.exp_res_w, empty, exp_out, L, 37, Cs, /*allow_fast=*/false);

        auto pae_out = d_pae_logits_out.subslice(
            static_cast<size_t>(n) * LL * fc.num_pae_bins * sizeof(float),
            static_cast<size_t>(LL) * fc.num_pae_bins * sizeof(float));
        run_layernorm(z_final, cw.pae_ln_w, cw.pae_ln_b, z_ln_h, LL, Cz, 1e-5f);
        run_linear(z_ln_h, cw.pae_w, empty, pae_out, LL, fc.num_pae_bins, Cz, /*allow_fast=*/false);

        if (cw.is_multimer && d_pde_logits_out.valid()) {
            auto pde_out = d_pde_logits_out.subslice(
                static_cast<size_t>(n) * LL * fc.num_pde_bins * sizeof(float),
                static_cast<size_t>(LL) * fc.num_pde_bins * sizeof(float));
            ctx_.dispatch_1d("atlas_symmetrize_pair_f32", static_cast<size_t>(LL) * Cz, 256,
                             {{z_final, 0}, {z_cur2, 1}}, &pp_sym, sizeof(pp_sym), 2);
            run_layernorm(z_cur2, cw.pde_ln_w, cw.pde_ln_b, z_ln_h, LL, Cz, 1e-5f);
            run_linear(z_ln_h, cw.pde_w, empty, pde_out, LL, fc.num_pde_bins, Cz, /*allow_fast=*/false);
        }
        ctx_.commit_and_wait();
        ++batch_stats_.hits;
    }
}

}  // namespace atlasfold
}  // namespace vprot
