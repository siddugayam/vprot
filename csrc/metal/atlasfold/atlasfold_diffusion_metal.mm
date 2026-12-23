#include "atlasfold_metal_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

namespace vprot {
namespace atlasfold {

namespace {

struct AlphaCountParams {
    uint64_t n;
    float alpha;
};

struct RowColParams {
    uint32_t rows;
    uint32_t cols;
};

struct ConcatParams {
    uint32_t rows;
    uint32_t C1;
    uint32_t C2;
};

struct FourierParams {
    uint32_t dim;
    float c_noise;
};

struct UnpackPairBiasParams {
    uint32_t L;
    uint32_t n_blocks;
    uint32_t H;
};

struct AtomRelPosParams {
    uint32_t L;
    uint32_t W;
};

struct UnpackAtomBiasParams {
    uint32_t W;
    uint32_t n_blocks;
    uint32_t H;
};

struct AtomBatchParams {
    uint32_t N;
    uint32_t L;
    uint32_t W;
    uint32_t C;
};

struct BatchedHeadParams {
    uint32_t M_batches;
    uint32_t Seq;
    uint32_t H;
    uint32_t hd;
};

struct AtomSoftmaxParams {
    uint32_t N;
    uint32_t W;
    uint32_t H;
};

struct SelfAttnSoftmaxParams {
    uint32_t N;
    uint32_t H;
    uint32_t L;
};

struct EdmCombineParams {
    uint32_t N;
    uint32_t L;
    float c_skip;
    float c_out;
};

void run_adaln_metal(AtlasFoldEngine& eng,
                     const metal::MetalSlice& a,
                     const metal::MetalSlice& cond,
                     const AdaLNWeights& w,
                     const metal::MetalSlice& out,
                     int rows, int cond_rows, int Ca, int Ccond,
                     bool allow_fast) {
    metal::MetalArenaScope sc(eng.arena());
    const metal::MetalSlice empty{};
    auto a_norm = eng.arena().alloc<float>(static_cast<size_t>(rows) * Ca);
    auto c_norm = eng.arena().alloc<float>(static_cast<size_t>(cond_rows) * Ccond);
    auto g = eng.arena().alloc<float>(static_cast<size_t>(cond_rows) * Ca);
    auto b = eng.arena().alloc<float>(static_cast<size_t>(cond_rows) * Ca);
    eng.run_layernorm(a, empty, empty, a_norm, rows, Ca, 1e-5f);
    eng.run_layernorm(cond, w.ln_cond_w, empty, c_norm, cond_rows, Ccond, 1e-5f);
    eng.run_linear(c_norm, w.g_w, w.g_b, g, cond_rows, Ca, Ccond, allow_fast);
    eng.run_linear(c_norm, w.bias_w, empty, b, cond_rows, Ca, Ccond, allow_fast);
    eng.run_adaln_combine(a_norm, g, b, out, rows, Ca, cond_rows);
}

void run_cond_transition_metal(AtlasFoldEngine& eng,
                               const metal::MetalSlice& d_a,
                               const metal::MetalSlice& d_cond,
                               const CondTransitionWeights& w,
                               int rows, int cond_rows,
                               bool allow_fast) {
    metal::MetalArenaScope sc(eng.arena());
    const metal::MetalSlice empty{};
    auto a_mod = eng.arena().alloc<float>(static_cast<size_t>(rows) * w.c_a);
    run_adaln_metal(eng, d_a, d_cond, w.adaln, a_mod,
                    rows, cond_rows, w.c_a, w.c_cond, allow_fast);

    auto h2 = eng.arena().alloc<float>(static_cast<size_t>(rows) * 2 * w.I);
    auto h = eng.arena().alloc<float>(static_cast<size_t>(rows) * w.I);
    auto out = eng.arena().alloc<float>(static_cast<size_t>(rows) * w.c_a);
    auto g = eng.arena().alloc<float>(static_cast<size_t>(cond_rows) * w.c_a);

    eng.run_linear(a_mod, w.swiglu_w, empty, h2, rows, 2 * w.I, w.c_a, allow_fast);
    eng.run_swiglu(h2, h, rows, w.I);
    eng.run_linear(h, w.out_w, empty, out, rows, w.c_a, w.I, allow_fast);
    eng.run_linear(d_cond, w.g_w, w.g_b, g, cond_rows, w.c_a, w.c_cond, allow_fast);

    size_t g_stride = (cond_rows < rows) ? static_cast<size_t>(cond_rows) * w.c_a : 0;
    eng.run_sigmoid_mul_resadd(d_a, g, out, static_cast<size_t>(rows) * w.c_a, g_stride);
}

void run_atom_stack_metal(AtlasFoldEngine& eng,
                          const std::vector<AtomBlockWeights>& blocks,
                          const metal::MetalSlice& d_q,
                          const metal::MetalSlice& d_c,
                          const metal::MetalSlice& d_atom_bias,
                          const metal::MetalSlice& d_atom_mask,
                          int N, int L,
                          bool allow_fast) {
    metal::MetalArenaScope sc(eng.arena());
    const int W = L / 4;
    const int Ca = 96;
    const int H = 2;
    const int hd = 48;
    const int rows_q = N * W * 56;
    const int cond_rows_q = W * 56;
    const int rows_k = N * W * 168;
    const int cond_rows_k = W * 168;
    const metal::MetalSlice empty{};

    auto c_k = eng.arena().alloc<float>(static_cast<size_t>(cond_rows_k) * Ca);
    {
        AtomBatchParams gp{1, static_cast<uint32_t>(L), static_cast<uint32_t>(W), static_cast<uint32_t>(Ca)};
        eng.ctx().dispatch_1d("atlas_gather_atom_keys_f32",
                              static_cast<size_t>(cond_rows_k) * Ca, 256,
                              {{d_c, 0}, {c_k, 1}}, &gp, sizeof(gp), 2);
    }

    auto a_k_raw = eng.arena().alloc<float>(static_cast<size_t>(rows_k) * Ca);
    auto a_q_mod = eng.arena().alloc<float>(static_cast<size_t>(rows_q) * Ca);
    auto a_k_mod = eng.arena().alloc<float>(static_cast<size_t>(rows_k) * Ca);
    auto q_lin = eng.arena().alloc<float>(static_cast<size_t>(rows_q) * Ca);
    auto k_lin = eng.arena().alloc<float>(static_cast<size_t>(rows_k) * Ca);
    auto v_lin = eng.arena().alloc<float>(static_cast<size_t>(rows_k) * Ca);
    auto g_lin = eng.arena().alloc<float>(static_cast<size_t>(rows_q) * Ca);
    auto q_h = eng.arena().alloc<float>(static_cast<size_t>(rows_q) * Ca);
    auto k_h = eng.arena().alloc<float>(static_cast<size_t>(rows_k) * Ca);
    auto v_h = eng.arena().alloc<float>(static_cast<size_t>(rows_k) * Ca);
    auto scores = eng.arena().alloc<float>(static_cast<size_t>(N) * W * H * 56 * 168);
    auto ctx_h = eng.arena().alloc<float>(static_cast<size_t>(rows_q) * Ca);
    auto attn_out = eng.arena().alloc<float>(static_cast<size_t>(rows_q) * Ca);
    auto ada_g = eng.arena().alloc<float>(static_cast<size_t>(cond_rows_q) * Ca);

    const size_t tot_q = static_cast<size_t>(rows_q) * Ca;
    const size_t tot_k = static_cast<size_t>(rows_k) * Ca;
    AtomBatchParams gkp{static_cast<uint32_t>(N), static_cast<uint32_t>(L),
                        static_cast<uint32_t>(W), static_cast<uint32_t>(Ca)};
    BatchedHeadParams bhp_q{static_cast<uint32_t>(N * W), 56, static_cast<uint32_t>(H),
                            static_cast<uint32_t>(hd)};
    BatchedHeadParams bhp_k{static_cast<uint32_t>(N * W), 168, static_cast<uint32_t>(H),
                            static_cast<uint32_t>(hd)};
    AtomSoftmaxParams asp{static_cast<uint32_t>(N), static_cast<uint32_t>(W), static_cast<uint32_t>(H)};
    float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    size_t bias_block_bytes = static_cast<size_t>(W) * H * 56 * 168 * sizeof(float);

    for (size_t b = 0; b < blocks.size(); ++b) {
        const auto& bw = blocks[b];
        auto bias_b = d_atom_bias.subslice(b * bias_block_bytes, bias_block_bytes);

        eng.ctx().dispatch_1d("atlas_gather_atom_keys_f32", tot_k, 256,
                              {{d_q, 0}, {a_k_raw, 1}}, &gkp, sizeof(gkp), 2);

        run_adaln_metal(eng, d_q, d_c, bw.adaln_q, a_q_mod,
                        rows_q, cond_rows_q, Ca, Ca, allow_fast);
        run_adaln_metal(eng, a_k_raw, c_k, bw.adaln_k, a_k_mod,
                        rows_k, cond_rows_k, Ca, Ca, allow_fast);

        eng.run_linear(a_q_mod, bw.q_w, bw.q_b, q_lin, rows_q, Ca, Ca, allow_fast);
        eng.run_linear(a_k_mod, bw.k_w, empty, k_lin, rows_k, Ca, Ca, allow_fast);
        eng.run_linear(a_k_mod, bw.v_w, empty, v_lin, rows_k, Ca, Ca, allow_fast);
        eng.run_linear(a_q_mod, bw.g_w, empty, g_lin, rows_q, Ca, Ca, allow_fast);

        eng.ctx().dispatch_1d("atlas_split_heads_batched_f32", tot_q, 256,
                              {{q_lin, 0}, {q_h, 1}}, &bhp_q, sizeof(bhp_q), 2);
        eng.ctx().dispatch_1d("atlas_split_heads_batched_f32", tot_k, 256,
                              {{k_lin, 0}, {k_h, 1}}, &bhp_k, sizeof(bhp_k), 2);
        eng.ctx().dispatch_1d("atlas_split_heads_batched_f32", tot_k, 256,
                              {{v_lin, 0}, {v_h, 1}}, &bhp_k, sizeof(bhp_k), 2);

        eng.ctx().gemm_batched(N * W * H, false, true, 56, 168, hd,
                               q_h, static_cast<size_t>(56) * hd,
                               k_h, static_cast<size_t>(168) * hd,
                               scores, static_cast<size_t>(56) * 168,
                               scale, 0.0f, false);

        eng.ctx().dispatch_grid("atlas_atom_attn_mask_bias_softmax_f32",
                                static_cast<uint32_t>(N * W * H * 56), 1, 1, 128, 1, 1,
                                {{scores, 0}, {bias_b, 1}, {d_atom_mask, 2}},
                                &asp, sizeof(asp), 3);

        eng.ctx().gemm_batched(N * W * H, false, false, 56, hd, 168,
                               scores, static_cast<size_t>(56) * 168,
                               v_h, static_cast<size_t>(168) * hd,
                               ctx_h, static_cast<size_t>(56) * hd,
                               1.0f, 0.0f, false);

        eng.ctx().dispatch_1d("atlas_merge_heads_gate_batched_f32", tot_q, 256,
                              {{ctx_h, 0}, {g_lin, 1}, {a_q_mod, 2}},
                              &bhp_q, sizeof(bhp_q), 3);
        eng.run_linear(a_q_mod, bw.o_w, empty, attn_out, rows_q, Ca, Ca, allow_fast);
        eng.run_linear(d_c, bw.ada_out_w, bw.ada_out_b, ada_g, cond_rows_q, Ca, Ca, allow_fast);
        size_t g_stride = (N > 1) ? static_cast<size_t>(cond_rows_q) * Ca : 0;
        eng.run_sigmoid_mul_resadd(d_q, ada_g, attn_out, tot_q, g_stride);

        run_cond_transition_metal(eng, d_q, d_c, bw.trans, rows_q, cond_rows_q, allow_fast);
    }
}

void random_augment_host(std::vector<float>& coords,
                         const std::vector<float>& mask14,
                         int N, int L_pad, std::mt19937_64& rng) {
    std::normal_distribution<float> normal(0.0f, 1.0f);
    const int LA = L_pad * 14;

    for (int n = 0; n < N; ++n) {
        float* c = coords.data() + static_cast<size_t>(n) * LA * 3;
        double sx = 0.0, sy = 0.0, sz = 0.0, mass = 0.0;
        for (int a = 0; a < LA; ++a) {
            if (mask14[a] > 0.5f) {
                sx += c[a * 3 + 0];
                sy += c[a * 3 + 1];
                sz += c[a * 3 + 2];
                mass += 1.0;
            }
        }
        if (mass < 1.0) mass = 1.0;
        float mx = static_cast<float>(sx / mass);
        float my = static_cast<float>(sy / mass);
        float mz = static_cast<float>(sz / mass);

        float q0 = normal(rng), q1 = normal(rng), q2 = normal(rng), q3 = normal(rng);
        float sn = std::sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
        float sign = std::copysign(sn, q0);
        if (std::abs(sign) < 1e-12f) sign = 1.0f;
        float r = q0 / sign, i = q1 / sign, j = q2 / sign, k = q3 / sign;
        float two_s = 2.0f / (r * r + i * i + j * j + k * k);
        float R[9] = {
            1.0f - two_s * (j * j + k * k), two_s * (i * j - k * r),        two_s * (i * k + j * r),
            two_s * (i * j + k * r),        1.0f - two_s * (i * i + k * k), two_s * (j * k - i * r),
            two_s * (i * k - j * r),        two_s * (j * k + i * r),        1.0f - two_s * (i * i + j * j)
        };

        float tx = normal(rng), ty = normal(rng), tz = normal(rng);

        for (int a = 0; a < LA; ++a) {
            if (mask14[a] > 0.5f) {
                float x = c[a * 3 + 0] - mx;
                float y = c[a * 3 + 1] - my;
                float z = c[a * 3 + 2] - mz;
                c[a * 3 + 0] = x * R[0] + y * R[3] + z * R[6] + tx;
                c[a * 3 + 1] = x * R[1] + y * R[4] + z * R[7] + ty;
                c[a * 3 + 2] = x * R[2] + y * R[5] + z * R[8] + tz;
            } else {
                c[a * 3 + 0] = 0.0f;
                c[a * 3 + 1] = 0.0f;
                c[a * 3 + 2] = 0.0f;
            }
        }
    }
}

}  // namespace

// ============================================================================
// AtlasFoldEngine Diffusion Methods (Metal)
// ============================================================================

void AtlasFoldEngine::run_pair_conditioning_gpu(const metal::MetalSlice& d_z,
                                                const metal::MetalSlice& d_seq_rel_pos,
                                                int L,
                                                const metal::MetalSlice& d_pair_bias_f32) {
    metal::MetalArenaScope sc(arena_);
    const auto& dw = weights_.fold_w.diff;
    const auto& fc = weights_.fold_cfg;
    const int LL = L * L;
    const int Cz = fc.channel_z;
    const int Cin = Cz + kSeqRelPosDim;
    const int BH = fc.diff_blocks * fc.num_heads_diff;
    const metal::MetalSlice empty{};

    auto z_cat = arena_.alloc<float>(static_cast<size_t>(LL) * Cin);
    auto z_ln = arena_.alloc<float>(static_cast<size_t>(LL) * Cin);
    auto z_cur = arena_.alloc<float>(static_cast<size_t>(LL) * Cz);

    ConcatParams cp{static_cast<uint32_t>(LL), static_cast<uint32_t>(Cz),
                    static_cast<uint32_t>(kSeqRelPosDim)};
    ctx_.dispatch_1d("atlas_concat_last_dim_f32", static_cast<size_t>(LL) * Cin, 256,
                     {{d_z, 0}, {d_seq_rel_pos, 1}, {z_cat, 2}}, &cp, sizeof(cp), 3);
    run_layernorm(z_cat, dw.pc_ln_w, empty, z_ln, LL, Cin, 1e-5f);
    // Upstream uses precision=32 on pair_conditioning.linear
    run_linear(z_ln, dw.pc_lin_w, empty, z_cur, LL, Cz, Cin, /*allow_fast=*/false);

    for (int t = 0; t < 2; ++t) {
        metal::MetalArenaScope ts(arena_);
        const auto& tr = dw.pc_trans[t];
        auto x_ln = arena_.alloc<float>(static_cast<size_t>(LL) * Cz);
        auto h2 = arena_.alloc<float>(static_cast<size_t>(LL) * 2 * tr.I);
        auto h = arena_.alloc<float>(static_cast<size_t>(LL) * tr.I);
        run_layernorm(z_cur, tr.ln_w, tr.ln_b, x_ln, LL, Cz, 1e-5f);
        run_linear(x_ln, tr.w1, empty, h2, LL, 2 * tr.I, Cz, true);
        run_swiglu(h2, h, LL, tr.I);
        run_linear(h, tr.w2, empty, z_cur, LL, Cz, tr.I, true, /*beta=*/1.0f);
    }

    auto z_bln = arena_.alloc<float>(static_cast<size_t>(LL) * Cz);
    auto raw_bias = arena_.alloc<float>(static_cast<size_t>(LL) * BH);
    run_layernorm(z_cur, dw.pc_bias_ln_w, empty, z_bln, LL, Cz, 1e-5f);
    run_linear(z_bln, dw.pc_bias_lin_w, empty, raw_bias, LL, BH, Cz, true);

    UnpackPairBiasParams up{static_cast<uint32_t>(L), static_cast<uint32_t>(fc.diff_blocks),
                            static_cast<uint32_t>(fc.num_heads_diff)};
    ctx_.dispatch_1d("atlas_unpack_pair_cond_bias_f32", static_cast<size_t>(LL) * BH, 256,
                     {{raw_bias, 0}, {d_pair_bias_f32, 1}}, &up, sizeof(up), 2);
}

void AtlasFoldEngine::run_atom_rel_pos_gpu(const AtlasFoldFeatures& feat,
                                           const metal::MetalSlice& d_aatype,
                                           int L,
                                           const metal::MetalSlice& d_enc_atom_bias,
                                           const metal::MetalSlice& d_dec_atom_bias,
                                           const metal::MetalSlice& d_atom_attn_mask) {
    // Flush any pending GPU batch BEFORE writing host buffers into MetalArena (prevents
    // CPU memcpy aliasing uncommitted arena slices from prior scopes).
    bool was_batched = ctx_.in_batch();
    if (was_batched) {
        ctx_.commit_and_wait();
        ++batch_stats_.hits;
    }

    metal::MetalArenaScope sc(arena_);
    const auto& dw = weights_.fold_w.diff;
    const auto& fc = weights_.fold_cfg;
    const int W = L / 4;
    const int BH = fc.atom_blocks * fc.num_heads_atom;
    const metal::MetalSlice empty{};

    auto d_res_idx = arena_.alloc<int32_t>(static_cast<size_t>(L));
    auto d_asym_id = arena_.alloc<int32_t>(static_cast<size_t>(L));
    auto d_seq_mask = arena_.alloc<float>(static_cast<size_t>(L));
    auto d_atom14_mask = arena_.alloc<float>(static_cast<size_t>(L) * 14);
    std::memcpy(d_res_idx.ptr<int32_t>(), feat.res_idx.data(), static_cast<size_t>(L) * sizeof(int32_t));
    std::memcpy(d_asym_id.ptr<int32_t>(), feat.asym_id.data(), static_cast<size_t>(L) * sizeof(int32_t));
    std::memcpy(d_seq_mask.ptr<float>(), feat.seq_mask.data(), static_cast<size_t>(L) * sizeof(float));
    std::memcpy(d_atom14_mask.ptr<float>(), feat.atom14_mask.data(), static_cast<size_t>(L) * 14 * sizeof(float));

    ctx_.begin_batch();
    // a_atom_dist[L, 784] = aatype[L, 21] @ atom_rel_pos[21, 784] (non-transposed right matrix!)
    auto d_atom_dist = arena_.alloc<float>(static_cast<size_t>(L) * 784);
    ctx_.gemm_batched(1, false, false, L, 784, 21,
                      d_aatype, static_cast<size_t>(L) * 21,
                      dw.atom_rel_pos, static_cast<size_t>(21) * 784,
                      d_atom_dist, static_cast<size_t>(L) * 784,
                      1.0f, 0.0f, false);

    auto d_rel_pos = arena_.alloc<float>(static_cast<size_t>(W) * 56 * 168 * 14);
    AtomRelPosParams arp{static_cast<uint32_t>(L), static_cast<uint32_t>(W)};
    ctx_.dispatch_1d("atlas_build_atom_rel_pos_mask_f32",
                     static_cast<size_t>(W) * 56 * 168, 256,
                     {{d_res_idx, 0}, {d_asym_id, 1}, {d_seq_mask, 2}, {d_atom14_mask, 3},
                      {d_atom_dist, 4}, {d_rel_pos, 5}, {d_atom_attn_mask, 6}},
                     &arp, sizeof(arp), 7);

    int rows_rp = W * 56 * 168;
    size_t tot_b = static_cast<size_t>(rows_rp) * BH;
    auto raw_bias = arena_.alloc<float>(tot_b);
    UnpackAtomBiasParams uap{static_cast<uint32_t>(W), static_cast<uint32_t>(fc.atom_blocks),
                             static_cast<uint32_t>(fc.num_heads_atom)};

    run_linear(d_rel_pos, dw.enc_pair_bias_w, empty, raw_bias, rows_rp, BH, 14, /*allow_fast=*/false);
    ctx_.dispatch_1d("atlas_unpack_atom_pair_bias_f32", tot_b, 256,
                     {{raw_bias, 0}, {d_enc_atom_bias, 1}}, &uap, sizeof(uap), 2);

    run_linear(d_rel_pos, dw.dec_pair_bias_w, empty, raw_bias, rows_rp, BH, 14, /*allow_fast=*/false);
    ctx_.dispatch_1d("atlas_unpack_atom_pair_bias_f32", tot_b, 256,
                     {{raw_bias, 0}, {d_dec_atom_bias, 1}}, &uap, sizeof(uap), 2);

    ctx_.commit_and_wait();
    ++batch_stats_.hits;
    if (was_batched) {
        ctx_.begin_batch();
    }
}

void AtlasFoldEngine::run_single_conditioning_gpu(const metal::MetalSlice& d_s,
                                                  const metal::MetalSlice& d_aatype,
                                                  int L,
                                                  float c_noise,
                                                  const metal::MetalSlice& d_s_cond) {
    metal::MetalArenaScope sc(arena_);
    const auto& dw = weights_.fold_w.diff;
    const int Cs = weights_.fold_cfg.channel_s;
    const int Cin = Cs + kNumRestypes;
    const int Df = weights_.fold_cfg.dim_fourier;
    const metal::MetalSlice empty{};

    auto s_cat = arena_.alloc<float>(static_cast<size_t>(L) * Cin);
    auto s_ln = arena_.alloc<float>(static_cast<size_t>(L) * Cin);
    ConcatParams cp{static_cast<uint32_t>(L), static_cast<uint32_t>(Cs),
                    static_cast<uint32_t>(kNumRestypes)};
    ctx_.dispatch_1d("atlas_concat_last_dim_f32", static_cast<size_t>(L) * Cin, 256,
                     {{d_s, 0}, {d_aatype, 1}, {s_cat, 2}}, &cp, sizeof(cp), 3);
    run_layernorm(s_cat, dw.sc_ln_w, empty, s_ln, L, Cin, 1e-5f);
    run_linear(s_ln, dw.sc_lin_w, empty, d_s_cond, L, Cs, Cin, /*allow_fast=*/false);

    auto f_raw = arena_.alloc<float>(static_cast<size_t>(Df));
    auto f_ln = arena_.alloc<float>(static_cast<size_t>(Df));
    auto f_proj = arena_.alloc<float>(static_cast<size_t>(Cs));
    FourierParams fp{static_cast<uint32_t>(Df), c_noise};
    ctx_.dispatch_1d("atlas_fourier_embed_f32", static_cast<size_t>(Df), 256,
                     {{dw.fourier_w, 0}, {dw.fourier_b, 1}, {f_raw, 2}}, &fp, sizeof(fp), 3);
    run_layernorm(f_raw, dw.fourier_ln_w, empty, f_ln, 1, Df, 1e-5f);
    run_linear(f_ln, dw.fourier_lin_w, empty, f_proj, 1, Cs, Df, true);
    RowColParams rcp{static_cast<uint32_t>(L), static_cast<uint32_t>(Cs)};
    ctx_.dispatch_1d("atlas_broadcast_add_row_f32", static_cast<size_t>(L) * Cs, 256,
                     {{d_s_cond, 0}, {f_proj, 1}}, &rcp, sizeof(rcp), 2);

    for (int t = 0; t < 2; ++t) {
        metal::MetalArenaScope ts(arena_);
        const auto& tr = dw.sc_trans[t];
        auto x_ln = arena_.alloc<float>(static_cast<size_t>(L) * Cs);
        auto h2 = arena_.alloc<float>(static_cast<size_t>(L) * 2 * tr.I);
        auto h = arena_.alloc<float>(static_cast<size_t>(L) * tr.I);
        run_layernorm(d_s_cond, tr.ln_w, tr.ln_b, x_ln, L, Cs, 1e-5f);
        run_linear(x_ln, tr.w1, empty, h2, L, 2 * tr.I, Cs, true);
        run_swiglu(h2, h, L, tr.I);
        run_linear(h, tr.w2, empty, d_s_cond, L, Cs, tr.I, true, /*beta=*/1.0f);
    }
}

void AtlasFoldEngine::run_diffusion_step_gpu(int L, int N_batch,
                                             const metal::MetalSlice& d_aatype,
                                             const metal::MetalSlice& d_seq_mask,
                                             const metal::MetalSlice& d_atom14_mask,
                                             const metal::MetalSlice& d_x_noisy,
                                             float t_hat,
                                             const metal::MetalSlice& d_s_cond,
                                             const metal::MetalSlice& d_pair_bias_f32,
                                             const metal::MetalSlice& d_enc_atom_bias,
                                             const metal::MetalSlice& d_dec_atom_bias,
                                             const metal::MetalSlice& d_atom_attn_mask,
                                             const metal::MetalSlice& d_x_out) {
    metal::MetalArenaScope sc(arena_);
    const auto& dw = weights_.fold_w.diff;
    const auto& fc = weights_.fold_cfg;
    const int Ca = fc.channel_a;
    const int Cs = fc.channel_s;
    const int Catom = fc.channel_atom;
    const int H = fc.num_heads_diff;
    const int hd = Ca / H;
    const metal::MetalSlice empty{};

    const float sd2 = kSigmaData * kSigmaData;
    const float th2 = t_hat * t_hat;
    const float c_in = 1.0f / std::sqrt(th2 + sd2);
    const float c_skip = sd2 / (th2 + sd2);
    const float c_out = t_hat * kSigmaData / std::sqrt(sd2 + th2);

    const size_t n_xyz = static_cast<size_t>(N_batch) * L * 14 * 3;
    auto r_noisy = arena_.alloc<float>(n_xyz);
    {
        AlphaCountParams sp{static_cast<uint64_t>(n_xyz), c_in};
        ctx_.dispatch_1d("atlas_scale_f32", n_xyz, 256,
                         {{d_x_noisy, 0}, {r_noisy, 1}}, &sp, sizeof(sp), 2);
    }

    // 1. AtomEncoder (FP32, matching upstream autocast(enabled=False))
    auto c_raw = arena_.alloc<float>(static_cast<size_t>(L) * 14 * Catom);
    auto c_atom = arena_.alloc<float>(static_cast<size_t>(L) * 14 * Catom);
    auto r_proj = arena_.alloc<float>(static_cast<size_t>(N_batch) * L * 14 * Catom);
    auto q_atom = arena_.alloc<float>(static_cast<size_t>(N_batch) * L * 14 * Catom);

    run_linear(d_aatype, dw.enc_embed_w, empty, c_raw, L, 14 * Catom, kNumRestypes, /*allow_fast=*/false);
    run_linear(r_noisy, dw.enc_in_w, empty, r_proj, N_batch * L * 14, Catom, 3, /*allow_fast=*/false);
    {
        size_t tot_q = static_cast<size_t>(N_batch) * L * 14 * Catom;
        AtomBatchParams abp{static_cast<uint32_t>(N_batch), static_cast<uint32_t>(L),
                            static_cast<uint32_t>(L / 4), static_cast<uint32_t>(Catom)};
        ctx_.dispatch_1d("atlas_init_atom_qc_f32", tot_q, 256,
                         {{c_raw, 0}, {r_proj, 1}, {d_atom14_mask, 2}, {c_atom, 3}, {q_atom, 4}},
                         &abp, sizeof(abp), 5);
    }

    run_atom_stack_metal(*this, dw.enc_blocks, q_atom, c_atom,
                         d_enc_atom_bias, d_atom_attn_mask, N_batch, L, /*allow_fast=*/false);
    {
        size_t tot_q = static_cast<size_t>(N_batch) * L * 14 * Catom;
        AtomBatchParams abp{static_cast<uint32_t>(N_batch), static_cast<uint32_t>(L),
                            static_cast<uint32_t>(L / 4), static_cast<uint32_t>(Catom)};
        ctx_.dispatch_1d("atlas_mask_atom_batched_f32", tot_q, 256,
                         {{q_atom, 0}, {d_atom14_mask, 1}}, &abp, sizeof(abp), 2);
    }

    // 2. Atom -> Residue pooling + proj_s_to_a
    auto a = arena_.alloc<float>(static_cast<size_t>(N_batch) * L * Ca);
    {
        metal::MetalArenaScope sp(arena_);
        auto q_proj = arena_.alloc<float>(static_cast<size_t>(N_batch) * L * 14 * Ca);
        auto s_ln = arena_.alloc<float>(static_cast<size_t>(L) * Cs);
        auto s_proj = arena_.alloc<float>(static_cast<size_t>(L) * Ca);
        run_linear(q_atom, dw.proj_q_to_a_w, empty, q_proj, N_batch * L * 14, Ca, Catom, true);
        run_layernorm(d_s_cond, dw.proj_s_to_a_ln_w, empty, s_ln, L, Cs, 1e-5f);
        run_linear(s_ln, dw.proj_s_to_a_w, empty, s_proj, L, Ca, Cs, /*allow_fast=*/false);

        size_t tot_a = static_cast<size_t>(N_batch) * L * Ca;
        AtomBatchParams pp{static_cast<uint32_t>(N_batch), static_cast<uint32_t>(L),
                           static_cast<uint32_t>(L / 4), static_cast<uint32_t>(Ca)};
        ctx_.dispatch_1d("atlas_pool_atom_to_res_f32", tot_a, 256,
                         {{q_proj, 0}, {s_proj, 1}, {d_atom14_mask, 2}, {a, 3}},
                         &pp, sizeof(pp), 4);
    }

    // 3. 12-block DiffusionTransformerStack (c_a=768, c_cond=384, H=16, hd=48)
    {
        metal::MetalArenaScope sd(arena_);
        const int rows_a = N_batch * L;
        const size_t tot_a = static_cast<size_t>(rows_a) * Ca;
        auto a_mod = arena_.alloc<float>(tot_a);
        auto attn_out = arena_.alloc<float>(tot_a);
        auto ada_g = arena_.alloc<float>(static_cast<size_t>(L) * Ca);
        auto q_l = arena_.alloc<float>(tot_a);
        auto k_l = arena_.alloc<float>(tot_a);
        auto v_l = arena_.alloc<float>(tot_a);
        auto g_l = arena_.alloc<float>(tot_a);
        auto q_h = arena_.alloc<float>(tot_a);
        auto k_h = arena_.alloc<float>(tot_a);
        auto v_h = arena_.alloc<float>(tot_a);
        auto scores = arena_.alloc<float>(static_cast<size_t>(N_batch) * H * L * L);
        auto ctx_h = arena_.alloc<float>(tot_a);

        size_t g_stride = (N_batch > 1) ? static_cast<size_t>(L) * Ca : 0;
        BatchedHeadParams bhp{static_cast<uint32_t>(N_batch), static_cast<uint32_t>(L),
                              static_cast<uint32_t>(H), static_cast<uint32_t>(hd)};
        SelfAttnSoftmaxParams smp{static_cast<uint32_t>(N_batch), static_cast<uint32_t>(H),
                                  static_cast<uint32_t>(L)};
        uint32_t sm_threads = (L <= 64) ? 64 : ((L <= 128) ? 128 : 256);
        float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        size_t bias_block_bytes = static_cast<size_t>(H) * L * L * sizeof(float);
        bool use_f16_dit = fast_mode_ && ((L & 3) == 0) && ((hd & 3) == 0) && (L >= 32);

        for (int b = 0; b < fc.diff_blocks; ++b) {
            const auto& bw = dw.dit_blocks[b];
            auto bias_b = d_pair_bias_f32.subslice(static_cast<size_t>(b) * bias_block_bytes,
                                                   bias_block_bytes);

            run_adaln_metal(*this, a, d_s_cond, bw.adaln_a, a_mod, rows_a, L, Ca, Cs, true);
            run_linear(a_mod, bw.q_w, bw.q_b, q_l, rows_a, Ca, Ca, true);
            run_linear(a_mod, bw.k_w, empty, k_l, rows_a, Ca, Ca, true);
            run_linear(a_mod, bw.v_w, empty, v_l, rows_a, Ca, Ca, true);
            run_linear(a_mod, bw.g_w, empty, g_l, rows_a, Ca, Ca, true);

            ctx_.dispatch_1d("atlas_split_heads_batched_f32", tot_a, 256,
                             {{q_l, 0}, {q_h, 1}}, &bhp, sizeof(bhp), 2);
            ctx_.dispatch_1d("atlas_split_heads_batched_f32", tot_a, 256,
                             {{k_l, 0}, {k_h, 1}}, &bhp, sizeof(bhp), 2);
            ctx_.dispatch_1d("atlas_split_heads_batched_f32", tot_a, 256,
                             {{v_l, 0}, {v_h, 1}}, &bhp, sizeof(bhp), 2);

            if (use_f16_dit) {
                metal::MetalArenaScope fsc(arena_);
                auto q16 = arena_.alloc<uint16_t>(tot_a);
                auto k16 = arena_.alloc<uint16_t>(tot_a);
                ctx_.cast_f32_to_f16(q_h, q16, tot_a);
                ctx_.cast_f32_to_f16(k_h, k16, tot_a);
                ctx_.gemm_batched(N_batch * H, false, true, L, L, hd,
                                  q16, static_cast<size_t>(L) * hd,
                                  k16, static_cast<size_t>(L) * hd,
                                  scores, static_cast<size_t>(L) * L,
                                  scale, 0.0f, true);

                ctx_.dispatch_grid("atlas_dit_attn_mask_bias_softmax_f32",
                                   static_cast<uint32_t>(N_batch * H * L), 1, 1, sm_threads, 1, 1,
                                   {{scores, 0}, {bias_b, 1}, {d_seq_mask, 2}},
                                   &smp, sizeof(smp), 3);

                size_t n_sc = static_cast<size_t>(N_batch) * H * L * L;
                auto s16 = arena_.alloc<uint16_t>(n_sc);
                auto v16 = arena_.alloc<uint16_t>(tot_a);
                ctx_.cast_f32_to_f16(scores, s16, n_sc);
                ctx_.cast_f32_to_f16(v_h, v16, tot_a);
                ctx_.gemm_batched(N_batch * H, false, false, L, hd, L,
                                  s16, static_cast<size_t>(L) * L,
                                  v16, static_cast<size_t>(L) * hd,
                                  ctx_h, static_cast<size_t>(L) * hd,
                                  1.0f, 0.0f, true);
            } else {
                ctx_.gemm_batched(N_batch * H, false, true, L, L, hd,
                                  q_h, static_cast<size_t>(L) * hd,
                                  k_h, static_cast<size_t>(L) * hd,
                                  scores, static_cast<size_t>(L) * L,
                                  scale, 0.0f, false);

                ctx_.dispatch_grid("atlas_dit_attn_mask_bias_softmax_f32",
                                   static_cast<uint32_t>(N_batch * H * L), 1, 1, sm_threads, 1, 1,
                                   {{scores, 0}, {bias_b, 1}, {d_seq_mask, 2}},
                                   &smp, sizeof(smp), 3);

                ctx_.gemm_batched(N_batch * H, false, false, L, hd, L,
                                  scores, static_cast<size_t>(L) * L,
                                  v_h, static_cast<size_t>(L) * hd,
                                  ctx_h, static_cast<size_t>(L) * hd,
                                  1.0f, 0.0f, false);
            }

            ctx_.dispatch_1d("atlas_merge_heads_gate_batched_f32", tot_a, 256,
                             {{ctx_h, 0}, {g_l, 1}, {a_mod, 2}}, &bhp, sizeof(bhp), 3);
            run_linear(a_mod, bw.o_w, empty, attn_out, rows_a, Ca, Ca, true);

            run_linear(d_s_cond, bw.ada_out_w, bw.ada_out_b, ada_g, L, Ca, Cs, true);
            run_sigmoid_mul_resadd(a, ada_g, attn_out, tot_a, g_stride);

            run_cond_transition_metal(*this, a, d_s_cond, bw.trans, rows_a, L, true);
        }
    }

    // 4. proj_a_to_q residual into q_atom + AtomDecoder (FP32)
    {
        metal::MetalArenaScope sp(arena_);
        auto a_ln = arena_.alloc<float>(static_cast<size_t>(N_batch) * L * Ca);
        run_layernorm(a, dw.proj_a_to_q_ln_w, empty, a_ln, N_batch * L, Ca, 1e-5f);
        run_linear(a_ln, dw.proj_a_to_q_w, empty, q_atom, N_batch * L, 14 * Catom, Ca, true, /*beta=*/1.0f);
    }

    run_atom_stack_metal(*this, dw.dec_blocks, q_atom, c_atom,
                         d_dec_atom_bias, d_atom_attn_mask, N_batch, L, /*allow_fast=*/false);

    // AtomDecoder linear_out (LN -> Linear(96, 3)) in FP32
    auto q_ln = arena_.alloc<float>(static_cast<size_t>(N_batch) * L * 14 * Catom);
    auto r_update = arena_.alloc<float>(n_xyz);
    run_layernorm(q_atom, dw.dec_out_ln_w, dw.dec_out_ln_b, q_ln, N_batch * L * 14, Catom, 1e-5f);
    run_linear(q_ln, dw.dec_out_w, empty, r_update, N_batch * L * 14, 3, Catom, /*allow_fast=*/false);

    // 5. EDM combine
    EdmCombineParams ep{static_cast<uint32_t>(N_batch), static_cast<uint32_t>(L), c_skip, c_out};
    ctx_.dispatch_1d("atlas_edm_combine_f32", n_xyz, 256,
                     {{d_x_noisy, 0}, {r_update, 1}, {d_atom14_mask, 2}, {d_x_out, 3}},
                     &ep, sizeof(ep), 4);
}

void AtlasFoldEngine::run_diffusion_sampling_gpu(const AtlasFoldFeatures& feat,
                                                 const SamplingParams& params,
                                                 const metal::MetalSlice& d_aatype,
                                                 const metal::MetalSlice& d_seq_rel_pos,
                                                 const metal::MetalSlice& d_seq_mask,
                                                 const metal::MetalSlice& d_atom14_mask,
                                                 const metal::MetalSlice& d_s,
                                                 const metal::MetalSlice& d_z,
                                                 const metal::MetalSlice& d_coords_out) {
    metal::MetalArenaScope sc(arena_);
    const auto& fc = weights_.fold_cfg;
    const int L = feat.L_pad;
    const int W = L / 4;
    const int N = std::max(1, params.num_samples);
    const int chunk_sz = (params.chunk_size > 0) ? std::min(N, params.chunk_size) : N;
    const int num_steps = (params.num_steps > 0)
                              ? params.num_steps
                              : (fc.is_multimer ? 200 : (feat.L_unpad <= 512 ? 20 : (feat.L_unpad <= 1024 ? 30 : 100)));

    // 1. Precompute time-independent PairConditioning & AtomRelativePositionEncoding once!
    auto d_pair_bias_f32 = arena_.alloc<float>(static_cast<size_t>(fc.diff_blocks) * fc.num_heads_diff * L * L);
    const size_t atom_bias_sz = static_cast<size_t>(fc.atom_blocks) * W * fc.num_heads_atom * 56 * 168;
    auto d_enc_atom_bias = arena_.alloc<float>(atom_bias_sz);
    auto d_dec_atom_bias = arena_.alloc<float>(atom_bias_sz);
    auto d_atom_attn_mask = arena_.alloc<float>(static_cast<size_t>(W) * 56 * 168);

    ctx_.begin_batch();
    run_pair_conditioning_gpu(d_z, d_seq_rel_pos, L, d_pair_bias_f32);
    run_atom_rel_pos_gpu(feat, d_aatype, L, d_enc_atom_bias, d_dec_atom_bias, d_atom_attn_mask);
    ctx_.commit_and_wait();
    ++batch_stats_.hits;

    // 2. EDM noise schedule
    std::vector<double> sigmas(num_steps + 1);
    double inv_rho = 1.0 / static_cast<double>(params.rho);
    double smax_p = std::pow(static_cast<double>(params.sigma_max), inv_rho);
    double smin_p = std::pow(static_cast<double>(params.sigma_min), inv_rho);
    for (int s = 0; s <= num_steps; ++s) {
        double frac = static_cast<double>(s) / static_cast<double>(num_steps);
        double v = smax_p + frac * (smin_p - smax_p);
        sigmas[s] = std::pow(v, static_cast<double>(params.rho)) * static_cast<double>(kSigmaData);
    }

    // 3. Initial Gaussian noise x = sigma_0 * N(0, 1) * atom14_mask
    std::mt19937_64 rng(params.seed ^ 0x9e3779b97f4a7c15ULL);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    const size_t sample_xyz = static_cast<size_t>(L) * 14 * 3;
    std::vector<float> h_x(static_cast<size_t>(N) * sample_xyz, 0.0f);
    std::vector<float> h_x_noisy(static_cast<size_t>(N) * sample_xyz, 0.0f);
    std::vector<float> h_x_denoised(static_cast<size_t>(N) * sample_xyz, 0.0f);

    float s0 = static_cast<float>(sigmas[0]);
    for (int n = 0; n < N; ++n) {
        for (int a = 0; a < L * 14; ++a) {
            if (feat.atom14_mask[a] > 0.5f) {
                for (int d = 0; d < 3; ++d) {
                    h_x[(static_cast<size_t>(n) * L * 14 + a) * 3 + d] = s0 * normal(rng);
                }
            }
        }
    }

    auto d_s_cond = arena_.alloc<float>(static_cast<size_t>(L) * fc.channel_s);
    auto d_x_noisy_chunk = arena_.alloc<float>(static_cast<size_t>(chunk_sz) * sample_xyz);
    auto d_x_out_chunk = arena_.alloc<float>(static_cast<size_t>(chunk_sz) * sample_xyz);

    // 4. Denoising loop
    for (int step = 1; step <= num_steps; ++step) {
        random_augment_host(h_x, feat.atom14_mask, N, L, rng);

        double sigma_tm = sigmas[step - 1];
        double sigma_t = sigmas[step];
        double gamma = (sigma_t > static_cast<double>(params.gamma_min)) ? static_cast<double>(params.gamma_0) : 0.0;
        double t_hat_d = sigma_tm * (1.0 + gamma);
        float t_hat = static_cast<float>(t_hat_d);
        double noise_var = static_cast<double>(params.noise_scale) * static_cast<double>(params.noise_scale) *
                           (t_hat_d * t_hat_d - sigma_tm * sigma_tm);
        float noise_std = static_cast<float>(std::sqrt(std::max(0.0, noise_var)));

        for (int n = 0; n < N; ++n) {
            for (int a = 0; a < L * 14; ++a) {
                size_t base = (static_cast<size_t>(n) * L * 14 + a) * 3;
                if (feat.atom14_mask[a] > 0.5f) {
                    for (int d = 0; d < 3; ++d) {
                        h_x_noisy[base + d] = h_x[base + d] + noise_std * normal(rng);
                    }
                } else {
                    h_x_noisy[base + 0] = 0.0f;
                    h_x_noisy[base + 1] = 0.0f;
                    h_x_noisy[base + 2] = 0.0f;
                }
            }
        }

        float c_noise = 0.25f * std::log(std::max(t_hat / kSigmaData, 1e-20f));
        ctx_.begin_batch();
        run_single_conditioning_gpu(d_s, d_aatype, L, c_noise, d_s_cond);
        ctx_.commit_and_wait();
        ++batch_stats_.hits;

        for (int st = 0; st < N; st += chunk_sz) {
            int cur_n = std::min(chunk_sz, N - st);
            std::memcpy(d_x_noisy_chunk.ptr<float>(),
                        h_x_noisy.data() + static_cast<size_t>(st) * sample_xyz,
                        static_cast<size_t>(cur_n) * sample_xyz * sizeof(float));

            ctx_.begin_batch();
            run_diffusion_step_gpu(L, cur_n, d_aatype, d_seq_mask, d_atom14_mask,
                                   d_x_noisy_chunk, t_hat, d_s_cond,
                                   d_pair_bias_f32, d_enc_atom_bias, d_dec_atom_bias,
                                   d_atom_attn_mask, d_x_out_chunk);
            ctx_.commit_and_wait();
            ++batch_stats_.hits;

            std::memcpy(h_x_denoised.data() + static_cast<size_t>(st) * sample_xyz,
                        d_x_out_chunk.ptr<float>(),
                        static_cast<size_t>(cur_n) * sample_xyz * sizeof(float));
        }

        float step_coeff = static_cast<float>(static_cast<double>(params.step_scale) * (sigma_t - t_hat_d) / t_hat_d);
        size_t tot_xyz = static_cast<size_t>(N) * sample_xyz;
        for (size_t i = 0; i < tot_xyz; ++i) {
            h_x[i] = h_x_noisy[i] + step_coeff * (h_x_noisy[i] - h_x_denoised[i]);
        }
    }

    std::memcpy(d_coords_out.ptr<float>(), h_x.data(),
                static_cast<size_t>(N) * sample_xyz * sizeof(float));
}

}  // namespace atlasfold
}  // namespace vprot
