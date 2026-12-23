#include "rfd3_engine.cuh"
#include "rfd3_kernels.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>

namespace vprot {
namespace rfd3 {

namespace {

// Exact CPU implementation of rfd3/model/layers/block_utils.py::build_index_mask
std::vector<uint8_t> compute_build_index_mask_host(const std::vector<int32_t>& tok_idx,
                                                   int n_seq_neighbours,
                                                   int k_max,
                                                   const std::vector<int32_t>& chain_id,
                                                   const std::vector<uint8_t>& unidx_pair_mask,
                                                   int I_unidx) {
    const int L = static_cast<int>(tok_idx.size());
    k_max = std::min(k_max, L);
    int I = 0;
    for (int t : tok_idx) I = std::max(I, t + 1);

    std::vector<int> n_atoms_per_tok(I, 0);
    for (int l = 0; l < L; ++l) n_atoms_per_tok[tok_idx[l]]++;

    std::vector<uint8_t> mask(static_cast<size_t>(L) * L, 0);
    const int half_k = k_max / 2;
    for (int i = 0; i < L; ++i) {
        int ti = tok_idx[i];
        size_t row = static_cast<size_t>(i) * L;
        for (int j = 0; j < L; ++j) {
            if (std::abs(ti - tok_idx[j]) <= n_seq_neighbours && std::abs(i - j) <= half_k) {
                mask[row + j] = 1;
            }
        }
    }

    // n_query_per_token[i, t] = count of j in token t with mask[i, j] == 1
    std::vector<int> n_q_per_tok(static_cast<size_t>(L) * I, 0);
    for (int i = 0; i < L; ++i) {
        size_t row = static_cast<size_t>(i) * L;
        size_t qrow = static_cast<size_t>(i) * I;
        for (int j = 0; j < L; ++j) {
            if (mask[row + j]) {
                n_q_per_tok[qrow + tok_idx[j]]++;
            }
        }
    }

    // n_atoms_fully_included[ti, tj]
    std::vector<int> n_atoms_full(static_cast<size_t>(I) * I, 0);
    for (int i = 0; i < L; ++i) {
        int ti = tok_idx[i];
        size_t qrow = static_cast<size_t>(i) * I;
        size_t frow = static_cast<size_t>(ti) * I;
        for (int tj = 0; tj < I; ++tj) {
            if (n_q_per_tok[qrow + tj] == n_atoms_per_tok[tj]) {
                n_atoms_full[frow + tj]++;
            }
        }
    }

    for (int i = 0; i < L; ++i) {
        int ti = tok_idx[i];
        int ci = chain_id[i];
        size_t row = static_cast<size_t>(i) * L;
        size_t frow = static_cast<size_t>(ti) * I;
        for (int j = 0; j < L; ++j) {
            if (!mask[row + j]) continue;
            int tj = tok_idx[j];
            bool full_ok = (n_atoms_full[frow + tj] == n_atoms_per_tok[ti]);
            bool same_ch = (ci == chain_id[j]);
            // base_mask = ~unindexing_pair_mask[tok_idx[None,:], tok_idx[:,None]]
            // Note: unindexing_pair_mask[tok_j, tok_i] (symmetric in practice, match indexing verbatim)
            bool base_ok = (unidx_pair_mask[static_cast<size_t>(tj) * I_unidx + ti] == 0);
            mask[row + j] = (full_ok && same_ch && base_ok) ? 1 : 0;
        }
    }
    return mask;
}

std::vector<uint8_t> compute_base_mask_host(const std::vector<int32_t>& tok_idx,
                                            const std::vector<uint8_t>& unidx_pair_mask,
                                            int I_unidx) {
    const int L = static_cast<int>(tok_idx.size());
    std::vector<uint8_t> mask(static_cast<size_t>(L) * L, 1);
    for (int i = 0; i < L; ++i) {
        int ti = tok_idx[i];
        size_t row = static_cast<size_t>(i) * L;
        for (int j = 0; j < L; ++j) {
            int tj = tok_idx[j];
            mask[row + j] = (unidx_pair_mask[static_cast<size_t>(tj) * I_unidx + ti] == 0) ? 1 : 0;
        }
    }
    return mask;
}

// Compute AF3 EDM noise schedule matching inference_sampler.py:61-88
std::vector<float> build_af3_noise_schedule(const Rfd3SamplerConfig& scfg) {
    int n = std::max(2, scfg.num_timesteps);
    std::vector<float> sched;
    sched.reserve(n);
    double s_max_inv_p = std::pow(static_cast<double>(scfg.s_max), 1.0 / scfg.p);
    double s_min_inv_p = std::pow(static_cast<double>(scfg.s_min), 1.0 / scfg.p);
    for (int i = 0; i < n; ++i) {
        double t = scfg.min_t + (scfg.max_t - scfg.min_t) * static_cast<double>(i) / static_cast<double>(n - 1);
        double val = static_cast<double>(scfg.sigma_data) *
                     std::pow(s_max_inv_p + t * (s_min_inv_p - s_max_inv_p), static_cast<double>(scfg.p));
        sched.push_back(static_cast<float>(val));
    }
    if (scfg.partial_diffusion && scfg.partial_t > 0.0f) {
        std::vector<float> filtered;
        for (float v : sched) {
            if (v <= scfg.partial_t) filtered.push_back(v);
        }
        if (filtered.size() >= 2) {
            sched = std::move(filtered);
        } else {
            sched = {sched.back(), sched.back()};
        }
    }
    return sched;
}

inline size_t align256(size_t n) {
    return (n + 255) & ~size_t(255);
}

struct LinearScratch {
    uint8_t* base = nullptr;
    size_t pos = 0;
    size_t cap = 0;

    template <typename T>
    T* alloc(size_t count) {
        size_t bytes = count * sizeof(T);
        size_t aligned = align256(pos);
        if (aligned + bytes > cap) {
            throw std::runtime_error("RFD3 LinearScratch overflow: need " +
                                     std::to_string(aligned + bytes) + " > " + std::to_string(cap));
        }
        T* ptr = reinterpret_cast<T*>(base + aligned);
        pos = aligned + bytes;
        return ptr;
    }
};

}  // namespace

// ============================================================================
// Rfd3Engine Lifecycle
// ============================================================================
Rfd3Engine::Rfd3Engine(const Rfd3RuntimeConfig& cfg)
    : cfg_(cfg), cond_arena_(4ULL << 30), scratch_arena_(8ULL << 30), graph_pool_(16) {
    RFD3_CUDA_CHECK(cudaStreamCreate(&stream_));
    RFD3_CUBLAS_CHECK(cublasCreate(&cublas_));
    RFD3_CUBLAS_CHECK(cublasSetStream(cublas_, stream_));
    if (cfg_.exact_fp32) {
        RFD3_CUBLAS_CHECK(cublasSetMathMode(cublas_, CUBLAS_PEDANTIC_MATH));
    } else {
        RFD3_CUBLAS_CHECK(cublasSetMathMode(cublas_, CUBLAS_DEFAULT_MATH));
    }
    RFD3_CUDA_CHECK(cudaMalloc(&d_t_scalar_, sizeof(float)));
}

Rfd3Engine::~Rfd3Engine() {
    graph_pool_.clear();
    if (d_step_x_in_) cudaFree(d_step_x_in_);
    if (d_step_x_out_) cudaFree(d_step_x_out_);
    if (d_step_seq_logits_) cudaFree(d_step_seq_logits_);
    if (d_step_seq_idx_) cudaFree(d_step_seq_idx_);
    if (d_t_scalar_) cudaFree(d_t_scalar_);
    if (cublas_) cublasDestroy(cublas_);
    if (stream_) cudaStreamDestroy(stream_);
}

void Rfd3Engine::load_weights(const std::string& cudw_path) {
    weights_.load(cudw_path, /*build_bf16_shadow=*/!cfg_.exact_fp32);
}

size_t Rfd3Engine::trim() {
    graph_pool_.clear();
    has_main_cache_ = false;
    has_ref_cache_ = false;
    cond_arena_.reset();
    scratch_arena_.reset();
    size_t r1 = scratch_arena_.trim_physical(0);
    size_t r2 = cond_arena_.trim_physical(0);
    return r1 + r2;
}

// ============================================================================
// Primitive Layer Runners
// ============================================================================
void Rfd3Engine::run_transition(const TransitionW& tw,
                                const float* x, float* residual_dst,
                                int rows, int c, int n_mult,
                                float* tmp_norm, float* tmp_a, float* tmp_b,
                                __nv_bfloat16* bf16_buf) {
    launch_rmsnorm(x, tw.ln_w, tmp_norm, rows, c, stream_);
    linear_gemm(cublas_, stream_, tmp_norm, tw.linear_1, tmp_a, rows, cfg_.exact_fp32, bf16_buf);
    linear_gemm(cublas_, stream_, tmp_norm, tw.linear_2, tmp_b, rows, cfg_.exact_fp32, bf16_buf);
    size_t hid = static_cast<size_t>(rows) * (c * n_mult);
    int tb = 256;
    int gb = static_cast<int>((hid + tb - 1) / tb);
    swiglu_kernel<<<gb, tb, 0, stream_>>>(tmp_a, tmp_b, tmp_a, hid);
    linear_gemm(cublas_, stream_, tmp_a, tw.linear_3, residual_dst, rows, cfg_.exact_fp32, bf16_buf, 1.0f);
}

void Rfd3Engine::run_adaln(const AdaLnW& aw,
                           const float* a, const float* s, float* out,
                           int rows, int c_a, int c_s,
                           float* tmp_snorm, float* tmp_gain, float* tmp_bias,
                           __nv_bfloat16* bf16_buf) {
    launch_rmsnorm(s, aw.ln_s_w, tmp_snorm, rows, c_s, stream_);
    linear_gemm(cublas_, stream_, tmp_snorm, aw.to_gain, tmp_gain, rows, cfg_.exact_fp32, bf16_buf);
    linear_gemm(cublas_, stream_, tmp_snorm, aw.to_bias, tmp_bias, rows, cfg_.exact_fp32, bf16_buf);
    int threads = (c_a <= 128) ? 128 : 256;
    adaln_apply_kernel<<<rows, threads, 0, stream_>>>(a, tmp_gain, tmp_bias, out, rows, c_a);
}

void Rfd3Engine::run_cond_transition(const CondTransitionW& tw,
                                     const float* a, const float* s, float* residual_dst,
                                     int rows, int c_a, int c_s,
                                     float* tmp_snorm, float* tmp_gain, float* tmp_bias,
                                     float* tmp_h, float* tmp_u, float* tmp_v,
                                     float* tmp_out,
                                     __nv_bfloat16* bf16_buf) {
    run_adaln(tw.ada_ln, a, s, tmp_h, rows, c_a, c_s, tmp_snorm, tmp_gain, tmp_bias, bf16_buf);
    linear_gemm(cublas_, stream_, tmp_h, tw.linear_1, tmp_u, rows, cfg_.exact_fp32, bf16_buf);
    linear_gemm(cublas_, stream_, tmp_h, tw.linear_2, tmp_v, rows, cfg_.exact_fp32, bf16_buf);
    size_t hid = static_cast<size_t>(rows) * (2 * c_a);
    int tb = 256;
    swiglu_kernel<<<static_cast<int>((hid + tb - 1) / tb), tb, 0, stream_>>>(tmp_u, tmp_v, tmp_u, hid);
    linear_gemm(cublas_, stream_, tmp_u, tw.linear_3, tmp_out, rows, cfg_.exact_fp32, bf16_buf);
    // Gate: linear_output_project(s) -> reuse tmp_gain
    linear_gemm(cublas_, stream_, s, tw.linear_out_proj, tmp_gain, rows, cfg_.exact_fp32, bf16_buf);
    size_t tot = static_cast<size_t>(rows) * c_a;
    gated_residual_add_kernel<<<static_cast<int>((tot + tb - 1) / tb), tb, 0, stream_>>>(
        residual_dst, tmp_out, tmp_gain, tot);
}

void Rfd3Engine::run_downcast(const DowncastW& dw,
                              const float* q_atoms,
                              const float* a_toks,
                              const float* s_toks,
                              float* out_toks,
                              int B, int I, int L,
                              const int32_t* d_csr_offsets,
                              const int32_t* d_csr_indices,
                              float* scratch_ptr,
                              __nv_bfloat16* bf16_buf) {
    const int c_q = dw.gca.to_q.in_dim;
    const int c_kv = dw.gca.to_k.in_dim;
    const int BI = B * I;
    const int BL = B * L;

    size_t off = 0;
    auto take = [&](size_t n) -> float* {
        float* p = scratch_ptr + off;
        off += (n + 63) & ~size_t(63);
        return p;
    };
    float* q_ln = take(static_cast<size_t>(BI) * c_q);
    float* kv_ln = take(static_cast<size_t>(BL) * c_kv);
    float* q_proj = take(static_cast<size_t>(BI) * 128);
    float* g_proj = take(static_cast<size_t>(BI) * 128);
    float* k_proj = take(static_cast<size_t>(BL) * 128);
    float* v_proj = take(static_cast<size_t>(BL) * 128);
    float* attn_out = take(static_cast<size_t>(BI) * 128);

    launch_rmsnorm(a_toks, dw.gca.ln_q_w, q_ln, BI, c_q, stream_);
    launch_rmsnorm(q_atoms, dw.gca.ln_kv_w, kv_ln, BL, c_kv, stream_);

    linear_gemm(cublas_, stream_, q_ln, dw.gca.to_q, q_proj, BI, cfg_.exact_fp32, bf16_buf);
    linear_gemm(cublas_, stream_, q_ln, dw.gca.to_g, g_proj, BI, cfg_.exact_fp32, bf16_buf);
    linear_gemm(cublas_, stream_, kv_ln, dw.gca.to_k, k_proj, BL, cfg_.exact_fp32, bf16_buf);
    linear_gemm(cublas_, stream_, kv_ln, dw.gca.to_v, v_proj, BL, cfg_.exact_fp32, bf16_buf);

    // kq_norm (in-place safe per row)
    launch_rmsnorm(q_proj, dw.gca.q_norm_w, q_proj, BI, 128, stream_);
    launch_rmsnorm(k_proj, dw.gca.k_norm_w, k_proj, BL, 128, stream_);

    downcast_gca_attn_kernel<<<BI * 4, 32, 0, stream_>>>(
        q_proj, k_proj, v_proj, g_proj, d_csr_offsets, d_csr_indices, attn_out, B, I, L);

    if (out_toks != a_toks) {
        RFD3_CUDA_CHECK(cudaMemcpyAsync(out_toks, a_toks, static_cast<size_t>(BI) * c_q * sizeof(float),
                                        cudaMemcpyDeviceToDevice, stream_));
    }
    // Residual: out_toks += to_out(attn_out)
    linear_gemm(cublas_, stream_, attn_out, dw.gca.to_out, out_toks, BI, cfg_.exact_fp32, bf16_buf, 1.0f, true);

    if (dw.has_process_s && s_toks != nullptr) {
        const int c_s = dw.proc_s_lin.in_dim;
        float* s_ln = q_ln;  // c_q >= c_s always (768 >= 384)
        launch_rmsnorm(s_toks, dw.proc_s_ln, s_ln, BI, c_s, stream_);
        linear_gemm(cublas_, stream_, s_ln, dw.proc_s_lin, out_toks, BI, cfg_.exact_fp32, bf16_buf, 1.0f);
    }
}

void Rfd3Engine::run_upcast(const GcaW& gw,
                            const float* q_atoms,
                            const float* a_toks,
                            float* out_atoms,
                            int B, int I, int L,
                            const int32_t* d_tok_idx,
                            float* scratch_ptr,
                            __nv_bfloat16* bf16_buf) {
    const int BL = B * L;
    const int BI3 = B * I * kUpcastNSplit;
    const int c_kv = kCToken / kUpcastNSplit;  // 256

    size_t off = 0;
    auto take = [&](size_t n) -> float* {
        float* p = scratch_ptr + off;
        off += (n + 63) & ~size_t(63);
        return p;
    };
    float* q_ln = take(static_cast<size_t>(BL) * kCAtom);
    float* kv_ln = take(static_cast<size_t>(BI3) * c_kv);
    float* q_proj = take(static_cast<size_t>(BL) * 128);
    float* g_proj = take(static_cast<size_t>(BL) * 128);
    float* k_proj = take(static_cast<size_t>(BI3) * 128);
    float* v_proj = take(static_cast<size_t>(BI3) * 128);
    float* attn_out = take(static_cast<size_t>(BL) * 128);

    launch_rmsnorm(q_atoms, gw.ln_q_w, q_ln, BL, kCAtom, stream_);
    launch_rmsnorm(a_toks, gw.ln_kv_w, kv_ln, BI3, c_kv, stream_);

    linear_gemm(cublas_, stream_, q_ln, gw.to_q, q_proj, BL, cfg_.exact_fp32, bf16_buf);
    linear_gemm(cublas_, stream_, q_ln, gw.to_g, g_proj, BL, cfg_.exact_fp32, bf16_buf);
    linear_gemm(cublas_, stream_, kv_ln, gw.to_k, k_proj, BI3, cfg_.exact_fp32, bf16_buf);
    linear_gemm(cublas_, stream_, kv_ln, gw.to_v, v_proj, BI3, cfg_.exact_fp32, bf16_buf);

    launch_rmsnorm(q_proj, gw.q_norm_w, q_proj, BL, 128, stream_);
    launch_rmsnorm(k_proj, gw.k_norm_w, k_proj, BI3, 128, stream_);

    upcast_gca_attn_kernel<<<BL * 4, 32, 0, stream_>>>(
        q_proj, k_proj, v_proj, g_proj, d_tok_idx, attn_out, B, L, I);

    if (out_atoms != q_atoms) {
        RFD3_CUDA_CHECK(cudaMemcpyAsync(out_atoms, q_atoms, static_cast<size_t>(BL) * kCAtom * sizeof(float),
                                        cudaMemcpyDeviceToDevice, stream_));
    }
    linear_gemm(cublas_, stream_, attn_out, gw.to_out, out_atoms, BL, cfg_.exact_fp32, bf16_buf, 1.0f, true);
}

void Rfd3Engine::run_pairformer_block(const PairformerBlockW& pw,
                                      float* s_i,
                                      float* z_ii,
                                      int B, int I,
                                      float* scratch_ptr,
                                      __nv_bfloat16* bf16_buf) {
    const int BI = B * I;
    const int BII = B * I * I;

    // 1. Z += z_transition(Z) (c=128, n=4)
    {
        size_t off = 0;
        auto take = [&](size_t n) -> float* { float* p = scratch_ptr + off; off += (n + 63) & ~size_t(63); return p; };
        float* z_norm = take(static_cast<size_t>(BII) * kCz);
        float* z_a = take(static_cast<size_t>(BII) * (4 * kCz));
        float* z_b = take(static_cast<size_t>(BII) * (4 * kCz));
        run_transition(pw.z_transition, z_ii, z_ii, BII, kCz, 4, z_norm, z_a, z_b, bf16_buf);
    }

    // 2. S += attention_pair_bias(S, Z)
    {
        size_t off = 0;
        auto take = [&](size_t n) -> float* { float* p = scratch_ptr + off; off += (n + 63) & ~size_t(63); return p; };
        float* s_norm = take(static_cast<size_t>(BI) * kCs);
        float* z_norm = take(static_cast<size_t>(BII) * kCz);
        float* b_iih = take(static_cast<size_t>(BII) * 16);
        float* q_ih = take(static_cast<size_t>(BI) * kCs);
        float* k_ih = take(static_cast<size_t>(BI) * kCs);
        float* v_ih = take(static_cast<size_t>(BI) * kCs);
        float* g_ih = take(static_cast<size_t>(BI) * kCs);
        float* attn_o = take(static_cast<size_t>(BI) * kCs);

        launch_rmsnorm(s_i, pw.attn_ln_1, s_norm, BI, kCs, stream_);
        launch_rmsnorm(z_ii, pw.attn_ln_0, z_norm, BII, kCz, stream_);
        linear_gemm(cublas_, stream_, z_norm, pw.to_b, b_iih, BII, cfg_.exact_fp32, bf16_buf);

        linear_gemm(cublas_, stream_, s_norm, pw.to_q, q_ih, BI, cfg_.exact_fp32, bf16_buf);
        linear_gemm(cublas_, stream_, s_norm, pw.to_k, k_ih, BI, cfg_.exact_fp32, bf16_buf);
        linear_gemm(cublas_, stream_, s_norm, pw.to_v, v_ih, BI, cfg_.exact_fp32, bf16_buf);
        linear_gemm(cublas_, stream_, s_norm, pw.to_g, g_ih, BI, cfg_.exact_fp32, bf16_buf);

        // NOTE: Pairformer AttentionPairBiasPairformerDeepspeed applies RMSNorm(384) to K and V (NOT Q!)
        launch_rmsnorm(k_ih, pw.to_k_ln, k_ih, BI, kCs, stream_);
        launch_rmsnorm(v_ih, pw.to_v_ln, v_ih, BI, kCs, stream_);

        pairformer_attn_kernel<<<BI * 16, 32, 0, stream_>>>(q_ih, k_ih, v_ih, g_ih, b_iih, attn_o, B, I);
        linear_gemm(cublas_, stream_, attn_o, pw.to_a, s_i, BI, cfg_.exact_fp32, bf16_buf, 1.0f);
    }

    // 3. S += s_transition(S) (c=384, n=4)
    {
        size_t off = 0;
        auto take = [&](size_t n) -> float* { float* p = scratch_ptr + off; off += (n + 63) & ~size_t(63); return p; };
        float* s_norm = take(static_cast<size_t>(BI) * kCs);
        float* s_a = take(static_cast<size_t>(BI) * (4 * kCs));
        float* s_b = take(static_cast<size_t>(BI) * (4 * kCs));
        run_transition(pw.s_transition, s_i, s_i, BI, kCs, 4, s_norm, s_a, s_b, bf16_buf);
    }
}

void Rfd3Engine::run_local_attn_block(const LocalAttnBlockW& bw,
                                      float* x,
                                      const float* cond_s,
                                      const float* pair_p,
                                      const int32_t* indices,
                                      int B, int N, int K,
                                      int c_a, int c_s, int c_pair, int n_head,
                                      bool is_atom_level,
                                      float* scratch_ptr,
                                      __nv_bfloat16* bf16_buf) {
    const int BN = B * N;
    int tb = 256;

    // 1. LocalAttentionPairBias
    {
        size_t off = 0;
        auto take = [&](size_t n) -> float* { float* p = scratch_ptr + off; off += (n + 63) & ~size_t(63); return p; };
        float* tmp_snorm = take(static_cast<size_t>(BN) * c_s);
        float* tmp_gain = take(static_cast<size_t>(BN) * c_a);
        float* tmp_bias = take(static_cast<size_t>(BN) * c_a);
        float* x_norm = take(static_cast<size_t>(BN) * c_a);
        float* q_mat = take(static_cast<size_t>(BN) * c_a);
        float* k_mat = take(static_cast<size_t>(BN) * c_a);
        float* v_mat = take(static_cast<size_t>(BN) * c_a);
        float* g_mat = take(static_cast<size_t>(BN) * c_a);
        float* attn_o = take(static_cast<size_t>(BN) * c_a);

        run_adaln(bw.ada_ln_1, x, cond_s, x_norm, BN, c_a, c_s, tmp_snorm, tmp_gain, tmp_bias, bf16_buf);

        linear_gemm(cublas_, stream_, x_norm, bw.to_q, q_mat, BN, cfg_.exact_fp32, bf16_buf);
        linear_gemm(cublas_, stream_, x_norm, bw.to_k, k_mat, BN, cfg_.exact_fp32, bf16_buf);
        linear_gemm(cublas_, stream_, x_norm, bw.to_v, v_mat, BN, cfg_.exact_fp32, bf16_buf);
        linear_gemm(cublas_, stream_, x_norm, bw.to_g, g_mat, BN, cfg_.exact_fp32, bf16_buf);

        launch_rmsnorm(q_mat, bw.ln_q, q_mat, BN, c_a, stream_);
        launch_rmsnorm(k_mat, bw.ln_k, k_mat, BN, c_a, stream_);

        if (is_atom_level) {
            atom_sparse_pairbias_attn_kernel<<<BN * 4, 32, 0, stream_>>>(
                q_mat, k_mat, v_mat, g_mat, pair_p, bw.to_b.w_f32, indices, attn_o, B, N, K);
        } else {
            float* b_iih = take(static_cast<size_t>(B) * N * N * n_head);
            linear_gemm(cublas_, stream_, pair_p, bw.to_b, b_iih, B * N * N, cfg_.exact_fp32, bf16_buf);
            token_local_pairbias_attn_kernel<<<BN * 16, 32, 0, stream_>>>(
                q_mat, k_mat, v_mat, g_mat, b_iih, indices, attn_o, B, N, K);
        }

        // Reuse x_norm as output projection buffer, tmp_gain as gate buffer
        linear_gemm(cublas_, stream_, attn_o, bw.to_o, x_norm, BN, cfg_.exact_fp32, bf16_buf);
        linear_gemm(cublas_, stream_, cond_s, bw.linear_out_proj, tmp_gain, BN, cfg_.exact_fp32, bf16_buf);
        size_t tot = static_cast<size_t>(BN) * c_a;
        gated_residual_add_kernel<<<static_cast<int>((tot + tb - 1) / tb), tb, 0, stream_>>>(
            x, x_norm, tmp_gain, tot);
    }

    // 2. ConditionedTransitionBlock
    {
        size_t off = 0;
        auto take = [&](size_t n) -> float* { float* p = scratch_ptr + off; off += (n + 63) & ~size_t(63); return p; };
        float* tmp_snorm = take(static_cast<size_t>(BN) * c_s);
        float* tmp_gain = take(static_cast<size_t>(BN) * c_a);
        float* tmp_bias = take(static_cast<size_t>(BN) * c_a);
        float* tmp_h = take(static_cast<size_t>(BN) * c_a);
        float* tmp_u = take(static_cast<size_t>(BN) * (2 * c_a));
        float* tmp_v = take(static_cast<size_t>(BN) * (2 * c_a));
        float* tmp_out = take(static_cast<size_t>(BN) * c_a);
        run_cond_transition(bw.transition, x, cond_s, x, BN, c_a, c_s,
                            tmp_snorm, tmp_gain, tmp_bias, tmp_h, tmp_u, tmp_v, tmp_out, bf16_buf);
    }
}

// ============================================================================
// TokenInitializer (runs once per design, cached in cond_arena_)
// ============================================================================
void Rfd3Engine::prepare_design(const Rfd3Features& feat,
                                bool prepare_cfg_ref,
                                Rfd3InitOutputsHost* host_init_out) {
    graph_pool_.clear();
    cond_arena_.reset();
    has_main_cache_ = false;
    has_ref_cache_ = false;

    init_cache_for_features(feat, main_cache_, host_init_out);
    has_main_cache_ = true;

    if (prepare_cfg_ref) {
        Rfd3Features ref_feat = strip_features_for_cfg(feat);
        init_cache_for_features(ref_feat, ref_cache_, nullptr);
        has_ref_cache_ = true;
    }
}

void Rfd3Engine::init_cache_for_features(const Rfd3Features& feat,
                                         Rfd3InitCache& cache,
                                         Rfd3InitOutputsHost* host_out) {
    // Run one-time TokenInitializer in FP32 for lossless conditioning even in --fast mode
    // (<1% of total rollout time; diffusion steps remain BF16 Tensor Cores + CUDA Graphs).
    const bool saved_exact = cfg_.exact_fp32;
    struct ExactGuard {
        bool& flag;
        bool prev;
        ~ExactGuard() { flag = prev; }
    } exact_guard{cfg_.exact_fp32, saved_exact};
    cfg_.exact_fp32 = true;

    const int I = feat.I;
    const int L = feat.L;
    cache = Rfd3InitCache{};
    cache.I = I;
    cache.L = L;
    cache.n_chains = feat.count_unique_chains();
    cache.k_atom = std::min(kAtomAttnKeys, L);
    cache.k_tok = std::min(kTokenAttnKeys, I);

    // Estimate persistent cond_arena_ bytes for this cache
    size_t cond_need =
        (static_cast<size_t>(I) * kCs * 2 +
         static_cast<size_t>(I) * I * kCz +
         static_cast<size_t>(L) * kCAtom * 2 +
         static_cast<size_t>(L) * L * kCAtomPair +
         static_cast<size_t>(L) * 3) * sizeof(float) +
        (static_cast<size_t>(L) * 4 + static_cast<size_t>(I) * 5 + 16) * sizeof(int32_t) +
        (static_cast<size_t>(L) * L + static_cast<size_t>(I) * I + L + I) * sizeof(uint8_t) +
        (16ULL << 20);
    cond_arena_.reserve(cond_arena_.used() + cond_need);

    cache.d_S_I = cond_arena_.alloc<float>(static_cast<size_t>(I) * kCs);
    cache.d_Z_II = cond_arena_.alloc<float>(static_cast<size_t>(I) * I * kCz);
    cache.d_Q_L_init = cond_arena_.alloc<float>(static_cast<size_t>(L) * kCAtom);
    cache.d_C_L = cond_arena_.alloc<float>(static_cast<size_t>(L) * kCAtom);
    cache.d_P_LL = cond_arena_.alloc<float>(static_cast<size_t>(L) * L * kCAtomPair);
    cache.d_S_I_downcast = cond_arena_.alloc<float>(static_cast<size_t>(I) * kCs);

    cache.d_atom_to_token = cond_arena_.alloc<int32_t>(L);
    cache.d_ca_idx = cond_arena_.alloc<int32_t>(I);
    cache.d_csr_offsets = cond_arena_.alloc<int32_t>(I + 1);
    cache.d_csr_indices = cond_arena_.alloc<int32_t>(L);
    cache.d_atom_chain_id = cond_arena_.alloc<int32_t>(L);
    cache.d_tok_chain_id = cond_arena_.alloc<int32_t>(I);
    cache.d_tok_arange = cond_arena_.alloc<int32_t>(I);
    cache.d_is_fixed_atom = cond_arena_.alloc<uint8_t>(L);
    cache.d_is_fixed_tok = cond_arena_.alloc<uint8_t>(I);
    cache.d_atom_forced_mask = cond_arena_.alloc<uint8_t>(static_cast<size_t>(L) * L);
    cache.d_tok_forced_mask = cond_arena_.alloc<uint8_t>(static_cast<size_t>(I) * I);
    cache.d_coord_to_be_noised = cond_arena_.alloc<float>(static_cast<size_t>(L) * 3);

    // Precompute atom & token chain IDs and attention masks on host
    std::vector<int32_t> atom_chain_id(L);
    for (int l = 0; l < L; ++l) atom_chain_id[l] = feat.asym_id[feat.atom_to_token_map[l]];
    std::vector<int32_t> tok_arange(I);
    for (int i = 0; i < I; ++i) tok_arange[i] = i;

    std::vector<uint8_t> h_atom_mask, h_tok_mask;
    if (cache.n_chains <= 3) {
        h_atom_mask = compute_build_index_mask_host(
            feat.atom_to_token_map, kAtomSeqNeigh, cache.k_atom, atom_chain_id, feat.unindexing_pair_mask, I);
        h_tok_mask = compute_build_index_mask_host(
            tok_arange, kTokenSeqNeigh, cache.k_tok, feat.asym_id, feat.unindexing_pair_mask, I);
    } else {
        h_atom_mask = compute_base_mask_host(feat.atom_to_token_map, feat.unindexing_pair_mask, I);
        h_tok_mask = compute_base_mask_host(tok_arange, feat.unindexing_pair_mask, I);
    }

    auto h2d = [&](void* dst, const void* src, size_t bytes) {
        if (bytes > 0) RFD3_CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream_));
    };
    h2d(cache.d_atom_to_token, feat.atom_to_token_map.data(), L * sizeof(int32_t));
    h2d(cache.d_ca_idx, feat.ca_atom_indices.data(), I * sizeof(int32_t));
    h2d(cache.d_csr_offsets, feat.atom_csr_offsets.data(), (I + 1) * sizeof(int32_t));
    h2d(cache.d_csr_indices, feat.atom_csr_indices.data(), L * sizeof(int32_t));
    h2d(cache.d_atom_chain_id, atom_chain_id.data(), L * sizeof(int32_t));
    h2d(cache.d_tok_chain_id, feat.asym_id.data(), I * sizeof(int32_t));
    h2d(cache.d_tok_arange, tok_arange.data(), I * sizeof(int32_t));
    h2d(cache.d_is_fixed_atom, feat.is_motif_atom_with_fixed_coord.data(), L * sizeof(uint8_t));
    h2d(cache.d_is_fixed_tok, feat.is_motif_token_with_fully_fixed_coord.data(), I * sizeof(uint8_t));
    h2d(cache.d_atom_forced_mask, h_atom_mask.data(), static_cast<size_t>(L) * L * sizeof(uint8_t));
    h2d(cache.d_tok_forced_mask, h_tok_mask.data(), static_cast<size_t>(I) * I * sizeof(uint8_t));
    h2d(cache.d_coord_to_be_noised, feat.coord_to_be_noised.data(), static_cast<size_t>(L) * 3 * sizeof(float));

    // Symmetry upload if present
    if (feat.symmetry.active && feat.symmetry.num_transforms > 0) {
        cache.has_symmetry = true;
        // Build asu_src_atom[L] matching apply_symmetry_to_xyz_atomwise
        std::vector<int32_t> asu_src(L, -1);
        std::map<int32_t, std::vector<int32_t>> ent_asu;
        std::map<std::pair<int32_t, int32_t>, std::vector<int32_t>> ent_sub;
        bool held_motif = false;
        for (int l = 0; l < L; ++l) {
            int ent = feat.symmetry.sym_entity_id[l];
            int tid = feat.symmetry.sym_transform_id[l];
            if (ent == -1) continue;
            if (feat.symmetry.is_sym_asu[l]) {
                ent_asu[ent].push_back(l);
                if (feat.is_motif_atom_with_fixed_coord[l]) held_motif = true;
            }
            ent_sub[{ent, tid}].push_back(l);
        }
        cache.held_motif = held_motif;
        for (const auto& kv : ent_sub) {
            int ent = kv.first.first;
            const auto& sub_atoms = kv.second;
            auto it = ent_asu.find(ent);
            if (it == ent_asu.end() || it->second.size() != sub_atoms.size()) continue;
            for (size_t k = 0; k < sub_atoms.size(); ++k) {
                asu_src[sub_atoms[k]] = it->second[k];
            }
        }
        cache.d_asu_src_atom = cond_arena_.alloc<int32_t>(L);
        cache.d_sym_transform_id = cond_arena_.alloc<int32_t>(L);
        cache.d_sym_R = cond_arena_.alloc<float>(static_cast<size_t>(feat.symmetry.num_transforms) * 9);
        cache.d_sym_t = cond_arena_.alloc<float>(static_cast<size_t>(feat.symmetry.num_transforms) * 3);
        h2d(cache.d_asu_src_atom, asu_src.data(), L * sizeof(int32_t));
        h2d(cache.d_sym_transform_id, feat.symmetry.sym_transform_id.data(), L * sizeof(int32_t));
        h2d(cache.d_sym_R, feat.symmetry.transforms_R.data(), static_cast<size_t>(feat.symmetry.num_transforms) * 9 * sizeof(float));
        h2d(cache.d_sym_t, feat.symmetry.transforms_t.data(), static_cast<size_t>(feat.symmetry.num_transforms) * 3 * sizeof(float));
    }

    // Reserve scratch_arena_ for TokenInitializer temporaries
    scratch_arena_.reset();
    size_t max_bf16_elems = std::max<size_t>(
        static_cast<size_t>(I) * I * (4 * kCz),
        std::max<size_t>(static_cast<size_t>(L) * L * kCAtomPair,
                         static_cast<size_t>(L) * 384));
    size_t work_floats =
        std::max<size_t>(static_cast<size_t>(I) * I * (141 + 256 + 1152 + 64),
                         static_cast<size_t>(L) * L * 36 + static_cast<size_t>(L) * 2048) +
        static_cast<size_t>(L) * kCs + static_cast<size_t>(I) * 4096;
    size_t init_scratch_need =
        (static_cast<size_t>(L) * 420 + static_cast<size_t>(I) * I * 4 + static_cast<size_t>(I) * 64 + work_floats) *
            sizeof(float) +
        max_bf16_elems * sizeof(__nv_bfloat16) + (32ULL << 20);
    scratch_arena_.reserve(init_scratch_need);

    __nv_bfloat16* bf16_buf = cfg_.exact_fp32 ? nullptr : scratch_arena_.alloc<__nv_bfloat16>(max_bf16_elems);

    // Upload raw 1D/2D feature arrays into scratch_arena_
    float* d_tok_motif_type = scratch_arena_.alloc<float>(static_cast<size_t>(I) * 3);
    float* d_tok_restype = scratch_arena_.alloc<float>(static_cast<size_t>(I) * 32);
    float* d_tok_plddt = scratch_arena_.alloc<float>(I);
    float* d_tok_nonloopy = scratch_arena_.alloc<float>(I);
    float* d_tok_bonds = scratch_arena_.alloc<float>(static_cast<size_t>(I) * I);
    int32_t* d_asym = scratch_arena_.alloc<int32_t>(I);
    int32_t* d_entity = scratch_arena_.alloc<int32_t>(I);
    int32_t* d_residx = scratch_arena_.alloc<int32_t>(I);
    int32_t* d_tokidx_f = scratch_arena_.alloc<int32_t>(I);
    int32_t* d_symid = scratch_arena_.alloc<int32_t>(I);
    uint8_t* d_unidx_mask = scratch_arena_.alloc<uint8_t>(static_cast<size_t>(I) * I);

    float* d_a_chars = scratch_arena_.alloc<float>(static_cast<size_t>(L) * 256);
    float* d_a_elem = scratch_arena_.alloc<float>(static_cast<size_t>(L) * 128);
    float* d_a_charge = scratch_arena_.alloc<float>(L);
    float* d_a_mask = scratch_arena_.alloc<float>(L);
    float* d_a_fcoord = scratch_arena_.alloc<float>(L);
    float* d_a_unidx = scratch_arena_.alloc<float>(L);
    float* d_a_zocc = scratch_arena_.alloc<float>(L);
    float* d_a_refpos = scratch_arena_.alloc<float>(static_cast<size_t>(L) * 3);
    float* d_a_rasa = scratch_arena_.alloc<float>(static_cast<size_t>(L) * 3);
    float* d_a_donor = scratch_arena_.alloc<float>(L);
    float* d_a_accept = scratch_arena_.alloc<float>(L);
    float* d_a_hotspot = scratch_arena_.alloc<float>(L);
    float* d_a_motifpos = scratch_arena_.alloc<float>(static_cast<size_t>(L) * 3);
    int32_t* d_a_uid = scratch_arena_.alloc<int32_t>(L);
    uint8_t* d_a_fseq = scratch_arena_.alloc<uint8_t>(L);

    h2d(d_tok_motif_type, feat.ref_motif_token_type.data(), static_cast<size_t>(I) * 3 * sizeof(float));
    h2d(d_tok_restype, feat.restype.data(), static_cast<size_t>(I) * 32 * sizeof(float));
    h2d(d_tok_plddt, feat.ref_plddt.data(), I * sizeof(float));
    h2d(d_tok_nonloopy, feat.is_non_loopy.data(), I * sizeof(float));
    h2d(d_tok_bonds, feat.token_bonds.data(), static_cast<size_t>(I) * I * sizeof(float));
    h2d(d_asym, feat.asym_id.data(), I * sizeof(int32_t));
    h2d(d_entity, feat.entity_id.data(), I * sizeof(int32_t));
    h2d(d_residx, feat.residue_index.data(), I * sizeof(int32_t));
    h2d(d_tokidx_f, feat.token_index.data(), I * sizeof(int32_t));
    h2d(d_symid, feat.sym_id.data(), I * sizeof(int32_t));
    h2d(d_unidx_mask, feat.unindexing_pair_mask.data(), static_cast<size_t>(I) * I * sizeof(uint8_t));

    h2d(d_a_chars, feat.ref_atom_name_chars.data(), static_cast<size_t>(L) * 256 * sizeof(float));
    h2d(d_a_elem, feat.ref_element.data(), static_cast<size_t>(L) * 128 * sizeof(float));
    h2d(d_a_charge, feat.ref_charge.data(), L * sizeof(float));
    h2d(d_a_mask, feat.ref_mask.data(), L * sizeof(float));
    h2d(d_a_fcoord, feat.ref_is_motif_atom_with_fixed_coord.data(), L * sizeof(float));
    h2d(d_a_unidx, feat.ref_is_motif_atom_unindexed.data(), L * sizeof(float));
    h2d(d_a_zocc, feat.has_zero_occupancy.data(), L * sizeof(float));
    h2d(d_a_refpos, feat.ref_pos.data(), static_cast<size_t>(L) * 3 * sizeof(float));
    h2d(d_a_rasa, feat.ref_atomwise_rasa.data(), static_cast<size_t>(L) * 3 * sizeof(float));
    h2d(d_a_donor, feat.active_donor.data(), L * sizeof(float));
    h2d(d_a_accept, feat.active_acceptor.data(), L * sizeof(float));
    h2d(d_a_hotspot, feat.is_atom_level_hotspot.data(), L * sizeof(float));
    h2d(d_a_motifpos, feat.motif_pos.data(), static_cast<size_t>(L) * 3 * sizeof(float));
    h2d(d_a_uid, feat.ref_space_uid.data(), L * sizeof(int32_t));
    h2d(d_a_fseq, feat.is_motif_atom_with_fixed_seq.data(), L * sizeof(uint8_t));

    // Helper for Atom1dEmbedder
    auto run_atom_1d = [&](const Atom1dEmbedderW& ew, float* out_ptr) {
        linear_gemm(cublas_, stream_, d_a_chars, ew.ref_atom_name_chars, out_ptr, L, cfg_.exact_fp32, bf16_buf, 0.0f);
        linear_gemm(cublas_, stream_, d_a_elem, ew.ref_element, out_ptr, L, cfg_.exact_fp32, bf16_buf, 1.0f);
        linear_gemm(cublas_, stream_, d_a_charge, ew.ref_charge, out_ptr, L, cfg_.exact_fp32, bf16_buf, 1.0f);
        linear_gemm(cublas_, stream_, d_a_mask, ew.ref_mask, out_ptr, L, cfg_.exact_fp32, bf16_buf, 1.0f);
        linear_gemm(cublas_, stream_, d_a_fcoord, ew.ref_is_motif_fixed_coord, out_ptr, L, cfg_.exact_fp32, bf16_buf, 1.0f);
        linear_gemm(cublas_, stream_, d_a_unidx, ew.ref_is_motif_unindexed, out_ptr, L, cfg_.exact_fp32, bf16_buf, 1.0f);
        linear_gemm(cublas_, stream_, d_a_zocc, ew.has_zero_occupancy, out_ptr, L, cfg_.exact_fp32, bf16_buf, 1.0f);
        linear_gemm(cublas_, stream_, d_a_refpos, ew.ref_pos, out_ptr, L, cfg_.exact_fp32, bf16_buf, 1.0f);
        linear_gemm(cublas_, stream_, d_a_rasa, ew.ref_atomwise_rasa, out_ptr, L, cfg_.exact_fp32, bf16_buf, 1.0f);
        linear_gemm(cublas_, stream_, d_a_donor, ew.active_donor, out_ptr, L, cfg_.exact_fp32, bf16_buf, 1.0f);
        linear_gemm(cublas_, stream_, d_a_accept, ew.active_acceptor, out_ptr, L, cfg_.exact_fp32, bf16_buf, 1.0f);
        linear_gemm(cublas_, stream_, d_a_hotspot, ew.is_atom_level_hotspot, out_ptr, L, cfg_.exact_fp32, bf16_buf, 1.0f);
    };

    // Allocate working buffers after raw feature inputs
    size_t work_mark = scratch_arena_.used();
    float* work = scratch_arena_.alloc<float>(work_floats);

    // 1. S_I = token_1d_embedder(f, I)
    linear_gemm(cublas_, stream_, d_tok_motif_type, weights_.ti_token_1d.ref_motif_token_type, cache.d_S_I, I, cfg_.exact_fp32, bf16_buf, 0.0f);
    linear_gemm(cublas_, stream_, d_tok_restype, weights_.ti_token_1d.restype, cache.d_S_I, I, cfg_.exact_fp32, bf16_buf, 1.0f);
    linear_gemm(cublas_, stream_, d_tok_plddt, weights_.ti_token_1d.ref_plddt, cache.d_S_I, I, cfg_.exact_fp32, bf16_buf, 1.0f);
    linear_gemm(cublas_, stream_, d_tok_nonloopy, weights_.ti_token_1d.is_non_loopy, cache.d_S_I, I, cfg_.exact_fp32, bf16_buf, 1.0f);

    // S_I += transition_post_token(S_I)
    {
        float* t_norm = work;
        float* t_a = t_norm + static_cast<size_t>(I) * kCs;
        float* t_b = t_a + static_cast<size_t>(I) * (2 * kCs);
        run_transition(weights_.ti_trans_post_token, cache.d_S_I, cache.d_S_I, I, kCs, 2, t_norm, t_a, t_b, bf16_buf);
    }

    // S_I = downcast_atom(Q_L=atom_1d_embedder_1(f, L), A_I=S_I)
    {
        float* atom_emb1 = work;
        float* dc_scratch = atom_emb1 + ((static_cast<size_t>(L) * kCs + 63) & ~size_t(63));
        run_atom_1d(weights_.ti_atom_1d_1, atom_emb1);
        run_downcast(weights_.ti_downcast_atom, atom_emb1, cache.d_S_I, nullptr, cache.d_S_I,
                     1, I, L, cache.d_csr_offsets, cache.d_csr_indices, dc_scratch, bf16_buf);
    }

    // S_I += transition_post_atom(S_I)
    {
        float* t_norm = work;
        float* t_a = t_norm + static_cast<size_t>(I) * kCs;
        float* t_b = t_a + static_cast<size_t>(I) * (2 * kCs);
        run_transition(weights_.ti_trans_post_atom, cache.d_S_I, cache.d_S_I, I, kCs, 2, t_norm, t_a, t_b, bf16_buf);
    }

    // S_I = process_s_init(S_I)
    {
        float* s_norm = work;
        launch_rmsnorm(cache.d_S_I, weights_.ti_proc_s_init_ln, s_norm, I, kCs, stream_);
        linear_gemm(cublas_, stream_, s_norm, weights_.ti_proc_s_init_lin, cache.d_S_I, I, cfg_.exact_fp32, bf16_buf);
    }

    // 2. Z_init_II
    int tb = 256;
    {
        float* zi = work;
        float* zj = zi + static_cast<size_t>(I) * kCz;
        linear_gemm(cublas_, stream_, cache.d_S_I, weights_.ti_to_z_init_i, zi, I, cfg_.exact_fp32, bf16_buf);
        linear_gemm(cublas_, stream_, cache.d_S_I, weights_.ti_to_z_init_j, zj, I, cfg_.exact_fp32, bf16_buf);
        size_t tot = static_cast<size_t>(I) * I * kCz;
        outer_sum_z_init_kernel<<<static_cast<int>((tot + tb - 1) / tb), tb, 0, stream_>>>(zi, zj, cache.d_Z_II, I, kCz);
    }

    // Build RPE features [I, I, 141] once (reused by rpe1 and rpe2)
    float* d_rpe_feats = work;
    float* work_after_rpe = d_rpe_feats + ((static_cast<size_t>(I) * I * kRpeInDim + 63) & ~size_t(63));
    {
        int has_cyc = feat.cyclic_asym_ids.empty() ? 0 : 1;
        int cyc_id = has_cyc ? feat.cyclic_asym_ids[0] : -1;
        int cyc_len = 0;
        if (has_cyc) {
            std::vector<int32_t> uniq_res;
            for (int i = 0; i < I; ++i) {
                if (feat.asym_id[i] == cyc_id) uniq_res.push_back(feat.residue_index[i]);
            }
            std::sort(uniq_res.begin(), uniq_res.end());
            uniq_res.erase(std::unique(uniq_res.begin(), uniq_res.end()), uniq_res.end());
            cyc_len = static_cast<int>(uniq_res.size());
        }
        size_t ii = static_cast<size_t>(I) * I;
        build_rpe_features_kernel<<<static_cast<int>((ii + tb - 1) / tb), tb, 0, stream_>>>(
            d_asym, d_entity, d_residx, d_tokidx_f, d_symid, d_unidx_mask, has_cyc, cyc_id, cyc_len, d_rpe_feats, I);
        linear_gemm(cublas_, stream_, d_rpe_feats, weights_.ti_rpe1, cache.d_Z_II, I * I, cfg_.exact_fp32, bf16_buf, 1.0f);
    }

    // + process_token_bonds(token_bonds)
    linear_gemm(cublas_, stream_, d_tok_bonds, weights_.ti_proc_token_bonds, cache.d_Z_II, I * I, cfg_.exact_fp32, bf16_buf, 1.0f);

    // + ref_pos_embedder_tok(ref_pos[is_ca], same_uid[is_ca])
    {
        std::vector<float> h_ca_refpos(static_cast<size_t>(I) * 3);
        std::vector<int32_t> h_ca_uid(I);
        for (int i = 0; i < I; ++i) {
            int l = feat.ca_atom_indices[i];
            h_ca_refpos[i * 3 + 0] = feat.ref_pos[l * 3 + 0];
            h_ca_refpos[i * 3 + 1] = feat.ref_pos[l * 3 + 1];
            h_ca_refpos[i * 3 + 2] = feat.ref_pos[l * 3 + 2];
            h_ca_uid[i] = feat.ref_space_uid[l];
        }
        float* d_ca_refpos = work_after_rpe;
        int32_t* d_ca_uid = reinterpret_cast<int32_t*>(d_ca_refpos + ((static_cast<size_t>(I) * 3 + 63) & ~size_t(63)));
        h2d(d_ca_refpos, h_ca_refpos.data(), static_cast<size_t>(I) * 3 * sizeof(float));
        h2d(d_ca_uid, h_ca_uid.data(), I * sizeof(int32_t));
        size_t tot = static_cast<size_t>(I) * I * kCz;
        add_pos_pair_dist_embed_kernel<<<static_cast<int>((tot + tb - 1) / tb), tb, 0, stream_>>>(
            d_ca_refpos, d_ca_uid, nullptr,
            weights_.ti_ref_pos_tok_inv_dist.w_f32, weights_.ti_ref_pos_tok_valid_mask.w_f32,
            cache.d_Z_II, I, kCz);
    }

    // 2x PairformerBlock(ti_pairformer)
    for (int b = 0; b < kInitPairformerBlocks; ++b) {
        run_pairformer_block(weights_.ti_pairformer[b], cache.d_S_I, cache.d_Z_II, 1, I, work_after_rpe, bf16_buf);
    }

    // Z_init_II = process_z_init(cat([Z_init_II, rpe2(f)]))
    {
        float* rpe2_out = work_after_rpe;
        float* z_cat = rpe2_out + ((static_cast<size_t>(I) * I * kCz + 63) & ~size_t(63));
        linear_gemm(cublas_, stream_, d_rpe_feats, weights_.ti_rpe2, rpe2_out, I * I, cfg_.exact_fp32, bf16_buf);
        // Interleave [I*I, 128] + [I*I, 128] -> [I*I, 256] using 2D pitched memcpy!
        RFD3_CUDA_CHECK(cudaMemcpy2DAsync(
            z_cat, 2 * kCz * sizeof(float),
            cache.d_Z_II, kCz * sizeof(float),
            kCz * sizeof(float), static_cast<size_t>(I) * I,
            cudaMemcpyDeviceToDevice, stream_));
        RFD3_CUDA_CHECK(cudaMemcpy2DAsync(
            z_cat + kCz, 2 * kCz * sizeof(float),
            rpe2_out, kCz * sizeof(float),
            kCz * sizeof(float), static_cast<size_t>(I) * I,
            cudaMemcpyDeviceToDevice, stream_));
        launch_rmsnorm(z_cat, weights_.ti_proc_z_init_ln, z_cat, I * I, 2 * kCz, stream_);
        linear_gemm(cublas_, stream_, z_cat, weights_.ti_proc_z_init_lin, cache.d_Z_II, I * I, cfg_.exact_fp32, bf16_buf);
    }

    // 2x Z_init_II += transition_1[b](Z_init_II)
    for (int b = 0; b < 2; ++b) {
        float* t_norm = work;
        float* t_a = t_norm + static_cast<size_t>(I) * I * kCz;
        float* t_b = t_a + static_cast<size_t>(I) * I * (2 * kCz);
        run_transition(weights_.ti_trans_1[b], cache.d_Z_II, cache.d_Z_II, I * I, kCz, 2, t_norm, t_a, t_b, bf16_buf);
    }

    // 3. Atom init: Q_L_init, C_L, P_LL
    run_atom_1d(weights_.ti_atom_1d_2, cache.d_Q_L_init);
    {
        float* s_norm = work;
        float* s_trunk = s_norm + static_cast<size_t>(I) * kCs;
        launch_rmsnorm(cache.d_S_I, weights_.ti_proc_s_trunk_ln, s_norm, I, kCs, stream_);
        linear_gemm(cublas_, stream_, s_norm, weights_.ti_proc_s_trunk_lin, s_trunk, I, cfg_.exact_fp32, bf16_buf);
        size_t tot = static_cast<size_t>(L) * kCAtom;
        add_gather_token_to_atom_kernel<<<static_cast<int>((tot + tb - 1) / tb), tb, 0, stream_>>>(
            cache.d_Q_L_init, s_trunk, cache.d_atom_to_token, cache.d_C_L, L, kCAtom);
    }

    // P_LL = motif_pos_embedder + ref_pos_embedder + single_l/m + process_z + pair_mlp
    {
        size_t ll = static_cast<size_t>(L) * L;
        size_t llc = ll * kCAtomPair;
        sinusoidal_motif_dist_embed_kernel<<<static_cast<int>((ll + tb - 1) / tb), tb, 0, stream_>>>(
            d_a_motifpos, cache.d_is_fixed_atom,
            weights_.ti_motif_pos_out_proj.w_f32, weights_.ti_motif_pos_valid_mask.w_f32,
            cache.d_P_LL, L);
        add_pos_pair_dist_embed_kernel<<<static_cast<int>((llc + tb - 1) / tb), tb, 0, stream_>>>(
            d_a_refpos, d_a_uid, d_a_fseq,
            weights_.ti_ref_pos_inv_dist.w_f32, weights_.ti_ref_pos_valid_mask.w_f32,
            cache.d_P_LL, L, kCAtomPair);

        float* c_relu = work;
        float* pl = c_relu + static_cast<size_t>(L) * kCAtom;
        float* pm = pl + static_cast<size_t>(L) * kCAtomPair;
        size_t lc = static_cast<size_t>(L) * kCAtom;
        relu_kernel<<<static_cast<int>((lc + tb - 1) / tb), tb, 0, stream_>>>(cache.d_C_L, c_relu, lc);
        linear_gemm(cublas_, stream_, c_relu, weights_.ti_proc_single_l, pl, L, cfg_.exact_fp32, bf16_buf);
        linear_gemm(cublas_, stream_, c_relu, weights_.ti_proc_single_m, pm, L, cfg_.exact_fp32, bf16_buf);
        add_outer_sum_pll_kernel<<<static_cast<int>((llc + tb - 1) / tb), tb, 0, stream_>>>(
            pl, pm, cache.d_P_LL, L, kCAtomPair);

        float* z_norm = work;
        float* z_proj = z_norm + static_cast<size_t>(I) * I * kCz;
        launch_rmsnorm(cache.d_Z_II, weights_.ti_proc_z_ln, z_norm, I * I, kCz, stream_);
        linear_gemm(cublas_, stream_, z_norm, weights_.ti_proc_z_lin, z_proj, I * I, cfg_.exact_fp32, bf16_buf);
        add_token_z_to_pll_kernel<<<static_cast<int>((llc + tb - 1) / tb), tb, 0, stream_>>>(
            z_proj, cache.d_atom_to_token, cache.d_P_LL, L, I, kCAtomPair);

        // P_LL += pair_mlp(P_LL)
        float* mlp_a = work;
        float* mlp_b = mlp_a + ((llc + 63) & ~size_t(63));
        relu_kernel<<<static_cast<int>((llc + tb - 1) / tb), tb, 0, stream_>>>(cache.d_P_LL, mlp_a, llc);
        linear_gemm(cublas_, stream_, mlp_a, weights_.ti_pair_mlp[0], mlp_b, static_cast<int>(ll), cfg_.exact_fp32, bf16_buf);
        relu_kernel<<<static_cast<int>((llc + tb - 1) / tb), tb, 0, stream_>>>(mlp_b, mlp_a, llc);
        linear_gemm(cublas_, stream_, mlp_a, weights_.ti_pair_mlp[1], mlp_b, static_cast<int>(ll), cfg_.exact_fp32, bf16_buf);
        relu_kernel<<<static_cast<int>((llc + tb - 1) / tb), tb, 0, stream_>>>(mlp_b, mlp_a, llc);
        linear_gemm(cublas_, stream_, mlp_a, weights_.ti_pair_mlp[2], cache.d_P_LL, static_cast<int>(ll), cfg_.exact_fp32, bf16_buf, 1.0f);

        // Z_init_II += project_pll(pairwise_mean_pool(process_pll(P_LL)))
        linear_gemm(cublas_, stream_, cache.d_P_LL, weights_.ti_proc_pll, mlp_a, static_cast<int>(ll), cfg_.exact_fp32, bf16_buf);
        float* pooled = mlp_b;
        size_t iic = static_cast<size_t>(I) * I * kCAtomPair;
        pairwise_mean_pool_csr_kernel<<<static_cast<int>((iic + tb - 1) / tb), tb, 0, stream_>>>(
            mlp_a, cache.d_csr_offsets, cache.d_csr_indices, pooled, L, I);
        linear_gemm(cublas_, stream_, pooled, weights_.ti_proj_pll, cache.d_Z_II, I * I, cfg_.exact_fp32, bf16_buf, 1.0f);
    }

    // Precompute & cache S_I_downcast = dm_downcast_c(C_L, S_I) once per design!
    run_downcast(weights_.dm_downcast_c, cache.d_C_L, cache.d_S_I, nullptr, cache.d_S_I_downcast,
                 1, I, L, cache.d_csr_offsets, cache.d_csr_indices, work, bf16_buf);

    if (host_out != nullptr) {
        host_out->S_I.resize(static_cast<size_t>(I) * kCs);
        host_out->Z_II.resize(static_cast<size_t>(I) * I * kCz);
        host_out->Q_L_init.resize(static_cast<size_t>(L) * kCAtom);
        host_out->C_L.resize(static_cast<size_t>(L) * kCAtom);
        host_out->P_LL.resize(static_cast<size_t>(L) * L * kCAtomPair);
        RFD3_CUDA_CHECK(cudaMemcpyAsync(host_out->S_I.data(), cache.d_S_I, host_out->S_I.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        RFD3_CUDA_CHECK(cudaMemcpyAsync(host_out->Z_II.data(), cache.d_Z_II, host_out->Z_II.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        RFD3_CUDA_CHECK(cudaMemcpyAsync(host_out->Q_L_init.data(), cache.d_Q_L_init, host_out->Q_L_init.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        RFD3_CUDA_CHECK(cudaMemcpyAsync(host_out->C_L.data(), cache.d_C_L, host_out->C_L.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        RFD3_CUDA_CHECK(cudaMemcpyAsync(host_out->P_LL.data(), cache.d_P_LL, host_out->P_LL.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    }

    RFD3_CUDA_CHECK(cudaStreamSynchronize(stream_));
    scratch_arena_.set_used(work_mark);
    scratch_arena_.reset();
}

// ============================================================================
// RFD3DiffusionModule (Graph-capturable step execution!)
// ============================================================================
size_t Rfd3Engine::estimate_step_scratch_bytes(int B, int I, int L) const {
    size_t BI = static_cast<size_t>(B) * I;
    size_t BL = static_cast<size_t>(B) * L;
    size_t BII = static_cast<size_t>(B) * I * I;

    size_t floats =
        BL * (3 * 3 + kCAtom * 4 + kCToken + kCTEmbed) +
        BI * (3 * 3 + kCToken * 2 + kCs * 2 + kCTEmbed) +
        BII * (kCz + 2 * kDistoBins + 16) +
        // Working scratch shared across sub-blocks (max of Pairformer, LocalAttn token, LocalAttn atom, Downcast/Upcast)
        std::max<size_t>({
            BII * (kCz * 9 + 16) + BI * (kCs * 9),
            BI * (kCToken * 9 + kCs) + BII * 16,
            BL * (kCAtom * 10 + 128 * 4) + BI * (kCToken * 2 + 128 * 4),
            BI * 3 * (256 + 128 * 2) + BL * (kCAtom * 5)
        });
    size_t ints = BL * kAtomAttnKeys + BI * kTokenAttnKeys;
    size_t max_bf16 = std::max<size_t>({
        BII * (4 * kCz),
        BI * (2 * kCToken),
        BL * (2 * kCAtom),
        BII * (kCz + 2 * kDistoBins)
    });
    return floats * sizeof(float) + ints * sizeof(int32_t) +
           max_bf16 * sizeof(__nv_bfloat16) + (32ULL << 20);
}

void Rfd3Engine::record_diffusion_body(const Rfd3InitCache& cache,
                                       const float* d_X_noisy,
                                       const float* d_t_scalar,
                                       float* d_X_out,
                                       float* d_seq_logits,
                                       int32_t* d_seq_indices,
                                       int B,
                                       int n_recycle,
                                       size_t scratch_base_offset) {
    const int I = cache.I;
    const int L = cache.L;
    const int BI = B * I;
    const int BL = B * L;
    const int BII = B * I * I;
    int tb = 256;

    LinearScratch sc;
    sc.base = reinterpret_cast<uint8_t*>(const_cast<void*>(scratch_arena_.base())) + scratch_base_offset;
    sc.pos = 0;
    sc.cap = scratch_arena_.capacity() - scratch_base_offset;

    size_t max_bf16 = std::max<size_t>({
        static_cast<size_t>(BII) * (4 * kCz),
        static_cast<size_t>(BI) * (2 * kCToken),
        static_cast<size_t>(BL) * (2 * kCAtom),
        static_cast<size_t>(BII) * (kCz + 2 * kDistoBins)
    });
    __nv_bfloat16* bf16_buf = cfg_.exact_fp32 ? nullptr : sc.alloc<__nv_bfloat16>(max_bf16);

    // Persistent step-scoped buffers (preserved across recycle iterations)
    int32_t* d_atom_indices = sc.alloc<int32_t>(static_cast<size_t>(BL) * cache.k_atom);
    int32_t* d_tok_indices = sc.alloc<int32_t>(static_cast<size_t>(BI) * cache.k_tok);
    float* d_R_unif = sc.alloc<float>(static_cast<size_t>(BL) * 3);
    float* d_R_noisy = sc.alloc<float>(static_cast<size_t>(BL) * 3);
    float* d_R_unif_ca = sc.alloc<float>(static_cast<size_t>(BI) * 3);
    float* d_X_noisy_ca = sc.alloc<float>(static_cast<size_t>(BI) * 3);
    float* d_X_self_ca = sc.alloc<float>(static_cast<size_t>(BI) * 3);

    float* d_Q_L_base = sc.alloc<float>(static_cast<size_t>(BL) * kCAtom);
    float* d_C_L_b = sc.alloc<float>(static_cast<size_t>(BL) * kCAtom);
    float* d_S_I_base = sc.alloc<float>(static_cast<size_t>(BI) * kCs);
    float* d_A_I_base = sc.alloc<float>(static_cast<size_t>(BI) * kCToken);

    // Recycle-local buffers
    float* d_S_rec = sc.alloc<float>(static_cast<size_t>(BI) * kCs);
    float* d_Z_rec = sc.alloc<float>(static_cast<size_t>(BII) * kCz);
    float* d_A_rec = sc.alloc<float>(static_cast<size_t>(BI) * kCToken);
    float* d_Q_rec = sc.alloc<float>(static_cast<size_t>(BL) * kCAtom);

    // Shared sub-block scratch
    size_t rem_bytes = sc.cap - align256(sc.pos);
    float* work = sc.alloc<float>(rem_bytes / sizeof(float));

    // 1. Atom attention indices [B, L, k_atom]
    if (L <= cache.k_atom) {
        size_t tot = static_cast<size_t>(BL) * L;
        fill_identity_indices_kernel<<<static_cast<int>((tot + tb - 1) / tb), tb, 0, stream_>>>(d_atom_indices, B, L);
    } else if (cache.n_chains <= 3) {
        sparse_attn_indices_regular_kernel<<<BL, 128, 0, stream_>>>(
            d_X_noisy, cache.d_atom_forced_mask, d_atom_indices, B, L, cache.k_atom);
    } else {
        int k_inter = std::max(32, cache.k_atom / 4);
        int k_intra = cache.k_atom - k_inter;
        sparse_attn_indices_interchain_kernel<<<BL, 128, 0, stream_>>>(
            d_X_noisy, cache.d_atom_to_token, cache.d_atom_chain_id, cache.d_atom_forced_mask,
            d_atom_indices, B, L, cache.k_atom, kAtomSeqNeigh, k_intra, k_inter);
    }

    // 2. Scale positions in
    {
        size_t tot = static_cast<size_t>(BL) * 3;
        scale_positions_in_kernel<<<static_cast<int>((tot + tb - 1) / tb), tb, 0, stream_>>>(
            d_X_noisy, d_t_scalar, cache.d_is_fixed_atom, d_R_unif, d_R_noisy, B, L);
    }

    // 3. A_I = process_a(R_noisy_L, tok_idx)
    {
        float* tmp_a_atoms = work;  // [B, L, 768]
        linear_gemm(cublas_, stream_, d_R_noisy, weights_.dm_process_a, tmp_a_atoms, BL, cfg_.exact_fp32, bf16_buf);
        size_t tot = static_cast<size_t>(BI) * kCToken;
        scatter_mean_csr_kernel<<<static_cast<int>((tot + tb - 1) / tb), tb, 0, stream_>>>(
            tmp_a_atoms, cache.d_csr_offsets, cache.d_csr_indices, d_A_I_base, B, L, I, kCToken);
    }

    // 4. Q_L = Q_L_init[None] + process_r(R_noisy_L)
    {
        linear_gemm(cublas_, stream_, d_R_noisy, weights_.dm_process_r, d_Q_L_base, BL, cfg_.exact_fp32, bf16_buf);
        size_t tot = static_cast<size_t>(BL) * kCAtom;
        add_bcast_batch_kernel<<<static_cast<int>((tot + tb - 1) / tb), tb, 0, stream_>>>(
            cache.d_Q_L_init, d_Q_L_base, B, static_cast<size_t>(L) * kCAtom);
    }

    // 5. C_L = C_L_init[None] + process_time_(t_L, 0); C_L += process_c(C_L)
    {
        size_t tot_cl = static_cast<size_t>(BL) * kCAtom;
        copy_bcast_batch_kernel<<<static_cast<int>((tot_cl + tb - 1) / tb), tb, 0, stream_>>>(
            cache.d_C_L, d_C_L_b, B, static_cast<size_t>(L) * kCAtom);
        float* f_emb = work;  // [B, L, 256]
        float* t_proj = f_emb + ((static_cast<size_t>(BL) * kCTEmbed + 63) & ~size_t(63));
        size_t tot_f = static_cast<size_t>(BL) * kCTEmbed;
        fourier_time_embed_kernel<<<static_cast<int>((tot_f + tb - 1) / tb), tb, 0, stream_>>>(
            d_t_scalar, cache.d_is_fixed_atom, weights_.dm_fourier_w[0], weights_.dm_fourier_b[0], f_emb, B, L);
        launch_rmsnorm(f_emb, weights_.dm_proc_n_ln[0], f_emb, BL, kCTEmbed, stream_);
        linear_gemm(cublas_, stream_, f_emb, weights_.dm_proc_n_lin[0], t_proj, BL, cfg_.exact_fp32, bf16_buf);
        add_masked_time_kernel<<<static_cast<int>((tot_cl + tb - 1) / tb), tb, 0, stream_>>>(
            d_C_L_b, t_proj, d_t_scalar, cache.d_is_fixed_atom, B, L, kCAtom);

        // C_L += process_c(C_L)
        launch_rmsnorm(d_C_L_b, weights_.dm_proc_c_ln, t_proj, BL, kCAtom, stream_);
        linear_gemm(cublas_, stream_, t_proj, weights_.dm_proc_c_lin, d_C_L_b, BL, cfg_.exact_fp32, bf16_buf, 1.0f);
    }

    // 6. S_I = S_I_downcast[None] + process_time_(t_I, 1)
    {
        size_t tot_si = static_cast<size_t>(BI) * kCs;
        copy_bcast_batch_kernel<<<static_cast<int>((tot_si + tb - 1) / tb), tb, 0, stream_>>>(
            cache.d_S_I_downcast, d_S_I_base, B, static_cast<size_t>(I) * kCs);
        float* f_emb = work;  // [B, I, 256]
        float* t_proj = f_emb + ((static_cast<size_t>(BI) * kCTEmbed + 63) & ~size_t(63));
        size_t tot_f = static_cast<size_t>(BI) * kCTEmbed;
        fourier_time_embed_kernel<<<static_cast<int>((tot_f + tb - 1) / tb), tb, 0, stream_>>>(
            d_t_scalar, cache.d_is_fixed_tok, weights_.dm_fourier_w[1], weights_.dm_fourier_b[1], f_emb, B, I);
        launch_rmsnorm(f_emb, weights_.dm_proc_n_ln[1], f_emb, BI, kCTEmbed, stream_);
        linear_gemm(cublas_, stream_, f_emb, weights_.dm_proc_n_lin[1], t_proj, BI, cfg_.exact_fp32, bf16_buf);
        add_masked_time_kernel<<<static_cast<int>((tot_si + tb - 1) / tb), tb, 0, stream_>>>(
            d_S_I_base, t_proj, d_t_scalar, cache.d_is_fixed_tok, B, I, kCs);
    }

    // 7. Atom Encoder (3 blocks)
    for (int b = 0; b < kEncoderBlocks; ++b) {
        run_local_attn_block(weights_.dm_encoder[b], d_Q_L_base, d_C_L_b, cache.d_P_LL, d_atom_indices,
                             B, L, cache.k_atom, kCAtom, kCAtom, kCAtomPair, 4, true, work, bf16_buf);
    }

    // 8. A_I = downcast_q(Q_L, A_I, S_I)
    run_downcast(weights_.dm_downcast_q, d_Q_L_base, d_A_I_base, d_S_I_base, d_A_I_base,
                 B, I, L, cache.d_csr_offsets, cache.d_csr_indices, work, bf16_buf);

    // Gather CA coords once for R_L_uniform and X_noisy
    {
        size_t tot_ca = static_cast<size_t>(BI) * 3;
        gather_ca_coords_kernel<<<static_cast<int>((tot_ca + tb - 1) / tb), tb, 0, stream_>>>(
            d_R_unif, cache.d_ca_idx, d_R_unif_ca, B, L, I);
        gather_ca_coords_kernel<<<static_cast<int>((tot_ca + tb - 1) / tb), tb, 0, stream_>>>(
            d_X_noisy, cache.d_ca_idx, d_X_noisy_ca, B, L, I);
    }

    // 9. Recycle loop (default n_recycle = 2)
    for (int rec = 0; rec < n_recycle; ++rec) {
        // Fresh copies of pre-recycle inputs (process_ does not mutate kwargs across recycles!)
        RFD3_CUDA_CHECK(cudaMemcpyAsync(d_S_rec, d_S_I_base, static_cast<size_t>(BI) * kCs * sizeof(float),
                                        cudaMemcpyDeviceToDevice, stream_));
        RFD3_CUDA_CHECK(cudaMemcpyAsync(d_A_rec, d_A_I_base, static_cast<size_t>(BI) * kCToken * sizeof(float),
                                        cudaMemcpyDeviceToDevice, stream_));
        RFD3_CUDA_CHECK(cudaMemcpyAsync(d_Q_rec, d_Q_L_base, static_cast<size_t>(BL) * kCAtom * sizeof(float),
                                        cudaMemcpyDeviceToDevice, stream_));

        // 9a. DiffusionTokenEncoder
        for (int b = 0; b < 2; ++b) {
            float* t_norm = work;
            float* t_a = t_norm + static_cast<size_t>(BI) * kCs;
            float* t_b = t_a + static_cast<size_t>(BI) * (2 * kCs);
            run_transition(weights_.dm_dte_trans_1[b], d_S_rec, d_S_rec, BI, kCs, 2, t_norm, t_a, t_b, bf16_buf);
        }

        // Concat [Z_init, D_LL, D_II_self] -> RMSNorm(258) -> Linear(258, 128)
        {
            constexpr int kCatDim = kCz + 2 * kDistoBins;
            float* z_cat = work;
            build_dte_z_concat_kernel<<<static_cast<int>((static_cast<size_t>(BII) + tb - 1) / tb), tb, 0, stream_>>>(
                cache.d_Z_II, d_R_unif_ca, (rec == 0 ? nullptr : d_X_self_ca), z_cat, B, I);
            launch_rmsnorm(z_cat, weights_.dm_dte_proc_z_ln, z_cat, BII, kCatDim, stream_);
            linear_gemm(cublas_, stream_, z_cat, weights_.dm_dte_proc_z_lin, d_Z_rec, BII, cfg_.exact_fp32, bf16_buf);
        }

        for (int b = 0; b < 2; ++b) {
            float* t_norm = work;
            float* t_a = t_norm + static_cast<size_t>(BII) * kCz;
            float* t_b = t_a + static_cast<size_t>(BII) * (2 * kCz);
            run_transition(weights_.dm_dte_trans_2[b], d_Z_rec, d_Z_rec, BII, kCz, 2, t_norm, t_a, t_b, bf16_buf);
        }

        for (int b = 0; b < kDiffPairformerBlocks; ++b) {
            run_pairformer_block(weights_.dm_dte_pairformer[b], d_S_rec, d_Z_rec, B, I, work, bf16_buf);
        }

        // 9b. LocalTokenTransformer (18 blocks)
        const float* tok_coords = (rec == 0) ? d_X_noisy_ca : d_X_self_ca;
        if (I <= cache.k_tok) {
            size_t tot = static_cast<size_t>(BI) * I;
            fill_identity_indices_kernel<<<static_cast<int>((tot + tb - 1) / tb), tb, 0, stream_>>>(d_tok_indices, B, I);
        } else if (cache.n_chains <= 3) {
            sparse_attn_indices_regular_kernel<<<BI, 128, 0, stream_>>>(
                tok_coords, cache.d_tok_forced_mask, d_tok_indices, B, I, cache.k_tok);
        } else {
            int k_inter = std::max(32, cache.k_tok / 4);
            int k_intra = cache.k_tok - k_inter;
            sparse_attn_indices_interchain_kernel<<<BI, 128, 0, stream_>>>(
                tok_coords, cache.d_tok_arange, cache.d_tok_chain_id, cache.d_tok_forced_mask,
                d_tok_indices, B, I, cache.k_tok, kTokenSeqNeigh, k_intra, k_inter);
        }

        for (int b = 0; b < kTransformerBlocks; ++b) {
            run_local_attn_block(weights_.dm_transformer[b], d_A_rec, d_S_rec, d_Z_rec, d_tok_indices,
                                 B, I, cache.k_tok, kCToken, kCs, kCz, 16, false, work, bf16_buf);
        }

        // 9c. CompactStreamingDecoder (3 blocks of Upcast + AtomTransformer, then Downcast)
        for (int b = 0; b < kDecoderBlocks; ++b) {
            run_upcast(weights_.dm_decoder_upcast[b], d_Q_rec, d_A_rec, d_Q_rec,
                       B, I, L, cache.d_atom_to_token, work, bf16_buf);
            run_local_attn_block(weights_.dm_decoder_atom[b], d_Q_rec, d_C_L_b, cache.d_P_LL, d_atom_indices,
                                 B, L, cache.k_atom, kCAtom, kCAtom, kCAtomPair, 4, true, work, bf16_buf);
        }
        if (rec == n_recycle - 1) {
            run_downcast(weights_.dm_decoder_downcast, d_Q_rec, d_A_rec, d_S_rec, d_A_rec,
                         B, I, L, cache.d_csr_offsets, cache.d_csr_indices, work, bf16_buf);
        }

        // 9d. Coordinate update & EDM output scaling
        {
            float* q_norm = work;
            float* r_upd = q_norm + ((static_cast<size_t>(BL) * kCAtom + 63) & ~size_t(63));
            launch_rmsnorm(d_Q_rec, weights_.dm_to_r_update_ln, q_norm, BL, kCAtom, stream_);
            linear_gemm(cublas_, stream_, q_norm, weights_.dm_to_r_update_lin, r_upd, BL, cfg_.exact_fp32, bf16_buf);
            size_t tot = static_cast<size_t>(BL) * 3;
            scale_positions_out_kernel<<<static_cast<int>((tot + tb - 1) / tb), tb, 0, stream_>>>(
                r_upd, d_X_noisy, d_t_scalar, cache.d_is_fixed_atom, d_X_out, B, L);
        }

        if (rec < n_recycle - 1) {
            size_t tot_ca = static_cast<size_t>(BI) * 3;
            gather_ca_coords_kernel<<<static_cast<int>((tot_ca + tb - 1) / tb), tb, 0, stream_>>>(
                d_X_out, cache.d_ca_idx, d_X_self_ca, B, L, I);
        } else {
            linear_gemm(cublas_, stream_, d_A_rec, weights_.dm_seq_head, d_seq_logits, BI, cfg_.exact_fp32, bf16_buf);
            decode_sequence_head_kernel<<<static_cast<int>((BI + tb - 1) / tb), tb, 0, stream_>>>(
                d_seq_logits, weights_.dm_seq_valid_mask, d_seq_indices, B, I);
        }
    }
}

void Rfd3Engine::execute_diffusion_module_device(const Rfd3InitCache& cache,
                                                 const float* d_X_noisy,
                                                 const float* d_t_scalar,
                                                 float* d_X_out,
                                                 float* d_seq_logits,
                                                 int32_t* d_seq_indices,
                                                 int B,
                                                 int n_recycle,
                                                 bool allow_graph) {
    size_t scratch_base = scratch_arena_.used();
    size_t step_need = estimate_step_scratch_bytes(B, cache.I, cache.L);
    scratch_arena_.reserve(scratch_base + step_need);

    bool use_graph = cfg_.use_cuda_graphs && allow_graph;
    if (!use_graph) {
        record_diffusion_body(cache, d_X_noisy, d_t_scalar, d_X_out, d_seq_logits, d_seq_indices,
                              B, n_recycle, scratch_base);
        return;
    }

    GraphKey key;
    key.k0 = (static_cast<uint64_t>(cache.L) << 32) | static_cast<uint64_t>(cache.I);
    key.k1 = (static_cast<uint64_t>(B) << 32) | static_cast<uint64_t>(n_recycle);
    key.k2 = reinterpret_cast<uint64_t>(d_X_noisy) ^ (reinterpret_cast<uint64_t>(d_X_out) << 1);
    key.k3 = reinterpret_cast<uint64_t>(cache.d_S_I) ^ (cfg_.exact_fp32 ? 1ULL : 0ULL);
    key.k4 = scratch_base;
    key.k5 = (scratch_arena_.mapping_epoch() << 32) ^ cond_arena_.mapping_epoch();

    cudaGraphExec_t exec = graph_pool_.get(key);
    if (!exec) {
        // Warmup once eagerly before capture so cuBLAS heuristics initialize outside capture
        record_diffusion_body(cache, d_X_noisy, d_t_scalar, d_X_out, d_seq_logits, d_seq_indices,
                              B, n_recycle, scratch_base);
        RFD3_CUDA_CHECK(cudaStreamSynchronize(stream_));

        cudaGraph_t graph = nullptr;
        RFD3_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
        try {
            record_diffusion_body(cache, d_X_noisy, d_t_scalar, d_X_out, d_seq_logits, d_seq_indices,
                                  B, n_recycle, scratch_base);
        } catch (...) {
            cudaStreamEndCapture(stream_, &graph);
            if (graph) cudaGraphDestroy(graph);
            throw;
        }
        RFD3_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
        RFD3_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        graph_pool_.put(key, graph, exec);
        // Output is already computed by the warmup pass!
        return;
    }
    RFD3_CUDA_CHECK(cudaGraphLaunch(exec, stream_));
}

// ============================================================================
// Public Single-Step Entrypoint (for exact FP32 oracle verification)
// ============================================================================
Rfd3StepOutputsHost Rfd3Engine::run_single_step(const float* h_X_noisy,
                                                int B,
                                                float t,
                                                int n_recycle,
                                                bool use_ref_cache) {
    const Rfd3InitCache& cache = use_ref_cache ? ref_cache_ : main_cache_;
    if (use_ref_cache ? !has_ref_cache_ : !has_main_cache_) {
        throw std::runtime_error("Rfd3Engine::run_single_step called before prepare_design");
    }

    const size_t bl = static_cast<size_t>(B) * cache.L;
    const size_t bi = static_cast<size_t>(B) * cache.I;
    if (bl > step_io_cap_bl_) {
        graph_pool_.clear();
        if (d_step_x_in_) cudaFree(d_step_x_in_);
        if (d_step_x_out_) cudaFree(d_step_x_out_);
        RFD3_CUDA_CHECK(cudaMalloc(&d_step_x_in_, bl * 3 * sizeof(float)));
        RFD3_CUDA_CHECK(cudaMalloc(&d_step_x_out_, bl * 3 * sizeof(float)));
        step_io_cap_bl_ = bl;
    }
    if (bi > step_io_cap_bi_) {
        graph_pool_.clear();
        if (d_step_seq_logits_) cudaFree(d_step_seq_logits_);
        if (d_step_seq_idx_) cudaFree(d_step_seq_idx_);
        RFD3_CUDA_CHECK(cudaMalloc(&d_step_seq_logits_, bi * kRestypeDim * sizeof(float)));
        RFD3_CUDA_CHECK(cudaMalloc(&d_step_seq_idx_, bi * sizeof(int32_t)));
        step_io_cap_bi_ = bi;
    }

    scratch_arena_.reset();
    RFD3_CUDA_CHECK(cudaMemcpyAsync(d_step_x_in_, h_X_noisy, bl * 3 * sizeof(float), cudaMemcpyHostToDevice, stream_));
    RFD3_CUDA_CHECK(cudaMemcpyAsync(d_t_scalar_, &t, sizeof(float), cudaMemcpyHostToDevice, stream_));

    execute_diffusion_module_device(cache, d_step_x_in_, d_t_scalar_, d_step_x_out_,
                                    d_step_seq_logits_, d_step_seq_idx_, B, n_recycle, cfg_.use_cuda_graphs);

    Rfd3StepOutputsHost out;
    out.X_L.resize(bl * 3);
    out.sequence_logits.resize(bi * kRestypeDim);
    out.sequence_indices.resize(bi);
    RFD3_CUDA_CHECK(cudaMemcpyAsync(out.X_L.data(), d_step_x_out_, out.X_L.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    RFD3_CUDA_CHECK(cudaMemcpyAsync(out.sequence_logits.data(), d_step_seq_logits_, out.sequence_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    RFD3_CUDA_CHECK(cudaMemcpyAsync(out.sequence_indices.data(), d_step_seq_idx_, out.sequence_indices.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    RFD3_CUDA_CHECK(cudaStreamSynchronize(stream_));
    return out;
}

// ============================================================================
// Full EDM Sampler Rollout (AF3 solver + optional CFG + optional Symmetry)
// ============================================================================
Rfd3DesignResult Rfd3Engine::run_design(const Rfd3Features& feat,
                                        const Rfd3SamplerConfig& scfg,
                                        const float* h_init_unit_noise,
                                        const float* h_step_unit_noise,
                                        const std::vector<float>* custom_schedule) {
    auto t0 = std::chrono::steady_clock::now();

    const int B = std::max(1, scfg.n_designs);
    const bool use_cfg = scfg.use_cfg && (std::fabs(scfg.cfg_scale - 1.0f) > 1e-6f);
    prepare_design(feat, use_cfg, nullptr);

    const int I = main_cache_.I;
    const int L = main_cache_.L;
    const size_t bl = static_cast<size_t>(B) * L;
    const size_t bi = static_cast<size_t>(B) * I;
    const int L_ref = use_cfg ? ref_cache_.L : L;
    const int I_ref = use_cfg ? ref_cache_.I : I;
    const size_t bl_ref = static_cast<size_t>(B) * L_ref;
    const size_t bi_ref = static_cast<size_t>(B) * I_ref;

    std::vector<float> schedule = custom_schedule ? *custom_schedule : build_af3_noise_schedule(scfg);
    const int n_steps = static_cast<int>(schedule.size()) - 1;

    // Reserve rollout buffers at the base of scratch_arena_ so step graph capture uses a fixed offset above them!
    scratch_arena_.reset();
    size_t rollout_base_need =
        (bl * 3 * 5 + bi * kRestypeDim + bl_ref * 3 * 2 + bi_ref * kRestypeDim) * sizeof(float) +
        (bi + bi_ref) * sizeof(int32_t) + (4ULL << 20);
    size_t step_need = std::max(
        estimate_step_scratch_bytes(B, I, L),
        use_cfg ? estimate_step_scratch_bytes(B, I_ref, L_ref) : size_t(0));
    scratch_arena_.reserve(rollout_base_need + step_need);

    float* d_x_cur = scratch_arena_.alloc<float>(bl * 3);
    float* d_x_noisy = scratch_arena_.alloc<float>(bl * 3);
    float* d_x_den = scratch_arena_.alloc<float>(bl * 3);
    float* d_x_sym_tmp = scratch_arena_.alloc<float>(bl * 3);
    float* d_unit_eps = h_step_unit_noise ? scratch_arena_.alloc<float>(bl * 3) : nullptr;
    float* d_seq_logits = scratch_arena_.alloc<float>(bi * kRestypeDim);
    int32_t* d_seq_idx = scratch_arena_.alloc<int32_t>(bi);

    float* d_x_noisy_ref = use_cfg ? scratch_arena_.alloc<float>(bl_ref * 3) : nullptr;
    float* d_x_den_ref = use_cfg ? scratch_arena_.alloc<float>(bl_ref * 3) : nullptr;
    float* d_seq_logits_ref = use_cfg ? scratch_arena_.alloc<float>(bi_ref * kRestypeDim) : nullptr;
    int32_t* d_seq_idx_ref = use_cfg ? scratch_arena_.alloc<int32_t>(bi_ref) : nullptr;

    int tb = 256;
    const size_t bl3 = bl * 3;

    // Initialize X_L = base_coords + c0 * N(0, 1) * (~is_fixed)
    if (h_init_unit_noise != nullptr) {
        // Use host-provided unit noise for exact oracle parity
        float* d_init_eps = d_x_noisy;
        RFD3_CUDA_CHECK(cudaMemcpyAsync(d_init_eps, h_init_unit_noise, bl3 * sizeof(float), cudaMemcpyHostToDevice, stream_));
        copy_bcast_batch_kernel<<<static_cast<int>((bl3 + tb - 1) / tb), tb, 0, stream_>>>(
            main_cache_.d_coord_to_be_noised, d_x_cur, B, static_cast<size_t>(L) * 3);
        rfd3_add_given_noise_kernel<<<static_cast<int>((bl3 + tb - 1) / tb), tb, 0, stream_>>>(
            d_x_cur, d_init_eps, main_cache_.d_is_fixed_atom, d_x_cur, B, L, schedule[0]);
    } else {
        size_t n4 = (bl3 + 3) / 4;
        rfd3_init_x_kernel<<<static_cast<int>((n4 + tb - 1) / tb), tb, 0, stream_>>>(
            main_cache_.d_coord_to_be_noised, main_cache_.d_is_fixed_atom, d_x_cur, B, L, schedule[0], scfg.seed);
    }

    const bool do_sym = scfg.use_symmetry && main_cache_.has_symmetry;
    const int sym_stop_step = static_cast<int>(std::floor(n_steps * scfg.sym_step_frac));

    if (do_sym) {
        apply_symmetry_com_and_transform_kernel<<<B, 256, 0, stream_>>>(
            d_x_cur, d_x_sym_tmp, main_cache_.d_asu_src_atom, main_cache_.d_sym_transform_id,
            main_cache_.d_sym_R, main_cache_.d_sym_t, B, L,
            (scfg.partial_diffusion || main_cache_.held_motif) ? 0 : 1);
    }

    // EDM denoising loop
    for (int step = 0; step < n_steps; ++step) {
        float c_tm1 = schedule[step];
        float c_t = schedule[step + 1];
        float gamma = (c_t > scfg.gamma_min) ? scfg.gamma_0 : 0.0f;
        float t_hat = c_tm1 * (gamma + 1.0f);
        float d_t = c_t - t_hat;
        float sigma_eps = scfg.noise_scale * std::sqrt(std::max(0.0f, t_hat * t_hat - c_tm1 * c_tm1));

        if (h_step_unit_noise != nullptr) {
            RFD3_CUDA_CHECK(cudaMemcpyAsync(
                d_unit_eps, h_step_unit_noise + static_cast<size_t>(step) * bl3,
                bl3 * sizeof(float), cudaMemcpyHostToDevice, stream_));
            rfd3_add_given_noise_kernel<<<static_cast<int>((bl3 + tb - 1) / tb), tb, 0, stream_>>>(
                d_x_cur, d_unit_eps, main_cache_.d_is_fixed_atom, d_x_noisy, B, L, sigma_eps);
        } else {
            size_t n4 = (bl3 + 3) / 4;
            rfd3_add_step_noise_kernel<<<static_cast<int>((n4 + tb - 1) / tb), tb, 0, stream_>>>(
                d_x_cur, main_cache_.d_is_fixed_atom, d_x_noisy, B, L, sigma_eps, scfg.seed, static_cast<uint32_t>(step + 1));
        }

        if (do_sym && step < sym_stop_step) {
            apply_symmetry_com_and_transform_kernel<<<B, 256, 0, stream_>>>(
                d_x_noisy, d_x_sym_tmp, main_cache_.d_asu_src_atom, main_cache_.d_sym_transform_id,
                main_cache_.d_sym_R, main_cache_.d_sym_t, B, L,
                (scfg.partial_diffusion || main_cache_.held_motif) ? 0 : 1);
        }

        RFD3_CUDA_CHECK(cudaMemcpyAsync(d_t_scalar_, &t_hat, sizeof(float), cudaMemcpyHostToDevice, stream_));
        execute_diffusion_module_device(main_cache_, d_x_noisy, d_t_scalar_, d_x_den,
                                        d_seq_logits, d_seq_idx, B, scfg.n_recycle, cfg_.use_cuda_graphs);

        bool apply_cfg_step = use_cfg && (scfg.cfg_t_max < 0.0f || c_t > scfg.cfg_t_max);
        if (apply_cfg_step) {
            size_t bl_ref3 = bl_ref * 3;
            strip_coords_kernel<<<static_cast<int>((bl_ref3 + tb - 1) / tb), tb, 0, stream_>>>(
                d_x_noisy, d_x_noisy_ref, B, L, L_ref);
            execute_diffusion_module_device(ref_cache_, d_x_noisy_ref, d_t_scalar_, d_x_den_ref,
                                            d_seq_logits_ref, d_seq_idx_ref, B, scfg.n_recycle, cfg_.use_cuda_graphs);
        }

        rfd3_edm_update_kernel<<<static_cast<int>((bl3 + tb - 1) / tb), tb, 0, stream_>>>(
            d_x_noisy, d_x_den, apply_cfg_step ? d_x_den_ref : nullptr, d_x_cur,
            B, L, L_ref, t_hat, d_t, scfg.step_scale, scfg.cfg_scale);

        if (do_sym && step < sym_stop_step) {
            apply_symmetry_com_and_transform_kernel<<<B, 256, 0, stream_>>>(
                d_x_cur, d_x_sym_tmp, main_cache_.d_asu_src_atom, main_cache_.d_sym_transform_id,
                main_cache_.d_sym_R, main_cache_.d_sym_t, B, L,
                (scfg.partial_diffusion || main_cache_.held_motif) ? 0 : 1);
        }
    }

    Rfd3DesignResult res;
    res.n_designs = B;
    res.I = I;
    res.L = L;
    res.X_L.resize(bl3);
    res.sequence_logits.resize(bi * kRestypeDim);
    res.sequence_indices.resize(bi);
    RFD3_CUDA_CHECK(cudaMemcpyAsync(res.X_L.data(), d_x_cur, bl3 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    RFD3_CUDA_CHECK(cudaMemcpyAsync(res.sequence_logits.data(), d_seq_logits, res.sequence_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    RFD3_CUDA_CHECK(cudaMemcpyAsync(res.sequence_indices.data(), d_seq_idx, res.sequence_indices.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    RFD3_CUDA_CHECK(cudaStreamSynchronize(stream_));

    res.sequences.reserve(B);
    res.pdbs.reserve(B);
    res.cifs.reserve(B);
    res.metrics.reserve(B);
    for (int b = 0; b < B; ++b) {
        const float* xb = res.X_L.data() + static_cast<size_t>(b) * L * 3;
        const float* lb = res.sequence_logits.data() + static_cast<size_t>(b) * I * kRestypeDim;
        const int32_t* sb = res.sequence_indices.data() + static_cast<size_t>(b) * I;
        res.sequences.push_back(decode_sequence_string(feat, sb));
        res.pdbs.push_back(format_pdb(feat, xb, sb));
        res.cifs.push_back(format_mmcif(feat, xb, sb, "rfd3_design_" + std::to_string(b)));
        res.metrics.push_back(compute_design_metrics(b, feat, xb, lb));
    }

    auto t1 = std::chrono::steady_clock::now();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

}  // namespace rfd3
}  // namespace vprot
