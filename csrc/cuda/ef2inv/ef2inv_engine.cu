#include "ef2inv_engine.cuh"
#include "ef2inv_losses.cuh"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#include "cudw_reader.hpp"

// Reuse colabfold-cuda/grad differentiable core, PLM tower, and ESMFold2 trunk READ-ONLY.
#include "ef2trunk.cuh"
#include "plm.cuh"

namespace vprot::ef2inv {

namespace {

inline void ck_cuda(cudaError_t err, const char* expr) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error in ") + expr + ": " + cudaGetErrorString(err));
    }
}

struct TrunkBundle {
    grad::ef2::Shim shim;
    grad::ef2::InputsEmbedder inputs;
    grad::ef2::ZInit zinit;
    grad::ef2::Trunk trunk;
    grad::ef2::Distogram disto;
    grad::Params params;

    // Pre-cast BF16 caches (allocated only in --fast mode; owned here for cleanup).
    std::vector<void*> bf16_bufs;

    ~TrunkBundle() {
        for (void* p : bf16_bufs) {
            if (p) cudaFree(p);
        }
        for (auto* p : params.all) {
            if (p->w) cudaFree(p->w);
            if (p->g) cudaFree(p->g);
            p->w = nullptr;
            p->g = nullptr;
        }
    }
};

// Host BF16 -> FP32 conversion for BF16-stored CUDW slabs (e.g. ESMC-6B).
inline void bf16_bytes_to_f32(const uint8_t* src, float* dst, size_t n) {
    const uint16_t* u16 = reinterpret_cast<const uint16_t*>(src);
    for (size_t i = 0; i < n; ++i) {
        uint32_t u32 = static_cast<uint32_t>(u16[i]) << 16;
        std::memcpy(&dst[i], &u32, 4);
    }
}

struct CudwLoaded {
    vprot::CudwManifest manifest;
    std::vector<uint8_t> slab;
    std::unordered_map<std::string, size_t> index;

    static CudwLoaded load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open CUDW file: " + path);
        CudwLoaded out;
        out.manifest = vprot::parse_cudw_stream(f, path);
        out.slab.resize(out.manifest.slab_bytes);
        vprot::read_cudw_slab_into(f, out.manifest, out.slab.data(), path);
        for (size_t i = 0; i < out.manifest.tensors.size(); ++i) {
            out.index[out.manifest.tensors[i].name] = i;
        }
        return out;
    }

    bool has(const std::string& name) const {
        return index.find(name) != index.end();
    }

    const vprot::CudwTensorMeta& meta(const std::string& name) const {
        auto it = index.find(name);
        if (it == index.end()) throw std::runtime_error("Missing tensor in CUDW: " + name);
        return manifest.tensors[it->second];
    }

    void upload_param_frozen(const std::string& name, grad::Param& p, size_t expected_len, grad::Params& ps) const {
        const auto& m = meta(name);
        if (static_cast<size_t>(m.numel()) != expected_len) {
            throw std::runtime_error("Shape mismatch for " + name + ": got " +
                                     std::to_string(m.numel()) + ", expected " + std::to_string(expected_len));
        }
        grad::allocParamFrozen(p, name, expected_len);
        ps.add(p);
        const uint8_t* ptr = slab.data() + m.offset;
        if (m.dtype == 0) {
            ck_cuda(cudaMemcpy(p.w, ptr, expected_len * sizeof(float), cudaMemcpyHostToDevice), "upload f32 param");
        } else if (m.dtype == 1) {
            std::vector<float> tmp(expected_len);
            bf16_bytes_to_f32(ptr, tmp.data(), expected_len);
            ck_cuda(cudaMemcpy(p.w, tmp.data(), expected_len * sizeof(float), cudaMemcpyHostToDevice), "upload bf16->f32 param");
        } else {
            throw std::runtime_error("Unsupported CUDW dtype " + std::to_string(m.dtype) + " for " + name);
        }
    }
};

// Pre-cast frozen Linear & TriMul weights to BF16 once on load in --fast mode.
inline void precache_linear_bf16(grad::Linear& l, std::vector<void*>& bufs) {
    if (!l.w.w || l.K <= 0 || l.N <= 0) return;
    size_t n = static_cast<size_t>(l.K) * l.N;
    __nv_bfloat16* wbf = nullptr;
    ck_cuda(cudaMalloc(&wbf, n * sizeof(__nv_bfloat16)), "malloc wbf");
    grad::toBf(l.w.w, wbf, n);
    l.wbf = wbf;
    bufs.push_back(wbf);
    if (l.hasBias && l.b.w) {
        __nv_bfloat16* bbf = nullptr;
        ck_cuda(cudaMalloc(&bbf, static_cast<size_t>(l.N) * sizeof(__nv_bfloat16)), "malloc bbf");
        grad::toBf(l.b.w, bbf, l.N);
        l.bbf = bbf;
        bufs.push_back(bbf);
    }
}

inline void precache_trimul_bf16(grad::TriMul& t, std::vector<void*>& bufs) {
    const grad::Linear* roles[3] = {&t.proj, &t.gate, &t.gating};
    int P = 2 * t.I + 2 * t.I + t.C;
    size_t wn = static_cast<size_t>(t.C) * P;
    __nv_bfloat16* W = nullptr;
    ck_cuda(cudaMalloc(&W, wn * sizeof(__nv_bfloat16)), "malloc trimul WpackBf");
    grad::Pack4 pk = grad::pack4(roles, 3);
    grad::packLinK<<<grad::blocks(wn), 256, 0, grad::STREAM>>>(pk, W, nullptr, t.C, false);
    t.WpackBf = W;
    bufs.push_back(W);
    precache_linear_bf16(t.out, bufs);
}

// Reproduces upstream EF2INV-0003 bug (`--compat-drop-rope-grad`) when requested:
// zeroes dq and dk right after sdpaBackward so gradients cannot flow through RoPE / attention scores.
inline void plm_block_backward_compat_drop_rope(
    const grad::plm::Config& c,
    grad::plm::Block& b,
    const grad::plm::BlockSave& s,
    const grad::real* dx2,
    grad::real* dx0,
    size_t R,
    const int* seq,
    const int* pos) {
    grad::Scratch scratch;
    const int C = c.C, F = c.F, F1 = c.swiglu ? 2 * F : F;
    grad::real* dx1 = grad::ARENA.get(R * C);
    ck_cuda(cudaMemcpyAsync(dx1, dx2, R * C * sizeof(grad::real), cudaMemcpyDeviceToDevice, grad::STREAM), "dx1");
    grad::real* du = grad::ARENA.get(R * C);
    ck_cuda(cudaMemcpyAsync(du, dx2, R * C * sizeof(grad::real), cudaMemcpyDeviceToDevice, grad::STREAM), "du");
    grad::scaleK<<<grad::blocks(R * C), 256, 0, grad::STREAM>>>(du, c.residual, R * C);
    {
        grad::real* g = grad::ARENA.get(R * F);
        if (c.swiglu) grad::swigluK<<<grad::blocks(R * F), 256, 0, grad::STREAM>>>(s.h, g, R, F);
        else grad::geluK<<<grad::blocks(R * F), 256, 0, grad::STREAM>>>(g, s.h, R * F);
        grad::real* dg = grad::ARENA.get(R * F);
        b.fc2.backward(g, du, dg, R);
        grad::real* dh = grad::ARENA.get(R * F1);
        if (c.swiglu) grad::swigluBwdK<<<grad::blocks(R * F), 256, 0, grad::STREAM>>>(s.h, dg, dh, R, F);
        else {
            ck_cuda(cudaMemcpyAsync(dh, dg, R * F * sizeof(grad::real), cudaMemcpyDeviceToDevice, grad::STREAM), "dh");
            grad::geluBwdK<<<grad::blocks(R * F), 256, 0, grad::STREAM>>>(dh, s.h, R * F);
        }
        grad::real* dxn2 = grad::ARENA.get(R * C);
        b.fc1.backward(s.xn2, dh, dxn2, R);
        grad::lnBackward(b.ln2, s.l2, dxn2, dx1, R, true);
    }
    ck_cuda(cudaMemcpyAsync(du, dx1, R * C * sizeof(grad::real), cudaMemcpyDeviceToDevice, grad::STREAM), "du2");
    grad::scaleK<<<grad::blocks(R * C), 256, 0, grad::STREAM>>>(du, c.residual, R * C);
    grad::real* dctx = grad::ARENA.get(R * C);
    b.out.backward(s.ctx, du, dctx, R);
    grad::real* dqkv = grad::ARENA.zeros(R * 3 * C);
    grad::real* dq = grad::ARENA.get(R * C);
    grad::real* dk = grad::ARENA.get(R * C);
    grad::sdpaBackward(grad::plm::towerSdpa(c, static_cast<int>(R), seq),
                       s.q, C, s.k, C, s.qkv + 2 * C, 3 * C,
                       dctx, C, dq, C, dk, C, dqkv + 2 * C, 3 * C,
                       false, false, false, s.ctx, C, s.lse);
    // EF2INV-0003: Triton rotary kernel dropped grad_fn on q and k -> dq = dk = 0; only dv propagates.
    grad::real* dxn1 = grad::ARENA.get(R * C);
    b.qkv.backward(s.xn1, dqkv, dxn1, R);
    grad::lnBackward(b.ln1, s.l1, dxn1, dx1, R, true);
    ck_cuda(cudaMemcpyAsync(dx0, dx1, R * C * sizeof(grad::real), cudaMemcpyDeviceToDevice, grad::STREAM), "dx0");
}

// Continuous-embedding ESMC forward: x0 [R, C] = chunks [R, vocab] @ E_embed [vocab, C] -> tower -> lm_head logits [R, vocab]
inline void esmc_continuous_forward(
    grad::plm::Tower& t,
    grad::plm::Run& run,
    const float* d_chunks,    // [R, vocab]
    const int* d_seq,         // [R]
    const int* d_pos,         // [R]
    size_t R,
    float* d_logits) {        // [R, vocab]
    const auto& c = t.cfg;
    run.ensure(c, R);
    // xs[0] = chunks @ E_embed
    grad::mm(d_chunks, t.embed.w, run.xs[0], static_cast<int>(R), c.vocab, c.C);
    for (int l = 0; l < c.layers; ++l) {
        grad::Scratch sc;
        grad::plm::blockForward(c, t.blocks[l], run.xs[l], run.xs[l + 1], R, d_seq, d_pos);
    }
    run.finalSave = grad::lnForward(t.final, run.xs[c.layers], run.out, R);
    // lm_head: dense -> GELU -> LayerNorm -> out
    grad::Scratch sc;
    float* h = grad::ARENA.get(R * c.C);
    float* g = grad::ARENA.get(R * c.C);
    float* gn = grad::ARENA.get(R * c.C);
    t.head.dense.forward(run.out, h, R);
    grad::geluK<<<grad::blocks(R * c.C), 256, 0, grad::STREAM>>>(g, h, R * c.C);
    grad::lnForward(t.head.ln, g, gn, R);
    t.head.out.forward(gn, d_logits, R);
}

// Continuous-embedding ESMC backward: d_logits [R, vocab] -> d_chunks [R, vocab]
inline void esmc_continuous_backward(
    grad::plm::Tower& t,
    grad::plm::Run& run,
    const float* d_logits,    // [R, vocab]
    const int* d_seq,         // [R]
    const int* d_pos,         // [R]
    size_t R,
    bool compat_drop_rope_grad,
    float* d_chunks) {        // [R, vocab]
    const auto& c = t.cfg;
    float* dx = nullptr;
    float* scratchOut = nullptr;
    ck_cuda(cudaMallocAsync(&dx, R * c.C * sizeof(float), grad::STREAM), "malloc dx");
    ck_cuda(cudaMallocAsync(&scratchOut, R * c.C * sizeof(float), grad::STREAM), "malloc scratchOut");

    // 1. lm_head backward -> dout [R, C] -> final_norm backward -> dx [R, C]
    {
        grad::Scratch sc;
        float* h = grad::ARENA.get(R * c.C);
        float* g = grad::ARENA.get(R * c.C);
        float* gn = grad::ARENA.get(R * c.C);
        t.head.dense.forward(run.out, h, R);
        grad::geluK<<<grad::blocks(R * c.C), 256, 0, grad::STREAM>>>(g, h, R * c.C);
        auto ls = grad::lnForward(t.head.ln, g, gn, R);

        float* dgn = grad::ARENA.get(R * c.C);
        t.head.out.backward(gn, d_logits, dgn, R);
        float* dg = grad::ARENA.get(R * c.C);
        grad::lnBackward(t.head.ln, ls, dgn, dg, R, false);
        grad::geluBwdK<<<grad::blocks(R * c.C), 256, 0, grad::STREAM>>>(dg, h, R * c.C);
        float* dout = grad::ARENA.get(R * c.C);
        t.head.dense.backward(run.out, dg, dout, R);

        float* y = grad::ARENA.get(R * c.C);
        auto fs = grad::lnForward(t.final, run.xs[c.layers], y, R);
        grad::lnBackward(t.final, fs, dout, dx, R, false);
    }

    // 2. Rematerialized transformer stack backward (exact RoPE backward by default)
    for (int l = c.layers; l-- > 0;) {
        grad::Scratch sc;
        auto s = grad::plm::blockForward(c, t.blocks[l], run.xs[l], scratchOut, R, d_seq, d_pos);
        if (compat_drop_rope_grad) {
            plm_block_backward_compat_drop_rope(c, t.blocks[l], s, dx, dx, R, d_seq, d_pos);
        } else {
            grad::plm::blockBackward(c, t.blocks[l], s, dx, dx, R, d_seq, d_pos);
        }
    }

    // 3. Embedding matmul backward: d_chunks [R, vocab] = dx [R, C] @ E_embed^T [C, vocab]
    grad::mmBT(dx, t.embed.w, d_chunks, static_cast<int>(R), c.vocab, c.C, 0.0f);

    ck_cuda(cudaFreeAsync(dx, grad::STREAM), "free dx");
    ck_cuda(cudaFreeAsync(scratchOut, grad::STREAM), "free scratchOut");
}

}  // namespace

struct Ef2InvEngine::Impl {
    Ef2InvModelInfo info;
    grad::plm::Tower esmc;
    grad::plm::Run esmc_struct_run;
    grad::plm::Run esmc_plm_run;
    std::vector<std::unique_ptr<TrunkBundle>> trunks;

    float* d_bin_dist = nullptr;
    std::vector<float> h_bin_dist;
    bool loaded = false;

    ~Impl() {
        if (d_bin_dist) cudaFree(d_bin_dist);
        for (float* p : esmc_struct_run.xs) if (p) cudaFree(p);
        if (esmc_struct_run.out) cudaFree(esmc_struct_run.out);
        for (float* p : esmc_plm_run.xs) if (p) cudaFree(p);
        if (esmc_plm_run.out) cudaFree(esmc_plm_run.out);
        for (auto* p : esmc.params.all) {
            if (p->w) cudaFree(p->w);
            if (p->g) cudaFree(p->g);
            p->w = nullptr;
            p->g = nullptr;
        }
    }

    void load_trunk(const std::string& path, bool fast_mode) {
        auto cw = CudwLoaded::load(path);
        auto tb = std::make_unique<TrunkBundle>();

        int P = static_cast<int>(cw.meta("distogram/weights").shape[0]);
        int B = static_cast<int>(cw.meta("distogram/weights").shape[1]);
        int Si = static_cast<int>(cw.meta("featuriser/zInit1").shape[0]);
        int Cm = static_cast<int>(cw.meta("lm/norm/scale").shape[0]);
        int S = static_cast<int>(cw.meta("lm/combine").shape[0]);
        int Ca = static_cast<int>(cw.meta("atom/norm/scale").shape[0]);
        int Ct = static_cast<int>(cw.meta("atom/toToken").shape[1]);
        int atom_hidden = static_cast<int>(cw.meta("atom/blocks/0/ffnDown").shape[0]);
        int n_atom_blocks = 0;
        while (cw.has("atom/blocks/" + std::to_string(n_atom_blocks) + "/qkv")) ++n_atom_blocks;
        int n_blocks = 0;
        while (cw.has("blocks/" + std::to_string(n_blocks) + "/pairTransition/transition1")) ++n_blocks;
        int pf = static_cast<int>(cw.meta("blocks/0/pairTransition/transition2").shape[0]) / P;

        auto loader = [&](const std::string& nm, grad::Param& p, size_t len) {
            cw.upload_param_frozen(nm, p, len, tb->params);
        };

        grad::ef2::forEachParam(tb->shim, Cm, P, S, loader);
        grad::ef2::forEachParam(tb->inputs, 389, Ca, atom_hidden, n_atom_blocks, Ct, FT_NUM_RES_TYPES, 64, loader);
        grad::ef2::forEachParam(tb->zinit, Si, P, loader);
        grad::ef2::forEachParam(tb->trunk, P, pf, n_blocks, 0, 0, false, loader);
        grad::ef2::forEachParam(tb->disto, P, B, loader);

        // Critical Biohub TriMul layout: blocked [a | b] (`interleaved=false`) and incoming `bkid,bkjd->bijd` (`swapAB=true`).
        for (auto& blk : tb->trunk.blocks) {
            blk.triOut.interleaved = false;
            blk.triOut.swapAB = false;
            blk.triIn.interleaved = false;
            blk.triIn.swapAB = true;
            if (fast_mode) {
                precache_trimul_bf16(blk.triOut, tb->bf16_bufs);
                precache_trimul_bf16(blk.triIn, tb->bf16_bufs);
                precache_linear_bf16(blk.pairTrans.t1, tb->bf16_bufs);
                precache_linear_bf16(blk.pairTrans.t2, tb->bf16_bufs);
            }
        }
        ck_cuda(cudaStreamSynchronize(grad::STREAM), "sync trunk bf16 cache");

        if (trunks.empty()) {
            info.trunk_blocks = n_blocks;
            info.pair_dim = P;
            info.pair_factor = pf;
            info.atom_blocks = n_atom_blocks;
            info.atom_dim = Ca;
            info.atom_hidden = atom_hidden;
            info.single_inputs = Si;
            info.distogram_bins = B;
            info.shim_states = S;
        }
        trunks.push_back(std::move(tb));
    }

    // Compute structural losses + d_distogram [T, T, B] on GPU (zero atomics).
    Ef2InvStepLosses compute_struct_losses_and_grad(
        const float* d_dgram,
        int L_t, int L_b, int B,
        const std::vector<int>& hotspot_idx,
        const Ef2InvLossWeights& lw,
        float* d_dgram_grad,
        bool compute_grad) {
        int T = L_t + L_b;
        size_t TT = static_cast<size_t>(T) * T;
        size_t TTB = TT * B;
        if (compute_grad) {
            ck_cuda(cudaMemsetAsync(d_dgram_grad, 0, TTB * sizeof(float), grad::STREAM), "zero d_dgram");
        }

        grad::Scratch sc;
        std::vector<uint8_t> h_binder(T, 0), h_target(T, 0), h_epi(T, 0);
        for (int i = 0; i < L_t; ++i) h_target[i] = 1;
        for (int i = L_t; i < T; ++i) h_binder[i] = 1;
        for (int hi : hotspot_idx) {
            if (hi >= 0 && hi < L_t) h_epi[hi] = 1;
        }

        uint8_t* d_binder = reinterpret_cast<uint8_t*>(grad::ARENA.get((T + 3) / 4));
        uint8_t* d_target = reinterpret_cast<uint8_t*>(grad::ARENA.get((T + 3) / 4));
        uint8_t* d_epi = reinterpret_cast<uint8_t*>(grad::ARENA.get((T + 3) / 4));
        ck_cuda(cudaMemcpyAsync(d_binder, h_binder.data(), T, cudaMemcpyHostToDevice, grad::STREAM), "h2d binder");
        ck_cuda(cudaMemcpyAsync(d_target, h_target.data(), T, cudaMemcpyHostToDevice, grad::STREAM), "h2d target");
        ck_cuda(cudaMemcpyAsync(d_epi, h_epi.data(), T, cudaMemcpyHostToDevice, grad::STREAM), "h2d epi");

        float* d_metric = grad::ARENA.get(TT);
        float* d_row_vals = grad::ARENA.get(T);
        float* d_pair_w = grad::ARENA.get(TT);

        auto run_contact = [&](const uint8_t* row_mask, const uint8_t* col_mask,
                               int k, int min_sep, float cutoff, float weight,
                               const std::vector<uint8_t>& h_rmask) -> float {
            ef2_binned_entropy_fwd_k<<<grad::blocks(TT), 256, 0, grad::STREAM>>>(
                d_dgram, d_bin_dist, d_metric, T, B, cutoff);
            ef2_contact_mink_weights_k<<<grad::blocks(T), 256, 0, grad::STREAM>>>(
                d_metric, row_mask, col_mask, d_row_vals, d_pair_w, T, k, min_sep, weight);
            if (compute_grad && weight != 0.0f) {
                ef2_binned_entropy_bwd_k<<<grad::blocks(TT), 256, 0, grad::STREAM>>>(
                    d_dgram, d_bin_dist, d_pair_w, d_dgram_grad, T, B, cutoff);
            }
            auto rv = grad::host(d_row_vals, T);
            double sum = 0.0;
            int cnt = 0;
            for (int i = 0; i < T; ++i) {
                if (h_rmask[i]) { sum += rv[i]; ++cnt; }
            }
            return static_cast<float>(sum / (static_cast<double>(cnt) + 1e-8));
        };

        Ef2InvStepLosses res{};
        // 1. intra_contact: k=2, min_sep=9, cutoff=14.0, binder x binder
        res.intra_contact = run_contact(d_binder, d_binder, 2, 9, 14.0f, lw.intra_contact, h_binder);
        // 2. inter_contact: k=1, min_sep=0, cutoff=22.0, target rows x binder cols
        res.inter_contact = run_contact(d_target, d_binder, 1, 0, 22.0f, lw.inter_contact, h_target);

        // 3. globularity loss (Algorithm 13)
        {
            size_t bb = static_cast<size_t>(L_b) * L_b;
            float* d_esq = grad::ARENA.get(bb);
            ef2_glob_pair_sq_k<<<grad::blocks(bb), 256, 0, grad::STREAM>>>(
                d_dgram, d_bin_dist, d_esq, T, L_t, L_b, B);
            auto h_esq = grad::host(d_esq, bb);
            double sum_sq = 0.0;
            for (size_t i = 0; i < bb; ++i) sum_sq += h_esq[i];
            double rg = std::sqrt(sum_sq / (static_cast<double>(L_b) * L_b));
            double rg_th = 2.38 * std::pow(static_cast<double>(L_b), 0.365);
            double diff = rg - rg_th;
            double elu_val = (diff >= 0.0) ? diff : (std::exp(diff) - 1.0);
            res.glob = static_cast<float>(elu_val);
            if (compute_grad && lw.glob != 0.0f) {
                double d_elu = (diff >= 0.0) ? 1.0 : std::exp(diff);
                double d_rg = lw.glob * d_elu;
                double d_esq_scale = d_rg / (2.0 * rg * static_cast<double>(L_b) * L_b);
                ef2_glob_bwd_k<<<grad::blocks(bb), 256, 0, grad::STREAM>>>(
                    d_dgram, d_bin_dist, d_dgram_grad, T, L_t, L_b, B, static_cast<float>(d_esq_scale));
            }
        }

        // 4. epitope loss (optional hotspots)
        if (!hotspot_idx.empty()) {
            ef2_epitope_measure_fwd_k<<<grad::blocks(TT), 256, 0, grad::STREAM>>>(
                d_dgram, d_bin_dist, d_metric, T, B, lw.epitope_contact_distance);
            ef2_contact_mink_weights_k<<<grad::blocks(T), 256, 0, grad::STREAM>>>(
                d_metric, d_epi, d_binder, d_row_vals, d_pair_w, T, 5, 0, lw.epitope);
            if (compute_grad && lw.epitope != 0.0f) {
                ef2_epitope_measure_bwd_k<<<grad::blocks(TT), 256, 0, grad::STREAM>>>(
                    d_dgram, d_bin_dist, d_pair_w, d_dgram_grad, T, B, lw.epitope_contact_distance);
            }
            auto rv = grad::host(d_row_vals, T);
            double sum = 0.0;
            int cnt = 0;
            for (int i = 0; i < T; ++i) {
                if (h_epi[i]) { sum += rv[i]; ++cnt; }
            }
            res.epitope = static_cast<float>(sum / (static_cast<double>(cnt) + 1e-8));
        }

        res.struct_total = lw.intra_contact * res.intra_contact +
                           lw.inter_contact * res.inter_contact +
                           lw.glob * res.glob +
                           (!hotspot_idx.empty() ? lw.epitope * res.epitope : 0.0f);
        return res;
    }

    // Structure branch forward (+ optional backward -> d_logits_struct [L_b * 20]).
    // Also returns distogram [T * T * B] if dgram_out != nullptr.
    Ef2InvStepLosses run_struct_branch(
        int replicate_idx,
        const ComplexHostFeatures& feat,
        const std::vector<float>& logits,
        float temperature,
        const std::vector<int>& hotspot_idx,
        int num_loops,
        float lm_dropout,
        uint64_t drop_seed,
        const Ef2InvLossWeights& lw,
        std::vector<float>* d_logits_out,
        std::vector<float>* dgram_out,
        bool compute_grad) {
        TrunkBundle& tb = *trunks[replicate_idx % static_cast<int>(trunks.size())];
        const int T = feat.T, L_t = feat.L_target, L_b = feat.L_binder;
        const int P = info.pair_dim, B = info.distogram_bins, Si = info.single_inputs;
        const int loops = num_loops + 1;
        const size_t TT = static_cast<size_t>(T) * T;
        const size_t TTP = TT * P;

        grad::ARENA.reset();

        // Upload per-step discrete inputs & logits
        float* d_logits = grad::ARENA.get(static_cast<size_t>(L_b) * 20);
        float* d_probs = grad::ARENA.get(static_cast<size_t>(L_b) * 20);
        ck_cuda(cudaMemcpyAsync(d_logits, logits.data(), static_cast<size_t>(L_b) * 20 * sizeof(float),
                                cudaMemcpyHostToDevice, grad::STREAM), "h2d logits");
        float inv_T = 1.0f / temperature;
        ef2_softmax_temp_fwd_k<<<grad::blocks(L_b), 256, 0, grad::STREAM>>>(d_logits, d_probs, L_b, inv_T);

        // 1. ESMC discrete forward -> hidden states [S] -> LanguageModelShim -> lmZ [T, T, P]
        int* d_lm_ids = reinterpret_cast<int*>(grad::ARENA.get(feat.R_lm));
        int* d_lm_seq = reinterpret_cast<int*>(grad::ARENA.get(feat.R_lm));
        int* d_t2r = reinterpret_cast<int*>(grad::ARENA.get(T));
        ck_cuda(cudaMemcpyAsync(d_lm_ids, feat.lm_ids.data(), feat.R_lm * sizeof(int), cudaMemcpyHostToDevice, grad::STREAM), "lm_ids");
        ck_cuda(cudaMemcpyAsync(d_lm_seq, feat.lm_seq_id.data(), feat.R_lm * sizeof(int), cudaMemcpyHostToDevice, grad::STREAM), "lm_seq");
        ck_cuda(cudaMemcpyAsync(d_t2r, feat.token_to_lm_row.data(), T * sizeof(int), cudaMemcpyHostToDevice, grad::STREAM), "t2r");

        grad::plm::towerForward(esmc, esmc_struct_run, d_lm_ids, d_lm_seq, nullptr, feat.R_lm);
        std::vector<const grad::real*> states;
        states.reserve(esmc.cfg.layers + 1);
        for (int l = 0; l < esmc.cfg.layers; ++l) states.push_back(esmc_struct_run.xs[l]);
        states.push_back(esmc_struct_run.out);

        float* d_lmZ = grad::ARENA.get(TTP);
        {
            grad::Scratch sc;
            grad::ef2::shimForward(tb.shim, states, feat.R_lm, d_t2r, T, d_lmZ);
        }
        if (lm_dropout > 0.0f) {
            grad::ef2::dropoutK<<<grad::blocks(TTP), 256, 0, grad::STREAM>>>(
                d_lmZ, d_lmZ, TTP, lm_dropout, drop_seed, 7777ULL, false);
        }

        // 2. InputsEmbedder (forward-only for atom encoding) + splice soft binder aatype
        float* d_sIn = grad::ARENA.zeros(static_cast<size_t>(T) * Si);
        {
            grad::Scratch sc;
            const int A = feat.A;
            float* d_afeat = grad::ARENA.get(static_cast<size_t>(A) * 389);
            float* d_amask = grad::ARENA.get(A);
            int* d_valid = reinterpret_cast<int*>(grad::ARENA.get(A));
            float* d_cosT = grad::ARENA.get(static_cast<size_t>(A) * 16);
            float* d_sinT = grad::ARENA.get(static_cast<size_t>(A) * 16);
            int* d_tstart = reinterpret_cast<int*>(grad::ARENA.get(T + 1));
            int* d_tatoms = reinterpret_cast<int*>(grad::ARENA.get(A));
            float* d_zero_aa = grad::ARENA.zeros(static_cast<size_t>(T) * FT_NUM_RES_TYPES);
            float* d_zero_del = grad::ARENA.zeros(T);

            ck_cuda(cudaMemcpyAsync(d_afeat, feat.atom_feat.data(), static_cast<size_t>(A) * 389 * sizeof(float), cudaMemcpyHostToDevice, grad::STREAM), "afeat");
            ck_cuda(cudaMemcpyAsync(d_amask, feat.atom_mask.data(), A * sizeof(float), cudaMemcpyHostToDevice, grad::STREAM), "amask");
            ck_cuda(cudaMemcpyAsync(d_valid, feat.valid_atoms.data(), feat.valid_atoms.size() * sizeof(int), cudaMemcpyHostToDevice, grad::STREAM), "valid");
            ck_cuda(cudaMemcpyAsync(d_cosT, feat.cosT.data(), static_cast<size_t>(A) * 16 * sizeof(float), cudaMemcpyHostToDevice, grad::STREAM), "cosT");
            ck_cuda(cudaMemcpyAsync(d_sinT, feat.sinT.data(), static_cast<size_t>(A) * 16 * sizeof(float), cudaMemcpyHostToDevice, grad::STREAM), "sinT");
            ck_cuda(cudaMemcpyAsync(d_tstart, feat.tok_start.data(), (T + 1) * sizeof(int), cudaMemcpyHostToDevice, grad::STREAM), "tstart");
            ck_cuda(cudaMemcpyAsync(d_tatoms, feat.tok_atoms.data(), A * sizeof(int), cudaMemcpyHostToDevice, grad::STREAM), "tatoms");

            grad::ef2::InputsBatch ib{};
            ib.L = grad::ef2::AtomLayout{A, static_cast<int>(feat.valid_atoms.size()), d_valid, d_amask, d_cosT, d_sinT};
            ib.feat = d_afeat;
            ib.tokStart = d_tstart;
            ib.tokAtoms = d_tatoms;
            ib.aatype = d_zero_aa;
            ib.profile = nullptr;
            ib.delMean = d_zero_del;
            ib.T = T;
            grad::ef2::inputsForward(tb.inputs, ib, d_sIn);
        }

        // Splice target one-hot + differentiable binder soft probabilities into s_inputs[:, 384:417]
        std::vector<int> h_tgt_aa(L_t);
        for (int i = 0; i < L_t; ++i) {
            int fi = aa_to_ft_idx(feat.lm_ids[1 + i] >= ESM_AA_OFFSET && feat.lm_ids[1 + i] < ESM_AA_OFFSET + 20
                                  ? ESM_AA_20[feat.lm_ids[1 + i] - ESM_AA_OFFSET] : 'A');
            h_tgt_aa[i] = fi >= 0 ? fi : 0;
        }
        int* d_tgt_aa = reinterpret_cast<int*>(grad::ARENA.get(L_t));
        ck_cuda(cudaMemcpyAsync(d_tgt_aa, h_tgt_aa.data(), L_t * sizeof(int), cudaMemcpyHostToDevice, grad::STREAM), "tgt_aa");
        ef2_splice_soft_aatype_k<<<grad::blocks(static_cast<size_t>(T) * FT_NUM_RES_TYPES), 256, 0, grad::STREAM>>>(
            d_tgt_aa, d_probs, d_sIn, L_t, L_b, tb.inputs.Ct, Si);

        // 3. ZInit -> FoldingTrunk -> Distogram
        int* d_ri = reinterpret_cast<int*>(grad::ARENA.get(T));
        int* d_asym = reinterpret_cast<int*>(grad::ARENA.get(T));
        int* d_sym = reinterpret_cast<int*>(grad::ARENA.get(T));
        int* d_ent = reinterpret_cast<int*>(grad::ARENA.get(T));
        int* d_ti = reinterpret_cast<int*>(grad::ARENA.get(T));
        float* d_bonds = grad::ARENA.zeros(TT);
        ck_cuda(cudaMemcpyAsync(d_ri, feat.residue_index.data(), T * sizeof(int), cudaMemcpyHostToDevice, grad::STREAM), "ri");
        ck_cuda(cudaMemcpyAsync(d_asym, feat.asym_id.data(), T * sizeof(int), cudaMemcpyHostToDevice, grad::STREAM), "asym");
        ck_cuda(cudaMemcpyAsync(d_sym, feat.sym_id.data(), T * sizeof(int), cudaMemcpyHostToDevice, grad::STREAM), "sym");
        ck_cuda(cudaMemcpyAsync(d_ent, feat.entity_id.data(), T * sizeof(int), cudaMemcpyHostToDevice, grad::STREAM), "ent");
        ck_cuda(cudaMemcpyAsync(d_ti, feat.token_index.data(), T * sizeof(int), cudaMemcpyHostToDevice, grad::STREAM), "ti");
        grad::ef2::Tokens tok{d_ri, d_asym, d_sym, d_ent, d_ti, d_bonds, T};

        float* d_zi = grad::ARENA.get(TTP);
        grad::ef2::zinitForward(tb.zinit, tok, d_sIn, d_lmZ, d_zi);

        grad::ef2::TrunkRun tr;
        float* d_z = grad::ARENA.get(TTP);
        grad::ef2::trunkForward(tb.trunk, tr, d_zi, nullptr, nullptr, T, loops, 0.0f, 0, d_z);

        float* d_dgram = grad::ARENA.get(TT * B);
        grad::ef2::distogramForward(tb.disto, d_z, T, d_dgram);

        // 4. Losses & d_dgram
        float* d_ddgram = compute_grad ? grad::ARENA.get(TT * B) : nullptr;
        Ef2InvStepLosses losses = compute_struct_losses_and_grad(
            d_dgram, L_t, L_b, B, hotspot_idx, lw, d_ddgram, compute_grad);

        if (dgram_out) {
            *dgram_out = grad::host(d_dgram, TT * B);
            losses.distogram_iptm_proxy = compute_distogram_iptm_proxy_host(
                dgram_out->data(), h_bin_dist, L_t, L_b, B);
        } else {
            auto dg_host = grad::host(d_dgram, TT * B);
            losses.distogram_iptm_proxy = compute_distogram_iptm_proxy_host(
                dg_host.data(), h_bin_dist, L_t, L_b, B);
        }

        // 5. Backward: Distogram -> Trunk -> ZInit -> s_inputs -> binder probs -> logits
        if (compute_grad && d_logits_out) {
            float* d_dz = grad::ARENA.zeros(TTP);
            grad::ef2::distogramBackward(tb.disto, d_z, T, d_ddgram, d_dz);
            float* d_dzi = grad::ARENA.zeros(TTP);
            grad::ef2::trunkBackward(tb.trunk, tr, d_zi, nullptr, d_dz, d_dzi, nullptr, nullptr);
            float* d_dsIn = grad::ARENA.zeros(static_cast<size_t>(T) * Si);
            grad::ef2::zinitBackward(tb.zinit, tok, d_sIn, d_dzi, d_dsIn, nullptr);

            float* d_dprobs = grad::ARENA.get(static_cast<size_t>(L_b) * 20);
            float* d_dlogits = grad::ARENA.get(static_cast<size_t>(L_b) * 20);
            ef2_extract_binder_grad_k<<<grad::blocks(L_b * 20), 256, 0, grad::STREAM>>>(
                d_dsIn, d_dprobs, L_t, L_b, tb.inputs.Ct, Si);
            ef2_softmax_temp_bwd_k<<<grad::blocks(L_b), 256, 0, grad::STREAM>>>(
                d_probs, d_dprobs, d_dlogits, L_b, inv_T);
            *d_logits_out = grad::host(d_dlogits, static_cast<size_t>(L_b) * 20);
        }

        return losses;
    }

    // PLM pseudo-perplexity branch forward (+ optional backward -> d_logits_plm [L_b * 20]).
    float run_plm_branch(
        const std::vector<float>& logits,
        float temperature,
        const std::vector<uint8_t>& pass_masks,  // [n_passes * L_b]
        int L_b,
        int n_passes,
        bool compat_drop_rope_grad,
        std::vector<float>* d_logits_out,
        bool compute_grad,
        bool straight_through = true) {
        int seq_len = L_b + 2;
        size_t R = static_cast<size_t>(n_passes) * seq_len;
        int V = esmc.cfg.vocab;

        int total_masked = 0;
        for (uint8_t m : pass_masks) total_masked += m ? 1 : 0;
        if (total_masked <= 0) {
            if (d_logits_out) d_logits_out->assign(static_cast<size_t>(L_b) * 20, 0.0f);
            return 0.0f;
        }

        grad::ARENA.reset();

        float* d_logits = grad::ARENA.get(static_cast<size_t>(L_b) * 20);
        float* d_probs = grad::ARENA.get(static_cast<size_t>(L_b) * 20);
        ck_cuda(cudaMemcpyAsync(d_logits, logits.data(), static_cast<size_t>(L_b) * 20 * sizeof(float),
                                cudaMemcpyHostToDevice, grad::STREAM), "plm logits");
        float inv_T = 1.0f / temperature;
        ef2_softmax_temp_fwd_k<<<grad::blocks(L_b), 256, 0, grad::STREAM>>>(d_logits, d_probs, L_b, inv_T);

        uint8_t* d_masks = reinterpret_cast<uint8_t*>(grad::ARENA.get((pass_masks.size() + 3) / 4));
        ck_cuda(cudaMemcpyAsync(d_masks, pass_masks.data(), pass_masks.size(), cudaMemcpyHostToDevice, grad::STREAM), "plm masks");

        float* d_target_esm = grad::ARENA.get(static_cast<size_t>(L_b) * 20);
        float* d_chunks = grad::ARENA.get(R * V);
        ef2_build_plm_inputs_k<<<grad::blocks(R * V), 256, 0, grad::STREAM>>>(
            d_probs, d_masks, d_target_esm, d_chunks, L_b, n_passes, V, straight_through);

        // Pack all n_passes as separate chains with per-pass RoPE positions 0..seq_len-1
        std::vector<int> h_seq(R), h_pos(R);
        for (int p = 0; p < n_passes; ++p) {
            for (int k = 0; k < seq_len; ++k) {
                h_seq[p * seq_len + k] = p;
                h_pos[p * seq_len + k] = k;
            }
        }
        int* d_seq = reinterpret_cast<int*>(grad::ARENA.get(R));
        int* d_pos = reinterpret_cast<int*>(grad::ARENA.get(R));
        ck_cuda(cudaMemcpyAsync(d_seq, h_seq.data(), R * sizeof(int), cudaMemcpyHostToDevice, grad::STREAM), "plm seq");
        ck_cuda(cudaMemcpyAsync(d_pos, h_pos.data(), R * sizeof(int), cudaMemcpyHostToDevice, grad::STREAM), "plm pos");

        float* d_lm_logits = grad::ARENA.get(R * V);
        esmc_continuous_forward(esmc, esmc_plm_run, d_chunks, d_seq, d_pos, R, d_lm_logits);

        float* d_nll = grad::ARENA.get(static_cast<size_t>(n_passes) * L_b);
        float* d_dlm_logits = grad::ARENA.get(R * V);
        float* d_dt_pass = grad::ARENA.get(static_cast<size_t>(n_passes) * L_b * 20);
        ef2_plm_nll_fwd_bwd_k<<<grad::blocks(R), 256, 0, grad::STREAM>>>(
            d_lm_logits, d_target_esm, d_masks, d_nll, d_dlm_logits, d_dt_pass, L_b, n_passes, V, total_masked);

        auto h_nll = grad::host(d_nll, static_cast<size_t>(n_passes) * L_b);
        double loss_sum = 0.0;
        for (size_t i = 0; i < h_nll.size(); ++i) {
            if (pass_masks[i]) loss_sum += h_nll[i];
        }
        float plm_loss = static_cast<float>(loss_sum / static_cast<double>(total_masked));

        if (compute_grad && d_logits_out) {
            float* d_dchunks = grad::ARENA.get(R * V);
            esmc_continuous_backward(esmc, esmc_plm_run, d_dlm_logits, d_seq, d_pos, R,
                                     compat_drop_rope_grad, d_dchunks);
            float* d_dprobs = grad::ARENA.get(static_cast<size_t>(L_b) * 20);
            float* d_dlogits = grad::ARENA.get(static_cast<size_t>(L_b) * 20);
            ef2_plm_reduce_binder_grad_k<<<grad::blocks(L_b * 20), 256, 0, grad::STREAM>>>(
                d_dt_pass, d_dchunks, d_masks, d_dprobs, L_b, n_passes, V);
            ef2_softmax_temp_bwd_k<<<grad::blocks(L_b), 256, 0, grad::STREAM>>>(
                d_probs, d_dprobs, d_dlogits, L_b, inv_T);
            *d_logits_out = grad::host(d_dlogits, static_cast<size_t>(L_b) * 20);
        }
        return plm_loss;
    }
};

Ef2InvEngine::Ef2InvEngine() : impl_(std::make_unique<Impl>()) {}
Ef2InvEngine::~Ef2InvEngine() = default;

void Ef2InvEngine::load_weights(const std::string& esmc_cudw,
                                const std::string& ef2_cudw,
                                const std::string& ef2_alt_cudw,
                                bool fast_mode) {
    grad::init();
    if (!grad::ARENA.base && grad::ARENA.chunks.empty()) {
        grad::ARENA.growable();
    }
    // Pre-map one 64 MiB VMM block so vmm_active() is immediately true on ready banner.
    grad::ARENA.mapTo(grad::ARENA.step > 0 ? grad::ARENA.step : (64ULL << 20));

    grad::setBf16(fast_mode);
    grad::setTf32(false);
    grad::setDeterministic(!fast_mode);
    // In --exact FP32 mode, disable flash-attn and use exact cuBLAS pedantic FP32 BMM attention
    // for maximum FP32 parity against PyTorch.
    grad::FLASH = fast_mode;

    impl_->info.fast_mode = fast_mode;

    // 1. Load ESMC tower + lm_head (frozen)
    auto ecw = CudwLoaded::load(esmc_cudw);
    int n_layers = 0;
    while (ecw.has("blocks/" + std::to_string(n_layers) + "/qkv/weights")) ++n_layers;
    int C = static_cast<int>(ecw.meta("final_norm/scale").shape[0]);
    int F = static_cast<int>(ecw.meta("blocks/0/fc2/weights").shape[0]);
    int V = static_cast<int>(ecw.meta("embed/weights").shape[0]);

    impl_->esmc.cfg.C = C;
    impl_->esmc.cfg.H = C / 64;
    impl_->esmc.cfg.D = 64;
    impl_->esmc.cfg.F = F;
    impl_->esmc.cfg.layers = n_layers;
    impl_->esmc.cfg.vocab = V;
    impl_->esmc.cfg.swiglu = true;
    impl_->esmc.cfg.qkNorm = true;
    impl_->esmc.cfg.bias = false;
    impl_->esmc.cfg.finalOffset = false;
    impl_->esmc.cfg.residual = static_cast<float>(1.0 / std::sqrt(static_cast<double>(n_layers) / 36.0));
    impl_->esmc.cfg.embedScale = 1.0f;
    impl_->esmc.cfg.ropeBase = 10000.0;
    impl_->esmc.head.present = ecw.has("head/out/weights");

    grad::plm::forEachParam(impl_->esmc, [&](const std::string& nm, grad::Param& p, size_t len) {
        ecw.upload_param_frozen(nm, p, len, impl_->esmc.params);
    });

    impl_->info.esmc_layers = n_layers;
    impl_->info.esmc_dim = C;
    impl_->info.esmc_heads = C / 64;
    impl_->info.esmc_ffn = F;
    impl_->info.esmc_vocab = V;

    // 2. Load ESMFold2-Experimental trunk(s) (frozen)
    impl_->load_trunk(ef2_cudw, fast_mode);
    if (!ef2_alt_cudw.empty()) {
        impl_->load_trunk(ef2_alt_cudw, fast_mode);
        impl_->info.has_alt_trunk = true;
    }

    // 3. Upload 128-bin distogram midpoints
    impl_->h_bin_dist = make_ef2_bin_midpoints(impl_->info.distogram_bins);
    if (impl_->d_bin_dist) cudaFree(impl_->d_bin_dist);
    ck_cuda(cudaMalloc(&impl_->d_bin_dist, impl_->h_bin_dist.size() * sizeof(float)), "malloc bin_dist");
    ck_cuda(cudaMemcpy(impl_->d_bin_dist, impl_->h_bin_dist.data(),
                       impl_->h_bin_dist.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d bin_dist");

    impl_->loaded = true;
}

const Ef2InvModelInfo& Ef2InvEngine::info() const { return impl_->info; }

bool Ef2InvEngine::vmm_active() const {
    return grad::ARENA.base != nullptr;
}

double Ef2InvEngine::vmm_mapped_mb() const {
    return static_cast<double>(grad::ARENA.mapped) / (1024.0 * 1024.0);
}

double Ef2InvEngine::trim_scratch() {
    double before_mb = vmm_mapped_mb();
    grad::ARENA.unmapPhysical();
    return before_mb;
}

void Ef2InvEngine::verify_step(const std::string& target_seq,
                               const std::string& binder_argmax_seq,
                               const std::vector<float>& logits,
                               float temperature,
                               const std::vector<int>& hotspot_idx,
                               const std::vector<uint8_t>& plm_masks,
                               int n_passes,
                               int num_loops,
                               float lm_dropout,
                               bool compat_drop_rope_grad,
                               const Ef2InvLossWeights& lw,
                               Ef2InvVerifyOutput& out,
                               int replicate_idx) {
    if (!impl_->loaded) throw std::runtime_error("Ef2InvEngine: weights not loaded");
    auto feat = featurize_protein_complex(target_seq, binder_argmax_seq, /*bf16_rope_table=*/false);
    out.losses = impl_->run_struct_branch(
        replicate_idx, feat, logits, temperature, hotspot_idx, num_loops, lm_dropout, 0ULL,
        lw, &out.structure_grad, &out.distogram_logits, /*compute_grad=*/true);
    out.losses.temperature = temperature;
    out.losses.plm_loss = impl_->run_plm_branch(
        logits, temperature, plm_masks, feat.L_binder, n_passes, compat_drop_rope_grad,
        &out.plm_grad, /*compute_grad=*/true);
    out.losses.total_loss = out.losses.struct_total + out.losses.plm_loss;
}

Ef2InvGradCheckReport Ef2InvEngine::run_gradcheck(const std::string& target_seq,
                                                  const std::string& binder_seq,
                                                  const std::vector<float>& logits,
                                                  float temperature,
                                                  const std::vector<int>& hotspot_idx,
                                                  const std::vector<uint8_t>& plm_masks,
                                                  int n_passes,
                                                  int num_loops,
                                                  bool compat_drop_rope_grad,
                                                  const Ef2InvLossWeights& lw,
                                                  int n_probe_coords,
                                                  float eps) {
    if (!impl_->loaded) throw std::runtime_error("Ef2InvEngine: weights not loaded");
    auto feat = featurize_protein_complex(target_seq, binder_seq, /*bf16_rope_table=*/false);
    std::vector<float> g_struct, g_plm;
    impl_->run_struct_branch(0, feat, logits, temperature, hotspot_idx, num_loops, 0.0f, 0ULL,
                             lw, &g_struct, nullptr, true);
    // Use smooth (non-STE) continuous input during finite-difference gradcheck so central
    // differences exercise both the target NLL and the full ESMC transformer backward path.
    impl_->run_plm_branch(logits, temperature, plm_masks, feat.L_binder, n_passes,
                          compat_drop_rope_grad, &g_plm, true, /*straight_through=*/false);

    int total = static_cast<int>(logits.size());
    int step = std::max(1, total / std::max(1, n_probe_coords * 2));
    std::vector<double> as, ns, ap, np;

    for (int idx = 0; idx < total && static_cast<int>(as.size()) < n_probe_coords; idx += step) {
        // Skip masked Cys (-1e6) or fixed high-confidence positions where softmax is saturated
        if (logits[idx] < -100.0f || logits[idx] > 8.0f) continue;

        auto lp = logits;
        auto lm = logits;
        lp[idx] += eps;
        lm[idx] -= eps;

        float sp = impl_->run_struct_branch(0, feat, lp, temperature, hotspot_idx, num_loops, 0.0f, 0ULL,
                                            lw, nullptr, nullptr, false).struct_total;
        float sm = impl_->run_struct_branch(0, feat, lm, temperature, hotspot_idx, num_loops, 0.0f, 0ULL,
                                            lw, nullptr, nullptr, false).struct_total;
        double fd_s = (static_cast<double>(sp) - static_cast<double>(sm)) / (2.0 * eps);
        as.push_back(g_struct[idx]);
        ns.push_back(fd_s);

        float pp = impl_->run_plm_branch(lp, temperature, plm_masks, feat.L_binder, n_passes,
                                         compat_drop_rope_grad, nullptr, false, /*straight_through=*/false);
        float pm = impl_->run_plm_branch(lm, temperature, plm_masks, feat.L_binder, n_passes,
                                         compat_drop_rope_grad, nullptr, false, /*straight_through=*/false);
        double fd_p = (static_cast<double>(pp) - static_cast<double>(pm)) / (2.0 * eps);
        ap.push_back(g_plm[idx]);
        np.push_back(fd_p);
    }

    auto metrics = [](const std::vector<double>& a, const std::vector<double>& b, double& max_rel, double& cos_sim) {
        double dot = 0.0, na = 0.0, nb = 0.0;
        max_rel = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            dot += a[i] * b[i];
            na += a[i] * a[i];
            nb += b[i] * b[i];
            double denom = std::max({std::abs(a[i]), std::abs(b[i]), 1e-4});
            max_rel = std::max(max_rel, std::abs(a[i] - b[i]) / denom);
        }
        cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    };

    Ef2InvGradCheckReport rep{};
    metrics(as, ns, rep.struct_max_rel_err, rep.struct_cos);
    metrics(ap, np, rep.plm_max_rel_err, rep.plm_cos);
    rep.passed = (rep.struct_cos > 0.999) && (rep.plm_cos > 0.999);
    return rep;
}

Ef2InvDesignResult Ef2InvEngine::design(const Ef2InvDesignParams& params,
                                        const Ef2InvLossWeights& lw,
                                        const std::vector<float>* init_logits_override) {
    if (!impl_->loaded) throw std::runtime_error("Ef2InvEngine: weights not loaded");
    auto t0 = std::chrono::steady_clock::now();

    std::string target_seq = resolve_target_sequence(params.target_sequence);
    auto [prompt_seq, is_antibody] = build_binder_prompt(
        params.prompt, params.binder_len, params.seed, params.binder_sequence);
    int L_b = static_cast<int>(prompt_seq.size());
    auto hotspot_idx = parse_hotspots(target_seq, params.hotspots);
    float plm_w = params.plm_weight >= 0.0f ? params.plm_weight : (is_antibody ? 0.05f : 0.15f);

    // Initialize logits & gradient_mask matching Biohub build_initial_soft_sequence_logits / build_gradient_mask
    std::vector<float> logits(static_cast<size_t>(L_b) * 20, 0.0f);
    std::vector<float> grad_mask(static_cast<size_t>(L_b) * 20, 1.0f);
    std::vector<int> mutable_pos;
    std::mt19937_64 rng(params.seed);
    std::normal_distribution<float> norm01(0.0f, 0.01f);

    for (int i = 0; i < L_b; ++i) {
        if (prompt_seq[i] == '#') {
            mutable_pos.push_back(i);
            for (int a = 0; a < 20; ++a) logits[i * 20 + a] = norm01(rng);
            if (params.disallow_cys) {
                logits[i * 20 + FT_CYS_IDX] = -1e6f;
                grad_mask[i * 20 + FT_CYS_IDX] = 0.0f;
            }
        } else {
            int fi = aa_to_ft_idx(prompt_seq[i]);
            if (fi < 0) throw std::runtime_error("Unknown AA in binder prompt");
            logits[i * 20 + fi] = 10.0f;
            for (int a = 0; a < 20; ++a) grad_mask[i * 20 + a] = 0.0f;
        }
    }
    if (init_logits_override) {
        if (init_logits_override->size() != logits.size()) {
            throw std::runtime_error("init_logits_override size mismatch");
        }
        logits = *init_logits_override;
    }

    auto argmax_seq = [&](const std::vector<float>& lg) -> std::string {
        std::string s(L_b, 'A');
        for (int i = 0; i < L_b; ++i) {
            int best = 0;
            for (int a = 1; a < 20; ++a) {
                if (lg[i * 20 + a] > lg[i * 20 + best]) best = a;
            }
            s[i] = FT_AA_20[best];
        }
        return s;
    };

    Ef2InvDesignResult res;
    res.target_sequence = target_seq;
    res.trajectory.reserve(params.steps);
    double best_score = -1e30;

    int num_masked = std::max(1, static_cast<int>(std::ceil(params.lm_mask_fraction * mutable_pos.size())));
    num_masked = std::min(num_masked, static_cast<int>(mutable_pos.size()));

    for (int step = 0; step < params.steps; ++step) {
        double frac = static_cast<double>(step + 1) / static_cast<double>(std::max(1, params.steps));
        double rem = 0.5 * (1.0 + std::cos(3.14159265358979323846 * frac));
        float T_cur = static_cast<float>(params.temperature_min + (1.0 - params.temperature_min) * rem);

        std::mt19937_64 step_rng(params.seed + static_cast<uint64_t>(step));
        int rep_idx = impl_->trunks.size() > 1 ? static_cast<int>(step_rng() % impl_->trunks.size()) : 0;

        std::string cur_binder = argmax_seq(logits);
        auto feat = featurize_protein_complex(target_seq, cur_binder, /*bf16_rope_table=*/false);

        std::vector<float> g_struct, g_plm;
        Ef2InvStepLosses st = impl_->run_struct_branch(
            rep_idx, feat, logits, T_cur, hotspot_idx, params.num_loops,
            params.lm_dropout, params.seed + static_cast<uint64_t>(step),
            lw, &g_struct, nullptr, true);
        st.temperature = T_cur;

        // Sample lm_mask_passes random masks over mutable positions
        std::vector<uint8_t> pass_masks(static_cast<size_t>(params.lm_mask_passes) * L_b, 0);
        if (!mutable_pos.empty() && params.lm_mask_passes > 0) {
            std::vector<int> perm = mutable_pos;
            for (int p = 0; p < params.lm_mask_passes; ++p) {
                std::shuffle(perm.begin(), perm.end(), step_rng);
                for (int m = 0; m < num_masked; ++m) {
                    pass_masks[static_cast<size_t>(p) * L_b + perm[m]] = 1;
                }
            }
            st.plm_loss = impl_->run_plm_branch(
                logits, T_cur, pass_masks, L_b, params.lm_mask_passes,
                params.compat_drop_rope_grad, &g_plm, true);
        } else {
            g_plm.assign(static_cast<size_t>(L_b) * 20, 0.0f);
        }
        st.total_loss = st.struct_total + st.plm_loss;

        apply_normalized_sgd_step_host(
            logits, g_struct, g_plm, grad_mask, L_b, plm_w, params.learning_rate, T_cur);

        res.trajectory.push_back(st);

        // Track best design (prefer T < 0.05 tail by iptm proxy, fallback to lowest total loss)
        double score = (T_cur < 0.05f ? 100.0 : 0.0) + st.distogram_iptm_proxy - 0.01 * st.total_loss;
        if (score > best_score || res.best_binder_sequence.empty()) {
            best_score = score;
            res.best_binder_sequence = cur_binder;
            res.best_complex_sequence = target_seq + "|" + cur_binder;
            res.best_loss = st.total_loss;
            res.best_iptm_proxy = st.distogram_iptm_proxy;
        }
    }

    res.final_logits = logits;

    // Optional final hero critic fold via native cf-ef2 binary if configured & out_dir set
    if (!params.out_dir.empty()) {
        std::filesystem::create_directories(params.out_dir);
        std::string fasta_path = params.out_dir + "/best_design.fasta";
        std::ofstream ff(fasta_path);
        ff << ">target\n" << target_seq << "\n>binder\n" << res.best_binder_sequence << "\n";
        if (!params.cf_ef2_bin.empty() && std::filesystem::exists(params.cf_ef2_bin)) {
            std::string pdb_out = params.out_dir + "/design.pdb";
            std::string cmd = params.cf_ef2_bin + " --sequence=" + target_seq + ":" +
                              res.best_binder_sequence + " --out=" + pdb_out + " >/dev/null 2>&1";
            int rc = std::system(cmd.c_str());
            if (rc == 0 && std::filesystem::exists(pdb_out)) {
                res.pdb_path = pdb_out;
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

}  // namespace vprot::ef2inv
