#include "ef2inv_engine.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "cudw_reader.hpp"
#include "metal_ctx.hpp"

namespace vprot {
namespace metal {
extern const char* EF2INV_METAL_MSL;
}  // namespace metal
}  // namespace vprot

namespace vprot::ef2inv {

using vprot::metal::MetalBuffer;
using vprot::metal::MetalContext;
using vprot::metal::MetalSlice;

namespace {

// ============================================================================
// Parameter structs matching ef2inv_metal.metal
// ============================================================================

struct NParams { uint64_t n; float a; int32_t flag; int32_t pad; };
struct RowColParams { uint64_t rows; int32_t C; int32_t ld; int32_t flag; int32_t pad; };
struct CopyColsParams { uint64_t rows; int32_t cols; int32_t ldx; int32_t ldy; int32_t x_off; int32_t y_off; int32_t pad; };
struct DropoutParams { uint64_t n; uint64_t seed; uint64_t stream; float p_drop; int32_t pad; };
struct LnParams { uint64_t rows; int32_t C; float eps; int32_t has_g; int32_t has_b; int32_t save_stats; int32_t accumulate; int32_t pad; };
struct EmbedParams { int32_t R; int32_t C; int32_t V; int32_t pad; };
struct RopeTableParams { int32_t rows; int32_t heads; int32_t D; int32_t ld; float sign; int32_t has_pos; };
struct HeadsParams { int32_t R; int32_t H; int32_t D; int32_t ld; int32_t col_off; float scale; };
struct EsmcSdpaParams { int32_t nh; int32_t R; int32_t has_seq; int32_t pad; };
struct ScatterTokParams { int32_t T; int32_t C; };
struct PairJoinParams { int32_t T; int32_t i0; int32_t b; int32_t C; };
struct RelPosParams { int32_t T; int32_t pad; };
struct OuterSumParams { int32_t T; int32_t C; int32_t has_bonds; int32_t has_lm; };
struct PairSumParams { int32_t T; int32_t C; int32_t by_row; int32_t pad; };
struct SymParams { int32_t T; int32_t C; int32_t accumulate; int32_t pad; };
struct RmsModParams { int32_t rows; int32_t C; int32_t shift_idx; int32_t scale_idx; };
struct AtomGatedAddParams { int32_t A; int32_t C; int32_t which; int32_t pad; };
struct AtomQkParams { int32_t A; int32_t C; };
struct SwaParams { int32_t nValid; int32_t hw; int32_t C; float scale; };
struct PoolParams { int32_t T; int32_t Ct; int32_t Si; int32_t pad; };
struct TriChanParams { uint64_t pr1; int32_t I; int32_t pad; };
struct SoftmaxTempParams { int32_t L_b; float inv_T; };
struct SpliceParams { int32_t L_t; int32_t L_b; int32_t Ct; int32_t Si; };
struct EntropyParams { int32_t T; int32_t B; float cutoff; int32_t pad; };
struct MinkParams { int32_t T; int32_t k; int32_t min_sep; float loss_weight; };
struct GlobParams { int32_t T; int32_t L_t; int32_t L_b; int32_t B; float d_esq_scale; int32_t pad; };
struct PlmInputParams { int32_t L_b; int32_t n_passes; int32_t vocab; int32_t straight_through; int32_t total_masked; int32_t pad; };

constexpr size_t kAttnChunkBytes = 128ULL << 20;

// ============================================================================
// Growable Chunked Arena (unified MTLResourceStorageModeShared, 256B aligned)
// ============================================================================

class ChunkedArena {
public:
    static constexpr size_t kAlign = 256;
    static constexpr size_t kDefaultChunkBytes = 64ULL << 20;  // 64 MiB chunks (matches CUDA VMM step)

    ChunkedArena() = default;
    ~ChunkedArena() { release(); }

    ChunkedArena(const ChunkedArena&) = delete;
    ChunkedArena& operator=(const ChunkedArena&) = delete;

    struct Mark {
        size_t chunk_idx = 0;
        size_t used = 0;
    };

    Mark mark() const { return Mark{cur_chunk_, cur_used_}; }
    void restore(Mark m) {
        cur_chunk_ = m.chunk_idx;
        cur_used_ = m.used;
    }
    void reset() {
        cur_chunk_ = 0;
        cur_used_ = 0;
    }

    void premap_one_chunk() {
        if (chunks_.empty()) {
            auto nb = std::make_unique<MetalBuffer>();
            nb->allocate(kDefaultChunkBytes);
            chunks_.push_back(std::move(nb));
        }
        initialized_ = true;
    }

    MetalSlice alloc_bytes(size_t nbytes) {
        if (nbytes == 0) nbytes = 4;
        const size_t aligned = (nbytes + kAlign - 1) & ~(kAlign - 1);
        while (cur_chunk_ < chunks_.size()) {
            if (cur_used_ + aligned <= chunks_[cur_chunk_]->bytes) {
                size_t off = cur_used_;
                cur_used_ += aligned;
                auto& b = *chunks_[cur_chunk_];
                return MetalSlice{b.mtl_buf, reinterpret_cast<uint8_t*>(b.cpu_ptr) + off, off, nbytes};
            }
            cur_chunk_++;
            cur_used_ = 0;
        }
        size_t cap = std::max(kDefaultChunkBytes, aligned);
        auto nb = std::make_unique<MetalBuffer>();
        nb->allocate(cap);
        cur_chunk_ = chunks_.size();
        cur_used_ = aligned;
        MetalSlice s{nb->mtl_buf, nb->cpu_ptr, 0, nbytes};
        chunks_.push_back(std::move(nb));
        initialized_ = true;
        return s;
    }

    template <typename T>
    MetalSlice alloc(size_t count) {
        return alloc_bytes(std::max<size_t>(1, count) * sizeof(T));
    }

    MetalSlice alloc_zeros(MetalContext& ctx, size_t count) {
        MetalSlice s = alloc<float>(count);
        ctx.fill_zero(s, std::max<size_t>(1, count) * sizeof(float));
        return s;
    }

    MetalSlice clone_f32(MetalContext& ctx, const MetalSlice& src, size_t count) {
        MetalSlice dst = alloc<float>(count);
        ctx.copy(dst, src, count * sizeof(float));
        return dst;
    }

    bool active() const { return initialized_; }

    size_t held_bytes() const {
        size_t total = 0;
        for (const auto& c : chunks_) total += c->bytes;
        return total;
    }

    void release() {
        chunks_.clear();
        cur_chunk_ = 0;
        cur_used_ = 0;
    }

private:
    std::vector<std::unique_ptr<MetalBuffer>> chunks_;
    size_t cur_chunk_ = 0;
    size_t cur_used_ = 0;
    bool initialized_ = false;
};

struct ArenaScope {
    ChunkedArena& arena;
    ChunkedArena::Mark saved;
    explicit ArenaScope(ChunkedArena& a) : arena(a), saved(a.mark()) {}
    ~ArenaScope() { arena.restore(saved); }
    ArenaScope(const ArenaScope&) = delete;
    ArenaScope& operator=(const ArenaScope&) = delete;
};

// ============================================================================
// CUDW v1 Loader into 256B-aligned Unified FP32 MetalBuffer (+ optional FP16 shadow)
// Handles both dtype=0 (F32) and dtype=1 (BF16, e.g. ESMC-6B)!
// ============================================================================

inline void bf16_bytes_to_f32(const uint8_t* src, float* dst, size_t n) {
    const uint16_t* u16 = reinterpret_cast<const uint16_t*>(src);
    for (size_t i = 0; i < n; ++i) {
        uint32_t u32 = static_cast<uint32_t>(u16[i]) << 16;
        std::memcpy(&dst[i], &u32, 4);
    }
}

inline uint16_t f32_to_f16_clamped(float f) {
    float c = std::max(-65504.0f, std::min(65504.0f, f));
    __fp16 h = static_cast<__fp16>(c);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return bits;
}

struct LoadedWeightSlab {
    MetalBuffer f32_buf;
    MetalBuffer f16_buf;
    struct Entry {
        std::vector<int64_t> shape;
        size_t numel = 0;
        MetalSlice f32;
        MetalSlice f16;
    };
    std::unordered_map<std::string, Entry> map;

    void load(const std::string& path, bool build_f16_2d_shadow) {
        map.clear();
        f32_buf.release();
        f16_buf.release();

        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open CUDW file: " + path);
        vprot::CudwManifest manifest = vprot::parse_cudw_stream(f, path);
        std::vector<uint8_t> raw(manifest.slab_bytes);
        vprot::read_cudw_slab_into(f, manifest, raw.data(), path);

        constexpr size_t kAlign = 256;
        auto align_up = [](size_t x) { return (x + kAlign - 1) & ~(kAlign - 1); };

        size_t total_f32_bytes = 0;
        for (const auto& m : manifest.tensors) {
            size_t n = static_cast<size_t>(m.numel());
            total_f32_bytes += align_up(n * sizeof(float));
        }

        // Only allocate FP16 shadow when total FP32 slab <= 4 GiB (300M/600M get FP16 shadow, 6B stays safe)
        bool do_f16 = build_f16_2d_shadow && (total_f32_bytes <= (4ULL << 30));
        size_t total_f16_bytes = 0;
        if (do_f16) {
            for (const auto& m : manifest.tensors) {
                if (m.shape.size() == 2) {
                    size_t n = static_cast<size_t>(m.numel());
                    total_f16_bytes += align_up(n * sizeof(uint16_t));
                }
            }
        }

        f32_buf.allocate(std::max<size_t>(256, total_f32_bytes));
        if (do_f16 && total_f16_bytes > 0) {
            f16_buf.allocate(total_f16_bytes);
        }

        size_t off32 = 0;
        size_t off16 = 0;
        auto* base32 = reinterpret_cast<uint8_t*>(f32_buf.cpu_ptr);
        auto* base16 = f16_buf.valid() ? reinterpret_cast<uint8_t*>(f16_buf.cpu_ptr) : nullptr;

        for (const auto& m : manifest.tensors) {
            size_t n = static_cast<size_t>(m.numel());
            size_t nb32 = n * sizeof(float);
            float* dst32 = reinterpret_cast<float*>(base32 + off32);
            const uint8_t* src = raw.data() + m.offset;
            if (m.dtype == 0) {
                std::memcpy(dst32, src, nb32);
            } else if (m.dtype == 1) {
                bf16_bytes_to_f32(src, dst32, n);
            } else {
                throw std::runtime_error("Unsupported CUDW dtype " + std::to_string(m.dtype) + " for " + m.name);
            }

            Entry e;
            e.shape = m.shape;
            e.numel = n;
            e.f32 = MetalSlice{f32_buf.mtl_buf, base32 + off32, off32, nb32};
            off32 += align_up(nb32);

            if (base16 && m.shape.size() == 2) {
                size_t nb16 = n * sizeof(uint16_t);
                uint16_t* dst16 = reinterpret_cast<uint16_t*>(base16 + off16);
                for (size_t i = 0; i < n; ++i) dst16[i] = f32_to_f16_clamped(dst32[i]);
                e.f16 = MetalSlice{f16_buf.mtl_buf, base16 + off16, off16, nb16};
                off16 += align_up(nb16);
            }
            map[m.name] = std::move(e);
        }
    }

    bool has(const std::string& name) const { return map.find(name) != map.end(); }

    const Entry& get(const std::string& name) const {
        auto it = map.find(name);
        if (it == map.end()) throw std::runtime_error("Missing tensor in CUDW: " + name);
        return it->second;
    }

    MetalSlice f32(const std::string& name, size_t expected_len) const {
        const auto& e = get(name);
        if (e.numel != expected_len) {
            throw std::runtime_error("Shape mismatch for " + name + ": got " +
                                     std::to_string(e.numel) + ", expected " + std::to_string(expected_len));
        }
        return e.f32;
    }

    MetalSlice f16_opt(const std::string& name) const {
        auto it = map.find(name);
        return (it != map.end()) ? it->second.f16 : MetalSlice{};
    }
};

// ============================================================================
// Model Structures (Haiku [K, N] Linear Weights, Frozen)
// ============================================================================

struct LinearW {
    MetalSlice w;
    MetalSlice w16;
    MetalSlice b;
    int K = 0, N = 0;
    bool has_bias = false;
};

struct LayerNormW {
    MetalSlice g;
    MetalSlice b;
    int C = 0;
    float eps = 1e-5f;
};

struct EsmcBlockW {
    LayerNormW ln1, qn, kn, ln2;
    LinearW qkv, out, fc1, fc2;
};

struct EsmcTowerW {
    LoadedWeightSlab slab;
    int C = 0, H = 0, D = 64, F = 0, layers = 0, vocab = 64;
    float residual = 1.0f;
    double rope_base = 10000.0;
    MetalSlice embed;
    std::vector<EsmcBlockW> blocks;
    LayerNormW final_norm;
    bool has_head = false;
    LinearW head_dense, head_out;
    LayerNormW head_ln;
};

struct ShimW {
    MetalSlice combine;
    std::vector<double> mix_host;
    LayerNormW norm, pair_norm;
    LinearW proj, down, mlp1, mlp2;
    int Cm = 0, P = 0, S = 0;
};

struct AtomBlockW {
    LinearW adaln, qkv, gate, out, up, down;
};

struct AtomEncoderW {
    LinearW lin, to_token;
    LayerNormW norm;
    std::vector<AtomBlockW> blocks;
    int Ca = 128, hidden = 256, hw = 64, Ct = 384;
};

struct ZInitW {
    LinearW z1, z2, rel;
    MetalSlice bond;
    int Si = 451, P = 256;
};

struct TriMulW {
    LayerNormW ln_in, ln_center;
    LinearW proj, gate, out, gating;
    int C = 256, I = 256;
    bool outgoing = true;
    bool swap_ab = false;
};

struct PairTransW {
    LayerNormW ln;
    LinearW t1, t2;
    int C = 256, F = 1024;
};

struct TrunkBlockW {
    TriMulW tri_out;
    TriMulW tri_in;
    PairTransW pair_trans;
};

struct TrunkBundle {
    LoadedWeightSlab slab;
    ShimW shim;
    AtomEncoderW atom;
    ZInitW zinit;
    LayerNormW rec_norm;
    LinearW rec_proj;
    std::vector<TrunkBlockW> blocks;
    LinearW disto;
    int P = 256, B = 128, Si = 451, pf = 4;
};

// ============================================================================
// Host Loss & Optimizer Helpers (exact match to ef2inv_losses.cuh)
// ============================================================================

inline std::vector<float> make_ef2_bin_midpoints(int n_bins = 128) {
    std::vector<float> edges(n_bins + 1);
    edges[0] = 1.0f;
    for (int i = 0; i < n_bins - 1; ++i) {
        edges[1 + i] = 2.0f + 50.0f * (static_cast<float>(i) / static_cast<float>(n_bins - 2));
    }
    edges[n_bins] = 57.0f;
    std::vector<float> mid(n_bins);
    for (int i = 0; i < n_bins; ++i) {
        mid[i] = 0.5f * (edges[i] + edges[i + 1]);
    }
    return mid;
}

inline void apply_normalized_sgd_step_host(
    std::vector<float>& logits,
    const std::vector<float>& g_struct,
    const std::vector<float>& g_plm,
    const std::vector<float>& grad_mask,
    int L_b, float plm_weight, float lr, float temperature) {
    auto normalize_grad = [&](const std::vector<float>& g) -> std::vector<float> {
        std::vector<float> out(static_cast<size_t>(L_b) * 20, 0.0f);
        double norm_sq = 0.0;
        int eff_L = 0;
        for (int i = 0; i < L_b; ++i) {
            double row_sq = 0.0;
            for (int a = 0; a < 20; ++a) {
                size_t k = static_cast<size_t>(i) * 20 + a;
                float mg = g[k] * grad_mask[k];
                out[k] = mg;
                row_sq += static_cast<double>(mg) * mg;
            }
            if (row_sq > 0.0) ++eff_L;
            norm_sq += row_sq;
        }
        double scale = std::sqrt(static_cast<double>(eff_L)) / (std::sqrt(norm_sq) + 1e-7);
        for (size_t k = 0; k < out.size(); ++k) {
            out[k] = static_cast<float>(out[k] * scale) * grad_mask[k];
        }
        return out;
    };

    auto ns = normalize_grad(g_struct);
    auto np = normalize_grad(g_plm);
    float step_lr = lr * temperature;
    for (size_t k = 0; k < logits.size(); ++k) {
        float comb = ns[k] + plm_weight * np[k];
        logits[k] -= step_lr * comb;
    }
}

inline float compute_distogram_iptm_proxy_host(
    const float* dgram,
    const std::vector<float>& bin_dist,
    int L_t, int L_b, int B, float cutoff = 22.0f) {
    int T = L_t + L_b;
    std::vector<double> entropies;
    entropies.reserve(static_cast<size_t>(L_b) * L_t);
    for (int bi = 0; bi < L_b; ++bi) {
        int row = L_t + bi;
        for (int tj = 0; tj < L_t; ++tj) {
            const float* d = dgram + (static_cast<size_t>(row) * T + tj) * B;
            double mx = -1e300;
            for (int b = 0; b < B; ++b) mx = std::max(mx, static_cast<double>(d[b]));
            double sum = 0.0;
            for (int b = 0; b < B; ++b) sum += std::exp(static_cast<double>(d[b]) - mx);
            double inv_s = 1.0 / sum;
            double p_cut_sum = 0.0;
            for (int b = 0; b < B; ++b) {
                if (bin_dist[b] < cutoff) p_cut_sum += std::exp(static_cast<double>(d[b]) - mx) * inv_s;
            }
            double H = 0.0;
            for (int b = 0; b < B; ++b) {
                if (bin_dist[b] < cutoff) {
                    double pc = (std::exp(static_cast<double>(d[b]) - mx) * inv_s) / (p_cut_sum + 1e-8);
                    H -= pc * std::log(pc + 1e-10);
                }
            }
            entropies.push_back(H);
        }
    }
    std::sort(entropies.begin(), entropies.end());
    int k = std::min(L_b, static_cast<int>(entropies.size()));
    double mean_h = 0.0;
    for (int i = 0; i < k; ++i) mean_h += entropies[i];
    mean_h /= std::max(1, k);
    double conf = 1.0 - mean_h / std::log(51.0);
    return static_cast<float>(std::max(0.0, std::min(1.0, conf)));
}

// ============================================================================
// Low-Level Metal Dispatch Wrappers
// ============================================================================

inline uint32_t pick_tg(int C) { return (C <= 128) ? 128u : 256u; }

inline void flush_batch(MetalContext& ctx) {
    ctx.commit_and_wait();
    ctx.begin_batch();
}

inline void add_inplace(MetalContext& ctx, const MetalSlice& dst, const MetalSlice& src, size_t n) {
    NParams p{n, 0.0f, 0, 0};
    ctx.dispatch_1d("ef2_add_inplace", n, 256, {{dst, 0}, {src, 1}}, &p, sizeof(p), 2);
}

inline void add_scaled(MetalContext& ctx, const MetalSlice& y, const MetalSlice& x, const MetalSlice& u, float a, size_t n) {
    NParams p{n, a, 0, 0};
    ctx.dispatch_1d("ef2_add_scaled", n, 256, {{y, 0}, {x, 1}, {u, 2}}, &p, sizeof(p), 3);
}

inline void axpy(MetalContext& ctx, const MetalSlice& y, const MetalSlice& x, float a, size_t n) {
    NParams p{n, a, 0, 0};
    ctx.dispatch_1d("ef2_axpy", n, 256, {{y, 0}, {x, 1}}, &p, sizeof(p), 2);
}

inline void scale_inplace(MetalContext& ctx, const MetalSlice& x, float a, size_t n) {
    NParams p{n, a, 0, 0};
    ctx.dispatch_1d("ef2_scale_inplace", n, 256, {{x, 0}}, &p, sizeof(p), 1);
}

inline void sigmoid_inplace(MetalContext& ctx, const MetalSlice& x, size_t n) {
    NParams p{n, 0.0f, 0, 0};
    ctx.dispatch_1d("ef2_sigmoid_inplace", n, 256, {{x, 0}}, &p, sizeof(p), 1);
}

inline void mul_out(MetalContext& ctx, const MetalSlice& y, const MetalSlice& a, const MetalSlice& b, size_t n) {
    NParams p{n, 0.0f, 0, 0};
    ctx.dispatch_1d("ef2_mul_out", n, 256, {{y, 0}, {a, 1}, {b, 2}}, &p, sizeof(p), 3);
}

inline void relu_out(MetalContext& ctx, const MetalSlice& y, const MetalSlice& x, size_t n) {
    NParams p{n, 0.0f, 0, 0};
    ctx.dispatch_1d("ef2_relu_out", n, 256, {{y, 0}, {x, 1}}, &p, sizeof(p), 2);
}

inline void silu_fwd(MetalContext& ctx, const MetalSlice& x, const MetalSlice& y, size_t n) {
    NParams p{n, 0.0f, 0, 0};
    ctx.dispatch_1d("ef2_silu_fwd", n, 256, {{x, 0}, {y, 1}}, &p, sizeof(p), 2);
}

inline void gelu_fwd(MetalContext& ctx, const MetalSlice& x, const MetalSlice& y, size_t n) {
    NParams p{n, 0.0f, 0, 0};
    ctx.dispatch_1d("ef2_gelu_fwd", n, 256, {{x, 0}, {y, 1}}, &p, sizeof(p), 2);
}

inline void gelu_bwd_inplace(MetalContext& ctx, const MetalSlice& d, const MetalSlice& x, size_t n) {
    NParams p{n, 0.0f, 0, 0};
    ctx.dispatch_1d("ef2_gelu_bwd_inplace", n, 256, {{d, 0}, {x, 1}}, &p, sizeof(p), 2);
}

inline void gate_bwd(MetalContext& ctx, const MetalSlice& dy, const MetalSlice& a, const MetalSlice& sig,
                     const MetalSlice& da, const MetalSlice& dpre, size_t n) {
    NParams p{n, 0.0f, 0, 0};
    ctx.dispatch_1d("ef2_gate_bwd", n, 256, {{dy, 0}, {a, 1}, {sig, 2}, {da, 3}, {dpre, 4}}, &p, sizeof(p), 5);
}

inline void bias_add(MetalContext& ctx, const MetalSlice& y, const MetalSlice& b, size_t rows, int C) {
    RowColParams p{rows, C, 0, 0, 0};
    ctx.dispatch_1d("ef2_bias_add", rows * static_cast<size_t>(C), 256, {{y, 0}, {b, 1}}, &p, sizeof(p), 2);
}

inline void swiglu_fwd(MetalContext& ctx, const MetalSlice& h, const MetalSlice& g, size_t rows, int F) {
    metal::CommonSwiGluSplitParams p{static_cast<uint64_t>(rows), static_cast<uint32_t>(F), 1};
    ctx.dispatch_1d("swiglu_split_f32_kernel", rows * static_cast<size_t>(F), 256, {{h, 0}, {g, 1}}, &p, sizeof(p), 2);
}

inline void swiglu_bwd(MetalContext& ctx, const MetalSlice& h, const MetalSlice& dg, const MetalSlice& dh, size_t rows, int F) {
    RowColParams p{rows, F, 0, 0, 0};
    ctx.dispatch_1d("ef2_swiglu_bwd", rows * static_cast<size_t>(F), 256, {{h, 0}, {dg, 1}, {dh, 2}}, &p, sizeof(p), 3);
}

inline void copy_cols(MetalContext& ctx, const MetalSlice& x, int ldx, int x_off,
                      const MetalSlice& y, int ldy, int y_off, size_t rows, int cols) {
    CopyColsParams p{rows, cols, ldx, ldy, x_off, y_off, 0};
    ctx.dispatch_1d("ef2_copy_cols", rows * static_cast<size_t>(cols), 256, {{x, 0}, {y, 1}}, &p, sizeof(p), 2);
}

inline void linear_fwd(MetalContext& ctx, const LinearW& l, const MetalSlice& x, const MetalSlice& y,
                       size_t rows, float beta = 0.0f) {
    ctx.gemm_batched(1, false, false, static_cast<int>(rows), l.N, l.K,
                     x, rows * static_cast<size_t>(l.K),
                     l.w, static_cast<size_t>(l.K) * l.N,
                     y, rows * static_cast<size_t>(l.N),
                     1.0f, beta, false);
    if (l.has_bias && l.b.valid()) {
        bias_add(ctx, y, l.b, rows, l.N);
    }
}

// Forward-only FP16 MPS linear for non-differentiable ESMC structure pass in --fast mode
inline void linear_fwd_opt_f16(MetalContext& ctx, ChunkedArena& arena, const LinearW& l,
                               const MetalSlice& x_f32, const MetalSlice& y,
                               size_t rows, bool allow_f16, float beta = 0.0f) {
    bool use16 = allow_f16 && l.w16.valid() && (rows >= 16) && ((l.K & 3) == 0) && ((l.N & 3) == 0);
    if (use16) {
        ArenaScope sc(arena);
        size_t n = rows * static_cast<size_t>(l.K);
        MetalSlice x16 = arena.alloc<uint16_t>(n);
        NParams np{n, 0.0f, 0, 0};
        ctx.dispatch_1d("ef2_cast_f32_to_f16", n, 256, {{x_f32, 0}, {x16, 1}}, &np, sizeof(np), 2);
        ctx.gemm_batched(1, false, false, static_cast<int>(rows), l.N, l.K,
                         x16, rows * static_cast<size_t>(l.K),
                         l.w16, static_cast<size_t>(l.K) * l.N,
                         y, rows * static_cast<size_t>(l.N),
                         1.0f, beta, true);
        if (l.has_bias && l.b.valid()) {
            bias_add(ctx, y, l.b, rows, l.N);
        }
    } else {
        linear_fwd(ctx, l, x_f32, y, rows, beta);
    }
}

inline void linear_bwd_dx(MetalContext& ctx, const LinearW& l, const MetalSlice& dy, const MetalSlice& dx,
                          size_t rows, bool accumulate = false) {
    ctx.gemm_batched(1, false, true, static_cast<int>(rows), l.K, l.N,
                     dy, rows * static_cast<size_t>(l.N),
                     l.w, static_cast<size_t>(l.K) * l.N,
                     dx, rows * static_cast<size_t>(l.K),
                     1.0f, accumulate ? 1.0f : 0.0f, false);
}

struct LnSave {
    MetalSlice x, mean, rstd;
};

inline LnSave ln_fwd(MetalContext& ctx, ChunkedArena& arena, const LayerNormW& ln,
                     const MetalSlice& x, const MetalSlice& y, size_t rows, bool save_stats = true) {
    LnSave s{};
    s.x = x;
    if (save_stats) {
        s.mean = arena.alloc<float>(rows);
        s.rstd = arena.alloc<float>(rows);
    }
    LnParams p{rows, ln.C, ln.eps, ln.g.valid() ? 1 : 0, ln.b.valid() ? 1 : 0, save_stats ? 1 : 0, 0, 0};
    ctx.dispatch_grid("ef2_ln_fwd", static_cast<uint32_t>(rows), 1, 1, pick_tg(ln.C), 1, 1,
                      {{x, 0}, {ln.g, 1}, {ln.b, 2}, {y, 3}, {s.mean, 4}, {s.rstd, 5}},
                      &p, sizeof(p), 6);
    return s;
}

inline void ln_bwd_dx(MetalContext& ctx, const LayerNormW& ln, const LnSave& s,
                      const MetalSlice& dy, const MetalSlice& dx, size_t rows, bool accumulate) {
    LnParams p{rows, ln.C, ln.eps, ln.g.valid() ? 1 : 0, 0, 0, accumulate ? 1 : 0, 0};
    ctx.dispatch_grid("ef2_ln_bwd_dx", static_cast<uint32_t>(rows), 1, 1, pick_tg(ln.C), 1, 1,
                      {{s.x, 0}, {dy, 1}, {ln.g, 2}, {s.mean, 3}, {s.rstd, 4}, {dx, 5}},
                      &p, sizeof(p), 6);
}

// ============================================================================
// ESMC Forward & Differentiable Backward (Rematerialized, Exact Float64 RoPE Table)
// ============================================================================

struct RopeTableBuf {
    MetalBuffer cos_buf;
    MetalBuffer sin_buf;
    int max_pos = 0;
    int half_d = 0;

    void ensure(int need_pos, int D, double rope_base) {
        int hd = D / 2;
        if (need_pos <= max_pos && hd == half_d && cos_buf.valid()) return;
        int cap = std::max(need_pos, std::max(256, max_pos * 2));
        cos_buf.allocate(static_cast<size_t>(cap) * hd * sizeof(float));
        sin_buf.allocate(static_cast<size_t>(cap) * hd * sizeof(float));
        float* cptr = cos_buf.data<float>();
        float* sptr = sin_buf.data<float>();
        std::vector<double> inv_f(hd);
        for (int d = 0; d < hd; ++d) {
            inv_f[d] = std::pow(rope_base, -2.0 * static_cast<double>(d) / static_cast<double>(D));
        }
        for (int pos = 0; pos < cap; ++pos) {
            for (int d = 0; d < hd; ++d) {
                double ang = static_cast<double>(pos) * inv_f[d];
                cptr[static_cast<size_t>(pos) * hd + d] = static_cast<float>(std::cos(ang));
                sptr[static_cast<size_t>(pos) * hd + d] = static_cast<float>(std::sin(ang));
            }
        }
        max_pos = cap;
        half_d = hd;
    }

    MetalSlice cos_slice() const {
        return MetalSlice{cos_buf.mtl_buf, cos_buf.cpu_ptr, 0, cos_buf.bytes};
    }
    MetalSlice sin_slice() const {
        return MetalSlice{sin_buf.mtl_buf, sin_buf.cpu_ptr, 0, sin_buf.bytes};
    }
};

inline void apply_esmc_rope(MetalContext& ctx, const MetalSlice& x, const MetalSlice& d_pos,
                            const RopeTableBuf& tbl, int rows, int heads, int D, int ld, bool inverse) {
    RopeTableParams rp{rows, heads, D, ld, inverse ? -1.0f : 1.0f, d_pos.valid() ? 1 : 0};
    size_t total = static_cast<size_t>(rows) * heads * (D / 2);
    ctx.dispatch_1d("ef2_rope_split_half", total, 256,
                    {{x, 0}, {d_pos, 1}, {tbl.cos_slice(), 2}, {tbl.sin_slice(), 3}},
                    &rp, sizeof(rp), 4);
}

inline void esmc_sdpa_forward(MetalContext& ctx, ChunkedArena& arena,
                              int R, int H, int D, float scale,
                              const MetalSlice& q, const MetalSlice& k, const MetalSlice& qkv_v, int v_ld, int v_off,
                              const MetalSlice& seq_id, const MetalSlice& ctx_out) {
    ArenaScope sc(arena);
    int C = H * D;
    size_t h_elems = static_cast<size_t>(H) * R * D;
    MetalSlice qh = arena.alloc<float>(h_elems);
    MetalSlice kh = arena.alloc<float>(h_elems);
    MetalSlice vh = arena.alloc<float>(h_elems);
    MetalSlice oh = arena.alloc<float>(h_elems);

    HeadsParams hp_qk{R, H, D, C, 0, 1.0f};
    HeadsParams hp_v{R, H, D, v_ld, v_off, 1.0f};
    ctx.dispatch_1d("ef2_to_heads", h_elems, 256, {{q, 0}, {qh, 1}}, &hp_qk, sizeof(hp_qk), 2);
    ctx.dispatch_1d("ef2_to_heads", h_elems, 256, {{k, 0}, {kh, 1}}, &hp_qk, sizeof(hp_qk), 2);
    ctx.dispatch_1d("ef2_to_heads", h_elems, 256, {{qkv_v, 0}, {vh, 1}}, &hp_v, sizeof(hp_v), 2);

    size_t one_head_bytes = static_cast<size_t>(R) * R * sizeof(float);
    int chunk_h = std::max(1, std::min(H, static_cast<int>(kAttnChunkBytes / std::max<size_t>(1, one_head_bytes))));
    MetalSlice S = arena.alloc<float>(static_cast<size_t>(chunk_h) * R * R);
    uint32_t tg = pick_tg(R);

    for (int h0 = 0; h0 < H; h0 += chunk_h) {
        int nh = std::min(chunk_h, H - h0);
        size_t qk_off = static_cast<size_t>(h0) * R * D * sizeof(float);
        size_t qk_bytes = static_cast<size_t>(nh) * R * D * sizeof(float);
        MetalSlice q_sub = qh.subslice(qk_off, qk_bytes);
        MetalSlice k_sub = kh.subslice(qk_off, qk_bytes);
        MetalSlice v_sub = vh.subslice(qk_off, qk_bytes);
        MetalSlice o_sub = oh.subslice(qk_off, qk_bytes);

        ctx.gemm_batched(nh, false, true, R, R, D,
                         q_sub, static_cast<size_t>(R) * D,
                         k_sub, static_cast<size_t>(R) * D,
                         S, static_cast<size_t>(R) * R,
                         scale, 0.0f, false);
        EsmcSdpaParams sp{nh, R, seq_id.valid() ? 1 : 0, 0};
        ctx.dispatch_grid("ef2_esmc_attn_softmax", static_cast<uint32_t>(nh * R), 1, 1, tg, 1, 1,
                          {{S, 0}, {seq_id, 1}}, &sp, sizeof(sp), 2);
        ctx.gemm_batched(nh, false, false, R, D, R,
                         S, static_cast<size_t>(R) * R,
                         v_sub, static_cast<size_t>(R) * D,
                         o_sub, static_cast<size_t>(R) * D,
                         1.0f, 0.0f, false);
    }

    ctx.dispatch_1d("ef2_from_heads", h_elems, 256, {{oh, 0}, {ctx_out, 1}}, &hp_qk, sizeof(hp_qk), 2);
}

inline void esmc_sdpa_backward(MetalContext& ctx, ChunkedArena& arena,
                               int R, int H, int D, float scale,
                               const MetalSlice& q, const MetalSlice& k, const MetalSlice& qkv_v, int v_ld, int v_off,
                               const MetalSlice& seq_id, const MetalSlice& dctx,
                               const MetalSlice& dq, const MetalSlice& dk, const MetalSlice& dqkv_v, int dv_ld, int dv_off,
                               bool drop_qk_grad) {
    ArenaScope sc(arena);
    int C = H * D;
    size_t h_elems = static_cast<size_t>(H) * R * D;
    MetalSlice qh = arena.alloc<float>(h_elems);
    MetalSlice kh = arena.alloc<float>(h_elems);
    MetalSlice vh = arena.alloc<float>(h_elems);
    MetalSlice doh = arena.alloc<float>(h_elems);
    MetalSlice dvh = arena.alloc<float>(h_elems);
    MetalSlice dqh = drop_qk_grad ? MetalSlice{} : arena.alloc<float>(h_elems);
    MetalSlice dkh = drop_qk_grad ? MetalSlice{} : arena.alloc<float>(h_elems);

    HeadsParams hp_qk{R, H, D, C, 0, 1.0f};
    HeadsParams hp_v{R, H, D, v_ld, v_off, 1.0f};
    ctx.dispatch_1d("ef2_to_heads", h_elems, 256, {{q, 0}, {qh, 1}}, &hp_qk, sizeof(hp_qk), 2);
    ctx.dispatch_1d("ef2_to_heads", h_elems, 256, {{k, 0}, {kh, 1}}, &hp_qk, sizeof(hp_qk), 2);
    ctx.dispatch_1d("ef2_to_heads", h_elems, 256, {{qkv_v, 0}, {vh, 1}}, &hp_v, sizeof(hp_v), 2);
    ctx.dispatch_1d("ef2_to_heads", h_elems, 256, {{dctx, 0}, {doh, 1}}, &hp_qk, sizeof(hp_qk), 2);

    size_t one_head_bytes = static_cast<size_t>(R) * R * sizeof(float);
    int chunk_h = std::max(1, std::min(H, static_cast<int>(kAttnChunkBytes / std::max<size_t>(1, 2 * one_head_bytes))));
    MetalSlice P = arena.alloc<float>(static_cast<size_t>(chunk_h) * R * R);
    MetalSlice dP = drop_qk_grad ? MetalSlice{} : arena.alloc<float>(static_cast<size_t>(chunk_h) * R * R);
    uint32_t tg = pick_tg(R);

    for (int h0 = 0; h0 < H; h0 += chunk_h) {
        int nh = std::min(chunk_h, H - h0);
        size_t qk_off = static_cast<size_t>(h0) * R * D * sizeof(float);
        size_t qk_bytes = static_cast<size_t>(nh) * R * D * sizeof(float);
        MetalSlice q_sub = qh.subslice(qk_off, qk_bytes);
        MetalSlice k_sub = kh.subslice(qk_off, qk_bytes);
        MetalSlice v_sub = vh.subslice(qk_off, qk_bytes);
        MetalSlice do_sub = doh.subslice(qk_off, qk_bytes);
        MetalSlice dv_sub = dvh.subslice(qk_off, qk_bytes);

        // Recompute P = softmax(scale * Q @ K^T)
        ctx.gemm_batched(nh, false, true, R, R, D,
                         q_sub, static_cast<size_t>(R) * D,
                         k_sub, static_cast<size_t>(R) * D,
                         P, static_cast<size_t>(R) * R,
                         scale, 0.0f, false);
        EsmcSdpaParams sp{nh, R, seq_id.valid() ? 1 : 0, 0};
        ctx.dispatch_grid("ef2_esmc_attn_softmax", static_cast<uint32_t>(nh * R), 1, 1, tg, 1, 1,
                          {{P, 0}, {seq_id, 1}}, &sp, sizeof(sp), 2);

        // dV = P^T @ dO
        ctx.gemm_batched(nh, true, false, R, D, R,
                         P, static_cast<size_t>(R) * R,
                         do_sub, static_cast<size_t>(R) * D,
                         dv_sub, static_cast<size_t>(R) * D,
                         1.0f, 0.0f, false);

        if (!drop_qk_grad) {
            MetalSlice dq_sub = dqh.subslice(qk_off, qk_bytes);
            MetalSlice dk_sub = dkh.subslice(qk_off, qk_bytes);
            // dP = dO @ V^T -> dS in place
            ctx.gemm_batched(nh, false, true, R, R, D,
                             do_sub, static_cast<size_t>(R) * D,
                             v_sub, static_cast<size_t>(R) * D,
                             dP, static_cast<size_t>(R) * R,
                             1.0f, 0.0f, false);
            ctx.dispatch_grid("ef2_esmc_attn_softmax_bwd", static_cast<uint32_t>(nh * R), 1, 1, tg, 1, 1,
                              {{dP, 0}, {P, 1}}, &sp, sizeof(sp), 2);
            // dQ = scale * dS @ K
            ctx.gemm_batched(nh, false, false, R, D, R,
                             dP, static_cast<size_t>(R) * R,
                             k_sub, static_cast<size_t>(R) * D,
                             dq_sub, static_cast<size_t>(R) * D,
                             scale, 0.0f, false);
            // dK = scale * dS^T @ Q
            ctx.gemm_batched(nh, true, false, R, D, R,
                             dP, static_cast<size_t>(R) * R,
                             q_sub, static_cast<size_t>(R) * D,
                             dk_sub, static_cast<size_t>(R) * D,
                             scale, 0.0f, false);
        }
    }

    HeadsParams hp_dv{R, H, D, dv_ld, dv_off, 1.0f};
    ctx.dispatch_1d("ef2_from_heads", h_elems, 256, {{dvh, 0}, {dqkv_v, 1}}, &hp_dv, sizeof(hp_dv), 2);
    if (!drop_qk_grad) {
        ctx.dispatch_1d("ef2_from_heads", h_elems, 256, {{dqh, 0}, {dq, 1}}, &hp_qk, sizeof(hp_qk), 2);
        ctx.dispatch_1d("ef2_from_heads", h_elems, 256, {{dkh, 0}, {dk, 1}}, &hp_qk, sizeof(hp_qk), 2);
    }
}

struct EsmcBlockSave {
    LnSave l1, lq, lk, l2;
    MetalSlice xn1, qkv, qraw, kraw, q, k, ctx_buf, x1, xn2, h;
};

inline EsmcBlockSave esmc_block_forward(MetalContext& ctx, ChunkedArena& arena,
                                        const EsmcTowerW& t, const EsmcBlockW& b,
                                        const MetalSlice& x0, const MetalSlice& x2,
                                        int R, const MetalSlice& seq_id, const MetalSlice& pos,
                                        const RopeTableBuf& rope_tbl, bool save_for_bwd, bool allow_f16) {
    const int C = t.C, H = t.H, D = t.D, F = t.F;
    const size_t RC = static_cast<size_t>(R) * C;
    const size_t RF = static_cast<size_t>(R) * F;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    EsmcBlockSave s{};
    s.xn1 = arena.alloc<float>(RC);
    s.l1 = ln_fwd(ctx, arena, b.ln1, x0, s.xn1, R, save_for_bwd);
    s.qkv = arena.alloc<float>(RC * 3);
    linear_fwd_opt_f16(ctx, arena, b.qkv, s.xn1, s.qkv, R, allow_f16);

    s.qraw = arena.alloc<float>(RC);
    s.kraw = arena.alloc<float>(RC);
    copy_cols(ctx, s.qkv, 3 * C, 0, s.qraw, C, 0, R, C);
    copy_cols(ctx, s.qkv, 3 * C, C, s.kraw, C, 0, R, C);

    s.q = arena.alloc<float>(RC);
    s.k = arena.alloc<float>(RC);
    s.lq = ln_fwd(ctx, arena, b.qn, s.qraw, s.q, R, save_for_bwd);
    s.lk = ln_fwd(ctx, arena, b.kn, s.kraw, s.k, R, save_for_bwd);
    apply_esmc_rope(ctx, s.q, pos, rope_tbl, R, H, D, C, false);
    apply_esmc_rope(ctx, s.k, pos, rope_tbl, R, H, D, C, false);

    s.ctx_buf = arena.alloc<float>(RC);
    esmc_sdpa_forward(ctx, arena, R, H, D, scale, s.q, s.k, s.qkv, 3 * C, 2 * C, seq_id, s.ctx_buf);

    s.x1 = arena.alloc<float>(RC);
    {
        ArenaScope sc(arena);
        MetalSlice u = arena.alloc<float>(RC);
        linear_fwd_opt_f16(ctx, arena, b.out, s.ctx_buf, u, R, allow_f16);
        add_scaled(ctx, s.x1, x0, u, t.residual, RC);
    }

    s.xn2 = arena.alloc<float>(RC);
    s.l2 = ln_fwd(ctx, arena, b.ln2, s.x1, s.xn2, R, save_for_bwd);
    s.h = arena.alloc<float>(RF * 2);
    linear_fwd_opt_f16(ctx, arena, b.fc1, s.xn2, s.h, R, allow_f16);
    {
        ArenaScope sc(arena);
        MetalSlice g = arena.alloc<float>(RF);
        swiglu_fwd(ctx, s.h, g, R, F);
        MetalSlice u = arena.alloc<float>(RC);
        linear_fwd_opt_f16(ctx, arena, b.fc2, g, u, R, allow_f16);
        add_scaled(ctx, x2, s.x1, u, t.residual, RC);
    }
    return s;
}

inline void esmc_block_backward(MetalContext& ctx, ChunkedArena& arena,
                                const EsmcTowerW& t, const EsmcBlockW& b,
                                const EsmcBlockSave& s,
                                const MetalSlice& dx2, const MetalSlice& dx0,
                                int R, const MetalSlice& seq_id, const MetalSlice& pos,
                                const RopeTableBuf& rope_tbl, bool compat_drop_rope_grad) {
    ArenaScope sc(arena);
    const int C = t.C, H = t.H, D = t.D, F = t.F;
    const size_t RC = static_cast<size_t>(R) * C;
    const size_t RF = static_cast<size_t>(R) * F;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    MetalSlice dx1 = arena.clone_f32(ctx, dx2, RC);
    MetalSlice du = arena.clone_f32(ctx, dx2, RC);
    scale_inplace(ctx, du, t.residual, RC);

    // FFN backward
    {
        ArenaScope fsc(arena);
        MetalSlice dg = arena.alloc<float>(RF);
        linear_bwd_dx(ctx, b.fc2, du, dg, R, false);
        MetalSlice dh = arena.alloc<float>(RF * 2);
        swiglu_bwd(ctx, s.h, dg, dh, R, F);
        MetalSlice dxn2 = arena.alloc<float>(RC);
        linear_bwd_dx(ctx, b.fc1, dh, dxn2, R, false);
        ln_bwd_dx(ctx, b.ln2, s.l2, dxn2, dx1, R, true);
    }

    // Attention backward
    ctx.copy(du, dx1, RC * sizeof(float));
    scale_inplace(ctx, du, t.residual, RC);
    MetalSlice dctx = arena.alloc<float>(RC);
    linear_bwd_dx(ctx, b.out, du, dctx, R, false);

    MetalSlice dqkv = arena.alloc_zeros(ctx, RC * 3);
    MetalSlice dq = compat_drop_rope_grad ? MetalSlice{} : arena.alloc<float>(RC);
    MetalSlice dk = compat_drop_rope_grad ? MetalSlice{} : arena.alloc<float>(RC);
    esmc_sdpa_backward(ctx, arena, R, H, D, scale,
                       s.q, s.k, s.qkv, 3 * C, 2 * C, seq_id, dctx,
                       dq, dk, dqkv, 3 * C, 2 * C, compat_drop_rope_grad);

    if (!compat_drop_rope_grad) {
        apply_esmc_rope(ctx, dq, pos, rope_tbl, R, H, D, C, true);
        apply_esmc_rope(ctx, dk, pos, rope_tbl, R, H, D, C, true);
        MetalSlice dqr = arena.alloc<float>(RC);
        MetalSlice dkr = arena.alloc<float>(RC);
        ln_bwd_dx(ctx, b.qn, s.lq, dq, dqr, R, false);
        ln_bwd_dx(ctx, b.kn, s.lk, dk, dkr, R, false);
        copy_cols(ctx, dqr, C, 0, dqkv, 3 * C, 0, R, C);
        copy_cols(ctx, dkr, C, 0, dqkv, 3 * C, C, R, C);
    }

    MetalSlice dxn1 = arena.alloc<float>(RC);
    linear_bwd_dx(ctx, b.qkv, dqkv, dxn1, R, false);
    ln_bwd_dx(ctx, b.ln1, s.l1, dxn1, dx1, R, true);
    ctx.copy(dx0, dx1, RC * sizeof(float));
}

// ============================================================================
// ESMFold2 Shim, Atom Encoder, ZInit, Trunk (TriMul + SwiGLU Transition), Distogram
// ============================================================================

inline void shim_forward(MetalContext& ctx, ChunkedArena& arena, const ShimW& m,
                         const std::vector<MetalSlice>& states, int R,
                         const MetalSlice& token_to_row, int T, const MetalSlice& lm_z,
                         bool allow_f16) {
    ArenaScope sc(arena);
    const int Cm = m.Cm, P = m.P, S = m.S;
    const size_t RCm = static_cast<size_t>(R) * Cm;

    MetalSlice xmix = arena.alloc_zeros(ctx, RCm);
    {
        ArenaScope lsc(arena);
        MetalSlice xn = arena.alloc<float>(RCm);
        for (int k = 0; k < S; ++k) {
            ln_fwd(ctx, arena, m.norm, states[k], xn, R, false);
            axpy(ctx, xmix, xn, static_cast<float>(m.mix_host[k]), RCm);
        }
    }
    MetalSlice acc = arena.alloc<float>(static_cast<size_t>(R) * P);
    MetalSlice single = arena.alloc<float>(static_cast<size_t>(R) * P);
    linear_fwd_opt_f16(ctx, arena, m.proj, xmix, acc, R, allow_f16);
    linear_fwd(ctx, m.down, acc, single, R);

    MetalSlice z1 = arena.alloc<float>(P);
    MetalSlice zero_row = arena.alloc<float>(P);
    linear_fwd(ctx, m.proj, m.norm.b, z1, 1);
    linear_fwd(ctx, m.down, z1, zero_row, 1);

    MetalSlice s_tok = arena.alloc<float>(static_cast<size_t>(T) * P);
    ScatterTokParams sp{T, P};
    ctx.dispatch_1d("ef2_scatter_tokens", static_cast<size_t>(T) * P, 256,
                    {{single, 0}, {token_to_row, 1}, {zero_row, 2}, {s_tok, 3}}, &sp, sizeof(sp), 4);

    // Pair MLP in 32 MiB row chunks
    int bi = std::max(1, std::min(T, static_cast<int>((32ULL << 20) / (static_cast<size_t>(T) * 2 * P * sizeof(float)))));
    for (int i0 = 0; i0 < T; i0 += bi) {
        ArenaScope bsc(arena);
        int b = std::min(bi, T - i0);
        size_t cells = static_cast<size_t>(b) * T;
        MetalSlice join = arena.alloc<float>(cells * 2 * P);
        PairJoinParams pj{T, i0, b, P};
        ctx.dispatch_1d("ef2_pair_join", cells * P, 256, {{s_tok, 0}, {join, 1}}, &pj, sizeof(pj), 2);
        MetalSlice pre = arena.alloc<float>(cells * P);
        MetalSlice h = arena.alloc<float>(cells * P);
        MetalSlice o = arena.alloc<float>(cells * P);
        linear_fwd_opt_f16(ctx, arena, m.mlp1, join, pre, cells, allow_f16);
        gelu_fwd(ctx, pre, h, cells * P);
        linear_fwd_opt_f16(ctx, arena, m.mlp2, h, o, cells, allow_f16);
        MetalSlice out_sub = lm_z.subslice(static_cast<size_t>(i0) * T * P * sizeof(float),
                                           cells * P * sizeof(float));
        ln_fwd(ctx, arena, m.pair_norm, o, out_sub, cells, false);
    }
}

inline void atom_encoder_forward(MetalContext& ctx, ChunkedArena& arena, const AtomEncoderW& ae,
                                 const MetalSlice& atom_feat, const MetalSlice& atom_mask,
                                 const MetalSlice& valid_atoms, const MetalSlice& cosT, const MetalSlice& sinT,
                                 const MetalSlice& tok_start, const MetalSlice& tok_atoms,
                                 int A, int nValid, int T, int Si, const MetalSlice& s_inputs) {
    ArenaScope sc(arena);
    const int Ca = ae.Ca, Hd = ae.hidden, Ct = ae.Ct;
    const size_t ACa = static_cast<size_t>(A) * Ca;
    const size_t ACt = static_cast<size_t>(A) * Ct;
    const int heads = Ca / 32;
    const int hw = std::min(ae.hw, A);
    const int W = 2 * hw + 1;

    MetalSlice pre = arena.alloc<float>(ACa);
    linear_fwd(ctx, ae.lin, atom_feat, pre, A);
    MetalSlice c0 = arena.alloc<float>(ACa);
    ln_fwd(ctx, arena, ae.norm, pre, c0, A, false);
    MetalSlice sc0 = arena.alloc<float>(ACa);
    silu_fwd(ctx, c0, sc0, ACa);
    MetalSlice x = arena.clone_f32(ctx, c0, ACa);

    uint32_t tg_ca = pick_tg(Ca);
    for (const auto& blk : ae.blocks) {
        ArenaScope bsc(arena);
        MetalSlice mod = arena.alloc<float>(ACa * 6);
        linear_fwd(ctx, blk.adaln, sc0, mod, A);

        MetalSlice xm1 = arena.alloc<float>(ACa);
        RmsModParams rm1{A, Ca, 0, 1};
        ctx.dispatch_grid("ef2_rms_mod_fwd", static_cast<uint32_t>(A), 1, 1, tg_ca, 1, 1,
                          {{x, 0}, {mod, 1}, {xm1, 2}}, &rm1, sizeof(rm1), 3);

        MetalSlice qkv = arena.alloc<float>(ACa * 3);
        linear_fwd(ctx, blk.qkv, xm1, qkv, A);
        AtomQkParams qkp{A, Ca};
        ctx.dispatch_1d("ef2_atom_qk_prep", static_cast<size_t>(A) * 2 * heads, 128,
                        {{qkv, 0}, {cosT, 1}, {sinT, 2}}, &qkp, sizeof(qkp), 3);

        MetalSlice P = arena.alloc<float>(static_cast<size_t>(heads) * std::max(1, nValid) * W);
        MetalSlice ctx_a = arena.alloc_zeros(ctx, ACa);
        if (nValid > 0) {
            SwaParams swp{nValid, hw, Ca, 1.0f / std::sqrt(32.0f)};
            ctx.dispatch_1d("ef2_swa_scores", static_cast<size_t>(heads) * nValid, 128,
                            {{qkv, 0}, {valid_atoms, 1}, {P, 2}}, &swp, sizeof(swp), 3);
            ctx.dispatch_1d("ef2_swa_apply", static_cast<size_t>(heads) * nValid * 32, 256,
                            {{qkv, 0}, {valid_atoms, 1}, {P, 2}, {ctx_a, 3}}, &swp, sizeof(swp), 4);
        }

        MetalSlice g = arena.alloc<float>(ACa);
        linear_fwd(ctx, blk.gate, xm1, g, A);
        MetalSlice cg = arena.alloc<float>(ACa);
        ctx.dispatch_1d("ef2_atom_gate_live", ACa, 256,
                        {{ctx_a, 0}, {g, 1}, {atom_mask, 2}, {cg, 3}}, &qkp, sizeof(qkp), 4);

        MetalSlice att = arena.alloc<float>(ACa);
        linear_fwd(ctx, blk.out, cg, att, A);
        AtomGatedAddParams ga1{A, Ca, 2, 0};
        ctx.dispatch_1d("ef2_atom_gated_add", ACa, 256, {{x, 0}, {mod, 1}, {att, 2}}, &ga1, sizeof(ga1), 3);

        MetalSlice xm2 = arena.alloc<float>(ACa);
        RmsModParams rm2{A, Ca, 3, 4};
        ctx.dispatch_grid("ef2_rms_mod_fwd", static_cast<uint32_t>(A), 1, 1, tg_ca, 1, 1,
                          {{x, 0}, {mod, 1}, {xm2, 2}}, &rm2, sizeof(rm2), 3);

        MetalSlice h = arena.alloc<float>(static_cast<size_t>(A) * 2 * Hd);
        linear_fwd(ctx, blk.up, xm2, h, A);
        MetalSlice sg = arena.alloc<float>(static_cast<size_t>(A) * Hd);
        swiglu_fwd(ctx, h, sg, A, Hd);
        MetalSlice ff = arena.alloc<float>(ACa);
        linear_fwd(ctx, blk.down, sg, ff, A);
        AtomGatedAddParams ga2{A, Ca, 5, 0};
        ctx.dispatch_1d("ef2_atom_gated_add", ACa, 256, {{x, 0}, {mod, 1}, {ff, 2}}, &ga2, sizeof(ga2), 3);
    }

    MetalSlice tok_pre = arena.alloc<float>(ACt);
    linear_fwd(ctx, ae.to_token, x, tok_pre, A);
    relu_out(ctx, tok_pre, tok_pre, ACt);

    PoolParams pp{T, Ct, Si, 0};
    ctx.dispatch_1d("ef2_atom_pool_to_sinputs", static_cast<size_t>(T) * Ct, 256,
                    {{tok_pre, 0}, {tok_start, 1}, {tok_atoms, 2}, {s_inputs, 3}}, &pp, sizeof(pp), 4);
}

struct TriMulSave {
    LnSave ln_in, ln_c;
    MetalSlice xn, proj, gate, A, B, center, cn, og;
    int T = 0;
};

inline TriMulSave trimul_forward(MetalContext& ctx, ChunkedArena& arena, const TriMulW& m,
                                 const MetalSlice& pair, const MetalSlice& out, int T, bool save_for_bwd) {
    const size_t TT = static_cast<size_t>(T) * T;
    const int I = m.I, I2 = 2 * I;

    TriMulSave s{};
    s.T = T;
    s.xn = arena.alloc<float>(TT * m.C);
    s.ln_in = ln_fwd(ctx, arena, m.ln_in, pair, s.xn, TT, save_for_bwd);
    s.proj = arena.alloc<float>(TT * I2);
    s.gate = arena.alloc<float>(TT * I2);
    linear_fwd(ctx, m.proj, s.xn, s.proj, TT);
    linear_fwd(ctx, m.gate, s.xn, s.gate, TT);
    sigmoid_inplace(ctx, s.gate, TT * I2);

    s.A = arena.alloc<float>(static_cast<size_t>(I) * TT);
    s.B = arena.alloc<float>(static_cast<size_t>(I) * TT);
    s.center = arena.alloc<float>(TT * I);
    s.cn = arena.alloc<float>(TT * I);
    s.og = arena.alloc<float>(TT * m.C);

    {
        ArenaScope sc(arena);
        TriChanParams tp{TT, I, 0};
        uint32_t gx2 = static_cast<uint32_t>((I2 + 31) / 32);
        uint32_t gx1 = static_cast<uint32_t>((I + 31) / 32);
        uint32_t gy = static_cast<uint32_t>((TT + 31) / 32);
        ctx.dispatch_grid("ef2_tri_split_ab_tiled", gx2, gy, 1, 32, 8, 1,
                          {{s.proj, 0}, {s.gate, 1}, {s.A, 2}, {s.B, 3}}, &tp, sizeof(tp), 4);
        MetalSlice ccm = arena.alloc<float>(static_cast<size_t>(I) * TT);
        if (m.outgoing) {
            // O_c = A_c @ B_c^T  (ikc,jkc->ijc)
            ctx.gemm_batched(I, false, true, T, T, T, s.A, TT, s.B, TT, ccm, TT, 1.0f, 0.0f, false);
        } else {
            // Biohub incoming (swap_ab=true): O_c = A_c^T @ B_c  (kic,kjc->ijc)
            ctx.gemm_batched(I, true, false, T, T, T, s.A, TT, s.B, TT, ccm, TT, 1.0f, 0.0f, false);
        }
        ctx.dispatch_grid("ef2_tri_merge_center_tiled", gx1, gy, 1, 32, 8, 1,
                          {{ccm, 0}, {s.center, 1}}, &tp, sizeof(tp), 2);
    }

    s.ln_c = ln_fwd(ctx, arena, m.ln_center, s.center, s.cn, TT, save_for_bwd);
    linear_fwd(ctx, m.out, s.cn, out, TT);
    linear_fwd(ctx, m.gating, s.xn, s.og, TT);
    sigmoid_inplace(ctx, s.og, TT * m.C);
    mul_out(ctx, out, out, s.og, TT * m.C);
    return s;
}

inline void trimul_backward(MetalContext& ctx, ChunkedArena& arena, const TriMulW& m,
                            const TriMulSave& s, const MetalSlice& dout, const MetalSlice& dpair) {
    ArenaScope sc(arena);
    const int T = s.T, I = m.I, I2 = 2 * I;
    const size_t TT = static_cast<size_t>(T) * T;

    MetalSlice pre = arena.alloc<float>(TT * m.C);
    linear_fwd(ctx, m.out, s.cn, pre, TT);
    MetalSlice dpre = arena.alloc<float>(TT * m.C);
    MetalSlice dgl = arena.alloc<float>(TT * m.C);
    gate_bwd(ctx, dout, pre, s.og, dpre, dgl, TT * m.C);

    MetalSlice dxn = arena.alloc<float>(TT * m.C);
    linear_bwd_dx(ctx, m.gating, dgl, dxn, TT, false);

    MetalSlice dcn = arena.alloc<float>(TT * I);
    linear_bwd_dx(ctx, m.out, dpre, dcn, TT, false);

    MetalSlice dcenter = arena.alloc<float>(TT * I);
    ln_bwd_dx(ctx, m.ln_center, s.ln_c, dcn, dcenter, TT, false);

    TriChanParams tp{TT, I, 0};
    uint32_t gx1 = static_cast<uint32_t>((I + 31) / 32);
    uint32_t gx2 = static_cast<uint32_t>((I2 + 31) / 32);
    uint32_t gy = static_cast<uint32_t>((TT + 31) / 32);
    MetalSlice dccm = arena.alloc<float>(static_cast<size_t>(I) * TT);
    ctx.dispatch_grid("ef2_tri_split_dcenter_tiled", gx1, gy, 1, 32, 8, 1,
                      {{dcenter, 0}, {dccm, 1}}, &tp, sizeof(tp), 2);

    MetalSlice dA = arena.alloc<float>(static_cast<size_t>(I) * TT);
    MetalSlice dB = arena.alloc<float>(static_cast<size_t>(I) * TT);
    if (m.outgoing) {
        // O = A @ B^T => dA = dO @ B, dB = dO^T @ A
        ctx.gemm_batched(I, false, false, T, T, T, dccm, TT, s.B, TT, dA, TT, 1.0f, 0.0f, false);
        ctx.gemm_batched(I, true, false, T, T, T, dccm, TT, s.A, TT, dB, TT, 1.0f, 0.0f, false);
    } else {
        // O = A^T @ B => dA = B @ dO^T, dB = A @ dO
        ctx.gemm_batched(I, false, true, T, T, T, s.B, TT, dccm, TT, dA, TT, 1.0f, 0.0f, false);
        ctx.gemm_batched(I, false, false, T, T, T, s.A, TT, dccm, TT, dB, TT, 1.0f, 0.0f, false);
    }

    MetalSlice dproj = arena.alloc<float>(TT * I2);
    MetalSlice dgp = arena.alloc<float>(TT * I2);
    ctx.dispatch_grid("ef2_tri_merge_gate_bwd_tiled", gx2, gy, 1, 32, 8, 1,
                      {{dA, 0}, {dB, 1}, {s.proj, 2}, {s.gate, 3}, {dproj, 4}, {dgp, 5}}, &tp, sizeof(tp), 6);

    linear_bwd_dx(ctx, m.proj, dproj, dxn, TT, true);
    linear_bwd_dx(ctx, m.gate, dgp, dxn, TT, true);
    ln_bwd_dx(ctx, m.ln_in, s.ln_in, dxn, dpair, TT, true);
}

struct GtSave {
    LnSave ln;
    MetalSlice xn, h;
    size_t rows = 0;
};

inline GtSave pair_trans_forward(MetalContext& ctx, ChunkedArena& arena, const PairTransW& t,
                                 const MetalSlice& x, const MetalSlice& out_accum, size_t rows, bool save_for_bwd) {
    GtSave s{};
    s.rows = rows;
    s.xn = arena.alloc<float>(rows * t.C);
    s.ln = ln_fwd(ctx, arena, t.ln, x, s.xn, rows, save_for_bwd);
    s.h = arena.alloc<float>(rows * 2 * t.F);
    linear_fwd(ctx, t.t1, s.xn, s.h, rows);
    {
        ArenaScope sc(arena);
        MetalSlice g = arena.alloc<float>(rows * t.F);
        swiglu_fwd(ctx, s.h, g, rows, t.F);
        linear_fwd(ctx, t.t2, g, out_accum, rows, 1.0f);
    }
    return s;
}

inline void pair_trans_backward(MetalContext& ctx, ChunkedArena& arena, const PairTransW& t,
                                const GtSave& s, const MetalSlice& dout, const MetalSlice& dx) {
    ArenaScope sc(arena);
    const size_t rows = s.rows;
    MetalSlice dg = arena.alloc<float>(rows * t.F);
    linear_bwd_dx(ctx, t.t2, dout, dg, rows, false);
    MetalSlice dh = arena.alloc<float>(rows * 2 * t.F);
    swiglu_bwd(ctx, s.h, dg, dh, rows, t.F);
    MetalSlice dxn = arena.alloc<float>(rows * t.C);
    linear_bwd_dx(ctx, t.t1, dh, dxn, rows, false);
    ln_bwd_dx(ctx, t.ln, s.ln, dxn, dx, rows, true);
}

struct PairBlockSave {
    TriMulSave t_out, t_in;
    GtSave gt;
};

inline void pair_block_forward_inplace(MetalContext& ctx, ChunkedArena& arena,
                                       const TrunkBlockW& blk, const MetalSlice& z, int T, int P) {
    ArenaScope sc(arena);
    const size_t TTP = static_cast<size_t>(T) * T * P;
    MetalSlice u = arena.alloc<float>(TTP);
    {
        ArenaScope s1(arena);
        trimul_forward(ctx, arena, blk.tri_out, z, u, T, false);
        add_inplace(ctx, z, u, TTP);
    }
    {
        ArenaScope s2(arena);
        trimul_forward(ctx, arena, blk.tri_in, z, u, T, false);
        add_inplace(ctx, z, u, TTP);
    }
    {
        ArenaScope s3(arena);
        pair_trans_forward(ctx, arena, blk.pair_trans, z, z, static_cast<size_t>(T) * T, false);
    }
}

inline PairBlockSave pair_block_forward_save(MetalContext& ctx, ChunkedArena& arena,
                                             const TrunkBlockW& blk, const MetalSlice& z0, int T, int P) {
    const size_t TTP = static_cast<size_t>(T) * T * P;
    PairBlockSave bs{};
    MetalSlice z1 = arena.clone_f32(ctx, z0, TTP);
    {
        MetalSlice u = arena.alloc<float>(TTP);
        bs.t_out = trimul_forward(ctx, arena, blk.tri_out, z0, u, T, true);
        add_inplace(ctx, z1, u, TTP);
    }
    MetalSlice z2 = arena.clone_f32(ctx, z1, TTP);
    {
        MetalSlice u = arena.alloc<float>(TTP);
        bs.t_in = trimul_forward(ctx, arena, blk.tri_in, z1, u, T, true);
        add_inplace(ctx, z2, u, TTP);
    }
    MetalSlice z3 = arena.clone_f32(ctx, z2, TTP);
    bs.gt = pair_trans_forward(ctx, arena, blk.pair_trans, z2, z3, static_cast<size_t>(T) * T, true);
    return bs;
}

inline void pair_block_backward(MetalContext& ctx, ChunkedArena& arena,
                                const TrunkBlockW& blk, const PairBlockSave& bs,
                                const MetalSlice& dz) {
    pair_trans_backward(ctx, arena, blk.pair_trans, bs.gt, dz, dz);
    trimul_backward(ctx, arena, blk.tri_in, bs.t_in, dz, dz);
    trimul_backward(ctx, arena, blk.tri_out, bs.t_out, dz, dz);
}

}  // namespace

// ============================================================================
// Ef2InvEngine::Impl
// ============================================================================

struct Ef2InvEngine::Impl {
    MetalContext ctx;
    ChunkedArena arena;
    RopeTableBuf rope_tbl;
    Ef2InvModelInfo info;
    EsmcTowerW esmc;
    std::vector<std::unique_ptr<TrunkBundle>> trunks;

    MetalBuffer bin_dist_buf;
    std::vector<float> h_bin_dist;
    bool loaded = false;
    bool shaders_registered = false;
    bool registered_exact_math = true;

    void ensure_shaders(bool exact_math) {
        if (!shaders_registered || registered_exact_math != exact_math) {
            ctx.register_source("ef2inv_metal", vprot::metal::EF2INV_METAL_MSL, exact_math);
            shaders_registered = true;
            registered_exact_math = exact_math;
        }
    }

    MetalSlice bin_dist_slice() const {
        return MetalSlice{bin_dist_buf.mtl_buf, bin_dist_buf.cpu_ptr, 0, bin_dist_buf.bytes};
    }

    void load_esmc(const std::string& path, bool fast_mode) {
        esmc.slab.load(path, /*build_f16_2d_shadow=*/fast_mode);
        int n_layers = 0;
        while (esmc.slab.has("blocks/" + std::to_string(n_layers) + "/qkv/weights")) ++n_layers;
        int C = static_cast<int>(esmc.slab.get("final_norm/scale").shape[0]);
        int F = static_cast<int>(esmc.slab.get("blocks/0/fc2/weights").shape[0]);
        int V = static_cast<int>(esmc.slab.get("embed/weights").shape[0]);

        esmc.C = C;
        esmc.H = C / 64;
        esmc.D = 64;
        esmc.F = F;
        esmc.layers = n_layers;
        esmc.vocab = V;
        esmc.residual = static_cast<float>(1.0 / std::sqrt(static_cast<double>(n_layers) / 36.0));
        esmc.rope_base = 10000.0;
        esmc.embed = esmc.slab.f32("embed/weights", static_cast<size_t>(V) * C);

        auto get_ln = [&](const std::string& p, int dim, bool has_offset) -> LayerNormW {
            LayerNormW ln;
            ln.C = dim;
            ln.eps = 1e-5f;
            ln.g = esmc.slab.f32(p + "/scale", dim);
            if (has_offset) ln.b = esmc.slab.f32(p + "/offset", dim);
            return ln;
        };
        auto get_lin = [&](const std::string& p, int K, int N, bool bias) -> LinearW {
            LinearW l;
            l.K = K;
            l.N = N;
            l.has_bias = bias;
            l.w = esmc.slab.f32(p + "/weights", static_cast<size_t>(K) * N);
            l.w16 = esmc.slab.f16_opt(p + "/weights");
            if (bias) l.b = esmc.slab.f32(p + "/bias", N);
            return l;
        };

        esmc.blocks.resize(n_layers);
        for (int l = 0; l < n_layers; ++l) {
            std::string B = "blocks/" + std::to_string(l) + "/";
            auto& bk = esmc.blocks[l];
            bk.ln1 = get_ln(B + "attn_norm", C, true);
            bk.qkv = get_lin(B + "qkv", C, 3 * C, false);
            bk.qn = get_ln(B + "q_norm", C, false);
            bk.kn = get_ln(B + "k_norm", C, false);
            bk.out = get_lin(B + "attn_out", C, C, false);
            bk.ln2 = get_ln(B + "ffn_norm", C, true);
            bk.fc1 = get_lin(B + "fc1", C, 2 * F, false);
            bk.fc2 = get_lin(B + "fc2", F, C, false);
        }
        esmc.final_norm = get_ln("final_norm", C, false);
        esmc.has_head = esmc.slab.has("head/out/weights");
        if (esmc.has_head) {
            esmc.head_dense = get_lin("head/dense", C, C, true);
            esmc.head_ln = get_ln("head/norm", C, true);
            esmc.head_out = get_lin("head/out", C, V, true);
        }

        info.esmc_layers = n_layers;
        info.esmc_dim = C;
        info.esmc_heads = C / 64;
        info.esmc_ffn = F;
        info.esmc_vocab = V;
    }

    void load_trunk(const std::string& path, bool fast_mode) {
        auto tb = std::make_unique<TrunkBundle>();
        tb->slab.load(path, /*build_f16_2d_shadow=*/fast_mode);

        int P = static_cast<int>(tb->slab.get("distogram/weights").shape[0]);
        int B = static_cast<int>(tb->slab.get("distogram/weights").shape[1]);
        int Si = static_cast<int>(tb->slab.get("featuriser/zInit1").shape[0]);
        int Cm = static_cast<int>(tb->slab.get("lm/norm/scale").shape[0]);
        int S = static_cast<int>(tb->slab.get("lm/combine").shape[0]);
        int Ca = static_cast<int>(tb->slab.get("atom/norm/scale").shape[0]);
        int Ct = static_cast<int>(tb->slab.get("atom/toToken").shape[1]);
        int atom_hidden = static_cast<int>(tb->slab.get("atom/blocks/0/ffnDown").shape[0]);
        int n_atom_blocks = 0;
        while (tb->slab.has("atom/blocks/" + std::to_string(n_atom_blocks) + "/qkv")) ++n_atom_blocks;
        int n_blocks = 0;
        while (tb->slab.has("blocks/" + std::to_string(n_blocks) + "/pairTransition/transition1")) ++n_blocks;
        int pf = static_cast<int>(tb->slab.get("blocks/0/pairTransition/transition2").shape[0]) / P;

        auto get_ln = [&](const std::string& scale_k, const std::string& off_k, int dim) -> LayerNormW {
            LayerNormW ln;
            ln.C = dim;
            ln.eps = 1e-5f;
            ln.g = tb->slab.f32(scale_k, dim);
            ln.b = tb->slab.f32(off_k, dim);
            return ln;
        };
        auto get_lin = [&](const std::string& w_k, const std::string& b_k, int K, int N, bool bias) -> LinearW {
            LinearW l;
            l.K = K;
            l.N = N;
            l.has_bias = bias;
            l.w = tb->slab.f32(w_k, static_cast<size_t>(K) * N);
            l.w16 = tb->slab.f16_opt(w_k);
            if (bias) l.b = tb->slab.f32(b_k, N);
            return l;
        };

        // 1. Shim
        tb->shim.Cm = Cm;
        tb->shim.P = P;
        tb->shim.S = S;
        tb->shim.combine = tb->slab.f32("lm/combine", S);
        {
            const float* c = tb->shim.combine.ptr<float>();
            double mx = -1e300, sum = 0.0;
            tb->shim.mix_host.resize(S);
            for (int k = 0; k < S; ++k) mx = std::max(mx, static_cast<double>(c[k]));
            for (int k = 0; k < S; ++k) {
                tb->shim.mix_host[k] = std::exp(static_cast<double>(c[k]) - mx);
                sum += tb->shim.mix_host[k];
            }
            for (double& v : tb->shim.mix_host) v /= sum;
        }
        tb->shim.norm = get_ln("lm/norm/scale", "lm/norm/offset", Cm);
        tb->shim.proj = get_lin("lm/projection/weights", "", Cm, P, false);
        tb->shim.down = get_lin("lm/downproject/weights", "lm/downproject/bias", P, P, true);
        tb->shim.mlp1 = get_lin("lm/pair_mlp_1/weights", "lm/pair_mlp_1/bias", 2 * P, P, true);
        tb->shim.mlp2 = get_lin("lm/pair_mlp_2/weights", "lm/pair_mlp_2/bias", P, P, true);
        tb->shim.pair_norm = get_ln("lm/pair_norm/scale", "lm/pair_norm/offset", P);

        // 2. Atom Encoder
        tb->atom.Ca = Ca;
        tb->atom.hidden = atom_hidden;
        tb->atom.hw = 64;
        tb->atom.Ct = Ct;
        tb->atom.lin = get_lin("atom/linear", "", 389, Ca, false);
        tb->atom.norm = get_ln("atom/norm/scale", "atom/norm/offset", Ca);
        tb->atom.to_token = get_lin("atom/toToken", "", Ca, Ct, false);
        tb->atom.blocks.resize(n_atom_blocks);
        for (int b = 0; b < n_atom_blocks; ++b) {
            std::string bp = "atom/blocks/" + std::to_string(b) + "/";
            auto& ab = tb->atom.blocks[b];
            ab.adaln = get_lin(bp + "adaln", "", Ca, 6 * Ca, false);
            ab.qkv = get_lin(bp + "qkv", "", Ca, 3 * Ca, false);
            ab.gate = get_lin(bp + "attnGate", "", Ca, Ca, false);
            ab.out = get_lin(bp + "attnOut", "", Ca, Ca, false);
            ab.up = get_lin(bp + "ffnUp", "", Ca, 2 * atom_hidden, false);
            ab.down = get_lin(bp + "ffnDown", "", atom_hidden, Ca, false);
        }

        // 3. ZInit & Recycle
        tb->zinit.Si = Si;
        tb->zinit.P = P;
        tb->zinit.z1 = get_lin("featuriser/zInit1", "", Si, P, false);
        tb->zinit.z2 = get_lin("featuriser/zInit2", "", Si, P, false);
        tb->zinit.rel = get_lin("featuriser/relPos", "", 139, P, false);
        tb->zinit.bond = tb->slab.f32("featuriser/tokenBonds", P);
        tb->rec_norm = get_ln("recycle/norm/scale", "recycle/norm/offset", P);
        tb->rec_proj = get_lin("recycle/projection", "", P, P, false);

        // 4. Trunk Blocks
        tb->blocks.resize(n_blocks);
        for (int b = 0; b < n_blocks; ++b) {
            std::string bp = "blocks/" + std::to_string(b) + "/";
            auto load_tm = [&](const std::string& sub, bool outgoing, bool swap_ab) -> TriMulW {
                std::string sp = bp + sub + "/";
                TriMulW tm;
                tm.C = P;
                tm.I = P;
                tm.outgoing = outgoing;
                tm.swap_ab = swap_ab;
                tm.ln_in = get_ln(sp + "leftNormInputScale", sp + "leftNormInputOffset", P);
                tm.ln_center = get_ln(sp + "centerNormScale", sp + "centerNormOffset", P);
                tm.proj = get_lin(sp + "projection", "", P, 2 * P, false);
                tm.gate = get_lin(sp + "gate", "", P, 2 * P, false);
                tm.out = get_lin(sp + "outputProjection", "", P, P, false);
                tm.gating = get_lin(sp + "gatingLinear", "", P, P, false);
                return tm;
            };
            tb->blocks[b].tri_out = load_tm("triangleMultiplicationOutgoing", true, false);
            tb->blocks[b].tri_in = load_tm("triangleMultiplicationIncoming", false, true);
            auto& pt = tb->blocks[b].pair_trans;
            pt.C = P;
            pt.F = P * pf;
            pt.ln = get_ln(bp + "pairTransition/inputLayerNormScale", bp + "pairTransition/inputLayerNormOffset", P);
            pt.t1 = get_lin(bp + "pairTransition/transition1", "", P, 2 * P * pf, false);
            pt.t2 = get_lin(bp + "pairTransition/transition2", "", P * pf, P, false);
        }

        // 5. Distogram
        tb->disto = get_lin("distogram/weights", "distogram/bias", P, B, true);
        tb->P = P;
        tb->B = B;
        tb->Si = Si;
        tb->pf = pf;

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

    // Structure branch forward (+ optional exact FP32 backward -> d_logits_out [L_b * 20]).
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
        const int P = tb.P, B = tb.B, Si = tb.Si;
        const int loops = num_loops + 1;
        const size_t TT = static_cast<size_t>(T) * T;
        const size_t TTP = TT * P;
        const size_t TTB = TT * B;
        const bool allow_fwd_only_f16 = info.fast_mode;

        rope_tbl.ensure(feat.R_lm + 4, esmc.D, esmc.rope_base);
        arena.reset();

        // Prepare host inputs directly in shared Metal buffers (zero-copy unified memory!)
        MetalSlice d_logits = arena.alloc<float>(static_cast<size_t>(L_b) * 20);
        MetalSlice d_probs = arena.alloc<float>(static_cast<size_t>(L_b) * 20);
        std::memcpy(d_logits.ptr<float>(), logits.data(), static_cast<size_t>(L_b) * 20 * sizeof(float));

        MetalSlice d_lm_ids = arena.alloc<int32_t>(feat.R_lm);
        MetalSlice d_lm_seq = arena.alloc<int32_t>(feat.R_lm);
        MetalSlice d_t2r = arena.alloc<int32_t>(T);
        std::memcpy(d_lm_ids.ptr<int32_t>(), feat.lm_ids.data(), feat.R_lm * sizeof(int32_t));
        std::memcpy(d_lm_seq.ptr<int32_t>(), feat.lm_seq_id.data(), feat.R_lm * sizeof(int32_t));
        std::memcpy(d_t2r.ptr<int32_t>(), feat.token_to_lm_row.data(), T * sizeof(int32_t));

        std::vector<int32_t> h_tgt_aa(L_t);
        for (int i = 0; i < L_t; ++i) {
            int lm_id = feat.lm_ids[1 + i];
            char aa = (lm_id >= ESM_AA_OFFSET && lm_id < ESM_AA_OFFSET + 20) ? ESM_AA_20[lm_id - ESM_AA_OFFSET] : 'A';
            int fi = aa_to_ft_idx(aa);
            h_tgt_aa[i] = fi >= 0 ? fi : 0;
        }
        MetalSlice d_tgt_aa = arena.alloc<int32_t>(std::max(1, L_t));
        if (L_t > 0) std::memcpy(d_tgt_aa.ptr<int32_t>(), h_tgt_aa.data(), L_t * sizeof(int32_t));

        MetalSlice d_ri = arena.alloc<int32_t>(T);
        MetalSlice d_asym = arena.alloc<int32_t>(T);
        MetalSlice d_sym = arena.alloc<int32_t>(T);
        MetalSlice d_ent = arena.alloc<int32_t>(T);
        MetalSlice d_ti = arena.alloc<int32_t>(T);
        std::memcpy(d_ri.ptr<int32_t>(), feat.residue_index.data(), T * sizeof(int32_t));
        std::memcpy(d_asym.ptr<int32_t>(), feat.asym_id.data(), T * sizeof(int32_t));
        std::memcpy(d_sym.ptr<int32_t>(), feat.sym_id.data(), T * sizeof(int32_t));
        std::memcpy(d_ent.ptr<int32_t>(), feat.entity_id.data(), T * sizeof(int32_t));
        std::memcpy(d_ti.ptr<int32_t>(), feat.token_index.data(), T * sizeof(int32_t));

        // Masks for structural losses
        std::vector<uint8_t> h_binder(T, 0), h_target(T, 0), h_epi(T, 0);
        for (int i = 0; i < L_t; ++i) h_target[i] = 1;
        for (int i = L_t; i < T; ++i) h_binder[i] = 1;
        for (int hi : hotspot_idx) {
            if (hi >= 0 && hi < L_t) h_epi[hi] = 1;
        }
        MetalSlice d_binder = arena.alloc<uint8_t>(T);
        MetalSlice d_target = arena.alloc<uint8_t>(T);
        MetalSlice d_epi = arena.alloc<uint8_t>(T);
        std::memcpy(d_binder.ptr<uint8_t>(), h_binder.data(), T);
        std::memcpy(d_target.ptr<uint8_t>(), h_target.data(), T);
        std::memcpy(d_epi.ptr<uint8_t>(), h_epi.data(), T);

        // AtomEncoder host inputs MUST be allocated & uploaded BEFORE ctx.begin_batch()
        // so they never alias uncommitted GPU ESMC/Shim arena buffers!
        const int A = feat.A;
        MetalSlice d_afeat = arena.alloc<float>(static_cast<size_t>(A) * 389);
        MetalSlice d_amask = arena.alloc<float>(A);
        MetalSlice d_valid = arena.alloc<int32_t>(std::max<size_t>(1, feat.valid_atoms.size()));
        MetalSlice d_cosT = arena.alloc<float>(static_cast<size_t>(A) * 16);
        MetalSlice d_sinT = arena.alloc<float>(static_cast<size_t>(A) * 16);
        MetalSlice d_tstart = arena.alloc<int32_t>(T + 1);
        MetalSlice d_tatoms = arena.alloc<int32_t>(A);
        std::memcpy(d_afeat.ptr<float>(), feat.atom_feat.data(), static_cast<size_t>(A) * 389 * sizeof(float));
        std::memcpy(d_amask.ptr<float>(), feat.atom_mask.data(), A * sizeof(float));
        if (!feat.valid_atoms.empty()) {
            std::memcpy(d_valid.ptr<int32_t>(), feat.valid_atoms.data(), feat.valid_atoms.size() * sizeof(int32_t));
        }
        std::memcpy(d_cosT.ptr<float>(), feat.cosT.data(), static_cast<size_t>(A) * 16 * sizeof(float));
        std::memcpy(d_sinT.ptr<float>(), feat.sinT.data(), static_cast<size_t>(A) * 16 * sizeof(float));
        std::memcpy(d_tstart.ptr<int32_t>(), feat.tok_start.data(), (T + 1) * sizeof(int32_t));
        std::memcpy(d_tatoms.ptr<int32_t>(), feat.tok_atoms.data(), A * sizeof(int32_t));

        // Persistent tensors needed across forward -> backward
        MetalSlice d_sIn = arena.alloc<float>(static_cast<size_t>(T) * Si);
        MetalSlice d_zi = arena.alloc<float>(TTP);
        std::vector<MetalSlice> zPrev(loops), zIn(loops);
        MetalSlice d_z = arena.alloc<float>(TTP);
        MetalSlice d_dgram = arena.alloc<float>(TTB);
        MetalSlice d_ddgram = compute_grad ? arena.alloc<float>(TTB) : MetalSlice{};
        MetalSlice d_row_intra = arena.alloc<float>(T);
        MetalSlice d_row_inter = arena.alloc<float>(T);
        MetalSlice d_row_epi = arena.alloc<float>(T);
        MetalSlice d_esq = arena.alloc<float>(static_cast<size_t>(L_b) * L_b);

        float inv_T = 1.0f / temperature;

        // ===== GPU PHASE 1: Full Structure Forward + Losses Forward (+ non-glob Loss Backwards) =====
        // Periodic flush_batch() commits keep every MTLCommandBuffer short (<200ms) for macOS GPU watchdog safety.
        ctx.begin_batch();

        // 0. Softmax(logits / T)
        {
            SoftmaxTempParams sp{L_b, inv_T};
            ctx.dispatch_1d("ef2_softmax_temp_fwd", L_b, 256, {{d_logits, 0}, {d_probs, 1}}, &sp, sizeof(sp), 2);
        }

        // 1. Discrete ESMC forward -> hidden states -> Shim -> d_lmZ
        MetalSlice d_lmZ = arena.alloc<float>(TTP);
        {
            ArenaScope esmc_sc(arena);
            const size_t RC = static_cast<size_t>(feat.R_lm) * esmc.C;
            std::vector<MetalSlice> states(esmc.layers + 1);
            for (int l = 0; l <= esmc.layers; ++l) states[l] = arena.alloc<float>(RC);

            EmbedParams ep{feat.R_lm, esmc.C, esmc.vocab, 0};
            ctx.dispatch_1d("ef2_embed_lookup", RC, 256,
                            {{d_lm_ids, 0}, {esmc.embed, 1}, {states[0], 2}}, &ep, sizeof(ep), 3);

            MetalSlice empty_pos{};
            for (int l = 0; l < esmc.layers; ++l) {
                ArenaScope bsc(arena);
                esmc_block_forward(ctx, arena, esmc, esmc.blocks[l], states[l], states[l + 1],
                                   feat.R_lm, d_lm_seq, empty_pos, rope_tbl, /*save_for_bwd=*/false,
                                   /*allow_f16=*/allow_fwd_only_f16);
                if ((l + 1) % 4 == 0) flush_batch(ctx);
            }
            // Note: states[layers] is replaced by final_norm(states[layers]) to match oracle states[0..L-1] + out
            MetalSlice final_out = arena.alloc<float>(RC);
            ln_fwd(ctx, arena, esmc.final_norm, states[esmc.layers], final_out, feat.R_lm, false);
            states[esmc.layers] = final_out;

            shim_forward(ctx, arena, tb.shim, states, feat.R_lm, d_t2r, T, d_lmZ, allow_fwd_only_f16);
            flush_batch(ctx);
        }
        if (lm_dropout > 0.0f) {
            DropoutParams dp{TTP, drop_seed, 7777ULL, lm_dropout, 0};
            ctx.dispatch_1d("ef2_dropout_hash", TTP, 256, {{d_lmZ, 0}, {d_lmZ, 1}}, &dp, sizeof(dp), 2);
        }

        // 2. Atom Attention Encoder -> s_inputs[:, :Ct] + splice soft aatype
        ctx.fill_zero(d_sIn, static_cast<size_t>(T) * Si * sizeof(float));
        atom_encoder_forward(ctx, arena, tb.atom, d_afeat, d_amask, d_valid, d_cosT, d_sinT,
                             d_tstart, d_tatoms, A, static_cast<int>(feat.valid_atoms.size()), T, Si, d_sIn);
        {
            SpliceParams sp{L_t, L_b, tb.atom.Ct, Si};
            ctx.dispatch_1d("ef2_splice_soft_aatype", static_cast<size_t>(T) * FT_NUM_RES_TYPES, 256,
                            {{d_tgt_aa, 0}, {d_probs, 1}, {d_sIn, 2}}, &sp, sizeof(sp), 3);
        }

        // 3. ZInit
        {
            ArenaScope zsc(arena);
            MetalSlice rows = arena.alloc<float>(static_cast<size_t>(T) * P);
            MetalSlice cols = arena.alloc<float>(static_cast<size_t>(T) * P);
            linear_fwd(ctx, tb.zinit.z1, d_sIn, rows, T);
            linear_fwd(ctx, tb.zinit.z2, d_sIn, cols, T);
            OuterSumParams osp{T, P, 0, 1};
            MetalSlice empty_sl{};
            ctx.dispatch_1d("ef2_outer_sum", TTP, 256,
                            {{rows, 0}, {cols, 1}, {empty_sl, 2}, {tb.zinit.bond, 3}, {d_lmZ, 4}, {d_zi, 5}},
                            &osp, sizeof(osp), 6);
            MetalSlice oh = arena.alloc<float>(TT * 139);
            RelPosParams rpp{T, 0};
            ctx.dispatch_1d("ef2_rel_onehot", TT * 139, 256,
                            {{d_ri, 0}, {d_asym, 1}, {d_sym, 2}, {d_ent, 3}, {d_ti, 4}, {oh, 5}},
                            &rpp, sizeof(rpp), 6);
            linear_fwd(ctx, tb.zinit.rel, oh, d_zi, TT, 1.0f);
        }
        flush_batch(ctx);

        // 4. FoldingTrunk recycle loops (strict FP32)
        zPrev[0] = arena.alloc_zeros(ctx, TTP);
        for (int l = 0; l < loops; ++l) {
            zIn[l] = arena.alloc<float>(TTP);
            {
                ArenaScope rsc(arena);
                MetalSlice xn = arena.alloc<float>(TTP);
                ln_fwd(ctx, arena, tb.rec_norm, zPrev[l], xn, TT, false);
                linear_fwd(ctx, tb.rec_proj, xn, zIn[l], TT);
                add_inplace(ctx, zIn[l], d_zi, TTP);
            }
            MetalSlice zo = (l + 1 < loops) ? arena.clone_f32(ctx, zIn[l], TTP) : d_z;
            if (l + 1 == loops) ctx.copy(d_z, zIn[l], TTP * sizeof(float));
            for (size_t k = 0; k < tb.blocks.size(); ++k) {
                pair_block_forward_inplace(ctx, arena, tb.blocks[k], zo, T, P);
                if ((k + 1) % 4 == 0) flush_batch(ctx);
            }
            flush_batch(ctx);
            if (l + 1 < loops) zPrev[l + 1] = zo;
        }

        // 5. Distogram forward: (z + z^T) @ W + b
        {
            ArenaScope dsc(arena);
            MetalSlice zs = arena.alloc<float>(TTP);
            SymParams symp{T, P, 0, 0};
            ctx.dispatch_1d("ef2_sym", TTP, 256, {{d_z, 0}, {zs, 1}}, &symp, sizeof(symp), 2);
            linear_fwd(ctx, tb.disto, zs, d_dgram, TT);
        }

        // 6. Structural losses forward (+ intra/inter/epitope backward directly into d_ddgram!)
        if (compute_grad) {
            ctx.fill_zero(d_ddgram, TTB * sizeof(float));
        }
        {
            ArenaScope lsc(arena);
            MetalSlice d_metric = arena.alloc<float>(TT);
            MetalSlice d_pair_w = arena.alloc<float>(TT);
            MetalSlice bd = bin_dist_slice();

            auto enc_contact = [&](const MetalSlice& row_mask, const MetalSlice& col_mask,
                                   const MetalSlice& row_vals_out, int k, int min_sep, float cutoff, float weight) {
                EntropyParams ep{T, B, cutoff, 0};
                ctx.dispatch_1d("ef2_binned_entropy_fwd", TT, 256,
                                {{d_dgram, 0}, {bd, 1}, {d_metric, 2}}, &ep, sizeof(ep), 3);
                MinkParams mp{T, k, min_sep, weight};
                ctx.dispatch_1d("ef2_contact_mink_weights", T, 256,
                                {{d_metric, 0}, {row_mask, 1}, {col_mask, 2}, {row_vals_out, 3}, {d_pair_w, 4}},
                                &mp, sizeof(mp), 5);
                if (compute_grad && weight != 0.0f) {
                    ctx.dispatch_1d("ef2_binned_entropy_bwd", TT, 256,
                                    {{d_dgram, 0}, {bd, 1}, {d_pair_w, 2}, {d_ddgram, 3}}, &ep, sizeof(ep), 4);
                }
            };

            // 1. intra_contact
            enc_contact(d_binder, d_binder, d_row_intra, 2, 9, 14.0f, lw.intra_contact);
            // 2. inter_contact
            enc_contact(d_target, d_binder, d_row_inter, 1, 0, 22.0f, lw.inter_contact);
            // 3. globularity forward (pair E[d^2])
            {
                GlobParams gp{T, L_t, L_b, B, 0.0f, 0};
                ctx.dispatch_1d("ef2_glob_pair_sq", static_cast<size_t>(L_b) * L_b, 256,
                                {{d_dgram, 0}, {bd, 1}, {d_esq, 2}}, &gp, sizeof(gp), 3);
            }
            // 4. epitope loss
            if (!hotspot_idx.empty()) {
                EntropyParams ep{T, B, lw.epitope_contact_distance, 0};
                ctx.dispatch_1d("ef2_epitope_measure_fwd", TT, 256,
                                {{d_dgram, 0}, {bd, 1}, {d_metric, 2}}, &ep, sizeof(ep), 3);
                MinkParams mp{T, 5, 0, lw.epitope};
                ctx.dispatch_1d("ef2_contact_mink_weights", T, 256,
                                {{d_metric, 0}, {d_epi, 1}, {d_binder, 2}, {d_row_epi, 3}, {d_pair_w, 4}},
                                &mp, sizeof(mp), 5);
                if (compute_grad && lw.epitope != 0.0f) {
                    ctx.dispatch_1d("ef2_epitope_measure_bwd", TT, 256,
                                    {{d_dgram, 0}, {bd, 1}, {d_pair_w, 2}, {d_ddgram, 3}}, &ep, sizeof(ep), 4);
                }
            }
        }

        ctx.commit_and_wait();

        // Reduce scalar losses & compute distogram_iptm_proxy directly from unified memory
        auto masked_row_mean = [&](const MetalSlice& rv_sl, const std::vector<uint8_t>& mask) -> float {
            const float* rv = rv_sl.ptr<float>();
            double sum = 0.0;
            int cnt = 0;
            for (int i = 0; i < T; ++i) {
                if (mask[i]) { sum += rv[i]; ++cnt; }
            }
            return static_cast<float>(sum / (static_cast<double>(cnt) + 1e-8));
        };

        Ef2InvStepLosses res{};
        res.intra_contact = masked_row_mean(d_row_intra, h_binder);
        res.inter_contact = masked_row_mean(d_row_inter, h_target);

        double glob_d_esq_scale = 0.0;
        {
            const float* esq = d_esq.ptr<float>();
            size_t bb = static_cast<size_t>(L_b) * L_b;
            double sum_sq = 0.0;
            for (size_t i = 0; i < bb; ++i) sum_sq += esq[i];
            double rg = std::sqrt(sum_sq / (static_cast<double>(L_b) * L_b));
            double rg_th = 2.38 * std::pow(static_cast<double>(L_b), 0.365);
            double diff = rg - rg_th;
            double elu_val = (diff >= 0.0) ? diff : (std::exp(diff) - 1.0);
            res.glob = static_cast<float>(elu_val);
            if (compute_grad && lw.glob != 0.0f) {
                double d_elu = (diff >= 0.0) ? 1.0 : std::exp(diff);
                double d_rg = lw.glob * d_elu;
                glob_d_esq_scale = d_rg / (2.0 * rg * static_cast<double>(L_b) * L_b);
            }
        }

        if (!hotspot_idx.empty()) {
            res.epitope = masked_row_mean(d_row_epi, h_epi);
        }
        res.struct_total = lw.intra_contact * res.intra_contact +
                           lw.inter_contact * res.inter_contact +
                           lw.glob * res.glob +
                           (!hotspot_idx.empty() ? lw.epitope * res.epitope : 0.0f);

        res.distogram_iptm_proxy = compute_distogram_iptm_proxy_host(
            d_dgram.ptr<float>(), h_bin_dist, L_t, L_b, B);
        if (dgram_out) {
            dgram_out->assign(d_dgram.ptr<float>(), d_dgram.ptr<float>() + TTB);
        }

        // ===== GPU PHASE 2: Strict FP32 Rematerialized Backward (Zero Atomics!) =====
        if (compute_grad && d_logits_out) {
            MetalSlice d_dlogits = arena.alloc<float>(static_cast<size_t>(L_b) * 20);
            ctx.begin_batch();

            // Finish globularity backward into d_ddgram
            if (lw.glob != 0.0f) {
                GlobParams gp{T, L_t, L_b, B, static_cast<float>(glob_d_esq_scale), 0};
                ctx.dispatch_1d("ef2_glob_bwd", static_cast<size_t>(L_b) * L_b, 256,
                                {{d_dgram, 0}, {bin_dist_slice(), 1}, {d_ddgram, 2}}, &gp, sizeof(gp), 3);
            }

            // Distogram backward: dz = sym(d_ddgram @ W^T)
            MetalSlice dz = arena.alloc_zeros(ctx, TTP);
            {
                ArenaScope dsc(arena);
                MetalSlice dzs = arena.alloc<float>(TTP);
                linear_bwd_dx(ctx, tb.disto, d_ddgram, dzs, TT, false);
                SymParams symp{T, P, 1, 0};
                ctx.dispatch_1d("ef2_sym", TTP, 256, {{dzs, 0}, {dz, 1}}, &symp, sizeof(symp), 2);
            }

            // FoldingTrunk rematerialized backward -> d_dzi
            MetalSlice d_dzi = arena.alloc_zeros(ctx, TTP);
            const size_t n_blk = tb.blocks.size();
            for (int l = loops; l-- > 0;) {
                // Replay block inputs for loop l
                {
                    ArenaScope stack_sc(arena);
                    std::vector<MetalSlice> ins(n_blk);
                    ins[0] = zIn[l];
                    for (size_t k = 1; k < n_blk; ++k) {
                        ins[k] = arena.clone_f32(ctx, ins[k - 1], TTP);
                        pair_block_forward_inplace(ctx, arena, tb.blocks[k - 1], ins[k], T, P);
                        if (k % 4 == 0) flush_batch(ctx);
                    }
                    flush_batch(ctx);
                    for (size_t k = n_blk; k-- > 0;) {
                        ArenaScope blk_sc(arena);
                        PairBlockSave bs = pair_block_forward_save(ctx, arena, tb.blocks[k], ins[k], T, P);
                        pair_block_backward(ctx, arena, tb.blocks[k], bs, dz);
                        if ((n_blk - k) % 2 == 0) flush_batch(ctx);
                    }
                    flush_batch(ctx);
                }
                // Recycle backward
                add_inplace(ctx, d_dzi, dz, TTP);
                if (l > 0) {
                    ArenaScope rsc(arena);
                    MetalSlice xn = arena.alloc<float>(TTP);
                    LnSave ls = ln_fwd(ctx, arena, tb.rec_norm, zPrev[l], xn, TT, true);
                    MetalSlice dxn = arena.alloc<float>(TTP);
                    linear_bwd_dx(ctx, tb.rec_proj, dz, dxn, TT, false);
                    ln_bwd_dx(ctx, tb.rec_norm, ls, dxn, dz, TT, false);
                }
                flush_batch(ctx);
            }

            // ZInit backward -> d_dsIn
            MetalSlice d_dsIn = arena.alloc_zeros(ctx, static_cast<size_t>(T) * Si);
            {
                ArenaScope zsc(arena);
                MetalSlice dr = arena.alloc<float>(static_cast<size_t>(T) * P);
                MetalSlice dc = arena.alloc<float>(static_cast<size_t>(T) * P);
                PairSumParams psr{T, P, 1, 0};
                PairSumParams psc{T, P, 0, 0};
                ctx.dispatch_1d("ef2_pair_row_sum", static_cast<size_t>(T) * P, 256,
                                {{d_dzi, 0}, {dr, 1}}, &psr, sizeof(psr), 2);
                ctx.dispatch_1d("ef2_pair_row_sum", static_cast<size_t>(T) * P, 256,
                                {{d_dzi, 0}, {dc, 1}}, &psc, sizeof(psc), 2);
                linear_bwd_dx(ctx, tb.zinit.z1, dr, d_dsIn, T, true);
                linear_bwd_dx(ctx, tb.zinit.z2, dc, d_dsIn, T, true);
            }

            // Extract binder grad & softmax backward -> d_dlogits
            MetalSlice d_dprobs = arena.alloc<float>(static_cast<size_t>(L_b) * 20);
            {
                SpliceParams sp{L_t, L_b, tb.atom.Ct, Si};
                ctx.dispatch_1d("ef2_extract_binder_grad", static_cast<size_t>(L_b) * 20, 256,
                                {{d_dsIn, 0}, {d_dprobs, 1}}, &sp, sizeof(sp), 2);
                SoftmaxTempParams sm{L_b, inv_T};
                ctx.dispatch_1d("ef2_softmax_temp_bwd", L_b, 256,
                                {{d_probs, 0}, {d_dprobs, 1}, {d_dlogits, 2}}, &sm, sizeof(sm), 3);
            }

            ctx.commit_and_wait();
            d_logits_out->assign(d_dlogits.ptr<float>(), d_dlogits.ptr<float>() + static_cast<size_t>(L_b) * 20);
        }

        return res;
    }

    // PLM pseudo-perplexity branch forward (+ optional exact FP32 backward -> d_logits_out [L_b * 20]).
    float run_plm_branch(
        const std::vector<float>& logits,
        float temperature,
        const std::vector<uint8_t>& pass_masks,
        int L_b,
        int n_passes,
        bool compat_drop_rope_grad,
        std::vector<float>* d_logits_out,
        bool compute_grad,
        bool straight_through = true) {
        const int seq_len = L_b + 2;
        const int R = n_passes * seq_len;
        const int V = esmc.vocab;
        const int C = esmc.C;
        const size_t RC = static_cast<size_t>(R) * C;
        const size_t RV = static_cast<size_t>(R) * V;

        int total_masked = 0;
        for (uint8_t m : pass_masks) total_masked += m ? 1 : 0;
        if (total_masked <= 0) {
            if (d_logits_out) d_logits_out->assign(static_cast<size_t>(L_b) * 20, 0.0f);
            return 0.0f;
        }

        rope_tbl.ensure(seq_len + 4, esmc.D, esmc.rope_base);
        arena.reset();

        MetalSlice d_logits = arena.alloc<float>(static_cast<size_t>(L_b) * 20);
        MetalSlice d_probs = arena.alloc<float>(static_cast<size_t>(L_b) * 20);
        std::memcpy(d_logits.ptr<float>(), logits.data(), static_cast<size_t>(L_b) * 20 * sizeof(float));

        MetalSlice d_masks = arena.alloc<uint8_t>(pass_masks.size());
        std::memcpy(d_masks.ptr<uint8_t>(), pass_masks.data(), pass_masks.size());

        MetalSlice d_seq = arena.alloc<int32_t>(R);
        MetalSlice d_pos = arena.alloc<int32_t>(R);
        int32_t* p_seq = d_seq.ptr<int32_t>();
        int32_t* p_pos = d_pos.ptr<int32_t>();
        for (int p = 0; p < n_passes; ++p) {
            for (int k = 0; k < seq_len; ++k) {
                p_seq[p * seq_len + k] = p;
                p_pos[p * seq_len + k] = k;
            }
        }

        MetalSlice d_target_esm = arena.alloc<float>(static_cast<size_t>(L_b) * 20);
        MetalSlice d_chunks = arena.alloc<float>(RV);
        MetalSlice d_lm_logits = arena.alloc<float>(RV);
        MetalSlice d_nll = arena.alloc<float>(static_cast<size_t>(n_passes) * L_b);
        MetalSlice d_dlm_logits = arena.alloc<float>(RV);
        MetalSlice d_dt_pass = arena.alloc<float>(static_cast<size_t>(n_passes) * L_b * 20);
        MetalSlice d_dlogits = compute_grad ? arena.alloc<float>(static_cast<size_t>(L_b) * 20) : MetalSlice{};

        // Saved per-layer inputs for rematerialized ESMC backward (strict FP32)
        std::vector<MetalSlice> xs(esmc.layers + 1);
        for (int l = 0; l <= esmc.layers; ++l) xs[l] = arena.alloc<float>(RC);
        MetalSlice run_out = arena.alloc<float>(RC);

        float inv_T = 1.0f / temperature;

        // Entire PLM forward + NLL + backward in ONE batched MTLCommandBuffer!
        ctx.begin_batch();

        {
            SoftmaxTempParams sm{L_b, inv_T};
            ctx.dispatch_1d("ef2_softmax_temp_fwd", L_b, 256, {{d_logits, 0}, {d_probs, 1}}, &sm, sizeof(sm), 2);
            PlmInputParams pp{L_b, n_passes, V, straight_through ? 1 : 0, total_masked, 0};
            ctx.dispatch_1d("ef2_build_plm_inputs", RV, 256,
                            {{d_probs, 0}, {d_masks, 1}, {d_target_esm, 2}, {d_chunks, 3}}, &pp, sizeof(pp), 4);
        }

        // Continuous embedding: xs[0] = chunks[R, V] @ embed[V, C]
        ctx.gemm_batched(1, false, false, R, C, V,
                         d_chunks, RV, esmc.embed, static_cast<size_t>(V) * C, xs[0], RC, 1.0f, 0.0f, false);

        for (int l = 0; l < esmc.layers; ++l) {
            ArenaScope bsc(arena);
            esmc_block_forward(ctx, arena, esmc, esmc.blocks[l], xs[l], xs[l + 1],
                               R, d_seq, d_pos, rope_tbl, /*save_for_bwd=*/false, /*allow_f16=*/false);
            if ((l + 1) % 4 == 0) flush_batch(ctx);
        }
        ln_fwd(ctx, arena, esmc.final_norm, xs[esmc.layers], run_out, R, false);

        // lm_head forward
        {
            ArenaScope hsc(arena);
            MetalSlice h = arena.alloc<float>(RC);
            MetalSlice g = arena.alloc<float>(RC);
            MetalSlice gn = arena.alloc<float>(RC);
            linear_fwd(ctx, esmc.head_dense, run_out, h, R);
            gelu_fwd(ctx, h, g, RC);
            ln_fwd(ctx, arena, esmc.head_ln, g, gn, R, false);
            linear_fwd(ctx, esmc.head_out, gn, d_lm_logits, R);
        }

        // NLL forward + backward
        {
            PlmInputParams pp{L_b, n_passes, V, straight_through ? 1 : 0, total_masked, 0};
            ctx.dispatch_1d("ef2_plm_nll_fwd_bwd", R, 256,
                            {{d_lm_logits, 0}, {d_target_esm, 1}, {d_masks, 2},
                             {d_nll, 3}, {d_dlm_logits, 4}, {d_dt_pass, 5}}, &pp, sizeof(pp), 6);
        }
        flush_batch(ctx);

        if (compute_grad && d_logits_out) {
            MetalSlice dx = arena.alloc<float>(RC);
            MetalSlice scratch_out = arena.alloc<float>(RC);

            // 1. lm_head + final_norm backward -> dx
            {
                ArenaScope hsc(arena);
                MetalSlice h = arena.alloc<float>(RC);
                MetalSlice g = arena.alloc<float>(RC);
                MetalSlice gn = arena.alloc<float>(RC);
                linear_fwd(ctx, esmc.head_dense, run_out, h, R);
                gelu_fwd(ctx, h, g, RC);
                LnSave ls = ln_fwd(ctx, arena, esmc.head_ln, g, gn, R, true);

                MetalSlice dgn = arena.alloc<float>(RC);
                linear_bwd_dx(ctx, esmc.head_out, d_dlm_logits, dgn, R, false);
                MetalSlice dg = arena.alloc<float>(RC);
                ln_bwd_dx(ctx, esmc.head_ln, ls, dgn, dg, R, false);
                gelu_bwd_inplace(ctx, dg, h, RC);
                MetalSlice dout = arena.alloc<float>(RC);
                linear_bwd_dx(ctx, esmc.head_dense, dg, dout, R, false);

                MetalSlice y = arena.alloc<float>(RC);
                LnSave fs = ln_fwd(ctx, arena, esmc.final_norm, xs[esmc.layers], y, R, true);
                ln_bwd_dx(ctx, esmc.final_norm, fs, dout, dx, R, false);
            }
            flush_batch(ctx);

            // 2. Rematerialized transformer stack backward (strict FP32, exact RoPE backward or compat drop)
            for (int l = esmc.layers; l-- > 0;) {
                ArenaScope bsc(arena);
                EsmcBlockSave s = esmc_block_forward(ctx, arena, esmc, esmc.blocks[l], xs[l], scratch_out,
                                                     R, d_seq, d_pos, rope_tbl, /*save_for_bwd=*/true,
                                                     /*allow_f16=*/false);
                esmc_block_backward(ctx, arena, esmc, esmc.blocks[l], s, dx, dx,
                                    R, d_seq, d_pos, rope_tbl, compat_drop_rope_grad);
                if ((esmc.layers - l) % 2 == 0) flush_batch(ctx);
            }
            flush_batch(ctx);

            // 3. Embedding matmul backward: d_chunks[R, V] = dx[R, C] @ embed[V, C]^T
            MetalSlice d_dchunks = arena.alloc<float>(RV);
            ctx.gemm_batched(1, false, true, R, V, C,
                             dx, RC, esmc.embed, static_cast<size_t>(V) * C, d_dchunks, RV, 1.0f, 0.0f, false);

            // 4. Combine direct target grad + unmasked STE grad -> softmax backward
            MetalSlice d_dprobs = arena.alloc<float>(static_cast<size_t>(L_b) * 20);
            PlmInputParams pp{L_b, n_passes, V, straight_through ? 1 : 0, total_masked, 0};
            ctx.dispatch_1d("ef2_plm_reduce_binder_grad", static_cast<size_t>(L_b) * 20, 256,
                            {{d_dt_pass, 0}, {d_dchunks, 1}, {d_masks, 2}, {d_dprobs, 3}}, &pp, sizeof(pp), 4);
            SoftmaxTempParams sm{L_b, inv_T};
            ctx.dispatch_1d("ef2_softmax_temp_bwd", L_b, 256,
                            {{d_probs, 0}, {d_dprobs, 1}, {d_dlogits, 2}}, &sm, sizeof(sm), 3);
        }

        ctx.commit_and_wait();

        const float* nll_ptr = d_nll.ptr<float>();
        double loss_sum = 0.0;
        for (size_t i = 0; i < pass_masks.size(); ++i) {
            if (pass_masks[i]) loss_sum += nll_ptr[i];
        }
        float plm_loss = static_cast<float>(loss_sum / static_cast<double>(total_masked));

        if (compute_grad && d_logits_out) {
            d_logits_out->assign(d_dlogits.ptr<float>(), d_dlogits.ptr<float>() + static_cast<size_t>(L_b) * 20);
        }
        return plm_loss;
    }
};

// ============================================================================
// Public Ef2InvEngine Interface
// ============================================================================

Ef2InvEngine::Ef2InvEngine() : impl_(std::make_unique<Impl>()) {}
Ef2InvEngine::~Ef2InvEngine() = default;

void Ef2InvEngine::load_weights(const std::string& esmc_cudw,
                                const std::string& ef2_cudw,
                                const std::string& ef2_alt_cudw,
                                bool fast_mode) {
    impl_->ensure_shaders(/*exact_math=*/!fast_mode);
    impl_->arena.premap_one_chunk();
    impl_->info = Ef2InvModelInfo{};
    impl_->info.fast_mode = fast_mode;
    impl_->trunks.clear();

    impl_->load_esmc(esmc_cudw, fast_mode);
    impl_->load_trunk(ef2_cudw, fast_mode);
    if (!ef2_alt_cudw.empty()) {
        impl_->load_trunk(ef2_alt_cudw, fast_mode);
        impl_->info.has_alt_trunk = true;
    }

    impl_->h_bin_dist = make_ef2_bin_midpoints(impl_->info.distogram_bins);
    impl_->bin_dist_buf.allocate(impl_->h_bin_dist.size() * sizeof(float));
    std::memcpy(impl_->bin_dist_buf.data<float>(), impl_->h_bin_dist.data(),
                impl_->h_bin_dist.size() * sizeof(float));

    impl_->loaded = true;
}

const Ef2InvModelInfo& Ef2InvEngine::info() const { return impl_->info; }

bool Ef2InvEngine::vmm_active() const {
    return impl_->arena.active();
}

double Ef2InvEngine::vmm_mapped_mb() const {
    return static_cast<double>(impl_->arena.held_bytes()) / (1024.0 * 1024.0);
}

double Ef2InvEngine::trim_scratch() {
    impl_->ctx.commit_and_wait();
    double before_mb = vmm_mapped_mb();
    impl_->arena.release();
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
    impl_->run_plm_branch(logits, temperature, plm_masks, feat.L_binder, n_passes,
                          compat_drop_rope_grad, &g_plm, true, /*straight_through=*/false);

    int total = static_cast<int>(logits.size());
    int step = std::max(1, total / std::max(1, n_probe_coords * 2));
    std::vector<double> as, ns, ap, np;

    for (int idx = 0; idx < total && static_cast<int>(as.size()) < n_probe_coords; idx += step) {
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
