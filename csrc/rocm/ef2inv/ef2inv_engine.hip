#include "ef2inv_engine.cuh"
#include "ef2inv_kernels.cuh"

#include "cudw_reader.hpp"
#include "hip_compat.hpp"
#include "rocblas_ops.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace vprot::ef2inv {

namespace {

constexpr size_t kAttnChunkBytes = 128ULL << 20;

inline int grid_1d(size_t n, int blk = 256) {
    return static_cast<int>((n + static_cast<size_t>(blk) - 1) / static_cast<size_t>(blk));
}

inline int pick_tg(int C) {
    return (C <= 128) ? 128 : 256;
}

// ============================================================================
// Growable Chunked GPU Arena (64 MiB hipMalloc chunks, 256B aligned)
// ============================================================================

class HipChunkedArena {
public:
    static constexpr size_t kAlign = 256;
    static constexpr size_t kDefaultChunkBytes = 64ULL << 20;

    HipChunkedArena() = default;
    ~HipChunkedArena() { release(); }

    HipChunkedArena(const HipChunkedArena&) = delete;
    HipChunkedArena& operator=(const HipChunkedArena&) = delete;

    struct Chunk {
        uint8_t* ptr = nullptr;
        size_t bytes = 0;
    };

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
            void* p = nullptr;
            HIP_CHECK(hipMalloc(&p, kDefaultChunkBytes));
            chunks_.push_back(Chunk{static_cast<uint8_t*>(p), kDefaultChunkBytes});
        }
        initialized_ = true;
    }

    void* alloc_bytes(size_t nbytes) {
        if (nbytes == 0) nbytes = 4;
        const size_t aligned = (nbytes + kAlign - 1) & ~(kAlign - 1);
        while (cur_chunk_ < chunks_.size()) {
            if (cur_used_ + aligned <= chunks_[cur_chunk_].bytes) {
                uint8_t* out = chunks_[cur_chunk_].ptr + cur_used_;
                cur_used_ += aligned;
                return out;
            }
            cur_chunk_++;
            cur_used_ = 0;
        }
        size_t cap = std::max(kDefaultChunkBytes, aligned);
        void* p = nullptr;
        HIP_CHECK(hipMalloc(&p, cap));
        cur_chunk_ = chunks_.size();
        cur_used_ = aligned;
        chunks_.push_back(Chunk{static_cast<uint8_t*>(p), cap});
        initialized_ = true;
        return p;
    }

    template <typename T>
    T* alloc(size_t count) {
        return static_cast<T*>(alloc_bytes(std::max<size_t>(1, count) * sizeof(T)));
    }

    float* alloc_zeros(size_t count, hipStream_t stream) {
        float* p = alloc<float>(count);
        HIP_CHECK(hipMemsetAsync(p, 0, std::max<size_t>(1, count) * sizeof(float), stream));
        return p;
    }

    float* clone_f32(const float* src, size_t count, hipStream_t stream) {
        float* dst = alloc<float>(count);
        if (count > 0) {
            HIP_CHECK(hipMemcpyAsync(dst, src, count * sizeof(float), hipMemcpyDeviceToDevice, stream));
        }
        return dst;
    }

    bool active() const { return initialized_; }

    size_t held_bytes() const {
        size_t total = 0;
        for (const auto& c : chunks_) total += c.bytes;
        return total;
    }

    void release() {
        for (auto& c : chunks_) {
            if (c.ptr) {
                (void)hipFree(c.ptr);
                c.ptr = nullptr;
            }
        }
        chunks_.clear();
        cur_chunk_ = 0;
        cur_used_ = 0;
    }

private:
    std::vector<Chunk> chunks_;
    size_t cur_chunk_ = 0;
    size_t cur_used_ = 0;
    bool initialized_ = false;
};

struct ArenaScope {
    HipChunkedArena& arena;
    HipChunkedArena::Mark saved;
    explicit ArenaScope(HipChunkedArena& a) : arena(a), saved(a.mark()) {}
    ~ArenaScope() { arena.restore(saved); }
    ArenaScope(const ArenaScope&) = delete;
    ArenaScope& operator=(const ArenaScope&) = delete;
};

// ============================================================================
// CUDW v1 Loader into 256B-aligned GPU FP32 Buffer (+ optional FP16/BF16 shadow)
// Handles both dtype=0 (F32) and dtype=1 (BF16, e.g. ESMC-6B).
// ============================================================================

inline void bf16_bytes_to_f32(const uint8_t* src, float* dst, size_t n) {
    const uint16_t* u16 = reinterpret_cast<const uint16_t*>(src);
    for (size_t i = 0; i < n; ++i) {
        uint32_t u32 = static_cast<uint32_t>(u16[i]) << 16;
        std::memcpy(&dst[i], &u32, 4);
    }
}

struct LoadedWeightSlab {
    uint8_t* d_f32 = nullptr;
    uint8_t* d_low = nullptr;
    bool low_is_fp16 = true;

    struct Entry {
        std::vector<int64_t> shape;
        size_t numel = 0;
        float* f32 = nullptr;
        void* low = nullptr;
    };
    std::unordered_map<std::string, Entry> map;

    ~LoadedWeightSlab() { release(); }

    void release() {
        if (d_f32) {
            (void)hipFree(d_f32);
            d_f32 = nullptr;
        }
        if (d_low) {
            (void)hipFree(d_low);
            d_low = nullptr;
        }
        map.clear();
    }

    void load(const std::string& path, bool build_low_2d_shadow, bool prefer_fp16, hipStream_t stream) {
        release();
        low_is_fp16 = prefer_fp16;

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

        // Only allocate low-precision shadow when total FP32 slab <= 4 GiB
        bool do_low = build_low_2d_shadow && (total_f32_bytes <= (4ULL << 30));
        size_t total_low_bytes = 0;
        if (do_low) {
            for (const auto& m : manifest.tensors) {
                if (m.shape.size() == 2) {
                    size_t n = static_cast<size_t>(m.numel());
                    total_low_bytes += align_up(n * sizeof(uint16_t));
                }
            }
        }

        std::vector<uint8_t> h_f32(std::max<size_t>(256, total_f32_bytes), 0);
        size_t off32 = 0;
        size_t off_low = 0;

        HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_f32), std::max<size_t>(256, total_f32_bytes)));
        if (do_low && total_low_bytes > 0) {
            HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_low), total_low_bytes));
        }

        struct LowTask {
            float* src_f32;
            void* dst_low;
            size_t n;
        };
        std::vector<LowTask> low_tasks;

        for (const auto& m : manifest.tensors) {
            size_t n = static_cast<size_t>(m.numel());
            size_t nb32 = n * sizeof(float);
            float* dst_host = reinterpret_cast<float*>(h_f32.data() + off32);
            const uint8_t* src = raw.data() + m.offset;
            if (m.dtype == 0) {
                std::memcpy(dst_host, src, nb32);
            } else if (m.dtype == 1) {
                bf16_bytes_to_f32(src, dst_host, n);
            } else {
                throw std::runtime_error("Unsupported CUDW dtype " + std::to_string(m.dtype) + " for " + m.name);
            }

            Entry e;
            e.shape = m.shape;
            e.numel = n;
            e.f32 = reinterpret_cast<float*>(d_f32 + off32);
            off32 += align_up(nb32);

            if (d_low && m.shape.size() == 2) {
                e.low = static_cast<void*>(d_low + off_low);
                low_tasks.push_back(LowTask{e.f32, e.low, n});
                off_low += align_up(n * sizeof(uint16_t));
            }
            map[m.name] = std::move(e);
        }

        HIP_CHECK(hipMemcpy(d_f32, h_f32.data(), h_f32.size(), hipMemcpyHostToDevice));

        // Convert 2D shadow weights on GPU (fast & exact rounding)
        for (const auto& task : low_tasks) {
            if (task.n == 0) continue;
            int g = grid_1d(task.n, 256);
            if (low_is_fp16) {
                hipLaunchKernelGGL(ef2_cast_f32_to_fp16_k, dim3(g), dim3(256), 0, stream,
                                   task.src_f32, static_cast<__half*>(task.dst_low), task.n);
            } else {
                hipLaunchKernelGGL(ef2_cast_f32_to_bf16_k, dim3(g), dim3(256), 0, stream,
                                   task.src_f32, static_cast<__hip_bfloat16*>(task.dst_low), task.n);
            }
        }
        if (!low_tasks.empty()) {
            HIP_CHECK(hipStreamSynchronize(stream));
        }
    }

    bool has(const std::string& name) const { return map.find(name) != map.end(); }

    const Entry& get(const std::string& name) const {
        auto it = map.find(name);
        if (it == map.end()) throw std::runtime_error("Missing tensor in CUDW: " + name);
        return it->second;
    }

    float* f32(const std::string& name, size_t expected_len) const {
        const auto& e = get(name);
        if (e.numel != expected_len) {
            throw std::runtime_error("Shape mismatch for " + name + ": got " +
                                     std::to_string(e.numel) + ", expected " + std::to_string(expected_len));
        }
        return e.f32;
    }

    void* low_opt(const std::string& name) const {
        auto it = map.find(name);
        return (it != map.end()) ? it->second.low : nullptr;
    }
};

// ============================================================================
// Model Structures (Haiku [K, N] Row-Major Linear Weights, Frozen)
// ============================================================================

struct LinearW {
    float* w = nullptr;
    void* w_low = nullptr;
    float* b = nullptr;
    int K = 0, N = 0;
    bool has_bias = false;
    bool low_is_fp16 = true;
};

struct LayerNormW {
    float* g = nullptr;
    float* b = nullptr;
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
    float* embed = nullptr;
    std::vector<EsmcBlockW> blocks;
    LayerNormW final_norm;
    bool has_head = false;
    LinearW head_dense, head_out;
    LayerNormW head_ln;
};

struct ShimW {
    float* combine = nullptr;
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
    float* bond = nullptr;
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
// Low-Level HIP / rocBLAS Primitives
// ============================================================================

inline void add_inplace(hipStream_t st, float* dst, const float* src, size_t n) {
    if (n == 0) return;
    hipLaunchKernelGGL(ef2_add_inplace_k, dim3(grid_1d(n)), dim3(256), 0, st, dst, src, n);
}

inline void add_scaled(hipStream_t st, float* y, const float* x, const float* u, float a, size_t n) {
    if (n == 0) return;
    hipLaunchKernelGGL(ef2_add_scaled_k, dim3(grid_1d(n)), dim3(256), 0, st, y, x, u, a, n);
}

inline void axpy(hipStream_t st, float* y, const float* x, float a, size_t n) {
    if (n == 0) return;
    hipLaunchKernelGGL(ef2_axpy_k, dim3(grid_1d(n)), dim3(256), 0, st, y, x, a, n);
}

inline void scale_inplace(hipStream_t st, float* x, float a, size_t n) {
    if (n == 0) return;
    hipLaunchKernelGGL(ef2_scale_inplace_k, dim3(grid_1d(n)), dim3(256), 0, st, x, a, n);
}

inline void sigmoid_inplace(hipStream_t st, float* x, size_t n) {
    if (n == 0) return;
    hipLaunchKernelGGL(ef2_sigmoid_inplace_k, dim3(grid_1d(n)), dim3(256), 0, st, x, n);
}

inline void mul_out(hipStream_t st, float* y, const float* a, const float* b, size_t n) {
    if (n == 0) return;
    hipLaunchKernelGGL(ef2_mul_out_k, dim3(grid_1d(n)), dim3(256), 0, st, y, a, b, n);
}

inline void relu_out(hipStream_t st, float* y, const float* x, size_t n) {
    if (n == 0) return;
    hipLaunchKernelGGL(ef2_relu_out_k, dim3(grid_1d(n)), dim3(256), 0, st, y, x, n);
}

inline void silu_fwd(hipStream_t st, const float* x, float* y, size_t n) {
    if (n == 0) return;
    hipLaunchKernelGGL(ef2_silu_fwd_k, dim3(grid_1d(n)), dim3(256), 0, st, x, y, n);
}

inline void gelu_fwd(hipStream_t st, const float* x, float* y, size_t n) {
    if (n == 0) return;
    hipLaunchKernelGGL(ef2_gelu_fwd_k, dim3(grid_1d(n)), dim3(256), 0, st, x, y, n);
}

inline void gelu_bwd_inplace(hipStream_t st, float* d, const float* x, size_t n) {
    if (n == 0) return;
    hipLaunchKernelGGL(ef2_gelu_bwd_inplace_k, dim3(grid_1d(n)), dim3(256), 0, st, d, x, n);
}

inline void gate_bwd(hipStream_t st, const float* dy, const float* a, const float* sig,
                     float* da, float* dpre, size_t n) {
    if (n == 0) return;
    hipLaunchKernelGGL(ef2_gate_bwd_k, dim3(grid_1d(n)), dim3(256), 0, st, dy, a, sig, da, dpre, n);
}

inline void bias_add(hipStream_t st, float* y, const float* b, size_t rows, int C) {
    size_t total = rows * static_cast<size_t>(C);
    if (total == 0) return;
    hipLaunchKernelGGL(ef2_bias_add_k, dim3(grid_1d(total)), dim3(256), 0, st, y, b, rows, C);
}

inline void swiglu_fwd(hipStream_t st, const float* h, float* g, size_t rows, int F) {
    size_t total = rows * static_cast<size_t>(F);
    if (total == 0) return;
    hipLaunchKernelGGL(ef2_swiglu_fwd_k, dim3(grid_1d(total)), dim3(256), 0, st, h, g, rows, F);
}

inline void swiglu_bwd(hipStream_t st, const float* h, const float* dg, float* dh, size_t rows, int F) {
    size_t total = rows * static_cast<size_t>(F);
    if (total == 0) return;
    hipLaunchKernelGGL(ef2_swiglu_bwd_k, dim3(grid_1d(total)), dim3(256), 0, st, h, dg, dh, rows, F);
}

inline void copy_cols(hipStream_t st, const float* x, int ldx, int x_off,
                      float* y, int ldy, int y_off, size_t rows, int cols) {
    size_t total = rows * static_cast<size_t>(cols);
    if (total == 0) return;
    hipLaunchKernelGGL(ef2_copy_cols_k, dim3(grid_1d(total)), dim3(256), 0, st,
                       x, ldx, x_off, y, ldy, y_off, rows, cols);
}

// Strict IEEE FP32 Haiku [K, N] Linear Forward: Y[rows, N] = X[rows, K] @ W[K, N] + beta * Y
inline void linear_fwd(rocblas_handle blas, hipStream_t st, const LinearW& l,
                       const float* x, float* y, size_t rows, float beta = 0.0f) {
    if (rows == 0) return;
    vprot::gemm_nn_f32(blas, static_cast<int>(rows), l.N, l.K,
                       x, l.K, l.w, l.N, y, l.N, 1.0f, beta);
    if (l.has_bias && l.b) {
        bias_add(st, y, l.b, rows, l.N);
    }
}

// Forward-only Matrix-Core (FP16 on gfx908/RDNA, BF16 on gfx90a/gfx942) Linear
// Used ONLY for non-differentiable discrete ESMC structure encoding & Shim in --fast mode!
inline void linear_fwd_opt_low(rocblas_handle blas, hipStream_t st, HipChunkedArena& arena,
                               const LinearW& l, const float* x_f32, float* y,
                               size_t rows, bool allow_low, float beta = 0.0f) {
    bool use_low = allow_low && (l.w_low != nullptr) && (rows >= 16) && ((l.K & 3) == 0) && ((l.N & 3) == 0);
    if (use_low) {
        ArenaScope sc(arena);
        size_t n = rows * static_cast<size_t>(l.K);
        void* x_low = arena.alloc_bytes(n * sizeof(uint16_t));
        rocblas_datatype dt = l.low_is_fp16 ? rocblas_datatype_f16_r : rocblas_datatype_bf16_r;
        if (l.low_is_fp16) {
            hipLaunchKernelGGL(ef2_cast_f32_to_fp16_k, dim3(grid_1d(n)), dim3(256), 0, st,
                               x_f32, static_cast<__half*>(x_low), n);
        } else {
            hipLaunchKernelGGL(ef2_cast_f32_to_bf16_k, dim3(grid_1d(n)), dim3(256), 0, st,
                               x_f32, static_cast<__hip_bfloat16*>(x_low), n);
        }
        float alpha = 1.0f;
        ROCBLAS_CHECK(rocblas_gemm_ex(
            blas,
            rocblas_operation_none, rocblas_operation_none,
            l.N, static_cast<int>(rows), l.K,
            &alpha,
            l.w_low, dt, l.N,
            x_low, dt, l.K,
            &beta,
            y, rocblas_datatype_f32_r, l.N,
            y, rocblas_datatype_f32_r, l.N,
            rocblas_datatype_f32_r,
            rocblas_gemm_algo_standard, 0, 0));
        if (l.has_bias && l.b) {
            bias_add(st, y, l.b, rows, l.N);
        }
    } else {
        linear_fwd(blas, st, l, x_f32, y, rows, beta);
    }
}

// Strict IEEE FP32 Haiku [K, N] Linear Backward: dX[rows, K] = dY[rows, N] @ W[K, N]^T + beta * dX
inline void linear_bwd_dx(rocblas_handle blas, const LinearW& l,
                          const float* dy, float* dx, size_t rows, bool accumulate = false) {
    if (rows == 0) return;
    vprot::gemm_nn_t_f32(blas, static_cast<int>(rows), l.K, l.N,
                         dy, l.N, l.w, l.N, dx, l.K, 1.0f, accumulate ? 1.0f : 0.0f);
}

struct LnSave {
    const float* x = nullptr;
    float* mean = nullptr;
    float* rstd = nullptr;
};

inline LnSave ln_fwd(hipStream_t st, HipChunkedArena& arena, const LayerNormW& ln,
                     const float* x, float* y, size_t rows, bool save_stats = true) {
    LnSave s{};
    s.x = x;
    if (save_stats) {
        s.mean = arena.alloc<float>(rows);
        s.rstd = arena.alloc<float>(rows);
    }
    if (rows > 0) {
        hipLaunchKernelGGL(ef2_ln_fwd_k, dim3(static_cast<unsigned int>(rows)), dim3(pick_tg(ln.C)), 0, st,
                           x, ln.g, ln.b, y, s.mean, s.rstd, rows, ln.C, ln.eps, save_stats);
    }
    return s;
}

inline void ln_bwd_dx(hipStream_t st, const LayerNormW& ln, const LnSave& s,
                      const float* dy, float* dx, size_t rows, bool accumulate) {
    if (rows == 0) return;
    hipLaunchKernelGGL(ef2_ln_bwd_dx_k, dim3(static_cast<unsigned int>(rows)), dim3(pick_tg(ln.C)), 0, st,
                       s.x, dy, ln.g, s.mean, s.rstd, dx, rows, ln.C, accumulate);
}

// ============================================================================
// Exact Float64-Tabled RoPE Buffer (GPU)
// ============================================================================

struct RopeTableBuf {
    float* d_cos = nullptr;
    float* d_sin = nullptr;
    int max_pos = 0;
    int half_d = 0;

    ~RopeTableBuf() { release(); }

    void release() {
        if (d_cos) { (void)hipFree(d_cos); d_cos = nullptr; }
        if (d_sin) { (void)hipFree(d_sin); d_sin = nullptr; }
        max_pos = 0;
        half_d = 0;
    }

    void ensure(int need_pos, int D, double rope_base) {
        int hd = D / 2;
        if (need_pos <= max_pos && hd == half_d && d_cos && d_sin) return;
        release();
        int cap = std::max(need_pos, std::max(256, max_pos * 2));
        size_t elems = static_cast<size_t>(cap) * static_cast<size_t>(hd);
        std::vector<float> h_cos(elems), h_sin(elems);
        std::vector<double> inv_f(hd);
        for (int d = 0; d < hd; ++d) {
            inv_f[d] = std::pow(rope_base, -2.0 * static_cast<double>(d) / static_cast<double>(D));
        }
        for (int pos = 0; pos < cap; ++pos) {
            for (int d = 0; d < hd; ++d) {
                double ang = static_cast<double>(pos) * inv_f[d];
                h_cos[static_cast<size_t>(pos) * hd + d] = static_cast<float>(std::cos(ang));
                h_sin[static_cast<size_t>(pos) * hd + d] = static_cast<float>(std::sin(ang));
            }
        }
        HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_cos), elems * sizeof(float)));
        HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_sin), elems * sizeof(float)));
        HIP_CHECK(hipMemcpy(d_cos, h_cos.data(), elems * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_sin, h_sin.data(), elems * sizeof(float), hipMemcpyHostToDevice));
        max_pos = cap;
        half_d = hd;
    }
};

inline void apply_esmc_rope(hipStream_t st, float* x, const int32_t* d_pos,
                            const RopeTableBuf& tbl, int rows, int heads, int D, int ld, bool inverse) {
    size_t total = static_cast<size_t>(rows) * static_cast<size_t>(heads) * static_cast<size_t>(D / 2);
    if (total == 0) return;
    hipLaunchKernelGGL(ef2_rope_split_half_k, dim3(grid_1d(total)), dim3(256), 0, st,
                       x, d_pos, tbl.d_cos, tbl.d_sin, rows, heads, D, ld, inverse ? -1.0f : 1.0f);
}

// ============================================================================
// ESMC SDPA & Block Forward / Rematerialized Backward (Strict IEEE FP32)
// ============================================================================

inline void esmc_sdpa_forward(rocblas_handle blas, hipStream_t st, HipChunkedArena& arena,
                              int R, int H, int D, float scale,
                              const float* q, const float* k, const float* qkv_v, int v_ld, int v_off,
                              const int32_t* seq_id, float* ctx_out) {
    ArenaScope sc(arena);
    int C = H * D;
    size_t h_elems = static_cast<size_t>(H) * R * D;
    float* qh = arena.alloc<float>(h_elems);
    float* kh = arena.alloc<float>(h_elems);
    float* vh = arena.alloc<float>(h_elems);
    float* oh = arena.alloc<float>(h_elems);

    int g_h = grid_1d(h_elems);
    hipLaunchKernelGGL(ef2_to_heads_k, dim3(g_h), dim3(256), 0, st, q, qh, R, H, D, C, 0);
    hipLaunchKernelGGL(ef2_to_heads_k, dim3(g_h), dim3(256), 0, st, k, kh, R, H, D, C, 0);
    hipLaunchKernelGGL(ef2_to_heads_k, dim3(g_h), dim3(256), 0, st, qkv_v, vh, R, H, D, v_ld, v_off);

    size_t one_head_bytes = static_cast<size_t>(R) * R * sizeof(float);
    int chunk_h = std::max(1, std::min(H, static_cast<int>(kAttnChunkBytes / std::max<size_t>(1, one_head_bytes))));
    float* S = arena.alloc<float>(static_cast<size_t>(chunk_h) * R * R);
    int tg = pick_tg(R);

    for (int h0 = 0; h0 < H; h0 += chunk_h) {
        int nh = std::min(chunk_h, H - h0);
        size_t off = static_cast<size_t>(h0) * R * D;
        const float* q_sub = qh + off;
        const float* k_sub = kh + off;
        const float* v_sub = vh + off;
        float* o_sub = oh + off;

        vprot::gemm_strided_batched_f32(
            blas, false, true, R, R, D,
            q_sub, D, static_cast<int64_t>(R) * D,
            k_sub, D, static_cast<int64_t>(R) * D,
            S, R, static_cast<int64_t>(R) * R,
            nh, scale, 0.0f);
        hipLaunchKernelGGL(ef2_esmc_attn_softmax_k, dim3(static_cast<unsigned int>(nh * R)), dim3(tg), 0, st,
                           S, seq_id, nh, R);
        vprot::gemm_strided_batched_f32(
            blas, false, false, R, D, R,
            S, R, static_cast<int64_t>(R) * R,
            v_sub, D, static_cast<int64_t>(R) * D,
            o_sub, D, static_cast<int64_t>(R) * D,
            nh, 1.0f, 0.0f);
    }

    hipLaunchKernelGGL(ef2_from_heads_k, dim3(g_h), dim3(256), 0, st, oh, ctx_out, R, H, D, C, 0, 1.0f);
}

inline void esmc_sdpa_backward(rocblas_handle blas, hipStream_t st, HipChunkedArena& arena,
                               int R, int H, int D, float scale,
                               const float* q, const float* k, const float* qkv_v, int v_ld, int v_off,
                               const int32_t* seq_id, const float* dctx,
                               float* dq, float* dk, float* dqkv_v, int dv_ld, int dv_off,
                               bool drop_qk_grad) {
    ArenaScope sc(arena);
    int C = H * D;
    size_t h_elems = static_cast<size_t>(H) * R * D;
    float* qh = arena.alloc<float>(h_elems);
    float* kh = arena.alloc<float>(h_elems);
    float* vh = arena.alloc<float>(h_elems);
    float* doh = arena.alloc<float>(h_elems);
    float* dvh = arena.alloc<float>(h_elems);
    float* dqh = drop_qk_grad ? nullptr : arena.alloc<float>(h_elems);
    float* dkh = drop_qk_grad ? nullptr : arena.alloc<float>(h_elems);

    int g_h = grid_1d(h_elems);
    hipLaunchKernelGGL(ef2_to_heads_k, dim3(g_h), dim3(256), 0, st, q, qh, R, H, D, C, 0);
    hipLaunchKernelGGL(ef2_to_heads_k, dim3(g_h), dim3(256), 0, st, k, kh, R, H, D, C, 0);
    hipLaunchKernelGGL(ef2_to_heads_k, dim3(g_h), dim3(256), 0, st, qkv_v, vh, R, H, D, v_ld, v_off);
    hipLaunchKernelGGL(ef2_to_heads_k, dim3(g_h), dim3(256), 0, st, dctx, doh, R, H, D, C, 0);

    size_t one_head_bytes = static_cast<size_t>(R) * R * sizeof(float);
    int chunk_h = std::max(1, std::min(H, static_cast<int>(kAttnChunkBytes / std::max<size_t>(1, 2 * one_head_bytes))));
    float* P = arena.alloc<float>(static_cast<size_t>(chunk_h) * R * R);
    float* dP = drop_qk_grad ? nullptr : arena.alloc<float>(static_cast<size_t>(chunk_h) * R * R);
    int tg = pick_tg(R);

    for (int h0 = 0; h0 < H; h0 += chunk_h) {
        int nh = std::min(chunk_h, H - h0);
        size_t off = static_cast<size_t>(h0) * R * D;
        const float* q_sub = qh + off;
        const float* k_sub = kh + off;
        const float* v_sub = vh + off;
        const float* do_sub = doh + off;
        float* dv_sub = dvh + off;

        vprot::gemm_strided_batched_f32(
            blas, false, true, R, R, D,
            q_sub, D, static_cast<int64_t>(R) * D,
            k_sub, D, static_cast<int64_t>(R) * D,
            P, R, static_cast<int64_t>(R) * R,
            nh, scale, 0.0f);
        hipLaunchKernelGGL(ef2_esmc_attn_softmax_k, dim3(static_cast<unsigned int>(nh * R)), dim3(tg), 0, st,
                           P, seq_id, nh, R);

        // dV = P^T @ dO
        vprot::gemm_strided_batched_f32(
            blas, true, false, R, D, R,
            P, R, static_cast<int64_t>(R) * R,
            do_sub, D, static_cast<int64_t>(R) * D,
            dv_sub, D, static_cast<int64_t>(R) * D,
            nh, 1.0f, 0.0f);

        if (!drop_qk_grad) {
            float* dq_sub = dqh + off;
            float* dk_sub = dkh + off;
            // dP = dO @ V^T -> dS in place
            vprot::gemm_strided_batched_f32(
                blas, false, true, R, R, D,
                do_sub, D, static_cast<int64_t>(R) * D,
                v_sub, D, static_cast<int64_t>(R) * D,
                dP, R, static_cast<int64_t>(R) * R,
                nh, 1.0f, 0.0f);
            hipLaunchKernelGGL(ef2_esmc_attn_softmax_bwd_k, dim3(static_cast<unsigned int>(nh * R)), dim3(tg), 0, st,
                               dP, P, nh, R);
            // dQ = scale * dS @ K
            vprot::gemm_strided_batched_f32(
                blas, false, false, R, D, R,
                dP, R, static_cast<int64_t>(R) * R,
                k_sub, D, static_cast<int64_t>(R) * D,
                dq_sub, D, static_cast<int64_t>(R) * D,
                nh, scale, 0.0f);
            // dK = scale * dS^T @ Q
            vprot::gemm_strided_batched_f32(
                blas, true, false, R, D, R,
                dP, R, static_cast<int64_t>(R) * R,
                q_sub, D, static_cast<int64_t>(R) * D,
                dk_sub, D, static_cast<int64_t>(R) * D,
                nh, scale, 0.0f);
        }
    }

    hipLaunchKernelGGL(ef2_from_heads_k, dim3(g_h), dim3(256), 0, st, dvh, dqkv_v, R, H, D, dv_ld, dv_off, 1.0f);
    if (!drop_qk_grad) {
        hipLaunchKernelGGL(ef2_from_heads_k, dim3(g_h), dim3(256), 0, st, dqh, dq, R, H, D, C, 0, 1.0f);
        hipLaunchKernelGGL(ef2_from_heads_k, dim3(g_h), dim3(256), 0, st, dkh, dk, R, H, D, C, 0, 1.0f);
    }
}

struct EsmcBlockSave {
    LnSave l1, lq, lk, l2;
    float *xn1 = nullptr, *qkv = nullptr, *qraw = nullptr, *kraw = nullptr;
    float *q = nullptr, *k = nullptr, *ctx_buf = nullptr, *x1 = nullptr, *xn2 = nullptr, *h = nullptr;
};

inline EsmcBlockSave esmc_block_forward(rocblas_handle blas, hipStream_t st, HipChunkedArena& arena,
                                        const EsmcTowerW& t, const EsmcBlockW& b,
                                        const float* x0, float* x2,
                                        int R, const int32_t* seq_id, const int32_t* pos,
                                        const RopeTableBuf& rope_tbl, bool save_for_bwd, bool allow_low) {
    const int C = t.C, H = t.H, D = t.D, F = t.F;
    const size_t RC = static_cast<size_t>(R) * C;
    const size_t RF = static_cast<size_t>(R) * F;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    EsmcBlockSave s{};
    s.xn1 = arena.alloc<float>(RC);
    s.l1 = ln_fwd(st, arena, b.ln1, x0, s.xn1, R, save_for_bwd);
    s.qkv = arena.alloc<float>(RC * 3);
    linear_fwd_opt_low(blas, st, arena, b.qkv, s.xn1, s.qkv, R, allow_low);

    s.qraw = arena.alloc<float>(RC);
    s.kraw = arena.alloc<float>(RC);
    copy_cols(st, s.qkv, 3 * C, 0, s.qraw, C, 0, R, C);
    copy_cols(st, s.qkv, 3 * C, C, s.kraw, C, 0, R, C);

    s.q = arena.alloc<float>(RC);
    s.k = arena.alloc<float>(RC);
    s.lq = ln_fwd(st, arena, b.qn, s.qraw, s.q, R, save_for_bwd);
    s.lk = ln_fwd(st, arena, b.kn, s.kraw, s.k, R, save_for_bwd);
    apply_esmc_rope(st, s.q, pos, rope_tbl, R, H, D, C, false);
    apply_esmc_rope(st, s.k, pos, rope_tbl, R, H, D, C, false);

    s.ctx_buf = arena.alloc<float>(RC);
    esmc_sdpa_forward(blas, st, arena, R, H, D, scale, s.q, s.k, s.qkv, 3 * C, 2 * C, seq_id, s.ctx_buf);

    s.x1 = arena.alloc<float>(RC);
    {
        ArenaScope sc(arena);
        float* u = arena.alloc<float>(RC);
        linear_fwd_opt_low(blas, st, arena, b.out, s.ctx_buf, u, R, allow_low);
        add_scaled(st, s.x1, x0, u, t.residual, RC);
    }

    s.xn2 = arena.alloc<float>(RC);
    s.l2 = ln_fwd(st, arena, b.ln2, s.x1, s.xn2, R, save_for_bwd);
    s.h = arena.alloc<float>(RF * 2);
    linear_fwd_opt_low(blas, st, arena, b.fc1, s.xn2, s.h, R, allow_low);
    {
        ArenaScope sc(arena);
        float* g = arena.alloc<float>(RF);
        swiglu_fwd(st, s.h, g, R, F);
        float* u = arena.alloc<float>(RC);
        linear_fwd_opt_low(blas, st, arena, b.fc2, g, u, R, allow_low);
        add_scaled(st, x2, s.x1, u, t.residual, RC);
    }
    return s;
}

inline void esmc_block_backward(rocblas_handle blas, hipStream_t st, HipChunkedArena& arena,
                                const EsmcTowerW& t, const EsmcBlockW& b,
                                const EsmcBlockSave& s,
                                const float* dx2, float* dx0,
                                int R, const int32_t* seq_id, const int32_t* pos,
                                const RopeTableBuf& rope_tbl, bool compat_drop_rope_grad) {
    ArenaScope sc(arena);
    const int C = t.C, H = t.H, D = t.D, F = t.F;
    const size_t RC = static_cast<size_t>(R) * C;
    const size_t RF = static_cast<size_t>(R) * F;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    float* dx1 = arena.clone_f32(dx2, RC, st);
    float* du = arena.clone_f32(dx2, RC, st);
    scale_inplace(st, du, t.residual, RC);

    // FFN backward
    {
        ArenaScope fsc(arena);
        float* dg = arena.alloc<float>(RF);
        linear_bwd_dx(blas, b.fc2, du, dg, R, false);
        float* dh = arena.alloc<float>(RF * 2);
        swiglu_bwd(st, s.h, dg, dh, R, F);
        float* dxn2 = arena.alloc<float>(RC);
        linear_bwd_dx(blas, b.fc1, dh, dxn2, R, false);
        ln_bwd_dx(st, b.ln2, s.l2, dxn2, dx1, R, true);
    }

    // Attention backward
    HIP_CHECK(hipMemcpyAsync(du, dx1, RC * sizeof(float), hipMemcpyDeviceToDevice, st));
    scale_inplace(st, du, t.residual, RC);
    float* dctx = arena.alloc<float>(RC);
    linear_bwd_dx(blas, b.out, du, dctx, R, false);

    float* dqkv = arena.alloc_zeros(RC * 3, st);
    float* dq = compat_drop_rope_grad ? nullptr : arena.alloc<float>(RC);
    float* dk = compat_drop_rope_grad ? nullptr : arena.alloc<float>(RC);
    esmc_sdpa_backward(blas, st, arena, R, H, D, scale,
                       s.q, s.k, s.qkv, 3 * C, 2 * C, seq_id, dctx,
                       dq, dk, dqkv, 3 * C, 2 * C, compat_drop_rope_grad);

    if (!compat_drop_rope_grad) {
        apply_esmc_rope(st, dq, pos, rope_tbl, R, H, D, C, true);
        apply_esmc_rope(st, dk, pos, rope_tbl, R, H, D, C, true);
        float* dqr = arena.alloc<float>(RC);
        float* dkr = arena.alloc<float>(RC);
        ln_bwd_dx(st, b.qn, s.lq, dq, dqr, R, false);
        ln_bwd_dx(st, b.kn, s.lk, dk, dkr, R, false);
        copy_cols(st, dqr, C, 0, dqkv, 3 * C, 0, R, C);
        copy_cols(st, dkr, C, 0, dqkv, 3 * C, C, R, C);
    }

    float* dxn1 = arena.alloc<float>(RC);
    linear_bwd_dx(blas, b.qkv, dqkv, dxn1, R, false);
    ln_bwd_dx(st, b.ln1, s.l1, dxn1, dx1, R, true);
    HIP_CHECK(hipMemcpyAsync(dx0, dx1, RC * sizeof(float), hipMemcpyDeviceToDevice, st));
}

// ============================================================================
// ESMFold2 Shim, Atom Encoder, TriMul & PairTransition (Strict FP32 Backward)
// ============================================================================

inline void shim_forward(rocblas_handle blas, hipStream_t st, HipChunkedArena& arena, const ShimW& m,
                         const std::vector<float*>& states, int R,
                         const int32_t* token_to_row, int T, float* lm_z, bool allow_low) {
    ArenaScope sc(arena);
    const int Cm = m.Cm, P = m.P, S = m.S;
    const size_t RCm = static_cast<size_t>(R) * Cm;

    float* xmix = arena.alloc_zeros(RCm, st);
    {
        ArenaScope lsc(arena);
        float* xn = arena.alloc<float>(RCm);
        for (int k = 0; k < S; ++k) {
            ln_fwd(st, arena, m.norm, states[k], xn, R, false);
            axpy(st, xmix, xn, static_cast<float>(m.mix_host[k]), RCm);
        }
    }
    float* acc = arena.alloc<float>(static_cast<size_t>(R) * P);
    float* single = arena.alloc<float>(static_cast<size_t>(R) * P);
    linear_fwd_opt_low(blas, st, arena, m.proj, xmix, acc, R, allow_low);
    linear_fwd(blas, st, m.down, acc, single, R);

    float* z1 = arena.alloc<float>(P);
    float* zero_row = arena.alloc<float>(P);
    linear_fwd(blas, st, m.proj, m.norm.b, z1, 1);
    linear_fwd(blas, st, m.down, z1, zero_row, 1);

    float* s_tok = arena.alloc<float>(static_cast<size_t>(T) * P);
    size_t tp = static_cast<size_t>(T) * P;
    hipLaunchKernelGGL(ef2_scatter_tokens_k, dim3(grid_1d(tp)), dim3(256), 0, st,
                       single, token_to_row, zero_row, s_tok, T, P);

    int bi = std::max(1, std::min(T, static_cast<int>((32ULL << 20) / (static_cast<size_t>(T) * 2 * P * sizeof(float)))));
    for (int i0 = 0; i0 < T; i0 += bi) {
        ArenaScope bsc(arena);
        int b = std::min(bi, T - i0);
        size_t cells = static_cast<size_t>(b) * T;
        float* join = arena.alloc<float>(cells * 2 * P);
        hipLaunchKernelGGL(ef2_pair_join_k, dim3(grid_1d(cells * P)), dim3(256), 0, st,
                           s_tok, join, T, i0, b, P);
        float* pre = arena.alloc<float>(cells * P);
        float* h = arena.alloc<float>(cells * P);
        float* o = arena.alloc<float>(cells * P);
        linear_fwd_opt_low(blas, st, arena, m.mlp1, join, pre, cells, allow_low);
        gelu_fwd(st, pre, h, cells * P);
        linear_fwd_opt_low(blas, st, arena, m.mlp2, h, o, cells, allow_low);
        float* out_sub = lm_z + static_cast<size_t>(i0) * T * P;
        ln_fwd(st, arena, m.pair_norm, o, out_sub, cells, false);
    }
}

inline void atom_encoder_forward(rocblas_handle blas, hipStream_t st, HipChunkedArena& arena,
                                 const AtomEncoderW& ae,
                                 const float* atom_feat, const float* atom_mask,
                                 const int32_t* valid_atoms, const float* cosT, const float* sinT,
                                 const int32_t* tok_start, const int32_t* tok_atoms,
                                 int A, int nValid, int T, int Si, float* s_inputs) {
    ArenaScope sc(arena);
    const int Ca = ae.Ca, Hd = ae.hidden, Ct = ae.Ct;
    const size_t ACa = static_cast<size_t>(A) * Ca;
    const size_t ACt = static_cast<size_t>(A) * Ct;
    const int heads = Ca / 32;
    const int hw = std::min(ae.hw, A);
    const int W = 2 * hw + 1;

    float* pre = arena.alloc<float>(ACa);
    linear_fwd(blas, st, ae.lin, atom_feat, pre, A);
    float* c0 = arena.alloc<float>(ACa);
    ln_fwd(st, arena, ae.norm, pre, c0, A, false);
    float* sc0 = arena.alloc<float>(ACa);
    silu_fwd(st, c0, sc0, ACa);
    float* x = arena.clone_f32(c0, ACa, st);

    int tg_ca = pick_tg(Ca);
    for (const auto& blk : ae.blocks) {
        ArenaScope bsc(arena);
        float* mod = arena.alloc<float>(ACa * 6);
        linear_fwd(blas, st, blk.adaln, sc0, mod, A);

        float* xm1 = arena.alloc<float>(ACa);
        hipLaunchKernelGGL(ef2_rms_mod_fwd_k, dim3(static_cast<unsigned int>(A)), dim3(tg_ca), 0, st,
                           x, mod, xm1, A, Ca, 0, 1);

        float* qkv = arena.alloc<float>(ACa * 3);
        linear_fwd(blas, st, blk.qkv, xm1, qkv, A);
        size_t qk_n = static_cast<size_t>(A) * 2 * heads;
        hipLaunchKernelGGL(ef2_atom_qk_prep_k, dim3(grid_1d(qk_n, 128)), dim3(128), 0, st,
                           qkv, cosT, sinT, A, Ca);

        float* P = arena.alloc<float>(static_cast<size_t>(heads) * std::max(1, nValid) * W);
        float* ctx_a = arena.alloc_zeros(ACa, st);
        if (nValid > 0) {
            float sc_swa = 1.0f / std::sqrt(32.0f);
            size_t sn = static_cast<size_t>(heads) * nValid;
            hipLaunchKernelGGL(ef2_swa_scores_k, dim3(grid_1d(sn, 128)), dim3(128), 0, st,
                               qkv, valid_atoms, P, nValid, hw, Ca, sc_swa);
            hipLaunchKernelGGL(ef2_swa_apply_k, dim3(grid_1d(sn * 32)), dim3(256), 0, st,
                               qkv, valid_atoms, P, ctx_a, nValid, hw, Ca);
        }

        float* g = arena.alloc<float>(ACa);
        linear_fwd(blas, st, blk.gate, xm1, g, A);
        float* cg = arena.alloc<float>(ACa);
        hipLaunchKernelGGL(ef2_atom_gate_live_k, dim3(grid_1d(ACa)), dim3(256), 0, st,
                           ctx_a, g, atom_mask, cg, A, Ca);

        float* att = arena.alloc<float>(ACa);
        linear_fwd(blas, st, blk.out, cg, att, A);
        hipLaunchKernelGGL(ef2_atom_gated_add_k, dim3(grid_1d(ACa)), dim3(256), 0, st,
                           x, mod, att, A, Ca, 2);

        float* xm2 = arena.alloc<float>(ACa);
        hipLaunchKernelGGL(ef2_rms_mod_fwd_k, dim3(static_cast<unsigned int>(A)), dim3(tg_ca), 0, st,
                           x, mod, xm2, A, Ca, 3, 4);

        float* h = arena.alloc<float>(static_cast<size_t>(A) * 2 * Hd);
        linear_fwd(blas, st, blk.up, xm2, h, A);
        float* sg = arena.alloc<float>(static_cast<size_t>(A) * Hd);
        swiglu_fwd(st, h, sg, A, Hd);
        float* ff = arena.alloc<float>(ACa);
        linear_fwd(blas, st, blk.down, sg, ff, A);
        hipLaunchKernelGGL(ef2_atom_gated_add_k, dim3(grid_1d(ACa)), dim3(256), 0, st,
                           x, mod, ff, A, Ca, 5);
    }

    float* tok_pre = arena.alloc<float>(ACt);
    linear_fwd(blas, st, ae.to_token, x, tok_pre, A);
    relu_out(st, tok_pre, tok_pre, ACt);

    size_t pool_n = static_cast<size_t>(T) * Ct;
    hipLaunchKernelGGL(ef2_atom_pool_to_sinputs_k, dim3(grid_1d(pool_n)), dim3(256), 0, st,
                       tok_pre, tok_start, tok_atoms, s_inputs, T, Ct, Si);
}

struct TriMulSave {
    LnSave ln_in, ln_c;
    float *xn = nullptr, *proj = nullptr, *gate = nullptr;
    float *A = nullptr, *B = nullptr, *center = nullptr, *cn = nullptr, *og = nullptr;
    int T = 0;
};

inline TriMulSave trimul_forward(rocblas_handle blas, hipStream_t st, HipChunkedArena& arena,
                                 const TriMulW& m, const float* pair, float* out,
                                 int T, bool save_for_bwd) {
    const size_t TT = static_cast<size_t>(T) * T;
    const int I = m.I, I2 = 2 * I;

    TriMulSave s{};
    s.T = T;
    s.xn = arena.alloc<float>(TT * m.C);
    s.ln_in = ln_fwd(st, arena, m.ln_in, pair, s.xn, TT, save_for_bwd);
    s.proj = arena.alloc<float>(TT * I2);
    s.gate = arena.alloc<float>(TT * I2);
    linear_fwd(blas, st, m.proj, s.xn, s.proj, TT);
    linear_fwd(blas, st, m.gate, s.xn, s.gate, TT);
    sigmoid_inplace(st, s.gate, TT * I2);

    s.A = arena.alloc<float>(static_cast<size_t>(I) * TT);
    s.B = arena.alloc<float>(static_cast<size_t>(I) * TT);
    s.center = arena.alloc<float>(TT * I);
    s.cn = arena.alloc<float>(TT * I);
    s.og = arena.alloc<float>(TT * m.C);

    {
        ArenaScope sc(arena);
        unsigned int gx2 = static_cast<unsigned int>((I2 + 31) / 32);
        unsigned int gx1 = static_cast<unsigned int>((I + 31) / 32);
        unsigned int gy = static_cast<unsigned int>((TT + 31) / 32);
        hipLaunchKernelGGL(ef2_tri_split_ab_tiled_k, dim3(gx2, gy), dim3(32, 8), 0, st,
                           s.proj, s.gate, s.A, s.B, TT, I);
        float* ccm = arena.alloc<float>(static_cast<size_t>(I) * TT);
        if (m.outgoing) {
            // O_c = A_c @ B_c^T
            vprot::gemm_strided_batched_f32(blas, false, true, T, T, T,
                                            s.A, T, static_cast<int64_t>(TT),
                                            s.B, T, static_cast<int64_t>(TT),
                                            ccm, T, static_cast<int64_t>(TT), I);
        } else {
            // Incoming (swap_ab=true): O_c = A_c^T @ B_c
            vprot::gemm_strided_batched_f32(blas, true, false, T, T, T,
                                            s.A, T, static_cast<int64_t>(TT),
                                            s.B, T, static_cast<int64_t>(TT),
                                            ccm, T, static_cast<int64_t>(TT), I);
        }
        hipLaunchKernelGGL(ef2_tri_merge_center_tiled_k, dim3(gx1, gy), dim3(32, 8), 0, st,
                           ccm, s.center, TT, I);
    }

    s.ln_c = ln_fwd(st, arena, m.ln_center, s.center, s.cn, TT, save_for_bwd);
    linear_fwd(blas, st, m.out, s.cn, out, TT);
    linear_fwd(blas, st, m.gating, s.xn, s.og, TT);
    sigmoid_inplace(st, s.og, TT * m.C);
    mul_out(st, out, out, s.og, TT * m.C);
    return s;
}

inline void trimul_backward(rocblas_handle blas, hipStream_t st, HipChunkedArena& arena,
                            const TriMulW& m, const TriMulSave& s,
                            const float* dout, float* dpair) {
    ArenaScope sc(arena);
    const int T = s.T, I = m.I, I2 = 2 * I;
    const size_t TT = static_cast<size_t>(T) * T;

    float* pre = arena.alloc<float>(TT * m.C);
    linear_fwd(blas, st, m.out, s.cn, pre, TT);
    float* dpre = arena.alloc<float>(TT * m.C);
    float* dgl = arena.alloc<float>(TT * m.C);
    gate_bwd(st, dout, pre, s.og, dpre, dgl, TT * m.C);

    float* dxn = arena.alloc<float>(TT * m.C);
    linear_bwd_dx(blas, m.gating, dgl, dxn, TT, false);

    float* dcn = arena.alloc<float>(TT * I);
    linear_bwd_dx(blas, m.out, dpre, dcn, TT, false);

    float* dcenter = arena.alloc<float>(TT * I);
    ln_bwd_dx(st, m.ln_center, s.ln_c, dcn, dcenter, TT, false);

    unsigned int gx1 = static_cast<unsigned int>((I + 31) / 32);
    unsigned int gx2 = static_cast<unsigned int>((I2 + 31) / 32);
    unsigned int gy = static_cast<unsigned int>((TT + 31) / 32);
    float* dccm = arena.alloc<float>(static_cast<size_t>(I) * TT);
    hipLaunchKernelGGL(ef2_tri_split_dcenter_tiled_k, dim3(gx1, gy), dim3(32, 8), 0, st,
                       dcenter, dccm, TT, I);

    float* dA = arena.alloc<float>(static_cast<size_t>(I) * TT);
    float* dB = arena.alloc<float>(static_cast<size_t>(I) * TT);
    if (m.outgoing) {
        // O = A @ B^T => dA = dO @ B, dB = dO^T @ A
        vprot::gemm_strided_batched_f32(blas, false, false, T, T, T,
                                        dccm, T, static_cast<int64_t>(TT),
                                        s.B, T, static_cast<int64_t>(TT),
                                        dA, T, static_cast<int64_t>(TT), I);
        vprot::gemm_strided_batched_f32(blas, true, false, T, T, T,
                                        dccm, T, static_cast<int64_t>(TT),
                                        s.A, T, static_cast<int64_t>(TT),
                                        dB, T, static_cast<int64_t>(TT), I);
    } else {
        // O = A^T @ B => dA = B @ dO^T, dB = A @ dO
        vprot::gemm_strided_batched_f32(blas, false, true, T, T, T,
                                        s.B, T, static_cast<int64_t>(TT),
                                        dccm, T, static_cast<int64_t>(TT),
                                        dA, T, static_cast<int64_t>(TT), I);
        vprot::gemm_strided_batched_f32(blas, false, false, T, T, T,
                                        s.A, T, static_cast<int64_t>(TT),
                                        dccm, T, static_cast<int64_t>(TT),
                                        dB, T, static_cast<int64_t>(TT), I);
    }

    float* dproj = arena.alloc<float>(TT * I2);
    float* dgp = arena.alloc<float>(TT * I2);
    hipLaunchKernelGGL(ef2_tri_merge_gate_bwd_tiled_k, dim3(gx2, gy), dim3(32, 8), 0, st,
                       dA, dB, s.proj, s.gate, dproj, dgp, TT, I);

    linear_bwd_dx(blas, m.proj, dproj, dxn, TT, true);
    linear_bwd_dx(blas, m.gate, dgp, dxn, TT, true);
    ln_bwd_dx(st, m.ln_in, s.ln_in, dxn, dpair, TT, true);
}

struct GtSave {
    LnSave ln;
    float *xn = nullptr, *h = nullptr;
    size_t rows = 0;
};

inline GtSave pair_trans_forward(rocblas_handle blas, hipStream_t st, HipChunkedArena& arena,
                                 const PairTransW& t, const float* x, float* out_accum,
                                 size_t rows, bool save_for_bwd) {
    GtSave s{};
    s.rows = rows;
    s.xn = arena.alloc<float>(rows * t.C);
    s.ln = ln_fwd(st, arena, t.ln, x, s.xn, rows, save_for_bwd);
    s.h = arena.alloc<float>(rows * 2 * t.F);
    linear_fwd(blas, st, t.t1, s.xn, s.h, rows);
    {
        ArenaScope sc(arena);
        float* g = arena.alloc<float>(rows * t.F);
        swiglu_fwd(st, s.h, g, rows, t.F);
        linear_fwd(blas, st, t.t2, g, out_accum, rows, 1.0f);
    }
    return s;
}

inline void pair_trans_backward(rocblas_handle blas, hipStream_t st, HipChunkedArena& arena,
                                const PairTransW& t, const GtSave& s,
                                const float* dout, float* dx) {
    ArenaScope sc(arena);
    const size_t rows = s.rows;
    float* dg = arena.alloc<float>(rows * t.F);
    linear_bwd_dx(blas, t.t2, dout, dg, rows, false);
    float* dh = arena.alloc<float>(rows * 2 * t.F);
    swiglu_bwd(st, s.h, dg, dh, rows, t.F);
    float* dxn = arena.alloc<float>(rows * t.C);
    linear_bwd_dx(blas, t.t1, dh, dxn, rows, false);
    ln_bwd_dx(st, t.ln, s.ln, dxn, dx, rows, true);
}

struct PairBlockSave {
    TriMulSave t_out, t_in;
    GtSave gt;
};

inline void pair_block_forward_inplace(rocblas_handle blas, hipStream_t st, HipChunkedArena& arena,
                                       const TrunkBlockW& blk, float* z, int T, int P) {
    ArenaScope sc(arena);
    const size_t TTP = static_cast<size_t>(T) * T * P;
    float* u = arena.alloc<float>(TTP);
    {
        ArenaScope s1(arena);
        trimul_forward(blas, st, arena, blk.tri_out, z, u, T, false);
        add_inplace(st, z, u, TTP);
    }
    {
        ArenaScope s2(arena);
        trimul_forward(blas, st, arena, blk.tri_in, z, u, T, false);
        add_inplace(st, z, u, TTP);
    }
    {
        ArenaScope s3(arena);
        pair_trans_forward(blas, st, arena, blk.pair_trans, z, z, static_cast<size_t>(T) * T, false);
    }
}

inline PairBlockSave pair_block_forward_save(rocblas_handle blas, hipStream_t st, HipChunkedArena& arena,
                                             const TrunkBlockW& blk, const float* z0, int T, int P) {
    const size_t TTP = static_cast<size_t>(T) * T * P;
    PairBlockSave bs{};
    float* z1 = arena.clone_f32(z0, TTP, st);
    {
        float* u = arena.alloc<float>(TTP);
        bs.t_out = trimul_forward(blas, st, arena, blk.tri_out, z0, u, T, true);
        add_inplace(st, z1, u, TTP);
    }
    float* z2 = arena.clone_f32(z1, TTP, st);
    {
        float* u = arena.alloc<float>(TTP);
        bs.t_in = trimul_forward(blas, st, arena, blk.tri_in, z1, u, T, true);
        add_inplace(st, z2, u, TTP);
    }
    float* z3 = arena.clone_f32(z2, TTP, st);
    bs.gt = pair_trans_forward(blas, st, arena, blk.pair_trans, z2, z3, static_cast<size_t>(T) * T, true);
    return bs;
}

inline void pair_block_backward(rocblas_handle blas, hipStream_t st, HipChunkedArena& arena,
                                const TrunkBlockW& blk, const PairBlockSave& bs, float* dz) {
    pair_trans_backward(blas, st, arena, blk.pair_trans, bs.gt, dz, dz);
    trimul_backward(blas, st, arena, blk.tri_in, bs.t_in, dz, dz);
    trimul_backward(blas, st, arena, blk.tri_out, bs.t_out, dz, dz);
}

}  // namespace

// ============================================================================
// Ef2InvEngine::Impl
// ============================================================================

struct Ef2InvEngine::Impl {
    hipStream_t stream = nullptr;
    rocblas_handle blas = nullptr;
    HipChunkedArena arena;
    RopeTableBuf rope_tbl;
    Ef2InvModelInfo info;
    EsmcTowerW esmc;
    std::vector<std::unique_ptr<TrunkBundle>> trunks;

    float* d_bin_dist = nullptr;
    std::vector<float> h_bin_dist;
    bool loaded = false;
    bool prefer_fp16 = true;

    Impl() {
        HIP_CHECK(hipStreamCreate(&stream));
        ROCBLAS_CHECK(rocblas_create_handle(&blas));
        ROCBLAS_CHECK(rocblas_set_stream(blas, stream));
        // Strict IEEE FP32 determinism: disable non-deterministic split-K atomics
        ROCBLAS_CHECK(rocblas_set_atomics_mode(blas, rocblas_atomics_not_allowed));
        prefer_fp16 = vprot::rocm_prefer_fp16_fast();
    }

    ~Impl() {
        if (d_bin_dist) (void)hipFree(d_bin_dist);
        arena.release();
        rope_tbl.release();
        trunks.clear();
        esmc.slab.release();
        if (blas) rocblas_destroy_handle(blas);
        if (stream) (void)hipStreamDestroy(stream);
    }

    void load_esmc(const std::string& path, bool fast_mode) {
        esmc.slab.load(path, /*build_low_2d_shadow=*/fast_mode, prefer_fp16, stream);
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
            l.low_is_fp16 = esmc.slab.low_is_fp16;
            l.w = esmc.slab.f32(p + "/weights", static_cast<size_t>(K) * N);
            l.w_low = esmc.slab.low_opt(p + "/weights");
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
        tb->slab.load(path, /*build_low_2d_shadow=*/fast_mode, prefer_fp16, stream);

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
            l.low_is_fp16 = tb->slab.low_is_fp16;
            l.w = tb->slab.f32(w_k, static_cast<size_t>(K) * N);
            l.w_low = tb->slab.low_opt(w_k);
            if (bias) l.b = tb->slab.f32(b_k, N);
            return l;
        };

        // 1. Shim
        tb->shim.Cm = Cm;
        tb->shim.P = P;
        tb->shim.S = S;
        tb->shim.combine = tb->slab.f32("lm/combine", S);
        {
            std::vector<float> h_c(S);
            HIP_CHECK(hipMemcpy(h_c.data(), tb->shim.combine, S * sizeof(float), hipMemcpyDeviceToHost));
            double mx = -1e300, sum = 0.0;
            tb->shim.mix_host.resize(S);
            for (int k = 0; k < S; ++k) mx = std::max(mx, static_cast<double>(h_c[k]));
            for (int k = 0; k < S; ++k) {
                tb->shim.mix_host[k] = std::exp(static_cast<double>(h_c[k]) - mx);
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

    // Structure branch forward (+ optional strict IEEE FP32 backward -> d_logits_out [L_b * 20]).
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
        const bool allow_fwd_only_low = info.fast_mode;

        rope_tbl.ensure(feat.R_lm + 4, esmc.D, esmc.rope_base);
        arena.reset();

        // Upload host inputs
        float* d_logits = arena.alloc<float>(static_cast<size_t>(L_b) * 20);
        float* d_probs = arena.alloc<float>(static_cast<size_t>(L_b) * 20);
        HIP_CHECK(hipMemcpyAsync(d_logits, logits.data(), static_cast<size_t>(L_b) * 20 * sizeof(float),
                                 hipMemcpyHostToDevice, stream));

        int32_t* d_lm_ids = arena.alloc<int32_t>(feat.R_lm);
        int32_t* d_lm_seq = arena.alloc<int32_t>(feat.R_lm);
        int32_t* d_t2r = arena.alloc<int32_t>(T);
        HIP_CHECK(hipMemcpyAsync(d_lm_ids, feat.lm_ids.data(), feat.R_lm * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_lm_seq, feat.lm_seq_id.data(), feat.R_lm * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_t2r, feat.token_to_lm_row.data(), T * sizeof(int32_t), hipMemcpyHostToDevice, stream));

        std::vector<int32_t> h_tgt_aa(L_t);
        for (int i = 0; i < L_t; ++i) {
            int lm_id = feat.lm_ids[1 + i];
            char aa = (lm_id >= ESM_AA_OFFSET && lm_id < ESM_AA_OFFSET + 20) ? ESM_AA_20[lm_id - ESM_AA_OFFSET] : 'A';
            int fi = aa_to_ft_idx(aa);
            h_tgt_aa[i] = fi >= 0 ? fi : 0;
        }
        int32_t* d_tgt_aa = arena.alloc<int32_t>(std::max(1, L_t));
        if (L_t > 0) {
            HIP_CHECK(hipMemcpyAsync(d_tgt_aa, h_tgt_aa.data(), L_t * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        }

        int32_t* d_ri = arena.alloc<int32_t>(T);
        int32_t* d_asym = arena.alloc<int32_t>(T);
        int32_t* d_sym = arena.alloc<int32_t>(T);
        int32_t* d_ent = arena.alloc<int32_t>(T);
        int32_t* d_ti = arena.alloc<int32_t>(T);
        HIP_CHECK(hipMemcpyAsync(d_ri, feat.residue_index.data(), T * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_asym, feat.asym_id.data(), T * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_sym, feat.sym_id.data(), T * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_ent, feat.entity_id.data(), T * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_ti, feat.token_index.data(), T * sizeof(int32_t), hipMemcpyHostToDevice, stream));

        std::vector<uint8_t> h_binder(T, 0), h_target(T, 0), h_epi(T, 0);
        for (int i = 0; i < L_t; ++i) h_target[i] = 1;
        for (int i = L_t; i < T; ++i) h_binder[i] = 1;
        for (int hi : hotspot_idx) {
            if (hi >= 0 && hi < L_t) h_epi[hi] = 1;
        }
        uint8_t* d_binder = arena.alloc<uint8_t>(T);
        uint8_t* d_target = arena.alloc<uint8_t>(T);
        uint8_t* d_epi = arena.alloc<uint8_t>(T);
        HIP_CHECK(hipMemcpyAsync(d_binder, h_binder.data(), T, hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_target, h_target.data(), T, hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_epi, h_epi.data(), T, hipMemcpyHostToDevice, stream));

        const int A = feat.A;
        float* d_afeat = arena.alloc<float>(static_cast<size_t>(A) * 389);
        float* d_amask = arena.alloc<float>(A);
        int32_t* d_valid = arena.alloc<int32_t>(std::max<size_t>(1, feat.valid_atoms.size()));
        float* d_cosT = arena.alloc<float>(static_cast<size_t>(A) * 16);
        float* d_sinT = arena.alloc<float>(static_cast<size_t>(A) * 16);
        int32_t* d_tstart = arena.alloc<int32_t>(T + 1);
        int32_t* d_tatoms = arena.alloc<int32_t>(A);
        HIP_CHECK(hipMemcpyAsync(d_afeat, feat.atom_feat.data(), static_cast<size_t>(A) * 389 * sizeof(float), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_amask, feat.atom_mask.data(), A * sizeof(float), hipMemcpyHostToDevice, stream));
        if (!feat.valid_atoms.empty()) {
            HIP_CHECK(hipMemcpyAsync(d_valid, feat.valid_atoms.data(), feat.valid_atoms.size() * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        }
        HIP_CHECK(hipMemcpyAsync(d_cosT, feat.cosT.data(), static_cast<size_t>(A) * 16 * sizeof(float), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_sinT, feat.sinT.data(), static_cast<size_t>(A) * 16 * sizeof(float), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_tstart, feat.tok_start.data(), (T + 1) * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_tatoms, feat.tok_atoms.data(), A * sizeof(int32_t), hipMemcpyHostToDevice, stream));

        // Persistent tensors across forward -> backward
        float* d_sIn = arena.alloc_zeros(static_cast<size_t>(T) * Si, stream);
        float* d_zi = arena.alloc<float>(TTP);
        std::vector<float*> zPrev(loops), zIn(loops);
        float* d_z = arena.alloc<float>(TTP);
        float* d_dgram = arena.alloc<float>(TTB);
        float* d_ddgram = compute_grad ? arena.alloc_zeros(TTB, stream) : nullptr;
        float* d_row_intra = arena.alloc<float>(T);
        float* d_row_inter = arena.alloc<float>(T);
        float* d_row_epi = arena.alloc<float>(T);
        float* d_esq = arena.alloc<float>(static_cast<size_t>(L_b) * L_b);

        float inv_T = 1.0f / temperature;

        // 0. Softmax(logits / T)
        hipLaunchKernelGGL(ef2_softmax_temp_fwd_k, dim3(grid_1d(L_b)), dim3(256), 0, stream,
                           d_logits, d_probs, L_b, inv_T);

        // 1. Discrete ESMC forward -> hidden states -> Shim -> d_lmZ
        float* d_lmZ = arena.alloc<float>(TTP);
        {
            ArenaScope esmc_sc(arena);
            const size_t RC = static_cast<size_t>(feat.R_lm) * esmc.C;
            std::vector<float*> states(esmc.layers + 1);
            for (int l = 0; l <= esmc.layers; ++l) states[l] = arena.alloc<float>(RC);

            hipLaunchKernelGGL(ef2_embed_lookup_k, dim3(grid_1d(RC)), dim3(256), 0, stream,
                               d_lm_ids, esmc.embed, states[0], feat.R_lm, esmc.C, esmc.vocab);

            for (int l = 0; l < esmc.layers; ++l) {
                ArenaScope bsc(arena);
                esmc_block_forward(blas, stream, arena, esmc, esmc.blocks[l], states[l], states[l + 1],
                                   feat.R_lm, d_lm_seq, nullptr, rope_tbl, /*save_for_bwd=*/false,
                                   /*allow_low=*/allow_fwd_only_low);
            }
            float* final_out = arena.alloc<float>(RC);
            ln_fwd(stream, arena, esmc.final_norm, states[esmc.layers], final_out, feat.R_lm, false);
            states[esmc.layers] = final_out;

            shim_forward(blas, stream, arena, tb.shim, states, feat.R_lm, d_t2r, T, d_lmZ, allow_fwd_only_low);
        }
        if (lm_dropout > 0.0f) {
            hipLaunchKernelGGL(ef2_dropout_hash_k, dim3(grid_1d(TTP)), dim3(256), 0, stream,
                               d_lmZ, d_lmZ, TTP, drop_seed, 7777ULL, lm_dropout);
        }

        // 2. Atom Attention Encoder -> s_inputs[:, :Ct] + splice soft aatype
        atom_encoder_forward(blas, stream, arena, tb.atom, d_afeat, d_amask, d_valid, d_cosT, d_sinT,
                             d_tstart, d_tatoms, A, static_cast<int>(feat.valid_atoms.size()), T, Si, d_sIn);
        hipLaunchKernelGGL(ef2_splice_soft_aatype_k, dim3(grid_1d(static_cast<size_t>(T) * FT_NUM_RES_TYPES)), dim3(256), 0, stream,
                           d_tgt_aa, d_probs, d_sIn, L_t, L_b, tb.atom.Ct, Si);

        // 3. ZInit
        {
            ArenaScope zsc(arena);
            float* rows = arena.alloc<float>(static_cast<size_t>(T) * P);
            float* cols = arena.alloc<float>(static_cast<size_t>(T) * P);
            linear_fwd(blas, stream, tb.zinit.z1, d_sIn, rows, T);
            linear_fwd(blas, stream, tb.zinit.z2, d_sIn, cols, T);
            hipLaunchKernelGGL(ef2_outer_sum_k, dim3(grid_1d(TTP)), dim3(256), 0, stream,
                               rows, cols, nullptr, tb.zinit.bond, d_lmZ, d_zi, T, P);
            float* oh = arena.alloc<float>(TT * 139);
            hipLaunchKernelGGL(ef2_rel_onehot_k, dim3(grid_1d(TT * 139)), dim3(256), 0, stream,
                               d_ri, d_asym, d_sym, d_ent, d_ti, oh, T);
            linear_fwd(blas, stream, tb.zinit.rel, oh, d_zi, TT, 1.0f);
        }

        // 4. FoldingTrunk recycle loops (strict IEEE FP32)
        zPrev[0] = arena.alloc_zeros(TTP, stream);
        for (int l = 0; l < loops; ++l) {
            zIn[l] = arena.alloc<float>(TTP);
            {
                ArenaScope rsc(arena);
                float* xn = arena.alloc<float>(TTP);
                ln_fwd(stream, arena, tb.rec_norm, zPrev[l], xn, TT, false);
                linear_fwd(blas, stream, tb.rec_proj, xn, zIn[l], TT);
                add_inplace(stream, zIn[l], d_zi, TTP);
            }
            float* zo = (l + 1 < loops) ? arena.clone_f32(zIn[l], TTP, stream) : d_z;
            if (l + 1 == loops) {
                HIP_CHECK(hipMemcpyAsync(d_z, zIn[l], TTP * sizeof(float), hipMemcpyDeviceToDevice, stream));
            }
            for (size_t k = 0; k < tb.blocks.size(); ++k) {
                pair_block_forward_inplace(blas, stream, arena, tb.blocks[k], zo, T, P);
            }
            if (l + 1 < loops) zPrev[l + 1] = zo;
        }

        // 5. Distogram forward: (z + z^T) @ W + b
        {
            ArenaScope dsc(arena);
            float* zs = arena.alloc<float>(TTP);
            hipLaunchKernelGGL(ef2_sym_k, dim3(grid_1d(TTP)), dim3(256), 0, stream, d_z, zs, T, P, false);
            linear_fwd(blas, stream, tb.disto, zs, d_dgram, TT);
        }

        // 6. Structural losses forward (+ intra/inter/epitope backward directly into d_ddgram)
        {
            ArenaScope lsc(arena);
            float* d_metric = arena.alloc<float>(TT);
            float* d_pair_w = arena.alloc<float>(TT);

            auto enc_contact = [&](const uint8_t* row_mask, const uint8_t* col_mask,
                                   float* row_vals_out, int k, int min_sep, float cutoff, float weight) {
                hipLaunchKernelGGL(ef2_binned_entropy_fwd_k, dim3(grid_1d(TT)), dim3(256), 0, stream,
                                   d_dgram, d_bin_dist, d_metric, T, B, cutoff);
                hipLaunchKernelGGL(ef2_contact_mink_weights_k, dim3(grid_1d(T)), dim3(256), 0, stream,
                                   d_metric, row_mask, col_mask, row_vals_out, d_pair_w, T, k, min_sep, weight);
                if (compute_grad && weight != 0.0f) {
                    hipLaunchKernelGGL(ef2_binned_entropy_bwd_k, dim3(grid_1d(TT)), dim3(256), 0, stream,
                                       d_dgram, d_bin_dist, d_pair_w, d_ddgram, T, B, cutoff);
                }
            };

            enc_contact(d_binder, d_binder, d_row_intra, 2, 9, 14.0f, lw.intra_contact);
            enc_contact(d_target, d_binder, d_row_inter, 1, 0, 22.0f, lw.inter_contact);
            hipLaunchKernelGGL(ef2_glob_pair_sq_k, dim3(grid_1d(static_cast<size_t>(L_b) * L_b)), dim3(256), 0, stream,
                               d_dgram, d_bin_dist, d_esq, T, L_t, L_b, B);
            if (!hotspot_idx.empty()) {
                hipLaunchKernelGGL(ef2_epitope_measure_fwd_k, dim3(grid_1d(TT)), dim3(256), 0, stream,
                                   d_dgram, d_bin_dist, d_metric, T, B, lw.epitope_contact_distance);
                hipLaunchKernelGGL(ef2_contact_mink_weights_k, dim3(grid_1d(T)), dim3(256), 0, stream,
                                   d_metric, d_epi, d_binder, d_row_epi, d_pair_w, T, 5, 0, lw.epitope);
                if (compute_grad && lw.epitope != 0.0f) {
                    hipLaunchKernelGGL(ef2_epitope_measure_bwd_k, dim3(grid_1d(TT)), dim3(256), 0, stream,
                                       d_dgram, d_bin_dist, d_pair_w, d_ddgram, T, B, lw.epitope_contact_distance);
                }
            }
        }

        // Download loss scalars & distogram
        std::vector<float> h_row_intra(T), h_row_inter(T), h_row_epi(T, 0.0f);
        std::vector<float> h_esq(static_cast<size_t>(L_b) * L_b);
        std::vector<float> h_dgram(TTB);
        HIP_CHECK(hipMemcpyAsync(h_row_intra.data(), d_row_intra, T * sizeof(float), hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipMemcpyAsync(h_row_inter.data(), d_row_inter, T * sizeof(float), hipMemcpyDeviceToHost, stream));
        if (!hotspot_idx.empty()) {
            HIP_CHECK(hipMemcpyAsync(h_row_epi.data(), d_row_epi, T * sizeof(float), hipMemcpyDeviceToHost, stream));
        }
        HIP_CHECK(hipMemcpyAsync(h_esq.data(), d_esq, h_esq.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipMemcpyAsync(h_dgram.data(), d_dgram, TTB * sizeof(float), hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamSynchronize(stream));

        auto masked_row_mean = [&](const std::vector<float>& rv, const std::vector<uint8_t>& mask) -> float {
            double sum = 0.0;
            int cnt = 0;
            for (int i = 0; i < T; ++i) {
                if (mask[i]) { sum += rv[i]; ++cnt; }
            }
            return static_cast<float>(sum / (static_cast<double>(cnt) + 1e-8));
        };

        Ef2InvStepLosses res{};
        res.intra_contact = masked_row_mean(h_row_intra, h_binder);
        res.inter_contact = masked_row_mean(h_row_inter, h_target);

        double glob_d_esq_scale = 0.0;
        {
            double sum_sq = 0.0;
            for (float v : h_esq) sum_sq += v;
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
            res.epitope = masked_row_mean(h_row_epi, h_epi);
        }
        res.struct_total = lw.intra_contact * res.intra_contact +
                           lw.inter_contact * res.inter_contact +
                           lw.glob * res.glob +
                           (!hotspot_idx.empty() ? lw.epitope * res.epitope : 0.0f);

        res.distogram_iptm_proxy = compute_distogram_iptm_proxy_host(
            h_dgram.data(), h_bin_dist, L_t, L_b, B);
        if (dgram_out) {
            *dgram_out = std::move(h_dgram);
        }

        // Strict IEEE FP32 Rematerialized Backward (Zero Atomics!)
        if (compute_grad && d_logits_out) {
            float* d_dlogits = arena.alloc<float>(static_cast<size_t>(L_b) * 20);

            if (lw.glob != 0.0f) {
                hipLaunchKernelGGL(ef2_glob_bwd_k, dim3(grid_1d(static_cast<size_t>(L_b) * L_b)), dim3(256), 0, stream,
                                   d_dgram, d_bin_dist, d_ddgram, T, L_t, L_b, B, static_cast<float>(glob_d_esq_scale));
            }

            // Distogram backward: dz = sym(d_ddgram @ W^T)
            float* dz = arena.alloc_zeros(TTP, stream);
            {
                ArenaScope dsc(arena);
                float* dzs = arena.alloc<float>(TTP);
                linear_bwd_dx(blas, tb.disto, d_ddgram, dzs, TT, false);
                hipLaunchKernelGGL(ef2_sym_k, dim3(grid_1d(TTP)), dim3(256), 0, stream, dzs, dz, T, P, true);
            }

            // FoldingTrunk rematerialized backward -> d_dzi
            float* d_dzi = arena.alloc_zeros(TTP, stream);
            const size_t n_blk = tb.blocks.size();
            for (int l = loops; l-- > 0;) {
                {
                    ArenaScope stack_sc(arena);
                    std::vector<float*> ins(n_blk);
                    ins[0] = zIn[l];
                    for (size_t k = 1; k < n_blk; ++k) {
                        ins[k] = arena.clone_f32(ins[k - 1], TTP, stream);
                        pair_block_forward_inplace(blas, stream, arena, tb.blocks[k - 1], ins[k], T, P);
                    }
                    for (size_t k = n_blk; k-- > 0;) {
                        ArenaScope blk_sc(arena);
                        PairBlockSave bs = pair_block_forward_save(blas, stream, arena, tb.blocks[k], ins[k], T, P);
                        pair_block_backward(blas, stream, arena, tb.blocks[k], bs, dz);
                    }
                }
                add_inplace(stream, d_dzi, dz, TTP);
                if (l > 0) {
                    ArenaScope rsc(arena);
                    float* xn = arena.alloc<float>(TTP);
                    LnSave ls = ln_fwd(stream, arena, tb.rec_norm, zPrev[l], xn, TT, true);
                    float* dxn = arena.alloc<float>(TTP);
                    linear_bwd_dx(blas, tb.rec_proj, dz, dxn, TT, false);
                    ln_bwd_dx(stream, tb.rec_norm, ls, dxn, dz, TT, false);
                }
            }

            // ZInit backward -> d_dsIn
            float* d_dsIn = arena.alloc_zeros(static_cast<size_t>(T) * Si, stream);
            {
                ArenaScope zsc(arena);
                float* dr = arena.alloc<float>(static_cast<size_t>(T) * P);
                float* dc = arena.alloc<float>(static_cast<size_t>(T) * P);
                size_t tp = static_cast<size_t>(T) * P;
                hipLaunchKernelGGL(ef2_pair_row_sum_k, dim3(grid_1d(tp)), dim3(256), 0, stream, d_dzi, dr, T, P, true);
                hipLaunchKernelGGL(ef2_pair_row_sum_k, dim3(grid_1d(tp)), dim3(256), 0, stream, d_dzi, dc, T, P, false);
                linear_bwd_dx(blas, tb.zinit.z1, dr, d_dsIn, T, true);
                linear_bwd_dx(blas, tb.zinit.z2, dc, d_dsIn, T, true);
            }

            // Extract binder grad & softmax backward -> d_dlogits
            float* d_dprobs = arena.alloc<float>(static_cast<size_t>(L_b) * 20);
            hipLaunchKernelGGL(ef2_extract_binder_grad_k, dim3(grid_1d(static_cast<size_t>(L_b) * 20)), dim3(256), 0, stream,
                               d_dsIn, d_dprobs, L_t, L_b, tb.atom.Ct, Si);
            hipLaunchKernelGGL(ef2_softmax_temp_bwd_k, dim3(grid_1d(L_b)), dim3(256), 0, stream,
                               d_probs, d_dprobs, d_dlogits, L_b, inv_T);

            d_logits_out->resize(static_cast<size_t>(L_b) * 20);
            HIP_CHECK(hipMemcpyAsync(d_logits_out->data(), d_dlogits,
                                     d_logits_out->size() * sizeof(float), hipMemcpyDeviceToHost, stream));
            HIP_CHECK(hipStreamSynchronize(stream));
        }

        return res;
    }

    // PLM pseudo-perplexity branch forward (+ optional strict IEEE FP32 backward).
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

        float* d_logits = arena.alloc<float>(static_cast<size_t>(L_b) * 20);
        float* d_probs = arena.alloc<float>(static_cast<size_t>(L_b) * 20);
        HIP_CHECK(hipMemcpyAsync(d_logits, logits.data(), static_cast<size_t>(L_b) * 20 * sizeof(float),
                                 hipMemcpyHostToDevice, stream));

        uint8_t* d_masks = arena.alloc<uint8_t>(pass_masks.size());
        HIP_CHECK(hipMemcpyAsync(d_masks, pass_masks.data(), pass_masks.size(), hipMemcpyHostToDevice, stream));

        std::vector<int32_t> h_seq(R), h_pos(R);
        for (int p = 0; p < n_passes; ++p) {
            for (int k = 0; k < seq_len; ++k) {
                h_seq[p * seq_len + k] = p;
                h_pos[p * seq_len + k] = k;
            }
        }
        int32_t* d_seq = arena.alloc<int32_t>(R);
        int32_t* d_pos = arena.alloc<int32_t>(R);
        HIP_CHECK(hipMemcpyAsync(d_seq, h_seq.data(), R * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_pos, h_pos.data(), R * sizeof(int32_t), hipMemcpyHostToDevice, stream));

        float* d_target_esm = arena.alloc<float>(static_cast<size_t>(L_b) * 20);
        float* d_chunks = arena.alloc<float>(RV);
        float* d_lm_logits = arena.alloc<float>(RV);
        float* d_nll = arena.alloc<float>(static_cast<size_t>(n_passes) * L_b);
        float* d_dlm_logits = arena.alloc<float>(RV);
        float* d_dt_pass = arena.alloc<float>(static_cast<size_t>(n_passes) * L_b * 20);
        float* d_dlogits = compute_grad ? arena.alloc<float>(static_cast<size_t>(L_b) * 20) : nullptr;

        std::vector<float*> xs(esmc.layers + 1);
        for (int l = 0; l <= esmc.layers; ++l) xs[l] = arena.alloc<float>(RC);
        float* run_out = arena.alloc<float>(RC);

        float inv_T = 1.0f / temperature;

        hipLaunchKernelGGL(ef2_softmax_temp_fwd_k, dim3(grid_1d(L_b)), dim3(256), 0, stream,
                           d_logits, d_probs, L_b, inv_T);
        hipLaunchKernelGGL(ef2_build_plm_inputs_k, dim3(grid_1d(RV)), dim3(256), 0, stream,
                           d_probs, d_masks, d_target_esm, d_chunks, L_b, n_passes, V, straight_through);

        // Continuous embedding: xs[0] = chunks[R, V] @ embed[V, C]
        vprot::gemm_nn_f32(blas, R, C, V, d_chunks, V, esmc.embed, C, xs[0], C);

        for (int l = 0; l < esmc.layers; ++l) {
            ArenaScope bsc(arena);
            esmc_block_forward(blas, stream, arena, esmc, esmc.blocks[l], xs[l], xs[l + 1],
                               R, d_seq, d_pos, rope_tbl, /*save_for_bwd=*/false, /*allow_low=*/false);
        }
        ln_fwd(stream, arena, esmc.final_norm, xs[esmc.layers], run_out, R, false);

        // lm_head forward
        {
            ArenaScope hsc(arena);
            float* h = arena.alloc<float>(RC);
            float* g = arena.alloc<float>(RC);
            float* gn = arena.alloc<float>(RC);
            linear_fwd(blas, stream, esmc.head_dense, run_out, h, R);
            gelu_fwd(stream, h, g, RC);
            ln_fwd(stream, arena, esmc.head_ln, g, gn, R, false);
            linear_fwd(blas, stream, esmc.head_out, gn, d_lm_logits, R);
        }

        // NLL forward + backward
        hipLaunchKernelGGL(ef2_plm_nll_fwd_bwd_k, dim3(grid_1d(R)), dim3(256), 0, stream,
                           d_lm_logits, d_target_esm, d_masks, d_nll, d_dlm_logits, d_dt_pass,
                           L_b, n_passes, V, total_masked);

        if (compute_grad && d_logits_out) {
            float* dx = arena.alloc<float>(RC);
            float* scratch_out = arena.alloc<float>(RC);

            // 1. lm_head + final_norm backward -> dx
            {
                ArenaScope hsc(arena);
                float* h = arena.alloc<float>(RC);
                float* g = arena.alloc<float>(RC);
                float* gn = arena.alloc<float>(RC);
                linear_fwd(blas, stream, esmc.head_dense, run_out, h, R);
                gelu_fwd(stream, h, g, RC);
                LnSave ls = ln_fwd(stream, arena, esmc.head_ln, g, gn, R, true);

                float* dgn = arena.alloc<float>(RC);
                linear_bwd_dx(blas, esmc.head_out, d_dlm_logits, dgn, R, false);
                float* dg = arena.alloc<float>(RC);
                ln_bwd_dx(stream, esmc.head_ln, ls, dgn, dg, R, false);
                gelu_bwd_inplace(stream, dg, h, RC);
                float* dout = arena.alloc<float>(RC);
                linear_bwd_dx(blas, esmc.head_dense, dg, dout, R, false);

                float* y = arena.alloc<float>(RC);
                LnSave fs = ln_fwd(stream, arena, esmc.final_norm, xs[esmc.layers], y, R, true);
                ln_bwd_dx(stream, esmc.final_norm, fs, dout, dx, R, false);
            }

            // 2. Rematerialized transformer stack backward (strict IEEE FP32)
            for (int l = esmc.layers; l-- > 0;) {
                ArenaScope bsc(arena);
                EsmcBlockSave s = esmc_block_forward(blas, stream, arena, esmc, esmc.blocks[l], xs[l], scratch_out,
                                                     R, d_seq, d_pos, rope_tbl, /*save_for_bwd=*/true,
                                                     /*allow_low=*/false);
                esmc_block_backward(blas, stream, arena, esmc, esmc.blocks[l], s, dx, dx,
                                    R, d_seq, d_pos, rope_tbl, compat_drop_rope_grad);
            }

            // 3. Embedding matmul backward: d_chunks[R, V] = dx[R, C] @ embed[V, C]^T
            float* d_dchunks = arena.alloc<float>(RV);
            vprot::gemm_nn_t_f32(blas, R, V, C, dx, C, esmc.embed, C, d_dchunks, V);

            // 4. Combine direct target grad + unmasked STE grad -> softmax backward
            float* d_dprobs = arena.alloc<float>(static_cast<size_t>(L_b) * 20);
            hipLaunchKernelGGL(ef2_plm_reduce_binder_grad_k, dim3(grid_1d(static_cast<size_t>(L_b) * 20)), dim3(256), 0, stream,
                               d_dt_pass, d_dchunks, d_masks, d_dprobs, L_b, n_passes, V);
            hipLaunchKernelGGL(ef2_softmax_temp_bwd_k, dim3(grid_1d(L_b)), dim3(256), 0, stream,
                               d_probs, d_dprobs, d_dlogits, L_b, inv_T);
        }

        std::vector<float> h_nll(pass_masks.size());
        HIP_CHECK(hipMemcpyAsync(h_nll.data(), d_nll, h_nll.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
        if (compute_grad && d_logits_out) {
            d_logits_out->resize(static_cast<size_t>(L_b) * 20);
            HIP_CHECK(hipMemcpyAsync(d_logits_out->data(), d_dlogits,
                                     d_logits_out->size() * sizeof(float), hipMemcpyDeviceToHost, stream));
        }
        HIP_CHECK(hipStreamSynchronize(stream));

        double loss_sum = 0.0;
        for (size_t i = 0; i < pass_masks.size(); ++i) {
            if (pass_masks[i]) loss_sum += h_nll[i];
        }
        return static_cast<float>(loss_sum / static_cast<double>(total_masked));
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
    if (impl_->d_bin_dist) {
        (void)hipFree(impl_->d_bin_dist);
        impl_->d_bin_dist = nullptr;
    }
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&impl_->d_bin_dist), impl_->h_bin_dist.size() * sizeof(float)));
    HIP_CHECK(hipMemcpy(impl_->d_bin_dist, impl_->h_bin_dist.data(),
                        impl_->h_bin_dist.size() * sizeof(float), hipMemcpyHostToDevice));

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
    HIP_CHECK(hipStreamSynchronize(impl_->stream));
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
