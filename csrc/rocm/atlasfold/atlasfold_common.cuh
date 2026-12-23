#pragma once

#include "cuda_utils.cuh"
#include "hip_arena.hpp"
#include "hip_compat.hpp"
#include "rocblas_ops.hpp"
#include "tc_ops.cuh"
#include "wave_ops.hpp"

#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace vprot {
namespace atlasfold {

// ============================================================================
// Dual FP16/BF16 Shadow Wrapper for Fold Weights
// ============================================================================

struct FoldLowShadow {
    bool use_fp16 = false;
    FP16Shadow fp16;
    BF16Shadow bf16;

    void clear() {
        use_fp16 = false;
        fp16 = FP16Shadow{};
        bf16 = BF16Shadow{};
    }

    bool active() const { return use_fp16 ? fp16.active() : bf16.active(); }
};

// ============================================================================
// Native BF16 Weight Slab (for AtlasLM-3B: 5.84 GB lossless BF16 on GPU)
// ============================================================================

class NativeBf16Slab {
public:
    NativeBf16Slab() = default;
    ~NativeBf16Slab() { release(); }

    NativeBf16Slab(const NativeBf16Slab&) = delete;
    NativeBf16Slab& operator=(const NativeBf16Slab&) = delete;

    void release() {
        if (d_slab_) {
            (void)hipFree(d_slab_);
            d_slab_ = nullptr;
        }
        for (float* p : f32_aux_) {
            if (p) (void)hipFree(p);
        }
        f32_aux_.clear();
        f32_by_name_.clear();
        slab_bytes_ = 0;
        tensors_.clear();
    }

    void load(const std::string& path, hipStream_t stream = nullptr) {
        release();
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            throw std::runtime_error("Failed to open BF16 weight pack: " + path);
        }
        CudwManifest manifest = parse_cudw_stream(f, path);
        std::vector<uint8_t> host_buf(manifest.slab_bytes);
        read_cudw_slab_into(f, manifest, host_buf.data(), path);

        slab_bytes_ = manifest.slab_bytes;
        HIP_CHECK(hipMalloc(&d_slab_, slab_bytes_));
        if (stream) {
            HIP_CHECK(hipMemcpyAsync(d_slab_, host_buf.data(), slab_bytes_, hipMemcpyHostToDevice, stream));
            HIP_CHECK(hipStreamSynchronize(stream));
        } else {
            HIP_CHECK(hipMemcpy(d_slab_, host_buf.data(), slab_bytes_, hipMemcpyHostToDevice));
        }

        auto* base = reinterpret_cast<uint8_t*>(d_slab_);
        for (const auto& m : manifest.tensors) {
            TensorView tv;
            tv.name = m.name;
            tv.shape = m.shape;
            tv.dtype = m.dtype;
            tv.offset = m.offset;
            tv.nbytes = m.nbytes;
            tv.d_ptr = base + m.offset;
            tensors_[tv.name] = std::move(tv);
        }
    }

    bool has(const std::string& name) const {
        return tensors_.find(name) != tensors_.end();
    }

    const TensorView& get(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) {
            throw std::runtime_error("Missing tensor in BF16 weight slab: " + name);
        }
        return it->second;
    }

    const __hip_bfloat16* bf16(const std::string& name) const {
        const auto& tv = get(name);
        if (tv.dtype != 1) {
            throw std::runtime_error("Expected BF16 tensor in NativeBf16Slab: " + name);
        }
        return reinterpret_cast<const __hip_bfloat16*>(tv.d_ptr);
    }

    const float* get_or_cast_f32(const std::string& name, hipStream_t stream) {
        auto it = f32_by_name_.find(name);
        if (it != f32_by_name_.end()) return it->second;
        const auto& tv = get(name);
        if (tv.dtype == 0) return tv.f32();
        if (tv.dtype != 1) {
            throw std::runtime_error("Cannot cast tensor dtype to FP32: " + name);
        }
        size_t n = static_cast<size_t>(tv.numel());
        float* d_f32 = nullptr;
        HIP_CHECK(hipMalloc(&d_f32, n * sizeof(float)));
        f32_aux_.push_back(d_f32);
        vprot::launch_cast_bf16_to_f32(reinterpret_cast<const __hip_bfloat16*>(tv.d_ptr), d_f32, n, stream);
        f32_by_name_[name] = d_f32;
        return d_f32;
    }

    uint64_t total_bytes() const { return slab_bytes_; }

private:
    void* d_slab_ = nullptr;
    uint64_t slab_bytes_ = 0;
    std::unordered_map<std::string, TensorView> tensors_;
    std::vector<float*> f32_aux_;
    std::unordered_map<std::string, float*> f32_by_name_;
};

// ============================================================================
// Core Precision-Safe Kernels (Exact FP32 + Fast FP16/BF16 Matrix Cores)
// ============================================================================

__global__ inline void cast_f32_to_fp16_clamped_kernel(
    const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = fminf(fmaxf(src[i], -65000.0f), 65000.0f);
        dst[i] = __float2half_rn(v);
    }
}

inline void launch_cast_f32_to_fp16_clamped(
    const float* src, __half* dst, size_t n, hipStream_t stream) {
    if (n == 0) return;
    cast_f32_to_fp16_clamped_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(
        src, dst, n);
}

// Row-major GEMM: Y[M, N] = X[M, K] @ W[N, K]^T + beta * Y[M, N] (+ bias)
inline void linear_f32(rocblas_handle cublas, hipStream_t stream,
                       const float* X, const float* W, const float* bias,
                       float* Y, int M, int N, int K,
                       bool fast_mode, const FoldLowShadow& shadow,
                       DeviceArena& scratch, float beta = 0.0f) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (fast_mode && shadow.active()) {
        if (shadow.use_fp16) {
            ArenaScope sc(scratch);
            size_t n_x = static_cast<size_t>(M) * K;
            __half* X_f16 = scratch.alloc<__half>(n_x);
            launch_cast_f32_to_fp16_clamped(X, X_f16, n_x, stream);
            const __half* W_f16 = shadow.fp16.map(W);
            vprot::gemm_fp16_nn_t_f32out(cublas, M, N, K, X_f16, W_f16, Y, 1.0f, beta);
            if (bias) {
                size_t total = static_cast<size_t>(M) * N;
                vprot::add_bias_f32_tc_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
                    Y, bias, static_cast<size_t>(M), N);
            }
        } else {
            const __hip_bfloat16* W_bf16 = shadow.bf16.map(W);
            vprot::linear_f32in_bf16tc_f32out(cublas, stream, X, W_bf16, bias, Y, M, N, K, scratch, beta);
        }
    } else {
        vprot::gemm_nn_t_f32(cublas, M, N, K, X, K, W, K, Y, N, 1.0f, beta);
        if (bias) {
            size_t total = static_cast<size_t>(M) * N;
            vprot::add_bias_f32_tc_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
                Y, bias, static_cast<size_t>(M), N);
        }
    }
}

// Row-major Linear with native BF16 weight matrix W_bf16[N, K] (AtlasLM-3B):
// - fast_mode: native BF16 Matrix-Core GEMM (FP32 accum) directly on W_bf16
// - exact mode: casts W_bf16 -> FP32 scratch inside arena and runs strict FP32 Sgemm
inline void linear_native_bf16w(rocblas_handle cublas, hipStream_t stream,
                                const float* X, const __hip_bfloat16* W_bf16, const float* bias,
                                float* Y, int M, int N, int K,
                                bool fast_mode, DeviceArena& scratch, float beta = 0.0f) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (fast_mode) {
        vprot::linear_f32in_bf16tc_f32out(cublas, stream, X, W_bf16, bias, Y, M, N, K, scratch, beta);
    } else {
        ArenaScope sc(scratch);
        size_t nw = static_cast<size_t>(N) * K;
        float* W_f32 = scratch.alloc<float>(nw);
        vprot::launch_cast_bf16_to_f32(W_bf16, W_f32, nw, stream);
        vprot::gemm_nn_t_f32(cublas, M, N, K, X, K, W_f32, K, Y, N, 1.0f, beta);
        if (bias) {
            size_t total = static_cast<size_t>(M) * N;
            vprot::add_bias_f32_tc_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
                Y, bias, static_cast<size_t>(M), N);
        }
    }
}

// Wave64/Wave32-safe strict FP32 LayerNorm (supports optional W and optional B)
__global__ inline void layernorm_f32_kernel(const float* __restrict__ X,
                                            const float* __restrict__ W,
                                            const float* __restrict__ B,
                                            float* __restrict__ Y,
                                            int rows, int C, float eps) {
    int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    const float* xr = X + static_cast<size_t>(r) * C;
    float* yr = Y + static_cast<size_t>(r) * C;

    __shared__ float smem[vprot::kMaxWavesPerBlock];
    float sum = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < C; i += static_cast<int>(blockDim.x)) sum += xr[i];
    sum = vprot::vprot_block_reduce_sum(sum, smem);
    float mean = sum / static_cast<float>(C);

    float vsum = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < C; i += static_cast<int>(blockDim.x)) {
        float d = xr[i] - mean;
        vsum += d * d;
    }
    vsum = vprot::vprot_block_reduce_sum(vsum, smem);
    float inv_std = rsqrtf(vsum / static_cast<float>(C) + eps);

    for (int i = static_cast<int>(threadIdx.x); i < C; i += static_cast<int>(blockDim.x)) {
        float v = (xr[i] - mean) * inv_std;
        if (W) v *= W[i];
        if (B) v += B[i];
        yr[i] = v;
    }
}

inline void launch_layernorm_f32(const float* X, const float* W, const float* B,
                                 float* Y, int rows, int C, float eps, hipStream_t stream) {
    if (rows <= 0) return;
    int threads = (C <= 64) ? 64 : ((C <= 128) ? 128 : 256);
    layernorm_f32_kernel<<<static_cast<unsigned>(rows), threads, 0, stream>>>(X, W, B, Y, rows, C, eps);
}

// SwiGLU: input [rows, 2*H] -> output [rows, H] = silu(first half) * second half
__global__ inline void swiglu_f32_kernel(const float* __restrict__ in,
                                         float* __restrict__ out,
                                         int rows, int H) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * H;
    if (idx < total) {
        size_t r = idx / H;
        int c = static_cast<int>(idx % H);
        float a = in[r * static_cast<size_t>(2 * H) + c];
        float b = in[r * static_cast<size_t>(2 * H) + H + c];
        float silu_a = a / (1.0f + expf(-a));
        out[idx] = silu_a * b;
    }
}

inline void launch_swiglu_f32(const float* in, float* out, int rows, int H, hipStream_t stream) {
    size_t total = static_cast<size_t>(rows) * H;
    if (total == 0) return;
    swiglu_f32_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(in, out, rows, H);
}

__global__ inline void relu_inplace_kernel(float* __restrict__ x, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = x[idx];
        x[idx] = (v > 0.0f) ? v : 0.0f;
    }
}

inline void launch_relu_inplace(float* x, size_t n, hipStream_t stream) {
    if (n == 0) return;
    relu_inplace_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(x, n);
}

__global__ inline void axpy_inplace_kernel(float* __restrict__ y,
                                           const float* __restrict__ x,
                                           float alpha, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) y[idx] += alpha * x[idx];
}

inline void launch_axpy_inplace(float* y, const float* x, float alpha, size_t n, hipStream_t stream) {
    if (n == 0) return;
    axpy_inplace_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(y, x, alpha, n);
}

__global__ inline void sigmoid_mul_kernel(const float* __restrict__ g,
                                          const float* __restrict__ x,
                                          float* __restrict__ out,
                                          size_t n, size_t g_stride = 0) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        size_t gi = (g_stride > 0) ? (idx % g_stride) : idx;
        float sg = 1.0f / (1.0f + expf(-g[gi]));
        out[idx] = sg * x[idx];
    }
}

inline void launch_sigmoid_mul(const float* g, const float* x, float* out,
                               size_t n, hipStream_t stream, size_t g_stride = 0) {
    if (n == 0) return;
    sigmoid_mul_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(g, x, out, n, g_stride);
}

__global__ inline void sigmoid_mul_resadd_kernel(float* __restrict__ y,
                                                 const float* __restrict__ g,
                                                 const float* __restrict__ x,
                                                 size_t n, size_t g_stride = 0) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        size_t gi = (g_stride > 0) ? (idx % g_stride) : idx;
        float sg = 1.0f / (1.0f + expf(-g[gi]));
        y[idx] += sg * x[idx];
    }
}

inline void launch_sigmoid_mul_resadd(float* y, const float* g, const float* x,
                                      size_t n, hipStream_t stream, size_t g_stride = 0) {
    if (n == 0) return;
    sigmoid_mul_resadd_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(
        y, g, x, n, g_stride);
}

__global__ inline void mask_rows_inplace_kernel(float* __restrict__ x,
                                                const float* __restrict__ mask,
                                                int rows, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * C;
    if (idx < total) {
        int r = static_cast<int>(idx / C);
        x[idx] *= mask[r];
    }
}

inline void launch_mask_rows_inplace(float* x, const float* mask, int rows, int C, hipStream_t stream) {
    size_t total = static_cast<size_t>(rows) * C;
    if (total == 0) return;
    mask_rows_inplace_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
        x, mask, rows, C);
}

__global__ inline void mask_rows_kernel(const float* __restrict__ x,
                                        const float* __restrict__ mask,
                                        float* __restrict__ y,
                                        int rows, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * C;
    if (idx < total) {
        int r = static_cast<int>(idx / C);
        y[idx] = x[idx] * mask[r];
    }
}

inline void launch_mask_rows(const float* x, const float* mask, float* y,
                             int rows, int C, hipStream_t stream) {
    size_t total = static_cast<size_t>(rows) * C;
    if (total == 0) return;
    mask_rows_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
        x, mask, y, rows, C);
}

__global__ inline void outer_sum_kernel(const float* __restrict__ a,
                                        const float* __restrict__ b,
                                        float* __restrict__ z,
                                        int L, int C, bool accumulate) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * L * C;
    if (idx < total) {
        int c = static_cast<int>(idx % C);
        size_t ij = idx / C;
        int i = static_cast<int>(ij / L);
        int j = static_cast<int>(ij % L);
        float v = a[static_cast<size_t>(i) * C + c] + b[static_cast<size_t>(j) * C + c];
        if (accumulate) z[idx] += v;
        else z[idx] = v;
    }
}

inline void launch_outer_sum(const float* a, const float* b, float* z,
                             int L, int C, bool accumulate, hipStream_t stream) {
    size_t total = static_cast<size_t>(L) * L * C;
    if (total == 0) return;
    outer_sum_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
        a, b, z, L, C, accumulate);
}

__global__ inline void build_pair_mask_kernel(const float* __restrict__ seq_mask,
                                              float* __restrict__ pair_mask,
                                              int L) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * L;
    if (idx < total) {
        int i = static_cast<int>(idx / L);
        int j = static_cast<int>(idx % L);
        pair_mask[idx] = seq_mask[i] * seq_mask[j];
    }
}

inline void launch_build_pair_mask(const float* seq_mask, float* pair_mask, int L, hipStream_t stream) {
    size_t total = static_cast<size_t>(L) * L;
    if (total == 0) return;
    build_pair_mask_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
        seq_mask, pair_mask, L);
}

__global__ inline void adaln_combine_f32_kernel(const float* __restrict__ a_norm,
                                                const float* __restrict__ g,
                                                const float* __restrict__ bias,
                                                float* __restrict__ out,
                                                int rows, int C, int cond_rows) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * C;
    if (idx < total) {
        int r = static_cast<int>(idx / C);
        int c = static_cast<int>(idx % C);
        int cr = (cond_rows > 0 && cond_rows < rows) ? (r % cond_rows) : r;
        size_t ci = static_cast<size_t>(cr) * C + c;
        float sg = 1.0f / (1.0f + expf(-g[ci]));
        out[idx] = sg * a_norm[idx] + bias[ci];
    }
}

inline void launch_adaln_combine_f32(const float* a_norm, const float* g, const float* bias,
                                     float* out, int rows, int C, int cond_rows, hipStream_t stream) {
    size_t total = static_cast<size_t>(rows) * C;
    if (total == 0) return;
    adaln_combine_f32_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
        a_norm, g, bias, out, rows, C, cond_rows);
}

// Wave64/Wave32-safe Softmax along last dim [rows, K] in FP32
__global__ inline void softmax_f32_kernel(float* __restrict__ x, int rows, int K) {
    int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    float* xr = x + static_cast<size_t>(r) * K;
    __shared__ float smem[vprot::kMaxWavesPerBlock];

    float mx = -1e30f;
    for (int i = static_cast<int>(threadIdx.x); i < K; i += static_cast<int>(blockDim.x)) {
        mx = fmaxf(mx, xr[i]);
    }
    mx = vprot::vprot_block_reduce_max(mx, smem);

    float sum = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < K; i += static_cast<int>(blockDim.x)) {
        float e = expf(xr[i] - mx);
        xr[i] = e;
        sum += e;
    }
    sum = vprot::vprot_block_reduce_sum(sum, smem);
    float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < K; i += static_cast<int>(blockDim.x)) {
        xr[i] *= inv;
    }
}

inline void launch_softmax_f32(float* x, int rows, int K, hipStream_t stream) {
    if (rows <= 0 || K <= 0) return;
    int threads = (K <= 64) ? 64 : ((K <= 128) ? 128 : 256);
    softmax_f32_kernel<<<static_cast<unsigned>(rows), threads, 0, stream>>>(x, rows, K);
}

// Batched GEMM helper supporting FP32 exact & FP16/BF16 Matrix Core fast
inline void gemm_batched_auto(
    rocblas_handle cublas, hipStream_t stream,
    bool transA, bool transB,
    int M, int N, int K,
    const float* A, int lda, int64_t strideA, size_t nA,
    const float* B, int ldb, int64_t strideB, size_t nB,
    float* C, int ldc, int64_t strideC,
    int batch_count, float alpha, float beta,
    bool fast_mode, const FoldLowShadow& shadow, DeviceArena& scratch) {
    if (M <= 0 || N <= 0 || K <= 0 || batch_count <= 0) return;
    if (fast_mode && shadow.active()) {
        ArenaScope sc(scratch);
        if (shadow.use_fp16) {
            __half* A_h = scratch.alloc<__half>(nA);
            __half* B_h = scratch.alloc<__half>(nB);
            launch_cast_f32_to_fp16_clamped(A, A_h, nA, stream);
            launch_cast_f32_to_fp16_clamped(B, B_h, nB, stream);
            vprot::gemm_fp16_strided_batched_f32out(
                cublas, transA, transB, M, N, K,
                A_h, lda, strideA, B_h, ldb, strideB, C, ldc, strideC,
                batch_count, alpha, beta);
        } else {
            __hip_bfloat16* A_b = scratch.alloc<__hip_bfloat16>(nA);
            __hip_bfloat16* B_b = scratch.alloc<__hip_bfloat16>(nB);
            vprot::launch_cast_f32_to_bf16(A, A_b, nA, stream);
            vprot::launch_cast_f32_to_bf16(B, B_b, nB, stream);
            vprot::gemm_bf16_strided_batched_f32out(
                cublas, transA, transB, M, N, K,
                A_b, lda, strideA, B_b, ldb, strideB, C, ldc, strideC,
                batch_count, alpha, beta);
        }
    } else {
        vprot::gemm_strided_batched_f32(
            cublas, transA, transB, M, N, K,
            A, lda, strideA, B, ldb, strideB, C, ldc, strideC,
            batch_count, alpha, beta);
    }
}

}  // namespace atlasfold
}  // namespace vprot
