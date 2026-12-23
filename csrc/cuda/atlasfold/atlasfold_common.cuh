#pragma once

#include "cuda_utils.cuh"
#include "tc_ops.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace vprot {
namespace atlasfold {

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
            cudaFree(d_slab_);
            d_slab_ = nullptr;
        }
        for (float* p : f32_aux_) {
            if (p) cudaFree(p);
        }
        f32_aux_.clear();
        f32_by_name_.clear();
        slab_bytes_ = 0;
        tensors_.clear();
    }

    void load(const std::string& path, cudaStream_t stream = nullptr) {
        release();
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            throw std::runtime_error("Failed to open BF16 weight pack: " + path);
        }
        CudwManifest manifest = parse_cudw_stream(f, path);
        std::vector<uint8_t> host_buf(manifest.slab_bytes);
        read_cudw_slab_into(f, manifest, host_buf.data(), path);

        slab_bytes_ = manifest.slab_bytes;
        CUDA_CHECK(cudaMalloc(&d_slab_, slab_bytes_));
        if (stream) {
            CUDA_CHECK(cudaMemcpyAsync(d_slab_, host_buf.data(), slab_bytes_, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        } else {
            CUDA_CHECK(cudaMemcpy(d_slab_, host_buf.data(), slab_bytes_, cudaMemcpyHostToDevice));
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

    const __nv_bfloat16* bf16(const std::string& name) const {
        const auto& tv = get(name);
        if (tv.dtype != 1) {
            throw std::runtime_error("Expected BF16 tensor in NativeBf16Slab: " + name);
        }
        return reinterpret_cast<const __nv_bfloat16*>(tv.d_ptr);
    }

    // Cast small 1D/embedding tensors once to FP32 and cache on GPU
    const float* get_or_cast_f32(const std::string& name, cudaStream_t stream) {
        auto it = f32_by_name_.find(name);
        if (it != f32_by_name_.end()) return it->second;
        const auto& tv = get(name);
        if (tv.dtype == 0) return tv.f32();
        if (tv.dtype != 1) {
            throw std::runtime_error("Cannot cast tensor dtype to FP32: " + name);
        }
        size_t n = static_cast<size_t>(tv.numel());
        float* d_f32 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_f32, n * sizeof(float)));
        f32_aux_.push_back(d_f32);
        launch_cast_bf16_to_f32(reinterpret_cast<const __nv_bfloat16*>(tv.d_ptr), d_f32, n, stream);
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
// Core Precision-Safe Kernels (Exact FP32 + Fast BF16)
// ============================================================================

// Row-major GEMM: Y[M, N] = alpha * X[M, K] @ W[N, K]^T + beta * Y[M, N]
inline void linear_f32(cublasHandle_t cublas, cudaStream_t stream,
                       const float* X, const float* W, const float* bias,
                       float* Y, int M, int N, int K,
                       bool fast_mode, const BF16Shadow& shadow,
                       DeviceArena& scratch, float beta = 0.0f) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (fast_mode && shadow.active()) {
        const __nv_bfloat16* W_bf16 = shadow.map(W);
        linear_f32in_bf16tc_f32out(cublas, stream, X, W_bf16, bias, Y, M, N, K, scratch, beta);
    } else {
        float alpha = 1.0f;
        CUBLAS_CHECK(cublasSgemm(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K, &alpha,
            W, K,
            X, K,
            &beta,
            Y, N));
        if (bias) {
            size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
            add_bias_f32_tc_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
                Y, bias, static_cast<size_t>(M), N);
        }
    }
}

// Row-major Linear with native BF16 weight matrix W_bf16[N, K]:
// - fast_mode: BF16 TC GEMM (FP32 accum) directly on W_bf16
// - exact mode: casts W_bf16 -> FP32 scratch inside arena and runs strict CUBLAS_PEDANTIC_MATH Sgemm
inline void linear_native_bf16w(cublasHandle_t cublas, cudaStream_t stream,
                                const float* X, const __nv_bfloat16* W_bf16, const float* bias,
                                float* Y, int M, int N, int K,
                                bool fast_mode, DeviceArena& scratch, float beta = 0.0f) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (fast_mode) {
        linear_f32in_bf16tc_f32out(cublas, stream, X, W_bf16, bias, Y, M, N, K, scratch, beta);
    } else {
        ArenaScope sc(scratch);
        size_t nw = static_cast<size_t>(N) * static_cast<size_t>(K);
        float* W_f32 = scratch.alloc<float>(nw);
        launch_cast_bf16_to_f32(W_bf16, W_f32, nw, stream);
        float alpha = 1.0f;
        CUBLAS_CHECK(cublasSgemm(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K, &alpha,
            W_f32, K,
            X, K,
            &beta,
            Y, N));
        if (bias) {
            size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
            add_bias_f32_tc_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
                Y, bias, static_cast<size_t>(M), N);
        }
    }
}

// Strict FP32 LayerNorm (supports optional W and optional B)
__global__ inline void layernorm_f32_kernel(const float* __restrict__ X,
                                            const float* __restrict__ W,
                                            const float* __restrict__ B,
                                            float* __restrict__ Y,
                                            int rows, int C, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = X + static_cast<size_t>(r) * C;
    float* yr = Y + static_cast<size_t>(r) * C;

    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) sum += xr[i];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        sum = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
        if (lane == 0) smem[0] = sum / static_cast<float>(C);
    }
    __syncthreads();
    float mean = smem[0];
    __syncthreads();

    float vsum = 0.0f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        float d = xr[i] - mean;
        vsum += d * d;
    }
    for (int off = 16; off > 0; off >>= 1) vsum += __shfl_down_sync(0xffffffff, vsum, off);
    if (lane == 0) smem[wid] = vsum;
    __syncthreads();
    if (wid == 0) {
        vsum = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) vsum += __shfl_down_sync(0xffffffff, vsum, off);
        if (lane == 0) smem[0] = rsqrtf(vsum / static_cast<float>(C) + eps);
    }
    __syncthreads();
    float inv_std = smem[0];

    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        float v = (xr[i] - mean) * inv_std;
        if (W) v *= W[i];
        if (B) v += B[i];
        yr[i] = v;
    }
}

inline void launch_layernorm_f32(const float* X, const float* W, const float* B,
                                 float* Y, int rows, int C, float eps, cudaStream_t stream) {
    if (rows <= 0) return;
    int threads = (C <= 64) ? 64 : ((C <= 128) ? 128 : 256);
    layernorm_f32_kernel<<<rows, threads, 0, stream>>>(X, W, B, Y, rows, C, eps);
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

inline void launch_swiglu_f32(const float* in, float* out, int rows, int H, cudaStream_t stream) {
    size_t total = static_cast<size_t>(rows) * H;
    if (total == 0) return;
    swiglu_f32_kernel<<<(total + 255) / 256, 256, 0, stream>>>(in, out, rows, H);
}

// ReLU in-place
__global__ inline void relu_inplace_kernel(float* __restrict__ x, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = x[idx];
        x[idx] = (v > 0.0f) ? v : 0.0f;
    }
}

inline void launch_relu_inplace(float* x, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    relu_inplace_kernel<<<(n + 255) / 256, 256, 0, stream>>>(x, n);
}

// Residual add: y[i] += alpha * x[i]
__global__ inline void axpy_inplace_kernel(float* __restrict__ y,
                                           const float* __restrict__ x,
                                           float alpha, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) y[idx] += alpha * x[idx];
}

inline void launch_axpy_inplace(float* y, const float* x, float alpha, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    axpy_inplace_kernel<<<(n + 255) / 256, 256, 0, stream>>>(y, x, alpha, n);
}

// Sigmoid gate multiply: out[i] = sigmoid(g[i]) * x[i] (supports optional broadcast cond_stride)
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
                               size_t n, cudaStream_t stream, size_t g_stride = 0) {
    if (n == 0) return;
    sigmoid_mul_kernel<<<(n + 255) / 256, 256, 0, stream>>>(g, x, out, n, g_stride);
}

// Sigmoid gate residual add: y[i] += sigmoid(g[gi]) * x[i]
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
                                      size_t n, cudaStream_t stream, size_t g_stride = 0) {
    if (n == 0) return;
    sigmoid_mul_resadd_kernel<<<(n + 255) / 256, 256, 0, stream>>>(y, g, x, n, g_stride);
}

// Broadcast row-mask multiply: x[r, c] *= mask[r]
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

inline void launch_mask_rows_inplace(float* x, const float* mask, int rows, int C, cudaStream_t stream) {
    size_t total = static_cast<size_t>(rows) * C;
    if (total == 0) return;
    mask_rows_inplace_kernel<<<(total + 255) / 256, 256, 0, stream>>>(x, mask, rows, C);
}

// Broadcast row-mask multiply out-of-place: y[r, c] = x[r, c] * mask[r]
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
                             int rows, int C, cudaStream_t stream) {
    size_t total = static_cast<size_t>(rows) * C;
    if (total == 0) return;
    mask_rows_kernel<<<(total + 255) / 256, 256, 0, stream>>>(x, mask, y, rows, C);
}

// Outer sum of [L, C] into [L, L, C]: z[i, j, c] = a[i, c] + b[j, c] (or += if accumulate)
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
                             int L, int C, bool accumulate, cudaStream_t stream) {
    size_t total = static_cast<size_t>(L) * L * C;
    if (total == 0) return;
    outer_sum_kernel<<<(total + 255) / 256, 256, 0, stream>>>(a, b, z, L, C, accumulate);
}

// Pair mask from seq_mask[L]: pair_mask[i, j] = seq_mask[i] * seq_mask[j]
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

inline void launch_build_pair_mask(const float* seq_mask, float* pair_mask, int L, cudaStream_t stream) {
    size_t total = static_cast<size_t>(L) * L;
    if (total == 0) return;
    build_pair_mask_kernel<<<(total + 255) / 256, 256, 0, stream>>>(seq_mask, pair_mask, L);
}

// AdaLN combine in FP32: out[r, c] = sigmoid(g[cr, c]) * a_norm[r, c] + bias[cr, c]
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
                                     float* out, int rows, int C, int cond_rows, cudaStream_t stream) {
    size_t total = static_cast<size_t>(rows) * C;
    if (total == 0) return;
    adaln_combine_f32_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        a_norm, g, bias, out, rows, C, cond_rows);
}

// Softmax along last dim [rows, K] in FP32
__global__ inline void softmax_f32_kernel(float* __restrict__ x, int rows, int K) {
    int r = blockIdx.x;
    if (r >= rows) return;
    float* xr = x + static_cast<size_t>(r) * K;
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;

    float mx = -1e30f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) mx = fmaxf(mx, xr[i]);
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffff, mx, off));
    if (lane == 0) smem[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        mx = (lane < nwarps) ? smem[lane] : -1e30f;
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffff, mx, off));
        if (lane == 0) smem[0] = mx;
    }
    __syncthreads();
    mx = smem[0];
    __syncthreads();

    float sum = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        float e = expf(xr[i] - mx);
        xr[i] = e;
        sum += e;
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        sum = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
        if (lane == 0) smem[0] = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    }
    __syncthreads();
    float inv = smem[0];
    for (int i = threadIdx.x; i < K; i += blockDim.x) xr[i] *= inv;
}

inline void launch_softmax_f32(float* x, int rows, int K, cudaStream_t stream) {
    if (rows <= 0 || K <= 0) return;
    int threads = (K <= 64) ? 64 : ((K <= 128) ? 128 : 256);
    softmax_f32_kernel<<<rows, threads, 0, stream>>>(x, rows, K);
}

}  // namespace atlasfold
}  // namespace vprot
