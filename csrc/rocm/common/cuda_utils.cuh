#pragma once

#include "cudw_reader.hpp"
#include "hip_arena.hpp"
#include "hip_compat.hpp"
#include "rocblas_ops.hpp"
#include "wave_ops.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace vprot {

// 16-byte aligned flat GPU weight slab loaded from binary pack file ("CUDW" v1).
struct TensorView {
    std::string name;
    std::vector<int64_t> shape;
    uint32_t dtype = 0;  // 0=f32, 1=bf16, 2=f16, 3=i32, 4=i64
    uint64_t offset = 0;
    uint64_t nbytes = 0;
    void* d_ptr = nullptr;
    void* d_ptr_bf16 = nullptr;
    void* d_ptr_fp16 = nullptr;

    int64_t numel() const {
        int64_t n = 1;
        for (auto s : shape) n *= s;
        return n;
    }

    const float* f32() const { return reinterpret_cast<const float*>(d_ptr); }
    const int32_t* i32() const { return reinterpret_cast<const int32_t*>(d_ptr); }
};

__global__ inline void slab_f32_to_bf16_kernel(const float* __restrict__ src,
                                               __hip_bfloat16* __restrict__ dst,
                                               size_t n) {
    size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t base = idx4 * 4;
    if (base + 3 < n) {
        float4 v = reinterpret_cast<const float4*>(src)[idx4];
        __hip_bfloat162* d2 = reinterpret_cast<__hip_bfloat162*>(dst + base);
        d2[0] = __float22bfloat162_rn(make_float2(v.x, v.y));
        d2[1] = __float22bfloat162_rn(make_float2(v.z, v.w));
    } else {
        for (size_t i = base; i < n; ++i) dst[i] = __float2bfloat16_rn(src[i]);
    }
}

__global__ inline void slab_f32_to_fp16_kernel(const float* __restrict__ src,
                                               __half* __restrict__ dst,
                                               size_t n) {
    size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t base = idx4 * 4;
    if (base + 3 < n) {
        float4 v = reinterpret_cast<const float4*>(src)[idx4];
        __half2* d2 = reinterpret_cast<__half2*>(dst + base);
        d2[0] = __float22half2_rn(make_float2(v.x, v.y));
        d2[1] = __float22half2_rn(make_float2(v.z, v.w));
    } else {
        for (size_t i = base; i < n; ++i) dst[i] = __float2half_rn(src[i]);
    }
}

class WeightSlab {
public:
    WeightSlab() = default;
    ~WeightSlab() { release(); }

    WeightSlab(const WeightSlab&) = delete;
    WeightSlab& operator=(const WeightSlab&) = delete;

    void release() {
        if (d_slab_) {
            (void)hipFree(d_slab_);
            d_slab_ = nullptr;
        }
        if (d_bf16_slab_) {
            (void)hipFree(d_bf16_slab_);
            d_bf16_slab_ = nullptr;
        }
        if (d_fp16_slab_) {
            (void)hipFree(d_fp16_slab_);
            d_fp16_slab_ = nullptr;
        }
        slab_bytes_ = 0;
        bf16_bytes_ = 0;
        fp16_bytes_ = 0;
        bf16_only_2d_ = false;
        tensors_.clear();
    }

    void load(const std::string& path, hipStream_t stream = nullptr) {
        release();
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            throw std::runtime_error("Failed to open weight pack: " + path);
        }
        CudwManifest manifest = parse_cudw_stream(f, path);
        std::vector<uint8_t> host_buf(manifest.slab_bytes);
        read_cudw_slab_into(f, manifest, host_buf.data(), path);

        slab_bytes_ = manifest.slab_bytes;
        HIP_CHECK(hipMalloc(&d_slab_, slab_bytes_));
        if (stream) {
            HIP_CHECK(hipMemcpyAsync(d_slab_, host_buf.data(), slab_bytes_,
                                     hipMemcpyHostToDevice, stream));
            HIP_CHECK(hipStreamSynchronize(stream));
        } else {
            HIP_CHECK(hipMemcpy(d_slab_, host_buf.data(), slab_bytes_,
                                hipMemcpyHostToDevice));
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

    const TensorView& get(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) {
            throw std::runtime_error("Missing tensor in weight slab: " + name);
        }
        return it->second;
    }

    bool has(const std::string& name) const {
        return tensors_.find(name) != tensors_.end();
    }

    const float* f32(const std::string& name) const { return get(name).f32(); }

    const __hip_bfloat16* bf16(const std::string& name) const {
        const auto& tv = get(name);
        if (!d_bf16_slab_) {
            throw std::runtime_error("WeightSlab::bf16 called without BF16 slab initialized for: " + name);
        }
        if (bf16_only_2d_) {
            if (!tv.d_ptr_bf16) {
                throw std::runtime_error("Tensor not stored in BF16 slab: " + name);
            }
            return reinterpret_cast<const __hip_bfloat16*>(tv.d_ptr_bf16);
        }
        return reinterpret_cast<const __hip_bfloat16*>(
            reinterpret_cast<const uint8_t*>(d_bf16_slab_) + (tv.offset / 2));
    }

    const __half* fp16(const std::string& name) const {
        const auto& tv = get(name);
        if (!d_fp16_slab_) {
            throw std::runtime_error("WeightSlab::fp16 called without FP16 slab initialized for: " + name);
        }
        return reinterpret_cast<const __half*>(
            reinterpret_cast<const uint8_t*>(d_fp16_slab_) + (tv.offset / 2));
    }

    const float* raw_f32_base() const { return reinterpret_cast<const float*>(d_slab_); }
    size_t raw_f32_count() const { return slab_bytes_ / sizeof(float); }
    const __hip_bfloat16* raw_bf16_base() const {
        return reinterpret_cast<const __hip_bfloat16*>(d_bf16_slab_);
    }
    const __half* raw_fp16_base() const { return reinterpret_cast<const __half*>(d_fp16_slab_); }
    bool has_bf16() const { return d_bf16_slab_ != nullptr; }
    bool has_fp16() const { return d_fp16_slab_ != nullptr; }

    void build_bf16_shadow(hipStream_t stream = nullptr) {
        if (!d_slab_ || slab_bytes_ == 0) return;
        if (d_bf16_slab_) return;
        size_t n_f32 = slab_bytes_ / sizeof(float);
        bf16_bytes_ = n_f32 * sizeof(__hip_bfloat16);
        bf16_only_2d_ = false;
        HIP_CHECK(hipMalloc(&d_bf16_slab_, bf16_bytes_));
        size_t n4 = (n_f32 + 3) / 4;
        slab_f32_to_bf16_kernel<<<(n4 + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const float*>(d_slab_),
            reinterpret_cast<__hip_bfloat16*>(d_bf16_slab_),
            n_f32);
        HIP_CHECK(hipGetLastError());
        if (stream) HIP_CHECK(hipStreamSynchronize(stream));
        else HIP_CHECK(hipDeviceSynchronize());
    }

    void build_fp16_shadow(hipStream_t stream = nullptr) {
        if (!d_slab_ || slab_bytes_ == 0) return;
        if (d_fp16_slab_) return;
        size_t n_f32 = slab_bytes_ / sizeof(float);
        fp16_bytes_ = n_f32 * sizeof(__half);
        HIP_CHECK(hipMalloc(&d_fp16_slab_, fp16_bytes_));
        size_t n4 = (n_f32 + 3) / 4;
        slab_f32_to_fp16_kernel<<<(n4 + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const float*>(d_slab_),
            reinterpret_cast<__half*>(d_fp16_slab_),
            n_f32);
        HIP_CHECK(hipGetLastError());
        if (stream) HIP_CHECK(hipStreamSynchronize(stream));
        else HIP_CHECK(hipDeviceSynchronize());
    }

    uint64_t total_bytes() const { return slab_bytes_ + bf16_bytes_ + fp16_bytes_; }
    size_t num_tensors() const { return tensors_.size(); }

private:
    void* d_slab_ = nullptr;
    void* d_bf16_slab_ = nullptr;
    void* d_fp16_slab_ = nullptr;
    uint64_t slab_bytes_ = 0;
    uint64_t bf16_bytes_ = 0;
    uint64_t fp16_bytes_ = 0;
    bool bf16_only_2d_ = false;
    std::unordered_map<std::string, TensorView> tensors_;
};

struct ArenaScope {
    DeviceArena& arena;
    size_t saved;
    explicit ArenaScope(DeviceArena& a) : arena(a), saved(a.used()) {}
    ~ArenaScope() { arena.set_used(saved); }
    ArenaScope(const ArenaScope&) = delete;
    ArenaScope& operator=(const ArenaScope&) = delete;
    ArenaScope(ArenaScope&&) = delete;
    ArenaScope& operator=(ArenaScope&&) = delete;
};

struct StreamCaptureGuard {
    hipStream_t stream;
    bool active = false;
    explicit StreamCaptureGuard(hipStream_t s) : stream(s) {
        HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
        active = true;
    }
    StreamCaptureGuard(const StreamCaptureGuard&) = delete;
    StreamCaptureGuard& operator=(const StreamCaptureGuard&) = delete;
    StreamCaptureGuard(StreamCaptureGuard&&) = delete;
    StreamCaptureGuard& operator=(StreamCaptureGuard&&) = delete;
    void end(hipGraph_t* out_graph) {
        if (active) {
            active = false;
            HIP_CHECK(hipStreamEndCapture(stream, out_graph));
        }
    }
    ~StreamCaptureGuard() {
        if (active) {
            hipGraph_t discarded = nullptr;
            (void)hipStreamEndCapture(stream, &discarded);
            if (discarded) (void)hipGraphDestroy(discarded);
        }
    }
};

// Common elementwise & wave64/wave32-safe normalization kernels
__device__ __forceinline__ float gelu_exact(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

__global__ inline void add_bias_gelu_kernel(float* __restrict__ x,
                                            const float* __restrict__ bias,
                                            int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx < total) {
        int c = idx % cols;
        float v = x[idx] + (bias ? bias[c] : 0.0f);
        x[idx] = gelu_exact(v);
    }
}

__global__ inline void add_bias_kernel(float* __restrict__ x,
                                       const float* __restrict__ bias,
                                       int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx < total) {
        int c = idx % cols;
        x[idx] += bias[c];
    }
}

// Exact FP32 LayerNorm over the last dimension D (wave64/wave32 safe).
__global__ inline void layernorm_f32_kernel(const float* __restrict__ x,
                                            const float* __restrict__ gamma,
                                            const float* __restrict__ beta,
                                            float* __restrict__ y,
                                            int rows, int D, float eps) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + static_cast<size_t>(row) * D;
    float* yr = y + static_cast<size_t>(row) * D;

    __shared__ float smem[kMaxWavesPerBlock];
    float sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        sum += xr[i];
    }
    float mean = vprot_block_reduce_sum(sum, smem) / static_cast<float>(D);

    float var_sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float d = xr[i] - mean;
        var_sum += d * d;
    }
    float inv_std = rsqrtf(vprot_block_reduce_sum(var_sum, smem) / static_cast<float>(D) + eps);

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = (xr[i] - mean) * inv_std;
        if (gamma) v *= gamma[i];
        if (beta) v += beta[i];
        yr[i] = v;
    }
}

// Residual + LayerNorm + optional row mask (wave64/wave32 safe).
__global__ inline void residual_layernorm_f32_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    const float* __restrict__ row_mask,
    float* __restrict__ y,
    int rows, int D, float eps) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* ar = a + static_cast<size_t>(row) * D;
    const float* br = b + static_cast<size_t>(row) * D;
    float* yr = y + static_cast<size_t>(row) * D;

    __shared__ float smem[kMaxWavesPerBlock];
    float sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        sum += ar[i] + br[i];
    }
    float mean = vprot_block_reduce_sum(sum, smem) / static_cast<float>(D);

    float var_sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float d = (ar[i] + br[i]) - mean;
        var_sum += d * d;
    }
    float inv_std = rsqrtf(vprot_block_reduce_sum(var_sum, smem) / static_cast<float>(D) + eps);
    float m = row_mask ? row_mask[row] : 1.0f;

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = ((ar[i] + br[i]) - mean) * inv_std;
        if (gamma) v *= gamma[i];
        if (beta) v += beta[i];
        yr[i] = m * v;
    }
}

inline void launch_layernorm_f32(const float* x, const float* gamma, const float* beta,
                                 float* y, int rows, int D, float eps, hipStream_t stream) {
    if (rows <= 0) return;
    int threads = 128;
    while (threads < D && threads < 512) threads <<= 1;
    layernorm_f32_kernel<<<rows, threads, 0, stream>>>(x, gamma, beta, y, rows, D, eps);
}

inline void launch_residual_layernorm_f32(const float* a, const float* b,
                                          const float* gamma, const float* beta,
                                          const float* row_mask, float* y,
                                          int rows, int D, float eps, hipStream_t stream) {
    if (rows <= 0) return;
    int threads = 128;
    while (threads < D && threads < 512) threads <<= 1;
    residual_layernorm_f32_kernel<<<rows, threads, 0, stream>>>(
        a, b, gamma, beta, row_mask, y, rows, D, eps);
}

}  // namespace vprot
