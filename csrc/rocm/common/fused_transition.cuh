#pragma once
// Native AMD ROCm / HIP Fused Transition (SwiGLU for BoltzGen & ReLU for RFantibody).
// Zero NVIDIA PTX, zero warpSize == 32 assumptions.
// Uses rocBLAS Matrix Cores (FP16 on gfx908, BF16 on gfx90a/gfx942) with FP32 accumulation
// and wave64/wave32-safe fused LayerNorm + activation kernels.

#include "cuda_utils.cuh"
#include "rocblas_ops.hpp"
#include "tc_ops.cuh"
#include "wave_ops.hpp"

#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace vprot {

struct FusedTransitionPacked {
    int C = 0;
    int I = 0;
    bool is_relu = false;
    bool use_fp16 = false;
    // Row-major linear weights:
    //   SwiGLU: w1 = [fc1_w (I, C); fc2_w (I, C)] -> [2*I, C], w2 = fc3_w [C, I]
    //   ReLU:   w1 = l1_w [I, C],                              w2 = l2_w [C, I]
    __half* d_w1_f16 = nullptr;
    __half* d_w2_f16 = nullptr;
    __hip_bfloat16* d_w1_bf16 = nullptr;
    __hip_bfloat16* d_w2_bf16 = nullptr;
    const float* d_b1 = nullptr;  // [I] if is_relu else nullptr
    const float* d_b2 = nullptr;  // [C] if is_relu else nullptr
};

namespace ft_detail {

template <typename LowT>
__device__ __forceinline__ LowT to_low(float v);

template <>
__device__ __forceinline__ __half to_low<__half>(float v) {
    return __float2half_rn(v);
}

template <>
__device__ __forceinline__ __hip_bfloat16 to_low<__hip_bfloat16>(float v) {
    return __float2bfloat16_rn(v);
}

template <typename LowT>
__device__ __forceinline__ float from_low(LowT v);

template <>
__device__ __forceinline__ float from_low<__half>(__half v) {
    return __half2float(v);
}

template <>
__device__ __forceinline__ float from_low<__hip_bfloat16>(__hip_bfloat16 v) {
    return __bfloat162float(v);
}

template <typename LowT>
__global__ inline void pack_transition_low_kernel(
    const float* __restrict__ w1a,   // [I, C]
    const float* __restrict__ w1b,   // [I, C] or nullptr if is_relu
    const float* __restrict__ w2,    // [C, I]
    LowT* __restrict__ dst_w1,       // [(is_relu ? I : 2*I), C]
    LowT* __restrict__ dst_w2,       // [C, I]
    int C, int I, bool is_relu) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t n1 = static_cast<size_t>(I) * C;
    size_t n1_tot = is_relu ? n1 : (2 * n1);
    size_t n2 = static_cast<size_t>(C) * I;
    if (idx < n1) {
        dst_w1[idx] = to_low<LowT>(w1a[idx]);
    } else if (!is_relu && idx < n1_tot) {
        dst_w1[idx] = to_low<LowT>(w1b[idx - n1]);
    } else if (idx < n1_tot + n2) {
        dst_w2[idx - n1_tot] = to_low<LowT>(w2[idx - n1_tot]);
    }
}

template <typename LowT>
__global__ inline void layernorm_f32_to_low_kernel(
    const float* __restrict__ X,
    const float* __restrict__ W,
    const float* __restrict__ B,
    LowT* __restrict__ Y,
    size_t rows, int C, float eps) {
    size_t r = static_cast<size_t>(blockIdx.x);
    if (r >= rows) return;
    const float* xr = X + r * C;
    LowT* yr = Y + r * C;

    __shared__ float smem1[kMaxWavesPerBlock];
    __shared__ float smem2[kMaxWavesPerBlock];
    float sum = 0.0f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) sum += xr[i];
    float mean = vprot_block_reduce_sum(sum, smem1) / static_cast<float>(C);

    float vsum = 0.0f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        float d = xr[i] - mean;
        vsum += d * d;
    }
    float inv_std = rsqrtf(vprot_block_reduce_sum(vsum, smem2) / static_cast<float>(C) + eps);

    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        float v = (xr[i] - mean) * inv_std;
        if (W) v *= W[i];
        if (B) v += B[i];
        yr[i] = to_low<LowT>(v);
    }
}

// Fused SwiGLU from merged [rows, 2*I] FP32 -> [rows, I] LowT:
//   h1 = h12[r, 0..I-1], h2 = h12[r, I..2I-1], out = low(silu(h1) * h2)
template <typename LowT>
__global__ inline void merged_swiglu_to_low_kernel(
    const float* __restrict__ h12,
    LowT* __restrict__ out,
    size_t rows, int I) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = rows * static_cast<size_t>(I);
    if (idx < total) {
        size_t r = idx / I;
        int c = static_cast<int>(idx % I);
        size_t base = r * static_cast<size_t>(2 * I);
        float a = h12[base + c];
        float b = h12[base + I + c];
        float sa = a / (1.0f + expf(-a));
        out[idx] = to_low<LowT>(sa * b);
    }
}

template <typename LowT>
__global__ inline void bias_relu_to_low_kernel(
    const float* __restrict__ h1,
    const float* __restrict__ b1,
    LowT* __restrict__ out,
    size_t rows, int I) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = rows * static_cast<size_t>(I);
    if (idx < total) {
        int c = static_cast<int>(idx % I);
        float v = h1[idx] + (b1 ? b1[c] : 0.0f);
        out[idx] = to_low<LowT>(v > 0.0f ? v : 0.0f);
    }
}

// Standalone wave64-safe fallback kernel when called without rocBLAS handle/scratch.
template <typename LowT, bool RELU>
__global__ inline void fused_transition_fallback_kernel(
    float* __restrict__ x,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    const LowT* __restrict__ W1,
    const LowT* __restrict__ W2,
    const float* __restrict__ b1,
    const float* __restrict__ b2,
    size_t rows, int C, int I, float ln_eps) {
    size_t r = static_cast<size_t>(blockIdx.x);
    if (r >= rows) return;
    float* xr = x + r * C;

    extern __shared__ float smem_all[];
    float* smem_red = smem_all;                       // [kMaxWavesPerBlock]
    float* s_xn = smem_red + kMaxWavesPerBlock;       // [C]
    float* s_hid = s_xn + C;                          // [I]

    float sum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) sum += xr[c];
    float mean = vprot_block_reduce_sum(sum, smem_red) / static_cast<float>(C);
    __syncthreads();

    float vsum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float d = xr[c] - mean;
        vsum += d * d;
    }
    float inv = rsqrtf(vprot_block_reduce_sum(vsum, smem_red) / static_cast<float>(C) + ln_eps);
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float v = (xr[c] - mean) * inv;
        if (ln_w) v *= ln_w[c];
        if (ln_b) v += ln_b[c];
        s_xn[c] = v;
    }
    __syncthreads();

    for (int h = threadIdx.x; h < I; h += blockDim.x) {
        const LowT* w1a_row = W1 + static_cast<size_t>(h) * C;
        float a = 0.0f;
        for (int c = 0; c < C; ++c) a += s_xn[c] * from_low(w1a_row[c]);
        if constexpr (RELU) {
            if (b1) a += b1[h];
            s_hid[h] = (a > 0.0f) ? a : 0.0f;
        } else {
            const LowT* w1b_row = W1 + static_cast<size_t>(I + h) * C;
            float b = 0.0f;
            for (int c = 0; c < C; ++c) b += s_xn[c] * from_low(w1b_row[c]);
            s_hid[h] = (a / (1.0f + expf(-a))) * b;
        }
    }
    __syncthreads();

    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const LowT* w2_row = W2 + static_cast<size_t>(c) * I;
        float acc = (RELU && b2) ? b2[c] : 0.0f;
        for (int h = 0; h < I; ++h) acc += s_hid[h] * from_low(w2_row[h]);
        xr[c] += acc;
    }
}

}  // namespace ft_detail

class FusedTransitionCache {
public:
    FusedTransitionCache() = default;
    ~FusedTransitionCache() { clear(); }
    FusedTransitionCache(const FusedTransitionCache&) = delete;
    FusedTransitionCache& operator=(const FusedTransitionCache&) = delete;

    void clear() {
        for (void* p : allocs_) {
            if (p) (void)hipFree(p);
        }
        allocs_.clear();
        by_key_.clear();
    }

    bool empty() const { return by_key_.empty(); }

    const FusedTransitionPacked* find(const void* key) const {
        auto it = by_key_.find(key);
        return (it != by_key_.end()) ? &it->second : nullptr;
    }

    void add_swiglu(const float* fc1_w, const float* fc2_w, const float* fc3_w,
                    int C, int I, hipStream_t stream) {
        if (C <= 0 || I <= 0) return;
        if (by_key_.count(fc1_w)) return;
        size_t n1 = static_cast<size_t>(2) * I * C;
        size_t n2 = static_cast<size_t>(C) * I;
        size_t tot = n1 + n2;
        FusedTransitionPacked pw;
        pw.C = C;
        pw.I = I;
        pw.is_relu = false;
        pw.use_fp16 = rocm_prefer_fp16_fast();
        if (pw.use_fp16) {
            __half* slab = nullptr;
            HIP_CHECK(hipMalloc(&slab, tot * sizeof(__half)));
            allocs_.push_back(slab);
            pw.d_w1_f16 = slab;
            pw.d_w2_f16 = slab + n1;
            ft_detail::pack_transition_low_kernel<__half><<<(tot + 255) / 256, 256, 0, stream>>>(
                fc1_w, fc2_w, fc3_w, pw.d_w1_f16, pw.d_w2_f16, C, I, false);
        } else {
            __hip_bfloat16* slab = nullptr;
            HIP_CHECK(hipMalloc(&slab, tot * sizeof(__hip_bfloat16)));
            allocs_.push_back(slab);
            pw.d_w1_bf16 = slab;
            pw.d_w2_bf16 = slab + n1;
            ft_detail::pack_transition_low_kernel<__hip_bfloat16><<<(tot + 255) / 256, 256, 0, stream>>>(
                fc1_w, fc2_w, fc3_w, pw.d_w1_bf16, pw.d_w2_bf16, C, I, false);
        }
        by_key_[fc1_w] = pw;
    }

    void add_relu(const float* l1_w, const float* l1_b, const float* l2_w, const float* l2_b,
                  int C, int I, hipStream_t stream) {
        if (C <= 0 || I <= 0) return;
        if (by_key_.count(l1_w)) return;
        size_t n1 = static_cast<size_t>(I) * C;
        size_t n2 = static_cast<size_t>(C) * I;
        size_t tot = n1 + n2;
        FusedTransitionPacked pw;
        pw.C = C;
        pw.I = I;
        pw.is_relu = true;
        pw.use_fp16 = rocm_prefer_fp16_fast();
        pw.d_b1 = l1_b;
        pw.d_b2 = l2_b;
        if (pw.use_fp16) {
            __half* slab = nullptr;
            HIP_CHECK(hipMalloc(&slab, tot * sizeof(__half)));
            allocs_.push_back(slab);
            pw.d_w1_f16 = slab;
            pw.d_w2_f16 = slab + n1;
            ft_detail::pack_transition_low_kernel<__half><<<(tot + 255) / 256, 256, 0, stream>>>(
                l1_w, nullptr, l2_w, pw.d_w1_f16, pw.d_w2_f16, C, I, true);
        } else {
            __hip_bfloat16* slab = nullptr;
            HIP_CHECK(hipMalloc(&slab, tot * sizeof(__hip_bfloat16)));
            allocs_.push_back(slab);
            pw.d_w1_bf16 = slab;
            pw.d_w2_bf16 = slab + n1;
            ft_detail::pack_transition_low_kernel<__hip_bfloat16><<<(tot + 255) / 256, 256, 0, stream>>>(
                l1_w, nullptr, l2_w, pw.d_w1_bf16, pw.d_w2_bf16, C, I, true);
        }
        by_key_[l1_w] = pw;
    }

private:
    std::vector<void*> allocs_;
    std::unordered_map<const void*, FusedTransitionPacked> by_key_;
};

// High-performance rocBLAS Matrix-Core Fused Transition (FP16 on gfx908, BF16 on gfx90a/gfx942).
inline void launch_fused_transition_resadd(
    rocblas_handle handle, hipStream_t stream,
    float* d_x, const float* ln_w, const float* ln_b,
    const FusedTransitionPacked& pw, size_t rows, float ln_eps,
    DeviceArena& scratch) {
    if (rows == 0 || pw.I <= 0 || pw.C <= 0) return;
    ArenaScope scope(scratch);
    const int M = static_cast<int>(rows);
    const int C = pw.C;
    const int I = pw.I;
    const int ln_threads = (C <= 64) ? 64 : ((C <= 128) ? 128 : 256);
    const size_t tot_h = rows * static_cast<size_t>(I);

    if (pw.use_fp16) {
        __half* x_ln = scratch.alloc<__half>(rows * static_cast<size_t>(C));
        ft_detail::layernorm_f32_to_low_kernel<__half><<<M, ln_threads, 0, stream>>>(
            d_x, ln_w, ln_b, x_ln, rows, C, ln_eps);
        __half* h_mid = scratch.alloc<__half>(tot_h);
        if (pw.is_relu) {
            float* h1 = scratch.alloc<float>(tot_h);
            gemm_fp16_nn_t_f32out(handle, M, I, C, x_ln, pw.d_w1_f16, h1, 1.0f, 0.0f);
            ft_detail::bias_relu_to_low_kernel<__half><<<(tot_h + 255) / 256, 256, 0, stream>>>(
                h1, pw.d_b1, h_mid, rows, I);
            linear_fp16_f32out(handle, stream, h_mid, pw.d_w2_f16, pw.d_b2, d_x, M, C, I, 1.0f);
        } else {
            float* h12 = scratch.alloc<float>(rows * static_cast<size_t>(2 * I));
            gemm_fp16_nn_t_f32out(handle, M, 2 * I, C, x_ln, pw.d_w1_f16, h12, 1.0f, 0.0f);
            ft_detail::merged_swiglu_to_low_kernel<__half><<<(tot_h + 255) / 256, 256, 0, stream>>>(
                h12, h_mid, rows, I);
            gemm_fp16_nn_t_f32out(handle, M, C, I, h_mid, pw.d_w2_f16, d_x, 1.0f, 1.0f);
        }
    } else {
        __hip_bfloat16* x_ln = scratch.alloc<__hip_bfloat16>(rows * static_cast<size_t>(C));
        ft_detail::layernorm_f32_to_low_kernel<__hip_bfloat16><<<M, ln_threads, 0, stream>>>(
            d_x, ln_w, ln_b, x_ln, rows, C, ln_eps);
        __hip_bfloat16* h_mid = scratch.alloc<__hip_bfloat16>(tot_h);
        if (pw.is_relu) {
            float* h1 = scratch.alloc<float>(tot_h);
            gemm_bf16_nn_t_f32out(handle, M, I, C, x_ln, pw.d_w1_bf16, h1, 1.0f, 0.0f);
            ft_detail::bias_relu_to_low_kernel<__hip_bfloat16><<<(tot_h + 255) / 256, 256, 0, stream>>>(
                h1, pw.d_b1, h_mid, rows, I);
            linear_bf16_f32out(handle, stream, h_mid, pw.d_w2_bf16, pw.d_b2, d_x, M, C, I, 1.0f);
        } else {
            float* h12 = scratch.alloc<float>(rows * static_cast<size_t>(2 * I));
            gemm_bf16_nn_t_f32out(handle, M, 2 * I, C, x_ln, pw.d_w1_bf16, h12, 1.0f, 0.0f);
            ft_detail::merged_swiglu_to_low_kernel<__hip_bfloat16><<<(tot_h + 255) / 256, 256, 0, stream>>>(
                h12, h_mid, rows, I);
            gemm_bf16_nn_t_f32out(handle, M, C, I, h_mid, pw.d_w2_bf16, d_x, 1.0f, 1.0f);
        }
    }
}

// 7-argument API-compatible fallback overload (wave64-safe pure HIP, no rocBLAS/scratch needed).
inline void launch_fused_transition_resadd(
    hipStream_t stream,
    float* d_x, const float* ln_w, const float* ln_b,
    const FusedTransitionPacked& pw, size_t rows, float ln_eps) {
    if (rows == 0 || pw.I <= 0 || pw.C <= 0) return;
    const int threads = 256;
    const size_t smem = static_cast<size_t>(kMaxWavesPerBlock + pw.C + pw.I) * sizeof(float);
    if (pw.use_fp16) {
        if (pw.is_relu) {
            ft_detail::fused_transition_fallback_kernel<__half, true><<<static_cast<int>(rows), threads, smem, stream>>>(
                d_x, ln_w, ln_b, pw.d_w1_f16, pw.d_w2_f16, pw.d_b1, pw.d_b2, rows, pw.C, pw.I, ln_eps);
        } else {
            ft_detail::fused_transition_fallback_kernel<__half, false><<<static_cast<int>(rows), threads, smem, stream>>>(
                d_x, ln_w, ln_b, pw.d_w1_f16, pw.d_w2_f16, nullptr, nullptr, rows, pw.C, pw.I, ln_eps);
        }
    } else {
        if (pw.is_relu) {
            ft_detail::fused_transition_fallback_kernel<__hip_bfloat16, true><<<static_cast<int>(rows), threads, smem, stream>>>(
                d_x, ln_w, ln_b, pw.d_w1_bf16, pw.d_w2_bf16, pw.d_b1, pw.d_b2, rows, pw.C, pw.I, ln_eps);
        } else {
            ft_detail::fused_transition_fallback_kernel<__hip_bfloat16, false><<<static_cast<int>(rows), threads, smem, stream>>>(
                d_x, ln_w, ln_b, pw.d_w1_bf16, pw.d_w2_bf16, nullptr, nullptr, rows, pw.C, pw.I, ln_eps);
        }
    }
}

}  // namespace vprot
