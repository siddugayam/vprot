#pragma once
// Native AMD ROCm / HIP Merged 3-Way CondTrans GEMM & Fused 3-Way SwiGLU Epilogue.
// Supports FP16 Matrix Cores on gfx908 (MI100) and BF16 Matrix Cores on gfx90a / gfx942.

#include "cuda_utils.cuh"
#include "tc_ops.cuh"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace vprot {

// Fused 3-way SwiGLU on a merged [rows, 3*H] BF16 tensor:
//   cols [0..H-1] = x, cols [H..2H-1] = g, cols [2H..3H-1] = ab
//   out[r, c] = bf16((silu(g) * x) * ab)
__global__ inline void swiglu_3way_bf16_to_bf16_kernel(
    const __hip_bfloat16* __restrict__ merged,
    __hip_bfloat16* __restrict__ out,
    size_t rows, int H) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = rows * static_cast<size_t>(H);
    if (idx < total) {
        size_t r = idx / H;
        int c = static_cast<int>(idx % H);
        size_t base = r * static_cast<size_t>(3 * H);
        float x = __bfloat162float(merged[base + c]);
        float g = __bfloat162float(merged[base + H + c]);
        float ab = __bfloat162float(merged[base + 2 * H + c]);
        float silu_g = g / (1.0f + expf(-g));
        out[idx] = __float2bfloat16_rn((silu_g * x) * ab);
    }
}

// Fused 3-way SwiGLU on a merged [rows, 3*H] FP16 tensor (MI100 gfx908 fast path)
__global__ inline void swiglu_3way_fp16_to_fp16_kernel(
    const __half* __restrict__ merged,
    __half* __restrict__ out,
    size_t rows, int H) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = rows * static_cast<size_t>(H);
    if (idx < total) {
        size_t r = idx / H;
        int c = static_cast<int>(idx % H);
        size_t base = r * static_cast<size_t>(3 * H);
        float x = __half2float(merged[base + c]);
        float g = __half2float(merged[base + H + c]);
        float ab = __half2float(merged[base + 2 * H + c]);
        float silu_g = g / (1.0f + expf(-g));
        out[idx] = __float2half_rn((silu_g * x) * ab);
    }
}

namespace ct_detail {

__global__ inline void pack_merged_3way_bf16_kernel(
    const float* __restrict__ w_sw,
    const float* __restrict__ w_ab,
    __hip_bfloat16* __restrict__ dst,
    int H, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t n_sw = static_cast<size_t>(2 * H) * D;
    size_t n_ab = static_cast<size_t>(H) * D;
    if (idx < n_sw) {
        dst[idx] = __float2bfloat16_rn(w_sw[idx]);
    } else if (idx < n_sw + n_ab) {
        dst[idx] = __float2bfloat16_rn(w_ab[idx - n_sw]);
    }
}

__global__ inline void pack_merged_3way_fp16_kernel(
    const float* __restrict__ w_sw,
    const float* __restrict__ w_ab,
    const float* __restrict__ w_down,
    __half* __restrict__ dst_w3,
    __half* __restrict__ dst_down,
    int H, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t n_sw = static_cast<size_t>(2 * H) * D;
    size_t n_ab = static_cast<size_t>(H) * D;
    size_t n_w3 = n_sw + n_ab;
    size_t n_dn = w_down ? (static_cast<size_t>(D) * H) : 0;
    if (idx < n_sw) {
        dst_w3[idx] = __float2half_rn(w_sw[idx]);
    } else if (idx < n_w3) {
        dst_w3[idx] = __float2half_rn(w_ab[idx - n_sw]);
    } else if (idx < n_w3 + n_dn) {
        dst_down[idx - n_w3] = __float2half_rn(w_down[idx - n_w3]);
    }
}

}  // namespace ct_detail

struct MergedCondTransPacked {
    int D = 0;
    int H = 0;
    bool use_fp16 = false;
    __hip_bfloat16* d_w3_bf16 = nullptr;  // [3*H, D] merged BF16 (gfx90a / gfx942)
    __half* d_w3_fp16 = nullptr;          // [3*H, D] merged FP16 (gfx908)
    __half* d_wdown_fp16 = nullptr;       // [D, H] FP16 (gfx908)
};

class MergedCondTransCache {
public:
    MergedCondTransCache() = default;
    ~MergedCondTransCache() { clear(); }
    MergedCondTransCache(const MergedCondTransCache&) = delete;
    MergedCondTransCache& operator=(const MergedCondTransCache&) = delete;

    void clear() {
        for (void* p : allocs_) {
            if (p) (void)hipFree(p);
        }
        allocs_.clear();
        by_key_.clear();
    }

    bool empty() const { return by_key_.empty(); }

    const MergedCondTransPacked* find(const void* key) const {
        auto it = by_key_.find(key);
        return (it != by_key_.end()) ? &it->second : nullptr;
    }

    void add(const float* w_sw, const float* w_ab, const float* w_down,
             int D, int H, hipStream_t stream) {
        if (by_key_.count(w_sw)) return;
        MergedCondTransPacked p;
        p.D = D;
        p.H = H;
        p.use_fp16 = rocm_prefer_fp16_fast();
        size_t n3 = static_cast<size_t>(3 * H) * D;
        if (p.use_fp16) {
            size_t ndn = w_down ? (static_cast<size_t>(D) * H) : 0;
            size_t tot = n3 + ndn;
            __half* slab = nullptr;
            HIP_CHECK(hipMalloc(&slab, tot * sizeof(__half)));
            allocs_.push_back(slab);
            p.d_w3_fp16 = slab;
            p.d_wdown_fp16 = w_down ? (slab + n3) : nullptr;
            ct_detail::pack_merged_3way_fp16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
                w_sw, w_ab, w_down, p.d_w3_fp16, p.d_wdown_fp16, H, D);
        } else {
            HIP_CHECK(hipMalloc(&p.d_w3_bf16, n3 * sizeof(__hip_bfloat16)));
            allocs_.push_back(p.d_w3_bf16);
            ct_detail::pack_merged_3way_bf16_kernel<<<(n3 + 255) / 256, 256, 0, stream>>>(
                w_sw, w_ab, p.d_w3_bf16, H, D);
        }
        by_key_[w_sw] = p;
    }

private:
    std::vector<void*> allocs_;
    std::unordered_map<const void*, MergedCondTransPacked> by_key_;
};

}  // namespace vprot
