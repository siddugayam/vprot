#pragma once

#include <hip/hip_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace vprot {

// Wavefront-size-agnostic device primitives supporting BOTH:
//   - CDNA wave64 (gfx908 MI100, gfx90a MI210/MI250X, gfx942 MI300X)
//   - RDNA wave32 (gfx1100 RX 7900 XTX)
// Zero warpSize == 32 assumptions and zero 32-bit 0xffffffff ballot masks.

// Safe upper bound on waves per block for blockDim.x <= 1024 (1024/32 = 32, 1024/64 = 16).
constexpr int kMaxWavesPerBlock = 32;

__device__ __forceinline__ int vprot_warp_size() {
    return warpSize;
}

__device__ __forceinline__ int vprot_lane_id() {
    return static_cast<int>(threadIdx.x) & (warpSize - 1);
}

__device__ __forceinline__ int vprot_warp_id() {
    return static_cast<int>(threadIdx.x) / warpSize;
}

__device__ __forceinline__ int vprot_num_warps() {
    return (static_cast<int>(blockDim.x) + warpSize - 1) / warpSize;
}

template <typename T>
__device__ __forceinline__ T vprot_shfl_down(T val, int delta) {
    return __shfl_down(val, delta);
}

template <typename T>
__device__ __forceinline__ T vprot_shfl_xor(T val, int lane_mask) {
    return __shfl_xor(val, lane_mask);
}

template <typename T>
__device__ __forceinline__ T vprot_shfl(T val, int src_lane) {
    return __shfl(val, src_lane);
}

__device__ __forceinline__ uint64_t vprot_ballot(int pred) {
    return static_cast<uint64_t>(__ballot(pred));
}

__device__ __forceinline__ float vprot_warp_reduce_sum(float val) {
    for (int off = warpSize >> 1; off > 0; off >>= 1) {
        val += __shfl_down(val, off);
    }
    return val;
}

__device__ __forceinline__ float vprot_warp_reduce_max(float val) {
    for (int off = warpSize >> 1; off > 0; off >>= 1) {
        val = fmaxf(val, __shfl_down(val, off));
    }
    return val;
}

__device__ __forceinline__ float vprot_warp_allreduce_sum(float val) {
    for (int off = warpSize >> 1; off > 0; off >>= 1) {
        val += __shfl_xor(val, off);
    }
    return val;
}

__device__ __forceinline__ float vprot_warp_allreduce_max(float val) {
    for (int off = warpSize >> 1; off > 0; off >>= 1) {
        val = fmaxf(val, __shfl_xor(val, off));
    }
    return val;
}

// Block-wide sum reduction returning the exact total in ALL threads of the block.
// Caller supplies smem of at least kMaxWavesPerBlock floats.
__device__ __forceinline__ float vprot_block_reduce_sum(float val, float* smem) {
    const int lane = vprot_lane_id();
    const int wid = vprot_warp_id();
    const int nwarps = vprot_num_warps();

    val = vprot_warp_reduce_sum(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();

    if (wid == 0) {
        float wval = (lane < nwarps) ? smem[lane] : 0.0f;
        wval = vprot_warp_reduce_sum(wval);
        if (lane == 0) smem[0] = wval;
    }
    __syncthreads();
    float result = smem[0];
    __syncthreads();
    return result;
}

// Block-wide max reduction returning the exact max in ALL threads of the block.
// Caller supplies smem of at least kMaxWavesPerBlock floats.
__device__ __forceinline__ float vprot_block_reduce_max(float val, float* smem) {
    const int lane = vprot_lane_id();
    const int wid = vprot_warp_id();
    const int nwarps = vprot_num_warps();

    val = vprot_warp_reduce_max(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();

    if (wid == 0) {
        float wval = (lane < nwarps) ? smem[lane] : -FLT_MAX;
        wval = vprot_warp_reduce_max(wval);
        if (lane == 0) smem[0] = wval;
    }
    __syncthreads();
    float result = smem[0];
    __syncthreads();
    return result;
}

}  // namespace vprot
