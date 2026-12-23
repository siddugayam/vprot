#pragma once
// Native AMD ROCm / HIP Fused Triangle Multiplication (FusedTriMul) for BoltzGen & RFantibody.
// Zero NVIDIA PTX, zero warpSize == 32 assumptions.
// Merges all 5 input projections into a single rocBLAS GEMM + wave64 fused gate/split/transpose/LN
// using FP16 Matrix Cores on gfx908 (MI100) and BF16 Matrix Cores on gfx90a/gfx942.

#include "cuda_utils.cuh"
#include "rocblas_ops.hpp"
#include "tc_ops.cuh"
#include "wave_ops.hpp"

#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace vprot {

struct FusedTriMulPacked {
    int C_in = 0;
    int C_hid = 0;
    bool has_bias = false;
    bool use_fp16 = false;
    // Merged input weight [4*C_hid + C_in, C_in] stacked as:
    //   [left_p (C_hid); right_p (C_hid); left_g (C_hid); right_g (C_hid); g_out (C_in)]
    // Output weight [C_in, C_hid] (row-major PyTorch Linear layout)
    __half* d_win_f16 = nullptr;
    __half* d_wout_f16 = nullptr;
    __hip_bfloat16* d_win_bf16 = nullptr;
    __hip_bfloat16* d_wout_bf16 = nullptr;
    float* d_bin = nullptr;         // [4*C_hid + C_in] FP32 (if has_bias)
    const float* d_bout = nullptr;  // [C_in] FP32 borrowed pointer (if has_bias)
};

namespace tm_detail {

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
__global__ inline void pack_trimul_boltzgen_low_kernel(
    const float* __restrict__ p_in_w,   // [2*C, C]
    const float* __restrict__ g_in_w,   // [2*C, C]
    const float* __restrict__ g_out_w,  // [C, C]
    const float* __restrict__ p_out_w,  // [C, C]
    LowT* __restrict__ win_out,         // [5*C, C]
    LowT* __restrict__ wout_out,        // [C, C]
    int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t n2 = static_cast<size_t>(2) * C * C;
    size_t n1 = static_cast<size_t>(C) * C;
    size_t n_in = 5 * n1;
    if (idx < n2) {
        win_out[idx] = to_low<LowT>(p_in_w[idx]);
    } else if (idx < 2 * n2) {
        win_out[idx] = to_low<LowT>(g_in_w[idx - n2]);
    } else if (idx < n_in) {
        win_out[idx] = to_low<LowT>(g_out_w[idx - 2 * n2]);
    } else if (idx < n_in + n1) {
        wout_out[idx - n_in] = to_low<LowT>(p_out_w[idx - n_in]);
    }
}

template <typename LowT>
__global__ inline void pack_trimul_rf_low_kernel(
    const float* __restrict__ left_p_w,
    const float* __restrict__ right_p_w,
    const float* __restrict__ left_g_w,
    const float* __restrict__ right_g_w,
    const float* __restrict__ g_out_w,
    const float* __restrict__ p_out_w,
    const float* __restrict__ left_p_b,
    const float* __restrict__ right_p_b,
    const float* __restrict__ left_g_b,
    const float* __restrict__ right_g_b,
    const float* __restrict__ g_out_b,
    LowT* __restrict__ win_out,
    LowT* __restrict__ wout_out,
    float* __restrict__ bin_out,
    int C_in, int C_hid) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t nh = static_cast<size_t>(C_hid) * C_in;
    size_t ng = static_cast<size_t>(C_in) * C_in;
    size_t n_in = 4 * nh + ng;
    size_t n_out = static_cast<size_t>(C_in) * C_hid;
    if (idx < nh) {
        win_out[idx] = to_low<LowT>(left_p_w[idx]);
    } else if (idx < 2 * nh) {
        win_out[idx] = to_low<LowT>(right_p_w[idx - nh]);
    } else if (idx < 3 * nh) {
        win_out[idx] = to_low<LowT>(left_g_w[idx - 2 * nh]);
    } else if (idx < 4 * nh) {
        win_out[idx] = to_low<LowT>(right_g_w[idx - 3 * nh]);
    } else if (idx < n_in) {
        win_out[idx] = to_low<LowT>(g_out_w[idx - 4 * nh]);
    } else if (idx < n_in + n_out) {
        wout_out[idx - n_in] = to_low<LowT>(p_out_w[idx - n_in]);
    }

    size_t nb = static_cast<size_t>(4 * C_hid + C_in);
    if (idx < nb) {
        int i = static_cast<int>(idx);
        if (i < C_hid) bin_out[i] = left_p_b ? left_p_b[i] : 0.0f;
        else if (i < 2 * C_hid) bin_out[i] = right_p_b ? right_p_b[i - C_hid] : 0.0f;
        else if (i < 3 * C_hid) bin_out[i] = left_g_b ? left_g_b[i - 2 * C_hid] : 0.0f;
        else if (i < 4 * C_hid) bin_out[i] = right_g_b ? right_g_b[i - 3 * C_hid] : 0.0f;
        else bin_out[i] = g_out_b ? g_out_b[i - 4 * C_hid] : 0.0f;
    }
}

template <typename LowT>
__global__ inline void layernorm_f32_to_low_tm_kernel(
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

// Split merged in_all [NN, 4*C_hid + C_in] -> A_cnn [C_hid, NN], B_cnn [C_hid, NN]
template <typename LowT>
__global__ inline void trimul_merged_gate_split_kernel(
    const float* __restrict__ in_all,  // [NN, 4*C_hid + C_in]
    const float* __restrict__ bin,     // [4*C_hid + C_in] or nullptr
    const float* __restrict__ mask,    // [NN] or nullptr
    LowT* __restrict__ A_cnn,          // [C_hid, NN]
    LowT* __restrict__ B_cnn,          // [C_hid, NN]
    size_t NN, int C_in, int C_hid) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = NN * static_cast<size_t>(C_hid);
    if (idx >= total) return;
    int c = static_cast<int>(idx % C_hid);
    size_t ij = idx / C_hid;
    float m = mask ? mask[ij] : 1.0f;
    const int row_w = 4 * C_hid + C_in;
    const float* row = in_all + ij * row_w;

    float pa = row[c] + (bin ? bin[c] : 0.0f);
    float pb = row[C_hid + c] + (bin ? bin[C_hid + c] : 0.0f);
    float ga = row[2 * C_hid + c] + (bin ? bin[2 * C_hid + c] : 0.0f);
    float gb = row[3 * C_hid + c] + (bin ? bin[3 * C_hid + c] : 0.0f);

    float sa = 1.0f / (1.0f + expf(-ga));
    float sb = 1.0f / (1.0f + expf(-gb));
    A_cnn[static_cast<size_t>(c) * NN + ij] = to_low<LowT>(pa * sa * m);
    B_cnn[static_cast<size_t>(c) * NN + ij] = to_low<LowT>(pb * sb * m);
}

// Fused transpose [C_hid, NN] -> [NN, C_hid] + FP32 LayerNorm -> LowT
template <typename LowT>
__global__ inline void transpose_cnn_ln_to_low_kernel(
    const float* __restrict__ src_cnn,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    LowT* __restrict__ dst_nnc,
    size_t NN, int C_hid, float eps) {
    size_t ij = static_cast<size_t>(blockIdx.x);
    if (ij >= NN) return;

    __shared__ float smem1[kMaxWavesPerBlock];
    __shared__ float smem2[kMaxWavesPerBlock];
    float sum = 0.0f;
    for (int c = threadIdx.x; c < C_hid; c += blockDim.x) {
        sum += src_cnn[static_cast<size_t>(c) * NN + ij];
    }
    float mean = vprot_block_reduce_sum(sum, smem1) / static_cast<float>(C_hid);

    float vsum = 0.0f;
    for (int c = threadIdx.x; c < C_hid; c += blockDim.x) {
        float d = src_cnn[static_cast<size_t>(c) * NN + ij] - mean;
        vsum += d * d;
    }
    float inv_std = rsqrtf(vprot_block_reduce_sum(vsum, smem2) / static_cast<float>(C_hid) + eps);

    LowT* out_row = dst_nnc + ij * C_hid;
    for (int c = threadIdx.x; c < C_hid; c += blockDim.x) {
        float v = (src_cnn[static_cast<size_t>(c) * NN + ij] - mean) * inv_std;
        if (ln_w) v *= ln_w[c];
        if (ln_b) v += ln_b[c];
        out_row[c] = to_low<LowT>(v);
    }
}

__global__ inline void trimul_out_gate_resadd_kernel(
    float* __restrict__ z,              // [NN, C_in]
    const float* __restrict__ p_out,    // [NN, C_in]
    const float* __restrict__ in_all,   // [NN, 4*C_hid + C_in]
    const float* __restrict__ bin,      // [4*C_hid + C_in] or nullptr
    const float* __restrict__ bout,     // [C_in] or nullptr
    size_t NN, int C_in, int C_hid) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = NN * static_cast<size_t>(C_in);
    if (idx >= total) return;
    int c = static_cast<int>(idx % C_in);
    size_t ij = idx / C_in;
    int g_off = 4 * C_hid + c;
    float g_val = in_all[ij * static_cast<size_t>(4 * C_hid + C_in) + g_off] + (bin ? bin[g_off] : 0.0f);
    float sig = 1.0f / (1.0f + expf(-g_val));
    float po = p_out[idx] + (bout ? bout[c] : 0.0f);
    z[idx] += po * sig;
}

template <typename LowT>
inline void launch_fused_trimul_typed(
    rocblas_handle handle, hipStream_t stream,
    float* d_z, const float* d_mask,
    const float* norm_in_w, const float* norm_in_b,
    const float* norm_out_w, const float* norm_out_b,
    const LowT* d_win, const LowT* d_wout,
    const float* d_bin, const float* d_bout,
    int N, int C_in, int C_hid, bool outgoing, float alpha, float ln_eps,
    DeviceArena& scratch) {
    if (N <= 0) return;
    ArenaScope scope(scratch);
    const size_t NN = static_cast<size_t>(N) * N;
    const int NN_i = static_cast<int>(NN);
    const int row_w = 4 * C_hid + C_in;

    LowT* z_low = scratch.alloc<LowT>(NN * static_cast<size_t>(C_in));
    float* in_all = scratch.alloc<float>(NN * static_cast<size_t>(row_w));
    LowT* A_cnn = scratch.alloc<LowT>(static_cast<size_t>(C_hid) * NN);
    LowT* B_cnn = scratch.alloc<LowT>(static_cast<size_t>(C_hid) * NN);
    float* C_cnn = scratch.alloc<float>(static_cast<size_t>(C_hid) * NN);

    const int ln_in_threads = (C_in <= 64) ? 64 : ((C_in <= 128) ? 128 : 256);
    layernorm_f32_to_low_tm_kernel<LowT><<<NN_i, ln_in_threads, 0, stream>>>(
        d_z, norm_in_w, norm_in_b, z_low, NN, C_in, ln_eps);

    if constexpr (std::is_same_v<LowT, __half>) {
        gemm_fp16_nn_t_f32out(handle, NN_i, row_w, C_in, z_low, d_win, in_all, 1.0f, 0.0f);
    } else {
        gemm_bf16_nn_t_f32out(handle, NN_i, row_w, C_in, z_low, d_win, in_all, 1.0f, 0.0f);
    }

    size_t tot_h = NN * static_cast<size_t>(C_hid);
    trimul_merged_gate_split_kernel<LowT><<<(tot_h + 255) / 256, 256, 0, stream>>>(
        in_all, d_bin, d_mask, A_cnn, B_cnn, NN, C_in, C_hid);

    const int64_t stride = static_cast<int64_t>(NN);
    if constexpr (std::is_same_v<LowT, __half>) {
        gemm_fp16_strided_batched_f32out(
            handle, /*transA=*/!outgoing, /*transB=*/outgoing,
            N, N, N,
            A_cnn, N, stride,
            B_cnn, N, stride,
            C_cnn, N, stride,
            C_hid, alpha, 0.0f);
    } else {
        gemm_bf16_strided_batched_f32out(
            handle, /*transA=*/!outgoing, /*transB=*/outgoing,
            N, N, N,
            A_cnn, N, stride,
            B_cnn, N, stride,
            C_cnn, N, stride,
            C_hid, alpha, 0.0f);
    }

    LowT* c_ln = A_cnn;  // reuse A_cnn buffer ([C_hid * NN] elements)
    float* p_out = scratch.alloc<float>(NN * static_cast<size_t>(C_in));
    const int ln_out_threads = (C_hid <= 64) ? 64 : ((C_hid <= 128) ? 128 : 256);
    transpose_cnn_ln_to_low_kernel<LowT><<<NN_i, ln_out_threads, 0, stream>>>(
        C_cnn, norm_out_w, norm_out_b, c_ln, NN, C_hid, ln_eps);

    if constexpr (std::is_same_v<LowT, __half>) {
        gemm_fp16_nn_t_f32out(handle, NN_i, C_in, C_hid, c_ln, d_wout, p_out, 1.0f, 0.0f);
    } else {
        gemm_bf16_nn_t_f32out(handle, NN_i, C_in, C_hid, c_ln, d_wout, p_out, 1.0f, 0.0f);
    }

    size_t tot_in = NN * static_cast<size_t>(C_in);
    trimul_out_gate_resadd_kernel<<<(tot_in + 255) / 256, 256, 0, stream>>>(
        d_z, p_out, in_all, d_bin, d_bout, NN, C_in, C_hid);
}

}  // namespace tm_detail

class FusedTriMulCache {
public:
    FusedTriMulCache() = default;
    ~FusedTriMulCache() { clear(); }
    FusedTriMulCache(const FusedTriMulCache&) = delete;
    FusedTriMulCache& operator=(const FusedTriMulCache&) = delete;

    void clear() {
        for (void* p : allocs_) {
            if (p) (void)hipFree(p);
        }
        allocs_.clear();
        by_key_.clear();
    }

    bool empty() const { return by_key_.empty(); }

    const FusedTriMulPacked* find(const void* key) const {
        auto it = by_key_.find(key);
        return (it != by_key_.end()) ? &it->second : nullptr;
    }

    void add_boltzgen(const float* p_in_w, const float* g_in_w,
                      const float* g_out_w, const float* p_out_w,
                      int C, hipStream_t stream) {
        if (C <= 0) return;
        if (by_key_.count(p_in_w)) return;
        size_t n_in = static_cast<size_t>(5) * C * C;
        size_t n_out = static_cast<size_t>(C) * C;
        size_t tot = n_in + n_out;
        FusedTriMulPacked pw;
        pw.C_in = C;
        pw.C_hid = C;
        pw.has_bias = false;
        pw.use_fp16 = rocm_prefer_fp16_fast();
        if (pw.use_fp16) {
            __half* slab = nullptr;
            HIP_CHECK(hipMalloc(&slab, tot * sizeof(__half)));
            allocs_.push_back(slab);
            pw.d_win_f16 = slab;
            pw.d_wout_f16 = slab + n_in;
            tm_detail::pack_trimul_boltzgen_low_kernel<__half><<<(tot + 255) / 256, 256, 0, stream>>>(
                p_in_w, g_in_w, g_out_w, p_out_w, pw.d_win_f16, pw.d_wout_f16, C);
        } else {
            __hip_bfloat16* slab = nullptr;
            HIP_CHECK(hipMalloc(&slab, tot * sizeof(__hip_bfloat16)));
            allocs_.push_back(slab);
            pw.d_win_bf16 = slab;
            pw.d_wout_bf16 = slab + n_in;
            tm_detail::pack_trimul_boltzgen_low_kernel<__hip_bfloat16><<<(tot + 255) / 256, 256, 0, stream>>>(
                p_in_w, g_in_w, g_out_w, p_out_w, pw.d_win_bf16, pw.d_wout_bf16, C);
        }
        by_key_[p_in_w] = pw;
    }

    void add_rf(const float* left_p_w, const float* right_p_w,
                const float* left_g_w, const float* right_g_w,
                const float* g_out_w, const float* p_out_w,
                const float* left_p_b, const float* right_p_b,
                const float* left_g_b, const float* right_g_b,
                const float* g_out_b, const float* p_out_b,
                int C_in, int C_hid, hipStream_t stream) {
        if (C_in <= 0 || C_hid <= 0) return;
        if (by_key_.count(left_p_w)) return;
        size_t n_in = static_cast<size_t>(4 * C_hid + C_in) * C_in;
        size_t n_out = static_cast<size_t>(C_in) * C_hid;
        size_t tot = n_in + n_out;
        float* bslab = nullptr;
        HIP_CHECK(hipMalloc(&bslab, static_cast<size_t>(4 * C_hid + C_in) * sizeof(float)));
        allocs_.push_back(bslab);

        FusedTriMulPacked pw;
        pw.C_in = C_in;
        pw.C_hid = C_hid;
        pw.has_bias = true;
        pw.use_fp16 = rocm_prefer_fp16_fast();
        pw.d_bin = bslab;
        pw.d_bout = p_out_b;
        if (pw.use_fp16) {
            __half* slab = nullptr;
            HIP_CHECK(hipMalloc(&slab, tot * sizeof(__half)));
            allocs_.push_back(slab);
            pw.d_win_f16 = slab;
            pw.d_wout_f16 = slab + n_in;
            tm_detail::pack_trimul_rf_low_kernel<__half><<<(tot + 255) / 256, 256, 0, stream>>>(
                left_p_w, right_p_w, left_g_w, right_g_w, g_out_w, p_out_w,
                left_p_b, right_p_b, left_g_b, right_g_b, g_out_b,
                pw.d_win_f16, pw.d_wout_f16, pw.d_bin, C_in, C_hid);
        } else {
            __hip_bfloat16* slab = nullptr;
            HIP_CHECK(hipMalloc(&slab, tot * sizeof(__hip_bfloat16)));
            allocs_.push_back(slab);
            pw.d_win_bf16 = slab;
            pw.d_wout_bf16 = slab + n_in;
            tm_detail::pack_trimul_rf_low_kernel<__hip_bfloat16><<<(tot + 255) / 256, 256, 0, stream>>>(
                left_p_w, right_p_w, left_g_w, right_g_w, g_out_w, p_out_w,
                left_p_b, right_p_b, left_g_b, right_g_b, g_out_b,
                pw.d_win_bf16, pw.d_wout_bf16, pw.d_bin, C_in, C_hid);
        }
        by_key_[left_p_w] = pw;
    }

private:
    std::vector<void*> allocs_;
    std::unordered_map<const void*, FusedTriMulPacked> by_key_;
};

inline void launch_fused_trimul_resadd(
    rocblas_handle handle, hipStream_t stream,
    float* d_z, const float* d_mask,
    const float* norm_in_w, const float* norm_in_b,
    const float* norm_out_w, const float* norm_out_b,
    const FusedTriMulPacked& pw,
    int N, bool outgoing, float alpha, float ln_eps,
    DeviceArena& scratch) {
    if (pw.use_fp16) {
        tm_detail::launch_fused_trimul_typed<__half>(
            handle, stream, d_z, d_mask, norm_in_w, norm_in_b, norm_out_w, norm_out_b,
            pw.d_win_f16, pw.d_wout_f16, pw.d_bin, pw.d_bout,
            N, pw.C_in, pw.C_hid, outgoing, alpha, ln_eps, scratch);
    } else {
        tm_detail::launch_fused_trimul_typed<__hip_bfloat16>(
            handle, stream, d_z, d_mask, norm_in_w, norm_in_b, norm_out_w, norm_out_b,
            pw.d_win_bf16, pw.d_wout_bf16, pw.d_bin, pw.d_bout,
            N, pw.C_in, pw.C_hid, outgoing, alpha, ln_eps, scratch);
    }
}

}  // namespace vprot
