#pragma once

#include "cuda_utils.cuh"
#include "genie3_types.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cmath>
#include <cstdint>
#include <stdexcept>

#ifndef CUSOLVER_CHECK
#define CUSOLVER_CHECK(expr)                                                           \
    do {                                                                               \
        cusolverStatus_t _st = (expr);                                                 \
        if (_st != CUSOLVER_STATUS_SUCCESS) {                                          \
            throw std::runtime_error(std::string("cuSOLVER error ") +                  \
                                     std::to_string(static_cast<int>(_st)) + " at " +  \
                                     __FILE__ + ":" + std::to_string(__LINE__));       \
        }                                                                              \
    } while (0)
#endif

namespace vprot {
namespace genie3 {

// ============================================================================
// Philox4x32-10 Deterministic GPU RNG + Box-Muller Normal
// ============================================================================

__device__ __forceinline__ uint4 philox4x32_10(uint4 ctr, uint2 key) {
    constexpr uint32_t M0 = 0xD2511F53u;
    constexpr uint32_t M1 = 0xCD9E8D57u;
    constexpr uint32_t W0 = 0x9E3779B9u;
    constexpr uint32_t W1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint32_t hi0 = __umulhi(M0, ctr.x);
        uint32_t lo0 = M0 * ctr.x;
        uint32_t hi1 = __umulhi(M1, ctr.z);
        uint32_t lo1 = M1 * ctr.z;
        ctr = make_uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
        key.x += W0;
        key.y += W1;
    }
    return ctr;
}

__global__ inline void fill_randn_philox_kernel(
    float* __restrict__ out, size_t n, uint64_t seed, uint64_t subseq) {
    size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t base = idx4 * 4;
    if (base >= n) return;

    uint2 key = make_uint2(static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
    uint4 ctr = make_uint4(
        static_cast<uint32_t>(idx4), static_cast<uint32_t>(idx4 >> 32),
        static_cast<uint32_t>(subseq), static_cast<uint32_t>(subseq >> 32));
    uint4 r = philox4x32_10(ctr, key);

    // Map uint32 -> (0, 1] uniform float
    constexpr float kScale = 1.0f / 4294967296.0f;
    float u0 = fmaxf((static_cast<float>(r.x) + 0.5f) * kScale, 1e-7f);
    float u1 = (static_cast<float>(r.y) + 0.5f) * kScale;
    float u2 = fmaxf((static_cast<float>(r.z) + 0.5f) * kScale, 1e-7f);
    float u3 = (static_cast<float>(r.w) + 0.5f) * kScale;

    constexpr float kTwoPi = 6.28318530717958647692f;
    float r0 = sqrtf(-2.0f * logf(u0));
    float s0, c0;
    sincosf(kTwoPi * u1, &s0, &c0);
    float r1 = sqrtf(-2.0f * logf(u2));
    float s1, c1;
    sincosf(kTwoPi * u3, &s1, &c1);

    if (base + 0 < n) out[base + 0] = r0 * c0;
    if (base + 1 < n) out[base + 1] = r0 * s0;
    if (base + 2 < n) out[base + 2] = r1 * c1;
    if (base + 3 < n) out[base + 3] = r1 * s1;
}

inline void launch_fill_randn(float* dst, size_t n, uint64_t seed, uint64_t subseq, cudaStream_t stream) {
    if (n == 0) return;
    size_t n4 = (n + 3) / 4;
    fill_randn_philox_kernel<<<(n4 + 255) / 256, 256, 0, stream>>>(dst, n, seed, subseq);
}

// ============================================================================
// Frenet-Serret Rigid Frame Construction (geo_utils.py:_compute_frenet_frames)
// ============================================================================

__device__ __forceinline__ void normalize3_eps(float x, float y, float z, float& ox, float& oy, float& oz) {
    float n = sqrtf(x * x + y * y + z * z);
    float d = fmaxf(n, 1e-12f);
    ox = x / d;
    oy = y / d;
    oz = z / d;
}

// Computes rigid frames [B, N, 12] = [R_00..R_22 (row-major), tx, ty, tz]
// Exact match to geo_utils.py:_compute_frenet_rotations (legacy=False)
__global__ inline void frenet_frames_kernel(
    const float* __restrict__ coords,      // [B, N, 3]
    const int32_t* __restrict__ c_idx,     // [N] (or nullptr -> identity i)
    const int32_t* __restrict__ l_idx,     // [N]
    const int32_t* __restrict__ r_idx,     // [N]
    const int32_t* __restrict__ tok_mask,  // [N]
    const int32_t* __restrict__ trn_mask,  // [N]
    const int32_t* __restrict__ rot_mask,  // [N]
    float* __restrict__ frames_out,        // [B, N, 12]
    int B, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    int b = idx / N;
    int i = idx - b * N;

    const float* x = coords + static_cast<size_t>(b) * N * 3;
    float* fo = frames_out + static_cast<size_t>(idx) * 12;

    float tm = (trn_mask[i] != 0) ? 1.0f : 0.0f;
    fo[9]  = x[i * 3 + 0] * tm;
    fo[10] = x[i * 3 + 1] * tm;
    fo[11] = x[i * 3 + 2] * tm;

    if (tok_mask[i] == 0 || rot_mask[i] == 0) {
        #pragma unroll
        for (int k = 0; k < 9; ++k) fo[k] = 0.0f;
        return;
    }

    int ci = c_idx ? c_idx[i] : i;
    int li = l_idx[i];
    int ri = r_idx[i];
    // Python negative indexing fallback if ever -1 (masked out when rot_mask==0)
    if (ci < 0) ci += N;
    if (li < 0) li += N;
    if (ri < 0) ri += N;

    float clx = x[ci * 3 + 0] - x[li * 3 + 0];
    float cly = x[ci * 3 + 1] - x[li * 3 + 1];
    float clz = x[ci * 3 + 2] - x[li * 3 + 2];

    float crx = x[ci * 3 + 0] - x[ri * 3 + 0];
    float cry = x[ci * 3 + 1] - x[ri * 3 + 1];
    float crz = x[ci * 3 + 2] - x[ri * 3 + 2];

    float tx, ty, tz;
    normalize3_eps(clx, cly, clz, tx, ty, tz);

    // cross(cl, cr)
    float bx_raw = cly * crz - clz * cry;
    float by_raw = clz * crx - clx * crz;
    float bz_raw = clx * cry - cly * crx;
    float bx, by, bz;
    normalize3_eps(bx_raw, by_raw, bz_raw, bx, by, bz);

    // cross(T, B)
    float nx_raw = ty * bz - tz * by;
    float ny_raw = tz * bx - tx * bz;
    float nz_raw = tx * by - ty * bx;
    float nx, ny, nz;
    normalize3_eps(nx_raw, ny_raw, nz_raw, nx, ny, nz);

    // Columns [T, B, N] -> row-major 3x3
    fo[0] = tx; fo[1] = bx; fo[2] = nx;
    fo[3] = ty; fo[4] = by; fo[5] = ny;
    fo[6] = tz; fo[7] = bz; fo[8] = nz;
}

// ============================================================================
// Pairwise Orientation -> Bar-Itzhack 4x4 Symmetric K -> cuSOLVER eigh -> Quat
// Matches pair/v1.py:_encode_orientations (r[b,i,j] = R_j^T @ R_i) & affine_utils.py:rot_to_quat
// ============================================================================

__global__ inline void build_bar_itzhack_k_kernel(
    const float* __restrict__ frames, // [B, N, 12]
    float* __restrict__ K_out,        // [B * N * N, 16] symmetric 4x4 (col-major == row-major)
    int B, int N) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t NN = static_cast<size_t>(N) * N;
    if (idx >= static_cast<size_t>(B) * NN) return;
    int b = static_cast<int>(idx / NN);
    size_t rem = idx - static_cast<size_t>(b) * NN;
    int i = static_cast<int>(rem / N);
    int j = static_cast<int>(rem - static_cast<size_t>(i) * N);

    const float* Ri = frames + (static_cast<size_t>(b) * N + i) * 12;
    const float* Rj = frames + (static_cast<size_t>(b) * N + j) * 12;

    // r = R_j^T @ R_i: r[a, c] = sum_m Rj[m, a] * Ri[m, c]
    float xx = Rj[0] * Ri[0] + Rj[3] * Ri[3] + Rj[6] * Ri[6];
    float xy = Rj[0] * Ri[1] + Rj[3] * Ri[4] + Rj[6] * Ri[7];
    float xz = Rj[0] * Ri[2] + Rj[3] * Ri[5] + Rj[6] * Ri[8];

    float yx = Rj[1] * Ri[0] + Rj[4] * Ri[3] + Rj[7] * Ri[6];
    float yy = Rj[1] * Ri[1] + Rj[4] * Ri[4] + Rj[7] * Ri[7];
    float yz = Rj[1] * Ri[2] + Rj[4] * Ri[5] + Rj[7] * Ri[8];

    float zx = Rj[2] * Ri[0] + Rj[5] * Ri[3] + Rj[8] * Ri[6];
    float zy = Rj[2] * Ri[1] + Rj[5] * Ri[4] + Rj[8] * Ri[7];
    float zz = Rj[2] * Ri[2] + Rj[5] * Ri[5] + Rj[8] * Ri[8];

    constexpr float kThird = 1.0f / 3.0f;
    float k00 = kThird * (xx + yy + zz);
    float k01 = kThird * (zy - yz);
    float k02 = kThird * (xz - zx);
    float k03 = kThird * (yx - xy);
    float k11 = kThird * (xx - yy - zz);
    float k12 = kThird * (xy + yx);
    float k13 = kThird * (xz + zx);
    float k22 = kThird * (yy - xx - zz);
    float k23 = kThird * (yz + zy);
    float k33 = kThird * (zz - xx - yy);

    float* dst = K_out + idx * 16;
    dst[0]  = k00; dst[1]  = k01; dst[2]  = k02; dst[3]  = k03;
    dst[4]  = k01; dst[5]  = k11; dst[6]  = k12; dst[7]  = k13;
    dst[8]  = k02; dst[9]  = k12; dst[10] = k22; dst[11] = k23;
    dst[12] = k03; dst[13] = k13; dst[14] = k23; dst[15] = k33;
}

__global__ inline void extract_quat_col3_kernel(
    const float* __restrict__ K_evec, // [M, 16] col-major eigenvectors from cuSOLVER
    float* __restrict__ q_out,        // [M, 4]
    size_t M) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= M) return;
    const float* v = K_evec + idx * 16 + 12; // 4th column (largest eigenvalue)
    float* o = q_out + idx * 4;
    o[0] = v[0];
    o[1] = v[1];
    o[2] = v[2];
    o[3] = v[3];
}

// ============================================================================
// Single Feature Assembly (model/embedder/single/v1.py + utils/encode_utils.py)
// ============================================================================

__device__ __forceinline__ float sinusoidal_elem(int v, int max_n, int D, int d) {
    // Exact match to encode_utils.py:
    // k = d + 1; even d -> cos(v * pi / N^(2*d/D)); odd d -> sin(v * pi / N^(2*(d+1)/D))
    constexpr double kPi = 3.14159265358979323846;
    if ((d & 1) == 0) {
        double div = pow(static_cast<double>(max_n), (2.0 * d) / static_cast<double>(D));
        return static_cast<float>(cos(static_cast<double>(v) * kPi / div));
    } else {
        double div = pow(static_cast<double>(max_n), (2.0 * (d + 1)) / static_cast<double>(D));
        return static_cast<float>(sin(static_cast<double>(v) * kPi / div));
    }
}

// Builds [B, N, 1158] input matrix for V1SingleFeatureNet.linear
__global__ inline void build_single_features_kernel(
    const int32_t* __restrict__ token_index,
    const int32_t* __restrict__ residue_index,
    const int32_t* __restrict__ asym_id,
    const int32_t* __restrict__ gt_restype_idx,
    const int32_t* __restrict__ atom_type_idx,
    const int32_t* __restrict__ atom_symbol_idx,
    const int32_t* __restrict__ is_atomized,
    const int32_t* __restrict__ token_mask,
    const int32_t* __restrict__ token_struct_mask,
    const int32_t* __restrict__ token_struct_frame_mask,
    const int32_t* __restrict__ cond_group,
    const int32_t* __restrict__ cond_seq_mask,
    const int32_t* __restrict__ cond_struct_mask,
    const int32_t* __restrict__ cond_struct_frame_mask,
    const int32_t* __restrict__ cond_interface_mask,
    const int32_t* __restrict__ d_t_int, // [1] device integer timestep (1..1000)
    float* __restrict__ out,             // [B, N, 1158]
    int B, int N, int max_n_res, int max_n_chain, int n_timestep) {
    int row = blockIdx.x; // 0 .. B*N - 1
    if (row >= B * N) return;
    int i = row % N;
    int t_val = d_t_int[0];
    float* dst = out + static_cast<size_t>(row) * 1158;

    int tid = threadIdx.x;
    for (int c = tid; c < 1158; c += blockDim.x) {
        float v = 0.0f;
        if (c < 256) {
            v = sinusoidal_elem(token_index[i], max_n_res, 256, c);
        } else if (c < 512) {
            v = sinusoidal_elem(residue_index[i], max_n_res, 256, c - 256);
        } else if (c < 576) {
            v = sinusoidal_elem(asym_id[i], max_n_chain, 64, c - 512);
        } else if (c < 1088) {
            v = sinusoidal_elem(t_val, n_timestep, 512, c - 576);
        } else if (c < 1108) {
            int r = c - 1088;
            if (cond_seq_mask[i] != 0 && gt_restype_idx[i] == r) v = 1.0f;
        } else if (c < 1145) {
            int a = c - 1108;
            if (atom_type_idx[i] == a) v = 1.0f;
        } else if (c < 1149) {
            int s = c - 1145;
            if (atom_symbol_idx[i] == s) v = 1.0f;
        } else {
            switch (c - 1149) {
                case 0: v = static_cast<float>(is_atomized[i]); break;
                case 1: v = static_cast<float>(token_mask[i]); break;
                case 2: v = static_cast<float>(token_struct_mask[i]); break;
                case 3: v = static_cast<float>(token_struct_frame_mask[i]); break;
                case 4: v = (cond_group[i] > 0) ? 1.0f : 0.0f; break;
                case 5: v = static_cast<float>(cond_seq_mask[i]); break;
                case 6: v = static_cast<float>(cond_struct_mask[i]); break;
                case 7: v = static_cast<float>(cond_struct_frame_mask[i]); break;
                case 8: v = static_cast<float>(cond_interface_mask[i]); break;
            }
        }
        dst[c] = v;
    }
}

// ============================================================================
// Pair Feature Precomputation (Relpos + Conditional Template) & Noisy Assembly
// ============================================================================

__device__ __forceinline__ int dist_to_bin65(float dx, float dy, float dz) {
    float d = sqrtf(1e-10f + dx * dx + dy * dy + dz * dz);
    if (d <= 0.0f) return 0;
    if (d >= 32.0f) return 64;
    int b0 = static_cast<int>(d * 2.0f);
    if (b0 > 63) b0 = 63;
    float e0 = fabsf(d - 0.5f * static_cast<float>(b0));
    float e1 = fabsf(d - 0.5f * static_cast<float>(b0 + 1));
    return (e1 < e0) ? (b0 + 1) : b0;
}

// Precomputes step-invariant z_static [N, N, 128] = relpos(i,j) + cond_template(i,j)
// One block (128 threads) per pair (i, j)
__global__ inline void precompute_pair_static_kernel(
    const int32_t* __restrict__ asym_id,
    const int32_t* __restrict__ sym_id,
    const int32_t* __restrict__ entity_id,
    const int32_t* __restrict__ token_index,
    const int32_t* __restrict__ residue_index,
    const int32_t* __restrict__ cond_group,
    const int32_t* __restrict__ cond_struct_mask,
    const int32_t* __restrict__ cond_struct_frame_mask,
    const float* __restrict__ cond_frames,    // [N, 12]
    const float* __restrict__ cond_quats,     // [N * N, 4]
    const float* __restrict__ W_relpos,       // [128, 139]
    const float* __restrict__ W_cond_tmpl,    // [128, 71]
    float* __restrict__ z_static,             // [N * N, 128]
    int N) {
    size_t pair_idx = static_cast<size_t>(blockIdx.x);
    if (pair_idx >= static_cast<size_t>(N) * N) return;
    int i = static_cast<int>(pair_idx / N);
    int j = static_cast<int>(pair_idx - static_cast<size_t>(i) * N);
    int c = threadIdx.x; // 0..127

    // RelposEmbedder (max_rel_idx=32 -> 66 bins, max_rel_chain=2 -> 6 bins; total 139)
    bool same_chain = (asym_id[i] == asym_id[j]);
    bool same_res = (residue_index[i] == residue_index[j]);
    bool same_ent = (entity_id[i] == entity_id[j]);

    int rp_bin = 65;
    if (same_chain) {
        int off = residue_index[i] - residue_index[j] + 32;
        rp_bin = max(0, min(64, off));
    }
    int rt_bin = 65;
    if (same_chain && same_res) {
        int off = token_index[i] - token_index[j] + 32;
        rt_bin = max(0, min(64, off));
    }
    int rc_bin = 5;
    if (!same_chain) {
        int off = sym_id[i] - sym_id[j] + 2;
        rc_bin = max(0, min(4, off));
    }

    const float* wr = W_relpos + static_cast<size_t>(c) * 139;
    float acc = wr[rp_bin] + wr[66 + rt_bin] + (same_ent ? wr[132] : 0.0f) + wr[133 + rc_bin];

    // Conditional template
    int cg_i = cond_group[i];
    bool cpair = (cg_i > 0) && (cg_i == cond_group[j]) &&
                 (cond_struct_mask[i] != 0) && (cond_struct_mask[j] != 0);
    if (cpair) {
        const float* ti = cond_frames + i * 12 + 9;
        const float* tj = cond_frames + j * 12 + 9;
        int dbin = dist_to_bin65(ti[0] - tj[0], ti[1] - tj[1], ti[2] - tj[2]);
        bool cfpair = (cond_struct_frame_mask[i] != 0) && (cond_struct_frame_mask[j] != 0);
        const float* wc = W_cond_tmpl + static_cast<size_t>(c) * 71;
        float tc = wc[dbin] + wc[69]; // cond_struct_group_pair_mask == 1
        if (cfpair) {
            const float* q = cond_quats + pair_idx * 4;
            tc += wc[65] * q[0] + wc[66] * q[1] + wc[67] * q[2] + wc[68] * q[3] + wc[70];
        }
        acc += tc;
    }

    z_static[pair_idx * 128 + c] = acc;
}

// Assembles full padded zij_g [B, N_g, N_g, 128] (with G=10 leading zero global rows/cols)
// One block (128 threads) per (b, gi, gj) in [B, N_g, N_g]
__global__ inline void assemble_noisy_pair_padded_kernel(
    const float* __restrict__ zi,            // [B, N, 128]
    const float* __restrict__ zj,            // [B, N, 128]
    const float* __restrict__ z_static,      // [N, N, 128]
    const float* __restrict__ noisy_frames,  // [B, N, 12]
    const float* __restrict__ noisy_quats,   // [B, N, N, 4]
    const float* __restrict__ W_tmpl,        // [128, 73]
    const int32_t* __restrict__ token_mask,
    const int32_t* __restrict__ token_struct_mask,
    const int32_t* __restrict__ token_struct_frame_mask,
    const int32_t* __restrict__ cond_group,
    const int32_t* __restrict__ cond_struct_mask,
    const int32_t* __restrict__ cond_struct_frame_mask,
    float* __restrict__ zij_g_out,           // [B, N_g, N_g, 128]
    int B, int N, int G) {
    int N_g = N + G;
    size_t out_pair = static_cast<size_t>(blockIdx.x);
    size_t Ng2 = static_cast<size_t>(N_g) * N_g;
    if (out_pair >= static_cast<size_t>(B) * Ng2) return;
    int b = static_cast<int>(out_pair / Ng2);
    size_t rem = out_pair - static_cast<size_t>(b) * Ng2;
    int gi = static_cast<int>(rem / N_g);
    int gj = static_cast<int>(rem - static_cast<size_t>(gi) * N_g);
    int c = threadIdx.x; // 0..127

    if (gi < G || gj < G) {
        zij_g_out[out_pair * 128 + c] = 0.0f;
        return;
    }
    int i = gi - G;
    int j = gj - G;
    if (token_mask[i] == 0 || token_mask[j] == 0) {
        zij_g_out[out_pair * 128 + c] = 0.0f;
        return;
    }

    size_t ij = static_cast<size_t>(i) * N + j;
    float acc = zi[(static_cast<size_t>(b) * N + i) * 128 + c]
              + zj[(static_cast<size_t>(b) * N + j) * 128 + c]
              + z_static[ij * 128 + c];

    bool tsp = (token_struct_mask[i] != 0) && (token_struct_mask[j] != 0);
    if (tsp) {
        const float* ti = noisy_frames + (static_cast<size_t>(b) * N + i) * 12 + 9;
        const float* tj = noisy_frames + (static_cast<size_t>(b) * N + j) * 12 + 9;
        int dbin = dist_to_bin65(ti[0] - tj[0], ti[1] - tj[1], ti[2] - tj[2]);

        bool tsfp = (token_struct_frame_mask[i] != 0) && (token_struct_frame_mask[j] != 0);
        int cg_i = cond_group[i];
        bool csgp = (cg_i > 0) && (cg_i == cond_group[j]) &&
                    (cond_struct_mask[i] != 0) && (cond_struct_mask[j] != 0);
        bool csgfp = csgp && (cond_struct_frame_mask[i] != 0) && (cond_struct_frame_mask[j] != 0);

        const float* wt = W_tmpl + static_cast<size_t>(c) * 73;
        float tv = wt[dbin] + wt[69]; // token_struct_pair_mask == 1
        if (tsfp) {
            const float* q = noisy_quats + ((static_cast<size_t>(b) * N + i) * N + j) * 4;
            tv += wt[65] * q[0] + wt[66] * q[1] + wt[67] * q[2] + wt[68] * q[3] + wt[70];
        }
        if (csgp)  tv += wt[71];
        if (csgfp) tv += wt[72];
        acc += tv;
    }

    zij_g_out[out_pair * 128 + c] = acc;
}

// ============================================================================
// DDIM / DDPM Reverse Step Kernels
// ============================================================================

__global__ inline void ddim_step_kernel(
    const float* __restrict__ xs,          // [B, N, 3]
    const float* __restrict__ pred_xl,     // [B, N, 3] (fi.trans from denoiser)
    const float* __restrict__ noise,       // [B, N, 3] or nullptr
    const int32_t* __restrict__ atom_mask, // [N]
    float* __restrict__ xt_out,            // [B, N, 3]
    int B, int N,
    float sqrt_ac_s, float sqrt_1m_ac_s,
    float sqrt_ac_t, float dir_coeff, float noise_coeff,
    bool is_final) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * N * 3;
    if (idx >= total) return;
    int tok = static_cast<int>((idx / 3) % N);
    float m = (atom_mask[tok] != 0) ? 1.0f : 0.0f;

    float x = xs[idx];
    float zs = x - pred_xl[idx];
    float x0 = ((x - sqrt_1m_ac_s * zs) / sqrt_ac_s) * m;

    if (is_final) {
        xt_out[idx] = x0;
    } else {
        float eps = (noise && noise_coeff != 0.0f) ? noise[idx] : 0.0f;
        xt_out[idx] = sqrt_ac_t * x0 + dir_coeff * zs + noise_coeff * eps;
    }
}

__global__ inline void ddpm_step_kernel(
    const float* __restrict__ xs,          // [B, N, 3]
    const float* __restrict__ pred_xl,     // [B, N, 3]
    const float* __restrict__ noise,       // [B, N, 3] or nullptr
    const int32_t* __restrict__ atom_mask, // [N]
    float* __restrict__ xt_out,            // [B, N, 3]
    int B, int N,
    float inv_sqrt_alpha_s, float w_z, float noise_coeff,
    bool is_final) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * N * 3;
    if (idx >= total) return;
    int tok = static_cast<int>((idx / 3) % N);
    float m = (atom_mask[tok] != 0) ? 1.0f : 0.0f;

    float x = xs[idx];
    float zs = x - pred_xl[idx];
    float mean = inv_sqrt_alpha_s * (x - w_z * zs) * m;
    if (is_final) {
        xt_out[idx] = mean;
    } else {
        float eps = (noise && noise_coeff != 0.0f) ? noise[idx] : 0.0f;
        xt_out[idx] = (mean + noise_coeff * eps) * m;
    }
}

__global__ inline void add_noise_t1_kernel(
    const float* __restrict__ x0,
    const float* __restrict__ noise,
    const int32_t* __restrict__ atom_mask,
    float* __restrict__ x_out,
    int B, int N, float sqrt_ac1, float sqrt_1m_ac1) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * N * 3;
    if (idx >= total) return;
    int tok = static_cast<int>((idx / 3) % N);
    float m = (atom_mask[tok] != 0) ? 1.0f : 0.0f;
    x_out[idx] = (sqrt_ac1 * x0[idx] + sqrt_1m_ac1 * noise[idx]) * m;
}

} // namespace genie3
} // namespace vprot
