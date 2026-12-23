// Native AMD ROCm / HIP Zero-DGL SE(3)-Transformer for RFantibody & RFdiffusion.
// Wavefront-size-agnostic (CDNA wave64 & RDNA wave32), zero warpSize == 32 assumptions.

#include "se3.cuh"
#include "rf2_ops.cuh"
#include "wave_ops.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace vprot {
namespace rfantibody {

namespace {

constexpr int kSe3MidTile = 32;

__global__ void compute_se3_basis_deg1_kernel(
    const float* __restrict__ rel_pos,
    int E,
    float* __restrict__ basis_in0,
    float* __restrict__ basis_in1,
    float* __restrict__ basis_out0,
    float* __restrict__ basis_out1) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;

    double x = static_cast<double>(rel_pos[e * 3 + 0]);
    double y = static_cast<double>(rel_pos[e * 3 + 1]);
    double z = static_cast<double>(rel_pos[e * 3 + 2]);
    double r = sqrt(x * x + y * y + z * z);
    double inv_r = (r > 0.0) ? (1.0 / r) : 0.0;
    double nx = x * inv_r;
    double ny = y * inv_r;
    double nz = z * inv_r;

    constexpr double kY0 = 0.28209479177387814;
    constexpr double kY1 = 0.4886025119029199;
    constexpr double kY2_off = 1.0925484305920792;
    constexpr double kY2_2 = 0.31539156525252005;
    constexpr double kY2_4 = 0.5462742152960396;

    constexpr double kInvSqrt3 = 0.57735026918962576;
    constexpr double kInvSqrt6 = 0.40824829046386302;
    constexpr double kC2a = 0.18257418583505541;
    constexpr double kC2b = 0.31622776601683794;
    constexpr double kC2c = 0.36514837167011088;

    double y1[3] = {kY1 * nx, kY1 * ny, kY1 * nz};
    double y2[5] = {
        kY2_off * nx * nz,
        kY2_off * nx * ny,
        kY2_2 * (2.0 * ny * ny - nx * nx - nz * nz),
        kY2_off * ny * nz,
        kY2_4 * (nz * nz - nx * nx),
    };

    float b00 = static_cast<float>(kY0);
    float b01[3] = {
        static_cast<float>(y1[0] * kInvSqrt3),
        static_cast<float>(y1[1] * kInvSqrt3),
        static_cast<float>(y1[2] * kInvSqrt3),
    };

    float b11[3][3][3];
    float d0 = static_cast<float>(kY0 * kInvSqrt3);
    b11[0][0][0] = d0; b11[0][0][1] = 0.0f; b11[0][0][2] = 0.0f;
    b11[1][0][0] = 0.0f; b11[1][0][1] = d0; b11[1][0][2] = 0.0f;
    b11[2][0][0] = 0.0f; b11[2][0][1] = 0.0f; b11[2][0][2] = d0;

    float q1x = static_cast<float>(kInvSqrt6 * y1[0]);
    float q1y = static_cast<float>(kInvSqrt6 * y1[1]);
    float q1z = static_cast<float>(kInvSqrt6 * y1[2]);
    b11[0][1][0] = 0.0f;  b11[0][1][1] =  q1z; b11[0][1][2] = -q1y;
    b11[1][1][0] = -q1z;  b11[1][1][1] = 0.0f; b11[1][1][2] =  q1x;
    b11[2][1][0] =  q1y;  b11[2][1][1] = -q1x; b11[2][1][2] = 0.0f;

    float k00 = static_cast<float>(-kC2a * y2[2] - kC2b * y2[4]);
    float k11 = static_cast<float>(kC2c * y2[2]);
    float k22 = static_cast<float>(-kC2a * y2[2] + kC2b * y2[4]);
    float k01 = static_cast<float>(kC2b * y2[1]);
    float k02 = static_cast<float>(kC2b * y2[0]);
    float k12 = static_cast<float>(kC2b * y2[3]);
    b11[0][2][0] = k00; b11[0][2][1] = k01; b11[0][2][2] = k02;
    b11[1][2][0] = k01; b11[1][2][1] = k11; b11[1][2][2] = k12;
    b11[2][2][0] = k02; b11[2][2][1] = k12; b11[2][2][2] = k22;

    if (basis_in0) {
        float* dst = basis_in0 + static_cast<size_t>(e) * 8;
        dst[0] = b00; dst[1] = 0.0f;   dst[2] = 0.0f;   dst[3] = 0.0f;
        dst[4] = 0.0f; dst[5] = b01[0]; dst[6] = b01[1]; dst[7] = b01[2];
    }

    if (basis_in1) {
        float* dst = basis_in1 + static_cast<size_t>(e) * 48;
        #pragma unroll
        for (int l = 0; l < 3; ++l) {
            float* dl = dst + l * 16;
            dl[0] = b01[l]; dl[1] = 0.0f; dl[2] = 0.0f; dl[3] = 0.0f;
            #pragma unroll
            for (int f = 0; f < 3; ++f) {
                float* df = dl + (f + 1) * 4;
                df[0] = 0.0f;
                df[1] = b11[l][f][0];
                df[2] = b11[l][f][1];
                df[3] = b11[l][f][2];
            }
        }
    }

    if (basis_out0) {
        float* dst = basis_out0 + static_cast<size_t>(e) * 8;
        dst[0] = b00;    dst[1] = 0.0f;
        dst[2] = 0.0f;   dst[3] = b01[0];
        dst[4] = 0.0f;   dst[5] = b01[1];
        dst[6] = 0.0f;   dst[7] = b01[2];
    }

    if (basis_out1) {
        float* dst = basis_out1 + static_cast<size_t>(e) * 48;
        dst[0] = b01[0]; dst[1] = b01[1]; dst[2] = b01[2];
        for (int idx = 3; idx < 12; ++idx) dst[idx] = 0.0f;
        #pragma unroll
        for (int l = 0; l < 3; ++l) {
            float* dl = dst + (l + 1) * 12;
            dl[0] = 0.0f; dl[1] = 0.0f; dl[2] = 0.0f;
            #pragma unroll
            for (int f = 0; f < 3; ++f) {
                dl[(f + 1) * 3 + 0] = b11[l][f][0];
                dl[(f + 1) * 3 + 1] = b11[l][f][1];
                dl[(f + 1) * 3 + 2] = b11[l][f][2];
            }
        }
    }
}

__global__ void compute_se3_basis_deg1_f32_kernel(
    const float* __restrict__ rel_pos,
    int E,
    float* __restrict__ basis_in0,
    float* __restrict__ basis_in1,
    float* __restrict__ basis_out0,
    float* __restrict__ basis_out1) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;

    float x = rel_pos[e * 3 + 0];
    float y = rel_pos[e * 3 + 1];
    float z = rel_pos[e * 3 + 2];
    float r2 = x * x + y * y + z * z;
    float inv_r = (r2 > 0.0f) ? rsqrtf(r2) : 0.0f;
    float nx = x * inv_r;
    float ny = y * inv_r;
    float nz = z * inv_r;

    constexpr float kY0 = 0.28209479177387814f;
    constexpr float kY1 = 0.4886025119029199f;
    constexpr float kY2_off = 1.0925484305920792f;
    constexpr float kY2_2 = 0.31539156525252005f;
    constexpr float kY2_4 = 0.5462742152960396f;

    constexpr float kInvSqrt3 = 0.57735026918962576f;
    constexpr float kInvSqrt6 = 0.40824829046386302f;
    constexpr float kC2a = 0.18257418583505541f;
    constexpr float kC2b = 0.31622776601683794f;
    constexpr float kC2c = 0.36514837167011088f;

    float y1[3] = {kY1 * nx, kY1 * ny, kY1 * nz};
    float y2_0 = kY2_off * nx * nz;
    float y2_1 = kY2_off * nx * ny;
    float y2_2 = kY2_2 * (2.0f * ny * ny - nx * nx - nz * nz);
    float y2_3 = kY2_off * ny * nz;
    float y2_4 = kY2_4 * (nz * nz - nx * nx);

    float b00 = kY0;
    float b01[3] = {y1[0] * kInvSqrt3, y1[1] * kInvSqrt3, y1[2] * kInvSqrt3};

    float b11[3][3][3];
    float d0 = kY0 * kInvSqrt3;
    b11[0][0][0] = d0;   b11[0][0][1] = 0.0f; b11[0][0][2] = 0.0f;
    b11[1][0][0] = 0.0f; b11[1][0][1] = d0;   b11[1][0][2] = 0.0f;
    b11[2][0][0] = 0.0f; b11[2][0][1] = 0.0f; b11[2][0][2] = d0;

    float q1x = kInvSqrt6 * y1[0];
    float q1y = kInvSqrt6 * y1[1];
    float q1z = kInvSqrt6 * y1[2];
    b11[0][1][0] = 0.0f; b11[0][1][1] =  q1z; b11[0][1][2] = -q1y;
    b11[1][1][0] = -q1z; b11[1][1][1] = 0.0f; b11[1][1][2] =  q1x;
    b11[2][1][0] =  q1y; b11[2][1][1] = -q1x; b11[2][1][2] = 0.0f;

    float k00 = -kC2a * y2_2 - kC2b * y2_4;
    float k11 =  kC2c * y2_2;
    float k22 = -kC2a * y2_2 + kC2b * y2_4;
    float k01 =  kC2b * y2_1;
    float k02 =  kC2b * y2_0;
    float k12 =  kC2b * y2_3;
    b11[0][2][0] = k00; b11[0][2][1] = k01; b11[0][2][2] = k02;
    b11[1][2][0] = k01; b11[1][2][1] = k11; b11[1][2][2] = k12;
    b11[2][2][0] = k02; b11[2][2][1] = k12; b11[2][2][2] = k22;

    if (basis_in0) {
        float* dst = basis_in0 + static_cast<size_t>(e) * 8;
        dst[0] = b00;  dst[1] = 0.0f;   dst[2] = 0.0f;   dst[3] = 0.0f;
        dst[4] = 0.0f; dst[5] = b01[0]; dst[6] = b01[1]; dst[7] = b01[2];
    }

    if (basis_in1) {
        float* dst = basis_in1 + static_cast<size_t>(e) * 48;
        #pragma unroll
        for (int l = 0; l < 3; ++l) {
            float* dl = dst + l * 16;
            dl[0] = b01[l]; dl[1] = 0.0f; dl[2] = 0.0f; dl[3] = 0.0f;
            #pragma unroll
            for (int f = 0; f < 3; ++f) {
                float* df = dl + (f + 1) * 4;
                df[0] = 0.0f;
                df[1] = b11[l][f][0];
                df[2] = b11[l][f][1];
                df[3] = b11[l][f][2];
            }
        }
    }

    if (basis_out0) {
        float* dst = basis_out0 + static_cast<size_t>(e) * 8;
        dst[0] = b00;  dst[1] = 0.0f;
        dst[2] = 0.0f; dst[3] = b01[0];
        dst[4] = 0.0f; dst[5] = b01[1];
        dst[6] = 0.0f; dst[7] = b01[2];
    }

    if (basis_out1) {
        float* dst = basis_out1 + static_cast<size_t>(e) * 48;
        dst[0] = b01[0]; dst[1] = b01[1]; dst[2] = b01[2];
        #pragma unroll
        for (int idx = 3; idx < 12; ++idx) dst[idx] = 0.0f;
        #pragma unroll
        for (int l = 0; l < 3; ++l) {
            float* dl = dst + (l + 1) * 12;
            dl[0] = 0.0f; dl[1] = 0.0f; dl[2] = 0.0f;
            #pragma unroll
            for (int f = 0; f < 3; ++f) {
                dl[(f + 1) * 3 + 0] = b11[l][f][0];
                dl[(f + 1) * 3 + 1] = b11[l][f][1];
                dl[(f + 1) * 3 + 2] = b11[l][f][2];
            }
        }
    }
}

__global__ void populate_edge_features_kernel(
    const float* __restrict__ e0,
    const float* __restrict__ rel_pos,
    float* __restrict__ out,
    int E, int E_dim, int mode) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    const float* src = e0 + static_cast<size_t>(e) * E_dim;
    float* dst = out + static_cast<size_t>(e) * (E_dim + 1);
    for (int c = 0; c < E_dim; ++c) dst[c] = src[c];

    float rx = rel_pos[e * 3 + 0];
    float ry = rel_pos[e * 3 + 1];
    float rz = rel_pos[e * 3 + 2];
    float r = sqrtf(rx * rx + ry * ry + rz * rz);
    float rf = 0.0f;
    if (mode == static_cast<int>(PopulateEdgeMode::LIN)) {
        rf = r;
    } else if (mode == static_cast<int>(PopulateEdgeMode::ARCSIN)) {
        float m = fmaxf(r, 4.0f) - 4.0f;
        rf = asinhf(m) / 3.0f;
    } else if (mode == static_cast<int>(PopulateEdgeMode::LOG)) {
        rf = logf(1.0f + r);
    }
    dst[E_dim] = rf;
}

__global__ void versatile_conv_single_deg_kernel(
    const float* __restrict__ node_feats,
    const int32_t* __restrict__ src_idx,
    const float* __restrict__ radial_w,
    const float* __restrict__ basis,
    float* __restrict__ out,
    int E_chunk, int c_in, int c_out, int in_dim, int freq, int out_dim, bool accumulate) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = E_chunk * c_out * out_dim;
    if (idx >= total) return;
    int k = idx % out_dim;
    int eo = idx / out_dim;
    int o = eo % c_out;
    int e = eo / c_out;

    int s = src_idx[e];
    const float* nf = node_feats + static_cast<size_t>(s) * c_in * in_dim;
    const float* rw = radial_w + (static_cast<size_t>(e) * c_out + o) * (c_in * freq);
    const float* bs = basis + static_cast<size_t>(e) * (in_dim * freq * out_dim);

    float b_reg[12];
    for (int f = 0; f < freq; ++f) {
        for (int l = 0; l < in_dim; ++l) {
            b_reg[f * in_dim + l] = bs[(l * freq + f) * out_dim + k];
        }
    }

    float acc = 0.0f;
    for (int i = 0; i < c_in; ++i) {
        const float* nfi = nf + i * in_dim;
        const float* rwi = rw + i * freq;
        for (int f = 0; f < freq; ++f) {
            float bdot = 0.0f;
            for (int l = 0; l < in_dim; ++l) {
                bdot += nfi[l] * b_reg[f * in_dim + l];
            }
            acc += rwi[f] * bdot;
        }
    }
    if (accumulate) out[idx] += acc;
    else out[idx] = acc;
}

__global__ void versatile_conv_fused_in_kernel(
    const float* __restrict__ h0,
    const float* __restrict__ h1,
    const int32_t* __restrict__ src_idx,
    const float* __restrict__ radial_w,
    const float* __restrict__ basis,
    float* __restrict__ out,
    int E_chunk, int c_in, int c_out, int freq, int out_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = E_chunk * c_out * out_dim;
    if (idx >= total) return;
    int k = idx % out_dim;
    int eo = idx / out_dim;
    int o = eo % c_out;
    int e = eo / c_out;

    int s = src_idx[e];
    const float* h0s = h0 + static_cast<size_t>(s) * c_in;
    const float* h1s = h1 + static_cast<size_t>(s) * c_in * 3;
    const float* rw = radial_w + (static_cast<size_t>(e) * c_out + o) * (c_in * freq);
    const float* bs = basis + static_cast<size_t>(e) * (4 * freq * out_dim);

    float b_reg[16];
    for (int f = 0; f < freq; ++f) {
        b_reg[f * 4 + 0] = bs[(0 * freq + f) * out_dim + k];
        b_reg[f * 4 + 1] = bs[(1 * freq + f) * out_dim + k];
        b_reg[f * 4 + 2] = bs[(2 * freq + f) * out_dim + k];
        b_reg[f * 4 + 3] = bs[(3 * freq + f) * out_dim + k];
    }

    float acc = 0.0f;
    for (int i = 0; i < c_in; ++i) {
        float x0 = h0s[i];
        float x1 = h1s[i * 3 + 0];
        float x2 = h1s[i * 3 + 1];
        float x3 = h1s[i * 3 + 2];
        const float* rwi = rw + i * freq;
        for (int f = 0; f < freq; ++f) {
            float bdot = x0 * b_reg[f * 4 + 0]
                       + x1 * b_reg[f * 4 + 1]
                       + x2 * b_reg[f * 4 + 2]
                       + x3 * b_reg[f * 4 + 3];
            acc += rwi[f] * bdot;
        }
    }
    out[idx] = acc;
}

__global__ void linear_se3_kernel(const float* __restrict__ x,
                                  const float* __restrict__ W,
                                  float* __restrict__ out,
                                  int N, int c_in, int c_out, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * c_out * dim;
    if (idx >= total) return;
    int m = idx % dim;
    int no = idx / dim;
    int o = no % c_out;
    int n = no / c_out;

    const float* xn = x + static_cast<size_t>(n) * c_in * dim;
    const float* wo = W + static_cast<size_t>(o) * c_in;
    float acc = 0.0f;
    for (int i = 0; i < c_in; ++i) {
        acc += wo[i] * xn[i * dim + m];
    }
    out[idx] = acc;
}

__global__ void fuse_q01_kernel(const float* __restrict__ q0,
                                const float* __restrict__ q1,
                                float* __restrict__ Q,
                                int N, int C_val) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_val) return;
    float* dst = Q + idx * 4;
    dst[0] = q0[idx];
    dst[1] = q1[idx * 3 + 0];
    dst[2] = q1[idx * 3 + 1];
    dst[3] = q1[idx * 3 + 2];
}

// Wave64/wave32-safe Zero-DGL Fused AttentionSE3 Kernel
__global__ void fused_attention_se3_kernel(
    const float* __restrict__ kv,
    const float* __restrict__ Q,
    const int32_t* __restrict__ dst_offsets,
    const int32_t* __restrict__ dst_edge_ids,
    float* __restrict__ z0_out,
    float* __restrict__ z1_out,
    int N, int C_val, int num_heads) {
    int vh = blockIdx.x;
    if (vh >= N * num_heads) return;
    int v = vh / num_heads;
    int h = vh % num_heads;
    int c_per_h = C_val / num_heads;
    int d_head = c_per_h * 4;
    float inv_sqrt = rsqrtf(static_cast<float>(C_val * 4));

    int start = dst_offsets[v];
    int end = dst_offsets[v + 1];
    int deg = end - start;
    int tid = threadIdx.x;

    const float* q_ptr = Q + (static_cast<size_t>(v) * C_val + h * c_per_h) * 4;

    __shared__ float s_reduce[128];
    __shared__ float s_q[64];
    __shared__ float s_warp[4 * 32];  // up to 4 warps (wave32: 4, wave64: 2)

    if (tid < d_head && d_head <= 64) {
        s_q[tid] = q_ptr[tid];
    }
    __syncthreads();

    const float* q_use = (d_head <= 64) ? s_q : q_ptr;

    float lmax = -FLT_MAX;
    for (int idx = start + tid; idx < end; idx += blockDim.x) {
        int e = dst_edge_ids[idx];
        const float* k_ptr = kv + (static_cast<size_t>(e) * (2 * C_val) + C_val + h * c_per_h) * 4;
        float dot = 0.0f;
        for (int d = 0; d < d_head; ++d) dot += k_ptr[d] * q_use[d];
        lmax = fmaxf(lmax, dot * inv_sqrt);
    }
    s_reduce[tid] = lmax;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) s_reduce[tid] = fmaxf(s_reduce[tid], s_reduce[tid + s]);
        __syncthreads();
    }
    float gmax = (deg > 0) ? s_reduce[0] : 0.0f;
    __syncthreads();

    if (d_head <= 32) {
        float lsum = 0.0f;
        float lacc[32];
        for (int d = 0; d < d_head; ++d) lacc[d] = 0.0f;

        for (int idx = start + tid; idx < end; idx += blockDim.x) {
            int e = dst_edge_ids[idx];
            const float* kv_e = kv + static_cast<size_t>(e) * (2 * C_val) * 4;
            const float* v_ptr = kv_e + (h * c_per_h) * 4;
            const float* k_ptr = kv_e + (C_val + h * c_per_h) * 4;
            float dot = 0.0f;
            for (int d = 0; d < d_head; ++d) dot += k_ptr[d] * q_use[d];
            float w = expf(dot * inv_sqrt - gmax);
            lsum += w;
            for (int d = 0; d < d_head; ++d) lacc[d] += w * v_ptr[d];
        }

        s_reduce[tid] = lsum;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) s_reduce[tid] += s_reduce[tid + s];
            __syncthreads();
        }
        float inv_denom = (deg > 0 && s_reduce[0] > 0.0f) ? (1.0f / s_reduce[0]) : 0.0f;

        const int lane = vprot_lane_id();
        const int warp = vprot_warp_id();
        const int nwarps = vprot_num_warps();
        for (int d = 0; d < d_head; ++d) {
            float val = vprot_warp_reduce_sum(lacc[d]);
            if (lane == 0) s_warp[warp * 32 + d] = val;
        }
        __syncthreads();

        if (tid < d_head) {
            float acc = 0.0f;
            for (int w = 0; w < nwarps; ++w) acc += s_warp[w * 32 + tid];
            acc *= inv_denom;
            int c_local = tid / 4;
            int m = tid % 4;
            int c_global = h * c_per_h + c_local;
            if (m == 0) {
                z0_out[v * C_val + c_global] = acc;
            } else {
                z1_out[(v * C_val + c_global) * 3 + (m - 1)] = acc;
            }
        }
        return;
    }

    float lsum = 0.0f;
    for (int idx = start + tid; idx < end; idx += blockDim.x) {
        int e = dst_edge_ids[idx];
        const float* k_ptr = kv + (static_cast<size_t>(e) * (2 * C_val) + C_val + h * c_per_h) * 4;
        float dot = 0.0f;
        for (int d = 0; d < d_head; ++d) dot += k_ptr[d] * q_use[d];
        lsum += expf(dot * inv_sqrt - gmax);
    }
    s_reduce[tid] = lsum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) s_reduce[tid] += s_reduce[tid + s];
        __syncthreads();
    }
    float inv_denom = (deg > 0 && s_reduce[0] > 0.0f) ? (1.0f / s_reduce[0]) : 0.0f;
    __syncthreads();

    for (int d_out = tid; d_out < d_head; d_out += blockDim.x) {
        int c_local = d_out / 4;
        int m = d_out % 4;
        int c_global = h * c_per_h + c_local;
        float acc = 0.0f;
        for (int idx = start; idx < end; ++idx) {
            int e = dst_edge_ids[idx];
            const float* kv_e = kv + static_cast<size_t>(e) * (2 * C_val) * 4;
            const float* k_ptr = kv_e + (C_val + h * c_per_h) * 4;
            float dot = 0.0f;
            for (int d = 0; d < d_head; ++d) dot += k_ptr[d] * q_use[d];
            float w = expf(dot * inv_sqrt - gmax) * inv_denom;
            float v_val = kv_e[(h * c_per_h + c_local) * 4 + m];
            acc += w * v_val;
        }
        if (m == 0) {
            z0_out[v * C_val + c_global] = acc;
        } else {
            z1_out[(v * C_val + c_global) * 3 + (m - 1)] = acc;
        }
    }
}

__global__ void concat_channels_kernel(const float* __restrict__ a,
                                       const float* __restrict__ b,
                                       float* __restrict__ out,
                                       int N, int ca, int cb, int dim) {
    int ctot = ca + cb;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * ctot * dim) return;
    int m = idx % dim;
    int nc = idx / dim;
    int c = nc % ctot;
    int n = nc / ctot;
    if (c < ca) out[idx] = a[(n * ca + c) * dim + m];
    else out[idx] = b[(n * cb + (c - ca)) * dim + m];
}

__global__ void norm_se3_deg1_kernel(float* __restrict__ h0,
                                     float* __restrict__ h1,
                                     const float* __restrict__ gn_w,
                                     const float* __restrict__ gn_b,
                                     int N, int C_hid) {
    int n = blockIdx.x;
    if (n >= N) return;
    int tid = threadIdx.x;
    constexpr float kNormClamp = 5.9604644775390625e-8f;
    constexpr float kGnEps = 1e-5f;

    extern __shared__ float smem[];
    float* norms0 = smem;
    float* norms1 = smem + C_hid;
    float* red = smem + 2 * C_hid;

    float* h0n = h0 + static_cast<size_t>(n) * C_hid;
    float* h1n = h1 + static_cast<size_t>(n) * C_hid * 3;

    float sum0 = 0.0f;
    for (int c = tid; c < C_hid; c += blockDim.x) {
        float nm = fmaxf(fabsf(h0n[c]), kNormClamp);
        norms0[c] = nm;
        sum0 += nm;
    }
    red[tid] = sum0;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    float mean0 = red[0] / static_cast<float>(C_hid);
    __syncthreads();

    float var0 = 0.0f;
    for (int c = tid; c < C_hid; c += blockDim.x) {
        float d = norms0[c] - mean0;
        var0 += d * d;
    }
    red[tid] = var0;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    float inv_std0 = rsqrtf(red[0] / static_cast<float>(C_hid) + kGnEps);
    __syncthreads();

    for (int c = tid; c < C_hid; c += blockDim.x) {
        float nm = norms0[c];
        float nnm = (nm - mean0) * inv_std0 * gn_w[c] + gn_b[c];
        nnm = nnm > 0.0f ? nnm : 0.0f;
        h0n[c] = (h0n[c] / nm) * nnm;
    }

    float sum1 = 0.0f;
    for (int c = tid; c < C_hid; c += blockDim.x) {
        float vx = h1n[c * 3 + 0];
        float vy = h1n[c * 3 + 1];
        float vz = h1n[c * 3 + 2];
        float nm = fmaxf(sqrtf(vx * vx + vy * vy + vz * vz), kNormClamp);
        norms1[c] = nm;
        sum1 += nm;
    }
    red[tid] = sum1;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    float mean1 = red[0] / static_cast<float>(C_hid);
    __syncthreads();

    float var1 = 0.0f;
    for (int c = tid; c < C_hid; c += blockDim.x) {
        float d = norms1[c] - mean1;
        var1 += d * d;
    }
    red[tid] = var1;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    float inv_std1 = rsqrtf(red[0] / static_cast<float>(C_hid) + kGnEps);
    __syncthreads();

    for (int c = tid; c < C_hid; c += blockDim.x) {
        float nm = norms1[c];
        float nnm = (nm - mean1) * inv_std1 * gn_w[C_hid + c] + gn_b[C_hid + c];
        nnm = nnm > 0.0f ? nnm : 0.0f;
        float scale = nnm / nm;
        h1n[c * 3 + 0] *= scale;
        h1n[c * 3 + 1] *= scale;
        h1n[c * 3 + 2] *= scale;
    }
}

__global__ void conv_se3_pool_self_kernel(
    const float* __restrict__ edge_out,
    const float* __restrict__ self_node_out,
    const int32_t* __restrict__ dst_offsets,
    const int32_t* __restrict__ dst_edge_ids,
    float* __restrict__ node_out,
    int N, int c_out, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * c_out * dim;
    if (idx >= total) return;
    int m = idx % dim;
    int vo = idx / dim;
    int o = vo % c_out;
    int v = vo / c_out;

    int start = dst_offsets[v];
    int end = dst_offsets[v + 1];
    float deg = static_cast<float>(end - start);
    float acc = deg * self_node_out[idx];
    for (int p = start; p < end; ++p) {
        int e = dst_edge_ids[p];
        acc += edge_out[(static_cast<size_t>(e) * c_out + o) * dim + m];
    }
    node_out[idx] = acc;
}

__global__ void build_full_graph_dst_csr_kernel(int32_t* __restrict__ dst_offsets,
                                                int32_t* __restrict__ dst_edge_ids,
                                                int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int deg = (N > 0) ? (N - 1) : 0;
    int E = N * deg;
    if (idx <= N) {
        dst_offsets[idx] = idx * deg;
    }
    if (idx < E) {
        int v = idx / deg;
        int p = idx % deg;
        int i = (p < v) ? p : (p + 1);
        int r = (v < i) ? v : (v - 1);
        dst_edge_ids[idx] = i * deg + r;
    }
}

__global__ void factorize_se3_in0_kernel(
    const float* __restrict__ x0,
    const float* __restrict__ w2_in0,
    float* __restrict__ T0,
    int N, int c_in, int c_out, int mid) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * c_out * 2 * mid;
    if (idx >= total) return;
    int m = static_cast<int>(idx % mid);
    size_t t = idx / mid;
    int f = static_cast<int>(t % 2);
    t /= 2;
    int o = static_cast<int>(t % c_out);
    int s = static_cast<int>(t / c_out);
    const float* xs = x0 + static_cast<size_t>(s) * c_in;
    const float* wbase = w2_in0 + (static_cast<size_t>(o) * c_in * 2 + f) * mid + m;
    float acc = 0.0f;
    for (int i = 0; i < c_in; ++i) {
        acc += xs[i] * wbase[static_cast<size_t>(i) * (2 * mid)];
    }
    T0[idx] = acc;
}

__global__ void factorize_se3_fin0_kernel(
    const float* __restrict__ h0,
    const float* __restrict__ h1,
    const float* __restrict__ w2_f0,
    float* __restrict__ Tf0,
    int N, int c_in, int c_out, int mid) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * c_out * 4 * mid;
    if (idx >= total) return;
    int m = static_cast<int>(idx % mid);
    size_t t = idx / mid;
    int p = static_cast<int>(t % 4);
    t /= 4;
    int o = static_cast<int>(t % c_out);
    int s = static_cast<int>(t / c_out);
    int f = (p == 0) ? 0 : 1;
    const float* wbase = w2_f0 + (static_cast<size_t>(o) * c_in * 2 + f) * mid + m;
    float acc = 0.0f;
    if (p == 0) {
        const float* h0s = h0 + static_cast<size_t>(s) * c_in;
        for (int i = 0; i < c_in; ++i) {
            acc += h0s[i] * wbase[static_cast<size_t>(i) * (2 * mid)];
        }
    } else {
        int a = p - 1;
        const float* h1s = h1 + static_cast<size_t>(s) * c_in * 3 + a;
        for (int i = 0; i < c_in; ++i) {
            acc += h1s[i * 3] * wbase[static_cast<size_t>(i) * (2 * mid)];
        }
    }
    Tf0[idx] = acc;
}

__global__ void factorize_se3_fin1_kernel(
    const float* __restrict__ h0,
    const float* __restrict__ h1,
    const float* __restrict__ w2_f1,
    float* __restrict__ Tf1,
    int N, int c_in, int c_out, int mid) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * c_out * 10 * mid;
    if (idx >= total) return;
    int m = static_cast<int>(idx % mid);
    size_t t = idx / mid;
    int p = static_cast<int>(t % 10);
    t /= 10;
    int o = static_cast<int>(t % c_out);
    int s = static_cast<int>(t / c_out);
    float acc = 0.0f;
    if (p == 0) {
        const float* h0s = h0 + static_cast<size_t>(s) * c_in;
        const float* wbase = w2_f1 + (static_cast<size_t>(o) * c_in * 4 + 0) * mid + m;
        for (int i = 0; i < c_in; ++i) {
            acc += h0s[i] * wbase[static_cast<size_t>(i) * (4 * mid)];
        }
    } else {
        int pm = p - 1;
        int l = pm / 3;
        int f = (pm % 3) + 1;
        const float* h1s = h1 + static_cast<size_t>(s) * c_in * 3 + l;
        const float* wbase = w2_f1 + (static_cast<size_t>(o) * c_in * 4 + f) * mid + m;
        for (int i = 0; i < c_in; ++i) {
            acc += h1s[i * 3] * wbase[static_cast<size_t>(i) * (4 * mid)];
        }
    }
    Tf1[idx] = acc;
}

__device__ __forceinline__ void compute_se3_sh_scalars_f32(
    float x, float y, float z,
    float& b00, float b01[3], float& d0,
    float& q1x, float& q1y, float& q1z,
    float& k00, float& k11, float& k22, float& k01, float& k02, float& k12) {
    float r2 = x * x + y * y + z * z;
    float inv_r = (r2 > 0.0f) ? rsqrtf(r2) : 0.0f;
    float nx = x * inv_r;
    float ny = y * inv_r;
    float nz = z * inv_r;

    constexpr float kY0 = 0.28209479177387814f;
    constexpr float kY1 = 0.4886025119029199f;
    constexpr float kY2_off = 1.0925484305920792f;
    constexpr float kY2_2 = 0.31539156525252005f;
    constexpr float kY2_4 = 0.5462742152960396f;
    constexpr float kInvSqrt3 = 0.57735026918962576f;
    constexpr float kInvSqrt6 = 0.40824829046386302f;
    constexpr float kC2a = 0.18257418583505541f;
    constexpr float kC2b = 0.31622776601683794f;
    constexpr float kC2c = 0.36514837167011088f;

    float y1x = kY1 * nx, y1y = kY1 * ny, y1z = kY1 * nz;
    float y2_0 = kY2_off * nx * nz;
    float y2_1 = kY2_off * nx * ny;
    float y2_2 = kY2_2 * (2.0f * ny * ny - nx * nx - nz * nz);
    float y2_3 = kY2_off * ny * nz;
    float y2_4 = kY2_4 * (nz * nz - nx * nx);

    b00 = kY0;
    b01[0] = y1x * kInvSqrt3;
    b01[1] = y1y * kInvSqrt3;
    b01[2] = y1z * kInvSqrt3;
    d0 = kY0 * kInvSqrt3;
    q1x = kInvSqrt6 * y1x;
    q1y = kInvSqrt6 * y1y;
    q1z = kInvSqrt6 * y1z;
    k00 = -kC2a * y2_2 - kC2b * y2_4;
    k11 =  kC2c * y2_2;
    k22 = -kC2a * y2_2 + kC2b * y2_4;
    k01 =  kC2b * y2_1;
    k02 =  kC2b * y2_0;
    k12 =  kC2b * y2_3;
}

// 32-lane sub-wave-per-edge kernel (mid == 32; 2 edges per wave64 on CDNA, 1 edge per wave32 on RDNA)
__global__ void fused_se3_kv01_warp_kernel(
    const float* __restrict__ T0,
    const float* __restrict__ x1,
    const float* __restrict__ w2_in1,
    const __hip_bfloat16* __restrict__ hid0,
    const __hip_bfloat16* __restrict__ hid1,
    const int32_t* __restrict__ src_idx,
    const float* __restrict__ rel_pos,
    __half* __restrict__ kv_out,
    int E, int c_out, int c_in1) {
    int e = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) / kSe3MidTile)
          + (static_cast<int>(threadIdx.x) / kSe3MidTile);
    if (e >= E) return;
    int m = static_cast<int>(threadIdx.x) % kSe3MidTile;
    int s = src_idx[e];

    float h0_m = __bfloat162float(hid0[static_cast<size_t>(e) * kSe3MidTile + m]);
    float h1_m = __bfloat162float(hid1[static_cast<size_t>(e) * kSe3MidTile + m]);

    float b00, b01[3], d0, q1x, q1y, q1z, k00, k11, k22, k01, k02, k12;
    compute_se3_sh_scalars_f32(rel_pos[e * 3 + 0], rel_pos[e * 3 + 1], rel_pos[e * 3 + 2],
                               b00, b01, d0, q1x, q1y, q1z, k00, k11, k22, k01, k02, k12);

    float xb0[4], xb1[4][3], xb2[4][3], xb3[4][3];
    const float* x1s = x1 + static_cast<size_t>(s) * c_in1 * 3;
    for (int i = 0; i < c_in1; ++i) {
        float vx = x1s[i * 3 + 0], vy = x1s[i * 3 + 1], vz = x1s[i * 3 + 2];
        xb0[i] = vx * b01[0] + vy * b01[1] + vz * b01[2];
        xb1[i][0] = d0 * vx;
        xb1[i][1] = d0 * vy;
        xb1[i][2] = d0 * vz;
        xb2[i][0] = -q1z * vy + q1y * vz;
        xb2[i][1] =  q1z * vx - q1x * vz;
        xb2[i][2] = -q1y * vx + q1x * vy;
        xb3[i][0] = k00 * vx + k01 * vy + k02 * vz;
        xb3[i][1] = k01 * vx + k11 * vy + k12 * vz;
        xb3[i][2] = k02 * vx + k12 * vy + k22 * vz;
    }

    const float* T0s = T0 + static_cast<size_t>(s) * c_out * 64;
    __half* kve = kv_out + static_cast<size_t>(e) * c_out * 4;

    for (int o = 0; o < c_out; ++o) {
        const float* t0o = T0s + static_cast<size_t>(o) * 64;
        float t0_0 = h0_m * t0o[m];
        float t0_1 = h0_m * t0o[kSe3MidTile + m];
        float p0 = t0_0 * b00;
        float p1 = t0_1 * b01[0];
        float p2 = t0_1 * b01[1];
        float p3 = t0_1 * b01[2];

        for (int i = 0; i < c_in1; ++i) {
            const float* woi = w2_in1 + static_cast<size_t>(o * c_in1 + i) * 128;
            float r0 = h1_m * woi[0 * kSe3MidTile + m];
            float r1 = h1_m * woi[1 * kSe3MidTile + m];
            float r2 = h1_m * woi[2 * kSe3MidTile + m];
            float r3 = h1_m * woi[3 * kSe3MidTile + m];
            p0 += r0 * xb0[i];
            p1 += r1 * xb1[i][0] + r2 * xb2[i][0] + r3 * xb3[i][0];
            p2 += r1 * xb1[i][1] + r2 * xb2[i][1] + r3 * xb3[i][1];
            p3 += r1 * xb1[i][2] + r2 * xb2[i][2] + r3 * xb3[i][2];
        }

        #pragma unroll
        for (int off = kSe3MidTile >> 1; off > 0; off >>= 1) {
            p0 += __shfl_down(p0, off, kSe3MidTile);
            p1 += __shfl_down(p1, off, kSe3MidTile);
            p2 += __shfl_down(p2, off, kSe3MidTile);
            p3 += __shfl_down(p3, off, kSe3MidTile);
        }
        if (m == 0) {
            __half2* dst2 = reinterpret_cast<__half2*>(kve + o * 4);
            dst2[0] = __float22half2_rn(make_float2(p0, p1));
            dst2[1] = __float22half2_rn(make_float2(p2, p3));
        }
    }
}

__global__ void fused_se3_fin_conv_warp_kernel(
    const float* __restrict__ Tf0,
    const float* __restrict__ Tf1,
    const __hip_bfloat16* __restrict__ hid0,
    const __hip_bfloat16* __restrict__ hid1,
    const int32_t* __restrict__ src_idx,
    const float* __restrict__ rel_pos,
    float* __restrict__ eout0,
    float* __restrict__ eout1,
    int E, int l0_out, int l1_out) {
    int e = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) / kSe3MidTile)
          + (static_cast<int>(threadIdx.x) / kSe3MidTile);
    if (e >= E) return;
    int m = static_cast<int>(threadIdx.x) % kSe3MidTile;
    int s = src_idx[e];

    float h0_m = __bfloat162float(hid0[static_cast<size_t>(e) * kSe3MidTile + m]);
    float h1_m = __bfloat162float(hid1[static_cast<size_t>(e) * kSe3MidTile + m]);

    float b00, b01[3], d0, q1x, q1y, q1z, k00, k11, k22, k01, k02, k12;
    compute_se3_sh_scalars_f32(rel_pos[e * 3 + 0], rel_pos[e * 3 + 1], rel_pos[e * 3 + 2],
                               b00, b01, d0, q1x, q1y, q1z, k00, k11, k22, k01, k02, k12);

    const float* Tf0s = Tf0 + static_cast<size_t>(s) * l0_out * 128;
    float* dst0 = eout0 + static_cast<size_t>(e) * l0_out;
    for (int o = 0; o < l0_out; ++o) {
        const float* tf = Tf0s + static_cast<size_t>(o) * 128;
        float p = h0_m * (tf[0 * kSe3MidTile + m] * b00
                        + tf[1 * kSe3MidTile + m] * b01[0]
                        + tf[2 * kSe3MidTile + m] * b01[1]
                        + tf[3 * kSe3MidTile + m] * b01[2]);
        #pragma unroll
        for (int off = kSe3MidTile >> 1; off > 0; off >>= 1) {
            p += __shfl_down(p, off, kSe3MidTile);
        }
        if (m == 0) dst0[o] = p;
    }

    const float* Tf1s = Tf1 + static_cast<size_t>(s) * l1_out * 320;
    float* dst1 = eout1 + static_cast<size_t>(e) * l1_out * 3;
    for (int o = 0; o < l1_out; ++o) {
        const float* tf = Tf1s + static_cast<size_t>(o) * 320;
        float t0  = tf[0 * kSe3MidTile + m];
        float t10 = tf[1 * kSe3MidTile + m], t11 = tf[2 * kSe3MidTile + m], t12 = tf[3 * kSe3MidTile + m];
        float t20 = tf[4 * kSe3MidTile + m], t21 = tf[5 * kSe3MidTile + m], t22 = tf[6 * kSe3MidTile + m];
        float t30 = tf[7 * kSe3MidTile + m], t31 = tf[8 * kSe3MidTile + m], t32 = tf[9 * kSe3MidTile + m];
        float p0 = h1_m * (t0 * b01[0] + t10 * d0 - t21 * q1z + t31 * q1y + t12 * k00 + t22 * k01 + t32 * k02);
        float p1 = h1_m * (t0 * b01[1] + t20 * d0 + t11 * q1z - t31 * q1x + t12 * k01 + t22 * k11 + t32 * k12);
        float p2 = h1_m * (t0 * b01[2] + t30 * d0 - t11 * q1y + t21 * q1x + t12 * k02 + t22 * k12 + t32 * k22);
        #pragma unroll
        for (int off = kSe3MidTile >> 1; off > 0; off >>= 1) {
            p0 += __shfl_down(p0, off, kSe3MidTile);
            p1 += __shfl_down(p1, off, kSe3MidTile);
            p2 += __shfl_down(p2, off, kSe3MidTile);
        }
        if (m == 0) {
            dst1[o * 3 + 0] = p0;
            dst1[o * 3 + 1] = p1;
            dst1[o * 3 + 2] = p2;
        }
    }
}

__global__ void fused_attention_se3_online_f16_kernel(
    const __half* __restrict__ kv,
    const float* __restrict__ Q,
    const int32_t* __restrict__ dst_offsets,
    const int32_t* __restrict__ dst_edge_ids,
    float* __restrict__ z0_out,
    float* __restrict__ z1_out,
    int N, int C_val, int num_heads) {
    int vh = blockIdx.x;
    if (vh >= N * num_heads) return;
    int v = vh / num_heads;
    int h = vh % num_heads;
    int c_per_h = C_val / num_heads;
    int d_head = c_per_h * 4;
    float inv_sqrt = rsqrtf(static_cast<float>(C_val * 4));

    int start = dst_offsets[v];
    int end = dst_offsets[v + 1];
    int deg = end - start;
    int tid = threadIdx.x;

    const float* q_ptr = Q + (static_cast<size_t>(v) * C_val + h * c_per_h) * 4;

    __shared__ float s_reduce[128];
    __shared__ float s_q[32];
    __shared__ float s_warp[4 * 32];

    if (tid < d_head) s_q[tid] = q_ptr[tid];
    __syncthreads();

    float lmax = -FLT_MAX;
    float lsum = 0.0f;
    bool has_val = false;
    float lacc[32];
    for (int d = 0; d < d_head; ++d) lacc[d] = 0.0f;

    for (int idx = start + tid; idx < end; idx += blockDim.x) {
        int e = dst_edge_ids[idx];
        const __half* kv_e = kv + static_cast<size_t>(e) * (2 * C_val) * 4;
        const __half* v_ptr = kv_e + (h * c_per_h) * 4;
        const __half* k_ptr = kv_e + (C_val + h * c_per_h) * 4;
        float dot = 0.0f;
        for (int d = 0; d < d_head; d += 2) {
            float2 kf = __half22float2(*reinterpret_cast<const __half2*>(k_ptr + d));
            dot += kf.x * s_q[d] + kf.y * s_q[d + 1];
        }
        float score = dot * inv_sqrt;
        if (!has_val) {
            lmax = score;
            lsum = 1.0f;
            for (int d = 0; d < d_head; d += 2) {
                float2 vf = __half22float2(*reinterpret_cast<const __half2*>(v_ptr + d));
                lacc[d] = vf.x;
                lacc[d + 1] = vf.y;
            }
            has_val = true;
        } else if (score > lmax) {
            float sc = expf(lmax - score);
            lsum = lsum * sc + 1.0f;
            for (int d = 0; d < d_head; d += 2) {
                float2 vf = __half22float2(*reinterpret_cast<const __half2*>(v_ptr + d));
                lacc[d] = lacc[d] * sc + vf.x;
                lacc[d + 1] = lacc[d + 1] * sc + vf.y;
            }
            lmax = score;
        } else {
            float w = expf(score - lmax);
            lsum += w;
            for (int d = 0; d < d_head; d += 2) {
                float2 vf = __half22float2(*reinterpret_cast<const __half2*>(v_ptr + d));
                lacc[d] += w * vf.x;
                lacc[d + 1] += w * vf.y;
            }
        }
    }

    s_reduce[tid] = has_val ? lmax : -FLT_MAX;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) s_reduce[tid] = fmaxf(s_reduce[tid], s_reduce[tid + s]);
        __syncthreads();
    }
    float gmax = (deg > 0) ? s_reduce[0] : 0.0f;
    __syncthreads();

    float alpha = has_val ? expf(lmax - gmax) : 0.0f;
    lsum *= alpha;
    for (int d = 0; d < d_head; ++d) lacc[d] *= alpha;

    s_reduce[tid] = lsum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) s_reduce[tid] += s_reduce[tid + s];
        __syncthreads();
    }
    float inv_denom = (deg > 0 && s_reduce[0] > 0.0f) ? (1.0f / s_reduce[0]) : 0.0f;

    const int lane = vprot_lane_id();
    const int warp = vprot_warp_id();
    const int nwarps = vprot_num_warps();
    for (int d = 0; d < d_head; ++d) {
        float val = vprot_warp_reduce_sum(lacc[d]);
        if (lane == 0) s_warp[warp * 32 + d] = val;
    }
    __syncthreads();

    if (tid < d_head) {
        float acc = 0.0f;
        for (int w = 0; w < nwarps; ++w) acc += s_warp[w * 32 + tid];
        acc *= inv_denom;
        int c_local = tid / 4;
        int m = tid % 4;
        int c_global = h * c_per_h + c_local;
        if (m == 0) {
            z0_out[v * C_val + c_global] = acc;
        } else {
            z1_out[(v * C_val + c_global) * 3 + (m - 1)] = acc;
        }
    }
}

__global__ void fused_attention_se3_online_kernel(
    const float* __restrict__ kv,
    const float* __restrict__ Q,
    const int32_t* __restrict__ dst_offsets,
    const int32_t* __restrict__ dst_edge_ids,
    float* __restrict__ z0_out,
    float* __restrict__ z1_out,
    int N, int C_val, int num_heads) {
    int vh = blockIdx.x;
    if (vh >= N * num_heads) return;
    int v = vh / num_heads;
    int h = vh % num_heads;
    int c_per_h = C_val / num_heads;
    int d_head = c_per_h * 4;
    float inv_sqrt = rsqrtf(static_cast<float>(C_val * 4));

    int start = dst_offsets[v];
    int end = dst_offsets[v + 1];
    int deg = end - start;
    int tid = threadIdx.x;

    const float* q_ptr = Q + (static_cast<size_t>(v) * C_val + h * c_per_h) * 4;

    __shared__ float s_reduce[128];
    __shared__ float s_q[32];
    __shared__ float s_warp[4 * 32];

    if (tid < d_head) s_q[tid] = q_ptr[tid];
    __syncthreads();

    float lmax = -FLT_MAX;
    float lsum = 0.0f;
    bool has_val = false;
    float lacc[32];
    for (int d = 0; d < d_head; ++d) lacc[d] = 0.0f;

    for (int idx = start + tid; idx < end; idx += blockDim.x) {
        int e = dst_edge_ids[idx];
        const float* kv_e = kv + static_cast<size_t>(e) * (2 * C_val) * 4;
        const float* v_ptr = kv_e + (h * c_per_h) * 4;
        const float* k_ptr = kv_e + (C_val + h * c_per_h) * 4;
        float dot = 0.0f;
        for (int d = 0; d < d_head; ++d) dot += k_ptr[d] * s_q[d];
        float score = dot * inv_sqrt;
        if (!has_val) {
            lmax = score;
            lsum = 1.0f;
            for (int d = 0; d < d_head; ++d) lacc[d] = v_ptr[d];
            has_val = true;
        } else if (score > lmax) {
            float sc = expf(lmax - score);
            lsum = lsum * sc + 1.0f;
            for (int d = 0; d < d_head; ++d) lacc[d] = lacc[d] * sc + v_ptr[d];
            lmax = score;
        } else {
            float w = expf(score - lmax);
            lsum += w;
            for (int d = 0; d < d_head; ++d) lacc[d] += w * v_ptr[d];
        }
    }

    s_reduce[tid] = has_val ? lmax : -FLT_MAX;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) s_reduce[tid] = fmaxf(s_reduce[tid], s_reduce[tid + s]);
        __syncthreads();
    }
    float gmax = (deg > 0) ? s_reduce[0] : 0.0f;
    __syncthreads();

    float alpha = has_val ? expf(lmax - gmax) : 0.0f;
    lsum *= alpha;
    for (int d = 0; d < d_head; ++d) lacc[d] *= alpha;

    s_reduce[tid] = lsum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) s_reduce[tid] += s_reduce[tid + s];
        __syncthreads();
    }
    float inv_denom = (deg > 0 && s_reduce[0] > 0.0f) ? (1.0f / s_reduce[0]) : 0.0f;

    const int lane = vprot_lane_id();
    const int warp = vprot_warp_id();
    const int nwarps = vprot_num_warps();
    for (int d = 0; d < d_head; ++d) {
        float val = vprot_warp_reduce_sum(lacc[d]);
        if (lane == 0) s_warp[warp * 32 + d] = val;
    }
    __syncthreads();

    if (tid < d_head) {
        float acc = 0.0f;
        for (int w = 0; w < nwarps; ++w) acc += s_warp[w * 32 + tid];
        acc *= inv_denom;
        int c_local = tid / 4;
        int m = tid % 4;
        int c_global = h * c_per_h + c_local;
        if (m == 0) {
            z0_out[v * C_val + c_global] = acc;
        } else {
            z1_out[(v * C_val + c_global) * 3 + (m - 1)] = acc;
        }
    }
}

void run_radial_mlp_hid_bf16(cublasHandle_t cublas, cudaStream_t stream,
                             const __hip_bfloat16* inv_edge_bf16,
                             const RadialMLPWeights& w,
                             const BF16Shadow& bf16,
                             __hip_bfloat16* hid_out_bf16,
                             int E, int in_dim, int mid_dim,
                             float* tmp1_f32, __hip_bfloat16* tmp2_bf16) {
    linear_bf16_f32out(cublas, stream, inv_edge_bf16, bf16.map(w.w0), w.b0, tmp1_f32, E, mid_dim, in_dim);
    launch_layernorm_relu_to_bf16(tmp1_f32, w.ln0_w, w.ln0_b, tmp2_bf16, E, mid_dim, kRfLnEps, stream);
    linear_bf16_f32out(cublas, stream, tmp2_bf16, bf16.map(w.w1), w.b1, tmp1_f32, E, mid_dim, mid_dim);
    launch_layernorm_relu_to_bf16(tmp1_f32, w.ln1_w, w.ln1_b, hid_out_bf16, E, mid_dim, kRfLnEps, stream);
}

void run_radial_mlp_f32(cublasHandle_t cublas, cudaStream_t stream,
                        const float* inv_edge_feats,
                        const RadialMLPWeights& w,
                        float* out,
                        int E_chunk, int in_dim, int mid_dim, int out_dim,
                        float* tmp1, float* tmp2) {
    linear_f32(cublas, stream, inv_edge_feats, w.w0, w.b0, tmp1, E_chunk, mid_dim, in_dim);
    launch_layernorm_f32(tmp1, w.ln0_w, w.ln0_b, tmp2, E_chunk, mid_dim, kRfLnEps, stream);
    relu_inplace_kernel<<<(E_chunk * mid_dim + 255) / 256, 256, 0, stream>>>(tmp2, E_chunk * mid_dim);

    linear_f32(cublas, stream, tmp2, w.w1, w.b1, tmp1, E_chunk, mid_dim, mid_dim);
    launch_layernorm_f32(tmp1, w.ln1_w, w.ln1_b, tmp2, E_chunk, mid_dim, kRfLnEps, stream);
    relu_inplace_kernel<<<(E_chunk * mid_dim + 255) / 256, 256, 0, stream>>>(tmp2, E_chunk * mid_dim);

    linear_f32(cublas, stream, tmp2, w.w2, nullptr, out, E_chunk, out_dim, mid_dim);
}

void run_radial_mlp_bf16(cublasHandle_t cublas, cudaStream_t stream,
                         const __hip_bfloat16* inv_edge_bf16,
                         const RadialMLPWeights& w,
                         const BF16Shadow& bf16,
                         float* out,
                         int E_chunk, int in_dim, int mid_dim, int out_dim,
                         float* tmp1_f32, __hip_bfloat16* tmp2_bf16) {
    linear_bf16_f32out(cublas, stream, inv_edge_bf16, bf16.map(w.w0), w.b0, tmp1_f32, E_chunk, mid_dim, in_dim);
    launch_layernorm_relu_to_bf16(tmp1_f32, w.ln0_w, w.ln0_b, tmp2_bf16, E_chunk, mid_dim, kRfLnEps, stream);

    linear_bf16_f32out(cublas, stream, tmp2_bf16, bf16.map(w.w1), w.b1, tmp1_f32, E_chunk, mid_dim, mid_dim);
    launch_layernorm_relu_to_bf16(tmp1_f32, w.ln1_w, w.ln1_b, tmp2_bf16, E_chunk, mid_dim, kRfLnEps, stream);

    linear_bf16_f32out(cublas, stream, tmp2_bf16, bf16.map(w.w2), nullptr, out, E_chunk, out_dim, mid_dim);
}

__global__ void count_dst_det_kernel(const int32_t* __restrict__ dst,
                                     int32_t* __restrict__ counts,
                                     int N, int E) {
    int v = blockIdx.x;
    if (v >= N) return;
    int local_cnt = 0;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        if (dst[e] == v) ++local_cnt;
    }
    for (int off = warpSize >> 1; off > 0; off >>= 1) {
        local_cnt += __shfl_down(local_cnt, off);
    }
    __shared__ int s_cnt[kMaxWavesPerBlock];
    int lane = vprot_lane_id();
    int wid = vprot_warp_id();
    int nwarps = vprot_num_warps();
    if (lane == 0) s_cnt[wid] = local_cnt;
    __syncthreads();
    if (threadIdx.x == 0) {
        int tot = 0;
        for (int w = 0; w < nwarps; ++w) tot += s_cnt[w];
        counts[v] = tot;
    }
}

__global__ void exclusive_scan_small_kernel(const int32_t* __restrict__ counts,
                                            int32_t* __restrict__ offsets,
                                            int N) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        int acc = 0;
        for (int i = 0; i < N; ++i) {
            offsets[i] = acc;
            acc += counts[i];
        }
        offsets[N] = acc;
    }
}

__global__ void scatter_dst_edges_det_kernel(const int32_t* __restrict__ dst,
                                             const int32_t* __restrict__ offsets,
                                             int32_t* __restrict__ edge_ids,
                                             int N, int E) {
    int v = blockIdx.x;
    if (v >= N) return;
    int write_base = offsets[v];
    int lane = vprot_lane_id();
    int wid = vprot_warp_id();
    int nwarps = vprot_num_warps();
    __shared__ int s_wave_totals[kMaxWavesPerBlock];
    __shared__ int s_wave_offsets[kMaxWavesPerBlock];
    __shared__ int s_chunk_total;

    for (int base = 0; base < E; base += blockDim.x) {
        int e = base + threadIdx.x;
        int pred = (e < E && dst[e] == v) ? 1 : 0;
        uint64_t mask = vprot_ballot(pred);
        uint64_t lower_mask = (lane == 0) ? 0ULL : ((1ULL << lane) - 1ULL);
        int lane_rank = __popcll(mask & lower_mask);
        int wave_total = __popcll(mask);
        if (lane == 0) s_wave_totals[wid] = wave_total;
        __syncthreads();
        if (threadIdx.x == 0) {
            int acc = 0;
            for (int w = 0; w < nwarps; ++w) {
                s_wave_offsets[w] = acc;
                acc += s_wave_totals[w];
            }
            s_chunk_total = acc;
        }
        __syncthreads();
        if (pred) {
            edge_ids[write_base + s_wave_offsets[wid] + lane_rank] = e;
        }
        write_base += s_chunk_total;
        __syncthreads();
    }
}

RadialMLPWeights bind_radial(const WeightSlab& slab, const std::string& p) {
    RadialMLPWeights r{};
    r.w0 = slab.f32(p + "radial_func.net.0.weight");
    r.b0 = slab.f32(p + "radial_func.net.0.bias");
    r.ln0_w = slab.f32(p + "radial_func.net.1.weight");
    r.ln0_b = slab.f32(p + "radial_func.net.1.bias");
    r.w1 = slab.f32(p + "radial_func.net.3.weight");
    r.b1 = slab.f32(p + "radial_func.net.3.bias");
    r.ln1_w = slab.f32(p + "radial_func.net.4.weight");
    r.ln1_b = slab.f32(p + "radial_func.net.4.bias");
    r.w2 = slab.f32(p + "radial_func.net.6.weight");
    return r;
}

}  // namespace

SE3Weights bind_se3_weights(const WeightSlab& slab, const std::string& prefix, const SE3Config& cfg) {
    SE3Weights w{};
    std::string g0 = prefix + "graph_modules.0.";
    w.kv_in0 = bind_radial(slab, g0 + "to_key_value.conv_in.0.");
    w.kv_in1 = bind_radial(slab, g0 + "to_key_value.conv_in.1.");
    w.q_w0 = slab.f32(g0 + "to_query.weights.0");
    w.q_w1 = slab.f32(g0 + "to_query.weights.1");
    w.proj_w0 = slab.f32(g0 + "project.weights.0");
    w.proj_w1 = slab.f32(g0 + "project.weights.1");

    std::string g1 = prefix + "graph_modules.1.";
    w.gn_w = slab.f32(g1 + "group_norm.weight");
    w.gn_b = slab.f32(g1 + "group_norm.bias");

    std::string g2 = prefix + "graph_modules.2.";
    if (cfg.final_layer == FinalLayerMode::LIN) {
        w.fin_lin_w0 = slab.f32(g2 + "weights.0");
        w.fin_lin_w1 = slab.f32(g2 + "weights.1");
    } else {
        w.fin_conv_out0 = bind_radial(slab, g2 + "conv_out.0.");
        w.fin_conv_out1 = bind_radial(slab, g2 + "conv_out.1.");
        w.fin_self_w0 = slab.f32(g2 + "to_kernel_self.0");
        w.fin_self_w1 = slab.f32(g2 + "to_kernel_self.1");
    }
    return w;
}

void build_dst_csr(const int32_t* d_dst, int N, int E,
                   int32_t* d_dst_offsets, int32_t* d_dst_edge_ids,
                   DeviceArena& scratch, cudaStream_t stream) {
    if (N <= 0) {
        CUDA_CHECK(cudaMemsetAsync(d_dst_offsets, 0, sizeof(int32_t), stream));
        return;
    }
    int32_t* counts = scratch.alloc<int32_t>(N);
    if (E > 0) {
        count_dst_det_kernel<<<N, 256, 0, stream>>>(d_dst, counts, N, E);
    } else {
        CUDA_CHECK(cudaMemsetAsync(counts, 0, N * sizeof(int32_t), stream));
    }
    exclusive_scan_small_kernel<<<1, 1, 0, stream>>>(counts, d_dst_offsets, N);
    if (E > 0) {
        scatter_dst_edges_det_kernel<<<N, 256, 0, stream>>>(d_dst, d_dst_offsets, d_dst_edge_ids, N, E);
    }
}

void build_full_graph_dst_csr(int N, int32_t* d_dst_offsets, int32_t* d_dst_edge_ids, cudaStream_t stream) {
    int total = std::max(N + 1, N * std::max(N - 1, 0));
    if (total > 0) {
        build_full_graph_dst_csr_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            d_dst_offsets, d_dst_edge_ids, N);
    }
}

void compute_se3_basis_deg1(const float* d_rel_pos, int E,
                            float* d_basis_in0,
                            float* d_basis_in1,
                            float* d_basis_out0,
                            float* d_basis_out1,
                            cudaStream_t stream,
                            bool fast_fp32_basis) {
    if (E <= 0) return;
    if (fast_fp32_basis) {
        compute_se3_basis_deg1_f32_kernel<<<(E + 255) / 256, 256, 0, stream>>>(
            d_rel_pos, E, d_basis_in0, d_basis_in1, d_basis_out0, d_basis_out1);
    } else {
        compute_se3_basis_deg1_kernel<<<(E + 255) / 256, 256, 0, stream>>>(
            d_rel_pos, E, d_basis_in0, d_basis_in1, d_basis_out0, d_basis_out1);
    }
}

void se3_transformer_forward_f32(
    cublasHandle_t cublas,
    cudaStream_t stream,
    const SE3Config& cfg,
    const SE3Weights& w,
    const SE3Graph& graph,
    const float* d_x0,
    const float* d_x1,
    const float* d_e0,
    float* d_out0,
    float* d_out1,
    DeviceArena& scratch,
    const BF16Shadow* bf16) {
    int N = graph.N;
    int E = graph.E;
    int C_hid = cfg.num_channels;
    int C_val = C_hid / cfg.channels_div;
    int E_in = cfg.edge_dim + 1;
    int mid = cfg.mid_dim;
    int d_head = (C_val / cfg.num_heads) * 4;
    bool use_fast = (bf16 != nullptr && bf16->active());
    bool use_factorized = use_fast && (mid == 32) && (cfg.l1_in <= 4) && (d_head <= 32);

    float* d_inv_edge = scratch.alloc<float>(static_cast<size_t>(std::max(E, 1)) * E_in);
    if (E > 0) {
        populate_edge_features_kernel<<<(E + 255) / 256, 256, 0, stream>>>(
            d_e0, graph.d_rel_pos, d_inv_edge, E, cfg.edge_dim, static_cast<int>(cfg.populate_edge));
    }

    __half* d_kv_f16 = use_factorized ? scratch.alloc<__half>(static_cast<size_t>(std::max(E, 1)) * (2 * C_val) * 4) : nullptr;
    float* d_kv = use_factorized ? nullptr : scratch.alloc<float>(static_cast<size_t>(std::max(E, 1)) * (2 * C_val) * 4);
    __hip_bfloat16* d_inv_edge_all_bf16 = nullptr;

    if (use_factorized) {
        d_inv_edge_all_bf16 = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(std::max(E, 1)) * E_in);
        if (E > 0) {
            launch_cast_f32_to_bf16(d_inv_edge, d_inv_edge_all_bf16, static_cast<size_t>(E) * E_in, stream);
            ArenaScope s_kv(scratch);
            float* d_T0 = scratch.alloc<float>(static_cast<size_t>(N) * (2 * C_val) * 2 * mid);
            size_t tot_t0 = static_cast<size_t>(N) * (2 * C_val) * 2 * mid;
            factorize_se3_in0_kernel<<<(tot_t0 + 255) / 256, 256, 0, stream>>>(
                d_x0, w.kv_in0.w2, d_T0, N, cfg.l0_in, 2 * C_val, mid);

            float* d_mlp1 = scratch.alloc<float>(static_cast<size_t>(E) * mid);
            __hip_bfloat16* d_mlp2 = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(E) * mid);
            __hip_bfloat16* d_hid0 = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(E) * mid);
            __hip_bfloat16* d_hid1 = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(E) * mid);

            run_radial_mlp_hid_bf16(cublas, stream, d_inv_edge_all_bf16, w.kv_in0, *bf16, d_hid0, E, E_in, mid, d_mlp1, d_mlp2);
            run_radial_mlp_hid_bf16(cublas, stream, d_inv_edge_all_bf16, w.kv_in1, *bf16, d_hid1, E, E_in, mid, d_mlp1, d_mlp2);

            int blocks_kv = (E + 3) / 4;
            fused_se3_kv01_warp_kernel<<<blocks_kv, 128, 0, stream>>>(
                d_T0, d_x1, w.kv_in1.w2, d_hid0, d_hid1,
                graph.d_src, graph.d_rel_pos, d_kv_f16, E, 2 * C_val, cfg.l1_in);
        }
    } else {
        ArenaScope s_kv(scratch);
        constexpr int kEdgeChunk = 32768;
        int chunk_cap = std::min(std::max(E, 1), kEdgeChunk);
        int rw0_dim = (2 * C_val) * cfg.l0_in * 2;
        int rw1_dim = (2 * C_val) * cfg.l1_in * 4;
        int rw_max = std::max(rw0_dim, rw1_dim);

        float* d_b_in0 = scratch.alloc<float>(static_cast<size_t>(chunk_cap) * 8);
        float* d_b_in1 = scratch.alloc<float>(static_cast<size_t>(chunk_cap) * 48);
        float* d_mlp1 = scratch.alloc<float>(static_cast<size_t>(chunk_cap) * mid);
        float* d_mlp2 = scratch.alloc<float>(static_cast<size_t>(chunk_cap) * mid);
        float* d_rw = scratch.alloc<float>(static_cast<size_t>(chunk_cap) * rw_max);
        __hip_bfloat16* d_inv_edge_c_bf16 = use_fast ? scratch.alloc<__hip_bfloat16>(static_cast<size_t>(chunk_cap) * E_in) : nullptr;
        __hip_bfloat16* d_mlp2_bf16 = reinterpret_cast<__hip_bfloat16*>(d_mlp2);

        for (int e0_idx = 0; e0_idx < E; e0_idx += kEdgeChunk) {
            int ec = std::min(kEdgeChunk, E - e0_idx);
            compute_se3_basis_deg1(graph.d_rel_pos + static_cast<size_t>(e0_idx) * 3, ec,
                                   d_b_in0, d_b_in1, nullptr, nullptr, stream, use_fast);

            const float* inv_e_c = d_inv_edge + static_cast<size_t>(e0_idx) * E_in;
            if (use_fast) {
                launch_cast_f32_to_bf16(inv_e_c, d_inv_edge_c_bf16, static_cast<size_t>(ec) * E_in, stream);
            }
            const int32_t* src_c = graph.d_src + e0_idx;
            float* kv_c = d_kv + static_cast<size_t>(e0_idx) * (2 * C_val) * 4;

            if (use_fast) {
                run_radial_mlp_bf16(cublas, stream, d_inv_edge_c_bf16, w.kv_in0, *bf16, d_rw, ec, E_in, mid, rw0_dim, d_mlp1, d_mlp2_bf16);
            } else {
                run_radial_mlp_f32(cublas, stream, inv_e_c, w.kv_in0, d_rw, ec, E_in, mid, rw0_dim, d_mlp1, d_mlp2);
            }
            int tot_kv = ec * (2 * C_val) * 4;
            versatile_conv_single_deg_kernel<<<(tot_kv + 255) / 256, 256, 0, stream>>>(
                d_x0, src_c, d_rw, d_b_in0, kv_c, ec, cfg.l0_in, 2 * C_val, 1, 2, 4, false);

            if (use_fast) {
                run_radial_mlp_bf16(cublas, stream, d_inv_edge_c_bf16, w.kv_in1, *bf16, d_rw, ec, E_in, mid, rw1_dim, d_mlp1, d_mlp2_bf16);
            } else {
                run_radial_mlp_f32(cublas, stream, inv_e_c, w.kv_in1, d_rw, ec, E_in, mid, rw1_dim, d_mlp1, d_mlp2);
            }
            versatile_conv_single_deg_kernel<<<(tot_kv + 255) / 256, 256, 0, stream>>>(
                d_x1, src_c, d_rw, d_b_in1, kv_c, ec, cfg.l1_in, 2 * C_val, 3, 4, 4, true);
        }
    }

    float* d_q0 = scratch.alloc<float>(N * C_val);
    float* d_q1 = scratch.alloc<float>(N * C_val * 3);
    float* d_Q = scratch.alloc<float>(N * C_val * 4);
    linear_se3_kernel<<<(N * C_val + 255) / 256, 256, 0, stream>>>(d_x0, w.q_w0, d_q0, N, cfg.l0_in, C_val, 1);
    linear_se3_kernel<<<(N * C_val * 3 + 255) / 256, 256, 0, stream>>>(d_x1, w.q_w1, d_q1, N, cfg.l1_in, C_val, 3);
    fuse_q01_kernel<<<(N * C_val + 255) / 256, 256, 0, stream>>>(d_q0, d_q1, d_Q, N, C_val);

    float* d_z0 = scratch.alloc<float>(N * C_val);
    float* d_z1 = scratch.alloc<float>(N * C_val * 3);
    if (use_factorized) {
        fused_attention_se3_online_f16_kernel<<<N * cfg.num_heads, 128, 0, stream>>>(
            d_kv_f16, d_Q, graph.d_dst_offsets, graph.d_dst_edge_ids, d_z0, d_z1, N, C_val, cfg.num_heads);
    } else if (use_fast && d_head <= 32) {
        fused_attention_se3_online_kernel<<<N * cfg.num_heads, 128, 0, stream>>>(
            d_kv, d_Q, graph.d_dst_offsets, graph.d_dst_edge_ids, d_z0, d_z1, N, C_val, cfg.num_heads);
    } else {
        fused_attention_se3_kernel<<<N * cfg.num_heads, 128, 0, stream>>>(
            d_kv, d_Q, graph.d_dst_offsets, graph.d_dst_edge_ids, d_z0, d_z1, N, C_val, cfg.num_heads);
    }

    int cat0 = C_val + cfg.l0_in;
    int cat1 = C_val + cfg.l1_in;
    float* d_cat0 = scratch.alloc<float>(N * cat0);
    float* d_cat1 = scratch.alloc<float>(N * cat1 * 3);
    float* d_h0 = scratch.alloc<float>(N * C_hid);
    float* d_h1 = scratch.alloc<float>(N * C_hid * 3);

    concat_channels_kernel<<<(N * cat0 + 255) / 256, 256, 0, stream>>>(d_z0, d_x0, d_cat0, N, C_val, cfg.l0_in, 1);
    concat_channels_kernel<<<(N * cat1 * 3 + 255) / 256, 256, 0, stream>>>(d_z1, d_x1, d_cat1, N, C_val, cfg.l1_in, 3);

    linear_se3_kernel<<<(N * C_hid + 255) / 256, 256, 0, stream>>>(d_cat0, w.proj_w0, d_h0, N, cat0, C_hid, 1);
    linear_se3_kernel<<<(N * C_hid * 3 + 255) / 256, 256, 0, stream>>>(d_cat1, w.proj_w1, d_h1, N, cat1, C_hid, 3);

    int threads = 64;
    while (threads < C_hid && threads < 256) threads <<= 1;
    size_t smem_bytes = (2 * C_hid + threads) * sizeof(float);
    norm_se3_deg1_kernel<<<N, threads, smem_bytes, stream>>>(d_h0, d_h1, w.gn_w, w.gn_b, N, C_hid);

    if (cfg.final_layer == FinalLayerMode::LIN) {
        linear_se3_kernel<<<(N * cfg.l0_out + 255) / 256, 256, 0, stream>>>(
            d_h0, w.fin_lin_w0, d_out0, N, C_hid, cfg.l0_out, 1);
        linear_se3_kernel<<<(N * cfg.l1_out * 3 + 255) / 256, 256, 0, stream>>>(
            d_h1, w.fin_lin_w1, d_out1, N, C_hid, cfg.l1_out, 3);
    } else {
        float* d_eout0 = scratch.alloc<float>(static_cast<size_t>(std::max(E, 1)) * cfg.l0_out);
        float* d_eout1 = scratch.alloc<float>(static_cast<size_t>(std::max(E, 1)) * cfg.l1_out * 3);

        if (use_factorized) {
            if (E > 0) {
                ArenaScope s_fin(scratch);
                float* d_Tf0 = scratch.alloc<float>(static_cast<size_t>(N) * cfg.l0_out * 4 * mid);
                float* d_Tf1 = scratch.alloc<float>(static_cast<size_t>(N) * cfg.l1_out * 10 * mid);
                size_t tot_tf0 = static_cast<size_t>(N) * cfg.l0_out * 4 * mid;
                size_t tot_tf1 = static_cast<size_t>(N) * cfg.l1_out * 10 * mid;
                factorize_se3_fin0_kernel<<<(tot_tf0 + 255) / 256, 256, 0, stream>>>(
                    d_h0, d_h1, w.fin_conv_out0.w2, d_Tf0, N, C_hid, cfg.l0_out, mid);
                factorize_se3_fin1_kernel<<<(tot_tf1 + 255) / 256, 256, 0, stream>>>(
                    d_h0, d_h1, w.fin_conv_out1.w2, d_Tf1, N, C_hid, cfg.l1_out, mid);

                float* d_mlp1 = scratch.alloc<float>(static_cast<size_t>(E) * mid);
                __hip_bfloat16* d_mlp2 = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(E) * mid);
                __hip_bfloat16* d_hid0 = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(E) * mid);
                __hip_bfloat16* d_hid1 = scratch.alloc<__hip_bfloat16>(static_cast<size_t>(E) * mid);

                run_radial_mlp_hid_bf16(cublas, stream, d_inv_edge_all_bf16, w.fin_conv_out0, *bf16, d_hid0, E, E_in, mid, d_mlp1, d_mlp2);
                run_radial_mlp_hid_bf16(cublas, stream, d_inv_edge_all_bf16, w.fin_conv_out1, *bf16, d_hid1, E, E_in, mid, d_mlp1, d_mlp2);

                int blocks_fin = (E + 3) / 4;
                fused_se3_fin_conv_warp_kernel<<<blocks_fin, 128, 0, stream>>>(
                    d_Tf0, d_Tf1, d_hid0, d_hid1, graph.d_src, graph.d_rel_pos,
                    d_eout0, d_eout1, E, cfg.l0_out, cfg.l1_out);
            }
        } else {
            ArenaScope s_fin(scratch);
            constexpr int kEdgeChunk = 32768;
            int chunk_cap = std::min(std::max(E, 1), kEdgeChunk);
            int rw_f0 = cfg.l0_out * C_hid * 2;
            int rw_f1 = cfg.l1_out * C_hid * 4;
            int rw_max = std::max(rw_f0, rw_f1);

            float* d_b_out0 = scratch.alloc<float>(static_cast<size_t>(chunk_cap) * 8);
            float* d_b_out1 = scratch.alloc<float>(static_cast<size_t>(chunk_cap) * 48);
            float* d_mlp1 = scratch.alloc<float>(static_cast<size_t>(chunk_cap) * mid);
            float* d_mlp2 = scratch.alloc<float>(static_cast<size_t>(chunk_cap) * mid);
            float* d_rw = scratch.alloc<float>(static_cast<size_t>(chunk_cap) * rw_max);
            __hip_bfloat16* d_inv_edge_c_bf16 = use_fast ? scratch.alloc<__hip_bfloat16>(static_cast<size_t>(chunk_cap) * E_in) : nullptr;
            __hip_bfloat16* d_mlp2_bf16 = reinterpret_cast<__hip_bfloat16*>(d_mlp2);

            for (int e0_idx = 0; e0_idx < E; e0_idx += kEdgeChunk) {
                int ec = std::min(kEdgeChunk, E - e0_idx);
                compute_se3_basis_deg1(graph.d_rel_pos + static_cast<size_t>(e0_idx) * 3, ec,
                                       nullptr, nullptr, d_b_out0, d_b_out1, stream, use_fast);

                const float* inv_e_c = d_inv_edge + static_cast<size_t>(e0_idx) * E_in;
                if (use_fast) {
                    launch_cast_f32_to_bf16(inv_e_c, d_inv_edge_c_bf16, static_cast<size_t>(ec) * E_in, stream);
                }
                const int32_t* src_c = graph.d_src + e0_idx;

                if (use_fast) {
                    run_radial_mlp_bf16(cublas, stream, d_inv_edge_c_bf16, w.fin_conv_out0, *bf16, d_rw, ec, E_in, mid, rw_f0, d_mlp1, d_mlp2_bf16);
                } else {
                    run_radial_mlp_f32(cublas, stream, inv_e_c, w.fin_conv_out0, d_rw, ec, E_in, mid, rw_f0, d_mlp1, d_mlp2);
                }
                int tot0 = ec * cfg.l0_out;
                versatile_conv_fused_in_kernel<<<(tot0 + 255) / 256, 256, 0, stream>>>(
                    d_h0, d_h1, src_c, d_rw, d_b_out0,
                    d_eout0 + static_cast<size_t>(e0_idx) * cfg.l0_out,
                    ec, C_hid, cfg.l0_out, 2, 1);

                if (use_fast) {
                    run_radial_mlp_bf16(cublas, stream, d_inv_edge_c_bf16, w.fin_conv_out1, *bf16, d_rw, ec, E_in, mid, rw_f1, d_mlp1, d_mlp2_bf16);
                } else {
                    run_radial_mlp_f32(cublas, stream, inv_e_c, w.fin_conv_out1, d_rw, ec, E_in, mid, rw_f1, d_mlp1, d_mlp2);
                }
                int tot1 = ec * cfg.l1_out * 3;
                versatile_conv_fused_in_kernel<<<(tot1 + 255) / 256, 256, 0, stream>>>(
                    d_h0, d_h1, src_c, d_rw, d_b_out1,
                    d_eout1 + static_cast<size_t>(e0_idx) * cfg.l1_out * 3,
                    ec, C_hid, cfg.l1_out, 4, 3);
            }
        }

        float* d_self0 = scratch.alloc<float>(N * cfg.l0_out);
        float* d_self1 = scratch.alloc<float>(N * cfg.l1_out * 3);
        linear_se3_kernel<<<(N * cfg.l0_out + 255) / 256, 256, 0, stream>>>(
            d_h0, w.fin_self_w0, d_self0, N, C_hid, cfg.l0_out, 1);
        linear_se3_kernel<<<(N * cfg.l1_out * 3 + 255) / 256, 256, 0, stream>>>(
            d_h1, w.fin_self_w1, d_self1, N, C_hid, cfg.l1_out, 3);

        conv_se3_pool_self_kernel<<<(N * cfg.l0_out + 255) / 256, 256, 0, stream>>>(
            d_eout0, d_self0, graph.d_dst_offsets, graph.d_dst_edge_ids, d_out0, N, cfg.l0_out, 1);
        conv_se3_pool_self_kernel<<<(N * cfg.l1_out * 3 + 255) / 256, 256, 0, stream>>>(
            d_eout1, d_self1, graph.d_dst_offsets, graph.d_dst_edge_ids, d_out1, N, cfg.l1_out, 3);
    }
}

}  // namespace rfantibody
}  // namespace vprot
