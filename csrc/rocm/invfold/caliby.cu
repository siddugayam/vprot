#include "caliby.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace vprot {
namespace invfold {

namespace {

// ============================================================================
// Caliby CUDA Kernels (TokenFeatures, MPNN Enc/Dec, GraphPotts, DLMC + LCP)
// ============================================================================

__device__ __forceinline__ float caliby_rbf_bin(float dist, int b, int num_rbf) {
    float mu = 2.0f + static_cast<float>(b) * (20.0f / static_cast<float>(num_rbf - 1));
    float inv_sigma = static_cast<float>(num_rbf) / 20.0f;
    float z = (dist - mu) * inv_sigma;
    return expf(-(z * z));
}

// Compute edge feature tile [count, edge_in] for edges e_start .. e_start + count - 1
// Supports ca_only, model_version=0 (23x23 pairwise RBF), and model_version=1 (5x5 bb+Cb + 4x10 bb-sc).
__global__ void caliby_build_edge_tile_kernel(
    const float* __restrict__ X14,        // [L, 14, 3] (masked atoms already replaced with CA)
    const float* __restrict__ Cb,         // [L, 3] (virtual Cb for model_version==1, else nullptr)
    const int32_t* __restrict__ E_idx,    // [L, K]
    const int32_t* __restrict__ res_idx,  // [L] (effective residue index)
    const int32_t* __restrict__ ch_lbl,   // [L] (chain labels; all 0 if !use_multichain)
    const float* __restrict__ pos_w,      // [num_pos, 66]
    const float* __restrict__ pos_b,      // [num_pos]
    float* __restrict__ out_tile,         // [count, edge_in]
    int L, int K, int e_start, int count,
    int num_pos, int num_rbf, int edge_in,
    int model_version, bool ca_only) {
    int e_local = blockIdx.x;
    if (e_local >= count) return;
    int e = e_start + e_local;
    int i = e / K;
    int j = E_idx[e];

    float* dst = out_tile + static_cast<size_t>(e_local) * edge_in;

    // 1. Positional encoding lookup (bin in 0..65)
    int same_chain = (ch_lbl[i] == ch_lbl[j]) ? 1 : 0;
    int off = res_idx[i] - res_idx[j] + 32;
    if (off < 0) off = 0;
    if (off > 64) off = 64;
    int bin = same_chain ? off : 65;

    for (int p = threadIdx.x; p < num_pos; p += blockDim.x) {
        dst[p] = pos_w[p * 66 + bin] + pos_b[p];
    }

    // 2. Pairwise RBFs
    const float* Xi = X14 + static_cast<size_t>(i) * 42;
    const float* Xj = X14 + static_cast<size_t>(j) * 42;
    float* rbf_dst = dst + num_pos;

    if (ca_only) {
        if (threadIdx.x < num_rbf) {
            float dx = Xi[3] - Xj[3];
            float dy = Xi[4] - Xj[4];
            float dz = Xi[5] - Xj[5];
            float d = sqrtf(dx * dx + dy * dy + dz * dz + 1e-6f);
            rbf_dst[threadIdx.x] = caliby_rbf_bin(d, threadIdx.x, num_rbf);
        }
    } else if (model_version == 0) {
        // 23 x 23 = 529 pairs; slots 14..22 equal CA (slot 1)
        int total_rbf = 529 * num_rbf;
        for (int idx = threadIdx.x; idx < total_rbf; idx += blockDim.x) {
            int pair = idx / num_rbf;
            int b = idx % num_rbf;
            int a1 = pair / 23;
            int a2 = pair % 23;
            int s1 = (a1 < 14) ? a1 : 1;
            int s2 = (a2 < 14) ? a2 : 1;
            float dx = Xi[s1 * 3 + 0] - Xj[s2 * 3 + 0];
            float dy = Xi[s1 * 3 + 1] - Xj[s2 * 3 + 1];
            float dz = Xi[s1 * 3 + 2] - Xj[s2 * 3 + 2];
            float d = sqrtf(dx * dx + dy * dy + dz * dz + 1e-6f);
            rbf_dst[idx] = caliby_rbf_bin(d, b, num_rbf);
        }
    } else {
        // model_version >= 1: 5x5 (N,CA,C,O,Cb) + 4x10 (N,CA,C,O x 4..13) = 65 pairs
        int total_rbf = 65 * num_rbf;
        const float* Cbi = Cb + static_cast<size_t>(i) * 3;
        const float* Cbj = Cb + static_cast<size_t>(j) * 3;
        for (int idx = threadIdx.x; idx < total_rbf; idx += blockDim.x) {
            int pair = idx / num_rbf;
            int b = idx % num_rbf;
            float ax, ay, az, bx, by, bz;
            if (pair < 25) {
                int a1 = pair / 5;
                int a2 = pair % 5;
                if (a1 < 4) { ax = Xi[a1 * 3 + 0]; ay = Xi[a1 * 3 + 1]; az = Xi[a1 * 3 + 2]; }
                else { ax = Cbi[0]; ay = Cbi[1]; az = Cbi[2]; }
                if (a2 < 4) { bx = Xj[a2 * 3 + 0]; by = Xj[a2 * 3 + 1]; bz = Xj[a2 * 3 + 2]; }
                else { bx = Cbj[0]; by = Cbj[1]; bz = Cbj[2]; }
            } else {
                int p2 = pair - 25;
                int a1 = p2 / 10;       // 0..3
                int a2 = 4 + (p2 % 10); // 4..13
                ax = Xi[a1 * 3 + 0]; ay = Xi[a1 * 3 + 1]; az = Xi[a1 * 3 + 2];
                bx = Xj[a2 * 3 + 0]; by = Xj[a2 * 3 + 1]; bz = Xj[a2 * 3 + 2];
            }
            float dx = ax - bx, dy = ay - by, dz = az - bz;
            float d = sqrtf(dx * dx + dy * dy + dz * dz + 1e-6f);
            rbf_dst[idx] = caliby_rbf_bin(d, b, num_rbf);
        }
    }

    // 3. token_bonds = 0.0f for polymer residues
    if (threadIdx.x == 0) {
        dst[edge_in - 1] = 0.0f;
    }
}

// Compute h_S[i, c] = W_s[c, tok[i]] (since restype is one-hot and W_s has no bias)
__global__ void caliby_embed_seq_kernel(const int32_t* __restrict__ tok,
                                        const float* __restrict__ W_s,
                                        float* __restrict__ h_S,
                                        int L, int C, int n_tokens) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * C;
    if (idx < total) {
        int i = static_cast<int>(idx / C);
        int c = static_cast<int>(idx % C);
        int t = tok[i];
        h_S[idx] = W_s[static_cast<size_t>(c) * n_tokens + t];
    }
}

// Assemble [h_V[i], h_E[i,k], h_V[E_idx[i,k]]] -> [L, K, 3*C] (encoder)
__global__ void caliby_cat_enc_ev_kernel(const float* __restrict__ h_V,
                                         const float* __restrict__ h_E,
                                         const int32_t* __restrict__ E_idx,
                                         float* __restrict__ out,
                                         int L, int K, int C) {
    size_t e = blockIdx.x;
    size_t total_e = static_cast<size_t>(L) * K;
    if (e >= total_e) return;
    int i = static_cast<int>(e / K);
    int j = E_idx[e];
    float* dst = out + e * static_cast<size_t>(3 * C);
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        dst[c] = h_V[static_cast<size_t>(i) * C + c];
        dst[C + c] = h_E[e * C + c];
        dst[2 * C + c] = h_V[static_cast<size_t>(j) * C + c];
    }
}

// Assemble initial h_ESV[i, k] = [h_E[i, k], h_S[j], h_V[j]] -> [L, K, 3*C]
__global__ void caliby_build_h_esv_kernel(const float* __restrict__ h_E,
                                          const float* __restrict__ h_S,
                                          const float* __restrict__ h_V,
                                          const int32_t* __restrict__ E_idx,
                                          float* __restrict__ h_ESV,
                                          int L, int K, int C) {
    size_t e = blockIdx.x;
    size_t total_e = static_cast<size_t>(L) * K;
    if (e >= total_e) return;
    int j = E_idx[e];
    float* dst = h_ESV + e * static_cast<size_t>(3 * C);
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        dst[c] = h_E[e * C + c];
        dst[C + c] = h_S[static_cast<size_t>(j) * C + c];
        dst[2 * C + c] = h_V[static_cast<size_t>(j) * C + c];
    }
}

// Assemble [h_V[i], h_ESV[i, k]] -> [L, K, 4*C] (decoder node update)
__global__ void caliby_cat_dec_node_kernel(const float* __restrict__ h_V,
                                           const float* __restrict__ h_ESV,
                                           float* __restrict__ out,
                                           int L, int K, int C) {
    size_t e = blockIdx.x;
    size_t total_e = static_cast<size_t>(L) * K;
    if (e >= total_e) return;
    int i = static_cast<int>(e / K);
    int E_dim = 3 * C;
    float* dst = out + e * static_cast<size_t>(C + E_dim);
    for (int c = threadIdx.x; c < C + E_dim; c += blockDim.x) {
        if (c < C) dst[c] = h_V[static_cast<size_t>(i) * C + c];
        else dst[c] = h_ESV[e * E_dim + (c - C)];
    }
}

// Assemble [h_V[i], h_ESV[i, k], h_V[j]] -> [L, K, 5*C] (decoder edge update)
__global__ void caliby_cat_dec_edge_kernel(const float* __restrict__ h_V,
                                           const float* __restrict__ h_ESV,
                                           const int32_t* __restrict__ E_idx,
                                           float* __restrict__ out,
                                           int L, int K, int C) {
    size_t e = blockIdx.x;
    size_t total_e = static_cast<size_t>(L) * K;
    if (e >= total_e) return;
    int i = static_cast<int>(e / K);
    int j = E_idx[e];
    int E_dim = 3 * C;
    float* dst = out + e * static_cast<size_t>(2 * C + E_dim);
    for (int c = threadIdx.x; c < 2 * C + E_dim; c += blockDim.x) {
        if (c < C) dst[c] = h_V[static_cast<size_t>(i) * C + c];
        else if (c < C + E_dim) dst[c] = h_ESV[e * E_dim + (c - C)];
        else dst[c] = h_V[static_cast<size_t>(j) * C + (c - C - E_dim)];
    }
}

// Sum neighbor messages [L, K, C] (with optional mask_2d [L, K]) divided by scale (30.0f) -> dh[L, C]
__global__ void caliby_sum_messages_kernel(const float* __restrict__ msg,
                                           const float* __restrict__ mask_2d,
                                           float* __restrict__ dh,
                                           int L, int K, int C, float inv_scale) {
    int i = blockIdx.x;
    if (i >= L) return;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            size_t e = static_cast<size_t>(i) * K + k;
            float m = mask_2d ? mask_2d[e] : 1.0f;
            acc += m * msg[e * C + c];
        }
        dh[static_cast<size_t>(i) * C + c] = acc * inv_scale;
    }
}

// Scale rows by per-row scalar mask * scale: out[r, c] = (scale * mask[r]) * out[r, c]
__global__ void caliby_scale_rows_kernel(float* __restrict__ x,
                                         const float* __restrict__ mask,
                                         float scale,
                                         int rows, int cols) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * cols;
    if (idx < total) {
        int r = static_cast<int>(idx / cols);
        x[idx] *= scale * mask[r];
    }
}

// Zero-sum gauge on h [L, S]: h[i, a] -= mean_a(h[i, :])
__global__ void caliby_zero_sum_h_kernel(float* __restrict__ h, int L, int S) {
    int i = blockIdx.x;
    if (i >= L) return;
    float* hr = h + static_cast<size_t>(i) * S;
    __shared__ float s_mean;
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int a = 0; a < S; ++a) sum += hr[a];
        s_mean = sum / static_cast<float>(S);
    }
    __syncthreads();
    float mean = s_mean;
    for (int a = threadIdx.x; a < S; a += blockDim.x) hr[a] -= mean;
}

// Zero-sum gauge on J [E, S, S]: J[a,b] = J[a,b] - mean_b - mean_a + mean_ab
__global__ void caliby_zero_sum_J_kernel(float* __restrict__ J, int E, int S) {
    int e = blockIdx.x;
    if (e >= E) return;
    float* M = J + static_cast<size_t>(e) * S * S;
    __shared__ float row_mean[32];
    __shared__ float col_mean[32];
    __shared__ float all_mean;
    int tid = threadIdx.x;
    if (tid < S) {
        float rs = 0.0f, cs = 0.0f;
        for (int k = 0; k < S; ++k) {
            rs += M[tid * S + k];
            cs += M[k * S + tid];
        }
        row_mean[tid] = rs / static_cast<float>(S);
        col_mean[tid] = cs / static_cast<float>(S);
    }
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < S; ++k) tot += row_mean[k];
        all_mean = tot / static_cast<float>(S);
    }
    __syncthreads();
    for (int idx = tid; idx < S * S; idx += blockDim.x) {
        int a = idx / S;
        int b = idx % S;
        M[idx] = M[idx] - row_mean[a] - col_mean[b] + all_mean;
    }
}

// Symmetrize J and slice from 32-state AF3 to 22-state Potts simultaneously!
// Potts indices in AF3 space: 0..20 -> 0..20, 21 -> 31 (<G>).
__global__ void caliby_symmetrize_and_slice_J_kernel(
    const float* __restrict__ J_full,      // [L, K, 32, 32]
    const int32_t* __restrict__ rev_edge,  // [L * K] flat index of reverse edge (or -1)
    const float* __restrict__ mask_ji,     // [L * K]
    float* __restrict__ J_potts,           // [L, K, 22, 22]
    int E, bool symmetric_J) {
    int e = blockIdx.x;
    if (e >= E) return;
    int rev = rev_edge[e];
    float mji = mask_ji[e];
    const float* Jij = J_full + static_cast<size_t>(e) * 1024;
    const float* Jji = (rev >= 0) ? (J_full + static_cast<size_t>(rev) * 1024) : nullptr;
    float* dst = J_potts + static_cast<size_t>(e) * 484;  // 22 * 22 = 484

    for (int idx = threadIdx.x; idx < 484; idx += blockDim.x) {
        int a = idx / 22;
        int b = idx % 22;
        int af3_a = (a < 21) ? a : 31;
        int af3_b = (b < 21) ? b : 31;
        float val = Jij[af3_a * 32 + af3_b];
        if (symmetric_J) {
            float rev_val = (Jji != nullptr) ? Jji[af3_b * 32 + af3_a] : 0.0f;
            val = 0.5f * mji * (val + rev_val);
        }
        dst[idx] = val;
    }
}

__global__ void caliby_slice_h_kernel(const float* __restrict__ h_full,
                                      float* __restrict__ h_potts,
                                      int L) {
    int i = blockIdx.x;
    if (i >= L) return;
    int a = threadIdx.x;
    if (a < 22) {
        int af3_a = (a < 21) ? a : 31;
        h_potts[static_cast<size_t>(i) * 22 + a] = h_full[static_cast<size_t>(i) * 32 + af3_a];
    }
}

// ============================================================================
// GPU Batched Potts Energy + LCP Complexity Regularizer + DLMC Sampler Kernels
// ============================================================================

__device__ __forceinline__ float philox_uniform(uint32_t seed, uint32_t step, uint32_t b, uint32_t i) {
    // Fast stateless 3-round SplitMix/PCG hash -> U(0, 1)
    uint64_t x = (static_cast<uint64_t>(seed) << 32) ^ (static_cast<uint64_t>(step) * 0x9e3779b97f4a7c15ULL);
    x ^= (static_cast<uint64_t>(b) * 0xbf58476d1ce4e5b9ULL) ^ (static_cast<uint64_t>(i) * 0x94d049bb133111ebULL);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x = x ^ (x >> 31);
    return static_cast<float>((x >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
}

// Compute local Potts energies U_i[b, i, a] = h[i, a] + sum_k J[i, k, a, S[b, E_idx[i, k]]]
__global__ void potts_local_energy_kernel(const int32_t* __restrict__ S,        // [B, L]
                                          const float* __restrict__ h,          // [L, 22]
                                          const float* __restrict__ J,          // [L, K, 22, 22]
                                          const int32_t* __restrict__ E_idx,    // [L, K]
                                          const float* __restrict__ mask_i,     // [L]
                                          const float* __restrict__ mask_ij,    // [L, K]
                                          float* __restrict__ U_i,              // [B, L, 22]
                                          int B, int L, int K) {
    int bi = blockIdx.x;
    if (bi >= B * L) return;
    int b = bi / L;
    int i = bi % L;
    int a = threadIdx.x;
    if (a >= 22) return;

    float mi = mask_i[i];
    float acc = mi * h[static_cast<size_t>(i) * 22 + a];
    const int32_t* Sb = S + static_cast<size_t>(b) * L;
    for (int k = 0; k < K; ++k) {
        size_t e = static_cast<size_t>(i) * K + k;
        float mij = mask_ij[e];
        if (mij > 0.0f) {
            int j = E_idx[e];
            int sj = Sb[j];
            acc += mij * J[(e * 22 + a) * 22 + sj];
        }
    }
    U_i[static_cast<size_t>(bi) * 22 + a] = acc;
}

// Compute local composition counts N[b, i, 22] and coverage mask for LCP complexity regularization
__global__ void lcp_counts_kernel(const int32_t* __restrict__ S,        // [B, L]
                                  const int32_t* __restrict__ C_chain,  // [L] (>=1 valid, 0 masked)
                                  float* __restrict__ N_counts,         // [B, L, 22]
                                  uint8_t* __restrict__ cov_mask,       // [B, L]
                                  int B, int L, int w, int min_N) {
    int bi = blockIdx.x;
    if (bi >= B * L) return;
    int b = bi / L;
    int i = bi % L;
    int ci = C_chain[i];
    const int32_t* Sb = S + static_cast<size_t>(b) * L;

    float cnt[22];
    for (int a = 0; a < 22; ++a) cnt[a] = 0.0f;
    int half_w = w / 2;
    int total = 0;
    if (ci > 0) {
        for (int kw = 0; kw < w; ++kw) {
            int j = i + kw - half_w;
            // Match chroma complexity.py line 56: (edge_idx > 0) & (edge_idx < L)
            if (j > 0 && j < L && C_chain[j] == ci && C_chain[j] > 0) {
                int sj = Sb[j];
                if (sj >= 0 && sj < 22) {
                    cnt[sj] += 1.0f;
                    ++total;
                }
            }
        }
    }
    float* dst = N_counts + static_cast<size_t>(bi) * 22;
    for (int a = 0; a < 22; ++a) dst[a] = cnt[a];
    cov_mask[bi] = (total > min_N) ? 1 : 0;
}

// Compute exact LCP gradient adjustment and add to U_i[b, i, a] (matching complexity.py lines 114-126 & potts.py line 910-913)
__global__ void lcp_add_grad_kernel(const int32_t* __restrict__ S,        // [B, L]
                                    const int32_t* __restrict__ C_chain,  // [L]
                                    const float* __restrict__ N_counts,   // [B, L, 22]
                                    const uint8_t* __restrict__ cov_mask, // [B, L]
                                    float* __restrict__ U_i,              // [B, L, 22] (updated in place)
                                    int B, int L, int w, float exp_ent_min) {
    int bi = blockIdx.x;
    if (bi >= B * L) return;
    int b = bi / L;
    int i = bi % L;
    int ci = C_chain[i];
    if (ci <= 0) return;

    int a = threadIdx.x;  // 0..21
    if (a >= 22) return;

    int si = S[bi];
    int half_w = w / 2;
    float grad_a = 0.0f;
    constexpr float eps = 1e-11f;

    // In complexity_lcp:
    // For site i, U_ij[i, kw, a] uses window N[j] (for j = i + kw - half_w, where j > 0 && j < L && C[j] == ci)
    // Wait: let's match exact chroma complexity.py lines 116-125:
    // N_neighbors[i, kw] = N[j], mask_ij[i, kw] = (j > 0 && j < L && C[j] == ci && C[i] > 0)
    // N_ij[i, kw, a, c] = max(0, N[j, c] - (c == si ? 1 : 0) + (c == a ? 1 : 0))
    // grad wrt O[i, a] = mask_i[i] * sum_{kw} mask_ij[i, kw] * mask_coverage[j] * U(N_ij[i, kw, a])
    for (int kw = 0; kw < w; ++kw) {
        int j = i + kw - half_w;
        if (j <= 0 || j >= L) continue;
        if (C_chain[j] != ci) continue;
        int bj = b * L + j;
        if (!cov_mask[bj]) continue;
        const float* Nj = N_counts + static_cast<size_t>(bj) * 22;

        float n_tot = 0.0f;
        float vals[22];
        for (int c = 0; c < 22; ++c) {
            float v = Nj[c] - (c == si ? 1.0f : 0.0f) + (c == a ? 1.0f : 0.0f);
            if (v < 0.0f) v = 0.0f;
            vals[c] = v;
            n_tot += v;
        }
        float inv_tot = 1.0f / (n_tot + eps);
        float H = 0.0f;
        for (int c = 0; c < 22; ++c) {
            float p = vals[c] * inv_tot;
            H -= p * logf(p + eps);
        }
        float diff = expf(H) - exp_ent_min;
        if (diff < 0.0f) {
            grad_a += diff * diff;
        }
    }

    __shared__ float s_grad[22];
    s_grad[a] = grad_a;
    __syncthreads();
    // potts.py line 910: U_i_adjustment = U_i_adjustment - U_i_adjustment[si]
    U_i[static_cast<size_t>(bi) * 22 + a] += (grad_a - s_grad[si]);
}

// DLMC transition step kernel (exact match to potts._potts_proposal_dlmc + categorical sample)
__global__ void potts_dlmc_step_kernel(int32_t* __restrict__ S,           // [B, L] (updated in place)
                                       const float* __restrict__ U_i,     // [B, L, 22]
                                       const uint8_t* __restrict__ mut,   // [L] (1 = free to sample)
                                       int B, int L,
                                       float inv_T, float dt,
                                       bool greedy, uint32_t seed, uint32_t step) {
    int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= B * L) return;
    int b = bi / L;
    int i = bi % L;
    if (!mut[i]) return;

    const float* ui = U_i + static_cast<size_t>(bi) * 22;
    int si = S[bi];

    // 1. logP_j = log_softmax(-U_i / T)
    float logits[22];
    float mx = -1e30f;
    for (int a = 0; a < 22; ++a) {
        float lv = -ui[a] * inv_T;
        logits[a] = lv;
        if (lv > mx) mx = lv;
    }
    float sum_e = 0.0f;
    for (int a = 0; a < 22; ++a) sum_e += expf(logits[a] - mx);
    float lse = mx + logf(sum_e);

    float logP[22];
    for (int a = 0; a < 22; ++a) logP[a] = logits[a] - lse;
    float logP_i = logP[si];

    // 2. DLMC transition probabilities (sigmoid balancing function)
    float trans_p[22];
    float p_flip = 0.0f;
    for (int a = 0; a < 22; ++a) {
        if (a == si) {
            trans_p[a] = 0.0f;
            continue;
        }
        float diff = logP[a] - logP_i;
        // logsigmoid(diff) = -log1p(exp(-diff)) (numerically stable)
        float log_q = (diff >= 0.0f) ? (-log1pf(expf(-diff))) : (diff - log1pf(expf(diff)));
        float rate = expf(log_q - logP[a]);
        float p_jump = -expm1f(-dt * rate);
        float p_ij = expf(logP[a]) * p_jump;
        trans_p[a] = p_ij;
        p_flip += p_ij;
    }
    float p_stay = 1.0f - p_flip;
    if (p_stay < 1e-5f) p_stay = 1e-5f;
    trans_p[si] = p_stay;

    if (greedy) {
        int best = si;
        float best_p = -1.0f;
        for (int a = 0; a < 22; ++a) {
            if (trans_p[a] > best_p) {
                best_p = trans_p[a];
                best = a;
            }
        }
        S[bi] = best;
    } else {
        float psum = 0.0f;
        for (int a = 0; a < 22; ++a) psum += trans_p[a];
        float u = philox_uniform(seed, step, static_cast<uint32_t>(b), static_cast<uint32_t>(i)) * psum;
        float cdf = 0.0f;
        int chosen = si;
        for (int a = 0; a < 22; ++a) {
            cdf += trans_p[a];
            if (cdf >= u) {
                chosen = a;
                break;
            }
        }
        S[bi] = chosen;
    }
}

// Compute final total Potts energy U[b] and mean log-pseudolikelihood mean_ll[b]
__global__ void potts_final_score_kernel(const int32_t* __restrict__ S,      // [B, L]
                                         const float* __restrict__ h,        // [L, 22]
                                         const float* __restrict__ U_i,      // [B, L, 22]
                                         const float* __restrict__ mask_i,   // [L]
                                         float* __restrict__ out_U,          // [B]
                                         float* __restrict__ out_ll,         // [B]
                                         int B, int L) {
    int b = blockIdx.x;
    if (b >= B) return;
    double sum_U = 0.0;
    double sum_ll = 0.0;
    int valid_cnt = 0;
    for (int i = 0; i < L; ++i) {
        if (mask_i[i] <= 0.0f) continue;
        int si = S[static_cast<size_t>(b) * L + i];
        const float* ui = U_i + (static_cast<size_t>(b) * L + i) * 22;
        float h_si = mask_i[i] * h[static_cast<size_t>(i) * 22 + si];
        float u_si = ui[si];
        float j_si = u_si - h_si;
        sum_U += static_cast<double>(u_si - 0.5f * j_si);

        // log_softmax(-U_i)[si]
        float mx = -ui[0];
        for (int a = 1; a < 22; ++a) if (-ui[a] > mx) mx = -ui[a];
        double se = 0.0;
        for (int a = 0; a < 22; ++a) se += exp(static_cast<double>(-ui[a] - mx));
        sum_ll += static_cast<double>(-u_si - mx) - log(se);
        ++valid_cnt;
    }
    out_U[b] = static_cast<float>(sum_U);
    out_ll[b] = (valid_cnt > 0) ? static_cast<float>(sum_ll / valid_cnt) : 0.0f;
}

}  // namespace

// ============================================================================
// CalibyEngine Implementation
// ============================================================================

CalibyEngine::CalibyEngine() {
    CUBLAS_CHECK(cublasCreate(&cublas_));
    CUDA_CHECK(cudaStreamCreate(&stream_));
    CUBLAS_CHECK(cublasSetStream(cublas_, stream_));
}

CalibyEngine::~CalibyEngine() {
    graph_pool_.clear();
    if (cublas_) cublasDestroy(cublas_);
    if (stream_) cudaStreamDestroy(stream_);
}

size_t CalibyEngine::trim_scratch() {
    graph_pool_.clear();
    return scratch_.trim_physical(0);
}

void CalibyEngine::load_weights(const std::string& cudw_path, bool exact_fp32) {
    slab_.load(cudw_path, stream_);
    cfg_.exact_fp32 = exact_fp32;

    if (slab_.has("meta.config")) {
        const auto& tv = slab_.get("meta.config");
        std::vector<int32_t> meta(tv.numel());
        CUDA_CHECK(cudaMemcpy(meta.data(), tv.i32(), tv.nbytes, cudaMemcpyDeviceToHost));
        if (meta.size() >= 16) {
            cfg_.n_channel = meta[0];
            cfg_.k_neighbors = meta[1];
            cfg_.n_layers = meta[2];
            cfg_.num_rbf = meta[3];
            cfg_.num_pos_emb = meta[4];
            cfg_.n_tokens = meta[5];
            cfg_.k_neighbors_potts = meta[6];
            cfg_.model_version = meta[7];
            cfg_.ca_only = (meta[8] != 0);
            cfg_.use_multichain_encoding = (meta[9] != 0);
            cfg_.potts_param_type = meta[10];
            cfg_.num_factors = meta[11];
            cfg_.symmetric_J = (meta[12] != 0);
            cfg_.has_W_out = (meta[13] != 0);
            cfg_.scale_beta = (meta[14] != 0);
            cfg_.edge_in = meta[15];
        }
    }

    bf16_ = BF16Shadow{};
    fp16_ = FP16Shadow{};
    use_fp16_fast_ = !exact_fp32 && rocm_prefer_fp16_fast();

    if (exact_fp32) {
        CUBLAS_CHECK(cublasSetMathMode(cublas_, CUBLAS_PEDANTIC_MATH));
    } else {
        CUBLAS_CHECK(cublasSetMathMode(cublas_, CUBLAS_DEFAULT_MATH));
        if (use_fp16_fast_) {
            slab_.build_fp16_shadow(stream_);
            fp16_.f32_base = slab_.raw_f32_base();
            fp16_.f32_count = slab_.raw_f32_count();
            fp16_.fp16_base = slab_.raw_fp16_base();
        } else {
            slab_.build_bf16_shadow(stream_);
            bf16_.f32_base = slab_.raw_f32_base();
            bf16_.f32_count = slab_.raw_f32_count();
            bf16_.bf16_base = slab_.raw_bf16_base();
        }
    }

    resolve_weights();
    scratch_.reserve(256ULL << 20);
}

void CalibyEngine::resolve_weights() {
    pos_lin_w_ = slab_.f32("token_features.embeddings.linear.weight");
    pos_lin_b_ = slab_.f32("token_features.embeddings.linear.bias");
    edge_emb_w_ = slab_.f32("token_features.edge_embedding.weight");
    norm_edges_w_ = slab_.f32("token_features.norm_edges.weight");
    norm_edges_b_ = slab_.f32("token_features.norm_edges.bias");
    W_e_w_ = slab_.f32("W_e.weight");
    W_s_w_ = slab_.f32("W_s.weight");

    enc_layers_.resize(cfg_.n_layers);
    for (int l = 0; l < cfg_.n_layers; ++l) {
        std::string p = "encoder_layers." + std::to_string(l) + ".";
        auto& e = enc_layers_[l];
        e.norm1_w = slab_.f32(p + "norm1.weight");
        e.norm1_b = slab_.f32(p + "norm1.bias");
        e.norm2_w = slab_.f32(p + "norm2.weight");
        e.norm2_b = slab_.f32(p + "norm2.bias");
        e.W1_w = slab_.f32(p + "W1.weight");
        e.W1_b = slab_.f32(p + "W1.bias");
        e.W2_w = slab_.f32(p + "W2.weight");
        e.W2_b = slab_.f32(p + "W2.bias");
        e.W3_w = slab_.f32(p + "W3.weight");
        e.W3_b = slab_.f32(p + "W3.bias");
        e.dense_in_w = slab_.f32(p + "dense.W_in.weight");
        e.dense_in_b = slab_.f32(p + "dense.W_in.bias");
        e.dense_out_w = slab_.f32(p + "dense.W_out.weight");
        e.dense_out_b = slab_.f32(p + "dense.W_out.bias");
        if (slab_.has(p + "W11.weight")) {
            e.W11_w = slab_.f32(p + "W11.weight");
            e.W11_b = slab_.f32(p + "W11.bias");
            e.W12_w = slab_.f32(p + "W12.weight");
            e.W12_b = slab_.f32(p + "W12.bias");
            e.W13_w = slab_.f32(p + "W13.weight");
            e.W13_b = slab_.f32(p + "W13.bias");
            e.norm3_w = slab_.f32(p + "norm3.weight");
            e.norm3_b = slab_.f32(p + "norm3.bias");
        }
    }

    dec_layers_.resize(cfg_.n_layers);
    for (int l = 0; l < cfg_.n_layers; ++l) {
        std::string p = "decoder_layers." + std::to_string(l) + ".";
        auto& d = dec_layers_[l];
        d.norm1_w = slab_.f32(p + "norm1.weight");
        d.norm1_b = slab_.f32(p + "norm1.bias");
        d.norm2_w = slab_.f32(p + "norm2.weight");
        d.norm2_b = slab_.f32(p + "norm2.bias");
        d.W1_w = slab_.f32(p + "W1.weight");
        d.W1_b = slab_.f32(p + "W1.bias");
        d.W2_w = slab_.f32(p + "W2.weight");
        d.W2_b = slab_.f32(p + "W2.bias");
        d.W3_w = slab_.f32(p + "W3.weight");
        d.W3_b = slab_.f32(p + "W3.bias");
        d.dense_in_w = slab_.f32(p + "dense.W_in.weight");
        d.dense_in_b = slab_.f32(p + "dense.W_in.bias");
        d.dense_out_w = slab_.f32(p + "dense.W_out.weight");
        d.dense_out_b = slab_.f32(p + "dense.W_out.bias");
        d.has_edge_update = slab_.has(p + "W11.weight");
        if (d.has_edge_update) {
            d.W11_w = slab_.f32(p + "W11.weight");
            d.W11_b = slab_.f32(p + "W11.bias");
            d.W12_w = slab_.f32(p + "W12.weight");
            d.W12_b = slab_.f32(p + "W12.bias");
            d.W13_w = slab_.f32(p + "W13.weight");
            d.W13_b = slab_.f32(p + "W13.bias");
            d.norm3_w = slab_.f32(p + "norm3.weight");
            d.norm3_b = slab_.f32(p + "norm3.bias");
        }
    }

    if (slab_.has("decoder_S_potts.log_scale")) {
        float ls = 0.0f;
        CUDA_CHECK(cudaMemcpy(&ls, slab_.f32("decoder_S_potts.log_scale"), sizeof(float), cudaMemcpyDeviceToHost));
        potts_scale_ = std::exp(ls);
    }
    if (cfg_.scale_beta && slab_.has("decoder_S_potts.log_beta")) {
        float lb = 0.0f;
        CUDA_CHECK(cudaMemcpy(&lb, slab_.f32("decoder_S_potts.log_beta"), sizeof(float), cudaMemcpyDeviceToHost));
        potts_beta_ = std::exp(lb);
    } else {
        potts_beta_ = 1.0f;
    }

    potts_W_h_w_ = slab_.f32("decoder_S_potts.W_h.weight");
    potts_W_h_b_ = slab_.f32("decoder_S_potts.W_h.bias");
    if (slab_.has("decoder_S_potts.W_J.weight")) {
        potts_W_J_w_ = slab_.f32("decoder_S_potts.W_J.weight");
        potts_W_J_b_ = slab_.f32("decoder_S_potts.W_J.bias");
    }
    if (slab_.has("decoder_S_potts.W_J_left.weight")) {
        potts_W_Jl_w_ = slab_.f32("decoder_S_potts.W_J_left.weight");
        potts_W_Jl_b_ = slab_.f32("decoder_S_potts.W_J_left.bias");
        potts_W_Jr_w_ = slab_.f32("decoder_S_potts.W_J_right.weight");
        potts_W_Jr_b_ = slab_.f32("decoder_S_potts.W_J_right.bias");
    }
    if (slab_.has("decoder_S_potts.W_h_bg.weight")) {
        potts_W_h_bg_w_ = slab_.f32("decoder_S_potts.W_h_bg.weight");
        potts_W_h_bg_b_ = slab_.f32("decoder_S_potts.W_h_bg.bias");
        potts_W_J_bg_w_ = slab_.f32("decoder_S_potts.W_J_bg.weight");
        potts_W_J_bg_b_ = slab_.f32("decoder_S_potts.W_J_bg.bias");
    }

    if (cfg_.has_W_out && slab_.has("W_out.weight")) {
        W_out_w_ = slab_.f32("W_out.weight");
        W_out_b_ = slab_.f32("W_out.bias");
    }
}

void CalibyEngine::linear_op(const float* X, const float* W, const float* b, float* Y,
                             int M, int N, int K, float beta) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (!cfg_.exact_fp32 && use_fp16_fast_ && fp16_.active() && K >= 16 && N >= 16) {
        linear_f32in_fp16tc_f32out(cublas_, stream_, X, fp16_.map(W), b, Y, M, N, K, scratch_, beta);
    } else if (!cfg_.exact_fp32 && bf16_.active() && K >= 16 && N >= 16) {
        linear_f32in_bf16tc_f32out(cublas_, stream_, X, bf16_.map(W), b, Y, M, N, K, scratch_, beta);
    } else {
        gemm_nn_t_f32(cublas_, M, N, K, X, K, W, K, Y, N, 1.0f, beta);
        if (b) {
            size_t tot = static_cast<size_t>(M) * N;
            add_bias_kernel<<<(tot + 255) / 256, 256, 0, stream_>>>(Y, b, M, N);
        }
    }
}

void CalibyEngine::predict_potts(const CalibyStructureInput& input, CalibyPottsParams& out_potts) {
    int L = input.L;
    if (L <= 0 || L > 4096) {
        throw std::runtime_error("CalibyEngine::predict_potts: L must be in [1, 4096]");
    }
    int K = std::min(cfg_.k_neighbors, L);
    int K_p = std::min(cfg_.k_neighbors_potts, K);
    int C = cfg_.n_channel;  // 128

    // 1. Prepare host X14 (replace unconditioned atoms with CA), virtual Cb (if v1), KNN graph, masks, reverse edges
    std::vector<float> h_X14(static_cast<size_t>(L) * 14 * 3, 0.0f);
    std::vector<float> h_Cb(static_cast<size_t>(L) * 3, 0.0f);
    std::vector<float> mask_CA(L, 0.0f);

    for (int i = 0; i < L; ++i) {
        float cax = input.atom14_coords[(i * 14 + 1) * 3 + 0];
        float cay = input.atom14_coords[(i * 14 + 1) * 3 + 1];
        float caz = input.atom14_coords[(i * 14 + 1) * 3 + 2];
        mask_CA[i] = input.atom14_cond_mask[i * 14 + 1];
        for (int a = 0; a < 14; ++a) {
            bool cond = (input.atom14_cond_mask[i * 14 + a] > 0.5f);
            h_X14[(i * 14 + a) * 3 + 0] = cond ? input.atom14_coords[(i * 14 + a) * 3 + 0] : cax;
            h_X14[(i * 14 + a) * 3 + 1] = cond ? input.atom14_coords[(i * 14 + a) * 3 + 1] : cay;
            h_X14[(i * 14 + a) * 3 + 2] = cond ? input.atom14_coords[(i * 14 + a) * 3 + 2] : caz;
        }
        if (cfg_.model_version >= 1) {
            float bx = h_X14[(i * 14 + 1) * 3 + 0] - h_X14[(i * 14 + 0) * 3 + 0];
            float by = h_X14[(i * 14 + 1) * 3 + 1] - h_X14[(i * 14 + 0) * 3 + 1];
            float bz = h_X14[(i * 14 + 1) * 3 + 2] - h_X14[(i * 14 + 0) * 3 + 2];
            float cx = h_X14[(i * 14 + 2) * 3 + 0] - h_X14[(i * 14 + 1) * 3 + 0];
            float cy = h_X14[(i * 14 + 2) * 3 + 1] - h_X14[(i * 14 + 1) * 3 + 1];
            float cz = h_X14[(i * 14 + 2) * 3 + 2] - h_X14[(i * 14 + 1) * 3 + 2];
            float ax = by * cz - bz * cy;
            float ay = bz * cx - bx * cz;
            float az = bx * cy - by * cx;
            h_Cb[i * 3 + 0] = -0.58273431f * ax + 0.56802827f * bx - 0.54067466f * cx + h_X14[(i * 14 + 1) * 3 + 0];
            h_Cb[i * 3 + 1] = -0.58273431f * ay + 0.56802827f * by - 0.54067466f * cy + h_X14[(i * 14 + 1) * 3 + 1];
            h_Cb[i * 3 + 2] = -0.58273431f * az + 0.56802827f * bz - 0.54067466f * cz + h_X14[(i * 14 + 1) * 3 + 2];
        }
    }

    // KNN on CA coordinates matching TokenFeatures._dist (eps=1e-6)
    std::vector<int32_t> h_E_idx(static_cast<size_t>(L) * K);
    std::vector<float> h_D_row(L);
    std::vector<std::pair<float, int>> pairs(L);
    for (int i = 0; i < L; ++i) {
        float cax = h_X14[(i * 14 + 1) * 3 + 0];
        float cay = h_X14[(i * 14 + 1) * 3 + 1];
        float caz = h_X14[(i * 14 + 1) * 3 + 2];
        float d_max = 0.0f;
        for (int j = 0; j < L; ++j) {
            float m2 = mask_CA[i] * mask_CA[j];
            float dx = cax - h_X14[(j * 14 + 1) * 3 + 0];
            float dy = cay - h_X14[(j * 14 + 1) * 3 + 1];
            float dz = caz - h_X14[(j * 14 + 1) * 3 + 2];
            float d = m2 * std::sqrt(dx * dx + dy * dy + dz * dz + 1e-6f);
            h_D_row[j] = d;
            if (d > d_max) d_max = d;
        }
        for (int j = 0; j < L; ++j) {
            float m2 = mask_CA[i] * mask_CA[j];
            pairs[j] = {h_D_row[j] + (1.0f - m2) * d_max, j};
        }
        std::stable_sort(pairs.begin(), pairs.end(),
                         [](const auto& a, const auto& b) { return a.first < b.first; });
        for (int k = 0; k < K; ++k) h_E_idx[static_cast<size_t>(i) * K + k] = pairs[k].second;
    }

    // Effective residue_index and chain labels matching TokenFeatures.forward
    std::vector<int32_t> h_eff_res(L);
    std::vector<int32_t> h_ch_lbl(L, 0);
    int32_t max_res = 0;
    for (int i = 0; i < L; ++i) max_res = std::max(max_res, input.residue_index[i]);
    int32_t span = max_res + 100 + 1;
    for (int i = 0; i < L; ++i) {
        if (!cfg_.use_multichain_encoding) {
            h_eff_res[i] = input.residue_index[i] + input.asym_id[i] * span;
            h_ch_lbl[i] = 0;
        } else {
            h_eff_res[i] = input.residue_index[i];
            h_ch_lbl[i] = input.asym_id[i];
        }
    }

    // Masked restype tokens for W_s (unconditioned positions get GAP = 31)
    std::vector<int32_t> h_tok(L);
    for (int i = 0; i < L; ++i) {
        h_tok[i] = (input.seq_cond_mask[i] > 0.5f) ? input.restype[i] : CALIBY_AF3_GAP_IDX;
    }

    // Masks: token_mask_2d[i, k] = token_mask[i] * token_mask[j]
    // mask_J[i, k] = (j != i) * token_mask[i] * token_mask[j] * token_mask_2d[i, k]
    // Reverse edge index for Potts J symmetrization
    std::vector<float> h_mask_2d(static_cast<size_t>(L) * K);
    std::vector<float> h_mask_J(static_cast<size_t>(L) * K_p);
    std::vector<int32_t> h_rev_edge(static_cast<size_t>(L) * K_p, -1);
    std::vector<float> h_mask_ji(static_cast<size_t>(L) * K_p, 0.0f);

    for (int i = 0; i < L; ++i) {
        for (int k = 0; k < K; ++k) {
            int j = h_E_idx[static_cast<size_t>(i) * K + k];
            h_mask_2d[static_cast<size_t>(i) * K + k] = input.token_exists_mask[i] * input.token_exists_mask[j];
        }
    }
    for (int i = 0; i < L; ++i) {
        for (int k = 0; k < K_p; ++k) {
            size_t e_p = static_cast<size_t>(i) * K_p + k;
            int j = h_E_idx[static_cast<size_t>(i) * K + k];
            float mij = h_mask_2d[static_cast<size_t>(i) * K + k];
            h_mask_J[e_p] = (j != i ? 1.0f : 0.0f) * mij;
            int found_kj = -1;
            for (int kj = 0; kj < K_p; ++kj) {
                if (h_E_idx[static_cast<size_t>(j) * K + kj] == i) {
                    found_kj = kj;
                    break;
                }
            }
            if (found_kj >= 0) {
                h_rev_edge[e_p] = j * K_p + found_kj;
                h_mask_ji[e_p] = mij * h_mask_2d[static_cast<size_t>(j) * K + found_kj];
            } else {
                h_rev_edge[e_p] = -1;
                h_mask_ji[e_p] = 0.0f;
            }
        }
    }

    // 2. GPU forward pass inside ArenaScope
    int E_tot = L * K;
    int E_p = L * K_p;
    {
        size_t S_tok = static_cast<size_t>(cfg_.n_tokens);
        size_t need_bytes =
            (96ULL << 20) +
            static_cast<size_t>(E_tot) * (static_cast<size_t>(16 * C) + 4ULL * S_tok * S_tok +
                                          2ULL * CALIBY_POTTS_VOCAB * CALIBY_POTTS_VOCAB) * sizeof(float) +
            static_cast<size_t>(L) * static_cast<size_t>(16 * C + 64 * 3) * sizeof(float);
        scratch_.reserve(need_bytes);
    }
    ArenaScope sc(scratch_);

    float* d_X14 = scratch_.alloc<float>(h_X14.size());
    float* d_Cb = scratch_.alloc<float>(h_Cb.size());
    int32_t* d_E_idx = scratch_.alloc<int32_t>(E_tot);
    int32_t* d_eff_res = scratch_.alloc<int32_t>(L);
    int32_t* d_ch_lbl = scratch_.alloc<int32_t>(L);
    int32_t* d_tok = scratch_.alloc<int32_t>(L);
    float* d_mask_i = scratch_.alloc<float>(L);
    float* d_mask_2d = scratch_.alloc<float>(E_tot);
    float* d_mask_J = scratch_.alloc<float>(E_p);
    int32_t* d_rev_edge = scratch_.alloc<int32_t>(E_p);
    float* d_mask_ji = scratch_.alloc<float>(E_p);

    CUDA_CHECK(cudaMemcpyAsync(d_X14, h_X14.data(), h_X14.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
    if (cfg_.model_version >= 1) {
        CUDA_CHECK(cudaMemcpyAsync(d_Cb, h_Cb.data(), h_Cb.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
    }
    CUDA_CHECK(cudaMemcpyAsync(d_E_idx, h_E_idx.data(), E_tot * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_eff_res, h_eff_res.data(), L * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_ch_lbl, h_ch_lbl.data(), L * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_tok, h_tok.data(), L * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_mask_i, input.token_exists_mask.data(), L * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_mask_2d, h_mask_2d.data(), E_tot * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_mask_J, h_mask_J.data(), E_p * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_rev_edge, h_rev_edge.data(), E_p * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_mask_ji, h_mask_ji.data(), E_p * sizeof(float), cudaMemcpyHostToDevice, stream_));

    float* d_h_S = scratch_.alloc<float>(static_cast<size_t>(L) * C);
    float* d_h_V = scratch_.alloc<float>(static_cast<size_t>(L) * C);
    float* d_h_E = scratch_.alloc<float>(static_cast<size_t>(E_tot) * C);
    float* d_h_E_tmp = scratch_.alloc<float>(static_cast<size_t>(E_tot) * C);

    // Embed sequence tokens -> h_S and initial h_V = h_S
    size_t tot_LC = static_cast<size_t>(L) * C;
    caliby_embed_seq_kernel<<<(tot_LC + 255) / 256, 256, 0, stream_>>>(d_tok, W_s_w_, d_h_S, L, C, cfg_.n_tokens);
    CUDA_CHECK(cudaMemcpyAsync(d_h_V, d_h_S, tot_LC * sizeof(float), cudaMemcpyDeviceToDevice, stream_));

    // TokenFeatures tiled edge_embedding + norm_edges + W_e
    {
        ArenaScope sc_tile(scratch_);
        constexpr int kTileE = 1024;
        int tile_cap = std::min(E_tot, kTileE);
        float* d_tile = scratch_.alloc<float>(static_cast<size_t>(tile_cap) * cfg_.edge_in);
        for (int e0 = 0; e0 < E_tot; e0 += kTileE) {
            int cnt = std::min(kTileE, E_tot - e0);
            caliby_build_edge_tile_kernel<<<cnt, 256, 0, stream_>>>(
                d_X14, d_Cb, d_E_idx, d_eff_res, d_ch_lbl,
                pos_lin_w_, pos_lin_b_, d_tile,
                L, K, e0, cnt, cfg_.num_pos_emb, cfg_.num_rbf, cfg_.edge_in,
                cfg_.model_version, cfg_.ca_only);
            linear_op(d_tile, edge_emb_w_, nullptr, d_h_E_tmp + static_cast<size_t>(e0) * C, cnt, C, cfg_.edge_in);
        }
    }
    launch_layernorm_f32(d_h_E_tmp, norm_edges_w_, norm_edges_b_, d_h_E_tmp, E_tot, C, 1e-5f, stream_);
    linear_op(d_h_E_tmp, W_e_w_, nullptr, d_h_E, E_tot, C, C);

    // 3. Encoder layers (3 layers)
    {
        ArenaScope sc_enc(scratch_);
        float* d_h_EV = scratch_.alloc<float>(static_cast<size_t>(E_tot) * (3 * C));
        float* d_msg = scratch_.alloc<float>(static_cast<size_t>(E_tot) * C);
        float* d_msg2 = scratch_.alloc<float>(static_cast<size_t>(E_tot) * C);
        float* d_dh = scratch_.alloc<float>(static_cast<size_t>(L) * C);
        float* d_ff = scratch_.alloc<float>(static_cast<size_t>(L) * (4 * C));
        size_t tot_EC = static_cast<size_t>(E_tot) * C;
        size_t tot_Lff = static_cast<size_t>(L) * (4 * C);

        for (int l = 0; l < cfg_.n_layers; ++l) {
            const auto& enc = enc_layers_[l];
            // Node message MLP
            caliby_cat_enc_ev_kernel<<<E_tot, 128, 0, stream_>>>(d_h_V, d_h_E, d_E_idx, d_h_EV, L, K, C);
            linear_op(d_h_EV, enc.W1_w, nullptr, d_msg, E_tot, C, 3 * C);
            add_bias_gelu_kernel<<<(tot_EC + 255) / 256, 256, 0, stream_>>>(d_msg, enc.W1_b, E_tot, C);
            linear_op(d_msg, enc.W2_w, nullptr, d_msg2, E_tot, C, C);
            add_bias_gelu_kernel<<<(tot_EC + 255) / 256, 256, 0, stream_>>>(d_msg2, enc.W2_b, E_tot, C);
            linear_op(d_msg2, enc.W3_w, enc.W3_b, d_msg, E_tot, C, C);

            caliby_sum_messages_kernel<<<L, 128, 0, stream_>>>(d_msg, d_mask_2d, d_dh, L, K, C, 1.0f / 30.0f);
            launch_residual_layernorm_f32(d_h_V, d_dh, enc.norm1_w, enc.norm1_b, nullptr, d_h_V, L, C, 1e-5f, stream_);

            // Position-wise FFN
            linear_op(d_h_V, enc.dense_in_w, nullptr, d_ff, L, 4 * C, C);
            add_bias_gelu_kernel<<<(tot_Lff + 255) / 256, 256, 0, stream_>>>(d_ff, enc.dense_in_b, L, 4 * C);
            linear_op(d_ff, enc.dense_out_w, enc.dense_out_b, d_dh, L, C, 4 * C);
            launch_residual_layernorm_f32(d_h_V, d_dh, enc.norm2_w, enc.norm2_b, d_mask_i, d_h_V, L, C, 1e-5f, stream_);

            // Edge update
            if (enc.W11_w) {
                caliby_cat_enc_ev_kernel<<<E_tot, 128, 0, stream_>>>(d_h_V, d_h_E, d_E_idx, d_h_EV, L, K, C);
                linear_op(d_h_EV, enc.W11_w, nullptr, d_msg, E_tot, C, 3 * C);
                add_bias_gelu_kernel<<<(tot_EC + 255) / 256, 256, 0, stream_>>>(d_msg, enc.W11_b, E_tot, C);
                linear_op(d_msg, enc.W12_w, nullptr, d_msg2, E_tot, C, C);
                add_bias_gelu_kernel<<<(tot_EC + 255) / 256, 256, 0, stream_>>>(d_msg2, enc.W12_b, E_tot, C);
                linear_op(d_msg2, enc.W13_w, enc.W13_b, d_msg, E_tot, C, C);
                launch_residual_layernorm_f32(d_h_E, d_msg, enc.norm3_w, enc.norm3_b, nullptr, d_h_E, E_tot, C, 1e-5f, stream_);
            }
        }
    }

    // 4. Decoder layers (3 layers, edge_dim = 3*C = 384)
    float* d_h_ESV = scratch_.alloc<float>(static_cast<size_t>(E_tot) * (3 * C));
    caliby_build_h_esv_kernel<<<E_tot, 128, 0, stream_>>>(d_h_E, d_h_S, d_h_V, d_E_idx, d_h_ESV, L, K, C);
    {
        ArenaScope sc_dec(scratch_);
        float* d_h_EV = scratch_.alloc<float>(static_cast<size_t>(E_tot) * (5 * C));
        float* d_msg = scratch_.alloc<float>(static_cast<size_t>(E_tot) * (3 * C));
        float* d_msg2 = scratch_.alloc<float>(static_cast<size_t>(E_tot) * C);
        float* d_dh = scratch_.alloc<float>(static_cast<size_t>(L) * C);
        float* d_ff = scratch_.alloc<float>(static_cast<size_t>(L) * (4 * C));
        size_t tot_EC = static_cast<size_t>(E_tot) * C;
        size_t tot_Lff = static_cast<size_t>(L) * (4 * C);

        for (int l = 0; l < cfg_.n_layers; ++l) {
            const auto& dec = dec_layers_[l];
            // Node message MLP (mask_attend = None in DecLayer!)
            caliby_cat_dec_node_kernel<<<E_tot, 256, 0, stream_>>>(d_h_V, d_h_ESV, d_h_EV, L, K, C);
            linear_op(d_h_EV, dec.W1_w, nullptr, d_msg, E_tot, C, 4 * C);
            add_bias_gelu_kernel<<<(tot_EC + 255) / 256, 256, 0, stream_>>>(d_msg, dec.W1_b, E_tot, C);
            linear_op(d_msg, dec.W2_w, nullptr, d_msg2, E_tot, C, C);
            add_bias_gelu_kernel<<<(tot_EC + 255) / 256, 256, 0, stream_>>>(d_msg2, dec.W2_b, E_tot, C);
            linear_op(d_msg2, dec.W3_w, dec.W3_b, d_msg, E_tot, C, C);

            caliby_sum_messages_kernel<<<L, 128, 0, stream_>>>(d_msg, nullptr, d_dh, L, K, C, 1.0f / 30.0f);
            launch_residual_layernorm_f32(d_h_V, d_dh, dec.norm1_w, dec.norm1_b, nullptr, d_h_V, L, C, 1e-5f, stream_);

            // Position-wise FFN
            linear_op(d_h_V, dec.dense_in_w, nullptr, d_ff, L, 4 * C, C);
            add_bias_gelu_kernel<<<(tot_Lff + 255) / 256, 256, 0, stream_>>>(d_ff, dec.dense_in_b, L, 4 * C);
            linear_op(d_ff, dec.dense_out_w, dec.dense_out_b, d_dh, L, C, 4 * C);
            launch_residual_layernorm_f32(d_h_V, d_dh, dec.norm2_w, dec.norm2_b, d_mask_i, d_h_V, L, C, 1e-5f, stream_);

            // Edge update on h_ESV [L, K, 3*C]
            if (dec.has_edge_update) {
                caliby_cat_dec_edge_kernel<<<E_tot, 256, 0, stream_>>>(d_h_V, d_h_ESV, d_E_idx, d_h_EV, L, K, C);
                linear_op(d_h_EV, dec.W11_w, nullptr, d_msg, E_tot, C, 5 * C);
                add_bias_gelu_kernel<<<(tot_EC + 255) / 256, 256, 0, stream_>>>(d_msg, dec.W11_b, E_tot, C);
                linear_op(d_msg, dec.W12_w, nullptr, d_msg2, E_tot, C, C);
                add_bias_gelu_kernel<<<(tot_EC + 255) / 256, 256, 0, stream_>>>(d_msg2, dec.W12_b, E_tot, C);
                linear_op(d_msg2, dec.W13_w, dec.W13_b, d_msg, E_tot, 3 * C, C);
                launch_residual_layernorm_f32(d_h_ESV, d_msg, dec.norm3_w, dec.norm3_b, nullptr, d_h_ESV, E_tot, 3 * C, 1e-5f, stream_);
            }
        }
    }

    // 5. GraphPotts head (factor parameterization + zero-sum gauge + symmetrization + 32->22 slice)
    int S = cfg_.n_tokens;  // 32
    float* d_h_full = scratch_.alloc<float>(static_cast<size_t>(L) * S);
    float* d_J_full = scratch_.alloc<float>(static_cast<size_t>(E_p) * S * S);
    float* d_h_potts = scratch_.alloc<float>(static_cast<size_t>(L) * CALIBY_POTTS_VOCAB);
    float* d_J_potts = scratch_.alloc<float>(static_cast<size_t>(E_p) * CALIBY_POTTS_VOCAB * CALIBY_POTTS_VOCAB);

    // Note: if K_p < K we'd compact h_ESV; for default K_p == K == 48, d_h_ESV is already contiguous!
    float* d_h_ESV_p = d_h_ESV;
    if (K_p < K) {
        d_h_ESV_p = scratch_.alloc<float>(static_cast<size_t>(E_p) * (3 * C));
        for (int i = 0; i < L; ++i) {
            CUDA_CHECK(cudaMemcpyAsync(
                d_h_ESV_p + static_cast<size_t>(i) * K_p * (3 * C),
                d_h_ESV + static_cast<size_t>(i) * K * (3 * C),
                static_cast<size_t>(K_p) * (3 * C) * sizeof(float),
                cudaMemcpyDeviceToDevice, stream_));
        }
    }

    linear_op(d_h_V, potts_W_h_w_, potts_W_h_b_, d_h_full, L, S, C);
    caliby_scale_rows_kernel<<<(static_cast<size_t>(L) * S + 255) / 256, 256, 0, stream_>>>(
        d_h_full, d_mask_i, potts_scale_, L, S);

    if (cfg_.potts_param_type == 1) {  // "factor" (default in caliby.ckpt / soluble_caliby.ckpt)
        ArenaScope sc_p(scratch_);
        float* d_Jl = scratch_.alloc<float>(static_cast<size_t>(E_p) * S * S);
        float* d_Jr = scratch_.alloc<float>(static_cast<size_t>(E_p) * S * S);
        linear_op(d_h_ESV_p, potts_W_Jl_w_, potts_W_Jl_b_, d_Jl, E_p, S * S, 3 * C);
        linear_op(d_h_ESV_p, potts_W_Jr_w_, potts_W_Jr_b_, d_Jr, E_p, S * S, 3 * C);
        size_t tot_J = static_cast<size_t>(E_p) * S * S;
        caliby_scale_rows_kernel<<<(tot_J + 255) / 256, 256, 0, stream_>>>(d_Jl, d_mask_J, potts_scale_, E_p, S * S);
        caliby_scale_rows_kernel<<<(tot_J + 255) / 256, 256, 0, stream_>>>(d_Jr, d_mask_J, potts_scale_, E_p, S * S);

        // Batched 32x32 matmul: J = J_left @ J_right
        gemm_strided_batched_f32(
            cublas_, false, false,
            S, S, S,
            d_Jl, S, static_cast<int64_t>(S) * S,
            d_Jr, S, static_cast<int64_t>(S) * S,
            d_J_full, S, static_cast<int64_t>(S) * S,
            E_p, 1.0f, 0.0f);

        // Zero-sum gauge
        caliby_zero_sum_h_kernel<<<L, 32, 0, stream_>>>(d_h_full, L, S);
        caliby_zero_sum_J_kernel<<<E_p, 128, 0, stream_>>>(d_J_full, E_p, S);
    } else if (cfg_.potts_param_type == 0) {  // "linear"
        linear_op(d_h_ESV_p, potts_W_J_w_, potts_W_J_b_, d_J_full, E_p, S * S, 3 * C);
        size_t tot_J = static_cast<size_t>(E_p) * S * S;
        caliby_scale_rows_kernel<<<(tot_J + 255) / 256, 256, 0, stream_>>>(d_J_full, d_mask_J, potts_scale_, E_p, S * S);
    } else {
        throw std::runtime_error("Unsupported Caliby Potts parameterization id: " + std::to_string(cfg_.potts_param_type));
    }

    // Symmetrize J + slice 32 -> 22
    caliby_slice_h_kernel<<<L, 32, 0, stream_>>>(d_h_full, d_h_potts, L);
    caliby_symmetrize_and_slice_J_kernel<<<E_p, 256, 0, stream_>>>(
        d_J_full, d_rev_edge, d_mask_ji, d_J_potts, E_p, cfg_.symmetric_J);

    // Optional W_out(h_V) logits
    float* d_logits = nullptr;
    if (cfg_.has_W_out && W_out_w_) {
        d_logits = scratch_.alloc<float>(static_cast<size_t>(L) * S);
        linear_op(d_h_V, W_out_w_, W_out_b_, d_logits, L, S, C);
    }

    // Copy outputs to host
    out_potts.L = L;
    out_potts.K = K_p;
    out_potts.h.resize(static_cast<size_t>(L) * CALIBY_POTTS_VOCAB);
    out_potts.J.resize(static_cast<size_t>(E_p) * CALIBY_POTTS_VOCAB * CALIBY_POTTS_VOCAB);
    out_potts.edge_idx.resize(E_p);
    out_potts.mask_i = input.token_exists_mask;
    out_potts.mask_ij.resize(E_p);
    for (int i = 0; i < L; ++i) {
        for (int k = 0; k < K_p; ++k) {
            out_potts.edge_idx[static_cast<size_t>(i) * K_p + k] = h_E_idx[static_cast<size_t>(i) * K + k];
            out_potts.mask_ij[static_cast<size_t>(i) * K_p + k] = h_mask_2d[static_cast<size_t>(i) * K + k];
        }
    }

    CUDA_CHECK(cudaMemcpyAsync(out_potts.h.data(), d_h_potts, out_potts.h.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(out_potts.J.data(), d_J_potts, out_potts.J.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    if (d_logits) {
        out_potts.logits.resize(static_cast<size_t>(L) * S);
        CUDA_CHECK(cudaMemcpyAsync(out_potts.logits.data(), d_logits, out_potts.logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    if (cfg_.scale_beta && potts_beta_ != 1.0f) {
        for (auto& v : out_potts.h) v *= potts_beta_;
        for (auto& v : out_potts.J) v *= potts_beta_;
    }
}

void CalibyEngine::predict_potts_ensemble(const std::vector<CalibyStructureInput>& inputs,
                                          CalibyPottsParams& out_potts) {
    if (inputs.empty()) throw std::runtime_error("predict_potts_ensemble requires >= 1 structure");
    if (inputs.size() == 1) {
        predict_potts(inputs[0], out_potts);
        return;
    }
    int M = static_cast<int>(inputs.size());
    int L = inputs[0].L;
    for (int m = 1; m < M; ++m) {
        if (inputs[m].L != L) {
            throw std::runtime_error("All ensemble conformers must have identical residue length L");
        }
    }

    // Aggregate into dense L x L Potts parameters matching _aggregate_potts_params(use_mean=True)
    out_potts.L = L;
    out_potts.K = L;
    out_potts.h.assign(static_cast<size_t>(L) * 22, 0.0f);
    out_potts.J.assign(static_cast<size_t>(L) * L * 484, 0.0f);
    out_potts.edge_idx.resize(static_cast<size_t>(L) * L);
    out_potts.mask_i.assign(L, 1.0f);
    out_potts.mask_ij.assign(static_cast<size_t>(L) * L, 0.0f);
    for (int i = 0; i < L; ++i) {
        for (int j = 0; j < L; ++j) out_potts.edge_idx[static_cast<size_t>(i) * L + j] = j;
    }

    std::vector<int> node_counts(L, 0);
    std::vector<int> edge_counts(static_cast<size_t>(L) * L, 0);
    CalibyPottsParams single;
    for (int m = 0; m < M; ++m) {
        predict_potts(inputs[m], single);
        for (int i = 0; i < L; ++i) {
            if (single.mask_i[i] > 0.5f) ++node_counts[i];
            for (int a = 0; a < 22; ++a) {
                out_potts.h[static_cast<size_t>(i) * 22 + a] += single.h[static_cast<size_t>(i) * 22 + a];
            }
            for (int k = 0; k < single.K; ++k) {
                int j = single.edge_idx[static_cast<size_t>(i) * single.K + k];
                if (single.mask_ij[static_cast<size_t>(i) * single.K + k] > 0.5f) {
                    ++edge_counts[static_cast<size_t>(i) * L + j];
                }
                const float* src_J = single.J.data() + (static_cast<size_t>(i) * single.K + k) * 484;
                float* dst_J = out_potts.J.data() + (static_cast<size_t>(i) * L + j) * 484;
                for (int ab = 0; ab < 484; ++ab) dst_J[ab] += src_J[ab];
            }
        }
    }

    float inv_M = 1.0f / static_cast<float>(M);
    for (auto& v : out_potts.h) v *= inv_M;
    for (auto& v : out_potts.J) v *= inv_M;
    for (int i = 0; i < L; ++i) out_potts.mask_i[i] = (node_counts[i] == M) ? 1.0f : 0.0f;
    for (int i = 0; i < L; ++i) {
        for (int j = 0; j < L; ++j) {
            size_t idx = static_cast<size_t>(i) * L + j;
            out_potts.mask_ij[idx] = (edge_counts[idx] > 0 && out_potts.mask_i[i] > 0.5f && out_potts.mask_i[j] > 0.5f) ? 1.0f : 0.0f;
        }
    }
}

void CalibyEngine::score_sequence(const CalibyPottsParams& potts,
                                  const int32_t* seq_potts,
                                  double& total_energy,
                                  double& mean_ll,
                                  std::vector<float>* U_i_out) {
    int L = potts.L;
    int K = potts.K;
    std::vector<float> U_i(static_cast<size_t>(L) * 22, 0.0f);
    double sum_U = 0.0;
    double sum_ll = 0.0;
    int valid_cnt = 0;

    for (int i = 0; i < L; ++i) {
        float mi = potts.mask_i[i];
        for (int a = 0; a < 22; ++a) {
            double acc = static_cast<double>(mi * potts.h[static_cast<size_t>(i) * 22 + a]);
            for (int k = 0; k < K; ++k) {
                size_t e = static_cast<size_t>(i) * K + k;
                float mij = potts.mask_ij[e];
                if (mij > 0.0f) {
                    int j = potts.edge_idx[e];
                    int sj = seq_potts[j];
                    acc += static_cast<double>(mij * potts.J[(e * 22 + a) * 22 + sj]);
                }
            }
            U_i[static_cast<size_t>(i) * 22 + a] = static_cast<float>(acc);
        }
        if (mi > 0.0f) {
            int si = seq_potts[i];
            float h_si = mi * potts.h[static_cast<size_t>(i) * 22 + si];
            float u_si = U_i[static_cast<size_t>(i) * 22 + si];
            float j_si = u_si - h_si;
            sum_U += static_cast<double>(u_si - 0.5f * j_si);

            float mx = -U_i[static_cast<size_t>(i) * 22 + 0];
            for (int a = 1; a < 22; ++a) {
                float v = -U_i[static_cast<size_t>(i) * 22 + a];
                if (v > mx) mx = v;
            }
            double se = 0.0;
            for (int a = 0; a < 22; ++a) {
                se += std::exp(static_cast<double>(-U_i[static_cast<size_t>(i) * 22 + a] - mx));
            }
            sum_ll += static_cast<double>(-u_si - mx) - std::log(se);
            ++valid_cnt;
        }
    }
    total_energy = sum_U;
    mean_ll = (valid_cnt > 0) ? (sum_ll / valid_cnt) : 0.0;
    if (U_i_out) *U_i_out = std::move(U_i);
}

void CalibyEngine::sample_potts_dlmc(const CalibyPottsParams& potts,
                                     int B,
                                     const int32_t* init_seq_potts,
                                     const float* design_mask,
                                     const int32_t* asym_id,
                                     const CalibySampleOptions& opts,
                                     int32_t* sampled_seq_out,
                                     double* sampled_energy_out,
                                     double* sampled_ll_out) {
    if (B <= 0 || B > 512) {
        throw std::runtime_error("CalibyEngine::sample_potts_dlmc: B must be in [1, 512]");
    }
    int L = potts.L;
    int K = potts.K;

    // 1. Apply sampling mask and banned tokens to h (matching potts.sample_potts lines 677-679)
    std::vector<float> h_masked = potts.h;
    float h_max = -1e30f;
    for (float v : h_masked) if (v > h_max) h_max = v;
    float h_num_zero = h_max + 1e3f * std::max(1.0f, opts.temperature);

    // Build per-position allowed mask_S[L, 22] and mutatable mask[L]
    std::vector<uint8_t> h_mut(L, 0);
    std::vector<int32_t> h_S_init(static_cast<size_t>(B) * L, 0);
    std::mt19937 rng(opts.seed);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);

    for (int i = 0; i < L; ++i) {
        bool free_pos = (design_mask == nullptr) || (design_mask[i] > 0.5f);
        int allowed_cnt = 0;
        int single_aa = init_seq_potts[i];
        bool allowed[22];
        for (int a = 0; a < 22; ++a) {
            if (a >= 20 || opts.omit_tokens[a] > 0.5f) {
                allowed[a] = false;
            } else if (free_pos) {
                allowed[a] = true;
            } else {
                allowed[a] = (a == init_seq_potts[i]);
            }
            if (allowed[a]) {
                ++allowed_cnt;
                single_aa = a;
            }
        }
        if (allowed_cnt == 0) {
            // Fixed position with an omitted/X residue: keep original token
            int orig = std::clamp(init_seq_potts[i], 0, 21);
            allowed[orig] = true;
            allowed_cnt = 1;
            single_aa = orig;
        }
        h_mut[i] = (allowed_cnt > 1 && potts.mask_i[i] > 0.5f) ? 1 : 0;

        for (int a = 0; a < 22; ++a) {
            if (!allowed[a]) h_masked[static_cast<size_t>(i) * 22 + a] = h_num_zero;
        }

        // Initialize S[b, i] from Categorical(logits = -h) over allowed tokens (matching init_sampling_masks)
        for (int b = 0; b < B; ++b) {
            if (!h_mut[i]) {
                h_S_init[static_cast<size_t>(b) * L + i] = single_aa;
            } else if (opts.greedy) {
                int best = 0;
                float best_l = -1e30f;
                for (int a = 0; a < 22; ++a) {
                    if (!allowed[a]) continue;
                    float lv = -potts.h[static_cast<size_t>(i) * 22 + a];
                    if (lv > best_l) { best_l = lv; best = a; }
                }
                h_S_init[static_cast<size_t>(b) * L + i] = best;
            } else {
                float mx = -1e30f;
                for (int a = 0; a < 22; ++a) {
                    if (allowed[a]) mx = std::max(mx, -potts.h[static_cast<size_t>(i) * 22 + a]);
                }
                double probs[22];
                double psum = 0.0;
                for (int a = 0; a < 22; ++a) {
                    probs[a] = allowed[a] ? std::exp(static_cast<double>(-potts.h[static_cast<size_t>(i) * 22 + a] - mx)) : 0.0;
                    psum += probs[a];
                }
                double u = static_cast<double>(ud(rng)) * psum;
                double cdf = 0.0;
                int chosen = single_aa;
                for (int a = 0; a < 22; ++a) {
                    if (!allowed[a]) continue;
                    chosen = a;
                    cdf += probs[a];
                    if (cdf >= u) break;
                }
                h_S_init[static_cast<size_t>(b) * L + i] = chosen;
            }
        }
    }

    // Chain IDs for LCP complexity penalty (renumbered >= 1, 0 where masked)
    std::vector<int32_t> h_C_chain(L, 1);
    int32_t min_asym = 0;
    if (asym_id) {
        min_asym = asym_id[0];
        for (int i = 1; i < L; ++i) min_asym = std::min(min_asym, asym_id[i]);
    }
    for (int i = 0; i < L; ++i) {
        int32_t cid = asym_id ? (asym_id[i] - min_asym + 1) : 1;
        h_C_chain[i] = (potts.mask_i[i] > 0.5f) ? cid : 0;
    }

    // 2. Upload Potts tensors and run DLMC sweeps on GPU
    {
        size_t need_bytes =
            (32ULL << 20) +
            potts.J.size() * sizeof(float) +
            potts.h.size() * 2ULL * sizeof(float) +
            potts.edge_idx.size() * sizeof(int32_t) +
            potts.mask_ij.size() * sizeof(float) +
            static_cast<size_t>(B) * static_cast<size_t>(L) * 64ULL * sizeof(float);
        scratch_.reserve(need_bytes);
    }
    ArenaScope sc(scratch_);
    float* d_h = scratch_.alloc<float>(h_masked.size());
    float* d_h_orig = scratch_.alloc<float>(potts.h.size());
    float* d_J = scratch_.alloc<float>(potts.J.size());
    int32_t* d_E_idx = scratch_.alloc<int32_t>(potts.edge_idx.size());
    float* d_mask_i = scratch_.alloc<float>(L);
    float* d_mask_ij = scratch_.alloc<float>(potts.mask_ij.size());
    uint8_t* d_mut = scratch_.alloc<uint8_t>(L);
    int32_t* d_C_chain = scratch_.alloc<int32_t>(L);
    int32_t* d_S = scratch_.alloc<int32_t>(static_cast<size_t>(B) * L);
    float* d_U_i = scratch_.alloc<float>(static_cast<size_t>(B) * L * 22);
    float* d_N_counts = scratch_.alloc<float>(static_cast<size_t>(B) * L * 22);
    uint8_t* d_cov_mask = scratch_.alloc<uint8_t>(static_cast<size_t>(B) * L);
    float* d_out_U = scratch_.alloc<float>(B);
    float* d_out_ll = scratch_.alloc<float>(B);

    CUDA_CHECK(cudaMemcpyAsync(d_h, h_masked.data(), h_masked.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_h_orig, potts.h.data(), potts.h.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_J, potts.J.data(), potts.J.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_E_idx, potts.edge_idx.data(), potts.edge_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_mask_i, potts.mask_i.data(), L * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_mask_ij, potts.mask_ij.data(), potts.mask_ij.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_mut, h_mut.data(), L * sizeof(uint8_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_C_chain, h_C_chain.data(), L * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_S, h_S_init.data(), h_S_init.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

    int num_sweeps = std::max(1, opts.num_sweeps);
    int n_anneal = static_cast<int>(opts.annealing_fraction * num_sweeps);
    int w_eff = std::min(opts.lcp_window, L);
    int min_N = static_cast<int>(0.9f * static_cast<float>(w_eff));
    float exp_ent_min = std::exp(opts.lcp_entropy_min);

    int BL = B * L;
    for (int step = 0; step < num_sweeps; ++step) {
        float T_i;
        if (n_anneal > 1 && step < n_anneal) {
            float frac = static_cast<float>(step) / static_cast<float>(n_anneal - 1);
            T_i = opts.temperature_init + frac * (opts.temperature - opts.temperature_init);
        } else {
            T_i = opts.temperature;
        }
        float inv_T = 1.0f / std::max(T_i, 1e-6f);

        potts_local_energy_kernel<<<BL, 32, 0, stream_>>>(
            d_S, d_h, d_J, d_E_idx, d_mask_i, d_mask_ij, d_U_i, B, L, K);

        if (opts.use_lcp_penalty && L >= 2) {
            lcp_counts_kernel<<<BL, 1, 0, stream_>>>(d_S, d_C_chain, d_N_counts, d_cov_mask, B, L, w_eff, min_N);
            lcp_add_grad_kernel<<<BL, 32, 0, stream_>>>(
                d_S, d_C_chain, d_N_counts, d_cov_mask, d_U_i, B, L, w_eff, exp_ent_min);
        }

        potts_dlmc_step_kernel<<<(BL + 255) / 256, 256, 0, stream_>>>(
            d_S, d_U_i, d_mut, B, L, inv_T, opts.dlmc_dt, opts.greedy,
            static_cast<uint32_t>(opts.seed), static_cast<uint32_t>(step));
    }

    // Final exact energy & pseudolikelihood under unmasked h_orig
    potts_local_energy_kernel<<<BL, 32, 0, stream_>>>(
        d_S, d_h_orig, d_J, d_E_idx, d_mask_i, d_mask_ij, d_U_i, B, L, K);
    potts_final_score_kernel<<<B, 1, 0, stream_>>>(d_S, d_h_orig, d_U_i, d_mask_i, d_out_U, d_out_ll, B, L);

    std::vector<float> h_U(B), h_ll(B);
    CUDA_CHECK(cudaMemcpyAsync(sampled_seq_out, d_S, static_cast<size_t>(BL) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(h_U.data(), d_out_U, B * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(h_ll.data(), d_out_ll, B * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    for (int b = 0; b < B; ++b) {
        if (sampled_energy_out) sampled_energy_out[b] = static_cast<double>(h_U[b]);
        if (sampled_ll_out) sampled_ll_out[b] = static_cast<double>(h_ll[b]);
    }
}

}  // namespace invfold
}  // namespace vprot
