#pragma once

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "ef2inv_types.hpp"

namespace vprot::ef2inv {

// ============================================================================
// Constant AA permutation tables on device
// ============================================================================
__device__ __constant__ int D_FT_TO_LM_AA[20] = {
    1, 6, 13, 9, 19, 12, 5, 2, 17, 8, 0, 11, 16, 14, 10, 4, 7, 18, 15, 3
};

// ============================================================================
// Softmax(logits / T) forward & backward over [L_b, 20]
// ============================================================================
__global__ void ef2_softmax_temp_fwd_k(
    const float* __restrict__ logits,
    float* __restrict__ probs,
    int L_b, float inv_T) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= L_b) return;
    const float* lg = logits + i * 20;
    float* pr = probs + i * 20;
    float mx = -1e30f;
    for (int a = 0; a < 20; ++a) mx = fmaxf(mx, lg[a] * inv_T);
    float sum = 0.0f;
    float tmp[20];
    for (int a = 0; a < 20; ++a) {
        tmp[a] = expf(lg[a] * inv_T - mx);
        sum += tmp[a];
    }
    float inv_s = 1.0f / sum;
    for (int a = 0; a < 20; ++a) pr[a] = tmp[a] * inv_s;
}

__global__ void ef2_softmax_temp_bwd_k(
    const float* __restrict__ probs,
    const float* __restrict__ dprobs,
    float* __restrict__ dlogits,
    int L_b, float inv_T) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= L_b) return;
    const float* pr = probs + i * 20;
    const float* dp = dprobs + i * 20;
    float* dl = dlogits + i * 20;
    float dot = 0.0f;
    for (int a = 0; a < 20; ++a) dot += pr[a] * dp[a];
    for (int a = 0; a < 20; ++a) dl[a] = pr[a] * (dp[a] - dot) * inv_T;
}

// Splice soft aatype into s_inputs [T, Si] at offset Ct=384 (target one-hot, binder soft probs)
__global__ void ef2_splice_soft_aatype_k(
    const int* __restrict__ target_ft_aa,  // [L_t] in 0..19
    const float* __restrict__ binder_probs, // [L_b, 20]
    float* __restrict__ s_inputs,           // [T, Si]
    int L_t, int L_b, int Ct, int Si) {
    int T = L_t + L_b;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(T) * FT_NUM_RES_TYPES) return;
    int t = static_cast<int>(idx / FT_NUM_RES_TYPES);
    int k = static_cast<int>(idx % FT_NUM_RES_TYPES);
    float val = 0.0f;
    if (t < L_t) {
        int aa = target_ft_aa[t];
        val = (k == aa + FT_AA_OFFSET) ? 1.0f : 0.0f;
    } else {
        int bi = t - L_t;
        if (k >= FT_AA_OFFSET && k < FT_AA_OFFSET + 20) {
            val = binder_probs[bi * 20 + (k - FT_AA_OFFSET)];
        }
    }
    s_inputs[static_cast<size_t>(t) * Si + Ct + k] = val;
}

// Extract binder soft-aatype gradient [L_b, 20] from ds_inputs [T, Si]
__global__ void ef2_extract_binder_grad_k(
    const float* __restrict__ ds_inputs,
    float* __restrict__ d_binder_probs,
    int L_t, int L_b, int Ct, int Si) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L_b * 20) return;
    int bi = idx / 20;
    int a = idx % 20;
    d_binder_probs[idx] = ds_inputs[static_cast<size_t>(L_t + bi) * Si + Ct + FT_AA_OFFSET + a];
}

// ============================================================================
// Distogram bin midpoints (128 bins: lower=1.0, linspace(2, 52, 127), upper=57.0)
// Matches get_mid_points() in Biohub binder_design.py exactly.
// ============================================================================
inline std::vector<float> make_ef2_bin_midpoints(int n_bins = 128) {
    std::vector<float> edges(n_bins + 1);
    edges[0] = 1.0f;
    for (int i = 0; i < n_bins - 1; ++i) {
        edges[1 + i] = 2.0f + 50.0f * (static_cast<float>(i) / static_cast<float>(n_bins - 2));
    }
    edges[n_bins] = 57.0f;
    std::vector<float> mid(n_bins);
    for (int i = 0; i < n_bins; ++i) {
        mid[i] = 0.5f * (edges[i] + edges[i + 1]);
    }
    return mid;
}

// ============================================================================
// Contact loss kernels: binned_entropy + masked_min_k + exact analytical backward
// Zero atomics! One thread per (i, j) for entropy & backward, one thread per row i for min-k.
// ============================================================================
__global__ void ef2_binned_entropy_fwd_k(
    const float* __restrict__ dgram,     // [T, T, B]
    const float* __restrict__ bin_dist,  // [B]
    float* __restrict__ entropy,         // [T, T]
    int T, int B, float cutoff) {
    size_t ij = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (ij >= static_cast<size_t>(T) * T) return;
    const float* d = dgram + ij * B;

    float mx_all = -1e30f;
    float mx_cut = -1e30f;
    for (int b = 0; b < B; ++b) {
        float v = d[b];
        mx_all = fmaxf(mx_all, v);
        float vm = (bin_dist[b] < cutoff) ? v : (v - 1e7f);
        mx_cut = fmaxf(mx_cut, vm);
    }
    float sum_all = 0.0f;
    float sum_cut = 0.0f;
    for (int b = 0; b < B; ++b) {
        float v = d[b];
        sum_all += expf(v - mx_all);
        float vm = (bin_dist[b] < cutoff) ? v : (v - 1e7f);
        sum_cut += expf(vm - mx_cut);
    }
    float lse_all = mx_all + logf(sum_all);
    float inv_cut = 1.0f / sum_cut;
    float H = 0.0f;
    for (int b = 0; b < B; ++b) {
        float v = d[b];
        float vm = (bin_dist[b] < cutoff) ? v : (v - 1e7f);
        float q = expf(vm - mx_cut) * inv_cut;
        float log_p = v - lse_all;
        H -= q * log_p;
    }
    entropy[ij] = H;
}

// Compute per-row masked_min_k (k <= 8) and write active pair weights w_pair [T, T]
// so backward is a clean parallel pass over (i, j) with ZERO atomics!
__global__ void ef2_contact_mink_weights_k(
    const float* __restrict__ metric,     // [T, T]
    const uint8_t* __restrict__ row_mask, // [T] (chain_mask)
    const uint8_t* __restrict__ col_mask, // [T] (binder_mask)
    float* __restrict__ row_vals,         // [T]
    float* __restrict__ pair_grad_scale,  // [T, T]
    int T, int k, int min_sep, float loss_weight) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T) return;

    // Zero this row's pair_grad_scale
    for (int j = 0; j < T; ++j) {
        pair_grad_scale[static_cast<size_t>(i) * T + j] = 0.0f;
    }
    if (!row_mask[i]) {
        row_vals[i] = 0.0f;
        return;
    }

    int n_rows_active = 0;
    for (int r = 0; r < T; ++r) n_rows_active += row_mask[r] ? 1 : 0;
    float row_scale = loss_weight / (static_cast<float>(n_rows_active) + 1e-8f);

    float best_v[8];
    int best_j[8];
    for (int m = 0; m < k; ++m) {
        best_v[m] = 1e30f;
        best_j[m] = -1;
    }
    int valid_cnt = 0;
    for (int j = 0; j < T; ++j) {
        if (!col_mask[j]) continue;
        if (min_sep > 0 && abs(i - j) < min_sep) continue;
        float v = metric[static_cast<size_t>(i) * T + j];
        ++valid_cnt;
        // Insert into sorted top-k smallest (stable tie-break by smaller j)
        if (v < best_v[k - 1]) {
            int pos = k - 1;
            while (pos > 0 && v < best_v[pos - 1]) {
                best_v[pos] = best_v[pos - 1];
                best_j[pos] = best_j[pos - 1];
                --pos;
            }
            best_v[pos] = v;
            best_j[pos] = j;
        }
    }
    int used = (valid_cnt < k) ? valid_cnt : k;
    float sum = 0.0f;
    float pair_w = row_scale / (static_cast<float>(used) + 1e-8f);
    for (int m = 0; m < used; ++m) {
        sum += best_v[m];
        if (best_j[m] >= 0) {
            pair_grad_scale[static_cast<size_t>(i) * T + best_j[m]] = pair_w;
        }
    }
    row_vals[i] = sum / (static_cast<float>(used) + 1e-8f);
}

// Exact analytical backward of binned_entropy accumulated into d_dgram [T, T, B]:
//   dH/dd_b = (p_b - q_b) - q_b * (log_p_b + H)
__global__ void ef2_binned_entropy_bwd_k(
    const float* __restrict__ dgram,           // [T, T, B]
    const float* __restrict__ bin_dist,        // [B]
    const float* __restrict__ pair_grad_scale, // [T, T]
    float* __restrict__ d_dgram,               // [T, T, B] (accumulated +=)
    int T, int B, float cutoff) {
    size_t ij = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (ij >= static_cast<size_t>(T) * T) return;
    float scale = pair_grad_scale[ij];
    if (scale == 0.0f) return;

    const float* d = dgram + ij * B;
    float* dd = d_dgram + ij * B;

    float mx_all = -1e30f;
    float mx_cut = -1e30f;
    for (int b = 0; b < B; ++b) {
        float v = d[b];
        mx_all = fmaxf(mx_all, v);
        float vm = (bin_dist[b] < cutoff) ? v : (v - 1e7f);
        mx_cut = fmaxf(mx_cut, vm);
    }
    float sum_all = 0.0f;
    float sum_cut = 0.0f;
    for (int b = 0; b < B; ++b) {
        float v = d[b];
        sum_all += expf(v - mx_all);
        float vm = (bin_dist[b] < cutoff) ? v : (v - 1e7f);
        sum_cut += expf(vm - mx_cut);
    }
    float lse_all = mx_all + logf(sum_all);
    float inv_all = 1.0f / sum_all;
    float inv_cut = 1.0f / sum_cut;

    float H = 0.0f;
    for (int b = 0; b < B; ++b) {
        float v = d[b];
        float vm = (bin_dist[b] < cutoff) ? v : (v - 1e7f);
        float q = expf(vm - mx_cut) * inv_cut;
        H -= q * (v - lse_all);
    }
    for (int b = 0; b < B; ++b) {
        float v = d[b];
        float vm = (bin_dist[b] < cutoff) ? v : (v - 1e7f);
        float p = expf(v - mx_all) * inv_all;
        float q = expf(vm - mx_cut) * inv_cut;
        float log_p = v - lse_all;
        float dH_dv = (p - q) - q * (log_p + H);
        dd[b] += scale * dH_dv;
    }
}

// ============================================================================
// Globularity loss (Algorithm 13): binder lower-triangle E[d^2] -> Rg -> ELU
// ============================================================================
__global__ void ef2_glob_pair_sq_k(
    const float* __restrict__ dgram,    // [T, T, B]
    const float* __restrict__ bin_dist, // [B]
    float* __restrict__ e_sq_out,       // [L_b, L_b]
    int T, int L_t, int L_b, int B) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(L_b) * L_b) return;
    int bi = static_cast<int>(idx / L_b);
    int bj = static_cast<int>(idx % L_b);
    if (bj >= bi) {
        e_sq_out[idx] = 0.0f;
        return;
    }
    const float* d = dgram + (static_cast<size_t>(L_t + bi) * T + (L_t + bj)) * B;
    float mx = -1e30f;
    for (int b = 0; b < B; ++b) mx = fmaxf(mx, d[b]);
    float sum = 0.0f;
    for (int b = 0; b < B; ++b) sum += expf(d[b] - mx);
    float inv_s = 1.0f / sum;
    float esq = 0.0f;
    for (int b = 0; b < B; ++b) {
        float p = expf(d[b] - mx) * inv_s;
        float bd = fminf(bin_dist[b], 27.0f);
        esq += p * bd * bd;
    }
    e_sq_out[idx] = esq;
}

__global__ void ef2_glob_bwd_k(
    const float* __restrict__ dgram,    // [T, T, B]
    const float* __restrict__ bin_dist, // [B]
    float* __restrict__ d_dgram,        // [T, T, B] (+=)
    int T, int L_t, int L_b, int B, float d_esq_scale) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(L_b) * L_b) return;
    int bi = static_cast<int>(idx / L_b);
    int bj = static_cast<int>(idx % L_b);
    if (bj >= bi) return;
    size_t off = (static_cast<size_t>(L_t + bi) * T + (L_t + bj)) * B;
    const float* d = dgram + off;
    float* dd = d_dgram + off;

    float mx = -1e30f;
    for (int b = 0; b < B; ++b) mx = fmaxf(mx, d[b]);
    float sum = 0.0f;
    for (int b = 0; b < B; ++b) sum += expf(d[b] - mx);
    float inv_s = 1.0f / sum;
    float esq = 0.0f;
    for (int b = 0; b < B; ++b) {
        float p = expf(d[b] - mx) * inv_s;
        float bd = fminf(bin_dist[b], 27.0f);
        esq += p * bd * bd;
    }
    for (int b = 0; b < B; ++b) {
        float p = expf(d[b] - mx) * inv_s;
        float bd = fminf(bin_dist[b], 27.0f);
        dd[b] += d_esq_scale * p * (bd * bd - esq);
    }
}

// ============================================================================
// Epitope loss: -log(sum_{b<cutoff} softmax(d)_b + 1e-8) -> masked_min_k(k=5)
// ============================================================================
__global__ void ef2_epitope_measure_fwd_k(
    const float* __restrict__ dgram,    // [T, T, B]
    const float* __restrict__ bin_dist, // [B]
    float* __restrict__ measure,        // [T, T]
    int T, int B, float cutoff) {
    size_t ij = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (ij >= static_cast<size_t>(T) * T) return;
    const float* d = dgram + ij * B;
    float mx = -1e30f;
    for (int b = 0; b < B; ++b) mx = fmaxf(mx, d[b]);
    float sum = 0.0f;
    for (int b = 0; b < B; ++b) sum += expf(d[b] - mx);
    float inv_s = 1.0f / sum;
    float p_pos = 0.0f;
    for (int b = 0; b < B; ++b) {
        if (bin_dist[b] < cutoff) p_pos += expf(d[b] - mx) * inv_s;
    }
    measure[ij] = -logf(p_pos + 1e-8f);
}

__global__ void ef2_epitope_measure_bwd_k(
    const float* __restrict__ dgram,           // [T, T, B]
    const float* __restrict__ bin_dist,        // [B]
    const float* __restrict__ pair_grad_scale, // [T, T]
    float* __restrict__ d_dgram,               // [T, T, B] (+=)
    int T, int B, float cutoff) {
    size_t ij = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (ij >= static_cast<size_t>(T) * T) return;
    float scale = pair_grad_scale[ij];
    if (scale == 0.0f) return;
    const float* d = dgram + ij * B;
    float* dd = d_dgram + ij * B;

    float mx = -1e30f;
    for (int b = 0; b < B; ++b) mx = fmaxf(mx, d[b]);
    float sum = 0.0f;
    for (int b = 0; b < B; ++b) sum += expf(d[b] - mx);
    float inv_s = 1.0f / sum;
    float p_pos = 0.0f;
    for (int b = 0; b < B; ++b) {
        if (bin_dist[b] < cutoff) p_pos += expf(d[b] - mx) * inv_s;
    }
    float coeff = -scale / (p_pos + 1e-8f);
    for (int b = 0; b < B; ++b) {
        float p = expf(d[b] - mx) * inv_s;
        float ind = (bin_dist[b] < cutoff) ? 1.0f : 0.0f;
        dd[b] += coeff * p * (ind - p_pos);
    }
}

// ============================================================================
// Algorithm 14 ESMC Pseudo-perplexity NLL (straight-through continuous inputs)
// ============================================================================
// Build masked straight-through input one-hot [n_passes, L_b + 2, vocab]
// and target_esm [L_b, 20] from binder_probs [L_b, 20].
__global__ void ef2_build_plm_inputs_k(
    const float* __restrict__ binder_probs, // [L_b, 20] (FT order)
    const uint8_t* __restrict__ pass_masks, // [n_passes, L_b] (1 = masked)
    float* __restrict__ target_esm,         // [L_b, 20] (ESM order)
    float* __restrict__ masked_chunks,      // [n_passes * (L_b + 2), vocab]
    int L_b, int n_passes, int vocab, bool straight_through = true) {
    int seq_len = L_b + 2;
    int total_rows = n_passes * seq_len;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(total_rows) * vocab) return;

    int row = static_cast<int>(idx / vocab);
    int v = static_cast<int>(idx % vocab);
    int pass = row / seq_len;
    int pos = row % seq_len;

    if (pos == 0) {
        masked_chunks[idx] = (v == ESM_CLS_ID) ? 1.0f : 0.0f;
        return;
    }
    if (pos == seq_len - 1) {
        masked_chunks[idx] = (v == ESM_EOS_ID) ? 1.0f : 0.0f;
        return;
    }
    int bi = pos - 1;
    // Compute argmax of binder_probs[bi] in ESM AA order (for straight-through forward value)
    int best_esm = 0;
    float best_p = -1.0f;
    float esm_p_for_v = 0.0f;
    for (int ft = 0; ft < 20; ++ft) {
        float p = binder_probs[bi * 20 + ft];
        int esm = D_FT_TO_LM_AA[ft];
        if (pass == 0 && v == 0) {
            target_esm[bi * 20 + esm] = p;
        }
        if (v == ESM_AA_OFFSET + esm) {
            esm_p_for_v = p;
        }
        if (p > best_p || (p == best_p && esm < best_esm)) {
            best_p = p;
            best_esm = esm;
        }
    }
    if (pass_masks[pass * L_b + bi]) {
        masked_chunks[idx] = (v == ESM_MASK_ID) ? 1.0f : 0.0f;
    } else if (straight_through) {
        masked_chunks[idx] = (v == ESM_AA_OFFSET + best_esm) ? 1.0f : 0.0f;
    } else {
        masked_chunks[idx] = esm_p_for_v;
    }
}

// Forward & backward of masked soft-target NLL over logits [n_passes * (L_b + 2), vocab].
// Writes per-masked-token NLL into nll_buf [n_passes * L_b], exact d_logits [total_rows, vocab],
// and exact direct target gradient d_target_esm_direct [n_passes * L_b, 20] (reduced over passes).
__global__ void ef2_plm_nll_fwd_bwd_k(
    const float* __restrict__ logits,       // [n_passes * (L_b + 2), vocab]
    const float* __restrict__ target_esm,   // [L_b, 20]
    const uint8_t* __restrict__ pass_masks, // [n_passes, L_b]
    float* __restrict__ nll_buf,            // [n_passes * L_b]
    float* __restrict__ d_logits,           // [n_passes * (L_b + 2), vocab]
    float* __restrict__ d_target_per_pass,  // [n_passes * L_b, 20]
    int L_b, int n_passes, int vocab, int total_masked) {
    int seq_len = L_b + 2;
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_passes * seq_len) return;

    int pass = row / seq_len;
    int pos = row % seq_len;
    float* dl = d_logits + static_cast<size_t>(row) * vocab;

    if (pos == 0 || pos == seq_len - 1) {
        for (int v = 0; v < vocab; ++v) dl[v] = 0.0f;
        return;
    }
    int bi = pos - 1;
    int m_idx = pass * L_b + bi;
    float* dt = d_target_per_pass + static_cast<size_t>(m_idx) * 20;

    if (!pass_masks[m_idx]) {
        nll_buf[m_idx] = 0.0f;
        for (int v = 0; v < vocab; ++v) dl[v] = 0.0f;
        for (int a = 0; a < 20; ++a) dt[a] = 0.0f;
        return;
    }

    const float* lg = logits + static_cast<size_t>(row) * vocab;
    float mx = -1e30f;
    for (int v = 0; v < vocab; ++v) mx = fmaxf(mx, lg[v]);
    float sum = 0.0f;
    for (int v = 0; v < vocab; ++v) sum += expf(lg[v] - mx);
    float lse = mx + logf(sum);
    float inv_s = 1.0f / sum;
    float inv_m = 1.0f / static_cast<float>(total_masked);

    const float* tw = target_esm + bi * 20;
    float tw_sum = 0.0f;
    float nll = 0.0f;
    for (int a = 0; a < 20; ++a) {
        float lp = lg[ESM_AA_OFFSET + a] - lse;
        tw_sum += tw[a];
        nll -= lp * tw[a];
        dt[a] = -lp * inv_m;
    }
    nll_buf[m_idx] = nll;

    // d( -sum_a tw_a * log_softmax(lg)_{4+a} ) / d lg_v = (p_v * sum_a tw_a - I[v=4+a]*tw_a) / total_masked
    for (int v = 0; v < vocab; ++v) {
        float p = expf(lg[v] - mx) * inv_s;
        float t = (v >= ESM_AA_OFFSET && v < ESM_AA_OFFSET + 20) ? tw[v - ESM_AA_OFFSET] : 0.0f;
        dl[v] = (p * tw_sum - t) * inv_m;
    }
}

// Combine direct target grad + unmasked straight-through embedding grad into d_binder_probs [L_b, 20] (FT order)
__global__ void ef2_plm_reduce_binder_grad_k(
    const float* __restrict__ d_target_per_pass, // [n_passes * L_b, 20]
    const float* __restrict__ d_chunks,          // [n_passes * (L_b + 2), vocab]
    const uint8_t* __restrict__ pass_masks,      // [n_passes, L_b]
    float* __restrict__ d_binder_probs,          // [L_b, 20] (FT order)
    int L_b, int n_passes, int vocab) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L_b * 20) return;
    int bi = idx / 20;
    int ft = idx % 20;
    int esm = D_FT_TO_LM_AA[ft];
    int seq_len = L_b + 2;

    float acc = 0.0f;
    for (int p = 0; p < n_passes; ++p) {
        int m_idx = p * L_b + bi;
        // Direct target gradient (nonzero only on masked positions)
        acc += d_target_per_pass[static_cast<size_t>(m_idx) * 20 + esm];
        // Straight-through input gradient (nonzero only on unmasked positions)
        if (!pass_masks[m_idx]) {
            int row = p * seq_len + (bi + 1);
            acc += d_chunks[static_cast<size_t>(row) * vocab + (ESM_AA_OFFSET + esm)];
        }
    }
    d_binder_probs[idx] = acc;
}

// ============================================================================
// Normalized gradient & SGD step (exact match to normalized_gradient_tensor)
// ============================================================================
inline void apply_normalized_sgd_step_host(
    std::vector<float>& logits,
    const std::vector<float>& g_struct,
    const std::vector<float>& g_plm,
    const std::vector<float>& grad_mask,
    int L_b, float plm_weight, float lr, float temperature) {
    auto normalize_grad = [&](const std::vector<float>& g) -> std::vector<float> {
        std::vector<float> out(static_cast<size_t>(L_b) * 20, 0.0f);
        double norm_sq = 0.0;
        int eff_L = 0;
        for (int i = 0; i < L_b; ++i) {
            double row_sq = 0.0;
            for (int a = 0; a < 20; ++a) {
                size_t k = static_cast<size_t>(i) * 20 + a;
                float mg = g[k] * grad_mask[k];
                out[k] = mg;
                row_sq += static_cast<double>(mg) * mg;
            }
            if (row_sq > 0.0) ++eff_L;
            norm_sq += row_sq;
        }
        double scale = std::sqrt(static_cast<double>(eff_L)) / (std::sqrt(norm_sq) + 1e-7);
        for (size_t k = 0; k < out.size(); ++k) {
            out[k] = static_cast<float>(out[k] * scale) * grad_mask[k];
        }
        return out;
    };

    auto ns = normalize_grad(g_struct);
    auto np = normalize_grad(g_plm);
    float step_lr = lr * temperature;
    for (size_t k = 0; k < logits.size(); ++k) {
        float comb = ns[k] + plm_weight * np[k];
        logits[k] -= step_lr * comb;
    }
}

// Algorithm 15 Distogram ipTM Proxy (host float64 accumulation over [T, T, B])
inline float compute_distogram_iptm_proxy_host(
    const float* dgram,
    const std::vector<float>& bin_dist,
    int L_t, int L_b, int B, float cutoff = 22.0f) {
    int T = L_t + L_b;
    std::vector<double> entropies;
    entropies.reserve(static_cast<size_t>(L_b) * L_t);
    for (int bi = 0; bi < L_b; ++bi) {
        int row = L_t + bi;
        for (int tj = 0; tj < L_t; ++tj) {
            const float* d = dgram + (static_cast<size_t>(row) * T + tj) * B;
            double mx = -1e300;
            for (int b = 0; b < B; ++b) mx = std::max(mx, static_cast<double>(d[b]));
            double sum = 0.0;
            for (int b = 0; b < B; ++b) sum += std::exp(static_cast<double>(d[b]) - mx);
            double inv_s = 1.0 / sum;
            double p_cut_sum = 0.0;
            for (int b = 0; b < B; ++b) {
                if (bin_dist[b] < cutoff) p_cut_sum += std::exp(static_cast<double>(d[b]) - mx) * inv_s;
            }
            double H = 0.0;
            for (int b = 0; b < B; ++b) {
                if (bin_dist[b] < cutoff) {
                    double pc = (std::exp(static_cast<double>(d[b]) - mx) * inv_s) / (p_cut_sum + 1e-8);
                    H -= pc * std::log(pc + 1e-10);
                }
            }
            entropies.push_back(H);
        }
    }
    std::sort(entropies.begin(), entropies.end());
    int k = std::min(L_b, static_cast<int>(entropies.size()));
    double mean_h = 0.0;
    for (int i = 0; i < k; ++i) mean_h += entropies[i];
    mean_h /= std::max(1, k);
    double conf = 1.0 - mean_h / std::log(51.0);
    return static_cast<float>(std::max(0.0, std::min(1.0, conf)));
}

}  // namespace vprot::ef2inv
