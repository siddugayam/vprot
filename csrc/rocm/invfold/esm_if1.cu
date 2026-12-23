#include "esm_if1.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace vprot {
namespace invfold {

namespace {

// ============================================================================
// ESM-IF1 Elementwise, GVP, Normalization, Attention, and Sampling Kernels
// ============================================================================

__global__ void transpose_n_c_3_to_n_3_c_kernel(const float* __restrict__ in,
                                                float* __restrict__ out,
                                                int N, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * C * 3;
    if (idx < total) {
        int xyz = static_cast<int>(idx % 3);
        size_t tmp = idx / 3;
        int c = static_cast<int>(tmp % C);
        int n = static_cast<int>(tmp / C);
        out[(static_cast<size_t>(n) * 3 + xyz) * C + c] = in[idx];
    }
}

__global__ void gvp_norm_cat_kernel(const float* __restrict__ s_in,
                                    const float* __restrict__ vh,
                                    float* __restrict__ sv_cat,
                                    int N, int si, int h_dim, float eps) {
    int n = blockIdx.x;
    if (n >= N) return;
    int total_c = si + h_dim;
    const float* sr = s_in + static_cast<size_t>(n) * si;
    const float* v0 = vh + (static_cast<size_t>(n) * 3 + 0) * h_dim;
    const float* v1 = vh + (static_cast<size_t>(n) * 3 + 1) * h_dim;
    const float* v2 = vh + (static_cast<size_t>(n) * 3 + 2) * h_dim;
    float* dst = sv_cat + static_cast<size_t>(n) * total_c;
    for (int c = threadIdx.x; c < total_c; c += blockDim.x) {
        if (c < si) {
            dst[c] = sr[c];
        } else {
            int h = c - si;
            float a = v0[h], b = v1[h], d = v2[h];
            dst[c] = sqrtf(a * a + b * b + d * d + eps);
        }
    }
}

__global__ void relu_inplace_kernel(float* __restrict__ x, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n && x[idx] < 0.0f) x[idx] = 0.0f;
}

__global__ void gvp_transpose_and_gate_kernel(const float* __restrict__ vv,
                                              const float* __restrict__ gate_logits,
                                              float* __restrict__ v_out,
                                              int N, int vo,
                                              bool apply_sigmoid,
                                              bool use_gate_logits,
                                              float eps) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * vo;
    if (idx >= total) return;
    int n = static_cast<int>(idx / vo);
    int c = static_cast<int>(idx % vo);
    float x = vv[(static_cast<size_t>(n) * 3 + 0) * vo + c];
    float y = vv[(static_cast<size_t>(n) * 3 + 1) * vo + c];
    float z = vv[(static_cast<size_t>(n) * 3 + 2) * vo + c];
    if (apply_sigmoid) {
        float g;
        if (use_gate_logits) {
            g = gate_logits[idx];
        } else {
            g = sqrtf(x * x + y * y + z * z + eps);
        }
        float sig = 1.0f / (1.0f + expf(-g));
        x *= sig;
        y *= sig;
        z *= sig;
    }
    float* dst = v_out + idx * 3;
    dst[0] = x;
    dst[1] = y;
    dst[2] = z;
}

// GVP vector LayerNorm: matches gvp_modules.LayerNorm (eps = 1e-4)
__global__ void gvp_vector_layernorm_kernel(float* __restrict__ v, int N, int nv, float eps) {
    int n = blockIdx.x;
    if (n >= N) return;
    float* vr = v + static_cast<size_t>(n) * nv * 3;
    extern __shared__ float smem[];
    float sum_vn = 0.0f;
    float sum_cnt = 0.0f;
    for (int c = threadIdx.x; c < nv; c += blockDim.x) {
        float x = vr[c * 3 + 0], y = vr[c * 3 + 1], z = vr[c * 3 + 2];
        float vn = x * x + y * y + z * z + eps;
        if (vn > 2.0f * eps) {
            sum_vn += vn;
            sum_cnt += 1.0f;
        }
    }
    smem[threadIdx.x] = sum_vn;
    smem[blockDim.x + threadIdx.x] = sum_cnt;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            smem[threadIdx.x] += smem[threadIdx.x + s];
            smem[blockDim.x + threadIdx.x] += smem[blockDim.x + threadIdx.x + s];
        }
        __syncthreads();
    }
    float vn_mean = smem[0] / (eps + smem[blockDim.x]);
    float inv_vn = 1.0f / sqrtf(vn_mean + eps);
    for (int c = threadIdx.x; c < nv; c += blockDim.x) {
        float x = vr[c * 3 + 0], y = vr[c * 3 + 1], z = vr[c * 3 + 2];
        float vn = x * x + y * y + z * z + eps;
        float m = (vn > 2.0f * eps) ? inv_vn : 0.0f;
        vr[c * 3 + 0] = x * m;
        vr[c * 3 + 1] = y * m;
        vr[c * 3 + 2] = z * m;
    }
}

// Assemble message input tile: [node[src], edge, node[dst]] for edges [e_start .. e_start + count - 1]
__global__ void gvp_gather_edge_inputs_kernel(
    const float* __restrict__ node_s,
    const float* __restrict__ node_v,
    const float* __restrict__ edge_s,
    const float* __restrict__ edge_v,
    const int32_t* __restrict__ edge_src,
    const int32_t* __restrict__ edge_dst,
    float* __restrict__ out_s,
    float* __restrict__ out_v,
    int e_start, int count, int ns, int nv, int es, int ev) {
    int e_local = blockIdx.x;
    if (e_local >= count) return;
    int e = e_start + e_local;
    int src = edge_src[e];
    int dst = edge_dst[e];

    int out_s_dim = ns + es + ns;
    float* ds = out_s + static_cast<size_t>(e_local) * out_s_dim;
    for (int c = threadIdx.x; c < out_s_dim; c += blockDim.x) {
        if (c < ns) {
            ds[c] = node_s[static_cast<size_t>(src) * ns + c];
        } else if (c < ns + es) {
            ds[c] = edge_s[static_cast<size_t>(e) * es + (c - ns)];
        } else {
            ds[c] = node_s[static_cast<size_t>(dst) * ns + (c - ns - es)];
        }
    }

    int out_v_dim = nv + ev + nv;
    float* dv = out_v + static_cast<size_t>(e_local) * out_v_dim * 3;
    for (int c = threadIdx.x; c < out_v_dim * 3; c += blockDim.x) {
        int ch = c / 3;
        int xyz = c % 3;
        if (ch < nv) {
            dv[c] = node_v[(static_cast<size_t>(src) * nv + ch) * 3 + xyz];
        } else if (ch < nv + ev) {
            dv[c] = edge_v[(static_cast<size_t>(e) * ev + (ch - nv)) * 3 + xyz];
        } else {
            dv[c] = node_v[(static_cast<size_t>(dst) * nv + (ch - nv - ev)) * 3 + xyz];
        }
    }
}

// Deterministic CSR incoming-edge mean aggregation (ZERO atomicAdd!)
__global__ void gvp_csr_mean_aggr_kernel(
    const float* __restrict__ msg_s,
    const float* __restrict__ msg_v,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ in_edges,
    float* __restrict__ dh_s,
    float* __restrict__ dh_v,
    int L, int ns, int nv) {
    int node = blockIdx.x;
    if (node >= L) return;
    int beg = row_ptr[node];
    int end = row_ptr[node + 1];
    int deg = end - beg;
    float inv_deg = (deg > 0) ? (1.0f / static_cast<float>(deg)) : 0.0f;

    float* out_s = dh_s + static_cast<size_t>(node) * ns;
    for (int c = threadIdx.x; c < ns; c += blockDim.x) {
        float acc = 0.0f;
        for (int p = beg; p < end; ++p) {
            int e = in_edges[p];
            acc += msg_s[static_cast<size_t>(e) * ns + c];
        }
        out_s[c] = acc * inv_deg;
    }

    int nv3 = nv * 3;
    float* out_v = dh_v + static_cast<size_t>(node) * nv3;
    for (int c = threadIdx.x; c < nv3; c += blockDim.x) {
        float acc = 0.0f;
        for (int p = beg; p < end; ++p) {
            int e = in_edges[p];
            acc += msg_v[static_cast<size_t>(e) * nv3 + c];
        }
        out_v[c] = acc * inv_deg;
    }
}

__global__ void add_inplace_kernel(float* __restrict__ a, const float* __restrict__ b, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) a[idx] += b[idx];
}

// Rotate GVP output vectors into local frames R[L, 3, 3] and concat with scalar features [L, ns + 3*nv]
__global__ void rotate_and_cat_gvp_out_kernel(const float* __restrict__ s,
                                              const float* __restrict__ v,
                                              const float* __restrict__ R,
                                              float* __restrict__ out,
                                              int L, int ns, int nv) {
    int i = blockIdx.x;
    if (i >= L) return;
    const float* Ri = R + static_cast<size_t>(i) * 9;
    float e00 = Ri[0], e01 = Ri[1], e02 = Ri[2];
    float e10 = Ri[3], e11 = Ri[4], e12 = Ri[5];
    float e20 = Ri[6], e21 = Ri[7], e22 = Ri[8];

    int out_dim = ns + 3 * nv;
    float* dst = out + static_cast<size_t>(i) * out_dim;
    const float* sr = s + static_cast<size_t>(i) * ns;
    const float* vr = v + static_cast<size_t>(i) * nv * 3;

    for (int c = threadIdx.x; c < ns; c += blockDim.x) {
        dst[c] = sr[c];
    }
    for (int c = threadIdx.x; c < nv; c += blockDim.x) {
        float vx = vr[c * 3 + 0];
        float vy = vr[c * 3 + 1];
        float vz = vr[c * 3 + 2];
        // rotate(v, R^T): out[j] = dot(v, e_j)
        dst[ns + c * 3 + 0] = vx * e00 + vy * e01 + vz * e02;
        dst[ns + c * 3 + 1] = vx * e10 + vy * e11 + vz * e12;
        dst[ns + c * 3 + 2] = vx * e20 + vy * e21 + vz * e22;
    }
}

// DihedralFeatures Normalize: uses unbiased variance (D - 1) and (sqrt(var + eps) + eps)!
__global__ void dihedral_normalize_kernel(float* __restrict__ x,
                                          const float* __restrict__ gain,
                                          const float* __restrict__ bias,
                                          int L, int D, float eps) {
    int r = blockIdx.x;
    if (r >= L) return;
    float* xr = x + static_cast<size_t>(r) * D;
    extern __shared__ float smem[];

    float sum = 0.0f;
    for (int c = threadIdx.x; c < D; c += blockDim.x) sum += xr[c];
    smem[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    float mu = smem[0] / static_cast<float>(D);
    __syncthreads();

    float vsum = 0.0f;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float d = xr[c] - mu;
        vsum += d * d;
    }
    smem[threadIdx.x] = vsum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    float var_unbiased = smem[0] / static_cast<float>(D - 1);
    float sigma = sqrtf(var_unbiased + eps);
    float inv = 1.0f / (sigma + eps);
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        xr[c] = gain[c] * (xr[c] - mu) * inv + bias[c];
    }
}

// Add token embedding * sqrt(D) + sinusoidal positional embedding for encoder/decoder
__global__ void add_enc_tokens_and_pos_kernel(float* __restrict__ x,
                                              const float* __restrict__ tok_emb,
                                              int L, int D, int mask_idx, int pad_idx) {
    int t = blockIdx.x;
    if (t >= L) return;
    float scale = sqrtf(static_cast<float>(D));
    int half = D / 2;
    float pos = static_cast<float>(t + pad_idx + 1);
    float log_10k = logf(10000.0f) / static_cast<float>(half - 1);
    float* xr = x + static_cast<size_t>(t) * D;
    const float* te = tok_emb + static_cast<size_t>(mask_idx) * D;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float pe;
        if (c < half) {
            float freq = expf(static_cast<float>(c) * (-log_10k));
            pe = sinf(pos * freq);
        } else {
            float freq = expf(static_cast<float>(c - half) * (-log_10k));
            pe = cosf(pos * freq);
        }
        xr[c] += te[c] * scale + pe;
    }
}

__global__ void decoder_embed_full_kernel(const int32_t* __restrict__ tokens,
                                          const float* __restrict__ tok_emb,
                                          float* __restrict__ out,
                                          int L, int D, int pad_idx) {
    int t = blockIdx.x;
    if (t >= L) return;
    int tok = tokens[t];
    float scale = sqrtf(static_cast<float>(D));
    int half = D / 2;
    int pos_i = (tok != pad_idx) ? (t + pad_idx + 1) : pad_idx;
    float pos = static_cast<float>(pos_i);
    float log_10k = logf(10000.0f) / static_cast<float>(half - 1);
    float* dst = out + static_cast<size_t>(t) * D;
    const float* te = tok_emb + static_cast<size_t>(tok) * D;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float pe = 0.0f;
        if (pos_i != pad_idx) {
            if (c < half) {
                pe = sinf(pos * expf(static_cast<float>(c) * (-log_10k)));
            } else {
                pe = cosf(pos * expf(static_cast<float>(c - half) * (-log_10k)));
            }
        }
        dst[c] = te[c] * scale + pe;
    }
}

__global__ void decoder_embed_step_kernel(const int32_t* __restrict__ tokens_step,
                                          const float* __restrict__ tok_emb,
                                          float* __restrict__ out,
                                          int B, int step_t, int D, int pad_idx) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tok = tokens_step[b];
    float scale = sqrtf(static_cast<float>(D));
    int half = D / 2;
    int pos_i = (tok != pad_idx) ? (step_t + pad_idx + 1) : pad_idx;
    float pos = static_cast<float>(pos_i);
    float log_10k = logf(10000.0f) / static_cast<float>(half - 1);
    float* dst = out + static_cast<size_t>(b) * D;
    const float* te = tok_emb + static_cast<size_t>(tok) * D;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float pe = 0.0f;
        if (pos_i != pad_idx) {
            if (c < half) {
                pe = sinf(pos * expf(static_cast<float>(c) * (-log_10k)));
            } else {
                pe = cosf(pos * expf(static_cast<float>(c - half) * (-log_10k)));
            }
        }
        dst[c] = te[c] * scale + pe;
    }
}

// Transpose [L, H, Dh] -> [H, L, Dh]
__global__ void split_heads_kernel(const float* __restrict__ in,
                                   float* __restrict__ out,
                                   int L, int H, int Dh, float scale) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * H * Dh;
    if (idx < total) {
        int d = static_cast<int>(idx % Dh);
        size_t tmp = idx / Dh;
        int h = static_cast<int>(tmp % H);
        int t = static_cast<int>(tmp / H);
        out[(static_cast<size_t>(h) * L + t) * Dh + d] = in[idx] * scale;
    }
}

// Transpose [H, L, Dh] -> [L, H * Dh]
__global__ void merge_heads_kernel(const float* __restrict__ in,
                                   float* __restrict__ out,
                                   int L, int H, int Dh) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * H * Dh;
    if (idx < total) {
        int d = static_cast<int>(idx % Dh);
        size_t tmp = idx / Dh;
        int h = static_cast<int>(tmp % H);
        int t = static_cast<int>(tmp / H);
        out[(static_cast<size_t>(t) * H + h) * Dh + d] = in[(static_cast<size_t>(h) * L + t) * Dh + d];
    }
}

// Exact FP32 row-wise softmax on [H, Tq, Tk] with optional causal mask (for t_k > t_q)
__global__ void attn_softmax_kernel(float* __restrict__ scores,
                                    int H, int Tq, int Tk, bool causal) {
    int row = blockIdx.x;
    int total_rows = H * Tq;
    if (row >= total_rows) return;
    int tq = row % Tq;
    float* s = scores + static_cast<size_t>(row) * Tk;
    int max_k = causal ? (tq + 1) : Tk;
    if (max_k > Tk) max_k = Tk;

    extern __shared__ float smem[];
    float lmax = -1e30f;
    for (int k = threadIdx.x; k < max_k; k += blockDim.x) {
        float v = s[k];
        if (v > lmax) lmax = v;
    }
    smem[threadIdx.x] = lmax;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (threadIdx.x < st) {
            if (smem[threadIdx.x + st] > smem[threadIdx.x]) smem[threadIdx.x] = smem[threadIdx.x + st];
        }
        __syncthreads();
    }
    float mx = smem[0];
    __syncthreads();

    float lsum = 0.0f;
    for (int k = threadIdx.x; k < Tk; k += blockDim.x) {
        if (k < max_k) {
            float e = expf(s[k] - mx);
            s[k] = e;
            lsum += e;
        } else {
            s[k] = 0.0f;
        }
    }
    smem[threadIdx.x] = lsum;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (threadIdx.x < st) smem[threadIdx.x] += smem[threadIdx.x + st];
        __syncthreads();
    }
    float inv = 1.0f / smem[0];
    for (int k = threadIdx.x; k < Tk; k += blockDim.x) {
        s[k] *= inv;
    }
}

// Write single-step K/V [B, H*Dh] into cache [B, H, max_T, Dh] at time index step_t
__global__ void write_kv_cache_kernel(const float* __restrict__ k_step,
                                      const float* __restrict__ v_step,
                                      float* __restrict__ k_cache,
                                      float* __restrict__ v_cache,
                                      int B, int H, int max_T, int Dh, int step_t) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * H * Dh;
    if (idx < total) {
        int d = static_cast<int>(idx % Dh);
        size_t tmp = idx / Dh;
        int h = static_cast<int>(tmp % H);
        int b = static_cast<int>(tmp / H);
        size_t dst = ((static_cast<size_t>(b) * H + h) * max_T + step_t) * Dh + d;
        k_cache[dst] = k_step[idx];
        v_cache[dst] = v_step[idx];
    }
}

// Incremental single-query attention (for both self-attention over K_cache[B, H, max_T, Dh] up to len=step_t+1,
// and cross-attention over static K_enc[H, L_enc, Dh] broadcast across B!).
// One block per (b, h), 128 threads. Exact FP32 reduction, zero atomicAdd!
__global__ void incremental_attn_kernel(const float* __restrict__ q_step,  // [B, H, Dh]
                                        const float* __restrict__ k_buf,
                                        const float* __restrict__ v_buf,
                                        float* __restrict__ out_step,      // [B, H, Dh]
                                        int B, int H, int Dh,
                                        int kv_len, int kv_stride_t,
                                        bool broadcast_kv_batch,
                                        float scale) {
    int bh = blockIdx.x;
    if (bh >= B * H) return;
    int h = bh % H;

    const float* q = q_step + static_cast<size_t>(bh) * Dh;
    const float* k_base = broadcast_kv_batch
                              ? (k_buf + static_cast<size_t>(h) * kv_stride_t * Dh)
                              : (k_buf + static_cast<size_t>(bh) * kv_stride_t * Dh);
    const float* v_base = broadcast_kv_batch
                              ? (v_buf + static_cast<size_t>(h) * kv_stride_t * Dh)
                              : (v_buf + static_cast<size_t>(bh) * kv_stride_t * Dh);

    extern __shared__ float smem[];
    float* scores = smem;                         // [kv_len]
    float* red = scores + kv_len;                 // [blockDim.x]

    // Pass 1: dot products Q . K[t]
    float lmax = -1e30f;
    for (int t = threadIdx.x; t < kv_len; t += blockDim.x) {
        const float* kt = k_base + static_cast<size_t>(t) * Dh;
        float dot = 0.0f;
        for (int d = 0; d < Dh; ++d) dot += q[d] * kt[d];
        dot *= scale;
        scores[t] = dot;
        if (dot > lmax) lmax = dot;
    }
    red[threadIdx.x] = lmax;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && red[threadIdx.x + s] > red[threadIdx.x]) {
            red[threadIdx.x] = red[threadIdx.x + s];
        }
        __syncthreads();
    }
    float mx = red[0];
    __syncthreads();

    // Pass 2: exp and sum
    float lsum = 0.0f;
    for (int t = threadIdx.x; t < kv_len; t += blockDim.x) {
        float e = expf(scores[t] - mx);
        scores[t] = e;
        lsum += e;
    }
    red[threadIdx.x] = lsum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    float inv_sum = 1.0f / red[0];
    __syncthreads();

    // Pass 3: weighted sum of V
    float* out = out_step + static_cast<size_t>(bh) * Dh;
    for (int d = threadIdx.x; d < Dh; d += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < kv_len; ++t) {
            acc += (scores[t] * inv_sum) * v_base[static_cast<size_t>(t) * Dh + d];
        }
        out[d] = acc;
    }
}

// ============================================================================
// CPU Structural Featurization Helpers (Exact match to facebookresearch/esm)
// ============================================================================

struct Vec3 {
    float x, y, z;
};

inline Vec3 vsub(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 vadd(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 vmul(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline float vdot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 vcross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline Vec3 vnorm_util(Vec3 a) {
    // Matches esm.inverse_folding.util.normalize (sqrt(sum(v^2) + 1e-8))
    float n = std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z + 1e-8f);
    Vec3 r{a.x / n, a.y / n, a.z / n};
    if (!std::isfinite(r.x)) r.x = 0.0f;
    if (!std::isfinite(r.y)) r.y = 0.0f;
    if (!std::isfinite(r.z)) r.z = 0.0f;
    return r;
}
inline Vec3 vnorm_f(Vec3 a) {
    // Matches torch.nn.functional.normalize (max(||v||, 1e-12))
    float n = std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
    if (n < 1e-12f) n = 1e-12f;
    return {a.x / n, a.y / n, a.z / n};
}

struct Vec3d {
    double x, y, z;
};

inline Vec3d vsub_d(Vec3d a, Vec3d b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline double vdot_d(Vec3d a, Vec3d b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3d vcross_d(Vec3d a, Vec3d b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline Vec3d vnorm_util_d(Vec3d a) {
    double n = std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z + 1e-8);
    Vec3d r{a.x / n, a.y / n, a.z / n};
    if (!std::isfinite(r.x)) r.x = 0.0;
    if (!std::isfinite(r.y)) r.y = 0.0;
    if (!std::isfinite(r.z)) r.z = 0.0;
    return r;
}
inline Vec3d vnorm_f_d(Vec3d a) {
    double n = std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
    if (n < 1e-12) n = 1e-12;
    return {a.x / n, a.y / n, a.z / n};
}

void compute_dihedrals_host(const std::vector<Vec3>& coords_flat, int L, bool use_f_norm,
                            std::vector<float>& out6) {
    // Use FP64 intermediates for backbone dihedral acos/sin/cos to avoid +/-pi sensitivity
    // where |d(acos)/dx| ~ 2200 amplifies 1-ULP FP32 differences.
    int n_pts = 3 * L;
    std::vector<Vec3d> U(n_pts - 1);
    for (int i = 0; i < n_pts - 1; ++i) {
        Vec3d a{static_cast<double>(coords_flat[i].x),
                static_cast<double>(coords_flat[i].y),
                static_cast<double>(coords_flat[i].z)};
        Vec3d b{static_cast<double>(coords_flat[i + 1].x),
                static_cast<double>(coords_flat[i + 1].y),
                static_cast<double>(coords_flat[i + 1].z)};
        Vec3d d = vsub_d(b, a);
        U[i] = use_f_norm ? vnorm_f_d(d) : vnorm_util_d(d);
    }
    int n_ang = n_pts - 3;
    std::vector<double> D(3 * L, 0.0);
    constexpr double eps = 1e-7;
    for (int i = 0; i < n_ang; ++i) {
        Vec3d u2 = U[i], u1 = U[i + 1], u0 = U[i + 2];
        Vec3d n2 = use_f_norm ? vnorm_f_d(vcross_d(u2, u1)) : vnorm_util_d(vcross_d(u2, u1));
        Vec3d n1 = use_f_norm ? vnorm_f_d(vcross_d(u1, u0)) : vnorm_util_d(vcross_d(u1, u0));
        double cosD = vdot_d(n2, n1);
        if (cosD < -1.0 + eps) cosD = -1.0 + eps;
        if (cosD > 1.0 - eps) cosD = 1.0 - eps;
        double sgn_val = vdot_d(u2, n1);
        double sgn = (sgn_val > 0.0) ? 1.0 : ((sgn_val < 0.0) ? -1.0 : 0.0);
        D[i + 1] = sgn * std::acos(cosD);
    }
    out6.resize(static_cast<size_t>(L) * 6);
    for (int i = 0; i < L; ++i) {
        out6[i * 6 + 0] = static_cast<float>(std::cos(D[i * 3 + 0]));
        out6[i * 6 + 1] = static_cast<float>(std::cos(D[i * 3 + 1]));
        out6[i * 6 + 2] = static_cast<float>(std::cos(D[i * 3 + 2]));
        out6[i * 6 + 3] = static_cast<float>(std::sin(D[i * 3 + 0]));
        out6[i * 6 + 4] = static_cast<float>(std::sin(D[i * 3 + 1]));
        out6[i * 6 + 5] = static_cast<float>(std::sin(D[i * 3 + 2]));
    }
}

inline void rbf_16(float val, float vmin, float vmax, float* out) {
    float std_v = (vmax - vmin) / 16.0f;
    float step = (vmax - vmin) / 15.0f;
    for (int b = 0; b < 16; ++b) {
        float c = vmin + b * step;
        float z = (val - c) / std_v;
        out[b] = std::exp(-(z * z));
    }
}

}  // namespace

// ============================================================================
// EsmIf1Engine Implementation
// ============================================================================

EsmIf1Engine::EsmIf1Engine() {
    CUBLAS_CHECK(cublasCreate(&cublas_));
    CUDA_CHECK(cudaStreamCreate(&stream_));
    CUBLAS_CHECK(cublasSetStream(cublas_, stream_));
}

EsmIf1Engine::~EsmIf1Engine() {
    graph_pool_.clear();
    if (d_enc_out_) cudaFree(d_enc_out_);
    if (d_cross_k_) cudaFree(d_cross_k_);
    if (d_cross_v_) cudaFree(d_cross_v_);
    if (cublas_) cublasDestroy(cublas_);
    if (stream_) cudaStreamDestroy(stream_);
}

size_t EsmIf1Engine::trim_scratch() {
    graph_pool_.clear();
    return scratch_.trim_physical(0);
}

void EsmIf1Engine::load_weights(const std::string& cudw_path, bool exact_fp32) {
    slab_.load(cudw_path, stream_);
    cfg_.exact_fp32 = exact_fp32;

    if (slab_.has("meta.config")) {
        const auto& tv = slab_.get("meta.config");
        std::vector<int32_t> meta(tv.numel());
        CUDA_CHECK(cudaMemcpy(meta.data(), tv.i32(), tv.nbytes, cudaMemcpyDeviceToHost));
        if (meta.size() >= 12) {
            cfg_.encoder_layers = meta[0];
            cfg_.decoder_layers = meta[1];
            cfg_.embed_dim = meta[2];
            cfg_.ffn_dim = meta[3];
            cfg_.num_heads = meta[4];
            cfg_.vocab_size = meta[5];
            cfg_.gvp_layers = meta[6];
            cfg_.gvp_node_s = meta[7];
            cfg_.gvp_node_v = meta[8];
            cfg_.gvp_edge_s = meta[9];
            cfg_.gvp_edge_v = meta[10];
            cfg_.top_k = meta[11];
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
    scratch_.reserve(256ULL << 20);  // Initial 256 MiB scratch (also grows per-call)
}

void EsmIf1Engine::resolve_weights() {
    enc_embed_tokens_ = slab_.f32("encoder.embed_tokens.weight");
    enc_dihed_w_ = slab_.f32("encoder.embed_dihedrals.node_embedding.weight");
    enc_dihed_b_ = slab_.f32("encoder.embed_dihedrals.node_embedding.bias");
    enc_dihed_ln_g_ = slab_.f32("encoder.embed_dihedrals.norm_nodes.gain");
    enc_dihed_ln_b_ = slab_.f32("encoder.embed_dihedrals.norm_nodes.bias");
    enc_conf_w_ = slab_.f32("encoder.embed_confidence.weight");
    enc_conf_b_ = slab_.f32("encoder.embed_confidence.bias");
    enc_gvp_in_w_ = slab_.f32("encoder.embed_gvp_input_features.weight");
    enc_gvp_in_b_ = slab_.f32("encoder.embed_gvp_input_features.bias");
    enc_gvp_out_w_ = slab_.f32("encoder.embed_gvp_output.weight");
    enc_gvp_out_b_ = slab_.f32("encoder.embed_gvp_output.bias");
    enc_final_ln_w_ = slab_.f32("encoder.layer_norm.weight");
    enc_final_ln_b_ = slab_.f32("encoder.layer_norm.bias");

    gvp_node_wh_ = slab_.f32("encoder.gvp_encoder.embed_graph.embed_node.0.wh.weight");
    gvp_node_ws_w_ = slab_.f32("encoder.gvp_encoder.embed_graph.embed_node.0.ws.weight");
    gvp_node_ws_b_ = slab_.f32("encoder.gvp_encoder.embed_graph.embed_node.0.ws.bias");
    gvp_node_wv_ = slab_.f32("encoder.gvp_encoder.embed_graph.embed_node.0.wv.weight");
    gvp_node_ln_w_ = slab_.f32("encoder.gvp_encoder.embed_graph.embed_node.1.scalar_norm.weight");
    gvp_node_ln_b_ = slab_.f32("encoder.gvp_encoder.embed_graph.embed_node.1.scalar_norm.bias");

    gvp_edge_wh_ = slab_.f32("encoder.gvp_encoder.embed_graph.embed_edge.0.wh.weight");
    gvp_edge_ws_w_ = slab_.f32("encoder.gvp_encoder.embed_graph.embed_edge.0.ws.weight");
    gvp_edge_ws_b_ = slab_.f32("encoder.gvp_encoder.embed_graph.embed_edge.0.ws.bias");
    gvp_edge_wv_ = slab_.f32("encoder.gvp_encoder.embed_graph.embed_edge.0.wv.weight");
    gvp_edge_ln_w_ = slab_.f32("encoder.gvp_encoder.embed_graph.embed_edge.1.scalar_norm.weight");
    gvp_edge_ln_b_ = slab_.f32("encoder.gvp_encoder.embed_graph.embed_edge.1.scalar_norm.bias");

    gvp_conf_w_ = slab_.f32("encoder.gvp_encoder.embed_graph.embed_confidence.weight");
    gvp_conf_b_ = slab_.f32("encoder.gvp_encoder.embed_graph.embed_confidence.bias");

    gvp_layers_.resize(cfg_.gvp_layers);
    for (int l = 0; l < cfg_.gvp_layers; ++l) {
        std::string p = "encoder.gvp_encoder.encoder_layers." + std::to_string(l) + ".";
        auto& g = gvp_layers_[l];
        for (int m = 0; m < 3; ++m) {
            std::string mp = p + "conv.message_func." + std::to_string(m) + ".";
            g.msg_wh[m] = slab_.f32(mp + "wh.weight");
            g.msg_ws_w[m] = slab_.f32(mp + "ws.weight");
            g.msg_ws_b[m] = slab_.f32(mp + "ws.bias");
            g.msg_wv[m] = slab_.f32(mp + "wv.weight");
            if (m < 2) {
                g.msg_wg_w[m] = slab_.f32(mp + "wg.weight");
                g.msg_wg_b[m] = slab_.f32(mp + "wg.bias");
            }
        }
        g.norm_w[0] = slab_.f32(p + "norm.0.scalar_norm.weight");
        g.norm_b[0] = slab_.f32(p + "norm.0.scalar_norm.bias");
        g.norm_w[1] = slab_.f32(p + "norm.1.scalar_norm.weight");
        g.norm_b[1] = slab_.f32(p + "norm.1.scalar_norm.bias");
        for (int f = 0; f < 2; ++f) {
            std::string fp = p + "ff_func." + std::to_string(f) + ".";
            g.ff_wh[f] = slab_.f32(fp + "wh.weight");
            g.ff_ws_w[f] = slab_.f32(fp + "ws.weight");
            g.ff_ws_b[f] = slab_.f32(fp + "ws.bias");
            g.ff_wv[f] = slab_.f32(fp + "wv.weight");
        }
        g.ff_wg_w = slab_.f32(p + "ff_func.0.wg.weight");
        g.ff_wg_b = slab_.f32(p + "ff_func.0.wg.bias");
    }

    enc_layers_.resize(cfg_.encoder_layers);
    for (int l = 0; l < cfg_.encoder_layers; ++l) {
        std::string p = "encoder.layers." + std::to_string(l) + ".";
        auto& e = enc_layers_[l];
        e.sa_ln_w = slab_.f32(p + "self_attn_layer_norm.weight");
        e.sa_ln_b = slab_.f32(p + "self_attn_layer_norm.bias");
        e.q_w = slab_.f32(p + "self_attn.q_proj.weight");
        e.q_b = slab_.f32(p + "self_attn.q_proj.bias");
        e.k_w = slab_.f32(p + "self_attn.k_proj.weight");
        e.k_b = slab_.f32(p + "self_attn.k_proj.bias");
        e.v_w = slab_.f32(p + "self_attn.v_proj.weight");
        e.v_b = slab_.f32(p + "self_attn.v_proj.bias");
        e.out_w = slab_.f32(p + "self_attn.out_proj.weight");
        e.out_b = slab_.f32(p + "self_attn.out_proj.bias");
        e.ffn_ln_w = slab_.f32(p + "final_layer_norm.weight");
        e.ffn_ln_b = slab_.f32(p + "final_layer_norm.bias");
        e.fc1_w = slab_.f32(p + "fc1.weight");
        e.fc1_b = slab_.f32(p + "fc1.bias");
        e.fc2_w = slab_.f32(p + "fc2.weight");
        e.fc2_b = slab_.f32(p + "fc2.bias");
    }

    dec_layers_.resize(cfg_.decoder_layers);
    for (int l = 0; l < cfg_.decoder_layers; ++l) {
        std::string p = "decoder.layers." + std::to_string(l) + ".";
        auto& d = dec_layers_[l];
        d.sa_ln_w = slab_.f32(p + "self_attn_layer_norm.weight");
        d.sa_ln_b = slab_.f32(p + "self_attn_layer_norm.bias");
        d.sa_q_w = slab_.f32(p + "self_attn.q_proj.weight");
        d.sa_q_b = slab_.f32(p + "self_attn.q_proj.bias");
        d.sa_k_w = slab_.f32(p + "self_attn.k_proj.weight");
        d.sa_k_b = slab_.f32(p + "self_attn.k_proj.bias");
        d.sa_v_w = slab_.f32(p + "self_attn.v_proj.weight");
        d.sa_v_b = slab_.f32(p + "self_attn.v_proj.bias");
        d.sa_out_w = slab_.f32(p + "self_attn.out_proj.weight");
        d.sa_out_b = slab_.f32(p + "self_attn.out_proj.bias");

        d.ca_ln_w = slab_.f32(p + "encoder_attn_layer_norm.weight");
        d.ca_ln_b = slab_.f32(p + "encoder_attn_layer_norm.bias");
        d.ca_q_w = slab_.f32(p + "encoder_attn.q_proj.weight");
        d.ca_q_b = slab_.f32(p + "encoder_attn.q_proj.bias");
        d.ca_k_w = slab_.f32(p + "encoder_attn.k_proj.weight");
        d.ca_k_b = slab_.f32(p + "encoder_attn.k_proj.bias");
        d.ca_v_w = slab_.f32(p + "encoder_attn.v_proj.weight");
        d.ca_v_b = slab_.f32(p + "encoder_attn.v_proj.bias");
        d.ca_out_w = slab_.f32(p + "encoder_attn.out_proj.weight");
        d.ca_out_b = slab_.f32(p + "encoder_attn.out_proj.bias");

        d.ffn_ln_w = slab_.f32(p + "final_layer_norm.weight");
        d.ffn_ln_b = slab_.f32(p + "final_layer_norm.bias");
        d.fc1_w = slab_.f32(p + "fc1.weight");
        d.fc1_b = slab_.f32(p + "fc1.bias");
        d.fc2_w = slab_.f32(p + "fc2.weight");
        d.fc2_b = slab_.f32(p + "fc2.bias");
    }

    dec_embed_tokens_ = slab_.f32("decoder.embed_tokens.weight");
    dec_final_ln_w_ = slab_.f32("decoder.layer_norm.weight");
    dec_final_ln_b_ = slab_.f32("decoder.layer_norm.bias");
    dec_out_proj_w_ = slab_.f32("decoder.output_projection.weight");
}

void EsmIf1Engine::linear_op(const float* X, const float* W, const float* b, float* Y,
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

void EsmIf1Engine::run_gvp_module(int N_items, int si, int vi, int so, int vo, int h_dim,
                                  const float* s_in, const float* v_in,
                                  const float* wh, const float* ws_w, const float* ws_b,
                                  const float* wv, const float* wg_w, const float* wg_b,
                                  bool scalar_relu, bool vector_sigmoid,
                                  float* s_out, float* v_out) {
    ArenaScope sc(scratch_);
    float* vt = scratch_.alloc<float>(static_cast<size_t>(N_items) * 3 * vi);
    float* vh = scratch_.alloc<float>(static_cast<size_t>(N_items) * 3 * h_dim);
    float* sv_cat = scratch_.alloc<float>(static_cast<size_t>(N_items) * (si + h_dim));

    size_t n_v = static_cast<size_t>(N_items) * vi * 3;
    transpose_n_c_3_to_n_3_c_kernel<<<(n_v + 255) / 256, 256, 0, stream_>>>(v_in, vt, N_items, vi);

    linear_op(vt, wh, nullptr, vh, 3 * N_items, h_dim, vi);

    int threads = 256;
    gvp_norm_cat_kernel<<<N_items, threads, 0, stream_>>>(s_in, vh, sv_cat, N_items, si, h_dim, 1e-8f);

    linear_op(sv_cat, ws_w, ws_b, s_out, N_items, so, si + h_dim);
    if (scalar_relu) {
        size_t n_s = static_cast<size_t>(N_items) * so;
        relu_inplace_kernel<<<(n_s + 255) / 256, 256, 0, stream_>>>(s_out, n_s);
    }

    if (vo > 0) {
        float* vv = scratch_.alloc<float>(static_cast<size_t>(N_items) * 3 * vo);
        linear_op(vh, wv, nullptr, vv, 3 * N_items, vo, h_dim);
        float* gate_logits = nullptr;
        bool use_gate = vector_sigmoid && (wg_w != nullptr);
        if (use_gate) {
            gate_logits = scratch_.alloc<float>(static_cast<size_t>(N_items) * vo);
            linear_op(s_out, wg_w, wg_b, gate_logits, N_items, vo, so);
        }
        size_t n_vo = static_cast<size_t>(N_items) * vo;
        gvp_transpose_and_gate_kernel<<<(n_vo + 255) / 256, 256, 0, stream_>>>(
            vv, gate_logits, v_out, N_items, vo, vector_sigmoid, use_gate, 1e-8f);
    }
}

void EsmIf1Engine::encode_backbone(int L_raw, const float* coords_raw, const float* confidence_raw) {
    if (L_raw <= 0 || L_raw > 4096) {
        throw std::runtime_error("EsmIf1Engine::encode_backbone: L_raw must be in [1, 4096]");
    }
    int L = L_raw + 2;  // Prepend + append inf sentinel tokens matching CoordBatchConverter
    cached_L_raw_ = L_raw;
    cached_L_enc_ = L;
    host_coord_mask_raw_.assign(L_raw, 0);

    // 1. Build padded coords (with nan_to_num -> 0.0f), coord_mask, confidence, local frames R
    std::vector<Vec3> coords_flat(static_cast<size_t>(L) * 3, Vec3{0.0f, 0.0f, 0.0f});
    std::vector<uint8_t> coord_mask(L, 0);
    std::vector<float> conf(L, 0.0f);

    for (int i = 0; i < L_raw; ++i) {
        bool valid = true;
        for (int a = 0; a < 3; ++a) {
            for (int d = 0; d < 3; ++d) {
                float v = coords_raw[(i * 3 + a) * 3 + d];
                if (!std::isfinite(v)) valid = false;
            }
        }
        coord_mask[i + 1] = valid ? 1 : 0;
        host_coord_mask_raw_[i] = valid ? 1 : 0;
        float cf = confidence_raw ? confidence_raw[i] : 1.0f;
        conf[i + 1] = valid ? cf : 0.0f;
        for (int a = 0; a < 3; ++a) {
            float x = coords_raw[(i * 3 + a) * 3 + 0];
            float y = coords_raw[(i * 3 + a) * 3 + 1];
            float z = coords_raw[(i * 3 + a) * 3 + 2];
            coords_flat[(i + 1) * 3 + a] = {
                std::isfinite(x) ? x : 0.0f,
                std::isfinite(y) ? y : 0.0f,
                std::isfinite(z) ? z : 0.0f
            };
        }
    }

    // 2. Compute DihedralFeatures input (uses F.normalize) & GVP node features (uses util.normalize)
    std::vector<float> h_dihed_in, h_gvp_dihed;
    compute_dihedrals_host(coords_flat, L, true, h_dihed_in);
    compute_dihedrals_host(coords_flat, L, false, h_gvp_dihed);

    std::vector<float> h_node_s(static_cast<size_t>(L) * 7, 0.0f);
    std::vector<float> h_node_v(static_cast<size_t>(L) * 9, 0.0f);
    std::vector<float> h_R(static_cast<size_t>(L) * 9, 0.0f);
    std::vector<float> h_gvp_in15(static_cast<size_t>(L) * 15, 0.0f);
    std::vector<float> h_conf_rbf(static_cast<size_t>(L) * 16, 0.0f);

    const float s13 = std::sqrt(1.0f / 3.0f);
    const float s23 = std::sqrt(2.0f / 3.0f);
    for (int i = 0; i < L; ++i) {
        Vec3 N = coords_flat[i * 3 + 0];
        Vec3 CA = coords_flat[i * 3 + 1];
        Vec3 C = coords_flat[i * 3 + 2];

        // Local rotation frame R = [e1; e2; e3]
        Vec3 v1 = vsub(C, CA);
        Vec3 v2 = vsub(N, CA);
        Vec3 e1 = vnorm_util(v1);
        Vec3 u2 = vsub(v2, vmul(e1, vdot(e1, v2)));
        Vec3 e2 = vnorm_util(u2);
        Vec3 e3 = vcross(e1, e2);
        h_R[i * 9 + 0] = e1.x; h_R[i * 9 + 1] = e1.y; h_R[i * 9 + 2] = e1.z;
        h_R[i * 9 + 3] = e2.x; h_R[i * 9 + 4] = e2.y; h_R[i * 9 + 5] = e2.z;
        h_R[i * 9 + 6] = e3.x; h_R[i * 9 + 7] = e3.y; h_R[i * 9 + 8] = e3.z;

        // Node scalars: 6 dihedrals + coord_mask
        for (int k = 0; k < 6; ++k) {
            h_node_s[i * 7 + k] = h_gvp_dihed[i * 6 + k];
            h_gvp_in15[i * 15 + k] = h_gvp_dihed[i * 6 + k];
        }
        h_node_s[i * 7 + 6] = static_cast<float>(coord_mask[i]);

        // Node vectors: forward, backward, sidechain
        Vec3 fwd{0.0f, 0.0f, 0.0f};
        Vec3 bwd{0.0f, 0.0f, 0.0f};
        if (i + 1 < L) fwd = vnorm_util(vsub(coords_flat[(i + 1) * 3 + 1], CA));
        if (i > 0) bwd = vnorm_util(vsub(coords_flat[(i - 1) * 3 + 1], CA));
        Vec3 cn = vnorm_util(vsub(C, CA));
        Vec3 nn = vnorm_util(vsub(N, CA));
        Vec3 bis = vnorm_util(vadd(cn, nn));
        Vec3 perp = vnorm_util(vcross(cn, nn));
        Vec3 sc = vsub(vmul(bis, -s13), vmul(perp, s23));

        Vec3 vecs[3] = {fwd, bwd, sc};
        for (int m = 0; m < 3; ++m) {
            h_node_v[i * 9 + m * 3 + 0] = vecs[m].x;
            h_node_v[i * 9 + m * 3 + 1] = vecs[m].y;
            h_node_v[i * 9 + m * 3 + 2] = vecs[m].z;
            // Rotated into local frame R^T
            h_gvp_in15[i * 15 + 6 + m * 3 + 0] = vdot(vecs[m], e1);
            h_gvp_in15[i * 15 + 6 + m * 3 + 1] = vdot(vecs[m], e2);
            h_gvp_in15[i * 15 + 6 + m * 3 + 2] = vdot(vecs[m], e3);
        }

        rbf_16(conf[i], 0.0f, 1.0f, h_conf_rbf.data() + i * 16);
    }

    // 3. Build kNN graph + edge features + deterministic CSR incoming-edge list
    int K = std::min(cfg_.top_k, L);
    std::vector<int32_t> h_edge_src;
    std::vector<int32_t> h_edge_dst;
    std::vector<float> h_edge_s;
    std::vector<float> h_edge_v;
    h_edge_src.reserve(static_cast<size_t>(L) * K);
    h_edge_dst.reserve(static_cast<size_t>(L) * K);
    h_edge_s.reserve(static_cast<size_t>(L) * K * 34);
    h_edge_v.reserve(static_cast<size_t>(L) * K * 3);

    float pos_freq[8];
    for (int m = 0; m < 8; ++m) {
        pos_freq[m] = std::exp(static_cast<float>(2 * m) * (-std::log(10000.0f) / 16.0f));
    }

    std::vector<std::pair<float, int>> dist_row(L);
    for (int i = 0; i < L; ++i) {
        if (!coord_mask[i]) continue;  // Invalid nodes have no valid edges after remove_edges_without_coords
        Vec3 cai = coords_flat[i * 3 + 1];
        for (int j = 0; j < L; ++j) {
            if (coord_mask[j]) {
                Vec3 d = vsub(cai, coords_flat[j * 3 + 1]);
                dist_row[j] = {std::sqrt(vdot(d, d) + 1e-8f), j};
            } else {
                dist_row[j] = {1e8f + static_cast<float>(std::abs(i - j)) * 1e6f, j};
            }
        }
        std::stable_sort(dist_row.begin(), dist_row.end(),
                         [](const auto& a, const auto& b) { return a.first < b.first; });
        for (int m = 0; m < K; ++m) {
            float dist = dist_row[m].first;
            int j = dist_row[m].second;
            if (dist >= 5e7f) continue;  // Filtered out by remove_edges_without_coords
            h_edge_src.push_back(i);
            h_edge_dst.push_back(j);

            float es_row[34];
            rbf_16(dist, 0.0f, 20.0f, es_row);
            float diff_idx = static_cast<float>(i - j);
            for (int f = 0; f < 8; ++f) {
                float ang = diff_idx * pos_freq[f];
                es_row[16 + f] = std::cos(ang);
                es_row[24 + f] = std::sin(ang);
            }
            es_row[32] = 0.0f;  // ~coord_mask_src (always 0 for valid edges)
            es_row[33] = 0.0f;  // ~coord_mask_dst (always 0 for valid edges)
            h_edge_s.insert(h_edge_s.end(), es_row, es_row + 34);

            Vec3 ev = vnorm_util(vsub(cai, coords_flat[j * 3 + 1]));
            h_edge_v.push_back(ev.x);
            h_edge_v.push_back(ev.y);
            h_edge_v.push_back(ev.z);
        }
    }

    int E = static_cast<int>(h_edge_src.size());
    std::vector<std::vector<int32_t>> incoming(L);
    for (int e = 0; e < E; ++e) incoming[h_edge_dst[e]].push_back(e);
    std::vector<int32_t> h_row_ptr(L + 1, 0);
    std::vector<int32_t> h_in_edges(E);
    for (int i = 0; i < L; ++i) {
        h_row_ptr[i + 1] = h_row_ptr[i] + static_cast<int32_t>(incoming[i].size());
        std::copy(incoming[i].begin(), incoming[i].end(), h_in_edges.begin() + h_row_ptr[i]);
    }

    // 4. Allocate/grow persistent encoder outputs + cross-attention KV cache
    int D = cfg_.embed_dim;
    int H = cfg_.num_heads;
    int Dh = D / H;
    if (L > enc_cap_L_) {
        if (d_enc_out_) cudaFree(d_enc_out_);
        if (d_cross_k_) cudaFree(d_cross_k_);
        if (d_cross_v_) cudaFree(d_cross_v_);
        enc_cap_L_ = std::max(L, 256);
        CUDA_CHECK(cudaMalloc(&d_enc_out_, static_cast<size_t>(enc_cap_L_) * D * sizeof(float)));
        size_t kv_sz = static_cast<size_t>(cfg_.decoder_layers) * H * enc_cap_L_ * Dh * sizeof(float);
        CUDA_CHECK(cudaMalloc(&d_cross_k_, kv_sz));
        CUDA_CHECK(cudaMalloc(&d_cross_v_, kv_sz));
    }

    // 5. Run GVP-GNN + Transformer Encoder inside ArenaScope
    int ns = cfg_.gvp_node_s;  // 1024
    int nv = cfg_.gvp_node_v;  // 256
    int es = cfg_.gvp_edge_s;  // 32
    int ev = cfg_.gvp_edge_v;  // 1
    {
        size_t need_bytes =
            (128ULL << 20) +
            static_cast<size_t>(E) * static_cast<size_t>(ns + nv * 3 + es + ev * 3 + 64) * sizeof(float) +
            static_cast<size_t>(L) * static_cast<size_t>(L) * static_cast<size_t>(H) * sizeof(float) +
            static_cast<size_t>(L) * static_cast<size_t>(ns * 8 + nv * 16 + D * 32) * sizeof(float);
        scratch_.reserve(need_bytes);
    }
    ArenaScope sc(scratch_);

    float* d_node_s_in = scratch_.alloc<float>(static_cast<size_t>(L) * 7);
    float* d_node_v_in = scratch_.alloc<float>(static_cast<size_t>(L) * 9);
    float* d_conf_rbf = scratch_.alloc<float>(static_cast<size_t>(L) * 16);
    float* d_R = scratch_.alloc<float>(static_cast<size_t>(L) * 9);
    float* d_dihed_in = scratch_.alloc<float>(static_cast<size_t>(L) * 6);
    float* d_gvp_in15 = scratch_.alloc<float>(static_cast<size_t>(L) * 15);

    CUDA_CHECK(cudaMemcpyAsync(d_node_s_in, h_node_s.data(), h_node_s.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_node_v_in, h_node_v.data(), h_node_v.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_conf_rbf, h_conf_rbf.data(), h_conf_rbf.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_R, h_R.data(), h_R.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_dihed_in, h_dihed_in.data(), h_dihed_in.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_gvp_in15, h_gvp_in15.data(), h_gvp_in15.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));

    float* d_node_s = scratch_.alloc<float>(static_cast<size_t>(L) * ns);
    float* d_node_v = scratch_.alloc<float>(static_cast<size_t>(L) * nv * 3);
    float* d_edge_s = scratch_.alloc<float>(std::max<size_t>(1, static_cast<size_t>(E) * es));
    float* d_edge_v = scratch_.alloc<float>(std::max<size_t>(1, static_cast<size_t>(E) * ev * 3));
    int32_t* d_edge_src = scratch_.alloc<int32_t>(std::max(1, E));
    int32_t* d_edge_dst = scratch_.alloc<int32_t>(std::max(1, E));
    int32_t* d_row_ptr = scratch_.alloc<int32_t>(L + 1);
    int32_t* d_in_edges = scratch_.alloc<int32_t>(std::max(1, E));

    if (E > 0) {
        CUDA_CHECK(cudaMemcpyAsync(d_edge_src, h_edge_src.data(), E * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_edge_dst, h_edge_dst.data(), E * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_in_edges, h_in_edges.data(), E * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    }
    CUDA_CHECK(cudaMemcpyAsync(d_row_ptr, h_row_ptr.data(), (L + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

    // GVP embed_node: GVP((7,3)->(1024,256), act=None) + LayerNorm(eps=1e-4) + embed_confidence
    run_gvp_module(L, 7, 3, ns, nv, std::max(3, nv),
                   d_node_s_in, d_node_v_in,
                   gvp_node_wh_, gvp_node_ws_w_, gvp_node_ws_b_, gvp_node_wv_, nullptr, nullptr,
                   false, false, d_node_s, d_node_v);
    launch_layernorm_f32(d_node_s, gvp_node_ln_w_, gvp_node_ln_b_, d_node_s, L, ns, 1e-5f, stream_);
    gvp_vector_layernorm_kernel<<<L, 256, 512 * sizeof(float), stream_>>>(d_node_v, L, nv, 1e-4f);
    linear_op(d_conf_rbf, gvp_conf_w_, gvp_conf_b_, d_node_s, L, ns, 16, 1.0f);  // beta=1 adds in place!

    // GVP embed_edge: GVP((34,1)->(32,1), act=None) + LayerNorm(eps=1e-4)
    if (E > 0) {
        ArenaScope sc_e(scratch_);
        float* d_edge_s_in = scratch_.alloc<float>(static_cast<size_t>(E) * 34);
        float* d_edge_v_in = scratch_.alloc<float>(static_cast<size_t>(E) * 3);
        CUDA_CHECK(cudaMemcpyAsync(d_edge_s_in, h_edge_s.data(), h_edge_s.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_edge_v_in, h_edge_v.data(), h_edge_v.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
        run_gvp_module(E, 34, 1, es, ev, 1,
                       d_edge_s_in, d_edge_v_in,
                       gvp_edge_wh_, gvp_edge_ws_w_, gvp_edge_ws_b_, gvp_edge_wv_, nullptr, nullptr,
                       false, false, d_edge_s, d_edge_v);
        launch_layernorm_f32(d_edge_s, gvp_edge_ln_w_, gvp_edge_ln_b_, d_edge_s, E, es, 1e-5f, stream_);
        gvp_vector_layernorm_kernel<<<E, 32, 64 * sizeof(float), stream_>>>(d_edge_v, E, ev, 1e-4f);
    }

    // GVPConvLayers (4 layers)
    {
        ArenaScope sc_gvp(scratch_);
        float* d_msg_s_all = scratch_.alloc<float>(std::max<size_t>(1, static_cast<size_t>(E) * ns));
        float* d_msg_v_all = scratch_.alloc<float>(std::max<size_t>(1, static_cast<size_t>(E) * nv * 3));
        float* d_dh_s = scratch_.alloc<float>(static_cast<size_t>(L) * ns);
        float* d_dh_v = scratch_.alloc<float>(static_cast<size_t>(L) * nv * 3);
        float* d_ff_s = scratch_.alloc<float>(static_cast<size_t>(L) * (4 * ns));
        float* d_ff_v = scratch_.alloc<float>(static_cast<size_t>(L) * (2 * nv) * 3);

        constexpr int kTileE = 2048;
        int tile_cap = std::min(std::max(1, E), kTileE);
        float* d_in_s = scratch_.alloc<float>(static_cast<size_t>(tile_cap) * (2 * ns + es));
        float* d_in_v = scratch_.alloc<float>(static_cast<size_t>(tile_cap) * (2 * nv + ev) * 3);
        float* d_m0_s = scratch_.alloc<float>(static_cast<size_t>(tile_cap) * ns);
        float* d_m0_v = scratch_.alloc<float>(static_cast<size_t>(tile_cap) * nv * 3);
        float* d_m1_s = scratch_.alloc<float>(static_cast<size_t>(tile_cap) * ns);
        float* d_m1_v = scratch_.alloc<float>(static_cast<size_t>(tile_cap) * nv * 3);

        for (int l = 0; l < cfg_.gvp_layers; ++l) {
            const auto& g = gvp_layers_[l];
            for (int e0 = 0; e0 < E; e0 += kTileE) {
                int cnt = std::min(kTileE, E - e0);
                gvp_gather_edge_inputs_kernel<<<cnt, 256, 0, stream_>>>(
                    d_node_s, d_node_v, d_edge_s, d_edge_v, d_edge_src, d_edge_dst,
                    d_in_s, d_in_v, e0, cnt, ns, nv, es, ev);
                // message_func.0: (2*ns+es, 2*nv+ev) -> (ns, nv), vector_gate=True, act=(relu, sigmoid)
                run_gvp_module(cnt, 2 * ns + es, 2 * nv + ev, ns, nv, 2 * nv + ev,
                               d_in_s, d_in_v,
                               g.msg_wh[0], g.msg_ws_w[0], g.msg_ws_b[0], g.msg_wv[0], g.msg_wg_w[0], g.msg_wg_b[0],
                               true, true, d_m0_s, d_m0_v);
                // message_func.1: (ns, nv) -> (ns, nv), vector_gate=True, act=(relu, sigmoid)
                run_gvp_module(cnt, ns, nv, ns, nv, nv,
                               d_m0_s, d_m0_v,
                               g.msg_wh[1], g.msg_ws_w[1], g.msg_ws_b[1], g.msg_wv[1], g.msg_wg_w[1], g.msg_wg_b[1],
                               true, true, d_m1_s, d_m1_v);
                // message_func.2: (ns, nv) -> (ns, nv), act=(None, None)
                run_gvp_module(cnt, ns, nv, ns, nv, nv,
                               d_m1_s, d_m1_v,
                               g.msg_wh[2], g.msg_ws_w[2], g.msg_ws_b[2], g.msg_wv[2], nullptr, nullptr,
                               false, false,
                               d_msg_s_all + static_cast<size_t>(e0) * ns,
                               d_msg_v_all + static_cast<size_t>(e0) * nv * 3);
            }

            // Deterministic CSR mean aggregation
            gvp_csr_mean_aggr_kernel<<<L, 256, 0, stream_>>>(
                d_msg_s_all, d_msg_v_all, d_row_ptr, d_in_edges, d_dh_s, d_dh_v, L, ns, nv);

            // Residual + norm[0]
            size_t tot_ns = static_cast<size_t>(L) * ns;
            size_t tot_nv = static_cast<size_t>(L) * nv * 3;
            add_inplace_kernel<<<(tot_ns + 255) / 256, 256, 0, stream_>>>(d_node_s, d_dh_s, tot_ns);
            add_inplace_kernel<<<(tot_nv + 255) / 256, 256, 0, stream_>>>(d_node_v, d_dh_v, tot_nv);
            launch_layernorm_f32(d_node_s, g.norm_w[0], g.norm_b[0], d_node_s, L, ns, 1e-5f, stream_);
            gvp_vector_layernorm_kernel<<<L, 256, 512 * sizeof(float), stream_>>>(d_node_v, L, nv, 1e-4f);

            // Pointwise FF: GVP((ns,nv)->(4*ns,2*nv), vector_gate=True) -> GVP((4*ns,2*nv)->(ns,nv), act=None)
            run_gvp_module(L, ns, nv, 4 * ns, 2 * nv, 2 * nv,
                           d_node_s, d_node_v,
                           g.ff_wh[0], g.ff_ws_w[0], g.ff_ws_b[0], g.ff_wv[0], g.ff_wg_w, g.ff_wg_b,
                           true, true, d_ff_s, d_ff_v);
            run_gvp_module(L, 4 * ns, 2 * nv, ns, nv, 2 * nv,
                           d_ff_s, d_ff_v,
                           g.ff_wh[1], g.ff_ws_w[1], g.ff_ws_b[1], g.ff_wv[1], nullptr, nullptr,
                           false, false, d_dh_s, d_dh_v);

            // Residual + norm[1]
            add_inplace_kernel<<<(tot_ns + 255) / 256, 256, 0, stream_>>>(d_node_s, d_dh_s, tot_ns);
            add_inplace_kernel<<<(tot_nv + 255) / 256, 256, 0, stream_>>>(d_node_v, d_dh_v, tot_nv);
            launch_layernorm_f32(d_node_s, g.norm_w[1], g.norm_b[1], d_node_s, L, ns, 1e-5f, stream_);
            gvp_vector_layernorm_kernel<<<L, 256, 512 * sizeof(float), stream_>>>(d_node_v, L, nv, 1e-4f);
        }
    }

    // 6. Combine all 5 encoder input embedding components into d_enc_out_ [L, D]
    {
        ArenaScope sc_emb(scratch_);
        float* d_gvp_out_cat = scratch_.alloc<float>(static_cast<size_t>(L) * (ns + 3 * nv));
        float* d_tmp = scratch_.alloc<float>(static_cast<size_t>(L) * D);

        // Component 1: dihedrals (Linear(6->512) + Normalize(eps=1e-6))
        linear_op(d_dihed_in, enc_dihed_w_, enc_dihed_b_, d_enc_out_, L, D, 6);
        dihedral_normalize_kernel<<<L, 256, 256 * sizeof(float), stream_>>>(
            d_enc_out_, enc_dihed_ln_g_, enc_dihed_ln_b_, L, D, 1e-6f);

        // Component 2: gvp_out (rotate to local frame -> Linear(1792->512))
        rotate_and_cat_gvp_out_kernel<<<L, 256, 0, stream_>>>(d_node_s, d_node_v, d_R, d_gvp_out_cat, L, ns, nv);
        linear_op(d_gvp_out_cat, enc_gvp_out_w_, enc_gvp_out_b_, d_tmp, L, D, ns + 3 * nv);
        size_t tot_LD = static_cast<size_t>(L) * D;
        add_inplace_kernel<<<(tot_LD + 255) / 256, 256, 0, stream_>>>(d_enc_out_, d_tmp, tot_LD);

        // Component 3: confidence (Linear(16->512))
        linear_op(d_conf_rbf, enc_conf_w_, enc_conf_b_, d_tmp, L, D, 16);
        add_inplace_kernel<<<(tot_LD + 255) / 256, 256, 0, stream_>>>(d_enc_out_, d_tmp, tot_LD);

        // Component 4: gvp_input_features (Linear(15->512))
        linear_op(d_gvp_in15, enc_gvp_in_w_, enc_gvp_in_b_, d_tmp, L, D, 15);
        add_inplace_kernel<<<(tot_LD + 255) / 256, 256, 0, stream_>>>(d_enc_out_, d_tmp, tot_LD);

        // Component 5: embed_tokens(<mask>) * sqrt(D) + embed_positions
        add_enc_tokens_and_pos_kernel<<<L, 256, 0, stream_>>>(
            d_enc_out_, enc_embed_tokens_, L, D, ESM_IF1_MASK_IDX, ESM_IF1_PAD_IDX);
    }

    // 7. Transformer Encoder (8 layers, Pre-LN, MultiheadAttention + ReLU FFN)
    {
        ArenaScope sc_tr(scratch_);
        float* d_ln = scratch_.alloc<float>(static_cast<size_t>(L) * D);
        float* d_q_lin = scratch_.alloc<float>(static_cast<size_t>(L) * D);
        float* d_k_lin = scratch_.alloc<float>(static_cast<size_t>(L) * D);
        float* d_v_lin = scratch_.alloc<float>(static_cast<size_t>(L) * D);
        float* d_q = scratch_.alloc<float>(static_cast<size_t>(H) * L * Dh);
        float* d_k = scratch_.alloc<float>(static_cast<size_t>(H) * L * Dh);
        float* d_v = scratch_.alloc<float>(static_cast<size_t>(H) * L * Dh);
        float* d_scores = scratch_.alloc<float>(static_cast<size_t>(H) * L * L);
        float* d_ctx = scratch_.alloc<float>(static_cast<size_t>(H) * L * Dh);
        float* d_attn = scratch_.alloc<float>(static_cast<size_t>(L) * D);
        float* d_ff = scratch_.alloc<float>(static_cast<size_t>(L) * cfg_.ffn_dim);

        float q_scale = 1.0f / std::sqrt(static_cast<float>(Dh));
        size_t tot_LD = static_cast<size_t>(L) * D;
        int sm_threads = 128;
        while (sm_threads < L && sm_threads < 512) sm_threads <<= 1;

        for (int l = 0; l < cfg_.encoder_layers; ++l) {
            const auto& e = enc_layers_[l];
            launch_layernorm_f32(d_enc_out_, e.sa_ln_w, e.sa_ln_b, d_ln, L, D, 1e-5f, stream_);
            linear_op(d_ln, e.q_w, e.q_b, d_q_lin, L, D, D);
            linear_op(d_ln, e.k_w, e.k_b, d_k_lin, L, D, D);
            linear_op(d_ln, e.v_w, e.v_b, d_v_lin, L, D, D);

            split_heads_kernel<<<(tot_LD + 255) / 256, 256, 0, stream_>>>(d_q_lin, d_q, L, H, Dh, q_scale);
            split_heads_kernel<<<(tot_LD + 255) / 256, 256, 0, stream_>>>(d_k_lin, d_k, L, H, Dh, 1.0f);
            split_heads_kernel<<<(tot_LD + 255) / 256, 256, 0, stream_>>>(d_v_lin, d_v, L, H, Dh, 1.0f);

            // Batched Q @ K^T -> [H, L, L]
            gemm_strided_batched_f32(
                cublas_, false, true,
                L, L, Dh,
                d_q, Dh, static_cast<int64_t>(L) * Dh,
                d_k, Dh, static_cast<int64_t>(L) * Dh,
                d_scores, L, static_cast<int64_t>(L) * L,
                H, 1.0f, 0.0f);

            attn_softmax_kernel<<<H * L, sm_threads, sm_threads * sizeof(float), stream_>>>(
                d_scores, H, L, L, false);

            // Batched P @ V -> [H, L, Dh]
            gemm_strided_batched_f32(
                cublas_, false, false,
                L, Dh, L,
                d_scores, L, static_cast<int64_t>(L) * L,
                d_v, Dh, static_cast<int64_t>(L) * Dh,
                d_ctx, Dh, static_cast<int64_t>(L) * Dh,
                H, 1.0f, 0.0f);

            merge_heads_kernel<<<(tot_LD + 255) / 256, 256, 0, stream_>>>(d_ctx, d_attn, L, H, Dh);
            linear_op(d_attn, e.out_w, e.out_b, d_ln, L, D, D);
            add_inplace_kernel<<<(tot_LD + 255) / 256, 256, 0, stream_>>>(d_enc_out_, d_ln, tot_LD);

            // FFN
            launch_layernorm_f32(d_enc_out_, e.ffn_ln_w, e.ffn_ln_b, d_ln, L, D, 1e-5f, stream_);
            linear_op(d_ln, e.fc1_w, e.fc1_b, d_ff, L, cfg_.ffn_dim, D);
            size_t tot_ff = static_cast<size_t>(L) * cfg_.ffn_dim;
            relu_inplace_kernel<<<(tot_ff + 255) / 256, 256, 0, stream_>>>(d_ff, tot_ff);
            linear_op(d_ff, e.fc2_w, e.fc2_b, d_ln, L, D, cfg_.ffn_dim);
            add_inplace_kernel<<<(tot_LD + 255) / 256, 256, 0, stream_>>>(d_enc_out_, d_ln, tot_LD);
        }

        // Final encoder LayerNorm
        launch_layernorm_f32(d_enc_out_, enc_final_ln_w_, enc_final_ln_b_, d_enc_out_, L, D, 1e-5f, stream_);

        // Precompute static cross-attention K and V for every decoder layer: [dec_layers, H, L, Dh]
        for (int l = 0; l < cfg_.decoder_layers; ++l) {
            const auto& dec = dec_layers_[l];
            linear_op(d_enc_out_, dec.ca_k_w, dec.ca_k_b, d_k_lin, L, D, D);
            linear_op(d_enc_out_, dec.ca_v_w, dec.ca_v_b, d_v_lin, L, D, D);
            float* dst_k = d_cross_k_ + static_cast<size_t>(l) * H * L * Dh;
            float* dst_v = d_cross_v_ + static_cast<size_t>(l) * H * L * Dh;
            split_heads_kernel<<<(tot_LD + 255) / 256, 256, 0, stream_>>>(d_k_lin, dst_k, L, H, Dh, 1.0f);
            split_heads_kernel<<<(tot_LD + 255) / 256, 256, 0, stream_>>>(d_v_lin, dst_v, L, H, Dh, 1.0f);
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void EsmIf1Engine::copy_encoder_out_to_host(std::vector<float>& out_full, int& L_enc_out) const {
    L_enc_out = cached_L_enc_;
    out_full.resize(static_cast<size_t>(cached_L_enc_) * cfg_.embed_dim);
    CUDA_CHECK(cudaMemcpy(out_full.data(), d_enc_out_, out_full.size() * sizeof(float), cudaMemcpyDeviceToHost));
}

void EsmIf1Engine::score_sequence(const int32_t* target_tokens,
                                  int bos_token,
                                  float* logits_out,
                                  float* nll_out,
                                  double& ll_fullseq,
                                  double& ll_withcoord) {
    if (cached_L_raw_ <= 0) {
        throw std::runtime_error("EsmIf1Engine::score_sequence called before encode_backbone");
    }
    int L_raw = cached_L_raw_;
    int L_enc = cached_L_enc_;
    int D = cfg_.embed_dim;
    int H = cfg_.num_heads;
    int Dh = D / H;
    int V = cfg_.vocab_size;

    // prev_output_tokens = [bos_token, target_tokens[0], ..., target_tokens[L_raw - 2]]
    std::vector<int32_t> h_prev(L_raw);
    h_prev[0] = bos_token;
    for (int i = 1; i < L_raw; ++i) h_prev[i] = target_tokens[i - 1];

    {
        size_t need_bytes =
            (32ULL << 20) +
            static_cast<size_t>(H) * static_cast<size_t>(L_raw) * static_cast<size_t>(std::max(L_raw, L_enc)) * sizeof(float) +
            static_cast<size_t>(L_raw) * static_cast<size_t>(16 * D + 4 * cfg_.ffn_dim + 4 * V) * sizeof(float);
        scratch_.reserve(need_bytes);
    }
    ArenaScope sc(scratch_);
    int32_t* d_prev = scratch_.alloc<int32_t>(L_raw);
    CUDA_CHECK(cudaMemcpyAsync(d_prev, h_prev.data(), L_raw * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

    float* d_x = scratch_.alloc<float>(static_cast<size_t>(L_raw) * D);
    float* d_ln = scratch_.alloc<float>(static_cast<size_t>(L_raw) * D);
    float* d_q_lin = scratch_.alloc<float>(static_cast<size_t>(L_raw) * D);
    float* d_k_lin = scratch_.alloc<float>(static_cast<size_t>(L_raw) * D);
    float* d_v_lin = scratch_.alloc<float>(static_cast<size_t>(L_raw) * D);
    float* d_q = scratch_.alloc<float>(static_cast<size_t>(H) * L_raw * Dh);
    float* d_k = scratch_.alloc<float>(static_cast<size_t>(H) * L_raw * Dh);
    float* d_v = scratch_.alloc<float>(static_cast<size_t>(H) * L_raw * Dh);
    float* d_scores = scratch_.alloc<float>(static_cast<size_t>(H) * L_raw * std::max(L_raw, L_enc));
    float* d_ctx = scratch_.alloc<float>(static_cast<size_t>(H) * L_raw * Dh);
    float* d_attn = scratch_.alloc<float>(static_cast<size_t>(L_raw) * D);
    float* d_ff = scratch_.alloc<float>(static_cast<size_t>(L_raw) * cfg_.ffn_dim);
    float* d_logits = scratch_.alloc<float>(static_cast<size_t>(L_raw) * V);

    decoder_embed_full_kernel<<<L_raw, 256, 0, stream_>>>(d_prev, dec_embed_tokens_, d_x, L_raw, D, ESM_IF1_PAD_IDX);

    float q_scale = 1.0f / std::sqrt(static_cast<float>(Dh));
    float alpha = 1.0f, beta0 = 0.0f;
    size_t tot_LD = static_cast<size_t>(L_raw) * D;
    int sm_sa_threads = 128;
    while (sm_sa_threads < L_raw && sm_sa_threads < 512) sm_sa_threads <<= 1;
    int sm_ca_threads = 128;
    while (sm_ca_threads < L_enc && sm_ca_threads < 512) sm_ca_threads <<= 1;

    for (int l = 0; l < cfg_.decoder_layers; ++l) {
        const auto& dec = dec_layers_[l];

        // 1. Causal self-attention
        launch_layernorm_f32(d_x, dec.sa_ln_w, dec.sa_ln_b, d_ln, L_raw, D, 1e-5f, stream_);
        linear_op(d_ln, dec.sa_q_w, dec.sa_q_b, d_q_lin, L_raw, D, D);
        linear_op(d_ln, dec.sa_k_w, dec.sa_k_b, d_k_lin, L_raw, D, D);
        linear_op(d_ln, dec.sa_v_w, dec.sa_v_b, d_v_lin, L_raw, D, D);
        split_heads_kernel<<<(tot_LD + 255) / 256, 256, 0, stream_>>>(d_q_lin, d_q, L_raw, H, Dh, q_scale);
        split_heads_kernel<<<(tot_LD + 255) / 256, 256, 0, stream_>>>(d_k_lin, d_k, L_raw, H, Dh, 1.0f);
        split_heads_kernel<<<(tot_LD + 255) / 256, 256, 0, stream_>>>(d_v_lin, d_v, L_raw, H, Dh, 1.0f);

        gemm_strided_batched_f32(
            cublas_, false, true,
            L_raw, L_raw, Dh,
            d_q, Dh, static_cast<int64_t>(L_raw) * Dh,
            d_k, Dh, static_cast<int64_t>(L_raw) * Dh,
            d_scores, L_raw, static_cast<int64_t>(L_raw) * L_raw,
            H, 1.0f, 0.0f);

        attn_softmax_kernel<<<H * L_raw, sm_sa_threads, sm_sa_threads * sizeof(float), stream_>>>(
            d_scores, H, L_raw, L_raw, true);

        gemm_strided_batched_f32(
            cublas_, false, false,
            L_raw, Dh, L_raw,
            d_scores, L_raw, static_cast<int64_t>(L_raw) * L_raw,
            d_v, Dh, static_cast<int64_t>(L_raw) * Dh,
            d_ctx, Dh, static_cast<int64_t>(L_raw) * Dh,
            H, 1.0f, 0.0f);

        merge_heads_kernel<<<(tot_LD + 255) / 256, 256, 0, stream_>>>(d_ctx, d_attn, L_raw, H, Dh);
        linear_op(d_attn, dec.sa_out_w, dec.sa_out_b, d_ln, L_raw, D, D);
        add_inplace_kernel<<<(tot_LD + 255) / 256, 256, 0, stream_>>>(d_x, d_ln, tot_LD);

        // 2. Encoder-decoder cross-attention (reuses precomputed static K/V!)
        launch_layernorm_f32(d_x, dec.ca_ln_w, dec.ca_ln_b, d_ln, L_raw, D, 1e-5f, stream_);
        linear_op(d_ln, dec.ca_q_w, dec.ca_q_b, d_q_lin, L_raw, D, D);
        split_heads_kernel<<<(tot_LD + 255) / 256, 256, 0, stream_>>>(d_q_lin, d_q, L_raw, H, Dh, q_scale);

        const float* ck = d_cross_k_ + static_cast<size_t>(l) * H * L_enc * Dh;
        const float* cv = d_cross_v_ + static_cast<size_t>(l) * H * L_enc * Dh;

        gemm_strided_batched_f32(
            cublas_, false, true,
            L_raw, L_enc, Dh,
            d_q, Dh, static_cast<int64_t>(L_raw) * Dh,
            ck, Dh, static_cast<int64_t>(L_enc) * Dh,
            d_scores, L_enc, static_cast<int64_t>(L_raw) * L_enc,
            H, 1.0f, 0.0f);

        attn_softmax_kernel<<<H * L_raw, sm_ca_threads, sm_ca_threads * sizeof(float), stream_>>>(
            d_scores, H, L_raw, L_enc, false);

        gemm_strided_batched_f32(
            cublas_, false, false,
            L_raw, Dh, L_enc,
            d_scores, L_enc, static_cast<int64_t>(L_raw) * L_enc,
            cv, Dh, static_cast<int64_t>(L_enc) * Dh,
            d_ctx, Dh, static_cast<int64_t>(L_raw) * Dh,
            H, 1.0f, 0.0f);

        merge_heads_kernel<<<(tot_LD + 255) / 256, 256, 0, stream_>>>(d_ctx, d_attn, L_raw, H, Dh);
        linear_op(d_attn, dec.ca_out_w, dec.ca_out_b, d_ln, L_raw, D, D);
        add_inplace_kernel<<<(tot_LD + 255) / 256, 256, 0, stream_>>>(d_x, d_ln, tot_LD);

        // 3. FFN
        launch_layernorm_f32(d_x, dec.ffn_ln_w, dec.ffn_ln_b, d_ln, L_raw, D, 1e-5f, stream_);
        linear_op(d_ln, dec.fc1_w, dec.fc1_b, d_ff, L_raw, cfg_.ffn_dim, D);
        size_t tot_ff = static_cast<size_t>(L_raw) * cfg_.ffn_dim;
        relu_inplace_kernel<<<(tot_ff + 255) / 256, 256, 0, stream_>>>(d_ff, tot_ff);
        linear_op(d_ff, dec.fc2_w, dec.fc2_b, d_ln, L_raw, D, cfg_.ffn_dim);
        add_inplace_kernel<<<(tot_LD + 255) / 256, 256, 0, stream_>>>(d_x, d_ln, tot_LD);
    }

    // Final decoder LN + output projection [L_raw, V]
    launch_layernorm_f32(d_x, dec_final_ln_w_, dec_final_ln_b_, d_ln, L_raw, D, 1e-5f, stream_);
    linear_op(d_ln, dec_out_proj_w_, nullptr, d_logits, L_raw, V, D);

    std::vector<float> h_logits(static_cast<size_t>(L_raw) * V);
    CUDA_CHECK(cudaMemcpyAsync(h_logits.data(), d_logits, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    if (logits_out) {
        std::memcpy(logits_out, h_logits.data(), h_logits.size() * sizeof(float));
    }

    double sum_nll = 0.0;
    double sum_nll_coord = 0.0;
    int n_valid = 0;
    int n_coord = 0;
    for (int i = 0; i < L_raw; ++i) {
        const float* row = h_logits.data() + static_cast<size_t>(i) * V;
        float mx = row[0];
        for (int v = 1; v < V; ++v) if (row[v] > mx) mx = row[v];
        double lse = 0.0;
        for (int v = 0; v < V; ++v) lse += std::exp(static_cast<double>(row[v] - mx));
        double log_z = mx + std::log(lse);
        int tgt = target_tokens[i];
        double nll = (tgt >= 0 && tgt < V) ? (log_z - static_cast<double>(row[tgt])) : 0.0;
        if (nll_out) nll_out[i] = static_cast<float>(nll);
        if (tgt != ESM_IF1_PAD_IDX) {
            sum_nll += nll;
            ++n_valid;
        }
        if (host_coord_mask_raw_[i]) {
            sum_nll_coord += nll;
            ++n_coord;
        }
    }
    ll_fullseq = (n_valid > 0) ? (-sum_nll / n_valid) : 0.0;
    ll_withcoord = (n_coord > 0) ? (-sum_nll_coord / n_coord) : 0.0;
}

void EsmIf1Engine::sample_batched(int B,
                                  const int32_t* partial_tokens,
                                  const EsmIf1SampleOptions& opts,
                                  const float* uniforms,
                                  int32_t* sampled_tokens_out,
                                  double* sampled_ll_out) {
    if (cached_L_raw_ <= 0) {
        throw std::runtime_error("EsmIf1Engine::sample_batched called before encode_backbone");
    }
    if (B <= 0 || B > 512) {
        throw std::runtime_error("EsmIf1Engine::sample_batched: B must be in [1, 512]");
    }
    int L_raw = cached_L_raw_;
    int L_enc = cached_L_enc_;
    int D = cfg_.embed_dim;
    int H = cfg_.num_heads;
    int Dh = D / H;
    int V = cfg_.vocab_size;

    {
        size_t kv_layer_elems = static_cast<size_t>(B) * static_cast<size_t>(H) * static_cast<size_t>(L_raw) * static_cast<size_t>(Dh);
        size_t need_bytes =
            (32ULL << 20) +
            static_cast<size_t>(cfg_.decoder_layers) * 2ULL * kv_layer_elems * sizeof(float) +
            static_cast<size_t>(B) * static_cast<size_t>(16 * D + 4 * cfg_.ffn_dim + 4 * V) * sizeof(float);
        scratch_.reserve(need_bytes);
    }
    ArenaScope sc(scratch_);
    int32_t* d_cur_tok = scratch_.alloc<int32_t>(B);
    float* d_x = scratch_.alloc<float>(static_cast<size_t>(B) * D);
    float* d_ln = scratch_.alloc<float>(static_cast<size_t>(B) * D);
    float* d_q = scratch_.alloc<float>(static_cast<size_t>(B) * D);
    float* d_k = scratch_.alloc<float>(static_cast<size_t>(B) * D);
    float* d_v = scratch_.alloc<float>(static_cast<size_t>(B) * D);
    float* d_attn = scratch_.alloc<float>(static_cast<size_t>(B) * D);
    float* d_ff = scratch_.alloc<float>(static_cast<size_t>(B) * cfg_.ffn_dim);
    float* d_logits = scratch_.alloc<float>(static_cast<size_t>(B) * V);

    size_t kv_layer_elems = static_cast<size_t>(B) * H * L_raw * Dh;
    float* d_sa_k_cache = scratch_.alloc<float>(static_cast<size_t>(cfg_.decoder_layers) * kv_layer_elems);
    float* d_sa_v_cache = scratch_.alloc<float>(static_cast<size_t>(cfg_.decoder_layers) * kv_layer_elems);

    std::vector<int32_t> h_cur_tok(B, opts.bos_token);
    std::vector<float> h_logits(static_cast<size_t>(B) * V);
    std::vector<double> sum_ll(B, 0.0);

    float q_scale = 1.0f / std::sqrt(static_cast<float>(Dh));
    size_t tot_BD = static_cast<size_t>(B) * D;
    size_t tot_Bff = static_cast<size_t>(B) * cfg_.ffn_dim;
    int attn_threads = 128;

    for (int t = 0; t < L_raw; ++t) {
        CUDA_CHECK(cudaMemcpyAsync(d_cur_tok, h_cur_tok.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        decoder_embed_step_kernel<<<B, 256, 0, stream_>>>(d_cur_tok, dec_embed_tokens_, d_x, B, t, D, ESM_IF1_PAD_IDX);

        int sa_len = t + 1;
        size_t sa_smem = static_cast<size_t>(sa_len + attn_threads) * sizeof(float);
        size_t ca_smem = static_cast<size_t>(L_enc + attn_threads) * sizeof(float);

        for (int l = 0; l < cfg_.decoder_layers; ++l) {
            const auto& dec = dec_layers_[l];
            float* kc = d_sa_k_cache + static_cast<size_t>(l) * kv_layer_elems;
            float* vc = d_sa_v_cache + static_cast<size_t>(l) * kv_layer_elems;

            // 1. Incremental self-attention
            launch_layernorm_f32(d_x, dec.sa_ln_w, dec.sa_ln_b, d_ln, B, D, 1e-5f, stream_);
            linear_op(d_ln, dec.sa_q_w, dec.sa_q_b, d_q, B, D, D);
            linear_op(d_ln, dec.sa_k_w, dec.sa_k_b, d_k, B, D, D);
            linear_op(d_ln, dec.sa_v_w, dec.sa_v_b, d_v, B, D, D);
            write_kv_cache_kernel<<<(tot_BD + 255) / 256, 256, 0, stream_>>>(
                d_k, d_v, kc, vc, B, H, L_raw, Dh, t);

            incremental_attn_kernel<<<B * H, attn_threads, sa_smem, stream_>>>(
                d_q, kc, vc, d_attn, B, H, Dh, sa_len, L_raw, false, q_scale);

            linear_op(d_attn, dec.sa_out_w, dec.sa_out_b, d_ln, B, D, D);
            add_inplace_kernel<<<(tot_BD + 255) / 256, 256, 0, stream_>>>(d_x, d_ln, tot_BD);

            // 2. Cross-attention using precomputed static K/V
            launch_layernorm_f32(d_x, dec.ca_ln_w, dec.ca_ln_b, d_ln, B, D, 1e-5f, stream_);
            linear_op(d_ln, dec.ca_q_w, dec.ca_q_b, d_q, B, D, D);
            const float* ck = d_cross_k_ + static_cast<size_t>(l) * H * L_enc * Dh;
            const float* cv = d_cross_v_ + static_cast<size_t>(l) * H * L_enc * Dh;
            incremental_attn_kernel<<<B * H, attn_threads, ca_smem, stream_>>>(
                d_q, ck, cv, d_attn, B, H, Dh, L_enc, L_enc, true, q_scale);

            linear_op(d_attn, dec.ca_out_w, dec.ca_out_b, d_ln, B, D, D);
            add_inplace_kernel<<<(tot_BD + 255) / 256, 256, 0, stream_>>>(d_x, d_ln, tot_BD);

            // 3. FFN
            launch_layernorm_f32(d_x, dec.ffn_ln_w, dec.ffn_ln_b, d_ln, B, D, 1e-5f, stream_);
            linear_op(d_ln, dec.fc1_w, dec.fc1_b, d_ff, B, cfg_.ffn_dim, D);
            relu_inplace_kernel<<<(tot_Bff + 255) / 256, 256, 0, stream_>>>(d_ff, tot_Bff);
            linear_op(d_ff, dec.fc2_w, dec.fc2_b, d_ln, B, D, cfg_.ffn_dim);
            add_inplace_kernel<<<(tot_BD + 255) / 256, 256, 0, stream_>>>(d_x, d_ln, tot_BD);
        }

        launch_layernorm_f32(d_x, dec_final_ln_w_, dec_final_ln_b_, d_ln, B, D, 1e-5f, stream_);
        linear_op(d_ln, dec_out_proj_w_, nullptr, d_logits, B, V, D);

        CUDA_CHECK(cudaMemcpyAsync(h_logits.data(), d_logits, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));

        bool fixed = (partial_tokens != nullptr && partial_tokens[t] != ESM_IF1_MASK_IDX);
        float inv_temp = (opts.temperature > 1e-6f) ? (1.0f / opts.temperature) : 1.0f;

        for (int b = 0; b < B; ++b) {
            const float* row = h_logits.data() + static_cast<size_t>(b) * V;
            // Compute true model log-probs (untempered) for LL reporting
            float raw_mx = row[0];
            for (int v = 1; v < V; ++v) if (row[v] > raw_mx) raw_mx = row[v];
            double raw_sum = 0.0;
            for (int v = 0; v < V; ++v) raw_sum += std::exp(static_cast<double>(row[v] - raw_mx));
            double raw_lse = raw_mx + std::log(raw_sum);

            int chosen = 4;  // 'L' fallback
            if (fixed) {
                chosen = partial_tokens[t];
            } else if (opts.greedy || uniforms == nullptr) {
                float best = -1e30f;
                for (int v = 0; v < V; ++v) {
                    if (opts.omit_tokens[v] > 0.5f) continue;
                    if (row[v] > best) {
                        best = row[v];
                        chosen = v;
                    }
                }
            } else {
                // Tempered softmax sampling over allowed tokens
                float mx = -1e30f;
                for (int v = 0; v < V; ++v) {
                    if (opts.omit_tokens[v] > 0.5f) continue;
                    float lv = row[v] * inv_temp;
                    if (lv > mx) mx = lv;
                }
                double probs[ESM_IF1_VOCAB];
                double psum = 0.0;
                for (int v = 0; v < V; ++v) {
                    if (opts.omit_tokens[v] > 0.5f) {
                        probs[v] = 0.0;
                    } else {
                        probs[v] = std::exp(static_cast<double>(row[v] * inv_temp - mx));
                        psum += probs[v];
                    }
                }
                double u = static_cast<double>(uniforms[static_cast<size_t>(b) * L_raw + t]) * psum;
                double cdf = 0.0;
                chosen = 4;
                for (int v = 0; v < V; ++v) {
                    if (probs[v] <= 0.0) continue;
                    chosen = v;
                    cdf += probs[v];
                    if (cdf >= u) break;
                }
            }
            sampled_tokens_out[static_cast<size_t>(b) * L_raw + t] = chosen;
            h_cur_tok[b] = chosen;
            sum_ll[b] += static_cast<double>(row[chosen]) - raw_lse;
        }
    }

    if (sampled_ll_out) {
        for (int b = 0; b < B; ++b) {
            sampled_ll_out[b] = (L_raw > 0) ? (sum_ll[b] / L_raw) : 0.0;
        }
    }
}

}  // namespace invfold
}  // namespace vprot
