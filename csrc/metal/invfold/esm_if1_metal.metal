#include <metal_stdlib>
using namespace metal;

// ============================================================================
// ESM-IF1 Metal Kernels (GVP-GNN, Transformer Encoder/Decoder, KV-Cache)
// ============================================================================

struct TransposeNC3Params {
    int32_t N;
    int32_t C;
};

kernel void esm_if1_transpose_n_c_3_to_n_3_c_kernel(
    device const float* in_buf [[buffer(0)]],
    device float* out_buf [[buffer(1)]],
    constant TransposeNC3Params& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    size_t total = size_t(p.N) * size_t(p.C) * 3;
    size_t idx = size_t(gid);
    if (idx < total) {
        int xyz = int(idx % 3);
        size_t tmp = idx / 3;
        int c = int(tmp % size_t(p.C));
        int n = int(tmp / size_t(p.C));
        out_buf[(size_t(n) * 3 + size_t(xyz)) * size_t(p.C) + size_t(c)] = in_buf[idx];
    }
}

struct GvpNormCatParams {
    int32_t N;
    int32_t si;
    int32_t h_dim;
    float eps;
};

kernel void esm_if1_gvp_norm_cat_kernel(
    device const float* s_in [[buffer(0)]],
    device const float* vh [[buffer(1)]],
    device float* sv_cat [[buffer(2)]],
    constant GvpNormCatParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    int n = int(tg_id);
    if (n >= p.N) return;
    int total_c = p.si + p.h_dim;
    device const float* sr = s_in + size_t(n) * size_t(p.si);
    device const float* v0 = vh + (size_t(n) * 3 + 0) * size_t(p.h_dim);
    device const float* v1 = vh + (size_t(n) * 3 + 1) * size_t(p.h_dim);
    device const float* v2 = vh + (size_t(n) * 3 + 2) * size_t(p.h_dim);
    device float* dst = sv_cat + size_t(n) * size_t(total_c);
    for (int c = int(tid); c < total_c; c += int(tg_size)) {
        if (c < p.si) {
            dst[c] = sr[c];
        } else {
            int h = c - p.si;
            float a = v0[h];
            float b = v1[h];
            float d = v2[h];
            dst[c] = sqrt(a * a + b * b + d * d + p.eps);
        }
    }
}

struct GvpTransposeGateParams {
    int32_t N;
    int32_t vo;
    int32_t apply_sigmoid;
    int32_t use_gate_logits;
    float eps;
};

kernel void esm_if1_gvp_transpose_and_gate_kernel(
    device const float* vv [[buffer(0)]],
    device const float* gate_logits [[buffer(1)]],
    device float* v_out [[buffer(2)]],
    constant GvpTransposeGateParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    size_t idx = size_t(gid);
    size_t total = size_t(p.N) * size_t(p.vo);
    if (idx >= total) return;
    int n = int(idx / size_t(p.vo));
    int c = int(idx % size_t(p.vo));
    float x = vv[(size_t(n) * 3 + 0) * size_t(p.vo) + size_t(c)];
    float y = vv[(size_t(n) * 3 + 1) * size_t(p.vo) + size_t(c)];
    float z = vv[(size_t(n) * 3 + 2) * size_t(p.vo) + size_t(c)];
    if (p.apply_sigmoid != 0) {
        float g;
        if (p.use_gate_logits != 0) {
            g = gate_logits[idx];
        } else {
            g = sqrt(x * x + y * y + z * z + p.eps);
        }
        float sig = 1.0f / (1.0f + exp(-g));
        x *= sig;
        y *= sig;
        z *= sig;
    }
    device float* dst = v_out + idx * 3;
    dst[0] = x;
    dst[1] = y;
    dst[2] = z;
}

struct GvpVecLnParams {
    int32_t N;
    int32_t nv;
    float eps;
};

// GVP vector LayerNorm: matches gvp_modules.LayerNorm (eps = 1e-4)
kernel void esm_if1_gvp_vector_layernorm_kernel(
    device float* v [[buffer(0)]],
    constant GvpVecLnParams& p [[buffer(1)]],
    threadgroup float* smem [[threadgroup(0)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    int n = int(tg_id);
    if (n >= p.N) return;
    device float* vr = v + size_t(n) * size_t(p.nv) * 3;
    float sum_vn = 0.0f;
    float sum_cnt = 0.0f;
    for (int c = int(tid); c < p.nv; c += int(tg_size)) {
        float x = vr[c * 3 + 0];
        float y = vr[c * 3 + 1];
        float z = vr[c * 3 + 2];
        float vn = x * x + y * y + z * z + p.eps;
        if (vn > 2.0f * p.eps) {
            sum_vn += vn;
            sum_cnt += 1.0f;
        }
    }
    smem[tid] = sum_vn;
    smem[tg_size + tid] = sum_cnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            smem[tid] += smem[tid + s];
            smem[tg_size + tid] += smem[tg_size + tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float vn_mean = smem[0] / (p.eps + smem[tg_size]);
    float inv_vn = 1.0f / sqrt(vn_mean + p.eps);
    for (int c = int(tid); c < p.nv; c += int(tg_size)) {
        float x = vr[c * 3 + 0];
        float y = vr[c * 3 + 1];
        float z = vr[c * 3 + 2];
        float vn = x * x + y * y + z * z + p.eps;
        float m = (vn > 2.0f * p.eps) ? inv_vn : 0.0f;
        vr[c * 3 + 0] = x * m;
        vr[c * 3 + 1] = y * m;
        vr[c * 3 + 2] = z * m;
    }
}

struct GvpGatherEdgeParams {
    int32_t e_start;
    int32_t count;
    int32_t ns;
    int32_t nv;
    int32_t es;
    int32_t ev;
};

kernel void esm_if1_gvp_gather_edge_inputs_kernel(
    device const float* node_s [[buffer(0)]],
    device const float* node_v [[buffer(1)]],
    device const float* edge_s [[buffer(2)]],
    device const float* edge_v [[buffer(3)]],
    device const int32_t* edge_src [[buffer(4)]],
    device const int32_t* edge_dst [[buffer(5)]],
    device float* out_s [[buffer(6)]],
    device float* out_v [[buffer(7)]],
    constant GvpGatherEdgeParams& p [[buffer(8)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    int e_local = int(tg_id);
    if (e_local >= p.count) return;
    int e = p.e_start + e_local;
    int src = edge_src[e];
    int dst = edge_dst[e];

    int out_s_dim = p.ns + p.es + p.ns;
    device float* ds = out_s + size_t(e_local) * size_t(out_s_dim);
    for (int c = int(tid); c < out_s_dim; c += int(tg_size)) {
        if (c < p.ns) {
            ds[c] = node_s[size_t(src) * size_t(p.ns) + size_t(c)];
        } else if (c < p.ns + p.es) {
            ds[c] = edge_s[size_t(e) * size_t(p.es) + size_t(c - p.ns)];
        } else {
            ds[c] = node_s[size_t(dst) * size_t(p.ns) + size_t(c - p.ns - p.es)];
        }
    }

    int out_v_dim = p.nv + p.ev + p.nv;
    device float* dv = out_v + size_t(e_local) * size_t(out_v_dim) * 3;
    for (int c = int(tid); c < out_v_dim * 3; c += int(tg_size)) {
        int ch = c / 3;
        int xyz = c % 3;
        if (ch < p.nv) {
            dv[c] = node_v[(size_t(src) * size_t(p.nv) + size_t(ch)) * 3 + size_t(xyz)];
        } else if (ch < p.nv + p.ev) {
            dv[c] = edge_v[(size_t(e) * size_t(p.ev) + size_t(ch - p.nv)) * 3 + size_t(xyz)];
        } else {
            dv[c] = node_v[(size_t(dst) * size_t(p.nv) + size_t(ch - p.nv - p.ev)) * 3 + size_t(xyz)];
        }
    }
}

struct GvpCsrAggrParams {
    int32_t L;
    int32_t ns;
    int32_t nv;
};

// Deterministic CSR incoming-edge mean aggregation (zero atomics)
kernel void esm_if1_gvp_csr_mean_aggr_kernel(
    device const float* msg_s [[buffer(0)]],
    device const float* msg_v [[buffer(1)]],
    device const int32_t* row_ptr [[buffer(2)]],
    device const int32_t* in_edges [[buffer(3)]],
    device float* dh_s [[buffer(4)]],
    device float* dh_v [[buffer(5)]],
    constant GvpCsrAggrParams& p [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    int node = int(tg_id);
    if (node >= p.L) return;
    int beg = row_ptr[node];
    int end = row_ptr[node + 1];
    int deg = end - beg;
    float inv_deg = (deg > 0) ? (1.0f / float(deg)) : 0.0f;

    device float* out_s = dh_s + size_t(node) * size_t(p.ns);
    for (int c = int(tid); c < p.ns; c += int(tg_size)) {
        float acc = 0.0f;
        for (int q = beg; q < end; ++q) {
            int e = in_edges[q];
            acc += msg_s[size_t(e) * size_t(p.ns) + size_t(c)];
        }
        out_s[c] = acc * inv_deg;
    }

    int nv3 = p.nv * 3;
    device float* out_v = dh_v + size_t(node) * size_t(nv3);
    for (int c = int(tid); c < nv3; c += int(tg_size)) {
        float acc = 0.0f;
        for (int q = beg; q < end; ++q) {
            int e = in_edges[q];
            acc += msg_v[size_t(e) * size_t(nv3) + size_t(c)];
        }
        out_v[c] = acc * inv_deg;
    }
}

kernel void esm_if1_rotate_and_cat_gvp_out_kernel(
    device const float* s [[buffer(0)]],
    device const float* v [[buffer(1)]],
    device const float* R [[buffer(2)]],
    device float* out_buf [[buffer(3)]],
    constant GvpCsrAggrParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    int i = int(tg_id);
    if (i >= p.L) return;
    device const float* Ri = R + size_t(i) * 9;
    float e00 = Ri[0], e01 = Ri[1], e02 = Ri[2];
    float e10 = Ri[3], e11 = Ri[4], e12 = Ri[5];
    float e20 = Ri[6], e21 = Ri[7], e22 = Ri[8];

    int out_dim = p.ns + 3 * p.nv;
    device float* dst = out_buf + size_t(i) * size_t(out_dim);
    device const float* sr = s + size_t(i) * size_t(p.ns);
    device const float* vr = v + size_t(i) * size_t(p.nv) * 3;

    for (int c = int(tid); c < p.ns; c += int(tg_size)) {
        dst[c] = sr[c];
    }
    for (int c = int(tid); c < p.nv; c += int(tg_size)) {
        float vx = vr[c * 3 + 0];
        float vy = vr[c * 3 + 1];
        float vz = vr[c * 3 + 2];
        dst[p.ns + c * 3 + 0] = vx * e00 + vy * e01 + vz * e02;
        dst[p.ns + c * 3 + 1] = vx * e10 + vy * e11 + vz * e12;
        dst[p.ns + c * 3 + 2] = vx * e20 + vy * e21 + vz * e22;
    }
}

struct DihedNormParams {
    int32_t L;
    int32_t D;
    float eps;
};

// DihedralFeatures Normalize: unbiased variance (D - 1) and 1 / (sqrt(var + eps) + eps)
kernel void esm_if1_dihedral_normalize_kernel(
    device float* x [[buffer(0)]],
    device const float* gain [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    constant DihedNormParams& p [[buffer(3)]],
    threadgroup float* smem [[threadgroup(0)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    int r = int(tg_id);
    if (r >= p.L) return;
    device float* xr = x + size_t(r) * size_t(p.D);

    float sum = 0.0f;
    for (int c = int(tid); c < p.D; c += int(tg_size)) sum += xr[c];
    smem[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mu = smem[0] / float(p.D);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float vsum = 0.0f;
    for (int c = int(tid); c < p.D; c += int(tg_size)) {
        float d = xr[c] - mu;
        vsum += d * d;
    }
    smem[tid] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float var_unbiased = smem[0] / float(p.D - 1);
    float sigma = sqrt(var_unbiased + p.eps);
    float inv = 1.0f / (sigma + p.eps);
    for (int c = int(tid); c < p.D; c += int(tg_size)) {
        xr[c] = gain[c] * (xr[c] - mu) * inv + bias[c];
    }
}

struct EncTokPosParams {
    int32_t L;
    int32_t D;
    int32_t mask_idx;
    int32_t pad_idx;
};

kernel void esm_if1_add_enc_tokens_and_pos_kernel(
    device float* x [[buffer(0)]],
    device const float* tok_emb [[buffer(1)]],
    constant EncTokPosParams& p [[buffer(2)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    int t = int(tg_id);
    if (t >= p.L) return;
    float scale = sqrt(float(p.D));
    int half_d = p.D / 2;
    float pos = float(t + p.pad_idx + 1);
    float log_10k = log(10000.0f) / float(half_d - 1);
    device float* xr = x + size_t(t) * size_t(p.D);
    device const float* te = tok_emb + size_t(p.mask_idx) * size_t(p.D);
    for (int c = int(tid); c < p.D; c += int(tg_size)) {
        float pe;
        if (c < half_d) {
            float freq = exp(float(c) * (-log_10k));
            pe = sin(pos * freq);
        } else {
            float freq = exp(float(c - half_d) * (-log_10k));
            pe = cos(pos * freq);
        }
        xr[c] += te[c] * scale + pe;
    }
}

struct DecEmbedFullParams {
    int32_t L;
    int32_t D;
    int32_t pad_idx;
};

kernel void esm_if1_decoder_embed_full_kernel(
    device const int32_t* tokens [[buffer(0)]],
    device const float* tok_emb [[buffer(1)]],
    device float* out_buf [[buffer(2)]],
    constant DecEmbedFullParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    int t = int(tg_id);
    if (t >= p.L) return;
    int tok = tokens[t];
    float scale = sqrt(float(p.D));
    int half_d = p.D / 2;
    int pos_i = (tok != p.pad_idx) ? (t + p.pad_idx + 1) : p.pad_idx;
    float pos = float(pos_i);
    float log_10k = log(10000.0f) / float(half_d - 1);
    device float* dst = out_buf + size_t(t) * size_t(p.D);
    device const float* te = tok_emb + size_t(tok) * size_t(p.D);
    for (int c = int(tid); c < p.D; c += int(tg_size)) {
        float pe = 0.0f;
        if (pos_i != p.pad_idx) {
            if (c < half_d) {
                pe = sin(pos * exp(float(c) * (-log_10k)));
            } else {
                pe = cos(pos * exp(float(c - half_d) * (-log_10k)));
            }
        }
        dst[c] = te[c] * scale + pe;
    }
}

struct DecEmbedStepParams {
    int32_t B;
    int32_t step_t;
    int32_t D;
    int32_t pad_idx;
};

kernel void esm_if1_decoder_embed_step_kernel(
    device const int32_t* tokens_step [[buffer(0)]],
    device const float* tok_emb [[buffer(1)]],
    device float* out_buf [[buffer(2)]],
    constant DecEmbedStepParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    int b = int(tg_id);
    if (b >= p.B) return;
    int tok = tokens_step[b];
    float scale = sqrt(float(p.D));
    int half_d = p.D / 2;
    int pos_i = (tok != p.pad_idx) ? (p.step_t + p.pad_idx + 1) : p.pad_idx;
    float pos = float(pos_i);
    float log_10k = log(10000.0f) / float(half_d - 1);
    device float* dst = out_buf + size_t(b) * size_t(p.D);
    device const float* te = tok_emb + size_t(tok) * size_t(p.D);
    for (int c = int(tid); c < p.D; c += int(tg_size)) {
        float pe = 0.0f;
        if (pos_i != p.pad_idx) {
            if (c < half_d) {
                pe = sin(pos * exp(float(c) * (-log_10k)));
            } else {
                pe = cos(pos * exp(float(c - half_d) * (-log_10k)));
            }
        }
        dst[c] = te[c] * scale + pe;
    }
}

struct SplitMergeHeadsParams {
    int32_t L;
    int32_t H;
    int32_t Dh;
    float scale;
};

kernel void esm_if1_split_heads_kernel(
    device const float* in_buf [[buffer(0)]],
    device float* out_buf [[buffer(1)]],
    constant SplitMergeHeadsParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    size_t idx = size_t(gid);
    size_t total = size_t(p.L) * size_t(p.H) * size_t(p.Dh);
    if (idx < total) {
        int d = int(idx % size_t(p.Dh));
        size_t tmp = idx / size_t(p.Dh);
        int h = int(tmp % size_t(p.H));
        int t = int(tmp / size_t(p.H));
        out_buf[(size_t(h) * size_t(p.L) + size_t(t)) * size_t(p.Dh) + size_t(d)] = in_buf[idx] * p.scale;
    }
}

kernel void esm_if1_merge_heads_kernel(
    device const float* in_buf [[buffer(0)]],
    device float* out_buf [[buffer(1)]],
    constant SplitMergeHeadsParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    size_t idx = size_t(gid);
    size_t total = size_t(p.L) * size_t(p.H) * size_t(p.Dh);
    if (idx < total) {
        int d = int(idx % size_t(p.Dh));
        size_t tmp = idx / size_t(p.Dh);
        int h = int(tmp % size_t(p.H));
        int t = int(tmp / size_t(p.H));
        out_buf[(size_t(t) * size_t(p.H) + size_t(h)) * size_t(p.Dh) + size_t(d)] =
            in_buf[(size_t(h) * size_t(p.L) + size_t(t)) * size_t(p.Dh) + size_t(d)];
    }
}

struct AttnSoftmaxParams {
    int32_t H;
    int32_t Tq;
    int32_t Tk;
    int32_t causal;
};

kernel void esm_if1_attn_softmax_kernel(
    device float* scores [[buffer(0)]],
    constant AttnSoftmaxParams& p [[buffer(1)]],
    threadgroup float* smem [[threadgroup(0)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    int row = int(tg_id);
    int total_rows = p.H * p.Tq;
    if (row >= total_rows) return;
    int tq = row % p.Tq;
    device float* s = scores + size_t(row) * size_t(p.Tk);
    int max_k = (p.causal != 0) ? (tq + 1) : p.Tk;
    if (max_k > p.Tk) max_k = p.Tk;

    float lmax = -1e30f;
    for (int k = int(tid); k < max_k; k += int(tg_size)) {
        float v = s[k];
        if (v > lmax) lmax = v;
    }
    smem[tid] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = tg_size >> 1; st > 0; st >>= 1) {
        if (tid < st) {
            if (smem[tid + st] > smem[tid]) smem[tid] = smem[tid + st];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mx = smem[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float lsum = 0.0f;
    for (int k = int(tid); k < p.Tk; k += int(tg_size)) {
        if (k < max_k) {
            float e = exp(s[k] - mx);
            s[k] = e;
            lsum += e;
        } else {
            s[k] = 0.0f;
        }
    }
    smem[tid] = lsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = tg_size >> 1; st > 0; st >>= 1) {
        if (tid < st) smem[tid] += smem[tid + st];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = 1.0f / smem[0];
    for (int k = int(tid); k < p.Tk; k += int(tg_size)) {
        s[k] *= inv;
    }
}

struct WriteKvCacheParams {
    int32_t B;
    int32_t H;
    int32_t max_T;
    int32_t Dh;
    int32_t step_t;
};

kernel void esm_if1_write_kv_cache_kernel(
    device const float* k_step [[buffer(0)]],
    device const float* v_step [[buffer(1)]],
    device float* k_cache [[buffer(2)]],
    device float* v_cache [[buffer(3)]],
    constant WriteKvCacheParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    size_t idx = size_t(gid);
    size_t total = size_t(p.B) * size_t(p.H) * size_t(p.Dh);
    if (idx < total) {
        int d = int(idx % size_t(p.Dh));
        size_t tmp = idx / size_t(p.Dh);
        int h = int(tmp % size_t(p.H));
        int b = int(tmp / size_t(p.H));
        size_t dst = ((size_t(b) * size_t(p.H) + size_t(h)) * size_t(p.max_T) + size_t(p.step_t)) * size_t(p.Dh) + size_t(d);
        k_cache[dst] = k_step[idx];
        v_cache[dst] = v_step[idx];
    }
}

struct IncAttnParams {
    int32_t B;
    int32_t H;
    int32_t Dh;
    int32_t kv_len;
    int32_t kv_stride_t;
    int32_t broadcast_kv_batch;
    float scale;
};

kernel void esm_if1_incremental_attn_kernel(
    device const float* q_step [[buffer(0)]],
    device const float* k_buf [[buffer(1)]],
    device const float* v_buf [[buffer(2)]],
    device float* out_step [[buffer(3)]],
    constant IncAttnParams& p [[buffer(4)]],
    threadgroup float* smem [[threadgroup(0)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    int bh = int(tg_id);
    if (bh >= p.B * p.H) return;
    int h = bh % p.H;

    device const float* q = q_step + size_t(bh) * size_t(p.Dh);
    size_t kv_idx = (p.broadcast_kv_batch != 0) ? size_t(h) : size_t(bh);
    device const float* k_base = k_buf + kv_idx * size_t(p.kv_stride_t) * size_t(p.Dh);
    device const float* v_base = v_buf + kv_idx * size_t(p.kv_stride_t) * size_t(p.Dh);

    threadgroup float* scores = smem;
    threadgroup float* red = smem + p.kv_len;

    // Pass 1: Q . K[t]
    float lmax = -1e30f;
    for (int t = int(tid); t < p.kv_len; t += int(tg_size)) {
        device const float* kt = k_base + size_t(t) * size_t(p.Dh);
        float dot_v = 0.0f;
        for (int d = 0; d < p.Dh; ++d) dot_v += q[d] * kt[d];
        dot_v *= p.scale;
        scores[t] = dot_v;
        if (dot_v > lmax) lmax = dot_v;
    }
    red[tid] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s && red[tid + s] > red[tid]) {
            red[tid] = red[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mx = red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2: exp and sum
    float lsum = 0.0f;
    for (int t = int(tid); t < p.kv_len; t += int(tg_size)) {
        float e = exp(scores[t] - mx);
        scores[t] = e;
        lsum += e;
    }
    red[tid] = lsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_sum = 1.0f / red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 3: weighted sum of V
    device float* out_v = out_step + size_t(bh) * size_t(p.Dh);
    for (int d = int(tid); d < p.Dh; d += int(tg_size)) {
        float acc = 0.0f;
        for (int t = 0; t < p.kv_len; ++t) {
            acc += (scores[t] * inv_sum) * v_base[size_t(t) * size_t(p.Dh) + size_t(d)];
        }
        out_v[d] = acc;
    }
}
