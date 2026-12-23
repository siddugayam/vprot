#include "pxdesign_engine.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace vprot {
namespace pxdesign {

namespace {

// ============================================================================
// Internal Helper Kernels (Zero atomicAdd, Deterministic)
// ============================================================================

__global__ void px_add_bcast_batch_f32_kernel(
    const float* __restrict__ base, // [N_rows, D]
    float* __restrict__ inout,      // [B_samp, N_rows, D]
    int B_samp, int N_rows, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(N_rows) * D;
    size_t total = static_cast<size_t>(B_samp) * stride;
    if (idx < total) {
        inout[idx] += base[idx % stride];
    }
}

__global__ void px_concat_emb_inputs_kernel(
    const float* __restrict__ a_emb,     // [N, 384]
    const float* __restrict__ restype,   // [N, 36]
    const float* __restrict__ plddt,     // [N]
    const float* __restrict__ hotspot,   // [N]
    const float* __restrict__ add_feat1, // [N, 4]
    const float* __restrict__ add_feat2, // [N, 4]
    float* __restrict__ out,             // [N, 430]
    int N) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    constexpr int D = 430;
    size_t total = static_cast<size_t>(N) * D;
    if (idx >= total) return;
    int c = static_cast<int>(idx % D);
    int r = static_cast<int>(idx / D);
    float v = 0.0f;
    if (c < 384) v = a_emb[static_cast<size_t>(r) * 384 + c];
    else if (c < 420) v = restype[static_cast<size_t>(r) * 36 + (c - 384)];
    else if (c == 420) v = plddt[r];
    else if (c == 421) v = hotspot[r];
    else if (c < 426) v = add_feat1[static_cast<size_t>(r) * 4 + (c - 422)];
    else v = add_feat2[static_cast<size_t>(r) * 4 + (c - 426)];
    out[idx] = v;
}

__global__ void px_concat_atom_f_kernel(
    const float* __restrict__ ref_mask,            // [N_atom]
    const float* __restrict__ ref_element,         // [N_atom, 128]
    const float* __restrict__ ref_atom_name_chars, // [N_atom, 256]
    float* __restrict__ out,                       // [N_atom, 385]
    int N_atom) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    constexpr int D = 385;
    size_t total = static_cast<size_t>(N_atom) * D;
    if (idx >= total) return;
    int c = static_cast<int>(idx % D);
    int r = static_cast<int>(idx / D);
    float v = 0.0f;
    if (c == 0) v = ref_mask[r];
    else if (c < 129) v = ref_element[static_cast<size_t>(r) * 128 + (c - 1)];
    else v = ref_atom_name_chars[static_cast<size_t>(r) * 256 + (c - 129)];
    out[idx] = v;
}

// ============================================================================
// GPU Philox4x32-10 RNG & EDM Sampler Kernels
// ============================================================================

__device__ __forceinline__ uint4 philox4x32_10(uint4 ctr, uint2 key) {
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = static_cast<uint64_t>(kM0) * ctr.x;
        uint64_t p1 = static_cast<uint64_t>(kM1) * ctr.z;
        uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        uint32_t lo0 = static_cast<uint32_t>(p0);
        uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(p1);
        ctr = make_uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
        key.x += kW0;
        key.y += kW1;
    }
    return ctr;
}

__device__ __forceinline__ float2 box_muller(uint32_t u0, uint32_t u1) {
    constexpr float kScale = 2.3283064365386963e-10f; // 2^-32
    constexpr float kTwoPi = 6.28318530717958647692f;
    float a = (static_cast<float>(u0) + 0.5f) * kScale;
    float b = (static_cast<float>(u1) + 0.5f) * kScale;
    float r = sqrtf(-2.0f * logf(fmaxf(a, 1e-38f)));
    float s, c;
    __sincosf(kTwoPi * b, &s, &c);
    return make_float2(r * c, r * s);
}

__global__ void px_init_noise_kernel(float* __restrict__ x_cur,
                                     size_t total,
                                     float sigma0,
                                     uint64_t seed,
                                     uint32_t stream_id) {
    size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t base = idx4 * 4;
    if (base >= total) return;
    uint2 key = make_uint2(static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
    uint4 ctr = make_uint4(static_cast<uint32_t>(idx4), static_cast<uint32_t>(idx4 >> 32), stream_id, 0x1111u);
    uint4 rnd = philox4x32_10(ctr, key);
    float2 g0 = box_muller(rnd.x, rnd.y);
    float2 g1 = box_muller(rnd.z, rnd.w);
    if (base + 0 < total) x_cur[base + 0] = sigma0 * g0.x;
    if (base + 1 < total) x_cur[base + 1] = sigma0 * g0.y;
    if (base + 2 < total) x_cur[base + 2] = sigma0 * g1.x;
    if (base + 3 < total) x_cur[base + 3] = sigma0 * g1.y;
}

__global__ void px_add_noise_step_kernel(const float* __restrict__ x_cur,
                                         float* __restrict__ x_noisy,
                                         size_t total,
                                         float noise_scale,
                                         uint64_t seed,
                                         uint32_t step_id) {
    size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t base = idx4 * 4;
    if (base >= total) return;
    uint2 key = make_uint2(static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
    uint4 ctr = make_uint4(static_cast<uint32_t>(idx4), static_cast<uint32_t>(idx4 >> 32), step_id, 0x2222u);
    uint4 rnd = philox4x32_10(ctr, key);
    float2 g0 = box_muller(rnd.x, rnd.y);
    float2 g1 = box_muller(rnd.z, rnd.w);
    if (base + 0 < total) x_noisy[base + 0] = x_cur[base + 0] + noise_scale * g0.x;
    if (base + 1 < total) x_noisy[base + 1] = x_cur[base + 1] + noise_scale * g0.y;
    if (base + 2 < total) x_noisy[base + 2] = x_cur[base + 2] + noise_scale * g1.x;
    if (base + 3 < total) x_noisy[base + 3] = x_cur[base + 3] + noise_scale * g1.y;
}

// Per-sample centre_random_augmentation: 1 block per sample (256 threads)
// Exact AF3 / Protenix Alg 19: center mean to 0, apply uniform random SO(3) rotation, add N(0, I_3) shift
__global__ void px_centre_random_aug_kernel(float* __restrict__ x,
                                            int B_samp, int N_atom,
                                            uint64_t seed, uint32_t step_id) {
    int b = blockIdx.x;
    if (b >= B_samp) return;
    float* xb = x + static_cast<size_t>(b) * N_atom * 3;

    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
    for (int a = threadIdx.x; a < N_atom; a += blockDim.x) {
        sx += xb[a * 3 + 0];
        sy += xb[a * 3 + 1];
        sz += xb[a * 3 + 2];
    }
    __shared__ float smx[32], smy[32], smz[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        sx += __shfl_down_sync(0xffffffff, sx, off);
        sy += __shfl_down_sync(0xffffffff, sy, off);
        sz += __shfl_down_sync(0xffffffff, sz, off);
    }
    if (lane == 0) {
        smx[wid] = sx;
        smy[wid] = sy;
        smz[wid] = sz;
    }
    __syncthreads();
    __shared__ float s_mean[3];
    __shared__ float s_R[9];
    __shared__ float s_t[3];
    if (threadIdx.x == 0) {
        float mx = 0.0f, my = 0.0f, mz = 0.0f;
        for (int w = 0; w < nwarps; ++w) {
            mx += smx[w];
            my += smy[w];
            mz += smz[w];
        }
        float inv = 1.0f / static_cast<float>(N_atom);
        s_mean[0] = mx * inv;
        s_mean[1] = my * inv;
        s_mean[2] = mz * inv;

        // Uniform random SO(3) via Shoemake quaternion + Gaussian translation
        uint2 key = make_uint2(static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
        uint4 r0 = philox4x32_10(make_uint4(static_cast<uint32_t>(b), step_id, 0u, 0x3333u), key);
        uint4 r1 = philox4x32_10(make_uint4(static_cast<uint32_t>(b), step_id, 1u, 0x3333u), key);
        constexpr float kU = 2.3283064365386963e-10f;
        constexpr float kTwoPi = 6.28318530717958647692f;
        float u1 = (static_cast<float>(r0.x) + 0.5f) * kU;
        float u2 = (static_cast<float>(r0.y) + 0.5f) * kU * kTwoPi;
        float u3 = (static_cast<float>(r0.z) + 0.5f) * kU * kTwoPi;
        float sq1 = sqrtf(fmaxf(1.0f - u1, 0.0f));
        float sq2 = sqrtf(fmaxf(u1, 0.0f));
        float qw = sq1 * sinf(u2);
        float qx = sq1 * cosf(u2);
        float qy = sq2 * sinf(u3);
        float qz = sq2 * cosf(u3);
        s_R[0] = 1.0f - 2.0f * (qy * qy + qz * qz);
        s_R[1] = 2.0f * (qx * qy - qz * qw);
        s_R[2] = 2.0f * (qx * qz + qy * qw);
        s_R[3] = 2.0f * (qx * qy + qz * qw);
        s_R[4] = 1.0f - 2.0f * (qx * qx + qz * qz);
        s_R[5] = 2.0f * (qy * qz - qx * qw);
        s_R[6] = 2.0f * (qx * qz - qy * qw);
        s_R[7] = 2.0f * (qy * qz + qx * qw);
        s_R[8] = 1.0f - 2.0f * (qx * qx + qy * qy);

        float2 t01 = box_muller(r1.x, r1.y);
        float2 t23 = box_muller(r1.z, r1.w);
        s_t[0] = t01.x;
        s_t[1] = t01.y;
        s_t[2] = t23.x;
    }
    __syncthreads();

    float mx = s_mean[0], my = s_mean[1], mz = s_mean[2];
    float r00 = s_R[0], r01 = s_R[1], r02 = s_R[2];
    float r10 = s_R[3], r11 = s_R[4], r12 = s_R[5];
    float r20 = s_R[6], r21 = s_R[7], r22 = s_R[8];
    float tx = s_t[0], ty = s_t[1], tz = s_t[2];
    for (int a = threadIdx.x; a < N_atom; a += blockDim.x) {
        float px = xb[a * 3 + 0] - mx;
        float py = xb[a * 3 + 1] - my;
        float pz = xb[a * 3 + 2] - mz;
        xb[a * 3 + 0] = r00 * px + r01 * py + r02 * pz + tx;
        xb[a * 3 + 1] = r10 * px + r11 * py + r12 * pz + ty;
        xb[a * 3 + 2] = r20 * px + r21 * py + r22 * pz + tz;
    }
}

__global__ void px_edm_euler_step_kernel(const float* __restrict__ x_noisy,
                                         const float* __restrict__ x_denoised,
                                         float* __restrict__ x_cur,
                                         size_t total,
                                         float coeff) {
    // coeff = eta * (c_tau - t_hat) / t_hat
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        float xn = x_noisy[idx];
        x_cur[idx] = xn + coeff * (xn - x_denoised[idx]);
    }
}

inline float eval_eta_schedule(const PxDesignSamplerParams& p, int step_t, int T) {
    float frac = static_cast<float>(step_t) / static_cast<float>(std::max(1, T));
    if (p.eta_type == "const") return p.eta_max;
    if (p.eta_type == "linear") return p.eta_min + (p.eta_max - p.eta_min) * frac;
    if (p.eta_type == "poly") return p.eta_min + (p.eta_max - p.eta_min) * (frac * frac);
    if (p.eta_type == "cos") {
        constexpr float kPi = 3.14159265358979323846f;
        return p.eta_min + 0.5f * (p.eta_max - p.eta_min) * (1.0f - std::cos(kPi * frac));
    }
    if (p.eta_type == "piecewise") return (frac < 0.5f) ? p.eta_min : p.eta_max;
    if (p.eta_type == "piecewise_70") return (frac < 0.70f) ? p.eta_min : p.eta_max;
    // Default PXDesign schedule: piecewise_65
    return (frac < 0.65f) ? p.eta_min : p.eta_max;
}

}  // namespace

// ============================================================================
// PxDesignEngine Lifecycle
// ============================================================================

PxDesignEngine::PxDesignEngine() {
    CUDA_CHECK(cudaStreamCreate(&stream_));
    CUBLAS_CHECK(cublasCreate(&cublas_));
    CUBLAS_CHECK(cublasSetStream(cublas_, stream_));
    CUBLAS_CHECK(cublasSetMathMode(cublas_, CUBLAS_PEDANTIC_MATH));
}

PxDesignEngine::~PxDesignEngine() {
    graph_pool_.clear();
    if (d_x_noisy_) cudaFree(d_x_noisy_);
    if (d_x_denoised_) cudaFree(d_x_denoised_);
    if (d_x_cur_) cudaFree(d_x_cur_);
    if (d_t_hat_) cudaFree(d_t_hat_);
    if (cublas_) cublasDestroy(cublas_);
    if (stream_) cudaStreamDestroy(stream_);
}

void PxDesignEngine::load_weights(const std::string& cudw_path,
                                  const PxDesignConfig& cfg,
                                  bool fast_mode) {
    graph_pool_.clear();
    cond_ready_ = false;
    cfg_ = cfg;
    slab_.load(cudw_path, stream_);
    w_ = bind_pxdesign_weights(slab_, cfg_);
    fast_caches_ready_ = false;
    set_fast_mode(fast_mode);
    // Initialize VMM upfront so serve ready banner reports vmm_active=true immediately
    scratch_arena_.reserve(2ULL << 20);
}

void PxDesignEngine::set_fast_mode(bool fast_mode) {
    fast_mode_ = fast_mode;
    if (fast_mode_) {
        if (!fast_caches_ready_ && slab_.num_tensors() > 0) {
            build_pxdesign_fast_caches(slab_, w_, cfg_, bf16_shadow_, attn_cache_, stream_);
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            fast_caches_ready_ = true;
        }
        CUBLAS_CHECK(cublasSetMathMode(cublas_, CUBLAS_DEFAULT_MATH));
    } else {
        CUBLAS_CHECK(cublasSetMathMode(cublas_, CUBLAS_PEDANTIC_MATH));
    }
}

void PxDesignEngine::ensure_io_buffers(int B_samp, int N_atom) {
    size_t need = static_cast<size_t>(B_samp) * N_atom * 3;
    if (!d_t_hat_) {
        CUDA_CHECK(cudaMalloc(&d_t_hat_, sizeof(float)));
        ++io_epoch_;
    }
    if (need > io_cap_elems_) {
        graph_pool_.clear();
        if (d_x_noisy_) cudaFree(d_x_noisy_);
        if (d_x_denoised_) cudaFree(d_x_denoised_);
        if (d_x_cur_) cudaFree(d_x_cur_);
        CUDA_CHECK(cudaMalloc(&d_x_noisy_, need * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_x_denoised_, need * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_x_cur_, need * sizeof(float)));
        io_cap_elems_ = need;
        ++io_epoch_;
    }
    // Pre-reserve scratch_arena_ for (B_samp, cur_n_atom_, cur_n_token_) before any graph capture
    const size_t n_tok = static_cast<size_t>(std::max(1, cur_n_token_));
    const size_t n_at = static_cast<size_t>(std::max(1, N_atom));
    const size_t k_win = static_cast<size_t>(std::max(1, (N_atom + cfg_.n_queries - 1) / cfg_.n_queries));
    const size_t bs = static_cast<size_t>(std::max(1, B_samp));
    size_t atom_peak = bs * (k_win * 128ULL * static_cast<size_t>(cfg_.c_atom) * 20ULL +
                             k_win * 32ULL * 128ULL * 4ULL * 12ULL +
                             n_at * static_cast<size_t>(cfg_.c_token_diff) * 8ULL);
    size_t tok_peak = bs * (n_tok * static_cast<size_t>(cfg_.c_token_diff) * 48ULL +
                            n_tok * n_tok * static_cast<size_t>(cfg_.diff_tok_heads) * 8ULL);
    size_t step_scratch_need = std::max(atom_peak, tok_peak) + (64ULL << 20);
    if (scratch_arena_.capacity() < step_scratch_need) {
        scratch_arena_.reset();
        scratch_arena_.reserve(step_scratch_need);
    }
}

void PxDesignEngine::precompute_atom_block_cond(const PxDiffBlockWeights& blk,
                                                const float* d_c_l,
                                                int N_atom,
                                                PxPrecomputedAtomBlockCond& out) {
    const int c_a = cfg_.c_atom;
    const size_t n_el = static_cast<size_t>(N_atom) * c_a;
    float* a_sc = cond_arena_.alloc<float>(n_el);
    float* a_bi = cond_arena_.alloc<float>(n_el);
    float* kv_sc = cond_arena_.alloc<float>(n_el);
    float* kv_bi = cond_arena_.alloc<float>(n_el);
    float* attn_g = cond_arena_.alloc<float>(n_el);
    float* tr_sc = cond_arena_.alloc<float>(n_el);
    float* tr_bi = cond_arena_.alloc<float>(n_el);
    float* tr_g = cond_arena_.alloc<float>(n_el);

    ArenaScope sc(scratch_arena_);
    float* s_norm = scratch_arena_.alloc<float>(n_el);

    // layernorm_a
    bg::launch_layernorm_f32(d_c_l, blk.ln_a.ln_s_w, nullptr, s_norm, N_atom, c_a, stream_, kPxLnEps);
    bg::linear_f32(cublas_, stream_, s_norm, blk.ln_a.lin_s_w, blk.ln_a.lin_s_b, a_sc, N_atom, c_a, c_a);
    bg::linear_f32(cublas_, stream_, s_norm, blk.ln_a.lin_nb_s_w, nullptr, a_bi, N_atom, c_a, c_a);

    // layernorm_kv
    bg::launch_layernorm_f32(d_c_l, blk.ln_kv.ln_s_w, nullptr, s_norm, N_atom, c_a, stream_, kPxLnEps);
    bg::linear_f32(cublas_, stream_, s_norm, blk.ln_kv.lin_s_w, blk.ln_kv.lin_s_b, kv_sc, N_atom, c_a, c_a);
    bg::linear_f32(cublas_, stream_, s_norm, blk.ln_kv.lin_nb_s_w, nullptr, kv_bi, N_atom, c_a, c_a);

    // attention output gate
    bg::linear_f32(cublas_, stream_, d_c_l, blk.a_last_w, blk.a_last_b, attn_g, N_atom, c_a, c_a);

    // conditioned transition adaln + output gate
    bg::launch_layernorm_f32(d_c_l, blk.trans.adaln.ln_s_w, nullptr, s_norm, N_atom, c_a, stream_, kPxLnEps);
    bg::linear_f32(cublas_, stream_, s_norm, blk.trans.adaln.lin_s_w, blk.trans.adaln.lin_s_b, tr_sc, N_atom, c_a, c_a);
    bg::linear_f32(cublas_, stream_, s_norm, blk.trans.adaln.lin_nb_s_w, nullptr, tr_bi, N_atom, c_a, c_a);
    bg::linear_f32(cublas_, stream_, d_c_l, blk.trans.s_w, blk.trans.s_b, tr_g, N_atom, c_a, c_a);

    out.a_scale = a_sc;
    out.a_bias = a_bi;
    out.kv_scale = kv_sc;
    out.kv_bias = kv_bi;
    out.attn_gate = attn_g;
    out.tr_scale = tr_sc;
    out.tr_bias = tr_bi;
    out.tr_gate = tr_g;
}

// ============================================================================
// Step-Invariant Conditioning (Runs Once per Target/Binder Design)
// Always executes in strict IEEE FP32 so both --exact and --fast share clean
// conditioning with negligible (<3 ms) one-time cost.
// ============================================================================

void PxDesignEngine::prepare_condition(const PxDesignHostInputs& in, PxDesignDebugDump* dbg) {
    if (in.N_atom <= 0 || in.N_token <= 0) {
        throw std::runtime_error("PxDesignEngine::prepare_condition: invalid N_atom or N_token");
    }
    const int N_atom = in.N_atom;
    const int N_token = in.N_token;
    const int K_win = (N_atom + cfg_.n_queries - 1) / cfg_.n_queries;
    const int N_pad8 = ((N_token + 7) / 8) * 8;
    const size_t NN = static_cast<size_t>(N_token) * N_token;
    const size_t n_pairs = static_cast<size_t>(K_win) * 32 * 128;

    // Temporarily force pedantic FP32 math for exact conditioning
    CUBLAS_CHECK(cublasSetMathMode(cublas_, CUBLAS_PEDANTIC_MATH));

    cur_n_atom_ = N_atom;
    cur_n_token_ = N_token;
    cur_k_win_ = K_win;
    cur_n_pad8_ = N_pad8;
    cond_arena_.reset();
    scratch_arena_.reset();

    // Reserve VMM physical pages up front (initializes VMM and prevents DeviceArena overflow)
    const size_t cond_bytes =
        (static_cast<size_t>(N_atom) * (2ULL + 128ULL + 64ULL * 128ULL) +
         static_cast<size_t>(N_token) * (1ULL + 384ULL) +
         NN * (128ULL + 16ULL * 16ULL) +
         n_pairs * (16ULL + 8ULL * 4ULL) +
         static_cast<size_t>(K_win) * 128ULL) * sizeof(float) +
        static_cast<size_t>(cfg_.diff_tok_blocks) * cfg_.diff_tok_heads * N_token * N_pad8 * sizeof(__half) +
        (16ULL << 20);
    const size_t cond_scratch_bytes =
        (static_cast<size_t>(N_atom) * (1280ULL + 768ULL) +
         NN * 1400ULL +
         n_pairs * 80ULL +
         static_cast<size_t>(K_win) * 128ULL * 128ULL * 8ULL) * sizeof(float) +
        (48ULL << 20);
    cond_arena_.reserve(cond_bytes);
    scratch_arena_.reserve(cond_scratch_bytes);

    // Build deterministic CSR token->atom list on CPU (zero atomicAdd mean pooling!)
    std::vector<std::vector<int32_t>> tok_lists(static_cast<size_t>(N_token));
    for (int a = 0; a < N_atom; ++a) {
        int t = in.atom_to_token_idx[a];
        if (t >= 0 && t < N_token) tok_lists[t].push_back(a);
    }
    std::vector<int32_t> h_tok_off(static_cast<size_t>(N_token) + 1, 0);
    std::vector<int32_t> h_tok_idx;
    h_tok_idx.reserve(static_cast<size_t>(N_atom));
    for (int t = 0; t < N_token; ++t) {
        h_tok_off[t] = static_cast<int32_t>(h_tok_idx.size());
        for (int32_t a : tok_lists[t]) h_tok_idx.push_back(a);
    }
    h_tok_off[N_token] = static_cast<int32_t>(h_tok_idx.size());

    // Persistent conditioning allocations (in deterministic order so identical shapes reuse VA addresses!)
    d_atom_to_tok_ = cond_arena_.alloc<int32_t>(static_cast<size_t>(N_atom));
    d_tok_off_ = cond_arena_.alloc<int32_t>(static_cast<size_t>(N_token) + 1);
    d_tok_idx_ = cond_arena_.alloc<int32_t>(static_cast<size_t>(N_atom));
    d_s_base_ = cond_arena_.alloc<float>(static_cast<size_t>(N_token) * cfg_.c_s);
    d_pair_z_ = cond_arena_.alloc<float>(NN * cfg_.c_z);
    d_c_l_ = cond_arena_.alloc<float>(static_cast<size_t>(N_atom) * cfg_.c_atom);
    d_p_lm_ = cond_arena_.alloc<float>(n_pairs * cfg_.c_atompair);
    d_mask_k_ = cond_arena_.alloc<float>(static_cast<size_t>(K_win) * 128);

    d_enc_bias_.resize(static_cast<size_t>(cfg_.diff_atom_enc_blocks));
    d_dec_bias_.resize(static_cast<size_t>(cfg_.diff_atom_dec_blocks));
    enc_pre_.resize(static_cast<size_t>(cfg_.diff_atom_enc_blocks));
    dec_pre_.resize(static_cast<size_t>(cfg_.diff_atom_dec_blocks));
    for (int b = 0; b < cfg_.diff_atom_enc_blocks; ++b) {
        d_enc_bias_[b] = cond_arena_.alloc<float>(n_pairs * cfg_.diff_atom_enc_heads);
    }
    for (int b = 0; b < cfg_.diff_atom_dec_blocks; ++b) {
        d_dec_bias_[b] = cond_arena_.alloc<float>(n_pairs * cfg_.diff_atom_dec_heads);
    }
    d_tok_bias_f32_.resize(static_cast<size_t>(cfg_.diff_tok_blocks));
    d_tok_bias_h16_.resize(static_cast<size_t>(cfg_.diff_tok_blocks));
    for (int l = 0; l < cfg_.diff_tok_blocks; ++l) {
        d_tok_bias_f32_[l] = cond_arena_.alloc<float>(NN * cfg_.diff_tok_heads);
        d_tok_bias_h16_[l] = cond_arena_.alloc<__half>(
            static_cast<size_t>(cfg_.diff_tok_heads) * N_token * N_pad8);
    }

    CUDA_CHECK(cudaMemcpyAsync(d_atom_to_tok_, in.atom_to_token_idx.data(),
                               static_cast<size_t>(N_atom) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_tok_off_, h_tok_off.data(),
                               h_tok_off.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_tok_idx_, h_tok_idx.data(),
                               h_tok_idx.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_));

    // Transient input uploads in scratch_arena_
    ArenaScope sc(scratch_arena_);
    float* d_ref_pos = scratch_arena_.alloc<float>(static_cast<size_t>(N_atom) * 3);
    float* d_ref_charge = scratch_arena_.alloc<float>(static_cast<size_t>(N_atom));
    float* d_ref_mask = scratch_arena_.alloc<float>(static_cast<size_t>(N_atom));
    float* d_ref_elem = scratch_arena_.alloc<float>(static_cast<size_t>(N_atom) * 128);
    float* d_ref_chars = scratch_arena_.alloc<float>(static_cast<size_t>(N_atom) * 256);
    int32_t* d_ref_uid = scratch_arena_.alloc<int32_t>(static_cast<size_t>(N_atom));

    float* d_restype = scratch_arena_.alloc<float>(static_cast<size_t>(N_token) * 36);
    float* d_plddt = scratch_arena_.alloc<float>(static_cast<size_t>(N_token));
    float* d_hotspot = scratch_arena_.alloc<float>(static_cast<size_t>(N_token));
    float* d_add1 = scratch_arena_.alloc<float>(static_cast<size_t>(N_token) * 4);
    float* d_add2 = scratch_arena_.alloc<float>(static_cast<size_t>(N_token) * 4);
    int32_t* d_asym = scratch_arena_.alloc<int32_t>(static_cast<size_t>(N_token));
    int32_t* d_residx = scratch_arena_.alloc<int32_t>(static_cast<size_t>(N_token));
    int32_t* d_ent = scratch_arena_.alloc<int32_t>(static_cast<size_t>(N_token));
    int32_t* d_sym = scratch_arena_.alloc<int32_t>(static_cast<size_t>(N_token));
    int32_t* d_tokidx = scratch_arena_.alloc<int32_t>(static_cast<size_t>(N_token));
    int32_t* d_ctempl = scratch_arena_.alloc<int32_t>(NN);
    int32_t* d_cmask = scratch_arena_.alloc<int32_t>(NN);

    auto h2d = [&](void* dst, const void* src, size_t nbytes) {
        CUDA_CHECK(cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyHostToDevice, stream_));
    };
    h2d(d_ref_pos, in.ref_pos.data(), static_cast<size_t>(N_atom) * 3 * sizeof(float));
    h2d(d_ref_charge, in.ref_charge.data(), static_cast<size_t>(N_atom) * sizeof(float));
    h2d(d_ref_mask, in.ref_mask.data(), static_cast<size_t>(N_atom) * sizeof(float));
    h2d(d_ref_elem, in.ref_element.data(), static_cast<size_t>(N_atom) * 128 * sizeof(float));
    h2d(d_ref_chars, in.ref_atom_name_chars.data(), static_cast<size_t>(N_atom) * 256 * sizeof(float));
    h2d(d_ref_uid, in.ref_space_uid.data(), static_cast<size_t>(N_atom) * sizeof(int32_t));

    h2d(d_restype, in.restype.data(), static_cast<size_t>(N_token) * 36 * sizeof(float));
    h2d(d_plddt, in.plddt.data(), static_cast<size_t>(N_token) * sizeof(float));
    h2d(d_hotspot, in.hotspot.data(), static_cast<size_t>(N_token) * sizeof(float));
    h2d(d_add1, in.add_feat1.data(), static_cast<size_t>(N_token) * 4 * sizeof(float));
    h2d(d_add2, in.add_feat2.data(), static_cast<size_t>(N_token) * 4 * sizeof(float));
    h2d(d_asym, in.asym_id.data(), static_cast<size_t>(N_token) * sizeof(int32_t));
    h2d(d_residx, in.residue_index.data(), static_cast<size_t>(N_token) * sizeof(int32_t));
    h2d(d_ent, in.entity_id.data(), static_cast<size_t>(N_token) * sizeof(int32_t));
    h2d(d_sym, in.sym_id.data(), static_cast<size_t>(N_token) * sizeof(int32_t));
    h2d(d_tokidx, in.token_index.data(), static_cast<size_t>(N_token) * sizeof(int32_t));
    h2d(d_ctempl, in.conditional_templ.data(), NN * sizeof(int32_t));
    h2d(d_cmask, in.conditional_templ_mask.data(), NN * sizeof(int32_t));

    // Shared atom input features: arcsinh(ref_charge) and cat([ref_mask, ref_element, ref_atom_name_chars])
    float* d_asinh_charge = scratch_arena_.alloc<float>(static_cast<size_t>(N_atom));
    float* d_atom_f = scratch_arena_.alloc<float>(static_cast<size_t>(N_atom) * 385);
    arcsinh_f32_kernel<<<(N_atom + 255) / 256, 256, 0, stream_>>>(d_ref_charge, d_asinh_charge, N_atom);
    {
        size_t tot = static_cast<size_t>(N_atom) * 385;
        px_concat_atom_f_kernel<<<(tot + 255) / 256, 256, 0, stream_>>>(
            d_ref_mask, d_ref_elem, d_ref_chars, d_atom_f, N_atom);
    }

    // ------------------------------------------------------------------------
    // 1. DesignConditionEmbedder -> s_inputs [N_token, 449], z_trunk [N, N, 128]
    // ------------------------------------------------------------------------
    float* d_s_inputs = scratch_arena_.alloc<float>(static_cast<size_t>(N_token) * cfg_.c_s_inputs);
    float* d_z_trunk = scratch_arena_.alloc<float>(NN * cfg_.c_z);

    // 1a. ConditionTemplateEmbedder
    {
        size_t tot = NN * cfg_.c_z;
        px_embed_cond_templ_kernel<<<(tot + 255) / 256, 256, 0, stream_>>>(
            d_ctempl, d_cmask, w_.cond_templ_emb, d_z_trunk, static_cast<int>(NN), cfg_.c_z);
    }

    // 1b. InputFeatureEmbedderDesign: 3-block AtomAttentionEncoder(has_coords=false, c_token=384)
    {
        ArenaScope se(scratch_arena_);
        const auto& ew = w_.emb_atom_enc;
        float* c_emb = scratch_arena_.alloc<float>(static_cast<size_t>(N_atom) * cfg_.c_atom);
        bg::linear_f32(cublas_, stream_, d_ref_pos, ew.ref_pos_w, nullptr, c_emb, N_atom, cfg_.c_atom, 3, 0.0f);
        bg::linear_f32(cublas_, stream_, d_asinh_charge, ew.ref_charge_w, nullptr, c_emb, N_atom, cfg_.c_atom, 1, 1.0f);
        bg::linear_f32(cublas_, stream_, d_atom_f, ew.f_w, nullptr, c_emb, N_atom, cfg_.c_atom, 385, 1.0f);
        {
            size_t tot = static_cast<size_t>(N_atom) * cfg_.c_atom;
            mul_row_mask_f32_kernel<<<(tot + 255) / 256, 256, 0, stream_>>>(c_emb, d_ref_mask, N_atom, cfg_.c_atom);
        }

        float* c_relu = scratch_arena_.alloc<float>(static_cast<size_t>(N_atom) * cfg_.c_atom);
        float* cl_p = scratch_arena_.alloc<float>(static_cast<size_t>(N_atom) * cfg_.c_atompair);
        float* cm_p = scratch_arena_.alloc<float>(static_cast<size_t>(N_atom) * cfg_.c_atompair);
        {
            size_t tot = static_cast<size_t>(N_atom) * cfg_.c_atom;
            relu_f32_kernel<<<(tot + 255) / 256, 256, 0, stream_>>>(c_emb, c_relu, tot);
        }
        bg::linear_f32(cublas_, stream_, c_relu, ew.cl_w, nullptr, cl_p, N_atom, cfg_.c_atompair, cfg_.c_atom);
        bg::linear_f32(cublas_, stream_, c_relu, ew.cm_w, nullptr, cm_p, N_atom, cfg_.c_atompair, cfg_.c_atom);

        float* p_emb = scratch_arena_.alloc<float>(n_pairs * cfg_.c_atompair);
        px_atom_pair_init_kernel<<<(n_pairs + 255) / 256, 256, 0, stream_>>>(
            d_ref_pos, d_ref_uid, d_atom_to_tok_, ew.d_w, ew.invd_w, ew.v_w,
            nullptr, cl_p, cm_p, p_emb, d_mask_k_, K_win, N_atom, N_token, cfg_.c_atompair);

        // small_mlp: p += W5(ReLU(W3(ReLU(W1(ReLU(p))))))
        {
            ArenaScope sm(scratch_arena_);
            size_t ptot = n_pairs * cfg_.c_atompair;
            float* t1 = scratch_arena_.alloc<float>(ptot);
            float* t2 = scratch_arena_.alloc<float>(ptot);
            relu_f32_kernel<<<(ptot + 255) / 256, 256, 0, stream_>>>(p_emb, t1, ptot);
            bg::linear_relu_f32(cublas_, stream_, t1, ew.mlp1_w, nullptr, t2,
                                static_cast<int>(n_pairs), cfg_.c_atompair, cfg_.c_atompair);
            bg::linear_relu_f32(cublas_, stream_, t2, ew.mlp3_w, nullptr, t1,
                                static_cast<int>(n_pairs), cfg_.c_atompair, cfg_.c_atompair);
            bg::linear_f32(cublas_, stream_, t1, ew.mlp5_w, nullptr, p_emb,
                           static_cast<int>(n_pairs), cfg_.c_atompair, cfg_.c_atompair, /*beta=*/1.0f);
        }

        float* q_emb = scratch_arena_.alloc<float>(static_cast<size_t>(N_atom) * cfg_.c_atom);
        CUDA_CHECK(cudaMemcpyAsync(q_emb, c_emb, static_cast<size_t>(N_atom) * cfg_.c_atom * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream_));

        float* p_ln = scratch_arena_.alloc<float>(n_pairs * cfg_.c_atompair);
        float* bias = scratch_arena_.alloc<float>(n_pairs * cfg_.emb_atom_heads);
        for (int b = 0; b < cfg_.emb_atom_blocks; ++b) {
            const auto& blk = ew.blocks[b];
            bg::launch_layernorm_f32(p_emb, blk.ln_z_w, nullptr, p_ln,
                                     static_cast<int>(n_pairs), cfg_.c_atompair, stream_, kPxLnEps);
            bg::linear_f32(cublas_, stream_, p_ln, blk.lin_z_w, nullptr, bias,
                           static_cast<int>(n_pairs), cfg_.emb_atom_heads, cfg_.c_atompair);
            run_px_diff_block_f32(cublas_, stream_, q_emb, c_emb, bias, d_mask_k_, blk,
                                  N_atom, cfg_.c_atom, cfg_.c_atom, cfg_.emb_atom_heads,
                                  /*windowed_atom=*/true, /*B_samp=*/1, scratch_arena_);
        }

        float* q_proj = scratch_arena_.alloc<float>(static_cast<size_t>(N_atom) * cfg_.c_token_emb);
        float* a_emb = scratch_arena_.alloc<float>(static_cast<size_t>(N_token) * cfg_.c_token_emb);
        bg::linear_f32(cublas_, stream_, q_emb, ew.q_out_w, nullptr, q_proj,
                       N_atom, cfg_.c_token_emb, cfg_.c_atom);
        {
            size_t tot = static_cast<size_t>(N_token) * cfg_.c_token_emb;
            px_atom_to_tok_mean_pool_kernel<<<(tot + 255) / 256, 256, 0, stream_>>>(
                q_proj, d_tok_off_, d_tok_idx_, a_emb, 1, N_atom, N_token, cfg_.c_token_emb);
        }

        float* cat430 = scratch_arena_.alloc<float>(static_cast<size_t>(N_token) * cfg_.emb_in_map_dim);
        {
            size_t tot = static_cast<size_t>(N_token) * cfg_.emb_in_map_dim;
            px_concat_emb_inputs_kernel<<<(tot + 255) / 256, 256, 0, stream_>>>(
                a_emb, d_restype, d_plddt, d_hotspot, d_add1, d_add2, cat430, N_token);
        }
        bg::linear_f32(cublas_, stream_, cat430, w_.emb_input_map_w, w_.emb_input_map_b,
                       d_s_inputs, N_token, cfg_.c_s_inputs, cfg_.emb_in_map_dim);
    }

    // ------------------------------------------------------------------------
    // 2. DiffusionConditioning Static Part -> d_pair_z_, d_s_base_, tok_bias[16]
    // ------------------------------------------------------------------------
    {
        ArenaScope sd(scratch_arena_);
        float* rel_feat = scratch_arena_.alloc<float>(NN * cfg_.relpe_in_dim);
        px_relpe_features_kernel<<<(NN + 255) / 256, 256, 0, stream_>>>(
            d_asym, d_residx, d_ent, d_sym, d_tokidx, rel_feat, N_token, cfg_.r_max, cfg_.s_max);
        float* rel_z = scratch_arena_.alloc<float>(NN * cfg_.c_z);
        bg::linear_f32(cublas_, stream_, rel_feat, w_.relpe_w, nullptr, rel_z,
                       static_cast<int>(NN), cfg_.c_z, cfg_.relpe_in_dim);

        // pair_z = concat([z_trunk, rel_z]) -> LN_z -> W_z -> + transition_z1 -> + transition_z2
        float* z_cat = scratch_arena_.alloc<float>(NN * (2 * cfg_.c_z));
        {
            size_t tot = NN * (2 * cfg_.c_z);
            concat2_f32_kernel<<<(tot + 255) / 256, 256, 0, stream_>>>(
                d_z_trunk, rel_z, z_cat, static_cast<int>(NN), cfg_.c_z, cfg_.c_z);
        }
        float* z_ln = scratch_arena_.alloc<float>(NN * (2 * cfg_.c_z));
        bg::launch_layernorm_f32(z_cat, w_.dc_ln_z_w, nullptr, z_ln,
                                 static_cast<int>(NN), 2 * cfg_.c_z, stream_, kPxLnEps);
        bg::linear_f32(cublas_, stream_, z_ln, w_.dc_lin_z_w, nullptr, d_pair_z_,
                       static_cast<int>(NN), cfg_.c_z, 2 * cfg_.c_z);
        run_px_transition_f32(cublas_, stream_, d_pair_z_, w_.dc_trans_z[0], d_pair_z_,
                              static_cast<int>(NN), cfg_.c_z, 2, scratch_arena_, 1.0f);
        run_px_transition_f32(cublas_, stream_, d_pair_z_, w_.dc_trans_z[1], d_pair_z_,
                              static_cast<int>(NN), cfg_.c_z, 2, scratch_arena_, 1.0f);

        // s_base = W_s(LN_s(concat([zeros(384), s_inputs(449)])))
        const int c_scat = cfg_.c_s + cfg_.c_s_inputs; // 833
        float* s_zeros = scratch_arena_.alloc<float>(static_cast<size_t>(N_token) * cfg_.c_s);
        CUDA_CHECK(cudaMemsetAsync(s_zeros, 0, static_cast<size_t>(N_token) * cfg_.c_s * sizeof(float), stream_));
        float* s_cat = scratch_arena_.alloc<float>(static_cast<size_t>(N_token) * c_scat);
        {
            size_t tot = static_cast<size_t>(N_token) * c_scat;
            concat2_f32_kernel<<<(tot + 255) / 256, 256, 0, stream_>>>(
                s_zeros, d_s_inputs, s_cat, N_token, cfg_.c_s, cfg_.c_s_inputs);
        }
        float* s_ln = scratch_arena_.alloc<float>(static_cast<size_t>(N_token) * c_scat);
        bg::launch_layernorm_f32(s_cat, w_.dc_ln_s_w, nullptr, s_ln, N_token, c_scat, stream_, kPxLnEps);
        bg::linear_f32(cublas_, stream_, s_ln, w_.dc_lin_s_w, nullptr, d_s_base_, N_token, cfg_.c_s, c_scat);

        // Precompute all 16 token DiffusionTransformer biases (FP32 + FP16*LOG2E for FlashAttn-2!)
        float* pz_ln = scratch_arena_.alloc<float>(NN * cfg_.c_z);
        for (int l = 0; l < cfg_.diff_tok_blocks; ++l) {
            const auto& blk = w_.diff_tok_blocks[l];
            bg::launch_layernorm_f32(d_pair_z_, blk.ln_z_w, nullptr, pz_ln,
                                     static_cast<int>(NN), cfg_.c_z, stream_, kPxLnEps);
            bg::linear_f32(cublas_, stream_, pz_ln, blk.lin_z_w, nullptr, d_tok_bias_f32_[l],
                           static_cast<int>(NN), cfg_.diff_tok_heads, cfg_.c_z);
            launch_pack_bias_log2e_f16(d_tok_bias_f32_[l], d_tok_bias_h16_[l],
                                       1, N_token, N_token, N_pad8, cfg_.diff_tok_heads,
                                       /*transpose_qk=*/false, stream_);
        }
    }

    // ------------------------------------------------------------------------
    // 3. DiffusionModule Step-Invariant Atom Conditioning -> d_c_l_, d_p_lm_,
    //    d_enc_bias_[4], d_dec_bias_[4], enc_pre_[4], dec_pre_[4]
    // ------------------------------------------------------------------------
    {
        ArenaScope sa(scratch_arena_);
        const auto& dw = w_.diff_atom_enc;
        bg::linear_f32(cublas_, stream_, d_ref_pos, dw.ref_pos_w, nullptr, d_c_l_, N_atom, cfg_.c_atom, 3, 0.0f);
        bg::linear_f32(cublas_, stream_, d_asinh_charge, dw.ref_charge_w, nullptr, d_c_l_, N_atom, cfg_.c_atom, 1, 1.0f);
        bg::linear_f32(cublas_, stream_, d_atom_f, dw.f_w, nullptr, d_c_l_, N_atom, cfg_.c_atom, 385, 1.0f);
        {
            size_t tot = static_cast<size_t>(N_atom) * cfg_.c_atom;
            mul_row_mask_f32_kernel<<<(tot + 255) / 256, 256, 0, stream_>>>(d_c_l_, d_ref_mask, N_atom, cfg_.c_atom);
        }
        // Note: s_trunk is identically 0 in PXDesign, so W_s(LN_s(s_trunk)) == 0 exactly.

        float* pz_ln = scratch_arena_.alloc<float>(NN * cfg_.c_z);
        float* z2p = scratch_arena_.alloc<float>(NN * cfg_.c_atompair);
        bg::launch_layernorm_f32(d_pair_z_, dw.ln_z_w, nullptr, pz_ln,
                                 static_cast<int>(NN), cfg_.c_z, stream_, kPxLnEps);
        bg::linear_f32(cublas_, stream_, pz_ln, dw.lin_z_w, nullptr, z2p,
                       static_cast<int>(NN), cfg_.c_atompair, cfg_.c_z);

        float* c_relu = scratch_arena_.alloc<float>(static_cast<size_t>(N_atom) * cfg_.c_atom);
        float* cl_p = scratch_arena_.alloc<float>(static_cast<size_t>(N_atom) * cfg_.c_atompair);
        float* cm_p = scratch_arena_.alloc<float>(static_cast<size_t>(N_atom) * cfg_.c_atompair);
        {
            size_t tot = static_cast<size_t>(N_atom) * cfg_.c_atom;
            relu_f32_kernel<<<(tot + 255) / 256, 256, 0, stream_>>>(d_c_l_, c_relu, tot);
        }
        bg::linear_f32(cublas_, stream_, c_relu, dw.cl_w, nullptr, cl_p, N_atom, cfg_.c_atompair, cfg_.c_atom);
        bg::linear_f32(cublas_, stream_, c_relu, dw.cm_w, nullptr, cm_p, N_atom, cfg_.c_atompair, cfg_.c_atom);

        px_atom_pair_init_kernel<<<(n_pairs + 255) / 256, 256, 0, stream_>>>(
            d_ref_pos, d_ref_uid, d_atom_to_tok_, dw.d_w, dw.invd_w, dw.v_w,
            z2p, cl_p, cm_p, d_p_lm_, d_mask_k_, K_win, N_atom, N_token, cfg_.c_atompair);

        // small_mlp on d_p_lm_
        {
            ArenaScope sm(scratch_arena_);
            size_t ptot = n_pairs * cfg_.c_atompair;
            float* t1 = scratch_arena_.alloc<float>(ptot);
            float* t2 = scratch_arena_.alloc<float>(ptot);
            relu_f32_kernel<<<(ptot + 255) / 256, 256, 0, stream_>>>(d_p_lm_, t1, ptot);
            bg::linear_relu_f32(cublas_, stream_, t1, dw.mlp1_w, nullptr, t2,
                                static_cast<int>(n_pairs), cfg_.c_atompair, cfg_.c_atompair);
            bg::linear_relu_f32(cublas_, stream_, t2, dw.mlp3_w, nullptr, t1,
                                static_cast<int>(n_pairs), cfg_.c_atompair, cfg_.c_atompair);
            bg::linear_f32(cublas_, stream_, t1, dw.mlp5_w, nullptr, d_p_lm_,
                           static_cast<int>(n_pairs), cfg_.c_atompair, cfg_.c_atompair, /*beta=*/1.0f);
        }

        // Precompute all 4 encoder + 4 decoder pair biases & AdaLN/gate conditioning
        float* p_ln = scratch_arena_.alloc<float>(n_pairs * cfg_.c_atompair);
        for (int b = 0; b < cfg_.diff_atom_enc_blocks; ++b) {
            const auto& blk = dw.blocks[b];
            bg::launch_layernorm_f32(d_p_lm_, blk.ln_z_w, nullptr, p_ln,
                                     static_cast<int>(n_pairs), cfg_.c_atompair, stream_, kPxLnEps);
            bg::linear_f32(cublas_, stream_, p_ln, blk.lin_z_w, nullptr, d_enc_bias_[b],
                           static_cast<int>(n_pairs), cfg_.diff_atom_enc_heads, cfg_.c_atompair);
            precompute_atom_block_cond(blk, d_c_l_, N_atom, enc_pre_[b]);
        }
        for (int b = 0; b < cfg_.diff_atom_dec_blocks; ++b) {
            const auto& blk = w_.diff_atom_dec.blocks[b];
            bg::launch_layernorm_f32(d_p_lm_, blk.ln_z_w, nullptr, p_ln,
                                     static_cast<int>(n_pairs), cfg_.c_atompair, stream_, kPxLnEps);
            bg::linear_f32(cublas_, stream_, p_ln, blk.lin_z_w, nullptr, d_dec_bias_[b],
                           static_cast<int>(n_pairs), cfg_.diff_atom_dec_heads, cfg_.c_atompair);
            precompute_atom_block_cond(blk, d_c_l_, N_atom, dec_pre_[b]);
        }
    }

    if (dbg) {
        dbg->s_inputs.resize(static_cast<size_t>(N_token) * cfg_.c_s_inputs);
        dbg->z_trunk.resize(NN * cfg_.c_z);
        dbg->pair_z.resize(NN * cfg_.c_z);
        CUDA_CHECK(cudaMemcpyAsync(dbg->s_inputs.data(), d_s_inputs,
                                   dbg->s_inputs.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(dbg->z_trunk.data(), d_z_trunk,
                                   dbg->z_trunk.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(dbg->pair_z.data(), d_pair_z_,
                                   dbg->pair_z.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    }

    CUDA_CHECK(cudaStreamSynchronize(stream_));
    cond_ready_ = true;

    // Restore requested math mode
    CUBLAS_CHECK(cublasSetMathMode(cublas_, fast_mode_ ? CUBLAS_DEFAULT_MATH : CUBLAS_PEDANTIC_MATH));
}

// ============================================================================
// Single Diffusion Denoising Step (Captured in LruGraphPool when enabled)
// ============================================================================

void PxDesignEngine::run_denoise_step_body(int B_samp) {
    ArenaScope sc(scratch_arena_);
    const int N_atom = cur_n_atom_;
    const int N_token = cur_n_token_;
    const int rows_a = B_samp * N_atom;
    const int rows_t = B_samp * N_token;

    // 1. Dynamic time conditioning -> s_single [N_token, 384]
    float* s_single = scratch_arena_.alloc<float>(static_cast<size_t>(N_token) * cfg_.c_s);
    __nv_bfloat16* s_single_bf16 = fast_mode_
        ? scratch_arena_.alloc<__nv_bfloat16>(static_cast<size_t>(N_token) * cfg_.c_s)
        : nullptr;
    {
        ArenaScope st(scratch_arena_);
        float* f_emb = scratch_arena_.alloc<float>(cfg_.c_noise);
        float* f_ln = scratch_arena_.alloc<float>(cfg_.c_noise);
        float* n_vec = scratch_arena_.alloc<float>(cfg_.c_s);
        px_fourier_embed_kernel<<<1, cfg_.c_noise, 0, stream_>>>(
            d_t_hat_, cfg_.sigma_data, w_.dc_fourier_w, w_.dc_fourier_b, f_emb, cfg_.c_noise);
        bg::launch_layernorm_f32(f_emb, w_.dc_ln_n_w, nullptr, f_ln, 1, cfg_.c_noise, stream_, kPxLnEps);
        bg::linear_f32(cublas_, stream_, f_ln, w_.dc_lin_n_w, nullptr, n_vec, 1, cfg_.c_s, cfg_.c_noise);

        size_t tot_s = static_cast<size_t>(N_token) * cfg_.c_s;
        px_add_bcast_vec_kernel<<<(tot_s + 255) / 256, 256, 0, stream_>>>(
            d_s_base_, n_vec, s_single, N_token, cfg_.c_s);
        if (fast_mode_) {
            run_px_transition_bf16(cublas_, stream_, s_single, w_.dc_trans_s[0], bf16_shadow_,
                                   s_single, N_token, cfg_.c_s, 2, scratch_arena_, 1.0f);
            run_px_transition_bf16(cublas_, stream_, s_single, w_.dc_trans_s[1], bf16_shadow_,
                                   s_single, N_token, cfg_.c_s, 2, scratch_arena_, 1.0f);
            launch_cast_f32_to_bf16(s_single, s_single_bf16, tot_s, stream_);
        } else {
            run_px_transition_f32(cublas_, stream_, s_single, w_.dc_trans_s[0],
                                  s_single, N_token, cfg_.c_s, 2, scratch_arena_, 1.0f);
            run_px_transition_f32(cublas_, stream_, s_single, w_.dc_trans_s[1],
                                  s_single, N_token, cfg_.c_s, 2, scratch_arena_, 1.0f);
        }
    }

    // 2. Scale noisy coordinates: r_noisy = x_noisy / sqrt(sigma_data^2 + t_hat^2)
    float* r_noisy = scratch_arena_.alloc<float>(static_cast<size_t>(rows_a) * 3);
    {
        size_t tot = static_cast<size_t>(rows_a) * 3;
        px_scale_f32_kernel<<<(tot + 255) / 256, 256, 0, stream_>>>(
            d_x_noisy_, r_noisy, d_t_hat_, cfg_.sigma_data, tot);
    }

    // 3. Atom Attention Encoder (4 blocks, cross_attention_mode=true)
    float* q_l = scratch_arena_.alloc<float>(static_cast<size_t>(rows_a) * cfg_.c_atom);
    bg::linear_f32(cublas_, stream_, r_noisy, w_.diff_atom_enc.lin_r_w, nullptr, q_l,
                   rows_a, cfg_.c_atom, 3, 0.0f);
    {
        size_t tot = static_cast<size_t>(rows_a) * cfg_.c_atom;
        px_add_bcast_batch_f32_kernel<<<(tot + 255) / 256, 256, 0, stream_>>>(
            d_c_l_, q_l, B_samp, N_atom, cfg_.c_atom);
    }
    for (int b = 0; b < cfg_.diff_atom_enc_blocks; ++b) {
        const auto& blk = w_.diff_atom_enc.blocks[b];
        if (fast_mode_) {
            run_px_diff_block_bf16(cublas_, stream_, q_l, d_c_l_, nullptr,
                                   d_enc_bias_[b], nullptr, 0, d_mask_k_,
                                   blk, bf16_shadow_, nullptr,
                                   N_atom, cfg_.c_atom, cfg_.c_atom, cfg_.diff_atom_enc_heads,
                                   /*windowed_atom=*/true, B_samp, scratch_arena_, &enc_pre_[b]);
        } else {
            run_px_diff_block_f32(cublas_, stream_, q_l, d_c_l_,
                                  d_enc_bias_[b], d_mask_k_, blk,
                                  N_atom, cfg_.c_atom, cfg_.c_atom, cfg_.diff_atom_enc_heads,
                                  /*windowed_atom=*/true, B_samp, scratch_arena_, &enc_pre_[b]);
        }
    }

    // Aggregate atoms -> tokens: a_token = mean_pool(ReLU(W_q(q_l))) + W_s(LN_s(s_single))
    float* a_token = scratch_arena_.alloc<float>(static_cast<size_t>(rows_t) * cfg_.c_token_diff);
    {
        ArenaScope sp(scratch_arena_);
        float* q_proj = scratch_arena_.alloc<float>(static_cast<size_t>(rows_a) * cfg_.c_token_diff);
        if (fast_mode_) {
            __nv_bfloat16* q_bf16 = scratch_arena_.alloc<__nv_bfloat16>(static_cast<size_t>(rows_a) * cfg_.c_atom);
            launch_cast_f32_to_bf16(q_l, q_bf16, static_cast<size_t>(rows_a) * cfg_.c_atom, stream_);
            linear_bf16_f32out(cublas_, stream_, q_bf16, bf16_shadow_.map(w_.diff_atom_enc.q_out_w),
                               nullptr, q_proj, rows_a, cfg_.c_token_diff, cfg_.c_atom);
        } else {
            bg::linear_f32(cublas_, stream_, q_l, w_.diff_atom_enc.q_out_w, nullptr,
                           q_proj, rows_a, cfg_.c_token_diff, cfg_.c_atom);
        }
        size_t tot_t = static_cast<size_t>(rows_t) * cfg_.c_token_diff;
        px_atom_to_tok_mean_pool_kernel<<<(tot_t + 255) / 256, 256, 0, stream_>>>(
            q_proj, d_tok_off_, d_tok_idx_, a_token, B_samp, N_atom, N_token, cfg_.c_token_diff);

        float* s_add = scratch_arena_.alloc<float>(static_cast<size_t>(N_token) * cfg_.c_token_diff);
        if (fast_mode_) {
            __nv_bfloat16* s_ln = scratch_arena_.alloc<__nv_bfloat16>(static_cast<size_t>(N_token) * cfg_.c_s);
            launch_layernorm_to_bf16(s_single, w_.dm_ln_s_w, nullptr, s_ln, N_token, cfg_.c_s, kPxLnEps, stream_);
            linear_bf16_f32out(cublas_, stream_, s_ln, bf16_shadow_.map(w_.dm_lin_s_w),
                               nullptr, s_add, N_token, cfg_.c_token_diff, cfg_.c_s);
        } else {
            float* s_ln = scratch_arena_.alloc<float>(static_cast<size_t>(N_token) * cfg_.c_s);
            bg::launch_layernorm_f32(s_single, w_.dm_ln_s_w, nullptr, s_ln, N_token, cfg_.c_s, stream_, kPxLnEps);
            bg::linear_f32(cublas_, stream_, s_ln, w_.dm_lin_s_w, nullptr, s_add,
                           N_token, cfg_.c_token_diff, cfg_.c_s);
        }
        px_add_bcast_batch_f32_kernel<<<(tot_t + 255) / 256, 256, 0, stream_>>>(
            s_add, a_token, B_samp, N_token, cfg_.c_token_diff);
    }

    // 4. Token DiffusionTransformer (16 blocks, cross_attention_mode=false -> FlashAttn-2 in --fast!)
    for (int l = 0; l < cfg_.diff_tok_blocks; ++l) {
        const auto& blk = w_.diff_tok_blocks[l];
        if (fast_mode_) {
            run_px_diff_block_bf16(cublas_, stream_, a_token, s_single, s_single_bf16,
                                   d_tok_bias_f32_[l], d_tok_bias_h16_[l], cur_n_pad8_, nullptr,
                                   blk, bf16_shadow_, &attn_cache_,
                                   N_token, cfg_.c_token_diff, cfg_.c_s, cfg_.diff_tok_heads,
                                   /*windowed_atom=*/false, B_samp, scratch_arena_, nullptr);
        } else {
            run_px_diff_block_f32(cublas_, stream_, a_token, s_single,
                                  d_tok_bias_f32_[l], nullptr, blk,
                                  N_token, cfg_.c_token_diff, cfg_.c_s, cfg_.diff_tok_heads,
                                  /*windowed_atom=*/false, B_samp, scratch_arena_, nullptr);
        }
    }

    // Output token LayerNorm -> Atom Attention Decoder (4 blocks)
    {
        ArenaScope sd(scratch_arena_);
        float* a_proj = scratch_arena_.alloc<float>(static_cast<size_t>(rows_t) * cfg_.c_atom);
        if (fast_mode_) {
            __nv_bfloat16* a_ln = scratch_arena_.alloc<__nv_bfloat16>(static_cast<size_t>(rows_t) * cfg_.c_token_diff);
            launch_layernorm_to_bf16(a_token, w_.dm_ln_a_w, nullptr, a_ln, rows_t, cfg_.c_token_diff, kPxLnEps, stream_);
            linear_bf16_f32out(cublas_, stream_, a_ln, bf16_shadow_.map(w_.diff_atom_dec.a_in_w),
                               nullptr, a_proj, rows_t, cfg_.c_atom, cfg_.c_token_diff);
        } else {
            float* a_ln = scratch_arena_.alloc<float>(static_cast<size_t>(rows_t) * cfg_.c_token_diff);
            bg::launch_layernorm_f32(a_token, w_.dm_ln_a_w, nullptr, a_ln, rows_t, cfg_.c_token_diff, stream_, kPxLnEps);
            bg::linear_f32(cublas_, stream_, a_ln, w_.diff_atom_dec.a_in_w, nullptr,
                           a_proj, rows_t, cfg_.c_atom, cfg_.c_token_diff);
        }
        // q_l already holds q_skip; accumulate broadcast(a_proj) directly into q_l!
        size_t tot_a = static_cast<size_t>(rows_a) * cfg_.c_atom;
        px_broadcast_tok_to_atom_kernel<<<(tot_a + 255) / 256, 256, 0, stream_>>>(
            a_proj, d_atom_to_tok_, q_l, B_samp, N_atom, N_token, cfg_.c_atom, /*accumulate=*/true);
    }

    for (int b = 0; b < cfg_.diff_atom_dec_blocks; ++b) {
        const auto& blk = w_.diff_atom_dec.blocks[b];
        if (fast_mode_) {
            run_px_diff_block_bf16(cublas_, stream_, q_l, d_c_l_, nullptr,
                                   d_dec_bias_[b], nullptr, 0, d_mask_k_,
                                   blk, bf16_shadow_, nullptr,
                                   N_atom, cfg_.c_atom, cfg_.c_atom, cfg_.diff_atom_dec_heads,
                                   /*windowed_atom=*/true, B_samp, scratch_arena_, &dec_pre_[b]);
        } else {
            run_px_diff_block_f32(cublas_, stream_, q_l, d_c_l_,
                                  d_dec_bias_[b], d_mask_k_, blk,
                                  N_atom, cfg_.c_atom, cfg_.c_atom, cfg_.diff_atom_dec_heads,
                                  /*windowed_atom=*/true, B_samp, scratch_arena_, &dec_pre_[b]);
        }
    }

    // Final LN_q -> W_out -> EDM rescale into d_x_denoised_
    float* q_norm = scratch_arena_.alloc<float>(static_cast<size_t>(rows_a) * cfg_.c_atom);
    float* r_update = scratch_arena_.alloc<float>(static_cast<size_t>(rows_a) * 3);
    bg::launch_layernorm_f32(q_l, w_.diff_atom_dec.ln_q_w, nullptr, q_norm, rows_a, cfg_.c_atom, stream_, kPxLnEps);
    bg::linear_f32(cublas_, stream_, q_norm, w_.diff_atom_dec.out_w, nullptr, r_update, rows_a, 3, cfg_.c_atom);

    size_t tot_xyz = static_cast<size_t>(rows_a) * 3;
    px_edm_denoise_out_kernel<<<(tot_xyz + 255) / 256, 256, 0, stream_>>>(
        d_x_noisy_, r_update, d_x_denoised_, d_t_hat_, cfg_.sigma_data, tot_xyz);
}

void PxDesignEngine::run_denoise_step_on_device(int B_samp, bool use_cuda_graph) {
    if (!use_cuda_graph) {
        run_denoise_step_body(B_samp);
        return;
    }

    GraphKey key;
    key.k0 = static_cast<uint64_t>(cur_n_atom_);
    key.k1 = static_cast<uint64_t>(cur_n_token_);
    key.k2 = (static_cast<uint64_t>(B_samp) << 1) | (fast_mode_ ? 1ULL : 0ULL);
    key.k3 = cond_arena_.mapping_epoch();
    key.k4 = scratch_arena_.mapping_epoch();
    key.k5 = io_epoch_;

    cudaGraphExec_t exec = graph_pool_.get(key);
    if (exec) {
        CUDA_CHECK(cudaGraphLaunch(exec, stream_));
        return;
    }

    // Warmup once outside capture so VMM maps all required scratch pages before graph capture!
    run_denoise_step_body(B_samp);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    // Recompute key in case VMM mapping_epoch changed during warmup
    key.k4 = scratch_arena_.mapping_epoch();
    if ((exec = graph_pool_.get(key)) != nullptr) {
        CUDA_CHECK(cudaGraphLaunch(exec, stream_));
        return;
    }

    // Capture full denoise step into LruGraphPool
    cudaGraph_t graph = nullptr;
    {
        StreamCaptureGuard cap(stream_);
        run_denoise_step_body(B_samp);
        cap.end(&graph);
    }
    cudaGraphExec_t new_exec = nullptr;
    CUDA_CHECK(cudaGraphInstantiate(&new_exec, graph, nullptr, nullptr, 0));
    graph_pool_.put(key, graph, new_exec);
    // Note: warmup already computed the current step's result in d_x_denoised_!
}

void PxDesignEngine::denoise_step(int B_samp,
                                  const float* x_noisy_host,
                                  float t_hat,
                                  std::vector<float>& x_denoised_host,
                                  bool use_cuda_graph) {
    if (!cond_ready_) {
        throw std::runtime_error("PxDesignEngine::denoise_step called before prepare_condition");
    }
    if (B_samp <= 0) throw std::runtime_error("B_samp must be > 0");
    ensure_io_buffers(B_samp, cur_n_atom_);

    size_t tot = static_cast<size_t>(B_samp) * cur_n_atom_ * 3;
    CUDA_CHECK(cudaMemcpyAsync(d_x_noisy_, x_noisy_host, tot * sizeof(float),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_t_hat_, &t_hat, sizeof(float),
                               cudaMemcpyHostToDevice, stream_));
    run_denoise_step_on_device(B_samp, use_cuda_graph);

    x_denoised_host.resize(tot);
    CUDA_CHECK(cudaMemcpyAsync(x_denoised_host.data(), d_x_denoised_, tot * sizeof(float),
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

// ============================================================================
// Full GPU EDM Sampling Loop (Algorithm 18 + piecewise_65 eta schedule)
// ============================================================================

void PxDesignEngine::sample_batched(const PxDesignSamplerParams& params,
                                    std::vector<float>& coords_out,
                                    bool use_cuda_graph) {
    if (!cond_ready_) {
        throw std::runtime_error("PxDesignEngine::sample_batched called before prepare_condition");
    }
    if (params.n_step <= 0 || params.n_sample <= 0) {
        throw std::runtime_error("PxDesignSamplerParams: n_step and n_sample must be > 0");
    }

    // Build exact InferenceNoiseScheduler (length n_step + 1, last element = 0)
    const int n_step = params.n_step;
    const int T = n_step + 1;
    std::vector<float> sched(static_cast<size_t>(T), 0.0f);
    double inv_rho = 1.0 / static_cast<double>(params.rho);
    double smax_r = std::pow(static_cast<double>(params.s_max), inv_rho);
    double smin_r = std::pow(static_cast<double>(params.s_min), inv_rho);
    for (int i = 0; i < n_step; ++i) {
        double frac = static_cast<double>(i) / static_cast<double>(n_step);
        double val = static_cast<double>(params.sigma_data) *
                     std::pow(smax_r + frac * (smin_r - smax_r), static_cast<double>(params.rho));
        sched[i] = static_cast<float>(val);
    }
    sched[n_step] = 0.0f;

    const size_t sample_stride = static_cast<size_t>(cur_n_atom_) * 3;
    coords_out.resize(static_cast<size_t>(params.n_sample) * sample_stride);

    int chunk_max = std::max(1, params.batch_chunk);
    int done = 0;
    while (done < params.n_sample) {
        int cur_b = std::min(chunk_max, params.n_sample - done);
        ensure_io_buffers(cur_b, cur_n_atom_);
        size_t tot = static_cast<size_t>(cur_b) * sample_stride;
        uint64_t chunk_seed = params.seed + static_cast<uint64_t>(done) * 0x9E3779B97F4A7C15ULL;

        // x_0 ~ N(0, sigma_0^2 I)
        size_t n4 = (tot + 3) / 4;
        px_init_noise_kernel<<<(n4 + 255) / 256, 256, 0, stream_>>>(
            d_x_cur_, tot, sched[0], chunk_seed, static_cast<uint32_t>(done));

        for (int step_t = 0; step_t < n_step; ++step_t) {
            if (params.centre_augment) {
                px_centre_random_aug_kernel<<<cur_b, 256, 0, stream_>>>(
                    d_x_cur_, cur_b, cur_n_atom_, chunk_seed, static_cast<uint32_t>(step_t));
            }
            float c_tau_last = sched[step_t];
            float c_tau = sched[step_t + 1];
            float gamma = (c_tau > params.gamma_min) ? params.gamma0 : 0.0f;
            float t_hat = c_tau_last * (gamma + 1.0f);
            float delta_nl = std::sqrt(std::max(0.0f, t_hat * t_hat - c_tau_last * c_tau_last));
            float noise_scale = params.noise_scale_lambda * delta_nl;

            if (noise_scale > 0.0f) {
                px_add_noise_step_kernel<<<(n4 + 255) / 256, 256, 0, stream_>>>(
                    d_x_cur_, d_x_noisy_, tot, noise_scale, chunk_seed, static_cast<uint32_t>(step_t));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(d_x_noisy_, d_x_cur_, tot * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream_));
            }

            CUDA_CHECK(cudaMemcpyAsync(d_t_hat_, &t_hat, sizeof(float),
                                       cudaMemcpyHostToDevice, stream_));
            run_denoise_step_on_device(cur_b, use_cuda_graph);

            float eta = eval_eta_schedule(params, step_t, T);
            float coeff = (t_hat > 0.0f) ? (eta * (c_tau - t_hat) / t_hat) : 0.0f;
            px_edm_euler_step_kernel<<<(tot + 255) / 256, 256, 0, stream_>>>(
                d_x_noisy_, d_x_denoised_, d_x_cur_, tot, coeff);
        }

        CUDA_CHECK(cudaMemcpyAsync(
            coords_out.data() + static_cast<size_t>(done) * sample_stride,
            d_x_cur_, tot * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        done += cur_b;
    }
}

size_t PxDesignEngine::trim_scratch() {
    graph_pool_.clear();
    cond_ready_ = false;
    cond_arena_.reset();
    scratch_arena_.reset();
    size_t reclaimed = cond_arena_.trim_physical(0) + scratch_arena_.trim_physical(0);
    return reclaimed;
}

VmmStats PxDesignEngine::vmm_stats() const {
    VmmStats a = cond_arena_.stats();
    VmmStats b = scratch_arena_.stats();
    VmmStats out = b;
    out.vmm_active = a.vmm_active || b.vmm_active;
    out.va_reserved_bytes = a.va_reserved_bytes + b.va_reserved_bytes;
    out.physical_mapped_bytes = a.physical_mapped_bytes + b.physical_mapped_bytes;
    out.current_used_bytes = a.current_used_bytes + b.current_used_bytes;
    out.peak_used_bytes = a.peak_used_bytes + b.peak_used_bytes;
    out.num_chunks = a.num_chunks + b.num_chunks;
    out.grow_events = a.grow_events + b.grow_events;
    out.trim_events = a.trim_events + b.trim_events;
    return out;
}

}  // namespace pxdesign
}  // namespace vprot
