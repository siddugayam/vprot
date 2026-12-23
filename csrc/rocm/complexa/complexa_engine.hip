#include "complexa_engine.cuh"
#include "complexa_featurizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace vprot {
namespace complexa {

namespace {

__device__ __forceinline__ uint4 cx_philox4x32_10(uint4 ctr, uint2 key) {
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

__device__ __forceinline__ float2 cx_box_muller(uint32_t u0, uint32_t u1) {
    constexpr float kScale = 2.3283064365386963e-10f;
    constexpr float kTwoPi = 6.28318530717958647692f;
    float a = (static_cast<float>(u0) + 0.5f) * kScale;
    float b = (static_cast<float>(u1) + 0.5f) * kScale;
    float r = sqrtf(-2.0f * logf(fmaxf(a, 1e-38f)));
    float s, c;
    sincosf(kTwoPi * b, &s, &c);
    return make_float2(r * c, r * s);
}

__global__ void cx_fill_normal_kernel(float* __restrict__ dst, size_t total,
                                      uint64_t seed, uint32_t stream_id, uint32_t tag) {
    size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t base = idx4 * 4;
    if (base >= total) return;
    uint2 key = make_uint2(static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
    uint4 ctr = make_uint4(static_cast<uint32_t>(idx4), static_cast<uint32_t>(idx4 >> 32), stream_id, tag);
    uint4 rnd = cx_philox4x32_10(ctr, key);
    float2 g0 = cx_box_muller(rnd.x, rnd.y);
    float2 g1 = cx_box_muller(rnd.z, rnd.w);
    if (base + 0 < total) dst[base + 0] = g0.x;
    if (base + 1 < total) dst[base + 1] = g0.y;
    if (base + 2 < total) dst[base + 2] = g1.x;
    if (base + 3 < total) dst[base + 3] = g1.y;
}

__global__ void cx_zero_com_3d_kernel(float* __restrict__ x, int B, int N) {
    int b = blockIdx.x;
    if (b >= B) return;
    float* xb = x + static_cast<size_t>(b) * N * 3;
    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        sx += xb[i * 3 + 0];
        sy += xb[i * 3 + 1];
        sz += xb[i * 3 + 2];
    }
    __shared__ float smem[kMaxWavesPerBlock];
    float inv = 1.0f / static_cast<float>(N);
    float mx = vprot_block_reduce_sum(sx, smem) * inv;
    float my = vprot_block_reduce_sum(sy, smem) * inv;
    float mz = vprot_block_reduce_sum(sz, smem) * inv;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        xb[i * 3 + 0] -= mx;
        xb[i * 3 + 1] -= my;
        xb[i * 3 + 2] -= mz;
    }
}

__global__ void cx_flow_step_kernel(
    float* __restrict__ x_t,
    const float* __restrict__ v,
    float* __restrict__ x_sc_out,
    size_t total,
    float t, float dt, float gt,
    int mode_code,
    float sc_scale_noise, float t_lim_ode,
    uint64_t seed, uint32_t step_id, uint32_t mod_tag) {
    size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t base = idx4 * 4;
    if (base >= total) return;

    float eps[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool need_noise = (mode_code == 1 && t <= t_lim_ode && sc_scale_noise > 0.0f && gt > 0.0f);
    if (need_noise) {
        uint2 key = make_uint2(static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
        uint4 ctr = make_uint4(static_cast<uint32_t>(idx4), static_cast<uint32_t>(idx4 >> 32), step_id, mod_tag);
        uint4 rnd = cx_philox4x32_10(ctr, key);
        float2 g0 = cx_box_muller(rnd.x, rnd.y);
        float2 g1 = cx_box_muller(rnd.z, rnd.w);
        eps[0] = g0.x; eps[1] = g0.y; eps[2] = g1.x; eps[3] = g1.y;
    }

    float std_eps = need_noise ? sqrtf(2.0f * gt * sc_scale_noise * dt) : 0.0f;
    float one_m_t = 1.0f - t;

    for (int k = 0; k < 4; ++k) {
        size_t i = base + k;
        if (i >= total) break;
        float xt = x_t[i];
        float vi = v[i];
        if (x_sc_out) x_sc_out[i] = xt + one_m_t * vi;

        float dx = 0.0f;
        if (mode_code == 0) {
            dx = vi * dt;
        } else {
            float score = (t * vi - xt) / one_m_t;
            if (t > t_lim_ode) {
                float v_scaled = (xt + one_m_t * (1.5f * score)) / t;
                dx = v_scaled * dt;
            } else {
                dx = (vi + gt * score) * dt + std_eps * eps[k];
            }
        }
        x_t[i] = xt + dx;
    }
}

__global__ void cx_slice_binder_kernel(const float* __restrict__ src, float* __restrict__ dst,
                                       int B, int N_ext, int N_binder, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * N_binder * D;
    if (idx >= total) return;
    int c = static_cast<int>(idx % D);
    size_t bn = idx / D;
    int n = static_cast<int>(bn % N_binder);
    int b = static_cast<int>(bn / N_binder);
    dst[idx] = src[(static_cast<size_t>(b) * N_ext + n) * D + c];
}

__global__ void cx_decoder_rel_to_abs_kernel(float* __restrict__ coors_nm,
                                             const float* __restrict__ ca_nm,
                                             int B, int N, bool abs_coors) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * N * 37 * 3;
    if (idx >= total) return;
    int xyz = static_cast<int>(idx % 3);
    size_t tmp = idx / 3;
    int a = static_cast<int>(tmp % 37);
    size_t bn = tmp / 37;
    float ca = ca_nm[bn * 3 + xyz];
    if (a == 1) {
        coors_nm[idx] = ca;
    } else if (!abs_coors) {
        coors_nm[idx] += ca;
    }
}

inline std::vector<float> build_flow_schedule(const ModalitySamplerParams& p, int nsteps) {
    std::vector<float> ts(static_cast<size_t>(nsteps) + 1, 0.0f);
    if (p.schedule_mode == "uniform") {
        for (int i = 0; i <= nsteps; ++i) ts[i] = static_cast<float>(i) / static_cast<float>(nsteps);
    } else if (p.schedule_mode == "power") {
        for (int i = 0; i <= nsteps; ++i) {
            double u = static_cast<double>(i) / static_cast<double>(nsteps);
            ts[i] = static_cast<float>(std::pow(u, static_cast<double>(p.schedule_p)));
        }
    } else {
        double p1 = static_cast<double>(p.schedule_p);
        double max_v = 1.0 - std::pow(10.0, -p1);
        for (int i = 0; i <= nsteps; ++i) {
            double u = static_cast<double>(i) / static_cast<double>(nsteps);
            double v = 1.0 - std::pow(10.0, -p1 * u);
            ts[i] = static_cast<float>(v / max_v);
        }
    }
    ts[0] = 0.0f;
    ts[nsteps] = 1.0f;
    return ts;
}

inline std::vector<float> build_gt_schedule(const ModalitySamplerParams& p, const std::vector<float>& ts) {
    int nsteps = static_cast<int>(ts.size()) - 1;
    std::vector<float> gt(static_cast<size_t>(nsteps), 0.0f);
    constexpr double kHalfPi = 1.57079632679489661923;
    constexpr double kEps = 1e-2;
    for (int i = 0; i < nsteps; ++i) {
        double t = std::clamp(static_cast<double>(ts[i]), 0.0, 1.0 - 1e-5);
        double g = 0.0;
        if (p.gt_mode == "1-t/t") {
            g = (1.0 - t) / (t + kEps);
        } else if (p.gt_mode == "tan") {
            double arg = (1.0 - t) * kHalfPi;
            g = kHalfPi * std::sin(arg) / (std::cos(arg) + kEps);
        } else {
            g = 1.0 / (t + kEps);
        }
        gt[i] = static_cast<float>(g);
    }
    return gt;
}

}  // namespace

ComplexaEngine::ComplexaEngine() {
    HIP_CHECK(hipStreamCreate(&stream_));
    ROCBLAS_CHECK(cublasCreate(&cublas_));
    ROCBLAS_CHECK(rocblas_set_stream(cublas_, stream_));
    use_fp16_fast_ = rocm_prefer_fp16_fast();
}

ComplexaEngine::~ComplexaEngine() {
    graph_pool_.clear();
    if (d_xt_ca_) (void)hipFree(d_xt_ca_);
    if (d_xt_lat_) (void)hipFree(d_xt_lat_);
    if (d_xsc_ca_) (void)hipFree(d_xsc_ca_);
    if (d_xsc_lat_) (void)hipFree(d_xsc_lat_);
    if (d_v_ca_) (void)hipFree(d_v_ca_);
    if (d_v_lat_) (void)hipFree(d_v_lat_);
    if (d_t_pair_) (void)hipFree(d_t_pair_);
    if (d_has_sc_) (void)hipFree(d_has_sc_);
    if (d_dec_ca_) (void)hipFree(d_dec_ca_);
    if (d_dec_lat_) (void)hipFree(d_dec_lat_);
    if (d_dec_coors_) (void)hipFree(d_dec_coors_);
    if (d_dec_logits_) (void)hipFree(d_dec_logits_);
    if (cublas_) (void)rocblas_destroy_handle(cublas_);
    if (stream_) (void)hipStreamDestroy(stream_);
}

void ComplexaEngine::load_weights(const std::string& denoiser_cudw,
                                  const std::string& ae_cudw,
                                  bool fast_mode) {
    graph_pool_.clear();
    target_ready_ = false;
    fast_caches_ready_ = false;
    use_fp16_fast_ = rocm_prefer_fp16_fast();

    dn_slab_.load(denoiser_cudw, stream_);
    dn_cfg_ = ComplexaDenoiserConfig{};
    dn_w_ = bind_denoiser_weights(dn_slab_, dn_cfg_);
    dn_folded_bias_.build(dn_w_.layers, dn_cfg_.nheads, dn_cfg_.pair_repr_dim, stream_);

    has_decoder_ = !ae_cudw.empty();
    if (has_decoder_) {
        dec_slab_.load(ae_cudw, stream_);
        dec_cfg_ = ComplexaDecoderConfig{};
        dec_w_ = bind_decoder_weights(dec_slab_, dec_cfg_);
        dec_folded_bias_.build(dec_w_.layers, dec_cfg_.nheads, dec_cfg_.pair_repr_dim, stream_);
    } else {
        dec_slab_.release();
        dec_folded_bias_.release();
    }

    set_fast_mode(fast_mode);
    scratch_arena_.reserve(2ULL << 20);
}

void ComplexaEngine::set_fast_mode(bool fast_mode) {
    fast_mode_ = fast_mode;
    if (fast_mode_) {
        if (!fast_caches_ready_ && dn_slab_.num_tensors() > 0) {
            if (use_fp16_fast_) {
                dn_slab_.build_fp16_shadow(stream_);
                dn_fp16_.f32_base = dn_slab_.raw_f32_base();
                dn_fp16_.f32_count = dn_slab_.raw_f32_count();
                dn_fp16_.fp16_base = dn_slab_.raw_fp16_base();
                if (has_decoder_) {
                    dec_slab_.build_fp16_shadow(stream_);
                    dec_fp16_.f32_base = dec_slab_.raw_f32_base();
                    dec_fp16_.f32_count = dec_slab_.raw_f32_count();
                    dec_fp16_.fp16_base = dec_slab_.raw_fp16_base();
                }
            } else {
                dn_slab_.build_bf16_shadow(stream_);
                dn_bf16_.f32_base = dn_slab_.raw_f32_base();
                dn_bf16_.f32_count = dn_slab_.raw_f32_count();
                dn_bf16_.bf16_base = dn_slab_.raw_bf16_base();
                if (has_decoder_) {
                    dec_slab_.build_bf16_shadow(stream_);
                    dec_bf16_.f32_base = dec_slab_.raw_f32_base();
                    dec_bf16_.f32_count = dec_slab_.raw_f32_count();
                    dec_bf16_.bf16_base = dec_slab_.raw_bf16_base();
                }
            }
            HIP_CHECK(hipStreamSynchronize(stream_));
            fast_caches_ready_ = true;
        }
    }
    ROCBLAS_CHECK(rocblas_set_atomics_mode(cublas_, rocblas_atomics_not_allowed));
}

void ComplexaEngine::ensure_denoise_io(int B, int N_binder) {
    size_t bn = static_cast<size_t>(B) * N_binder;
    if (!d_t_pair_) {
        HIP_CHECK(hipMalloc(&d_t_pair_, 2 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_has_sc_, sizeof(int32_t)));
        ++dn_io_epoch_;
    }
    if (bn > dn_io_cap_bn_) {
        graph_pool_.clear();
        if (d_xt_ca_) (void)hipFree(d_xt_ca_);
        if (d_xt_lat_) (void)hipFree(d_xt_lat_);
        if (d_xsc_ca_) (void)hipFree(d_xsc_ca_);
        if (d_xsc_lat_) (void)hipFree(d_xsc_lat_);
        if (d_v_ca_) (void)hipFree(d_v_ca_);
        if (d_v_lat_) (void)hipFree(d_v_lat_);
        HIP_CHECK(hipMalloc(&d_xt_ca_, bn * 3 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_xt_lat_, bn * dn_cfg_.latent_dim * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_xsc_ca_, bn * 3 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_xsc_lat_, bn * dn_cfg_.latent_dim * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_v_ca_, bn * 3 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_v_lat_, bn * dn_cfg_.latent_dim * sizeof(float)));
        dn_io_cap_bn_ = bn;
        ++dn_io_epoch_;
    }

    const size_t n_ext = static_cast<size_t>(N_binder + cur_n_target_);
    const size_t bs = static_cast<size_t>(B);
    const size_t pair_tot = bs * n_ext * n_ext;
    const size_t seq_tot = bs * n_ext;
    const size_t need_scratch =
        (pair_tot * static_cast<size_t>(dn_cfg_.pair_repr_dim * 2 + dn_cfg_.nlayers * dn_cfg_.nheads + 256) +
         seq_tot * static_cast<size_t>(dn_cfg_.token_dim * 24) +
         bs * static_cast<size_t>(dn_cfg_.nheads) * n_ext * n_ext * 2) * sizeof(float) +
        (64ULL << 20);
    if (scratch_arena_.capacity() < need_scratch) {
        scratch_arena_.reset();
        scratch_arena_.reserve(need_scratch);
    }
}

void ComplexaEngine::ensure_decode_io(int B, int N) {
    size_t bn = static_cast<size_t>(B) * N;
    if (bn > dec_io_cap_bn_) {
        graph_pool_.clear();
        if (d_dec_ca_) (void)hipFree(d_dec_ca_);
        if (d_dec_lat_) (void)hipFree(d_dec_lat_);
        if (d_dec_coors_) (void)hipFree(d_dec_coors_);
        if (d_dec_logits_) (void)hipFree(d_dec_logits_);
        HIP_CHECK(hipMalloc(&d_dec_ca_, bn * 3 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_dec_lat_, bn * dec_cfg_.latent_dim * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_dec_coors_, bn * 37 * 3 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_dec_logits_, bn * 20 * sizeof(float)));
        dec_io_cap_bn_ = bn;
        ++dec_io_epoch_;
    }

    const size_t bs = static_cast<size_t>(B);
    const size_t n = static_cast<size_t>(N);
    const size_t pair_tot = bs * n * n;
    const size_t seq_tot = bs * n;
    const size_t need_scratch =
        (pair_tot * static_cast<size_t>(dec_cfg_.pair_repr_dim * 2 + dec_cfg_.nlayers * dec_cfg_.nheads + 192) +
         seq_tot * static_cast<size_t>(dec_cfg_.token_dim * 24) +
         bs * static_cast<size_t>(dec_cfg_.nheads) * n * n * 2) * sizeof(float) +
        (64ULL << 20);
    if (scratch_arena_.capacity() < need_scratch) {
        scratch_arena_.reset();
        scratch_arena_.reserve(need_scratch);
    }
}

void ComplexaEngine::prepare_target(const ComplexaTargetInputs& target, int N_binder) {
    if (N_binder <= 0) throw std::runtime_error("N_binder must be > 0");
    if (target.N_target > 0 && (!dn_cfg_.has_concat || !dn_cfg_.has_concat_pair)) {
        throw std::runtime_error("Loaded denoiser checkpoint does not contain target concat weights");
    }

    cur_n_binder_ = N_binder;
    cur_n_target_ = target.N_target;
    cond_arena_.reset();
    scratch_arena_.reset();

    const size_t nt = static_cast<size_t>(cur_n_target_);
    const size_t nb = static_cast<size_t>(cur_n_binder_);
    const size_t cond_bytes =
        (nb * static_cast<size_t>(dn_cfg_.idx_emb_dim) +
         nt * static_cast<size_t>(dn_cfg_.token_dim + 16) +
         nt * nt * static_cast<size_t>(dn_cfg_.pair_repr_dim)) * sizeof(float) +
        (16ULL << 20);
    const size_t tmp_bytes =
        (nt * 512ULL + nt * nt * 256ULL) * sizeof(float) + (32ULL << 20);
    cond_arena_.reserve(cond_bytes);
    scratch_arena_.reserve(tmp_bytes);

    d_idx_emb_ = cond_arena_.alloc<float>(nb * dn_cfg_.idx_emb_dim);
    {
        size_t tot = nb * dn_cfg_.idx_emb_dim;
        cx_idx_embed_kernel<<<(tot + 255) / 256, 256, 0, stream_>>>(d_idx_emb_, N_binder, dn_cfg_.idx_emb_dim);
    }

    d_target_seq_rep_ = nullptr;
    d_target_lr_pair_ = nullptr;
    d_target_bb4_ = nullptr;
    d_target_has_cb_ = nullptr;
    d_target_hs_ = nullptr;

    if (cur_n_target_ > 0) {
        d_target_seq_rep_ = cond_arena_.alloc<float>(nt * dn_cfg_.token_dim);
        d_target_lr_pair_ = cond_arena_.alloc<float>(nt * nt * dn_cfg_.pair_repr_dim);
        d_target_bb4_ = cond_arena_.alloc<float>(nt * 12);
        d_target_has_cb_ = cond_arena_.alloc<uint8_t>(nt);
        d_target_hs_ = cond_arena_.alloc<float>(nt);

        std::vector<float> h_bb4(nt * 12, 0.0f);
        std::vector<uint8_t> h_has_cb(nt, 0);
        for (size_t i = 0; i < nt; ++i) {
            h_has_cb[i] = target.target_mask[i * 37 + 3];
            for (int a = 0; a < 4; ++a) {
                float m = target.target_mask[i * 37 + a] ? 1.0f : 0.0f;
                for (int c = 0; c < 3; ++c) {
                    h_bb4[i * 12 + a * 3 + c] = target.x_target[(i * 37 + a) * 3 + c] * m;
                }
            }
        }
        HIP_CHECK(hipMemcpyAsync(d_target_bb4_, h_bb4.data(), h_bb4.size() * sizeof(float),
                                 hipMemcpyHostToDevice, stream_));
        HIP_CHECK(hipMemcpyAsync(d_target_has_cb_, h_has_cb.data(), h_has_cb.size() * sizeof(uint8_t),
                                 hipMemcpyHostToDevice, stream_));
        HIP_CHECK(hipMemcpyAsync(d_target_hs_, target.target_hotspot_mask.data(),
                                 nt * sizeof(float), hipMemcpyHostToDevice, stream_));

        ArenaScope sc(scratch_arena_);
        std::vector<float> h_concat = compute_target_concat_feats(target);
        float* d_concat_in = scratch_arena_.alloc<float>(h_concat.size());
        HIP_CHECK(hipMemcpyAsync(d_concat_in, h_concat.data(), h_concat.size() * sizeof(float),
                                 hipMemcpyHostToDevice, stream_));
        cx_linear_f32(cublas_, stream_, d_concat_in, dn_w_.concat_seq_w, nullptr,
                      d_target_seq_rep_, cur_n_target_, dn_cfg_.token_dim, dn_cfg_.concat_seq_in_dim);

        int32_t* d_pdb_idx = scratch_arena_.alloc<int32_t>(nt);
        int32_t* d_chains = scratch_arena_.alloc<int32_t>(nt);
        HIP_CHECK(hipMemcpyAsync(d_pdb_idx, target.target_pdb_idx.data(), nt * sizeof(int32_t),
                                 hipMemcpyHostToDevice, stream_));
        HIP_CHECK(hipMemcpyAsync(d_chains, target.target_chains.data(), nt * sizeof(int32_t),
                                 hipMemcpyHostToDevice, stream_));

        float* d_lr_raw = scratch_arena_.alloc<float>(nt * nt * dn_cfg_.concat_pair_in_dim);
        size_t nt2 = nt * nt;
        cx_build_lower_right_pair_feats_kernel<<<(nt2 + 255) / 256, 256, 0, stream_>>>(
            d_target_bb4_, d_target_has_cb_, d_pdb_idx, d_chains, d_target_hs_,
            d_lr_raw, cur_n_target_);
        cx_linear_f32(cublas_, stream_, d_lr_raw, dn_w_.concat_pair_w, nullptr,
                      d_target_lr_pair_, static_cast<int>(nt2), dn_cfg_.pair_repr_dim, dn_cfg_.concat_pair_in_dim);
    }

    HIP_CHECK(hipStreamSynchronize(stream_));
    target_ready_ = true;
}

template <typename LowT>
void ComplexaEngine::run_denoise_body_tc(int B, const typename CxLowTraits<LowT>::ShadowT& sh) {
    ArenaScope sc(scratch_arena_);
    const int N_b = cur_n_binder_;
    const int N_t = cur_n_target_;
    const int N_ext = N_b + N_t;
    const int D = dn_cfg_.token_dim;
    const int Dp = dn_cfg_.pair_repr_dim;
    const int Dc = dn_cfg_.dim_cond;
    const int H = dn_cfg_.nheads;
    const int L = dn_cfg_.nlayers;

    float* t_emb512 = scratch_arena_.alloc<float>(dn_cfg_.cond_seq_in_dim);
    cx_time_embed_pair_kernel<<<(dn_cfg_.cond_seq_in_dim + 255) / 256, 256, 0, stream_>>>(
        d_t_pair_, t_emb512, dn_cfg_.t_emb_dim);

    float* cond2 = scratch_arena_.alloc<float>(2 * Dc);
    HIP_CHECK(hipMemsetAsync(cond2, 0, 2 * Dc * sizeof(float), stream_));
    {
        ArenaScope st(scratch_arena_);
        float* c0 = scratch_arena_.alloc<float>(Dc);
        float* c1 = scratch_arena_.alloc<float>(Dc);
        cx_linear_f32(cublas_, stream_, t_emb512, dn_w_.cond_seq_w, nullptr, c0, 1, Dc, dn_cfg_.cond_seq_in_dim);
        run_cx_transition_c_f32(cublas_, stream_, c0, dn_w_.trans_c1, c1, 1, Dc, 2, scratch_arena_);
        run_cx_transition_c_f32(cublas_, stream_, c1, dn_w_.trans_c2, cond2, 1, Dc, 2, scratch_arena_);
    }

    float* seqs = scratch_arena_.alloc<float>(static_cast<size_t>(B) * N_ext * D);
    {
        ArenaScope ss(scratch_arena_);
        float* raw_seq = scratch_arena_.alloc<float>(static_cast<size_t>(B) * N_b * dn_cfg_.init_seq_in_dim);
        size_t tot_raw = static_cast<size_t>(B) * N_b * dn_cfg_.init_seq_in_dim;
        cx_build_binder_seq_feats_kernel<<<(tot_raw + 255) / 256, 256, 0, stream_>>>(
            d_xt_ca_, d_xt_lat_, d_xsc_ca_, d_xsc_lat_, d_idx_emb_, d_has_sc_, raw_seq, B, N_b);

        float* binder_s = (N_t > 0) ? scratch_arena_.alloc<float>(static_cast<size_t>(B) * N_b * D) : seqs;
        CxLowTraits<LowT>::linear_f32in(cublas_, stream_, raw_seq, sh.map(dn_w_.init_seq_w), nullptr,
                                        binder_s, B * N_b, D, dn_cfg_.init_seq_in_dim, scratch_arena_);
        if (N_t > 0) {
            size_t tot_ext = static_cast<size_t>(B) * N_ext * D;
            cx_concat_seqs_kernel<<<(tot_ext + 255) / 256, 256, 0, stream_>>>(
                binder_s, d_target_seq_rep_, seqs, B, N_b, N_t, D);
        }
    }

    float* all_bias = scratch_arena_.alloc<float>(static_cast<size_t>(B) * N_ext * N_ext * (L * H));
    {
        ArenaScope sp(scratch_arena_);
        int nb2 = B * N_b * N_b;
        float* pair_raw = scratch_arena_.alloc<float>(static_cast<size_t>(nb2) * dn_cfg_.pair_init_in_dim);
        cx_build_binder_pair_feats_kernel<<<(nb2 + 255) / 256, 256, 0, stream_>>>(
            d_xt_ca_, d_xsc_ca_, d_has_sc_, pair_raw, B, N_b);

        float* ul_pair = scratch_arena_.alloc<float>(static_cast<size_t>(nb2) * Dp);
        float* ul_tmp = scratch_arena_.alloc<float>(static_cast<size_t>(nb2) * Dp);
        CxLowTraits<LowT>::linear_f32in(cublas_, stream_, pair_raw, sh.map(dn_w_.pair_init_w), nullptr,
                                        ul_tmp, nb2, Dp, dn_cfg_.pair_init_in_dim, scratch_arena_);
        launch_layernorm_f32(ul_tmp, dn_w_.pair_init_ln_w, dn_w_.pair_init_ln_b,
                             ul_pair, nb2, Dp, kCxLnEps, stream_);

        float* pc_raw = scratch_arena_.alloc<float>(Dc);
        float* pc_ln = scratch_arena_.alloc<float>(Dc);
        float* pc_nc = scratch_arena_.alloc<float>(Dc);
        float* p_gam = scratch_arena_.alloc<float>(Dp);
        float* p_bet = scratch_arena_.alloc<float>(Dp);
        cx_linear_f32(cublas_, stream_, t_emb512, dn_w_.pair_cond_w, nullptr, pc_raw, 1, Dc, dn_cfg_.pair_cond_in_dim);
        launch_layernorm_f32(pc_raw, dn_w_.pair_cond_ln_w, dn_w_.pair_cond_ln_b, pc_ln, 1, Dc, kCxLnEps, stream_);
        launch_layernorm_f32(pc_ln, dn_w_.pair_adaln.norm_cond_w, dn_w_.pair_adaln.norm_cond_b,
                             pc_nc, 1, Dc, kCxLnEps, stream_);
        cx_linear_f32(cublas_, stream_, pc_nc, dn_w_.pair_adaln.gamma_w, dn_w_.pair_adaln.gamma_b, p_gam, 1, Dp, Dc);
        cx_linear_f32(cublas_, stream_, pc_nc, dn_w_.pair_adaln.beta_w, nullptr, p_bet, 1, Dp, Dc);
        cx_pair_bcast_adaln_f32_kernel<<<nb2, (Dp <= 128 ? 128 : 256), 0, stream_>>>(
            ul_pair, p_gam, p_bet, nb2, Dp, kCxLnEps);

        const float* pair_final = ul_pair;
        if (N_t > 0) {
            int ur_pairs = B * N_b * N_t;
            float* ur_raw = scratch_arena_.alloc<float>(static_cast<size_t>(ur_pairs) * dn_cfg_.concat_pair_in_dim);
            cx_build_upper_right_pair_feats_kernel<<<(ur_pairs + 255) / 256, 256, 0, stream_>>>(
                d_xt_ca_, d_target_bb4_, d_target_has_cb_, d_target_hs_, ur_raw, B, N_b, N_t);
            float* ur_proj = scratch_arena_.alloc<float>(static_cast<size_t>(ur_pairs) * Dp);
            CxLowTraits<LowT>::linear_f32in(cublas_, stream_, ur_raw, sh.map(dn_w_.concat_pair_w), nullptr,
                                            ur_proj, ur_pairs, Dp, dn_cfg_.concat_pair_in_dim, scratch_arena_);
            float* ext_pair = scratch_arena_.alloc<float>(static_cast<size_t>(B) * N_ext * N_ext * Dp);
            size_t tot_ep = static_cast<size_t>(B) * N_ext * N_ext * Dp;
            cx_assemble_ext_pair_kernel<<<(tot_ep + 255) / 256, 256, 0, stream_>>>(
                ul_pair, ur_proj, d_target_lr_pair_, ext_pair, B, N_b, N_t, Dp);
            pair_final = ext_pair;
        }

        compute_all_layer_biases_tc<LowT>(cublas_, stream_, pair_final, dn_folded_bias_, all_bias,
                                          B * N_ext * N_ext, scratch_arena_);
    }

    for (int l = 0; l < L; ++l) {
        run_cx_block_tc<LowT>(cublas_, stream_, seqs, all_bias, cond2, dn_w_.layers[l], sh,
                              B, N_ext, N_b, D, H, Dc, L * H, l * H, scratch_arena_);
    }

    const float* binder_out = seqs;
    if (N_t > 0) {
        float* sliced = scratch_arena_.alloc<float>(static_cast<size_t>(B) * N_b * D);
        size_t tot_sl = static_cast<size_t>(B) * N_b * D;
        cx_slice_binder_kernel<<<(tot_sl + 255) / 256, 256, 0, stream_>>>(seqs, sliced, B, N_ext, N_b, D);
        binder_out = sliced;
    }

    int rows_b = B * N_b;
    float* ln_ca = scratch_arena_.alloc<float>(static_cast<size_t>(rows_b) * D);
    float* ln_lat = scratch_arena_.alloc<float>(static_cast<size_t>(rows_b) * D);
    launch_layernorm_f32(binder_out, dn_w_.ca_ln_w, dn_w_.ca_ln_b, ln_ca, rows_b, D, kCxLnEps, stream_);
    launch_layernorm_f32(binder_out, dn_w_.lat_ln_w, dn_w_.lat_ln_b, ln_lat, rows_b, D, kCxLnEps, stream_);
    cx_linear_f32(cublas_, stream_, ln_ca, dn_w_.ca_w, nullptr, d_v_ca_, rows_b, 3, D);
    cx_linear_f32(cublas_, stream_, ln_lat, dn_w_.lat_w, nullptr, d_v_lat_, rows_b, dn_cfg_.latent_dim, D);
}

void ComplexaEngine::run_denoise_body(int B) {
    if (fast_mode_) {
        if (use_fp16_fast_) run_denoise_body_tc<__half>(B, dn_fp16_);
        else run_denoise_body_tc<__hip_bfloat16>(B, dn_bf16_);
        return;
    }

    ArenaScope sc(scratch_arena_);
    const int N_b = cur_n_binder_;
    const int N_t = cur_n_target_;
    const int N_ext = N_b + N_t;
    const int D = dn_cfg_.token_dim;
    const int Dp = dn_cfg_.pair_repr_dim;
    const int Dc = dn_cfg_.dim_cond;
    const int H = dn_cfg_.nheads;
    const int L = dn_cfg_.nlayers;

    float* t_emb512 = scratch_arena_.alloc<float>(dn_cfg_.cond_seq_in_dim);
    cx_time_embed_pair_kernel<<<(dn_cfg_.cond_seq_in_dim + 255) / 256, 256, 0, stream_>>>(
        d_t_pair_, t_emb512, dn_cfg_.t_emb_dim);

    float* cond2 = scratch_arena_.alloc<float>(2 * Dc);
    HIP_CHECK(hipMemsetAsync(cond2, 0, 2 * Dc * sizeof(float), stream_));
    {
        ArenaScope st(scratch_arena_);
        float* c0 = scratch_arena_.alloc<float>(Dc);
        float* c1 = scratch_arena_.alloc<float>(Dc);
        cx_linear_f32(cublas_, stream_, t_emb512, dn_w_.cond_seq_w, nullptr, c0, 1, Dc, dn_cfg_.cond_seq_in_dim);
        run_cx_transition_c_f32(cublas_, stream_, c0, dn_w_.trans_c1, c1, 1, Dc, 2, scratch_arena_);
        run_cx_transition_c_f32(cublas_, stream_, c1, dn_w_.trans_c2, cond2, 1, Dc, 2, scratch_arena_);
    }

    float* seqs = scratch_arena_.alloc<float>(static_cast<size_t>(B) * N_ext * D);
    {
        ArenaScope ss(scratch_arena_);
        float* raw_seq = scratch_arena_.alloc<float>(static_cast<size_t>(B) * N_b * dn_cfg_.init_seq_in_dim);
        size_t tot_raw = static_cast<size_t>(B) * N_b * dn_cfg_.init_seq_in_dim;
        cx_build_binder_seq_feats_kernel<<<(tot_raw + 255) / 256, 256, 0, stream_>>>(
            d_xt_ca_, d_xt_lat_, d_xsc_ca_, d_xsc_lat_, d_idx_emb_, d_has_sc_, raw_seq, B, N_b);

        float* binder_s = (N_t > 0) ? scratch_arena_.alloc<float>(static_cast<size_t>(B) * N_b * D) : seqs;
        cx_linear_f32(cublas_, stream_, raw_seq, dn_w_.init_seq_w, nullptr,
                      binder_s, B * N_b, D, dn_cfg_.init_seq_in_dim);
        if (N_t > 0) {
            size_t tot_ext = static_cast<size_t>(B) * N_ext * D;
            cx_concat_seqs_kernel<<<(tot_ext + 255) / 256, 256, 0, stream_>>>(
                binder_s, d_target_seq_rep_, seqs, B, N_b, N_t, D);
        }
    }

    float* all_bias = scratch_arena_.alloc<float>(static_cast<size_t>(B) * N_ext * N_ext * (L * H));
    {
        ArenaScope sp(scratch_arena_);
        int nb2 = B * N_b * N_b;
        float* pair_raw = scratch_arena_.alloc<float>(static_cast<size_t>(nb2) * dn_cfg_.pair_init_in_dim);
        cx_build_binder_pair_feats_kernel<<<(nb2 + 255) / 256, 256, 0, stream_>>>(
            d_xt_ca_, d_xsc_ca_, d_has_sc_, pair_raw, B, N_b);

        float* ul_pair = scratch_arena_.alloc<float>(static_cast<size_t>(nb2) * Dp);
        float* ul_tmp = scratch_arena_.alloc<float>(static_cast<size_t>(nb2) * Dp);
        cx_linear_f32(cublas_, stream_, pair_raw, dn_w_.pair_init_w, nullptr,
                      ul_tmp, nb2, Dp, dn_cfg_.pair_init_in_dim);
        launch_layernorm_f32(ul_tmp, dn_w_.pair_init_ln_w, dn_w_.pair_init_ln_b,
                             ul_pair, nb2, Dp, kCxLnEps, stream_);

        float* pc_raw = scratch_arena_.alloc<float>(Dc);
        float* pc_ln = scratch_arena_.alloc<float>(Dc);
        float* pc_nc = scratch_arena_.alloc<float>(Dc);
        float* p_gam = scratch_arena_.alloc<float>(Dp);
        float* p_bet = scratch_arena_.alloc<float>(Dp);
        cx_linear_f32(cublas_, stream_, t_emb512, dn_w_.pair_cond_w, nullptr, pc_raw, 1, Dc, dn_cfg_.pair_cond_in_dim);
        launch_layernorm_f32(pc_raw, dn_w_.pair_cond_ln_w, dn_w_.pair_cond_ln_b, pc_ln, 1, Dc, kCxLnEps, stream_);
        launch_layernorm_f32(pc_ln, dn_w_.pair_adaln.norm_cond_w, dn_w_.pair_adaln.norm_cond_b,
                             pc_nc, 1, Dc, kCxLnEps, stream_);
        cx_linear_f32(cublas_, stream_, pc_nc, dn_w_.pair_adaln.gamma_w, dn_w_.pair_adaln.gamma_b, p_gam, 1, Dp, Dc);
        cx_linear_f32(cublas_, stream_, pc_nc, dn_w_.pair_adaln.beta_w, nullptr, p_bet, 1, Dp, Dc);
        cx_pair_bcast_adaln_f32_kernel<<<nb2, (Dp <= 128 ? 128 : 256), 0, stream_>>>(
            ul_pair, p_gam, p_bet, nb2, Dp, kCxLnEps);

        const float* pair_final = ul_pair;
        if (N_t > 0) {
            int ur_pairs = B * N_b * N_t;
            float* ur_raw = scratch_arena_.alloc<float>(static_cast<size_t>(ur_pairs) * dn_cfg_.concat_pair_in_dim);
            cx_build_upper_right_pair_feats_kernel<<<(ur_pairs + 255) / 256, 256, 0, stream_>>>(
                d_xt_ca_, d_target_bb4_, d_target_has_cb_, d_target_hs_, ur_raw, B, N_b, N_t);
            float* ur_proj = scratch_arena_.alloc<float>(static_cast<size_t>(ur_pairs) * Dp);
            cx_linear_f32(cublas_, stream_, ur_raw, dn_w_.concat_pair_w, nullptr,
                          ur_proj, ur_pairs, Dp, dn_cfg_.concat_pair_in_dim);
            float* ext_pair = scratch_arena_.alloc<float>(static_cast<size_t>(B) * N_ext * N_ext * Dp);
            size_t tot_ep = static_cast<size_t>(B) * N_ext * N_ext * Dp;
            cx_assemble_ext_pair_kernel<<<(tot_ep + 255) / 256, 256, 0, stream_>>>(
                ul_pair, ur_proj, d_target_lr_pair_, ext_pair, B, N_b, N_t, Dp);
            pair_final = ext_pair;
        }

        compute_all_layer_biases_f32(cublas_, stream_, pair_final, dn_folded_bias_, all_bias,
                                     B * N_ext * N_ext, scratch_arena_);
    }

    for (int l = 0; l < L; ++l) {
        run_cx_block_f32(cublas_, stream_, seqs, all_bias, cond2, dn_w_.layers[l],
                         B, N_ext, N_b, D, H, Dc, L * H, l * H, scratch_arena_);
    }

    const float* binder_out = seqs;
    if (N_t > 0) {
        float* sliced = scratch_arena_.alloc<float>(static_cast<size_t>(B) * N_b * D);
        size_t tot_sl = static_cast<size_t>(B) * N_b * D;
        cx_slice_binder_kernel<<<(tot_sl + 255) / 256, 256, 0, stream_>>>(seqs, sliced, B, N_ext, N_b, D);
        binder_out = sliced;
    }

    int rows_b = B * N_b;
    float* ln_ca = scratch_arena_.alloc<float>(static_cast<size_t>(rows_b) * D);
    float* ln_lat = scratch_arena_.alloc<float>(static_cast<size_t>(rows_b) * D);
    launch_layernorm_f32(binder_out, dn_w_.ca_ln_w, dn_w_.ca_ln_b, ln_ca, rows_b, D, kCxLnEps, stream_);
    launch_layernorm_f32(binder_out, dn_w_.lat_ln_w, dn_w_.lat_ln_b, ln_lat, rows_b, D, kCxLnEps, stream_);
    cx_linear_f32(cublas_, stream_, ln_ca, dn_w_.ca_w, nullptr, d_v_ca_, rows_b, 3, D);
    cx_linear_f32(cublas_, stream_, ln_lat, dn_w_.lat_w, nullptr, d_v_lat_, rows_b, dn_cfg_.latent_dim, D);
}

void ComplexaEngine::run_denoise_on_device(int B, bool use_cuda_graph) {
    if (!use_cuda_graph) {
        run_denoise_body(B);
        return;
    }
    GraphKey key;
    key.k0 = (1ULL << 60) | static_cast<uint64_t>(cur_n_binder_);
    key.k1 = static_cast<uint64_t>(cur_n_target_);
    key.k2 = (static_cast<uint64_t>(B) << 1) | (fast_mode_ ? 1ULL : 0ULL);
    key.k3 = cond_arena_.mapping_epoch();
    key.k4 = scratch_arena_.mapping_epoch();
    key.k5 = dn_io_epoch_;

    hipGraphExec_t exec = graph_pool_.get(key);
    if (exec) {
        HIP_CHECK(hipGraphLaunch(exec, stream_));
        return;
    }

    run_denoise_body(B);
    HIP_CHECK(hipStreamSynchronize(stream_));
    key.k4 = scratch_arena_.mapping_epoch();
    if ((exec = graph_pool_.get(key)) != nullptr) {
        HIP_CHECK(hipGraphLaunch(exec, stream_));
        return;
    }

    hipGraph_t graph = nullptr;
    {
        StreamCaptureGuard cap(stream_);
        run_denoise_body(B);
        cap.end(&graph);
    }
    hipGraphExec_t new_exec = nullptr;
    HIP_CHECK(hipGraphInstantiate(&new_exec, graph, nullptr, nullptr, 0));
    graph_pool_.put(key, graph, new_exec);
}

void ComplexaEngine::denoise_step(int B,
                                  const float* xt_ca_host,
                                  const float* xt_lat_host,
                                  const float* xsc_ca_host,
                                  const float* xsc_lat_host,
                                  float t_ca,
                                  float t_lat,
                                  bool has_sc,
                                  ComplexaDebugDump& out,
                                  bool use_cuda_graph) {
    if (!target_ready_) throw std::runtime_error("denoise_step called before prepare_target");
    if (B <= 0) throw std::runtime_error("B must be > 0");
    ensure_denoise_io(B, cur_n_binder_);

    size_t bn = static_cast<size_t>(B) * cur_n_binder_;
    HIP_CHECK(hipMemcpyAsync(d_xt_ca_, xt_ca_host, bn * 3 * sizeof(float), hipMemcpyHostToDevice, stream_));
    HIP_CHECK(hipMemcpyAsync(d_xt_lat_, xt_lat_host, bn * dn_cfg_.latent_dim * sizeof(float), hipMemcpyHostToDevice, stream_));
    if (has_sc && xsc_ca_host && xsc_lat_host) {
        HIP_CHECK(hipMemcpyAsync(d_xsc_ca_, xsc_ca_host, bn * 3 * sizeof(float), hipMemcpyHostToDevice, stream_));
        HIP_CHECK(hipMemcpyAsync(d_xsc_lat_, xsc_lat_host, bn * dn_cfg_.latent_dim * sizeof(float), hipMemcpyHostToDevice, stream_));
    } else {
        HIP_CHECK(hipMemsetAsync(d_xsc_ca_, 0, bn * 3 * sizeof(float), stream_));
        HIP_CHECK(hipMemsetAsync(d_xsc_lat_, 0, bn * dn_cfg_.latent_dim * sizeof(float), stream_));
    }
    float t_pair[2] = {t_ca, t_lat};
    int32_t hsc = has_sc ? 1 : 0;
    HIP_CHECK(hipMemcpyAsync(d_t_pair_, t_pair, 2 * sizeof(float), hipMemcpyHostToDevice, stream_));
    HIP_CHECK(hipMemcpyAsync(d_has_sc_, &hsc, sizeof(int32_t), hipMemcpyHostToDevice, stream_));

    run_denoise_on_device(B, use_cuda_graph);

    out.v_ca.resize(bn * 3);
    out.v_latents.resize(bn * dn_cfg_.latent_dim);
    HIP_CHECK(hipMemcpyAsync(out.v_ca.data(), d_v_ca_, out.v_ca.size() * sizeof(float), hipMemcpyDeviceToHost, stream_));
    HIP_CHECK(hipMemcpyAsync(out.v_latents.data(), d_v_lat_, out.v_latents.size() * sizeof(float), hipMemcpyDeviceToHost, stream_));
    HIP_CHECK(hipStreamSynchronize(stream_));
}

template <typename LowT>
void ComplexaEngine::run_decode_body_tc(int B, int N, const typename CxLowTraits<LowT>::ShadowT& sh) {
    ArenaScope sc(scratch_arena_);
    const int D = dec_cfg_.token_dim;
    const int Dp = dec_cfg_.pair_repr_dim;
    const int Dc = dec_cfg_.dim_cond;
    const int H = dec_cfg_.nheads;
    const int L = dec_cfg_.nlayers;

    float* cond2 = scratch_arena_.alloc<float>(2 * Dc);
    HIP_CHECK(hipMemsetAsync(cond2, 0, 2 * Dc * sizeof(float), stream_));

    float* seqs = scratch_arena_.alloc<float>(static_cast<size_t>(B) * N * D);
    {
        ArenaScope ss(scratch_arena_);
        int in_d = 3 + dec_cfg_.latent_dim;
        float* raw_s = scratch_arena_.alloc<float>(static_cast<size_t>(B) * N * in_d);
        size_t tot = static_cast<size_t>(B) * N * in_d;
        cx_build_decoder_seq_feats_kernel<<<(tot + 255) / 256, 256, 0, stream_>>>(
            d_dec_ca_, d_dec_lat_, raw_s, B, N, dec_cfg_.latent_dim);
        cx_linear_f32(cublas_, stream_, raw_s, dec_w_.init_seq_w, nullptr, seqs, B * N, D, in_d);
    }

    float* all_bias = scratch_arena_.alloc<float>(static_cast<size_t>(B) * N * N * (L * H));
    {
        ArenaScope sp(scratch_arena_);
        int n2 = B * N * N;
        float* raw_p = scratch_arena_.alloc<float>(static_cast<size_t>(n2) * 157);
        cx_build_decoder_pair_feats_kernel<<<(n2 + 255) / 256, 256, 0, stream_>>>(d_dec_ca_, raw_p, B, N);
        float* pair_rep = scratch_arena_.alloc<float>(static_cast<size_t>(n2) * Dp);
        CxLowTraits<LowT>::linear_f32in(cublas_, stream_, raw_p, sh.map(dec_w_.pair_init_w), nullptr,
                                        pair_rep, n2, Dp, 157, scratch_arena_);
        compute_all_layer_biases_tc<LowT>(cublas_, stream_, pair_rep, dec_folded_bias_, all_bias,
                                          n2, scratch_arena_);
    }

    for (int l = 0; l < L; ++l) {
        run_cx_block_tc<LowT>(cublas_, stream_, seqs, all_bias, cond2, dec_w_.layers[l], sh,
                              B, N, N, D, H, Dc, L * H, l * H, scratch_arena_);
    }

    int rows = B * N;
    float* ln_l = scratch_arena_.alloc<float>(static_cast<size_t>(rows) * D);
    float* ln_s = scratch_arena_.alloc<float>(static_cast<size_t>(rows) * D);
    launch_layernorm_f32(seqs, dec_w_.logit_ln_w, dec_w_.logit_ln_b, ln_l, rows, D, kCxLnEps, stream_);
    launch_layernorm_f32(seqs, dec_w_.struct_ln_w, dec_w_.struct_ln_b, ln_s, rows, D, kCxLnEps, stream_);
    cx_linear_f32(cublas_, stream_, ln_l, dec_w_.logit_w, nullptr, d_dec_logits_, rows, 20, D);
    cx_linear_f32(cublas_, stream_, ln_s, dec_w_.struct_w, nullptr, d_dec_coors_, rows, 111, D);

    size_t tot_c = static_cast<size_t>(rows) * 111;
    cx_decoder_rel_to_abs_kernel<<<(tot_c + 255) / 256, 256, 0, stream_>>>(
        d_dec_coors_, d_dec_ca_, B, N, dec_cfg_.abs_coors);
}

void ComplexaEngine::run_decode_body(int B, int N) {
    if (fast_mode_) {
        if (use_fp16_fast_) run_decode_body_tc<__half>(B, N, dec_fp16_);
        else run_decode_body_tc<__hip_bfloat16>(B, N, dec_bf16_);
        return;
    }

    ArenaScope sc(scratch_arena_);
    const int D = dec_cfg_.token_dim;
    const int Dp = dec_cfg_.pair_repr_dim;
    const int Dc = dec_cfg_.dim_cond;
    const int H = dec_cfg_.nheads;
    const int L = dec_cfg_.nlayers;

    float* cond2 = scratch_arena_.alloc<float>(2 * Dc);
    HIP_CHECK(hipMemsetAsync(cond2, 0, 2 * Dc * sizeof(float), stream_));

    float* seqs = scratch_arena_.alloc<float>(static_cast<size_t>(B) * N * D);
    {
        ArenaScope ss(scratch_arena_);
        int in_d = 3 + dec_cfg_.latent_dim;
        float* raw_s = scratch_arena_.alloc<float>(static_cast<size_t>(B) * N * in_d);
        size_t tot = static_cast<size_t>(B) * N * in_d;
        cx_build_decoder_seq_feats_kernel<<<(tot + 255) / 256, 256, 0, stream_>>>(
            d_dec_ca_, d_dec_lat_, raw_s, B, N, dec_cfg_.latent_dim);
        cx_linear_f32(cublas_, stream_, raw_s, dec_w_.init_seq_w, nullptr, seqs, B * N, D, in_d);
    }

    float* all_bias = scratch_arena_.alloc<float>(static_cast<size_t>(B) * N * N * (L * H));
    {
        ArenaScope sp(scratch_arena_);
        int n2 = B * N * N;
        float* raw_p = scratch_arena_.alloc<float>(static_cast<size_t>(n2) * 157);
        cx_build_decoder_pair_feats_kernel<<<(n2 + 255) / 256, 256, 0, stream_>>>(d_dec_ca_, raw_p, B, N);
        float* pair_rep = scratch_arena_.alloc<float>(static_cast<size_t>(n2) * Dp);
        cx_linear_f32(cublas_, stream_, raw_p, dec_w_.pair_init_w, nullptr, pair_rep, n2, Dp, 157);
        compute_all_layer_biases_f32(cublas_, stream_, pair_rep, dec_folded_bias_, all_bias,
                                     n2, scratch_arena_);
    }

    for (int l = 0; l < L; ++l) {
        run_cx_block_f32(cublas_, stream_, seqs, all_bias, cond2, dec_w_.layers[l],
                         B, N, N, D, H, Dc, L * H, l * H, scratch_arena_);
    }

    int rows = B * N;
    float* ln_l = scratch_arena_.alloc<float>(static_cast<size_t>(rows) * D);
    float* ln_s = scratch_arena_.alloc<float>(static_cast<size_t>(rows) * D);
    launch_layernorm_f32(seqs, dec_w_.logit_ln_w, dec_w_.logit_ln_b, ln_l, rows, D, kCxLnEps, stream_);
    launch_layernorm_f32(seqs, dec_w_.struct_ln_w, dec_w_.struct_ln_b, ln_s, rows, D, kCxLnEps, stream_);
    cx_linear_f32(cublas_, stream_, ln_l, dec_w_.logit_w, nullptr, d_dec_logits_, rows, 20, D);
    cx_linear_f32(cublas_, stream_, ln_s, dec_w_.struct_w, nullptr, d_dec_coors_, rows, 111, D);

    size_t tot_c = static_cast<size_t>(rows) * 111;
    cx_decoder_rel_to_abs_kernel<<<(tot_c + 255) / 256, 256, 0, stream_>>>(
        d_dec_coors_, d_dec_ca_, B, N, dec_cfg_.abs_coors);
}

void ComplexaEngine::run_decode_on_device(int B, int N, bool use_cuda_graph) {
    if (!use_cuda_graph) {
        run_decode_body(B, N);
        return;
    }
    GraphKey key;
    key.k0 = (2ULL << 60) | static_cast<uint64_t>(N);
    key.k1 = 0;
    key.k2 = (static_cast<uint64_t>(B) << 1) | (fast_mode_ ? 1ULL : 0ULL);
    key.k3 = 0;
    key.k4 = scratch_arena_.mapping_epoch();
    key.k5 = dec_io_epoch_;

    hipGraphExec_t exec = graph_pool_.get(key);
    if (exec) {
        HIP_CHECK(hipGraphLaunch(exec, stream_));
        return;
    }
    run_decode_body(B, N);
    HIP_CHECK(hipStreamSynchronize(stream_));
    key.k4 = scratch_arena_.mapping_epoch();
    if ((exec = graph_pool_.get(key)) != nullptr) {
        HIP_CHECK(hipGraphLaunch(exec, stream_));
        return;
    }
    hipGraph_t graph = nullptr;
    {
        StreamCaptureGuard cap(stream_);
        run_decode_body(B, N);
        cap.end(&graph);
    }
    hipGraphExec_t new_exec = nullptr;
    HIP_CHECK(hipGraphInstantiate(&new_exec, graph, nullptr, nullptr, 0));
    graph_pool_.put(key, graph, new_exec);
}

void ComplexaEngine::decode(int B, int N,
                            const float* ca_nm_host,
                            const float* z_lat_host,
                            ComplexaDecodeOutput& out,
                            bool use_cuda_graph) {
    if (!has_decoder_) throw std::runtime_error("AE decoder weights not loaded");
    if (B <= 0 || N <= 0) throw std::runtime_error("decode requires B > 0 and N > 0");
    ensure_decode_io(B, N);

    size_t bn = static_cast<size_t>(B) * N;
    HIP_CHECK(hipMemcpyAsync(d_dec_ca_, ca_nm_host, bn * 3 * sizeof(float), hipMemcpyHostToDevice, stream_));
    HIP_CHECK(hipMemcpyAsync(d_dec_lat_, z_lat_host, bn * dec_cfg_.latent_dim * sizeof(float), hipMemcpyHostToDevice, stream_));
    run_decode_on_device(B, N, use_cuda_graph);

    out.B = B;
    out.N = N;
    out.coors_nm.resize(bn * 37 * 3);
    out.seq_logits.resize(bn * 20);
    HIP_CHECK(hipMemcpyAsync(out.coors_nm.data(), d_dec_coors_, out.coors_nm.size() * sizeof(float),
                             hipMemcpyDeviceToHost, stream_));
    HIP_CHECK(hipMemcpyAsync(out.seq_logits.data(), d_dec_logits_, out.seq_logits.size() * sizeof(float),
                             hipMemcpyDeviceToHost, stream_));
    HIP_CHECK(hipStreamSynchronize(stream_));

    out.aatype_max.resize(bn);
    out.sequences.assign(static_cast<size_t>(B), std::string(static_cast<size_t>(N), 'A'));
    for (int b = 0; b < B; ++b) {
        for (int i = 0; i < N; ++i) {
            const float* lp = out.seq_logits.data() + (static_cast<size_t>(b) * N + i) * 20;
            int best = 0;
            for (int k = 1; k < 20; ++k) if (lp[k] > lp[best]) best = k;
            out.aatype_max[static_cast<size_t>(b) * N + i] = best;
            out.sequences[b][i] = kOpenFoldAA1[best];
        }
    }
}

void ComplexaEngine::sample_and_decode(int N_binder,
                                       const ComplexaSamplerParams& params,
                                       std::vector<float>& out_ca_nm,
                                       std::vector<float>& out_latents,
                                       ComplexaDecodeOutput* out_decoded,
                                       bool use_cuda_graph,
                                       const float* init_ca_host,
                                       const float* init_lat_host) {
    if (!target_ready_ || cur_n_binder_ != N_binder) {
        throw std::runtime_error("sample_and_decode: call prepare_target(..., N_binder) first");
    }
    if (params.n_steps <= 0 || params.n_samples <= 0) {
        throw std::runtime_error("n_steps and n_samples must be > 0");
    }

    auto ts_ca = build_flow_schedule(params.bb_ca, params.n_steps);
    auto ts_lat = build_flow_schedule(params.local_latents, params.n_steps);
    auto gt_ca = build_gt_schedule(params.bb_ca, ts_ca);
    auto gt_lat = build_gt_schedule(params.local_latents, ts_lat);

    int mode_ca = (params.bb_ca.sampling_mode == "vf") ? 0 : 1;
    int mode_lat = (params.local_latents.sampling_mode == "vf") ? 0 : 1;

    const size_t ca_stride = static_cast<size_t>(N_binder) * 3;
    const size_t lat_stride = static_cast<size_t>(N_binder) * dn_cfg_.latent_dim;
    out_ca_nm.resize(static_cast<size_t>(params.n_samples) * ca_stride);
    out_latents.resize(static_cast<size_t>(params.n_samples) * lat_stride);

    int chunk_max = std::max(1, params.batch_chunk);
    int done = 0;
    while (done < params.n_samples) {
        int cur_b = std::min(chunk_max, params.n_samples - done);
        ensure_denoise_io(cur_b, N_binder);

        size_t tot_ca = static_cast<size_t>(cur_b) * ca_stride;
        size_t tot_lat = static_cast<size_t>(cur_b) * lat_stride;
        uint64_t chunk_seed = params.seed + static_cast<uint64_t>(done) * 0x9E3779B97F4A7C15ULL;

        if (init_ca_host && init_lat_host) {
            HIP_CHECK(hipMemcpyAsync(d_xt_ca_, init_ca_host + static_cast<size_t>(done) * ca_stride,
                                     tot_ca * sizeof(float), hipMemcpyHostToDevice, stream_));
            HIP_CHECK(hipMemcpyAsync(d_xt_lat_, init_lat_host + static_cast<size_t>(done) * lat_stride,
                                     tot_lat * sizeof(float), hipMemcpyHostToDevice, stream_));
        } else {
            size_t n4_ca = (tot_ca + 3) / 4;
            size_t n4_lat = (tot_lat + 3) / 4;
            cx_fill_normal_kernel<<<(n4_ca + 255) / 256, 256, 0, stream_>>>(
                d_xt_ca_, tot_ca, chunk_seed, static_cast<uint32_t>(done), 0x1001u);
            if (cur_n_target_ == 0) {
                cx_zero_com_3d_kernel<<<cur_b, 256, 0, stream_>>>(d_xt_ca_, cur_b, N_binder);
            }
            cx_fill_normal_kernel<<<(n4_lat + 255) / 256, 256, 0, stream_>>>(
                d_xt_lat_, tot_lat, chunk_seed, static_cast<uint32_t>(done), 0x1002u);
        }

        HIP_CHECK(hipMemsetAsync(d_xsc_ca_, 0, tot_ca * sizeof(float), stream_));
        HIP_CHECK(hipMemsetAsync(d_xsc_lat_, 0, tot_lat * sizeof(float), stream_));

        for (int step = 0; step < params.n_steps; ++step) {
            float t_pair[2] = {ts_ca[step], ts_lat[step]};
            int32_t hsc = (step > 0 && params.self_cond) ? 1 : 0;
            HIP_CHECK(hipMemcpyAsync(d_t_pair_, t_pair, 2 * sizeof(float), hipMemcpyHostToDevice, stream_));
            HIP_CHECK(hipMemcpyAsync(d_has_sc_, &hsc, sizeof(int32_t), hipMemcpyHostToDevice, stream_));

            run_denoise_on_device(cur_b, use_cuda_graph);

            float dt_ca = ts_ca[step + 1] - ts_ca[step];
            float dt_lat = ts_lat[step + 1] - ts_lat[step];
            size_t n4_ca = (tot_ca + 3) / 4;
            size_t n4_lat = (tot_lat + 3) / 4;

            cx_flow_step_kernel<<<(n4_ca + 255) / 256, 256, 0, stream_>>>(
                d_xt_ca_, d_v_ca_, params.self_cond ? d_xsc_ca_ : nullptr,
                tot_ca, ts_ca[step], dt_ca, gt_ca[step],
                mode_ca, params.bb_ca.sc_scale_noise, params.bb_ca.t_lim_ode,
                chunk_seed, static_cast<uint32_t>(step), 0x2001u);
            if (params.bb_ca.center_every_step) {
                cx_zero_com_3d_kernel<<<cur_b, 256, 0, stream_>>>(d_xt_ca_, cur_b, N_binder);
            }

            cx_flow_step_kernel<<<(n4_lat + 255) / 256, 256, 0, stream_>>>(
                d_xt_lat_, d_v_lat_, params.self_cond ? d_xsc_lat_ : nullptr,
                tot_lat, ts_lat[step], dt_lat, gt_lat[step],
                mode_lat, params.local_latents.sc_scale_noise, params.local_latents.t_lim_ode,
                chunk_seed, static_cast<uint32_t>(step), 0x2002u);
        }

        HIP_CHECK(hipMemcpyAsync(out_ca_nm.data() + static_cast<size_t>(done) * ca_stride,
                                 d_xt_ca_, tot_ca * sizeof(float), hipMemcpyDeviceToHost, stream_));
        HIP_CHECK(hipMemcpyAsync(out_latents.data() + static_cast<size_t>(done) * lat_stride,
                                 d_xt_lat_, tot_lat * sizeof(float), hipMemcpyDeviceToHost, stream_));
        HIP_CHECK(hipStreamSynchronize(stream_));
        done += cur_b;
    }

    if (out_decoded && has_decoder_) {
        out_decoded->B = params.n_samples;
        out_decoded->N = N_binder;
        out_decoded->coors_nm.resize(static_cast<size_t>(params.n_samples) * N_binder * 37 * 3);
        out_decoded->seq_logits.resize(static_cast<size_t>(params.n_samples) * N_binder * 20);
        out_decoded->aatype_max.resize(static_cast<size_t>(params.n_samples) * N_binder);
        out_decoded->sequences.resize(static_cast<size_t>(params.n_samples));

        int dec_done = 0;
        while (dec_done < params.n_samples) {
            int cur_b = std::min(chunk_max, params.n_samples - dec_done);
            ComplexaDecodeOutput chunk_out;
            decode(cur_b, N_binder,
                   out_ca_nm.data() + static_cast<size_t>(dec_done) * ca_stride,
                   out_latents.data() + static_cast<size_t>(dec_done) * lat_stride,
                   chunk_out, use_cuda_graph);
            std::copy(chunk_out.coors_nm.begin(), chunk_out.coors_nm.end(),
                      out_decoded->coors_nm.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(dec_done) * N_binder * 111));
            std::copy(chunk_out.seq_logits.begin(), chunk_out.seq_logits.end(),
                      out_decoded->seq_logits.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(dec_done) * N_binder * 20));
            std::copy(chunk_out.aatype_max.begin(), chunk_out.aatype_max.end(),
                      out_decoded->aatype_max.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(dec_done) * N_binder));
            for (int k = 0; k < cur_b; ++k) out_decoded->sequences[dec_done + k] = std::move(chunk_out.sequences[k]);
            dec_done += cur_b;
        }
    }
}

size_t ComplexaEngine::trim_scratch() {
    graph_pool_.clear();
    target_ready_ = false;
    cond_arena_.reset();
    scratch_arena_.reset();
    return cond_arena_.trim_physical(0) + scratch_arena_.trim_physical(0);
}

VmmStats ComplexaEngine::vmm_stats() const {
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

}  // namespace complexa
}  // namespace vprot
