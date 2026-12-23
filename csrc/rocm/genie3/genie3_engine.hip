#include "genie3_engine.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>

namespace vprot {
namespace genie3 {

namespace {

constexpr int kSolverChunkMax = 31291; // matches affine_utils.py:457

__global__ void build_padded_masks_kernel(
    const int32_t* __restrict__ token_mask,
    const int32_t* __restrict__ struct_frame_mask,
    float* __restrict__ mask_g,      // [N + G]
    float* __restrict__ pair_mask_g, // [(N + G)^2]
    float* __restrict__ sfm_f32,     // [N]
    int N, int G) {
    int N_g = N + G;
    int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < N) {
        sfm_f32[idx] = (struct_frame_mask[idx] != 0) ? 1.0f : 0.0f;
    }
    if (idx < N_g) {
        mask_g[idx] = (idx < G) ? 1.0f : ((token_mask[idx - G] != 0) ? 1.0f : 0.0f);
    }
    if (idx < N_g * N_g) {
        int i = idx / N_g;
        int j = idx - i * N_g;
        float mi = (i < G) ? 1.0f : ((token_mask[i - G] != 0) ? 1.0f : 0.0f);
        float mj = (j < G) ? 1.0f : ((token_mask[j - G] != 0) ? 1.0f : 0.0f);
        pair_mask_g[idx] = mi * mj;
    }
}

__global__ void mask_cond_coords_kernel(
    const float* __restrict__ gt_pos,
    const int32_t* __restrict__ cond_struct_mask,
    float* __restrict__ out,
    int N) {
    int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= N * 3) return;
    int tok = idx / 3;
    out[idx] = (cond_struct_mask[tok] != 0) ? gt_pos[idx] : 0.0f;
}

__global__ void split_frames_for_dump_kernel(
    const float* __restrict__ frames, // [BN, 12]
    float* __restrict__ rots_out,     // [BN, 9]
    float* __restrict__ trans_out,    // [BN, 3]
    size_t BN) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= BN) return;
    const float* f = frames + idx * 12;
    for (int k = 0; k < 9; ++k) rots_out[idx * 9 + k] = f[k];
    for (int k = 0; k < 3; ++k) trans_out[idx * 3 + k] = f[9 + k];
}

} // namespace

// ============================================================================
// Lifecycle & Schedule Setup
// ============================================================================

Genie3Engine::Genie3Engine() : graph_pool_(16) {
    HIP_CHECK(hipStreamCreate(&stream_));
    ROCBLAS_CHECK(rocblas_create_handle(&cublas_));
    ROCBLAS_CHECK(rocblas_set_atomics_mode(cublas_, rocblas_atomics_not_allowed));
    ROCBLAS_CHECK(rocblas_set_stream(cublas_, stream_));

    const char* env_syevj = std::getenv("VPROT_GENIE3_SYEVJ");
    use_syevj_ = (env_syevj && std::atoi(env_syevj) != 0);

    HIP_CHECK(hipMalloc(&d_t_int_, sizeof(int32_t)));
}

Genie3Engine::~Genie3Engine() {
    graph_pool_.clear();
    if (d_t_int_) (void)hipFree(d_t_int_);
    if (d_io_frames_) (void)hipFree(d_io_frames_);
    if (d_io_frames_work_) (void)hipFree(d_io_frames_work_);
    if (d_io_quats_) (void)hipFree(d_io_quats_);
    if (d_io_xl_out_) (void)hipFree(d_io_xl_out_);
    if (d_io_ai_out_) (void)hipFree(d_io_ai_out_);
    if (d_solver_K_) (void)hipFree(d_solver_K_);
    if (d_solver_W_) (void)hipFree(d_solver_W_);
    if (d_solver_E_) (void)hipFree(d_solver_E_);
    if (d_solver_res_) (void)hipFree(d_solver_res_);
    if (d_solver_nsweeps_) (void)hipFree(d_solver_nsweeps_);
    if (d_solver_info_) (void)hipFree(d_solver_info_);
    cond_arena_.release();
    scratch_arena_.release();
    weights_.clear();
    if (cublas_) (void)rocblas_destroy_handle(cublas_);
    if (stream_) (void)hipStreamDestroy(stream_);
}

void Genie3Engine::init_schedule() {
    const int T = weights_.cfg.n_timestep; // 1000
    const int steps = T + 1;               // 1001
    constexpr double kPi = 3.14159265358979323846;

    std::vector<double> ac_raw(steps);
    for (int i = 0; i < steps; ++i) {
        double c = std::cos((static_cast<double>(i) / static_cast<double>(steps)) * kPi * 0.5);
        ac_raw[i] = c * c;
    }
    double ac0 = ac_raw[0];
    for (int i = 0; i < steps; ++i) ac_raw[i] /= ac0;

    sched_.betas.resize(steps);
    sched_.betas[0] = 0.0f;
    for (int i = 0; i < T; ++i) {
        double b = 1.0 - (ac_raw[i + 1] / ac_raw[i]);
        b = std::max(0.0, std::min(0.999, b));
        sched_.betas[i + 1] = static_cast<float>(b);
    }

    sched_.alphas.resize(steps);
    sched_.alphas_cumprod.resize(steps);
    sched_.one_minus_ac.resize(steps);
    sched_.sqrt_betas.resize(steps);
    sched_.sqrt_alphas.resize(steps);
    sched_.sqrt_ac.resize(steps);
    sched_.sqrt_1m_ac.resize(steps);

    double cum = 1.0;
    for (int i = 0; i < steps; ++i) {
        float a = 1.0f - sched_.betas[i];
        sched_.alphas[i] = a;
        cum *= static_cast<double>(a);
        float ac = static_cast<float>(cum);
        sched_.alphas_cumprod[i] = ac;
        sched_.one_minus_ac[i] = 1.0f - ac;
        sched_.sqrt_betas[i] = std::sqrt(sched_.betas[i]);
        sched_.sqrt_alphas[i] = std::sqrt(a);
        sched_.sqrt_ac[i] = std::sqrt(ac);
        sched_.sqrt_1m_ac[i] = std::sqrt(1.0f - ac);
    }
}

size_t Genie3Engine::estimate_denoiser_scratch(int B, int N) const {
    const int N_g = N + weights_.cfg.n_global_token;
    const size_t BNg2 = static_cast<size_t>(B) * N_g * N_g;
    const size_t BNg = static_cast<size_t>(B) * N_g;
    const size_t BNN = static_cast<size_t>(B) * N * N;
    // Generous upper bound covering pair TriMul (12*BNg2*128), IPA, K_all chunking, and casts
    size_t est = (BNg2 * 128 * 14 + BNg * 12 * N_g + BNg * 8192 + BNN * 20) * sizeof(float)
               + (24ULL << 20);
    return est;
}

void Genie3Engine::load_weights(const std::string& weights_path, bool fast_mode) {
    graph_pool_.clear();
    fast_mode_ = fast_mode;
    weights_.load(weights_path, fast_mode_, stream_);
    init_schedule();
    cond_arena_.reserve(4ULL << 20);
    scratch_arena_.reserve(8ULL << 20);
}

VmmStats Genie3Engine::vmm_stats() const {
    VmmStats c = cond_arena_.stats();
    VmmStats s = scratch_arena_.stats();
    VmmStats out = s;
    out.vmm_active = c.vmm_active || s.vmm_active;
    out.va_reserved_bytes = c.va_reserved_bytes + s.va_reserved_bytes;
    out.physical_mapped_bytes = c.physical_mapped_bytes + s.physical_mapped_bytes;
    out.current_used_bytes = c.current_used_bytes + s.current_used_bytes;
    out.peak_used_bytes = c.peak_used_bytes + s.peak_used_bytes;
    out.num_chunks = c.num_chunks + s.num_chunks;
    out.grow_events = c.grow_events + s.grow_events;
    out.trim_events = c.trim_events + s.trim_events;
    return out;
}

double Genie3Engine::trim() {
    HIP_CHECK(hipStreamSynchronize(stream_));
    graph_pool_.clear();
    cur_N_ = 0;
    ++cond_epoch_;

    size_t freed_extra = 0;
    auto free_ptr = [&](auto*& p, size_t bytes) {
        if (p) { (void)hipFree(p); p = nullptr; freed_extra += bytes; }
    };
    if (io_cap_B_ > 0 && io_cap_N_ > 0) {
        size_t BN = static_cast<size_t>(io_cap_B_) * io_cap_N_;
        size_t BNN = BN * io_cap_N_;
        free_ptr(d_io_frames_, BN * 12 * sizeof(float));
        free_ptr(d_io_frames_work_, BN * 12 * sizeof(float));
        free_ptr(d_io_quats_, BNN * 4 * sizeof(float));
        free_ptr(d_io_xl_out_, BN * 3 * sizeof(float));
        free_ptr(d_io_ai_out_, BN * 20 * sizeof(float));
        io_cap_B_ = 0;
        io_cap_N_ = 0;
        ++io_epoch_;
    }
    if (solver_max_M_ > 0) {
        size_t M = static_cast<size_t>(solver_max_M_);
        free_ptr(d_solver_K_, M * 16 * sizeof(float));
        free_ptr(d_solver_W_, M * 4 * sizeof(float));
        free_ptr(d_solver_E_, M * 4 * sizeof(float));
        free_ptr(d_solver_res_, M * sizeof(float));
        free_ptr(d_solver_nsweeps_, M * sizeof(rocblas_int));
        free_ptr(d_solver_info_, M * sizeof(rocblas_int));
        solver_max_M_ = 0;
    }

    cond_arena_.reset();
    scratch_arena_.reset();
    size_t reclaimed = cond_arena_.trim_physical(0) + scratch_arena_.trim_physical(0) + freed_extra;
    return static_cast<double>(reclaimed) / (1024.0 * 1024.0);
}

// ============================================================================
// rocSOLVER Batched 4x4 eigh -> Quaternion
// ============================================================================

void Genie3Engine::ensure_solver_work(int chunk_M) {
    if (chunk_M <= solver_max_M_) return;
    if (d_solver_K_) { (void)hipFree(d_solver_K_); d_solver_K_ = nullptr; }
    if (d_solver_W_) { (void)hipFree(d_solver_W_); d_solver_W_ = nullptr; }
    if (d_solver_E_) { (void)hipFree(d_solver_E_); d_solver_E_ = nullptr; }
    if (d_solver_res_) { (void)hipFree(d_solver_res_); d_solver_res_ = nullptr; }
    if (d_solver_nsweeps_) { (void)hipFree(d_solver_nsweeps_); d_solver_nsweeps_ = nullptr; }
    if (d_solver_info_) { (void)hipFree(d_solver_info_); d_solver_info_ = nullptr; }

    solver_max_M_ = chunk_M;
    size_t M = static_cast<size_t>(chunk_M);
    HIP_CHECK(hipMalloc(&d_solver_K_, M * 16 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_solver_W_, M * 4 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_solver_E_, M * 4 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_solver_res_, M * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_solver_nsweeps_, M * sizeof(rocblas_int)));
    HIP_CHECK(hipMalloc(&d_solver_info_, M * sizeof(rocblas_int)));
}

void Genie3Engine::run_rot_to_quat_rocsolver(const float* d_frames, float* d_quats, int B, int N) {
    size_t total_M = static_cast<size_t>(B) * N * N;
    if (total_M == 0) return;

    int chunk_cap = static_cast<int>(std::min<size_t>(total_M, static_cast<size_t>(kSolverChunkMax)));
    ensure_solver_work(chunk_cap);

    auto solve_chunk = [&](float* K_ptr, int M) {
        if (use_syevj_) {
            ROCBLAS_CHECK(rocsolver_ssyevj_strided_batched(
                cublas_,
                rocblas_esort_ascending,
                rocblas_evect_original,
                rocblas_fill_upper,
                4, K_ptr, 4, 16,
                1e-7f, d_solver_res_, 100, d_solver_nsweeps_,
                d_solver_W_, 4, d_solver_info_, M));
        } else {
            // Divide-and-conquer LAPACK ssyevd ('V', 'L'), matching PyTorch CPU torch.linalg.eigh
            ROCBLAS_CHECK(rocsolver_ssyevd_strided_batched(
                cublas_,
                rocblas_evect_original,
                rocblas_fill_lower,
                4, K_ptr, 4, 16,
                d_solver_W_, 4,
                d_solver_E_, 4,
                d_solver_info_, M));
        }
    };

    if (total_M <= static_cast<size_t>(kSolverChunkMax)) {
        build_bar_itzhack_k_kernel<<<static_cast<unsigned>((total_M + 255) / 256), 256, 0, stream_>>>(
            d_frames, d_solver_K_, B, N);
        solve_chunk(d_solver_K_, static_cast<int>(total_M));
        extract_quat_col3_kernel<<<static_cast<unsigned>((total_M + 255) / 256), 256, 0, stream_>>>(
            d_solver_K_, d_quats, total_M);
    } else {
        ArenaScope sc(scratch_arena_);
        float* d_K_all = scratch_arena_.alloc<float>(total_M * 16);
        build_bar_itzhack_k_kernel<<<static_cast<unsigned>((total_M + 255) / 256), 256, 0, stream_>>>(
            d_frames, d_K_all, B, N);
        for (size_t off = 0; off < total_M; off += static_cast<size_t>(kSolverChunkMax)) {
            int M = static_cast<int>(std::min<size_t>(static_cast<size_t>(kSolverChunkMax), total_M - off));
            solve_chunk(d_K_all + off * 16, M);
            extract_quat_col3_kernel<<<static_cast<unsigned>((M + 255) / 256), 256, 0, stream_>>>(
                d_K_all + off * 16, d_quats + off * 4, static_cast<size_t>(M));
        }
    }
}

// ============================================================================
// Step-Invariant Condition Preparation (Relpos + Cond Template)
// ============================================================================

void Genie3Engine::prepare_condition(const Genie3HostFeatures& feat) {
    if (!weights_.is_loaded()) {
        throw std::runtime_error("Genie3Engine::prepare_condition called before load_weights");
    }
    const int N = feat.N;
    if (N < 3) {
        throw std::runtime_error("Genie 3 requires N >= 3 tokens");
    }
    const int G = weights_.cfg.n_global_token;
    const int N_g = N + G;

    HIP_CHECK(hipStreamSynchronize(stream_));
    cond_arena_.reset();
    cur_N_ = N;
    ++cond_epoch_;

    size_t cond_need = (static_cast<size_t>(N) * N * 128 + static_cast<size_t>(N_g) * N_g + N * 64) * sizeof(float)
                     + (2ULL << 20);
    cond_arena_.reserve(cond_need);

    auto upload_i32 = [&](const std::vector<int32_t>& h) -> int32_t* {
        int32_t* d = cond_arena_.alloc<int32_t>(h.size());
        HIP_CHECK(hipMemcpyAsync(d, h.data(), h.size() * sizeof(int32_t), hipMemcpyHostToDevice, stream_));
        return d;
    };
    auto upload_f32 = [&](const std::vector<float>& h) -> float* {
        float* d = cond_arena_.alloc<float>(h.size());
        HIP_CHECK(hipMemcpyAsync(d, h.data(), h.size() * sizeof(float), hipMemcpyHostToDevice, stream_));
        return d;
    };

    d_token_mask_              = upload_i32(feat.token_mask);
    d_token_index_             = upload_i32(feat.token_index);
    d_residue_index_           = upload_i32(feat.residue_index);
    d_asym_id_                 = upload_i32(feat.asym_id);
    d_sym_id_                  = upload_i32(feat.sym_id);
    d_entity_id_               = upload_i32(feat.entity_id);
    d_is_atomized_             = upload_i32(feat.is_atomized);
    d_gt_restype_idx_          = upload_i32(feat.gt_restype_idx);
    d_atom_type_idx_           = upload_i32(feat.atom_type_idx);
    d_atom_symbol_idx_         = upload_i32(feat.atom_symbol_idx);
    d_gt_atom_mask_            = upload_i32(feat.gt_atom_mask);
    d_gt_atom_positions_       = upload_f32(feat.gt_atom_positions);
    d_token_struct_mask_       = upload_i32(feat.token_struct_mask);
    d_token_struct_frame_mask_ = upload_i32(feat.token_struct_frame_mask);
    d_token_frame_lindex_      = upload_i32(feat.token_frame_lindex);
    d_token_frame_rindex_      = upload_i32(feat.token_frame_rindex);
    d_token_frame_cindex_adj_  = upload_i32(feat.token_frame_cindex_adj);
    d_token_frame_lindex_adj_  = upload_i32(feat.token_frame_lindex_adj);
    d_token_frame_rindex_adj_  = upload_i32(feat.token_frame_rindex_adj);
    d_cond_group_              = upload_i32(feat.cond_group);
    d_cond_seq_mask_           = upload_i32(feat.cond_seq_mask);
    d_cond_struct_mask_        = upload_i32(feat.cond_struct_mask);
    d_cond_struct_frame_mask_  = upload_i32(feat.cond_struct_frame_mask);
    d_cond_interface_mask_     = upload_i32(feat.cond_interface_mask);

    d_token_mask_f32_g_      = cond_arena_.alloc<float>(static_cast<size_t>(N_g));
    d_token_pair_mask_f32_g_ = cond_arena_.alloc<float>(static_cast<size_t>(N_g) * N_g);
    d_struct_frame_mask_f32_ = cond_arena_.alloc<float>(static_cast<size_t>(N));
    d_z_static_              = cond_arena_.alloc<float>(static_cast<size_t>(N) * N * 128);

    {
        int n_threads = N_g * N_g;
        build_padded_masks_kernel<<<static_cast<unsigned>((n_threads + 255) / 256), 256, 0, stream_>>>(
            d_token_mask_, d_token_struct_frame_mask_,
            d_token_mask_f32_g_, d_token_pair_mask_f32_g_, d_struct_frame_mask_f32_, N, G);
    }

    // Pre-reserve scratch before opening ArenaScope (when used() == 0)
    size_t cond_scratch = (static_cast<size_t>(N) * N * 20 + N * 16) * sizeof(float) + (2ULL << 20);
    if (scratch_arena_.used() == 0) {
        scratch_arena_.reserve(cond_scratch);
    }
    {
        ArenaScope sc(scratch_arena_);
        float* d_cond_xl     = scratch_arena_.alloc<float>(static_cast<size_t>(N) * 3);
        float* d_cond_frames = scratch_arena_.alloc<float>(static_cast<size_t>(N) * 12);
        float* d_cond_quats  = scratch_arena_.alloc<float>(static_cast<size_t>(N) * N * 4);

        mask_cond_coords_kernel<<<static_cast<unsigned>((N * 3 + 255) / 256), 256, 0, stream_>>>(
            d_gt_atom_positions_, d_cond_struct_mask_, d_cond_xl, N);

        frenet_frames_kernel<<<static_cast<unsigned>((N + 255) / 256), 256, 0, stream_>>>(
            d_cond_xl, nullptr, d_token_frame_lindex_, d_token_frame_rindex_,
            d_token_mask_, d_cond_struct_mask_, d_cond_struct_frame_mask_,
            d_cond_frames, 1, N);

        run_rot_to_quat_rocsolver(d_cond_frames, d_cond_quats, 1, N);

        precompute_pair_static_kernel<<<static_cast<unsigned>(N * N), 128, 0, stream_>>>(
            d_asym_id_, d_sym_id_, d_entity_id_, d_token_index_, d_residue_index_,
            d_cond_group_, d_cond_struct_mask_, d_cond_struct_frame_mask_,
            d_cond_frames, d_cond_quats,
            weights_.pair_relpos.w, weights_.pair_cond_template.w,
            d_z_static_, N);
    }

    HIP_CHECK(hipStreamSynchronize(stream_));
}

// ============================================================================
// Denoiser Core (Graph-Capturable Body + Pre-Graph rocSOLVER Head)
// ============================================================================

void Genie3Engine::ensure_graph_io_buffers(int B, int N) {
    if (B <= io_cap_B_ && N <= io_cap_N_) return;
    HIP_CHECK(hipStreamSynchronize(stream_));
    graph_pool_.clear();
    if (d_io_frames_) (void)hipFree(d_io_frames_);
    if (d_io_frames_work_) (void)hipFree(d_io_frames_work_);
    if (d_io_quats_) (void)hipFree(d_io_quats_);
    if (d_io_xl_out_) (void)hipFree(d_io_xl_out_);
    if (d_io_ai_out_) (void)hipFree(d_io_ai_out_);

    io_cap_B_ = std::max(B, io_cap_B_);
    io_cap_N_ = std::max(N, io_cap_N_);
    size_t BN = static_cast<size_t>(io_cap_B_) * io_cap_N_;
    size_t BNN = BN * io_cap_N_;
    HIP_CHECK(hipMalloc(&d_io_frames_, BN * 12 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_io_frames_work_, BN * 12 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_io_quats_, BNN * 4 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_io_xl_out_, BN * 3 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_io_ai_out_, BN * 20 * sizeof(float)));
    ++io_epoch_;
}

void Genie3Engine::run_denoiser_body_ops(int B, int N, Genie3DebugDump* dbg) {
    const int G = weights_.cfg.n_global_token; // 10
    const int N_g = N + G;
    const size_t BN = static_cast<size_t>(B) * N;
    const size_t BNg = static_cast<size_t>(B) * N_g;
    const size_t BNg2 = BNg * N_g;
    const size_t BNN = BN * N;
    const bool use_fp16 = weights_.use_fp16_fast();

    ArenaScope sc(scratch_arena_);

    // 1. V1SingleFeatureNet
    float* d_si_raw  = scratch_arena_.alloc<float>(BN * 384);
    float* d_si_init = scratch_arena_.alloc<float>(BN * 384);
    float* d_si_g    = scratch_arena_.alloc<float>(BNg * 384);
    {
        ArenaScope sc_in(scratch_arena_);
        float* d_s_in = scratch_arena_.alloc<float>(BN * 1158);
        build_single_features_kernel<<<static_cast<unsigned>(BN), 256, 0, stream_>>>(
            d_token_index_, d_residue_index_, d_asym_id_, d_gt_restype_idx_,
            d_atom_type_idx_, d_atom_symbol_idx_, d_is_atomized_, d_token_mask_,
            d_token_struct_mask_, d_token_struct_frame_mask_, d_cond_group_,
            d_cond_seq_mask_, d_cond_struct_mask_, d_cond_struct_frame_mask_,
            d_cond_interface_mask_, d_t_int_, d_s_in,
            B, N, weights_.cfg.max_n_res, weights_.cfg.max_n_chain, weights_.cfg.n_timestep);
        linear_op(cublas_, stream_, d_s_in, weights_.single_linear, d_si_raw, BN,
                  fast_mode_, use_fp16, scratch_arena_);
    }
    mask_single_and_pad_global_kernel<<<static_cast<unsigned>((BNg * 384 + 255) / 256), 256, 0, stream_>>>(
        d_si_raw, d_token_mask_, d_si_init, d_si_g, B, N, G, 384);

    // 2. V1PairFeatureNet -> directly into global-padded d_zij_g [B, N_g, N_g, 128]
    float* d_zij_g = scratch_arena_.alloc<float>(BNg2 * 128);
    {
        ArenaScope sc_p(scratch_arena_);
        float* d_zi = scratch_arena_.alloc<float>(BN * 128);
        float* d_zj = scratch_arena_.alloc<float>(BN * 128);
        linear_op(cublas_, stream_, d_si_init, weights_.pair_zi, d_zi, BN, fast_mode_, use_fp16, scratch_arena_);
        linear_op(cublas_, stream_, d_si_init, weights_.pair_zj, d_zj, BN, fast_mode_, use_fp16, scratch_arena_);
        assemble_noisy_pair_padded_kernel<<<static_cast<unsigned>(BNg2), 128, 0, stream_>>>(
            d_zi, d_zj, d_z_static_, d_io_frames_, d_io_quats_, weights_.pair_template.w,
            d_token_mask_, d_token_struct_mask_, d_token_struct_frame_mask_,
            d_cond_group_, d_cond_struct_mask_, d_cond_struct_frame_mask_,
            d_zij_g, B, N, G);
    }

    if (dbg) {
        dbg->si_init.resize(BN * 384);
        HIP_CHECK(hipMemcpyAsync(dbg->si_init.data(), d_si_init, BN * 384 * sizeof(float),
                                 hipMemcpyDeviceToHost, stream_));
        ArenaScope sc_d(scratch_arena_);
        float* d_z_tmp = scratch_arena_.alloc<float>(BNN * 128);
        slice_global_pair_kernel<<<static_cast<unsigned>((BNN * 128 + 255) / 256), 256, 0, stream_>>>(
            d_zij_g, d_z_tmp, B, N, G, 128);
        dbg->zij_init.resize(BNN * 128);
        HIP_CHECK(hipMemcpyAsync(dbg->zij_init.data(), d_z_tmp, BNN * 128 * sizeof(float),
                                 hipMemcpyDeviceToHost, stream_));
    }

    // 3. LatentTransformer (5 blocks on N_g = N + 10)
    for (int l = 0; l < weights_.cfg.n_pair_layers; ++l) {
        const auto& blk = weights_.latent_blocks[l];

        run_reduced_ipa_resadd(cublas_, stream_, d_si_g, d_zij_g, d_token_mask_f32_g_,
                               blk.ipa, B, N_g, fast_mode_, use_fp16, scratch_arena_);
        launch_layernorm_f32(d_si_g, blk.ipa_ln, d_si_g, BNg, stream_, 1e-5f);
        run_structure_transition(cublas_, stream_, d_si_g, blk.ipa_trans, BNg,
                                 fast_mode_, use_fp16, scratch_arena_);
        mask_single_f32_kernel<<<static_cast<unsigned>((BNg * 384 + 255) / 256), 256, 0, stream_>>>(
            d_si_g, d_token_mask_f32_g_, B, N_g, 384);

        {
            ArenaScope sc_sp(scratch_arena_);
            float* d_pi  = scratch_arena_.alloc<float>(BNg * 128);
            float* d_pj  = scratch_arena_.alloc<float>(BNg * 128);
            float* d_pip = scratch_arena_.alloc<float>(BNg * 128);
            float* d_pjp = scratch_arena_.alloc<float>(BNg * 128);
            linear_op(cublas_, stream_, d_si_g, blk.linear_pi, d_pi, BNg, fast_mode_, use_fp16, scratch_arena_);
            linear_op(cublas_, stream_, d_si_g, blk.linear_pj, d_pj, BNg, fast_mode_, use_fp16, scratch_arena_);
            linear_op(cublas_, stream_, d_pi, blk.linear_p, d_pip, BNg, fast_mode_, use_fp16, scratch_arena_);
            linear_op(cublas_, stream_, d_pj, blk.linear_p, d_pjp, BNg, fast_mode_, use_fp16, scratch_arena_);
            add_outer_sum_to_pair_kernel<<<static_cast<unsigned>((BNg2 * 128 + 255) / 256), 256, 0, stream_>>>(
                d_zij_g, d_pip, d_pjp, B, N_g, 128);
        }

        run_trimul_resadd(cublas_, stream_, d_zij_g, d_token_pair_mask_f32_g_,
                          blk.tri_mul_out, B, N_g, true, fast_mode_, use_fp16, scratch_arena_);
        run_trimul_resadd(cublas_, stream_, d_zij_g, d_token_pair_mask_f32_g_,
                          blk.tri_mul_in, B, N_g, false, fast_mode_, use_fp16, scratch_arena_);
        run_pair_transition_resadd(cublas_, stream_, d_zij_g, d_token_pair_mask_f32_g_,
                                   blk.pair_trans, B, N_g, fast_mode_, use_fp16, scratch_arena_);
    }

    // 4. Drop leading G=10 global tokens
    float* d_si  = scratch_arena_.alloc<float>(BN * 384);
    float* d_zij = scratch_arena_.alloc<float>(BNN * 128);
    slice_global_single_kernel<<<static_cast<unsigned>((BN * 384 + 255) / 256), 256, 0, stream_>>>(
        d_si_g, d_si, B, N, G, 384);
    slice_global_pair_kernel<<<static_cast<unsigned>((BNN * 128 + 255) / 256), 256, 0, stream_>>>(
        d_zij_g, d_zij, B, N, G, 128);

    if (dbg) {
        dbg->si_latent.resize(BN * 384);
        dbg->zij_latent.resize(BNN * 128);
        HIP_CHECK(hipMemcpyAsync(dbg->si_latent.data(), d_si, BN * 384 * sizeof(float),
                                 hipMemcpyDeviceToHost, stream_));
        HIP_CHECK(hipMemcpyAsync(dbg->zij_latent.data(), d_zij, BNN * 128 * sizeof(float),
                                 hipMemcpyDeviceToHost, stream_));
    }

    // 5. SequenceNet: 384 -> 256 (ReLU) -> 256 (ReLU) -> 20 (all bias=False)
    {
        ArenaScope sc_seq(scratch_arena_);
        float* h1 = scratch_arena_.alloc<float>(BN * 256);
        float* h2 = scratch_arena_.alloc<float>(BN * 256);
        linear_op(cublas_, stream_, d_si, weights_.seq_l0, h1, BN, fast_mode_, use_fp16, scratch_arena_, 0.0f, false);
        add_bias_relu_kernel<<<static_cast<unsigned>((BN * 256 + 255) / 256), 256, 0, stream_>>>(
            h1, nullptr, BN, 256);
        linear_op(cublas_, stream_, h1, weights_.seq_l2, h2, BN, fast_mode_, use_fp16, scratch_arena_, 0.0f, false);
        add_bias_relu_kernel<<<static_cast<unsigned>((BN * 256 + 255) / 256), 256, 0, stream_>>>(
            h2, nullptr, BN, 256);
        linear_op(cublas_, stream_, h2, weights_.seq_l4, d_io_ai_out_, BN, fast_mode_, use_fp16, scratch_arena_, 0.0f, false);
    }

    // 6. StructureNet (8 layers of Full IPA + LN + StructureTransition + BackboneUpdate)
    HIP_CHECK(hipMemcpyAsync(d_io_frames_work_, d_io_frames_, BN * 12 * sizeof(float),
                             hipMemcpyDeviceToDevice, stream_));
    float* d_bb_params = scratch_arena_.alloc<float>(BN * 6);
    for (int l = 0; l < weights_.cfg.n_struct_layers; ++l) {
        const auto& sl = weights_.struct_layers[l];
        run_full_ipa_resadd(cublas_, stream_, d_si, d_zij, d_io_frames_work_,
                            d_struct_frame_mask_f32_, sl.ipa, B, N,
                            fast_mode_, use_fp16, scratch_arena_);
        launch_layernorm_f32(d_si, sl.ipa_ln, d_si, BN, stream_, 1e-5f);
        run_structure_transition(cublas_, stream_, d_si, sl.trans, BN,
                                 fast_mode_, use_fp16, scratch_arena_);
        linear_op(cublas_, stream_, d_si, sl.bb_update, d_bb_params, BN,
                  fast_mode_, use_fp16, scratch_arena_);
        backbone_update_compose_kernel<<<static_cast<unsigned>((BN + 255) / 256), 256, 0, stream_>>>(
            d_bb_params, d_io_frames_work_, BN);
    }

    extract_frame_trans_kernel<<<static_cast<unsigned>((BN + 255) / 256), 256, 0, stream_>>>(
        d_io_frames_work_, d_io_xl_out_, BN);
}

void Genie3Engine::run_denoiser_device(
    int B, const float* d_xl_in, int t_int,
    bool use_graph, Genie3DebugDump* dbg) {
    const int N = cur_N_;
    const size_t BN = static_cast<size_t>(B) * N;
    const size_t BNN = BN * N;

    ensure_graph_io_buffers(B, N);

    // Caller must pre-reserve when used() > 0; only reserve here if arena is empty.
    if (scratch_arena_.used() == 0) {
        scratch_arena_.reserve(estimate_denoiser_scratch(B, N));
    }

    // Pre-graph head: Frenet frames + rocSOLVER batched 4x4 eigh quaternions + device t_int
    frenet_frames_kernel<<<static_cast<unsigned>((BN + 255) / 256), 256, 0, stream_>>>(
        d_xl_in, d_token_frame_cindex_adj_, d_token_frame_lindex_adj_, d_token_frame_rindex_adj_,
        d_token_mask_, d_token_mask_, d_token_mask_, d_io_frames_, B, N);
    run_rot_to_quat_rocsolver(d_io_frames_, d_io_quats_, B, N);

    int32_t t_eff = static_cast<int32_t>(
        (static_cast<float>(t_int) / static_cast<float>(weights_.cfg.n_timestep))
        * static_cast<float>(weights_.cfg.n_timestep));
    HIP_CHECK(hipMemcpyAsync(d_t_int_, &t_eff, sizeof(int32_t), hipMemcpyHostToDevice, stream_));

    if (dbg) {
        ArenaScope sc_d(scratch_arena_);
        float* d_r = scratch_arena_.alloc<float>(BN * 9);
        float* d_tr = scratch_arena_.alloc<float>(BN * 3);
        split_frames_for_dump_kernel<<<static_cast<unsigned>((BN + 255) / 256), 256, 0, stream_>>>(
            d_io_frames_, d_r, d_tr, BN);
        dbg->fi_rots.resize(BN * 9);
        dbg->fi_trans.resize(BN * 3);
        dbg->noisy_q.resize(BNN * 4);
        HIP_CHECK(hipMemcpyAsync(dbg->fi_rots.data(), d_r, BN * 9 * sizeof(float), hipMemcpyDeviceToHost, stream_));
        HIP_CHECK(hipMemcpyAsync(dbg->fi_trans.data(), d_tr, BN * 3 * sizeof(float), hipMemcpyDeviceToHost, stream_));
        HIP_CHECK(hipMemcpyAsync(dbg->noisy_q.data(), d_io_quats_, BNN * 4 * sizeof(float), hipMemcpyDeviceToHost, stream_));
    }

    const char* no_graph_env = std::getenv("VPROT_NO_GRAPH");
    if (no_graph_env && std::atoi(no_graph_env) != 0) use_graph = false;

    if (use_graph && dbg == nullptr) {
        GraphKey key;
        key.k0 = static_cast<uint64_t>(N);
        key.k1 = static_cast<uint64_t>(B);
        key.k2 = fast_mode_ ? 1ULL : 0ULL;
        key.k3 = cond_epoch_;
        key.k4 = io_epoch_;
        key.k5 = scratch_arena_.mapping_epoch() ^ (static_cast<uint64_t>(scratch_arena_.used()) << 16);

        hipGraphExec_t exec = graph_pool_.get(key);
        if (!exec) {
            hipGraph_t graph = nullptr;
            {
                StreamCaptureGuard cap(stream_);
                run_denoiser_body_ops(B, N, nullptr);
                cap.end(&graph);
            }
            HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            graph_pool_.put(key, graph, exec);
        }
        HIP_CHECK(hipGraphLaunch(exec, stream_));
    } else {
        run_denoiser_body_ops(B, N, dbg);
    }
}

void Genie3Engine::denoise_step_host(
    int B, const float* h_xl, int t_int,
    std::vector<float>& h_xl_out, std::vector<float>& h_ai_out,
    bool use_graph, Genie3DebugDump* dbg) {
    const int N = cur_N_;
    const size_t BN = static_cast<size_t>(B) * N;

    // Pre-reserve full scratch BEFORE opening ArenaScope (when used() == 0)
    scratch_arena_.reserve(estimate_denoiser_scratch(B, N) + (BN * 32) * sizeof(float) + (2ULL << 20));
    ArenaScope sc(scratch_arena_);
    float* d_xl = scratch_arena_.alloc<float>(BN * 3);
    HIP_CHECK(hipMemcpyAsync(d_xl, h_xl, BN * 3 * sizeof(float), hipMemcpyHostToDevice, stream_));

    run_denoiser_device(B, d_xl, t_int, use_graph, dbg);

    h_xl_out.resize(BN * 3);
    h_ai_out.resize(BN * 20);
    HIP_CHECK(hipMemcpyAsync(h_xl_out.data(), d_io_xl_out_, BN * 3 * sizeof(float), hipMemcpyDeviceToHost, stream_));
    HIP_CHECK(hipMemcpyAsync(h_ai_out.data(), d_io_ai_out_, BN * 20 * sizeof(float), hipMemcpyDeviceToHost, stream_));
    HIP_CHECK(hipStreamSynchronize(stream_));

    if (dbg) {
        dbg->xl_out = h_xl_out;
        dbg->ai_out = h_ai_out;
    }
}

// ============================================================================
// Sequence Decoding (DDIMSampler._sample_sequence)
// ============================================================================

void Genie3Engine::run_sequence_decoding_device(
    int B, const float* d_xl_clean, const Genie3SamplerParams& params,
    uint64_t seed, std::vector<int32_t>& h_restypes_out) {
    const int N = cur_N_;
    const size_t BN = static_cast<size_t>(B) * N;

    ArenaScope sc(scratch_arena_);
    float* d_noise = scratch_arena_.alloc<float>(BN * 3);
    float* d_xl_t1 = scratch_arena_.alloc<float>(BN * 3);
    launch_fill_randn(d_noise, BN * 3, seed, 99999ULL, stream_);
    add_noise_t1_kernel<<<static_cast<unsigned>((BN * 3 + 255) / 256), 256, 0, stream_>>>(
        d_xl_clean, d_noise, d_gt_atom_mask_, d_xl_t1, B, N,
        sched_.sqrt_ac[1], sched_.sqrt_1m_ac[1]);

    std::vector<int32_t> orig_rt(N), orig_csm(N), atom_mask(N);
    HIP_CHECK(hipMemcpyAsync(orig_rt.data(), d_gt_restype_idx_, N * sizeof(int32_t), hipMemcpyDeviceToHost, stream_));
    HIP_CHECK(hipMemcpyAsync(orig_csm.data(), d_cond_seq_mask_, N * sizeof(int32_t), hipMemcpyDeviceToHost, stream_));
    HIP_CHECK(hipMemcpyAsync(atom_mask.data(), d_gt_atom_mask_, N * sizeof(int32_t), hipMemcpyDeviceToHost, stream_));
    HIP_CHECK(hipStreamSynchronize(stream_));

    h_restypes_out.assign(BN, -1);
    std::vector<float> h_logits(BN * kNumRestypes);

    if (params.seq_decoding_order == "all" || B > 1) {
        run_denoiser_device(B, d_xl_t1, 1, params.use_graph, nullptr);
        HIP_CHECK(hipMemcpyAsync(h_logits.data(), d_io_ai_out_, BN * kNumRestypes * sizeof(float),
                                 hipMemcpyDeviceToHost, stream_));
        HIP_CHECK(hipStreamSynchronize(stream_));
        for (int b = 0; b < B; ++b) {
            for (int i = 0; i < N; ++i) {
                if (!atom_mask[i]) { h_restypes_out[b * N + i] = -1; continue; }
                if (orig_csm[i]) { h_restypes_out[b * N + i] = orig_rt[i]; continue; }
                const float* lg = h_logits.data() + (static_cast<size_t>(b) * N + i) * kNumRestypes;
                int best = 0;
                for (int r = 1; r < kNumRestypes; ++r) {
                    if (lg[r] > lg[best]) best = r;
                }
                h_restypes_out[b * N + i] = best;
            }
        }
        return;
    }

    std::vector<int32_t> cur_rt = orig_rt;
    std::vector<int32_t> cur_csm = orig_csm;
    std::mt19937_64 rng(seed ^ 0x51a7c3ULL);
    std::normal_distribution<float> ndist(0.0f, 1.0f);

    for (int iter = 0; iter < N; ++iter) {
        int remaining = 0;
        for (int i = 0; i < N; ++i) if (!cur_csm[i] && atom_mask[i]) ++remaining;
        if (remaining == 0) break;

        HIP_CHECK(hipMemcpyAsync(d_gt_restype_idx_, cur_rt.data(), N * sizeof(int32_t), hipMemcpyHostToDevice, stream_));
        HIP_CHECK(hipMemcpyAsync(d_cond_seq_mask_, cur_csm.data(), N * sizeof(int32_t), hipMemcpyHostToDevice, stream_));
        run_denoiser_device(1, d_xl_t1, 1, params.use_graph, nullptr);
        HIP_CHECK(hipMemcpyAsync(h_logits.data(), d_io_ai_out_, static_cast<size_t>(N) * kNumRestypes * sizeof(float),
                                 hipMemcpyDeviceToHost, stream_));
        HIP_CHECK(hipStreamSynchronize(stream_));

        int sel = -1;
        float best_score = (params.seq_decoding_order == "max_entropy") ? -1e30f : 1e30f;
        int sel_aa = 0;
        for (int i = 0; i < N; ++i) {
            if (cur_csm[i] || !atom_mask[i]) continue;
            const float* lg = h_logits.data() + static_cast<size_t>(i) * kNumRestypes;
            float invT = 1.0f / std::max(params.seq_temperature, 1e-4f);
            float mx = lg[0] * invT;
            int argm = 0;
            for (int r = 1; r < kNumRestypes; ++r) {
                float v = lg[r] * invT;
                if (v > mx) { mx = v; argm = r; }
            }
            float sum = 0.0f;
            float p[kNumRestypes];
            for (int r = 0; r < kNumRestypes; ++r) {
                p[r] = std::exp(lg[r] * invT - mx);
                sum += p[r];
            }
            float ent = 0.0f;
            for (int r = 0; r < kNumRestypes; ++r) {
                float pr = p[r] / sum;
                ent -= pr * std::log(pr + 1e-10f);
            }
            float sc_val = (params.seq_decoding_order == "random") ? ndist(rng) : ent;
            bool better = (params.seq_decoding_order == "max_entropy") ? (sc_val > best_score) : (sc_val < best_score);
            if (better) {
                best_score = sc_val;
                sel = i;
                sel_aa = argm;
            }
        }
        if (sel < 0) break;
        cur_rt[sel] = sel_aa;
        cur_csm[sel] = 1;
    }

    for (int i = 0; i < N; ++i) h_restypes_out[i] = atom_mask[i] ? cur_rt[i] : -1;
    HIP_CHECK(hipMemcpyAsync(d_gt_restype_idx_, orig_rt.data(), N * sizeof(int32_t), hipMemcpyHostToDevice, stream_));
    HIP_CHECK(hipMemcpyAsync(d_cond_seq_mask_, orig_csm.data(), N * sizeof(int32_t), hipMemcpyHostToDevice, stream_));
    HIP_CHECK(hipStreamSynchronize(stream_));
}

// ============================================================================
// Full Batched DDIM / DDPM Rollout
// ============================================================================

Genie3SampleResult Genie3Engine::sample(
    const Genie3HostFeatures& feat,
    const Genie3SamplerParams& params,
    const float* ext_init_xl,
    const float* ext_step_noise) {
    Genie3SampleResult res;
    auto t0 = std::chrono::high_resolution_clock::now();
    prepare_condition(feat);
    auto t1 = std::chrono::high_resolution_clock::now();
    res.cond_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    const int N = feat.N;
    const int n_designs = std::max(1, params.n_designs);
    const int batch_cap = (params.batch_size > 0) ? params.batch_size : std::min(n_designs, 8);
    const int T = weights_.cfg.n_timestep;
    const bool is_ddpm = (params.sampler == "ddpm");
    const int n_steps = is_ddpm ? T : std::max(1, params.n_sample_step);
    const int step_size = is_ddpm ? 1 : std::max(1, T / n_steps);

    std::vector<int> steps;
    for (int s = 1; s <= T; s += step_size) steps.push_back(s);
    std::reverse(steps.begin(), steps.end());

    res.coords.resize(static_cast<size_t>(n_designs) * N * 3);
    if (params.predict_sequence) {
        res.pred_restypes.resize(static_cast<size_t>(n_designs) * N);
    }

    auto t_s0 = std::chrono::high_resolution_clock::now();
    for (int d0 = 0; d0 < n_designs; d0 += batch_cap) {
        int B = std::min(batch_cap, n_designs - d0);
        size_t BN3 = static_cast<size_t>(B) * N * 3;
        uint64_t chunk_seed = params.seed + static_cast<uint64_t>(d0) * 1000003ULL;

        // Pre-reserve full scratch (d_xs/d_xt/d_noise + seq decoding + denoiser) BEFORE ArenaScope!
        scratch_arena_.reserve(estimate_denoiser_scratch(B, N) + BN3 * 8 * sizeof(float) + (4ULL << 20));
        ArenaScope sc(scratch_arena_);
        float* d_xs    = scratch_arena_.alloc<float>(BN3);
        float* d_xt    = scratch_arena_.alloc<float>(BN3);
        float* d_noise = scratch_arena_.alloc<float>(BN3);

        if (ext_init_xl) {
            HIP_CHECK(hipMemcpyAsync(
                d_xs, ext_init_xl + static_cast<size_t>(d0) * N * 3,
                BN3 * sizeof(float), hipMemcpyHostToDevice, stream_));
        } else {
            launch_fill_randn(d_xs, BN3, chunk_seed, 0ULL, stream_);
        }

        for (size_t si = 0; si < steps.size(); ++si) {
            int s = steps[si];
            run_denoiser_device(B, d_xs, s, params.use_graph, nullptr);

            bool is_final = is_ddpm ? (s == 1) : ((s - step_size) <= 0);
            if (!is_final) {
                if (ext_step_noise) {
                    size_t step_off = si * static_cast<size_t>(n_designs) * N * 3
                                    + static_cast<size_t>(d0) * N * 3;
                    HIP_CHECK(hipMemcpyAsync(
                        d_noise, ext_step_noise + step_off,
                        BN3 * sizeof(float), hipMemcpyHostToDevice, stream_));
                } else {
                    launch_fill_randn(d_noise, BN3, chunk_seed, static_cast<uint64_t>(si + 1), stream_);
                }
            }

            if (is_ddpm) {
                float inv_sqrt_a = 1.0f / sched_.sqrt_alphas[s];
                float w_z = (1.0f - sched_.alphas[s]) / sched_.sqrt_1m_ac[s];
                float n_coeff = params.noise_scale * sched_.sqrt_betas[s];
                ddpm_step_kernel<<<static_cast<unsigned>((BN3 + 255) / 256), 256, 0, stream_>>>(
                    d_xs, d_io_xl_out_, is_final ? nullptr : d_noise,
                    d_gt_atom_mask_, d_xt, B, N,
                    inv_sqrt_a, w_z, n_coeff, is_final);
            } else {
                float sqrt_ac_t = 0.0f, dir_coeff = 0.0f, noise_coeff = 0.0f;
                if (!is_final) {
                    int t_prev = s - step_size;
                    double ac_t = sched_.alphas_cumprod[t_prev];
                    double ac_s = sched_.alphas_cumprod[s];
                    double sigma = std::sqrt(((1.0 - ac_t) / (1.0 - ac_s)) * (1.0 - ac_s / ac_t))
                                 * static_cast<double>(params.eta);
                    double dir_var = std::max(0.0, 1.0 - ac_t - sigma * sigma);
                    sqrt_ac_t = sched_.sqrt_ac[t_prev];
                    dir_coeff = static_cast<float>(static_cast<double>(params.direction_scale) * std::sqrt(dir_var));
                    noise_coeff = static_cast<float>(static_cast<double>(params.noise_scale) * sigma);
                }
                ddim_step_kernel<<<static_cast<unsigned>((BN3 + 255) / 256), 256, 0, stream_>>>(
                    d_xs, d_io_xl_out_, is_final ? nullptr : d_noise,
                    d_gt_atom_mask_, d_xt, B, N,
                    sched_.sqrt_ac[s], sched_.sqrt_1m_ac[s],
                    sqrt_ac_t, dir_coeff, noise_coeff, is_final);
            }
            std::swap(d_xs, d_xt);
        }

        HIP_CHECK(hipMemcpyAsync(
            res.coords.data() + static_cast<size_t>(d0) * N * 3,
            d_xs, BN3 * sizeof(float), hipMemcpyDeviceToHost, stream_));

        if (params.predict_sequence) {
            std::vector<int32_t> chunk_rt;
            run_sequence_decoding_device(B, d_xs, params, chunk_seed, chunk_rt);
            std::copy(chunk_rt.begin(), chunk_rt.end(),
                      res.pred_restypes.begin() + static_cast<size_t>(d0) * N);
        } else {
            HIP_CHECK(hipStreamSynchronize(stream_));
        }
    }
    auto t_s1 = std::chrono::high_resolution_clock::now();
    res.sample_ms = std::chrono::duration<double, std::milli>(t_s1 - t_s0).count();

    res.pdbs.reserve(n_designs);
    res.sequences.reserve(n_designs);
    for (int d = 0; d < n_designs; ++d) {
        const float* cptr = res.coords.data() + static_cast<size_t>(d) * N * 3;
        const int32_t* rptr = params.predict_sequence
            ? (res.pred_restypes.data() + static_cast<size_t>(d) * N) : nullptr;
        res.pdbs.push_back(format_genie3_pdb(feat, cptr, rptr));
        res.sequences.push_back(extract_sequence_string(feat, rptr));
    }

    return res;
}

} // namespace genie3
} // namespace vprot
