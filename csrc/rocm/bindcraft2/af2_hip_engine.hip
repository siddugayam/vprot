#include "af2_hip_engine.hpp"
#include "af2_hip_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>

namespace bc2 {
namespace af2h {

#define ROCBLAS_CHECK_AF2(expr)                                                          \
  do {                                                                                   \
    rocblas_status _st = (expr);                                                         \
    if (_st != rocblas_status_success) {                                                 \
      throw std::runtime_error(std::string("rocBLAS error in AF2 HIP engine: status=") + \
                               std::to_string(static_cast<int>(_st)) + " at " +          \
                               __FILE__ + ":" + std::to_string(__LINE__));               \
    }                                                                                    \
  } while (0)

HipContext::HipContext() {
  HIP_CHECK(hipGetDevice(&device));
  hipDeviceProp_t prop{};
  HIP_CHECK(hipGetDeviceProperties(&prop, device));
  warp_size = prop.warpSize > 0 ? prop.warpSize : 64;
  HIP_CHECK(hipStreamCreate(&stream));
  ROCBLAS_CHECK_AF2(rocblas_create_handle(&blas));
  ROCBLAS_CHECK_AF2(rocblas_set_stream(blas, stream));
  ROCBLAS_CHECK_AF2(rocblas_set_pointer_mode(blas, rocblas_pointer_mode_host));
  ROCBLAS_CHECK_AF2(rocblas_set_atomics_mode(blas, rocblas_atomics_not_allowed));
}

HipContext::~HipContext() {
  if (stream) (void)hipStreamSynchronize(stream);
  if (blas) (void)rocblas_destroy_handle(blas);
  if (stream) (void)hipStreamDestroy(stream);
}

void HipContext::sync() const { HIP_CHECK(hipStreamSynchronize(stream)); }

void HipContext::fill_zero(const HipSlice& dst, size_t nbytes) const {
  if (nbytes == 0 || !dst.valid()) return;
  HIP_CHECK(hipMemsetAsync(dst.d_ptr, 0, nbytes, stream));
}

void HipContext::copy(const HipSlice& dst, const HipSlice& src, size_t nbytes) const {
  if (nbytes == 0 || !dst.valid() || !src.valid()) return;
  if (dst.d_ptr == src.d_ptr) return;
  HIP_CHECK(hipMemcpyAsync(dst.d_ptr, src.d_ptr, nbytes, hipMemcpyDeviceToDevice, stream));
}

void HipContext::copy_h2d(const HipSlice& dst, const void* src, size_t nbytes) const {
  if (nbytes == 0 || !dst.valid() || !src) return;
  HIP_CHECK(hipMemcpyAsync(dst.d_ptr, src, nbytes, hipMemcpyHostToDevice, stream));
}

void HipContext::copy_d2h(void* dst, const HipSlice& src, size_t nbytes) const {
  if (nbytes == 0 || !dst || !src.valid()) return;
  HIP_CHECK(hipMemcpyAsync(dst, src.d_ptr, nbytes, hipMemcpyDeviceToHost, stream));
}

void HipContext::gemm_batched(int batch, bool transA, bool transB, int M, int N, int K,
                              const HipSlice& A, size_t stA,
                              const HipSlice& B, size_t stB,
                              const HipSlice& C, size_t stC,
                              float alpha, float beta, bool use_f16) const {
  if (M <= 0 || N <= 0 || K <= 0 || batch <= 0) return;
  const rocblas_operation opB = transB ? rocblas_operation_transpose : rocblas_operation_none;
  const rocblas_operation opA = transA ? rocblas_operation_transpose : rocblas_operation_none;
  const int lda = transA ? M : K;
  const int ldb = transB ? K : N;
  const int ldc = N;

  if (use_f16) {
    if (batch == 1) {
      ROCBLAS_CHECK_AF2(rocblas_gemm_ex(
          blas, opB, opA, N, M, K,
          &alpha,
          B.d_ptr, rocblas_datatype_f16_r, ldb,
          A.d_ptr, rocblas_datatype_f16_r, lda,
          &beta,
          C.d_ptr, rocblas_datatype_f32_r, ldc,
          C.d_ptr, rocblas_datatype_f32_r, ldc,
          rocblas_datatype_f32_r,
          rocblas_gemm_algo_standard, 0, 0));
    } else {
      ROCBLAS_CHECK_AF2(rocblas_gemm_strided_batched_ex(
          blas, opB, opA, N, M, K,
          &alpha,
          B.d_ptr, rocblas_datatype_f16_r, ldb, static_cast<rocblas_stride>(stB),
          A.d_ptr, rocblas_datatype_f16_r, lda, static_cast<rocblas_stride>(stA),
          &beta,
          C.d_ptr, rocblas_datatype_f32_r, ldc, static_cast<rocblas_stride>(stC),
          C.d_ptr, rocblas_datatype_f32_r, ldc, static_cast<rocblas_stride>(stC),
          batch, rocblas_datatype_f32_r,
          rocblas_gemm_algo_standard, 0, 0));
    }
    return;
  }

  if (batch == 1) {
    ROCBLAS_CHECK_AF2(rocblas_sgemm(
        blas, opB, opA, N, M, K,
        &alpha,
        B.ptr<float>(), ldb,
        A.ptr<float>(), lda,
        &beta,
        C.ptr<float>(), ldc));
  } else {
    ROCBLAS_CHECK_AF2(rocblas_sgemm_strided_batched(
        blas, opB, opA, N, M, K,
        &alpha,
        B.ptr<float>(), ldb, static_cast<rocblas_stride>(stB),
        A.ptr<float>(), lda, static_cast<rocblas_stride>(stA),
        &beta,
        C.ptr<float>(), ldc, static_cast<rocblas_stride>(stC),
        batch));
  }
}

namespace {

constexpr int kTmplRows[8] = {39, 1, 22, 22, 1, 1, 1, 1};
constexpr size_t kAttnChunkBytes = 256ULL << 20;

thread_local const ResidentCheckpoint* g_fast_ckpt = nullptr;

inline bool fast_f16_active() {
  return g_fast_ckpt != nullptr && g_fast_ckpt->weight_slab_f16.valid();
}

inline HipSlice lookup_f16(const HipSlice& w_f32) {
  if (!g_fast_ckpt || !w_f32.valid()) return HipSlice{};
  const auto* p = reinterpret_cast<const uint8_t*>(w_f32.d_ptr);
  if (g_fast_ckpt->weight_slab.valid() && g_fast_ckpt->weight_slab_f16.valid()) {
    const auto* base = reinterpret_cast<const uint8_t*>(g_fast_ckpt->weight_slab.d_ptr);
    if (p >= base && p < base + g_fast_ckpt->weight_slab.bytes) {
      size_t off16 = static_cast<size_t>(p - base) / 2;
      return HipSlice{reinterpret_cast<uint8_t*>(g_fast_ckpt->weight_slab_f16.d_ptr) + off16,
                      w_f32.bytes / 2};
    }
  }
  if (g_fast_ckpt->packed_slab.valid() && g_fast_ckpt->packed_slab_f16.valid()) {
    const auto* base = reinterpret_cast<const uint8_t*>(g_fast_ckpt->packed_slab.d_ptr);
    if (p >= base && p < base + g_fast_ckpt->packed_slab.bytes) {
      size_t off16 = static_cast<size_t>(p - base) / 2;
      return HipSlice{reinterpret_cast<uint8_t*>(g_fast_ckpt->packed_slab_f16.d_ptr) + off16,
                      w_f32.bytes / 2};
    }
  }
  return HipSlice{};
}

inline dim3 grid_1d(uint64_t n, int block = 256) {
  if (n == 0) return dim3(1);
  return dim3(static_cast<unsigned int>((n + static_cast<uint64_t>(block) - 1) / static_cast<uint64_t>(block)));
}

enum DropMod { DROP_ROW = 1, DROP_TRI_OUT, DROP_TRI_IN, DROP_TRI_START, DROP_TRI_END };

inline void add_inplace(HipContext& ctx, const HipSlice& dst, const HipSlice& src, size_t n) {
  if (n == 0) return;
  hipLaunchKernelGGL(k::af2_add_inplace, grid_1d(n), dim3(256), 0, ctx.stream,
                     dst.ptr<float>(), src.ptr<float>(), static_cast<uint64_t>(n));
}

inline void add3(HipContext& ctx, const HipSlice& out, const HipSlice& a, const HipSlice& b, size_t n) {
  if (n == 0) return;
  hipLaunchKernelGGL(k::af2_add3, grid_1d(n), dim3(256), 0, ctx.stream,
                     out.ptr<float>(), a.ptr<float>(), b.ptr<float>(), static_cast<uint64_t>(n));
}

inline void scale_inplace(HipContext& ctx, const HipSlice& x, float a, size_t n) {
  if (n == 0) return;
  hipLaunchKernelGGL(k::af2_scale_inplace, grid_1d(n), dim3(256), 0, ctx.stream,
                     x.ptr<float>(), a, static_cast<uint64_t>(n));
}

inline void sigmoid_inplace(HipContext& ctx, const HipSlice& x, size_t n) {
  if (n == 0) return;
  hipLaunchKernelGGL(k::af2_sigmoid_inplace, grid_1d(n), dim3(256), 0, ctx.stream,
                     x.ptr<float>(), static_cast<uint64_t>(n));
}

inline void mul_out(HipContext& ctx, const HipSlice& y, const HipSlice& a, const HipSlice& b, size_t n) {
  if (n == 0) return;
  hipLaunchKernelGGL(k::af2_mul_out, grid_1d(n), dim3(256), 0, ctx.stream,
                     y.ptr<float>(), a.ptr<float>(), b.ptr<float>(), static_cast<uint64_t>(n));
}

inline void relu_out(HipContext& ctx, const HipSlice& y, const HipSlice& x, size_t n) {
  if (n == 0) return;
  hipLaunchKernelGGL(k::af2_relu_out, grid_1d(n), dim3(256), 0, ctx.stream,
                     y.ptr<float>(), x.ptr<float>(), static_cast<uint64_t>(n));
}

inline void relu_bwd_inplace(HipContext& ctx, const HipSlice& d, const HipSlice& pre, size_t n) {
  if (n == 0) return;
  hipLaunchKernelGGL(k::af2_relu_bwd_inplace, grid_1d(n), dim3(256), 0, ctx.stream,
                     d.ptr<float>(), pre.ptr<float>(), static_cast<uint64_t>(n));
}

inline void gate_bwd(HipContext& ctx, const HipSlice& dy, const HipSlice& a, const HipSlice& sig,
                     const HipSlice& da, const HipSlice& dpre, size_t n) {
  if (n == 0) return;
  hipLaunchKernelGGL(k::af2_gate_bwd, grid_1d(n), dim3(256), 0, ctx.stream,
                     dy.ptr<float>(), a.ptr<float>(), sig.ptr<float>(),
                     da.valid() ? da.ptr<float>() : nullptr, dpre.ptr<float>(),
                     static_cast<uint64_t>(n), da.valid() ? 1 : 0);
}

inline void bias_add(HipContext& ctx, const HipSlice& y, const HipSlice& b, size_t rows, int C) {
  uint64_t total = static_cast<uint64_t>(rows) * C;
  if (total == 0) return;
  hipLaunchKernelGGL(k::af2_bias_add, grid_1d(total), dim3(256), 0, ctx.stream,
                     y.ptr<float>(), b.ptr<float>(), static_cast<uint64_t>(rows), C);
}

inline void linear_fwd_f16_in(HipContext& ctx, const Linear& l, const HipSlice& x16,
                              const HipSlice& y, size_t rows, float beta = 0.0f) {
  HipSlice w16 = lookup_f16(l.w.w);
  ctx.gemm_batched(1, false, false, static_cast<int>(rows), l.N, l.K,
                   x16, rows * l.K, w16, static_cast<size_t>(l.K) * l.N, y, rows * l.N, 1.0f, beta, true);
  if (l.hasBias && l.b.w.valid()) {
    bias_add(ctx, y, l.b.w, rows, l.N);
  }
}

inline void ln_forward_f16_only(HipContext& ctx, const LayerNorm& ln,
                                const HipSlice& x, const HipSlice& y16, size_t rows) {
  if (rows == 0) return;
  hipLaunchKernelGGL(k::af2_ln_fwd_f16, dim3(static_cast<unsigned int>(rows)), dim3(128), 0, ctx.stream,
                     x.ptr<float>(),
                     ln.g.w.valid() ? ln.g.w.ptr<float>() : nullptr,
                     ln.b.w.valid() ? ln.b.w.ptr<float>() : nullptr,
                     y16.ptr<__half>(), static_cast<uint64_t>(rows), ln.C, ln.eps,
                     ln.g.w.valid() ? 1 : 0, ln.b.w.valid() ? 1 : 0);
}

inline void row_mask_inplace(HipContext& ctx, const HipSlice& x, const HipSlice& mask, size_t rows, int C) {
  uint64_t total = static_cast<uint64_t>(rows) * C;
  if (total == 0) return;
  hipLaunchKernelGGL(k::af2_row_mask_inplace, grid_1d(total), dim3(256), 0, ctx.stream,
                     x.ptr<float>(), mask.ptr<float>(), static_cast<uint64_t>(rows), C);
}

inline void div_rows(HipContext& ctx, const HipSlice& x, const HipSlice& norm, const HipSlice& into,
                     size_t rows, int C, bool accumulateInto) {
  uint64_t total = static_cast<uint64_t>(rows) * C;
  if (total == 0) return;
  hipLaunchKernelGGL(k::af2_div_rows, grid_1d(total), dim3(256), 0, ctx.stream,
                     x.ptr<float>(), norm.ptr<float>(),
                     into.valid() ? into.ptr<float>() : nullptr,
                     static_cast<uint64_t>(rows), C, accumulateInto ? 1 : 0);
}

inline void sym_out(HipContext& ctx, const HipSlice& h, const HipSlice& out, int L, int C) {
  uint64_t total = static_cast<uint64_t>(L) * L * C;
  if (total == 0) return;
  hipLaunchKernelGGL(k::af2_sym_out, grid_1d(total), dim3(256), 0, ctx.stream,
                     h.ptr<float>(), out.ptr<float>(), L, C);
}

inline void swap01_batch(HipContext& ctx, const HipSlice& in, const HipSlice& out,
                         int batch, int A, int B, int C,
                         bool accumulate = false, const HipSlice& base = HipSlice{}) {
  uint64_t total = static_cast<uint64_t>(batch) * A * B * C;
  if (total == 0) return;
  hipLaunchKernelGGL(k::af2_swap01_batch, grid_1d(total), dim3(256), 0, ctx.stream,
                     in.ptr<float>(), out.ptr<float>(),
                     base.valid() ? base.ptr<float>() : nullptr,
                     batch, A, B, C, accumulate ? 1 : 0, base.valid() ? 1 : 0);
}

inline void transpose_batch(HipContext& ctx, const HipSlice& in, const HipSlice& out,
                            int batch, int R, int C) {
  uint64_t total = static_cast<uint64_t>(batch) * R * C;
  if (total == 0) return;
  hipLaunchKernelGGL(k::af2_transpose_batch, grid_1d(total), dim3(256), 0, ctx.stream,
                     in.ptr<float>(), out.ptr<float>(), batch, R, C);
}

inline LnSave ln_forward(HipContext& ctx, ChunkedArena& arena, const LayerNorm& ln,
                         const HipSlice& x, const HipSlice& y, size_t rows) {
  LnSave s{x, arena.alloc<float>(rows), arena.alloc<float>(rows)};
  if (rows == 0) return s;
  hipLaunchKernelGGL(k::af2_ln_fwd, dim3(static_cast<unsigned int>(rows)), dim3(128), 0, ctx.stream,
                     x.ptr<float>(),
                     ln.g.w.valid() ? ln.g.w.ptr<float>() : nullptr,
                     ln.b.w.valid() ? ln.b.w.ptr<float>() : nullptr,
                     y.ptr<float>(), s.mean.ptr<float>(), s.rstd.ptr<float>(),
                     static_cast<uint64_t>(rows), ln.C, ln.eps,
                     ln.g.w.valid() ? 1 : 0, ln.b.w.valid() ? 1 : 0);
  return s;
}

inline void ln_backward_dx(HipContext& ctx, const LayerNorm& ln, const LnSave& s,
                           const HipSlice& dy, const HipSlice& dx, size_t rows, bool accumulate) {
  if (rows == 0) return;
  hipLaunchKernelGGL(k::af2_ln_bwd_dx, dim3(static_cast<unsigned int>(rows)), dim3(128), 0, ctx.stream,
                     s.x.ptr<float>(), dy.ptr<float>(),
                     ln.g.w.valid() ? ln.g.w.ptr<float>() : nullptr,
                     s.mean.ptr<float>(), s.rstd.ptr<float>(), dx.ptr<float>(),
                     static_cast<uint64_t>(rows), ln.C,
                     ln.g.w.valid() ? 1 : 0, accumulate ? 1 : 0);
}

inline void evo_dropout(HipContext& ctx, const Block& b, DropMod mod, const HipSlice& x,
                        int A, int Bd, int C, bool trans, int batch) {
  if (!b.dropout) return;
  float rate = (mod == DROP_ROW) ? 0.15f : 0.25f;
  int perRow = (mod != DROP_TRI_END) ? 1 : 0;
  uint64_t seed = mix64_host(b.dropSeed * 8ull + static_cast<uint64_t>(mod));
  uint64_t total = static_cast<uint64_t>(batch) * A * Bd * C;
  hipLaunchKernelGGL(k::af2_evo_dropout, grid_1d(total), dim3(256), 0, ctx.stream,
                     x.ptr<float>(), seed, batch, A, Bd, C, perRow, trans ? 1 : 0, rate);
}

inline void sm_dropout(HipContext& ctx, const StructureModule& m, const HipSlice& x,
                       size_t n, int iter, int which) {
  if (m.dropRate <= 0.0f) return;
  uint64_t seed = m.dropSeed * 64ull + static_cast<uint64_t>(iter) * 2ull + static_cast<uint64_t>(which) + 1ull;
  hipLaunchKernelGGL(k::af2_sm_dropout, grid_1d(n), dim3(256), 0, ctx.stream,
                     x.ptr<float>(), static_cast<uint64_t>(n), seed, m.dropRate);
}

// ----------------------------------------------------------------------------
// SDPA Forward & Backward (chunked over B, zero atomics)
// ----------------------------------------------------------------------------

inline int sdpa_chunk(int B, int H, int Q, int K, int D, int mats, int vecs) {
  size_t per = static_cast<size_t>(mats) * H * Q * K * sizeof(float) +
               static_cast<size_t>(vecs) * H * std::max(Q, K) * D * sizeof(float);
  if (per == 0) return B;
  return static_cast<int>(std::max<size_t>(1, std::min<size_t>(static_cast<size_t>(B), kAttnChunkBytes / per)));
}

inline void sdpa_forward(HipContext& ctx, ChunkedArena& arena,
                         int B, int H, int Q, int K, int D, float scale,
                         const HipSlice& q, int ldq, const HipSlice& k_s, int ldk,
                         const HipSlice& v, int ldv, const HipSlice& mask,
                         const HipSlice& bias, int bdiv,
                         const HipSlice& o, int ldo, bool allow_f16 = false) {
  ArenaScope sc(arena);
  const bool use16 = allow_f16 && fast_f16_active() && (Q >= 64) && (D % 4 == 0);
  int chunk = sdpa_chunk(B, H, Q, K, D, use16 ? 2 : 1, 3);
  HipSlice S = arena.alloc<float>(static_cast<size_t>(chunk) * H * Q * K);
  HipSlice S16 = use16 ? arena.alloc<__half>(static_cast<size_t>(chunk) * H * Q * K) : HipSlice{};
  size_t hq = static_cast<size_t>(chunk) * H * Q * D;
  size_t hk = static_cast<size_t>(chunk) * H * K * D;
  HipSlice qh = use16 ? arena.alloc<__half>(hq) : arena.alloc<float>(hq);
  HipSlice kh = use16 ? arena.alloc<__half>(hk) : arena.alloc<float>(hk);
  HipSlice vh = use16 ? arena.alloc<__half>(hk) : arena.alloc<float>(hk);
  HipSlice oh = use16 ? arena.alloc<float>(hq) : qh;

  for (int b0 = 0; b0 < B; b0 += chunk) {
    int nb = std::min(chunk, B - b0);
    size_t nq = static_cast<size_t>(nb) * Q * H * D;
    size_t nk = static_cast<size_t>(nb) * K * H * D;

    HipSlice q_sub = q.subslice(static_cast<size_t>(b0) * Q * ldq * sizeof(float), static_cast<size_t>(nb) * Q * ldq * sizeof(float));
    HipSlice k_sub = k_s.subslice(static_cast<size_t>(b0) * K * ldk * sizeof(float), static_cast<size_t>(nb) * K * ldk * sizeof(float));
    HipSlice v_sub = v.subslice(static_cast<size_t>(b0) * K * ldv * sizeof(float), static_cast<size_t>(nb) * K * ldv * sizeof(float));

    if (use16) {
      hipLaunchKernelGGL(k::af2_to_heads_f16, grid_1d(nq), dim3(256), 0, ctx.stream,
                         q_sub.ptr<float>(), qh.ptr<__half>(), nb, Q, H, D, ldq);
      hipLaunchKernelGGL(k::af2_to_heads_f16, grid_1d(nk), dim3(256), 0, ctx.stream,
                         k_sub.ptr<float>(), kh.ptr<__half>(), nb, K, H, D, ldk);
      hipLaunchKernelGGL(k::af2_to_heads_f16, grid_1d(nk), dim3(256), 0, ctx.stream,
                         v_sub.ptr<float>(), vh.ptr<__half>(), nb, K, H, D, ldv);
    } else {
      hipLaunchKernelGGL(k::af2_to_heads, grid_1d(nq), dim3(256), 0, ctx.stream,
                         q_sub.ptr<float>(), qh.ptr<float>(), nb, Q, H, D, ldq);
      hipLaunchKernelGGL(k::af2_to_heads, grid_1d(nk), dim3(256), 0, ctx.stream,
                         k_sub.ptr<float>(), kh.ptr<float>(), nb, K, H, D, ldk);
      hipLaunchKernelGGL(k::af2_to_heads, grid_1d(nk), dim3(256), 0, ctx.stream,
                         v_sub.ptr<float>(), vh.ptr<float>(), nb, K, H, D, ldv);
    }

    ctx.gemm_batched(nb * H, false, true, Q, K, D,
                     qh, static_cast<size_t>(Q) * D, kh, static_cast<size_t>(K) * D, S, static_cast<size_t>(Q) * K,
                     scale, 0.0f, use16);

    k::SdpaParams sp{nb, b0, H, Q, K, mask.valid() ? 1 : 0, bias.valid() ? 1 : 0,
                     bdiv, (bdiv > 0) ? (B / bdiv) : 1, 1};
    unsigned int total_rows = static_cast<unsigned int>(static_cast<size_t>(nb) * H * Q);
    if (use16) {
      hipLaunchKernelGGL(k::af2_sdpa_softmax_bias_f16, dim3(total_rows), dim3(128), 0, ctx.stream,
                         S.ptr<float>(), S16.ptr<__half>(),
                         mask.valid() ? mask.ptr<float>() : nullptr,
                         bias.valid() ? bias.ptr<float>() : nullptr, sp);
      ctx.gemm_batched(nb * H, false, false, Q, D, K,
                       S16, static_cast<size_t>(Q) * K, vh, static_cast<size_t>(K) * D, oh, static_cast<size_t>(Q) * D,
                       1.0f, 0.0f, true);
    } else {
      hipLaunchKernelGGL(k::af2_sdpa_softmax_bias, dim3(total_rows), dim3(128), 0, ctx.stream,
                         S.ptr<float>(),
                         mask.valid() ? mask.ptr<float>() : nullptr,
                         bias.valid() ? bias.ptr<float>() : nullptr, sp);
      ctx.gemm_batched(nb * H, false, false, Q, D, K,
                       S, static_cast<size_t>(Q) * K, vh, static_cast<size_t>(K) * D, oh, static_cast<size_t>(Q) * D,
                       1.0f, 0.0f, false);
    }

    HipSlice o_sub = o.subslice(static_cast<size_t>(b0) * Q * ldo * sizeof(float), static_cast<size_t>(nb) * Q * ldo * sizeof(float));
    hipLaunchKernelGGL(k::af2_from_heads, grid_1d(nq), dim3(256), 0, ctx.stream,
                       oh.ptr<float>(), o_sub.ptr<float>(), nb, Q, H, D, ldo, 0, 1.0f);
  }
}

inline void sdpa_backward(HipContext& ctx, ChunkedArena& arena,
                          int B, int H, int Q, int K, int D, float scale,
                          const HipSlice& q, int ldq, const HipSlice& k_s, int ldk,
                          const HipSlice& v, int ldv, const HipSlice& mask,
                          const HipSlice& bias, int bdiv, const HipSlice& dnb,
                          const HipSlice& dO, int lddo,
                          const HipSlice& dq, int lddq, const HipSlice& dk, int lddk,
                          const HipSlice& dv, int lddv) {
  ArenaScope sc(arena);
  int chunk = sdpa_chunk(B, H, Q, K, D, 2, 5);
  HipSlice P = arena.alloc<float>(static_cast<size_t>(chunk) * H * Q * K);
  HipSlice dP = arena.alloc<float>(static_cast<size_t>(chunk) * H * Q * K);
  size_t hq = static_cast<size_t>(chunk) * H * Q * D;
  size_t hk = static_cast<size_t>(chunk) * H * K * D;
  HipSlice qh = arena.alloc<float>(hq);
  HipSlice kh = arena.alloc<float>(hk);
  HipSlice vh = arena.alloc<float>(hk);
  HipSlice doh = arena.alloc<float>(hq);
  HipSlice tmp = arena.alloc<float>(std::max(hq, hk));

  int num_groups = (bdiv > 0) ? (B / bdiv) : 1;

  for (int b0 = 0; b0 < B; b0 += chunk) {
    int nb = std::min(chunk, B - b0);
    size_t nq = static_cast<size_t>(nb) * Q * H * D;
    size_t nk = static_cast<size_t>(nb) * K * H * D;

    HipSlice q_sub = q.subslice(static_cast<size_t>(b0) * Q * ldq * sizeof(float), static_cast<size_t>(nb) * Q * ldq * sizeof(float));
    HipSlice k_sub = k_s.subslice(static_cast<size_t>(b0) * K * ldk * sizeof(float), static_cast<size_t>(nb) * K * ldk * sizeof(float));
    HipSlice v_sub = v.subslice(static_cast<size_t>(b0) * K * ldv * sizeof(float), static_cast<size_t>(nb) * K * ldv * sizeof(float));
    HipSlice do_sub = dO.subslice(static_cast<size_t>(b0) * Q * lddo * sizeof(float), static_cast<size_t>(nb) * Q * lddo * sizeof(float));

    hipLaunchKernelGGL(k::af2_to_heads, grid_1d(nq), dim3(256), 0, ctx.stream, q_sub.ptr<float>(), qh.ptr<float>(), nb, Q, H, D, ldq);
    hipLaunchKernelGGL(k::af2_to_heads, grid_1d(nk), dim3(256), 0, ctx.stream, k_sub.ptr<float>(), kh.ptr<float>(), nb, K, H, D, ldk);
    hipLaunchKernelGGL(k::af2_to_heads, grid_1d(nk), dim3(256), 0, ctx.stream, v_sub.ptr<float>(), vh.ptr<float>(), nb, K, H, D, ldv);
    hipLaunchKernelGGL(k::af2_to_heads, grid_1d(nq), dim3(256), 0, ctx.stream, do_sub.ptr<float>(), doh.ptr<float>(), nb, Q, H, D, lddo);

    ctx.gemm_batched(nb * H, false, true, Q, K, D,
                     qh, static_cast<size_t>(Q) * D, kh, static_cast<size_t>(K) * D, P, static_cast<size_t>(Q) * K,
                     scale, 0.0f, false);

    k::SdpaParams sp{nb, b0, H, Q, K, mask.valid() ? 1 : 0, bias.valid() ? 1 : 0, bdiv, num_groups, 1};
    unsigned int total_rows = static_cast<unsigned int>(static_cast<size_t>(nb) * H * Q);
    hipLaunchKernelGGL(k::af2_sdpa_softmax_bias, dim3(total_rows), dim3(128), 0, ctx.stream,
                       P.ptr<float>(),
                       mask.valid() ? mask.ptr<float>() : nullptr,
                       bias.valid() ? bias.ptr<float>() : nullptr, sp);

    // dV = P^T @ dO
    ctx.gemm_batched(nb * H, true, false, K, D, Q,
                     P, static_cast<size_t>(Q) * K, doh, static_cast<size_t>(Q) * D, tmp, static_cast<size_t>(K) * D,
                     1.0f, 0.0f, false);
    HipSlice dv_sub = dv.subslice(static_cast<size_t>(b0) * K * lddv * sizeof(float), static_cast<size_t>(nb) * K * lddv * sizeof(float));
    hipLaunchKernelGGL(k::af2_from_heads, grid_1d(nk), dim3(256), 0, ctx.stream,
                       tmp.ptr<float>(), dv_sub.ptr<float>(), nb, K, H, D, lddv, 0, 1.0f);

    // dP = dO @ V^T -> dS in place
    ctx.gemm_batched(nb * H, false, true, Q, K, D,
                     doh, static_cast<size_t>(Q) * D, vh, static_cast<size_t>(K) * D, dP, static_cast<size_t>(Q) * K,
                     1.0f, 0.0f, false);
    hipLaunchKernelGGL(k::af2_sdpa_softmax_bwd, dim3(total_rows), dim3(128), 0, ctx.stream,
                       dP.ptr<float>(), P.ptr<float>(), sp);

    if (dnb.valid()) {
      hipLaunchKernelGGL(k::af2_sdpa_bias_grad_reduce,
                         grid_1d(static_cast<uint64_t>(num_groups) * H * Q * K), dim3(256), 0, ctx.stream,
                         dP.ptr<float>(), dnb.ptr<float>(), sp);
    }

    // dQ = scale * dS @ K
    ctx.gemm_batched(nb * H, false, false, Q, D, K,
                     dP, static_cast<size_t>(Q) * K, kh, static_cast<size_t>(K) * D, tmp, static_cast<size_t>(Q) * D,
                     1.0f, 0.0f, false);
    HipSlice dq_sub = dq.subslice(static_cast<size_t>(b0) * Q * lddq * sizeof(float), static_cast<size_t>(nb) * Q * lddq * sizeof(float));
    hipLaunchKernelGGL(k::af2_from_heads, grid_1d(nq), dim3(256), 0, ctx.stream,
                       tmp.ptr<float>(), dq_sub.ptr<float>(), nb, Q, H, D, lddq, 0, scale);

    // dK = scale * dS^T @ Q
    ctx.gemm_batched(nb * H, true, false, K, D, Q,
                     dP, static_cast<size_t>(Q) * K, qh, static_cast<size_t>(Q) * D, tmp, static_cast<size_t>(K) * D,
                     1.0f, 0.0f, false);
    HipSlice dk_sub = dk.subslice(static_cast<size_t>(b0) * K * lddk * sizeof(float), static_cast<size_t>(nb) * K * lddk * sizeof(float));
    hipLaunchKernelGGL(k::af2_from_heads, grid_1d(nk), dim3(256), 0, ctx.stream,
                       tmp.ptr<float>(), dk_sub.ptr<float>(), nb, K, H, D, lddk, 0, scale);
  }
}

// ----------------------------------------------------------------------------
// Gated Attention, Global Attention, Transition, TriMul, OPM
// ----------------------------------------------------------------------------

inline AttnSave attn_forward(HipContext& ctx, ChunkedArena& arena, const Attention& a,
                             const HipSlice& x, const HipSlice& mask, const HipSlice& nb,
                             const HipSlice& out, int B, int Q, int bdiv) {
  const int HD = a.H * a.D;
  const int roles = a.gating ? 4 : 3;
  const int P = roles * HD;
  const size_t rows = static_cast<size_t>(B) * Q;

  AttnSave s{};
  s.x = x;
  s.qkvg = arena.alloc<float>(rows * P);
  s.o = arena.alloc<float>(rows * HD);
  s.og = arena.alloc<float>(rows * HD);
  s.B = B;
  s.Q = Q;
  s.bdiv = bdiv;

  ctx.gemm_batched(1, false, false, static_cast<int>(rows), P, a.C,
                   x, rows * a.C, a.Wpack, static_cast<size_t>(a.C) * P, s.qkvg, rows * P, 1.0f, 0.0f, false);
  if (a.gating) {
    hipLaunchKernelGGL(k::af2_gate_fwd_ld, grid_1d(rows * HD), dim3(256), 0, ctx.stream,
                       s.qkvg.ptr<float>(), a.bg.w.ptr<float>(), static_cast<uint64_t>(rows), HD, P, 3 * HD);
  }

  float scale = 1.0f / std::sqrt(static_cast<float>(a.D));
  HipSlice q_sl = s.qkvg;
  HipSlice k_sl = s.qkvg.subslice(static_cast<size_t>(HD) * sizeof(float), rows * P * sizeof(float) - static_cast<size_t>(HD) * sizeof(float));
  HipSlice v_sl = s.qkvg.subslice(static_cast<size_t>(2 * HD) * sizeof(float), rows * P * sizeof(float) - static_cast<size_t>(2 * HD) * sizeof(float));
  sdpa_forward(ctx, arena, B, a.H, Q, Q, a.D, scale, q_sl, P, k_sl, P, v_sl, P, mask, nb, bdiv, s.o, HD);

  if (a.gating) {
    hipLaunchKernelGGL(k::af2_gate_mul_ld, grid_1d(rows * HD), dim3(256), 0, ctx.stream,
                       s.og.ptr<float>(), s.o.ptr<float>(), s.qkvg.ptr<float>(),
                       static_cast<uint64_t>(rows), HD, P, 3 * HD);
  } else {
    ctx.copy(s.og, s.o, rows * HD * sizeof(float));
  }

  ctx.gemm_batched(1, false, false, static_cast<int>(rows), a.O, HD,
                   s.og, rows * HD, a.wo.w, static_cast<size_t>(HD) * a.O, out, rows * a.O, 1.0f, 0.0f, false);
  bias_add(ctx, out, a.bo.w, rows, a.O);
  return s;
}

inline void attn_backward(HipContext& ctx, ChunkedArena& arena, const Attention& a, const AttnSave& s,
                          const HipSlice& mask, const HipSlice& nb, const HipSlice& dout,
                          const HipSlice& dx, const HipSlice& dnb, bool accumulate) {
  ArenaScope sc(arena);
  const int B = s.B, Q = s.Q, HD = a.H * a.D;
  const int roles = a.gating ? 4 : 3;
  const int P = roles * HD;
  const size_t rows = static_cast<size_t>(B) * Q;

  HipSlice dog = arena.alloc<float>(rows * HD);
  ctx.gemm_batched(1, false, true, static_cast<int>(rows), HD, a.O,
                   dout, rows * a.O, a.wo.w, static_cast<size_t>(HD) * a.O, dog, rows * HD, 1.0f, 0.0f, false);

  HipSlice dqkvg = arena.alloc<float>(rows * P);
  HipSlice dO = arena.alloc<float>(rows * HD);
  if (a.gating) {
    hipLaunchKernelGGL(k::af2_gate_bwd_ld, grid_1d(rows * HD), dim3(256), 0, ctx.stream,
                       dog.ptr<float>(), s.o.ptr<float>(), s.qkvg.ptr<float>(),
                       dO.ptr<float>(), dqkvg.ptr<float>(), static_cast<uint64_t>(rows), HD, P, 3 * HD);
  } else {
    ctx.copy(dO, dog, rows * HD * sizeof(float));
  }

  float scale = 1.0f / std::sqrt(static_cast<float>(a.D));
  HipSlice q_sl = s.qkvg;
  HipSlice k_sl = s.qkvg.subslice(static_cast<size_t>(HD) * sizeof(float), rows * P * sizeof(float) - static_cast<size_t>(HD) * sizeof(float));
  HipSlice v_sl = s.qkvg.subslice(static_cast<size_t>(2 * HD) * sizeof(float), rows * P * sizeof(float) - static_cast<size_t>(2 * HD) * sizeof(float));
  HipSlice dq_sl = dqkvg;
  HipSlice dk_sl = dqkvg.subslice(static_cast<size_t>(HD) * sizeof(float), rows * P * sizeof(float) - static_cast<size_t>(HD) * sizeof(float));
  HipSlice dv_sl = dqkvg.subslice(static_cast<size_t>(2 * HD) * sizeof(float), rows * P * sizeof(float) - static_cast<size_t>(2 * HD) * sizeof(float));
  sdpa_backward(ctx, arena, B, a.H, Q, Q, a.D, scale, q_sl, P, k_sl, P, v_sl, P,
                mask, nb, s.bdiv, dnb, dO, HD, dq_sl, P, dk_sl, P, dv_sl, P);

  ctx.gemm_batched(1, false, true, static_cast<int>(rows), a.C, P,
                   dqkvg, rows * P, a.Wpack, static_cast<size_t>(a.C) * P, dx, rows * a.C,
                   1.0f, accumulate ? 1.0f : 0.0f, false);
}

inline GaSave ga_forward(HipContext& ctx, ChunkedArena& arena, const GlobalAttention& a,
                         const HipSlice& x, const HipSlice& mask, const HipSlice& out,
                         int B, int S) {
  const size_t rows = static_cast<size_t>(B) * S;
  const int HD = a.H * a.D;
  GaSave s{x, arena.alloc<float>(rows * a.D), arena.alloc<float>(rows * a.D),
           arena.alloc<float>(rows * HD), arena.alloc<float>(static_cast<size_t>(B) * a.H * S),
           arena.alloc<float>(static_cast<size_t>(B) * HD), arena.alloc<float>(static_cast<size_t>(B) * HD), B, S};
  ctx.gemm_batched(1, false, false, static_cast<int>(rows), a.D, a.C, x, rows * a.C, a.wk.w, static_cast<size_t>(a.C) * a.D, s.k, rows * a.D);
  ctx.gemm_batched(1, false, false, static_cast<int>(rows), a.D, a.C, x, rows * a.C, a.wv.w, static_cast<size_t>(a.C) * a.D, s.v, rows * a.D);
  ctx.gemm_batched(1, false, false, static_cast<int>(rows), HD, a.C, x, rows * a.C, a.wg.w, static_cast<size_t>(a.C) * HD, s.g, rows * HD);
  bias_add(ctx, s.g, a.bg.w, rows, HD);
  sigmoid_inplace(ctx, s.g, rows * HD);

  hipLaunchKernelGGL(k::af2_ga_fwd, dim3(static_cast<unsigned int>(B)), dim3(128), 0, ctx.stream,
                     x.ptr<float>(), mask.ptr<float>(), a.wq.w.ptr<float>(),
                     s.k.ptr<float>(), s.v.ptr<float>(), s.q.ptr<float>(),
                     s.w.ptr<float>(), s.wa.ptr<float>(), B, S, a.C, a.H, a.D);

  ArenaScope sc(arena);
  HipSlice y = arena.alloc<float>(rows * HD);
  hipLaunchKernelGGL(k::af2_ga_mix, grid_1d(rows * HD), dim3(256), 0, ctx.stream,
                     s.wa.ptr<float>(), s.g.ptr<float>(), y.ptr<float>(), B, S, HD);
  ctx.gemm_batched(1, false, false, static_cast<int>(rows), a.C, HD, y, rows * HD, a.wo.w, static_cast<size_t>(HD) * a.C, out, rows * a.C);
  bias_add(ctx, out, a.bo.w, rows, a.C);
  return s;
}

inline void ga_backward(HipContext& ctx, ChunkedArena& arena, const GlobalAttention& a, const GaSave& s,
                        const HipSlice& mask, const HipSlice& dout, const HipSlice& dx, bool accumulate) {
  ArenaScope sc(arena);
  const int B = s.B, S = s.S, HD = a.H * a.D;
  const size_t rows = static_cast<size_t>(B) * S;

  HipSlice dy = arena.alloc<float>(rows * HD);
  ctx.gemm_batched(1, false, true, static_cast<int>(rows), HD, a.C, dout, rows * a.C, a.wo.w, static_cast<size_t>(HD) * a.C, dy, rows * HD);

  HipSlice dwa = arena.alloc<float>(static_cast<size_t>(B) * HD);
  HipSlice dgp = arena.alloc<float>(rows * HD);
  hipLaunchKernelGGL(k::af2_ga_mix_bwd, grid_1d(static_cast<uint64_t>(B) * HD), dim3(256), 0, ctx.stream,
                     dy.ptr<float>(), s.wa.ptr<float>(), s.g.ptr<float>(), dwa.ptr<float>(), dgp.ptr<float>(), B, S, HD);

  HipSlice dq = arena.alloc<float>(static_cast<size_t>(B) * HD);
  HipSlice dk = arena.alloc<float>(rows * a.D);
  HipSlice dv = arena.alloc<float>(rows * a.D);
  HipSlice dsAll = arena.alloc<float>(static_cast<size_t>(B) * a.H * S);
  hipLaunchKernelGGL(k::af2_ga_bwd, dim3(static_cast<unsigned int>(B)), dim3(128), 0, ctx.stream,
                     s.q.ptr<float>(), s.k.ptr<float>(), s.v.ptr<float>(), s.w.ptr<float>(),
                     dwa.ptr<float>(), dq.ptr<float>(), dk.ptr<float>(), dv.ptr<float>(), dsAll.ptr<float>(),
                     B, S, a.H, a.D);

  float scale = 1.0f / std::sqrt(static_cast<float>(a.D));
  HipSlice dqa = arena.alloc<float>(static_cast<size_t>(B) * a.C);
  ctx.gemm_batched(1, false, true, B, a.C, HD, dq, static_cast<size_t>(B) * HD, a.wq.w, static_cast<size_t>(a.C) * HD, dqa, static_cast<size_t>(B) * a.C, scale, 0.0f);

  ctx.gemm_batched(1, false, true, static_cast<int>(rows), a.C, a.D, dk, rows * a.D, a.wk.w, static_cast<size_t>(a.C) * a.D, dx, rows * a.C,
                   1.0f, accumulate ? 1.0f : 0.0f);
  ctx.gemm_batched(1, false, true, static_cast<int>(rows), a.C, a.D, dv, rows * a.D, a.wv.w, static_cast<size_t>(a.C) * a.D, dx, rows * a.C, 1.0f, 1.0f);
  ctx.gemm_batched(1, false, true, static_cast<int>(rows), a.C, HD, dgp, rows * HD, a.wg.w, static_cast<size_t>(a.C) * HD, dx, rows * a.C, 1.0f, 1.0f);

  HipSlice msum = arena.alloc<float>(B);
  hipLaunchKernelGGL(k::af2_mask_sum, grid_1d(static_cast<uint64_t>(B)), dim3(256), 0, ctx.stream,
                     mask.ptr<float>(), msum.ptr<float>(), B, S);
  hipLaunchKernelGGL(k::af2_ga_mean_bwd, grid_1d(rows * a.C), dim3(256), 0, ctx.stream,
                     mask.ptr<float>(), msum.ptr<float>(), dqa.ptr<float>(), dx.ptr<float>(), B, S, a.C);
}

inline TransSave trans_forward(HipContext& ctx, ChunkedArena& arena, const Transition& t,
                               const HipSlice& x, const HipSlice& out, size_t rows) {
  TransSave s{};
  s.rows = rows;
  s.xn = arena.alloc<float>(rows * t.ln.C);
  s.ln = ln_forward(ctx, arena, t.ln, x, s.xn, rows);
  s.h = arena.alloc<float>(rows * t.l1.N);
  linear_fwd(ctx, t.l1, s.xn, s.h, rows);
  relu_out(ctx, s.h, s.h, rows * t.l1.N);
  linear_fwd(ctx, t.l2, s.h, out, rows);
  return s;
}

inline void trans_backward(HipContext& ctx, ChunkedArena& arena, const Transition& t, const TransSave& s,
                           const HipSlice& dout, const HipSlice& dx, bool accumulate) {
  ArenaScope sc(arena);
  size_t rows = s.rows, n = rows * t.l1.N;
  HipSlice dr = arena.alloc<float>(n);
  linear_bwd_dx(ctx, t.l2, dout, dr, rows, false);
  relu_bwd_inplace(ctx, dr, s.h, n);
  HipSlice dxn = arena.alloc<float>(rows * t.ln.C);
  linear_bwd_dx(ctx, t.l1, dr, dxn, rows, false);
  ln_backward_dx(ctx, t.ln, s.ln, dxn, dx, rows, accumulate);
}

inline TriMulSave trimul_forward(HipContext& ctx, ChunkedArena& arena, const TriMul& m,
                                 const HipSlice& pair, const HipSlice& mask,
                                 const HipSlice& out, int L, int batch) {
  const size_t pr1 = static_cast<size_t>(L) * L;
  const size_t rows = static_cast<size_t>(batch) * pr1;
  const int I2 = 2 * m.I;

  TriMulSave s{};
  s.L = L; s.batch = batch;
  s.xn = arena.alloc<float>(rows * m.C);
  s.lnIn = ln_forward(ctx, arena, m.lnIn, pair, s.xn, rows);
  s.proj = arena.alloc<float>(rows * I2);
  s.gate = arena.alloc<float>(rows * I2);
  linear_fwd(ctx, m.proj, s.xn, s.proj, rows);
  if (m.masked && mask.valid()) row_mask_inplace(ctx, s.proj, mask, rows, I2);
  linear_fwd(ctx, m.gate, s.xn, s.gate, rows);
  sigmoid_inplace(ctx, s.gate, rows * I2);

  s.A = arena.alloc<float>(static_cast<size_t>(batch) * m.I * pr1);
  s.B = arena.alloc<float>(static_cast<size_t>(batch) * m.I * pr1);
  s.center = arena.alloc<float>(rows * m.I);
  s.cn = arena.alloc<float>(rows * m.I);
  s.og = arena.alloc<float>(rows * m.C);

  {
    ArenaScope sc(arena);
    unsigned int gx2 = static_cast<unsigned int>((I2 + 31) / 32);
    unsigned int gx1 = static_cast<unsigned int>((m.I + 31) / 32);
    unsigned int gy = static_cast<unsigned int>((pr1 + 31) / 32);
    hipLaunchKernelGGL(k::af2_tri_split_ab_tiled, dim3(gx2, gy, static_cast<unsigned int>(batch)), dim3(32, 8, 1), 0, ctx.stream,
                       s.proj.ptr<float>(), s.gate.ptr<float>(), s.A.ptr<float>(), s.B.ptr<float>(),
                       static_cast<uint64_t>(pr1), m.I);
    HipSlice ccm = arena.alloc<float>(static_cast<size_t>(batch) * m.I * pr1);
    if (m.outgoing) {
      ctx.gemm_batched(batch * m.I, false, true, L, L, L, s.A, pr1, s.B, pr1, ccm, pr1, 1.0f, 0.0f);
    } else {
      ctx.gemm_batched(batch * m.I, true, false, L, L, L, s.B, pr1, s.A, pr1, ccm, pr1, 1.0f, 0.0f);
    }
    hipLaunchKernelGGL(k::af2_tri_merge_center_tiled, dim3(gx1, gy, static_cast<unsigned int>(batch)), dim3(32, 8, 1), 0, ctx.stream,
                       ccm.ptr<float>(), s.center.ptr<float>(), static_cast<uint64_t>(pr1), m.I);
  }

  s.lnC = ln_forward(ctx, arena, m.lnCenter, s.center, s.cn, rows);
  linear_fwd(ctx, m.out, s.cn, out, rows);
  linear_fwd(ctx, m.gating, s.xn, s.og, rows);
  sigmoid_inplace(ctx, s.og, rows * m.C);
  mul_out(ctx, out, out, s.og, rows * m.C);
  return s;
}

inline void trimul_backward(HipContext& ctx, ChunkedArena& arena, const TriMul& m, const TriMulSave& s,
                            const HipSlice& mask, const HipSlice& dout, const HipSlice& dpair) {
  ArenaScope sc(arena);
  const int L = s.L, batch = s.batch, I2 = 2 * m.I;
  const size_t pr1 = static_cast<size_t>(L) * L;
  const size_t rows = static_cast<size_t>(batch) * pr1;

  HipSlice pre = arena.alloc<float>(rows * m.C);
  linear_fwd(ctx, m.out, s.cn, pre, rows);
  HipSlice dpre = arena.alloc<float>(rows * m.C);
  HipSlice dgl = arena.alloc<float>(rows * m.C);
  gate_bwd(ctx, dout, pre, s.og, dpre, dgl, rows * m.C);

  HipSlice dxn = arena.alloc<float>(rows * m.C);
  linear_bwd_dx(ctx, m.gating, dgl, dxn, rows, false);

  HipSlice dcn = arena.alloc<float>(rows * m.I);
  linear_bwd_dx(ctx, m.out, dpre, dcn, rows, false);

  HipSlice dcenter = arena.alloc<float>(rows * m.I);
  ln_backward_dx(ctx, m.lnCenter, s.lnC, dcn, dcenter, rows, false);

  unsigned int gx1 = static_cast<unsigned int>((m.I + 31) / 32);
  unsigned int gx2 = static_cast<unsigned int>((I2 + 31) / 32);
  unsigned int gy = static_cast<unsigned int>((pr1 + 31) / 32);
  HipSlice dccm = arena.alloc<float>(static_cast<size_t>(batch) * m.I * pr1);
  hipLaunchKernelGGL(k::af2_tri_split_dcenter_tiled, dim3(gx1, gy, static_cast<unsigned int>(batch)), dim3(32, 8, 1), 0, ctx.stream,
                     dcenter.ptr<float>(), dccm.ptr<float>(), static_cast<uint64_t>(pr1), m.I);

  HipSlice dA = arena.alloc<float>(static_cast<size_t>(batch) * m.I * pr1);
  HipSlice dB = arena.alloc<float>(static_cast<size_t>(batch) * m.I * pr1);
  if (m.outgoing) {
    ctx.gemm_batched(batch * m.I, false, false, L, L, L, dccm, pr1, s.B, pr1, dA, pr1, 1.0f, 0.0f);
    ctx.gemm_batched(batch * m.I, true, false, L, L, L, dccm, pr1, s.A, pr1, dB, pr1, 1.0f, 0.0f);
  } else {
    ctx.gemm_batched(batch * m.I, false, false, L, L, L, s.B, pr1, dccm, pr1, dA, pr1, 1.0f, 0.0f);
    ctx.gemm_batched(batch * m.I, false, true, L, L, L, s.A, pr1, dccm, pr1, dB, pr1, 1.0f, 0.0f);
  }

  HipSlice dproj = arena.alloc<float>(rows * I2);
  HipSlice dgp = arena.alloc<float>(rows * I2);
  hipLaunchKernelGGL(k::af2_tri_merge_gate_bwd_tiled, dim3(gx2, gy, static_cast<unsigned int>(batch)), dim3(32, 8, 1), 0, ctx.stream,
                     dA.ptr<float>(), dB.ptr<float>(), s.proj.ptr<float>(), s.gate.ptr<float>(),
                     (m.masked && mask.valid()) ? mask.ptr<float>() : nullptr,
                     dproj.ptr<float>(), dgp.ptr<float>(),
                     static_cast<uint64_t>(pr1), m.I, (m.masked && mask.valid()) ? 1 : 0);

  linear_bwd_dx(ctx, m.proj, dproj, dxn, rows, true);
  linear_bwd_dx(ctx, m.gate, dgp, dxn, rows, true);
  ln_backward_dx(ctx, m.lnIn, s.lnIn, dxn, dpair, rows, true);
}

inline OpmSave opm_forward(HipContext& ctx, ChunkedArena& arena, const Opm& m,
                           const HipSlice& msa, const HipSlice& msaMask,
                           const HipSlice& pair, int S, int L, int batch) {
  const size_t pr1 = static_cast<size_t>(L) * L;
  const size_t pr = static_cast<size_t>(batch) * pr1;
  const size_t rows = static_cast<size_t>(batch) * S * L;
  const int OO = m.O * m.O;

  OpmSave s{};
  s.S = S; s.L = L; s.batch = batch;
  s.factored = (S >= 1 && S <= 16 && m.wt.valid());
  s.xn = arena.alloc<float>(rows * m.C);
  s.ln = ln_forward(ctx, arena, m.ln, msa, s.xn, rows);
  s.lm = arena.alloc<float>(rows * m.O);
  s.rm = arena.alloc<float>(rows * m.O);
  linear_fwd(ctx, m.left, s.xn, s.lm, rows);
  linear_fwd(ctx, m.right, s.xn, s.rm, rows);
  if (msaMask.valid()) {
    row_mask_inplace(ctx, s.lm, msaMask, rows, m.O);
    row_mask_inplace(ctx, s.rm, msaMask, rows, m.O);
  }
  s.norm = arena.alloc<float>(pr);
  hipLaunchKernelGGL(k::af2_opm_norm_batch, grid_1d(pr), dim3(256), 0, ctx.stream,
                     msaMask.ptr<float>(), s.norm.ptr<float>(), batch, S, L, 0);

  ArenaScope sc(arena);
  HipSlice act = arena.alloc<float>(pr * m.Cz);
  if (s.factored) {
    HipSlice U = arena.alloc<float>(rows * m.O * m.Cz);
    ctx.gemm_batched(1, false, false, static_cast<int>(rows), m.O * m.Cz, m.O,
                     s.rm, rows * m.O, m.wt, static_cast<size_t>(OO) * m.Cz, U, rows * m.O * m.Cz);
    HipSlice T = arena.alloc<float>(rows * m.O * m.Cz);
    hipLaunchKernelGGL(k::af2_opm_permute_u, grid_1d(rows * m.O * m.Cz), dim3(256), 0, ctx.stream,
                       U.ptr<float>(), T.ptr<float>(), batch, S, L, m.O, m.Cz, 0);

    HipSlice Lt = s.lm;
    if (S > 1) {
      Lt = arena.alloc<float>(rows * m.O);
      swap01_batch(ctx, s.lm, Lt, batch, S, L, m.O);
    }
    ctx.gemm_batched(batch, false, false, L, L * m.Cz, S * m.O,
                     Lt, static_cast<size_t>(S) * L * m.O, T, static_cast<size_t>(S) * L * m.O * m.Cz,
                     act, pr1 * m.Cz, 1.0f, 0.0f);
  } else {
    const int LO = L * m.O;
    HipSlice o2 = arena.alloc<float>(static_cast<size_t>(LO) * LO);
    HipSlice op_buf = arena.alloc<float>(pr1 * OO);
    for (int bat = 0; bat < batch; ++bat) {
      HipSlice lmB = s.lm.subslice(static_cast<size_t>(bat) * S * LO * sizeof(float), static_cast<size_t>(S) * LO * sizeof(float));
      HipSlice rmB = s.rm.subslice(static_cast<size_t>(bat) * S * LO * sizeof(float), static_cast<size_t>(S) * LO * sizeof(float));
      ctx.gemm_batched(1, true, false, LO, LO, S, lmB, static_cast<size_t>(S) * LO, rmB, static_cast<size_t>(S) * LO, o2, static_cast<size_t>(LO) * LO);
      hipLaunchKernelGGL(k::af2_outer_to_pair, grid_1d(pr1 * OO), dim3(256), 0, ctx.stream,
                         o2.ptr<float>(), op_buf.ptr<float>(), L, m.O, 0);
      HipSlice actB = act.subslice(static_cast<size_t>(bat) * pr1 * m.Cz * sizeof(float), pr1 * m.Cz * sizeof(float));
      ctx.gemm_batched(1, false, false, static_cast<int>(pr1), m.Cz, OO, op_buf, pr1 * OO, m.wo.w, static_cast<size_t>(OO) * m.Cz, actB, pr1 * m.Cz);
    }
  }
  bias_add(ctx, act, m.bo.w, pr, m.Cz);
  div_rows(ctx, act, s.norm, pair, pr, m.Cz, true);
  return s;
}

inline void opm_backward(HipContext& ctx, ChunkedArena& arena, const Opm& m, const OpmSave& s,
                         const HipSlice& msaMask, const HipSlice& dpair, const HipSlice& dmsa) {
  ArenaScope sc(arena);
  const int S = s.S, L = s.L, batch = s.batch;
  const int OO = m.O * m.O, LO = L * m.O;
  const size_t pr1 = static_cast<size_t>(L) * L;
  const size_t pr = static_cast<size_t>(batch) * pr1;
  const size_t rows = static_cast<size_t>(batch) * S * L;

  HipSlice dact = arena.clone_f32(ctx, dpair, pr * m.Cz);
  div_rows(ctx, dact, s.norm, dact, pr, m.Cz, false);

  HipSlice dlm = arena.alloc<float>(rows * m.O);
  HipSlice drm = arena.alloc<float>(rows * m.O);

  if (s.factored) {
    ArenaScope sc2(arena);
    HipSlice U = arena.alloc<float>(rows * m.O * m.Cz);
    ctx.gemm_batched(1, false, false, static_cast<int>(rows), m.O * m.Cz, m.O,
                     s.rm, rows * m.O, m.wt, static_cast<size_t>(OO) * m.Cz, U, rows * m.O * m.Cz);
    HipSlice T = arena.alloc<float>(rows * m.O * m.Cz);
    hipLaunchKernelGGL(k::af2_opm_permute_u, grid_1d(rows * m.O * m.Cz), dim3(256), 0, ctx.stream,
                       U.ptr<float>(), T.ptr<float>(), batch, S, L, m.O, m.Cz, 0);

    HipSlice Lt = s.lm;
    if (S > 1) {
      Lt = arena.alloc<float>(rows * m.O);
      swap01_batch(ctx, s.lm, Lt, batch, S, L, m.O);
    }

    HipSlice dLt = (S == 1) ? dlm : arena.alloc<float>(rows * m.O);
    ctx.gemm_batched(batch, false, true, L, S * m.O, L * m.Cz,
                     dact, pr1 * m.Cz, T, static_cast<size_t>(S) * L * m.O * m.Cz, dLt, static_cast<size_t>(S) * L * m.O);
    if (S > 1) swap01_batch(ctx, dLt, dlm, batch, L, S, m.O);

    HipSlice dT = arena.alloc<float>(rows * m.O * m.Cz);
    ctx.gemm_batched(batch, true, false, S * m.O, L * m.Cz, L,
                     Lt, static_cast<size_t>(S) * L * m.O, dact, pr1 * m.Cz, dT, static_cast<size_t>(S) * L * m.O * m.Cz);

    hipLaunchKernelGGL(k::af2_opm_permute_u, grid_1d(rows * m.O * m.Cz), dim3(256), 0, ctx.stream,
                       dT.ptr<float>(), U.ptr<float>(), batch, S, L, m.O, m.Cz, 1);
    ctx.gemm_batched(1, false, true, static_cast<int>(rows), m.O, m.O * m.Cz,
                     U, rows * m.O * m.Cz, m.wt, static_cast<size_t>(OO) * m.Cz, drm, rows * m.O);
  } else {
    HipSlice dop = arena.alloc<float>(pr1 * OO);
    HipSlice do2 = arena.alloc<float>(static_cast<size_t>(LO) * LO);
    for (int bat = 0; bat < batch; ++bat) {
      HipSlice dactB = dact.subslice(static_cast<size_t>(bat) * pr1 * m.Cz * sizeof(float), pr1 * m.Cz * sizeof(float));
      ctx.gemm_batched(1, false, true, static_cast<int>(pr1), OO, m.Cz, dactB, pr1 * m.Cz, m.wo.w, static_cast<size_t>(OO) * m.Cz, dop, pr1 * OO);
      hipLaunchKernelGGL(k::af2_outer_to_pair, grid_1d(pr1 * OO), dim3(256), 0, ctx.stream,
                         dop.ptr<float>(), do2.ptr<float>(), L, m.O, 1);
      HipSlice lmB = s.lm.subslice(static_cast<size_t>(bat) * S * LO * sizeof(float), static_cast<size_t>(S) * LO * sizeof(float));
      HipSlice rmB = s.rm.subslice(static_cast<size_t>(bat) * S * LO * sizeof(float), static_cast<size_t>(S) * LO * sizeof(float));
      HipSlice dlmB = dlm.subslice(static_cast<size_t>(bat) * S * LO * sizeof(float), static_cast<size_t>(S) * LO * sizeof(float));
      HipSlice drmB = drm.subslice(static_cast<size_t>(bat) * S * LO * sizeof(float), static_cast<size_t>(S) * LO * sizeof(float));
      ctx.gemm_batched(1, false, true, S, LO, LO, rmB, static_cast<size_t>(S) * LO, do2, static_cast<size_t>(LO) * LO, dlmB, static_cast<size_t>(S) * LO);
      ctx.gemm_batched(1, false, false, S, LO, LO, lmB, static_cast<size_t>(S) * LO, do2, static_cast<size_t>(LO) * LO, drmB, static_cast<size_t>(S) * LO);
    }
  }

  if (msaMask.valid()) {
    row_mask_inplace(ctx, dlm, msaMask, rows, m.O);
    row_mask_inplace(ctx, drm, msaMask, rows, m.O);
  }
  HipSlice dxn = arena.alloc<float>(rows * m.C);
  linear_bwd_dx(ctx, m.left, dlm, dxn, rows, false);
  linear_bwd_dx(ctx, m.right, drm, dxn, rows, true);
  ln_backward_dx(ctx, m.ln, s.ln, dxn, dmsa, rows, true);
}

inline void pair_bias_fwd(HipContext& ctx, ChunkedArena& arena, const HipSlice& pn,
                          const HipSlice& w, const HipSlice& nb, int L, int Cz, int H, int batch) {
  ArenaScope sc(arena);
  const size_t pr1 = static_cast<size_t>(L) * L;
  const size_t pr = static_cast<size_t>(batch) * pr1;
  HipSlice t = arena.alloc<float>(pr * H);
  ctx.gemm_batched(1, false, false, static_cast<int>(pr), H, Cz, pn, pr * Cz, w, static_cast<size_t>(Cz) * H, t, pr * H);
  transpose_batch(ctx, t, nb, batch, static_cast<int>(pr1), H);
}

inline void pair_bias_bwd_dx(HipContext& ctx, ChunkedArena& arena, const HipSlice& w,
                             const HipSlice& dnb, const HipSlice& dpn, int L, int Cz, int H,
                             int batch, bool accumulate) {
  ArenaScope sc(arena);
  const size_t pr1 = static_cast<size_t>(L) * L;
  const size_t pr = static_cast<size_t>(batch) * pr1;
  HipSlice t = arena.alloc<float>(pr * H);
  transpose_batch(ctx, dnb, t, batch, H, static_cast<int>(pr1));
  ctx.gemm_batched(1, false, true, static_cast<int>(pr), Cz, H, t, pr * H, w, static_cast<size_t>(Cz) * H, dpn, pr * Cz,
                   1.0f, accumulate ? 1.0f : 0.0f);
}

// PairBlock (Templates)
inline TaSave tri_attn_fwd(HipContext& ctx, ChunkedArena& arena, const TriAttn& t, int H,
                           const HipSlice& pair, const HipSlice& pairMask,
                           const HipSlice& out, int L, int Cz) {
  TaSave s{};
  const size_t pr = static_cast<size_t>(L) * L;
  HipSlice x = pair, mask = pairMask;
  if (t.perColumn) {
    HipSlice xt = arena.alloc<float>(pr * Cz);
    swap01_batch(ctx, pair, xt, 1, L, L, Cz);
    x = xt;
    s.maskT = arena.alloc<float>(pr);
    transpose_batch(ctx, pairMask, s.maskT, 1, L, L);
    mask = s.maskT;
  }
  s.xn = arena.alloc<float>(pr * Cz);
  s.q = ln_forward(ctx, arena, t.qn, x, s.xn, pr);
  s.nb = arena.alloc<float>(pr * H);
  pair_bias_fwd(ctx, arena, s.xn, t.feat2d.w, s.nb, L, Cz, H, 1);
  HipSlice u = arena.alloc<float>(pr * Cz);
  s.a = attn_forward(ctx, arena, t.at, s.xn, mask, s.nb, u, L, L, L);
  if (out.d_ptr != pair.d_ptr) {
    ctx.copy(out, pair, pr * Cz * sizeof(float));
  }
  if (t.perColumn) swap01_batch(ctx, u, out, 1, L, L, Cz, true);
  else add_inplace(ctx, out, u, pr * Cz);
  return s;
}

inline void tri_attn_bwd(HipContext& ctx, ChunkedArena& arena, const TriAttn& t, int H,
                         const TaSave& s, const HipSlice& pairMask,
                         const HipSlice& dp, int L, int Cz) {
  ArenaScope sc(arena);
  const size_t pr = static_cast<size_t>(L) * L;
  HipSlice du = dp;
  if (t.perColumn) {
    du = arena.alloc<float>(pr * Cz);
    swap01_batch(ctx, dp, du, 1, L, L, Cz);
  }
  HipSlice dnb = arena.alloc_zeros(ctx, pr * H);
  HipSlice dxn = arena.alloc<float>(pr * Cz);
  attn_backward(ctx, arena, t.at, s.a, t.perColumn ? s.maskT : pairMask, s.nb, du, dxn, dnb, false);
  pair_bias_bwd_dx(ctx, arena, t.feat2d.w, dnb, dxn, L, Cz, H, 1, true);
  if (t.perColumn) {
    HipSlice dx = arena.alloc<float>(pr * Cz);
    ln_backward_dx(ctx, t.qn, s.q, dxn, dx, pr, false);
    swap01_batch(ctx, dx, dp, 1, L, L, Cz, true);
  } else {
    ln_backward_dx(ctx, t.qn, s.q, dxn, dp, pr, true);
  }
}

inline PairBlockSave pair_block_fwd(HipContext& ctx, ChunkedArena& arena, const PairBlock& b,
                                    const HipSlice& z, const HipSlice& pairMask, int L) {
  PairBlockSave s{};
  const size_t pr = static_cast<size_t>(L) * L, PC = pr * b.Cz;
  auto do_mul = [&](const TriMul& t, TriMulSave& sv) {
    HipSlice in = arena.clone_f32(ctx, z, PC);
    HipSlice u = arena.alloc<float>(PC);
    sv = trimul_forward(ctx, arena, t, in, pairMask, u, L, 1);
    add_inplace(ctx, z, u, PC);
  };
  auto do_att = [&](const TriAttn& t, TaSave& sv) {
    HipSlice in = arena.clone_f32(ctx, z, PC);
    sv = tri_attn_fwd(ctx, arena, t, b.H, in, pairMask, z, L, b.Cz);
  };
  if (b.attnFirst) { do_att(b.triStart, s.st); do_att(b.triEnd, s.en); do_mul(b.triOut, s.tOut); do_mul(b.triIn, s.tIn); }
  else { do_mul(b.triOut, s.tOut); do_mul(b.triIn, s.tIn); do_att(b.triStart, s.st); do_att(b.triEnd, s.en); }
  HipSlice in = arena.clone_f32(ctx, z, PC);
  HipSlice u = arena.alloc<float>(PC);
  s.tr = trans_forward(ctx, arena, b.trans, in, u, pr);
  add_inplace(ctx, z, u, PC);
  return s;
}

inline void pair_block_bwd(HipContext& ctx, ChunkedArena& arena, const PairBlock& b,
                           const PairBlockSave& s, const HipSlice& pairMask,
                           const HipSlice& dz, int L) {
  const size_t PC = static_cast<size_t>(L) * L * b.Cz;
  trans_backward(ctx, arena, b.trans, s.tr, dz, dz, true);
  auto do_mul = [&](const TriMul& t, const TriMulSave& sv) {
    ArenaScope sc(arena);
    HipSlice du = arena.clone_f32(ctx, dz, PC);
    trimul_backward(ctx, arena, t, sv, pairMask, du, dz);
  };
  auto do_att = [&](const TriAttn& t, const TaSave& sv) {
    tri_attn_bwd(ctx, arena, t, b.H, sv, pairMask, dz, L, b.Cz);
  };
  if (b.attnFirst) { do_mul(b.triIn, s.tIn); do_mul(b.triOut, s.tOut); do_att(b.triEnd, s.en); do_att(b.triStart, s.st); }
  else { do_att(b.triEnd, s.en); do_att(b.triStart, s.st); do_mul(b.triIn, s.tIn); do_mul(b.triOut, s.tOut); }
}

inline void pair_stack_fwd(HipContext& ctx, ChunkedArena& arena, const std::vector<PairBlock>& bs,
                           const HipSlice& z, const HipSlice& pairMask, int L) {
  for (const auto& b : bs) {
    ArenaScope sc(arena);
    (void)pair_block_fwd(ctx, arena, b, z, pairMask, L);
  }
}

inline void pair_stack_bwd(HipContext& ctx, ChunkedArena& arena, const std::vector<PairBlock>& bs,
                           const HipSlice& in, const HipSlice& dz, const HipSlice& pairMask, int L) {
  ArenaScope sc(arena);
  const size_t PC = static_cast<size_t>(L) * L * bs[0].Cz;
  std::vector<HipSlice> ins(bs.size());
  for (size_t k = 0; k < bs.size(); ++k) {
    ins[k] = (k == 0) ? in : arena.clone_f32(ctx, ins[k - 1], PC);
    if (k > 0) {
      ArenaScope t(arena);
      (void)pair_block_fwd(ctx, arena, bs[k - 1], ins[k], pairMask, L);
    }
  }
  for (size_t k = bs.size(); k-- > 0;) {
    ArenaScope t(arena);
    HipSlice z = arena.clone_f32(ctx, ins[k], PC);
    PairBlockSave s = pair_block_fwd(ctx, arena, bs[k], z, pairMask, L);
    pair_block_bwd(ctx, arena, bs[k], s, pairMask, dz, L);
  }
}

// Structure Module internal helpers
struct ScSave { HipSlice ra, sb[3], sc[3], r1[2]; };

inline ScSave sc_forward(HipContext& ctx, ChunkedArena& arena, const StructureModule& m,
                         const HipSlice& act, const HipSlice& ri, const HipSlice& un, int L) {
  ScSave r{};
  const int C = m.C, S = m.Csc;
  r.ra = arena.alloc<float>(static_cast<size_t>(L) * C);
  relu_out(ctx, r.ra, act, static_cast<size_t>(L) * C);
  r.sc[0] = arena.alloc<float>(static_cast<size_t>(L) * S);
  linear_fwd(ctx, m.scIn, r.ra, r.sc[0], L, 0.0f);
  linear_fwd(ctx, m.scIn1, ri, r.sc[0], L, 1.0f);
  for (int b = 0; b < 2; ++b) {
    r.sb[b] = arena.alloc<float>(static_cast<size_t>(L) * S);
    relu_out(ctx, r.sb[b], r.sc[b], static_cast<size_t>(L) * S);
    HipSlice h = arena.alloc<float>(static_cast<size_t>(L) * S);
    linear_fwd(ctx, m.res1[b], r.sb[b], h, L, 0.0f);
    r.r1[b] = arena.alloc<float>(static_cast<size_t>(L) * S);
    relu_out(ctx, r.r1[b], h, static_cast<size_t>(L) * S);
    r.sc[b + 1] = arena.clone_f32(ctx, r.sc[b], static_cast<size_t>(L) * S);
    linear_fwd(ctx, m.res2[b], r.r1[b], r.sc[b + 1], L, 1.0f);
  }
  r.sb[2] = arena.alloc<float>(static_cast<size_t>(L) * S);
  relu_out(ctx, r.sb[2], r.sc[2], static_cast<size_t>(L) * S);
  linear_fwd(ctx, m.angles, r.sb[2], un, L, 0.0f);
  return r;
}

inline void sc_backward(HipContext& ctx, ChunkedArena& arena, const StructureModule& m,
                        const ScSave& r, const HipSlice& act, const HipSlice& initial,
                        const HipSlice& dun, const HipSlice& dact, const HipSlice& dinitial, int L) {
  const int C = m.C, S = m.Csc;
  HipSlice dsc = arena.alloc<float>(static_cast<size_t>(L) * S);
  linear_bwd_dx(ctx, m.angles, dun, dsc, L, false);
  relu_bwd_inplace(ctx, dsc, r.sc[2], static_cast<size_t>(L) * S);
  for (int b = 1; b >= 0; --b) {
    HipSlice dr1 = arena.alloc<float>(static_cast<size_t>(L) * S);
    linear_bwd_dx(ctx, m.res2[b], dsc, dr1, L, false);
    HipSlice h = arena.alloc<float>(static_cast<size_t>(L) * S);
    linear_fwd(ctx, m.res1[b], r.sb[b], h, L, 0.0f);
    relu_bwd_inplace(ctx, dr1, h, static_cast<size_t>(L) * S);
    HipSlice dsb = arena.alloc<float>(static_cast<size_t>(L) * S);
    linear_bwd_dx(ctx, m.res1[b], dr1, dsb, L, false);
    relu_bwd_inplace(ctx, dsb, r.sc[b], static_cast<size_t>(L) * S);
    add_inplace(ctx, dsc, dsb, static_cast<size_t>(L) * S);
  }
  HipSlice dra = arena.alloc<float>(static_cast<size_t>(L) * C);
  linear_bwd_dx(ctx, m.scIn, dsc, dra, L, false);
  relu_bwd_inplace(ctx, dra, act, static_cast<size_t>(L) * C);
  add_inplace(ctx, dact, dra, static_cast<size_t>(L) * C);

  HipSlice dri = arena.alloc<float>(static_cast<size_t>(L) * C);
  linear_bwd_dx(ctx, m.scIn1, dsc, dri, L, false);
  relu_bwd_inplace(ctx, dri, initial, static_cast<size_t>(L) * C);
  add_inplace(ctx, dinitial, dri, static_cast<size_t>(L) * C);
}

struct IterSave {
  HipSlice qs, ks, vs, qpl, kpl, vpl, qg, kg, vg, V, attn, O, o2d, fin, upd, x1, t1, h0, h1, x2, act, u, rig;
  LnSave la, lt;
};

inline IterSave iter_forward(HipContext& ctx, ChunkedArena& arena, const StructureModule& m,
                             const SmRun& run, const HipSlice& act, const HipSlice& rig,
                             const HipSlice& mask, int L, int iter) {
  IterSave s{};
  const int H = m.H, Cs = m.Cs, Pq = m.Pq, Pv = m.Pv, C = m.C, J = Cs + 3 * Pv;
  s.qs = arena.alloc<float>(static_cast<size_t>(L) * H * Cs); linear_fwd(ctx, m.qs, act, s.qs, L);
  scale_inplace(ctx, s.qs, std::sqrt(1.0f / static_cast<float>(Cs)), static_cast<size_t>(L) * H * Cs);
  s.ks = arena.alloc<float>(static_cast<size_t>(L) * H * Cs); linear_fwd(ctx, m.ks, act, s.ks, L);
  s.vs = arena.alloc<float>(static_cast<size_t>(L) * H * Cs); linear_fwd(ctx, m.vs, act, s.vs, L);
  s.qpl = arena.alloc<float>(static_cast<size_t>(L) * H * 3 * Pq); linear_fwd(ctx, m.qp, act, s.qpl, L);
  s.kpl = arena.alloc<float>(static_cast<size_t>(L) * H * 3 * Pq); linear_fwd(ctx, m.kp, act, s.kpl, L);
  s.vpl = arena.alloc<float>(static_cast<size_t>(L) * H * 3 * Pv); linear_fwd(ctx, m.vp, act, s.vpl, L);

  s.qg = arena.alloc<float>(static_cast<size_t>(L) * H * 3 * Pq);
  s.kg = arena.alloc<float>(static_cast<size_t>(L) * H * 3 * Pq);
  s.vg = arena.alloc<float>(static_cast<size_t>(L) * H * 3 * Pv);
  hipLaunchKernelGGL(k::af2_to_global, grid_1d(static_cast<uint64_t>(L) * H * Pq), dim3(256), 0, ctx.stream,
                     s.qpl.ptr<float>(), rig.ptr<float>(), s.qg.ptr<float>(), L, H, Pq);
  hipLaunchKernelGGL(k::af2_to_global, grid_1d(static_cast<uint64_t>(L) * H * Pq), dim3(256), 0, ctx.stream,
                     s.kpl.ptr<float>(), rig.ptr<float>(), s.kg.ptr<float>(), L, H, Pq);
  hipLaunchKernelGGL(k::af2_to_global, grid_1d(static_cast<uint64_t>(L) * H * Pv), dim3(256), 0, ctx.stream,
                     s.vpl.ptr<float>(), rig.ptr<float>(), s.vg.ptr<float>(), L, H, Pv);

  s.attn = arena.alloc<float>(static_cast<size_t>(L) * H * L);
  hipLaunchKernelGGL(k::af2_ipa_logits, grid_1d(static_cast<uint64_t>(L) * H * L), dim3(256), 0, ctx.stream,
                     s.qs.ptr<float>(), s.ks.ptr<float>(), s.qg.ptr<float>(), s.kg.ptr<float>(),
                     run.b2d.ptr<float>(), run.w.ptr<float>(), mask.ptr<float>(), s.attn.ptr<float>(),
                     L, H, Cs, Pq);
  hipLaunchKernelGGL(k::af2_ipa_row_softmax, dim3(static_cast<unsigned int>(L * H)), dim3(128), 0, ctx.stream,
                     s.attn.ptr<float>(), L, H);

  s.V = arena.alloc<float>(static_cast<size_t>(L) * H * J);
  hipLaunchKernelGGL(k::af2_pack_v, grid_1d(static_cast<uint64_t>(L) * H * J), dim3(256), 0, ctx.stream,
                     s.vs.ptr<float>(), s.vg.ptr<float>(), s.V.ptr<float>(), L, H, Cs, Pv);

  s.O = arena.alloc<float>(static_cast<size_t>(L) * H * J);
  hipLaunchKernelGGL(k::af2_attn_apply, grid_1d(static_cast<uint64_t>(L) * H * J), dim3(256), 0, ctx.stream,
                     s.attn.ptr<float>(), s.V.ptr<float>(), s.O.ptr<float>(), L, H, J);

  s.o2d = arena.alloc<float>(static_cast<size_t>(L) * H * m.C2);
  ctx.gemm_batched(L, false, false, H, m.C2, L,
                   s.attn, static_cast<size_t>(H) * L, run.act2d, static_cast<size_t>(L) * m.C2, s.o2d, static_cast<size_t>(H) * m.C2, 1.0f, 0.0f);

  s.fin = arena.alloc<float>(static_cast<size_t>(L) * m.Fw());
  hipLaunchKernelGGL(k::af2_ipa_final, grid_1d(static_cast<uint64_t>(L) * H), dim3(256), 0, ctx.stream,
                     s.O.ptr<float>(), s.o2d.ptr<float>(), rig.ptr<float>(), s.fin.ptr<float>(),
                     L, H, Cs, Pv, m.C2);

  s.upd = arena.alloc<float>(static_cast<size_t>(L) * C);
  linear_fwd(ctx, m.out, s.fin, s.upd, L);
  s.x1 = arena.clone_f32(ctx, act, static_cast<size_t>(L) * C);
  add_inplace(ctx, s.x1, s.upd, static_cast<size_t>(L) * C);
  sm_dropout(ctx, m, s.x1, static_cast<size_t>(L) * C, iter, 0);
  s.t1 = arena.alloc<float>(static_cast<size_t>(L) * C);
  s.la = ln_forward(ctx, arena, m.attnLn, s.x1, s.t1, L);

  s.h0 = arena.alloc<float>(static_cast<size_t>(L) * C); linear_fwd(ctx, m.tr0, s.t1, s.h0, L);
  HipSlice r0 = arena.alloc<float>(static_cast<size_t>(L) * C); relu_out(ctx, r0, s.h0, static_cast<size_t>(L) * C);
  s.h1 = arena.alloc<float>(static_cast<size_t>(L) * C); linear_fwd(ctx, m.tr1, r0, s.h1, L);
  HipSlice r1 = arena.alloc<float>(static_cast<size_t>(L) * C); relu_out(ctx, r1, s.h1, static_cast<size_t>(L) * C);
  s.x2 = arena.clone_f32(ctx, s.t1, static_cast<size_t>(L) * C);
  linear_fwd(ctx, m.tr2, r1, s.x2, L, 1.0f);
  sm_dropout(ctx, m, s.x2, static_cast<size_t>(L) * C, iter, 1);

  s.act = arena.alloc<float>(static_cast<size_t>(L) * C);
  s.lt = ln_forward(ctx, arena, m.transLn, s.x2, s.act, L);
  s.u = arena.alloc<float>(static_cast<size_t>(L) * 6);
  linear_fwd(ctx, m.quat, s.act, s.u, L);
  s.rig = arena.alloc<float>(static_cast<size_t>(L) * 12);
  hipLaunchKernelGGL(k::af2_rigid_update, grid_1d(static_cast<uint64_t>(L), 128), dim3(128), 0, ctx.stream,
                     rig.ptr<float>(), s.u.ptr<float>(), s.rig.ptr<float>(), L);
  return s;
}

inline void iter_backward(HipContext& ctx, ChunkedArena& arena, const StructureModule& m,
                          const SmRun& run, const IterSave& s, const HipSlice& rig,
                          const HipSlice& dactOut, const HipSlice& drigOut,
                          const HipSlice& dact, const HipSlice& drig,
                          const HipSlice& dact2d, const HipSlice& db2d, int L, int iter) {
  ArenaScope sc(arena);
  const int H = m.H, Cs = m.Cs, Pq = m.Pq, Pv = m.Pv, C = m.C, J = Cs + 3 * Pv;

  ctx.fill_zero(drig, static_cast<size_t>(L) * 12 * sizeof(float));
  HipSlice du = arena.alloc<float>(static_cast<size_t>(L) * 6);
  hipLaunchKernelGGL(k::af2_rigid_update_bwd, grid_1d(static_cast<uint64_t>(L), 128), dim3(128), 0, ctx.stream,
                     rig.ptr<float>(), s.u.ptr<float>(), drigOut.ptr<float>(), drig.ptr<float>(), du.ptr<float>(), L);

  HipSlice dA = arena.clone_f32(ctx, dactOut, static_cast<size_t>(L) * C);
  linear_bwd_dx(ctx, m.quat, du, dA, L, true);

  HipSlice dx2 = arena.alloc<float>(static_cast<size_t>(L) * C);
  ln_backward_dx(ctx, m.transLn, s.lt, dA, dx2, L, false);
  sm_dropout(ctx, m, dx2, static_cast<size_t>(L) * C, iter, 1);

  HipSlice dt1 = arena.clone_f32(ctx, dx2, static_cast<size_t>(L) * C);
  {
    HipSlice dr1 = arena.alloc<float>(static_cast<size_t>(L) * C);
    HipSlice dr0 = arena.alloc<float>(static_cast<size_t>(L) * C);
    linear_bwd_dx(ctx, m.tr2, dx2, dr1, L, false);
    relu_bwd_inplace(ctx, dr1, s.h1, static_cast<size_t>(L) * C);
    linear_bwd_dx(ctx, m.tr1, dr1, dr0, L, false);
    relu_bwd_inplace(ctx, dr0, s.h0, static_cast<size_t>(L) * C);
    linear_bwd_dx(ctx, m.tr0, dr0, dt1, L, true);
  }

  HipSlice dx1 = arena.alloc<float>(static_cast<size_t>(L) * C);
  ln_backward_dx(ctx, m.attnLn, s.la, dt1, dx1, L, false);
  sm_dropout(ctx, m, dx1, static_cast<size_t>(L) * C, iter, 0);
  ctx.copy(dact, dx1, static_cast<size_t>(L) * C * sizeof(float));

  HipSlice dfin = arena.alloc<float>(static_cast<size_t>(L) * m.Fw());
  linear_bwd_dx(ctx, m.out, dx1, dfin, L, false);

  HipSlice dO = arena.alloc<float>(static_cast<size_t>(L) * H * J);
  HipSlice do2d = arena.alloc<float>(static_cast<size_t>(L) * H * m.C2);
  hipLaunchKernelGGL(k::af2_ipa_final_bwd_do, grid_1d(static_cast<uint64_t>(L) * H), dim3(256), 0, ctx.stream,
                     s.O.ptr<float>(), rig.ptr<float>(), dfin.ptr<float>(), dO.ptr<float>(), do2d.ptr<float>(),
                     L, H, Cs, Pv, m.C2);
  hipLaunchKernelGGL(k::af2_ipa_final_bwd_drig, grid_1d(static_cast<uint64_t>(L), 128), dim3(128), 0, ctx.stream,
                     s.O.ptr<float>(), rig.ptr<float>(), dfin.ptr<float>(), drig.ptr<float>(),
                     L, H, Cs, Pv, m.C2);

  HipSlice da = arena.alloc_zeros(ctx, static_cast<size_t>(L) * H * L);
  ctx.gemm_batched(L, false, true, H, L, m.C2,
                   do2d, static_cast<size_t>(H) * m.C2, run.act2d, static_cast<size_t>(L) * m.C2, da, static_cast<size_t>(H) * L, 1.0f, 1.0f);
  ctx.gemm_batched(L, true, false, L, m.C2, H,
                   s.attn, static_cast<size_t>(H) * L, do2d, static_cast<size_t>(H) * m.C2, dact2d, static_cast<size_t>(L) * m.C2, 1.0f, 1.0f);

  hipLaunchKernelGGL(k::af2_attn_apply_bwd_a, grid_1d(static_cast<uint64_t>(L) * H * L), dim3(256), 0, ctx.stream,
                     dO.ptr<float>(), s.V.ptr<float>(), da.ptr<float>(), L, H, J);
  HipSlice dV = arena.alloc<float>(static_cast<size_t>(L) * H * J);
  hipLaunchKernelGGL(k::af2_attn_apply_bwd_v, grid_1d(static_cast<uint64_t>(L) * H * J), dim3(256), 0, ctx.stream,
                     s.attn.ptr<float>(), dO.ptr<float>(), dV.ptr<float>(), L, H, J);

  HipSlice dvs = arena.alloc<float>(static_cast<size_t>(L) * H * Cs);
  HipSlice dvg = arena.alloc<float>(static_cast<size_t>(L) * H * 3 * Pv);
  hipLaunchKernelGGL(k::af2_unpack_v, grid_1d(static_cast<uint64_t>(L) * H * J), dim3(256), 0, ctx.stream,
                     dV.ptr<float>(), dvs.ptr<float>(), dvg.ptr<float>(), L, H, Cs, Pv);

  hipLaunchKernelGGL(k::af2_ipa_row_softmax_bwd, dim3(static_cast<unsigned int>(L * H)), dim3(128), 0, ctx.stream,
                     s.attn.ptr<float>(), da.ptr<float>(), L, H);

  HipSlice dqs = arena.alloc<float>(static_cast<size_t>(L) * H * Cs);
  HipSlice dks = arena.alloc<float>(static_cast<size_t>(L) * H * Cs);
  HipSlice dqg = arena.alloc<float>(static_cast<size_t>(L) * H * 3 * Pq);
  HipSlice dkg = arena.alloc<float>(static_cast<size_t>(L) * H * 3 * Pq);
  hipLaunchKernelGGL(k::af2_ipa_logits_bwd_q, grid_1d(static_cast<uint64_t>(L) * H, 128), dim3(128), 0, ctx.stream,
                     da.ptr<float>(), s.ks.ptr<float>(), s.qg.ptr<float>(), s.kg.ptr<float>(),
                     run.w.ptr<float>(), dqs.ptr<float>(), dqg.ptr<float>(), db2d.ptr<float>(),
                     L, H, Cs, Pq);
  hipLaunchKernelGGL(k::af2_ipa_logits_bwd_k, grid_1d(static_cast<uint64_t>(L) * H, 128), dim3(128), 0, ctx.stream,
                     da.ptr<float>(), s.qs.ptr<float>(), s.qg.ptr<float>(), s.kg.ptr<float>(),
                     run.w.ptr<float>(), dks.ptr<float>(), dkg.ptr<float>(),
                     L, H, Cs, Pq);

  HipSlice dqpl = arena.alloc<float>(static_cast<size_t>(L) * H * 3 * Pq);
  HipSlice dkpl = arena.alloc<float>(static_cast<size_t>(L) * H * 3 * Pq);
  HipSlice dvpl = arena.alloc<float>(static_cast<size_t>(L) * H * 3 * Pv);
  hipLaunchKernelGGL(k::af2_to_global_bwd_dloc, grid_1d(static_cast<uint64_t>(L) * H * Pq), dim3(256), 0, ctx.stream,
                     rig.ptr<float>(), dqg.ptr<float>(), dqpl.ptr<float>(), L, H, Pq);
  hipLaunchKernelGGL(k::af2_to_global_bwd_drig, grid_1d(static_cast<uint64_t>(L), 128), dim3(128), 0, ctx.stream,
                     s.qpl.ptr<float>(), dqg.ptr<float>(), drig.ptr<float>(), L, H, Pq);
  hipLaunchKernelGGL(k::af2_to_global_bwd_dloc, grid_1d(static_cast<uint64_t>(L) * H * Pq), dim3(256), 0, ctx.stream,
                     rig.ptr<float>(), dkg.ptr<float>(), dkpl.ptr<float>(), L, H, Pq);
  hipLaunchKernelGGL(k::af2_to_global_bwd_drig, grid_1d(static_cast<uint64_t>(L), 128), dim3(128), 0, ctx.stream,
                     s.kpl.ptr<float>(), dkg.ptr<float>(), drig.ptr<float>(), L, H, Pq);
  hipLaunchKernelGGL(k::af2_to_global_bwd_dloc, grid_1d(static_cast<uint64_t>(L) * H * Pv), dim3(256), 0, ctx.stream,
                     rig.ptr<float>(), dvg.ptr<float>(), dvpl.ptr<float>(), L, H, Pv);
  hipLaunchKernelGGL(k::af2_to_global_bwd_drig, grid_1d(static_cast<uint64_t>(L), 128), dim3(128), 0, ctx.stream,
                     s.vpl.ptr<float>(), dvg.ptr<float>(), drig.ptr<float>(), L, H, Pv);

  scale_inplace(ctx, dqs, std::sqrt(1.0f / static_cast<float>(Cs)), static_cast<size_t>(L) * H * Cs);
  linear_bwd_dx(ctx, m.qs, dqs, dact, L, true);
  linear_bwd_dx(ctx, m.ks, dks, dact, L, true);
  linear_bwd_dx(ctx, m.vs, dvs, dact, L, true);
  linear_bwd_dx(ctx, m.qp, dqpl, dact, L, true);
  linear_bwd_dx(ctx, m.kp, dkpl, dact, L, true);
  linear_bwd_dx(ctx, m.vp, dvpl, dact, L, true);
}

}  // namespace

// ============================================================================
// Public Engine API
// ============================================================================

uint64_t mix64_host(uint64_t x) {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

HipContext& af2_hip_ctx() {
  static std::unique_ptr<HipContext> ctx;
  static std::once_flag once;
  std::call_once(once, []() { ctx = std::make_unique<HipContext>(); });
  return *ctx;
}

void pair_mask_fwd(HipContext& ctx, const HipSlice& seqMask, const HipSlice& pairMask, int L) {
  hipLaunchKernelGGL(k::af2_pair_mask, grid_1d(static_cast<uint64_t>(L) * L), dim3(256), 0, ctx.stream,
                     seqMask.ptr<float>(), pairMask.ptr<float>(), L);
}

void atom37_mask_fwd(HipContext& ctx, const HipSlice& aatype, const HipSlice& seqMask,
                     const HipSlice& table37, const HipSlice& outMask, int L) {
  hipLaunchKernelGGL(k::af2_atom37_mask, grid_1d(static_cast<uint64_t>(L) * 37), dim3(256), 0, ctx.stream,
                     aatype.ptr<int32_t>(), seqMask.ptr<float>(), table37.ptr<float>(), outMask.ptr<float>(), L);
}

void tmpl_pair_feat_fwd(HipContext& ctx, const HipSlice& tAatype, const HipSlice& tPos,
                        const HipSlice& tMask, const HipSlice& asymId, const HipSlice& F,
                        int L, bool multimer, bool maskInterchain) {
  hipLaunchKernelGGL(k::af2_tmpl_pair_feat, grid_1d(static_cast<uint64_t>(L) * L), dim3(256), 0, ctx.stream,
                     tAatype.ptr<int32_t>(), tPos.ptr<float>(), tMask.ptr<float>(),
                     asymId.valid() ? asymId.ptr<int32_t>() : nullptr,
                     F.ptr<float>(), L, multimer ? 1 : 0, maskInterchain ? 1 : 0, asymId.valid() ? 1 : 0);
}

void linear_fwd(HipContext& ctx, const Linear& l, const HipSlice& x, const HipSlice& y,
                size_t rows, float beta) {
  ctx.gemm_batched(1, false, false, static_cast<int>(rows), l.N, l.K,
                   x, rows * l.K, l.w.w, static_cast<size_t>(l.K) * l.N, y, rows * l.N, 1.0f, beta, false);
  if (l.hasBias && l.b.w.valid()) {
    bias_add(ctx, y, l.b.w, rows, l.N);
  }
}

void linear_bwd_dx(HipContext& ctx, const Linear& l, const HipSlice& dy, const HipSlice& dx,
                   size_t rows, bool accumulate) {
  ctx.gemm_batched(1, false, true, static_cast<int>(rows), l.K, l.N,
                   dy, rows * l.N, l.w.w, static_cast<size_t>(l.K) * l.N, dx, rows * l.K,
                   1.0f, accumulate ? 1.0f : 0.0f, false);
}

// Parameter Iterators (exact Haiku paths matching weights.py)
void for_each_param(Embedder& e, const ParamFn& f) {
  const std::string E = "evoformer/";
  auto lin = [&](const std::string& n, Linear& l, int K, int N) {
    l.K = K; l.N = N; l.hasBias = true;
    f(E + n + "/weights", l.w, static_cast<size_t>(K) * N);
    f(E + n + "/bias", l.b, N);
  };
  lin("preprocess_msa", e.msa, e.F, e.C);
  lin("preprocess_1d", e.oneD, 21, e.C);
  lin("extra_msa_activations", e.extra, 25, e.Ce);
  f(E + "left_single/weights", e.left, static_cast<size_t>(21) * e.Cz); f(E + "left_single/bias", e.leftB, e.Cz);
  f(E + "right_single/weights", e.right, static_cast<size_t>(21) * e.Cz); f(E + "right_single/bias", e.rightB, e.Cz);
  f(E + "prev_pos_linear/weights", e.dg, static_cast<size_t>(15) * e.Cz); f(E + "prev_pos_linear/bias", e.dgB, e.Cz);
  f(E + "~_relative_encoding/position_activations/weights", e.relW, static_cast<size_t>(e.rel) * e.Cz);
  f(E + "~_relative_encoding/position_activations/bias", e.relB, e.Cz);
  e.prevRow.C = e.C; f(E + "prev_msa_first_row_norm/scale", e.prevRow.g, e.C); f(E + "prev_msa_first_row_norm/offset", e.prevRow.b, e.C);
  e.prevPair.C = e.Cz; f(E + "prev_pair_norm/scale", e.prevPair.g, e.Cz); f(E + "prev_pair_norm/offset", e.prevPair.b, e.Cz);
}

static void for_each_pair_block(PairBlock& b, const std::string& pre, int Cz, int H, int factor, const ParamFn& f) {
  auto ln = [&](const std::string& n, LayerNorm& l, int C) { l.C = C; f(pre + n + "/scale", l.g, C); f(pre + n + "/offset", l.b, C); };
  auto lin = [&](const std::string& n, Linear& l, int K, int N) { l.K = K; l.N = N; l.hasBias = true; f(pre + n + "/weights", l.w, static_cast<size_t>(K) * N); f(pre + n + "/bias", l.b, N); };
  b.Cz = Cz; b.H = H;
  for (auto* t : {&b.triOut, &b.triIn}) {
    std::string n = (t == &b.triOut) ? "triangle_multiplication_outgoing" : "triangle_multiplication_incoming";
    t->C = Cz; t->I = Cz; t->outgoing = (t == &b.triOut);
    ln(n + "/left_norm_input", t->lnIn, Cz);
    ln(n + "/center_norm", t->lnCenter, Cz);
    lin(n + "/projection", t->proj, Cz, 2 * Cz);
    lin(n + "/gate", t->gate, Cz, 2 * Cz);
    lin(n + "/output_projection", t->out, Cz, Cz);
    lin(n + "/gating_linear", t->gating, Cz, Cz);
  }
  for (auto* t : {&b.triStart, &b.triEnd}) {
    std::string n = (t == &b.triStart) ? "triangle_attention_starting_node" : "triangle_attention_ending_node";
    t->perColumn = (t == &b.triEnd);
    ln(n + "/query_norm", t->qn, Cz);
    f(pre + n + "/feat_2d_weights", t->feat2d, static_cast<size_t>(Cz) * H);
    Attention& a = t->at;
    a.C = Cz; a.H = H; a.D = Cz / H; a.O = Cz; a.gating = true;
    const std::string A = pre + n + "/attention";
    f(A + "/query_w", a.wq, static_cast<size_t>(Cz) * Cz); f(A + "/key_w", a.wk, static_cast<size_t>(Cz) * Cz); f(A + "/value_w", a.wv, static_cast<size_t>(Cz) * Cz);
    f(A + "/gating_w", a.wg, static_cast<size_t>(Cz) * Cz); f(A + "/gating_b", a.bg, Cz);
    f(A + "/output_w", a.wo, static_cast<size_t>(Cz) * Cz); f(A + "/output_b", a.bo, Cz);
  }
  ln("pair_transition/input_layer_norm", b.trans.ln, Cz);
  lin("pair_transition/transition1", b.trans.l1, Cz, factor * Cz);
  lin("pair_transition/transition2", b.trans.l2, factor * Cz, Cz);
}

void for_each_param(Templates& m, bool multimer, int nb, int H, int factor, int attH, int attD, const ParamFn& f) {
  const std::string TE = "evoformer/template_embedding/";
  const std::string S = TE + "single_template_embedding/";
  const int C = m.C, Cz = m.Cz;
  m.multimer = multimer;
  auto ln = [&](const std::string& n, LayerNorm& l, int Cc) { l.C = Cc; f(n + "/scale", l.g, Cc); f(n + "/offset", l.b, Cc); };
  auto lin = [&](const std::string& n, Linear& l, int K, int N) { l.K = K; l.N = N; l.hasBias = true; f(n + "/weights", l.w, static_cast<size_t>(K) * N); f(n + "/bias", l.b, N); };
  m.blocks.resize(nb);
  const std::string stack = multimer ? (S + "template_embedding_iteration/") : (S + "template_pair_stack/__layer_stack_no_state/");
  for (int b = 0; b < nb; ++b) {
    m.blocks[b].attnFirst = !multimer;
    for_each_pair_block(m.blocks[b], stack, C, H, factor, [&](const std::string& n, Param& p, size_t len) {
      f(n + "@" + std::to_string(b), p, len);
    });
  }
  ln(S + "output_layer_norm", m.outLn, C);
  if (multimer) {
    ln(S + "query_embedding_norm", m.qln, Cz);
    lin(S + "template_pair_embedding_8", m.w8, Cz, C);
    for (int k = 0; k < 8; ++k) {
      const std::string n = S + "template_pair_embedding_" + std::to_string(k);
      f(n + "/weights", m.w[k], static_cast<size_t>(kTmplRows[k]) * C);
      f(n + "/bias", m.b[k], C);
    }
    lin(TE + "output_linear", m.outLin, C, Cz);
  } else {
    lin(S + "embedding2d", m.emb, 88, C);
    m.H = attH; m.D = attD;
    const std::string A = TE + "attention/";
    const size_t HD = static_cast<size_t>(attH) * attD;
    f(A + "query_w", m.qw, Cz * HD); f(A + "key_w", m.kw, C * HD); f(A + "value_w", m.vw, C * HD);
    f(A + "output_w", m.ow, HD * Cz); f(A + "output_b", m.ob, Cz);
  }
}

void for_each_param(TemplateRows& r, int F, const ParamFn& f) {
  r.F = F;
  r.single.K = F; r.single.N = 256; r.single.hasBias = true;
  f("evoformer/template_single_embedding/weights", r.single.w, static_cast<size_t>(F) * 256);
  f("evoformer/template_single_embedding/bias", r.single.b, 256);
  r.proj.K = 256; r.proj.N = 256; r.proj.hasBias = true;
  f("evoformer/template_projection/weights", r.proj.w, 256 * 256);
  f("evoformer/template_projection/bias", r.proj.b, 256);
}

void for_each_param(Block& b, const ParamFn& f) {
  auto ln = [&](const std::string& n, LayerNorm& l, int C) { l.C = C; f(n + "/scale", l.g, C); f(n + "/offset", l.b, C); };
  auto lin = [&](const std::string& n, Linear& l, int K, int N) { l.K = K; l.N = N; l.hasBias = true; f(n + "/weights", l.w, static_cast<size_t>(K) * N); f(n + "/bias", l.b, N); };
  auto att = [&](const std::string& n, Attention& a, int C, int H, int D, int O) {
    a.C = C; a.H = H; a.D = D; a.O = O; a.gating = true;
    size_t HD = static_cast<size_t>(H) * D;
    f(n + "/query_w", a.wq, C * HD); f(n + "/key_w", a.wk, C * HD); f(n + "/value_w", a.wv, C * HD);
    f(n + "/gating_w", a.wg, C * HD); f(n + "/gating_b", a.bg, HD);
    f(n + "/output_w", a.wo, HD * O); f(n + "/output_b", a.bo, O);
  };
  const int Cm = b.Cm, Cz = b.Cz;
  ln("outer_product_mean/layer_norm_input", b.opm.ln, Cm);
  b.opm.C = Cm; b.opm.O = 32; b.opm.Cz = Cz;
  lin("outer_product_mean/left_projection", b.opm.left, Cm, 32);
  lin("outer_product_mean/right_projection", b.opm.right, Cm, 32);
  f("outer_product_mean/output_w", b.opm.wo, static_cast<size_t>(32) * 32 * Cz);
  f("outer_product_mean/output_b", b.opm.bo, Cz);

  ln("msa_row_attention_with_pair_bias/query_norm", b.row.qn, Cm);
  ln("msa_row_attention_with_pair_bias/feat_2d_norm", b.row.pn, Cz);
  f("msa_row_attention_with_pair_bias/feat_2d_weights", b.row.feat2d, static_cast<size_t>(Cz) * 8);
  att("msa_row_attention_with_pair_bias/attention", b.row.at, Cm, 8, Cm / 8, Cm);

  if (!b.extra) {
    ln("msa_column_attention/query_norm", b.col.qn, Cm);
    att("msa_column_attention/attention", b.col.at, Cm, 8, Cm / 8, Cm);
  } else {
    auto& g = b.colg.at;
    ln("msa_column_global_attention/query_norm", b.colg.qn, Cm);
    g.C = Cm; g.H = 8; g.D = Cm / 8;
    const std::string n = "msa_column_global_attention/attention";
    size_t HD = static_cast<size_t>(g.H) * g.D;
    f(n + "/query_w", g.wq, Cm * HD); f(n + "/key_w", g.wk, static_cast<size_t>(Cm) * g.D); f(n + "/value_w", g.wv, static_cast<size_t>(Cm) * g.D);
    f(n + "/gating_w", g.wg, Cm * HD); f(n + "/gating_b", g.bg, HD);
    f(n + "/output_w", g.wo, HD * Cm); f(n + "/output_b", g.bo, Cm);
  }

  ln("msa_transition/input_layer_norm", b.msaTrans.ln, Cm);
  lin("msa_transition/transition1", b.msaTrans.l1, Cm, 4 * Cm);
  lin("msa_transition/transition2", b.msaTrans.l2, 4 * Cm, Cm);

  for (auto* t : {&b.triOut, &b.triIn}) {
    std::string n = (t == &b.triOut) ? "triangle_multiplication_outgoing" : "triangle_multiplication_incoming";
    t->C = Cz; t->I = Cz; t->outgoing = (t == &b.triOut);
    ln(n + "/left_norm_input", t->lnIn, Cz);
    ln(n + "/center_norm", t->lnCenter, Cz);
    lin(n + "/projection", t->proj, Cz, 2 * Cz);
    lin(n + "/gate", t->gate, Cz, 2 * Cz);
    lin(n + "/output_projection", t->out, Cz, Cz);
    lin(n + "/gating_linear", t->gating, Cz, Cz);
  }
  for (auto* t : {&b.triStart, &b.triEnd}) {
    std::string n = (t == &b.triStart) ? "triangle_attention_starting_node" : "triangle_attention_ending_node";
    t->perColumn = (t == &b.triEnd);
    ln(n + "/query_norm", t->qn, Cz);
    f(n + "/feat_2d_weights", t->feat2d, static_cast<size_t>(Cz) * 4);
    att(n + "/attention", t->at, Cz, 4, Cz / 4, Cz);
  }
  ln("pair_transition/input_layer_norm", b.pairTrans.ln, Cz);
  lin("pair_transition/transition1", b.pairTrans.l1, Cz, 4 * Cz);
  lin("pair_transition/transition2", b.pairTrans.l2, 4 * Cz, Cz);
}

void for_each_param(StructureModule& m, const ParamFn& f) {
  const std::string S = "structure_module/", F = S + "fold_iteration/",
                    I = F + "invariant_point_attention/", R = F + "rigid_sidechain/";
  auto ln = [&](const std::string& n, LayerNorm& l, int C) { l.C = C; f(n + "/scale", l.g, C); f(n + "/offset", l.b, C); };
  auto lin = [&](const std::string& n, Linear& l, int K, int N) { l.K = K; l.N = N; l.hasBias = true; f(n + "/weights", l.w, static_cast<size_t>(K) * N); f(n + "/bias", l.b, N); };
  const int C = m.C, H = m.H;
  ln(S + "single_layer_norm", m.singleLn, C); lin(S + "initial_projection", m.initial, C, C);
  ln(S + "pair_layer_norm", m.pairLn, m.C2);
  lin(I + "q_scalar_projection", m.qs, C, H * m.Cs); lin(I + "k_scalar_projection", m.ks, C, H * m.Cs);
  lin(I + "v_scalar_projection", m.vs, C, H * m.Cs);
  lin(I + "q_point_projection/point_projection", m.qp, C, H * 3 * m.Pq);
  lin(I + "k_point_projection/point_projection", m.kp, C, H * 3 * m.Pq);
  lin(I + "v_point_projection/point_projection", m.vp, C, H * 3 * m.Pv);
  f(I + "trainable_point_weights", m.pointWeights, H);
  lin(I + "attention_2d", m.b2d, m.C2, H);
  lin(I + "output_projection", m.out, m.Fw(), C);
  ln(F + "attention_layer_norm", m.attnLn, C);
  lin(F + "transition", m.tr0, C, C); lin(F + "transition_1", m.tr1, C, C); lin(F + "transition_2", m.tr2, C, C);
  ln(F + "transition_layer_norm", m.transLn, C);
  lin(F + "quat_rigid/rigid", m.quat, C, 6);
  lin(R + "input_projection", m.scIn, C, m.Csc); lin(R + "input_projection_1", m.scIn1, C, m.Csc);
  for (int r = 0; r < 2; ++r) {
    const std::string sfx = (r == 0) ? "" : "_1";
    lin(R + "resblock1" + sfx, m.res1[r], m.Csc, m.Csc); lin(R + "resblock2" + sfx, m.res2[r], m.Csc, m.Csc);
  }
  lin(R + "unnormalized_angles", m.angles, m.Csc, 14);
}

void for_each_param(Heads& h, const ParamFn& f) {
  auto lin = [&](const std::string& n, Linear& l, int K, int N) { l.K = K; l.N = N; l.hasBias = true; f(n + "/weights", l.w, static_cast<size_t>(K) * N); f(n + "/bias", l.b, N); };
  lin("evoformer/single_activations", h.single, h.Cm, h.Cs);
  h.plddtLn.C = h.Cs; f("predicted_lddt_head/input_layer_norm/scale", h.plddtLn.g, h.Cs);
  f("predicted_lddt_head/input_layer_norm/offset", h.plddtLn.b, h.Cs);
  lin("predicted_lddt_head/act_0", h.plddt0, h.Cs, h.plddtHidden);
  lin("predicted_lddt_head/act_1", h.plddt1, h.plddtHidden, h.plddtHidden);
  lin("predicted_lddt_head/logits", h.plddtOut, h.plddtHidden, h.plddtBins);
  if (h.hasPae) lin("predicted_aligned_error_head/logits", h.pae, h.Cz, h.paeBins);
  lin("distogram_head/half_logits", h.dgHalf, h.Cz, h.dgBins);
  lin("masked_msa_head/logits", h.maskedMsa, h.Cm, h.msaClasses);
  lin("experimentally_resolved_head/logits", h.resolved, h.Cs, 37);
}

void prepack_checkpoint(HipContext& ctx, ResidentCheckpoint& ckpt) {
  size_t total_bytes = 0;
  auto reserve_bytes = [&](size_t nfloats) -> size_t {
    size_t aligned_off = (total_bytes + 255ull) & ~255ull;
    total_bytes = aligned_off + nfloats * sizeof(float);
    return aligned_off;
  };

  struct AttnPack { Attention* a; size_t off; };
  struct OpmPack { Opm* m; size_t off; };
  std::vector<AttnPack> attns;
  std::vector<OpmPack> opms;
  size_t wcat_off = 0;
  bool has_wcat = ckpt.meta.has_templates && ckpt.meta.is_multimer;

  auto add_attn = [&](Attention& a) {
    int roles = a.gating ? 4 : 3;
    size_t n = static_cast<size_t>(a.C) * roles * a.H * a.D;
    attns.push_back({&a, reserve_bytes(n)});
  };
  auto add_opm = [&](Opm& m) {
    opms.push_back({&m, reserve_bytes(static_cast<size_t>(m.O) * m.O * m.Cz)});
  };
  auto add_block = [&](Block& b) {
    add_opm(b.opm);
    add_attn(b.row.at);
    if (!b.extra) add_attn(b.col.at);
    add_attn(b.triStart.at);
    add_attn(b.triEnd.at);
  };

  if (ckpt.meta.has_templates) {
    for (auto& pb : ckpt.tmpl.blocks) {
      add_attn(pb.triStart.at);
      add_attn(pb.triEnd.at);
    }
    if (has_wcat) wcat_off = reserve_bytes(static_cast<size_t>(88) * ckpt.tmpl.C);
  }
  for (auto& b : ckpt.extraBlocks) add_block(b);
  for (auto& b : ckpt.mainBlocks) add_block(b);

  ckpt.packed_slab.allocate(std::max<size_t>(256, total_bytes));
  auto slice_at = [&](size_t off, size_t nbytes) -> HipSlice {
    return HipSlice{reinterpret_cast<uint8_t*>(ckpt.packed_slab.d_ptr) + off, nbytes};
  };

  for (auto& ap : attns) {
    Attention& a = *ap.a;
    int HD = a.H * a.D, roles = a.gating ? 4 : 3;
    size_t n = static_cast<size_t>(a.C) * roles * HD;
    a.Wpack = slice_at(ap.off, n * sizeof(float));
    hipLaunchKernelGGL(k::af2_pack_roles, grid_1d(n), dim3(256), 0, ctx.stream,
                       a.Wpack.ptr<float>(), a.wq.w.ptr<float>(), a.wk.w.ptr<float>(), a.wv.w.ptr<float>(),
                       a.gating ? a.wg.w.ptr<float>() : nullptr, a.C, HD, roles);
  }
  for (auto& op : opms) {
    Opm& m = *op.m;
    size_t n = static_cast<size_t>(m.O) * m.O * m.Cz;
    m.wt = slice_at(op.off, n * sizeof(float));
    hipLaunchKernelGGL(k::af2_opm_transpose_wo, grid_1d(n), dim3(256), 0, ctx.stream,
                       m.wo.w.ptr<float>(), m.wt.ptr<float>(), m.O, m.Cz);
  }
  if (has_wcat) {
    ckpt.tmpl.wcat = slice_at(wcat_off, static_cast<size_t>(88) * ckpt.tmpl.C * sizeof(float));
    size_t off = 0;
    for (int k = 0; k < 8; ++k) {
      size_t nb = static_cast<size_t>(kTmplRows[k]) * ckpt.tmpl.C * sizeof(float);
      ctx.copy(ckpt.tmpl.wcat.subslice(off, nb), ckpt.tmpl.w[k].w, nb);
      off += nb;
    }
  }
  // Pre-cast frozen weight slabs to FP16 once for zero-cast-overhead --fast forward GEMMs
  if (ckpt.weight_slab.valid() && ckpt.weight_slab.bytes >= 4) {
    size_t n_w = ckpt.weight_slab.bytes / sizeof(float);
    ckpt.weight_slab_f16.allocate(n_w * sizeof(__half));
    hipLaunchKernelGGL(k::af2_cast_f32_to_f16, grid_1d(n_w), dim3(256), 0, ctx.stream,
                       reinterpret_cast<const float*>(ckpt.weight_slab.d_ptr),
                       reinterpret_cast<__half*>(ckpt.weight_slab_f16.d_ptr),
                       static_cast<uint64_t>(n_w));
  }
  if (ckpt.packed_slab.valid() && ckpt.packed_slab.bytes >= 4) {
    size_t n_p = ckpt.packed_slab.bytes / sizeof(float);
    ckpt.packed_slab_f16.allocate(n_p * sizeof(__half));
    hipLaunchKernelGGL(k::af2_cast_f32_to_f16, grid_1d(n_p), dim3(256), 0, ctx.stream,
                       reinterpret_cast<const float*>(ckpt.packed_slab.d_ptr),
                       reinterpret_cast<__half*>(ckpt.packed_slab_f16.d_ptr),
                       static_cast<uint64_t>(n_p));
  }
  ctx.sync();
}

FastF16Scope::FastF16Scope(const ResidentCheckpoint* ckpt) : prev(g_fast_ckpt) {
  g_fast_ckpt = ckpt;
}
FastF16Scope::~FastF16Scope() {
  g_fast_ckpt = prev;
}

// ============================================================================
// Embedder, Templates, Evoformer Block, Structure Module, Heads
// ============================================================================

void embed_forward(HipContext& ctx, ChunkedArena& arena, const Embedder& e, const EmbedInputs& in,
                   const HipSlice& msa, const HipSlice& pair, const HipSlice& extra) {
  ArenaScope sc(arena);
  const int L = in.L;
  const size_t rows = static_cast<size_t>(in.N) * L, pairs = static_cast<size_t>(L) * L;

  linear_fwd(ctx, e.msa, in.msaFeat, msa, rows);
  HipSlice prevRowLn = arena.alloc<float>(static_cast<size_t>(L) * e.C);
  (void)ln_forward(ctx, arena, e.prevRow, in.prevRow, prevRowLn, L);

  {
    ArenaScope sc2(arena);
    HipSlice oneDAct = arena.alloc<float>(static_cast<size_t>(L) * e.C);
    linear_fwd(ctx, e.oneD, in.targetFeat, oneDAct, L);
    hipLaunchKernelGGL(k::af2_msa_add_cont, grid_1d(rows * e.C), dim3(256), 0, ctx.stream,
                       msa.ptr<float>(), oneDAct.ptr<float>(), prevRowLn.ptr<float>(),
                       static_cast<uint64_t>(rows), L, e.C);
  }

  HipSlice prevPairLn = arena.alloc<float>(pairs * e.Cz);
  (void)ln_forward(ctx, arena, e.prevPair, in.prevPair, prevPairLn, pairs);

  {
    ArenaScope sc2(arena);
    Linear lLin{e.left, e.leftB, 21, e.Cz, true};
    Linear rLin{e.right, e.rightB, 21, e.Cz, true};
    HipSlice leftAct = arena.alloc<float>(static_cast<size_t>(L) * e.Cz);
    HipSlice rightAct = arena.alloc<float>(static_cast<size_t>(L) * e.Cz);
    linear_fwd(ctx, lLin, in.targetFeat, leftAct, L);
    linear_fwd(ctx, rLin, in.targetFeat, rightAct, L);
    hipLaunchKernelGGL(k::af2_embed_pair, grid_1d(pairs * e.Cz), dim3(256), 0, ctx.stream,
                       in.aatype.ptr<int32_t>(), in.ri.ptr<int32_t>(),
                       in.offset.valid() ? in.offset.ptr<int32_t>() : nullptr,
                       in.asym.ptr<int32_t>(), in.entity.ptr<int32_t>(), in.sym.ptr<int32_t>(),
                       in.prevPos.ptr<float>(), leftAct.ptr<float>(), static_cast<const float*>(nullptr),
                       rightAct.ptr<float>(), static_cast<const float*>(nullptr),
                       e.dg.w.ptr<float>(), e.dgB.w.ptr<float>(),
                       e.relW.w.ptr<float>(), e.relB.w.ptr<float>(),
                       prevPairLn.ptr<float>(), pair.ptr<float>(),
                       L, e.Cz, e.multimer ? 1 : 0, 1, in.offset.valid() ? 1 : 0);
  }

  if (extra.valid() && in.E > 0) {
    const size_t er = static_cast<size_t>(in.E) * L;
    HipSlice extraFeat = arena.alloc<float>(er * 25);
    hipLaunchKernelGGL(k::af2_extra_feat, grid_1d(er * 25), dim3(256), 0, ctx.stream,
                       in.extraMsa.ptr<int32_t>(), in.hasDel.ptr<float>(), in.delVal.ptr<float>(),
                       extraFeat.ptr<float>(), static_cast<uint64_t>(er));
    linear_fwd(ctx, e.extra, extraFeat, extra, er);
  }
}

void embed_backward_inputs(HipContext& ctx, ChunkedArena& arena, const Embedder& e, const EmbedInputs& in,
                           const HipSlice& dmsa, const HipSlice& dpair,
                           const HipSlice& dMsaFeat, const HipSlice& dTargetFeat) {
  ArenaScope sc(arena);
  const int L = in.L;
  const size_t rows = static_cast<size_t>(in.N) * L;
  if (dTargetFeat.valid()) ctx.fill_zero(dTargetFeat, static_cast<size_t>(L) * 21 * sizeof(float));

  if (dmsa.valid()) {
    if (dMsaFeat.valid()) linear_bwd_dx(ctx, e.msa, dmsa, dMsaFeat, rows, false);
    if (dTargetFeat.valid()) {
      HipSlice dOneD = arena.alloc<float>(static_cast<size_t>(L) * e.C);
      hipLaunchKernelGGL(k::af2_sum_msa_rows, grid_1d(static_cast<uint64_t>(L) * e.C), dim3(256), 0, ctx.stream,
                         dmsa.ptr<float>(), dOneD.ptr<float>(), L, e.C, in.N);
      linear_bwd_dx(ctx, e.oneD, dOneD, dTargetFeat, L, true);
    }
  }
  if (dpair.valid() && dTargetFeat.valid()) {
    HipSlice dLeft = arena.alloc<float>(static_cast<size_t>(L) * e.Cz);
    HipSlice dRight = arena.alloc<float>(static_cast<size_t>(L) * e.Cz);
    hipLaunchKernelGGL(k::af2_sum_pair_lr, grid_1d(static_cast<uint64_t>(L) * e.Cz), dim3(256), 0, ctx.stream,
                       dpair.ptr<float>(), dLeft.ptr<float>(), dRight.ptr<float>(), L, e.Cz);
    Linear lLin{e.left, e.leftB, 21, e.Cz, true};
    Linear rLin{e.right, e.rightB, 21, e.Cz, true};
    linear_bwd_dx(ctx, lLin, dLeft, dTargetFeat, L, true);
    linear_bwd_dx(ctx, rLin, dRight, dTargetFeat, L, true);
  }
}

void rows_forward(HipContext& ctx, ChunkedArena& arena, const TemplateRows& r,
                  const HipSlice& feat, const HipSlice& out, size_t rows) {
  ArenaScope sc(arena);
  HipSlice h = arena.alloc<float>(rows * 256);
  linear_fwd(ctx, r.single, feat, h, rows);
  relu_out(ctx, h, h, rows * 256);
  linear_fwd(ctx, r.proj, h, out, rows);
}

TemplatesSave templates_forward(HipContext& ctx, ChunkedArena& arena, const Templates& m,
                                const std::vector<HipSlice>& F, const HipSlice& pair,
                                const HipSlice& pairMask, int L, const HipSlice& out) {
  TemplatesSave s{};
  s.L = L; s.T = static_cast<int>(F.size());
  const size_t pr = static_cast<size_t>(L) * L, PC = pr * m.C;
  const int T = s.T;
  s.ins.resize(T); s.outs.resize(T); s.lo.resize(T); s.reps.resize(T);

  if (m.multimer) {
    s.qn = arena.alloc<float>(pr * m.Cz);
    s.lq = ln_forward(ctx, arena, m.qln, pair, s.qn, pr);
    s.qterm = arena.alloc<float>(PC);
    linear_fwd(ctx, m.w8, s.qn, s.qterm, pr);
    for (int k = 0; k < 8; ++k) bias_add(ctx, s.qterm, m.b[k].w, pr, m.C);
    s.summed = arena.alloc_zeros(ctx, PC);
  }
  HipSlice y = m.multimer ? arena.alloc<float>(PC) : HipSlice{};
  for (int t = 0; t < T; ++t) {
    s.ins[t] = arena.alloc<float>(PC);
    if (m.multimer) {
      ctx.copy(s.ins[t], s.qterm, PC * sizeof(float));
      ctx.gemm_batched(1, false, false, static_cast<int>(pr), m.C, 88, F[t], pr * 88, m.wcat, static_cast<size_t>(88) * m.C, s.ins[t], PC, 1.0f, 1.0f);
    } else {
      linear_fwd(ctx, m.emb, F[t], s.ins[t], pr);
    }
    s.outs[t] = arena.clone_f32(ctx, s.ins[t], PC);
    pair_stack_fwd(ctx, arena, m.blocks, s.outs[t], pairMask, L);
    if (m.multimer) {
      s.lo[t] = ln_forward(ctx, arena, m.outLn, s.outs[t], y, pr);
      add_inplace(ctx, s.summed, y, PC);
    } else {
      s.reps[t] = arena.alloc<float>(PC);
      s.lo[t] = ln_forward(ctx, arena, m.outLn, s.outs[t], s.reps[t], pr);
    }
  }
  if (m.multimer) {
    ArenaScope sc(arena);
    HipSlice h = arena.alloc<float>(PC);
    hipLaunchKernelGGL(k::af2_relu_mean_fwd, grid_1d(PC), dim3(256), 0, ctx.stream,
                       s.summed.ptr<float>(), h.ptr<float>(), 1.0f / static_cast<float>(T), static_cast<uint64_t>(PC));
    linear_fwd(ctx, m.outLin, h, out, pr, 1.0f);
    return s;
  }
  const int HD = m.H * m.D;
  float scq = 1.0f / std::sqrt(static_cast<float>(m.D));
  s.q = arena.alloc<float>(pr * HD);
  ctx.gemm_batched(1, false, false, static_cast<int>(pr), HD, m.Cz, pair, pr * m.Cz, m.qw.w, static_cast<size_t>(m.Cz) * HD, s.q, pr * HD, scq, 0.0f);
  s.k = arena.alloc<float>(static_cast<size_t>(T) * pr * HD);
  s.v = arena.alloc<float>(static_cast<size_t>(T) * pr * HD);
  for (int t = 0; t < T; ++t) {
    HipSlice kt = s.k.subslice(static_cast<size_t>(t) * pr * HD * sizeof(float), pr * HD * sizeof(float));
    HipSlice vt = s.v.subslice(static_cast<size_t>(t) * pr * HD * sizeof(float), pr * HD * sizeof(float));
    ctx.gemm_batched(1, false, false, static_cast<int>(pr), HD, m.C, s.reps[t], PC, m.kw.w, static_cast<size_t>(m.C) * HD, kt, pr * HD);
    ctx.gemm_batched(1, false, false, static_cast<int>(pr), HD, m.C, s.reps[t], PC, m.vw.w, static_cast<size_t>(m.C) * HD, vt, pr * HD);
  }
  s.w = arena.alloc<float>(pr * m.H * T);
  s.o = arena.alloc<float>(pr * HD);
  hipLaunchKernelGGL(k::af2_tmpl_point_attn_fwd, grid_1d(pr * m.H), dim3(256), 0, ctx.stream,
                     s.q.ptr<float>(), s.k.ptr<float>(), s.v.ptr<float>(), s.w.ptr<float>(), s.o.ptr<float>(),
                     static_cast<uint64_t>(pr), T, m.H, m.D);
  ctx.gemm_batched(1, false, false, static_cast<int>(pr), m.Cz, HD, s.o, pr * HD, m.ow.w, static_cast<size_t>(HD) * m.Cz, out, pr * m.Cz, 1.0f, 1.0f);
  bias_add(ctx, out, m.ob.w, pr, m.Cz);
  return s;
}

void templates_backward(HipContext& ctx, ChunkedArena& arena, const Templates& m,
                        const std::vector<HipSlice>& /*F*/, const TemplatesSave& s,
                        const HipSlice& /*pair*/, const HipSlice& pairMask,
                        const HipSlice& dout, const HipSlice& dpair) {
  ArenaScope sc(arena);
  const int L = s.L, T = s.T;
  const size_t pr = static_cast<size_t>(L) * L, PC = pr * m.C;

  if (!m.multimer) {
    const int HD = m.H * m.D;
    HipSlice dO = arena.alloc<float>(pr * HD);
    ctx.gemm_batched(1, false, true, static_cast<int>(pr), HD, m.Cz, dout, pr * m.Cz, m.ow.w, static_cast<size_t>(HD) * m.Cz, dO, pr * HD);
    HipSlice dQ = arena.alloc<float>(pr * HD);
    HipSlice dK = arena.alloc<float>(static_cast<size_t>(T) * pr * HD);
    HipSlice dV = arena.alloc<float>(static_cast<size_t>(T) * pr * HD);
    hipLaunchKernelGGL(k::af2_tmpl_point_attn_bwd, grid_1d(pr * m.H), dim3(256), 0, ctx.stream,
                       s.q.ptr<float>(), s.k.ptr<float>(), s.v.ptr<float>(), s.w.ptr<float>(),
                       dO.ptr<float>(), dQ.ptr<float>(), dK.ptr<float>(), dV.ptr<float>(),
                       static_cast<uint64_t>(pr), T, m.H, m.D);
    float scq = 1.0f / std::sqrt(static_cast<float>(m.D));
    ctx.gemm_batched(1, false, true, static_cast<int>(pr), m.Cz, HD, dQ, pr * HD, m.qw.w, static_cast<size_t>(m.Cz) * HD, dpair, pr * m.Cz, scq, 1.0f);
    return;
  }

  HipSlice ds = arena.alloc<float>(PC);
  linear_bwd_dx(ctx, m.outLin, dout, ds, pr, false);
  hipLaunchKernelGGL(k::af2_relu_mean_bwd, grid_1d(PC), dim3(256), 0, ctx.stream,
                     s.summed.ptr<float>(), ds.ptr<float>(), 1.0f / static_cast<float>(T), static_cast<uint64_t>(PC));

  HipSlice dq = arena.alloc_zeros(ctx, PC);
  for (int t = 0; t < T; ++t) {
    ArenaScope sc2(arena);
    HipSlice da = arena.alloc<float>(PC);
    ln_backward_dx(ctx, m.outLn, s.lo[t], ds, da, pr, false);
    pair_stack_bwd(ctx, arena, m.blocks, s.ins[t], da, pairMask, L);
    add_inplace(ctx, dq, da, PC);
  }
  HipSlice dqn = arena.alloc<float>(pr * m.Cz);
  linear_bwd_dx(ctx, m.w8, dq, dqn, pr, false);
  ln_backward_dx(ctx, m.qln, s.lq, dqn, dpair, pr, true);
}

BlockSave block_forward(HipContext& ctx, ChunkedArena& arena, const Block& b,
                        const HipSlice& msa, const HipSlice& pair,
                        const HipSlice& msaMask, const HipSlice& pairMask,
                        const HipSlice& msaOut, const HipSlice& pairOut,
                        int S, int L, int batch) {
  BlockSave s{};
  s.S = S; s.L = L; s.batch = batch;
  s.msa0 = msa; s.pair0 = pair;
  const int Cm = b.Cm, Cz = b.Cz;
  const size_t mr1 = static_cast<size_t>(S) * L, pr1 = static_cast<size_t>(L) * L;
  const size_t mr = static_cast<size_t>(batch) * mr1, pr = static_cast<size_t>(batch) * pr1;

  HipSlice pcur = pair;
  if (b.opmFirst) {
    pcur = arena.clone_f32(ctx, pair, pr * Cz);
    s.opm = opm_forward(ctx, arena, b.opm, msa, msaMask, pcur, S, L, batch);
  }
  s.pair1 = pcur;

  // MSA row attention with pair bias
  s.rowXn = arena.alloc<float>(mr * Cm);
  s.rowQ = ln_forward(ctx, arena, b.row.qn, msa, s.rowXn, mr);
  s.rowPn = arena.alloc<float>(pr * Cz);
  s.rowP = ln_forward(ctx, arena, b.row.pn, s.pair1, s.rowPn, pr);
  s.rowNb = arena.alloc<float>(pr * 8);
  pair_bias_fwd(ctx, arena, s.rowPn, b.row.feat2d.w, s.rowNb, L, Cz, 8, batch);
  hipLaunchKernelGGL(k::af2_add_mask_bias, grid_1d(pr * 8), dim3(256), 0, ctx.stream,
                     s.rowNb.ptr<float>(), pairMask.ptr<float>(), static_cast<uint64_t>(pr1), 8, batch);
  HipSlice upd = arena.alloc<float>(mr * Cm);
  s.rowA = attn_forward(ctx, arena, b.row.at, s.rowXn, msaMask, s.rowNb, upd, batch * S, L, S);
  evo_dropout(ctx, b, DROP_ROW, upd, S, L, Cm, false, batch);
  s.msa1 = arena.alloc<float>(mr * Cm);
  add3(ctx, s.msa1, msa, upd, mr * Cm);

  // MSA column attention
  s.colX = arena.alloc<float>(mr * Cm);
  swap01_batch(ctx, s.msa1, s.colX, batch, S, L, Cm);
  s.colMask = arena.alloc<float>(mr);
  transpose_batch(ctx, msaMask, s.colMask, batch, S, L);
  s.colXn = arena.alloc<float>(mr * Cm);
  HipSlice updT = arena.alloc<float>(mr * Cm);
  if (!b.extra) {
    s.colQ = ln_forward(ctx, arena, b.col.qn, s.colX, s.colXn, mr);
    s.colA = attn_forward(ctx, arena, b.col.at, s.colXn, s.colMask, HipSlice{}, updT, batch * L, S, 1);
  } else {
    s.colQ = ln_forward(ctx, arena, b.colg.qn, s.colX, s.colXn, mr);
    s.colG = ga_forward(ctx, arena, b.colg.at, s.colXn, s.colMask, updT, batch * L, S);
  }
  s.msa2 = arena.alloc<float>(mr * Cm);
  swap01_batch(ctx, updT, s.msa2, batch, L, S, Cm, false, s.msa1);

  // MSA transition
  s.msaT = trans_forward(ctx, arena, b.msaTrans, s.msa2, upd, mr);
  s.msa3 = arena.alloc<float>(mr * Cm);
  add3(ctx, s.msa3, s.msa2, upd, mr * Cm);
  ctx.copy(msaOut, s.msa3, mr * Cm * sizeof(float));

  // OPM (if monomer: after MSA track)
  HipSlice pc = s.pair1;
  if (!b.opmFirst) {
    pc = arena.clone_f32(ctx, s.pair1, pr * Cz);
    s.opm = opm_forward(ctx, arena, b.opm, s.msa3, msaMask, pc, S, L, batch);
    s.pairOpm = pc;
  }

  // Triangle multiplications
  HipSlice pu = arena.alloc<float>(pr * Cz);
  s.tOut = trimul_forward(ctx, arena, b.triOut, pc, pairMask, pu, L, batch);
  evo_dropout(ctx, b, DROP_TRI_OUT, pu, L, L, Cz, false, batch);
  s.pair2 = arena.alloc<float>(pr * Cz);
  add3(ctx, s.pair2, pc, pu, pr * Cz);

  s.tIn = trimul_forward(ctx, arena, b.triIn, s.pair2, pairMask, pu, L, batch);
  evo_dropout(ctx, b, DROP_TRI_IN, pu, L, L, Cz, false, batch);
  s.pair3 = arena.alloc<float>(pr * Cz);
  add3(ctx, s.pair3, s.pair2, pu, pr * Cz);

  // Triangle attention starting node
  s.stXn = arena.alloc<float>(pr * Cz);
  s.stQ = ln_forward(ctx, arena, b.triStart.qn, s.pair3, s.stXn, pr);
  s.stNb = arena.alloc<float>(pr * 4);
  pair_bias_fwd(ctx, arena, s.stXn, b.triStart.feat2d.w, s.stNb, L, Cz, 4, batch);
  s.stA = attn_forward(ctx, arena, b.triStart.at, s.stXn, pairMask, s.stNb, pu, batch * L, L, L);
  evo_dropout(ctx, b, DROP_TRI_START, pu, L, L, Cz, false, batch);
  s.pair4 = arena.alloc<float>(pr * Cz);
  add3(ctx, s.pair4, s.pair3, pu, pr * Cz);

  // Triangle attention ending node
  s.enX = arena.alloc<float>(pr * Cz);
  swap01_batch(ctx, s.pair4, s.enX, batch, L, L, Cz);
  s.pairMaskT = arena.alloc<float>(pr);
  transpose_batch(ctx, pairMask, s.pairMaskT, batch, L, L);
  s.enXn = arena.alloc<float>(pr * Cz);
  s.enQ = ln_forward(ctx, arena, b.triEnd.qn, s.enX, s.enXn, pr);
  s.enNb = arena.alloc<float>(pr * 4);
  pair_bias_fwd(ctx, arena, s.enXn, b.triEnd.feat2d.w, s.enNb, L, Cz, 4, batch);
  s.enA = attn_forward(ctx, arena, b.triEnd.at, s.enXn, s.pairMaskT, s.enNb, pu, batch * L, L, L);
  evo_dropout(ctx, b, DROP_TRI_END, pu, L, L, Cz, true, batch);
  s.pair5 = arena.alloc<float>(pr * Cz);
  swap01_batch(ctx, pu, s.pair5, batch, L, L, Cz, false, s.pair4);

  // Pair transition
  s.pairT = trans_forward(ctx, arena, b.pairTrans, s.pair5, pu, pr);
  add3(ctx, pairOut, s.pair5, pu, pr * Cz);
  return s;
}

// Single-output FP16 forward helpers for nosave passes (validation / recycle)
namespace {

inline void pair_bias_fwd_f16(HipContext& ctx, ChunkedArena& arena, const HipSlice& pn16,
                              const HipSlice& w_f32, const HipSlice& nb, int L, int Cz, int H, int batch) {
  ArenaScope sc(arena);
  const size_t pr1 = static_cast<size_t>(L) * L;
  const size_t pr = static_cast<size_t>(batch) * pr1;
  HipSlice t = arena.alloc<float>(pr * H);
  HipSlice w16 = lookup_f16(w_f32);
  ctx.gemm_batched(1, false, false, static_cast<int>(pr), H, Cz, pn16, pr * Cz, w16, static_cast<size_t>(Cz) * H, t, pr * H, 1.0f, 0.0f, true);
  transpose_batch(ctx, t, nb, batch, static_cast<int>(pr1), H);
}

inline void trimul_forward_nosave_f16(HipContext& ctx, ChunkedArena& arena, const TriMul& m,
                                      const HipSlice& pair, const HipSlice& mask,
                                      const HipSlice& out, int L, int batch) {
  ArenaScope sc(arena);
  const size_t pr1 = static_cast<size_t>(L) * L;
  const size_t rows = static_cast<size_t>(batch) * pr1;
  const int I2 = 2 * m.I;

  HipSlice xn16 = arena.alloc<__half>(rows * m.C);
  ln_forward_f16_only(ctx, m.lnIn, pair, xn16, rows);

  HipSlice proj = arena.alloc<float>(rows * I2);
  HipSlice gate = arena.alloc<float>(rows * I2);
  linear_fwd_f16_in(ctx, m.proj, xn16, proj, rows);
  linear_fwd_f16_in(ctx, m.gate, xn16, gate, rows);

  HipSlice A16 = arena.alloc<__half>(static_cast<size_t>(batch) * m.I * pr1);
  HipSlice B16 = arena.alloc<__half>(static_cast<size_t>(batch) * m.I * pr1);
  unsigned int gx2 = static_cast<unsigned int>((I2 + 31) / 32);
  unsigned int gx1 = static_cast<unsigned int>((m.I + 31) / 32);
  unsigned int gy = static_cast<unsigned int>((pr1 + 31) / 32);
  hipLaunchKernelGGL(k::af2_tri_split_ab_tiled_f16, dim3(gx2, gy, static_cast<unsigned int>(batch)), dim3(32, 8, 1), 0, ctx.stream,
                     proj.ptr<float>(), gate.ptr<float>(),
                     (m.masked && mask.valid()) ? mask.ptr<float>() : nullptr,
                     A16.ptr<__half>(), B16.ptr<__half>(),
                     static_cast<uint64_t>(pr1), m.I, (m.masked && mask.valid()) ? 1 : 0);

  HipSlice ccm = arena.alloc<float>(static_cast<size_t>(batch) * m.I * pr1);
  if (m.outgoing) {
    ctx.gemm_batched(batch * m.I, false, true, L, L, L, A16, pr1, B16, pr1, ccm, pr1, 1.0f, 0.0f, true);
  } else {
    ctx.gemm_batched(batch * m.I, true, false, L, L, L, B16, pr1, A16, pr1, ccm, pr1, 1.0f, 0.0f, true);
  }

  HipSlice center = arena.alloc<float>(rows * m.I);
  hipLaunchKernelGGL(k::af2_tri_merge_center_tiled, dim3(gx1, gy, static_cast<unsigned int>(batch)), dim3(32, 8, 1), 0, ctx.stream,
                     ccm.ptr<float>(), center.ptr<float>(), static_cast<uint64_t>(pr1), m.I);

  HipSlice cn16 = arena.alloc<__half>(rows * m.I);
  ln_forward_f16_only(ctx, m.lnCenter, center, cn16, rows);
  linear_fwd_f16_in(ctx, m.out, cn16, out, rows);

  HipSlice og = arena.alloc<float>(rows * m.C);
  linear_fwd_f16_in(ctx, m.gating, xn16, og, rows);
  sigmoid_inplace(ctx, og, rows * m.C);
  mul_out(ctx, out, out, og, rows * m.C);
}

inline void attn_forward_nosave_f16(HipContext& ctx, ChunkedArena& arena, const Attention& a,
                                    const HipSlice& x16, const HipSlice& mask, const HipSlice& nb,
                                    const HipSlice& out, int B, int Q, int bdiv) {
  ArenaScope sc(arena);
  const int HD = a.H * a.D;
  const int roles = a.gating ? 4 : 3;
  const int P = roles * HD;
  const size_t rows = static_cast<size_t>(B) * Q;

  HipSlice qkvg = arena.alloc<float>(rows * P);
  HipSlice Wpack16 = lookup_f16(a.Wpack);
  ctx.gemm_batched(1, false, false, static_cast<int>(rows), P, a.C,
                   x16, rows * a.C, Wpack16, static_cast<size_t>(a.C) * P, qkvg, rows * P, 1.0f, 0.0f, true);

  float scale = 1.0f / std::sqrt(static_cast<float>(a.D));
  HipSlice q_sl = qkvg;
  HipSlice k_sl = qkvg.subslice(static_cast<size_t>(HD) * sizeof(float), rows * P * sizeof(float) - static_cast<size_t>(HD) * sizeof(float));
  HipSlice v_sl = qkvg.subslice(static_cast<size_t>(2 * HD) * sizeof(float), rows * P * sizeof(float) - static_cast<size_t>(2 * HD) * sizeof(float));
  HipSlice o = arena.alloc<float>(rows * HD);
  sdpa_forward(ctx, arena, B, a.H, Q, Q, a.D, scale, q_sl, P, k_sl, P, v_sl, P, mask, nb, bdiv, o, HD, false);

  HipSlice wo16 = lookup_f16(a.wo.w);
  if (a.gating) {
    HipSlice og16 = arena.alloc<__half>(rows * HD);
    hipLaunchKernelGGL(k::af2_gate_mul_ld_f16, grid_1d(rows * HD), dim3(256), 0, ctx.stream,
                       og16.ptr<__half>(), o.ptr<float>(), qkvg.ptr<float>(), a.bg.w.ptr<float>(),
                       static_cast<uint64_t>(rows), HD, P, 3 * HD);
    ctx.gemm_batched(1, false, false, static_cast<int>(rows), a.O, HD,
                     og16, rows * HD, wo16, static_cast<size_t>(HD) * a.O, out, rows * a.O, 1.0f, 0.0f, true);
  } else {
    ctx.gemm_batched(1, false, false, static_cast<int>(rows), a.O, HD,
                     o, rows * HD, a.wo.w, static_cast<size_t>(HD) * a.O, out, rows * a.O, 1.0f, 0.0f, false);
  }
  bias_add(ctx, out, a.bo.w, rows, a.O);
}

inline void trans_forward_nosave_f16(HipContext& ctx, ChunkedArena& arena, const Transition& t,
                                     const HipSlice& x, const HipSlice& out, size_t rows) {
  ArenaScope sc(arena);
  HipSlice xn16 = arena.alloc<__half>(rows * t.ln.C);
  ln_forward_f16_only(ctx, t.ln, x, xn16, rows);
  HipSlice h = arena.alloc<float>(rows * t.l1.N);
  linear_fwd_f16_in(ctx, t.l1, xn16, h, rows);
  HipSlice h16 = arena.alloc<__half>(rows * t.l1.N);
  hipLaunchKernelGGL(k::af2_relu_out_f16, grid_1d(rows * t.l1.N), dim3(256), 0, ctx.stream,
                     h16.ptr<__half>(), h.ptr<float>(), static_cast<uint64_t>(rows * t.l1.N));
  linear_fwd_f16_in(ctx, t.l2, h16, out, rows);
}

}  // namespace

void block_forward_nosave(HipContext& ctx, ChunkedArena& arena, const Block& b,
                          const HipSlice& msa, const HipSlice& pair,
                          const HipSlice& msaMask, const HipSlice& pairMask,
                          const HipSlice& msaOut, const HipSlice& pairOut,
                          int S, int L, int batch) {
  ArenaScope sc(arena);
  const size_t pr = static_cast<size_t>(batch) * L * L;
  if (!fast_f16_active() || pr < 1024 || !lookup_f16(b.triOut.proj.w.w).valid()) {
    (void)block_forward(ctx, arena, b, msa, pair, msaMask, pairMask, msaOut, pairOut, S, L, batch);
    return;
  }

  const int Cm = b.Cm, Cz = b.Cz;
  const size_t mr1 = static_cast<size_t>(S) * L, pr1 = static_cast<size_t>(L) * L;
  const size_t mr = static_cast<size_t>(batch) * mr1;

  HipSlice pcur = arena.clone_f32(ctx, pair, pr * Cz);
  if (b.opmFirst) {
    (void)opm_forward(ctx, arena, b.opm, msa, msaMask, pcur, S, L, batch);
  }

  HipSlice mcur = arena.alloc<float>(mr * Cm);
  HipSlice upd = arena.alloc<float>(mr * Cm);
  {
    ArenaScope sc_m(arena);
    HipSlice rowXn = arena.alloc<float>(mr * Cm);
    (void)ln_forward(ctx, arena, b.row.qn, msa, rowXn, mr);
    HipSlice rowPn16 = arena.alloc<__half>(pr * Cz);
    ln_forward_f16_only(ctx, b.row.pn, pcur, rowPn16, pr);
    HipSlice rowNb = arena.alloc<float>(pr * 8);
    pair_bias_fwd_f16(ctx, arena, rowPn16, b.row.feat2d.w, rowNb, L, Cz, 8, batch);
    hipLaunchKernelGGL(k::af2_add_mask_bias, grid_1d(pr * 8), dim3(256), 0, ctx.stream,
                       rowNb.ptr<float>(), pairMask.ptr<float>(), static_cast<uint64_t>(pr1), 8, batch);
    (void)attn_forward(ctx, arena, b.row.at, rowXn, msaMask, rowNb, upd, batch * S, L, S);
    evo_dropout(ctx, b, DROP_ROW, upd, S, L, Cm, false, batch);
    add3(ctx, mcur, msa, upd, mr * Cm);
  }
  {
    ArenaScope sc_c(arena);
    HipSlice colX = arena.alloc<float>(mr * Cm);
    swap01_batch(ctx, mcur, colX, batch, S, L, Cm);
    HipSlice colMask = arena.alloc<float>(mr);
    transpose_batch(ctx, msaMask, colMask, batch, S, L);
    HipSlice colXn = arena.alloc<float>(mr * Cm);
    HipSlice updT = arena.alloc<float>(mr * Cm);
    if (!b.extra) {
      (void)ln_forward(ctx, arena, b.col.qn, colX, colXn, mr);
      (void)attn_forward(ctx, arena, b.col.at, colXn, colMask, HipSlice{}, updT, batch * L, S, 1);
    } else {
      (void)ln_forward(ctx, arena, b.colg.qn, colX, colXn, mr);
      (void)ga_forward(ctx, arena, b.colg.at, colXn, colMask, updT, batch * L, S);
    }
    swap01_batch(ctx, updT, mcur, batch, L, S, Cm, true);
  }
  {
    ArenaScope sc_mt(arena);
    (void)trans_forward(ctx, arena, b.msaTrans, mcur, upd, mr);
    add3(ctx, msaOut, mcur, upd, mr * Cm);
  }
  if (!b.opmFirst) {
    (void)opm_forward(ctx, arena, b.opm, msaOut, msaMask, pcur, S, L, batch);
  }

  HipSlice pu = arena.alloc<float>(pr * Cz);
  trimul_forward_nosave_f16(ctx, arena, b.triOut, pcur, pairMask, pu, L, batch);
  evo_dropout(ctx, b, DROP_TRI_OUT, pu, L, L, Cz, false, batch);
  add_inplace(ctx, pcur, pu, pr * Cz);

  trimul_forward_nosave_f16(ctx, arena, b.triIn, pcur, pairMask, pu, L, batch);
  evo_dropout(ctx, b, DROP_TRI_IN, pu, L, L, Cz, false, batch);
  add_inplace(ctx, pcur, pu, pr * Cz);

  {
    ArenaScope sc_st(arena);
    HipSlice stXn16 = arena.alloc<__half>(pr * Cz);
    ln_forward_f16_only(ctx, b.triStart.qn, pcur, stXn16, pr);
    HipSlice stNb = arena.alloc<float>(pr * 4);
    pair_bias_fwd_f16(ctx, arena, stXn16, b.triStart.feat2d.w, stNb, L, Cz, 4, batch);
    attn_forward_nosave_f16(ctx, arena, b.triStart.at, stXn16, pairMask, stNb, pu, batch * L, L, L);
    evo_dropout(ctx, b, DROP_TRI_START, pu, L, L, Cz, false, batch);
    add_inplace(ctx, pcur, pu, pr * Cz);
  }
  {
    ArenaScope sc_en(arena);
    HipSlice enX = arena.alloc<float>(pr * Cz);
    swap01_batch(ctx, pcur, enX, batch, L, L, Cz);
    HipSlice pairMaskT = arena.alloc<float>(pr);
    transpose_batch(ctx, pairMask, pairMaskT, batch, L, L);
    HipSlice enXn16 = arena.alloc<__half>(pr * Cz);
    ln_forward_f16_only(ctx, b.triEnd.qn, enX, enXn16, pr);
    HipSlice enNb = arena.alloc<float>(pr * 4);
    pair_bias_fwd_f16(ctx, arena, enXn16, b.triEnd.feat2d.w, enNb, L, Cz, 4, batch);
    attn_forward_nosave_f16(ctx, arena, b.triEnd.at, enXn16, pairMaskT, enNb, pu, batch * L, L, L);
    evo_dropout(ctx, b, DROP_TRI_END, pu, L, L, Cz, true, batch);
    swap01_batch(ctx, pu, pcur, batch, L, L, Cz, true);
  }
  trans_forward_nosave_f16(ctx, arena, b.pairTrans, pcur, pu, pr);
  add3(ctx, pairOut, pcur, pu, pr * Cz);
}

void block_backward(HipContext& ctx, ChunkedArena& arena, const Block& b, const BlockSave& s,
                    const HipSlice& msaMask, const HipSlice& pairMask,
                    const HipSlice& dm, const HipSlice& dp) {
  const int S = s.S, L = s.L, batch = s.batch, Cm = b.Cm, Cz = b.Cz;
  const size_t mr = static_cast<size_t>(batch) * S * L, pr = static_cast<size_t>(batch) * L * L;

  trans_backward(ctx, arena, b.pairTrans, s.pairT, dp, dp, true);

  {
    ArenaScope sc(arena);
    HipSlice dupdT = arena.alloc<float>(pr * Cz);
    swap01_batch(ctx, dp, dupdT, batch, L, L, Cz);
    evo_dropout(ctx, b, DROP_TRI_END, dupdT, L, L, Cz, true, batch);
    HipSlice dnb = arena.alloc_zeros(ctx, pr * 4);
    HipSlice dxn = arena.alloc<float>(pr * Cz);
    attn_backward(ctx, arena, b.triEnd.at, s.enA, s.pairMaskT, s.enNb, dupdT, dxn, dnb, false);
    pair_bias_bwd_dx(ctx, arena, b.triEnd.feat2d.w, dnb, dxn, L, Cz, 4, batch, true);
    HipSlice dx = arena.alloc<float>(pr * Cz);
    ln_backward_dx(ctx, b.triEnd.qn, s.enQ, dxn, dx, pr, false);
    swap01_batch(ctx, dx, dp, batch, L, L, Cz, true);
  }

  {
    ArenaScope sc(arena);
    HipSlice dnb = arena.alloc_zeros(ctx, pr * 4);
    HipSlice dxn = arena.alloc<float>(pr * Cz);
    HipSlice dst = dp;
    if (b.dropout) {
      dst = arena.clone_f32(ctx, dp, pr * Cz);
      evo_dropout(ctx, b, DROP_TRI_START, dst, L, L, Cz, false, batch);
    }
    attn_backward(ctx, arena, b.triStart.at, s.stA, pairMask, s.stNb, dst, dxn, dnb, false);
    pair_bias_bwd_dx(ctx, arena, b.triStart.feat2d.w, dnb, dxn, L, Cz, 4, batch, true);
    ln_backward_dx(ctx, b.triStart.qn, s.stQ, dxn, dp, pr, true);
  }

  {
    ArenaScope sc(arena);
    HipSlice dpu = arena.clone_f32(ctx, dp, pr * Cz);
    evo_dropout(ctx, b, DROP_TRI_IN, dpu, L, L, Cz, false, batch);
    trimul_backward(ctx, arena, b.triIn, s.tIn, pairMask, dpu, dp);
    ctx.copy(dpu, dp, pr * Cz * sizeof(float));
    evo_dropout(ctx, b, DROP_TRI_OUT, dpu, L, L, Cz, false, batch);
    trimul_backward(ctx, arena, b.triOut, s.tOut, pairMask, dpu, dp);
  }

  if (!b.opmFirst) opm_backward(ctx, arena, b.opm, s.opm, msaMask, dp, dm);

  trans_backward(ctx, arena, b.msaTrans, s.msaT, dm, dm, true);

  {
    ArenaScope sc(arena);
    HipSlice dupdT = arena.alloc<float>(mr * Cm);
    swap01_batch(ctx, dm, dupdT, batch, S, L, Cm);
    HipSlice dxn = arena.alloc<float>(mr * Cm);
    HipSlice dx = arena.alloc<float>(mr * Cm);
    if (!b.extra) {
      attn_backward(ctx, arena, b.col.at, s.colA, s.colMask, HipSlice{}, dupdT, dxn, HipSlice{}, false);
      ln_backward_dx(ctx, b.col.qn, s.colQ, dxn, dx, mr, false);
    } else {
      ga_backward(ctx, arena, b.colg.at, s.colG, s.colMask, dupdT, dxn, false);
      ln_backward_dx(ctx, b.colg.qn, s.colQ, dxn, dx, mr, false);
    }
    swap01_batch(ctx, dx, dm, batch, L, S, Cm, true);
  }

  {
    ArenaScope sc(arena);
    HipSlice dnb = arena.alloc_zeros(ctx, pr * 8);
    HipSlice dxn = arena.alloc<float>(mr * Cm);
    HipSlice drow = dm;
    if (b.dropout) {
      drow = arena.clone_f32(ctx, dm, mr * Cm);
      evo_dropout(ctx, b, DROP_ROW, drow, S, L, Cm, false, batch);
    }
    attn_backward(ctx, arena, b.row.at, s.rowA, msaMask, s.rowNb, drow, dxn, dnb, false);
    ln_backward_dx(ctx, b.row.qn, s.rowQ, dxn, dm, mr, true);
    HipSlice dpn = arena.alloc<float>(pr * Cz);
    pair_bias_bwd_dx(ctx, arena, b.row.feat2d.w, dnb, dpn, L, Cz, 8, batch, false);
    ln_backward_dx(ctx, b.row.pn, s.rowP, dpn, dp, pr, true);
  }

  if (b.opmFirst) opm_backward(ctx, arena, b.opm, s.opm, msaMask, dp, dm);
}

void sm_forward(HipContext& ctx, ChunkedArena& arena, const StructureModule& m, SmRun& r,
                const HipSlice& single, const HipSlice& pair, const HipSlice& mask,
                const ResidueTables& T, int L) {
  const int C = m.C, N = m.iterations;
  const size_t pairs = static_cast<size_t>(L) * L;
  r.L = L;
  r.initial = arena.alloc<float>(static_cast<size_t>(L) * C);
  r.ls = ln_forward(ctx, arena, m.singleLn, single, r.initial, L);
  r.act0 = arena.alloc<float>(static_cast<size_t>(L) * C);
  linear_fwd(ctx, m.initial, r.initial, r.act0, L);
  r.act2d = arena.alloc<float>(pairs * m.C2);
  r.lp = ln_forward(ctx, arena, m.pairLn, pair, r.act2d, pairs);
  r.b2d = arena.alloc<float>(pairs * m.H);
  linear_fwd(ctx, m.b2d, r.act2d, r.b2d, pairs);
  r.w = arena.alloc<float>(m.H);
  hipLaunchKernelGGL(k::af2_softplus_scale, grid_1d(static_cast<uint64_t>(m.H), 32), dim3(32), 0, ctx.stream,
                     m.pointWeights.w.ptr<float>(), r.w.ptr<float>(), m.H,
                     std::sqrt(1.0f / (static_cast<float>(m.Pq) * 4.5f)));
  r.ri = arena.alloc<float>(static_cast<size_t>(L) * C);
  relu_out(ctx, r.ri, r.initial, static_cast<size_t>(L) * C);

  r.acts.resize(N + 1);
  r.rigs.resize(N + 1);
  for (int k = 0; k <= N; ++k) {
    r.acts[k] = arena.alloc<float>(static_cast<size_t>(L) * C);
    r.rigs[k] = arena.alloc<float>(static_cast<size_t>(L) * 12);
  }
  r.traj = arena.alloc<float>(static_cast<size_t>(N) * L * 12);
  r.unAll = arena.alloc<float>(static_cast<size_t>(N) * L * 14);
  r.anglesAll = arena.alloc<float>(static_cast<size_t>(N) * L * 14);

  ctx.copy(r.acts[0], r.act0, static_cast<size_t>(L) * C * sizeof(float));
  hipLaunchKernelGGL(k::af2_identity_rigid, grid_1d(static_cast<uint64_t>(L), 128), dim3(128), 0, ctx.stream,
                     r.rigs[0].ptr<float>(), L);

  for (int k = 0; k < N; ++k) {
    ArenaScope sc(arena);
    IterSave s = iter_forward(ctx, arena, m, r, r.acts[k], r.rigs[k], mask, L, k);
    ctx.copy(r.acts[k + 1], s.act, static_cast<size_t>(L) * C * sizeof(float));
    ctx.copy(r.rigs[k + 1], s.rig, static_cast<size_t>(L) * 12 * sizeof(float));
    HipSlice trajK = r.traj.subslice(static_cast<size_t>(k) * L * 12 * sizeof(float), static_cast<size_t>(L) * 12 * sizeof(float));
    hipLaunchKernelGGL(k::af2_scale_rigid, grid_1d(static_cast<uint64_t>(L) * 12), dim3(256), 0, ctx.stream,
                       s.rig.ptr<float>(), trajK.ptr<float>(), L, m.positionScale, 0);
    HipSlice unK = r.unAll.subslice(static_cast<size_t>(k) * L * 14 * sizeof(float), static_cast<size_t>(L) * 14 * sizeof(float));
    (void)sc_forward(ctx, arena, m, r.acts[k + 1], r.ri, unK, L);
    if (k < N - 1) {
      HipSlice angK = r.anglesAll.subslice(static_cast<size_t>(k) * L * 14 * sizeof(float), static_cast<size_t>(L) * 14 * sizeof(float));
      hipLaunchKernelGGL(k::af2_norm_angles, grid_1d(static_cast<uint64_t>(L) * 7), dim3(256), 0, ctx.stream,
                         unK.ptr<float>(), angK.ptr<float>(), L * 7);
    }
  }
  r.un = r.unAll.subslice(static_cast<size_t>(N - 1) * L * 14 * sizeof(float), static_cast<size_t>(L) * 14 * sizeof(float));
  r.angles = r.anglesAll.subslice(static_cast<size_t>(N - 1) * L * 14 * sizeof(float), static_cast<size_t>(L) * 14 * sizeof(float));
  r.pos14 = arena.alloc<float>(static_cast<size_t>(L) * 42);
  r.pos37 = arena.alloc<float>(static_cast<size_t>(L) * 111);
  r.frames = arena.alloc<float>(static_cast<size_t>(L) * 96);

  hipLaunchKernelGGL(k::af2_sidechain_fwd, grid_1d(static_cast<uint64_t>(L), 128), dim3(128), 0, ctx.stream,
                     r.un.ptr<float>(), r.rigs[N].ptr<float>(),
                     T.defaultFrames.ptr<float>(), T.litPos.ptr<float>(),
                     T.atom14Mask.ptr<float>(), T.atom37Mask.ptr<float>(),
                     T.atom14Group.ptr<int32_t>(), T.atom37To14.ptr<int32_t>(),
                     T.aatype.ptr<int32_t>(), mask.ptr<float>(),
                     r.angles.ptr<float>(), r.pos14.ptr<float>(), r.pos37.ptr<float>(), r.frames.ptr<float>(),
                     L, m.positionScale);
}

void sm_backward(HipContext& ctx, ChunkedArena& arena, const StructureModule& m, const SmRun& r,
                 const HipSlice& mask, const ResidueTables& T,
                 const HipSlice& dactLast, const HipSlice& dpos37,
                 const HipSlice& dsingle, const HipSlice& dpair) {
  ArenaScope sc(arena);
  const int L = r.L, C = m.C, N = m.iterations;
  const size_t pairs = static_cast<size_t>(L) * L;

  HipSlice dact = dactLast.valid() ? arena.clone_f32(ctx, dactLast, static_cast<size_t>(L) * C)
                                   : arena.alloc_zeros(ctx, static_cast<size_t>(L) * C);
  HipSlice drig = arena.alloc_zeros(ctx, static_cast<size_t>(L) * 12);
  HipSlice dinitial = arena.alloc_zeros(ctx, static_cast<size_t>(L) * C);
  HipSlice dact2d = arena.alloc_zeros(ctx, pairs * m.C2);
  HipSlice db2d = arena.alloc_zeros(ctx, pairs * m.H);
  HipSlice dactPrev = arena.alloc<float>(static_cast<size_t>(L) * C);
  HipSlice drigPrev = arena.alloc<float>(static_cast<size_t>(L) * 12);

  for (int k = N; k-- > 0;) {
    ArenaScope sc2(arena);
    if (k == N - 1) {
      HipSlice dun = arena.alloc<float>(static_cast<size_t>(L) * 14);
      HipSlice unK = r.unAll.subslice(static_cast<size_t>(k) * L * 14 * sizeof(float), static_cast<size_t>(L) * 14 * sizeof(float));
      hipLaunchKernelGGL(k::af2_sidechain_bwd, grid_1d(static_cast<uint64_t>(L), 128), dim3(128), 0, ctx.stream,
                         unK.ptr<float>(), r.rigs[k + 1].ptr<float>(),
                         T.defaultFrames.ptr<float>(), T.litPos.ptr<float>(),
                         T.atom14Mask.ptr<float>(), T.atom37Mask.ptr<float>(),
                         T.atom14Group.ptr<int32_t>(), T.atom37To14.ptr<int32_t>(),
                         T.aatype.ptr<int32_t>(), mask.ptr<float>(),
                         dpos37.valid() ? dpos37.ptr<float>() : nullptr,
                         dun.ptr<float>(), drig.ptr<float>(),
                         L, m.positionScale, dpos37.valid() ? 1 : 0);
      HipSlice unTmp = arena.alloc<float>(static_cast<size_t>(L) * 14);
      ScSave ss = sc_forward(ctx, arena, m, r.acts[k + 1], r.ri, unTmp, L);
      sc_backward(ctx, arena, m, ss, r.acts[k + 1], r.initial, dun, dact, dinitial, L);
    }
    IterSave s = iter_forward(ctx, arena, m, r, r.acts[k], r.rigs[k], mask, L, k);
    iter_backward(ctx, arena, m, r, s, r.rigs[k], dact, drig, dactPrev, drigPrev, dact2d, db2d, L, k);
    ctx.copy(dact, dactPrev, static_cast<size_t>(L) * C * sizeof(float));
    ctx.copy(drig, drigPrev, static_cast<size_t>(L) * 12 * sizeof(float));
    if (m.stopRotGradient) {
      hipLaunchKernelGGL(k::af2_zero_rotation, grid_1d(static_cast<uint64_t>(L) * 12), dim3(256), 0, ctx.stream,
                         drig.ptr<float>(), L);
    }
  }

  linear_bwd_dx(ctx, m.b2d, db2d, dact2d, pairs, true);
  if (dpair.valid()) ln_backward_dx(ctx, m.pairLn, r.lp, dact2d, dpair, pairs, true);
  linear_bwd_dx(ctx, m.initial, dact, dinitial, L, true);
  if (dsingle.valid()) ln_backward_dx(ctx, m.singleLn, r.ls, dinitial, dsingle, L, true);
}

HeadSave heads_forward(HipContext& ctx, ChunkedArena& arena, const Heads& h,
                       const HipSlice& msa, const HipSlice& pair, const HipSlice& act,
                       int L, int N, HeadOut& o) {
  HeadSave s{};
  const size_t pairs = static_cast<size_t>(L) * L;
  o.single = arena.alloc<float>(static_cast<size_t>(L) * h.Cs);
  linear_fwd(ctx, h.single, msa, o.single, L);

  s.lnA = arena.alloc<float>(static_cast<size_t>(L) * h.Cs);
  s.ln = ln_forward(ctx, arena, h.plddtLn, act, s.lnA, L);
  s.h0 = arena.alloc<float>(static_cast<size_t>(L) * h.plddtHidden);
  linear_fwd(ctx, h.plddt0, s.lnA, s.h0, L);
  s.r0 = arena.alloc<float>(static_cast<size_t>(L) * h.plddtHidden);
  relu_out(ctx, s.r0, s.h0, static_cast<size_t>(L) * h.plddtHidden);
  s.h1 = arena.alloc<float>(static_cast<size_t>(L) * h.plddtHidden);
  linear_fwd(ctx, h.plddt1, s.r0, s.h1, L);
  s.r1 = arena.alloc<float>(static_cast<size_t>(L) * h.plddtHidden);
  relu_out(ctx, s.r1, s.h1, static_cast<size_t>(L) * h.plddtHidden);
  o.plddt = arena.alloc<float>(static_cast<size_t>(L) * h.plddtBins);
  linear_fwd(ctx, h.plddtOut, s.r1, o.plddt, L);

  o.pae = HipSlice{};
  if (h.hasPae) {
    o.pae = arena.alloc<float>(pairs * h.paeBins);
    linear_fwd(ctx, h.pae, pair, o.pae, pairs);
  }
  s.dgh = arena.alloc<float>(pairs * h.dgBins);
  linear_fwd(ctx, h.dgHalf, pair, s.dgh, pairs);
  o.distogram = arena.alloc<float>(pairs * h.dgBins);
  sym_out(ctx, s.dgh, o.distogram, L, h.dgBins);

  o.maskedMsa = arena.alloc<float>(static_cast<size_t>(N) * L * h.msaClasses);
  linear_fwd(ctx, h.maskedMsa, msa, o.maskedMsa, static_cast<size_t>(N) * L);
  o.resolved = arena.alloc<float>(static_cast<size_t>(L) * 37);
  linear_fwd(ctx, h.resolved, o.single, o.resolved, L);
  s.singleOut = o.single;
  return s;
}

void heads_backward(HipContext& ctx, ChunkedArena& arena, const Heads& h, const HeadSave& s,
                    const HipSlice& /*pair*/, const HipSlice& /*act*/, int L, int N,
                    const HeadOut& d, const HipSlice& dmsa, const HipSlice& dpair,
                    const HipSlice& dact) {
  ArenaScope sc(arena);
  const size_t pairs = static_cast<size_t>(L) * L;

  if (d.plddt.valid()) {
    HipSlice dr1 = arena.alloc<float>(static_cast<size_t>(L) * h.plddtHidden);
    linear_bwd_dx(ctx, h.plddtOut, d.plddt, dr1, L, false);
    relu_bwd_inplace(ctx, dr1, s.h1, static_cast<size_t>(L) * h.plddtHidden);
    HipSlice dr0 = arena.alloc<float>(static_cast<size_t>(L) * h.plddtHidden);
    linear_bwd_dx(ctx, h.plddt1, dr1, dr0, L, false);
    relu_bwd_inplace(ctx, dr0, s.h0, static_cast<size_t>(L) * h.plddtHidden);
    HipSlice dln = arena.alloc<float>(static_cast<size_t>(L) * h.Cs);
    linear_bwd_dx(ctx, h.plddt0, dr0, dln, L, false);
    ln_backward_dx(ctx, h.plddtLn, s.ln, dln, dact, L, true);
  }
  if (d.pae.valid() && h.hasPae) {
    linear_bwd_dx(ctx, h.pae, d.pae, dpair, pairs, true);
  }
  if (d.distogram.valid()) {
    HipSlice dh = arena.alloc<float>(pairs * h.dgBins);
    sym_out(ctx, d.distogram, dh, L, h.dgBins);
    linear_bwd_dx(ctx, h.dgHalf, dh, dpair, pairs, true);
  }
  if (d.maskedMsa.valid()) {
    linear_bwd_dx(ctx, h.maskedMsa, d.maskedMsa, dmsa, static_cast<size_t>(N) * L, true);
  }
  if (d.resolved.valid()) {
    HipSlice ds = arena.alloc_zeros(ctx, static_cast<size_t>(L) * h.Cs);
    linear_bwd_dx(ctx, h.resolved, d.resolved, ds, L, true);
    linear_bwd_dx(ctx, h.single, ds, dmsa, L, true);
  }
}

}  // namespace af2h
}  // namespace bc2
