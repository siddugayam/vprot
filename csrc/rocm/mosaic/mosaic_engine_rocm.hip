#include "mosaic_engine.hpp"
#include "af3_bundle_loader.hpp"
#include "mosaic_hip_kernels.cuh"
#include "mosaic_losses_cpu.hpp"

#include "featurise.h"
#include "tables.h"

#ifdef VPROT_MOSAIC_WITH_XLA_FFI
#include "xla/ffi/api/ffi.h"
#endif

#include <rocblas/rocblas.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace vprot {
namespace mosaic {

namespace {

using rocm_bundle::Af3HipBundle;
using rocm_bundle::BundleTensor;
using rocm_bundle::HipBuffer;
using rocm_bundle::HipSlice;
using hip_k::SdpaParams;

constexpr const char* kTokens20 = "ARNDCQEGHILKMFPSTWYV";

#define ROCBLAS_CHECK_M(expr)                                                          \
  do {                                                                                 \
    rocblas_status _st = (expr);                                                       \
    if (_st != rocblas_status_success) {                                               \
      throw std::runtime_error(std::string("rocBLAS error in vprot-mosaic: status=") + \
                               std::to_string(static_cast<int>(_st)) + " at " +        \
                               __FILE__ + ":" + std::to_string(__LINE__));             \
    }                                                                                  \
  } while (0)

// ============================================================================
// HIP + rocBLAS Execution Context (strict deterministic FP32 + FP16 fast GEMM)
// ============================================================================
struct HipContext {
  int device = 0;
  int warp_size = 64;
  hipStream_t stream = nullptr;
  rocblas_handle blas = nullptr;

  HipContext() {
    HIP_CHECK(hipGetDevice(&device));
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, device));
    warp_size = prop.warpSize > 0 ? prop.warpSize : 64;
    HIP_CHECK(hipStreamCreate(&stream));
    ROCBLAS_CHECK_M(rocblas_create_handle(&blas));
    ROCBLAS_CHECK_M(rocblas_set_stream(blas, stream));
    ROCBLAS_CHECK_M(rocblas_set_pointer_mode(blas, rocblas_pointer_mode_host));
    ROCBLAS_CHECK_M(rocblas_set_atomics_mode(blas, rocblas_atomics_not_allowed));
  }

  ~HipContext() {
    if (stream) (void)hipStreamSynchronize(stream);
    if (blas) (void)rocblas_destroy_handle(blas);
    if (stream) (void)hipStreamDestroy(stream);
  }

  HipContext(const HipContext&) = delete;
  HipContext& operator=(const HipContext&) = delete;

  void sync() const { HIP_CHECK(hipStreamSynchronize(stream)); }

  void fill_zero(const HipSlice& dst, size_t nbytes) const {
    if (nbytes == 0 || !dst.valid()) return;
    HIP_CHECK(hipMemsetAsync(dst.d_ptr, 0, nbytes, stream));
  }

  void copy_d2d(const HipSlice& dst, const HipSlice& src, size_t nbytes) const {
    if (nbytes == 0 || !dst.valid() || !src.valid()) return;
    if (dst.d_ptr == src.d_ptr) return;
    HIP_CHECK(hipMemcpyAsync(dst.d_ptr, src.d_ptr, nbytes, hipMemcpyDeviceToDevice, stream));
  }

  void copy_h2d(const HipSlice& dst, const void* src, size_t nbytes) const {
    if (nbytes == 0 || !dst.valid() || !src) return;
    HIP_CHECK(hipMemcpyAsync(dst.d_ptr, src, nbytes, hipMemcpyHostToDevice, stream));
  }

  void copy_d2h(void* dst, const HipSlice& src, size_t nbytes) const {
    if (nbytes == 0 || !dst || !src.valid()) return;
    HIP_CHECK(hipMemcpyAsync(dst, src.d_ptr, nbytes, hipMemcpyDeviceToHost, stream));
  }

  void gemm_batched(int batch, bool transA, bool transB, int M, int N, int K,
                    const HipSlice& A, size_t stA,
                    const HipSlice& B, size_t stB,
                    const HipSlice& C, size_t stC,
                    float alpha = 1.0f, float beta = 0.0f,
                    bool use_f16 = false) const {
    if (M <= 0 || N <= 0 || K <= 0 || batch <= 0) return;
    const rocblas_operation opB = transB ? rocblas_operation_transpose : rocblas_operation_none;
    const rocblas_operation opA = transA ? rocblas_operation_transpose : rocblas_operation_none;
    const int lda = transA ? M : K;
    const int ldb = transB ? K : N;
    const int ldc = N;

    if (use_f16) {
      if (batch == 1) {
        ROCBLAS_CHECK_M(rocblas_gemm_ex(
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
        ROCBLAS_CHECK_M(rocblas_gemm_strided_batched_ex(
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
      ROCBLAS_CHECK_M(rocblas_sgemm(
          blas, opB, opA, N, M, K,
          &alpha,
          B.ptr<float>(), ldb,
          A.ptr<float>(), lda,
          &beta,
          C.ptr<float>(), ldc));
    } else {
      ROCBLAS_CHECK_M(rocblas_sgemm_strided_batched(
          blas, opB, opA, N, M, K,
          &alpha,
          B.ptr<float>(), ldb, static_cast<rocblas_stride>(stB),
          A.ptr<float>(), lda, static_cast<rocblas_stride>(stA),
          &beta,
          C.ptr<float>(), ldc, static_cast<rocblas_stride>(stC),
          batch));
    }
  }
};

// ============================================================================
// Chunked Growable HIP Scratch Arena (supports trim/release & VmmStats)
// ============================================================================
class ChunkedArena {
 public:
  static constexpr size_t kAlign = 256;
  static constexpr size_t kDefaultChunk = 64ull << 20;  // 64 MiB

  struct Mark {
    size_t chunk_idx = 0;
    size_t offset = 0;
    size_t used = 0;
  };

  HipSlice alloc_bytes(size_t nbytes) {
    size_t aligned = (std::max<size_t>(nbytes, 1) + kAlign - 1) & ~(kAlign - 1);
    while (cur_chunk_ < chunks_.size() && cur_off_ + aligned > chunks_[cur_chunk_].bytes) {
      ++cur_chunk_;
      cur_off_ = 0;
    }
    if (cur_chunk_ == chunks_.size()) {
      size_t sz = std::max(aligned, kDefaultChunk);
      HipBuffer buf;
      buf.allocate(sz);
      chunks_.push_back(std::move(buf));
      cur_off_ = 0;
    }
    auto& b = chunks_[cur_chunk_];
    HipSlice s{reinterpret_cast<uint8_t*>(b.d_ptr) + cur_off_, aligned};
    cur_off_ += aligned;
    used_ += aligned;
    if (used_ > high_) high_ = used_;
    return s;
  }

  template <typename T>
  HipSlice alloc(size_t count) {
    return alloc_bytes(std::max<size_t>(count, 1) * sizeof(T));
  }

  template <typename T>
  HipSlice zeros(HipContext& ctx, size_t count) {
    HipSlice s = alloc<T>(count);
    ctx.fill_zero(s, std::max<size_t>(count, 1) * sizeof(T));
    return s;
  }

  HipSlice clone_f32(HipContext& ctx, const HipSlice& src, size_t count) {
    HipSlice dst = alloc<float>(count);
    ctx.copy_d2d(dst, src, std::max<size_t>(count, 1) * sizeof(float));
    return dst;
  }

  Mark mark() const { return Mark{cur_chunk_, cur_off_, used_}; }
  void rewind(const Mark& m) {
    cur_chunk_ = m.chunk_idx;
    cur_off_ = m.offset;
    used_ = m.used;
  }
  void reset() {
    cur_chunk_ = 0;
    cur_off_ = 0;
    used_ = 0;
  }

  size_t held_bytes() const {
    size_t total = 0;
    for (const auto& c : chunks_) total += c.bytes;
    return total;
  }
  size_t high_bytes() const { return high_; }

  size_t release_all() {
    size_t before = held_bytes();
    chunks_.clear();
    cur_chunk_ = 0;
    cur_off_ = 0;
    used_ = 0;
    high_ = 0;
    return before;
  }

 private:
  std::vector<HipBuffer> chunks_;
  size_t cur_chunk_ = 0;
  size_t cur_off_ = 0;
  size_t used_ = 0;
  size_t high_ = 0;
};

struct ArenaScope {
  ChunkedArena& a;
  ChunkedArena::Mark m;
  explicit ArenaScope(ChunkedArena& arena) : a(arena), m(arena.mark()) {}
  ~ArenaScope() { a.rewind(m); }
  ArenaScope(const ArenaScope&) = delete;
  ArenaScope& operator=(const ArenaScope&) = delete;
};

inline dim3 grid_1d(size_t n, int block = 256) {
  if (n == 0) return dim3(1);
  return dim3(static_cast<unsigned int>((n + static_cast<size_t>(block) - 1) / static_cast<size_t>(block)));
}

inline dim3 grid_waves(size_t rows, int warp_size, int block = 256) {
  const size_t warps_per_block = static_cast<size_t>(std::max(1, block / std::max(1, warp_size)));
  if (rows == 0) return dim3(1);
  return dim3(static_cast<unsigned int>((rows + warps_per_block - 1) / warps_per_block));
}

// ============================================================================
// HIP Kernel Dispatch Wrappers
// ============================================================================
inline void h_add(HipContext& ctx, const HipSlice& y, const HipSlice& x, size_t n) {
  if (n == 0) return;
  hipLaunchKernelGGL(hip_k::mosaic_add_f32, grid_1d(n), dim3(256), 0, ctx.stream,
                     y.ptr<float>(), x.ptr<float>(), n);
}
inline void h_add_const(HipContext& ctx, const HipSlice& y, float a, size_t n) {
  if (n == 0) return;
  hipLaunchKernelGGL(hip_k::mosaic_add_const_f32, grid_1d(n), dim3(256), 0, ctx.stream,
                     y.ptr<float>(), a, n);
}
inline void h_scale(HipContext& ctx, const HipSlice& x, float a, size_t n) {
  if (n == 0) return;
  hipLaunchKernelGGL(hip_k::mosaic_scale_f32, grid_1d(n), dim3(256), 0, ctx.stream,
                     x.ptr<float>(), a, n);
}
inline void h_fill(HipContext& ctx, const HipSlice& x, float a, size_t n) {
  if (n == 0) return;
  hipLaunchKernelGGL(hip_k::mosaic_fill_f32, grid_1d(n), dim3(256), 0, ctx.stream,
                     x.ptr<float>(), a, n);
}
inline void h_mul(HipContext& ctx, const HipSlice& y, const HipSlice& a, const HipSlice& b, size_t n) {
  if (n == 0) return;
  hipLaunchKernelGGL(hip_k::mosaic_mul_f32, grid_1d(n), dim3(256), 0, ctx.stream,
                     y.ptr<float>(), a.ptr<float>(), b.ptr<float>(), n);
}
inline void h_sigmoid(HipContext& ctx, const HipSlice& x, size_t n) {
  if (n == 0) return;
  hipLaunchKernelGGL(hip_k::mosaic_sigmoid_f32, grid_1d(n), dim3(256), 0, ctx.stream,
                     x.ptr<float>(), n);
}
inline void h_relu(HipContext& ctx, const HipSlice& y, const HipSlice& x, size_t n) {
  if (n == 0) return;
  hipLaunchKernelGGL(hip_k::mosaic_relu_f32, grid_1d(n), dim3(256), 0, ctx.stream,
                     y.ptr<float>(), x.ptr<float>(), n);
}
inline void h_gelu(HipContext& ctx, const HipSlice& y, const HipSlice& x, size_t n) {
  if (n == 0) return;
  hipLaunchKernelGGL(hip_k::mosaic_gelu_f32, grid_1d(n), dim3(256), 0, ctx.stream,
                     y.ptr<float>(), x.ptr<float>(), n);
}
inline void h_gelu_bwd(HipContext& ctx, const HipSlice& dy, const HipSlice& x, size_t n) {
  if (n == 0) return;
  hipLaunchKernelGGL(hip_k::mosaic_gelu_bwd_f32, grid_1d(n), dim3(256), 0, ctx.stream,
                     dy.ptr<float>(), x.ptr<float>(), n);
}
inline void h_clamp(HipContext& ctx, const HipSlice& x, const HipSlice& y, float lim, size_t n) {
  if (n == 0) return;
  hipLaunchKernelGGL(hip_k::mosaic_clamp_f32, grid_1d(n), dim3(256), 0, ctx.stream,
                     x.ptr<float>(), y.ptr<float>(), lim, n);
}
inline void h_clamp_bwd(HipContext& ctx, const HipSlice& x, const HipSlice& d, float lim, size_t n) {
  if (n == 0) return;
  hipLaunchKernelGGL(hip_k::mosaic_clamp_bwd_f32, grid_1d(n), dim3(256), 0, ctx.stream,
                     x.ptr<float>(), d.ptr<float>(), lim, n);
}
inline void h_bias_add(HipContext& ctx, const HipSlice& y, const HipSlice& b, size_t rows, int C) {
  size_t total = rows * static_cast<size_t>(C);
  if (total == 0) return;
  hipLaunchKernelGGL(hip_k::mosaic_bias_add_f32, grid_1d(total), dim3(256), 0, ctx.stream,
                     y.ptr<float>(), b.ptr<float>(), rows, C);
}
inline void h_row_mask(HipContext& ctx, const HipSlice& x, const HipSlice& mask, size_t rows, int C) {
  size_t total = rows * static_cast<size_t>(C);
  if (total == 0) return;
  hipLaunchKernelGGL(hip_k::mosaic_row_mask_f32, grid_1d(total), dim3(256), 0, ctx.stream,
                     x.ptr<float>(), mask.ptr<float>(), rows, C);
}
inline void h_gate_bwd(HipContext& ctx, const HipSlice& dy, const HipSlice& a, const HipSlice& sig,
                       const HipSlice& da, const HipSlice& dpre, size_t n) {
  if (n == 0) return;
  hipLaunchKernelGGL(hip_k::mosaic_gate_bwd_f32, grid_1d(n), dim3(256), 0, ctx.stream,
                     dy.ptr<float>(), a.ptr<float>(), sig.ptr<float>(),
                     da.ptr<float>(), dpre.ptr<float>(), n);
}
inline void h_swap01(HipContext& ctx, const HipSlice& src, const HipSlice& dst, int A, int B, int C, bool acc = false) {
  size_t total = static_cast<size_t>(A) * B * C;
  if (total == 0) return;
  hipLaunchKernelGGL(hip_k::mosaic_swap01_f32, grid_1d(total), dim3(256), 0, ctx.stream,
                     src.ptr<float>(), dst.ptr<float>(), A, B, C, acc ? 1 : 0);
}

inline void h_gemm(HipContext& ctx, bool transA, bool transB, int M, int N, int K,
                   const HipSlice& A, const HipSlice& B, const HipSlice& C,
                   float alpha = 1.0f, float beta = 0.0f, bool use_f16 = false) {
  ctx.gemm_batched(1, transA, transB, M, N, K,
                   A, static_cast<size_t>(M) * K,
                   B, static_cast<size_t>(K) * N,
                   C, static_cast<size_t>(M) * N,
                   alpha, beta, use_f16);
}

inline void h_bmm(HipContext& ctx, bool transA, bool transB, int M, int N, int K,
                  const HipSlice& A, size_t stA,
                  const HipSlice& B, size_t stB,
                  const HipSlice& C, size_t stC,
                  int batch, float beta = 0.0f, float alpha = 1.0f) {
  ctx.gemm_batched(batch, transA, transB, M, N, K, A, stA, B, stB, C, stC, alpha, beta, false);
}

// ============================================================================
// Differentiable AF3-Lineage Layer Structs (Frozen Weights, Zero Atomics)
// ============================================================================
struct MParam {
  HipSlice w;
  HipSlice w_f16;
  size_t n = 0;
};

struct MLayerNorm {
  MParam g, b;
  int C = 0;
  float eps = 1e-5f;
};

struct LnSave {
  HipSlice x;
  HipSlice mean;
  HipSlice rstd;
};

inline LnSave ln_fwd(HipContext& ctx, ChunkedArena& arena, const MLayerNorm& l,
                     const HipSlice& x, const HipSlice& y, size_t rows) {
  LnSave s{x, arena.alloc<float>(rows), arena.alloc<float>(rows)};
  uint32_t flags = (l.g.w.valid() ? 1u : 0u) | (l.b.w.valid() ? 2u : 0u);
  hipLaunchKernelGGL(hip_k::mosaic_ln_fwd_f32, grid_waves(rows, ctx.warp_size, 256), dim3(256), 0, ctx.stream,
                     x.ptr<float>(),
                     l.g.w.valid() ? l.g.w.ptr<float>() : nullptr,
                     l.b.w.valid() ? l.b.w.ptr<float>() : nullptr,
                     y.ptr<float>(), s.mean.ptr<float>(), s.rstd.ptr<float>(),
                     rows, l.C, l.eps, flags);
  return s;
}

inline void ln_bwd(HipContext& ctx, const MLayerNorm& l, const LnSave& s,
                   const HipSlice& dy, const HipSlice& dx, size_t rows, bool acc) {
  uint32_t flags = (l.g.w.valid() ? 1u : 0u) | (acc ? 4u : 0u);
  hipLaunchKernelGGL(hip_k::mosaic_ln_bwd_f32, grid_waves(rows, ctx.warp_size, 256), dim3(256), 0, ctx.stream,
                     s.x.ptr<float>(), dy.ptr<float>(),
                     l.g.w.valid() ? l.g.w.ptr<float>() : nullptr,
                     s.mean.ptr<float>(), s.rstd.ptr<float>(), dx.ptr<float>(),
                     rows, l.C, flags);
}

struct MLinear {
  MParam w, b;
  int K = 0, N = 0;
  bool trans = false;
  bool hasBias = false;
};

inline void linear_fwd(HipContext& ctx, ChunkedArena& arena, const MLinear& l,
                       const HipSlice& x, const HipSlice& y, size_t rows,
                       float beta = 0.0f, bool use_f16 = false) {
  if (use_f16 && l.w.w_f16.valid()) {
    ArenaScope sc(arena);
    size_t n_in = rows * static_cast<size_t>(l.K);
    HipSlice x16 = arena.alloc<__half>(n_in);
    hipLaunchKernelGGL(hip_k::mosaic_cast_f32_to_f16_clamped, grid_1d(n_in), dim3(256), 0, ctx.stream,
                       x.ptr<float>(), x16.ptr<__half>(), n_in);
    h_gemm(ctx, false, l.trans, static_cast<int>(rows), l.N, l.K, x16, l.w.w_f16, y, 1.0f, beta, true);
  } else {
    h_gemm(ctx, false, l.trans, static_cast<int>(rows), l.N, l.K, x, l.w.w, y, 1.0f, beta, false);
  }
  if (l.hasBias && l.b.w.valid()) {
    h_bias_add(ctx, y, l.b.w, rows, l.N);
  }
}

inline void linear_bwd(HipContext& ctx, const MLinear& l,
                       const HipSlice& dy, const HipSlice& dx, size_t rows, bool acc = false) {
  if (!dx.valid()) return;
  h_gemm(ctx, false, !l.trans, static_cast<int>(rows), l.K, l.N, dy, l.w.w, dx, 1.0f, acc ? 1.0f : 0.0f, false);
}

// ---- GatedTransition
struct MGatedTransition {
  MLayerNorm ln;
  MLinear t1, t2;
  int C = 0, F = 0;
  size_t chunkElems = 64000000ULL;
};

struct GtSave {
  HipSlice x;
  size_t rows = 0;
};

inline size_t gt_chunk_rows(const MGatedTransition& t, size_t rows) {
  return t.chunkElems ? std::max<size_t>(1, std::min(rows, t.chunkElems / (2 * static_cast<size_t>(t.F)))) : rows;
}

inline GtSave gt_fwd(HipContext& ctx, ChunkedArena& arena, const MGatedTransition& t,
                     const HipSlice& x, const HipSlice& out, size_t rows, float beta, bool use_f16) {
  GtSave s{x, rows};
  const size_t R = gt_chunk_rows(t, rows);
  for (size_t r0 = 0; r0 < rows; r0 += R) {
    ArenaScope sc(arena);
    const size_t r = std::min(R, rows - r0);
    HipSlice x_sub = x.subslice(r0 * t.C * sizeof(float), r * t.C * sizeof(float));
    HipSlice o_sub = out.subslice(r0 * t.C * sizeof(float), r * t.C * sizeof(float));
    HipSlice xn = arena.alloc<float>(r * t.C);
    ln_fwd(ctx, arena, t.ln, x_sub, xn, r);
    HipSlice h = arena.alloc<float>(r * 2 * t.F);
    linear_fwd(ctx, arena, t.t1, xn, h, r, 0.0f, use_f16);
    HipSlice g = arena.alloc<float>(r * t.F);
    hipLaunchKernelGGL(hip_k::mosaic_swiglu_fwd_f32, grid_1d(r * t.F), dim3(256), 0, ctx.stream,
                       h.ptr<float>(), static_cast<const float*>(nullptr), g.ptr<float>(), r, t.F, 0);
    linear_fwd(ctx, arena, t.t2, g, o_sub, r, beta, use_f16);
  }
  return s;
}

inline void gt_bwd(HipContext& ctx, ChunkedArena& arena, const MGatedTransition& t,
                   const GtSave& s, const HipSlice& dout, const HipSlice& dx) {
  const size_t rows = s.rows;
  const size_t R = gt_chunk_rows(t, rows);
  for (size_t r0 = 0; r0 < rows; r0 += R) {
    ArenaScope sc(arena);
    const size_t r = std::min(R, rows - r0);
    HipSlice x_sub = s.x.subslice(r0 * t.C * sizeof(float), r * t.C * sizeof(float));
    HipSlice do_sub = dout.subslice(r0 * t.C * sizeof(float), r * t.C * sizeof(float));
    HipSlice dx_sub = dx.subslice(r0 * t.C * sizeof(float), r * t.C * sizeof(float));
    HipSlice xn = arena.alloc<float>(r * t.C);
    LnSave ls = ln_fwd(ctx, arena, t.ln, x_sub, xn, r);
    HipSlice h = arena.alloc<float>(r * 2 * t.F);
    linear_fwd(ctx, arena, t.t1, xn, h, r, 0.0f, false);
    HipSlice dg = arena.alloc<float>(r * t.F);
    linear_bwd(ctx, t.t2, do_sub, dg, r, false);
    HipSlice dh = arena.alloc<float>(r * 2 * t.F);
    hipLaunchKernelGGL(hip_k::mosaic_swiglu_bwd_f32, grid_1d(r * t.F), dim3(256), 0, ctx.stream,
                       h.ptr<float>(), dg.ptr<float>(), dh.ptr<float>(), r, t.F);
    HipSlice dxn = arena.alloc<float>(r * t.C);
    linear_bwd(ctx, t.t1, dh, dxn, r, false);
    ln_bwd(ctx, t.ln, ls, dxn, dx_sub, r, true);
  }
}

// ---- TriMul (AF3 interleaved)
struct MTriMul {
  MLayerNorm lnIn, lnCenter;
  MLinear proj, gate, out, gating;
  int C = 128, I = 128;
  bool outgoing = true;
  bool interleaved = true;
  bool divideByLength = false;
  bool swapAB = false;
  bool masked = true;
};

struct TriMulSave {
  LnSave lnIn, lnC;
  HipSlice xn, proj, gate, ab, center, cn, og;
  int L = 0;
};

inline TriMulSave trimul_fwd(HipContext& ctx, ChunkedArena& arena, const MTriMul& m,
                             const HipSlice& pair, const HipSlice& mask, const HipSlice& out,
                             int L, const HipSlice* resid_in, bool use_f16) {
  const size_t rows = static_cast<size_t>(L) * L;
  const int I2 = 2 * m.I;
  TriMulSave s{};
  s.L = L;
  s.xn = arena.alloc<float>(rows * m.C);
  s.lnIn = ln_fwd(ctx, arena, m.lnIn, pair, s.xn, rows);
  s.proj = arena.alloc<float>(rows * I2);
  s.gate = arena.alloc<float>(rows * I2);
  linear_fwd(ctx, arena, m.proj, s.xn, s.proj, rows, 0.0f, use_f16);
  if (m.masked && mask.valid()) h_row_mask(ctx, s.proj, mask, rows, I2);
  linear_fwd(ctx, arena, m.gate, s.xn, s.gate, rows, 0.0f, use_f16);
  h_sigmoid(ctx, s.gate, rows * I2);

  s.ab = arena.alloc<float>(rows * I2);
  s.center = arena.alloc<float>(rows * m.I);
  s.cn = arena.alloc<float>(rows * m.I);
  s.og = arena.alloc<float>(rows * m.C);
  {
    ArenaScope sc(arena);
    hipLaunchKernelGGL(hip_k::mosaic_trimul_chan_f32, grid_1d(rows * I2), dim3(256), 0, ctx.stream,
                       s.proj.ptr<float>(), s.gate.ptr<float>(), s.ab.ptr<float>(),
                       rows, I2, m.interleaved ? 1 : 0, 2);

    HipSlice A = s.ab.subslice(0, static_cast<size_t>(m.I) * rows * sizeof(float));
    HipSlice B = s.ab.subslice(static_cast<size_t>(m.I) * rows * sizeof(float),
                               static_cast<size_t>(m.I) * rows * sizeof(float));
    if (m.swapAB) std::swap(A, B);
    HipSlice ccm = arena.alloc<float>(rows * m.I);
    const size_t st = rows;
    const float alpha = m.divideByLength ? (1.0f / static_cast<float>(L)) : 1.0f;
    if (m.outgoing) h_bmm(ctx, false, true, L, L, L, A, st, B, st, ccm, st, m.I, 0.0f, alpha);
    else h_bmm(ctx, true, false, L, L, L, B, st, A, st, ccm, st, m.I, 0.0f, alpha);

    hipLaunchKernelGGL(hip_k::mosaic_trimul_chan_f32, grid_1d(rows * m.I), dim3(256), 0, ctx.stream,
                       ccm.ptr<float>(), static_cast<const float*>(nullptr), s.center.ptr<float>(),
                       rows, m.I, 0, 1);
  }
  s.lnC = ln_fwd(ctx, arena, m.lnCenter, s.center, s.cn, rows);
  linear_fwd(ctx, arena, m.out, s.cn, out, rows, 0.0f, use_f16);
  linear_fwd(ctx, arena, m.gating, s.xn, s.og, rows, 0.0f, use_f16);
  h_sigmoid(ctx, s.og, rows * m.C);
  h_mul(ctx, out, out, s.og, rows * m.C);
  if (resid_in && resid_in->valid()) h_add(ctx, out, *resid_in, rows * m.C);
  return s;
}

inline void trimul_bwd(HipContext& ctx, ChunkedArena& arena, const MTriMul& m,
                       const TriMulSave& s, const HipSlice& mask, const HipSlice& dout,
                       const HipSlice& dpair) {
  ArenaScope sc(arena);
  const int L = s.L, I2 = 2 * m.I;
  const size_t rows = static_cast<size_t>(L) * L;

  HipSlice pre = arena.alloc<float>(rows * m.C);
  linear_fwd(ctx, arena, m.out, s.cn, pre, rows, 0.0f, false);
  HipSlice dpre = arena.alloc<float>(rows * m.C);
  HipSlice dgl = arena.alloc<float>(rows * m.C);
  h_gate_bwd(ctx, dout, pre, s.og, dpre, dgl, rows * m.C);
  HipSlice dxn = arena.alloc<float>(rows * m.C);
  linear_bwd(ctx, m.gating, dgl, dxn, rows, false);
  HipSlice dcn = arena.alloc<float>(rows * m.I);
  linear_bwd(ctx, m.out, dpre, dcn, rows, false);
  HipSlice dcenter = arena.alloc<float>(rows * m.I);
  ln_bwd(ctx, m.lnCenter, s.lnC, dcn, dcenter, rows, false);

  HipSlice dccm = arena.alloc<float>(rows * m.I);
  hipLaunchKernelGGL(hip_k::mosaic_trimul_chan_f32, grid_1d(rows * m.I), dim3(256), 0, ctx.stream,
                     dcenter.ptr<float>(), static_cast<const float*>(nullptr), dccm.ptr<float>(),
                     rows, m.I, 0, 0);

  HipSlice dab = arena.alloc<float>(rows * I2);
  HipSlice A = s.ab.subslice(0, static_cast<size_t>(m.I) * rows * sizeof(float));
  HipSlice B = s.ab.subslice(static_cast<size_t>(m.I) * rows * sizeof(float),
                             static_cast<size_t>(m.I) * rows * sizeof(float));
  HipSlice dA = dab.subslice(0, static_cast<size_t>(m.I) * rows * sizeof(float));
  HipSlice dB = dab.subslice(static_cast<size_t>(m.I) * rows * sizeof(float),
                             static_cast<size_t>(m.I) * rows * sizeof(float));
  if (m.swapAB) { std::swap(A, B); std::swap(dA, dB); }
  const size_t st = rows;
  const float alpha = m.divideByLength ? (1.0f / static_cast<float>(L)) : 1.0f;
  if (m.outgoing) {
    h_bmm(ctx, false, false, L, L, L, dccm, st, B, st, dA, st, m.I, 0.0f, alpha);
    h_bmm(ctx, true, false, L, L, L, dccm, st, A, st, dB, st, m.I, 0.0f, alpha);
  } else {
    h_bmm(ctx, false, false, L, L, L, B, st, dccm, st, dA, st, m.I, 0.0f, alpha);
    h_bmm(ctx, false, true, L, L, L, A, st, dccm, st, dB, st, m.I, 0.0f, alpha);
  }

  HipSlice dproj = arena.alloc<float>(rows * I2);
  HipSlice dgp = arena.alloc<float>(rows * I2);
  hipLaunchKernelGGL(hip_k::mosaic_trimul_merge_gate_bwd_f32, grid_1d(rows * I2), dim3(256), 0, ctx.stream,
                     dab.ptr<float>(), s.proj.ptr<float>(), s.gate.ptr<float>(),
                     (m.masked && mask.valid()) ? mask.ptr<float>() : nullptr,
                     dproj.ptr<float>(), dgp.ptr<float>(),
                     rows, I2, m.interleaved ? 1 : 0, (m.masked && mask.valid()) ? 1 : 0);

  linear_bwd(ctx, m.proj, dproj, dxn, rows, true);
  linear_bwd(ctx, m.gate, dgp, dxn, rows, true);
  ln_bwd(ctx, m.lnIn, s.lnIn, dxn, dpair, rows, true);
}

// ---- SDPA (Zero-Atomic FP32, wave64/wave32-safe)
inline void sdpa_fwd(HipContext& ctx, const SdpaParams& sp,
                     const HipSlice& Q, const HipSlice& K, const HipSlice& V,
                     const HipSlice& bias0, const HipSlice& bias1, const HipSlice& key_mask,
                     const HipSlice& O, const HipSlice& lse) {
  const size_t total_rows = static_cast<size_t>(sp.B) * sp.H * sp.Q;
  hipLaunchKernelGGL(hip_k::mosaic_sdpa_fwd_f32, grid_waves(total_rows, ctx.warp_size, 256), dim3(256), 0, ctx.stream,
                     Q.ptr<float>(), K.ptr<float>(), V.ptr<float>(),
                     bias0.valid() ? bias0.ptr<float>() : nullptr,
                     bias1.valid() ? bias1.ptr<float>() : nullptr,
                     key_mask.valid() ? key_mask.ptr<float>() : nullptr,
                     O.ptr<float>(), lse.ptr<float>(), sp);
}

inline void sdpa_bwd(HipContext& ctx, ChunkedArena& arena, const SdpaParams& sp,
                     const HipSlice& Q, const HipSlice& K, const HipSlice& V,
                     const HipSlice& O, const HipSlice& dO,
                     const HipSlice& bias0, const HipSlice& key_mask,
                     const HipSlice& lse,
                     const HipSlice& dQ, const HipSlice& dK, const HipSlice& dV,
                     const HipSlice& dbias0) {
  ArenaScope sc(arena);
  const size_t total_rows = static_cast<size_t>(sp.B) * sp.H * sp.Q;
  const size_t total_cols = static_cast<size_t>(sp.B) * sp.H * sp.K;
  HipSlice dval = arena.alloc<float>(total_rows);

  hipLaunchKernelGGL(hip_k::mosaic_sdpa_bwd_dq_f32, grid_waves(total_rows, ctx.warp_size, 256), dim3(256), 0, ctx.stream,
                     Q.ptr<float>(), K.ptr<float>(), V.ptr<float>(), O.ptr<float>(), dO.ptr<float>(),
                     bias0.valid() ? bias0.ptr<float>() : nullptr,
                     key_mask.valid() ? key_mask.ptr<float>() : nullptr,
                     lse.ptr<float>(), dQ.ptr<float>(), dval.ptr<float>(), sp);

  hipLaunchKernelGGL(hip_k::mosaic_sdpa_bwd_dkv_f32, grid_waves(total_cols, ctx.warp_size, 256), dim3(256), 0, ctx.stream,
                     Q.ptr<float>(), K.ptr<float>(), V.ptr<float>(), dO.ptr<float>(),
                     bias0.valid() ? bias0.ptr<float>() : nullptr,
                     key_mask.valid() ? key_mask.ptr<float>() : nullptr,
                     lse.ptr<float>(), dval.ptr<float>(), dK.ptr<float>(), dV.ptr<float>(), sp);

  if (dbias0.valid() && sp.has_bias0) {
    size_t n_bias = static_cast<size_t>(sp.H) * sp.Q * sp.K;
    hipLaunchKernelGGL(hip_k::mosaic_sdpa_bwd_dbias_f32, grid_1d(n_bias), dim3(256), 0, ctx.stream,
                       Q.ptr<float>(), K.ptr<float>(), V.ptr<float>(), dO.ptr<float>(),
                       bias0.ptr<float>(),
                       key_mask.valid() ? key_mask.ptr<float>() : nullptr,
                       lse.ptr<float>(), dval.ptr<float>(), dbias0.ptr<float>(), sp);
  }
}

// ---- GridAttn
struct MDialect {
  bool swapTransposedBias = false;
  bool divideByLength = false;
};

struct MGridAttn {
  MLayerNorm ln;
  MLinear bias, q, k, v, gate, out;
  int C = 0, H = 0, D = 0;
  bool transpose = false;
  bool untransposedResidual = false;
};

struct GridSave {
  LnSave ln;
  HipSlice xn, act, nb, q, k, v, gt, o, lse;
  int n = 0;
};

inline SdpaParams make_grid_sdpa(const MGridAttn& g, int n) {
  SdpaParams p{};
  p.B = static_cast<uint32_t>(n);
  p.H = static_cast<uint32_t>(g.H);
  p.Q = static_cast<uint32_t>(n);
  p.K = static_cast<uint32_t>(n);
  p.D = static_cast<uint32_t>(g.D);
  p.scale = 1.0f / std::sqrt(static_cast<float>(g.D));
  p.bias0_b_stride = 0;
  p.bias0_h_stride = static_cast<uint32_t>(n * n);
  p.has_bias0 = 1;
  p.has_bias1 = 0;
  p.has_key_mask = 1;
  p.key_mask_b_stride = static_cast<uint32_t>(n);
  return p;
}

inline GridSave grid_fwd(HipContext& ctx, ChunkedArena& arena, const MGridAttn& g, const MDialect& d,
                         const HipSlice& pair, const HipSlice& mask, const HipSlice& maskT,
                         const HipSlice& out, int n, const HipSlice* resid_in, bool use_f16) {
  const size_t nn = static_cast<size_t>(n) * n;
  const int HD = g.H * g.D;
  GridSave s{};
  s.n = n;
  s.xn = arena.alloc<float>(nn * g.C);
  s.ln = ln_fwd(ctx, arena, g.ln, pair, s.xn, nn);
  s.nb = arena.alloc<float>(nn * g.H);
  {
    ArenaScope sc(arena);
    HipSlice raw = arena.alloc<float>(nn * g.H);
    linear_fwd(ctx, arena, g.bias, s.xn, raw, nn, 0.0f, use_f16);
    hipLaunchKernelGGL(hip_k::mosaic_grid_bias_f32, grid_1d(nn * g.H), dim3(256), 0, ctx.stream,
                       raw.ptr<float>(), s.nb.ptr<float>(), n, g.H,
                       (g.transpose && d.swapTransposedBias) ? 1 : 0, 0);
  }
  s.act = s.xn;
  if (g.transpose) {
    s.act = arena.alloc<float>(nn * g.C);
    h_swap01(ctx, s.xn, s.act, n, n, g.C, false);
  }
  s.q = arena.alloc<float>(nn * HD);
  s.k = arena.alloc<float>(nn * HD);
  s.v = arena.alloc<float>(nn * HD);
  s.gt = arena.alloc<float>(nn * HD);
  linear_fwd(ctx, arena, g.q, s.act, s.q, nn, 0.0f, use_f16);
  linear_fwd(ctx, arena, g.k, s.act, s.k, nn, 0.0f, use_f16);
  linear_fwd(ctx, arena, g.v, s.act, s.v, nn, 0.0f, use_f16);
  linear_fwd(ctx, arena, g.gate, s.act, s.gt, nn, 0.0f, use_f16);
  h_sigmoid(ctx, s.gt, nn * HD);

  s.o = arena.alloc<float>(nn * HD);
  SdpaParams sp = make_grid_sdpa(g, n);
  s.lse = arena.alloc<float>(static_cast<size_t>(sp.B) * sp.H * sp.Q);
  sdpa_fwd(ctx, sp, s.q, s.k, s.v, s.nb, HipSlice{}, g.transpose ? maskT : mask, s.o, s.lse);

  ArenaScope sc(arena);
  HipSlice og = arena.alloc<float>(nn * HD);
  h_mul(ctx, og, s.o, s.gt, nn * HD);
  if (!g.transpose || g.untransposedResidual) {
    if (!resid_in) {
      linear_fwd(ctx, arena, g.out, og, out, nn, 1.0f, use_f16);
    } else {
      linear_fwd(ctx, arena, g.out, og, out, nn, 0.0f, use_f16);
      h_add(ctx, out, *resid_in, nn * g.C);
    }
  } else {
    HipSlice t = arena.alloc<float>(nn * g.C);
    linear_fwd(ctx, arena, g.out, og, t, nn, 0.0f, use_f16);
    if (resid_in) {
      ctx.copy_d2d(out, *resid_in, nn * g.C * sizeof(float));
      h_swap01(ctx, t, out, n, n, g.C, true);
    } else {
      h_swap01(ctx, t, out, n, n, g.C, true);
    }
  }
  return s;
}

inline void grid_bwd(HipContext& ctx, ChunkedArena& arena, const MGridAttn& g, const MDialect& d,
                     const GridSave& s, const HipSlice& mask, const HipSlice& maskT,
                     const HipSlice& dout, const HipSlice& dpair) {
  ArenaScope sc(arena);
  const int n = s.n, HD = g.H * g.D;
  const size_t nn = static_cast<size_t>(n) * n;

  HipSlice dy = dout;
  if (g.transpose && !g.untransposedResidual) {
    dy = arena.alloc<float>(nn * g.C);
    h_swap01(ctx, dout, dy, n, n, g.C, false);
  }
  HipSlice dog = arena.alloc<float>(nn * HD);
  linear_bwd(ctx, g.out, dy, dog, nn, false);

  HipSlice dO = arena.alloc<float>(nn * HD);
  HipSlice dg = arena.alloc<float>(nn * HD);
  h_gate_bwd(ctx, dog, s.o, s.gt, dO, dg, nn * HD);

  HipSlice dq = arena.alloc<float>(nn * HD);
  HipSlice dk = arena.alloc<float>(nn * HD);
  HipSlice dv = arena.alloc<float>(nn * HD);
  HipSlice dnb = arena.alloc<float>(nn * g.H);
  SdpaParams sp = make_grid_sdpa(g, n);
  sdpa_bwd(ctx, arena, sp, s.q, s.k, s.v, s.o, dO, s.nb, g.transpose ? maskT : mask, s.lse, dq, dk, dv, dnb);

  HipSlice dact = arena.alloc<float>(nn * g.C);
  linear_bwd(ctx, g.q, dq, dact, nn, false);
  linear_bwd(ctx, g.k, dk, dact, nn, true);
  linear_bwd(ctx, g.v, dv, dact, nn, true);
  linear_bwd(ctx, g.gate, dg, dact, nn, true);

  HipSlice dxn = dact;
  if (g.transpose) {
    dxn = arena.alloc<float>(nn * g.C);
    h_swap01(ctx, dact, dxn, n, n, g.C, false);
  }
  HipSlice draw = arena.alloc<float>(nn * g.H);
  hipLaunchKernelGGL(hip_k::mosaic_grid_bias_f32, grid_1d(nn * g.H), dim3(256), 0, ctx.stream,
                     draw.ptr<float>(), dnb.ptr<float>(), n, g.H,
                     (g.transpose && d.swapTransposedBias) ? 1 : 0, 1);
  linear_bwd(ctx, g.bias, draw, dxn, nn, true);
  ln_bwd(ctx, g.ln, s.ln, dxn, dpair, nn, true);
}

// ---- SingleAttn
struct MSingleAttn {
  MLayerNorm ln, pairLn;
  MLinear q, k, v, gate, out, pairProj;
  int C = 0, Cz = 0, H = 0, D = 0;
  float gateConst = 0.0f;
};

struct SingleSave {
  LnSave ln, pln;
  HipSlice xn, pn, pl, q, k, v, gt, o, lse;
  int n = 0;
};

inline SdpaParams make_single_sdpa(const MSingleAttn& a, int n) {
  SdpaParams p{};
  p.B = 1;
  p.H = static_cast<uint32_t>(a.H);
  p.Q = static_cast<uint32_t>(n);
  p.K = static_cast<uint32_t>(n);
  p.D = static_cast<uint32_t>(a.D);
  p.scale = 1.0f / std::sqrt(static_cast<float>(a.D));
  p.bias0_b_stride = 0;
  p.bias0_h_stride = static_cast<uint32_t>(n * n);
  p.has_bias0 = 1;
  p.has_bias1 = 0;
  p.has_key_mask = 1;
  p.key_mask_b_stride = 0;
  return p;
}

inline SingleSave single_fwd(HipContext& ctx, ChunkedArena& arena, const MSingleAttn& a,
                             const HipSlice& single, const HipSlice& pair,
                             const HipSlice& seqMask, const HipSlice& out, int n, bool use_f16) {
  const size_t nn = static_cast<size_t>(n) * n;
  const int HD = a.H * a.D;
  SingleSave s{};
  s.n = n;
  s.pn = arena.alloc<float>(nn * a.Cz);
  s.pln = ln_fwd(ctx, arena, a.pairLn, pair, s.pn, nn);
  s.pl = arena.alloc<float>(nn * a.H);
  {
    ArenaScope sc(arena);
    HipSlice raw = arena.alloc<float>(nn * a.H);
    linear_fwd(ctx, arena, a.pairProj, s.pn, raw, nn, 0.0f, use_f16);
    hipLaunchKernelGGL(hip_k::mosaic_grid_bias_f32, grid_1d(nn * a.H), dim3(256), 0, ctx.stream,
                       raw.ptr<float>(), s.pl.ptr<float>(), n, a.H, 0, 0);
  }
  s.xn = arena.alloc<float>(static_cast<size_t>(n) * a.C);
  s.ln = ln_fwd(ctx, arena, a.ln, single, s.xn, n);
  s.q = arena.alloc<float>(static_cast<size_t>(n) * HD);
  s.k = arena.alloc<float>(static_cast<size_t>(n) * HD);
  s.v = arena.alloc<float>(static_cast<size_t>(n) * HD);
  s.gt = arena.alloc<float>(static_cast<size_t>(n) * HD);
  linear_fwd(ctx, arena, a.q, s.xn, s.q, n, 0.0f, use_f16);
  linear_fwd(ctx, arena, a.k, s.xn, s.k, n, 0.0f, use_f16);
  linear_fwd(ctx, arena, a.v, s.xn, s.v, n, 0.0f, use_f16);
  linear_fwd(ctx, arena, a.gate, s.xn, s.gt, n, 0.0f, use_f16);
  if (a.gateConst != 0.0f) h_add_const(ctx, s.gt, a.gateConst, static_cast<size_t>(n) * HD);
  h_sigmoid(ctx, s.gt, static_cast<size_t>(n) * HD);

  s.o = arena.alloc<float>(static_cast<size_t>(n) * HD);
  SdpaParams sp = make_single_sdpa(a, n);
  s.lse = arena.alloc<float>(static_cast<size_t>(sp.B) * sp.H * sp.Q);
  sdpa_fwd(ctx, sp, s.q, s.k, s.v, s.pl, HipSlice{}, seqMask, s.o, s.lse);

  ArenaScope sc(arena);
  HipSlice og = arena.alloc<float>(static_cast<size_t>(n) * HD);
  h_mul(ctx, og, s.o, s.gt, static_cast<size_t>(n) * HD);
  linear_fwd(ctx, arena, a.out, og, out, n, 1.0f, use_f16);
  return s;
}

inline void single_bwd(HipContext& ctx, ChunkedArena& arena, const MSingleAttn& a,
                       const SingleSave& s, const HipSlice& seqMask,
                       const HipSlice& dout, const HipSlice& dsingle, const HipSlice& dpair) {
  ArenaScope sc(arena);
  const int n = s.n, HD = a.H * a.D;
  const size_t nn = static_cast<size_t>(n) * n;

  HipSlice dog = arena.alloc<float>(static_cast<size_t>(n) * HD);
  linear_bwd(ctx, a.out, dout, dog, n, false);
  HipSlice dO = arena.alloc<float>(static_cast<size_t>(n) * HD);
  HipSlice dg = arena.alloc<float>(static_cast<size_t>(n) * HD);
  h_gate_bwd(ctx, dog, s.o, s.gt, dO, dg, static_cast<size_t>(n) * HD);

  HipSlice dq = arena.alloc<float>(static_cast<size_t>(n) * HD);
  HipSlice dk = arena.alloc<float>(static_cast<size_t>(n) * HD);
  HipSlice dv = arena.alloc<float>(static_cast<size_t>(n) * HD);
  HipSlice dpl = arena.alloc<float>(nn * a.H);
  SdpaParams sp = make_single_sdpa(a, n);
  sdpa_bwd(ctx, arena, sp, s.q, s.k, s.v, s.o, dO, s.pl, seqMask, s.lse, dq, dk, dv, dpl);

  HipSlice dxn = arena.alloc<float>(static_cast<size_t>(n) * a.C);
  linear_bwd(ctx, a.q, dq, dxn, n, false);
  linear_bwd(ctx, a.k, dk, dxn, n, true);
  linear_bwd(ctx, a.v, dv, dxn, n, true);
  linear_bwd(ctx, a.gate, dg, dxn, n, true);
  ln_bwd(ctx, a.ln, s.ln, dxn, dsingle, n, true);

  HipSlice draw = arena.alloc<float>(nn * a.H);
  hipLaunchKernelGGL(hip_k::mosaic_grid_bias_f32, grid_1d(nn * a.H), dim3(256), 0, ctx.stream,
                     draw.ptr<float>(), dpl.ptr<float>(), n, a.H, 0, 1);
  HipSlice dpn = arena.alloc<float>(nn * a.Cz);
  linear_bwd(ctx, a.pairProj, draw, dpn, nn, false);
  ln_bwd(ctx, a.pairLn, s.pln, dpn, dpair, nn, true);
}

// ---- Pairformer Block
struct MPairformer {
  MTriMul triOut, triIn;
  MGridAttn grid1, grid2;
  MGatedTransition pairTrans, singleTrans;
  MSingleAttn single;
  bool hasSingle = true;
  bool hasGrid = true;
  bool parallel = false;
};

struct PairformerSave {
  HipSlice p1, p2, p3, p4, pair5, s1;
  TriMulSave tOut, tIn;
  GridSave g1, g2;
  GtSave pt, st;
  SingleSave sa;
  int n = 0;
};

inline PairformerSave pairformer_fwd(HipContext& ctx, ChunkedArena& arena, MPairformer& b, const MDialect& d,
                                     const HipSlice& pair, const HipSlice& single,
                                     const HipSlice& pairMask, const HipSlice& maskT,
                                     const HipSlice& seqMask,
                                     const HipSlice& pairOut, const HipSlice& singleOut,
                                     int n, bool use_f16) {
  const int Cz = b.triOut.C;
  const size_t nn = static_cast<size_t>(n) * n;
  PairformerSave s{};
  s.n = n;
  b.triOut.divideByLength = b.triIn.divideByLength = d.divideByLength;

  if (b.parallel) {
    HipSlice u = arena.alloc<float>(nn * Cz);
    HipSlice acc = arena.clone_f32(ctx, pair, nn * Cz);
    s.tOut = trimul_fwd(ctx, arena, b.triOut, pair, pairMask, u, n, nullptr, use_f16);
    h_add(ctx, acc, u, nn * Cz);
    s.tIn = trimul_fwd(ctx, arena, b.triIn, pair, pairMask, u, n, nullptr, use_f16);
    h_add(ctx, acc, u, nn * Cz);
    if (b.hasGrid) {
      s.g1 = grid_fwd(ctx, arena, b.grid1, d, pair, pairMask, maskT, acc, n, nullptr, use_f16);
      s.g2 = grid_fwd(ctx, arena, b.grid2, d, pair, pairMask, maskT, acc, n, nullptr, use_f16);
    }
    s.pt = gt_fwd(ctx, arena, b.pairTrans, pair, acc, nn, 1.0f, use_f16);
    s.pair5 = acc;
  } else {
    s.p1 = arena.alloc<float>(nn * Cz);
    s.tOut = trimul_fwd(ctx, arena, b.triOut, pair, pairMask, s.p1, n, &pair, use_f16);
    s.p2 = arena.alloc<float>(nn * Cz);
    s.tIn = trimul_fwd(ctx, arena, b.triIn, s.p1, pairMask, s.p2, n, &s.p1, use_f16);
    s.p4 = s.p2;
    if (b.hasGrid) {
      s.p3 = arena.alloc<float>(nn * Cz);
      s.g1 = grid_fwd(ctx, arena, b.grid1, d, s.p2, pairMask, maskT, s.p3, n, &s.p2, use_f16);
      s.p4 = arena.alloc<float>(nn * Cz);
      s.g2 = grid_fwd(ctx, arena, b.grid2, d, s.p3, pairMask, maskT, s.p4, n, &s.p3, use_f16);
    }
    s.pair5 = arena.clone_f32(ctx, s.p4, nn * Cz);
    s.pt = gt_fwd(ctx, arena, b.pairTrans, s.p4, s.pair5, nn, 1.0f, use_f16);
  }
  ctx.copy_d2d(pairOut, s.pair5, nn * Cz * sizeof(float));
  if (!b.hasSingle) return s;

  const int Cs = b.single.C;
  s.s1 = arena.clone_f32(ctx, single, static_cast<size_t>(n) * Cs);
  s.sa = single_fwd(ctx, arena, b.single, single, b.parallel ? pair : s.pair5, seqMask, s.s1, n, use_f16);
  ctx.copy_d2d(singleOut, s.s1, static_cast<size_t>(n) * Cs * sizeof(float));
  s.st = gt_fwd(ctx, arena, b.singleTrans, b.parallel ? single : s.s1, singleOut, n, 1.0f, use_f16);
  return s;
}

inline void pairformer_bwd(HipContext& ctx, ChunkedArena& arena, const MPairformer& b, const MDialect& d,
                           const PairformerSave& s, const HipSlice& pairMask, const HipSlice& maskT,
                           const HipSlice& seqMask, const HipSlice& dpairOut, const HipSlice& dsingleOut,
                           const HipSlice& dpair, const HipSlice& dsingle) {
  const int n = s.n, Cz = b.triOut.C;
  const size_t nn = static_cast<size_t>(n) * n;
  HipSlice dp = arena.clone_f32(ctx, dpairOut, nn * Cz);

  if (b.parallel) {
    HipSlice dIn = arena.clone_f32(ctx, dpairOut, nn * Cz);
    if (b.hasSingle) {
      const int Cs = b.single.C;
      HipSlice ds = arena.clone_f32(ctx, dsingleOut, static_cast<size_t>(n) * Cs);
      gt_bwd(ctx, arena, b.singleTrans, s.st, dsingleOut, ds);
      single_bwd(ctx, arena, b.single, s.sa, seqMask, dsingleOut, ds, dIn);
      ctx.copy_d2d(dsingle, ds, static_cast<size_t>(n) * Cs * sizeof(float));
    }
    gt_bwd(ctx, arena, b.pairTrans, s.pt, dp, dIn);
    if (b.hasGrid) {
      grid_bwd(ctx, arena, b.grid2, d, s.g2, pairMask, maskT, dp, dIn);
      grid_bwd(ctx, arena, b.grid1, d, s.g1, pairMask, maskT, dp, dIn);
    }
    trimul_bwd(ctx, arena, b.triIn, s.tIn, pairMask, dp, dIn);
    trimul_bwd(ctx, arena, b.triOut, s.tOut, pairMask, dp, dIn);
    ctx.copy_d2d(dpair, dIn, nn * Cz * sizeof(float));
    return;
  }

  if (b.hasSingle) {
    const int Cs = b.single.C;
    HipSlice ds = arena.clone_f32(ctx, dsingleOut, static_cast<size_t>(n) * Cs);
    gt_bwd(ctx, arena, b.singleTrans, s.st, dsingleOut, ds);
    {
      ArenaScope sc(arena);
      HipSlice dsa = arena.clone_f32(ctx, ds, static_cast<size_t>(n) * Cs);
      single_bwd(ctx, arena, b.single, s.sa, seqMask, dsa, ds, dp);
    }
    ctx.copy_d2d(dsingle, ds, static_cast<size_t>(n) * Cs * sizeof(float));
  }
  {
    ArenaScope sc(arena);
    HipSlice du = arena.clone_f32(ctx, dp, nn * Cz);
    gt_bwd(ctx, arena, b.pairTrans, s.pt, du, dp);
  }
  if (b.hasGrid) {
    {
      ArenaScope sc(arena);
      HipSlice du = arena.clone_f32(ctx, dp, nn * Cz);
      grid_bwd(ctx, arena, b.grid2, d, s.g2, pairMask, maskT, du, dp);
    }
    {
      ArenaScope sc(arena);
      HipSlice du = arena.clone_f32(ctx, dp, nn * Cz);
      grid_bwd(ctx, arena, b.grid1, d, s.g1, pairMask, maskT, du, dp);
    }
  }
  {
    ArenaScope sc(arena);
    HipSlice du = arena.clone_f32(ctx, dp, nn * Cz);
    trimul_bwd(ctx, arena, b.triIn, s.tIn, pairMask, du, dp);
  }
  {
    ArenaScope sc(arena);
    HipSlice du = arena.clone_f32(ctx, dp, nn * Cz);
    trimul_bwd(ctx, arena, b.triOut, s.tOut, pairMask, du, dp);
  }
  ctx.copy_d2d(dpair, dp, nn * Cz * sizeof(float));
}

// ---- OPM (supports factored frozen-weight FP32 for S <= 16 AND unfactored direct for S > 16 / reference)
struct MOpm {
  MLayerNorm ln;
  MLinear left, right;
  MParam wo, bo;
  int C = 64, O = 32, Cz = 128;
  bool biasAfterNorm = false;
  bool clampCount = false;
};

struct OpmSave {
  LnSave ln;
  HipSlice xn, lm, rm, norm;
  int S = 0, L = 0;
  bool factored = false;
};

inline OpmSave opm_fwd(HipContext& ctx, ChunkedArena& arena, const MOpm& m,
                       const HipSlice& msa, const HipSlice& msaMask,
                       const HipSlice& pair, int S, int L, bool use_f16, bool allow_factored = true) {
  const size_t rows = static_cast<size_t>(S) * L;
  const size_t pr = static_cast<size_t>(L) * L;
  const int OO = m.O * m.O;
  OpmSave s{};
  s.S = S;
  s.L = L;
  s.xn = arena.alloc<float>(rows * m.C);
  s.ln = ln_fwd(ctx, arena, m.ln, msa, s.xn, rows);
  s.lm = arena.alloc<float>(rows * m.O);
  s.rm = arena.alloc<float>(rows * m.O);
  linear_fwd(ctx, arena, m.left, s.xn, s.lm, rows, 0.0f, use_f16);
  linear_fwd(ctx, arena, m.right, s.xn, s.rm, rows, 0.0f, use_f16);
  if (msaMask.valid()) {
    h_row_mask(ctx, s.lm, msaMask, rows, m.O);
    h_row_mask(ctx, s.rm, msaMask, rows, m.O);
  }
  s.norm = arena.alloc<float>(pr);
  hipLaunchKernelGGL(hip_k::mosaic_opm_norm_f32, grid_1d(pr), dim3(256), 0, ctx.stream,
                     msaMask.ptr<float>(), s.norm.ptr<float>(), S, L,
                     (m.biasAfterNorm || m.clampCount) ? 1 : 0);

  ArenaScope sc(arena);
  HipSlice act = arena.alloc<float>(pr * m.Cz);
  s.factored = allow_factored && (S >= 1 && S <= 16);
  if (s.factored) {
    HipSlice wt = arena.alloc<float>(static_cast<size_t>(OO) * m.Cz);
    hipLaunchKernelGGL(hip_k::mosaic_opm_transpose_wo_f32, grid_1d(static_cast<size_t>(OO) * m.Cz), dim3(256), 0, ctx.stream,
                       m.wo.w.ptr<float>(), wt.ptr<float>(), m.O, m.Cz);
    HipSlice U = arena.alloc<float>(rows * m.O * m.Cz);
    h_gemm(ctx, false, false, static_cast<int>(rows), m.O * m.Cz, m.O, s.rm, wt, U);
    HipSlice T = arena.alloc<float>(rows * m.O * m.Cz);
    hipLaunchKernelGGL(hip_k::mosaic_opm_permute_u_f32, grid_1d(rows * m.O * m.Cz), dim3(256), 0, ctx.stream,
                       U.ptr<float>(), T.ptr<float>(), S, L, m.O, m.Cz, 0);
    HipSlice Lt = s.lm;
    if (S > 1) {
      Lt = arena.alloc<float>(rows * m.O);
      h_swap01(ctx, s.lm, Lt, S, L, m.O, false);
    }
    h_gemm(ctx, false, false, L, L * m.Cz, S * m.O, Lt, T, act);
  } else {
    const int LO = L * m.O;
    HipSlice o2 = arena.alloc<float>(static_cast<size_t>(LO) * LO);
    h_gemm(ctx, true, false, LO, LO, S, s.lm, s.rm, o2);
    HipSlice op = arena.alloc<float>(pr * OO);
    hipLaunchKernelGGL(hip_k::mosaic_outer_to_pair_f32, grid_1d(pr * OO), dim3(256), 0, ctx.stream,
                       o2.ptr<float>(), op.ptr<float>(), L, m.O, 0);
    h_gemm(ctx, false, false, static_cast<int>(pr), m.Cz, OO, op, m.wo.w, act);
  }

  if (m.biasAfterNorm) {
    hipLaunchKernelGGL(hip_k::mosaic_div_rows_f32, grid_1d(pr * m.Cz), dim3(256), 0, ctx.stream,
                       act.ptr<float>(), s.norm.ptr<float>(), static_cast<float*>(nullptr), pr, m.Cz, 0);
    if (m.bo.w.valid()) h_bias_add(ctx, act, m.bo.w, pr, m.Cz);
    h_add(ctx, pair, act, pr * m.Cz);
  } else {
    if (m.bo.w.valid()) h_bias_add(ctx, act, m.bo.w, pr, m.Cz);
    hipLaunchKernelGGL(hip_k::mosaic_div_rows_f32, grid_1d(pr * m.Cz), dim3(256), 0, ctx.stream,
                       act.ptr<float>(), s.norm.ptr<float>(), pair.ptr<float>(), pr, m.Cz, 1);
  }
  return s;
}

inline void opm_bwd(HipContext& ctx, ChunkedArena& arena, const MOpm& m,
                    const OpmSave& s, const HipSlice& msaMask,
                    const HipSlice& dpair, const HipSlice& dmsa) {
  ArenaScope sc(arena);
  const int S = s.S, L = s.L, OO = m.O * m.O;
  const size_t rows = static_cast<size_t>(S) * L;
  const size_t pr = static_cast<size_t>(L) * L;

  HipSlice dact = arena.clone_f32(ctx, dpair, pr * m.Cz);
  hipLaunchKernelGGL(hip_k::mosaic_div_rows_f32, grid_1d(pr * m.Cz), dim3(256), 0, ctx.stream,
                     dact.ptr<float>(), s.norm.ptr<float>(), static_cast<float*>(nullptr), pr, m.Cz, 0);

  HipSlice dlm = arena.alloc<float>(rows * m.O);
  HipSlice drm = arena.alloc<float>(rows * m.O);
  if (s.factored) {
    HipSlice wt = arena.alloc<float>(static_cast<size_t>(OO) * m.Cz);
    hipLaunchKernelGGL(hip_k::mosaic_opm_transpose_wo_f32, grid_1d(static_cast<size_t>(OO) * m.Cz), dim3(256), 0, ctx.stream,
                       m.wo.w.ptr<float>(), wt.ptr<float>(), m.O, m.Cz);
    HipSlice U = arena.alloc<float>(rows * m.O * m.Cz);
    h_gemm(ctx, false, false, static_cast<int>(rows), m.O * m.Cz, m.O, s.rm, wt, U);
    HipSlice T = arena.alloc<float>(rows * m.O * m.Cz);
    hipLaunchKernelGGL(hip_k::mosaic_opm_permute_u_f32, grid_1d(rows * m.O * m.Cz), dim3(256), 0, ctx.stream,
                       U.ptr<float>(), T.ptr<float>(), S, L, m.O, m.Cz, 0);
    HipSlice Lt = s.lm;
    if (S > 1) {
      Lt = arena.alloc<float>(rows * m.O);
      h_swap01(ctx, s.lm, Lt, S, L, m.O, false);
    }
    if (S == 1) {
      h_gemm(ctx, false, true, L, S * m.O, L * m.Cz, dact, T, dlm);
    } else {
      HipSlice dLt = arena.alloc<float>(rows * m.O);
      h_gemm(ctx, false, true, L, S * m.O, L * m.Cz, dact, T, dLt);
      h_swap01(ctx, dLt, dlm, L, S, m.O, false);
    }
    HipSlice dT = arena.alloc<float>(rows * m.O * m.Cz);
    h_gemm(ctx, true, false, S * m.O, L * m.Cz, L, Lt, dact, dT);
    HipSlice dU = U;
    hipLaunchKernelGGL(hip_k::mosaic_opm_permute_u_f32, grid_1d(rows * m.O * m.Cz), dim3(256), 0, ctx.stream,
                       dT.ptr<float>(), dU.ptr<float>(), S, L, m.O, m.Cz, 1);
    h_gemm(ctx, false, true, static_cast<int>(rows), m.O, m.O * m.Cz, dU, wt, drm);
  } else {
    HipSlice dop = arena.alloc<float>(pr * OO);
    h_gemm(ctx, false, true, static_cast<int>(pr), OO, m.Cz, dact, m.wo.w, dop);
    const int LO = L * m.O;
    HipSlice do2 = arena.alloc<float>(static_cast<size_t>(LO) * LO);
    hipLaunchKernelGGL(hip_k::mosaic_outer_to_pair_f32, grid_1d(pr * OO), dim3(256), 0, ctx.stream,
                       dop.ptr<float>(), do2.ptr<float>(), L, m.O, 1);
    h_gemm(ctx, false, true, S, LO, LO, s.rm, do2, dlm);
    h_gemm(ctx, false, false, S, LO, LO, s.lm, do2, drm);
  }

  if (msaMask.valid()) {
    h_row_mask(ctx, dlm, msaMask, rows, m.O);
    h_row_mask(ctx, drm, msaMask, rows, m.O);
  }
  HipSlice dxn = arena.alloc<float>(rows * m.C);
  linear_bwd(ctx, m.left, dlm, dxn, rows, false);
  linear_bwd(ctx, m.right, drm, dxn, rows, true);
  ln_bwd(ctx, m.ln, s.ln, dxn, dmsa, rows, true);
}

// ---- PWA (MSA Pair-Weighted Averaging)
struct MPwa {
  MLayerNorm ln, pn;
  MLinear logits, v, gate, out;
  int Cm = 0, Cz = 0, H = 0, D = 0;
  bool chaiMask = false;
  bool noKeyMask = false;
};

struct PwaSave {
  LnSave ln, lp;
  HipSlice xn, pn, w, vh, oh, g, km;
  int S = 0, n = 0;
};

inline PwaSave pwa_fwd(HipContext& ctx, ChunkedArena& arena, const MPwa& a,
                       const HipSlice& msa, const HipSlice& msaMask, const HipSlice& seqMask,
                       const HipSlice& pair, const HipSlice& msaOut, int S, int n, bool use_f16) {
  const size_t rows = static_cast<size_t>(S) * n;
  const size_t nn = static_cast<size_t>(n) * n;
  const int HD = a.H * a.D;
  PwaSave s{};
  s.S = S;
  s.n = n;
  s.xn = arena.alloc<float>(rows * a.Cm);
  s.ln = ln_fwd(ctx, arena, a.ln, msa, s.xn, rows);
  s.pn = arena.alloc<float>(nn * a.Cz);
  s.lp = ln_fwd(ctx, arena, a.pn, pair, s.pn, nn);
  s.km = arena.alloc<float>(n);
  if (a.noKeyMask) {
    h_fill(ctx, s.km, 1.0f, n);
  } else if (a.chaiMask) {
    ctx.copy_d2d(s.km, seqMask, static_cast<size_t>(n) * sizeof(float));
  } else {
    hipLaunchKernelGGL(hip_k::mosaic_pwa_coverage_f32, grid_1d(n), dim3(256), 0, ctx.stream,
                       msaMask.ptr<float>(), s.km.ptr<float>(), S, n);
  }
  s.w = arena.alloc<float>(static_cast<size_t>(a.H) * nn);
  {
    ArenaScope sc(arena);
    HipSlice flat = arena.alloc<float>(nn * a.H);
    linear_fwd(ctx, arena, a.logits, s.pn, flat, nn, 0.0f, use_f16);
    hipLaunchKernelGGL(hip_k::mosaic_pwa_weights_fwd_f32,
                       grid_waves(static_cast<size_t>(a.H) * n, ctx.warp_size, 256), dim3(256), 0, ctx.stream,
                       flat.ptr<float>(), s.km.ptr<float>(), s.w.ptr<float>(), n, a.H);
  }
  s.vh = arena.alloc<float>(rows * HD);
  s.oh = arena.alloc<float>(rows * HD);
  s.g = arena.alloc<float>(rows * HD);
  ArenaScope sc(arena);
  HipSlice v = arena.alloc<float>(rows * HD);
  linear_fwd(ctx, arena, a.v, s.xn, v, rows, 0.0f, use_f16);
  if (a.chaiMask) h_row_mask(ctx, v, msaMask, rows, HD);
  hipLaunchKernelGGL(hip_k::mosaic_pwa_heads_f32, grid_1d(rows * HD), dim3(256), 0, ctx.stream,
                     v.ptr<float>(), s.vh.ptr<float>(), S, n, a.H, a.D, 0);
  const int SD = S * a.D;
  h_bmm(ctx, false, false, n, SD, n, s.w, nn, s.vh, static_cast<size_t>(n) * SD, s.oh, static_cast<size_t>(n) * SD, a.H);
  linear_fwd(ctx, arena, a.gate, s.xn, s.g, rows, 0.0f, use_f16);
  h_sigmoid(ctx, s.g, rows * HD);
  HipSlice o = arena.alloc<float>(rows * HD);
  hipLaunchKernelGGL(hip_k::mosaic_pwa_heads_f32, grid_1d(rows * HD), dim3(256), 0, ctx.stream,
                     s.oh.ptr<float>(), o.ptr<float>(), S, n, a.H, a.D, 1);
  h_mul(ctx, o, o, s.g, rows * HD);
  linear_fwd(ctx, arena, a.out, o, msaOut, rows, 1.0f, use_f16);
  return s;
}

inline void pwa_bwd(HipContext& ctx, ChunkedArena& arena, const MPwa& a,
                    const PwaSave& s, const HipSlice& msaMask,
                    const HipSlice& dout, const HipSlice& dmsa, const HipSlice& dpair) {
  ArenaScope sc(arena);
  const int S = s.S, n = s.n, HD = a.H * a.D, SD = S * a.D;
  const size_t rows = static_cast<size_t>(S) * n;
  const size_t nn = static_cast<size_t>(n) * n;

  HipSlice o = arena.alloc<float>(rows * HD);
  hipLaunchKernelGGL(hip_k::mosaic_pwa_heads_f32, grid_1d(rows * HD), dim3(256), 0, ctx.stream,
                     s.oh.ptr<float>(), o.ptr<float>(), S, n, a.H, a.D, 1);
  HipSlice dog = arena.alloc<float>(rows * HD);
  linear_bwd(ctx, a.out, dout, dog, rows, false);
  HipSlice dO = arena.alloc<float>(rows * HD);
  HipSlice dg = arena.alloc<float>(rows * HD);
  h_gate_bwd(ctx, dog, o, s.g, dO, dg, rows * HD);
  HipSlice dxn = arena.alloc<float>(rows * a.Cm);
  linear_bwd(ctx, a.gate, dg, dxn, rows, false);

  HipSlice doh = arena.alloc<float>(rows * HD);
  hipLaunchKernelGGL(hip_k::mosaic_pwa_heads_f32, grid_1d(rows * HD), dim3(256), 0, ctx.stream,
                     dO.ptr<float>(), doh.ptr<float>(), S, n, a.H, a.D, 0);
  HipSlice dw = arena.alloc<float>(static_cast<size_t>(a.H) * nn);
  HipSlice dvh = arena.alloc<float>(rows * HD);
  h_bmm(ctx, false, true, n, n, SD, doh, static_cast<size_t>(n) * SD, s.vh, static_cast<size_t>(n) * SD, dw, nn, a.H);
  h_bmm(ctx, true, false, n, SD, n, s.w, nn, doh, static_cast<size_t>(n) * SD, dvh, static_cast<size_t>(n) * SD, a.H);

  HipSlice dv = arena.alloc<float>(rows * HD);
  hipLaunchKernelGGL(hip_k::mosaic_pwa_heads_f32, grid_1d(rows * HD), dim3(256), 0, ctx.stream,
                     dvh.ptr<float>(), dv.ptr<float>(), S, n, a.H, a.D, 1);
  if (a.chaiMask) h_row_mask(ctx, dv, msaMask, rows, HD);
  linear_bwd(ctx, a.v, dv, dxn, rows, true);
  ln_bwd(ctx, a.ln, s.ln, dxn, dmsa, rows, true);

  HipSlice dflat = arena.alloc<float>(nn * a.H);
  hipLaunchKernelGGL(hip_k::mosaic_pwa_weights_bwd_f32,
                     grid_waves(static_cast<size_t>(a.H) * n, ctx.warp_size, 256), dim3(256), 0, ctx.stream,
                     dw.ptr<float>(), s.w.ptr<float>(), dflat.ptr<float>(), n, a.H);
  HipSlice dpn = arena.alloc<float>(nn * a.Cz);
  linear_bwd(ctx, a.logits, dflat, dpn, nn, false);
  ln_bwd(ctx, a.pn, s.lp, dpn, dpair, nn, true);
}

// ---- MsaBlock
struct MMsaBlock {
  MOpm opm;
  MPwa att;
  MGatedTransition trans;
  MPairformer pairHalf;
  bool updateFirst = false;
};

struct MsaSave {
  OpmSave opm;
  PwaSave att;
  GtSave tr;
  PairformerSave ph;
  HipSlice pairA, msaA;
  int S = 0, n = 0;
};

inline MsaSave msa_fwd(HipContext& ctx, ChunkedArena& arena, MMsaBlock& b, const MDialect& d,
                       const HipSlice& msa, const HipSlice& pair,
                       const HipSlice& msaMask, const HipSlice& pairMask, const HipSlice& maskT,
                       const HipSlice& seqMask, const HipSlice& msaOut, const HipSlice& pairOut,
                       int S, int n, bool use_f16, bool allow_factored_opm = true) {
  const int Cz = b.pairHalf.triOut.C, Cm = b.att.Cm;
  const size_t rows = static_cast<size_t>(S) * n;
  const size_t nn = static_cast<size_t>(n) * n;
  MsaSave s{};
  s.S = S;
  s.n = n;
  HipSlice p = arena.clone_f32(ctx, pair, nn * Cz);
  if (!b.updateFirst) s.opm = opm_fwd(ctx, arena, b.opm, msa, msaMask, p, S, n, use_f16, allow_factored_opm);
  s.pairA = p;
  s.msaA = arena.clone_f32(ctx, msa, rows * Cm);
  s.att = pwa_fwd(ctx, arena, b.att, msa, msaMask, seqMask, b.updateFirst ? pair : p, s.msaA, S, n, use_f16);
  ctx.copy_d2d(msaOut, s.msaA, rows * Cm * sizeof(float));
  s.tr = gt_fwd(ctx, arena, b.trans, s.msaA, msaOut, rows, 1.0f, use_f16);
  if (b.updateFirst) s.opm = opm_fwd(ctx, arena, b.opm, msaOut, msaMask, p, S, n, use_f16, allow_factored_opm);
  s.ph = pairformer_fwd(ctx, arena, b.pairHalf, d, p, HipSlice{}, pairMask, maskT, seqMask,
                        pairOut, HipSlice{}, n, use_f16);
  return s;
}

inline void msa_bwd(HipContext& ctx, ChunkedArena& arena, const MMsaBlock& b, const MDialect& d,
                    const MsaSave& s, const HipSlice& msaMask, const HipSlice& pairMask,
                    const HipSlice& maskT, const HipSlice& seqMask,
                    const HipSlice& dmsaOut, const HipSlice& dpairOut,
                    const HipSlice& dmsa, const HipSlice& dpair) {
  const int S = s.S, n = s.n, Cz = b.pairHalf.triOut.C, Cm = b.att.Cm;
  const size_t rows = static_cast<size_t>(S) * n;
  const size_t nn = static_cast<size_t>(n) * n;
  HipSlice dm = arena.clone_f32(ctx, dmsaOut, rows * Cm);
  HipSlice dp = arena.alloc<float>(nn * Cz);

  pairformer_bwd(ctx, arena, b.pairHalf, d, s.ph, pairMask, maskT, seqMask, dpairOut, HipSlice{}, dp, HipSlice{});
  if (b.updateFirst) opm_bwd(ctx, arena, b.opm, s.opm, msaMask, dp, dm);
  {
    ArenaScope sc(arena);
    HipSlice du = arena.clone_f32(ctx, dm, rows * Cm);
    gt_bwd(ctx, arena, b.trans, s.tr, du, dm);
  }
  {
    ArenaScope sc(arena);
    HipSlice du = arena.clone_f32(ctx, dm, rows * Cm);
    pwa_bwd(ctx, arena, b.att, s.att, msaMask, du, dm, dp);
  }
  if (!b.updateFirst) opm_bwd(ctx, arena, b.opm, s.opm, msaMask, dp, dm);
  ctx.copy_d2d(dmsa, dm, rows * Cm * sizeof(float));
  ctx.copy_d2d(dpair, dp, nn * Cz * sizeof(float));
}

// ---- Static AtomEncoder (DiffEncoder forward-only in FP32)
struct MAdaLn {
  MLayerNorm xNorm, cNorm;
  MLinear scale, shift;
  int C = 0, Cc = 0;
};

struct MAdaZero {
  MLinear proj, gate;
  float mult = 1.0f;
  bool identity = false;
};

struct MAtomBlock {
  MAdaLn lnQ, lnK, lnF;
  MLinear q, k, v, gate, t1, up;
  MLayerNorm qn, kn;
  MAdaZero z1, z2;
  bool hasUp = false, chained = false, noResidual = false, keyMasked = false, maskActPerBlock = false, kqNorm = false;
  int C = 0, H = 0, D = 0, I = 0;
};

struct MAtomStack {
  std::vector<MAtomBlock> blocks;
  MLayerNorm pn;
  MLinear proj;
  std::vector<MLayerNorm> pns;
  std::vector<MLinear> projs;
  bool perBlock = false;
  int C = 0, Cp = 0, H = 0, D = 0;
};

struct MDiffEncoder {
  int C = 0, Cp = 0, H = 0, D = 0, perToken = 0;
  MParam wPos, wMask, wElem, wCharge, wName, bias;
  MParam wOff, wDist, wValid;
  MLinear row, col, mlp1, mlp2, mlp3, aggr;
  bool hasBias = false, rawCharge = false, keysUidFromQueries = false, maskPaddedKeys = false;
  MAtomStack stack;
};

struct MAtomSum {
  MParam res, prof, mol, method, mod, dnRes, dnProf;
  bool dn = false;
};

struct MTargetFeat {
  MDiffEncoder enc;
  bool atomOnly = false;
  MAtomSum sum;
};

struct MGather {
  HipSlice idx;
  HipSlice mask;
  int count = 0;
};

inline void h_gather(HipContext& ctx, const MGather& g, const HipSlice& src, const HipSlice& out,
                     int C, uint32_t clamp_len = 0) {
  size_t total = static_cast<size_t>(g.count) * C;
  if (total == 0) return;
  hipLaunchKernelGGL(hip_k::mosaic_gather_f32, grid_1d(total), dim3(256), 0, ctx.stream,
                     g.idx.ptr<int>(), g.mask.ptr<float>(), src.ptr<float>(), out.ptr<float>(),
                     static_cast<size_t>(g.count), C, clamp_len);
}

inline void ada_ln_fwd(HipContext& ctx, ChunkedArena& arena, const MAdaLn& a,
                       const HipSlice& x, const HipSlice& cond, const HipSlice& out, size_t rows) {
  ArenaScope sc(arena);
  HipSlice xn = arena.alloc<float>(rows * a.C);
  ln_fwd(ctx, arena, a.xNorm, x, xn, rows);
  HipSlice cn = arena.alloc<float>(rows * a.Cc);
  ln_fwd(ctx, arena, a.cNorm, cond, cn, rows);
  HipSlice sig = arena.alloc<float>(rows * a.C);
  HipSlice sh = arena.alloc<float>(rows * a.C);
  linear_fwd(ctx, arena, a.scale, cn, sig, rows, 0.0f, false);
  linear_fwd(ctx, arena, a.shift, cn, sh, rows, 0.0f, false);
  hipLaunchKernelGGL(hip_k::mosaic_ada_combine_f32, grid_1d(rows * a.C), dim3(256), 0, ctx.stream,
                     xn.ptr<float>(), sig.ptr<float>(), sh.ptr<float>(), out.ptr<float>(),
                     rows * static_cast<size_t>(a.C), 1.0f, 0);
}

inline void ada_zero_fwd(HipContext& ctx, ChunkedArena& arena, const MAdaZero& z,
                         const HipSlice& y, const HipSlice& cond, const HipSlice& out, size_t rows) {
  ArenaScope sc(arena);
  const int C = z.proj.N;
  HipSlice pr = arena.alloc<float>(rows * C);
  if (z.identity) ctx.copy_d2d(pr, y, rows * C * sizeof(float));
  else linear_fwd(ctx, arena, z.proj, y, pr, rows, 0.0f, false);
  if (z.mult != 1.0f) h_scale(ctx, pr, z.mult, rows * C);
  HipSlice g = arena.alloc<float>(rows * C);
  linear_fwd(ctx, arena, z.gate, cond, g, rows, 0.0f, false);
  h_sigmoid(ctx, g, rows * C);
  HipSlice t = arena.alloc<float>(rows * C);
  h_mul(ctx, t, pr, g, rows * C);
  h_add(ctx, out, t, rows * C);
}

struct MAtomBatch {
  int tokens = 0, dense = 0, subsets = 0, Q = 32, K = 128;
  MGather t2q, q2k, q2t;
  HipSlice refPos, refMask, refCharge, uid, refElement, nameChars;
};

inline void enc_forward_static(HipContext& ctx, ChunkedArena& arena, const MDiffEncoder& e,
                               const MAtomBatch& b, const HipSlice& tokenAct) {
  ArenaScope sc(arena);
  const int C = e.C, Cp = e.Cp, n = b.tokens;
  const size_t atoms = static_cast<size_t>(n) * b.dense;
  const size_t Rq = static_cast<size_t>(b.subsets) * b.Q;
  const size_t Rk = static_cast<size_t>(b.subsets) * b.K;
  const size_t rows = Rq * b.K;

  HipSlice cond = arena.alloc<float>(atoms * C);
  hipLaunchKernelGGL(hip_k::mosaic_per_atom_fwd_f32, grid_1d(atoms * C), dim3(256), 0, ctx.stream,
                     b.refPos.ptr<float>(), b.refMask.ptr<float>(), b.refElement.ptr<int>(),
                     b.refCharge.ptr<float>(), b.nameChars.ptr<int>(),
                     e.wPos.w.ptr<float>(), e.wMask.w.ptr<float>(), e.wElem.w.ptr<float>(),
                     e.wCharge.w.ptr<float>(), e.wName.w.ptr<float>(),
                     e.hasBias ? e.bias.w.ptr<float>() : nullptr,
                     cond.ptr<float>(), atoms, C, e.hasBias ? 1 : 0, e.rawCharge ? 1 : 0);

  HipSlice qMask = arena.alloc<float>(Rq);
  h_gather(ctx, b.t2q, b.refMask, qMask, 1);
  HipSlice qCond = arena.alloc<float>(Rq * C);
  h_gather(ctx, b.t2q, cond, qCond, C);
  h_row_mask(ctx, qCond, qMask, Rq, C);
  HipSlice kCond = arena.alloc<float>(Rk * C);
  h_gather(ctx, b.q2k, qCond, kCond, C);
  HipSlice kMask = arena.alloc<float>(Rk);
  h_gather(ctx, b.q2k, qMask, kMask, 1);

  HipSlice rq = arena.alloc<float>(Rq * C);
  HipSlice rk = arena.alloc<float>(Rk * C);
  h_relu(ctx, rq, qCond, Rq * C);
  h_relu(ctx, rk, kCond, Rk * C);
  HipSlice rowP = arena.alloc<float>(Rq * Cp);
  HipSlice colP = arena.alloc<float>(Rk * Cp);
  linear_fwd(ctx, arena, e.row, rq, rowP, Rq, 0.0f, false);
  linear_fwd(ctx, arena, e.col, rk, colP, Rk, 0.0f, false);

  HipSlice qPos = arena.alloc<float>(Rq * 3);
  h_gather(ctx, b.t2q, b.refPos, qPos, 3);
  HipSlice kPos = arena.alloc<float>(Rk * 3);
  h_gather(ctx, b.q2k, qPos, kPos, 3);
  HipSlice qUid = arena.alloc<float>(Rq);
  h_gather(ctx, b.t2q, b.uid, qUid, 1);
  HipSlice kUid = arena.alloc<float>(Rk);
  if (e.keysUidFromQueries) h_gather(ctx, b.q2k, qUid, kUid, 1);
  else h_gather(ctx, b.q2k, b.uid, kUid, 1, static_cast<uint32_t>(atoms));

  HipSlice pair0 = arena.alloc<float>(rows * Cp);
  hipLaunchKernelGGL(hip_k::mosaic_atom_pair_fwd_f32, grid_1d(rows * Cp), dim3(256), 0, ctx.stream,
                     rowP.ptr<float>(), colP.ptr<float>(), qPos.ptr<float>(), kPos.ptr<float>(),
                     qUid.ptr<float>(), kUid.ptr<float>(), kMask.ptr<float>(),
                     e.wOff.w.ptr<float>(), e.wDist.w.ptr<float>(), e.wValid.w.ptr<float>(),
                     pair0.ptr<float>(), b.subsets, b.Q, b.K, Cp, e.maskPaddedKeys ? 1 : 0);

  HipSlice pair = arena.clone_f32(ctx, pair0, rows * Cp);
  {
    ArenaScope sc2(arena);
    HipSlice r = arena.alloc<float>(rows * Cp);
    HipSlice h1 = arena.alloc<float>(rows * Cp);
    HipSlice h2 = arena.alloc<float>(rows * Cp);
    h_relu(ctx, r, pair0, rows * Cp);
    linear_fwd(ctx, arena, e.mlp1, r, h1, rows, 0.0f, false);
    h_relu(ctx, r, h1, rows * Cp);
    linear_fwd(ctx, arena, e.mlp2, r, h2, rows, 0.0f, false);
    h_relu(ctx, r, h2, rows * Cp);
    linear_fwd(ctx, arena, e.mlp3, r, pair, rows, 1.0f, false);
  }

  HipSlice mb = arena.alloc<float>(rows);
  hipLaunchKernelGGL(hip_k::mosaic_atom_mask_bias_f32, grid_1d(rows), dim3(256), 0, ctx.stream,
                     qMask.ptr<float>(), kMask.ptr<float>(), mb.ptr<float>(),
                     b.subsets, b.Q, b.K, e.stack.blocks[0].keyMasked ? 1 : 0);

  const int nb = static_cast<int>(e.stack.blocks.size());
  const int Ha = e.stack.H;
  const size_t per_pl = static_cast<size_t>(b.subsets) * Ha * b.Q * b.K;
  HipSlice pl_all = arena.alloc<float>(per_pl * nb);
  {
    ArenaScope sc2(arena);
    HipSlice pn = arena.alloc<float>(rows * Cp);
    if (e.stack.perBlock) {
      HipSlice flat = arena.alloc<float>(rows * Ha);
      for (int bi = 0; bi < nb; ++bi) {
        ln_fwd(ctx, arena, e.stack.pns[bi], pair, pn, rows);
        linear_fwd(ctx, arena, e.stack.projs[bi], pn, flat, rows, 0.0f, false);
        HipSlice pl_bi = pl_all.subslice(bi * per_pl * sizeof(float), per_pl * sizeof(float));
        hipLaunchKernelGGL(hip_k::mosaic_atom_logits_f32, grid_1d(per_pl), dim3(256), 0, ctx.stream,
                           flat.ptr<float>(), pl_bi.ptr<float>(), b.subsets, Ha, b.Q, b.K, 0, Ha);
      }
    } else {
      ln_fwd(ctx, arena, e.stack.pn, pair, pn, rows);
      HipSlice flat = arena.alloc<float>(rows * nb * Ha);
      linear_fwd(ctx, arena, e.stack.proj, pn, flat, rows, 0.0f, false);
      for (int bi = 0; bi < nb; ++bi) {
        HipSlice pl_bi = pl_all.subslice(bi * per_pl * sizeof(float), per_pl * sizeof(float));
        hipLaunchKernelGGL(hip_k::mosaic_atom_logits_f32, grid_1d(per_pl), dim3(256), 0, ctx.stream,
                           flat.ptr<float>(), pl_bi.ptr<float>(), b.subsets, Ha, b.Q, b.K, bi, nb * Ha);
      }
    }
  }

  HipSlice act = arena.clone_f32(ctx, qCond, Rq * C);
  HipSlice nxt = arena.alloc<float>(Rq * C);
  for (int bi = 0; bi < nb; ++bi) {
    ArenaScope sc2(arena);
    const MAtomBlock& blk = e.stack.blocks[bi];
    const int HD = blk.H * blk.D;
    HipSlice act0 = act;
    if (blk.maskActPerBlock) {
      act0 = arena.clone_f32(ctx, act, Rq * C);
      h_row_mask(ctx, act0, qMask, Rq, C);
    }
    HipSlice xq = arena.alloc<float>(Rq * C);
    ada_ln_fwd(ctx, arena, blk.lnQ, act0, qCond, xq, Rq);
    HipSlice keys = arena.alloc<float>(Rk * C);
    h_gather(ctx, b.q2k, blk.chained ? xq : act0, keys, C);
    HipSlice xk = arena.alloc<float>(Rk * C);
    ada_ln_fwd(ctx, arena, blk.lnK, keys, kCond, xk, Rk);

    HipSlice q = arena.alloc<float>(Rq * HD);
    HipSlice k = arena.alloc<float>(Rk * HD);
    HipSlice v = arena.alloc<float>(Rk * HD);
    HipSlice g = arena.alloc<float>(Rq * HD);
    if (blk.kqNorm) {
      HipSlice qraw = arena.alloc<float>(Rq * HD);
      HipSlice kraw = arena.alloc<float>(Rk * HD);
      linear_fwd(ctx, arena, blk.q, xq, qraw, Rq, 0.0f, false);
      linear_fwd(ctx, arena, blk.k, xk, kraw, Rk, 0.0f, false);
      ln_fwd(ctx, arena, blk.qn, qraw, q, Rq);
      ln_fwd(ctx, arena, blk.kn, kraw, k, Rk);
    } else {
      linear_fwd(ctx, arena, blk.q, xq, q, Rq, 0.0f, false);
      linear_fwd(ctx, arena, blk.k, xk, k, Rk, 0.0f, false);
    }
    linear_fwd(ctx, arena, blk.v, xk, v, Rk, 0.0f, false);
    linear_fwd(ctx, arena, blk.gate, xq, g, Rq, 0.0f, false);
    h_sigmoid(ctx, g, Rq * HD);

    HipSlice o = arena.alloc<float>(Rq * HD);
    SdpaParams sp{};
    sp.B = static_cast<uint32_t>(b.subsets);
    sp.H = static_cast<uint32_t>(blk.H);
    sp.Q = static_cast<uint32_t>(b.Q);
    sp.K = static_cast<uint32_t>(b.K);
    sp.D = static_cast<uint32_t>(blk.D);
    sp.scale = 1.0f / std::sqrt(static_cast<float>(blk.D));
    sp.bias0_b_stride = static_cast<uint32_t>(blk.H * b.Q * b.K);
    sp.bias0_h_stride = static_cast<uint32_t>(b.Q * b.K);
    sp.has_bias0 = 1;
    sp.has_bias1 = 1;
    sp.has_key_mask = 0;
    HipSlice lse = arena.alloc<float>(static_cast<size_t>(sp.B) * sp.H * sp.Q);
    HipSlice pl_b = pl_all.subslice(bi * per_pl * sizeof(float), per_pl * sizeof(float));
    sdpa_fwd(ctx, sp, q, k, v, pl_b, mb, HipSlice{}, o, lse);

    HipSlice og = arena.alloc<float>(Rq * HD);
    h_mul(ctx, og, o, g, Rq * HD);
    HipSlice x1 = arena.clone_f32(ctx, act0, Rq * C);
    ada_zero_fwd(ctx, arena, blk.z1, og, qCond, x1, Rq);

    HipSlice xf = arena.alloc<float>(Rq * C);
    ada_ln_fwd(ctx, arena, blk.lnF, blk.noResidual ? act0 : x1, qCond, xf, Rq);
    HipSlice h = arena.alloc<float>(Rq * 2 * blk.I);
    linear_fwd(ctx, arena, blk.t1, xf, h, Rq, 0.0f, false);
    HipSlice up = blk.hasUp ? arena.alloc<float>(Rq * blk.I) : HipSlice{};
    if (blk.hasUp) linear_fwd(ctx, arena, blk.up, xf, up, Rq, 0.0f, false);
    HipSlice gg = arena.alloc<float>(Rq * blk.I);
    hipLaunchKernelGGL(hip_k::mosaic_swiglu_fwd_f32, grid_1d(Rq * blk.I), dim3(256), 0, ctx.stream,
                       h.ptr<float>(), blk.hasUp ? up.ptr<float>() : nullptr, gg.ptr<float>(),
                       Rq, blk.I, blk.hasUp ? 1 : 0);
    ctx.copy_d2d(nxt, x1, Rq * C * sizeof(float));
    ada_zero_fwd(ctx, arena, blk.z2, gg, qCond, nxt, Rq);
    std::swap(act, nxt);
  }

  h_row_mask(ctx, act, qMask, Rq, C);
  HipSlice proj = arena.alloc<float>(Rq * e.perToken);
  linear_fwd(ctx, arena, e.aggr, act, proj, Rq, 0.0f, false);
  hipLaunchKernelGGL(hip_k::mosaic_aggregate_f32, grid_1d(static_cast<size_t>(n) * e.perToken), dim3(256), 0, ctx.stream,
                     proj.ptr<float>(), b.q2t.idx.ptr<int>(), b.q2t.mask.ptr<float>(),
                     b.refMask.ptr<float>(), tokenAct.ptr<float>(), n, b.dense, e.perToken);
}

// ---- TrunkEmbedder & DistogramHead
struct MTrunkEmbedder {
  int C = 0, Cs = 0, Cm = 0, F = 0, msaWidth = 34, rel = 139;
  bool fromSingle = false, hasBond = false, hasBondType = false, pairedQuery = false;
  MLinear left, right, single, prevPair, prevSingle, msaFromTarget, relpos;
  MLayerNorm prevPairLn, prevSingleLn;
  MParam msaW, bondW, bondTypeTable, unspecified;
  HipSlice dnMsa;
};

struct MEmbedSave {
  HipSlice src, sInit, l, r, ppn, rel, psn, ft;
  LnSave lpp, lps;
};

struct MDistogramHead {
  MLinear half, hidden;
  MLayerNorm ln;
  bool mlp = false;
  int bins = 64, C = 0, Hd = 0;
  float scale = 1.0f;
};

inline void distogram_fwd(HipContext& ctx, ChunkedArena& arena, const MDistogramHead& d,
                          const HipSlice& pair, int n, const HipSlice& logits) {
  ArenaScope sc(arena);
  const size_t nn = static_cast<size_t>(n) * n;
  HipSlice h = arena.alloc<float>(nn * d.bins);
  if (d.mlp) {
    HipSlice xn = arena.alloc<float>(nn * d.C);
    HipSlice pre = arena.alloc<float>(nn * d.Hd);
    HipSlice a = arena.alloc<float>(nn * d.Hd);
    ln_fwd(ctx, arena, d.ln, pair, xn, nn);
    linear_fwd(ctx, arena, d.hidden, xn, pre, nn, 0.0f, false);
    h_gelu(ctx, a, pre, nn * d.Hd);
    linear_fwd(ctx, arena, d.half, a, h, nn, 0.0f, false);
  } else {
    linear_fwd(ctx, arena, d.half, pair, h, nn, 0.0f, false);
  }
  hipLaunchKernelGGL(hip_k::mosaic_sym_scale_f32, grid_1d(nn * d.bins), dim3(256), 0, ctx.stream,
                     h.ptr<float>(), logits.ptr<float>(), n, d.bins, d.scale);
}

inline void distogram_bwd(HipContext& ctx, ChunkedArena& arena, const MDistogramHead& d,
                          const HipSlice& pair, int n, const HipSlice& dlogits, const HipSlice& dpair) {
  ArenaScope sc(arena);
  const size_t nn = static_cast<size_t>(n) * n;
  HipSlice dh = arena.alloc<float>(nn * d.bins);
  hipLaunchKernelGGL(hip_k::mosaic_sym_scale_f32, grid_1d(nn * d.bins), dim3(256), 0, ctx.stream,
                     dlogits.ptr<float>(), dh.ptr<float>(), n, d.bins, d.scale);
  if (!d.mlp) {
    linear_bwd(ctx, d.half, dh, dpair, nn, true);
    return;
  }
  HipSlice xn = arena.alloc<float>(nn * d.C);
  HipSlice pre = arena.alloc<float>(nn * d.Hd);
  HipSlice a = arena.alloc<float>(nn * d.Hd);
  LnSave ls = ln_fwd(ctx, arena, d.ln, pair, xn, nn);
  linear_fwd(ctx, arena, d.hidden, xn, pre, nn, 0.0f, false);
  h_gelu(ctx, a, pre, nn * d.Hd);
  HipSlice da = arena.alloc<float>(nn * d.Hd);
  linear_bwd(ctx, d.half, dh, da, nn, false);
  h_gelu_bwd(ctx, da, pre, nn * d.Hd);
  HipSlice dxn = arena.alloc<float>(nn * d.C);
  linear_bwd(ctx, d.hidden, da, dxn, nn, false);
  ln_bwd(ctx, d.ln, ls, dxn, dpair, nn, true);
}

// ---- ConfidenceHead (Boltz-2 reembed + generic + split heads)
struct MConfidenceHead {
  int C = 0, Cs = 0, F = 0, bins = 39, dense = 24, NB = 64, PB = 50;
  bool preSym = false, singleNorm = false, hasDist = false, hasLogitsLn = false, hasPaeLn = false, hasPlddtLn = false;
  bool reembed = false, split = false, unmasked = false;
  int binMode = 0;
  MLinear leftTf, rightTf, pde, pae, plddt, pdeInter, paeInter;
  MParam distW, distF;
  MLayerNorm logitsLn, paeLn, plddtLn, inSingleLn;
  MLayerNorm sInLn, sLn, zLn;
  MLinear sInToS, relPos, prodIn1, prodIn2, prodOut;
  MParam bondW, bondType, unspecified;
  std::vector<MPairformer> blocks;
  MDialect d;
};

struct MConfSave {
  HipSlice bin, sq, sIn, p1, p2, l, r, clamped, sym, xn, pn, sn;
  std::vector<HipSlice> pairs, singles;
  LnSave lin_, lx, lp, ls, lsIn, lsS, lz;
  int n = 0;
};

struct MConfLogits {
  HipSlice pde, pae, plddt;
};

// ---- Helper: Complex state buffers (discrete HIP HBM2)
struct ComplexState {
  int Lb = 0, Lt = 0, L = 0, S = 1, dense = 24;
  std::string target_seq;
  std::vector<int> epitope;
  std::vector<int> pb_slot_host;
  std::vector<float> seq_mask_host;
  std::vector<float> pair_mask_host;

  std::vector<HipBuffer> owned_bufs;

  HipSlice d_aatype, d_profile, d_del_mean;
  HipSlice d_ri, d_ti, d_asym, d_ent, d_sym;
  HipSlice d_seq_mask, d_pair_mask;
  HipSlice d_msa_rows, d_msa_del, d_msa_mask;
  HipSlice d_is_dna, d_is_rna, d_is_ligand, d_is_mod;
  HipSlice d_bonds, d_orders;
  HipSlice d_beta_coords;
  HipSlice d_atom_feat;

  HipSlice d_x_binder, d_grad_x;
  HipSlice d_tf, d_z_emb, d_prev_pair, d_prev_single, d_logits, d_z_in;
  std::vector<HipSlice> d_pairs;
  std::vector<HipSlice> d_msas;
  std::vector<HipSlice> d_singles;

  bool tape_valid = false;
  uint64_t tape_id = 0;
  MEmbedSave em_save{};
  ChunkedArena::Mark tape_arena_mark{};

  template <typename T>
  HipSlice own(size_t count) {
    HipBuffer buf;
    size_t nb = std::max<size_t>(count, 1) * sizeof(T);
    buf.allocate(nb);
    HIP_CHECK(hipMemset(buf.d_ptr, 0, nb));
    HipSlice s{buf.d_ptr, nb};
    owned_bufs.push_back(std::move(buf));
    return s;
  }

  template <typename T>
  HipSlice own_copy(const std::vector<T>& v) {
    HipSlice s = own<T>(v.size());
    if (!v.empty()) HIP_CHECK(hipMemcpy(s.d_ptr, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
    return s;
  }

  void clear() {
    owned_bufs.clear();
    d_pairs.clear();
    d_msas.clear();
    d_singles.clear();
    epitope.clear();
    pb_slot_host.clear();
    seq_mask_host.clear();
    pair_mask_host.clear();
    d_aatype = d_profile = d_del_mean = HipSlice{};
    d_ri = d_ti = d_asym = d_ent = d_sym = HipSlice{};
    d_seq_mask = d_pair_mask = HipSlice{};
    d_msa_rows = d_msa_del = d_msa_mask = HipSlice{};
    d_is_dna = d_is_rna = d_is_ligand = d_is_mod = HipSlice{};
    d_bonds = d_orders = d_beta_coords = d_atom_feat = HipSlice{};
    d_x_binder = d_grad_x = d_tf = d_z_emb = d_prev_pair = d_prev_single = d_logits = d_z_in = HipSlice{};
    Lb = Lt = L = 0;
    S = 1;
    tape_valid = false;
  }
};

inline std::vector<float> make_default_beta_coords(int L, int Lb) {
  std::vector<float> coords(static_cast<size_t>(L) * 3, 0.0f);
  for (int i = 0; i < L; ++i) {
    const bool is_target = (i >= Lb);
    const int r = is_target ? (i - Lb) : i;
    const float angle = 0.5f * static_cast<float>(r);
    coords[static_cast<size_t>(i) * 3 + 0] = static_cast<float>(r) * 1.5f;
    coords[static_cast<size_t>(i) * 3 + 1] = (is_target ? 8.0f : 0.0f) + 2.3f * std::cos(angle);
    coords[static_cast<size_t>(i) * 3 + 2] = 2.3f * std::sin(angle);
  }
  return coords;
}

inline double rel_rms_f32(const float* a, const float* b, size_t len) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < len; ++i) {
    double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
    num += d * d;
    den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  if (!(den > 0.0)) return (num > 0.0) ? 1e30 : 0.0;
  return std::sqrt(num / den);
}

// Reference explicit matmul SDPA (used ONLY in verify() step 1 for independent cross-check!)
inline void sdpa_fwd_reference_cpu(const SdpaParams& sp,
                                   const float* Q, const float* K, const float* V,
                                   const float* bias0, const float* key_mask, float* O) {
  const uint32_t HD = sp.H * sp.D;
  std::vector<double> scores(sp.K);
  for (uint32_t b = 0; b < sp.B; ++b) {
    for (uint32_t h = 0; h < sp.H; ++h) {
      for (uint32_t q = 0; q < sp.Q; ++q) {
        const float* qp = Q + (static_cast<size_t>(b) * sp.Q + q) * HD + h * sp.D;
        double mx = -1e300;
        for (uint32_t k = 0; k < sp.K; ++k) {
          const float* kp = K + (static_cast<size_t>(b) * sp.K + k) * HD + h * sp.D;
          double dot = 0.0;
          for (uint32_t d = 0; d < sp.D; ++d) dot += static_cast<double>(qp[d]) * kp[d];
          double s = dot * static_cast<double>(sp.scale);
          if (sp.has_bias0 && bias0) {
            s += bias0[(static_cast<size_t>(b) * sp.bias0_b_stride) +
                       static_cast<size_t>(h) * sp.bias0_h_stride +
                       static_cast<size_t>(q) * sp.K + k];
          }
          if (sp.has_key_mask && key_mask && key_mask[static_cast<size_t>(b) * sp.key_mask_b_stride + k] == 0.0f) {
            s += -1e9;
          }
          scores[k] = s;
          if (s > mx) mx = s;
        }
        double denom = 0.0;
        for (uint32_t k = 0; k < sp.K; ++k) {
          scores[k] = std::exp(scores[k] - mx);
          denom += scores[k];
        }
        float* op = O + (static_cast<size_t>(b) * sp.Q + q) * HD + h * sp.D;
        for (uint32_t d = 0; d < sp.D; ++d) {
          double acc = 0.0;
          for (uint32_t k = 0; k < sp.K; ++k) {
            const float* vp = V + (static_cast<size_t>(b) * sp.K + k) * HD + h * sp.D;
            acc += scores[k] * static_cast<double>(vp[d]);
          }
          op[d] = static_cast<float>(acc / denom);
        }
      }
    }
  }
}

}  // namespace

// ============================================================================
// Public Host Utilities
// ============================================================================
std::vector<int> parse_epitope_spec(const std::string& spec, int target_len) {
  std::vector<int> out;
  if (spec.empty()) {
    out.resize(target_len);
    for (int i = 0; i < target_len; ++i) out[i] = i;
    return out;
  }
  std::set<int> idx;
  std::stringstream ss(spec);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    if (tok.empty()) continue;
    const size_t dash = tok.find('-');
    int lo = 0, hi = 0;
    if (dash == std::string::npos) {
      lo = hi = std::stoi(tok);
    } else {
      lo = std::stoi(tok.substr(0, dash));
      hi = std::stoi(tok.substr(dash + 1));
    }
    if (lo < 1 || hi < lo || hi > target_len) {
      throw std::invalid_argument("Epitope range out of bounds [1.." + std::to_string(target_len) + "]: " + tok);
    }
    for (int p = lo; p <= hi; ++p) idx.insert(p - 1);
  }
  return std::vector<int>(idx.begin(), idx.end());
}

void project_simplex_rows_host(float* x, int rows, int K) {
  for (int i = 0; i < rows; ++i) {
    losses::project_simplex_1d(x + static_cast<size_t>(i) * K, K);
  }
}

// ============================================================================
// MosaicEngine::Impl (AMD ROCm / HIP)
// ============================================================================
struct MosaicEngine::Impl {
  std::mutex mu;
  std::unique_ptr<HipContext> ctx;
  ChunkedArena arena;
  Af3HipBundle bundle;

  ModelInfo info{};
  bool fast_bf16 = true;
  bool deterministic = false;

  MTargetFeat tfm;
  MTrunkEmbedder te;
  MDistogramHead dh;
  MConfidenceHead ch;
  MDialect dl{};
  bool double_add = false;
  bool paired_query_always = false;
  bool paired_query_aligned = false;
  bool has_confidence = false;
  std::vector<MMsaBlock> msa_blocks;
  std::vector<MPairformer> pf_blocks;

  ComplexState cx;
  std::atomic<uint64_t> next_tape_id{1};

  void ensure_hip_init() {
    if (!ctx) {
      ctx = std::make_unique<HipContext>();
    }
  }

  ~Impl() {
    if (ctx) ctx->sync();
    cx.clear();
    arena.release_all();
    bundle.clear();
  }

  void load_bundle_locked(const std::string& bundle_dir, const std::string& family) {
    ensure_hip_init();
    if (info.loaded && info.bundle_dir == bundle_dir && info.family == family) {
      return;
    }

    ctx->sync();
    cx.clear();
    msa_blocks.clear();
    pf_blocks.clear();
    arena.release_all();

    bundle.load(bundle_dir, family, ctx->stream);

    for (const char* f : {"trunk.dialect.chaiTokenEmbedding", "trunk.dialect.structuralTokens",
                          "trunk.dialect.chaiAtomStack", "trunk.dialect.recycleFromInit"}) {
      if (bundle.flag(f)) {
        throw std::runtime_error(std::string("Unsupported dialect flag in vprot-mosaic: ") + f);
      }
    }

    size_t total_params = 0;
    auto has = [&](const std::string& k) { return bundle.has_tensor(k); };
    auto bind = [&](const std::string& nm, MParam& p, size_t len) {
      const BundleTensor& bt = bundle.at(nm);
      if (bt.length != len) {
        throw std::runtime_error(nm + ": length mismatch in bundle (" +
                                 std::to_string(bt.length) + " vs " + std::to_string(len) + ")");
      }
      p.w = bt.slice_f32;
      p.w_f16 = bt.slice_f16;
      p.n = len;
      total_params += len;
    };
    auto bind_ln = [&](const std::string& nm, MLayerNorm& l, int C, bool opt_offset = true) {
      l.C = C;
      bind(nm + "Scale", l.g, static_cast<size_t>(C));
      if (!opt_offset || has(nm + "Offset")) bind(nm + "Offset", l.b, static_cast<size_t>(C));
    };
    auto bind_lin = [&](const std::string& nm, MLinear& l, int K, int N,
                        bool trans = false, const std::string& bias_nm = "") {
      l.K = K;
      l.N = N;
      l.trans = trans;
      bind(nm, l.w, static_cast<size_t>(K) * N);
      l.hasBias = !bias_nm.empty() && has(bias_nm);
      if (l.hasBias) bind(bias_nm, l.b, static_cast<size_t>(N));
    };

    auto bind_pairformer = [&](MPairformer& b, const std::string& pre, int Cz, int Cs,
                               int Hp, int Dp, int Hs, int Ds, int pairFactor, int singleFactor,
                               bool gridBiases, bool hasSingle, bool hasGrid, bool parallel) {
      b.hasSingle = hasSingle;
      b.hasGrid = hasGrid;
      b.parallel = parallel;
      for (auto* t : {&b.triOut, &b.triIn}) {
        std::string n = pre + (t == &b.triOut ? ".triangleMultiplicationOutgoing" : ".triangleMultiplicationIncoming");
        t->C = Cz;
        t->I = Cz;
        t->outgoing = (t == &b.triOut);
        t->interleaved = true;
        bind_ln(n + ".leftNormInput", t->lnIn, Cz, false);
        bind_ln(n + ".centerNorm", t->lnCenter, Cz, false);
        bind_lin(n + ".projection", t->proj, Cz, 2 * Cz);
        bind_lin(n + ".gate", t->gate, Cz, 2 * Cz);
        bind_lin(n + ".outputProjection", t->out, Cz, Cz);
        bind_lin(n + ".gatingLinear", t->gating, Cz, Cz);
      }
      if (hasGrid) {
        for (auto* g : {&b.grid1, &b.grid2}) {
          std::string n = pre + (g == &b.grid1 ? ".pairAttention1" : ".pairAttention2");
          g->C = Cz;
          g->H = Hp;
          g->D = Dp;
          g->transpose = (g == &b.grid2);
          g->untransposedResidual = parallel && (g == &b.grid2);
          const int HD = Hp * Dp;
          bind_ln(n + ".actNorm", g->ln, Cz, false);
          bind_lin(n + ".pairBiasProjection", g->bias, Cz, Hp);
          bind_lin(n + ".qProjection", g->q, Cz, HD, true);
          bind_lin(n + ".kProjection", g->k, Cz, HD, true);
          bind_lin(n + ".vProjection", g->v, Cz, HD, false);
          bind_lin(n + ".gatingQuery", g->gate, Cz, HD, true, gridBiases ? (n + ".gatingQueryBias") : "");
          bind_lin(n + ".outputProjection", g->out, HD, Cz, false, gridBiases ? (n + ".outputProjectionBias") : "");
        }
      }
      b.pairTrans.C = Cz;
      b.pairTrans.F = Cz * pairFactor;
      bind_ln(pre + ".pairTransition.inputLayerNorm", b.pairTrans.ln, Cz, false);
      bind_lin(pre + ".pairTransition.transition1", b.pairTrans.t1, Cz, 2 * Cz * pairFactor);
      bind_lin(pre + ".pairTransition.transition2", b.pairTrans.t2, Cz * pairFactor, Cz);

      if (!hasSingle) return;
      MSingleAttn& a = b.single;
      a.C = Cs;
      a.Cz = Cz;
      a.H = Hs;
      a.D = Ds;
      a.gateConst = parallel ? 1.0f : 0.0f;
      const int HD = Hs * Ds;
      bind_ln(pre + ".singleAttention.layerNorm", a.ln, Cs, false);
      bind_lin(pre + ".singleAttention.qProjection", a.q, Cs, HD, false, pre + ".singleAttention.qBias");
      bind_lin(pre + ".singleAttention.kProjection", a.k, Cs, HD);
      bind_lin(pre + ".singleAttention.vProjection", a.v, Cs, HD);
      bind_lin(pre + ".singleAttention.gatingQuery", a.gate, Cs, HD);
      bind_lin(pre + ".singleAttention.outputProjection", a.out, HD, Cs);
      bind_ln(pre + ".singlePairLogitsNorm", a.pairLn, Cz, false);
      bind_lin(pre + ".singlePairLogitsProjection", a.pairProj, Cz, Hs);

      b.singleTrans.C = Cs;
      b.singleTrans.F = Cs * singleFactor;
      bind_ln(pre + ".singleTransition.inputLayerNorm", b.singleTrans.ln, Cs, false);
      bind_lin(pre + ".singleTransition.transition1", b.singleTrans.t1, Cs, 2 * Cs * singleFactor);
      bind_lin(pre + ".singleTransition.transition2", b.singleTrans.t2, Cs * singleFactor, Cs);
    };

    // 1. TargetFeat (AtomEncoder + Boltz-2 AtomSum)
    tfm = MTargetFeat{};
    {
      const std::string E = "targetFeat.encoder";
      const std::string R = "targetFeat.reference";
      MDiffEncoder& e = tfm.enc;
      e.C = static_cast<int>(bundle.req_meta(E + ".channels"));
      e.Cp = static_cast<int>(bundle.req_meta(E + ".pairChannels"));
      e.H = static_cast<int>(bundle.req_meta(E + ".heads"));
      e.D = static_cast<int>(bundle.req_meta(E + ".dimension"));
      e.perToken = static_cast<int>(bundle.req_meta(E + ".perTokenChannels"));
      e.rawCharge = bundle.flag("trunk.dialect.rawRefCharge");
      e.keysUidFromQueries = bundle.flag("trunk.dialect.keysUidFromQueriesLayout");
      e.maskPaddedKeys = bundle.flag("trunk.dialect.maskPaddedKeys");

      const int C = e.C, Cp = e.Cp;
      bind(R + ".embedRefPos", e.wPos, static_cast<size_t>(3) * C);
      bind(R + ".embedRefMask", e.wMask, static_cast<size_t>(C));
      bind(R + ".embedRefElement", e.wElem, static_cast<size_t>(128) * C);
      bind(R + ".embedRefCharge", e.wCharge, static_cast<size_t>(C));
      bind(R + ".embedRefAtomName", e.wName, static_cast<size_t>(256) * C);
      e.hasBias = has(R + ".embedAtomFeaturesBias");
      if (e.hasBias) bind(R + ".embedAtomFeaturesBias", e.bias, static_cast<size_t>(C));

      bind_lin(E + ".singleToPairCondRow", e.row, C, Cp);
      bind_lin(E + ".singleToPairCondCol", e.col, C, Cp);
      bind(E + ".embedPairOffsets", e.wOff, static_cast<size_t>(3) * Cp);
      bind(E + ".embedPairDistances", e.wDist, static_cast<size_t>(Cp));
      bind(E + ".embedPairOffsetsValid", e.wValid, static_cast<size_t>(Cp));
      bind_lin(E + ".pairMlp1", e.mlp1, Cp, Cp);
      bind_lin(E + ".pairMlp2", e.mlp2, Cp, Cp);
      bind_lin(E + ".pairMlp3", e.mlp3, Cp, Cp);
      bind_lin(E + ".projectAtomFeaturesForAggr", e.aggr, C, e.perToken);

      int nb = 0;
      while (has(E + ".blocks." + std::to_string(nb) + ".qProjection")) ++nb;
      const bool perBlock = bundle.flag(E + ".pairNormPerBlock");
      const bool upGate = has(E + ".blocks.0.ffwAToB");
      const bool kqNorm = has(E + ".blocks.0.queryLayerNormScale");
      const bool noTr2 = !has(E + ".blocks.0.Transition2");

      MAtomStack& st = e.stack;
      st.C = C;
      st.Cp = Cp;
      st.H = e.H;
      st.D = e.D;
      st.perBlock = perBlock;
      if (perBlock) {
        st.pns.assign(nb, MLayerNorm{});
        st.projs.assign(nb, MLinear{});
        for (int bi = 0; bi < nb; ++bi) {
          st.pns[bi].C = Cp;
          bind(E + ".pairInputLayerNormScales." + std::to_string(bi), st.pns[bi].g, Cp);
          bind_lin(E + ".pairLogitsProjections." + std::to_string(bi), st.projs[bi], Cp, st.H);
        }
      } else {
        st.pn.C = Cp;
        bind(E + ".pairInputLayerNormScale", st.pn.g, Cp);
        bind_lin(E + ".pairLogitsProjection", st.proj, Cp, nb * st.H);
      }

      const int HD = st.H * st.D, I = 2 * C;
      const std::string B0 = E + ".blocks.0";
      const bool keyMasked = bundle.flag(B0 + ".keyMaskedAtomAttention");
      const bool chained = bundle.flag(B0 + ".chainedAtomLayerNorm");
      const bool noResidual = bundle.flag(B0 + ".diffusionNoResidual");
      const bool maskActPerBlock = bundle.flag(B0 + ".maskAtomActPerBlock");

      auto bind_ada = [&](const std::string& pre, MAdaLn& a) {
        a.C = C;
        a.Cc = C;
        a.xNorm.C = C;
        a.cNorm.C = C;
        bind(pre + "SingleCondLayerNormScale", a.cNorm.g, C);
        bind_lin(pre + "SingleCondScaleWeights", a.scale, C, C, false, pre + "SingleCondScaleBias");
        bind_lin(pre + "SingleCondBias", a.shift, C, C);
      };

      st.blocks.assign(nb, MAtomBlock{});
      for (int bi = 0; bi < nb; ++bi) {
        MAtomBlock& k = st.blocks[bi];
        const std::string B = E + ".blocks." + std::to_string(bi);
        k.C = C;
        k.H = st.H;
        k.D = st.D;
        k.I = I;
        k.hasUp = upGate;
        k.kqNorm = kqNorm;
        k.keyMasked = keyMasked;
        k.chained = chained;
        k.noResidual = noResidual;
        k.maskActPerBlock = maskActPerBlock;
        bind_ada(B + ".q", k.lnQ);
        bind_ada(B + ".k", k.lnK);
        bind_ada(B + ".ffw", k.lnF);
        bind_lin(B + ".qProjection", k.q, C, HD, false, B + ".qBias");
        bind_lin(B + ".kProjection", k.k, C, HD);
        bind_lin(B + ".vProjection", k.v, C, HD);
        bind_lin(B + ".gatingQuery", k.gate, C, HD);
        if (kqNorm) {
          bind_ln(B + ".queryLayerNorm", k.qn, HD, false);
          bind_ln(B + ".keyLayerNorm", k.kn, HD, false);
        }
        if (noTr2) {
          k.z1.identity = true;
          k.z1.proj.N = C;
        } else {
          bind_lin(B + ".Transition2", k.z1.proj, HD, C);
        }
        bind_lin(B + ".AdaptiveZeroCondWeights", k.z1.gate, C, C, false, B + ".AdaptiveZeroCondBias");
        k.z1.mult = noTr2 ? 2.0f : 1.0f;
        bind_lin(B + ".ffwTransition1", k.t1, C, 2 * I);
        if (upGate) bind_lin(B + ".ffwAToB", k.up, C, I);
        bind_lin(B + ".ffwTransition2", k.z2.proj, I, C);
        bind_lin(B + ".ffwAdaptiveZeroCondWeights", k.z2.gate, C, C, false, B + ".ffwAdaptiveZeroCondBias");
      }

      tfm.atomOnly = bundle.flag("trunk.dialect.targetFeatAtomOnly");
      if (tfm.atomOnly) {
        const std::string S = E + ".targetFeatSum.";
        const int P = e.perToken;
        const int methods = static_cast<int>(bundle.at(S + "method").length / P);
        bind(S + "resType", tfm.sum.res, static_cast<size_t>(31) * P);
        bind(S + "msaProfile", tfm.sum.prof, static_cast<size_t>(32) * P);
        bind(S + "molType", tfm.sum.mol, static_cast<size_t>(4) * P);
        bind(S + "method", tfm.sum.method, static_cast<size_t>(methods) * P);
        bind(S + "modified", tfm.sum.mod, static_cast<size_t>(2) * P);
        tfm.sum.dn = has(S + "dnResType");
        if (tfm.sum.dn) {
          bind(S + "dnResType", tfm.sum.dnRes, P);
          bind(S + "dnMsaProfile", tfm.sum.dnProf, P);
        }
      }
    }

    // 2. TrunkEmbedder & DistogramHead
    const std::string TE = "trunk.embedder.";
    te = MTrunkEmbedder{};
    te.C = static_cast<int>(bundle.req_meta(TE + "pairChannels"));
    te.Cs = static_cast<int>(bundle.req_meta(TE + "singleChannels"));
    te.Cm = static_cast<int>(bundle.req_meta(TE + "msaChannels"));
    te.F = static_cast<int>(bundle.req_meta(TE + "targetFeatWidth"));
    te.fromSingle = bundle.flag("trunk.dialect.pairInitFromSingle");
    te.msaWidth = static_cast<int>(bundle.at(TE + "msaActivations").length / te.Cm);
    paired_query_always = bundle.flag("trunk.dialect.msaPairedQueryRow");
    paired_query_aligned = bundle.flag("trunk.dialect.msaPairedQueryRowAligned");

    const int src_dim = te.fromSingle ? te.Cs : te.F;
    bind_lin(TE + "singleActivations", te.single, te.F, te.Cs);
    bind_lin(TE + "leftSingle", te.left, src_dim, te.C);
    bind_lin(TE + "rightSingle", te.right, src_dim, te.C);
    bind_ln(TE + "prevEmbeddingNorm", te.prevPairLn, te.C);
    bind_lin(TE + "prevEmbedding", te.prevPair, te.C, te.C);
    bind_lin(TE + "positionActivations", te.relpos, te.rel, te.C);
    te.hasBond = has(TE + "bondEmbedding");
    if (te.hasBond) bind(TE + "bondEmbedding", te.bondW, te.C);
    te.hasBondType = has(TE + "tokenBondsTypeEmbed");
    if (te.hasBondType) {
      bind(TE + "tokenBondsTypeEmbed", te.bondTypeTable, static_cast<size_t>(7) * te.C);
      bind(TE + "contactEncodingUnspecified", te.unspecified, te.C);
    }
    bind_ln(TE + "prevSingleEmbeddingNorm", te.prevSingleLn, te.Cs);
    bind_lin(TE + "prevSingleEmbedding", te.prevSingle, te.Cs, te.Cs);
    bind_lin(TE + "extraMsaTargetFeat", te.msaFromTarget, te.F, te.Cm);
    bind(TE + "msaActivations", te.msaW, static_cast<size_t>(te.msaWidth) * te.Cm);
    if (has(TE + "boltz2DnMsa")) {
      te.dnMsa = bundle.at(TE + "boltz2DnMsa").slice_f32;
    }

    dh = MDistogramHead{};
    dh.C = te.C;
    dh.bins = static_cast<int>(bundle.req_meta("trunk.distogram.bins"));
    dh.scale = bundle.flag("trunk.dialect.mlpDistogram") ? 0.5f : 1.0f;
    dh.mlp = has("trunk.distogram.hidden");
    int d_in = dh.C;
    if (dh.mlp) {
      dh.Hd = static_cast<int>(bundle.at("trunk.distogram.hiddenBias").length);
      bind_ln("trunk.distogram.inputLayerNorm", dh.ln, dh.C, false);
      bind_lin("trunk.distogram.hidden", dh.hidden, dh.C, dh.Hd, false, "trunk.distogram.hiddenBias");
      d_in = dh.Hd;
    }
    bind_lin("trunk.distogram.halfLogits", dh.half, d_in, dh.bins, false, "trunk.distogram.halfLogitsBias");

    // 3. MSA Blocks
    dl = MDialect{bundle.flag("trunk.dialect.swapTransposedBias"),
                  bundle.flag("trunk.dialect.triangleMulDivideByLength")};
    double_add = bundle.flag("trunk.dialect.msaDoubleAddPair");
    int n_msa = 0;
    while (bundle.has("trunk.msaBlocks." + std::to_string(n_msa) + ".pairChannels")) ++n_msa;
    msa_blocks.resize(n_msa);
    for (int k = 0; k < n_msa; ++k) {
      const std::string pre = "trunk.msaBlocks." + std::to_string(k);
      MMsaBlock& b = msa_blocks[k];
      b.updateFirst = bundle.flag("trunk.dialect.msaUpdateBeforeOuterProduct");
      const int Cz = static_cast<int>(bundle.req_meta(pre + ".pairChannels"));
      const int Cm = static_cast<int>(bundle.req_meta(pre + ".msaChannels"));
      const int Hp = static_cast<int>(bundle.req_meta(pre + ".pairAttention1.heads"));
      const int Dp = static_cast<int>(bundle.req_meta(pre + ".pairAttention1.dimension"));
      const int Ha = static_cast<int>(bundle.req_meta(pre + ".msaAttention1.heads"));
      const int Da = static_cast<int>(bundle.req_meta(pre + ".msaAttention1.dimension"));
      const int O = static_cast<int>(bundle.req_meta(pre + ".outerProductMean.outerChannels"));
      const bool opmBiases = has(pre + ".outerProductMean.leftProjectionBias");
      const bool gridBiases = has(pre + ".pairAttention1.gatingQueryBias");

      const std::string O_ = pre + ".outerProductMean";
      b.opm.C = Cm;
      b.opm.O = O;
      b.opm.Cz = Cz;
      b.opm.biasAfterNorm = bundle.flag("trunk.dialect.opmBiasAfterNorm");
      bind_ln(O_ + ".layerNormInput", b.opm.ln, Cm, false);
      bind_lin(O_ + ".leftProjection", b.opm.left, Cm, O, false, opmBiases ? (O_ + ".leftProjectionBias") : "");
      bind_lin(O_ + ".rightProjection", b.opm.right, Cm, O, false, opmBiases ? (O_ + ".rightProjectionBias") : "");
      bind(O_ + ".outputW", b.opm.wo, static_cast<size_t>(O) * O * Cz);
      bind(O_ + ".outputB", b.opm.bo, Cz);

      const std::string A = pre + ".msaAttention1";
      b.att.Cm = Cm;
      b.att.Cz = Cz;
      b.att.H = Ha;
      b.att.D = Da;
      b.att.chaiMask = bundle.flag("trunk.dialect.chaiMsaFeatures");
      bind_ln(A + ".actNorm", b.att.ln, Cm, false);
      bind_ln(A + ".pairNorm", b.att.pn, Cz, false);
      bind_lin(A + ".pairLogits", b.att.logits, Cz, Ha);
      bind_lin(A + ".vProjection", b.att.v, Cm, Ha * Da);
      bind_lin(A + ".gatingQuery", b.att.gate, Cm, Ha * Da);
      bind_lin(A + ".outputProjection", b.att.out, Ha * Da, Cm);

      b.trans.C = Cm;
      b.trans.F = 4 * Cm;
      bind_ln(pre + ".msaTransition.inputLayerNorm", b.trans.ln, Cm, false);
      bind_lin(pre + ".msaTransition.transition1", b.trans.t1, Cm, 8 * Cm);
      bind_lin(pre + ".msaTransition.transition2", b.trans.t2, 4 * Cm, Cm);

      bind_pairformer(b.pairHalf, pre, Cz, 0, Hp, Dp, 0, 0, 4, 4, gridBiases, false, true, false);
    }

    // 4. Pairformer Blocks
    int n_pf = 0;
    while (bundle.has("trunk.pairformerBlocks." + std::to_string(n_pf) + ".singleChannels")) ++n_pf;
    pf_blocks.resize(n_pf);
    for (int k = 0; k < n_pf; ++k) {
      const std::string pre = "trunk.pairformerBlocks." + std::to_string(k);
      const int Cz = static_cast<int>(bundle.req_meta(pre + ".pairChannels"));
      const int Cs = static_cast<int>(bundle.req_meta(pre + ".singleChannels"));
      const bool grid = bundle.has(pre + ".pairAttention1.heads");
      const int Hp = grid ? static_cast<int>(bundle.req_meta(pre + ".pairAttention1.heads")) : 0;
      const int Dp = grid ? static_cast<int>(bundle.req_meta(pre + ".pairAttention1.dimension")) : 0;
      const int Hs = static_cast<int>(bundle.req_meta(pre + ".singleAttention.heads"));
      const int Ds = static_cast<int>(bundle.req_meta(pre + ".singleAttention.dimension"));
      const int pf_f = static_cast<int>(bundle.at(pre + ".pairTransition.transition1").length / (2 * static_cast<size_t>(Cz) * Cz));
      const int sf_f = static_cast<int>(bundle.at(pre + ".singleTransition.transition1").length / (2 * static_cast<size_t>(Cs) * Cs));
      bind_pairformer(pf_blocks[k], pre, Cz, Cs, Hp, Dp, Hs, Ds, pf_f, sf_f,
                      grid && has(pre + ".pairAttention1.gatingQueryBias"),
                      true, grid, bundle.flag("trunk.dialect.parallelPairformer"));
    }

    // 5. Optional ConfidenceHead
    has_confidence = bundle.has("confidence.pairChannels") && bundle.has("confidence.blocks.0.singleChannels");
    int n_conf = 0;
    if (has_confidence) {
      const std::string P = "confidence.";
      ch = MConfidenceHead{};
      ch.C = static_cast<int>(bundle.req_meta(P + "pairChannels"));
      ch.Cs = static_cast<int>(bundle.req_meta(P + "singleChannels"));
      ch.F = static_cast<int>(bundle.req_meta(P + "targetFeatWidth"));
      ch.reembed = bundle.flag("trunk.dialect.reembedConfidencePair");
      ch.binMode = bundle.flag("trunk.dialect.confidenceCaDgram") ? 1 : 0;
      ch.bins = ch.reembed ? 64 : static_cast<int>(bundle.at(P + "distogramFeatProject").length / ch.C);
      ch.dense = lf::DENSE;
      ch.preSym = bundle.flag("trunk.dialect.preSymmetrisedPde");
      ch.d = dl;
      while (bundle.has(P + "blocks." + std::to_string(n_conf) + ".singleChannels")) ++n_conf;
      const std::string B0 = P + "blocks.0";
      const bool has_grid = bundle.has(B0 + ".pairAttention1.heads");
      const int Hp = has_grid ? static_cast<int>(bundle.req_meta(B0 + ".pairAttention1.heads")) : 0;
      const int Dp = has_grid ? static_cast<int>(bundle.req_meta(B0 + ".pairAttention1.dimension")) : 0;
      const int Hs = static_cast<int>(bundle.req_meta(B0 + ".singleAttention.heads"));
      const int Ds = static_cast<int>(bundle.req_meta(B0 + ".singleAttention.dimension"));
      const int pf_f = static_cast<int>(bundle.at(B0 + ".pairTransition.transition1").length / (2 * static_cast<size_t>(ch.C) * ch.C));
      const int sf_f = static_cast<int>(bundle.at(B0 + ".singleTransition.transition1").length / (2 * static_cast<size_t>(ch.Cs) * ch.Cs));

      if (ch.reembed) {
        const std::string R = P + "reembed.";
        bind_ln(R + "sInputsNorm", ch.sInLn, ch.F);
        bind_ln(R + "sNorm", ch.sLn, ch.Cs);
        bind_ln(R + "zNorm", ch.zLn, ch.C);
        bind_lin(R + "sInputToS", ch.sInToS, ch.F, ch.Cs);
        bind_lin(R + "relPosProject", ch.relPos, 139, ch.C);
        bind_lin(R + "leftTargetFeatProject", ch.leftTf, ch.F, ch.C);
        bind_lin(R + "rightTargetFeatProject", ch.rightTf, ch.F, ch.C);
        bind_lin(R + "sToZProdIn1", ch.prodIn1, ch.F, ch.C);
        bind_lin(R + "sToZProdIn2", ch.prodIn2, ch.F, ch.C);
        bind_lin(R + "sToZProdOut", ch.prodOut, ch.C, ch.C);
        ch.bins = 64;
        bind(R + "distogramFeatProject", ch.distW, static_cast<size_t>(64) * ch.C);
        bind(R + "tokenBondsProject", ch.bondW, ch.C);
        bind(R + "tokenBondsTypeEmbed", ch.bondType, static_cast<size_t>(7) * ch.C);
        bind(R + "contactEncodingUnspecified", ch.unspecified, ch.C);
      } else {
        bind_lin(P + "leftTargetFeatProject", ch.leftTf, ch.F, ch.C);
        bind_lin(P + "rightTargetFeatProject", ch.rightTf, ch.F, ch.C);
        bind(P + "distogramFeatProject", ch.distW, static_cast<size_t>(ch.bins) * ch.C);
        ch.hasDist = has(P + "distanceFeatProject") && ch.binMode != 1;
        if (ch.hasDist) bind(P + "distanceFeatProject", ch.distF, ch.C);
        ch.singleNorm = has(P + "inputSingleNormScale");
        if (ch.singleNorm) bind_ln(P + "inputSingleNorm", ch.inSingleLn, ch.Cs);
      }

      ch.blocks.resize(n_conf);
      for (int k = 0; k < n_conf; ++k) {
        bind_pairformer(ch.blocks[k], P + "blocks." + std::to_string(k), ch.C, ch.Cs,
                        Hp, Dp, Hs, Ds, pf_f, sf_f,
                        has(B0 + ".pairAttention1.gatingQueryBias"),
                        true, has_grid, bundle.flag("trunk.dialect.parallelPairformer"));
      }
      ch.hasLogitsLn = has(P + "logitsLnScale");
      if (ch.hasLogitsLn) bind_ln(P + "logitsLn", ch.logitsLn, ch.C);
      bind_lin(P + "leftHalfDistanceLogits", ch.pde, ch.C, ch.NB);
      ch.hasPaeLn = has(P + "paeLogitsLnScale");
      if (ch.hasPaeLn) bind_ln(P + "paeLogitsLn", ch.paeLn, ch.C);
      bind_lin(P + "paeLogits", ch.pae, ch.C, ch.NB);
      ch.split = has(P + "interHalfDistanceLogits");
      if (ch.split) {
        bind_lin(P + "interHalfDistanceLogits", ch.pdeInter, ch.C, ch.NB);
        bind_lin(P + "paeInterLogits", ch.paeInter, ch.C, ch.NB);
      }
      ch.hasPlddtLn = has(P + "plddtLnScale");
      if (ch.hasPlddtLn) bind_ln(P + "plddtLn", ch.plddtLn, ch.Cs);
      bind_lin(P + "plddtLogits", ch.plddt, ch.Cs, ch.dense * ch.PB);
    }

    info.family = family;
    info.bundle_dir = bundle_dir;
    info.msa_blocks = n_msa;
    info.pairformer_blocks = n_pf;
    info.pair_dim = te.C;
    info.single_dim = te.Cs;
    info.msa_dim = te.Cm;
    info.target_feat_dim = te.F;
    info.distogram_bins = dh.bins;
    info.confidence_blocks = n_conf;
    info.has_confidence = has_confidence;
    info.atom_only = tfm.atomOnly;
    info.total_params = total_params;
    info.loaded = true;
  }

  void prepare_complex_locked(int binder_length,
                              const std::string& target_sequence,
                              const std::vector<int>& epitope_0based,
                              const std::string& explicit_binder_seq = "") {
    if (!info.loaded) throw std::runtime_error("MosaicEngine: load_bundle() must be called before prepare_complex()");
    if (binder_length <= 0 || target_sequence.empty()) {
      throw std::invalid_argument("binder_length and target_sequence must be non-empty");
    }

    ctx->sync();
    cx.clear();
    cx.Lb = binder_length;
    cx.Lt = static_cast<int>(target_sequence.size());
    cx.L = cx.Lb + cx.Lt;
    cx.target_seq = target_sequence;

    if (epitope_0based.empty()) {
      cx.epitope.resize(cx.Lt);
      for (int i = 0; i < cx.Lt; ++i) cx.epitope[i] = i;
    } else {
      cx.epitope = epitope_0based;
    }

    const lf::FamilyFlags& D = lf::familyFor(info.family);
    lf::FeaturiseOptions o{};
    o.symmetriseBonds = D.symmetriseBonds;
    o.centreRefConformers = D.centreRefConformers;
    o.rawLastConformer = D.rawLastConformer;
    o.declaredPolymerBonds = D.declaredPolymerBonds;
    o.ccdUnknownResidue = D.ccdUnknownResidue;
    o.declaredBondFeature = D.declaredBondFeature;
    o.chaiConformers = D.chaiConformers;
    o.protenixConformers = D.protenixConformers;
    o.boltz2ConformerSets = D.boltz2ConformerSets;
    o.intellifold2Conformers = D.intellifold2Conformers;
    o.ccdIdealConformers = D.ccdIdealConformers;
    o.declaredBondLeavingAtoms = D.declaredBondLeavingAtoms;
    o.keepLigandLeavingAtoms = D.keepLigandLeavingAtoms;
    o.dnaGapMsa = D.dnaGapMsa;
    o.modifiedLeavingAtEnds = D.modifiedLeavingAtEnds;
    o.modifiedNucleotideKeepsOp3 = D.modifiedNucleotideKeepsOp3;
    o.modifiedProteinLetter = D.modifiedProteinLetter;
    o.unresolvedLeavingAtoms = D.unresolvedLeavingAtoms;
    o.ligandMsaUnk = D.ligandMsaUnk;
    o.atomizeLigandBonded = D.atomizeLigandBonded;
    o.declaredBondCharge = D.declaredBondCharge;
    o.proteinOnlyMsa = D.proteinOnlyMsa;
    o.zeroDeletions = D.zeroDeletions;
    o.profileOverAllRows = D.profileOverAllRows;
    o.translateConformers = D.translateConformers;
    o.conformerSeed = 20260831.0;
    o.paddedAtomKeys = D.paddedAtomKeys;
    o.qblockAtomKeys = D.qblockAtomKeys;
    o.atomizedElementNames = D.atomizedElementNames;
    o.atomizedUnknownRestype = D.atomizedUnknownRestype;
    o.atomizedUnknownMsa = D.atomizedUnknownMsa;
    o.atomizedBackboneBonds = D.atomizedBackboneBonds;
    o.modifiedAsOneToken = D.modifiedAsOneToken;
    o.entityKey = D.entityKey;
    o.terminalAtoms = D.dropTerminalAtoms == 1 ? 1 : D.dropTerminalAtoms == 2 ? 2 : 0;
    o.queryOnce = (D.dedupeSelfMsa == 1);
    o.duplicateQueryRow = (D.dedupeSelfMsa == 0);
    o.nativeNonproteinMsa = D.nativeNonproteinMsa;

    const std::string binder_str = explicit_binder_seq.empty()
                                       ? std::string(static_cast<size_t>(binder_length), 'X')
                                       : explicit_binder_seq;
    const std::string complex_seq = binder_str + ":" + target_sequence;
    lf::Batch b = lf::featuriseProtein(complex_seq, o);

    const int n = b.tokens;
    const size_t nn = static_cast<size_t>(n) * n;
    cx.L = n;
    cx.dense = b.dense;
    cx.S = 1;

    cx.d_aatype = cx.own_copy(b.aatype);
    cx.d_profile = cx.own_copy(b.profile);
    cx.d_del_mean = cx.own_copy(b.deletionMean);
    cx.d_ri = cx.own_copy(b.residueIndex);
    cx.d_ti = cx.own_copy(b.tokenIndex);
    cx.d_asym = cx.own_copy(b.asymId);
    cx.d_ent = cx.own_copy(b.entityId);
    cx.d_sym = cx.own_copy(b.symId);
    cx.seq_mask_host = b.seqMask;
    cx.d_seq_mask = cx.own_copy(b.seqMask);

    std::vector<float> pm(nn, 1.0f);
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) pm[static_cast<size_t>(i) * n + j] = b.seqMask[i] * b.seqMask[j];
    }
    cx.pair_mask_host = pm;
    cx.d_pair_mask = cx.own_copy(pm);

    std::vector<int> msa_rows(n);
    std::vector<float> msa_del(n, 0.0f);
    std::vector<float> msa_mask(n, 1.0f);
    for (int i = 0; i < n; ++i) {
      msa_rows[i] = static_cast<int>(b.msa[i]);
      msa_del[i] = static_cast<float>(b.deletionMatrix[i]);
      msa_mask[i] = static_cast<float>(b.msaMask[i]);
    }
    cx.d_msa_rows = cx.own_copy(msa_rows);
    cx.d_msa_del = cx.own_copy(msa_del);
    cx.d_msa_mask = cx.own_copy(msa_mask);

    cx.d_is_dna = cx.own_copy(b.isDna);
    cx.d_is_rna = cx.own_copy(b.isRna);
    cx.d_is_ligand = cx.own_copy(b.isLigand);
    cx.d_is_mod = cx.own_copy(b.isModified);
    cx.d_bonds = b.bondMatrix.empty() ? HipSlice{} : cx.own_copy(b.bondMatrix);
    cx.d_orders = b.bondOrderMatrix.empty() ? HipSlice{} : cx.own_copy(b.bondOrderMatrix);

    cx.pb_slot_host.assign(n, 0);
    for (int t = 0; t < n; ++t) {
      if (b.tokenAtomsToPseudoBeta.mask[t] > 0.0f) {
        cx.pb_slot_host[t] = b.tokenAtomsToPseudoBeta.indices[t] - t * b.dense;
      }
    }
    cx.d_beta_coords = cx.own_copy(make_default_beta_coords(n, cx.Lb));

    // Precompute static AtomEncoder output [L, perToken] ONCE in FP32
    {
      std::vector<HipBuffer> tmp_bufs;
      auto tmp_copy = [&](const auto& vec) -> HipSlice {
        using T = typename std::decay_t<decltype(vec)>::value_type;
        HipBuffer buf;
        size_t nb = std::max<size_t>(vec.size(), 1) * sizeof(T);
        buf.allocate(nb);
        if (!vec.empty()) HIP_CHECK(hipMemcpy(buf.d_ptr, vec.data(), vec.size() * sizeof(T), hipMemcpyHostToDevice));
        else HIP_CHECK(hipMemset(buf.d_ptr, 0, nb));
        HipSlice s{buf.d_ptr, nb};
        tmp_bufs.push_back(std::move(buf));
        return s;
      };
      auto make_g = [&](const lf::Gather& src) {
        return MGather{tmp_copy(src.indices), tmp_copy(src.mask), src.count};
      };

      MAtomBatch ab{};
      ab.tokens = b.tokens;
      ab.dense = b.dense;
      ab.subsets = b.subsets;
      ab.Q = lf::QUERIES;
      ab.K = b.keys;
      ab.t2q = make_g(b.tokenAtomsToQueries);
      ab.q2k = make_g(b.queriesToKeys);
      ab.q2t = make_g(b.queriesToTokenAtoms);
      ab.refPos = tmp_copy(b.refPos);
      ab.refMask = tmp_copy(b.refMask);
      ab.refCharge = tmp_copy(b.refCharge);
      std::vector<float> uid_f(b.refSpaceUid.begin(), b.refSpaceUid.end());
      ab.uid = tmp_copy(uid_f);
      ab.refElement = tmp_copy(b.refElement);
      ab.nameChars = tmp_copy(b.refAtomNameChars);

      const int P = tfm.enc.perToken;
      cx.d_atom_feat = cx.own<float>(static_cast<size_t>(n) * P);

      arena.reset();
      enc_forward_static(*ctx, arena, tfm.enc, ab, cx.d_atom_feat);
      ctx->sync();
    }

    const int n_msa = static_cast<int>(msa_blocks.size());
    const int n_pf = static_cast<int>(pf_blocks.size());
    const int Cz = te.C, Cs = te.Cs, Cm = te.Cm;

    cx.d_x_binder = cx.own<float>(static_cast<size_t>(cx.Lb) * kNumAA);
    cx.d_grad_x = cx.own<float>(static_cast<size_t>(cx.Lb) * kNumAA);
    cx.d_tf = cx.own<float>(static_cast<size_t>(n) * te.F);
    cx.d_z_emb = cx.own<float>(nn * Cz);
    cx.d_prev_pair = cx.own<float>(nn * Cz);
    cx.d_prev_single = cx.own<float>(static_cast<size_t>(n) * Cs);
    cx.d_logits = cx.own<float>(nn * dh.bins);
    if (double_add) cx.d_z_in = cx.own<float>(nn * Cz);

    cx.d_pairs.resize(n_msa + n_pf + 1);
    for (int k = 0; k <= n_msa + n_pf; ++k) cx.d_pairs[k] = cx.own<float>(nn * Cz);
    cx.d_msas.resize(n_msa + 1);
    for (int k = 0; k <= n_msa; ++k) cx.d_msas[k] = cx.own<float>(static_cast<size_t>(cx.S) * n * Cm);
    cx.d_singles.resize(n_pf + 1);
    for (int k = 0; k <= n_pf; ++k) cx.d_singles[k] = cx.own<float>(static_cast<size_t>(n) * Cs);
  }

  MEmbedSave trunk_embed_fwd(const HipSlice& tf, const HipSlice& prevPair, const HipSlice& prevSingle,
                             const HipSlice& pair, const HipSlice& single, const HipSlice& msa) {
    const int n = cx.L;
    const size_t nn = static_cast<size_t>(n) * n;
    MEmbedSave s{};
    s.src = tf;
    if (te.fromSingle) {
      s.sInit = arena.alloc<float>(static_cast<size_t>(n) * te.Cs);
      linear_fwd(*ctx, arena, te.single, tf, s.sInit, n, 0.0f, false);
      s.src = s.sInit;
    }
    s.l = arena.alloc<float>(static_cast<size_t>(n) * te.C);
    s.r = arena.alloc<float>(static_cast<size_t>(n) * te.C);
    linear_fwd(*ctx, arena, te.left, s.src, s.l, n, 0.0f, false);
    linear_fwd(*ctx, arena, te.right, s.src, s.r, n, 0.0f, false);
    hipLaunchKernelGGL(hip_k::mosaic_outer_sum_bond_f32, grid_1d(nn * te.C), dim3(256), 0, ctx->stream,
                       s.l.ptr<float>(), s.r.ptr<float>(),
                       cx.d_bonds.valid() ? cx.d_bonds.ptr<float>() : nullptr,
                       te.bondW.w.valid() ? te.bondW.w.ptr<float>() : nullptr,
                       cx.d_orders.valid() ? cx.d_orders.ptr<float>() : nullptr,
                       te.bondTypeTable.w.valid() ? te.bondTypeTable.w.ptr<float>() : nullptr,
                       te.unspecified.w.valid() ? te.unspecified.w.ptr<float>() : nullptr,
                       pair.ptr<float>(), n, te.C,
                       (te.hasBond && cx.d_bonds.valid()) ? 1 : 0,
                       te.hasBondType ? 1 : 0,
                       cx.d_orders.valid() ? 1 : 0);

    s.ppn = arena.alloc<float>(nn * te.C);
    s.lpp = ln_fwd(*ctx, arena, te.prevPairLn, prevPair, s.ppn, nn);
    linear_fwd(*ctx, arena, te.prevPair, s.ppn, pair, nn, 1.0f, false);

    s.rel = arena.alloc<float>(nn * te.rel);
    hipLaunchKernelGGL(hip_k::mosaic_relpos_f32, grid_1d(nn * te.rel), dim3(256), 0, ctx->stream,
                       cx.d_ri.ptr<int>(), cx.d_ti.ptr<int>(), cx.d_asym.ptr<int>(),
                       cx.d_ent.ptr<int>(), cx.d_sym.ptr<int>(), s.rel.ptr<float>(), n);
    linear_fwd(*ctx, arena, te.relpos, s.rel, pair, nn, 1.0f, false);

    linear_fwd(*ctx, arena, te.single, tf, single, n, 0.0f, false);
    s.psn = arena.alloc<float>(static_cast<size_t>(n) * te.Cs);
    s.lps = ln_fwd(*ctx, arena, te.prevSingleLn, prevSingle, s.psn, n);
    linear_fwd(*ctx, arena, te.prevSingle, s.psn, single, n, 1.0f, false);

    s.ft = arena.alloc<float>(static_cast<size_t>(n) * te.Cm);
    linear_fwd(*ctx, arena, te.msaFromTarget, tf, s.ft, n, 0.0f, false);
    hipLaunchKernelGGL(hip_k::mosaic_msa_embed_f32, grid_1d(static_cast<size_t>(cx.S) * n * te.Cm), dim3(256), 0, ctx->stream,
                       cx.d_msa_rows.ptr<int>(), cx.d_msa_del.ptr<float>(),
                       te.msaW.w.ptr<float>(), s.ft.ptr<float>(),
                       te.dnMsa.valid() ? te.dnMsa.ptr<float>() : nullptr,
                       cx.d_is_dna.ptr<int>(), msa.ptr<float>(),
                       static_cast<size_t>(cx.S) * n, n, te.Cm, te.msaWidth,
                       te.pairedQuery ? 1 : 0, te.dnMsa.valid() ? 1 : 0);
    return s;
  }

  void trunk_embed_bwd(const MEmbedSave& s, const HipSlice& dpair, const HipSlice& dsingle,
                       const HipSlice& dmsa, const HipSlice& dtf) {
    (void)s;
    ArenaScope sc(arena);
    const int n = cx.L;
    HipSlice dtfl = arena.zeros<float>(*ctx, static_cast<size_t>(n) * te.F);

    if (dmsa.valid()) {
      HipSlice dft = arena.alloc<float>(static_cast<size_t>(n) * te.Cm);
      hipLaunchKernelGGL(hip_k::mosaic_msa_embed_bwd_f32, grid_1d(static_cast<size_t>(n) * te.Cm), dim3(256), 0, ctx->stream,
                         dmsa.ptr<float>(), dft.ptr<float>(), static_cast<size_t>(cx.S) * n, n, te.Cm);
      linear_bwd(*ctx, te.msaFromTarget, dft, dtfl, n, true);
    }
    HipSlice dsInit = te.fromSingle ? arena.zeros<float>(*ctx, static_cast<size_t>(n) * te.Cs) : HipSlice{};
    if (dsingle.valid()) {
      linear_bwd(*ctx, te.single, dsingle, dtfl, n, true);
    }
    if (dpair.valid()) {
      HipSlice dl = arena.alloc<float>(static_cast<size_t>(n) * te.C);
      HipSlice dr = arena.alloc<float>(static_cast<size_t>(n) * te.C);
      hipLaunchKernelGGL(hip_k::mosaic_outer_sum_bond_bwd_f32, grid_1d(static_cast<size_t>(n) * te.C), dim3(256), 0, ctx->stream,
                         dpair.ptr<float>(), dl.ptr<float>(), dr.ptr<float>(), n, te.C);
      HipSlice dsrc = te.fromSingle ? dsInit : dtfl;
      linear_bwd(*ctx, te.left, dl, dsrc, n, true);
      linear_bwd(*ctx, te.right, dr, dsrc, n, true);
    }
    if (te.fromSingle) {
      linear_bwd(*ctx, te.single, dsInit, dtfl, n, true);
    }
    if (dtf.valid()) h_add(*ctx, dtf, dtfl, static_cast<size_t>(n) * te.F);
  }

  MConfSave confidence_fwd(const HipSlice& trunkPair, const HipSlice& trunkSingle,
                           const HipSlice& tf, MConfLogits& o) {
    const int n = cx.L;
    const size_t nn = static_cast<size_t>(n) * n;
    MConfSave s{};
    s.n = n;
    s.bin = arena.alloc<int>(nn);
    s.sq = arena.alloc<float>(nn);
    hipLaunchKernelGGL(hip_k::mosaic_conf_bin_f32, grid_1d(nn), dim3(256), 0, ctx->stream,
                       cx.d_beta_coords.ptr<float>(), s.bin.ptr<int>(), s.sq.ptr<float>(),
                       n, ch.bins, 3.25f, 50.75f, ch.reembed ? 3 : ch.binMode);
    s.pairs.resize(ch.blocks.size() + 1);
    s.singles.resize(ch.blocks.size() + 1);

    if (ch.reembed) {
      s.sIn = arena.alloc<float>(static_cast<size_t>(n) * ch.F);
      s.lsIn = ln_fwd(*ctx, arena, ch.sInLn, tf, s.sIn, n);
      s.singles[0] = arena.alloc<float>(static_cast<size_t>(n) * ch.Cs);
      s.lsS = ln_fwd(*ctx, arena, ch.sLn, trunkSingle, s.singles[0], n);
      linear_fwd(*ctx, arena, ch.sInToS, s.sIn, s.singles[0], n, 1.0f, false);

      s.pairs[0] = arena.alloc<float>(nn * ch.C);
      s.lz = ln_fwd(*ctx, arena, ch.zLn, trunkPair, s.pairs[0], nn);
      {
        ArenaScope sc(arena);
        HipSlice oh = arena.alloc<float>(nn * 139);
        hipLaunchKernelGGL(hip_k::mosaic_relpos_f32, grid_1d(nn * 139), dim3(256), 0, ctx->stream,
                           cx.d_ri.ptr<int>(), cx.d_ti.ptr<int>(), cx.d_asym.ptr<int>(),
                           cx.d_ent.ptr<int>(), cx.d_sym.ptr<int>(), oh.ptr<float>(), n);
        linear_fwd(*ctx, arena, ch.relPos, oh, s.pairs[0], nn, 1.0f, false);
      }
      s.l = arena.alloc<float>(static_cast<size_t>(n) * ch.C);
      s.r = arena.alloc<float>(static_cast<size_t>(n) * ch.C);
      s.p1 = arena.alloc<float>(static_cast<size_t>(n) * ch.C);
      s.p2 = arena.alloc<float>(static_cast<size_t>(n) * ch.C);
      linear_fwd(*ctx, arena, ch.leftTf, s.sIn, s.l, n, 0.0f, false);
      linear_fwd(*ctx, arena, ch.rightTf, s.sIn, s.r, n, 0.0f, false);
      linear_fwd(*ctx, arena, ch.prodIn1, s.sIn, s.p1, n, 0.0f, false);
      linear_fwd(*ctx, arena, ch.prodIn2, s.sIn, s.p2, n, 0.0f, false);
      hipLaunchKernelGGL(hip_k::mosaic_conf_pair_init_f32, grid_1d(nn * ch.C), dim3(256), 0, ctx->stream,
                         s.pairs[0].ptr<float>(), s.l.ptr<float>(), s.r.ptr<float>(),
                         s.bin.ptr<int>(), s.sq.ptr<float>(), cx.d_pair_mask.ptr<float>(),
                         ch.distW.w.ptr<float>(), static_cast<const float*>(nullptr),
                         n, ch.C, 1, 0);
      hipLaunchKernelGGL(hip_k::mosaic_reembed_terms_f32, grid_1d(nn * ch.C), dim3(256), 0, ctx->stream,
                         s.pairs[0].ptr<float>(),
                         cx.d_bonds.valid() ? cx.d_bonds.ptr<float>() : nullptr,
                         cx.d_orders.valid() ? cx.d_orders.ptr<float>() : nullptr,
                         ch.bondW.w.ptr<float>(), ch.bondType.w.ptr<float>(), ch.unspecified.w.ptr<float>(),
                         nn, ch.C, cx.d_bonds.valid() ? 1 : 0, cx.d_orders.valid() ? 1 : 0);
      {
        ArenaScope sc(arena);
        HipSlice prod = arena.alloc<float>(nn * ch.C);
        hipLaunchKernelGGL(hip_k::mosaic_outer_rows_f32, grid_1d(nn * ch.C), dim3(256), 0, ctx->stream,
                           s.p1.ptr<float>(), s.p2.ptr<float>(), prod.ptr<float>(), n, ch.C);
        linear_fwd(*ctx, arena, ch.prodOut, prod, s.pairs[0], nn, 1.0f, false);
      }
    } else {
      s.pairs[0] = arena.clone_f32(*ctx, trunkPair, nn * ch.C);
      s.l = arena.alloc<float>(static_cast<size_t>(n) * ch.C);
      s.r = arena.alloc<float>(static_cast<size_t>(n) * ch.C);
      linear_fwd(*ctx, arena, ch.leftTf, tf, s.l, n, 0.0f, false);
      linear_fwd(*ctx, arena, ch.rightTf, tf, s.r, n, 0.0f, false);
      hipLaunchKernelGGL(hip_k::mosaic_conf_pair_init_f32, grid_1d(nn * ch.C), dim3(256), 0, ctx->stream,
                         s.pairs[0].ptr<float>(), s.l.ptr<float>(), s.r.ptr<float>(),
                         s.bin.ptr<int>(), s.sq.ptr<float>(),
                         cx.d_pair_mask.valid() ? cx.d_pair_mask.ptr<float>() : nullptr,
                         ch.distW.w.ptr<float>(),
                         ch.hasDist ? ch.distF.w.ptr<float>() : nullptr,
                         n, ch.C, ch.unmasked ? 0 : 1, ch.hasDist ? 1 : 0);
      if (ch.singleNorm) {
        s.clamped = arena.alloc<float>(static_cast<size_t>(n) * ch.Cs);
        h_clamp(*ctx, trunkSingle, s.clamped, 512.0f, static_cast<size_t>(n) * ch.Cs);
        s.singles[0] = arena.alloc<float>(static_cast<size_t>(n) * ch.Cs);
        s.lin_ = ln_fwd(*ctx, arena, ch.inSingleLn, s.clamped, s.singles[0], n);
      } else {
        s.singles[0] = arena.clone_f32(*ctx, trunkSingle, static_cast<size_t>(n) * ch.Cs);
      }
    }

    for (size_t k = 0; k < ch.blocks.size(); ++k) {
      s.pairs[k + 1] = arena.alloc<float>(nn * ch.C);
      s.singles[k + 1] = arena.alloc<float>(static_cast<size_t>(n) * ch.Cs);
      ArenaScope sc(arena);
      pairformer_fwd(*ctx, arena, ch.blocks[k], ch.d, s.pairs[k], s.singles[k],
                     cx.d_pair_mask, cx.d_pair_mask, cx.d_seq_mask, s.pairs[k + 1], s.singles[k + 1], n, false);
    }

    const HipSlice z = s.pairs.back();
    const HipSlice sg = s.singles.back();
    HipSlice src = z;
    if (ch.preSym) {
      s.sym = arena.alloc<float>(nn * ch.C);
      hipLaunchKernelGGL(hip_k::mosaic_pair_sym_f32, grid_1d(nn * ch.C), dim3(256), 0, ctx->stream,
                         z.ptr<float>(), s.sym.ptr<float>(), n, ch.C);
      src = s.sym;
    }
    s.xn = src;
    if (ch.hasLogitsLn) {
      s.xn = arena.alloc<float>(nn * ch.C);
      s.lx = ln_fwd(*ctx, arena, ch.logitsLn, src, s.xn, nn);
    }
    o.pde = arena.alloc<float>(nn * ch.NB);
    HipSlice inter = ch.split ? arena.alloc<float>(nn * ch.NB) : HipSlice{};
    if (ch.preSym) {
      linear_fwd(*ctx, arena, ch.pde, s.xn, o.pde, nn, 0.0f, false);
      if (ch.split) {
        linear_fwd(*ctx, arena, ch.pdeInter, s.xn, inter, nn, 0.0f, false);
        hipLaunchKernelGGL(hip_k::mosaic_inter_merge_f32, grid_1d(nn * ch.NB), dim3(256), 0, ctx->stream,
                           o.pde.ptr<float>(), inter.ptr<float>(), cx.d_asym.ptr<int>(), n, ch.NB);
      }
    } else {
      HipSlice half = arena.alloc<float>(nn * ch.NB);
      linear_fwd(*ctx, arena, ch.pde, s.xn, half, nn, 0.0f, false);
      hipLaunchKernelGGL(hip_k::mosaic_pair_sym_f32, grid_1d(nn * ch.NB), dim3(256), 0, ctx->stream,
                         half.ptr<float>(), o.pde.ptr<float>(), n, ch.NB);
    }

    s.pn = z;
    if (ch.hasPaeLn) {
      s.pn = arena.alloc<float>(nn * ch.C);
      s.lp = ln_fwd(*ctx, arena, ch.paeLn, z, s.pn, nn);
    }
    o.pae = arena.alloc<float>(nn * ch.NB);
    linear_fwd(*ctx, arena, ch.pae, s.pn, o.pae, nn, 0.0f, false);
    if (ch.split) {
      linear_fwd(*ctx, arena, ch.paeInter, s.pn, inter, nn, 0.0f, false);
      hipLaunchKernelGGL(hip_k::mosaic_inter_merge_f32, grid_1d(nn * ch.NB), dim3(256), 0, ctx->stream,
                         o.pae.ptr<float>(), inter.ptr<float>(), cx.d_asym.ptr<int>(), n, ch.NB);
    }

    s.sn = sg;
    if (ch.hasPlddtLn) {
      s.sn = arena.alloc<float>(static_cast<size_t>(n) * ch.Cs);
      s.ls = ln_fwd(*ctx, arena, ch.plddtLn, sg, s.sn, n);
    }
    o.plddt = arena.alloc<float>(static_cast<size_t>(n) * ch.dense * ch.PB);
    linear_fwd(*ctx, arena, ch.plddt, s.sn, o.plddt, n, 0.0f, false);
    return s;
  }

  void confidence_bwd(const MConfSave& s, const HipSlice& trunkSingle,
                      const HipSlice& dpae, const HipSlice& dplddt,
                      const HipSlice& dtrunkPair, const HipSlice& dtrunkSingle, const HipSlice& dtf) {
    ArenaScope sc(arena);
    const int n = s.n;
    const size_t nn = static_cast<size_t>(n) * n;
    HipSlice dz = arena.zeros<float>(*ctx, nn * ch.C);
    HipSlice dsg = arena.zeros<float>(*ctx, static_cast<size_t>(n) * ch.Cs);

    if (dplddt.valid()) {
      HipSlice dsn = arena.alloc<float>(static_cast<size_t>(n) * ch.Cs);
      linear_bwd(*ctx, ch.plddt, dplddt, dsn, n, false);
      if (ch.hasPlddtLn) ln_bwd(*ctx, ch.plddtLn, s.ls, dsn, dsg, n, true);
      else h_add(*ctx, dsg, dsn, static_cast<size_t>(n) * ch.Cs);
    }
    if (dpae.valid()) {
      HipSlice dpn = arena.alloc<float>(nn * ch.C);
      if (!ch.split) {
        linear_bwd(*ctx, ch.pae, dpae, dpn, nn, false);
      } else {
        ArenaScope sc2(arena);
        HipSlice da = arena.alloc<float>(nn * ch.NB);
        HipSlice de = arena.alloc<float>(nn * ch.NB);
        hipLaunchKernelGGL(hip_k::mosaic_inter_split_f32, grid_1d(nn * ch.NB), dim3(256), 0, ctx->stream,
                           dpae.ptr<float>(), da.ptr<float>(), de.ptr<float>(), cx.d_asym.ptr<int>(), n, ch.NB);
        linear_bwd(*ctx, ch.pae, da, dpn, nn, false);
        linear_bwd(*ctx, ch.paeInter, de, dpn, nn, true);
      }
      if (ch.hasPaeLn) ln_bwd(*ctx, ch.paeLn, s.lp, dpn, dz, nn, true);
      else h_add(*ctx, dz, dpn, nn * ch.C);
    }

    for (size_t k = ch.blocks.size(); k-- > 0;) {
      ArenaScope sc2(arena);
      HipSlice po = arena.alloc<float>(nn * ch.C);
      HipSlice so = arena.alloc<float>(static_cast<size_t>(n) * ch.Cs);
      auto bs = pairformer_fwd(*ctx, arena, ch.blocks[k], ch.d, s.pairs[k], s.singles[k],
                               cx.d_pair_mask, cx.d_pair_mask, cx.d_seq_mask, po, so, n, false);
      pairformer_bwd(*ctx, arena, ch.blocks[k], ch.d, bs, cx.d_pair_mask, cx.d_pair_mask, cx.d_seq_mask,
                     dz, dsg, dz, dsg);
    }

    HipSlice dl = arena.alloc<float>(static_cast<size_t>(n) * ch.C);
    HipSlice dr = arena.alloc<float>(static_cast<size_t>(n) * ch.C);
    hipLaunchKernelGGL(hip_k::mosaic_conf_pair_init_bwd_lr_f32, grid_1d(static_cast<size_t>(n) * ch.C), dim3(256), 0, ctx->stream,
                       dz.ptr<float>(), dl.ptr<float>(), dr.ptr<float>(), n, ch.C);
    if (ch.reembed) {
      ArenaScope sc2(arena);
      HipSlice dprod = arena.alloc<float>(nn * ch.C);
      linear_bwd(*ctx, ch.prodOut, dz, dprod, nn, false);
      HipSlice dp1 = arena.alloc<float>(static_cast<size_t>(n) * ch.C);
      HipSlice dp2 = arena.alloc<float>(static_cast<size_t>(n) * ch.C);
      hipLaunchKernelGGL(hip_k::mosaic_outer_rows_bwd_f32, grid_1d(static_cast<size_t>(n) * ch.C), dim3(256), 0, ctx->stream,
                         dprod.ptr<float>(), s.p1.ptr<float>(), s.p2.ptr<float>(),
                         dp1.ptr<float>(), dp2.ptr<float>(), n, ch.C);
      HipSlice dsIn = arena.alloc<float>(static_cast<size_t>(n) * ch.F);
      linear_bwd(*ctx, ch.leftTf, dl, dsIn, n, false);
      linear_bwd(*ctx, ch.rightTf, dr, dsIn, n, true);
      linear_bwd(*ctx, ch.prodIn1, dp1, dsIn, n, true);
      linear_bwd(*ctx, ch.prodIn2, dp2, dsIn, n, true);
      linear_bwd(*ctx, ch.sInToS, dsg, dsIn, n, true);
      if (dtf.valid()) ln_bwd(*ctx, ch.sInLn, s.lsIn, dsIn, dtf, n, true);
      if (dtrunkSingle.valid()) ln_bwd(*ctx, ch.sLn, s.lsS, dsg, dtrunkSingle, n, true);
      if (dtrunkPair.valid()) ln_bwd(*ctx, ch.zLn, s.lz, dz, dtrunkPair, nn, true);
      return;
    }
    if (ch.singleNorm) {
      HipSlice dc = arena.alloc<float>(static_cast<size_t>(n) * ch.Cs);
      ln_bwd(*ctx, ch.inSingleLn, s.lin_, dsg, dc, n, false);
      h_clamp_bwd(*ctx, trunkSingle, dc, 512.0f, static_cast<size_t>(n) * ch.Cs);
      if (dtrunkSingle.valid()) h_add(*ctx, dtrunkSingle, dc, static_cast<size_t>(n) * ch.Cs);
    } else if (dtrunkSingle.valid()) {
      h_add(*ctx, dtrunkSingle, dsg, static_cast<size_t>(n) * ch.Cs);
    }
    if (dtrunkPair.valid()) h_add(*ctx, dtrunkPair, dz, nn * ch.C);
    if (dtf.valid()) {
      linear_bwd(*ctx, ch.leftTf, dl, dtf, n, true);
      linear_bwd(*ctx, ch.rightTf, dr, dtf, n, true);
    }
  }

  // Forward pass of trunk (recycles + 1 passes; keeps last pass block inputs & em_save)
  void run_trunk_forward_locked(const HipSlice& d_x_binder_in, int recycles, bool use_fast_f16) {
    const int n = cx.L;
    const size_t nn = static_cast<size_t>(n) * n;
    const int Cz = te.C, Cs = te.Cs, Cm = te.Cm;
    const int n_msa = static_cast<int>(msa_blocks.size());
    const int n_pf = static_cast<int>(pf_blocks.size());

    te.pairedQuery = paired_query_always || (paired_query_aligned && cx.S > 1);

    ctx->fill_zero(cx.d_prev_pair, nn * Cz * sizeof(float));
    ctx->fill_zero(cx.d_prev_single, static_cast<size_t>(n) * Cs * sizeof(float));

    const int total_passes = std::max(0, recycles) + 1;
    for (int pass = 0; pass < total_passes; ++pass) {
      arena.reset();

      if (tfm.atomOnly) {
        const int P = tfm.enc.perToken;
        hipLaunchKernelGGL(hip_k::mosaic_soft_atom_sum_f32, grid_1d(static_cast<size_t>(n) * P), dim3(256), 0, ctx->stream,
                           cx.d_atom_feat.ptr<float>(), cx.d_tf.ptr<float>(), d_x_binder_in.ptr<float>(),
                           cx.d_aatype.ptr<int>(), cx.d_profile.ptr<float>(), cx.d_del_mean.ptr<float>(),
                           cx.d_is_dna.ptr<int>(), cx.d_is_rna.ptr<int>(), cx.d_is_ligand.ptr<int>(), cx.d_is_mod.ptr<int>(),
                           tfm.sum.res.w.ptr<float>(), tfm.sum.prof.w.ptr<float>(), tfm.sum.mol.w.ptr<float>(),
                           tfm.sum.method.w.ptr<float>(), tfm.sum.mod.w.ptr<float>(),
                           tfm.sum.dn ? tfm.sum.dnRes.w.ptr<float>() : nullptr,
                           tfm.sum.dn ? tfm.sum.dnProf.w.ptr<float>() : nullptr,
                           n, cx.Lb, cx.S, P, 1, tfm.sum.dn ? 1 : 0, lf::MSA_GAP);
      } else {
        const int P = tfm.enc.perToken;
        hipLaunchKernelGGL(hip_k::mosaic_soft_target_feat_cat_f32,
                           grid_1d(static_cast<size_t>(n) * (63 + P)), dim3(256), 0, ctx->stream,
                           cx.d_atom_feat.ptr<float>(), cx.d_tf.ptr<float>(), d_x_binder_in.ptr<float>(),
                           cx.d_aatype.ptr<int>(), cx.d_profile.ptr<float>(), cx.d_del_mean.ptr<float>(),
                           n, cx.Lb, cx.S, P, lf::MSA_GAP);
      }

      cx.em_save = trunk_embed_fwd(cx.d_tf, cx.d_prev_pair, cx.d_prev_single,
                                   cx.d_z_emb, cx.d_singles[0], cx.d_msas[0]);

      hipLaunchKernelGGL(hip_k::mosaic_soft_msa_row0_patch_f32,
                         grid_1d(static_cast<size_t>(cx.Lb) * Cm), dim3(256), 0, ctx->stream,
                         cx.d_msas[0].ptr<float>(), d_x_binder_in.ptr<float>(),
                         cx.d_msa_rows.ptr<int>(), te.msaW.w.ptr<float>(), cx.Lb, Cm);

      ctx->copy_d2d(cx.d_pairs[0], cx.d_z_emb, nn * Cz * sizeof(float));
      if (double_add) ctx->copy_d2d(cx.d_z_in, cx.d_pairs[0], nn * Cz * sizeof(float));

      cx.tape_arena_mark = arena.mark();

      for (int k = 0; k < n_msa; ++k) {
        ArenaScope sc(arena);
        msa_fwd(*ctx, arena, msa_blocks[k], dl, cx.d_msas[k], cx.d_pairs[k],
                cx.d_msa_mask, cx.d_pair_mask, cx.d_pair_mask, cx.d_seq_mask,
                cx.d_msas[k + 1], cx.d_pairs[k + 1], cx.S, n, use_fast_f16);
      }
      if (double_add) h_add(*ctx, cx.d_pairs[n_msa], cx.d_z_in, nn * Cz);

      for (int k = 0; k < n_pf; ++k) {
        ArenaScope sc(arena);
        pairformer_fwd(*ctx, arena, pf_blocks[k], dl, cx.d_pairs[n_msa + k], cx.d_singles[k],
                       cx.d_pair_mask, cx.d_pair_mask, cx.d_seq_mask,
                       cx.d_pairs[n_msa + k + 1], cx.d_singles[k + 1], n, use_fast_f16);
      }

      if (pass + 1 < total_passes) {
        ctx->copy_d2d(cx.d_prev_pair, cx.d_pairs[n_msa + n_pf], nn * Cz * sizeof(float));
        ctx->copy_d2d(cx.d_prev_single, cx.d_singles[n_pf], static_cast<size_t>(n) * Cs * sizeof(float));
      } else {
        ArenaScope sc(arena);
        distogram_fwd(*ctx, arena, dh, cx.d_pairs[n_msa + n_pf], n, cx.d_logits);
      }
    }
    ctx->sync();
    cx.tape_valid = true;
    cx.tape_id = next_tape_id.fetch_add(1);
  }

  // Backward pass (strict IEEE FP32, zero atomics, block-wise rematerialization)
  void run_trunk_backward_locked(const HipSlice& d_ddgram,
                                 const HipSlice& d_dpair_ext,
                                 const HipSlice& d_dsingle_ext,
                                 const HipSlice& d_dtf_ext,
                                 const HipSlice& d_grad_x_out) {
    if (!cx.tape_valid) {
      throw std::runtime_error("MosaicEngine backward called without a valid forward tape");
    }
    arena.rewind(cx.tape_arena_mark);

    const int n = cx.L;
    const size_t nn = static_cast<size_t>(n) * n;
    const int Cz = te.C, Cs = te.Cs, Cm = te.Cm;
    const int n_msa = static_cast<int>(msa_blocks.size());
    const int n_pf = static_cast<int>(pf_blocks.size());

    HipSlice dp = arena.zeros<float>(*ctx, nn * Cz);
    HipSlice dsg = arena.zeros<float>(*ctx, static_cast<size_t>(n) * Cs);

    if (d_ddgram.valid()) distogram_bwd(*ctx, arena, dh, cx.d_pairs[n_msa + n_pf], n, d_ddgram, dp);
    if (d_dpair_ext.valid()) h_add(*ctx, dp, d_dpair_ext, nn * Cz);
    if (d_dsingle_ext.valid()) h_add(*ctx, dsg, d_dsingle_ext, static_cast<size_t>(n) * Cs);

    for (int k = n_pf; k-- > 0;) {
      ArenaScope sc(arena);
      HipSlice op = arena.alloc<float>(nn * Cz);
      HipSlice os = arena.alloc<float>(static_cast<size_t>(n) * Cs);
      auto save = pairformer_fwd(*ctx, arena, pf_blocks[k], dl, cx.d_pairs[n_msa + k], cx.d_singles[k],
                                 cx.d_pair_mask, cx.d_pair_mask, cx.d_seq_mask, op, os, n, false);
      HipSlice dpi = arena.zeros<float>(*ctx, nn * Cz);
      HipSlice dsi = arena.zeros<float>(*ctx, static_cast<size_t>(n) * Cs);
      pairformer_bwd(*ctx, arena, pf_blocks[k], dl, save,
                     cx.d_pair_mask, cx.d_pair_mask, cx.d_seq_mask, dp, dsg, dpi, dsi);
      ctx->copy_d2d(dp, dpi, nn * Cz * sizeof(float));
      ctx->copy_d2d(dsg, dsi, static_cast<size_t>(n) * Cs * sizeof(float));
    }

    HipSlice dz_in = double_add ? arena.clone_f32(*ctx, dp, nn * Cz) : HipSlice{};
    HipSlice dm = arena.zeros<float>(*ctx, static_cast<size_t>(cx.S) * n * Cm);

    for (int k = n_msa; k-- > 0;) {
      ArenaScope sc(arena);
      HipSlice om = arena.alloc<float>(static_cast<size_t>(cx.S) * n * Cm);
      HipSlice op = arena.alloc<float>(nn * Cz);
      auto save = msa_fwd(*ctx, arena, msa_blocks[k], dl, cx.d_msas[k], cx.d_pairs[k],
                          cx.d_msa_mask, cx.d_pair_mask, cx.d_pair_mask, cx.d_seq_mask,
                          om, op, cx.S, n, false);
      HipSlice dpi = arena.zeros<float>(*ctx, nn * Cz);
      HipSlice dmi = arena.zeros<float>(*ctx, static_cast<size_t>(cx.S) * n * Cm);
      msa_bwd(*ctx, arena, msa_blocks[k], dl, save,
              cx.d_msa_mask, cx.d_pair_mask, cx.d_pair_mask, cx.d_seq_mask, dm, dp, dmi, dpi);
      ctx->copy_d2d(dp, dpi, nn * Cz * sizeof(float));
      ctx->copy_d2d(dm, dmi, static_cast<size_t>(cx.S) * n * Cm * sizeof(float));
    }
    if (dz_in.valid()) h_add(*ctx, dp, dz_in, nn * Cz);

    HipSlice dtf = arena.zeros<float>(*ctx, static_cast<size_t>(n) * te.F);
    trunk_embed_bwd(cx.em_save, dp, dsg, dm, dtf);
    if (d_dtf_ext.valid()) h_add(*ctx, dtf, d_dtf_ext, static_cast<size_t>(n) * te.F);

    hipLaunchKernelGGL(hip_k::mosaic_soft_input_bwd_f32,
                       grid_1d(static_cast<size_t>(cx.Lb) * kNumAA), dim3(256), 0, ctx->stream,
                       dtf.ptr<float>(), dm.ptr<float>(),
                       tfm.atomOnly ? tfm.sum.res.w.ptr<float>() : nullptr,
                       tfm.atomOnly ? tfm.sum.prof.w.ptr<float>() : nullptr,
                       te.msaW.w.ptr<float>(), d_grad_x_out.ptr<float>(),
                       cx.Lb, te.F, Cm, cx.S, tfm.atomOnly ? 1 : 0, 1, 1);

    ctx->sync();
    arena.rewind(cx.tape_arena_mark);
  }

  // Independent reference forward pass starting from d_pairs[0], d_msas[0], d_singles[0]
  // using unfactored OPM + CPU explicit FP64-accumulated SDPA for verify() step 1 cross-check
  void run_reference_forward_for_verify(std::vector<float>& ref_pair_out,
                                        std::vector<float>& ref_single_out,
                                        std::vector<float>& ref_dgram_out) {
    const int n = cx.L;
    const size_t nn = static_cast<size_t>(n) * n;
    const int Cz = te.C, Cs = te.Cs, Cm = te.Cm;
    const int n_msa = static_cast<int>(msa_blocks.size());
    const int n_pf = static_cast<int>(pf_blocks.size());

    ArenaScope sc_all(arena);
    HipSlice pair = arena.clone_f32(*ctx, cx.d_pairs[0], nn * Cz);
    HipSlice msa = arena.clone_f32(*ctx, cx.d_msas[0], static_cast<size_t>(cx.S) * n * Cm);
    HipSlice single = arena.clone_f32(*ctx, cx.d_singles[0], static_cast<size_t>(n) * Cs);
    HipSlice z_in = double_add ? arena.clone_f32(*ctx, pair, nn * Cz) : HipSlice{};

    auto ref_grid = [&](const MGridAttn& g, const HipSlice& p_in, const HipSlice& p_out) {
      ArenaScope sc(arena);
      const int HD = g.H * g.D;
      HipSlice xn = arena.alloc<float>(nn * g.C);
      ln_fwd(*ctx, arena, g.ln, p_in, xn, nn);
      HipSlice nb = arena.alloc<float>(nn * g.H);
      {
        HipSlice raw = arena.alloc<float>(nn * g.H);
        linear_fwd(*ctx, arena, g.bias, xn, raw, nn, 0.0f, false);
        hipLaunchKernelGGL(hip_k::mosaic_grid_bias_f32, grid_1d(nn * g.H), dim3(256), 0, ctx->stream,
                           raw.ptr<float>(), nb.ptr<float>(), n, g.H,
                           (g.transpose && dl.swapTransposedBias) ? 1 : 0, 0);
      }
      HipSlice act = xn;
      if (g.transpose) { act = arena.alloc<float>(nn * g.C); h_swap01(*ctx, xn, act, n, n, g.C, false); }
      HipSlice q = arena.alloc<float>(nn * HD), k = arena.alloc<float>(nn * HD),
               v = arena.alloc<float>(nn * HD), gt = arena.alloc<float>(nn * HD);
      linear_fwd(*ctx, arena, g.q, act, q, nn, 0.0f, false);
      linear_fwd(*ctx, arena, g.k, act, k, nn, 0.0f, false);
      linear_fwd(*ctx, arena, g.v, act, v, nn, 0.0f, false);
      linear_fwd(*ctx, arena, g.gate, act, gt, nn, 0.0f, false);
      h_sigmoid(*ctx, gt, nn * HD);
      HipSlice o = arena.alloc<float>(nn * HD);
      std::vector<float> hq(nn * HD), hk(nn * HD), hv(nn * HD), hnb(nn * g.H), ho(nn * HD);
      ctx->copy_d2h(hq.data(), q, hq.size() * sizeof(float));
      ctx->copy_d2h(hk.data(), k, hk.size() * sizeof(float));
      ctx->copy_d2h(hv.data(), v, hv.size() * sizeof(float));
      ctx->copy_d2h(hnb.data(), nb, hnb.size() * sizeof(float));
      ctx->sync();
      sdpa_fwd_reference_cpu(make_grid_sdpa(g, n), hq.data(), hk.data(), hv.data(),
                             hnb.data(), cx.pair_mask_host.data(), ho.data());
      ctx->copy_h2d(o, ho.data(), ho.size() * sizeof(float));
      HipSlice og = arena.alloc<float>(nn * HD);
      h_mul(*ctx, og, o, gt, nn * HD);
      if (!g.transpose || g.untransposedResidual) {
        linear_fwd(*ctx, arena, g.out, og, p_out, nn, 0.0f, false);
        h_add(*ctx, p_out, p_in, nn * g.C);
      } else {
        HipSlice t = arena.alloc<float>(nn * g.C);
        linear_fwd(*ctx, arena, g.out, og, t, nn, 0.0f, false);
        ctx->copy_d2d(p_out, p_in, nn * g.C * sizeof(float));
        h_swap01(*ctx, t, p_out, n, n, g.C, true);
      }
    };

    auto ref_single = [&](const MSingleAttn& a, const HipSlice& s_in, const HipSlice& p_in, const HipSlice& s_out) {
      ArenaScope sc(arena);
      const int HD = a.H * a.D;
      HipSlice pn = arena.alloc<float>(nn * a.Cz);
      ln_fwd(*ctx, arena, a.pairLn, p_in, pn, nn);
      HipSlice pl = arena.alloc<float>(nn * a.H);
      {
        HipSlice raw = arena.alloc<float>(nn * a.H);
        linear_fwd(*ctx, arena, a.pairProj, pn, raw, nn, 0.0f, false);
        hipLaunchKernelGGL(hip_k::mosaic_grid_bias_f32, grid_1d(nn * a.H), dim3(256), 0, ctx->stream,
                           raw.ptr<float>(), pl.ptr<float>(), n, a.H, 0, 0);
      }
      HipSlice xn = arena.alloc<float>(static_cast<size_t>(n) * a.C);
      ln_fwd(*ctx, arena, a.ln, s_in, xn, n);
      HipSlice q = arena.alloc<float>(static_cast<size_t>(n) * HD),
               k = arena.alloc<float>(static_cast<size_t>(n) * HD),
               v = arena.alloc<float>(static_cast<size_t>(n) * HD),
               gt = arena.alloc<float>(static_cast<size_t>(n) * HD);
      linear_fwd(*ctx, arena, a.q, xn, q, n, 0.0f, false);
      linear_fwd(*ctx, arena, a.k, xn, k, n, 0.0f, false);
      linear_fwd(*ctx, arena, a.v, xn, v, n, 0.0f, false);
      linear_fwd(*ctx, arena, a.gate, xn, gt, n, 0.0f, false);
      if (a.gateConst != 0.0f) h_add_const(*ctx, gt, a.gateConst, static_cast<size_t>(n) * HD);
      h_sigmoid(*ctx, gt, static_cast<size_t>(n) * HD);
      HipSlice o = arena.alloc<float>(static_cast<size_t>(n) * HD);
      std::vector<float> hq(static_cast<size_t>(n) * HD), hk(static_cast<size_t>(n) * HD),
                         hv(static_cast<size_t>(n) * HD), hpl(nn * a.H), ho(static_cast<size_t>(n) * HD);
      ctx->copy_d2h(hq.data(), q, hq.size() * sizeof(float));
      ctx->copy_d2h(hk.data(), k, hk.size() * sizeof(float));
      ctx->copy_d2h(hv.data(), v, hv.size() * sizeof(float));
      ctx->copy_d2h(hpl.data(), pl, hpl.size() * sizeof(float));
      ctx->sync();
      sdpa_fwd_reference_cpu(make_single_sdpa(a, n), hq.data(), hk.data(), hv.data(),
                             hpl.data(), cx.seq_mask_host.data(), ho.data());
      ctx->copy_h2d(o, ho.data(), ho.size() * sizeof(float));
      HipSlice og = arena.alloc<float>(static_cast<size_t>(n) * HD);
      h_mul(*ctx, og, o, gt, static_cast<size_t>(n) * HD);
      ctx->copy_d2d(s_out, s_in, static_cast<size_t>(n) * a.C * sizeof(float));
      linear_fwd(*ctx, arena, a.out, og, s_out, n, 1.0f, false);
    };

    auto ref_pf = [&](MPairformer& b, const HipSlice& p_buf, const HipSlice& s_buf) {
      ArenaScope sc(arena);
      b.triOut.divideByLength = b.triIn.divideByLength = dl.divideByLength;
      HipSlice p1 = arena.alloc<float>(nn * Cz);
      trimul_fwd(*ctx, arena, b.triOut, p_buf, cx.d_pair_mask, p1, n, &p_buf, false);
      HipSlice p2 = arena.alloc<float>(nn * Cz);
      trimul_fwd(*ctx, arena, b.triIn, p1, cx.d_pair_mask, p2, n, &p1, false);
      HipSlice p4 = p2;
      if (b.hasGrid) {
        HipSlice p3 = arena.alloc<float>(nn * Cz);
        ref_grid(b.grid1, p2, p3);
        p4 = arena.alloc<float>(nn * Cz);
        ref_grid(b.grid2, p3, p4);
      }
      ctx->copy_d2d(p_buf, p4, nn * Cz * sizeof(float));
      gt_fwd(*ctx, arena, b.pairTrans, p4, p_buf, nn, 1.0f, false);
      if (b.hasSingle) {
        HipSlice s1 = arena.alloc<float>(static_cast<size_t>(n) * Cs);
        ref_single(b.single, s_buf, p_buf, s1);
        ctx->copy_d2d(s_buf, s1, static_cast<size_t>(n) * Cs * sizeof(float));
        gt_fwd(*ctx, arena, b.singleTrans, s1, s_buf, n, 1.0f, false);
      }
    };

    for (int k = 0; k < n_msa; ++k) {
      ArenaScope sc(arena);
      MMsaBlock& b = msa_blocks[k];
      HipSlice p = arena.clone_f32(*ctx, pair, nn * Cz);
      if (!b.updateFirst) opm_fwd(*ctx, arena, b.opm, msa, cx.d_msa_mask, p, cx.S, n, false, /*allow_factored=*/false);
      HipSlice msaA = arena.clone_f32(*ctx, msa, static_cast<size_t>(cx.S) * n * Cm);
      pwa_fwd(*ctx, arena, b.att, msa, cx.d_msa_mask, cx.d_seq_mask, b.updateFirst ? pair : p, msaA, cx.S, n, false);
      ctx->copy_d2d(msa, msaA, static_cast<size_t>(cx.S) * n * Cm * sizeof(float));
      gt_fwd(*ctx, arena, b.trans, msaA, msa, static_cast<size_t>(cx.S) * n, 1.0f, false);
      if (b.updateFirst) opm_fwd(*ctx, arena, b.opm, msa, cx.d_msa_mask, p, cx.S, n, false, /*allow_factored=*/false);
      ref_pf(b.pairHalf, p, HipSlice{});
      ctx->copy_d2d(pair, p, nn * Cz * sizeof(float));
    }
    if (double_add) h_add(*ctx, pair, z_in, nn * Cz);
    for (int k = 0; k < n_pf; ++k) {
      ref_pf(pf_blocks[k], pair, single);
    }
    HipSlice ref_logits = arena.alloc<float>(nn * dh.bins);
    distogram_fwd(*ctx, arena, dh, pair, n, ref_logits);

    ref_pair_out.resize(nn * Cz);
    ref_single_out.resize(static_cast<size_t>(n) * Cs);
    ref_dgram_out.resize(nn * dh.bins);
    ctx->copy_d2h(ref_pair_out.data(), pair, ref_pair_out.size() * sizeof(float));
    ctx->copy_d2h(ref_single_out.data(), single, ref_single_out.size() * sizeof(float));
    ctx->copy_d2h(ref_dgram_out.data(), ref_logits, ref_dgram_out.size() * sizeof(float));
    ctx->sync();
  }

  StepMetrics eval_loss_and_grad_locked(const float* h_x_binder,
                                        int recycles,
                                        const LossConfig& loss_cfg,
                                        float* h_grad_binder,
                                        float* out_distogram_host) {
    if (cx.L == 0) throw std::runtime_error("prepare_complex() must be called before eval_loss_and_grad()");
    const size_t n_x = static_cast<size_t>(cx.Lb) * kNumAA;
    ctx->copy_h2d(cx.d_x_binder, h_x_binder, n_x * sizeof(float));

    const auto t0 = std::chrono::steady_clock::now();

    run_trunk_forward_locked(cx.d_x_binder, recycles, fast_bf16);

    const int n = cx.L;
    const size_t nn = static_cast<size_t>(n) * n;
    const int n_msa = static_cast<int>(msa_blocks.size());
    const int n_pf = static_cast<int>(pf_blocks.size());

    const bool run_conf = loss_cfg.needs_confidence() && has_confidence;
    MConfLogits conf_out{};
    MConfSave conf_save{};
    ChunkedArena::Mark before_loss = arena.mark();

    if (run_conf) {
      conf_save = confidence_fwd(cx.d_pairs[n_msa + n_pf], cx.d_singles[n_pf], cx.d_tf, conf_out);
      ctx->sync();
    }

    const auto t1 = std::chrono::steady_clock::now();

    std::vector<float> h_logits(nn * dh.bins);
    ctx->copy_d2h(h_logits.data(), cx.d_logits, h_logits.size() * sizeof(float));
    std::vector<float> h_plddt, h_pae;
    if (run_conf) {
      h_plddt.resize(static_cast<size_t>(n) * ch.dense * losses::kPlddtBins);
      h_pae.resize(nn * losses::kPaeBins);
      ctx->copy_d2h(h_plddt.data(), conf_out.plddt, h_plddt.size() * sizeof(float));
      ctx->copy_d2h(h_pae.data(), conf_out.pae, h_pae.size() * sizeof(float));
    }
    ctx->sync();

    if (out_distogram_host) {
      std::memcpy(out_distogram_host, h_logits.data(), h_logits.size() * sizeof(float));
    }

    std::vector<float> h_ddgram(nn * dh.bins, 0.0f);
    std::vector<float> h_dplddt(run_conf ? (static_cast<size_t>(n) * ch.dense * losses::kPlddtBins) : 0, 0.0f);
    std::vector<float> h_dpae(run_conf ? (nn * losses::kPaeBins) : 0, 0.0f);

    StepMetrics met = losses::compute_losses_and_grads_cpu(
        h_logits.data(),
        run_conf ? h_plddt.data() : nullptr,
        run_conf ? h_pae.data() : nullptr,
        cx.pb_slot_host.data(),
        cx.epitope.data(),
        n, cx.Lb, static_cast<int>(cx.epitope.size()),
        run_conf ? ch.dense : cx.dense,
        loss_cfg,
        h_ddgram.data(),
        run_conf ? h_dplddt.data() : nullptr,
        run_conf ? h_dpae.data() : nullptr);

    if (h_grad_binder != nullptr) {
      HipSlice d_ddgram = arena.alloc<float>(nn * dh.bins);
      ctx->copy_h2d(d_ddgram, h_ddgram.data(), h_ddgram.size() * sizeof(float));

      HipSlice d_dpair_conf, d_dsingle_conf, d_dtf_conf;
      if (run_conf) {
        HipSlice d_dplddt = arena.alloc<float>(h_dplddt.size());
        HipSlice d_dpae = arena.alloc<float>(h_dpae.size());
        ctx->copy_h2d(d_dplddt, h_dplddt.data(), h_dplddt.size() * sizeof(float));
        ctx->copy_h2d(d_dpae, h_dpae.data(), h_dpae.size() * sizeof(float));
        d_dpair_conf = arena.zeros<float>(*ctx, nn * te.C);
        d_dsingle_conf = arena.zeros<float>(*ctx, static_cast<size_t>(n) * te.Cs);
        d_dtf_conf = arena.zeros<float>(*ctx, static_cast<size_t>(n) * te.F);
        confidence_bwd(conf_save, cx.d_singles[n_pf], d_dpae, d_dplddt, d_dpair_conf, d_dsingle_conf, d_dtf_conf);
      }

      const ChunkedArena::Mark saved_tape_mark = cx.tape_arena_mark;
      cx.tape_arena_mark = arena.mark();
      run_trunk_backward_locked(d_ddgram, d_dpair_conf, d_dsingle_conf, d_dtf_conf, cx.d_grad_x);
      cx.tape_arena_mark = saved_tape_mark;

      ctx->copy_d2h(h_grad_binder, cx.d_grad_x, n_x * sizeof(float));
      ctx->sync();
    }
    arena.rewind(before_loss);

    const auto t2 = std::chrono::steady_clock::now();
    met.fwd_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    met.bwd_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    if (h_grad_binder) {
      double gn2 = 0.0;
      for (size_t i = 0; i < n_x; ++i) gn2 += static_cast<double>(h_grad_binder[i]) * h_grad_binder[i];
      met.grad_norm = static_cast<float>(std::sqrt(gn2));
    }
    return met;
  }
};

// ============================================================================
// MosaicEngine Public Methods
// ============================================================================
MosaicEngine::MosaicEngine() : impl_(new Impl()) {}
MosaicEngine::~MosaicEngine() { delete impl_; }

void MosaicEngine::load_bundle(const std::string& bundle_dir, const std::string& family) {
  std::lock_guard<std::mutex> lock(impl_->mu);
  impl_->load_bundle_locked(bundle_dir, family);
}

ModelInfo MosaicEngine::info() const {
  std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->info;
}

void MosaicEngine::set_precision(bool fast_bf16) {
  std::lock_guard<std::mutex> lock(impl_->mu);
  impl_->fast_bf16 = fast_bf16;
}

bool MosaicEngine::fast_bf16() const {
  std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->fast_bf16;
}

void MosaicEngine::set_deterministic(bool det) {
  std::lock_guard<std::mutex> lock(impl_->mu);
  impl_->deterministic = det;
}

bool MosaicEngine::deterministic() const {
  std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->deterministic;
}

void MosaicEngine::prepare_complex(int binder_length,
                                   const std::string& target_sequence,
                                   const std::vector<int>& epitope_0based) {
  std::lock_guard<std::mutex> lock(impl_->mu);
  impl_->prepare_complex_locked(binder_length, target_sequence, epitope_0based);
}

StepMetrics MosaicEngine::eval_loss_and_grad(const float* h_x_binder,
                                             int recycles,
                                             const LossConfig& loss_cfg,
                                             float* h_grad_binder,
                                             float* out_distogram_host) {
  std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->eval_loss_and_grad_locked(h_x_binder, recycles, loss_cfg, h_grad_binder, out_distogram_host);
}

DesignResult MosaicEngine::design(const DesignConfig& cfg) {
  std::lock_guard<std::mutex> lock(impl_->mu);
  const auto t0 = std::chrono::steady_clock::now();

  impl_->prepare_complex_locked(cfg.binder_length, cfg.target_sequence, cfg.epitope_0based);

  std::vector<float> x, x_prev, grad(static_cast<size_t>(cfg.binder_length) * kNumAA, 0.0f);
  losses::init_gumbel_simplex(x, cfg.binder_length, cfg.seed, cfg.x0_gumbel_scale);
  x_prev = x;

  std::vector<float> best_x = x;
  float best_loss = 1e30f;
  StepMetrics best_met{};
  StepMetrics last_met{};
  int total_steps = 0;

  auto run_stage = [&](const char* name, int n_steps, float stepsize, float scale, float momentum) {
    for (int s = 0; s < n_steps; ++s) {
      StepMetrics m = impl_->eval_loss_and_grad_locked(x.data(), cfg.recycles, cfg.loss, grad.data(), nullptr);
      last_met = m;
      if (m.total_loss < best_loss) {
        best_loss = m.total_loss;
        best_met = m;
        best_x = x;
      }
      if (cfg.verbose) {
        std::fprintf(stderr, "[vprot-mosaic %s %3d/%3d] loss=%.4f bt=%.4f within=%.4f proxy=%.3f fwd=%.1fms bwd=%.1fms\n",
                     name, s + 1, n_steps, m.total_loss, m.bt_contact, m.within_contact,
                     m.distogram_iptm_proxy, m.fwd_ms, m.bwd_ms);
      }
      losses::simplex_apgm_step(x, x_prev, grad, cfg.binder_length, stepsize, scale, momentum);
      ++total_steps;
    }
  };

  if (cfg.steps1 > 0) run_stage("stage1", cfg.steps1, cfg.stepsize1, cfg.scale1, cfg.momentum1);
  if (cfg.steps2 > 0) {
    x = best_x;
    x_prev = best_x;
    run_stage("stage2", cfg.steps2, cfg.stepsize2, cfg.scale2, cfg.momentum2);
  }
  if (total_steps == 0) {
    best_met = last_met = impl_->eval_loss_and_grad_locked(x.data(), cfg.recycles, cfg.loss, grad.data(), nullptr);
    best_loss = best_met.total_loss;
    best_x = x;
  }

  const auto t1 = std::chrono::steady_clock::now();
  DesignResult res{};
  res.binder_sequence = losses::argmax_sequence(best_x, cfg.binder_length);
  res.target_sequence = cfg.target_sequence;
  res.best_loss = best_loss;
  res.final_loss = last_met.total_loss;
  res.best_metrics = best_met;
  res.final_metrics = last_met;
  res.steps_completed = total_steps;
  res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  res.best_pssm = std::move(best_x);
  return res;
}

VerifyReport MosaicEngine::verify(int binder_length,
                                  const std::string& target_seq_in,
                                  int recycles,
                                  bool check_bf16) {
  std::lock_guard<std::mutex> lock(impl_->mu);
  if (!impl_->info.loaded) throw std::runtime_error("load_bundle() must be called before verify()");

  VerifyReport rep{};
  const bool saved_fast = impl_->fast_bf16;
  const bool saved_det = impl_->deterministic;

  const std::string target_seq = target_seq_in.empty()
                                     ? std::string(kDefaultBarstarSeq).substr(0, 32)
                                     : target_seq_in;
  const int Lb = std::max(8, binder_length);
  std::string binder_seq(static_cast<size_t>(Lb), 'A');
  for (int i = 0; i < Lb; ++i) binder_seq[i] = kTokens20[(i * 7 + 3) % kNumAA];

  impl_->prepare_complex_locked(Lb, target_seq, {}, binder_seq);
  const int n = impl_->cx.L;
  const size_t nn = static_cast<size_t>(n) * n;
  const int Cz = impl_->te.C, Cs = impl_->te.Cs;
  const int n_msa = static_cast<int>(impl_->msa_blocks.size());
  const int n_pf = static_cast<int>(impl_->pf_blocks.size());

  // 1. Strict FP32 forward parity vs independent unfactored-OPM + FP64-SDPA reference
  std::vector<float> x_oh(static_cast<size_t>(Lb) * kNumAA, 0.0f);
  for (int i = 0; i < Lb; ++i) x_oh[static_cast<size_t>(i) * kNumAA + ((i * 7 + 3) % kNumAA)] = 1.0f;
  impl_->ctx->copy_h2d(impl_->cx.d_x_binder, x_oh.data(), x_oh.size() * sizeof(float));
  impl_->run_trunk_forward_locked(impl_->cx.d_x_binder, /*recycles=*/0, /*use_fast_f16=*/false);

  std::vector<float> gpu_pair(nn * Cz), gpu_single(static_cast<size_t>(n) * Cs), gpu_dgram(nn * impl_->dh.bins);
  impl_->ctx->copy_d2h(gpu_pair.data(), impl_->cx.d_pairs[n_msa + n_pf], gpu_pair.size() * sizeof(float));
  impl_->ctx->copy_d2h(gpu_single.data(), impl_->cx.d_singles[n_pf], gpu_single.size() * sizeof(float));
  impl_->ctx->copy_d2h(gpu_dgram.data(), impl_->cx.d_logits, gpu_dgram.size() * sizeof(float));
  impl_->ctx->sync();

  std::vector<float> ref_pair, ref_single, ref_dgram;
  impl_->run_reference_forward_for_verify(ref_pair, ref_single, ref_dgram);
  rep.trunk_pair_rel_rms = rel_rms_f32(gpu_pair.data(), ref_pair.data(), nn * Cz);
  rep.trunk_single_rel_rms = rel_rms_f32(gpu_single.data(), ref_single.data(), static_cast<size_t>(n) * Cs);
  rep.distogram_rel_rms = rel_rms_f32(gpu_dgram.data(), ref_dgram.data(), nn * impl_->dh.bins);

  // 2. Loss kernels directional finite-difference gradcheck
  {
    const size_t n_dg = nn * impl_->dh.bins;
    std::mt19937_64 rng_dg(12345ULL);
    std::normal_distribution<float> nd_dg(0.0f, 1.0f);
    std::vector<float> h_dgram(n_dg), h_ddg(n_dg), dir(n_dg), tmp_dg(n_dg);
    for (size_t i = 0; i < n_dg; ++i) h_dgram[i] = nd_dg(rng_dg);

    std::vector<LossConfig> cfgs(5);
    cfgs[0] = LossConfig{}; cfgs[0].w_bt_contact = 1.0f; cfgs[0].w_within_contact = 0.0f;
    cfgs[1] = LossConfig{}; cfgs[1].w_bt_contact = 0.0f; cfgs[1].w_within_contact = 1.0f;
    cfgs[2] = LossConfig{}; cfgs[2].w_bt_contact = 0.0f; cfgs[2].w_within_contact = 0.0f; cfgs[2].w_rg = 1.0f;
    cfgs[3] = LossConfig{}; cfgs[3].w_bt_contact = 0.0f; cfgs[3].w_within_contact = 0.0f; cfgs[3].w_helix = 1.0f;
    cfgs[4] = LossConfig{}; cfgs[4].w_bt_contact = 2.0f; cfgs[4].w_within_contact = 1.0f; cfgs[4].w_rg = 0.5f; cfgs[4].w_helix = 0.5f;

    double max_rel = 0.0;
    const float eps = 1e-2f;
    for (const auto& lcfg : cfgs) {
      std::fill(h_ddg.begin(), h_ddg.end(), 0.0f);
      losses::compute_losses_and_grads_cpu(
          h_dgram.data(), nullptr, nullptr, impl_->cx.pb_slot_host.data(), impl_->cx.epitope.data(),
          n, Lb, static_cast<int>(impl_->cx.epitope.size()), impl_->cx.dense,
          lcfg, h_ddg.data(), nullptr, nullptr);

      double norm2 = 0.0;
      for (size_t i = 0; i < n_dg; ++i) {
        dir[i] = h_ddg[i];
        norm2 += static_cast<double>(dir[i]) * dir[i];
      }
      const double inv_n = 1.0 / std::max(std::sqrt(norm2), 1e-30);
      double an = 0.0;
      for (size_t i = 0; i < n_dg; ++i) {
        dir[i] = static_cast<float>(dir[i] * inv_n);
        an += static_cast<double>(h_ddg[i]) * dir[i];
        tmp_dg[i] = h_dgram[i] + eps * dir[i];
      }
      float lp = losses::compute_losses_and_grads_cpu(
                     tmp_dg.data(), nullptr, nullptr, impl_->cx.pb_slot_host.data(), impl_->cx.epitope.data(),
                     n, Lb, static_cast<int>(impl_->cx.epitope.size()), impl_->cx.dense,
                     lcfg, nullptr, nullptr, nullptr).total_loss;
      for (size_t i = 0; i < n_dg; ++i) tmp_dg[i] = h_dgram[i] - eps * dir[i];
      float lm = losses::compute_losses_and_grads_cpu(
                     tmp_dg.data(), nullptr, nullptr, impl_->cx.pb_slot_host.data(), impl_->cx.epitope.data(),
                     n, Lb, static_cast<int>(impl_->cx.epitope.size()), impl_->cx.dense,
                     lcfg, nullptr, nullptr, nullptr).total_loss;
      double fd = (static_cast<double>(lp) - static_cast<double>(lm)) / (2.0 * eps);
      double rel = std::fabs(fd - an) / std::max({std::fabs(fd), std::fabs(an), 1e-4});
      if (rel > max_rel) max_rel = rel;
    }
    rep.loss_fd_max_rel_err = max_rel;
  }

  // 3. End-to-end continuous PSSM backward FD check (FP32 --exact, recycles = 0)
  impl_->prepare_complex_locked(Lb, target_seq, {});
  impl_->fast_bf16 = false;
  impl_->deterministic = true;

  std::vector<float> x_soft;
  losses::init_gumbel_simplex(x_soft, Lb, /*seed=*/42, /*scale=*/0.5f);
  LossConfig lcfg_main{};
  lcfg_main.w_bt_contact = 2.0f;
  lcfg_main.w_within_contact = 1.0f;
  lcfg_main.w_rg = 0.25f;
  lcfg_main.w_helix = 0.25f;

  std::vector<float> grad_an(x_soft.size(), 0.0f);
  impl_->eval_loss_and_grad_locked(x_soft.data(), /*recycles=*/0, lcfg_main, grad_an.data(), nullptr);

  std::vector<double> v_an, v_fd;
  double max_abs_err = 0.0;
  const float eps_x = 5e-3f;
  for (int t = 0; t < 10; ++t) {
    int pos = (t * (Lb - 1)) / 9;
    int aa = (t * 7 + 2) % kNumAA;
    size_t idx = static_cast<size_t>(pos) * kNumAA + aa;
    std::vector<float> xp = x_soft, xm = x_soft;
    xp[idx] += eps_x;
    xm[idx] -= eps_x;
    float lp = impl_->eval_loss_and_grad_locked(xp.data(), 0, lcfg_main, nullptr, nullptr).total_loss;
    float lm = impl_->eval_loss_and_grad_locked(xm.data(), 0, lcfg_main, nullptr, nullptr).total_loss;
    double fd = (static_cast<double>(lp) - static_cast<double>(lm)) / (2.0 * eps_x);
    double an = static_cast<double>(grad_an[idx]);
    v_an.push_back(an);
    v_fd.push_back(fd);
    max_abs_err = std::max(max_abs_err, std::fabs(fd - an));
  }
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < v_an.size(); ++i) {
    dot += v_an[i] * v_fd[i];
    na += v_an[i] * v_an[i];
    nb += v_fd[i] * v_fd[i];
  }
  rep.pssm_grad_cosine = dot / std::max(std::sqrt(na * nb), 1e-30);
  rep.pssm_grad_max_abs_err = max_abs_err;

  // 4. Bitwise determinism check at recycles
  std::vector<float> g1(x_soft.size(), 0.0f), g2(x_soft.size(), 0.0f);
  impl_->eval_loss_and_grad_locked(x_soft.data(), recycles, lcfg_main, g1.data(), nullptr);
  impl_->eval_loss_and_grad_locked(x_soft.data(), recycles, lcfg_main, g2.data(), nullptr);
  uint64_t diff_bits = 0;
  for (size_t i = 0; i < g1.size(); ++i) {
    uint32_t u1 = 0, u2 = 0;
    std::memcpy(&u1, &g1[i], 4);
    std::memcpy(&u2, &g2[i], 4);
    diff_bits += static_cast<uint64_t>(__builtin_popcount(u1 ^ u2));
  }
  rep.det_diff_bits = diff_bits;

  // 5. --fast (FP16 forward linear GEMMs + FP32 backward) gradient agreement vs FP32 --exact
  if (check_bf16) {
    impl_->fast_bf16 = true;
    impl_->deterministic = true;
    std::vector<float> g_fast(x_soft.size(), 0.0f);
    impl_->eval_loss_and_grad_locked(x_soft.data(), recycles, lcfg_main, g_fast.data(), nullptr);
    double d_bf = 0.0, n1 = 0.0, n2 = 0.0;
    for (size_t i = 0; i < g1.size(); ++i) {
      d_bf += static_cast<double>(g1[i]) * static_cast<double>(g_fast[i]);
      n1 += static_cast<double>(g1[i]) * static_cast<double>(g1[i]);
      n2 += static_cast<double>(g_fast[i]) * static_cast<double>(g_fast[i]);
    }
    rep.bf16_grad_cosine = d_bf / std::max(std::sqrt(n1 * n2), 1e-30);
  } else {
    rep.bf16_grad_cosine = 1.0;
  }

  impl_->fast_bf16 = saved_fast;
  impl_->deterministic = saved_det;

  rep.passed = (rep.trunk_pair_rel_rms < 1e-4) &&
               (rep.trunk_single_rel_rms < 1e-4) &&
               (rep.distogram_rel_rms < 1e-4) &&
               (rep.loss_fd_max_rel_err < 1e-2) &&
               (rep.pssm_grad_cosine > 0.999) &&
               (rep.det_diff_bits == 0) &&
               (rep.bf16_grad_cosine > 0.95);
  return rep;
}

BenchReport MosaicEngine::bench(int binder_length,
                                const std::string& target_seq,
                                int recycles,
                                int warmup,
                                int iters) {
  std::lock_guard<std::mutex> lock(impl_->mu);
  impl_->prepare_complex_locked(binder_length, target_seq, {});

  std::vector<float> x;
  losses::init_gumbel_simplex(x, binder_length, /*seed=*/0, /*scale=*/0.5f);
  std::vector<float> grad(x.size(), 0.0f);
  LossConfig lcfg{};

  for (int w = 0; w < warmup; ++w) {
    impl_->eval_loss_and_grad_locked(x.data(), recycles, lcfg, grad.data(), nullptr);
  }

  double sum_fwd = 0.0, sum_bwd = 0.0;
  const int n_it = std::max(1, iters);
  for (int it = 0; it < n_it; ++it) {
    StepMetrics m = impl_->eval_loss_and_grad_locked(x.data(), recycles, lcfg, grad.data(), nullptr);
    sum_fwd += m.fwd_ms;
    sum_bwd += m.bwd_ms;
  }

  BenchReport b{};
  b.binder_length = binder_length;
  b.target_length = static_cast<int>(target_seq.size());
  b.total_tokens = impl_->cx.L;
  b.recycles = recycles;
  b.fast_bf16 = impl_->fast_bf16;
  b.iters = n_it;
  b.mean_fwd_ms = sum_fwd / n_it;
  b.mean_bwd_ms = sum_bwd / n_it;
  b.mean_step_ms = b.mean_fwd_ms + b.mean_bwd_ms;
  b.vmm_mapped_mb = static_cast<double>(impl_->arena.held_bytes()) / (1024.0 * 1024.0);
  return b;
}

size_t MosaicEngine::trim() {
  std::lock_guard<std::mutex> lock(impl_->mu);
  if (impl_->ctx) impl_->ctx->sync();
  impl_->cx.tape_valid = false;
  return impl_->arena.release_all();
}

VmmStats MosaicEngine::vmm_stats() const {
  std::lock_guard<std::mutex> lock(impl_->mu);
  VmmStats st{};
  st.active = true;
  st.mapped_bytes = impl_->arena.held_bytes();
  st.high_bytes = impl_->arena.high_bytes();
  st.reserved_bytes = impl_->arena.held_bytes();
  return st;
}

MosaicEngine& global_ffi_engine() {
  static MosaicEngine* eng = new MosaicEngine();
  return *eng;
}

// ============================================================================
// Tier A: JAX CPU-Platform XLA FFI Custom-Call Handlers (AMD ROCm / HIP)
// ============================================================================
struct FfiBridge {
#ifdef VPROT_MOSAIC_WITH_XLA_FFI
  static xla::ffi::Error fwd(
      xla::ffi::BufferR2<xla::ffi::F32> x_binder,
      int32_t recycles,
      bool use_bf16,
      bool deterministic,
      xla::ffi::ResultBufferR3<xla::ffi::F32> out_dgram,
      xla::ffi::ResultBufferR3<xla::ffi::F32> out_pair,
      xla::ffi::ResultBufferR2<xla::ffi::F32> out_single,
      xla::ffi::ResultBufferR1<xla::ffi::S32> out_tape_id) {
    (void)deterministic;
    auto* impl = global_ffi_engine().impl_;
    std::lock_guard<std::mutex> lock(impl->mu);
    if (!impl->info.loaded || impl->cx.L == 0) {
      return xla::ffi::Error(xla::ffi::ErrorCode::kFailedPrecondition,
                             "vprot.design.mosaic: call load_bundle() and prepare_complex() first");
    }
    if (static_cast<int>(x_binder.dimensions()[0]) != impl->cx.Lb ||
        static_cast<int>(x_binder.dimensions()[1]) != kNumAA) {
      return xla::ffi::Error::InvalidArgument("vprot.design.mosaic: x_binder shape mismatch");
    }
    const int n = impl->cx.L;
    const size_t nn = static_cast<size_t>(n) * n;
    const int n_msa = static_cast<int>(impl->msa_blocks.size());
    const int n_pf = static_cast<int>(impl->pf_blocks.size());

    impl->ctx->copy_h2d(impl->cx.d_x_binder, x_binder.typed_data(),
                        static_cast<size_t>(impl->cx.Lb) * kNumAA * sizeof(float));

    impl->run_trunk_forward_locked(impl->cx.d_x_binder, recycles, use_bf16);

    impl->ctx->copy_d2h(out_dgram->typed_data(), impl->cx.d_logits, nn * impl->dh.bins * sizeof(float));
    impl->ctx->copy_d2h(out_pair->typed_data(), impl->cx.d_pairs[n_msa + n_pf], nn * impl->te.C * sizeof(float));
    impl->ctx->copy_d2h(out_single->typed_data(), impl->cx.d_singles[n_pf],
                        static_cast<size_t>(n) * impl->te.Cs * sizeof(float));
    impl->ctx->sync();

    int32_t* tid = out_tape_id->typed_data();
    tid[0] = static_cast<int32_t>(impl->cx.tape_id & 0xffffffffULL);
    tid[1] = static_cast<int32_t>((impl->cx.tape_id >> 32) & 0xffffffffULL);
    return xla::ffi::Error::Success();
  }

  static xla::ffi::Error bwd(
      xla::ffi::BufferR2<xla::ffi::F32> x_binder,
      xla::ffi::BufferR1<xla::ffi::S32> tape_id_buf,
      xla::ffi::BufferR3<xla::ffi::F32> g_dgram,
      xla::ffi::BufferR3<xla::ffi::F32> g_pair,
      xla::ffi::BufferR2<xla::ffi::F32> g_single,
      bool use_bf16,
      bool deterministic,
      xla::ffi::ResultBufferR2<xla::ffi::F32> out_grad_x) {
    (void)x_binder;
    (void)tape_id_buf;
    (void)use_bf16;
    (void)deterministic;
    auto* impl = global_ffi_engine().impl_;
    std::lock_guard<std::mutex> lock(impl->mu);
    if (!impl->info.loaded || !impl->cx.tape_valid) {
      return xla::ffi::Error(xla::ffi::ErrorCode::kFailedPrecondition,
                             "vprot.design.mosaic: invalid forward tape in backward");
    }
    const int n = impl->cx.L;
    const size_t nn = static_cast<size_t>(n) * n;

    const ChunkedArena::Mark saved_tape_mark = impl->cx.tape_arena_mark;
    impl->arena.rewind(saved_tape_mark);

    HipSlice d_dg = impl->arena.alloc<float>(nn * impl->dh.bins);
    HipSlice d_p = impl->arena.alloc<float>(nn * impl->te.C);
    HipSlice d_s = impl->arena.alloc<float>(static_cast<size_t>(n) * impl->te.Cs);
    impl->ctx->copy_h2d(d_dg, g_dgram.typed_data(), nn * impl->dh.bins * sizeof(float));
    impl->ctx->copy_h2d(d_p, g_pair.typed_data(), nn * impl->te.C * sizeof(float));
    impl->ctx->copy_h2d(d_s, g_single.typed_data(), static_cast<size_t>(n) * impl->te.Cs * sizeof(float));

    impl->cx.tape_arena_mark = impl->arena.mark();
    impl->run_trunk_backward_locked(d_dg, d_p, d_s, HipSlice{}, impl->cx.d_grad_x);
    impl->cx.tape_arena_mark = saved_tape_mark;
    impl->arena.rewind(saved_tape_mark);

    impl->ctx->copy_d2h(out_grad_x->typed_data(), impl->cx.d_grad_x,
                        static_cast<size_t>(impl->cx.Lb) * kNumAA * sizeof(float));
    impl->ctx->sync();
    return xla::ffi::Error::Success();
  }
#endif
};

#ifdef VPROT_MOSAIC_WITH_XLA_FFI
namespace {
namespace ffi = xla::ffi;

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    vprot_mosaic_af3_fwd_handler,
    FfiBridge::fwd,
    ffi::Ffi::Bind()
        .Arg<ffi::BufferR2<ffi::F32>>()
        .Attr<int32_t>("recycles")
        .Attr<bool>("use_bf16")
        .Attr<bool>("deterministic")
        .Ret<ffi::BufferR3<ffi::F32>>()
        .Ret<ffi::BufferR3<ffi::F32>>()
        .Ret<ffi::BufferR2<ffi::F32>>()
        .Ret<ffi::BufferR1<ffi::S32>>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    vprot_mosaic_af3_bwd_handler,
    FfiBridge::bwd,
    ffi::Ffi::Bind()
        .Arg<ffi::BufferR2<ffi::F32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR3<ffi::F32>>()
        .Arg<ffi::BufferR3<ffi::F32>>()
        .Arg<ffi::BufferR2<ffi::F32>>()
        .Attr<bool>("use_bf16")
        .Attr<bool>("deterministic")
        .Ret<ffi::BufferR2<ffi::F32>>()
);
}  // namespace

void* get_mosaic_af3_fwd_ffi_handler() {
  return reinterpret_cast<void*>(vprot_mosaic_af3_fwd_handler);
}

void* get_mosaic_af3_bwd_ffi_handler() {
  return reinterpret_cast<void*>(vprot_mosaic_af3_bwd_handler);
}
#else
void* get_mosaic_af3_fwd_ffi_handler() { return nullptr; }
void* get_mosaic_af3_bwd_ffi_handler() { return nullptr; }
#endif

}  // namespace mosaic
}  // namespace vprot
