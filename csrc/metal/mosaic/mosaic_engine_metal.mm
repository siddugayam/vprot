#include "mosaic_engine.hpp"
#include "af3_bundle_loader.hpp"
#include "mosaic_losses_cpu.hpp"
#include "metal_ctx.hpp"

namespace vprot {
namespace metal {
extern const char* MOSAIC_METAL_MSL;
}
}

#include "featurise.h"
#include "tables.h"

#ifdef VPROT_MOSAIC_WITH_XLA_FFI
#include "xla/ffi/api/ffi.h"
#endif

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

using vprot::metal::MetalBuffer;
using vprot::metal::MetalContext;
using vprot::metal::MetalSlice;
using metal_bundle::Af3MetalBundle;
using metal_bundle::BundleTensor;

constexpr const char* kTokens20 = "ARNDCQEGHILKMFPSTWYV";
constexpr int kFlushIntervalBlocks = 8;

// ============================================================================
// Chunked Growable Metal Scratch Arena (supports trim/release & VmmStats)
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

  MetalSlice alloc_bytes(size_t nbytes) {
    size_t aligned = (std::max<size_t>(nbytes, 1) + kAlign - 1) & ~(kAlign - 1);
    while (cur_chunk_ < chunks_.size() && cur_off_ + aligned > chunks_[cur_chunk_].bytes) {
      ++cur_chunk_;
      cur_off_ = 0;
    }
    if (cur_chunk_ == chunks_.size()) {
      size_t sz = std::max(aligned, kDefaultChunk);
      MetalBuffer buf;
      buf.allocate(sz);
      chunks_.push_back(std::move(buf));
      cur_off_ = 0;
    }
    auto& b = chunks_[cur_chunk_];
    MetalSlice s{b.mtl_buf, reinterpret_cast<uint8_t*>(b.cpu_ptr) + cur_off_, cur_off_, aligned};
    cur_off_ += aligned;
    used_ += aligned;
    if (used_ > high_) high_ = used_;
    return s;
  }

  template <typename T>
  MetalSlice alloc(size_t count) {
    return alloc_bytes(std::max<size_t>(count, 1) * sizeof(T));
  }

  template <typename T>
  MetalSlice zeros(MetalContext& ctx, size_t count) {
    MetalSlice s = alloc<T>(count);
    ctx.fill_zero(s, std::max<size_t>(count, 1) * sizeof(T));
    return s;
  }

  MetalSlice clone_f32(MetalContext& ctx, const MetalSlice& src, size_t count) {
    MetalSlice dst = alloc<float>(count);
    ctx.copy(dst, src, std::max<size_t>(count, 1) * sizeof(float));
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
  std::vector<MetalBuffer> chunks_;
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

// Dummy 256-byte buffer for unused Metal shader buffer slots
MetalSlice dummy_slice() {
  static MetalBuffer* buf = []() {
    auto* b = new MetalBuffer();
    b->allocate(256);
    std::memset(b->cpu_ptr, 0, 256);
    return b;
  }();
  return MetalSlice{buf->mtl_buf, buf->cpu_ptr, 0, 256};
}

inline MetalSlice or_dummy(const MetalSlice& s) { return s.valid() ? s : dummy_slice(); }

// ============================================================================
// Metal Kernel Dispatch Helpers (match mosaic_metal.metal structs exactly)
// ============================================================================
struct ElemNParams { uint32_t n; float a; float b; uint32_t flags; };
struct RowColParams { uint32_t rows; uint32_t C; uint32_t flags; uint32_t pad; };
struct LnParams { uint32_t rows; uint32_t C; float eps; uint32_t flags; };
struct SwigluParams { uint32_t rows; uint32_t F; uint32_t has_up; uint32_t pad; };
struct SwapParams { uint32_t A; uint32_t B; uint32_t C; uint32_t acc; };
struct TriChanParams { uint32_t rows; uint32_t C2; uint32_t inter; uint32_t mode; };
struct TriBwdParams { uint32_t rows; uint32_t C2; uint32_t inter; uint32_t has_mask; };
struct GridBiasParams { uint32_t n; uint32_t H; uint32_t swap; uint32_t back; };
struct SdpaParams {
  uint32_t B, H, Q, K, D;
  float scale;
  uint32_t bias0_b_stride, bias0_h_stride, has_bias0, has_bias1, has_key_mask, key_mask_b_stride;
};
struct OpmNormParams { uint32_t S; uint32_t L; uint32_t clamp_one; uint32_t pad; };
struct OuterPairParams { uint32_t L; uint32_t O; uint32_t back; uint32_t pad; };
struct OpmTransWoParams { uint32_t O; uint32_t Cz; uint32_t pad0; uint32_t pad1; };
struct OpmPermUParams { uint32_t S; uint32_t L; uint32_t O; uint32_t Cz; uint32_t back; uint32_t pad; };
struct DivRowsParams { uint32_t rows; uint32_t C; uint32_t acc_into; uint32_t pad; };
struct PwaCovParams { uint32_t S; uint32_t n; uint32_t pad0; uint32_t pad1; };
struct PwaWeightParams { uint32_t n; uint32_t H; uint32_t pad0; uint32_t pad1; };
struct PwaHeadsParams { uint32_t S; uint32_t n; uint32_t H; uint32_t D; uint32_t back; uint32_t pad; };
struct RelposParams { uint32_t n; uint32_t pad0; uint32_t pad1; uint32_t pad2; };
struct OuterBondParams { uint32_t n; uint32_t C; uint32_t has_bw; uint32_t has_bt; uint32_t has_orders; uint32_t pad; };
struct MsaEmbedParams { uint32_t count; uint32_t n; uint32_t C; uint32_t width; uint32_t paired_query; uint32_t has_dn; };
struct SymScaleParams { uint32_t n; uint32_t B; float scale; uint32_t pad; };
struct PerAtomParams { uint32_t rows; uint32_t C; uint32_t has_bias; uint32_t raw_charge; };
struct GatherParams { uint32_t count; uint32_t C; uint32_t clamp_len; uint32_t pad; };
struct AtomPairParams { uint32_t subsets; uint32_t Q; uint32_t K; uint32_t Cp; uint32_t mask_padded; uint32_t pad; };
struct AtomMaskBiasParams { uint32_t subsets; uint32_t Q; uint32_t K; uint32_t key_masked; };
struct AtomLogitsParams { uint32_t subsets; uint32_t H; uint32_t Q; uint32_t K; uint32_t b_idx; uint32_t ldf; };
struct AdaCombParams { uint32_t n; float plus; uint32_t raw; uint32_t pad; };
struct AggrParams { uint32_t tokens; uint32_t dense; uint32_t P; uint32_t pad; };
struct ConfBinParams { uint32_t n; uint32_t bins; float dmin; float dmax; uint32_t mode; uint32_t pad; };
struct ConfInitParams { uint32_t n; uint32_t C; uint32_t has_pm; uint32_t has_wdist; };
struct ReembedTermsParams { uint32_t pairs; uint32_t C; uint32_t has_bonds; uint32_t has_orders; };
struct OuterRowsParams { uint32_t n; uint32_t C; uint32_t pad0; uint32_t pad1; };
struct InterSplitParams { uint32_t n; uint32_t bins; uint32_t pad0; uint32_t pad1; };
struct SoftAtomSumParams {
  uint32_t L, Lb, S, P, method, has_dn, msa_gap, pad;
};
struct SoftMsaPatchParams { uint32_t Lb; uint32_t Cm; uint32_t pad0; uint32_t pad1; };
struct SoftInputBwdParams { uint32_t Lb; uint32_t F; uint32_t Cm; uint32_t S; uint32_t atom_only; uint32_t has_dtf; uint32_t has_dmsa; uint32_t pad; };

inline void m_add(MetalContext& ctx, const MetalSlice& y, const MetalSlice& x, size_t n) {
  ElemNParams p{static_cast<uint32_t>(n), 0.0f, 0.0f, 0};
  ctx.dispatch_1d("mosaic_add_f32", n, 256, {{y, 0}, {x, 1}}, &p, sizeof(p), 2);
}
inline void m_add_const(MetalContext& ctx, const MetalSlice& y, float a, size_t n) {
  ElemNParams p{static_cast<uint32_t>(n), a, 0.0f, 0};
  ctx.dispatch_1d("mosaic_add_const_f32", n, 256, {{y, 0}}, &p, sizeof(p), 1);
}
inline void m_scale(MetalContext& ctx, const MetalSlice& x, float a, size_t n) {
  ElemNParams p{static_cast<uint32_t>(n), a, 0.0f, 0};
  ctx.dispatch_1d("mosaic_scale_f32", n, 256, {{x, 0}}, &p, sizeof(p), 1);
}
inline void m_fill(MetalContext& ctx, const MetalSlice& x, float a, size_t n) {
  ElemNParams p{static_cast<uint32_t>(n), a, 0.0f, 0};
  ctx.dispatch_1d("mosaic_fill_f32", n, 256, {{x, 0}}, &p, sizeof(p), 1);
}
inline void m_mul(MetalContext& ctx, const MetalSlice& y, const MetalSlice& a, const MetalSlice& b, size_t n) {
  ElemNParams p{static_cast<uint32_t>(n), 0.0f, 0.0f, 0};
  ctx.dispatch_1d("mosaic_mul_f32", n, 256, {{y, 0}, {a, 1}, {b, 2}}, &p, sizeof(p), 3);
}
inline void m_sigmoid(MetalContext& ctx, const MetalSlice& x, size_t n) {
  ElemNParams p{static_cast<uint32_t>(n), 0.0f, 0.0f, 0};
  ctx.dispatch_1d("mosaic_sigmoid_f32", n, 256, {{x, 0}}, &p, sizeof(p), 1);
}
inline void m_relu(MetalContext& ctx, const MetalSlice& y, const MetalSlice& x, size_t n) {
  ElemNParams p{static_cast<uint32_t>(n), 0.0f, 0.0f, 0};
  ctx.dispatch_1d("mosaic_relu_f32", n, 256, {{y, 0}, {x, 1}}, &p, sizeof(p), 2);
}
inline void m_gelu(MetalContext& ctx, const MetalSlice& y, const MetalSlice& x, size_t n) {
  ElemNParams p{static_cast<uint32_t>(n), 0.0f, 0.0f, 0};
  ctx.dispatch_1d("mosaic_gelu_f32", n, 256, {{y, 0}, {x, 1}}, &p, sizeof(p), 2);
}
inline void m_gelu_bwd(MetalContext& ctx, const MetalSlice& dy, const MetalSlice& x, size_t n) {
  ElemNParams p{static_cast<uint32_t>(n), 0.0f, 0.0f, 0};
  ctx.dispatch_1d("mosaic_gelu_bwd_f32", n, 256, {{dy, 0}, {x, 1}}, &p, sizeof(p), 2);
}
inline void m_clamp(MetalContext& ctx, const MetalSlice& x, const MetalSlice& y, float lim, size_t n) {
  ElemNParams p{static_cast<uint32_t>(n), lim, 0.0f, 0};
  ctx.dispatch_1d("mosaic_clamp_f32", n, 256, {{x, 0}, {y, 1}}, &p, sizeof(p), 2);
}
inline void m_clamp_bwd(MetalContext& ctx, const MetalSlice& x, const MetalSlice& d, float lim, size_t n) {
  ElemNParams p{static_cast<uint32_t>(n), lim, 0.0f, 0};
  ctx.dispatch_1d("mosaic_clamp_bwd_f32", n, 256, {{x, 0}, {d, 1}}, &p, sizeof(p), 2);
}
inline void m_bias_add(MetalContext& ctx, const MetalSlice& y, const MetalSlice& b, size_t rows, int C) {
  RowColParams p{static_cast<uint32_t>(rows), static_cast<uint32_t>(C), 0, 0};
  ctx.dispatch_1d("mosaic_bias_add_f32", rows * C, 256, {{y, 0}, {b, 1}}, &p, sizeof(p), 2);
}
inline void m_row_mask(MetalContext& ctx, const MetalSlice& x, const MetalSlice& mask, size_t rows, int C) {
  RowColParams p{static_cast<uint32_t>(rows), static_cast<uint32_t>(C), 0, 0};
  ctx.dispatch_1d("mosaic_row_mask_f32", rows * C, 256, {{x, 0}, {mask, 1}}, &p, sizeof(p), 2);
}
inline void m_gate_bwd(MetalContext& ctx, const MetalSlice& dy, const MetalSlice& a, const MetalSlice& sig,
                       const MetalSlice& da, const MetalSlice& dpre, size_t n) {
  ElemNParams p{static_cast<uint32_t>(n), 0.0f, 0.0f, 0};
  ctx.dispatch_1d("mosaic_gate_bwd_f32", n, 256, {{dy, 0}, {a, 1}, {sig, 2}, {da, 3}, {dpre, 4}}, &p, sizeof(p), 5);
}
inline void m_swap01(MetalContext& ctx, const MetalSlice& src, const MetalSlice& dst, int A, int B, int C, bool acc = false) {
  SwapParams p{static_cast<uint32_t>(A), static_cast<uint32_t>(B), static_cast<uint32_t>(C), acc ? 1u : 0u};
  ctx.dispatch_1d("mosaic_swap01_f32", static_cast<size_t>(A) * B * C, 256, {{src, 0}, {dst, 1}}, &p, sizeof(p), 2);
}

inline void m_gemm(MetalContext& ctx, bool transA, bool transB, int M, int N, int K,
                   const MetalSlice& A, const MetalSlice& B, const MetalSlice& C,
                   float alpha = 1.0f, float beta = 0.0f, bool use_f16 = false) {
  ctx.gemm_batched(1, transA, transB, M, N, K,
                   A, static_cast<size_t>(M) * K,
                   B, static_cast<size_t>(K) * N,
                   C, static_cast<size_t>(M) * N,
                   alpha, beta, use_f16);
}

inline void m_bmm(MetalContext& ctx, bool transA, bool transB, int M, int N, int K,
                  const MetalSlice& A, size_t stA,
                  const MetalSlice& B, size_t stB,
                  const MetalSlice& C, size_t stC,
                  int batch, float beta = 0.0f, float alpha = 1.0f) {
  ctx.gemm_batched(batch, transA, transB, M, N, K, A, stA, B, stB, C, stC, alpha, beta, false);
}

// ============================================================================
// Differentiable AF3-Lineage Layer Structs (Frozen Weights, Zero Atomics)
// ============================================================================
struct MParam {
  MetalSlice w;
  MetalSlice w_f16;
  size_t n = 0;
};

struct MLayerNorm {
  MParam g, b;
  int C = 0;
  float eps = 1e-5f;
};

struct LnSave {
  MetalSlice x;
  MetalSlice mean;
  MetalSlice rstd;
};

inline LnSave ln_fwd(MetalContext& ctx, ChunkedArena& arena, const MLayerNorm& l,
                     const MetalSlice& x, const MetalSlice& y, size_t rows) {
  LnSave s{x, arena.alloc<float>(rows), arena.alloc<float>(rows)};
  uint32_t flags = (l.g.w.valid() ? 1u : 0u) | (l.b.w.valid() ? 2u : 0u);
  LnParams p{static_cast<uint32_t>(rows), static_cast<uint32_t>(l.C), l.eps, flags};
  uint32_t tg_sgs = 8;
  uint32_t groups = static_cast<uint32_t>((rows + tg_sgs - 1) / tg_sgs);
  ctx.dispatch_grid("mosaic_ln_fwd_f32", groups, 1, 1, tg_sgs * 32, 1, 1,
                    {{x, 0}, {or_dummy(l.g.w), 1}, {or_dummy(l.b.w), 2}, {y, 3}, {s.mean, 4}, {s.rstd, 5}},
                    &p, sizeof(p), 6);
  return s;
}

inline void ln_bwd(MetalContext& ctx, const MLayerNorm& l, const LnSave& s,
                   const MetalSlice& dy, const MetalSlice& dx, size_t rows, bool acc) {
  uint32_t flags = (l.g.w.valid() ? 1u : 0u) | (acc ? 4u : 0u);
  LnParams p{static_cast<uint32_t>(rows), static_cast<uint32_t>(l.C), l.eps, flags};
  uint32_t tg_sgs = 8;
  uint32_t groups = static_cast<uint32_t>((rows + tg_sgs - 1) / tg_sgs);
  ctx.dispatch_grid("mosaic_ln_bwd_f32", groups, 1, 1, tg_sgs * 32, 1, 1,
                    {{s.x, 0}, {dy, 1}, {or_dummy(l.g.w), 2}, {s.mean, 3}, {s.rstd, 4}, {dx, 5}},
                    &p, sizeof(p), 6);
}

struct MLinear {
  MParam w, b;
  int K = 0, N = 0;
  bool trans = false;
  bool hasBias = false;
};

inline void linear_fwd(MetalContext& ctx, ChunkedArena& arena, const MLinear& l,
                       const MetalSlice& x, const MetalSlice& y, size_t rows,
                       float beta = 0.0f, bool use_f16 = false) {
  if (use_f16 && l.w.w_f16.valid()) {
    ArenaScope sc(arena);
    MetalSlice x16 = arena.alloc<_Float16>(rows * l.K);
    ElemNParams cp{static_cast<uint32_t>(rows * l.K), 0.0f, 0.0f, 0};
    ctx.dispatch_1d("mosaic_cast_f32_to_f16_clamped", rows * l.K, 256, {{x, 0}, {x16, 1}}, &cp, sizeof(cp), 2);
    m_gemm(ctx, false, l.trans, static_cast<int>(rows), l.N, l.K, x16, l.w.w_f16, y, 1.0f, beta, true);
  } else {
    m_gemm(ctx, false, l.trans, static_cast<int>(rows), l.N, l.K, x, l.w.w, y, 1.0f, beta, false);
  }
  if (l.hasBias && l.b.w.valid()) {
    m_bias_add(ctx, y, l.b.w, rows, l.N);
  }
}

inline void linear_bwd(MetalContext& ctx, const MLinear& l,
                       const MetalSlice& dy, const MetalSlice& dx, size_t rows, bool acc = false) {
  if (!dx.valid()) return;
  m_gemm(ctx, false, !l.trans, static_cast<int>(rows), l.K, l.N, dy, l.w.w, dx, 1.0f, acc ? 1.0f : 0.0f, false);
}

// ---- GatedTransition
struct MGatedTransition {
  MLayerNorm ln;
  MLinear t1, t2;
  int C = 0, F = 0;
  size_t chunkElems = 64000000ULL;
};

struct GtSave {
  MetalSlice x;
  size_t rows = 0;
};

inline size_t gt_chunk_rows(const MGatedTransition& t, size_t rows) {
  return t.chunkElems ? std::max<size_t>(1, std::min(rows, t.chunkElems / (2 * static_cast<size_t>(t.F)))) : rows;
}

inline GtSave gt_fwd(MetalContext& ctx, ChunkedArena& arena, const MGatedTransition& t,
                     const MetalSlice& x, const MetalSlice& out, size_t rows, float beta, bool use_f16) {
  GtSave s{x, rows};
  const size_t R = gt_chunk_rows(t, rows);
  for (size_t r0 = 0; r0 < rows; r0 += R) {
    ArenaScope sc(arena);
    const size_t r = std::min(R, rows - r0);
    MetalSlice x_sub = x.subslice(r0 * t.C * sizeof(float), r * t.C * sizeof(float));
    MetalSlice o_sub = out.subslice(r0 * t.C * sizeof(float), r * t.C * sizeof(float));
    MetalSlice xn = arena.alloc<float>(r * t.C);
    ln_fwd(ctx, arena, t.ln, x_sub, xn, r);
    MetalSlice h = arena.alloc<float>(r * 2 * t.F);
    linear_fwd(ctx, arena, t.t1, xn, h, r, 0.0f, use_f16);
    MetalSlice g = arena.alloc<float>(r * t.F);
    SwigluParams sp{static_cast<uint32_t>(r), static_cast<uint32_t>(t.F), 0u, 0u};
    ctx.dispatch_1d("mosaic_swiglu_fwd_f32", r * t.F, 256, {{h, 0}, {dummy_slice(), 1}, {g, 2}}, &sp, sizeof(sp), 3);
    linear_fwd(ctx, arena, t.t2, g, o_sub, r, beta, use_f16);
  }
  return s;
}

inline void gt_bwd(MetalContext& ctx, ChunkedArena& arena, const MGatedTransition& t,
                   const GtSave& s, const MetalSlice& dout, const MetalSlice& dx) {
  const size_t rows = s.rows;
  const size_t R = gt_chunk_rows(t, rows);
  for (size_t r0 = 0; r0 < rows; r0 += R) {
    ArenaScope sc(arena);
    const size_t r = std::min(R, rows - r0);
    MetalSlice x_sub = s.x.subslice(r0 * t.C * sizeof(float), r * t.C * sizeof(float));
    MetalSlice do_sub = dout.subslice(r0 * t.C * sizeof(float), r * t.C * sizeof(float));
    MetalSlice dx_sub = dx.subslice(r0 * t.C * sizeof(float), r * t.C * sizeof(float));
    MetalSlice xn = arena.alloc<float>(r * t.C);
    LnSave ls = ln_fwd(ctx, arena, t.ln, x_sub, xn, r);
    MetalSlice h = arena.alloc<float>(r * 2 * t.F);
    linear_fwd(ctx, arena, t.t1, xn, h, r, 0.0f, false);
    MetalSlice dg = arena.alloc<float>(r * t.F);
    linear_bwd(ctx, t.t2, do_sub, dg, r, false);
    MetalSlice dh = arena.alloc<float>(r * 2 * t.F);
    SwigluParams sp{static_cast<uint32_t>(r), static_cast<uint32_t>(t.F), 0u, 0u};
    ctx.dispatch_1d("mosaic_swiglu_bwd_f32", r * t.F, 256, {{h, 0}, {dg, 1}, {dh, 2}}, &sp, sizeof(sp), 3);
    MetalSlice dxn = arena.alloc<float>(r * t.C);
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
  MetalSlice xn, proj, gate, ab, center, cn, og;
  int L = 0;
};

inline TriMulSave trimul_fwd(MetalContext& ctx, ChunkedArena& arena, const MTriMul& m,
                             const MetalSlice& pair, const MetalSlice& mask, const MetalSlice& out,
                             int L, const MetalSlice* resid_in, bool use_f16) {
  const size_t rows = static_cast<size_t>(L) * L;
  const int I2 = 2 * m.I;
  TriMulSave s{};
  s.L = L;
  s.xn = arena.alloc<float>(rows * m.C);
  s.lnIn = ln_fwd(ctx, arena, m.lnIn, pair, s.xn, rows);
  s.proj = arena.alloc<float>(rows * I2);
  s.gate = arena.alloc<float>(rows * I2);
  linear_fwd(ctx, arena, m.proj, s.xn, s.proj, rows, 0.0f, use_f16);
  if (m.masked && mask.valid()) m_row_mask(ctx, s.proj, mask, rows, I2);
  linear_fwd(ctx, arena, m.gate, s.xn, s.gate, rows, 0.0f, use_f16);
  m_sigmoid(ctx, s.gate, rows * I2);

  s.ab = arena.alloc<float>(rows * I2);
  s.center = arena.alloc<float>(rows * m.I);
  s.cn = arena.alloc<float>(rows * m.I);
  s.og = arena.alloc<float>(rows * m.C);
  {
    ArenaScope sc(arena);
    TriChanParams cp{static_cast<uint32_t>(rows), static_cast<uint32_t>(I2), m.interleaved ? 1u : 0u, 2u};
    ctx.dispatch_1d("mosaic_trimul_chan_f32", rows * I2, 256, {{s.proj, 0}, {s.gate, 1}, {s.ab, 2}}, &cp, sizeof(cp), 3);

    MetalSlice A = s.ab.subslice(0, static_cast<size_t>(m.I) * rows * sizeof(float));
    MetalSlice B = s.ab.subslice(static_cast<size_t>(m.I) * rows * sizeof(float),
                                 static_cast<size_t>(m.I) * rows * sizeof(float));
    if (m.swapAB) std::swap(A, B);
    MetalSlice ccm = arena.alloc<float>(rows * m.I);
    const size_t st = rows;
    const float alpha = m.divideByLength ? (1.0f / static_cast<float>(L)) : 1.0f;
    if (m.outgoing) m_bmm(ctx, false, true, L, L, L, A, st, B, st, ccm, st, m.I, 0.0f, alpha);
    else m_bmm(ctx, true, false, L, L, L, B, st, A, st, ccm, st, m.I, 0.0f, alpha);

    TriChanParams mp{static_cast<uint32_t>(rows), static_cast<uint32_t>(m.I), 0u, 1u};
    ctx.dispatch_1d("mosaic_trimul_chan_f32", rows * m.I, 256, {{ccm, 0}, {dummy_slice(), 1}, {s.center, 2}}, &mp, sizeof(mp), 3);
  }
  s.lnC = ln_fwd(ctx, arena, m.lnCenter, s.center, s.cn, rows);
  linear_fwd(ctx, arena, m.out, s.cn, out, rows, 0.0f, use_f16);
  linear_fwd(ctx, arena, m.gating, s.xn, s.og, rows, 0.0f, use_f16);
  m_sigmoid(ctx, s.og, rows * m.C);
  m_mul(ctx, out, out, s.og, rows * m.C);
  if (resid_in && resid_in->valid()) m_add(ctx, out, *resid_in, rows * m.C);
  return s;
}

inline void trimul_bwd(MetalContext& ctx, ChunkedArena& arena, const MTriMul& m,
                       const TriMulSave& s, const MetalSlice& mask, const MetalSlice& dout,
                       const MetalSlice& dpair) {
  ArenaScope sc(arena);
  const int L = s.L, I2 = 2 * m.I;
  const size_t rows = static_cast<size_t>(L) * L;

  MetalSlice pre = arena.alloc<float>(rows * m.C);
  linear_fwd(ctx, arena, m.out, s.cn, pre, rows, 0.0f, false);
  MetalSlice dpre = arena.alloc<float>(rows * m.C);
  MetalSlice dgl = arena.alloc<float>(rows * m.C);
  m_gate_bwd(ctx, dout, pre, s.og, dpre, dgl, rows * m.C);
  MetalSlice dxn = arena.alloc<float>(rows * m.C);
  linear_bwd(ctx, m.gating, dgl, dxn, rows, false);
  MetalSlice dcn = arena.alloc<float>(rows * m.I);
  linear_bwd(ctx, m.out, dpre, dcn, rows, false);
  MetalSlice dcenter = arena.alloc<float>(rows * m.I);
  ln_bwd(ctx, m.lnCenter, s.lnC, dcn, dcenter, rows, false);

  MetalSlice dccm = arena.alloc<float>(rows * m.I);
  {
    TriChanParams sp{static_cast<uint32_t>(rows), static_cast<uint32_t>(m.I), 0u, 0u};
    ctx.dispatch_1d("mosaic_trimul_chan_f32", rows * m.I, 256, {{dcenter, 0}, {dummy_slice(), 1}, {dccm, 2}}, &sp, sizeof(sp), 3);
  }

  MetalSlice dab = arena.alloc<float>(rows * I2);
  MetalSlice A = s.ab.subslice(0, static_cast<size_t>(m.I) * rows * sizeof(float));
  MetalSlice B = s.ab.subslice(static_cast<size_t>(m.I) * rows * sizeof(float),
                               static_cast<size_t>(m.I) * rows * sizeof(float));
  MetalSlice dA = dab.subslice(0, static_cast<size_t>(m.I) * rows * sizeof(float));
  MetalSlice dB = dab.subslice(static_cast<size_t>(m.I) * rows * sizeof(float),
                               static_cast<size_t>(m.I) * rows * sizeof(float));
  if (m.swapAB) { std::swap(A, B); std::swap(dA, dB); }
  const size_t st = rows;
  const float alpha = m.divideByLength ? (1.0f / static_cast<float>(L)) : 1.0f;
  if (m.outgoing) {
    m_bmm(ctx, false, false, L, L, L, dccm, st, B, st, dA, st, m.I, 0.0f, alpha);
    m_bmm(ctx, true, false, L, L, L, dccm, st, A, st, dB, st, m.I, 0.0f, alpha);
  } else {
    m_bmm(ctx, false, false, L, L, L, B, st, dccm, st, dA, st, m.I, 0.0f, alpha);
    m_bmm(ctx, false, true, L, L, L, A, st, dccm, st, dB, st, m.I, 0.0f, alpha);
  }

  MetalSlice dproj = arena.alloc<float>(rows * I2);
  MetalSlice dgp = arena.alloc<float>(rows * I2);
  {
    TriBwdParams bp{static_cast<uint32_t>(rows), static_cast<uint32_t>(I2),
                    m.interleaved ? 1u : 0u, (m.masked && mask.valid()) ? 1u : 0u};
    ctx.dispatch_1d("mosaic_trimul_merge_gate_bwd_f32", rows * I2, 256,
                    {{dab, 0}, {s.proj, 1}, {s.gate, 2}, {or_dummy(mask), 3}, {dproj, 4}, {dgp, 5}},
                    &bp, sizeof(bp), 6);
  }
  linear_bwd(ctx, m.proj, dproj, dxn, rows, true);
  linear_bwd(ctx, m.gate, dgp, dxn, rows, true);
  ln_bwd(ctx, m.lnIn, s.lnIn, dxn, dpair, rows, true);
}

// ---- SDPA (Zero-Atomic FP32)
inline void sdpa_fwd(MetalContext& ctx, const SdpaParams& sp,
                     const MetalSlice& Q, const MetalSlice& K, const MetalSlice& V,
                     const MetalSlice& bias0, const MetalSlice& bias1, const MetalSlice& key_mask,
                     const MetalSlice& O, const MetalSlice& lse) {
  uint32_t total_rows = sp.B * sp.H * sp.Q;
  uint32_t tg_sgs = 4;
  uint32_t groups = (total_rows + tg_sgs - 1) / tg_sgs;
  ctx.dispatch_grid("mosaic_sdpa_fwd_f32", groups, 1, 1, tg_sgs * 32, 1, 1,
                    {{Q, 0}, {K, 1}, {V, 2}, {or_dummy(bias0), 3}, {or_dummy(bias1), 4},
                     {or_dummy(key_mask), 5}, {O, 6}, {lse, 7}},
                    &sp, sizeof(sp), 8);
}

inline void sdpa_bwd(MetalContext& ctx, ChunkedArena& arena, const SdpaParams& sp,
                     const MetalSlice& Q, const MetalSlice& K, const MetalSlice& V,
                     const MetalSlice& O, const MetalSlice& dO,
                     const MetalSlice& bias0, const MetalSlice& key_mask,
                     const MetalSlice& lse,
                     const MetalSlice& dQ, const MetalSlice& dK, const MetalSlice& dV,
                     const MetalSlice& dbias0) {
  ArenaScope sc(arena);
  uint32_t total_rows = sp.B * sp.H * sp.Q;
  uint32_t total_cols = sp.B * sp.H * sp.K;
  MetalSlice dval = arena.alloc<float>(total_rows);
  uint32_t tg_sgs = 4;

  ctx.dispatch_grid("mosaic_sdpa_bwd_dq_f32", (total_rows + tg_sgs - 1) / tg_sgs, 1, 1, tg_sgs * 32, 1, 1,
                    {{Q, 0}, {K, 1}, {V, 2}, {O, 3}, {dO, 4}, {or_dummy(bias0), 5},
                     {or_dummy(key_mask), 6}, {lse, 7}, {dQ, 8}, {dval, 9}},
                    &sp, sizeof(sp), 10);

  ctx.dispatch_grid("mosaic_sdpa_bwd_dkv_f32", (total_cols + tg_sgs - 1) / tg_sgs, 1, 1, tg_sgs * 32, 1, 1,
                    {{Q, 0}, {K, 1}, {V, 2}, {dO, 3}, {or_dummy(bias0), 4},
                     {or_dummy(key_mask), 5}, {lse, 6}, {dval, 7}, {dK, 8}, {dV, 9}},
                    &sp, sizeof(sp), 10);

  if (dbias0.valid() && sp.has_bias0) {
    size_t n_bias = static_cast<size_t>(sp.H) * sp.Q * sp.K;
    ctx.dispatch_1d("mosaic_sdpa_bwd_dbias_f32", n_bias, 256,
                    {{Q, 0}, {K, 1}, {V, 2}, {dO, 3}, {bias0, 4},
                     {or_dummy(key_mask), 5}, {lse, 6}, {dval, 7}, {dbias0, 8}},
                    &sp, sizeof(sp), 9);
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
  MetalSlice xn, act, nb, q, k, v, gt, o, lse;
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

inline GridSave grid_fwd(MetalContext& ctx, ChunkedArena& arena, const MGridAttn& g, const MDialect& d,
                         const MetalSlice& pair, const MetalSlice& mask, const MetalSlice& maskT,
                         const MetalSlice& out, int n, const MetalSlice* resid_in, bool use_f16) {
  const size_t nn = static_cast<size_t>(n) * n;
  const int HD = g.H * g.D;
  GridSave s{};
  s.n = n;
  s.xn = arena.alloc<float>(nn * g.C);
  s.ln = ln_fwd(ctx, arena, g.ln, pair, s.xn, nn);
  s.nb = arena.alloc<float>(nn * g.H);
  {
    ArenaScope sc(arena);
    MetalSlice raw = arena.alloc<float>(nn * g.H);
    linear_fwd(ctx, arena, g.bias, s.xn, raw, nn, 0.0f, use_f16);
    GridBiasParams bp{static_cast<uint32_t>(n), static_cast<uint32_t>(g.H),
                      (g.transpose && d.swapTransposedBias) ? 1u : 0u, 0u};
    ctx.dispatch_1d("mosaic_grid_bias_f32", nn * g.H, 256, {{raw, 0}, {s.nb, 1}}, &bp, sizeof(bp), 2);
  }
  s.act = s.xn;
  if (g.transpose) {
    s.act = arena.alloc<float>(nn * g.C);
    m_swap01(ctx, s.xn, s.act, n, n, g.C, false);
  }
  s.q = arena.alloc<float>(nn * HD);
  s.k = arena.alloc<float>(nn * HD);
  s.v = arena.alloc<float>(nn * HD);
  s.gt = arena.alloc<float>(nn * HD);
  linear_fwd(ctx, arena, g.q, s.act, s.q, nn, 0.0f, use_f16);
  linear_fwd(ctx, arena, g.k, s.act, s.k, nn, 0.0f, use_f16);
  linear_fwd(ctx, arena, g.v, s.act, s.v, nn, 0.0f, use_f16);
  linear_fwd(ctx, arena, g.gate, s.act, s.gt, nn, 0.0f, use_f16);
  m_sigmoid(ctx, s.gt, nn * HD);

  s.o = arena.alloc<float>(nn * HD);
  SdpaParams sp = make_grid_sdpa(g, n);
  s.lse = arena.alloc<float>(static_cast<size_t>(sp.B) * sp.H * sp.Q);
  sdpa_fwd(ctx, sp, s.q, s.k, s.v, s.nb, MetalSlice{}, g.transpose ? maskT : mask, s.o, s.lse);

  ArenaScope sc(arena);
  MetalSlice og = arena.alloc<float>(nn * HD);
  m_mul(ctx, og, s.o, s.gt, nn * HD);
  if (!g.transpose || g.untransposedResidual) {
    if (!resid_in) {
      linear_fwd(ctx, arena, g.out, og, out, nn, 1.0f, use_f16);
    } else {
      linear_fwd(ctx, arena, g.out, og, out, nn, 0.0f, use_f16);
      m_add(ctx, out, *resid_in, nn * g.C);
    }
  } else {
    MetalSlice t = arena.alloc<float>(nn * g.C);
    linear_fwd(ctx, arena, g.out, og, t, nn, 0.0f, use_f16);
    if (resid_in) {
      ctx.copy(out, *resid_in, nn * g.C * sizeof(float));
      m_swap01(ctx, t, out, n, n, g.C, true);
    } else {
      m_swap01(ctx, t, out, n, n, g.C, true);
    }
  }
  return s;
}

inline void grid_bwd(MetalContext& ctx, ChunkedArena& arena, const MGridAttn& g, const MDialect& d,
                     const GridSave& s, const MetalSlice& mask, const MetalSlice& maskT,
                     const MetalSlice& dout, const MetalSlice& dpair) {
  ArenaScope sc(arena);
  const int n = s.n, HD = g.H * g.D;
  const size_t nn = static_cast<size_t>(n) * n;

  MetalSlice dy = dout;
  if (g.transpose && !g.untransposedResidual) {
    dy = arena.alloc<float>(nn * g.C);
    m_swap01(ctx, dout, dy, n, n, g.C, false);
  }
  MetalSlice dog = arena.alloc<float>(nn * HD);
  linear_bwd(ctx, g.out, dy, dog, nn, false);

  MetalSlice dO = arena.alloc<float>(nn * HD);
  MetalSlice dg = arena.alloc<float>(nn * HD);
  m_gate_bwd(ctx, dog, s.o, s.gt, dO, dg, nn * HD);

  MetalSlice dq = arena.alloc<float>(nn * HD);
  MetalSlice dk = arena.alloc<float>(nn * HD);
  MetalSlice dv = arena.alloc<float>(nn * HD);
  MetalSlice dnb = arena.alloc<float>(nn * g.H);
  SdpaParams sp = make_grid_sdpa(g, n);
  sdpa_bwd(ctx, arena, sp, s.q, s.k, s.v, s.o, dO, s.nb, g.transpose ? maskT : mask, s.lse, dq, dk, dv, dnb);

  MetalSlice dact = arena.alloc<float>(nn * g.C);
  linear_bwd(ctx, g.q, dq, dact, nn, false);
  linear_bwd(ctx, g.k, dk, dact, nn, true);
  linear_bwd(ctx, g.v, dv, dact, nn, true);
  linear_bwd(ctx, g.gate, dg, dact, nn, true);

  MetalSlice dxn = dact;
  if (g.transpose) {
    dxn = arena.alloc<float>(nn * g.C);
    m_swap01(ctx, dact, dxn, n, n, g.C, false);
  }
  MetalSlice draw = arena.alloc<float>(nn * g.H);
  {
    GridBiasParams bp{static_cast<uint32_t>(n), static_cast<uint32_t>(g.H),
                      (g.transpose && d.swapTransposedBias) ? 1u : 0u, 1u};
    ctx.dispatch_1d("mosaic_grid_bias_f32", nn * g.H, 256, {{draw, 0}, {dnb, 1}}, &bp, sizeof(bp), 2);
  }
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
  MetalSlice xn, pn, pl, q, k, v, gt, o, lse;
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

inline SingleSave single_fwd(MetalContext& ctx, ChunkedArena& arena, const MSingleAttn& a,
                             const MetalSlice& single, const MetalSlice& pair,
                             const MetalSlice& seqMask, const MetalSlice& out, int n, bool use_f16) {
  const size_t nn = static_cast<size_t>(n) * n;
  const int HD = a.H * a.D;
  SingleSave s{};
  s.n = n;
  s.pn = arena.alloc<float>(nn * a.Cz);
  s.pln = ln_fwd(ctx, arena, a.pairLn, pair, s.pn, nn);
  s.pl = arena.alloc<float>(nn * a.H);
  {
    ArenaScope sc(arena);
    MetalSlice raw = arena.alloc<float>(nn * a.H);
    linear_fwd(ctx, arena, a.pairProj, s.pn, raw, nn, 0.0f, use_f16);
    GridBiasParams bp{static_cast<uint32_t>(n), static_cast<uint32_t>(a.H), 0u, 0u};
    ctx.dispatch_1d("mosaic_grid_bias_f32", nn * a.H, 256, {{raw, 0}, {s.pl, 1}}, &bp, sizeof(bp), 2);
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
  if (a.gateConst != 0.0f) m_add_const(ctx, s.gt, a.gateConst, static_cast<size_t>(n) * HD);
  m_sigmoid(ctx, s.gt, static_cast<size_t>(n) * HD);

  s.o = arena.alloc<float>(static_cast<size_t>(n) * HD);
  SdpaParams sp = make_single_sdpa(a, n);
  s.lse = arena.alloc<float>(static_cast<size_t>(sp.B) * sp.H * sp.Q);
  sdpa_fwd(ctx, sp, s.q, s.k, s.v, s.pl, MetalSlice{}, seqMask, s.o, s.lse);

  ArenaScope sc(arena);
  MetalSlice og = arena.alloc<float>(static_cast<size_t>(n) * HD);
  m_mul(ctx, og, s.o, s.gt, static_cast<size_t>(n) * HD);
  linear_fwd(ctx, arena, a.out, og, out, n, 1.0f, use_f16);
  return s;
}

inline void single_bwd(MetalContext& ctx, ChunkedArena& arena, const MSingleAttn& a,
                       const SingleSave& s, const MetalSlice& seqMask,
                       const MetalSlice& dout, const MetalSlice& dsingle, const MetalSlice& dpair) {
  ArenaScope sc(arena);
  const int n = s.n, HD = a.H * a.D;
  const size_t nn = static_cast<size_t>(n) * n;

  MetalSlice dog = arena.alloc<float>(static_cast<size_t>(n) * HD);
  linear_bwd(ctx, a.out, dout, dog, n, false);
  MetalSlice dO = arena.alloc<float>(static_cast<size_t>(n) * HD);
  MetalSlice dg = arena.alloc<float>(static_cast<size_t>(n) * HD);
  m_gate_bwd(ctx, dog, s.o, s.gt, dO, dg, static_cast<size_t>(n) * HD);

  MetalSlice dq = arena.alloc<float>(static_cast<size_t>(n) * HD);
  MetalSlice dk = arena.alloc<float>(static_cast<size_t>(n) * HD);
  MetalSlice dv = arena.alloc<float>(static_cast<size_t>(n) * HD);
  MetalSlice dpl = arena.alloc<float>(nn * a.H);
  SdpaParams sp = make_single_sdpa(a, n);
  sdpa_bwd(ctx, arena, sp, s.q, s.k, s.v, s.o, dO, s.pl, seqMask, s.lse, dq, dk, dv, dpl);

  MetalSlice dxn = arena.alloc<float>(static_cast<size_t>(n) * a.C);
  linear_bwd(ctx, a.q, dq, dxn, n, false);
  linear_bwd(ctx, a.k, dk, dxn, n, true);
  linear_bwd(ctx, a.v, dv, dxn, n, true);
  linear_bwd(ctx, a.gate, dg, dxn, n, true);
  ln_bwd(ctx, a.ln, s.ln, dxn, dsingle, n, true);

  MetalSlice draw = arena.alloc<float>(nn * a.H);
  {
    GridBiasParams bp{static_cast<uint32_t>(n), static_cast<uint32_t>(a.H), 0u, 1u};
    ctx.dispatch_1d("mosaic_grid_bias_f32", nn * a.H, 256, {{draw, 0}, {dpl, 1}}, &bp, sizeof(bp), 2);
  }
  MetalSlice dpn = arena.alloc<float>(nn * a.Cz);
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
  MetalSlice p1, p2, p3, p4, pair5, s1;
  TriMulSave tOut, tIn;
  GridSave g1, g2;
  GtSave pt, st;
  SingleSave sa;
  int n = 0;
};

inline PairformerSave pairformer_fwd(MetalContext& ctx, ChunkedArena& arena, MPairformer& b, const MDialect& d,
                                     const MetalSlice& pair, const MetalSlice& single,
                                     const MetalSlice& pairMask, const MetalSlice& maskT,
                                     const MetalSlice& seqMask,
                                     const MetalSlice& pairOut, const MetalSlice& singleOut,
                                     int n, bool use_f16) {
  const int Cz = b.triOut.C;
  const size_t nn = static_cast<size_t>(n) * n;
  PairformerSave s{};
  s.n = n;
  b.triOut.divideByLength = b.triIn.divideByLength = d.divideByLength;

  if (b.parallel) {
    MetalSlice u = arena.alloc<float>(nn * Cz);
    MetalSlice acc = arena.clone_f32(ctx, pair, nn * Cz);
    s.tOut = trimul_fwd(ctx, arena, b.triOut, pair, pairMask, u, n, nullptr, use_f16);
    m_add(ctx, acc, u, nn * Cz);
    s.tIn = trimul_fwd(ctx, arena, b.triIn, pair, pairMask, u, n, nullptr, use_f16);
    m_add(ctx, acc, u, nn * Cz);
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
  ctx.copy(pairOut, s.pair5, nn * Cz * sizeof(float));
  if (!b.hasSingle) return s;

  const int Cs = b.single.C;
  s.s1 = arena.clone_f32(ctx, single, static_cast<size_t>(n) * Cs);
  s.sa = single_fwd(ctx, arena, b.single, single, b.parallel ? pair : s.pair5, seqMask, s.s1, n, use_f16);
  ctx.copy(singleOut, s.s1, static_cast<size_t>(n) * Cs * sizeof(float));
  s.st = gt_fwd(ctx, arena, b.singleTrans, b.parallel ? single : s.s1, singleOut, n, 1.0f, use_f16);
  return s;
}

inline void pairformer_bwd(MetalContext& ctx, ChunkedArena& arena, const MPairformer& b, const MDialect& d,
                           const PairformerSave& s, const MetalSlice& pairMask, const MetalSlice& maskT,
                           const MetalSlice& seqMask, const MetalSlice& dpairOut, const MetalSlice& dsingleOut,
                           const MetalSlice& dpair, const MetalSlice& dsingle) {
  const int n = s.n, Cz = b.triOut.C;
  const size_t nn = static_cast<size_t>(n) * n;
  MetalSlice dp = arena.clone_f32(ctx, dpairOut, nn * Cz);

  if (b.parallel) {
    MetalSlice dIn = arena.clone_f32(ctx, dpairOut, nn * Cz);
    if (b.hasSingle) {
      const int Cs = b.single.C;
      MetalSlice ds = arena.clone_f32(ctx, dsingleOut, static_cast<size_t>(n) * Cs);
      gt_bwd(ctx, arena, b.singleTrans, s.st, dsingleOut, ds);
      single_bwd(ctx, arena, b.single, s.sa, seqMask, dsingleOut, ds, dIn);
      ctx.copy(dsingle, ds, static_cast<size_t>(n) * Cs * sizeof(float));
    }
    gt_bwd(ctx, arena, b.pairTrans, s.pt, dp, dIn);
    if (b.hasGrid) {
      grid_bwd(ctx, arena, b.grid2, d, s.g2, pairMask, maskT, dp, dIn);
      grid_bwd(ctx, arena, b.grid1, d, s.g1, pairMask, maskT, dp, dIn);
    }
    trimul_bwd(ctx, arena, b.triIn, s.tIn, pairMask, dp, dIn);
    trimul_bwd(ctx, arena, b.triOut, s.tOut, pairMask, dp, dIn);
    ctx.copy(dpair, dIn, nn * Cz * sizeof(float));
    return;
  }

  if (b.hasSingle) {
    const int Cs = b.single.C;
    MetalSlice ds = arena.clone_f32(ctx, dsingleOut, static_cast<size_t>(n) * Cs);
    gt_bwd(ctx, arena, b.singleTrans, s.st, dsingleOut, ds);
    {
      ArenaScope sc(arena);
      MetalSlice dsa = arena.clone_f32(ctx, ds, static_cast<size_t>(n) * Cs);
      single_bwd(ctx, arena, b.single, s.sa, seqMask, dsa, ds, dp);
    }
    ctx.copy(dsingle, ds, static_cast<size_t>(n) * Cs * sizeof(float));
  }
  {
    ArenaScope sc(arena);
    MetalSlice du = arena.clone_f32(ctx, dp, nn * Cz);
    gt_bwd(ctx, arena, b.pairTrans, s.pt, du, dp);
  }
  if (b.hasGrid) {
    {
      ArenaScope sc(arena);
      MetalSlice du = arena.clone_f32(ctx, dp, nn * Cz);
      grid_bwd(ctx, arena, b.grid2, d, s.g2, pairMask, maskT, du, dp);
    }
    {
      ArenaScope sc(arena);
      MetalSlice du = arena.clone_f32(ctx, dp, nn * Cz);
      grid_bwd(ctx, arena, b.grid1, d, s.g1, pairMask, maskT, du, dp);
    }
  }
  {
    ArenaScope sc(arena);
    MetalSlice du = arena.clone_f32(ctx, dp, nn * Cz);
    trimul_bwd(ctx, arena, b.triIn, s.tIn, pairMask, du, dp);
  }
  {
    ArenaScope sc(arena);
    MetalSlice du = arena.clone_f32(ctx, dp, nn * Cz);
    trimul_bwd(ctx, arena, b.triOut, s.tOut, pairMask, du, dp);
  }
  ctx.copy(dpair, dp, nn * Cz * sizeof(float));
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
  MetalSlice xn, lm, rm, norm;
  int S = 0, L = 0;
  bool factored = false;
};

inline OpmSave opm_fwd(MetalContext& ctx, ChunkedArena& arena, const MOpm& m,
                       const MetalSlice& msa, const MetalSlice& msaMask,
                       const MetalSlice& pair, int S, int L, bool use_f16, bool allow_factored = true) {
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
    m_row_mask(ctx, s.lm, msaMask, rows, m.O);
    m_row_mask(ctx, s.rm, msaMask, rows, m.O);
  }
  s.norm = arena.alloc<float>(pr);
  {
    OpmNormParams np{static_cast<uint32_t>(S), static_cast<uint32_t>(L),
                     (m.biasAfterNorm || m.clampCount) ? 1u : 0u, 0u};
    ctx.dispatch_1d("mosaic_opm_norm_f32", pr, 256, {{msaMask, 0}, {s.norm, 1}}, &np, sizeof(np), 2);
  }

  ArenaScope sc(arena);
  MetalSlice act = arena.alloc<float>(pr * m.Cz);
  s.factored = allow_factored && (S >= 1 && S <= 16);
  if (s.factored) {
    // Factored frozen-weight OPM: act[i, j, z] = sum_{s, c} lm[s, i, c] * (sum_e rm[s, j, e] * wo[c, e, z])
    MetalSlice wt = arena.alloc<float>(static_cast<size_t>(OO) * m.Cz);
    {
      OpmTransWoParams tp{static_cast<uint32_t>(m.O), static_cast<uint32_t>(m.Cz), 0, 0};
      ctx.dispatch_1d("mosaic_opm_transpose_wo_f32", static_cast<size_t>(OO) * m.Cz, 256,
                      {{m.wo.w, 0}, {wt, 1}}, &tp, sizeof(tp), 2);
    }
    MetalSlice U = arena.alloc<float>(rows * m.O * m.Cz);
    m_gemm(ctx, false, false, static_cast<int>(rows), m.O * m.Cz, m.O, s.rm, wt, U);
    MetalSlice T = arena.alloc<float>(rows * m.O * m.Cz);
    {
      OpmPermUParams pp{static_cast<uint32_t>(S), static_cast<uint32_t>(L),
                        static_cast<uint32_t>(m.O), static_cast<uint32_t>(m.Cz), 0u, 0u};
      ctx.dispatch_1d("mosaic_opm_permute_u_f32", rows * m.O * m.Cz, 256, {{U, 0}, {T, 1}}, &pp, sizeof(pp), 2);
    }
    MetalSlice Lt = s.lm;
    if (S > 1) {
      Lt = arena.alloc<float>(rows * m.O);
      m_swap01(ctx, s.lm, Lt, S, L, m.O, false);
    }
    m_gemm(ctx, false, false, L, L * m.Cz, S * m.O, Lt, T, act);
  } else {
    const int LO = L * m.O;
    MetalSlice o2 = arena.alloc<float>(static_cast<size_t>(LO) * LO);
    m_gemm(ctx, true, false, LO, LO, S, s.lm, s.rm, o2);
    MetalSlice op = arena.alloc<float>(pr * OO);
    {
      OuterPairParams op_p{static_cast<uint32_t>(L), static_cast<uint32_t>(m.O), 0u, 0u};
      ctx.dispatch_1d("mosaic_outer_to_pair_f32", pr * OO, 256, {{o2, 0}, {op, 1}}, &op_p, sizeof(op_p), 2);
    }
    m_gemm(ctx, false, false, static_cast<int>(pr), m.Cz, OO, op, m.wo.w, act);
  }

  if (m.biasAfterNorm) {
    DivRowsParams dp{static_cast<uint32_t>(pr), static_cast<uint32_t>(m.Cz), 0u, 0u};
    ctx.dispatch_1d("mosaic_div_rows_f32", pr * m.Cz, 256, {{act, 0}, {s.norm, 1}, {dummy_slice(), 2}}, &dp, sizeof(dp), 3);
    if (m.bo.w.valid()) m_bias_add(ctx, act, m.bo.w, pr, m.Cz);
    m_add(ctx, pair, act, pr * m.Cz);
  } else {
    if (m.bo.w.valid()) m_bias_add(ctx, act, m.bo.w, pr, m.Cz);
    DivRowsParams dp{static_cast<uint32_t>(pr), static_cast<uint32_t>(m.Cz), 1u, 0u};
    ctx.dispatch_1d("mosaic_div_rows_f32", pr * m.Cz, 256, {{act, 0}, {s.norm, 1}, {pair, 2}}, &dp, sizeof(dp), 3);
  }
  return s;
}

inline void opm_bwd(MetalContext& ctx, ChunkedArena& arena, const MOpm& m,
                    const OpmSave& s, const MetalSlice& msaMask,
                    const MetalSlice& dpair, const MetalSlice& dmsa) {
  ArenaScope sc(arena);
  const int S = s.S, L = s.L, OO = m.O * m.O;
  const size_t rows = static_cast<size_t>(S) * L;
  const size_t pr = static_cast<size_t>(L) * L;

  MetalSlice dact = arena.clone_f32(ctx, dpair, pr * m.Cz);
  {
    DivRowsParams dp{static_cast<uint32_t>(pr), static_cast<uint32_t>(m.Cz), 0u, 0u};
    ctx.dispatch_1d("mosaic_div_rows_f32", pr * m.Cz, 256, {{dact, 0}, {s.norm, 1}, {dummy_slice(), 2}}, &dp, sizeof(dp), 3);
  }

  MetalSlice dlm = arena.alloc<float>(rows * m.O);
  MetalSlice drm = arena.alloc<float>(rows * m.O);
  if (s.factored) {
    MetalSlice wt = arena.alloc<float>(static_cast<size_t>(OO) * m.Cz);
    {
      OpmTransWoParams tp{static_cast<uint32_t>(m.O), static_cast<uint32_t>(m.Cz), 0, 0};
      ctx.dispatch_1d("mosaic_opm_transpose_wo_f32", static_cast<size_t>(OO) * m.Cz, 256,
                      {{m.wo.w, 0}, {wt, 1}}, &tp, sizeof(tp), 2);
    }
    MetalSlice U = arena.alloc<float>(rows * m.O * m.Cz);
    m_gemm(ctx, false, false, static_cast<int>(rows), m.O * m.Cz, m.O, s.rm, wt, U);
    MetalSlice T = arena.alloc<float>(rows * m.O * m.Cz);
    {
      OpmPermUParams pp{static_cast<uint32_t>(S), static_cast<uint32_t>(L),
                        static_cast<uint32_t>(m.O), static_cast<uint32_t>(m.Cz), 0u, 0u};
      ctx.dispatch_1d("mosaic_opm_permute_u_f32", rows * m.O * m.Cz, 256, {{U, 0}, {T, 1}}, &pp, sizeof(pp), 2);
    }
    MetalSlice Lt = s.lm;
    if (S > 1) {
      Lt = arena.alloc<float>(rows * m.O);
      m_swap01(ctx, s.lm, Lt, S, L, m.O, false);
    }
    // dLt = dact[L, L*Cz] @ T[S*O, L*Cz]^T
    if (S == 1) {
      m_gemm(ctx, false, true, L, S * m.O, L * m.Cz, dact, T, dlm);
    } else {
      MetalSlice dLt = arena.alloc<float>(rows * m.O);
      m_gemm(ctx, false, true, L, S * m.O, L * m.Cz, dact, T, dLt);
      m_swap01(ctx, dLt, dlm, L, S, m.O, false);
    }
    // dT[S*O, L*Cz] = Lt[L, S*O]^T @ dact[L, L*Cz]
    MetalSlice dT = arena.alloc<float>(rows * m.O * m.Cz);
    m_gemm(ctx, true, false, S * m.O, L * m.Cz, L, Lt, dact, dT);
    MetalSlice dU = U;
    {
      OpmPermUParams pp{static_cast<uint32_t>(S), static_cast<uint32_t>(L),
                        static_cast<uint32_t>(m.O), static_cast<uint32_t>(m.Cz), 1u, 0u};
      ctx.dispatch_1d("mosaic_opm_permute_u_f32", rows * m.O * m.Cz, 256, {{dT, 0}, {dU, 1}}, &pp, sizeof(pp), 2);
    }
    m_gemm(ctx, false, true, static_cast<int>(rows), m.O, m.O * m.Cz, dU, wt, drm);
  } else {
    MetalSlice dop = arena.alloc<float>(pr * OO);
    m_gemm(ctx, false, true, static_cast<int>(pr), OO, m.Cz, dact, m.wo.w, dop);
    const int LO = L * m.O;
    MetalSlice do2 = arena.alloc<float>(static_cast<size_t>(LO) * LO);
    {
      OuterPairParams op_p{static_cast<uint32_t>(L), static_cast<uint32_t>(m.O), 1u, 0u};
      ctx.dispatch_1d("mosaic_outer_to_pair_f32", pr * OO, 256, {{dop, 0}, {do2, 1}}, &op_p, sizeof(op_p), 2);
    }
    m_gemm(ctx, false, true, S, LO, LO, s.rm, do2, dlm);
    m_gemm(ctx, false, false, S, LO, LO, s.lm, do2, drm);
  }

  if (msaMask.valid()) {
    m_row_mask(ctx, dlm, msaMask, rows, m.O);
    m_row_mask(ctx, drm, msaMask, rows, m.O);
  }
  MetalSlice dxn = arena.alloc<float>(rows * m.C);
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
  MetalSlice xn, pn, w, vh, oh, g, km;
  int S = 0, n = 0;
};

inline PwaSave pwa_fwd(MetalContext& ctx, ChunkedArena& arena, const MPwa& a,
                       const MetalSlice& msa, const MetalSlice& msaMask, const MetalSlice& seqMask,
                       const MetalSlice& pair, const MetalSlice& msaOut, int S, int n, bool use_f16) {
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
    m_fill(ctx, s.km, 1.0f, n);
  } else if (a.chaiMask) {
    ctx.copy(s.km, seqMask, static_cast<size_t>(n) * sizeof(float));
  } else {
    PwaCovParams cp{static_cast<uint32_t>(S), static_cast<uint32_t>(n), 0, 0};
    ctx.dispatch_1d("mosaic_pwa_coverage_f32", n, 256, {{msaMask, 0}, {s.km, 1}}, &cp, sizeof(cp), 2);
  }
  s.w = arena.alloc<float>(static_cast<size_t>(a.H) * nn);
  {
    ArenaScope sc(arena);
    MetalSlice flat = arena.alloc<float>(nn * a.H);
    linear_fwd(ctx, arena, a.logits, s.pn, flat, nn, 0.0f, use_f16);
    PwaWeightParams wp{static_cast<uint32_t>(n), static_cast<uint32_t>(a.H), 0, 0};
    uint32_t tg_sgs = 8;
    uint32_t total_r = static_cast<uint32_t>(a.H * n);
    ctx.dispatch_grid("mosaic_pwa_weights_fwd_f32", (total_r + tg_sgs - 1) / tg_sgs, 1, 1, tg_sgs * 32, 1, 1,
                      {{flat, 0}, {s.km, 1}, {s.w, 2}}, &wp, sizeof(wp), 3);
  }
  s.vh = arena.alloc<float>(rows * HD);
  s.oh = arena.alloc<float>(rows * HD);
  s.g = arena.alloc<float>(rows * HD);
  ArenaScope sc(arena);
  MetalSlice v = arena.alloc<float>(rows * HD);
  linear_fwd(ctx, arena, a.v, s.xn, v, rows, 0.0f, use_f16);
  if (a.chaiMask) m_row_mask(ctx, v, msaMask, rows, HD);
  {
    PwaHeadsParams hp{static_cast<uint32_t>(S), static_cast<uint32_t>(n),
                      static_cast<uint32_t>(a.H), static_cast<uint32_t>(a.D), 0u, 0u};
    ctx.dispatch_1d("mosaic_pwa_heads_f32", rows * HD, 256, {{v, 0}, {s.vh, 1}}, &hp, sizeof(hp), 2);
  }
  const int SD = S * a.D;
  m_bmm(ctx, false, false, n, SD, n, s.w, nn, s.vh, static_cast<size_t>(n) * SD, s.oh, static_cast<size_t>(n) * SD, a.H);
  linear_fwd(ctx, arena, a.gate, s.xn, s.g, rows, 0.0f, use_f16);
  m_sigmoid(ctx, s.g, rows * HD);
  MetalSlice o = arena.alloc<float>(rows * HD);
  {
    PwaHeadsParams hp{static_cast<uint32_t>(S), static_cast<uint32_t>(n),
                      static_cast<uint32_t>(a.H), static_cast<uint32_t>(a.D), 1u, 0u};
    ctx.dispatch_1d("mosaic_pwa_heads_f32", rows * HD, 256, {{s.oh, 0}, {o, 1}}, &hp, sizeof(hp), 2);
  }
  m_mul(ctx, o, o, s.g, rows * HD);
  linear_fwd(ctx, arena, a.out, o, msaOut, rows, 1.0f, use_f16);
  return s;
}

inline void pwa_bwd(MetalContext& ctx, ChunkedArena& arena, const MPwa& a,
                    const PwaSave& s, const MetalSlice& msaMask,
                    const MetalSlice& dout, const MetalSlice& dmsa, const MetalSlice& dpair) {
  ArenaScope sc(arena);
  const int S = s.S, n = s.n, HD = a.H * a.D, SD = S * a.D;
  const size_t rows = static_cast<size_t>(S) * n;
  const size_t nn = static_cast<size_t>(n) * n;

  MetalSlice o = arena.alloc<float>(rows * HD);
  {
    PwaHeadsParams hp{static_cast<uint32_t>(S), static_cast<uint32_t>(n),
                      static_cast<uint32_t>(a.H), static_cast<uint32_t>(a.D), 1u, 0u};
    ctx.dispatch_1d("mosaic_pwa_heads_f32", rows * HD, 256, {{s.oh, 0}, {o, 1}}, &hp, sizeof(hp), 2);
  }
  MetalSlice dog = arena.alloc<float>(rows * HD);
  linear_bwd(ctx, a.out, dout, dog, rows, false);
  MetalSlice dO = arena.alloc<float>(rows * HD);
  MetalSlice dg = arena.alloc<float>(rows * HD);
  m_gate_bwd(ctx, dog, o, s.g, dO, dg, rows * HD);
  MetalSlice dxn = arena.alloc<float>(rows * a.Cm);
  linear_bwd(ctx, a.gate, dg, dxn, rows, false);

  MetalSlice doh = arena.alloc<float>(rows * HD);
  {
    PwaHeadsParams hp{static_cast<uint32_t>(S), static_cast<uint32_t>(n),
                      static_cast<uint32_t>(a.H), static_cast<uint32_t>(a.D), 0u, 0u};
    ctx.dispatch_1d("mosaic_pwa_heads_f32", rows * HD, 256, {{dO, 0}, {doh, 1}}, &hp, sizeof(hp), 2);
  }
  MetalSlice dw = arena.alloc<float>(static_cast<size_t>(a.H) * nn);
  MetalSlice dvh = arena.alloc<float>(rows * HD);
  m_bmm(ctx, false, true, n, n, SD, doh, static_cast<size_t>(n) * SD, s.vh, static_cast<size_t>(n) * SD, dw, nn, a.H);
  m_bmm(ctx, true, false, n, SD, n, s.w, nn, doh, static_cast<size_t>(n) * SD, dvh, static_cast<size_t>(n) * SD, a.H);

  MetalSlice dv = arena.alloc<float>(rows * HD);
  {
    PwaHeadsParams hp{static_cast<uint32_t>(S), static_cast<uint32_t>(n),
                      static_cast<uint32_t>(a.H), static_cast<uint32_t>(a.D), 1u, 0u};
    ctx.dispatch_1d("mosaic_pwa_heads_f32", rows * HD, 256, {{dvh, 0}, {dv, 1}}, &hp, sizeof(hp), 2);
  }
  if (a.chaiMask) m_row_mask(ctx, dv, msaMask, rows, HD);
  linear_bwd(ctx, a.v, dv, dxn, rows, true);
  ln_bwd(ctx, a.ln, s.ln, dxn, dmsa, rows, true);

  MetalSlice dflat = arena.alloc<float>(nn * a.H);
  {
    PwaWeightParams wp{static_cast<uint32_t>(n), static_cast<uint32_t>(a.H), 0, 0};
    uint32_t tg_sgs = 8;
    uint32_t total_r = static_cast<uint32_t>(a.H * n);
    ctx.dispatch_grid("mosaic_pwa_weights_bwd_f32", (total_r + tg_sgs - 1) / tg_sgs, 1, 1, tg_sgs * 32, 1, 1,
                      {{dw, 0}, {s.w, 1}, {dflat, 2}}, &wp, sizeof(wp), 3);
  }
  MetalSlice dpn = arena.alloc<float>(nn * a.Cz);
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
  MetalSlice pairA, msaA;
  int S = 0, n = 0;
};

inline MsaSave msa_fwd(MetalContext& ctx, ChunkedArena& arena, MMsaBlock& b, const MDialect& d,
                       const MetalSlice& msa, const MetalSlice& pair,
                       const MetalSlice& msaMask, const MetalSlice& pairMask, const MetalSlice& maskT,
                       const MetalSlice& seqMask, const MetalSlice& msaOut, const MetalSlice& pairOut,
                       int S, int n, bool use_f16, bool allow_factored_opm = true) {
  const int Cz = b.pairHalf.triOut.C, Cm = b.att.Cm;
  const size_t rows = static_cast<size_t>(S) * n;
  const size_t nn = static_cast<size_t>(n) * n;
  MsaSave s{};
  s.S = S;
  s.n = n;
  MetalSlice p = arena.clone_f32(ctx, pair, nn * Cz);
  if (!b.updateFirst) s.opm = opm_fwd(ctx, arena, b.opm, msa, msaMask, p, S, n, use_f16, allow_factored_opm);
  s.pairA = p;
  s.msaA = arena.clone_f32(ctx, msa, rows * Cm);
  s.att = pwa_fwd(ctx, arena, b.att, msa, msaMask, seqMask, b.updateFirst ? pair : p, s.msaA, S, n, use_f16);
  ctx.copy(msaOut, s.msaA, rows * Cm * sizeof(float));
  s.tr = gt_fwd(ctx, arena, b.trans, s.msaA, msaOut, rows, 1.0f, use_f16);
  if (b.updateFirst) s.opm = opm_fwd(ctx, arena, b.opm, msaOut, msaMask, p, S, n, use_f16, allow_factored_opm);
  s.ph = pairformer_fwd(ctx, arena, b.pairHalf, d, p, MetalSlice{}, pairMask, maskT, seqMask,
                        pairOut, MetalSlice{}, n, use_f16);
  return s;
}

inline void msa_bwd(MetalContext& ctx, ChunkedArena& arena, const MMsaBlock& b, const MDialect& d,
                    const MsaSave& s, const MetalSlice& msaMask, const MetalSlice& pairMask,
                    const MetalSlice& maskT, const MetalSlice& seqMask,
                    const MetalSlice& dmsaOut, const MetalSlice& dpairOut,
                    const MetalSlice& dmsa, const MetalSlice& dpair) {
  const int S = s.S, n = s.n, Cz = b.pairHalf.triOut.C, Cm = b.att.Cm;
  const size_t rows = static_cast<size_t>(S) * n;
  const size_t nn = static_cast<size_t>(n) * n;
  MetalSlice dm = arena.clone_f32(ctx, dmsaOut, rows * Cm);
  MetalSlice dp = arena.alloc<float>(nn * Cz);

  pairformer_bwd(ctx, arena, b.pairHalf, d, s.ph, pairMask, maskT, seqMask, dpairOut, MetalSlice{}, dp, MetalSlice{});
  if (b.updateFirst) opm_bwd(ctx, arena, b.opm, s.opm, msaMask, dp, dm);
  {
    ArenaScope sc(arena);
    MetalSlice du = arena.clone_f32(ctx, dm, rows * Cm);
    gt_bwd(ctx, arena, b.trans, s.tr, du, dm);
  }
  {
    ArenaScope sc(arena);
    MetalSlice du = arena.clone_f32(ctx, dm, rows * Cm);
    pwa_bwd(ctx, arena, b.att, s.att, msaMask, du, dm, dp);
  }
  if (!b.updateFirst) opm_bwd(ctx, arena, b.opm, s.opm, msaMask, dp, dm);
  ctx.copy(dmsa, dm, rows * Cm * sizeof(float));
  ctx.copy(dpair, dp, nn * Cz * sizeof(float));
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
  MetalSlice idx;
  MetalSlice mask;
  int count = 0;
};

inline void m_gather(MetalContext& ctx, const MGather& g, const MetalSlice& src, const MetalSlice& out,
                     int C, uint32_t clamp_len = 0) {
  GatherParams p{static_cast<uint32_t>(g.count), static_cast<uint32_t>(C), clamp_len, 0};
  ctx.dispatch_1d("mosaic_gather_f32", static_cast<size_t>(g.count) * C, 256,
                  {{g.idx, 0}, {g.mask, 1}, {src, 2}, {out, 3}}, &p, sizeof(p), 4);
}

inline void ada_ln_fwd(MetalContext& ctx, ChunkedArena& arena, const MAdaLn& a,
                       const MetalSlice& x, const MetalSlice& cond, const MetalSlice& out, size_t rows) {
  ArenaScope sc(arena);
  MetalSlice xn = arena.alloc<float>(rows * a.C);
  ln_fwd(ctx, arena, a.xNorm, x, xn, rows);
  MetalSlice cn = arena.alloc<float>(rows * a.Cc);
  ln_fwd(ctx, arena, a.cNorm, cond, cn, rows);
  MetalSlice sig = arena.alloc<float>(rows * a.C);
  MetalSlice sh = arena.alloc<float>(rows * a.C);
  linear_fwd(ctx, arena, a.scale, cn, sig, rows, 0.0f, false);
  linear_fwd(ctx, arena, a.shift, cn, sh, rows, 0.0f, false);
  AdaCombParams ap{static_cast<uint32_t>(rows * a.C), 1.0f, 0u, 0u};
  ctx.dispatch_1d("mosaic_ada_combine_f32", rows * a.C, 256, {{xn, 0}, {sig, 1}, {sh, 2}, {out, 3}}, &ap, sizeof(ap), 4);
}

inline void ada_zero_fwd(MetalContext& ctx, ChunkedArena& arena, const MAdaZero& z,
                         const MetalSlice& y, const MetalSlice& cond, const MetalSlice& out, size_t rows) {
  ArenaScope sc(arena);
  const int C = z.proj.N;
  MetalSlice pr = arena.alloc<float>(rows * C);
  if (z.identity) ctx.copy(pr, y, rows * C * sizeof(float));
  else linear_fwd(ctx, arena, z.proj, y, pr, rows, 0.0f, false);
  if (z.mult != 1.0f) m_scale(ctx, pr, z.mult, rows * C);
  MetalSlice g = arena.alloc<float>(rows * C);
  linear_fwd(ctx, arena, z.gate, cond, g, rows, 0.0f, false);
  m_sigmoid(ctx, g, rows * C);
  MetalSlice t = arena.alloc<float>(rows * C);
  m_mul(ctx, t, pr, g, rows * C);
  m_add(ctx, out, t, rows * C);
}

struct MAtomBatch {
  int tokens = 0, dense = 0, subsets = 0, Q = 32, K = 128;
  MGather t2q, q2k, q2t;
  MetalSlice refPos, refMask, refCharge, uid, refElement, nameChars;
};

inline void enc_forward_static(MetalContext& ctx, ChunkedArena& arena, const MDiffEncoder& e,
                               const MAtomBatch& b, const MetalSlice& tokenAct) {
  ArenaScope sc(arena);
  const int C = e.C, Cp = e.Cp, n = b.tokens;
  const size_t atoms = static_cast<size_t>(n) * b.dense;
  const size_t Rq = static_cast<size_t>(b.subsets) * b.Q;
  const size_t Rk = static_cast<size_t>(b.subsets) * b.K;
  const size_t rows = Rq * b.K;

  MetalSlice cond = arena.alloc<float>(atoms * C);
  {
    PerAtomParams pp{static_cast<uint32_t>(atoms), static_cast<uint32_t>(C),
                     e.hasBias ? 1u : 0u, e.rawCharge ? 1u : 0u};
    ctx.dispatch_1d("mosaic_per_atom_fwd_f32", atoms * C, 256,
                    {{b.refPos, 0}, {b.refMask, 1}, {b.refElement, 2}, {b.refCharge, 3}, {b.nameChars, 4},
                     {e.wPos.w, 5}, {e.wMask.w, 6}, {e.wElem.w, 7}, {e.wCharge.w, 8}, {e.wName.w, 9},
                     {or_dummy(e.bias.w), 10}, {cond, 11}},
                    &pp, sizeof(pp), 12);
  }
  MetalSlice qMask = arena.alloc<float>(Rq);
  m_gather(ctx, b.t2q, b.refMask, qMask, 1);
  MetalSlice qCond = arena.alloc<float>(Rq * C);
  m_gather(ctx, b.t2q, cond, qCond, C);
  m_row_mask(ctx, qCond, qMask, Rq, C);
  MetalSlice kCond = arena.alloc<float>(Rk * C);
  m_gather(ctx, b.q2k, qCond, kCond, C);
  MetalSlice kMask = arena.alloc<float>(Rk);
  m_gather(ctx, b.q2k, qMask, kMask, 1);

  MetalSlice rq = arena.alloc<float>(Rq * C);
  MetalSlice rk = arena.alloc<float>(Rk * C);
  m_relu(ctx, rq, qCond, Rq * C);
  m_relu(ctx, rk, kCond, Rk * C);
  MetalSlice rowP = arena.alloc<float>(Rq * Cp);
  MetalSlice colP = arena.alloc<float>(Rk * Cp);
  linear_fwd(ctx, arena, e.row, rq, rowP, Rq, 0.0f, false);
  linear_fwd(ctx, arena, e.col, rk, colP, Rk, 0.0f, false);

  MetalSlice qPos = arena.alloc<float>(Rq * 3);
  m_gather(ctx, b.t2q, b.refPos, qPos, 3);
  MetalSlice kPos = arena.alloc<float>(Rk * 3);
  m_gather(ctx, b.q2k, qPos, kPos, 3);
  MetalSlice qUid = arena.alloc<float>(Rq);
  m_gather(ctx, b.t2q, b.uid, qUid, 1);
  MetalSlice kUid = arena.alloc<float>(Rk);
  if (e.keysUidFromQueries) m_gather(ctx, b.q2k, qUid, kUid, 1);
  else m_gather(ctx, b.q2k, b.uid, kUid, 1, static_cast<uint32_t>(atoms));

  MetalSlice pair0 = arena.alloc<float>(rows * Cp);
  {
    AtomPairParams ap{static_cast<uint32_t>(b.subsets), static_cast<uint32_t>(b.Q),
                      static_cast<uint32_t>(b.K), static_cast<uint32_t>(Cp),
                      e.maskPaddedKeys ? 1u : 0u, 0u};
    ctx.dispatch_1d("mosaic_atom_pair_fwd_f32", rows * Cp, 256,
                    {{rowP, 0}, {colP, 1}, {qPos, 2}, {kPos, 3}, {qUid, 4}, {kUid, 5}, {kMask, 6},
                     {e.wOff.w, 7}, {e.wDist.w, 8}, {e.wValid.w, 9}, {pair0, 10}},
                    &ap, sizeof(ap), 11);
  }
  MetalSlice pair = arena.clone_f32(ctx, pair0, rows * Cp);
  {
    ArenaScope sc2(arena);
    MetalSlice r = arena.alloc<float>(rows * Cp);
    MetalSlice h1 = arena.alloc<float>(rows * Cp);
    MetalSlice h2 = arena.alloc<float>(rows * Cp);
    m_relu(ctx, r, pair0, rows * Cp);
    linear_fwd(ctx, arena, e.mlp1, r, h1, rows, 0.0f, false);
    m_relu(ctx, r, h1, rows * Cp);
    linear_fwd(ctx, arena, e.mlp2, r, h2, rows, 0.0f, false);
    m_relu(ctx, r, h2, rows * Cp);
    linear_fwd(ctx, arena, e.mlp3, r, pair, rows, 1.0f, false);
  }

  MetalSlice mb = arena.alloc<float>(rows);
  {
    AtomMaskBiasParams mp{static_cast<uint32_t>(b.subsets), static_cast<uint32_t>(b.Q),
                          static_cast<uint32_t>(b.K), e.stack.blocks[0].keyMasked ? 1u : 0u};
    ctx.dispatch_1d("mosaic_atom_mask_bias_f32", rows, 256, {{qMask, 0}, {kMask, 1}, {mb, 2}}, &mp, sizeof(mp), 3);
  }

  // Pair logits for all atom stack blocks
  const int nb = static_cast<int>(e.stack.blocks.size());
  const int Ha = e.stack.H;
  const size_t per_pl = static_cast<size_t>(b.subsets) * Ha * b.Q * b.K;
  MetalSlice pl_all = arena.alloc<float>(per_pl * nb);
  {
    ArenaScope sc2(arena);
    MetalSlice pn = arena.alloc<float>(rows * Cp);
    if (e.stack.perBlock) {
      MetalSlice flat = arena.alloc<float>(rows * Ha);
      for (int bi = 0; bi < nb; ++bi) {
        ln_fwd(ctx, arena, e.stack.pns[bi], pair, pn, rows);
        linear_fwd(ctx, arena, e.stack.projs[bi], pn, flat, rows, 0.0f, false);
        AtomLogitsParams lp{static_cast<uint32_t>(b.subsets), static_cast<uint32_t>(Ha),
                            static_cast<uint32_t>(b.Q), static_cast<uint32_t>(b.K), 0u, static_cast<uint32_t>(Ha)};
        ctx.dispatch_1d("mosaic_atom_logits_f32", per_pl, 256,
                        {{flat, 0}, {pl_all.subslice(bi * per_pl * sizeof(float), per_pl * sizeof(float)), 1}},
                        &lp, sizeof(lp), 2);
      }
    } else {
      ln_fwd(ctx, arena, e.stack.pn, pair, pn, rows);
      MetalSlice flat = arena.alloc<float>(rows * nb * Ha);
      linear_fwd(ctx, arena, e.stack.proj, pn, flat, rows, 0.0f, false);
      for (int bi = 0; bi < nb; ++bi) {
        AtomLogitsParams lp{static_cast<uint32_t>(b.subsets), static_cast<uint32_t>(Ha),
                            static_cast<uint32_t>(b.Q), static_cast<uint32_t>(b.K),
                            static_cast<uint32_t>(bi), static_cast<uint32_t>(nb * Ha)};
        ctx.dispatch_1d("mosaic_atom_logits_f32", per_pl, 256,
                        {{flat, 0}, {pl_all.subslice(bi * per_pl * sizeof(float), per_pl * sizeof(float)), 1}},
                        &lp, sizeof(lp), 2);
      }
    }
  }

  MetalSlice act = arena.clone_f32(ctx, qCond, Rq * C);
  MetalSlice nxt = arena.alloc<float>(Rq * C);
  for (int bi = 0; bi < nb; ++bi) {
    ArenaScope sc2(arena);
    const MAtomBlock& blk = e.stack.blocks[bi];
    const int HD = blk.H * blk.D;
    MetalSlice act0 = act;
    if (blk.maskActPerBlock) {
      act0 = arena.clone_f32(ctx, act, Rq * C);
      m_row_mask(ctx, act0, qMask, Rq, C);
    }
    MetalSlice xq = arena.alloc<float>(Rq * C);
    ada_ln_fwd(ctx, arena, blk.lnQ, act0, qCond, xq, Rq);
    MetalSlice keys = arena.alloc<float>(Rk * C);
    m_gather(ctx, b.q2k, blk.chained ? xq : act0, keys, C);
    MetalSlice xk = arena.alloc<float>(Rk * C);
    ada_ln_fwd(ctx, arena, blk.lnK, keys, kCond, xk, Rk);

    MetalSlice q = arena.alloc<float>(Rq * HD);
    MetalSlice k = arena.alloc<float>(Rk * HD);
    MetalSlice v = arena.alloc<float>(Rk * HD);
    MetalSlice g = arena.alloc<float>(Rq * HD);
    if (blk.kqNorm) {
      MetalSlice qraw = arena.alloc<float>(Rq * HD);
      MetalSlice kraw = arena.alloc<float>(Rk * HD);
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
    m_sigmoid(ctx, g, Rq * HD);

    MetalSlice o = arena.alloc<float>(Rq * HD);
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
    MetalSlice lse = arena.alloc<float>(static_cast<size_t>(sp.B) * sp.H * sp.Q);
    MetalSlice pl_b = pl_all.subslice(bi * per_pl * sizeof(float), per_pl * sizeof(float));
    sdpa_fwd(ctx, sp, q, k, v, pl_b, mb, MetalSlice{}, o, lse);

    MetalSlice og = arena.alloc<float>(Rq * HD);
    m_mul(ctx, og, o, g, Rq * HD);
    MetalSlice x1 = arena.clone_f32(ctx, act0, Rq * C);
    ada_zero_fwd(ctx, arena, blk.z1, og, qCond, x1, Rq);

    MetalSlice xf = arena.alloc<float>(Rq * C);
    ada_ln_fwd(ctx, arena, blk.lnF, blk.noResidual ? act0 : x1, qCond, xf, Rq);
    MetalSlice h = arena.alloc<float>(Rq * 2 * blk.I);
    linear_fwd(ctx, arena, blk.t1, xf, h, Rq, 0.0f, false);
    MetalSlice up = blk.hasUp ? arena.alloc<float>(Rq * blk.I) : MetalSlice{};
    if (blk.hasUp) linear_fwd(ctx, arena, blk.up, xf, up, Rq, 0.0f, false);
    MetalSlice gg = arena.alloc<float>(Rq * blk.I);
    {
      SwigluParams swp{static_cast<uint32_t>(Rq), static_cast<uint32_t>(blk.I), blk.hasUp ? 1u : 0u, 0u};
      ctx.dispatch_1d("mosaic_swiglu_fwd_f32", Rq * blk.I, 256,
                      {{h, 0}, {or_dummy(up), 1}, {gg, 2}}, &swp, sizeof(swp), 3);
    }
    ctx.copy(nxt, x1, Rq * C * sizeof(float));
    ada_zero_fwd(ctx, arena, blk.z2, gg, qCond, nxt, Rq);
    std::swap(act, nxt);
  }

  m_row_mask(ctx, act, qMask, Rq, C);
  MetalSlice proj = arena.alloc<float>(Rq * e.perToken);
  linear_fwd(ctx, arena, e.aggr, act, proj, Rq, 0.0f, false);
  AggrParams agp{static_cast<uint32_t>(n), static_cast<uint32_t>(b.dense), static_cast<uint32_t>(e.perToken), 0u};
  ctx.dispatch_1d("mosaic_aggregate_f32", static_cast<size_t>(n) * e.perToken, 256,
                  {{proj, 0}, {b.q2t.idx, 1}, {b.q2t.mask, 2}, {b.refMask, 3}, {tokenAct, 4}},
                  &agp, sizeof(agp), 5);
}

// ---- TrunkEmbedder & DistogramHead
struct MTrunkEmbedder {
  int C = 0, Cs = 0, Cm = 0, F = 0, msaWidth = 34, rel = 139;
  bool fromSingle = false, hasBond = false, hasBondType = false, pairedQuery = false;
  MLinear left, right, single, prevPair, prevSingle, msaFromTarget, relpos;
  MLayerNorm prevPairLn, prevSingleLn;
  MParam msaW, bondW, bondTypeTable, unspecified;
  MetalSlice dnMsa;
};

struct MEmbedSave {
  MetalSlice src, sInit, l, r, ppn, rel, psn, ft;
  LnSave lpp, lps;
};

struct MDistogramHead {
  MLinear half, hidden;
  MLayerNorm ln;
  bool mlp = false;
  int bins = 64, C = 0, Hd = 0;
  float scale = 1.0f;
};

inline void distogram_fwd(MetalContext& ctx, ChunkedArena& arena, const MDistogramHead& d,
                          const MetalSlice& pair, int n, const MetalSlice& logits) {
  ArenaScope sc(arena);
  const size_t nn = static_cast<size_t>(n) * n;
  MetalSlice h = arena.alloc<float>(nn * d.bins);
  if (d.mlp) {
    MetalSlice xn = arena.alloc<float>(nn * d.C);
    MetalSlice pre = arena.alloc<float>(nn * d.Hd);
    MetalSlice a = arena.alloc<float>(nn * d.Hd);
    ln_fwd(ctx, arena, d.ln, pair, xn, nn);
    linear_fwd(ctx, arena, d.hidden, xn, pre, nn, 0.0f, false);
    m_gelu(ctx, a, pre, nn * d.Hd);
    linear_fwd(ctx, arena, d.half, a, h, nn, 0.0f, false);
  } else {
    linear_fwd(ctx, arena, d.half, pair, h, nn, 0.0f, false);
  }
  SymScaleParams sp{static_cast<uint32_t>(n), static_cast<uint32_t>(d.bins), d.scale, 0u};
  ctx.dispatch_1d("mosaic_sym_scale_f32", nn * d.bins, 256, {{h, 0}, {logits, 1}}, &sp, sizeof(sp), 2);
}

inline void distogram_bwd(MetalContext& ctx, ChunkedArena& arena, const MDistogramHead& d,
                          const MetalSlice& pair, int n, const MetalSlice& dlogits, const MetalSlice& dpair) {
  ArenaScope sc(arena);
  const size_t nn = static_cast<size_t>(n) * n;
  MetalSlice dh = arena.alloc<float>(nn * d.bins);
  SymScaleParams sp{static_cast<uint32_t>(n), static_cast<uint32_t>(d.bins), d.scale, 0u};
  ctx.dispatch_1d("mosaic_sym_scale_f32", nn * d.bins, 256, {{dlogits, 0}, {dh, 1}}, &sp, sizeof(sp), 2);
  if (!d.mlp) {
    linear_bwd(ctx, d.half, dh, dpair, nn, true);
    return;
  }
  MetalSlice xn = arena.alloc<float>(nn * d.C);
  MetalSlice pre = arena.alloc<float>(nn * d.Hd);
  MetalSlice a = arena.alloc<float>(nn * d.Hd);
  LnSave ls = ln_fwd(ctx, arena, d.ln, pair, xn, nn);
  linear_fwd(ctx, arena, d.hidden, xn, pre, nn, 0.0f, false);
  m_gelu(ctx, a, pre, nn * d.Hd);
  MetalSlice da = arena.alloc<float>(nn * d.Hd);
  linear_bwd(ctx, d.half, dh, da, nn, false);
  m_gelu_bwd(ctx, da, pre, nn * d.Hd);
  MetalSlice dxn = arena.alloc<float>(nn * d.C);
  linear_bwd(ctx, d.hidden, da, dxn, nn, false);
  ln_bwd(ctx, d.ln, ls, dxn, dpair, nn, true);
}

// ---- ConfidenceHead (Boltz-2 reembed + generic + split heads)
struct MConfidenceHead {
  int C = 0, Cs = 0, F = 0, bins = 39, dense = 24, NB = 64, PB = 50;
  bool preSym = false, singleNorm = false, hasDist = false, hasLogitsLn = false, hasPaeLn = false, hasPlddtLn = false;
  bool reembed = false, split = false, unmasked = false;
  int binMode = 0;  // 0=AF3, 1=CA, 2=CHAI, 3=REEMBED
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
  MetalSlice bin, sq, sIn, p1, p2, l, r, clamped, sym, xn, pn, sn;
  std::vector<MetalSlice> pairs, singles;
  LnSave lin_, lx, lp, ls, lsIn, lsS, lz;
  int n = 0;
};

struct MConfLogits {
  MetalSlice pde, pae, plddt;
};

// ---- Helper: Complex state buffers
struct ComplexState {
  int Lb = 0, Lt = 0, L = 0, S = 1, dense = 24;
  std::string target_seq;
  std::vector<int> epitope;
  std::vector<int> pb_slot_host;

  std::vector<MetalBuffer> owned_bufs;

  MetalSlice d_aatype, d_profile, d_del_mean;
  MetalSlice d_ri, d_ti, d_asym, d_ent, d_sym;
  MetalSlice d_seq_mask, d_pair_mask;
  MetalSlice d_msa_rows, d_msa_del, d_msa_mask;
  MetalSlice d_is_dna, d_is_rna, d_is_ligand, d_is_mod;
  MetalSlice d_bonds, d_orders;
  MetalSlice d_beta_coords;
  MetalSlice d_atom_feat;

  MetalSlice d_x_binder, d_grad_x;
  MetalSlice d_tf, d_z_emb, d_prev_pair, d_prev_single, d_logits, d_z_in;
  std::vector<MetalSlice> d_pairs;
  std::vector<MetalSlice> d_msas;
  std::vector<MetalSlice> d_singles;

  bool tape_valid = false;
  uint64_t tape_id = 0;
  MEmbedSave em_save{};
  ChunkedArena::Mark tape_arena_mark{};

  template <typename T>
  MetalSlice own(size_t count) {
    MetalBuffer buf;
    size_t nb = std::max<size_t>(count, 1) * sizeof(T);
    buf.allocate(nb);
    std::memset(buf.cpu_ptr, 0, nb);
    MetalSlice s{buf.mtl_buf, buf.cpu_ptr, 0, nb};
    owned_bufs.push_back(std::move(buf));
    return s;
  }

  template <typename T>
  MetalSlice own_copy(const std::vector<T>& v) {
    MetalSlice s = own<T>(v.size());
    if (!v.empty()) std::memcpy(s.cpu_ptr, v.data(), v.size() * sizeof(T));
    return s;
  }

  void clear() {
    owned_bufs.clear();
    d_pairs.clear();
    d_msas.clear();
    d_singles.clear();
    epitope.clear();
    pb_slot_host.clear();
    d_aatype = d_profile = d_del_mean = MetalSlice{};
    d_ri = d_ti = d_asym = d_ent = d_sym = MetalSlice{};
    d_seq_mask = d_pair_mask = MetalSlice{};
    d_msa_rows = d_msa_del = d_msa_mask = MetalSlice{};
    d_is_dna = d_is_rna = d_is_ligand = d_is_mod = MetalSlice{};
    d_bonds = d_orders = d_beta_coords = d_atom_feat = MetalSlice{};
    d_x_binder = d_grad_x = d_tf = d_z_emb = d_prev_pair = d_prev_single = d_logits = d_z_in = MetalSlice{};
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
// MosaicEngine::Impl (Apple Silicon Metal)
// ============================================================================
struct MosaicEngine::Impl {
  std::mutex mu;
  std::unique_ptr<MetalContext> ctx;
  ChunkedArena arena;
  Af3MetalBundle bundle;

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

  void ensure_metal_init() {
    if (!ctx) {
      ctx = std::make_unique<MetalContext>();
      ctx->register_source("mosaic_metal", vprot::metal::MOSAIC_METAL_MSL, /*exact_math=*/true);
    }
  }

  ~Impl() {
    if (ctx) ctx->commit_and_wait();
    cx.clear();
    arena.release_all();
    bundle.clear();
  }

  // Bind every module parameter directly to bundle.slab_f32 (+ slab_f16 shadow)
  void load_bundle_locked(const std::string& bundle_dir, const std::string& family) {
    ensure_metal_init();
    if (info.loaded && info.bundle_dir == bundle_dir && info.family == family) {
      return;
    }

    ctx->commit_and_wait();
    cx.clear();
    msa_blocks.clear();
    pf_blocks.clear();
    arena.release_all();

    bundle.load(bundle_dir, family);
    bundle.build_f16_shadow();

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

    ctx->commit_and_wait();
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
    cx.d_seq_mask = cx.own_copy(b.seqMask);

    std::vector<float> pm(nn, 1.0f);
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) pm[static_cast<size_t>(i) * n + j] = b.seqMask[i] * b.seqMask[j];
    }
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
    cx.d_bonds = b.bondMatrix.empty() ? MetalSlice{} : cx.own_copy(b.bondMatrix);
    cx.d_orders = b.bondOrderMatrix.empty() ? MetalSlice{} : cx.own_copy(b.bondOrderMatrix);

    cx.pb_slot_host.assign(n, 0);
    for (int t = 0; t < n; ++t) {
      if (b.tokenAtomsToPseudoBeta.mask[t] > 0.0f) {
        cx.pb_slot_host[t] = b.tokenAtomsToPseudoBeta.indices[t] - t * b.dense;
      }
    }
    cx.d_beta_coords = cx.own_copy(make_default_beta_coords(n, cx.Lb));

    // Precompute static AtomEncoder output [L, perToken] ONCE in FP32
    {
      std::vector<MetalBuffer> tmp_bufs;
      auto tmp_copy = [&](const auto& vec) -> MetalSlice {
        using T = typename std::decay_t<decltype(vec)>::value_type;
        MetalBuffer buf;
        size_t nb = std::max<size_t>(vec.size(), 1) * sizeof(T);
        buf.allocate(nb);
        if (!vec.empty()) std::memcpy(buf.cpu_ptr, vec.data(), vec.size() * sizeof(T));
        else std::memset(buf.cpu_ptr, 0, nb);
        MetalSlice s{buf.mtl_buf, buf.cpu_ptr, 0, nb};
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
      ctx->begin_batch();
      enc_forward_static(*ctx, arena, tfm.enc, ab, cx.d_atom_feat);
      ctx->commit_and_wait();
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

  MEmbedSave trunk_embed_fwd(const MetalSlice& tf, const MetalSlice& prevPair, const MetalSlice& prevSingle,
                             const MetalSlice& pair, const MetalSlice& single, const MetalSlice& msa) {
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
    {
      OuterBondParams bp{static_cast<uint32_t>(n), static_cast<uint32_t>(te.C),
                         (te.hasBond && cx.d_bonds.valid()) ? 1u : 0u,
                         te.hasBondType ? 1u : 0u,
                         cx.d_orders.valid() ? 1u : 0u, 0u};
      ctx->dispatch_1d("mosaic_outer_sum_bond_f32", nn * te.C, 256,
                       {{s.l, 0}, {s.r, 1}, {or_dummy(cx.d_bonds), 2}, {or_dummy(te.bondW.w), 3},
                        {or_dummy(cx.d_orders), 4}, {or_dummy(te.bondTypeTable.w), 5},
                        {or_dummy(te.unspecified.w), 6}, {pair, 7}},
                       &bp, sizeof(bp), 8);
    }
    s.ppn = arena.alloc<float>(nn * te.C);
    s.lpp = ln_fwd(*ctx, arena, te.prevPairLn, prevPair, s.ppn, nn);
    linear_fwd(*ctx, arena, te.prevPair, s.ppn, pair, nn, 1.0f, false);

    s.rel = arena.alloc<float>(nn * te.rel);
    {
      RelposParams rp{static_cast<uint32_t>(n), 0, 0, 0};
      ctx->dispatch_1d("mosaic_relpos_f32", nn * te.rel, 256,
                       {{cx.d_ri, 0}, {cx.d_ti, 1}, {cx.d_asym, 2}, {cx.d_ent, 3}, {cx.d_sym, 4}, {s.rel, 5}},
                       &rp, sizeof(rp), 6);
    }
    linear_fwd(*ctx, arena, te.relpos, s.rel, pair, nn, 1.0f, false);

    linear_fwd(*ctx, arena, te.single, tf, single, n, 0.0f, false);
    s.psn = arena.alloc<float>(static_cast<size_t>(n) * te.Cs);
    s.lps = ln_fwd(*ctx, arena, te.prevSingleLn, prevSingle, s.psn, n);
    linear_fwd(*ctx, arena, te.prevSingle, s.psn, single, n, 1.0f, false);

    s.ft = arena.alloc<float>(static_cast<size_t>(n) * te.Cm);
    linear_fwd(*ctx, arena, te.msaFromTarget, tf, s.ft, n, 0.0f, false);
    {
      MsaEmbedParams mp{static_cast<uint32_t>(cx.S * n), static_cast<uint32_t>(n),
                        static_cast<uint32_t>(te.Cm), static_cast<uint32_t>(te.msaWidth),
                        te.pairedQuery ? 1u : 0u, te.dnMsa.valid() ? 1u : 0u};
      ctx->dispatch_1d("mosaic_msa_embed_f32", static_cast<size_t>(cx.S) * n * te.Cm, 256,
                       {{cx.d_msa_rows, 0}, {cx.d_msa_del, 1}, {te.msaW.w, 2}, {s.ft, 3},
                        {or_dummy(te.dnMsa), 4}, {cx.d_is_dna, 5}, {msa, 6}},
                       &mp, sizeof(mp), 7);
    }
    return s;
  }

  void trunk_embed_bwd(const MEmbedSave& s, const MetalSlice& dpair, const MetalSlice& dsingle,
                       const MetalSlice& dmsa, const MetalSlice& dtf) {
    (void)s;
    ArenaScope sc(arena);
    const int n = cx.L;
    MetalSlice dtfl = arena.zeros<float>(*ctx, static_cast<size_t>(n) * te.F);

    if (dmsa.valid()) {
      MetalSlice dft = arena.alloc<float>(static_cast<size_t>(n) * te.Cm);
      MsaEmbedParams mp{static_cast<uint32_t>(cx.S * n), static_cast<uint32_t>(n),
                        static_cast<uint32_t>(te.Cm), static_cast<uint32_t>(te.msaWidth),
                        te.pairedQuery ? 1u : 0u, 0u};
      ctx->dispatch_1d("mosaic_msa_embed_bwd_f32", static_cast<size_t>(n) * te.Cm, 256,
                       {{dmsa, 0}, {dft, 1}}, &mp, sizeof(mp), 2);
      linear_bwd(*ctx, te.msaFromTarget, dft, dtfl, n, true);
    }
    MetalSlice dsInit = te.fromSingle ? arena.zeros<float>(*ctx, static_cast<size_t>(n) * te.Cs) : MetalSlice{};
    if (dsingle.valid()) {
      linear_bwd(*ctx, te.single, dsingle, dtfl, n, true);
    }
    if (dpair.valid()) {
      MetalSlice dl = arena.alloc<float>(static_cast<size_t>(n) * te.C);
      MetalSlice dr = arena.alloc<float>(static_cast<size_t>(n) * te.C);
      OuterBondParams bp{static_cast<uint32_t>(n), static_cast<uint32_t>(te.C), 0, 0, 0, 0};
      ctx->dispatch_1d("mosaic_outer_sum_bond_bwd_f32", static_cast<size_t>(n) * te.C, 256,
                       {{dpair, 0}, {dl, 1}, {dr, 2}}, &bp, sizeof(bp), 3);
      MetalSlice dsrc = te.fromSingle ? dsInit : dtfl;
      linear_bwd(*ctx, te.left, dl, dsrc, n, true);
      linear_bwd(*ctx, te.right, dr, dsrc, n, true);
    }
    if (te.fromSingle) {
      linear_bwd(*ctx, te.single, dsInit, dtfl, n, true);
    }
    if (dtf.valid()) m_add(*ctx, dtf, dtfl, static_cast<size_t>(n) * te.F);
  }

  MConfSave confidence_fwd(const MetalSlice& trunkPair, const MetalSlice& trunkSingle,
                           const MetalSlice& tf, MConfLogits& o) {
    const int n = cx.L;
    const size_t nn = static_cast<size_t>(n) * n;
    MConfSave s{};
    s.n = n;
    s.bin = arena.alloc<int>(nn);
    s.sq = arena.alloc<float>(nn);
    {
      ConfBinParams bp{static_cast<uint32_t>(n), static_cast<uint32_t>(ch.bins),
                       3.25f, 50.75f, static_cast<uint32_t>(ch.reembed ? 3 : ch.binMode), 0u};
      ctx->dispatch_1d("mosaic_conf_bin_f32", nn, 256,
                       {{cx.d_beta_coords, 0}, {s.bin, 1}, {s.sq, 2}}, &bp, sizeof(bp), 3);
    }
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
        MetalSlice oh = arena.alloc<float>(nn * 139);
        RelposParams rp{static_cast<uint32_t>(n), 0, 0, 0};
        ctx->dispatch_1d("mosaic_relpos_f32", nn * 139, 256,
                         {{cx.d_ri, 0}, {cx.d_ti, 1}, {cx.d_asym, 2}, {cx.d_ent, 3}, {cx.d_sym, 4}, {oh, 5}},
                         &rp, sizeof(rp), 6);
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
      {
        ConfInitParams ip{static_cast<uint32_t>(n), static_cast<uint32_t>(ch.C), 1u, 0u};
        ctx->dispatch_1d("mosaic_conf_pair_init_f32", nn * ch.C, 256,
                         {{s.pairs[0], 0}, {s.l, 1}, {s.r, 2}, {s.bin, 3}, {s.sq, 4},
                          {cx.d_pair_mask, 5}, {ch.distW.w, 6}, {dummy_slice(), 7}},
                         &ip, sizeof(ip), 8);
      }
      {
        ReembedTermsParams rp{static_cast<uint32_t>(nn), static_cast<uint32_t>(ch.C),
                              cx.d_bonds.valid() ? 1u : 0u, cx.d_orders.valid() ? 1u : 0u};
        ctx->dispatch_1d("mosaic_reembed_terms_f32", nn * ch.C, 256,
                         {{s.pairs[0], 0}, {or_dummy(cx.d_bonds), 1}, {or_dummy(cx.d_orders), 2},
                          {ch.bondW.w, 3}, {ch.bondType.w, 4}, {ch.unspecified.w, 5}},
                         &rp, sizeof(rp), 6);
      }
      {
        ArenaScope sc(arena);
        MetalSlice prod = arena.alloc<float>(nn * ch.C);
        OuterRowsParams op{static_cast<uint32_t>(n), static_cast<uint32_t>(ch.C), 0, 0};
        ctx->dispatch_1d("mosaic_outer_rows_f32", nn * ch.C, 256, {{s.p1, 0}, {s.p2, 1}, {prod, 2}}, &op, sizeof(op), 3);
        linear_fwd(*ctx, arena, ch.prodOut, prod, s.pairs[0], nn, 1.0f, false);
      }
    } else {
      s.pairs[0] = arena.clone_f32(*ctx, trunkPair, nn * ch.C);
      s.l = arena.alloc<float>(static_cast<size_t>(n) * ch.C);
      s.r = arena.alloc<float>(static_cast<size_t>(n) * ch.C);
      linear_fwd(*ctx, arena, ch.leftTf, tf, s.l, n, 0.0f, false);
      linear_fwd(*ctx, arena, ch.rightTf, tf, s.r, n, 0.0f, false);
      ConfInitParams ip{static_cast<uint32_t>(n), static_cast<uint32_t>(ch.C),
                        ch.unmasked ? 0u : 1u, ch.hasDist ? 1u : 0u};
      ctx->dispatch_1d("mosaic_conf_pair_init_f32", nn * ch.C, 256,
                       {{s.pairs[0], 0}, {s.l, 1}, {s.r, 2}, {s.bin, 3}, {s.sq, 4},
                        {or_dummy(cx.d_pair_mask), 5}, {ch.distW.w, 6}, {or_dummy(ch.distF.w), 7}},
                       &ip, sizeof(ip), 8);
      if (ch.singleNorm) {
        s.clamped = arena.alloc<float>(static_cast<size_t>(n) * ch.Cs);
        m_clamp(*ctx, trunkSingle, s.clamped, 512.0f, static_cast<size_t>(n) * ch.Cs);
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

    const MetalSlice z = s.pairs.back();
    const MetalSlice sg = s.singles.back();
    MetalSlice src = z;
    if (ch.preSym) {
      s.sym = arena.alloc<float>(nn * ch.C);
      OuterRowsParams op{static_cast<uint32_t>(n), static_cast<uint32_t>(ch.C), 0, 0};
      ctx->dispatch_1d("mosaic_pair_sym_f32", nn * ch.C, 256, {{z, 0}, {s.sym, 1}}, &op, sizeof(op), 2);
      src = s.sym;
    }
    s.xn = src;
    if (ch.hasLogitsLn) {
      s.xn = arena.alloc<float>(nn * ch.C);
      s.lx = ln_fwd(*ctx, arena, ch.logitsLn, src, s.xn, nn);
    }
    o.pde = arena.alloc<float>(nn * ch.NB);
    MetalSlice inter = ch.split ? arena.alloc<float>(nn * ch.NB) : MetalSlice{};
    if (ch.preSym) {
      linear_fwd(*ctx, arena, ch.pde, s.xn, o.pde, nn, 0.0f, false);
      if (ch.split) {
        linear_fwd(*ctx, arena, ch.pdeInter, s.xn, inter, nn, 0.0f, false);
        InterSplitParams isp{static_cast<uint32_t>(n), static_cast<uint32_t>(ch.NB), 0, 0};
        ctx->dispatch_1d("mosaic_inter_merge_f32", nn * ch.NB, 256, {{o.pde, 0}, {inter, 1}, {cx.d_asym, 2}}, &isp, sizeof(isp), 3);
      }
    } else {
      MetalSlice half = arena.alloc<float>(nn * ch.NB);
      linear_fwd(*ctx, arena, ch.pde, s.xn, half, nn, 0.0f, false);
      OuterRowsParams op{static_cast<uint32_t>(n), static_cast<uint32_t>(ch.NB), 0, 0};
      ctx->dispatch_1d("mosaic_pair_sym_f32", nn * ch.NB, 256, {{half, 0}, {o.pde, 1}}, &op, sizeof(op), 2);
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
      InterSplitParams isp{static_cast<uint32_t>(n), static_cast<uint32_t>(ch.NB), 0, 0};
      ctx->dispatch_1d("mosaic_inter_merge_f32", nn * ch.NB, 256, {{o.pae, 0}, {inter, 1}, {cx.d_asym, 2}}, &isp, sizeof(isp), 3);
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

  void confidence_bwd(const MConfSave& s, const MetalSlice& trunkSingle,
                      const MetalSlice& dpae, const MetalSlice& dplddt,
                      const MetalSlice& dtrunkPair, const MetalSlice& dtrunkSingle, const MetalSlice& dtf) {
    ArenaScope sc(arena);
    const int n = s.n;
    const size_t nn = static_cast<size_t>(n) * n;
    MetalSlice dz = arena.zeros<float>(*ctx, nn * ch.C);
    MetalSlice dsg = arena.zeros<float>(*ctx, static_cast<size_t>(n) * ch.Cs);

    if (dplddt.valid()) {
      MetalSlice dsn = arena.alloc<float>(static_cast<size_t>(n) * ch.Cs);
      linear_bwd(*ctx, ch.plddt, dplddt, dsn, n, false);
      if (ch.hasPlddtLn) ln_bwd(*ctx, ch.plddtLn, s.ls, dsn, dsg, n, true);
      else m_add(*ctx, dsg, dsn, static_cast<size_t>(n) * ch.Cs);
    }
    if (dpae.valid()) {
      MetalSlice dpn = arena.alloc<float>(nn * ch.C);
      if (!ch.split) {
        linear_bwd(*ctx, ch.pae, dpae, dpn, nn, false);
      } else {
        ArenaScope sc2(arena);
        MetalSlice da = arena.alloc<float>(nn * ch.NB);
        MetalSlice de = arena.alloc<float>(nn * ch.NB);
        InterSplitParams isp{static_cast<uint32_t>(n), static_cast<uint32_t>(ch.NB), 0, 0};
        ctx->dispatch_1d("mosaic_inter_split_f32", nn * ch.NB, 256, {{dpae, 0}, {da, 1}, {de, 2}, {cx.d_asym, 3}}, &isp, sizeof(isp), 4);
        linear_bwd(*ctx, ch.pae, da, dpn, nn, false);
        linear_bwd(*ctx, ch.paeInter, de, dpn, nn, true);
      }
      if (ch.hasPaeLn) ln_bwd(*ctx, ch.paeLn, s.lp, dpn, dz, nn, true);
      else m_add(*ctx, dz, dpn, nn * ch.C);
    }

    for (size_t k = ch.blocks.size(); k-- > 0;) {
      ArenaScope sc2(arena);
      MetalSlice po = arena.alloc<float>(nn * ch.C);
      MetalSlice so = arena.alloc<float>(static_cast<size_t>(n) * ch.Cs);
      auto bs = pairformer_fwd(*ctx, arena, ch.blocks[k], ch.d, s.pairs[k], s.singles[k],
                               cx.d_pair_mask, cx.d_pair_mask, cx.d_seq_mask, po, so, n, false);
      pairformer_bwd(*ctx, arena, ch.blocks[k], ch.d, bs, cx.d_pair_mask, cx.d_pair_mask, cx.d_seq_mask,
                     dz, dsg, dz, dsg);
    }

    MetalSlice dl = arena.alloc<float>(static_cast<size_t>(n) * ch.C);
    MetalSlice dr = arena.alloc<float>(static_cast<size_t>(n) * ch.C);
    {
      ConfInitParams ip{static_cast<uint32_t>(n), static_cast<uint32_t>(ch.C), 0, 0};
      ctx->dispatch_1d("mosaic_conf_pair_init_bwd_lr_f32", static_cast<size_t>(n) * ch.C, 256,
                       {{dz, 0}, {dl, 1}, {dr, 2}}, &ip, sizeof(ip), 3);
    }
    if (ch.reembed) {
      ArenaScope sc2(arena);
      MetalSlice dprod = arena.alloc<float>(nn * ch.C);
      linear_bwd(*ctx, ch.prodOut, dz, dprod, nn, false);
      MetalSlice dp1 = arena.alloc<float>(static_cast<size_t>(n) * ch.C);
      MetalSlice dp2 = arena.alloc<float>(static_cast<size_t>(n) * ch.C);
      OuterRowsParams op{static_cast<uint32_t>(n), static_cast<uint32_t>(ch.C), 0, 0};
      ctx->dispatch_1d("mosaic_outer_rows_bwd_f32", static_cast<size_t>(n) * ch.C, 256,
                       {{dprod, 0}, {s.p1, 1}, {s.p2, 2}, {dp1, 3}, {dp2, 4}}, &op, sizeof(op), 5);
      MetalSlice dsIn = arena.alloc<float>(static_cast<size_t>(n) * ch.F);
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
      MetalSlice dc = arena.alloc<float>(static_cast<size_t>(n) * ch.Cs);
      ln_bwd(*ctx, ch.inSingleLn, s.lin_, dsg, dc, n, false);
      m_clamp_bwd(*ctx, trunkSingle, dc, 512.0f, static_cast<size_t>(n) * ch.Cs);
      if (dtrunkSingle.valid()) m_add(*ctx, dtrunkSingle, dc, static_cast<size_t>(n) * ch.Cs);
    } else if (dtrunkSingle.valid()) {
      m_add(*ctx, dtrunkSingle, dsg, static_cast<size_t>(n) * ch.Cs);
    }
    if (dtrunkPair.valid()) m_add(*ctx, dtrunkPair, dz, nn * ch.C);
    if (dtf.valid()) {
      linear_bwd(*ctx, ch.leftTf, dl, dtf, n, true);
      linear_bwd(*ctx, ch.rightTf, dr, dtf, n, true);
    }
  }

  // Forward pass of trunk (recycles + 1 passes; keeps last pass block inputs & em_save)
  void run_trunk_forward_locked(const MetalSlice& d_x_binder_in, int recycles, bool use_fast_f16) {
    const int n = cx.L;
    const size_t nn = static_cast<size_t>(n) * n;
    const int Cz = te.C, Cs = te.Cs, Cm = te.Cm;
    const int n_msa = static_cast<int>(msa_blocks.size());
    const int n_pf = static_cast<int>(pf_blocks.size());

    te.pairedQuery = paired_query_always || (paired_query_aligned && cx.S > 1);

    ctx->begin_batch();
    ctx->fill_zero(cx.d_prev_pair, nn * Cz * sizeof(float));
    ctx->fill_zero(cx.d_prev_single, static_cast<size_t>(n) * Cs * sizeof(float));

    const int total_passes = std::max(0, recycles) + 1;
    for (int pass = 0; pass < total_passes; ++pass) {
      arena.reset();

      if (tfm.atomOnly) {
        const int P = tfm.enc.perToken;
        SoftAtomSumParams sp{static_cast<uint32_t>(n), static_cast<uint32_t>(cx.Lb),
                             static_cast<uint32_t>(cx.S), static_cast<uint32_t>(P),
                             1u, tfm.sum.dn ? 1u : 0u, static_cast<uint32_t>(lf::MSA_GAP), 0u};
        ctx->dispatch_1d("mosaic_soft_atom_sum_f32", static_cast<size_t>(n) * P, 256,
                         {{cx.d_atom_feat, 0}, {cx.d_tf, 1}, {d_x_binder_in, 2},
                          {cx.d_aatype, 3}, {cx.d_profile, 4}, {cx.d_del_mean, 5},
                          {cx.d_is_dna, 6}, {cx.d_is_rna, 7}, {cx.d_is_ligand, 8}, {cx.d_is_mod, 9},
                          {tfm.sum.res.w, 10}, {tfm.sum.prof.w, 11}, {tfm.sum.mol.w, 12},
                          {tfm.sum.method.w, 13}, {tfm.sum.mod.w, 14},
                          {or_dummy(tfm.sum.dnRes.w), 15}, {or_dummy(tfm.sum.dnProf.w), 16}},
                         &sp, sizeof(sp), 17);
      } else {
        const int P = tfm.enc.perToken;
        SoftAtomSumParams sp{static_cast<uint32_t>(n), static_cast<uint32_t>(cx.Lb),
                             static_cast<uint32_t>(cx.S), static_cast<uint32_t>(P),
                             1u, 0u, static_cast<uint32_t>(lf::MSA_GAP), 0u};
        ctx->dispatch_1d("mosaic_soft_target_feat_cat_f32", static_cast<size_t>(n) * (63 + P), 256,
                         {{cx.d_atom_feat, 0}, {cx.d_tf, 1}, {d_x_binder_in, 2},
                          {cx.d_aatype, 3}, {cx.d_profile, 4}, {cx.d_del_mean, 5}},
                         &sp, sizeof(sp), 6);
      }

      cx.em_save = trunk_embed_fwd(cx.d_tf, cx.d_prev_pair, cx.d_prev_single,
                                   cx.d_z_emb, cx.d_singles[0], cx.d_msas[0]);

      {
        SoftMsaPatchParams mp{static_cast<uint32_t>(cx.Lb), static_cast<uint32_t>(Cm), 0, 0};
        ctx->dispatch_1d("mosaic_soft_msa_row0_patch_f32", static_cast<size_t>(cx.Lb) * Cm, 256,
                         {{cx.d_msas[0], 0}, {d_x_binder_in, 1}, {cx.d_msa_rows, 2}, {te.msaW.w, 3}},
                         &mp, sizeof(mp), 4);
      }

      ctx->copy(cx.d_pairs[0], cx.d_z_emb, nn * Cz * sizeof(float));
      if (double_add) ctx->copy(cx.d_z_in, cx.d_pairs[0], nn * Cz * sizeof(float));

      // Keep em_save alive in arena for backward
      cx.tape_arena_mark = arena.mark();

      // In --fast mode, use FP16 forward linear GEMMs (FP32 accumulation + FP32 residual streams);
      // in --exact mode, strict FP32 throughout.
      for (int k = 0; k < n_msa; ++k) {
        ArenaScope sc(arena);
        msa_fwd(*ctx, arena, msa_blocks[k], dl, cx.d_msas[k], cx.d_pairs[k],
                cx.d_msa_mask, cx.d_pair_mask, cx.d_pair_mask, cx.d_seq_mask,
                cx.d_msas[k + 1], cx.d_pairs[k + 1], cx.S, n, use_fast_f16);
      }
      if (double_add) m_add(*ctx, cx.d_pairs[n_msa], cx.d_z_in, nn * Cz);
      ctx->commit_and_wait();
      ctx->begin_batch();

      for (int k = 0; k < n_pf; ++k) {
        {
          ArenaScope sc(arena);
          pairformer_fwd(*ctx, arena, pf_blocks[k], dl, cx.d_pairs[n_msa + k], cx.d_singles[k],
                         cx.d_pair_mask, cx.d_pair_mask, cx.d_seq_mask,
                         cx.d_pairs[n_msa + k + 1], cx.d_singles[k + 1], n, use_fast_f16);
        }
        if ((k + 1) % kFlushIntervalBlocks == 0) {
          ctx->commit_and_wait();
          ctx->begin_batch();
        }
      }

      if (pass + 1 < total_passes) {
        ctx->copy(cx.d_prev_pair, cx.d_pairs[n_msa + n_pf], nn * Cz * sizeof(float));
        ctx->copy(cx.d_prev_single, cx.d_singles[n_pf], static_cast<size_t>(n) * Cs * sizeof(float));
        ctx->commit_and_wait();
        ctx->begin_batch();
      } else {
        ArenaScope sc(arena);
        distogram_fwd(*ctx, arena, dh, cx.d_pairs[n_msa + n_pf], n, cx.d_logits);
      }
    }
    ctx->commit_and_wait();
    cx.tape_valid = true;
    cx.tape_id = next_tape_id.fetch_add(1);
  }

  // Backward pass (strict FP32 MTLMathModeSafe, zero atomics, block-wise rematerialization)
  void run_trunk_backward_locked(const MetalSlice& d_ddgram,
                                 const MetalSlice& d_dpair_ext,
                                 const MetalSlice& d_dsingle_ext,
                                 const MetalSlice& d_dtf_ext,
                                 const MetalSlice& d_grad_x_out) {
    if (!cx.tape_valid) {
      throw std::runtime_error("MosaicEngine backward called without a valid forward tape");
    }
    arena.rewind(cx.tape_arena_mark);

    const int n = cx.L;
    const size_t nn = static_cast<size_t>(n) * n;
    const int Cz = te.C, Cs = te.Cs, Cm = te.Cm;
    const int n_msa = static_cast<int>(msa_blocks.size());
    const int n_pf = static_cast<int>(pf_blocks.size());

    ctx->begin_batch();
    MetalSlice dp = arena.zeros<float>(*ctx, nn * Cz);
    MetalSlice dsg = arena.zeros<float>(*ctx, static_cast<size_t>(n) * Cs);

    if (d_ddgram.valid()) distogram_bwd(*ctx, arena, dh, cx.d_pairs[n_msa + n_pf], n, d_ddgram, dp);
    if (d_dpair_ext.valid()) m_add(*ctx, dp, d_dpair_ext, nn * Cz);
    if (d_dsingle_ext.valid()) m_add(*ctx, dsg, d_dsingle_ext, static_cast<size_t>(n) * Cs);

    // Pairformer backward (per-block FP32 rematerialization)
    for (int k = n_pf; k-- > 0;) {
      {
        ArenaScope sc(arena);
        MetalSlice op = arena.alloc<float>(nn * Cz);
        MetalSlice os = arena.alloc<float>(static_cast<size_t>(n) * Cs);
        auto save = pairformer_fwd(*ctx, arena, pf_blocks[k], dl, cx.d_pairs[n_msa + k], cx.d_singles[k],
                                   cx.d_pair_mask, cx.d_pair_mask, cx.d_seq_mask, op, os, n, false);
        MetalSlice dpi = arena.zeros<float>(*ctx, nn * Cz);
        MetalSlice dsi = arena.zeros<float>(*ctx, static_cast<size_t>(n) * Cs);
        pairformer_bwd(*ctx, arena, pf_blocks[k], dl, save,
                       cx.d_pair_mask, cx.d_pair_mask, cx.d_seq_mask, dp, dsg, dpi, dsi);
        ctx->copy(dp, dpi, nn * Cz * sizeof(float));
        ctx->copy(dsg, dsi, static_cast<size_t>(n) * Cs * sizeof(float));
      }
      if ((n_pf - k) % kFlushIntervalBlocks == 0) {
        ctx->commit_and_wait();
        ctx->begin_batch();
      }
    }

    MetalSlice dz_in = double_add ? arena.clone_f32(*ctx, dp, nn * Cz) : MetalSlice{};
    MetalSlice dm = arena.zeros<float>(*ctx, static_cast<size_t>(cx.S) * n * Cm);

    for (int k = n_msa; k-- > 0;) {
      ArenaScope sc(arena);
      MetalSlice om = arena.alloc<float>(static_cast<size_t>(cx.S) * n * Cm);
      MetalSlice op = arena.alloc<float>(nn * Cz);
      auto save = msa_fwd(*ctx, arena, msa_blocks[k], dl, cx.d_msas[k], cx.d_pairs[k],
                          cx.d_msa_mask, cx.d_pair_mask, cx.d_pair_mask, cx.d_seq_mask,
                          om, op, cx.S, n, false);
      MetalSlice dpi = arena.zeros<float>(*ctx, nn * Cz);
      MetalSlice dmi = arena.zeros<float>(*ctx, static_cast<size_t>(cx.S) * n * Cm);
      msa_bwd(*ctx, arena, msa_blocks[k], dl, save,
              cx.d_msa_mask, cx.d_pair_mask, cx.d_pair_mask, cx.d_seq_mask, dm, dp, dmi, dpi);
      ctx->copy(dp, dpi, nn * Cz * sizeof(float));
      ctx->copy(dm, dmi, static_cast<size_t>(cx.S) * n * Cm * sizeof(float));
    }
    if (dz_in.valid()) m_add(*ctx, dp, dz_in, nn * Cz);

    MetalSlice dtf = arena.zeros<float>(*ctx, static_cast<size_t>(n) * te.F);
    trunk_embed_bwd(cx.em_save, dp, dsg, dm, dtf);
    if (d_dtf_ext.valid()) m_add(*ctx, dtf, d_dtf_ext, static_cast<size_t>(n) * te.F);

    {
      SoftInputBwdParams bp{static_cast<uint32_t>(cx.Lb), static_cast<uint32_t>(te.F),
                            static_cast<uint32_t>(Cm), static_cast<uint32_t>(cx.S),
                            tfm.atomOnly ? 1u : 0u, 1u, 1u, 0u};
      ctx->dispatch_1d("mosaic_soft_input_bwd_f32", static_cast<size_t>(cx.Lb) * kNumAA, 256,
                       {{dtf, 0}, {dm, 1},
                        {or_dummy(tfm.atomOnly ? tfm.sum.res.w : MetalSlice{}), 2},
                        {or_dummy(tfm.atomOnly ? tfm.sum.prof.w : MetalSlice{}), 3},
                        {te.msaW.w, 4}, {d_grad_x_out, 5}},
                       &bp, sizeof(bp), 6);
    }

    ctx->commit_and_wait();
    arena.rewind(cx.tape_arena_mark);
  }

  // Independent reference forward pass starting from d_pairs[0], d_msas[0], d_singles[0]
  // using unfactored OPM + CPU explicit FP64-accumulated SDPA for verify() step 1 cross-check!
  void run_reference_forward_for_verify(std::vector<float>& ref_pair_out,
                                        std::vector<float>& ref_single_out,
                                        std::vector<float>& ref_dgram_out) {
    const int n = cx.L;
    const size_t nn = static_cast<size_t>(n) * n;
    const int Cz = te.C, Cs = te.Cs, Cm = te.Cm;
    const int n_msa = static_cast<int>(msa_blocks.size());
    const int n_pf = static_cast<int>(pf_blocks.size());

    ArenaScope sc_all(arena);
    MetalSlice pair = arena.clone_f32(*ctx, cx.d_pairs[0], nn * Cz);
    MetalSlice msa = arena.clone_f32(*ctx, cx.d_msas[0], static_cast<size_t>(cx.S) * n * Cm);
    MetalSlice single = arena.clone_f32(*ctx, cx.d_singles[0], static_cast<size_t>(n) * Cs);
    MetalSlice z_in = double_add ? arena.clone_f32(*ctx, pair, nn * Cz) : MetalSlice{};

    auto ref_grid = [&](const MGridAttn& g, const MetalSlice& p_in, const MetalSlice& p_out) {
      ArenaScope sc(arena);
      const int HD = g.H * g.D;
      MetalSlice xn = arena.alloc<float>(nn * g.C);
      ln_fwd(*ctx, arena, g.ln, p_in, xn, nn);
      MetalSlice nb = arena.alloc<float>(nn * g.H);
      {
        MetalSlice raw = arena.alloc<float>(nn * g.H);
        linear_fwd(*ctx, arena, g.bias, xn, raw, nn, 0.0f, false);
        GridBiasParams bp{static_cast<uint32_t>(n), static_cast<uint32_t>(g.H),
                          (g.transpose && dl.swapTransposedBias) ? 1u : 0u, 0u};
        ctx->dispatch_1d("mosaic_grid_bias_f32", nn * g.H, 256, {{raw, 0}, {nb, 1}}, &bp, sizeof(bp), 2);
      }
      MetalSlice act = xn;
      if (g.transpose) { act = arena.alloc<float>(nn * g.C); m_swap01(*ctx, xn, act, n, n, g.C, false); }
      MetalSlice q = arena.alloc<float>(nn * HD), k = arena.alloc<float>(nn * HD),
                 v = arena.alloc<float>(nn * HD), gt = arena.alloc<float>(nn * HD);
      linear_fwd(*ctx, arena, g.q, act, q, nn, 0.0f, false);
      linear_fwd(*ctx, arena, g.k, act, k, nn, 0.0f, false);
      linear_fwd(*ctx, arena, g.v, act, v, nn, 0.0f, false);
      linear_fwd(*ctx, arena, g.gate, act, gt, nn, 0.0f, false);
      m_sigmoid(*ctx, gt, nn * HD);
      MetalSlice o = arena.alloc<float>(nn * HD);
      ctx->commit_and_wait();
      // Independent CPU FP64-accumulated SDPA reference!
      sdpa_fwd_reference_cpu(make_grid_sdpa(g, n), q.ptr<float>(), k.ptr<float>(), v.ptr<float>(),
                             nb.ptr<float>(), cx.d_pair_mask.ptr<float>(), o.ptr<float>());
      ctx->begin_batch();
      MetalSlice og = arena.alloc<float>(nn * HD);
      m_mul(*ctx, og, o, gt, nn * HD);
      if (!g.transpose || g.untransposedResidual) {
        linear_fwd(*ctx, arena, g.out, og, p_out, nn, 0.0f, false);
        m_add(*ctx, p_out, p_in, nn * g.C);
      } else {
        MetalSlice t = arena.alloc<float>(nn * g.C);
        linear_fwd(*ctx, arena, g.out, og, t, nn, 0.0f, false);
        ctx->copy(p_out, p_in, nn * g.C * sizeof(float));
        m_swap01(*ctx, t, p_out, n, n, g.C, true);
      }
    };

    auto ref_single = [&](const MSingleAttn& a, const MetalSlice& s_in, const MetalSlice& p_in, const MetalSlice& s_out) {
      ArenaScope sc(arena);
      const int HD = a.H * a.D;
      MetalSlice pn = arena.alloc<float>(nn * a.Cz);
      ln_fwd(*ctx, arena, a.pairLn, p_in, pn, nn);
      MetalSlice pl = arena.alloc<float>(nn * a.H);
      {
        MetalSlice raw = arena.alloc<float>(nn * a.H);
        linear_fwd(*ctx, arena, a.pairProj, pn, raw, nn, 0.0f, false);
        GridBiasParams bp{static_cast<uint32_t>(n), static_cast<uint32_t>(a.H), 0u, 0u};
        ctx->dispatch_1d("mosaic_grid_bias_f32", nn * a.H, 256, {{raw, 0}, {pl, 1}}, &bp, sizeof(bp), 2);
      }
      MetalSlice xn = arena.alloc<float>(static_cast<size_t>(n) * a.C);
      ln_fwd(*ctx, arena, a.ln, s_in, xn, n);
      MetalSlice q = arena.alloc<float>(static_cast<size_t>(n) * HD),
                 k = arena.alloc<float>(static_cast<size_t>(n) * HD),
                 v = arena.alloc<float>(static_cast<size_t>(n) * HD),
                 gt = arena.alloc<float>(static_cast<size_t>(n) * HD);
      linear_fwd(*ctx, arena, a.q, xn, q, n, 0.0f, false);
      linear_fwd(*ctx, arena, a.k, xn, k, n, 0.0f, false);
      linear_fwd(*ctx, arena, a.v, xn, v, n, 0.0f, false);
      linear_fwd(*ctx, arena, a.gate, xn, gt, n, 0.0f, false);
      if (a.gateConst != 0.0f) m_add_const(*ctx, gt, a.gateConst, static_cast<size_t>(n) * HD);
      m_sigmoid(*ctx, gt, static_cast<size_t>(n) * HD);
      MetalSlice o = arena.alloc<float>(static_cast<size_t>(n) * HD);
      ctx->commit_and_wait();
      sdpa_fwd_reference_cpu(make_single_sdpa(a, n), q.ptr<float>(), k.ptr<float>(), v.ptr<float>(),
                             pl.ptr<float>(), cx.d_seq_mask.ptr<float>(), o.ptr<float>());
      ctx->begin_batch();
      MetalSlice og = arena.alloc<float>(static_cast<size_t>(n) * HD);
      m_mul(*ctx, og, o, gt, static_cast<size_t>(n) * HD);
      ctx->copy(s_out, s_in, static_cast<size_t>(n) * a.C * sizeof(float));
      linear_fwd(*ctx, arena, a.out, og, s_out, n, 1.0f, false);
    };

    auto ref_pf = [&](MPairformer& b, const MetalSlice& p_buf, const MetalSlice& s_buf) {
      ArenaScope sc(arena);
      b.triOut.divideByLength = b.triIn.divideByLength = dl.divideByLength;
      MetalSlice p1 = arena.alloc<float>(nn * Cz);
      trimul_fwd(*ctx, arena, b.triOut, p_buf, cx.d_pair_mask, p1, n, &p_buf, false);
      MetalSlice p2 = arena.alloc<float>(nn * Cz);
      trimul_fwd(*ctx, arena, b.triIn, p1, cx.d_pair_mask, p2, n, &p1, false);
      MetalSlice p4 = p2;
      if (b.hasGrid) {
        MetalSlice p3 = arena.alloc<float>(nn * Cz);
        ref_grid(b.grid1, p2, p3);
        p4 = arena.alloc<float>(nn * Cz);
        ref_grid(b.grid2, p3, p4);
      }
      ctx->copy(p_buf, p4, nn * Cz * sizeof(float));
      gt_fwd(*ctx, arena, b.pairTrans, p4, p_buf, nn, 1.0f, false);
      if (b.hasSingle) {
        MetalSlice s1 = arena.alloc<float>(static_cast<size_t>(n) * Cs);
        ref_single(b.single, s_buf, p_buf, s1);
        ctx->copy(s_buf, s1, static_cast<size_t>(n) * Cs * sizeof(float));
        gt_fwd(*ctx, arena, b.singleTrans, s1, s_buf, n, 1.0f, false);
      }
    };

    ctx->begin_batch();
    for (int k = 0; k < n_msa; ++k) {
      ArenaScope sc(arena);
      MMsaBlock& b = msa_blocks[k];
      MetalSlice p = arena.clone_f32(*ctx, pair, nn * Cz);
      // Force UNFACTORED direct OPM (`allow_factored=false`) to cross-check factored OPM!
      if (!b.updateFirst) opm_fwd(*ctx, arena, b.opm, msa, cx.d_msa_mask, p, cx.S, n, false, /*allow_factored=*/false);
      MetalSlice msaA = arena.clone_f32(*ctx, msa, static_cast<size_t>(cx.S) * n * Cm);
      pwa_fwd(*ctx, arena, b.att, msa, cx.d_msa_mask, cx.d_seq_mask, b.updateFirst ? pair : p, msaA, cx.S, n, false);
      ctx->copy(msa, msaA, static_cast<size_t>(cx.S) * n * Cm * sizeof(float));
      gt_fwd(*ctx, arena, b.trans, msaA, msa, static_cast<size_t>(cx.S) * n, 1.0f, false);
      if (b.updateFirst) opm_fwd(*ctx, arena, b.opm, msa, cx.d_msa_mask, p, cx.S, n, false, /*allow_factored=*/false);
      ref_pf(b.pairHalf, p, MetalSlice{});
      ctx->copy(pair, p, nn * Cz * sizeof(float));
    }
    if (double_add) m_add(*ctx, pair, z_in, nn * Cz);
    for (int k = 0; k < n_pf; ++k) {
      ref_pf(pf_blocks[k], pair, single);
    }
    MetalSlice ref_logits = arena.alloc<float>(nn * dh.bins);
    distogram_fwd(*ctx, arena, dh, pair, n, ref_logits);
    ctx->commit_and_wait();

    ref_pair_out.assign(pair.ptr<float>(), pair.ptr<float>() + nn * Cz);
    ref_single_out.assign(single.ptr<float>(), single.ptr<float>() + static_cast<size_t>(n) * Cs);
    ref_dgram_out.assign(ref_logits.ptr<float>(), ref_logits.ptr<float>() + nn * dh.bins);
  }

  StepMetrics eval_loss_and_grad_locked(const float* h_x_binder,
                                        int recycles,
                                        const LossConfig& loss_cfg,
                                        float* h_grad_binder,
                                        float* out_distogram_host) {
    if (cx.L == 0) throw std::runtime_error("prepare_complex() must be called before eval_loss_and_grad()");
    const size_t n_x = static_cast<size_t>(cx.Lb) * kNumAA;
    std::memcpy(cx.d_x_binder.cpu_ptr, h_x_binder, n_x * sizeof(float));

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
      ctx->begin_batch();
      conf_save = confidence_fwd(cx.d_pairs[n_msa + n_pf], cx.d_singles[n_pf], cx.d_tf, conf_out);
      ctx->commit_and_wait();
    }

    const auto t1 = std::chrono::steady_clock::now();

    if (out_distogram_host) {
      std::memcpy(out_distogram_host, cx.d_logits.cpu_ptr, nn * dh.bins * sizeof(float));
    }

    // Zero-copy unified-memory loss + exact gradient computation (FP64-accumulated, 0 atomics!)
    MetalSlice d_ddgram = arena.alloc<float>(nn * dh.bins);
    std::memset(d_ddgram.cpu_ptr, 0, nn * dh.bins * sizeof(float));
    MetalSlice d_dplddt = run_conf ? arena.alloc<float>(static_cast<size_t>(n) * ch.dense * losses::kPlddtBins) : MetalSlice{};
    MetalSlice d_dpae = run_conf ? arena.alloc<float>(nn * losses::kPaeBins) : MetalSlice{};
    if (run_conf) {
      std::memset(d_dplddt.cpu_ptr, 0, static_cast<size_t>(n) * ch.dense * losses::kPlddtBins * sizeof(float));
      std::memset(d_dpae.cpu_ptr, 0, nn * losses::kPaeBins * sizeof(float));
    }

    StepMetrics met = losses::compute_losses_and_grads_cpu(
        cx.d_logits.ptr<float>(),
        run_conf ? conf_out.plddt.ptr<float>() : nullptr,
        run_conf ? conf_out.pae.ptr<float>() : nullptr,
        cx.pb_slot_host.data(),
        cx.epitope.data(),
        n, cx.Lb, static_cast<int>(cx.epitope.size()),
        run_conf ? ch.dense : cx.dense,
        loss_cfg,
        d_ddgram.ptr<float>(),
        run_conf ? d_dplddt.ptr<float>() : nullptr,
        run_conf ? d_dpae.ptr<float>() : nullptr);

    // Backprop through ConfidenceHead if enabled
    MetalSlice d_dpair_conf, d_dsingle_conf, d_dtf_conf;
    if (run_conf) {
      ctx->begin_batch();
      d_dpair_conf = arena.zeros<float>(*ctx, nn * te.C);
      d_dsingle_conf = arena.zeros<float>(*ctx, static_cast<size_t>(n) * te.Cs);
      d_dtf_conf = arena.zeros<float>(*ctx, static_cast<size_t>(n) * te.F);
      confidence_bwd(conf_save, cx.d_singles[n_pf], d_dpae, d_dplddt, d_dpair_conf, d_dsingle_conf, d_dtf_conf);
      ctx->commit_and_wait();
    }

    // Backprop through trunk -> cx.d_grad_x [Lb, 20] (skip if h_grad_binder == nullptr for fast FD eval!)
    if (h_grad_binder != nullptr) {
      const ChunkedArena::Mark saved_tape_mark = cx.tape_arena_mark;
      cx.tape_arena_mark = arena.mark();
      run_trunk_backward_locked(d_ddgram, d_dpair_conf, d_dsingle_conf, d_dtf_conf, cx.d_grad_x);
      cx.tape_arena_mark = saved_tape_mark;
      std::memcpy(h_grad_binder, cx.d_grad_x.cpu_ptr, n_x * sizeof(float));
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
  std::memcpy(impl_->cx.d_x_binder.cpu_ptr, x_oh.data(), x_oh.size() * sizeof(float));
  impl_->run_trunk_forward_locked(impl_->cx.d_x_binder, /*recycles=*/0, /*use_fast_f16=*/false);

  std::vector<float> ref_pair, ref_single, ref_dgram;
  impl_->run_reference_forward_for_verify(ref_pair, ref_single, ref_dgram);
  rep.trunk_pair_rel_rms = rel_rms_f32(impl_->cx.d_pairs[n_msa + n_pf].ptr<float>(), ref_pair.data(), nn * Cz);
  rep.trunk_single_rel_rms = rel_rms_f32(impl_->cx.d_singles[n_pf].ptr<float>(), ref_single.data(), static_cast<size_t>(n) * Cs);
  rep.distogram_rel_rms = rel_rms_f32(impl_->cx.d_logits.ptr<float>(), ref_dgram.data(), nn * impl_->dh.bins);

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
  if (impl_->ctx) impl_->ctx->commit_and_wait();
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
// Tier A: JAX CPU-Platform XLA FFI Custom-Call Handlers (Apple Silicon Metal)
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

    std::memcpy(impl->cx.d_x_binder.cpu_ptr, x_binder.typed_data(),
                static_cast<size_t>(impl->cx.Lb) * kNumAA * sizeof(float));

    impl->run_trunk_forward_locked(impl->cx.d_x_binder, recycles, use_bf16);

    std::memcpy(out_dgram->typed_data(), impl->cx.d_logits.cpu_ptr, nn * impl->dh.bins * sizeof(float));
    std::memcpy(out_pair->typed_data(), impl->cx.d_pairs[n_msa + n_pf].cpu_ptr, nn * impl->te.C * sizeof(float));
    std::memcpy(out_single->typed_data(), impl->cx.d_singles[n_pf].cpu_ptr,
                static_cast<size_t>(n) * impl->te.Cs * sizeof(float));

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

    MetalSlice d_dg = impl->arena.alloc<float>(nn * impl->dh.bins);
    MetalSlice d_p = impl->arena.alloc<float>(nn * impl->te.C);
    MetalSlice d_s = impl->arena.alloc<float>(static_cast<size_t>(n) * impl->te.Cs);
    std::memcpy(d_dg.cpu_ptr, g_dgram.typed_data(), nn * impl->dh.bins * sizeof(float));
    std::memcpy(d_p.cpu_ptr, g_pair.typed_data(), nn * impl->te.C * sizeof(float));
    std::memcpy(d_s.cpu_ptr, g_single.typed_data(), static_cast<size_t>(n) * impl->te.Cs * sizeof(float));

    impl->cx.tape_arena_mark = impl->arena.mark();
    impl->run_trunk_backward_locked(d_dg, d_p, d_s, MetalSlice{}, impl->cx.d_grad_x);
    impl->cx.tape_arena_mark = saved_tape_mark;
    impl->arena.rewind(saved_tape_mark);

    std::memcpy(out_grad_x->typed_data(), impl->cx.d_grad_x.cpu_ptr,
                static_cast<size_t>(impl->cx.Lb) * kNumAA * sizeof(float));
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
