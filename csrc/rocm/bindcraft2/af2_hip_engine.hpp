#pragma once

#include "bc2_val_predictor.hpp"
#include "hip_compat.hpp"

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace bc2 {
namespace af2h {

struct HipSlice {
  void* d_ptr = nullptr;
  size_t bytes = 0;

  bool valid() const { return d_ptr != nullptr && bytes > 0; }

  template <typename T>
  T* ptr() const {
    return reinterpret_cast<T*>(d_ptr);
  }

  HipSlice subslice(size_t byte_off, size_t byte_len) const {
    return HipSlice{reinterpret_cast<uint8_t*>(d_ptr) + byte_off, byte_len};
  }
};

struct HipBuffer {
  void* d_ptr = nullptr;
  size_t bytes = 0;

  HipBuffer() = default;
  ~HipBuffer() { release(); }
  HipBuffer(const HipBuffer&) = delete;
  HipBuffer& operator=(const HipBuffer&) = delete;
  HipBuffer(HipBuffer&& o) noexcept : d_ptr(o.d_ptr), bytes(o.bytes) {
    o.d_ptr = nullptr;
    o.bytes = 0;
  }
  HipBuffer& operator=(HipBuffer&& o) noexcept {
    if (this != &o) {
      release();
      d_ptr = o.d_ptr;
      bytes = o.bytes;
      o.d_ptr = nullptr;
      o.bytes = 0;
    }
    return *this;
  }

  bool valid() const { return d_ptr != nullptr && bytes > 0; }

  void allocate(size_t nbytes) {
    release();
    size_t sz = std::max<size_t>(nbytes, 256);
    HIP_CHECK(hipMalloc(&d_ptr, sz));
    bytes = sz;
  }

  void release() {
    if (d_ptr) {
      (void)hipFree(d_ptr);
      d_ptr = nullptr;
      bytes = 0;
    }
  }

  HipSlice slice(size_t byte_off = 0, size_t byte_len = 0) const {
    size_t len = (byte_len == 0) ? (bytes > byte_off ? bytes - byte_off : 0) : byte_len;
    return HipSlice{reinterpret_cast<uint8_t*>(d_ptr) + byte_off, len};
  }
};

struct HipContext {
  int device = 0;
  int warp_size = 64;
  hipStream_t stream = nullptr;
  rocblas_handle blas = nullptr;

  HipContext();
  ~HipContext();
  HipContext(const HipContext&) = delete;
  HipContext& operator=(const HipContext&) = delete;

  void sync() const;
  void fill_zero(const HipSlice& dst, size_t nbytes) const;
  void copy(const HipSlice& dst, const HipSlice& src, size_t nbytes) const;
  void copy_h2d(const HipSlice& dst, const void* src, size_t nbytes) const;
  void copy_d2h(void* dst, const HipSlice& src, size_t nbytes) const;

  void gemm_batched(int batch, bool transA, bool transB, int M, int N, int K,
                    const HipSlice& A, size_t stA,
                    const HipSlice& B, size_t stB,
                    const HipSlice& C, size_t stC,
                    float alpha = 1.0f, float beta = 0.0f,
                    bool use_f16 = false) const;
};

// Growable chunked bump-pointer arena backed by discrete HIP HBM allocations.
// Existing HipSlice handles remain valid across chunk growth!
class ChunkedArena {
 public:
  static constexpr size_t kAlign = 256;
  static constexpr size_t kDefaultChunkBytes = 256ULL << 20;  // 256 MiB per chunk

  ChunkedArena() = default;
  ~ChunkedArena() { release(); }

  ChunkedArena(const ChunkedArena&) = delete;
  ChunkedArena& operator=(const ChunkedArena&) = delete;

  struct Mark {
    size_t chunk_idx = 0;
    size_t used = 0;
  };

  Mark mark() const { return Mark{cur_chunk_, cur_used_}; }
  void restore(Mark m) {
    cur_chunk_ = m.chunk_idx;
    cur_used_ = m.used;
  }
  void reset() {
    cur_chunk_ = 0;
    cur_used_ = 0;
  }

  HipSlice alloc_bytes(size_t nbytes) {
    if (nbytes == 0) nbytes = 4;
    const size_t aligned = (nbytes + kAlign - 1) & ~(kAlign - 1);
    while (cur_chunk_ < chunks_.size()) {
      if (cur_used_ + aligned <= chunks_[cur_chunk_]->bytes) {
        size_t off = cur_used_;
        cur_used_ += aligned;
        auto& b = *chunks_[cur_chunk_];
        return HipSlice{reinterpret_cast<uint8_t*>(b.d_ptr) + off, nbytes};
      }
      cur_chunk_++;
      cur_used_ = 0;
    }
    size_t cap = std::max(kDefaultChunkBytes, aligned);
    auto nb = std::make_unique<HipBuffer>();
    nb->allocate(cap);
    cur_chunk_ = chunks_.size();
    cur_used_ = aligned;
    HipSlice s{nb->d_ptr, nbytes};
    chunks_.push_back(std::move(nb));
    return s;
  }

  template <typename T>
  HipSlice alloc(size_t count) {
    return alloc_bytes(std::max<size_t>(1, count) * sizeof(T));
  }

  HipSlice alloc_zeros(HipContext& ctx, size_t count) {
    HipSlice s = alloc<float>(count);
    ctx.fill_zero(s, std::max<size_t>(1, count) * sizeof(float));
    return s;
  }

  HipSlice clone_f32(HipContext& ctx, const HipSlice& src, size_t count) {
    HipSlice dst = alloc<float>(count);
    ctx.copy(dst, src, count * sizeof(float));
    return dst;
  }

  size_t held_bytes() const {
    size_t total = 0;
    for (const auto& c : chunks_) total += c->bytes;
    return total;
  }

  void release() {
    chunks_.clear();
    cur_chunk_ = 0;
    cur_used_ = 0;
  }

 private:
  std::vector<std::unique_ptr<HipBuffer>> chunks_;
  size_t cur_chunk_ = 0;
  size_t cur_used_ = 0;
};

struct ArenaScope {
  ChunkedArena& arena;
  ChunkedArena::Mark saved;
  explicit ArenaScope(ChunkedArena& a) : arena(a), saved(a.mark()) {}
  ~ArenaScope() { arena.restore(saved); }
  ArenaScope(const ArenaScope&) = delete;
  ArenaScope& operator=(const ArenaScope&) = delete;
};

// ----------------------------------------------------------------------------
// Parameter Descriptors (matching colabfold-cuda/grad Haiku layout [K, N])
// ----------------------------------------------------------------------------

struct Param {
  std::string name;
  HipSlice w;
  size_t n = 0;
};

struct Linear {
  Param w, b;
  int K = 0, N = 0;
  bool hasBias = true;
};

struct LayerNorm {
  Param g, b;
  int C = 0;
  float eps = 1e-5f;
};

struct Attention {
  Param wq, wk, wv, wg, bg, wo, bo;
  int C = 0, H = 0, D = 0, O = 0;
  bool gating = true;
  HipSlice Wpack;  // Pre-packed [C, (3 or 4)*HD] at load time
};

struct GlobalAttention {
  Param wq, wk, wv, wg, bg, wo, bo;
  int C = 64, H = 8, D = 8;
};

struct Transition {
  LayerNorm ln;
  Linear l1, l2;
};

struct TriMul {
  LayerNorm lnIn, lnCenter;
  Linear proj, gate, out, gating;
  int C = 128, I = 128;
  bool outgoing = true;
  bool masked = true;
};

struct Opm {
  LayerNorm ln;
  Linear left, right;
  Param wo, bo;
  int C = 256, O = 32, Cz = 128;
  HipSlice wt;  // Pre-transposed [O, O*Cz] for factored OPM
};

struct RowAttn {
  LayerNorm qn, pn;
  Param feat2d;
  Attention at;
};

struct TriAttn {
  LayerNorm qn;
  Param feat2d;
  Attention at;
  bool perColumn = false;
};

struct ColAttn {
  LayerNorm qn;
  Attention at;
};

struct ColGlobal {
  LayerNorm qn;
  GlobalAttention at;
};

struct PairBlock {
  TriMul triOut, triIn;
  TriAttn triStart, triEnd;
  Transition trans;
  bool attnFirst = false;
  int Cz = 64, H = 4;
};

struct Block {
  bool extra = false;
  bool opmFirst = true;
  bool dropout = false;
  uint64_t dropSeed = 0;
  int Cm = 256, Cz = 128;
  Opm opm;
  RowAttn row;
  ColAttn col;
  ColGlobal colg;
  Transition msaTrans, pairTrans;
  TriMul triOut, triIn;
  TriAttn triStart, triEnd;
};

struct Embedder {
  int C = 256, Cz = 128, Ce = 64, F = 49, rel = 73;
  bool multimer = false;
  Linear msa, oneD, extra;
  Param left, leftB, right, rightB, dg, dgB, relW, relB;
  LayerNorm prevRow, prevPair;
};

struct Templates {
  bool multimer = true;
  LayerNorm qln;
  Linear w8, outLin;
  Param w[8], b[8];
  Linear emb;
  Param qw, kw, vw, ow, ob;
  int H = 0, D = 0;
  std::vector<PairBlock> blocks;
  LayerNorm outLn;
  int C = 64, Cz = 128;
  HipSlice wcat;  // Stacked [88, C] for multimer
};

struct TemplateRows {
  Linear single, proj;
  int F = 0;
};

struct StructureModule {
  int C = 384, C2 = 128, H = 12, Cs = 16, Pq = 4, Pv = 8, iterations = 8, Csc = 128;
  float positionScale = 10.0f;
  bool stopRotGradient = false;
  float dropRate = 0.0f;
  uint64_t dropSeed = 0;
  LayerNorm singleLn, pairLn, attnLn, transLn;
  Linear initial, qs, ks, vs, qp, kp, vp, b2d, out, tr0, tr1, tr2, quat;
  Param pointWeights;
  Linear scIn, scIn1, res1[2], res2[2], angles;
  int Fw() const { return H * Cs + 4 * H * Pv + H * C2; }
};

struct Heads {
  int Cm = 256, Cz = 128, Cs = 384, msaClasses = 22, dgBins = 64, paeBins = 64, plddtBins = 50, plddtHidden = 128;
  Linear single, plddt0, plddt1, plddtOut, pae, dgHalf, maskedMsa, resolved;
  LayerNorm plddtLn;
  bool hasPae = true;
};

// ----------------------------------------------------------------------------
// Saved Activations & Runtime Context
// ----------------------------------------------------------------------------

struct LnSave {
  HipSlice x, mean, rstd;
};

struct AttnSave {
  HipSlice x, qkvg, o, og;
  int B = 0, Q = 0, bdiv = 1;
};

struct GaSave {
  HipSlice x, k, v, g, w, wa, q;
  int B = 0, S = 0;
};

struct TransSave {
  LnSave ln;
  HipSlice xn, h;
  size_t rows = 0;
};

struct TriMulSave {
  LnSave lnIn, lnC;
  HipSlice xn, proj, gate, A, B, center, cn, og;
  int L = 0, batch = 1;
};

struct OpmSave {
  LnSave ln;
  HipSlice xn, lm, rm, norm;
  int S = 0, L = 0, batch = 1;
  bool factored = false;
};

struct TaSave {
  LnSave q;
  HipSlice xn, nb, maskT;
  AttnSave a;
};

struct PairBlockSave {
  TriMulSave tOut, tIn;
  TaSave st, en;
  TransSave tr;
};

struct BlockSave {
  int S = 0, L = 0, batch = 1;
  HipSlice msa0, pair0;
  HipSlice msa1, msa2, msa3;
  HipSlice pair1, pair2, pair3, pair4, pair5, pairOpm;
  OpmSave opm;
  LnSave rowQ, rowP;
  HipSlice rowXn, rowPn, rowNb;
  AttnSave rowA;
  LnSave colQ;
  HipSlice colX, colXn, colMask;
  AttnSave colA;
  GaSave colG;
  TransSave msaT, pairT;
  TriMulSave tOut, tIn;
  LnSave stQ, enQ;
  HipSlice stXn, enX, enXn, stNb, enNb, pairMaskT;
  AttnSave stA, enA;
};

struct TemplatesSave {
  std::vector<HipSlice> ins, outs, reps;
  std::vector<LnSave> lo;
  HipSlice qn, qterm, summed;
  LnSave lq;
  HipSlice q, k, v, w, o;
  int L = 0, T = 0;
};

struct SmRun {
  HipSlice initial, act0, act2d, b2d, w, ri;
  LnSave ls, lp;
  std::vector<HipSlice> acts, rigs;
  HipSlice traj, unAll, anglesAll, un, angles, pos14, pos37, frames;
  int L = 0;
};

struct HeadSave {
  HipSlice singleOut, lnA, h0, r0, h1, r1, dgh;
  LnSave ln;
};

struct HeadOut {
  HipSlice single, plddt, pae, distogram, maskedMsa, resolved;
};

struct ResidueTables {
  HipSlice defaultFrames, litPos, atom14Mask, atom37Mask;
  HipSlice atom14Group, atom37To14;
  HipSlice aatype;
};

struct EmbedInputs {
  HipSlice msaFeat, aatype, ri, asym, entity, sym;
  HipSlice extraMsa, hasDel, delVal;
  HipSlice prevRow, prevPair, prevPos;
  HipSlice targetFeat, offset;
  int L = 0, N = 0, E = 0;
};

struct ResidentCheckpoint {
  std::string name;
  CheckpointMeta meta;
  Embedder emb;
  Templates tmpl;
  TemplateRows tmplRows;
  std::vector<Block> extraBlocks;
  std::vector<Block> mainBlocks;
  StructureModule sm;
  Heads heads;
  HipBuffer weight_slab;
  HipBuffer packed_slab;
  HipBuffer weight_slab_f16;
  HipBuffer packed_slab_f16;
};

// Scoped opt-in FP16 fast-forward GEMM guard (active when use_bf16=true; strict FP32 when false)
struct FastF16Scope {
  const ResidentCheckpoint* prev;
  explicit FastF16Scope(const ResidentCheckpoint* ckpt);
  ~FastF16Scope();
  FastF16Scope(const FastF16Scope&) = delete;
  FastF16Scope& operator=(const FastF16Scope&) = delete;
};

// Parameter iteration helpers (exact Haiku parameter names matching weights.py)
using ParamFn = std::function<void(const std::string&, Param&, size_t)>;
void for_each_param(Embedder& e, const ParamFn& f);
void for_each_param(Templates& m, bool multimer, int nb, int H, int factor, int attH, int attD, const ParamFn& f);
void for_each_param(TemplateRows& r, int F, const ParamFn& f);
void for_each_param(Block& b, const ParamFn& f);
void for_each_param(StructureModule& m, const ParamFn& f);
void for_each_param(Heads& h, const ParamFn& f);

// Global HIP context
HipContext& af2_hip_ctx();

// Pre-pack frozen checkpoint weights (QKV(G), OPM wt, multimer template wcat, FP16 shadow slabs)
void prepack_checkpoint(HipContext& ctx, ResidentCheckpoint& ckpt);

// Core AF2 primitives
uint64_t mix64_host(uint64_t x);

void pair_mask_fwd(HipContext& ctx, const HipSlice& seqMask, const HipSlice& pairMask, int L);
void atom37_mask_fwd(HipContext& ctx, const HipSlice& aatype, const HipSlice& seqMask,
                     const HipSlice& table37, const HipSlice& outMask, int L);
void tmpl_pair_feat_fwd(HipContext& ctx, const HipSlice& tAatype, const HipSlice& tPos,
                        const HipSlice& tMask, const HipSlice& asymId, const HipSlice& F,
                        int L, bool multimer, bool maskInterchain);

void linear_fwd(HipContext& ctx, const Linear& l, const HipSlice& x, const HipSlice& y,
                size_t rows, float beta = 0.0f);
void linear_bwd_dx(HipContext& ctx, const Linear& l, const HipSlice& dy, const HipSlice& dx,
                   size_t rows, bool accumulate = false);

void embed_forward(HipContext& ctx, ChunkedArena& arena, const Embedder& e, const EmbedInputs& in,
                   const HipSlice& msa, const HipSlice& pair, const HipSlice& extra);
void embed_backward_inputs(HipContext& ctx, ChunkedArena& arena, const Embedder& e, const EmbedInputs& in,
                           const HipSlice& dmsa, const HipSlice& dpair,
                           const HipSlice& dMsaFeat, const HipSlice& dTargetFeat);

void rows_forward(HipContext& ctx, ChunkedArena& arena, const TemplateRows& r,
                  const HipSlice& feat, const HipSlice& out, size_t rows);

TemplatesSave templates_forward(HipContext& ctx, ChunkedArena& arena, const Templates& m,
                                const std::vector<HipSlice>& F, const HipSlice& pair,
                                const HipSlice& pairMask, int L, const HipSlice& out);
void templates_backward(HipContext& ctx, ChunkedArena& arena, const Templates& m,
                        const std::vector<HipSlice>& F, const TemplatesSave& s,
                        const HipSlice& pair, const HipSlice& pairMask,
                        const HipSlice& dout, const HipSlice& dpair);

BlockSave block_forward(HipContext& ctx, ChunkedArena& arena, const Block& b,
                        const HipSlice& msa, const HipSlice& pair,
                        const HipSlice& msaMask, const HipSlice& pairMask,
                        const HipSlice& msaOut, const HipSlice& pairOut,
                        int S, int L, int batch = 1);
void block_forward_nosave(HipContext& ctx, ChunkedArena& arena, const Block& b,
                          const HipSlice& msa, const HipSlice& pair,
                          const HipSlice& msaMask, const HipSlice& pairMask,
                          const HipSlice& msaOut, const HipSlice& pairOut,
                          int S, int L, int batch = 1);
void block_backward(HipContext& ctx, ChunkedArena& arena, const Block& b, const BlockSave& s,
                    const HipSlice& msaMask, const HipSlice& pairMask,
                    const HipSlice& dm, const HipSlice& dp);

void sm_forward(HipContext& ctx, ChunkedArena& arena, const StructureModule& m, SmRun& r,
                const HipSlice& single, const HipSlice& pair, const HipSlice& mask,
                const ResidueTables& T, int L);
void sm_backward(HipContext& ctx, ChunkedArena& arena, const StructureModule& m, const SmRun& r,
                 const HipSlice& mask, const ResidueTables& T,
                 const HipSlice& dactLast, const HipSlice& dpos37,
                 const HipSlice& dsingle, const HipSlice& dpair);

HeadSave heads_forward(HipContext& ctx, ChunkedArena& arena, const Heads& h,
                       const HipSlice& msa, const HipSlice& pair, const HipSlice& act,
                       int L, int N, HeadOut& o);
void heads_backward(HipContext& ctx, ChunkedArena& arena, const Heads& h, const HeadSave& s,
                    const HipSlice& pair, const HipSlice& act, int L, int N,
                    const HeadOut& d, const HipSlice& dmsa, const HipSlice& dpair,
                    const HipSlice& dact);

}  // namespace af2h
}  // namespace bc2
