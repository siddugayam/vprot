#include "bc2_val_predictor.hpp"
#include "bc2_design_trunk.hpp"
#include "af2_hip_engine.hpp"

#include <xla/ffi/api/ffi.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace bc2 {

namespace ffi = xla::ffi;
using namespace af2h;

namespace {

struct DeviceResidueTables {
  bool ready = false;
  HipBuffer slab;
  HipSlice defaultFrames, litPos, atom14Mask, atom37Mask, atom14Group, atom37To14;
  std::vector<float> atom37_mask_host;

  void release() {
    slab.release();
    defaultFrames = litPos = atom14Mask = atom37Mask = atom14Group = atom37To14 = HipSlice{};
    atom37_mask_host.clear();
    ready = false;
  }
};

struct HipStackTape {
  std::vector<Block> blocks;
  std::vector<HipBuffer> msaIn;   // [nBlocks + 1]
  std::vector<HipBuffer> pairIn;  // [nBlocks + 1]
  int S = 0, L = 0, batch = 1;

  size_t bytes_held() const {
    size_t total = 0;
    for (const auto& b : msaIn) total += b.bytes;
    for (const auto& b : pairIn) total += b.bytes;
    return total;
  }

  void release() {
    msaIn.clear();
    pairIn.clear();
    blocks.clear();
    S = L = 0; batch = 1;
  }

  void ensure_buffers(size_t nBlocks, size_t msa_elems, size_t pair_elems) {
    if (msaIn.size() != nBlocks + 1) msaIn.resize(nBlocks + 1);
    if (pairIn.size() != nBlocks + 1) pairIn.resize(nBlocks + 1);
    size_t mb = std::max<size_t>(1, msa_elems) * sizeof(float);
    size_t pb = std::max<size_t>(1, pair_elems) * sizeof(float);
    for (size_t i = 0; i <= nBlocks; ++i) {
      if (!msaIn[i].valid() || msaIn[i].bytes < mb) msaIn[i].allocate(mb);
      if (!pairIn[i].valid() || pairIn[i].bytes < pb) pairIn[i].allocate(pb);
    }
  }

  static HipSlice slice_of(const HipBuffer& b, size_t count) {
    return HipSlice{b.d_ptr, std::max<size_t>(1, count) * sizeof(float)};
  }

  void forward_save(HipContext& ctx, ChunkedArena& arena,
                    const HipSlice& msa0, const HipSlice& pair0,
                    const HipSlice& msaMask, const HipSlice& pairMask,
                    int S_, int L_, int batch_) {
    S = S_; L = L_; batch = batch_;
    const size_t nBlocks = blocks.size();
    const int Cm = blocks[0].Cm, Cz = blocks[0].Cz;
    const size_t msa_elems = static_cast<size_t>(batch) * S * L * Cm;
    const size_t pair_elems = static_cast<size_t>(batch) * L * L * Cz;
    ensure_buffers(nBlocks, msa_elems, pair_elems);

    ctx.copy(slice_of(msaIn[0], msa_elems), msa0, msa_elems * sizeof(float));
    ctx.copy(slice_of(pairIn[0], pair_elems), pair0, pair_elems * sizeof(float));

    for (size_t k = 0; k < nBlocks; ++k) {
      block_forward_nosave(ctx, arena, blocks[k],
                           slice_of(msaIn[k], msa_elems), slice_of(pairIn[k], pair_elems),
                           msaMask, pairMask,
                           slice_of(msaIn[k + 1], msa_elems), slice_of(pairIn[k + 1], pair_elems),
                           S, L, batch);
    }
  }

  void backward_remat(HipContext& ctx, ChunkedArena& arena,
                      const HipSlice& msaMask, const HipSlice& pairMask,
                      const HipSlice& dm, const HipSlice& dp) {
    const size_t nBlocks = blocks.size();
    const int Cm = blocks[0].Cm, Cz = blocks[0].Cz;
    const size_t msa_elems = static_cast<size_t>(batch) * S * L * Cm;
    const size_t pair_elems = static_cast<size_t>(batch) * L * L * Cz;

    for (size_t k = nBlocks; k-- > 0;) {
      ArenaScope sc(arena);
      HipSlice mOutTmp = arena.alloc<float>(msa_elems);
      HipSlice pOutTmp = arena.alloc<float>(pair_elems);
      BlockSave sv = block_forward(ctx, arena, blocks[k],
                                   slice_of(msaIn[k], msa_elems), slice_of(pairIn[k], pair_elems),
                                   msaMask, pairMask, mOutTmp, pOutTmp, S, L, batch);
      block_backward(ctx, arena, blocks[k], sv, msaMask, pairMask, dm, dp);
    }
  }

  HipSlice last_msa() const {
    const int Cm = blocks[0].Cm;
    return slice_of(msaIn.back(), static_cast<size_t>(batch) * S * L * Cm);
  }
  HipSlice last_pair() const {
    const int Cz = blocks[0].Cz;
    return slice_of(pairIn.back(), static_cast<size_t>(batch) * L * L * Cz);
  }
};

void forward_ping_pong(HipContext& ctx, ChunkedArena& arena, const std::vector<Block>& blocks,
                       const HipSlice& msa0, const HipSlice& pair0,
                       const HipSlice& msaMask, const HipSlice& pairMask,
                       const HipSlice& msaOut, const HipSlice& pairOut,
                       int S, int L, int batch) {
  const size_t nBlocks = blocks.size();
  const int Cm = blocks[0].Cm, Cz = blocks[0].Cz;
  const size_t msa_elems = static_cast<size_t>(batch) * S * L * Cm;
  const size_t pair_elems = static_cast<size_t>(batch) * L * L * Cz;

  ArenaScope sc(arena);
  HipSlice mA = arena.clone_f32(ctx, msa0, msa_elems);
  HipSlice pA = arena.clone_f32(ctx, pair0, pair_elems);
  HipSlice mB = arena.alloc<float>(msa_elems);
  HipSlice pB = arena.alloc<float>(pair_elems);

  for (size_t k = 0; k < nBlocks; ++k) {
    bool last = (k + 1 == nBlocks);
    HipSlice mDst = last ? msaOut : mB;
    HipSlice pDst = last ? pairOut : pB;
    block_forward_nosave(ctx, arena, blocks[k], mA, pA, msaMask, pairMask, mDst, pDst, S, L, batch);
    if (!last) { std::swap(mA, mB); std::swap(pA, pB); }
  }
}

void apply_block_dropout(std::vector<Block>& blocks, bool dropout, uint64_t seed, uint64_t salt) {
  for (size_t i = 0; i < blocks.size(); ++i) {
    uint64_t block_salt = (salt * 0x9e3779b97f4a7c15ull) ^ static_cast<uint64_t>(i);
    blocks[i].dropout = dropout;
    blocks[i].dropSeed = dropout ? mix64_host(seed ^ block_salt) : 0ull;
  }
}

StructureModule make_sm_for_pass(const StructureModule& base, bool dropout, uint64_t seed, uint64_t salt) {
  StructureModule sm = base;
  uint64_t sm_salt = salt * 0xbf58476d1ce4e5b9ull;
  sm.dropRate = dropout ? 0.1f : 0.0f;
  sm.dropSeed = dropout ? mix64_host(seed ^ sm_salt) : 0ull;
  return sm;
}

template <typename T>
HipSlice upload_to_arena(HipContext& ctx, ChunkedArena& arena, const T* host_ptr, size_t count) {
  HipSlice s = arena.alloc<T>(count);
  if (count > 0 && host_ptr != nullptr) {
    ctx.copy_h2d(s, host_ptr, count * sizeof(T));
  }
  return s;
}

struct DesignTape {
  bool valid = false;
  int64_t tape_id = 0;
  int64_t pending_fwd_count = 0;
  int32_t model_id = -1;
  int B = 1, L = 0, N = 0, T = 0, E = 1;
  bool mask_template_interchain = true;
  bool dropout = false;
  uint64_t drop_seed = 0;

  ChunkedArena arena;
  HipStackTape extraWork;
  HipStackTape mainWork;

  HipSlice pairMask;
  HipSlice extraMsa, extraHasDel, extraDelVal, extraMask;
  std::vector<HipSlice> tmplPairFeats;
  HipSlice tmplRowsAct;
  HipSlice pairBeforeTmpl;
  HipSlice mainMsaMask;
  HipSlice single;
  HipSlice seqMaskDev;

  std::vector<TemplatesSave> tmplSaves;
  std::vector<SmRun> smRuns;
  std::vector<HeadSave> headSaves;
  std::vector<HeadOut> headOuts;

  void release_all() {
    valid = false;
    pending_fwd_count = 0;
    model_id = -1;
    extraWork.release();
    mainWork.release();
    tmplPairFeats.clear();
    tmplSaves.clear();
    smRuns.clear();
    headSaves.clear();
    headOuts.clear();
    arena.release();
  }
};

DesignTape& global_design_tape() {
  static DesignTape tape;
  return tape;
}

std::atomic<int64_t> g_next_tape_id{1};

uint64_t unpack_seed(const int32_t* p) {
  if (!p) return 0ull;
  return static_cast<uint64_t>(static_cast<uint32_t>(p[0])) |
         (static_cast<uint64_t>(static_cast<uint32_t>(p[1])) << 32);
}

}  // namespace

// ============================================================================
// WeightPool Implementation
// ============================================================================

struct WeightPool::Impl {
  mutable std::mutex mu;
  DeviceResidueTables tables;
  std::vector<std::unique_ptr<ResidentCheckpoint>> checkpoints;
  std::unordered_map<std::string, int> name_to_id;

  ResidentCheckpoint* get_by_id_locked(int id) const {
    if (id < 0 || id >= static_cast<int>(checkpoints.size()) || !checkpoints[id]) return nullptr;
    return checkpoints[id].get();
  }
};

WeightPool::WeightPool() : impl_(new Impl()) {}
WeightPool::~WeightPool() { delete impl_; }

void WeightPool::set_residue_tables(const std::unordered_map<std::string, HostTensor>& tables) {
  std::lock_guard<std::mutex> lock(impl_->mu);
  impl_->tables.release();

  struct Entry { const char* key; size_t numel; bool is_i32; HipSlice* dst; };
  std::vector<Entry> entries = {
      {"default_frames", 21 * 8 * 4 * 4, false, &impl_->tables.defaultFrames},
      {"lit_pos", 21 * 14 * 3, false, &impl_->tables.litPos},
      {"atom14_mask", 21 * 14, false, &impl_->tables.atom14Mask},
      {"atom37_mask", 21 * 37, false, &impl_->tables.atom37Mask},
      {"atom14_group", 21 * 14, true, &impl_->tables.atom14Group},
      {"atom37_to_14", 21 * 37, true, &impl_->tables.atom37To14},
  };

  size_t total = 0;
  std::vector<size_t> offs(entries.size());
  for (size_t i = 0; i < entries.size(); ++i) {
    auto it = tables.find(entries[i].key);
    if (it == tables.end()) throw std::runtime_error(std::string("Missing residue table: ") + entries[i].key);
    if (it->second.is_int32 != entries[i].is_i32 || it->second.numel != entries[i].numel) {
      throw std::runtime_error(std::string("Residue table shape/dtype mismatch for: ") + entries[i].key);
    }
    offs[i] = (total + 255ull) & ~255ull;
    total = offs[i] + entries[i].numel * 4ull;
  }

  const size_t alloc_sz = std::max<size_t>(256, total);
  std::vector<uint8_t> staging(alloc_sz, 0);
  for (size_t i = 0; i < entries.size(); ++i) {
    const auto& ht = tables.at(entries[i].key);
    std::memcpy(staging.data() + offs[i], ht.data, entries[i].numel * 4ull);
  }
  const auto& ht37 = tables.at("atom37_mask");
  impl_->tables.atom37_mask_host.assign(
      reinterpret_cast<const float*>(ht37.data),
      reinterpret_cast<const float*>(ht37.data) + 21 * 37);

  impl_->tables.slab.allocate(alloc_sz);
  HIP_CHECK(hipMemcpy(impl_->tables.slab.d_ptr, staging.data(), alloc_sz, hipMemcpyHostToDevice));
  auto* d_base = reinterpret_cast<uint8_t*>(impl_->tables.slab.d_ptr);
  for (size_t i = 0; i < entries.size(); ++i) {
    *entries[i].dst = HipSlice{d_base + offs[i], entries[i].numel * 4ull};
  }
  impl_->tables.ready = true;
}

bool WeightPool::has_residue_tables() const {
  std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->tables.ready;
}

int WeightPool::load_checkpoint(const std::string& name, const CheckpointMeta& meta,
                                const std::unordered_map<std::string, HostTensor>& params) {
  std::lock_guard<std::mutex> lock(impl_->mu);
  auto existing = impl_->name_to_id.find(name);
  if (existing != impl_->name_to_id.end()) return existing->second;

  auto ckpt = std::make_unique<ResidentCheckpoint>();
  ckpt->name = name;
  ckpt->meta = meta;

  struct PendingBind {
    std::string key;
    Param* param;
    const void* src;
    size_t len;
    size_t byte_off;
  };
  std::vector<PendingBind> pending;
  pending.reserve(4096);
  size_t total_bytes = 0;

  auto bind_param = [&](const std::string& key, Param& p, size_t expected_len) {
    auto it = params.find(key);
    if (it == params.end()) {
      throw std::runtime_error("Checkpoint '" + name + "' missing parameter: " + key);
    }
    if (it->second.is_int32 || it->second.numel != expected_len) {
      std::ostringstream oss;
      oss << "Checkpoint '" << name << "' parameter '" << key << "' size mismatch: got "
          << it->second.numel << ", expected " << expected_len;
      throw std::runtime_error(oss.str());
    }
    size_t aligned_off = (total_bytes + 255ull) & ~255ull;
    pending.push_back(PendingBind{key, &p, it->second.data, expected_len, aligned_off});
    total_bytes = aligned_off + expected_len * sizeof(float);
  };

  ckpt->emb.multimer = meta.is_multimer;
  for_each_param(ckpt->emb, bind_param);

  if (meta.has_templates) {
    for_each_param(ckpt->tmpl, meta.is_multimer, meta.n_tmpl_blocks, meta.tmpl_heads,
                   meta.tmpl_factor, meta.tmpl_att_heads, meta.tmpl_att_dim, bind_param);
    for_each_param(ckpt->tmplRows, meta.tmpl_row_features, bind_param);
  }

  ckpt->extraBlocks.resize(meta.n_extra_blocks);
  for (int k = 0; k < meta.n_extra_blocks; ++k) {
    Block& b = ckpt->extraBlocks[k];
    b.extra = true; b.Cm = ckpt->emb.Ce; b.opmFirst = meta.is_multimer; b.dropout = false;
    for_each_param(b, [&](const std::string& nm, Param& p, size_t len) {
      bind_param("evoformer/extra_msa_stack/" + nm + "@" + std::to_string(k), p, len);
    });
  }

  ckpt->mainBlocks.resize(meta.n_main_blocks);
  for (int k = 0; k < meta.n_main_blocks; ++k) {
    Block& b = ckpt->mainBlocks[k];
    b.extra = false; b.Cm = ckpt->emb.C; b.opmFirst = meta.is_multimer; b.dropout = false;
    for_each_param(b, [&](const std::string& nm, Param& p, size_t len) {
      bind_param("evoformer/evoformer_iteration/" + nm + "@" + std::to_string(k), p, len);
    });
  }

  ckpt->sm.positionScale = meta.position_scale;
  ckpt->sm.dropRate = 0.0f;
  ckpt->sm.stopRotGradient = false;
  for_each_param(ckpt->sm, bind_param);

  ckpt->heads.hasPae = meta.has_pae;
  ckpt->heads.msaClasses = meta.msa_classes;
  for_each_param(ckpt->heads, bind_param);

  const size_t alloc_sz = std::max<size_t>(256, total_bytes);
  std::vector<uint8_t> staging(alloc_sz, 0);
  for (const auto& item : pending) {
    std::memcpy(staging.data() + item.byte_off, item.src, item.len * sizeof(float));
  }
  ckpt->weight_slab.allocate(alloc_sz);
  HIP_CHECK(hipMemcpy(ckpt->weight_slab.d_ptr, staging.data(), alloc_sz, hipMemcpyHostToDevice));
  auto* d_base = reinterpret_cast<uint8_t*>(ckpt->weight_slab.d_ptr);
  for (const auto& item : pending) {
    item.param->name = item.key;
    item.param->n = item.len;
    item.param->w = HipSlice{d_base + item.byte_off, item.len * sizeof(float)};
  }

  prepack_checkpoint(af2_hip_ctx(), *ckpt);

  int id = static_cast<int>(impl_->checkpoints.size());
  impl_->checkpoints.push_back(std::move(ckpt));
  impl_->name_to_id[name] = id;
  return id;
}

int WeightPool::get_model_id(const std::string& name) const {
  std::lock_guard<std::mutex> lock(impl_->mu);
  auto it = impl_->name_to_id.find(name);
  if (it == impl_->name_to_id.end()) {
    throw std::runtime_error("Checkpoint not loaded in BC2WeightPool: " + name);
  }
  return it->second;
}

bool WeightPool::has_model(const std::string& name) const {
  std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->name_to_id.find(name) != impl_->name_to_id.end();
}

std::vector<std::string> WeightPool::loaded_models() const {
  std::lock_guard<std::mutex> lock(impl_->mu);
  std::vector<std::string> out;
  for (const auto& c : impl_->checkpoints) {
    if (c) out.push_back(c->name);
  }
  return out;
}

void WeightPool::unload_all() {
  std::lock_guard<std::mutex> lock(impl_->mu);
  global_design_tape().release_all();
  impl_->checkpoints.clear();
  impl_->name_to_id.clear();
  impl_->tables.release();
}

WeightPool& global_weight_pool() {
  static WeightPool pool;
  return pool;
}

// ============================================================================
// Core Differentiable Forward & Backward Bodies
// ============================================================================

namespace {

void run_differentiable_pass_locked(
    DesignTape& tape,
    ResidentCheckpoint& ckpt,
    const DeviceResidueTables& tables,
    const float* target_feat_host,
    const float* msa_feat_host,
    const int* aatype_host,
    const int* residue_index_host,
    const int* offset_host,
    const int* asym_id_host,
    const int* entity_id_host,
    const int* sym_id_host,
    const float* seq_mask_host,
    const float* msa_mask_host,
    const int* template_aatype_host,
    const float* template_pos_host,
    const float* template_mask_host,
    const float* template_1d_feat_host,
    const float* template_1d_mask_host,
    const float* prev_row_host,
    const float* prev_pair_host,
    const float* prev_pos_host,
    int B, int L, int N, int T, int RF,
    bool mask_template_interchain,
    bool dropout,
    uint64_t drop_seed) {
  HipContext& ctx = af2_hip_ctx();
  ChunkedArena& arena = tape.arena;
  arena.reset();

  const int E = 1;
  const size_t pairs = static_cast<size_t>(L) * L;
  const size_t bPairs = static_cast<size_t>(B) * pairs;
  const int nEff = N + (ckpt.meta.has_templates ? T : 0);

  tape.valid = false;
  tape.B = B; tape.L = L; tape.N = N; tape.T = T; tape.E = E;
  tape.mask_template_interchain = mask_template_interchain;
  tape.dropout = dropout;
  tape.drop_seed = drop_seed;

  HipSlice target_feat = upload_to_arena(ctx, arena, target_feat_host, static_cast<size_t>(B) * L * 21);
  HipSlice msa_feat = upload_to_arena(ctx, arena, msa_feat_host, static_cast<size_t>(B) * N * L * 49);
  HipSlice aatype = upload_to_arena(ctx, arena, aatype_host, static_cast<size_t>(B) * L);
  HipSlice residue_index = upload_to_arena(ctx, arena, residue_index_host, static_cast<size_t>(L));
  HipSlice offset = upload_to_arena(ctx, arena, offset_host, pairs);
  HipSlice asym_id = upload_to_arena(ctx, arena, asym_id_host, static_cast<size_t>(L));
  HipSlice entity_id = upload_to_arena(ctx, arena, entity_id_host, static_cast<size_t>(L));
  HipSlice sym_id = upload_to_arena(ctx, arena, sym_id_host, static_cast<size_t>(L));
  HipSlice seq_mask = upload_to_arena(ctx, arena, seq_mask_host, static_cast<size_t>(L));
  HipSlice msa_mask = upload_to_arena(ctx, arena, msa_mask_host, static_cast<size_t>(N) * L);
  HipSlice prevRow = upload_to_arena(ctx, arena, prev_row_host, static_cast<size_t>(B) * L * 256);
  HipSlice prevPair = upload_to_arena(ctx, arena, prev_pair_host, bPairs * 128);
  HipSlice prevPos = upload_to_arena(ctx, arena, prev_pos_host, static_cast<size_t>(B) * L * 111);
  tape.seqMaskDev = seq_mask;

  HipSlice template_aatype, template_pos, template_mask, template_1d_feat, template_1d_mask;
  if (ckpt.meta.has_templates && T > 0) {
    template_aatype = upload_to_arena(ctx, arena, template_aatype_host, static_cast<size_t>(T) * L);
    template_pos = upload_to_arena(ctx, arena, template_pos_host, static_cast<size_t>(T) * L * 111);
    template_mask = upload_to_arena(ctx, arena, template_mask_host, static_cast<size_t>(T) * L * 37);
    template_1d_feat = upload_to_arena(ctx, arena, template_1d_feat_host, static_cast<size_t>(T) * L * RF);
    template_1d_mask = upload_to_arena(ctx, arena, template_1d_mask_host, static_cast<size_t>(T) * L);
  }

  tape.pairMask = arena.alloc<float>(bPairs);
  pair_mask_fwd(ctx, seq_mask, tape.pairMask, L);
  for (int b = 1; b < B; ++b) {
    ctx.copy(tape.pairMask.subslice(static_cast<size_t>(b) * pairs * sizeof(float), pairs * sizeof(float)),
             tape.pairMask, pairs * sizeof(float));
  }

  tape.extraMsa = arena.alloc_zeros(ctx, static_cast<size_t>(E) * L);
  tape.extraHasDel = arena.alloc_zeros(ctx, static_cast<size_t>(E) * L);
  tape.extraDelVal = arena.alloc_zeros(ctx, static_cast<size_t>(E) * L);
  tape.extraMask = arena.alloc_zeros(ctx, static_cast<size_t>(B) * E * L);

  tape.tmplPairFeats.clear();
  tape.tmplRowsAct = HipSlice{};
  if (ckpt.meta.has_templates && T > 0) {
    tape.tmplPairFeats.reserve(T);
    for (int t = 0; t < T; ++t) {
      HipSlice F = arena.alloc<float>(pairs * 88);
      tmpl_pair_feat_fwd(ctx,
                         template_aatype.subslice(static_cast<size_t>(t) * L * sizeof(int32_t), static_cast<size_t>(L) * sizeof(int32_t)),
                         template_pos.subslice(static_cast<size_t>(t) * L * 111 * sizeof(float), static_cast<size_t>(L) * 111 * sizeof(float)),
                         template_mask.subslice(static_cast<size_t>(t) * L * 37 * sizeof(float), static_cast<size_t>(L) * 37 * sizeof(float)),
                         asym_id, F, L, ckpt.meta.is_multimer, mask_template_interchain);
      tape.tmplPairFeats.push_back(F);
    }
    tape.tmplRowsAct = arena.alloc<float>(static_cast<size_t>(T) * L * 256);
    rows_forward(ctx, arena, ckpt.tmplRows, template_1d_feat, tape.tmplRowsAct, static_cast<size_t>(T) * L);
  }

  HipSlice msa = arena.alloc<float>(static_cast<size_t>(B) * N * L * 256);
  HipSlice pair = arena.alloc<float>(bPairs * 128);
  HipSlice extra = arena.alloc<float>(static_cast<size_t>(B) * E * L * 64);

  tape.pairBeforeTmpl = (ckpt.meta.has_templates && T > 0) ? arena.alloc<float>(bPairs * 128) : HipSlice{};
  tape.tmplSaves.clear();
  if (ckpt.meta.has_templates && T > 0) tape.tmplSaves.resize(B);

  for (int b = 0; b < B; ++b) {
    EmbedInputs embIn{};
    embIn.L = L; embIn.N = N; embIn.E = E;
    embIn.msaFeat = msa_feat.subslice(static_cast<size_t>(b) * N * L * 49 * sizeof(float), static_cast<size_t>(N) * L * 49 * sizeof(float));
    embIn.aatype = aatype.subslice(static_cast<size_t>(b) * L * sizeof(int32_t), static_cast<size_t>(L) * sizeof(int32_t));
    embIn.ri = residue_index; embIn.asym = asym_id; embIn.entity = entity_id; embIn.sym = sym_id;
    embIn.extraMsa = tape.extraMsa; embIn.hasDel = tape.extraHasDel; embIn.delVal = tape.extraDelVal;
    embIn.prevRow = prevRow.subslice(static_cast<size_t>(b) * L * 256 * sizeof(float), static_cast<size_t>(L) * 256 * sizeof(float));
    embIn.prevPair = prevPair.subslice(static_cast<size_t>(b) * pairs * 128 * sizeof(float), pairs * 128 * sizeof(float));
    embIn.prevPos = prevPos.subslice(static_cast<size_t>(b) * L * 111 * sizeof(float), static_cast<size_t>(L) * 111 * sizeof(float));
    embIn.targetFeat = target_feat.subslice(static_cast<size_t>(b) * L * 21 * sizeof(float), static_cast<size_t>(L) * 21 * sizeof(float));
    embIn.offset = offset;

    HipSlice msaB = msa.subslice(static_cast<size_t>(b) * N * L * 256 * sizeof(float), static_cast<size_t>(N) * L * 256 * sizeof(float));
    HipSlice pairB = pair.subslice(static_cast<size_t>(b) * pairs * 128 * sizeof(float), pairs * 128 * sizeof(float));
    HipSlice extraB = extra.subslice(static_cast<size_t>(b) * E * L * 64 * sizeof(float), static_cast<size_t>(E) * L * 64 * sizeof(float));
    embed_forward(ctx, arena, ckpt.emb, embIn, msaB, pairB, extraB);

    if (ckpt.meta.has_templates && T > 0) {
      HipSlice pbtB = tape.pairBeforeTmpl.subslice(static_cast<size_t>(b) * pairs * 128 * sizeof(float), pairs * 128 * sizeof(float));
      ctx.copy(pbtB, pairB, pairs * 128 * sizeof(float));
      tape.tmplSaves[b] = templates_forward(ctx, arena, ckpt.tmpl, tape.tmplPairFeats, pbtB, tape.pairMask, L, pairB);
    }
  }

  tape.extraWork.blocks = ckpt.extraBlocks;
  apply_block_dropout(tape.extraWork.blocks, dropout, drop_seed, 1ull);
  tape.extraWork.forward_save(ctx, arena, extra, pair, tape.extraMask, tape.pairMask, E, L, B);

  HipSlice mainMsaIn = msa;
  if ((ckpt.meta.has_templates && T > 0) || B > 1) {
    HipSlice msaCat = (ckpt.meta.has_templates && T > 0) ? arena.alloc<float>(static_cast<size_t>(B) * nEff * L * 256) : HipSlice{};
    HipSlice maskCat = arena.alloc<float>(static_cast<size_t>(B) * nEff * L);
    for (int b = 0; b < B; ++b) {
      if (msaCat.valid()) {
        ctx.copy(msaCat.subslice(static_cast<size_t>(b) * nEff * L * 256 * sizeof(float), static_cast<size_t>(N) * L * 256 * sizeof(float)),
                 msa.subslice(static_cast<size_t>(b) * N * L * 256 * sizeof(float), static_cast<size_t>(N) * L * 256 * sizeof(float)),
                 static_cast<size_t>(N) * L * 256 * sizeof(float));
        ctx.copy(msaCat.subslice((static_cast<size_t>(b) * nEff + N) * L * 256 * sizeof(float), static_cast<size_t>(T) * L * 256 * sizeof(float)),
                 tape.tmplRowsAct, static_cast<size_t>(T) * L * 256 * sizeof(float));
      }
      ctx.copy(maskCat.subslice(static_cast<size_t>(b) * nEff * L * sizeof(float), static_cast<size_t>(N) * L * sizeof(float)),
               msa_mask, static_cast<size_t>(N) * L * sizeof(float));
      if (ckpt.meta.has_templates && T > 0) {
        ctx.copy(maskCat.subslice((static_cast<size_t>(b) * nEff + N) * L * sizeof(float), static_cast<size_t>(T) * L * sizeof(float)),
                 template_1d_mask, static_cast<size_t>(T) * L * sizeof(float));
      }
    }
    if (msaCat.valid()) mainMsaIn = msaCat;
    tape.mainMsaMask = maskCat;
  } else {
    tape.mainMsaMask = msa_mask;
  }

  tape.mainWork.blocks = ckpt.mainBlocks;
  apply_block_dropout(tape.mainWork.blocks, dropout, drop_seed, 2ull);
  tape.mainWork.forward_save(ctx, arena, mainMsaIn, tape.extraWork.last_pair(), tape.mainMsaMask, tape.pairMask, nEff, L, B);

  HipSlice msaOut = tape.mainWork.last_msa();
  HipSlice pairOut = tape.mainWork.last_pair();

  tape.single = arena.alloc<float>(static_cast<size_t>(B) * L * 384);
  tape.smRuns.assign(B, SmRun{});
  tape.headSaves.assign(B, HeadSave{});
  tape.headOuts.assign(B, HeadOut{});

  for (int b = 0; b < B; ++b) {
    HipSlice msaOutB = msaOut.subslice(static_cast<size_t>(b) * nEff * L * 256 * sizeof(float), static_cast<size_t>(nEff) * L * 256 * sizeof(float));
    HipSlice pairOutB = pairOut.subslice(static_cast<size_t>(b) * pairs * 128 * sizeof(float), pairs * 128 * sizeof(float));
    HipSlice singleB = tape.single.subslice(static_cast<size_t>(b) * L * 384 * sizeof(float), static_cast<size_t>(L) * 384 * sizeof(float));
    linear_fwd(ctx, ckpt.heads.single, msaOutB, singleB, L);

    ResidueTables resTables{tables.defaultFrames, tables.litPos, tables.atom14Mask, tables.atom37Mask,
                            tables.atom14Group, tables.atom37To14,
                            aatype.subslice(static_cast<size_t>(b) * L * sizeof(int32_t), static_cast<size_t>(L) * sizeof(int32_t))};
    StructureModule smPass = make_sm_for_pass(ckpt.sm, dropout, drop_seed, 3ull + 17ull * static_cast<uint64_t>(b));
    sm_forward(ctx, arena, smPass, tape.smRuns[b], singleB, pairOutB, seq_mask, resTables, L);
    tape.headSaves[b] = heads_forward(ctx, arena, ckpt.heads, msaOutB, pairOutB,
                                      tape.smRuns[b].acts[ckpt.sm.iterations], L, N, tape.headOuts[b]);
  }
  ctx.sync();
  tape.valid = true;
}

ffi::Error bc2_forward_impl(
    ffi::BufferR2<ffi::F32> target_feat,
    ffi::BufferR3<ffi::F32> msa_feat,
    ffi::BufferR1<ffi::S32> aatype,
    ffi::BufferR1<ffi::S32> residue_index,
    ffi::BufferR2<ffi::S32> offset,
    ffi::BufferR1<ffi::S32> asym_id,
    ffi::BufferR1<ffi::S32> entity_id,
    ffi::BufferR1<ffi::S32> sym_id,
    ffi::BufferR1<ffi::F32> seq_mask,
    ffi::BufferR2<ffi::F32> msa_mask,
    ffi::BufferR2<ffi::S32> template_aatype,
    ffi::BufferR4<ffi::F32> template_pos,
    ffi::BufferR3<ffi::F32> template_mask,
    ffi::BufferR3<ffi::F32> template_1d_feat,
    ffi::BufferR2<ffi::F32> template_1d_mask,
    int32_t model_id,
    int32_t num_recycle,
    bool use_bf16,
    bool mask_template_interchain,
    ffi::ResultBufferR3<ffi::F32> out_atom37,
    ffi::ResultBufferR2<ffi::F32> out_atom37_mask,
    ffi::ResultBufferR2<ffi::F32> out_plddt,
    ffi::ResultBufferR3<ffi::F32> out_pae,
    ffi::ResultBufferR3<ffi::F32> out_distogram,
    ffi::ResultBufferR2<ffi::F32> out_exp_res) {
  auto& pool = global_weight_pool();
  std::lock_guard<std::mutex> lock(pool.impl()->mu);

  ResidentCheckpoint* ckpt = pool.impl()->get_by_id_locked(model_id);
  if (!ckpt) return ffi::Error::InvalidArgument("Invalid model_id passed to bc2_af2_forward");
  if (!pool.impl()->tables.ready) {
    return ffi::Error(ffi::ErrorCode::kFailedPrecondition, "Residue geometry tables not initialized");
  }
  FastF16Scope f16_scope(use_bf16 ? ckpt : nullptr);

  const int L = static_cast<int>(target_feat.dimensions()[0]);
  const int N = static_cast<int>(msa_feat.dimensions()[0]);
  const int T = ckpt->meta.has_templates ? static_cast<int>(template_aatype.dimensions()[0]) : 0;
  const int RF = ckpt->meta.has_templates ? static_cast<int>(template_1d_feat.dimensions()[2]) : 1;
  const int E = 1;
  const size_t pairs = static_cast<size_t>(L) * L;

  global_design_tape().valid = false;
  global_design_tape().pending_fwd_count = 0;

  HipContext& ctx = af2_hip_ctx();
  ChunkedArena& arena = global_design_tape().arena;
  arena.reset();

  HipSlice d_target_feat = upload_to_arena(ctx, arena, target_feat.typed_data(), static_cast<size_t>(L) * 21);
  HipSlice d_msa_feat = upload_to_arena(ctx, arena, msa_feat.typed_data(), static_cast<size_t>(N) * L * 49);
  HipSlice d_aatype = upload_to_arena(ctx, arena, aatype.typed_data(), static_cast<size_t>(L));
  HipSlice d_ri = upload_to_arena(ctx, arena, residue_index.typed_data(), static_cast<size_t>(L));
  HipSlice d_offset = upload_to_arena(ctx, arena, offset.typed_data(), pairs);
  HipSlice d_asym = upload_to_arena(ctx, arena, asym_id.typed_data(), static_cast<size_t>(L));
  HipSlice d_entity = upload_to_arena(ctx, arena, entity_id.typed_data(), static_cast<size_t>(L));
  HipSlice d_sym = upload_to_arena(ctx, arena, sym_id.typed_data(), static_cast<size_t>(L));
  HipSlice d_seq_mask = upload_to_arena(ctx, arena, seq_mask.typed_data(), static_cast<size_t>(L));
  HipSlice d_msa_mask = upload_to_arena(ctx, arena, msa_mask.typed_data(), static_cast<size_t>(N) * L);

  HipSlice d_t_aa, d_t_pos, d_t_mask, d_t_1d, d_t_1dm;
  if (ckpt->meta.has_templates && T > 0) {
    d_t_aa = upload_to_arena(ctx, arena, template_aatype.typed_data(), static_cast<size_t>(T) * L);
    d_t_pos = upload_to_arena(ctx, arena, template_pos.typed_data(), static_cast<size_t>(T) * L * 111);
    d_t_mask = upload_to_arena(ctx, arena, template_mask.typed_data(), static_cast<size_t>(T) * L * 37);
    d_t_1d = upload_to_arena(ctx, arena, template_1d_feat.typed_data(), static_cast<size_t>(T) * L * RF);
    d_t_1dm = upload_to_arena(ctx, arena, template_1d_mask.typed_data(), static_cast<size_t>(T) * L);
  }

  HipSlice pairMask = arena.alloc<float>(pairs);
  pair_mask_fwd(ctx, d_seq_mask, pairMask, L);

  HipSlice extraMsa = arena.alloc_zeros(ctx, static_cast<size_t>(E) * L);
  HipSlice extraHasDel = arena.alloc_zeros(ctx, static_cast<size_t>(E) * L);
  HipSlice extraDelVal = arena.alloc_zeros(ctx, static_cast<size_t>(E) * L);
  HipSlice extraMask = arena.alloc_zeros(ctx, static_cast<size_t>(E) * L);

  std::vector<HipSlice> tmplPairFeats;
  HipSlice tmplRowsAct;
  if (ckpt->meta.has_templates && T > 0) {
    tmplPairFeats.reserve(T);
    for (int t = 0; t < T; ++t) {
      HipSlice F = arena.alloc<float>(pairs * 88);
      tmpl_pair_feat_fwd(ctx,
                         d_t_aa.subslice(static_cast<size_t>(t) * L * sizeof(int32_t), static_cast<size_t>(L) * sizeof(int32_t)),
                         d_t_pos.subslice(static_cast<size_t>(t) * L * 111 * sizeof(float), static_cast<size_t>(L) * 111 * sizeof(float)),
                         d_t_mask.subslice(static_cast<size_t>(t) * L * 37 * sizeof(float), static_cast<size_t>(L) * 37 * sizeof(float)),
                         d_asym, F, L, ckpt->meta.is_multimer, mask_template_interchain);
      tmplPairFeats.push_back(F);
    }
    tmplRowsAct = arena.alloc<float>(static_cast<size_t>(T) * L * 256);
    rows_forward(ctx, arena, ckpt->tmplRows, d_t_1d, tmplRowsAct, static_cast<size_t>(T) * L);
  }

  HipSlice prevRow = arena.alloc_zeros(ctx, static_cast<size_t>(L) * 256);
  HipSlice prevPair = arena.alloc_zeros(ctx, pairs * 128);
  HipSlice prevPos = arena.alloc_zeros(ctx, static_cast<size_t>(L) * 111);

  ResidueTables resTables{pool.impl()->tables.defaultFrames, pool.impl()->tables.litPos,
                          pool.impl()->tables.atom14Mask, pool.impl()->tables.atom37Mask,
                          pool.impl()->tables.atom14Group, pool.impl()->tables.atom37To14, d_aatype};

  EmbedInputs embIn{d_msa_feat, d_aatype, d_ri, d_asym, d_entity, d_sym,
                    extraMsa, extraHasDel, extraDelVal, prevRow, prevPair, prevPos,
                    d_target_feat, d_offset, L, N, E};

  const int totalPasses = std::max(1, num_recycle + 1);
  const int nEff = N + (ckpt->meta.has_templates ? T : 0);

  for (int pass = 0; pass < totalPasses; ++pass) {
    ArenaScope passSc(arena);
    const bool isLast = (pass == totalPasses - 1);

    HipSlice msa = arena.alloc<float>(static_cast<size_t>(N) * L * 256);
    HipSlice pair = arena.alloc<float>(pairs * 128);
    HipSlice extra = arena.alloc<float>(static_cast<size_t>(E) * L * 64);

    embed_forward(ctx, arena, ckpt->emb, embIn, msa, pair, extra);
    if (ckpt->meta.has_templates && T > 0) {
      ArenaScope tsc(arena);
      (void)templates_forward(ctx, arena, ckpt->tmpl, tmplPairFeats, pair, pairMask, L, pair);
    }

    HipSlice extraOut = arena.alloc<float>(static_cast<size_t>(E) * L * 64);
    HipSlice pairAfterExtra = arena.alloc<float>(pairs * 128);
    forward_ping_pong(ctx, arena, ckpt->extraBlocks, extra, pair, extraMask, pairMask,
                      extraOut, pairAfterExtra, E, L, 1);

    HipSlice mainMsaIn = msa;
    HipSlice mainMsaMask = d_msa_mask;
    if (ckpt->meta.has_templates && T > 0) {
      HipSlice msaCat = arena.alloc<float>(static_cast<size_t>(nEff) * L * 256);
      HipSlice maskCat = arena.alloc<float>(static_cast<size_t>(nEff) * L);
      ctx.copy(msaCat, msa, static_cast<size_t>(N) * L * 256 * sizeof(float));
      ctx.copy(msaCat.subslice(static_cast<size_t>(N) * L * 256 * sizeof(float), static_cast<size_t>(T) * L * 256 * sizeof(float)),
               tmplRowsAct, static_cast<size_t>(T) * L * 256 * sizeof(float));
      ctx.copy(maskCat, d_msa_mask, static_cast<size_t>(N) * L * sizeof(float));
      ctx.copy(maskCat.subslice(static_cast<size_t>(N) * L * sizeof(float), static_cast<size_t>(T) * L * sizeof(float)),
               d_t_1dm, static_cast<size_t>(T) * L * sizeof(float));
      mainMsaIn = msaCat;
      mainMsaMask = maskCat;
    }

    HipSlice msaOut = arena.alloc<float>(static_cast<size_t>(nEff) * L * 256);
    HipSlice pairOut = arena.alloc<float>(pairs * 128);
    forward_ping_pong(ctx, arena, ckpt->mainBlocks, mainMsaIn, pairAfterExtra, mainMsaMask, pairMask,
                      msaOut, pairOut, nEff, L, 1);

    HipSlice single = arena.alloc<float>(static_cast<size_t>(L) * 384);
    linear_fwd(ctx, ckpt->heads.single, msaOut, single, L);

    SmRun sr{};
    sm_forward(ctx, arena, ckpt->sm, sr, single, pairOut, d_seq_mask, resTables, L);

    if (!isLast) {
      ctx.copy(prevRow, msaOut, static_cast<size_t>(L) * 256 * sizeof(float));
      ctx.copy(prevPair, pairOut, pairs * 128 * sizeof(float));
      ctx.copy(prevPos, sr.pos37, static_cast<size_t>(L) * 111 * sizeof(float));
    } else {
      HeadOut ho{};
      (void)heads_forward(ctx, arena, ckpt->heads, msaOut, pairOut, sr.acts[ckpt->sm.iterations], L, N, ho);
      HipSlice outMask = arena.alloc<float>(static_cast<size_t>(L) * 37);
      atom37_mask_fwd(ctx, d_aatype, d_seq_mask, pool.impl()->tables.atom37Mask, outMask, L);

      ctx.copy_d2h(out_atom37->typed_data(), sr.pos37, static_cast<size_t>(L) * 111 * sizeof(float));
      ctx.copy_d2h(out_atom37_mask->typed_data(), outMask, static_cast<size_t>(L) * 37 * sizeof(float));
      ctx.copy_d2h(out_plddt->typed_data(), ho.plddt, static_cast<size_t>(L) * 50 * sizeof(float));
      if (ho.pae.valid()) {
        ctx.copy_d2h(out_pae->typed_data(), ho.pae, pairs * 64 * sizeof(float));
      } else {
        std::memset(out_pae->typed_data(), 0, pairs * 64 * sizeof(float));
      }
      ctx.copy_d2h(out_distogram->typed_data(), ho.distogram, pairs * 64 * sizeof(float));
      ctx.copy_d2h(out_exp_res->typed_data(), ho.resolved, static_cast<size_t>(L) * 37 * sizeof(float));
      ctx.sync();
    }
  }

  arena.reset();
  return ffi::Error::Success();
}

ffi::Error bc2_design_fwd_common_locked(
    const float* target_feat_ptr,
    const float* msa_feat_ptr,
    const int* aatype_ptr,
    const int* residue_index_ptr,
    const int* offset_ptr,
    const int* asym_id_ptr,
    const int* entity_id_ptr,
    const int* sym_id_ptr,
    const float* seq_mask_ptr,
    const float* msa_mask_ptr,
    const int* template_aatype_ptr,
    const float* template_pos_ptr,
    const float* template_mask_ptr,
    const float* template_1d_feat_ptr,
    const float* template_1d_mask_ptr,
    const int32_t* drop_seed_ptr,
    int B, int L, int N, int T, int RF,
    int32_t model_id,
    int32_t num_recycle,
    bool /*use_bf16*/,
    bool mask_template_interchain,
    bool dropout,
    float* out_atom37_ptr,
    float* out_atom37_mask_ptr,
    float* out_plddt_ptr,
    float* out_pae_ptr,
    float* out_distogram_ptr,
    float* out_exp_res_ptr,
    float* out_prev_row_ptr,
    float* out_prev_pair_ptr,
    float* out_prev_pos_ptr,
    int32_t* out_tape_id_ptr) {
  auto& pool = global_weight_pool();
  std::lock_guard<std::mutex> lock(pool.impl()->mu);

  ResidentCheckpoint* ckpt = pool.impl()->get_by_id_locked(model_id);
  if (!ckpt) return ffi::Error::InvalidArgument("Invalid model_id passed to bc2_af2_design_fwd");
  if (!pool.impl()->tables.ready) {
    return ffi::Error(ffi::ErrorCode::kFailedPrecondition, "Residue geometry tables not initialized");
  }
  // Keep differentiable design forward/remat/backward in strict IEEE FP32 on gfx908
  // so grad_cosine >= 0.9999 and det_diff_bits == 0 across all 48 Evoformer blocks.

  const int Teff = ckpt->meta.has_templates ? T : 0;
  const int RFeff = ckpt->meta.has_templates ? RF : 1;
  const size_t pairs = static_cast<size_t>(L) * L;
  const size_t bL = static_cast<size_t>(B) * L;
  const size_t bPairs = static_cast<size_t>(B) * pairs;
  const uint64_t drop_seed = dropout ? unpack_seed(drop_seed_ptr) : 0ull;

  std::memset(out_prev_row_ptr, 0, bL * 256 * sizeof(float));
  std::memset(out_prev_pair_ptr, 0, bPairs * 128 * sizeof(float));
  std::memset(out_prev_pos_ptr, 0, bL * 111 * sizeof(float));

  HipContext& ctx = af2_hip_ctx();
  DesignTape& tape = global_design_tape();

  // Stopped forward-only recycle passes
  if (num_recycle > 0) {
    ChunkedArena& arena = tape.arena;
    arena.reset();
    const int E = 1;
    const int nEff = N + (ckpt->meta.has_templates ? Teff : 0);

    HipSlice d_target_feat = upload_to_arena(ctx, arena, target_feat_ptr, bL * 21);
    HipSlice d_msa_feat = upload_to_arena(ctx, arena, msa_feat_ptr, bL * N * 49);
    HipSlice d_aatype = upload_to_arena(ctx, arena, aatype_ptr, bL);
    HipSlice d_ri = upload_to_arena(ctx, arena, residue_index_ptr, static_cast<size_t>(L));
    HipSlice d_offset = upload_to_arena(ctx, arena, offset_ptr, pairs);
    HipSlice d_asym = upload_to_arena(ctx, arena, asym_id_ptr, static_cast<size_t>(L));
    HipSlice d_entity = upload_to_arena(ctx, arena, entity_id_ptr, static_cast<size_t>(L));
    HipSlice d_sym = upload_to_arena(ctx, arena, sym_id_ptr, static_cast<size_t>(L));
    HipSlice d_seq_mask = upload_to_arena(ctx, arena, seq_mask_ptr, static_cast<size_t>(L));
    HipSlice d_msa_mask = upload_to_arena(ctx, arena, msa_mask_ptr, static_cast<size_t>(N) * L);
    HipSlice d_prevRow = arena.alloc_zeros(ctx, bL * 256);
    HipSlice d_prevPair = arena.alloc_zeros(ctx, bPairs * 128);
    HipSlice d_prevPos = arena.alloc_zeros(ctx, bL * 111);

    HipSlice d_t_aa, d_t_pos, d_t_mask, d_t_1d, d_t_1dm;
    if (ckpt->meta.has_templates && Teff > 0) {
      d_t_aa = upload_to_arena(ctx, arena, template_aatype_ptr, static_cast<size_t>(Teff) * L);
      d_t_pos = upload_to_arena(ctx, arena, template_pos_ptr, static_cast<size_t>(Teff) * L * 111);
      d_t_mask = upload_to_arena(ctx, arena, template_mask_ptr, static_cast<size_t>(Teff) * L * 37);
      d_t_1d = upload_to_arena(ctx, arena, template_1d_feat_ptr, static_cast<size_t>(Teff) * L * RFeff);
      d_t_1dm = upload_to_arena(ctx, arena, template_1d_mask_ptr, static_cast<size_t>(Teff) * L);
    }

    HipSlice pairMask = arena.alloc<float>(bPairs);
    pair_mask_fwd(ctx, d_seq_mask, pairMask, L);
    for (int b = 1; b < B; ++b) {
      ctx.copy(pairMask.subslice(static_cast<size_t>(b) * pairs * sizeof(float), pairs * sizeof(float)),
               pairMask, pairs * sizeof(float));
    }
    HipSlice extraMsa = arena.alloc_zeros(ctx, static_cast<size_t>(E) * L);
    HipSlice extraHasDel = arena.alloc_zeros(ctx, static_cast<size_t>(E) * L);
    HipSlice extraDelVal = arena.alloc_zeros(ctx, static_cast<size_t>(E) * L);
    HipSlice extraMask = arena.alloc_zeros(ctx, static_cast<size_t>(B) * E * L);

    std::vector<HipSlice> tmplPairFeats;
    HipSlice tmplRowsAct;
    if (ckpt->meta.has_templates && Teff > 0) {
      tmplPairFeats.reserve(Teff);
      for (int t = 0; t < Teff; ++t) {
        HipSlice F = arena.alloc<float>(pairs * 88);
        tmpl_pair_feat_fwd(ctx,
                           d_t_aa.subslice(static_cast<size_t>(t) * L * sizeof(int32_t), static_cast<size_t>(L) * sizeof(int32_t)),
                           d_t_pos.subslice(static_cast<size_t>(t) * L * 111 * sizeof(float), static_cast<size_t>(L) * 111 * sizeof(float)),
                           d_t_mask.subslice(static_cast<size_t>(t) * L * 37 * sizeof(float), static_cast<size_t>(L) * 37 * sizeof(float)),
                           d_asym, F, L, ckpt->meta.is_multimer, mask_template_interchain);
        tmplPairFeats.push_back(F);
      }
      tmplRowsAct = arena.alloc<float>(static_cast<size_t>(Teff) * L * 256);
      rows_forward(ctx, arena, ckpt->tmplRows, d_t_1d, tmplRowsAct, static_cast<size_t>(Teff) * L);
    }

    HipSlice mainMsaMask = d_msa_mask;
    if ((ckpt->meta.has_templates && Teff > 0) || B > 1) {
      HipSlice maskCat = arena.alloc<float>(static_cast<size_t>(B) * nEff * L);
      for (int b = 0; b < B; ++b) {
        ctx.copy(maskCat.subslice(static_cast<size_t>(b) * nEff * L * sizeof(float), static_cast<size_t>(N) * L * sizeof(float)),
                 d_msa_mask, static_cast<size_t>(N) * L * sizeof(float));
        if (ckpt->meta.has_templates && Teff > 0) {
          ctx.copy(maskCat.subslice((static_cast<size_t>(b) * nEff + N) * L * sizeof(float), static_cast<size_t>(Teff) * L * sizeof(float)),
                   d_t_1dm, static_cast<size_t>(Teff) * L * sizeof(float));
        }
      }
      mainMsaMask = maskCat;
    }

    std::vector<Block> recExtra = ckpt->extraBlocks;
    std::vector<Block> recMain = ckpt->mainBlocks;

    for (int r = 0; r < num_recycle; ++r) {
      ArenaScope rsc(arena);
      HipSlice msa = arena.alloc<float>(static_cast<size_t>(B) * N * L * 256);
      HipSlice pair = arena.alloc<float>(bPairs * 128);
      HipSlice extra = arena.alloc<float>(static_cast<size_t>(B) * E * L * 64);

      for (int b = 0; b < B; ++b) {
        EmbedInputs embIn{
            d_msa_feat.subslice(static_cast<size_t>(b) * N * L * 49 * sizeof(float), static_cast<size_t>(N) * L * 49 * sizeof(float)),
            d_aatype.subslice(static_cast<size_t>(b) * L * sizeof(int32_t), static_cast<size_t>(L) * sizeof(int32_t)),
            d_ri, d_asym, d_entity, d_sym, extraMsa, extraHasDel, extraDelVal,
            d_prevRow.subslice(static_cast<size_t>(b) * L * 256 * sizeof(float), static_cast<size_t>(L) * 256 * sizeof(float)),
            d_prevPair.subslice(static_cast<size_t>(b) * pairs * 128 * sizeof(float), pairs * 128 * sizeof(float)),
            d_prevPos.subslice(static_cast<size_t>(b) * L * 111 * sizeof(float), static_cast<size_t>(L) * 111 * sizeof(float)),
            d_target_feat.subslice(static_cast<size_t>(b) * L * 21 * sizeof(float), static_cast<size_t>(L) * 21 * sizeof(float)),
            d_offset, L, N, E};
        HipSlice msaB = msa.subslice(static_cast<size_t>(b) * N * L * 256 * sizeof(float), static_cast<size_t>(N) * L * 256 * sizeof(float));
        HipSlice pairB = pair.subslice(static_cast<size_t>(b) * pairs * 128 * sizeof(float), pairs * 128 * sizeof(float));
        HipSlice extraB = extra.subslice(static_cast<size_t>(b) * E * L * 64 * sizeof(float), static_cast<size_t>(E) * L * 64 * sizeof(float));
        embed_forward(ctx, arena, ckpt->emb, embIn, msaB, pairB, extraB);
        if (ckpt->meta.has_templates && Teff > 0) {
          ArenaScope tsc(arena);
          (void)templates_forward(ctx, arena, ckpt->tmpl, tmplPairFeats, pairB, pairMask, L, pairB);
        }
      }

      HipSlice extraOut = arena.alloc<float>(static_cast<size_t>(B) * E * L * 64);
      HipSlice pairAfterExtra = arena.alloc<float>(bPairs * 128);
      apply_block_dropout(recExtra, dropout, drop_seed, static_cast<uint64_t>(100 + 2 * r));
      forward_ping_pong(ctx, arena, recExtra, extra, pair, extraMask, pairMask, extraOut, pairAfterExtra, E, L, B);

      HipSlice mainMsaIn = msa;
      if (ckpt->meta.has_templates && Teff > 0) {
        HipSlice msaCat = arena.alloc<float>(static_cast<size_t>(B) * nEff * L * 256);
        for (int b = 0; b < B; ++b) {
          ctx.copy(msaCat.subslice(static_cast<size_t>(b) * nEff * L * 256 * sizeof(float), static_cast<size_t>(N) * L * 256 * sizeof(float)),
                   msa.subslice(static_cast<size_t>(b) * N * L * 256 * sizeof(float), static_cast<size_t>(N) * L * 256 * sizeof(float)),
                   static_cast<size_t>(N) * L * 256 * sizeof(float));
          ctx.copy(msaCat.subslice((static_cast<size_t>(b) * nEff + N) * L * 256 * sizeof(float), static_cast<size_t>(Teff) * L * 256 * sizeof(float)),
                   tmplRowsAct, static_cast<size_t>(Teff) * L * 256 * sizeof(float));
        }
        mainMsaIn = msaCat;
      }

      HipSlice msaOut = arena.alloc<float>(static_cast<size_t>(B) * nEff * L * 256);
      HipSlice pairOut = arena.alloc<float>(bPairs * 128);
      apply_block_dropout(recMain, dropout, drop_seed, static_cast<uint64_t>(101 + 2 * r));
      forward_ping_pong(ctx, arena, recMain, mainMsaIn, pairAfterExtra, mainMsaMask, pairMask, msaOut, pairOut, nEff, L, B);

      HipSlice single = arena.alloc<float>(static_cast<size_t>(L) * 384);
      for (int b = 0; b < B; ++b) {
        ArenaScope smSc(arena);
        HipSlice msaOutB = msaOut.subslice(static_cast<size_t>(b) * nEff * L * 256 * sizeof(float), static_cast<size_t>(nEff) * L * 256 * sizeof(float));
        HipSlice pairOutB = pairOut.subslice(static_cast<size_t>(b) * pairs * 128 * sizeof(float), pairs * 128 * sizeof(float));
        linear_fwd(ctx, ckpt->heads.single, msaOutB, single, L);

        ResidueTables resTables{pool.impl()->tables.defaultFrames, pool.impl()->tables.litPos,
                                pool.impl()->tables.atom14Mask, pool.impl()->tables.atom37Mask,
                                pool.impl()->tables.atom14Group, pool.impl()->tables.atom37To14,
                                d_aatype.subslice(static_cast<size_t>(b) * L * sizeof(int32_t), static_cast<size_t>(L) * sizeof(int32_t))};
        SmRun sr{};
        StructureModule smRec = make_sm_for_pass(ckpt->sm, dropout, drop_seed, static_cast<uint64_t>(200 + r) + 17ull * static_cast<uint64_t>(b));
        sm_forward(ctx, arena, smRec, sr, single, pairOutB, d_seq_mask, resTables, L);

        ctx.copy(d_prevRow.subslice(static_cast<size_t>(b) * L * 256 * sizeof(float), static_cast<size_t>(L) * 256 * sizeof(float)),
                 msaOutB, static_cast<size_t>(L) * 256 * sizeof(float));
        ctx.copy(d_prevPos.subslice(static_cast<size_t>(b) * L * 111 * sizeof(float), static_cast<size_t>(L) * 111 * sizeof(float)),
                 sr.pos37, static_cast<size_t>(L) * 111 * sizeof(float));
      }
      ctx.copy(d_prevPair, pairOut, bPairs * 128 * sizeof(float));
    }

    ctx.copy_d2h(out_prev_row_ptr, d_prevRow, bL * 256 * sizeof(float));
    ctx.copy_d2h(out_prev_pair_ptr, d_prevPair, bPairs * 128 * sizeof(float));
    ctx.copy_d2h(out_prev_pos_ptr, d_prevPos, bL * 111 * sizeof(float));
    ctx.sync();
  }

  // Final differentiable pass populating `tape`
  run_differentiable_pass_locked(
      tape, *ckpt, pool.impl()->tables,
      target_feat_ptr, msa_feat_ptr, aatype_ptr, residue_index_ptr, offset_ptr,
      asym_id_ptr, entity_id_ptr, sym_id_ptr, seq_mask_ptr, msa_mask_ptr,
      template_aatype_ptr, template_pos_ptr, template_mask_ptr,
      template_1d_feat_ptr, template_1d_mask_ptr,
      out_prev_row_ptr, out_prev_pair_ptr, out_prev_pos_ptr,
      B, L, N, Teff, RFeff, mask_template_interchain, dropout, drop_seed);

  // Copy outputs back to host XLA result buffers
  const float* table37 = pool.impl()->tables.atom37_mask_host.data();
  for (int b = 0; b < B; ++b) {
    ctx.copy_d2h(out_atom37_ptr + static_cast<size_t>(b) * L * 111, tape.smRuns[b].pos37, static_cast<size_t>(L) * 111 * sizeof(float));
    float* m37 = out_atom37_mask_ptr + static_cast<size_t>(b) * L * 37;
    const int* aaB = aatype_ptr + static_cast<size_t>(b) * L;
    for (int i = 0; i < L; ++i) {
      int aa = std::clamp(aaB[i], 0, 20);
      float sm = seq_mask_ptr[i];
      for (int a = 0; a < 37; ++a) m37[static_cast<size_t>(i) * 37 + a] = table37[aa * 37 + a] * sm;
    }
    ctx.copy_d2h(out_plddt_ptr + static_cast<size_t>(b) * L * 50, tape.headOuts[b].plddt, static_cast<size_t>(L) * 50 * sizeof(float));
    if (tape.headOuts[b].pae.valid()) {
      ctx.copy_d2h(out_pae_ptr + static_cast<size_t>(b) * pairs * 64, tape.headOuts[b].pae, pairs * 64 * sizeof(float));
    } else {
      std::memset(out_pae_ptr + static_cast<size_t>(b) * pairs * 64, 0, pairs * 64 * sizeof(float));
    }
    ctx.copy_d2h(out_distogram_ptr + static_cast<size_t>(b) * pairs * 64, tape.headOuts[b].distogram, pairs * 64 * sizeof(float));
    ctx.copy_d2h(out_exp_res_ptr + static_cast<size_t>(b) * L * 37, tape.headOuts[b].resolved, static_cast<size_t>(L) * 37 * sizeof(float));
  }
  ctx.sync();

  uint64_t tid = static_cast<uint64_t>(g_next_tape_id.fetch_add(1, std::memory_order_relaxed));
  tape.tape_id = static_cast<int64_t>(tid);
  tape.model_id = model_id;
  tape.pending_fwd_count += 1;
  out_tape_id_ptr[0] = static_cast<int32_t>(tid & 0xffffffffull);
  out_tape_id_ptr[1] = static_cast<int32_t>(tid >> 32);

  return ffi::Error::Success();
}

ffi::Error bc2_design_bwd_common_locked(
    const float* target_feat_ptr,
    const float* msa_feat_ptr,
    const int* aatype_ptr,
    const int* residue_index_ptr,
    const int* offset_ptr,
    const int* asym_id_ptr,
    const int* entity_id_ptr,
    const int* sym_id_ptr,
    const float* seq_mask_ptr,
    const float* msa_mask_ptr,
    const int* template_aatype_ptr,
    const float* template_pos_ptr,
    const float* template_mask_ptr,
    const float* template_1d_feat_ptr,
    const float* template_1d_mask_ptr,
    const float* prev_row_ptr,
    const float* prev_pair_ptr,
    const float* prev_pos_ptr,
    const int32_t* drop_seed_ptr,
    const int32_t* tape_id_ptr,
    const float* g_atom37_ptr,
    const float* g_plddt_ptr,
    const float* g_pae_ptr,
    const float* g_distogram_ptr,
    const float* g_exp_res_ptr,
    int B, int L, int N, int T, int RF,
    int32_t model_id,
    bool /*use_bf16*/,
    bool mask_template_interchain,
    bool dropout,
    float* out_d_target_feat_ptr,
    float* out_d_msa_feat_ptr) {
  auto& pool = global_weight_pool();
  std::lock_guard<std::mutex> lock(pool.impl()->mu);

  ResidentCheckpoint* ckpt = pool.impl()->get_by_id_locked(model_id);
  if (!ckpt) return ffi::Error::InvalidArgument("Invalid model_id passed to bc2_af2_design_bwd");
  if (!pool.impl()->tables.ready) {
    return ffi::Error(ffi::ErrorCode::kFailedPrecondition, "Residue geometry tables not initialized");
  }

  const int Teff = ckpt->meta.has_templates ? T : 0;
  const int RFeff = ckpt->meta.has_templates ? RF : 1;
  const int E = 1;
  const size_t pairs = static_cast<size_t>(L) * L;
  const size_t bL = static_cast<size_t>(B) * L;
  const size_t bPairs = static_cast<size_t>(B) * pairs;
  const int nEff = N + (ckpt->meta.has_templates ? Teff : 0);
  const uint64_t drop_seed = dropout ? unpack_seed(drop_seed_ptr) : 0ull;
  const int64_t req_tape_id = static_cast<int64_t>(unpack_seed(tape_id_ptr));

  DesignTape& tape = global_design_tape();
  const bool tape_matches =
      tape.valid && tape.model_id == model_id && tape.B == B && tape.L == L && tape.N == N &&
      tape.T == Teff && tape.mask_template_interchain == mask_template_interchain &&
      tape.dropout == dropout && tape.drop_seed == drop_seed &&
      (tape.pending_fwd_count == 1 || tape.tape_id == req_tape_id);

  if (!tape_matches) {
    run_differentiable_pass_locked(
        tape, *ckpt, pool.impl()->tables,
        target_feat_ptr, msa_feat_ptr, aatype_ptr, residue_index_ptr, offset_ptr,
        asym_id_ptr, entity_id_ptr, sym_id_ptr, seq_mask_ptr, msa_mask_ptr,
        template_aatype_ptr, template_pos_ptr, template_mask_ptr,
        template_1d_feat_ptr, template_1d_mask_ptr,
        prev_row_ptr, prev_pair_ptr, prev_pos_ptr,
        B, L, N, Teff, RFeff, mask_template_interchain, dropout, drop_seed);
  }

  HipContext& ctx = af2_hip_ctx();
  ChunkedArena& arena = tape.arena;
  {
    ArenaScope bwdSc(arena);

    HipSlice d_g_atom37 = upload_to_arena(ctx, arena, g_atom37_ptr, bL * 111);
    HipSlice d_g_plddt = upload_to_arena(ctx, arena, g_plddt_ptr, bL * 50);
    HipSlice d_g_pae = upload_to_arena(ctx, arena, g_pae_ptr, bPairs * 64);
    HipSlice d_g_distogram = upload_to_arena(ctx, arena, g_distogram_ptr, bPairs * 64);
    HipSlice d_g_exp_res = upload_to_arena(ctx, arena, g_exp_res_ptr, bL * 37);
    HipSlice d_aatype = upload_to_arena(ctx, arena, aatype_ptr, bL);
    HipSlice d_target_feat = upload_to_arena(ctx, arena, target_feat_ptr, bL * 21);
    HipSlice d_msa_feat = upload_to_arena(ctx, arena, msa_feat_ptr, bL * N * 49);

    HipSlice pairOut = tape.mainWork.last_pair();

    HipSlice dm = arena.alloc_zeros(ctx, static_cast<size_t>(B) * nEff * L * 256);
    HipSlice dz = arena.alloc_zeros(ctx, bPairs * 128);
    HipSlice dact = arena.alloc<float>(static_cast<size_t>(L) * 384);
    HipSlice dsingle = arena.alloc<float>(static_cast<size_t>(L) * 384);

    // 1. Heads + Structure Module backward
    for (int b = 0; b < B; ++b) {
      ctx.fill_zero(dact, static_cast<size_t>(L) * 384 * sizeof(float));
      ctx.fill_zero(dsingle, static_cast<size_t>(L) * 384 * sizeof(float));

      HipSlice pairOutB = pairOut.subslice(static_cast<size_t>(b) * pairs * 128 * sizeof(float), pairs * 128 * sizeof(float));
      HipSlice dmB = dm.subslice(static_cast<size_t>(b) * nEff * L * 256 * sizeof(float), static_cast<size_t>(nEff) * L * 256 * sizeof(float));
      HipSlice dzB = dz.subslice(static_cast<size_t>(b) * pairs * 128 * sizeof(float), pairs * 128 * sizeof(float));

      HeadOut dHeads{};
      dHeads.plddt = d_g_plddt.subslice(static_cast<size_t>(b) * L * 50 * sizeof(float), static_cast<size_t>(L) * 50 * sizeof(float));
      dHeads.pae = ckpt->meta.has_pae
          ? d_g_pae.subslice(static_cast<size_t>(b) * pairs * 64 * sizeof(float), pairs * 64 * sizeof(float))
          : HipSlice{};
      dHeads.distogram = d_g_distogram.subslice(static_cast<size_t>(b) * pairs * 64 * sizeof(float), pairs * 64 * sizeof(float));
      dHeads.resolved = d_g_exp_res.subslice(static_cast<size_t>(b) * L * 37 * sizeof(float), static_cast<size_t>(L) * 37 * sizeof(float));

      heads_backward(ctx, arena, ckpt->heads, tape.headSaves[b], pairOutB,
                     tape.smRuns[b].acts[ckpt->sm.iterations], L, N, dHeads, dmB, dzB, dact);

      ResidueTables resTables{pool.impl()->tables.defaultFrames, pool.impl()->tables.litPos,
                              pool.impl()->tables.atom14Mask, pool.impl()->tables.atom37Mask,
                              pool.impl()->tables.atom14Group, pool.impl()->tables.atom37To14,
                              d_aatype.subslice(static_cast<size_t>(b) * L * sizeof(int32_t), static_cast<size_t>(L) * sizeof(int32_t))};
      StructureModule smBwd = make_sm_for_pass(ckpt->sm, dropout, drop_seed, 3ull + 17ull * static_cast<uint64_t>(b));
      sm_backward(ctx, arena, smBwd, tape.smRuns[b], tape.seqMaskDev, resTables,
                  dact, d_g_atom37.subslice(static_cast<size_t>(b) * L * 111 * sizeof(float), static_cast<size_t>(L) * 111 * sizeof(float)),
                  dsingle, dzB);

      linear_bwd_dx(ctx, ckpt->heads.single, dsingle, dmB, L, true);
    }

    // 2. Main 48-block Evoformer remat backward
    tape.mainWork.backward_remat(ctx, arena, tape.mainMsaMask, tape.pairMask, dm, dz);

    // 3. Extra-MSA 4-block remat backward
    HipSlice de = arena.alloc_zeros(ctx, static_cast<size_t>(B) * E * L * 64);
    tape.extraWork.backward_remat(ctx, arena, tape.extraMask, tape.pairMask, de, dz);

    // 4. Templates backward + Embedder input backward
    HipSlice out_d_tf = arena.alloc<float>(bL * 21);
    HipSlice out_d_mf = arena.alloc<float>(bL * N * 49);

    for (int b = 0; b < B; ++b) {
      HipSlice dmB = dm.subslice(static_cast<size_t>(b) * nEff * L * 256 * sizeof(float), static_cast<size_t>(nEff) * L * 256 * sizeof(float));
      HipSlice dzB = dz.subslice(static_cast<size_t>(b) * pairs * 128 * sizeof(float), pairs * 128 * sizeof(float));
      if (ckpt->meta.has_templates && Teff > 0) {
        HipSlice dzBeforeTmpl = arena.clone_f32(ctx, dzB, pairs * 128);
        templates_backward(ctx, arena, ckpt->tmpl, tape.tmplPairFeats, tape.tmplSaves[b],
                           tape.pairBeforeTmpl.subslice(static_cast<size_t>(b) * pairs * 128 * sizeof(float), pairs * 128 * sizeof(float)),
                           tape.pairMask, dzB, dzBeforeTmpl);
        dzB = dzBeforeTmpl;
      }

      EmbedInputs embIn{};
      embIn.L = L; embIn.N = N; embIn.E = E;
      embIn.msaFeat = d_msa_feat.subslice(static_cast<size_t>(b) * N * L * 49 * sizeof(float), static_cast<size_t>(N) * L * 49 * sizeof(float));
      embIn.aatype = d_aatype.subslice(static_cast<size_t>(b) * L * sizeof(int32_t), static_cast<size_t>(L) * sizeof(int32_t));
      embIn.targetFeat = d_target_feat.subslice(static_cast<size_t>(b) * L * 21 * sizeof(float), static_cast<size_t>(L) * 21 * sizeof(float));

      embed_backward_inputs(ctx, arena, ckpt->emb, embIn, dmB, dzB,
                            out_d_mf.subslice(static_cast<size_t>(b) * N * L * 49 * sizeof(float), static_cast<size_t>(N) * L * 49 * sizeof(float)),
                            out_d_tf.subslice(static_cast<size_t>(b) * L * 21 * sizeof(float), static_cast<size_t>(L) * 21 * sizeof(float)));
    }

    ctx.copy_d2h(out_d_target_feat_ptr, out_d_tf, bL * 21 * sizeof(float));
    ctx.copy_d2h(out_d_msa_feat_ptr, out_d_mf, bL * N * 49 * sizeof(float));
    ctx.sync();
  }

  tape.valid = false;
  if (tape.pending_fwd_count > 0) tape.pending_fwd_count -= 1;
  arena.reset();
  return ffi::Error::Success();
}

// ============================================================================
// CPU-Platform XLA FFI Wrappers (JAX platform="cpu", executes on AMD HIP GPU!)
// ============================================================================

ffi::Error bc2_design_fwd_impl(
    ffi::BufferR2<ffi::F32> target_feat,
    ffi::BufferR3<ffi::F32> msa_feat,
    ffi::BufferR1<ffi::S32> aatype,
    ffi::BufferR1<ffi::S32> residue_index,
    ffi::BufferR2<ffi::S32> offset,
    ffi::BufferR1<ffi::S32> asym_id,
    ffi::BufferR1<ffi::S32> entity_id,
    ffi::BufferR1<ffi::S32> sym_id,
    ffi::BufferR1<ffi::F32> seq_mask,
    ffi::BufferR2<ffi::F32> msa_mask,
    ffi::BufferR2<ffi::S32> template_aatype,
    ffi::BufferR4<ffi::F32> template_pos,
    ffi::BufferR3<ffi::F32> template_mask,
    ffi::BufferR3<ffi::F32> template_1d_feat,
    ffi::BufferR2<ffi::F32> template_1d_mask,
    ffi::BufferR1<ffi::S32> drop_seed_buf,
    int32_t model_id,
    int32_t num_recycle,
    bool use_bf16,
    bool mask_template_interchain,
    bool dropout,
    ffi::ResultBufferR3<ffi::F32> out_atom37,
    ffi::ResultBufferR2<ffi::F32> out_atom37_mask,
    ffi::ResultBufferR2<ffi::F32> out_plddt,
    ffi::ResultBufferR3<ffi::F32> out_pae,
    ffi::ResultBufferR3<ffi::F32> out_distogram,
    ffi::ResultBufferR2<ffi::F32> out_exp_res,
    ffi::ResultBufferR2<ffi::F32> out_prev_row,
    ffi::ResultBufferR3<ffi::F32> out_prev_pair,
    ffi::ResultBufferR3<ffi::F32> out_prev_pos,
    ffi::ResultBufferR1<ffi::S32> out_tape_id) {
  const int L = static_cast<int>(target_feat.dimensions()[0]);
  const int N = static_cast<int>(msa_feat.dimensions()[0]);
  const int T = static_cast<int>(template_aatype.dimensions()[0]);
  const int RF = static_cast<int>(template_1d_feat.dimensions()[2]);
  return bc2_design_fwd_common_locked(
      target_feat.typed_data(), msa_feat.typed_data(), aatype.typed_data(),
      residue_index.typed_data(), offset.typed_data(), asym_id.typed_data(),
      entity_id.typed_data(), sym_id.typed_data(), seq_mask.typed_data(),
      msa_mask.typed_data(), template_aatype.typed_data(), template_pos.typed_data(),
      template_mask.typed_data(), template_1d_feat.typed_data(), template_1d_mask.typed_data(),
      drop_seed_buf.typed_data(),
      1, L, N, T, RF, model_id, num_recycle, use_bf16, mask_template_interchain, dropout,
      out_atom37->typed_data(), out_atom37_mask->typed_data(), out_plddt->typed_data(),
      out_pae->typed_data(), out_distogram->typed_data(), out_exp_res->typed_data(),
      out_prev_row->typed_data(), out_prev_pair->typed_data(), out_prev_pos->typed_data(),
      out_tape_id->typed_data());
}

ffi::Error bc2_design_bwd_impl(
    ffi::BufferR2<ffi::F32> target_feat,
    ffi::BufferR3<ffi::F32> msa_feat,
    ffi::BufferR1<ffi::S32> aatype,
    ffi::BufferR1<ffi::S32> residue_index,
    ffi::BufferR2<ffi::S32> offset,
    ffi::BufferR1<ffi::S32> asym_id,
    ffi::BufferR1<ffi::S32> entity_id,
    ffi::BufferR1<ffi::S32> sym_id,
    ffi::BufferR1<ffi::F32> seq_mask,
    ffi::BufferR2<ffi::F32> msa_mask,
    ffi::BufferR2<ffi::S32> template_aatype,
    ffi::BufferR4<ffi::F32> template_pos,
    ffi::BufferR3<ffi::F32> template_mask,
    ffi::BufferR3<ffi::F32> template_1d_feat,
    ffi::BufferR2<ffi::F32> template_1d_mask,
    ffi::BufferR2<ffi::F32> prev_row,
    ffi::BufferR3<ffi::F32> prev_pair,
    ffi::BufferR3<ffi::F32> prev_pos,
    ffi::BufferR1<ffi::S32> drop_seed_buf,
    ffi::BufferR1<ffi::S32> tape_id_buf,
    ffi::BufferR3<ffi::F32> g_atom37,
    ffi::BufferR2<ffi::F32> g_plddt,
    ffi::BufferR3<ffi::F32> g_pae,
    ffi::BufferR3<ffi::F32> g_distogram,
    ffi::BufferR2<ffi::F32> g_exp_res,
    int32_t model_id,
    bool use_bf16,
    bool mask_template_interchain,
    bool dropout,
    ffi::ResultBufferR2<ffi::F32> out_d_target_feat,
    ffi::ResultBufferR3<ffi::F32> out_d_msa_feat) {
  const int L = static_cast<int>(target_feat.dimensions()[0]);
  const int N = static_cast<int>(msa_feat.dimensions()[0]);
  const int T = static_cast<int>(template_aatype.dimensions()[0]);
  const int RF = static_cast<int>(template_1d_feat.dimensions()[2]);
  return bc2_design_bwd_common_locked(
      target_feat.typed_data(), msa_feat.typed_data(), aatype.typed_data(),
      residue_index.typed_data(), offset.typed_data(), asym_id.typed_data(),
      entity_id.typed_data(), sym_id.typed_data(), seq_mask.typed_data(),
      msa_mask.typed_data(), template_aatype.typed_data(), template_pos.typed_data(),
      template_mask.typed_data(), template_1d_feat.typed_data(), template_1d_mask.typed_data(),
      prev_row.typed_data(), prev_pair.typed_data(), prev_pos.typed_data(),
      drop_seed_buf.typed_data(), tape_id_buf.typed_data(),
      g_atom37.typed_data(), g_plddt.typed_data(), g_pae.typed_data(),
      g_distogram.typed_data(), g_exp_res.typed_data(),
      1, L, N, T, RF, model_id, use_bf16, mask_template_interchain, dropout,
      out_d_target_feat->typed_data(), out_d_msa_feat->typed_data());
}

ffi::Error bc2_design_fwd_batched_impl(
    ffi::BufferR3<ffi::F32> target_feat,
    ffi::BufferR4<ffi::F32> msa_feat,
    ffi::BufferR2<ffi::S32> aatype,
    ffi::BufferR1<ffi::S32> residue_index,
    ffi::BufferR2<ffi::S32> offset,
    ffi::BufferR1<ffi::S32> asym_id,
    ffi::BufferR1<ffi::S32> entity_id,
    ffi::BufferR1<ffi::S32> sym_id,
    ffi::BufferR1<ffi::F32> seq_mask,
    ffi::BufferR2<ffi::F32> msa_mask,
    ffi::BufferR2<ffi::S32> template_aatype,
    ffi::BufferR4<ffi::F32> template_pos,
    ffi::BufferR3<ffi::F32> template_mask,
    ffi::BufferR3<ffi::F32> template_1d_feat,
    ffi::BufferR2<ffi::F32> template_1d_mask,
    ffi::BufferR1<ffi::S32> drop_seed_buf,
    int32_t model_id,
    int32_t num_recycle,
    bool use_bf16,
    bool mask_template_interchain,
    bool dropout,
    ffi::ResultBufferR4<ffi::F32> out_atom37,
    ffi::ResultBufferR3<ffi::F32> out_atom37_mask,
    ffi::ResultBufferR3<ffi::F32> out_plddt,
    ffi::ResultBufferR4<ffi::F32> out_pae,
    ffi::ResultBufferR4<ffi::F32> out_distogram,
    ffi::ResultBufferR3<ffi::F32> out_exp_res,
    ffi::ResultBufferR3<ffi::F32> out_prev_row,
    ffi::ResultBufferR4<ffi::F32> out_prev_pair,
    ffi::ResultBufferR4<ffi::F32> out_prev_pos,
    ffi::ResultBufferR1<ffi::S32> out_tape_id) {
  const int B = static_cast<int>(target_feat.dimensions()[0]);
  const int L = static_cast<int>(target_feat.dimensions()[1]);
  const int N = static_cast<int>(msa_feat.dimensions()[1]);
  const int T = static_cast<int>(template_aatype.dimensions()[0]);
  const int RF = static_cast<int>(template_1d_feat.dimensions()[2]);
  return bc2_design_fwd_common_locked(
      target_feat.typed_data(), msa_feat.typed_data(), aatype.typed_data(),
      residue_index.typed_data(), offset.typed_data(), asym_id.typed_data(),
      entity_id.typed_data(), sym_id.typed_data(), seq_mask.typed_data(),
      msa_mask.typed_data(), template_aatype.typed_data(), template_pos.typed_data(),
      template_mask.typed_data(), template_1d_feat.typed_data(), template_1d_mask.typed_data(),
      drop_seed_buf.typed_data(),
      B, L, N, T, RF, model_id, num_recycle, use_bf16, mask_template_interchain, dropout,
      out_atom37->typed_data(), out_atom37_mask->typed_data(), out_plddt->typed_data(),
      out_pae->typed_data(), out_distogram->typed_data(), out_exp_res->typed_data(),
      out_prev_row->typed_data(), out_prev_pair->typed_data(), out_prev_pos->typed_data(),
      out_tape_id->typed_data());
}

ffi::Error bc2_design_bwd_batched_impl(
    ffi::BufferR3<ffi::F32> target_feat,
    ffi::BufferR4<ffi::F32> msa_feat,
    ffi::BufferR2<ffi::S32> aatype,
    ffi::BufferR1<ffi::S32> residue_index,
    ffi::BufferR2<ffi::S32> offset,
    ffi::BufferR1<ffi::S32> asym_id,
    ffi::BufferR1<ffi::S32> entity_id,
    ffi::BufferR1<ffi::S32> sym_id,
    ffi::BufferR1<ffi::F32> seq_mask,
    ffi::BufferR2<ffi::F32> msa_mask,
    ffi::BufferR2<ffi::S32> template_aatype,
    ffi::BufferR4<ffi::F32> template_pos,
    ffi::BufferR3<ffi::F32> template_mask,
    ffi::BufferR3<ffi::F32> template_1d_feat,
    ffi::BufferR2<ffi::F32> template_1d_mask,
    ffi::BufferR3<ffi::F32> prev_row,
    ffi::BufferR4<ffi::F32> prev_pair,
    ffi::BufferR4<ffi::F32> prev_pos,
    ffi::BufferR1<ffi::S32> drop_seed_buf,
    ffi::BufferR1<ffi::S32> tape_id_buf,
    ffi::BufferR4<ffi::F32> g_atom37,
    ffi::BufferR3<ffi::F32> g_plddt,
    ffi::BufferR4<ffi::F32> g_pae,
    ffi::BufferR4<ffi::F32> g_distogram,
    ffi::BufferR3<ffi::F32> g_exp_res,
    int32_t model_id,
    bool use_bf16,
    bool mask_template_interchain,
    bool dropout,
    ffi::ResultBufferR3<ffi::F32> out_d_target_feat,
    ffi::ResultBufferR4<ffi::F32> out_d_msa_feat) {
  const int B = static_cast<int>(target_feat.dimensions()[0]);
  const int L = static_cast<int>(target_feat.dimensions()[1]);
  const int N = static_cast<int>(msa_feat.dimensions()[1]);
  const int T = static_cast<int>(template_aatype.dimensions()[0]);
  const int RF = static_cast<int>(template_1d_feat.dimensions()[2]);
  return bc2_design_bwd_common_locked(
      target_feat.typed_data(), msa_feat.typed_data(), aatype.typed_data(),
      residue_index.typed_data(), offset.typed_data(), asym_id.typed_data(),
      entity_id.typed_data(), sym_id.typed_data(), seq_mask.typed_data(),
      msa_mask.typed_data(), template_aatype.typed_data(), template_pos.typed_data(),
      template_mask.typed_data(), template_1d_feat.typed_data(), template_1d_mask.typed_data(),
      prev_row.typed_data(), prev_pair.typed_data(), prev_pos.typed_data(),
      drop_seed_buf.typed_data(), tape_id_buf.typed_data(),
      g_atom37.typed_data(), g_plddt.typed_data(), g_pae.typed_data(),
      g_distogram.typed_data(), g_exp_res.typed_data(),
      B, L, N, T, RF, model_id, use_bf16, mask_template_interchain, dropout,
      out_d_target_feat->typed_data(), out_d_msa_feat->typed_data());
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    bc2_af2_forward_handler,
    bc2_forward_impl,
    ffi::Ffi::Bind()
        .Arg<ffi::BufferR2<ffi::F32>>()
        .Arg<ffi::BufferR3<ffi::F32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR2<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::F32>>()
        .Arg<ffi::BufferR2<ffi::F32>>()
        .Arg<ffi::BufferR2<ffi::S32>>()
        .Arg<ffi::BufferR4<ffi::F32>>()
        .Arg<ffi::BufferR3<ffi::F32>>()
        .Arg<ffi::BufferR3<ffi::F32>>()
        .Arg<ffi::BufferR2<ffi::F32>>()
        .Attr<int32_t>("model_id")
        .Attr<int32_t>("num_recycle")
        .Attr<bool>("use_bf16")
        .Attr<bool>("mask_template_interchain")
        .Ret<ffi::BufferR3<ffi::F32>>()
        .Ret<ffi::BufferR2<ffi::F32>>()
        .Ret<ffi::BufferR2<ffi::F32>>()
        .Ret<ffi::BufferR3<ffi::F32>>()
        .Ret<ffi::BufferR3<ffi::F32>>()
        .Ret<ffi::BufferR2<ffi::F32>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    bc2_af2_design_fwd_handler,
    bc2_design_fwd_impl,
    ffi::Ffi::Bind()
        .Arg<ffi::BufferR2<ffi::F32>>()
        .Arg<ffi::BufferR3<ffi::F32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR2<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::F32>>()
        .Arg<ffi::BufferR2<ffi::F32>>()
        .Arg<ffi::BufferR2<ffi::S32>>()
        .Arg<ffi::BufferR4<ffi::F32>>()
        .Arg<ffi::BufferR3<ffi::F32>>()
        .Arg<ffi::BufferR3<ffi::F32>>()
        .Arg<ffi::BufferR2<ffi::F32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Attr<int32_t>("model_id")
        .Attr<int32_t>("num_recycle")
        .Attr<bool>("use_bf16")
        .Attr<bool>("mask_template_interchain")
        .Attr<bool>("dropout")
        .Ret<ffi::BufferR3<ffi::F32>>()
        .Ret<ffi::BufferR2<ffi::F32>>()
        .Ret<ffi::BufferR2<ffi::F32>>()
        .Ret<ffi::BufferR3<ffi::F32>>()
        .Ret<ffi::BufferR3<ffi::F32>>()
        .Ret<ffi::BufferR2<ffi::F32>>()
        .Ret<ffi::BufferR2<ffi::F32>>()
        .Ret<ffi::BufferR3<ffi::F32>>()
        .Ret<ffi::BufferR3<ffi::F32>>()
        .Ret<ffi::BufferR1<ffi::S32>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    bc2_af2_design_bwd_handler,
    bc2_design_bwd_impl,
    ffi::Ffi::Bind()
        .Arg<ffi::BufferR2<ffi::F32>>()
        .Arg<ffi::BufferR3<ffi::F32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR2<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::F32>>()
        .Arg<ffi::BufferR2<ffi::F32>>()
        .Arg<ffi::BufferR2<ffi::S32>>()
        .Arg<ffi::BufferR4<ffi::F32>>()
        .Arg<ffi::BufferR3<ffi::F32>>()
        .Arg<ffi::BufferR3<ffi::F32>>()
        .Arg<ffi::BufferR2<ffi::F32>>()
        .Arg<ffi::BufferR2<ffi::F32>>()
        .Arg<ffi::BufferR3<ffi::F32>>()
        .Arg<ffi::BufferR3<ffi::F32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR3<ffi::F32>>()
        .Arg<ffi::BufferR2<ffi::F32>>()
        .Arg<ffi::BufferR3<ffi::F32>>()
        .Arg<ffi::BufferR3<ffi::F32>>()
        .Arg<ffi::BufferR2<ffi::F32>>()
        .Attr<int32_t>("model_id")
        .Attr<bool>("use_bf16")
        .Attr<bool>("mask_template_interchain")
        .Attr<bool>("dropout")
        .Ret<ffi::BufferR2<ffi::F32>>()
        .Ret<ffi::BufferR3<ffi::F32>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    bc2_af2_design_fwd_batched_handler,
    bc2_design_fwd_batched_impl,
    ffi::Ffi::Bind()
        .Arg<ffi::BufferR3<ffi::F32>>()
        .Arg<ffi::BufferR4<ffi::F32>>()
        .Arg<ffi::BufferR2<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR2<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::F32>>()
        .Arg<ffi::BufferR2<ffi::F32>>()
        .Arg<ffi::BufferR2<ffi::S32>>()
        .Arg<ffi::BufferR4<ffi::F32>>()
        .Arg<ffi::BufferR3<ffi::F32>>()
        .Arg<ffi::BufferR3<ffi::F32>>()
        .Arg<ffi::BufferR2<ffi::F32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Attr<int32_t>("model_id")
        .Attr<int32_t>("num_recycle")
        .Attr<bool>("use_bf16")
        .Attr<bool>("mask_template_interchain")
        .Attr<bool>("dropout")
        .Ret<ffi::BufferR4<ffi::F32>>()
        .Ret<ffi::BufferR3<ffi::F32>>()
        .Ret<ffi::BufferR3<ffi::F32>>()
        .Ret<ffi::BufferR4<ffi::F32>>()
        .Ret<ffi::BufferR4<ffi::F32>>()
        .Ret<ffi::BufferR3<ffi::F32>>()
        .Ret<ffi::BufferR3<ffi::F32>>()
        .Ret<ffi::BufferR4<ffi::F32>>()
        .Ret<ffi::BufferR4<ffi::F32>>()
        .Ret<ffi::BufferR1<ffi::S32>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    bc2_af2_design_bwd_batched_handler,
    bc2_design_bwd_batched_impl,
    ffi::Ffi::Bind()
        .Arg<ffi::BufferR3<ffi::F32>>()
        .Arg<ffi::BufferR4<ffi::F32>>()
        .Arg<ffi::BufferR2<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR2<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::F32>>()
        .Arg<ffi::BufferR2<ffi::F32>>()
        .Arg<ffi::BufferR2<ffi::S32>>()
        .Arg<ffi::BufferR4<ffi::F32>>()
        .Arg<ffi::BufferR3<ffi::F32>>()
        .Arg<ffi::BufferR3<ffi::F32>>()
        .Arg<ffi::BufferR2<ffi::F32>>()
        .Arg<ffi::BufferR3<ffi::F32>>()
        .Arg<ffi::BufferR4<ffi::F32>>()
        .Arg<ffi::BufferR4<ffi::F32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR4<ffi::F32>>()
        .Arg<ffi::BufferR3<ffi::F32>>()
        .Arg<ffi::BufferR4<ffi::F32>>()
        .Arg<ffi::BufferR4<ffi::F32>>()
        .Arg<ffi::BufferR3<ffi::F32>>()
        .Attr<int32_t>("model_id")
        .Attr<bool>("use_bf16")
        .Attr<bool>("mask_template_interchain")
        .Attr<bool>("dropout")
        .Ret<ffi::BufferR3<ffi::F32>>()
        .Ret<ffi::BufferR4<ffi::F32>>());

}  // namespace

// ============================================================================
// Public Telemetry & FFI Handler Exports
// ============================================================================

void* get_forward_ffi_handler() { return reinterpret_cast<void*>(bc2_af2_forward_handler); }
void* get_design_fwd_ffi_handler() { return reinterpret_cast<void*>(bc2_af2_design_fwd_handler); }
void* get_design_bwd_ffi_handler() { return reinterpret_cast<void*>(bc2_af2_design_bwd_handler); }
void* get_design_fwd_batched_ffi_handler() { return reinterpret_cast<void*>(bc2_af2_design_fwd_batched_handler); }
void* get_design_bwd_batched_ffi_handler() { return reinterpret_cast<void*>(bc2_af2_design_bwd_batched_handler); }

void release_design_workspace() {
  auto& pool = global_weight_pool();
  std::lock_guard<std::mutex> lock(pool.impl()->mu);
  global_design_tape().release_all();
}

size_t design_workspace_bytes() {
  auto& pool = global_weight_pool();
  std::lock_guard<std::mutex> lock(pool.impl()->mu);
  const auto& tape = global_design_tape();
  return tape.arena.held_bytes() + tape.mainWork.bytes_held() + tape.extraWork.bytes_held();
}

DesignGraphStats design_graph_stats() {
  return DesignGraphStats{};
}

DesignMemoryStats design_memory_stats() {
  auto& pool = global_weight_pool();
  std::lock_guard<std::mutex> lock(pool.impl()->mu);
  const auto& tape = global_design_tape();
  DesignMemoryStats st{};
  st.arena_held_bytes = tape.arena.held_bytes();
  st.stack_input_bytes = tape.mainWork.bytes_held() + tape.extraWork.bytes_held();
  st.total_blocks = tape.mainWork.blocks.size();
  return st;
}

void cuda_mem_info(size_t& free_bytes, size_t& total_bytes) {
  free_bytes = 0;
  total_bytes = 0;
  (void)hipMemGetInfo(&free_bytes, &total_bytes);
}

}  // namespace bc2
