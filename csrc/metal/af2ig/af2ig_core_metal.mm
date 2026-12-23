// Native Apple Silicon Metal AlphaFold 2 Initial Guess engine (_core_af2ig)
// Reuses csrc/metal/bindcraft2/af2_metal_engine.{hpp,mm} and af2_metal.metal,
// with zero JAX/XLA dependency at runtime and native prev_pos initial-guess injection.

#include "af2_metal_engine.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace vprot {
namespace metal {
void query_metal_memory_bytes(size_t* free_bytes, size_t* total_bytes);
}  // namespace metal
}  // namespace vprot

namespace nb = nanobind;
using namespace bc2::af2m;

namespace {

constexpr int kFlushIntervalBlocks = 12;

// Monomer-default CheckpointMeta matching vprot/design/af2ig/csrc/af2ig_core.cu
struct Af2IgCheckpointMeta {
    bool is_multimer = false;
    bool has_templates = true;
    bool has_pae = true;
    int n_extra_blocks = 4;
    int n_main_blocks = 48;
    int n_tmpl_blocks = 2;
    int tmpl_heads = 4;
    int tmpl_factor = 2;
    int tmpl_att_heads = 4;
    int tmpl_att_dim = 64;
    int tmpl_row_features = 57;
    int msa_classes = 23;
    float position_scale = 10.0f;

    bc2::CheckpointMeta to_bc2() const {
        bc2::CheckpointMeta m{};
        m.is_multimer = is_multimer;
        m.has_templates = has_templates;
        m.has_pae = has_pae;
        m.n_extra_blocks = n_extra_blocks;
        m.n_main_blocks = n_main_blocks;
        m.n_tmpl_blocks = n_tmpl_blocks;
        m.tmpl_heads = tmpl_heads;
        m.tmpl_factor = tmpl_factor;
        m.tmpl_att_heads = tmpl_att_heads;
        m.tmpl_att_dim = tmpl_att_dim;
        m.tmpl_row_features = tmpl_row_features;
        m.msa_classes = msa_classes;
        m.position_scale = position_scale;
        return m;
    }
};

struct HostTensor {
    const void* data = nullptr;
    size_t numel = 0;
    bool is_int32 = false;
};

using CpuArray = nb::ndarray<nb::numpy, nb::c_contig, nb::device::cpu>;

struct ConvertedTensorDict {
    std::vector<CpuArray> owners;
    std::unordered_map<std::string, HostTensor> views;
};

ConvertedTensorDict convert_tensor_dict(const nb::dict& d) {
    ConvertedTensorDict out;
    out.owners.reserve(d.size());
    out.views.reserve(d.size());
    for (auto item : d) {
        std::string key = nb::cast<std::string>(item.first);
        CpuArray arr = nb::cast<CpuArray>(item.second);
        HostTensor ht{};
        ht.data = arr.data();
        ht.numel = arr.size();
        auto dt = arr.dtype();
        if (dt == nb::dtype<float>()) {
            ht.is_int32 = false;
        } else if (dt == nb::dtype<int32_t>()) {
            ht.is_int32 = true;
        } else {
            throw std::invalid_argument("Unsupported dtype for tensor '" + key + "' (expected float32 or int32)");
        }
        out.owners.push_back(std::move(arr));
        out.views.emplace(std::move(key), ht);
    }
    return out;
}

struct DeviceResidueTables {
    bool ready = false;
    MetalBuffer slab;
    MetalSlice defaultFrames, litPos, atom14Mask, atom37Mask, atom14Group, atom37To14;

    void release() {
        slab.release();
        defaultFrames = litPos = atom14Mask = atom37Mask = atom14Group = atom37To14 = MetalSlice{};
        ready = false;
    }

    ~DeviceResidueTables() { release(); }
};

struct Af2IgPool {
    mutable std::mutex mu;
    DeviceResidueTables tables;
    ChunkedArena arena;
    std::vector<std::unique_ptr<ResidentCheckpoint>> checkpoints;
    std::unordered_map<std::string, int> name_to_id;

    ~Af2IgPool() {
        checkpoints.clear();
        name_to_id.clear();
        tables.release();
        arena.release();
    }
};

Af2IgPool& global_pool() {
    static Af2IgPool pool;
    return pool;
}

template <typename T>
MetalSlice upload_to_arena(ChunkedArena& arena, const T* host_ptr, size_t count) {
    MetalSlice s = arena.alloc<T>(count);
    if (count > 0 && host_ptr != nullptr) {
        std::memcpy(s.cpu_ptr, host_ptr, count * sizeof(T));
    }
    return s;
}

struct BatchGuard {
    MetalContext& ctx;
    explicit BatchGuard(MetalContext& c) : ctx(c) { ctx.begin_batch(); }
    ~BatchGuard() {
        if (ctx.in_batch()) {
            try {
                ctx.commit_and_wait();
            } catch (...) {
            }
        }
    }
    BatchGuard(const BatchGuard&) = delete;
    BatchGuard& operator=(const BatchGuard&) = delete;
};

void forward_ping_pong(MetalContext& ctx, ChunkedArena& arena, const std::vector<Block>& blocks,
                       const MetalSlice& msa0, const MetalSlice& pair0,
                       const MetalSlice& msaMask, const MetalSlice& pairMask,
                       const MetalSlice& msaOut, const MetalSlice& pairOut,
                       int S, int L, int Cm, int Cz) {
    const size_t nBlocks = blocks.size();
    const size_t msa_elems = static_cast<size_t>(S) * L * Cm;
    const size_t pair_elems = static_cast<size_t>(L) * L * Cz;
    if (nBlocks == 0) {
        ctx.copy(msaOut, msa0, msa_elems * sizeof(float));
        ctx.copy(pairOut, pair0, pair_elems * sizeof(float));
        return;
    }

    ArenaScope sc(arena);
    MetalSlice mA = arena.clone_f32(ctx, msa0, msa_elems);
    MetalSlice pA = arena.clone_f32(ctx, pair0, pair_elems);
    MetalSlice mB = arena.alloc<float>(msa_elems);
    MetalSlice pB = arena.alloc<float>(pair_elems);

    for (size_t k = 0; k < nBlocks; ++k) {
        const bool last = (k + 1 == nBlocks);
        MetalSlice mDst = last ? msaOut : mB;
        MetalSlice pDst = last ? pairOut : pB;
        block_forward_nosave(ctx, arena, blocks[k], mA, pA, msaMask, pairMask, mDst, pDst, S, L, 1);
        if (!last) {
            std::swap(mA, mB);
            std::swap(pA, pB);
        }
        if ((k + 1) % kFlushIntervalBlocks == 0) {
            flush_batch(ctx);
        }
    }
    flush_batch(ctx);
}

void set_residue_tables(const nb::dict& tables_dict) {
    auto conv = convert_tensor_dict(tables_dict);
    auto& pool = global_pool();
    std::lock_guard<std::mutex> lock(pool.mu);
    pool.tables.release();

    struct Entry {
        const char* key;
        size_t numel;
        bool is_i32;
        MetalSlice* dst;
    };
    const std::vector<Entry> entries = {
        {"default_frames", 21 * 8 * 4 * 4, false, &pool.tables.defaultFrames},
        {"lit_pos", 21 * 14 * 3, false, &pool.tables.litPos},
        {"atom14_mask", 21 * 14, false, &pool.tables.atom14Mask},
        {"atom37_mask", 21 * 37, false, &pool.tables.atom37Mask},
        {"atom14_group", 21 * 14, true, &pool.tables.atom14Group},
        {"atom37_to_14", 21 * 37, true, &pool.tables.atom37To14},
    };

    size_t total = 0;
    std::vector<size_t> offs(entries.size());
    for (size_t i = 0; i < entries.size(); ++i) {
        auto it = conv.views.find(entries[i].key);
        if (it == conv.views.end()) {
            throw std::runtime_error(std::string("Missing residue table: ") + entries[i].key);
        }
        if (it->second.is_int32 != entries[i].is_i32 || it->second.numel != entries[i].numel) {
            throw std::runtime_error(std::string("Residue table mismatch: ") + entries[i].key);
        }
        offs[i] = (total + 255ull) & ~255ull;
        total = offs[i] + entries[i].numel * 4ull;
    }

    pool.tables.slab.allocate(std::max<size_t>(256, total));
    auto* base = reinterpret_cast<uint8_t*>(pool.tables.slab.cpu_ptr);
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& ht = conv.views.at(entries[i].key);
        const size_t nb = entries[i].numel * 4ull;
        std::memcpy(base + offs[i], ht.data, nb);
        *entries[i].dst = MetalSlice{pool.tables.slab.mtl_buf, base + offs[i], offs[i], nb};
    }
    pool.tables.ready = true;
}

int load_checkpoint(const std::string& name, const Af2IgCheckpointMeta& meta, const nb::dict& params_dict,
                    bool /*cache_bf16*/) {
    auto conv = convert_tensor_dict(params_dict);
    auto& pool = global_pool();
    std::lock_guard<std::mutex> lock(pool.mu);

    auto existing = pool.name_to_id.find(name);
    if (existing != pool.name_to_id.end()) {
        return existing->second;
    }

    auto ckpt = std::make_unique<ResidentCheckpoint>();
    ckpt->name = name;
    ckpt->meta = meta.to_bc2();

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
        auto it = conv.views.find(key);
        if (it == conv.views.end()) {
            throw std::runtime_error("Checkpoint '" + name + "' missing parameter: " + key);
        }
        if (it->second.is_int32 || it->second.numel != expected_len) {
            std::ostringstream oss;
            oss << "Checkpoint '" << name << "' parameter '" << key << "' size mismatch: got "
                << it->second.numel << ", expected " << expected_len;
            throw std::runtime_error(oss.str());
        }
        const size_t aligned_off = (total_bytes + 255ull) & ~255ull;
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
        b.extra = true;
        b.Cm = ckpt->emb.Ce;
        b.opmFirst = meta.is_multimer;
        b.dropout = false;
        for_each_param(b, [&](const std::string& nm, Param& p, size_t len) {
            bind_param("evoformer/extra_msa_stack/" + nm + "@" + std::to_string(k), p, len);
        });
    }

    ckpt->mainBlocks.resize(meta.n_main_blocks);
    for (int k = 0; k < meta.n_main_blocks; ++k) {
        Block& b = ckpt->mainBlocks[k];
        b.extra = false;
        b.Cm = ckpt->emb.C;
        b.opmFirst = meta.is_multimer;
        b.dropout = false;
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

    // Zero-copy upload into unified MTLResourceStorageModeShared slab
    ckpt->weight_slab.allocate(std::max<size_t>(256, total_bytes));
    auto* base = reinterpret_cast<uint8_t*>(ckpt->weight_slab.cpu_ptr);
    for (const auto& item : pending) {
        const size_t nb = item.len * sizeof(float);
        std::memcpy(base + item.byte_off, item.src, nb);
        item.param->name = item.key;
        item.param->n = item.len;
        item.param->w = MetalSlice{ckpt->weight_slab.mtl_buf, base + item.byte_off, item.byte_off, nb};
    }

    // Pre-pack frozen weights + FP16 shadow slab (used only when forward(..., use_bf16=true))
    prepack_checkpoint(af2_metal_ctx(), *ckpt);

    int id = static_cast<int>(pool.checkpoints.size());
    pool.checkpoints.push_back(std::move(ckpt));
    pool.name_to_id[name] = id;
    return id;
}

template <typename T>
nb::ndarray<nb::numpy, T> make_owned_ndarray(std::vector<T>&& vec, std::initializer_list<size_t> shape) {
    auto* heap_vec = new std::vector<T>(std::move(vec));
    nb::capsule owner(heap_vec, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
    return nb::ndarray<nb::numpy, T>(heap_vec->data(), shape.size(), shape.begin(), owner);
}

nb::dict forward_initial_guess(
    int model_id,
    nb::ndarray<const float, nb::c_contig, nb::device::cpu> target_feat,        // [L, 21]
    nb::ndarray<const float, nb::c_contig, nb::device::cpu> msa_feat,           // [N, L, 49]
    nb::ndarray<const int32_t, nb::c_contig, nb::device::cpu> aatype,           // [L]
    nb::ndarray<const int32_t, nb::c_contig, nb::device::cpu> residue_index,    // [L]
    nb::ndarray<const int32_t, nb::c_contig, nb::device::cpu> asym_id,          // [L]
    nb::ndarray<const int32_t, nb::c_contig, nb::device::cpu> entity_id,        // [L]
    nb::ndarray<const int32_t, nb::c_contig, nb::device::cpu> sym_id,           // [L]
    nb::ndarray<const float, nb::c_contig, nb::device::cpu> seq_mask,           // [L]
    nb::ndarray<const float, nb::c_contig, nb::device::cpu> msa_mask,           // [N, L]
    nb::ndarray<const int32_t, nb::c_contig, nb::device::cpu> template_aatype,  // [T, L]
    nb::ndarray<const float, nb::c_contig, nb::device::cpu> template_pos,       // [T, L, 37, 3]
    nb::ndarray<const float, nb::c_contig, nb::device::cpu> template_mask,      // [T, L, 37]
    nb::ndarray<const float, nb::c_contig, nb::device::cpu> template_1d_feat,   // [T, L, RF]
    nb::ndarray<const float, nb::c_contig, nb::device::cpu> template_1d_mask,   // [T, L]
    nb::ndarray<const float, nb::c_contig, nb::device::cpu> initial_guess,      // [L, 37, 3]
    bool use_initial_guess,
    int num_recycle,
    bool use_bf16,
    bool mask_template_interchain) {
    auto& pool = global_pool();
    std::lock_guard<std::mutex> lock(pool.mu);

    if (model_id < 0 || model_id >= static_cast<int>(pool.checkpoints.size()) || !pool.checkpoints[model_id]) {
        throw std::invalid_argument("Invalid model_id passed to af2ig forward");
    }
    if (!pool.tables.ready) {
        throw std::runtime_error("Residue geometry tables not initialized");
    }

    ResidentCheckpoint* ckpt = pool.checkpoints[model_id].get();
    const int L = static_cast<int>(target_feat.shape(0));
    const int N = static_cast<int>(msa_feat.shape(0));
    const int T = ckpt->meta.has_templates ? static_cast<int>(template_aatype.shape(0)) : 0;
    const int E = 1;
    const size_t pairs = static_cast<size_t>(L) * L;

    if (static_cast<int>(target_feat.shape(1)) != 21 || static_cast<int>(msa_feat.shape(1)) != L ||
        static_cast<int>(msa_feat.shape(2)) != 49) {
        throw std::invalid_argument("Unexpected target_feat or msa_feat dimensions");
    }
    if (ckpt->meta.has_templates && T > 0 &&
        static_cast<int>(template_1d_feat.shape(2)) != ckpt->meta.tmpl_row_features) {
        throw std::invalid_argument("template_1d_feat width mismatch for checkpoint");
    }
    if (use_initial_guess && (static_cast<int>(initial_guess.shape(0)) != L ||
                              static_cast<int>(initial_guess.shape(1)) != 37 ||
                              static_cast<int>(initial_guess.shape(2)) != 3)) {
        throw std::invalid_argument("initial_guess must have shape [L, 37, 3]");
    }

    MetalContext& ctx = af2_metal_ctx();
    ChunkedArena& arena = pool.arena;
    arena.reset();

    // Zero-copy upload of host inputs into unified Metal arena before GPU command encoding
    MetalSlice d_target_feat = upload_to_arena(arena, target_feat.data(), static_cast<size_t>(L) * 21);
    MetalSlice d_msa_feat = upload_to_arena(arena, msa_feat.data(), static_cast<size_t>(N) * L * 49);
    MetalSlice d_aatype = upload_to_arena(arena, aatype.data(), static_cast<size_t>(L));
    MetalSlice d_ri = upload_to_arena(arena, residue_index.data(), static_cast<size_t>(L));
    MetalSlice d_asym = upload_to_arena(arena, asym_id.data(), static_cast<size_t>(L));
    MetalSlice d_entity = upload_to_arena(arena, entity_id.data(), static_cast<size_t>(L));
    MetalSlice d_sym = upload_to_arena(arena, sym_id.data(), static_cast<size_t>(L));
    MetalSlice d_seq_mask = upload_to_arena(arena, seq_mask.data(), static_cast<size_t>(L));
    MetalSlice d_msa_mask = upload_to_arena(arena, msa_mask.data(), static_cast<size_t>(N) * L);

    MetalSlice d_t_aatype, d_t_pos, d_t_mask, d_t1d_feat, d_t1d_mask;
    if (ckpt->meta.has_templates && T > 0) {
        d_t_aatype = upload_to_arena(arena, template_aatype.data(), static_cast<size_t>(T) * L);
        d_t_pos = upload_to_arena(arena, template_pos.data(), static_cast<size_t>(T) * L * 111);
        d_t_mask = upload_to_arena(arena, template_mask.data(), static_cast<size_t>(T) * L * 37);
        d_t1d_feat = upload_to_arena(arena, template_1d_feat.data(),
                                     static_cast<size_t>(T) * L * ckpt->meta.tmpl_row_features);
        d_t1d_mask = upload_to_arena(arena, template_1d_mask.data(), static_cast<size_t>(T) * L);
    }

    // Bennett et al. AF2 Initial Guess injects initial_guess [L, 37, 3] into prev_pos on pass 0!
    MetalSlice prevPos = use_initial_guess
                             ? upload_to_arena(arena, initial_guess.data(), static_cast<size_t>(L) * 111)
                             : MetalSlice{};

    std::vector<float> h_atom37(static_cast<size_t>(L) * 111);
    std::vector<float> h_atom37_mask(static_cast<size_t>(L) * 37);
    std::vector<float> h_plddt(static_cast<size_t>(L) * 50);
    std::vector<float> h_pae(pairs * 64, 0.0f);
    std::vector<float> h_dgram(pairs * 64, 0.0f);

    {
        BatchGuard batch_guard(ctx);

        MetalSlice pairMask = arena.alloc<float>(pairs);
        pair_mask_fwd(ctx, d_seq_mask, pairMask, L);

        // Zero extra-MSA (single-sequence AF2 initial guess: no extra MSA sequences)
        MetalSlice extraMsa = arena.alloc_zeros(ctx, static_cast<size_t>(E) * L);
        MetalSlice extraHasDel = arena.alloc_zeros(ctx, static_cast<size_t>(E) * L);
        MetalSlice extraDelVal = arena.alloc_zeros(ctx, static_cast<size_t>(E) * L);
        MetalSlice extraMask = arena.alloc_zeros(ctx, static_cast<size_t>(E) * L);

        std::vector<MetalSlice> tmplPairFeats;
        MetalSlice tmplRowsAct;
        if (ckpt->meta.has_templates && T > 0) {
            tmplPairFeats.reserve(T);
            for (int t = 0; t < T; ++t) {
                MetalSlice F = arena.alloc<float>(pairs * 88);
                tmpl_pair_feat_fwd(
                    ctx,
                    d_t_aatype.subslice(static_cast<size_t>(t) * L * sizeof(int32_t),
                                        static_cast<size_t>(L) * sizeof(int32_t)),
                    d_t_pos.subslice(static_cast<size_t>(t) * L * 111 * sizeof(float),
                                     static_cast<size_t>(L) * 111 * sizeof(float)),
                    d_t_mask.subslice(static_cast<size_t>(t) * L * 37 * sizeof(float),
                                      static_cast<size_t>(L) * 37 * sizeof(float)),
                    d_asym, F, L, ckpt->meta.is_multimer, mask_template_interchain);
                tmplPairFeats.push_back(F);
            }
            tmplRowsAct = arena.alloc<float>(static_cast<size_t>(T) * L * 256);
            rows_forward(ctx, arena, ckpt->tmplRows, d_t1d_feat, tmplRowsAct, static_cast<size_t>(T) * L);
        }

        MetalSlice prevRow = arena.alloc_zeros(ctx, static_cast<size_t>(L) * 256);
        MetalSlice prevPair = arena.alloc_zeros(ctx, pairs * 128);
        if (!use_initial_guess) {
            prevPos = arena.alloc_zeros(ctx, static_cast<size_t>(L) * 111);
        }

        ResidueTables resTables{
            pool.tables.defaultFrames,
            pool.tables.litPos,
            pool.tables.atom14Mask,
            pool.tables.atom37Mask,
            pool.tables.atom14Group,
            pool.tables.atom37To14,
            d_aatype,
        };

        EmbedInputs embIn{};
        embIn.L = L;
        embIn.N = N;
        embIn.E = E;
        embIn.msaFeat = d_msa_feat;
        embIn.aatype = d_aatype;
        embIn.ri = d_ri;
        embIn.asym = d_asym;
        embIn.entity = d_entity;
        embIn.sym = d_sym;
        embIn.extraMsa = extraMsa;
        embIn.hasDel = extraHasDel;
        embIn.delVal = extraDelVal;
        embIn.prevRow = prevRow;
        embIn.prevPair = prevPair;
        embIn.prevPos = prevPos;
        embIn.targetFeat = d_target_feat;
        embIn.offset = MetalSlice{};  // Monomer uses ri[i] - ri[j]

        const int totalPasses = std::max(1, num_recycle + 1);
        const int nEff = N + (ckpt->meta.has_templates ? T : 0);

        for (int pass = 0; pass < totalPasses; ++pass) {
            ArenaScope passScope(arena);
            const bool isLast = (pass == totalPasses - 1);

            MetalSlice msa = arena.alloc<float>(static_cast<size_t>(N) * L * 256);
            MetalSlice pair = arena.alloc<float>(pairs * 128);
            MetalSlice extra = arena.alloc<float>(static_cast<size_t>(E) * L * 64);

            embed_forward(ctx, arena, ckpt->emb, embIn, msa, pair, extra);

            if (ckpt->meta.has_templates && T > 0) {
                ArenaScope tsc(arena);
                (void)templates_forward(ctx, arena, ckpt->tmpl, tmplPairFeats, pair, pairMask, L, pair);
            }
            flush_batch(ctx);

            MetalSlice msaOut = arena.alloc<float>(static_cast<size_t>(nEff) * L * 256);
            MetalSlice pairOut = arena.alloc<float>(pairs * 128);

            // Evoformer stacks: strict IEEE FP32 when use_bf16=false (--exact), Metal FP16 when true (--fast)
            {
                FastF16Scope f16_scope(use_bf16 ? ckpt : nullptr);

                MetalSlice extraOut = arena.alloc<float>(static_cast<size_t>(E) * L * 64);
                MetalSlice pairAfterExtra = arena.alloc<float>(pairs * 128);
                forward_ping_pong(ctx, arena, ckpt->extraBlocks, extra, pair, extraMask, pairMask,
                                  extraOut, pairAfterExtra, E, L, ckpt->emb.Ce, ckpt->emb.Cz);

                MetalSlice mainMsaIn = msa;
                MetalSlice mainMsaMask = d_msa_mask;
                if (ckpt->meta.has_templates && T > 0) {
                    MetalSlice msaCat = arena.alloc<float>(static_cast<size_t>(nEff) * L * 256);
                    MetalSlice maskCat = arena.alloc<float>(static_cast<size_t>(nEff) * L);
                    ctx.copy(msaCat, msa, static_cast<size_t>(N) * L * 256 * sizeof(float));
                    ctx.copy(msaCat.subslice(static_cast<size_t>(N) * L * 256 * sizeof(float),
                                             static_cast<size_t>(T) * L * 256 * sizeof(float)),
                             tmplRowsAct, static_cast<size_t>(T) * L * 256 * sizeof(float));
                    ctx.copy(maskCat, d_msa_mask, static_cast<size_t>(N) * L * sizeof(float));
                    ctx.copy(maskCat.subslice(static_cast<size_t>(N) * L * sizeof(float),
                                              static_cast<size_t>(T) * L * sizeof(float)),
                             d_t1d_mask, static_cast<size_t>(T) * L * sizeof(float));
                    mainMsaIn = msaCat;
                    mainMsaMask = maskCat;
                }

                forward_ping_pong(ctx, arena, ckpt->mainBlocks, mainMsaIn, pairAfterExtra, mainMsaMask, pairMask,
                                  msaOut, pairOut, nEff, L, ckpt->emb.C, ckpt->emb.Cz);
            }

            // Structure Module & confidence heads always run in strict FP32
            MetalSlice single = arena.alloc<float>(static_cast<size_t>(L) * 384);
            linear_fwd(ctx, ckpt->heads.single, msaOut, single, L);

            SmRun sr{};
            sm_forward(ctx, arena, ckpt->sm, sr, single, pairOut, d_seq_mask, resTables, L);

            if (!isLast) {
                ctx.copy(prevRow, msaOut, static_cast<size_t>(L) * 256 * sizeof(float));
                ctx.copy(prevPair, pairOut, pairs * 128 * sizeof(float));
                ctx.copy(prevPos, sr.pos37, static_cast<size_t>(L) * 111 * sizeof(float));
                flush_batch(ctx);
            } else {
                HeadOut ho{};
                (void)heads_forward(ctx, arena, ckpt->heads, msaOut, pairOut,
                                    sr.acts[ckpt->sm.iterations], L, N, ho);

                MetalSlice d_out_mask = arena.alloc<float>(static_cast<size_t>(L) * 37);
                atom37_mask_fwd(ctx, d_aatype, d_seq_mask, pool.tables.atom37Mask, d_out_mask, L);

                ctx.commit_and_wait();

                std::memcpy(h_atom37.data(), sr.pos37.cpu_ptr, h_atom37.size() * sizeof(float));
                std::memcpy(h_atom37_mask.data(), d_out_mask.cpu_ptr, h_atom37_mask.size() * sizeof(float));
                std::memcpy(h_plddt.data(), ho.plddt.cpu_ptr, h_plddt.size() * sizeof(float));
                if (ho.pae.valid()) {
                    std::memcpy(h_pae.data(), ho.pae.cpu_ptr, h_pae.size() * sizeof(float));
                }
                if (ho.distogram.valid()) {
                    std::memcpy(h_dgram.data(), ho.distogram.cpu_ptr, h_dgram.size() * sizeof(float));
                }
            }
        }
    }

    arena.reset();

    nb::dict out;
    out["atom37"] = make_owned_ndarray<float>(std::move(h_atom37), {static_cast<size_t>(L), 37, 3});
    out["atom37_mask"] = make_owned_ndarray<float>(std::move(h_atom37_mask), {static_cast<size_t>(L), 37});
    out["plddt_logits"] = make_owned_ndarray<float>(std::move(h_plddt), {static_cast<size_t>(L), 50});
    out["pae_logits"] = make_owned_ndarray<float>(std::move(h_pae),
                                                  {static_cast<size_t>(L), static_cast<size_t>(L), 64});
    out["distogram_logits"] = make_owned_ndarray<float>(std::move(h_dgram),
                                                        {static_cast<size_t>(L), static_cast<size_t>(L), 64});
    return out;
}

}  // namespace

NB_MODULE(_core_af2ig, m) {
    m.doc() = "Native Apple Silicon Metal AlphaFold 2 Initial Guess engine "
              "(zero JAX dependency, FP32 --exact & FP16 --fast)";

    nb::class_<Af2IgCheckpointMeta>(m, "CheckpointMeta")
        .def(nb::init<>())
        .def_rw("is_multimer", &Af2IgCheckpointMeta::is_multimer)
        .def_rw("has_templates", &Af2IgCheckpointMeta::has_templates)
        .def_rw("has_pae", &Af2IgCheckpointMeta::has_pae)
        .def_rw("n_extra_blocks", &Af2IgCheckpointMeta::n_extra_blocks)
        .def_rw("n_main_blocks", &Af2IgCheckpointMeta::n_main_blocks)
        .def_rw("n_tmpl_blocks", &Af2IgCheckpointMeta::n_tmpl_blocks)
        .def_rw("tmpl_heads", &Af2IgCheckpointMeta::tmpl_heads)
        .def_rw("tmpl_factor", &Af2IgCheckpointMeta::tmpl_factor)
        .def_rw("tmpl_att_heads", &Af2IgCheckpointMeta::tmpl_att_heads)
        .def_rw("tmpl_att_dim", &Af2IgCheckpointMeta::tmpl_att_dim)
        .def_rw("tmpl_row_features", &Af2IgCheckpointMeta::tmpl_row_features)
        .def_rw("msa_classes", &Af2IgCheckpointMeta::msa_classes)
        .def_rw("position_scale", &Af2IgCheckpointMeta::position_scale);

    m.def("set_residue_tables", &set_residue_tables);
    m.def("has_residue_tables", []() {
        auto& pool = global_pool();
        std::lock_guard<std::mutex> lock(pool.mu);
        return pool.tables.ready;
    });
    m.def("load_checkpoint", &load_checkpoint,
          nb::arg("name"), nb::arg("meta"), nb::arg("params"), nb::arg("cache_bf16") = true);
    m.def("has_model", [](const std::string& name) {
        auto& pool = global_pool();
        std::lock_guard<std::mutex> lock(pool.mu);
        return pool.name_to_id.find(name) != pool.name_to_id.end();
    });
    m.def("get_model_id", [](const std::string& name) {
        auto& pool = global_pool();
        std::lock_guard<std::mutex> lock(pool.mu);
        auto it = pool.name_to_id.find(name);
        if (it == pool.name_to_id.end()) throw std::runtime_error("Model not loaded: " + name);
        return it->second;
    });
    m.def("forward", &forward_initial_guess);
    m.def("trim_scratch", []() -> size_t {
        auto& pool = global_pool();
        std::lock_guard<std::mutex> lock(pool.mu);
        const size_t before = pool.arena.held_bytes();
        pool.arena.release();
        const size_t after = pool.arena.held_bytes();
        return before > after ? (before - after) : 0;
    });
    m.def("cuda_mem_info", []() {
        size_t fr = 0, tot = 0;
        vprot::metal::query_metal_memory_bytes(&fr, &tot);
        return nb::make_tuple(fr, tot);
    });
    m.def("unload_all", []() {
        auto& pool = global_pool();
        std::lock_guard<std::mutex> lock(pool.mu);
        pool.arena.release();
        pool.checkpoints.clear();
        pool.name_to_id.clear();
        pool.tables.release();
    });
}
