// Native CUDA AlphaFold2 Initial Guess engine (_core_af2ig)
// Reuses third_party/colabfold-cuda/grad/{af2,af2io,af2sm,af2tmpl}.cuh read-only,
// with zero JAX/XLA dependency at runtime and native prev_pos initial-guess injection.

#include <cuda_runtime.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "af2.cuh"
#include "af2io.cuh"
#include "af2sm.cuh"
#include "af2tmpl.cuh"

namespace nb = nanobind;
namespace g = grad;

namespace {

inline void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

__global__ void pairMaskK(const float* __restrict__ seqMask, float* __restrict__ pairMask, int L) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * L;
    if (idx >= total) return;
    int i = static_cast<int>(idx / L);
    int j = static_cast<int>(idx % L);
    pairMask[idx] = seqMask[i] * seqMask[j];
}

__global__ void atom37MaskK(const int* __restrict__ aatype, const float* __restrict__ seqMask,
                            const float* __restrict__ table37, float* __restrict__ outMask, int L) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * 37;
    if (idx >= total) return;
    int i = static_cast<int>(idx / 37);
    int a = static_cast<int>(idx % 37);
    int aa = aatype[i];
    aa = aa < 0 ? 0 : (aa > 20 ? 20 : aa);
    outMask[idx] = table37[aa * 37 + a] * seqMask[i];
}

struct CheckpointMeta {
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

struct ResidentCheckpoint {
    std::string name;
    CheckpointMeta meta;
    g::af2::Embedder emb;
    g::af2::Templates tmpl;
    g::af2::TemplateRows tmplRows;
    g::af2::Stack extraStack;
    g::af2::Stack mainStack;
    g::af2::StructureModule sm;
    g::af2::Heads heads;
    std::vector<void*> device_allocs;

    ~ResidentCheckpoint() {
        for (void* p : device_allocs) {
            if (p) cudaFree(p);
        }
    }
};

struct DeviceResidueTables {
    bool ready = false;
    float* defaultFrames = nullptr;
    float* litPos = nullptr;
    float* atom14Mask = nullptr;
    float* atom37Mask = nullptr;
    int* atom14Group = nullptr;
    int* atom37To14 = nullptr;

    void release() {
        for (void* p : std::vector<void*>{defaultFrames, litPos, atom14Mask, atom37Mask, atom14Group, atom37To14}) {
            if (p) cudaFree(p);
        }
        defaultFrames = litPos = atom14Mask = atom37Mask = nullptr;
        atom14Group = atom37To14 = nullptr;
        ready = false;
    }

    ~DeviceResidueTables() { release(); }
};

struct Af2IgPool {
    mutable std::mutex mu;
    DeviceResidueTables tables;
    std::vector<std::unique_ptr<ResidentCheckpoint>> checkpoints;
    std::unordered_map<std::string, int> name_to_id;
    cudaStream_t stream = nullptr;

    void ensure_stream_locked() {
        if (!stream) {
            check_cuda(cudaStreamCreate(&stream), "cudaStreamCreate");
        }
    }

    ~Af2IgPool() {
        checkpoints.clear();
        tables.release();
        if (stream) {
            cudaStreamDestroy(stream);
            stream = nullptr;
        }
    }
};

Af2IgPool& global_pool() {
    static Af2IgPool pool;
    return pool;
}

void set_residue_tables(const nb::dict& tables_dict) {
    auto conv = convert_tensor_dict(tables_dict);
    auto& pool = global_pool();
    std::lock_guard<std::mutex> lock(pool.mu);
    pool.tables.release();

    auto upload_f32 = [&](const char* key, size_t expected) -> float* {
        auto it = conv.views.find(key);
        if (it == conv.views.end()) throw std::runtime_error(std::string("Missing residue table: ") + key);
        if (it->second.is_int32 || it->second.numel != expected) {
            throw std::runtime_error(std::string("Residue table mismatch: ") + key);
        }
        float* d = nullptr;
        check_cuda(cudaMalloc(&d, expected * sizeof(float)), "cudaMalloc residue table f32");
        check_cuda(cudaMemcpy(d, it->second.data, expected * sizeof(float), cudaMemcpyHostToDevice),
                   "cudaMemcpy residue table f32");
        return d;
    };
    auto upload_i32 = [&](const char* key, size_t expected) -> int* {
        auto it = conv.views.find(key);
        if (it == conv.views.end()) throw std::runtime_error(std::string("Missing residue table: ") + key);
        if (!it->second.is_int32 || it->second.numel != expected) {
            throw std::runtime_error(std::string("Residue table mismatch: ") + key);
        }
        int* d = nullptr;
        check_cuda(cudaMalloc(&d, expected * sizeof(int)), "cudaMalloc residue table i32");
        check_cuda(cudaMemcpy(d, it->second.data, expected * sizeof(int), cudaMemcpyHostToDevice),
                   "cudaMemcpy residue table i32");
        return d;
    };

    pool.tables.defaultFrames = upload_f32("default_frames", 21 * 8 * 4 * 4);
    pool.tables.litPos = upload_f32("lit_pos", 21 * 14 * 3);
    pool.tables.atom14Mask = upload_f32("atom14_mask", 21 * 14);
    pool.tables.atom37Mask = upload_f32("atom37_mask", 21 * 37);
    pool.tables.atom14Group = upload_i32("atom14_group", 21 * 14);
    pool.tables.atom37To14 = upload_i32("atom37_to_14", 21 * 37);
    pool.tables.ready = true;
}

int load_checkpoint(const std::string& name, const CheckpointMeta& meta, const nb::dict& params_dict, bool cache_bf16) {
    auto conv = convert_tensor_dict(params_dict);
    auto& pool = global_pool();
    std::lock_guard<std::mutex> lock(pool.mu);

    auto existing = pool.name_to_id.find(name);
    if (existing != pool.name_to_id.end()) {
        return existing->second;
    }

    auto ckpt = std::make_unique<ResidentCheckpoint>();
    ckpt->name = name;
    ckpt->meta = meta;

    struct PendingBind {
        std::string key;
        g::Param* param;
        const void* src;
        size_t len;
        size_t offset;
    };
    std::vector<PendingBind> pending;
    pending.reserve(4096);
    size_t total_floats = 0;

    auto bind_param = [&](const std::string& key, g::Param& p, size_t expected_len) {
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
        const size_t aligned_off = (total_floats + 3ull) & ~3ull;
        pending.push_back(PendingBind{key, &p, it->second.data, expected_len, aligned_off});
        total_floats = aligned_off + expected_len;
    };

    ckpt->emb.multimer = meta.is_multimer;
    g::af2::forEachParam(ckpt->emb, bind_param);

    if (meta.has_templates) {
        g::af2::forEachParam(ckpt->tmpl, meta.is_multimer, meta.n_tmpl_blocks, meta.tmpl_heads,
                             meta.tmpl_factor, meta.tmpl_att_heads, meta.tmpl_att_dim, bind_param);
        g::af2::forEachParam(ckpt->tmplRows, meta.tmpl_row_features, bind_param);
    }

    ckpt->extraStack.blocks.resize(meta.n_extra_blocks);
    for (int k = 0; k < meta.n_extra_blocks; ++k) {
        g::af2::Block& b = ckpt->extraStack.blocks[k];
        b.extra = true;
        b.Cm = ckpt->emb.Ce;
        b.opmFirst = meta.is_multimer;
        b.dropout = false;
        g::af2::forEachParam(b, [&](const std::string& nm, g::Param& p, size_t len) {
            bind_param("evoformer/extra_msa_stack/" + nm + "@" + std::to_string(k), p, len);
        });
    }

    ckpt->mainStack.blocks.resize(meta.n_main_blocks);
    for (int k = 0; k < meta.n_main_blocks; ++k) {
        g::af2::Block& b = ckpt->mainStack.blocks[k];
        b.extra = false;
        b.Cm = ckpt->emb.C;
        b.opmFirst = meta.is_multimer;
        b.dropout = false;
        g::af2::forEachParam(b, [&](const std::string& nm, g::Param& p, size_t len) {
            bind_param("evoformer/evoformer_iteration/" + nm + "@" + std::to_string(k), p, len);
        });
    }

    ckpt->sm.positionScale = meta.position_scale;
    ckpt->sm.dropRate = 0.0f;
    ckpt->sm.stopRotGradient = false;
    g::af2::forEachParam(ckpt->sm, bind_param);

    ckpt->heads.hasPae = meta.has_pae;
    ckpt->heads.msaClasses = meta.msa_classes;
    g::af2::forEachParam(ckpt->heads, bind_param);

    const size_t total_bytes = std::max<size_t>(1, total_floats) * sizeof(float);
    std::vector<float> host_slab(std::max<size_t>(1, total_floats), 0.0f);
    for (const auto& item : pending) {
        std::memcpy(host_slab.data() + item.offset, item.src, item.len * sizeof(float));
    }
    float* dev_slab = nullptr;
    check_cuda(cudaMalloc(&dev_slab, total_bytes), ("cudaMalloc slab " + name).c_str());
    ckpt->device_allocs.push_back(dev_slab);
    check_cuda(cudaMemcpy(dev_slab, host_slab.data(), total_bytes, cudaMemcpyHostToDevice),
               ("cudaMemcpy slab " + name).c_str());

    for (const auto& item : pending) {
        item.param->name = item.key;
        item.param->n = item.len;
        item.param->w = dev_slab + item.offset;
        item.param->g = nullptr;
    }

    if (cache_bf16) {
        cudaStream_t prev_stream = g::STREAM;
        g::STREAM = 0;
        for (auto& b : ckpt->extraStack.blocks) {
            g::af2::cacheFrozenBf16Block(b, ckpt->device_allocs);
        }
        for (auto& b : ckpt->mainStack.blocks) {
            g::af2::cacheFrozenBf16Block(b, ckpt->device_allocs);
        }
        check_cuda(cudaStreamSynchronize(0), "cudaStreamSynchronize cacheFrozenBf16Block");
        g::STREAM = prev_stream;
    }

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

    pool.ensure_stream_locked();
    cudaStream_t stream = pool.stream;

    g::STREAM = stream;
    g::init();
    if (!g::ARENA.base && g::ARENA.chunks.empty()) {
        g::ARENA.growable();
    }
    g::setStream(stream);
    g::setTf32(false);  // Strict IEEE FP32 (CUBLAS_PEDANTIC_MATH) when use_bf16=false!
    g::setBf16(use_bf16);
    g::ARENA.reset();

    g::Scratch callScope;

    auto upload_f32 = [&](const float* host, size_t n) -> float* {
        float* d = g::ARENA.get(std::max<size_t>(n, 1));
        if (n > 0) check_cuda(cudaMemcpyAsync(d, host, n * sizeof(float), cudaMemcpyHostToDevice, stream), "H2D f32");
        return d;
    };
    auto upload_i32 = [&](const int32_t* host, size_t n) -> int* {
        int* d = reinterpret_cast<int*>(g::ARENA.get(std::max<size_t>(n, 1)));
        if (n > 0) check_cuda(cudaMemcpyAsync(d, host, n * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "H2D i32");
        return d;
    };

    float* d_target_feat = upload_f32(target_feat.data(), static_cast<size_t>(L) * 21);
    float* d_msa_feat = upload_f32(msa_feat.data(), static_cast<size_t>(N) * L * 49);
    int* d_aatype = upload_i32(aatype.data(), L);
    int* d_ri = upload_i32(residue_index.data(), L);
    int* d_asym = upload_i32(asym_id.data(), L);
    int* d_entity = upload_i32(entity_id.data(), L);
    int* d_sym = upload_i32(sym_id.data(), L);
    float* d_seq_mask = upload_f32(seq_mask.data(), L);
    float* d_msa_mask = upload_f32(msa_mask.data(), static_cast<size_t>(N) * L);

    int* d_t_aatype = nullptr;
    float *d_t_pos = nullptr, *d_t_mask = nullptr, *d_t1d_feat = nullptr, *d_t1d_mask = nullptr;
    if (ckpt->meta.has_templates && T > 0) {
        d_t_aatype = upload_i32(template_aatype.data(), static_cast<size_t>(T) * L);
        d_t_pos = upload_f32(template_pos.data(), static_cast<size_t>(T) * L * 111);
        d_t_mask = upload_f32(template_mask.data(), static_cast<size_t>(T) * L * 37);
        d_t1d_feat = upload_f32(template_1d_feat.data(), static_cast<size_t>(T) * L * ckpt->meta.tmpl_row_features);
        d_t1d_mask = upload_f32(template_1d_mask.data(), static_cast<size_t>(T) * L);
    }

    float* pairMask = g::ARENA.get(pairs);
    pairMaskK<<<g::blocks(pairs), 256, 0, stream>>>(d_seq_mask, pairMask, L);

    // Zero extra-MSA (single-sequence AF2 initial guess: no extra MSA sequences)
    int* extraMsa = reinterpret_cast<int*>(g::ARENA.zeros(static_cast<size_t>(E) * L));
    float* extraHasDel = g::ARENA.zeros(static_cast<size_t>(E) * L);
    float* extraDelVal = g::ARENA.zeros(static_cast<size_t>(E) * L);
    float* extraMask = g::ARENA.zeros(static_cast<size_t>(E) * L);

    std::vector<const float*> tmplPairFeats;
    float* tmplRowsAct = nullptr;
    if (ckpt->meta.has_templates && T > 0) {
        tmplPairFeats.reserve(T);
        for (int t = 0; t < T; ++t) {
            float* F = g::ARENA.get(pairs * 88);
            g::af2::tmplPairFeatK<<<g::blocks(pairs), 256, 0, stream>>>(
                d_t_aatype + static_cast<size_t>(t) * L,
                d_t_pos + static_cast<size_t>(t) * L * 111,
                d_t_mask + static_cast<size_t>(t) * L * 37,
                F, L, ckpt->meta.is_multimer, d_asym, mask_template_interchain);
            tmplPairFeats.push_back(F);
        }
        tmplRowsAct = g::ARENA.get(static_cast<size_t>(T) * L * 256);
        g::af2::rowsForward(ckpt->tmplRows, d_t1d_feat, tmplRowsAct, static_cast<size_t>(T) * L);
    }

    // Recycled state: Bennett et al. AF2 Initial Guess injects initial_guess into prev_pos on pass 0!
    float* prevRow = g::ARENA.zeros(static_cast<size_t>(L) * 256);
    float* prevPair = g::ARENA.zeros(pairs * 128);
    float* prevPos = use_initial_guess
                         ? upload_f32(initial_guess.data(), static_cast<size_t>(L) * 111)
                         : g::ARENA.zeros(static_cast<size_t>(L) * 111);

    g::af2::ResidueTables resTables{};
    resTables.defaultFrames = pool.tables.defaultFrames;
    resTables.litPos = pool.tables.litPos;
    resTables.atom14Mask = pool.tables.atom14Mask;
    resTables.atom37Mask = pool.tables.atom37Mask;
    resTables.atom14Group = pool.tables.atom14Group;
    resTables.atom37To14 = pool.tables.atom37To14;
    resTables.aatype = d_aatype;

    g::af2::EmbedInputs embIn{};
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
    embIn.offset = nullptr;

    const int totalPasses = std::max(1, num_recycle + 1);
    const int nEff = N + (ckpt->meta.has_templates ? T : 0);

    std::vector<float> h_atom37(static_cast<size_t>(L) * 111);
    std::vector<float> h_atom37_mask(static_cast<size_t>(L) * 37);
    std::vector<float> h_plddt(static_cast<size_t>(L) * 50);
    std::vector<float> h_pae(pairs * 64, 0.0f);
    std::vector<float> h_dgram(pairs * 64, 0.0f);

    for (int pass = 0; pass < totalPasses; ++pass) {
        g::Scratch passScope;
        const bool isLast = (pass == totalPasses - 1);
        g::setBf16(use_bf16);

        float* msa = g::ARENA.get(static_cast<size_t>(N) * L * 256);
        float* pair = g::ARENA.get(pairs * 128);
        float* extra = g::ARENA.get(static_cast<size_t>(E) * L * 64);

        g::af2::embedForward(ckpt->emb, embIn, msa, pair, extra);

        if (ckpt->meta.has_templates && T > 0) {
            g::af2::templatesForward(ckpt->tmpl, tmplPairFeats, pair, pairMask, L, pair);
        }

        float* extraOut = g::ARENA.get(static_cast<size_t>(E) * L * 64);
        float* pairAfterExtra = g::ARENA.get(pairs * 128);
        ckpt->extraStack.forwardPingPong(extra, pair, extraMask, pairMask, extraOut, pairAfterExtra, E, L);

        const float* mainMsaIn = msa;
        const float* mainMsaMask = d_msa_mask;
        if (ckpt->meta.has_templates && T > 0) {
            float* msaCat = g::ARENA.get(static_cast<size_t>(nEff) * L * 256);
            float* maskCat = g::ARENA.get(static_cast<size_t>(nEff) * L);
            check_cuda(cudaMemcpyAsync(msaCat, msa, static_cast<size_t>(N) * L * 256 * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream), "msaCat");
            check_cuda(cudaMemcpyAsync(msaCat + static_cast<size_t>(N) * L * 256, tmplRowsAct,
                                       static_cast<size_t>(T) * L * 256 * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream), "tmplCat");
            check_cuda(cudaMemcpyAsync(maskCat, d_msa_mask, static_cast<size_t>(N) * L * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream), "maskCat");
            check_cuda(cudaMemcpyAsync(maskCat + static_cast<size_t>(N) * L, d_t1d_mask,
                                       static_cast<size_t>(T) * L * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream), "tmaskCat");
            mainMsaIn = msaCat;
            mainMsaMask = maskCat;
        }

        float* msaOut = g::ARENA.get(static_cast<size_t>(nEff) * L * 256);
        float* pairOut = g::ARENA.get(pairs * 128);
        ckpt->mainStack.forwardPingPong(mainMsaIn, pairAfterExtra, mainMsaMask, pairMask, msaOut, pairOut, nEff, L);

        float* single = g::ARENA.get(static_cast<size_t>(L) * 384);
        ckpt->heads.single.forward(msaOut, single, L);

        // Structure Module & confidence heads always run in strict FP32
        g::setBf16(false);

        g::af2::SmRun sr{};
        g::af2::smForward(ckpt->sm, sr, single, pairOut, d_seq_mask, resTables, L);

        if (!isLast) {
            check_cuda(cudaMemcpyAsync(prevRow, msaOut, static_cast<size_t>(L) * 256 * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream), "prevRow");
            check_cuda(cudaMemcpyAsync(prevPair, pairOut, pairs * 128 * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream), "prevPair");
            check_cuda(cudaMemcpyAsync(prevPos, sr.pos37, static_cast<size_t>(L) * 111 * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream), "prevPos");
        } else {
            g::af2::HeadOut ho{};
            g::af2::headsForward(ckpt->heads, msaOut, pairOut, sr.acts[ckpt->sm.iterations], L, N, ho);

            float* d_out_mask = g::ARENA.get(static_cast<size_t>(L) * 37);
            atom37MaskK<<<g::blocks(static_cast<size_t>(L) * 37), 256, 0, stream>>>(
                d_aatype, d_seq_mask, pool.tables.atom37Mask, d_out_mask, L);

            check_cuda(cudaMemcpyAsync(h_atom37.data(), sr.pos37, h_atom37.size() * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream), "D2H atom37");
            check_cuda(cudaMemcpyAsync(h_atom37_mask.data(), d_out_mask, h_atom37_mask.size() * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream), "D2H mask");
            check_cuda(cudaMemcpyAsync(h_plddt.data(), ho.plddt, h_plddt.size() * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream), "D2H plddt");
            if (ho.pae) {
                check_cuda(cudaMemcpyAsync(h_pae.data(), ho.pae, h_pae.size() * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream), "D2H pae");
            }
            if (ho.distogram) {
                check_cuda(cudaMemcpyAsync(h_dgram.data(), ho.distogram, h_dgram.size() * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream), "D2H dgram");
            }
        }
    }

    check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    check_cuda(cudaGetLastError(), "CUDA kernel error in af2ig forward");

    nb::dict out;
    out["atom37"] = make_owned_ndarray<float>(std::move(h_atom37), {static_cast<size_t>(L), 37, 3});
    out["atom37_mask"] = make_owned_ndarray<float>(std::move(h_atom37_mask), {static_cast<size_t>(L), 37});
    out["plddt_logits"] = make_owned_ndarray<float>(std::move(h_plddt), {static_cast<size_t>(L), 50});
    out["pae_logits"] = make_owned_ndarray<float>(std::move(h_pae), {static_cast<size_t>(L), static_cast<size_t>(L), 64});
    out["distogram_logits"] = make_owned_ndarray<float>(std::move(h_dgram), {static_cast<size_t>(L), static_cast<size_t>(L), 64});
    return out;
}

} // namespace

NB_MODULE(_core_af2ig, m) {
    m.doc() = "Native CUDA AlphaFold 2 Initial Guess engine (zero JAX dependency, FP32 --exact & BF16 --fast)";

    nb::class_<CheckpointMeta>(m, "CheckpointMeta")
        .def(nb::init<>())
        .def_rw("is_multimer", &CheckpointMeta::is_multimer)
        .def_rw("has_templates", &CheckpointMeta::has_templates)
        .def_rw("has_pae", &CheckpointMeta::has_pae)
        .def_rw("n_extra_blocks", &CheckpointMeta::n_extra_blocks)
        .def_rw("n_main_blocks", &CheckpointMeta::n_main_blocks)
        .def_rw("n_tmpl_blocks", &CheckpointMeta::n_tmpl_blocks)
        .def_rw("tmpl_heads", &CheckpointMeta::tmpl_heads)
        .def_rw("tmpl_factor", &CheckpointMeta::tmpl_factor)
        .def_rw("tmpl_att_heads", &CheckpointMeta::tmpl_att_heads)
        .def_rw("tmpl_att_dim", &CheckpointMeta::tmpl_att_dim)
        .def_rw("tmpl_row_features", &CheckpointMeta::tmpl_row_features)
        .def_rw("msa_classes", &CheckpointMeta::msa_classes)
        .def_rw("position_scale", &CheckpointMeta::position_scale);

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
        size_t before = g::ARENA.held();
        g::ARENA.unmapPhysical();
        size_t after = g::ARENA.held();
        return before > after ? (before - after) : 0;
    });
    m.def("cuda_mem_info", []() {
        size_t fr = 0, tot = 0;
        cudaMemGetInfo(&fr, &tot);
        return nb::make_tuple(fr, tot);
    });
    m.def("unload_all", []() {
        auto& pool = global_pool();
        std::lock_guard<std::mutex> lock(pool.mu);
        g::ARENA.unmapPhysical();
        pool.checkpoints.clear();
        pool.name_to_id.clear();
        pool.tables.release();
    });
}
