#include "mosaic_engine.hpp"
#include "mosaic_losses.cuh"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// LocalFold / colabfold-cuda AF3-lineage inference & differentiable training headers
#include "trunk.cuh"
#include "af3_weights.h"
#include "featurise.h"
#include "tables.h"
#include "af3embed.cuh"
#include "af3tmpl.cuh"
#include "af3conf.cuh"

#ifdef VPROT_MOSAIC_WITH_XLA_FFI
#include "xla/ffi/api/ffi.h"
#endif

namespace g = grad;

namespace vprot {
namespace mosaic {

namespace {

constexpr const char* kTokens20 = "ARNDCQEGHILKMFPSTWYV";

// Continuous PSSM target_feat for Boltz-2 (atomOnly == true):
//   out[tok, c] = atom[tok, c] + token_terms
// For tok < Lb: uses continuous x_binder[tok, 0..19] for resType and (1/S)*x_binder for msaProfile.
// For tok >= Lb: exact match to grad::af3::atomSumK.
__global__ void soft_atom_sum_k(const float* __restrict__ atom_feat,
                                float* __restrict__ out_tf,
                                const float* __restrict__ x_binder,  // [Lb, 20]
                                const int* __restrict__ aatype,      // [L]
                                const float* __restrict__ profile,   // [L, 31]
                                const float* __restrict__ del_mean,  // [L]
                                g::af3::TokenFlags fl,
                                const float* __restrict__ w_res,     // [31, P]
                                const float* __restrict__ w_prof,    // [32, P]
                                const float* __restrict__ w_mol,     // [4, P]
                                const float* __restrict__ w_method,  // [M, P]
                                const float* __restrict__ w_mod,     // [2, P]
                                const float* __restrict__ dn_res,    // optional [P]
                                const float* __restrict__ dn_prof,   // optional [P]
                                int L,
                                int Lb,
                                int S,
                                int P) {
  const size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= static_cast<size_t>(L) * P) return;
  const int tok = static_cast<int>(t / P);
  const int c = static_cast<int>(t % P);

  float v = atom_feat[t];
  if (tok < Lb) {
    const float inv_s = 1.0f / static_cast<float>(S > 0 ? S : 1);
    const float* xrow = x_binder + static_cast<size_t>(tok) * kNumAA;
    for (int k = 0; k < kNumAA; ++k) {
      const float p = xrow[k];
      v += p * (w_res[static_cast<size_t>(k) * P + c] + inv_s * w_prof[static_cast<size_t>(k) * P + c]);
    }
    if (S > 1) {
      const float gap_frac = static_cast<float>(S - 1) * inv_s;
      v += gap_frac * w_prof[static_cast<size_t>(lf::MSA_GAP) * P + c];
    }
    v += del_mean[tok] * w_prof[static_cast<size_t>(31) * P + c];
    v += w_mol[0 * P + c] + w_method[static_cast<size_t>(fl.method) * P + c] + w_mod[0 * P + c];
  } else {
    const int a = aatype[tok];
    if (a >= 0 && a < 31) v += w_res[static_cast<size_t>(a) * P + c];
    for (int k = 0; k < 31; ++k) {
      v += profile[static_cast<size_t>(tok) * 31 + k] * w_prof[static_cast<size_t>(k) * P + c];
    }
    v += del_mean[tok] * w_prof[static_cast<size_t>(31) * P + c];
    const bool dna = fl.isDna && fl.isDna[tok];
    if (dn_res && dna) {
      v += (a == 30 ? dn_res[c] : 0.0f) + profile[static_cast<size_t>(tok) * 31 + 30] * dn_prof[c];
    }
    const int mol = (fl.isLigand && fl.isLigand[tok]) ? 3
                  : (fl.isRna && fl.isRna[tok]) ? 2
                  : (dna ? 1 : 0);
    const int mod = (fl.isModified && fl.isModified[tok]) ? 1 : 0;
    v += w_mol[static_cast<size_t>(mol) * P + c] +
         w_method[static_cast<size_t>(fl.method) * P + c] +
         w_mod[static_cast<size_t>(mod) * P + c];
  }
  out_tf[t] = v;
}

// Continuous PSSM target_feat for non-atomOnly AF3-lineage (openbind0, protenix2, af3):
//   out[tok, 0..30 | 31..61 | 62 | 63..63+P-1]
__global__ void soft_target_feat_cat_k(const float* __restrict__ atom_feat,
                                       float* __restrict__ out_tf,
                                       const float* __restrict__ x_binder,
                                       const int* __restrict__ aatype,
                                       const float* __restrict__ profile,
                                       const float* __restrict__ del_mean,
                                       int L,
                                       int Lb,
                                       int S,
                                       int P) {
  const int W = 63 + P;
  const size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= static_cast<size_t>(L) * W) return;
  const int tok = static_cast<int>(t / W);
  const int c = static_cast<int>(t % W);

  if (tok < Lb) {
    const float inv_s = 1.0f / static_cast<float>(S > 0 ? S : 1);
    if (c < 31) {
      out_tf[t] = (c < kNumAA) ? x_binder[static_cast<size_t>(tok) * kNumAA + c] : 0.0f;
    } else if (c < 62) {
      const int k = c - 31;
      if (k < kNumAA) out_tf[t] = x_binder[static_cast<size_t>(tok) * kNumAA + k] * inv_s;
      else if (k == lf::MSA_GAP && S > 1) out_tf[t] = static_cast<float>(S - 1) * inv_s;
      else out_tf[t] = 0.0f;
    } else if (c == 62) {
      out_tf[t] = del_mean[tok];
    } else {
      out_tf[t] = atom_feat[static_cast<size_t>(tok) * P + (c - 63)];
    }
  } else {
    if (c < 31) out_tf[t] = (aatype[tok] == c) ? 1.0f : 0.0f;
    else if (c < 62) out_tf[t] = profile[static_cast<size_t>(tok) * 31 + (c - 31)];
    else if (c == 62) out_tf[t] = del_mean[tok];
    else out_tf[t] = atom_feat[static_cast<size_t>(tok) * P + (c - 63)];
  }
}

// Adjust MSA row 0 for binder tokens tok < Lb from discrete W_msa[code] to continuous sum_k x[tok, k] * W_msa[k].
__global__ void soft_msa_row0_patch_k(float* __restrict__ msa,          // [S, L, Cm]
                                      const float* __restrict__ x_binder,
                                      const int* __restrict__ msa_rows,  // [S, L]
                                      const float* __restrict__ w_msa,   // [msaWidth, Cm]
                                      int Lb,
                                      int Cm) {
  const size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= static_cast<size_t>(Lb) * Cm) return;
  const int tok = static_cast<int>(t / Cm);
  const int c = static_cast<int>(t % Cm);
  const int code = msa_rows[tok];
  float old_v = (code >= 0 && code < 32) ? w_msa[static_cast<size_t>(code) * Cm + c] : 0.0f;
  float new_v = 0.0f;
  const float* xrow = x_binder + static_cast<size_t>(tok) * kNumAA;
  for (int k = 0; k < kNumAA; ++k) {
    new_v += xrow[k] * w_msa[static_cast<size_t>(k) * Cm + c];
  }
  msa[t] += (new_v - old_v);
}

// Exact backward from dtf [L, F] and dmsa[0] [L, Cm] into dx_binder [Lb, 20].
__global__ void soft_input_bwd_k(const float* __restrict__ dtf,      // [L, F]
                                 const float* __restrict__ dmsa0,    // [L, Cm] (row 0 of dmsa)
                                 const float* __restrict__ w_res,    // [31, P] (atomOnly)
                                 const float* __restrict__ w_prof,   // [32, P] (atomOnly)
                                 const float* __restrict__ w_msa,    // [msaWidth, Cm]
                                 float* __restrict__ dx_binder,      // [Lb, 20]
                                 int Lb,
                                 int F,
                                 int Cm,
                                 int S,
                                 bool atom_only) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= Lb * kNumAA) return;
  const int tok = idx / kNumAA;
  const int k = idx % kNumAA;
  const double inv_s = 1.0 / static_cast<double>(S > 0 ? S : 1);

  double acc = 0.0;
  if (dtf) {
    if (atom_only) {
      const float* dt = dtf + static_cast<size_t>(tok) * F;
      const float* wr = w_res + static_cast<size_t>(k) * F;
      const float* wp = w_prof + static_cast<size_t>(k) * F;
      for (int c = 0; c < F; ++c) {
        acc += static_cast<double>(dt[c]) * (static_cast<double>(wr[c]) + inv_s * static_cast<double>(wp[c]));
      }
    } else {
      const float* dt = dtf + static_cast<size_t>(tok) * F;
      acc += static_cast<double>(dt[k]) + inv_s * static_cast<double>(dt[31 + k]);
    }
  }
  if (dmsa0 && w_msa) {
    const float* dm = dmsa0 + static_cast<size_t>(tok) * Cm;
    const float* wm = w_msa + static_cast<size_t>(k) * Cm;
    for (int c = 0; c < Cm; ++c) {
      acc += static_cast<double>(dm[c]) * static_cast<double>(wm[c]);
    }
  }
  dx_binder[idx] = static_cast<float>(acc);
}

// Derive approximate pseudo-beta coordinates (ideal extended chain + interface offset) for confidence head
// when no explicit diffusion rollout is run (purely for distance-bin conditioning, which is detached).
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

template <typename T>
T* dev_alloc_copy(const std::vector<T>& h) {
  T* d = nullptr;
  const size_t n = std::max<size_t>(h.size(), 1);
  GK(cudaMalloc(&d, n * sizeof(T)));
  if (!h.empty()) {
    GK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
  } else {
    GK(cudaMemset(d, 0, sizeof(T)));
  }
  return d;
}

struct ComplexState {
  int Lb = 0;
  int Lt = 0;
  int L = 0;
  int S = 1;
  int dense = 24;
  std::string target_seq;
  std::vector<int> epitope;

  // Device buffers owned by ComplexState
  std::vector<void*> allocs;

  int* d_aatype = nullptr;
  float* d_profile = nullptr;
  float* d_del_mean = nullptr;
  int* d_ri = nullptr;
  int* d_ti = nullptr;
  int* d_asym = nullptr;
  int* d_ent = nullptr;
  int* d_sym = nullptr;
  float* d_seq_mask = nullptr;
  float* d_pair_mask = nullptr;
  int* d_msa_rows = nullptr;
  float* d_msa_del = nullptr;
  float* d_msa_mask = nullptr;
  int* d_is_dna = nullptr;
  int* d_is_rna = nullptr;
  int* d_is_ligand = nullptr;
  int* d_is_mod = nullptr;
  float* d_bonds = nullptr;
  float* d_orders = nullptr;
  int* d_pb_slot = nullptr;
  int* d_epitope = nullptr;
  float* d_beta_coords = nullptr;

  // Precomputed static AtomEncoder output [L, P] (constant wrt sequence PSSM!)
  float* d_atom_feat = nullptr;

  // Working buffers for forward/backward & tape (fixed per complex shape)
  float* d_x_binder = nullptr;    // [Lb, 20]
  float* d_grad_x = nullptr;      // [Lb, 20]
  float* d_loss_scratch = nullptr;// [6 * Lb]
  float* d_tf = nullptr;          // [L, F]
  float* d_z_emb = nullptr;       // [L, L, Cz]
  float* d_prev_pair = nullptr;   // [L, L, Cz]
  float* d_prev_single = nullptr; // [L, Cs]
  float* d_logits = nullptr;      // [L, L, bins]
  float* d_z_in = nullptr;        // [L, L, Cz] (if doubleAdd)
  std::vector<float*> d_pairs;    // [nMsa + nPf + 1] each [L, L, Cz]
  std::vector<float*> d_msas;     // [nMsa + 1] each [S, L, Cm]
  std::vector<float*> d_singles;  // [nPf + 1] each [L, Cs]

  // Saved embed state for XLA FFI split forward -> backward tape
  bool tape_valid = false;
  uint64_t tape_id = 0;
  g::af3::EmbedSave em_save{};
  g::Arena::Mark tape_arena_mark{};

  template <typename T>
  T* own(size_t n) {
    T* p = nullptr;
    GK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
    allocs.push_back(p);
    return p;
  }

  template <typename T>
  T* own_copy(const std::vector<T>& h) {
    T* p = own<T>(h.size());
    if (!h.empty()) {
      GK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    } else {
      GK(cudaMemset(p, 0, sizeof(T)));
    }
    return p;
  }

  void clear() {
    for (void* p : allocs) {
      if (p) cudaFree(p);
    }
    allocs.clear();
    d_pairs.clear();
    d_msas.clear();
    d_singles.clear();
    Lb = Lt = L = 0;
    S = 1;
    tape_valid = false;
    tape_id = 0;
    target_seq.clear();
    epitope.clear();
  }

  ~ComplexState() { clear(); }
};

}  // namespace

std::vector<int> parse_epitope_spec(const std::string& spec, int target_len) {
  std::set<int> idx;
  std::stringstream ss(spec);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    // trim whitespace
    size_t a = tok.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) continue;
    size_t b = tok.find_last_not_of(" \t\r\n");
    tok = tok.substr(a, b - a + 1);
    size_t dash = tok.find('-');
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

struct MosaicEngine::Impl {
  std::mutex mu;
  ModelInfo info{};
  bool fast_bf16 = true;
  bool deterministic = false;

  // Frozen weight slab (no weight-gradient buffers!)
  g::Arena param_slab;
  g::Params params;

  // AF3-lineage modules (Boltz-2, OpenFold3/openbind0, Protenix-2, AF3)
  g::af3::TargetFeat tfm;
  g::af3::TrunkEmbedder te;
  g::af3::DistogramHead dh;
  g::af3::ConfidenceHead ch;
  g::af3::Dialect dl{};
  bool double_add = false;
  bool paired_query_always = false;
  bool paired_query_aligned = false;
  bool has_confidence = false;
  float* dn_msa_copy = nullptr;
  std::vector<g::af3::MsaBlock> msa_blocks;
  std::vector<g::af3::Pairformer> pf_blocks;

  ComplexState cx;
  std::atomic<uint64_t> next_tape_id{1};

  static void ensure_cuda_init() {
    static std::once_flag once;
    std::call_once(once, [] {
      if (!H) {
        CB(cublasCreate(&H));
        CB(cublasSetStream(H, STREAM));
        CB(cublasSetMathMode(H, CUBLAS_PEDANTIC_MATH));
      }
      g::STREAM = STREAM;
      g::init();
      g::ARENA.growable();
    });
  }

  ~Impl() {
    if (dn_msa_copy) {
      cudaFree(dn_msa_copy);
      dn_msa_copy = nullptr;
    }
    cx.clear();
    if (param_slab.base || !param_slab.chunks.empty()) {
      param_slab.unmapPhysical();
    }
  }

  void unload_M_gpu() {
    WF.clear();
    WLEN.clear();
    for (auto& sg : M.segs) {
      if (sg.bundle && sg.device) {
        CK(lfFree(sg.device));
        sg.device = nullptr;
      }
    }
  }

  void load_bundle_locked(const std::string& bundle_dir, const std::string& family) {
    ensure_cuda_init();
    if (info.loaded && info.bundle_dir == bundle_dir && info.family == family) {
      return;
    }

    // Clear previous state if reloading
    cx.clear();
    msa_blocks.clear();
    pf_blocks.clear();
    params.all.clear();
    param_slab.unmapPhysical();
    if (dn_msa_copy) {
      cudaFree(dn_msa_copy);
      dn_msa_copy = nullptr;
    }

    // Reset M if previously loaded
    for (int k = 0; k < static_cast<int>(M.segs.size()); ++k) M.unload(k);
    M.segs.clear();
    M.index.clear();

    M.loadBundle(bundle_dir, "", [&](const std::map<std::string, std::vector<long long>>& shapes) {
      lf::weights::Shapes S;
      S.shape = shapes;
      return lf::weights::af3WeightLines(family, S);
    });

    for (const char* f : {"trunk.dialect.chaiTokenEmbedding", "trunk.dialect.structuralTokens",
                          "trunk.dialect.chaiAtomStack", "trunk.dialect.recycleFromInit"}) {
      if (M.flag(f)) {
        throw std::runtime_error(std::string("Unsupported dialect flag in vprot-mosaic: ") + f);
      }
    }

    if (!param_slab.base) {
      param_slab.growable();
    }

    auto has = [&](const std::string& k) { return M.has(k); };
    // Allocate EVERY parameter as FROZEN (p.g = nullptr) so backward skips all weight-grad GEMMs!
    auto load_frozen = [&](const std::string& nm, g::Param& p, size_t len) {
      p.name = nm;
      p.n = len;
      p.w = param_slab.get(len);
      p.g = nullptr;
      params.add(p);
      if (M.at(nm).length != len) {
        throw std::runtime_error(nm + ": length mismatch in bundle (" +
                                 std::to_string(M.at(nm).length) + " vs " + std::to_string(len) + ")");
      }
      GK(cudaMemcpy(p.w, W(nm), len * sizeof(float), cudaMemcpyDeviceToDevice));
    };

    // 1. TargetFeat (AtomEncoder + Boltz-2 AtomSum)
    tfm = g::af3::TargetFeat{};
    {
      const std::string E = "targetFeat.encoder";
      g::af3::DiffEncoder& e = tfm.enc;
      e.C = static_cast<int>(M.meta(E + ".channels"));
      e.Cp = static_cast<int>(M.meta(E + ".pairChannels"));
      e.H = static_cast<int>(M.meta(E + ".heads"));
      e.D = static_cast<int>(M.meta(E + ".dimension"));
      e.perToken = static_cast<int>(M.meta(E + ".perTokenChannels"));
      e.Cst = has(E + ".embedTrunkSingleCond") ? static_cast<int>(M.at(E + ".embedTrunkSingleCond").length / e.C) : 0;
      e.Cz = has(E + ".embedTrunkPairCond") ? static_cast<int>(M.at(E + ".embedTrunkPairCond").length / e.Cp) : 0;
      e.rawCharge = M.flag("trunk.dialect.rawRefCharge");
      e.preTrunkQuery = M.flag("trunk.dialect.preTrunkQuery");
      e.keysUidFromQueries = M.flag("trunk.dialect.keysUidFromQueriesLayout");
      e.maskPaddedKeys = M.flag("trunk.dialect.maskPaddedKeys");
      int nb = 0;
      while (M.has(E + ".blocks." + std::to_string(nb) + ".qProjection")) ++nb;
      g::af3::forEachParam(e, E, "targetFeat.reference", nb,
                           M.flag(E + ".pairNormPerBlock"),
                           M.has(E + ".blocks.0.ffwAToB"),
                           M.has(E + ".blocks.0.queryLayerNormScale"),
                           !M.has(E + ".blocks.0.Transition2"),
                           has, load_frozen);
      const std::string B0 = E + ".blocks.0";
      for (auto& b : e.stack.blocks) {
        b.keyMasked = M.flag(B0 + ".keyMaskedAtomAttention");
        b.chained = M.flag(B0 + ".chainedAtomLayerNorm");
        b.noResidual = M.flag(B0 + ".diffusionNoResidual");
        b.maskActPerBlock = M.flag(B0 + ".maskAtomActPerBlock");
      }
      tfm.atomOnly = M.flag("trunk.dialect.targetFeatAtomOnly");
      if (tfm.atomOnly) {
        const std::string S = E + ".targetFeatSum.";
        g::af3::forEachParam(tfm.sum, e.perToken,
                             static_cast<int>(M.at(S + "method").length / e.perToken),
                             has(S + "dnResType"), load_frozen);
      }
    }

    // 2. TrunkEmbedder & DistogramHead
    const std::string TE = "trunk.embedder.";
    te = g::af3::TrunkEmbedder{};
    te.C = static_cast<int>(M.meta(TE + "pairChannels"));
    te.Cs = static_cast<int>(M.meta(TE + "singleChannels"));
    te.Cm = static_cast<int>(M.meta(TE + "msaChannels"));
    te.F = static_cast<int>(M.meta(TE + "targetFeatWidth"));
    te.fromSingle = M.flag("trunk.dialect.pairInitFromSingle");
    te.msaWidth = static_cast<int>(M.at(TE + "msaActivations").length / te.Cm);
    paired_query_always = M.flag("trunk.dialect.msaPairedQueryRow");
    paired_query_aligned = M.flag("trunk.dialect.msaPairedQueryRowAligned");
    g::af3::forEachParam(te, has, load_frozen);
    if (has(TE + "boltz2DnMsa")) {
      GK(cudaMalloc(&dn_msa_copy, te.Cm * sizeof(float)));
      GK(cudaMemcpy(dn_msa_copy, W(TE + "boltz2DnMsa"), te.Cm * sizeof(float), cudaMemcpyDeviceToDevice));
      te.dnMsa = dn_msa_copy;
    }

    dh = g::af3::DistogramHead{};
    dh.C = te.C;
    dh.bins = static_cast<int>(M.meta("trunk.distogram.bins"));
    dh.scale = M.flag("trunk.dialect.mlpDistogram") ? 0.5f : 1.0f;
    if (M.has("trunk.distogram.hidden")) {
      dh.Hd = static_cast<int>(M.at("trunk.distogram.hiddenBias").length);
    }
    g::af3::forEachParam(dh, has, load_frozen);

    // 3. MSA Blocks
    dl = g::af3::Dialect{M.flag("trunk.dialect.swapTransposedBias"),
                         M.flag("trunk.dialect.triangleMulDivideByLength")};
    double_add = M.flag("trunk.dialect.msaDoubleAddPair");
    int n_msa = 0;
    while (M.has("trunk.msaBlocks." + std::to_string(n_msa) + ".pairChannels")) ++n_msa;
    msa_blocks.resize(n_msa);
    for (int k = 0; k < n_msa; ++k) {
      const std::string pre = "trunk.msaBlocks." + std::to_string(k);
      g::af3::MsaBlock& b = msa_blocks[k];
      b.updateFirst = M.flag("trunk.dialect.msaUpdateBeforeOuterProduct");
      b.chai = M.flag("trunk.dialect.groupedOuterProduct");
      g::af3::forEachParam(b, pre,
                           static_cast<int>(M.meta(pre + ".pairChannels")),
                           static_cast<int>(M.meta(pre + ".msaChannels")),
                           static_cast<int>(M.meta(pre + ".pairAttention1.heads")),
                           static_cast<int>(M.meta(pre + ".pairAttention1.dimension")),
                           static_cast<int>(M.meta(pre + ".msaAttention1.heads")),
                           static_cast<int>(M.meta(pre + ".msaAttention1.dimension")),
                           static_cast<int>(M.meta(pre + ".outerProductMean.outerChannels")),
                           1,
                           M.has(pre + ".outerProductMean.leftProjectionBias"),
                           M.has(pre + ".pairAttention1.gatingQueryBias"),
                           load_frozen);
      b.opm.biasAfterNorm = M.flag("trunk.dialect.opmBiasAfterNorm");
      b.att.chaiMask = M.flag("trunk.dialect.chaiMsaFeatures");
    }

    // 4. Pairformer Blocks
    int n_pf = 0;
    while (M.has("trunk.pairformerBlocks." + std::to_string(n_pf) + ".singleChannels")) ++n_pf;
    pf_blocks.resize(n_pf);
    for (int k = 0; k < n_pf; ++k) {
      const std::string pre = "trunk.pairformerBlocks." + std::to_string(k);
      const int Cz = static_cast<int>(M.meta(pre + ".pairChannels"));
      const int Cs = static_cast<int>(M.meta(pre + ".singleChannels"));
      const bool grid = M.has(pre + ".pairAttention1.heads");
      g::af3::forEachParam(
          pf_blocks[k], pre, Cz, Cs,
          grid ? static_cast<int>(M.meta(pre + ".pairAttention1.heads")) : 0,
          grid ? static_cast<int>(M.meta(pre + ".pairAttention1.dimension")) : 0,
          static_cast<int>(M.meta(pre + ".singleAttention.heads")),
          static_cast<int>(M.meta(pre + ".singleAttention.dimension")),
          static_cast<int>(M.at(pre + ".pairTransition.transition1").length / (2 * static_cast<size_t>(Cz) * Cz)),
          static_cast<int>(M.at(pre + ".singleTransition.transition1").length / (2 * static_cast<size_t>(Cs) * Cs)),
          grid && M.has(pre + ".pairAttention1.gatingQueryBias"),
          true, load_frozen, grid, M.flag("trunk.dialect.parallelPairformer"));
    }

    // 5. Optional ConfidenceHead (for PLDDT / PAE / IPTM losses)
    has_confidence = M.has("confidence.pairChannels") && M.has("confidence.blocks.0.singleChannels");
    int n_conf = 0;
    if (has_confidence) {
      const std::string P = "confidence";
      ch = g::af3::ConfidenceHead{};
      ch.C = static_cast<int>(M.meta(P + ".pairChannels"));
      ch.Cs = static_cast<int>(M.meta(P + ".singleChannels"));
      ch.F = static_cast<int>(M.meta(P + ".targetFeatWidth"));
      ch.reembed = M.flag("trunk.dialect.reembedConfidencePair");
      ch.globalNorm = M.flag("trunk.dialect.confidenceGlobalNorm");
      ch.binMode = M.flag("trunk.dialect.confidenceCaDgram") ? g::af3::BIN_CA : g::af3::BIN_AF3;
      ch.bins = ch.reembed ? 64 : static_cast<int>(M.at(P + ".distogramFeatProject").length / ch.C);
      ch.dense = lf::DENSE;
      ch.preSym = M.flag("trunk.dialect.preSymmetrisedPde");
      ch.d = dl;
      while (M.has(P + ".blocks." + std::to_string(n_conf) + ".singleChannels")) ++n_conf;
      const std::string B0 = P + ".blocks.0";
      const bool has_grid = M.has(B0 + ".pairAttention1.heads");
      g::af3::forEachParam(
          ch, n_conf,
          has_grid ? static_cast<int>(M.meta(B0 + ".pairAttention1.heads")) : 0,
          has_grid ? static_cast<int>(M.meta(B0 + ".pairAttention1.dimension")) : 0,
          static_cast<int>(M.meta(B0 + ".singleAttention.heads")),
          static_cast<int>(M.meta(B0 + ".singleAttention.dimension")),
          static_cast<int>(M.at(B0 + ".pairTransition.transition1").length / (2 * static_cast<size_t>(ch.C) * ch.C)),
          static_cast<int>(M.at(B0 + ".singleTransition.transition1").length / (2 * static_cast<size_t>(ch.Cs) * ch.Cs)),
          M.has(B0 + ".pairAttention1.gatingQueryBias"),
          has_grid, M.flag("trunk.dialect.parallelPairformer"),
          has, load_frozen);
    }

    // Chunk pair transitions to keep VMM peak lean
    const size_t chunk_elems = 64000000ULL;
    for (auto& b : pf_blocks) b.pairTrans.chunkElems = chunk_elems;
    for (auto& b : msa_blocks) {
      b.pairHalf.pairTrans.chunkElems = chunk_elems;
      b.trans.chunkElems = chunk_elems;
    }
    if (has_confidence) {
      for (auto& b : ch.blocks) b.pairTrans.chunkElems = chunk_elems;
    }

    GK(cudaDeviceSynchronize());
    // Release M's duplicate GPU weight copy (all weights now live in frozen param_slab!)
    unload_M_gpu();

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
    info.total_params = params.count();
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
    cx.S = 1;  // Single-sequence query row (canonical Boltz-2 binder design without external MSA)

    // Upload token-level static tensors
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

    // Query-row MSA (S = 1)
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
    cx.d_bonds = b.bondMatrix.empty() ? nullptr : cx.own_copy(b.bondMatrix);
    cx.d_orders = b.bondOrderMatrix.empty() ? nullptr : cx.own_copy(b.bondOrderMatrix);

    std::vector<int> pb_slot(n, 0);
    for (int t = 0; t < n; ++t) {
      if (b.tokenAtomsToPseudoBeta.mask[t] > 0.0f) {
        pb_slot[t] = b.tokenAtomsToPseudoBeta.indices[t] - t * b.dense;
      }
    }
    cx.d_pb_slot = cx.own_copy(pb_slot);
    cx.d_epitope = cx.own_copy(cx.epitope);
    cx.d_beta_coords = cx.own_copy(make_default_beta_coords(n, cx.Lb));

    // Precompute static AtomEncoder output [L, perToken] ONCE (constant across all optimization steps!)
    {
      g::af3::AtomBatch ab{};
      ab.tokens = b.tokens;
      ab.dense = b.dense;
      ab.subsets = b.subsets;
      ab.Q = lf::QUERIES;
      ab.K = b.keys;

      std::vector<void*> tmp_allocs;
      auto tmp_i = [&](const std::vector<int>& v) {
        int* d = dev_alloc_copy(v);
        tmp_allocs.push_back(d);
        return d;
      };
      auto tmp_f = [&](const std::vector<float>& v) {
        float* d = dev_alloc_copy(v);
        tmp_allocs.push_back(d);
        return d;
      };
      auto make_g = [&](const lf::Gather& src) {
        return g::af3::Gather{tmp_i(src.indices), tmp_f(src.mask), src.count};
      };

      ab.t2q = make_g(b.tokenAtomsToQueries);
      ab.q2k = make_g(b.queriesToKeys);
      ab.q2t = make_g(b.queriesToTokenAtoms);
      ab.tq = make_g(b.tokensToQueries);
      ab.tk = make_g(b.tokensToKeys);
      ab.refPos = tmp_f(b.refPos);
      ab.refMask = tmp_f(b.refMask);
      ab.refCharge = tmp_f(b.refCharge);
      ab.atomMask = tmp_f(b.predDenseAtomMask);
      std::vector<float> uid_f(b.refSpaceUid.begin(), b.refSpaceUid.end());
      ab.uid = tmp_f(uid_f);
      ab.refElement = tmp_i(b.refElement);
      ab.nameChars = tmp_i(b.refAtomNameChars);

      const int P = tfm.enc.perToken;
      cx.d_atom_feat = cx.own<float>(static_cast<size_t>(n) * P);

      // Run AtomEncoder in FP32 once (cost < 2 ms, zero drift!)
      const bool prev_bf = g::BF16;
      g::BF16 = false;
      g::ARENA.reset();
      g::af3::encForward(tfm.enc, ab, nullptr, nullptr, nullptr, nullptr, cx.d_atom_feat);
      GK(cudaStreamSynchronize(g::STREAM));
      g::BF16 = prev_bf;

      for (void* p : tmp_allocs) cudaFree(p);
    }

    // Allocate fixed per-complex activation checkpoints (for block-wise rematerialization)
    const int n_msa = static_cast<int>(msa_blocks.size());
    const int n_pf = static_cast<int>(pf_blocks.size());
    const int Cz = te.C, Cs = te.Cs, Cm = te.Cm;

    cx.d_x_binder = cx.own<float>(static_cast<size_t>(cx.Lb) * kNumAA);
    cx.d_grad_x = cx.own<float>(static_cast<size_t>(cx.Lb) * kNumAA);
    cx.d_loss_scratch = cx.own<float>(static_cast<size_t>(cx.Lb) * 6);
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

  g::af3::EmbedBatch make_embed_batch() const {
    g::af3::EmbedBatch eb{
        cx.d_ri, cx.d_ti, cx.d_asym, cx.d_ent, cx.d_sym,
        cx.d_bonds, cx.d_orders,
        cx.d_msa_rows, cx.d_msa_del,
        cx.L, cx.S};
    eb.isDna = cx.d_is_dna;
    return eb;
  }

  // Forward pass of trunk (recycles + 1 passes, keeping last pass block inputs in cx.d_pairs/msas/singles
  // and last pass embed saves in cx.em_save inside g::ARENA).
  void run_trunk_forward_locked(const float* d_x_binder_in,
                                int recycles,
                                bool use_bf16,
                                bool det,
                                cudaStream_t stream) {
    g::setStream(stream);
    g::setDeterministic(det);
    const int n = cx.L;
    const size_t nn = static_cast<size_t>(n) * n;
    const int Cz = te.C, Cs = te.Cs, Cm = te.Cm;
    const int n_msa = static_cast<int>(msa_blocks.size());
    const int n_pf = static_cast<int>(pf_blocks.size());

    te.pairedQuery = paired_query_always || (paired_query_aligned && cx.S > 1);
    tfm.flags = g::af3::TokenFlags{cx.d_is_dna, cx.d_is_rna, cx.d_is_ligand, cx.d_is_mod, 1};
    auto eb = make_embed_batch();

    GK(cudaMemsetAsync(cx.d_prev_pair, 0, nn * Cz * sizeof(float), stream));
    GK(cudaMemsetAsync(cx.d_prev_single, 0, static_cast<size_t>(n) * Cs * sizeof(float), stream));

    const int total_passes = std::max(0, recycles) + 1;
    for (int pass = 0; pass < total_passes; ++pass) {
      g::ARENA.reset();
      g::BF16 = false;  // Embedder & distogram stay FP32 (matching Boltz-2 / OpenFold3 autocast contract)

      if (tfm.atomOnly) {
        const int P = tfm.enc.perToken;
        soft_atom_sum_k<<<g::blocks(static_cast<size_t>(n) * P), 256, 0, stream>>>(
            cx.d_atom_feat, cx.d_tf, d_x_binder_in,
            cx.d_aatype, cx.d_profile, cx.d_del_mean, tfm.flags,
            tfm.sum.res.w, tfm.sum.prof.w, tfm.sum.mol.w, tfm.sum.method.w, tfm.sum.mod.w,
            tfm.sum.dn ? tfm.sum.dnRes.w : nullptr,
            tfm.sum.dn ? tfm.sum.dnProf.w : nullptr,
            n, cx.Lb, cx.S, P);
      } else {
        const int P = tfm.enc.perToken;
        soft_target_feat_cat_k<<<g::blocks(static_cast<size_t>(n) * (63 + P)), 256, 0, stream>>>(
            cx.d_atom_feat, cx.d_tf, d_x_binder_in,
            cx.d_aatype, cx.d_profile, cx.d_del_mean,
            n, cx.Lb, cx.S, P);
      }

      cx.em_save = g::af3::trunkEmbedForward(
          te, eb, cx.d_tf, cx.d_prev_pair, cx.d_prev_single,
          cx.d_z_emb, cx.d_singles[0], cx.d_msas[0]);

      // Patch continuous binder PSSM onto MSA query row 0
      soft_msa_row0_patch_k<<<g::blocks(static_cast<size_t>(cx.Lb) * Cm), 256, 0, stream>>>(
          cx.d_msas[0], d_x_binder_in, cx.d_msa_rows, te.msaW.w, cx.Lb, Cm);

      // Copy z_emb -> pairs[0] (Boltz-2 empty templates weigh zero => exact no-op)
      GK(cudaMemcpyAsync(cx.d_pairs[0], cx.d_z_emb, nn * Cz * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      if (double_add) {
        GK(cudaMemcpyAsync(cx.d_z_in, cx.d_pairs[0], nn * Cz * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      }

      // Mark arena right after embed saves so backward can safely allocate after em_save
      cx.tape_arena_mark = g::ARENA.mark();

      // Run MSA blocks + Pairformer blocks (per-block rematerialization: rewind arena after each block)
      g::BF16 = use_bf16;
      for (int k = 0; k < n_msa; ++k) {
        const g::Arena::Mark mk = g::ARENA.mark();
        g::af3::msaForward(msa_blocks[k], dl,
                           cx.d_msas[k], cx.d_pairs[k],
                           cx.d_msa_mask, cx.d_pair_mask, cx.d_pair_mask, cx.d_seq_mask,
                           cx.d_msas[k + 1], cx.d_pairs[k + 1],
                           cx.S, n);
        g::ARENA.rewind(mk);
      }
      if (double_add) g::add(cx.d_pairs[n_msa], cx.d_z_in, nn * Cz);

      for (int k = 0; k < n_pf; ++k) {
        const g::Arena::Mark mk = g::ARENA.mark();
        g::af3::pairformerForward(pf_blocks[k], dl,
                                  cx.d_pairs[n_msa + k], cx.d_singles[k],
                                  cx.d_pair_mask, cx.d_pair_mask, cx.d_seq_mask, nullptr,
                                  cx.d_pairs[n_msa + k + 1], cx.d_singles[k + 1],
                                  n);
        g::ARENA.rewind(mk);
      }

      g::BF16 = false;
      if (pass + 1 < total_passes) {
        GK(cudaMemcpyAsync(cx.d_prev_pair, cx.d_pairs[n_msa + n_pf], nn * Cz * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        GK(cudaMemcpyAsync(cx.d_prev_single, cx.d_singles[n_pf], static_cast<size_t>(n) * Cs * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      } else {
        const g::Arena::Mark mk = g::ARENA.mark();
        g::af3::distogramForward(dh, cx.d_pairs[n_msa + n_pf], n, cx.d_logits);
        g::ARENA.rewind(mk);
      }
    }
    cx.tape_valid = true;
    cx.tape_id = next_tape_id.fetch_add(1);
  }

  // Backward pass from (d_dgram, d_pair_ext, d_single_ext, d_tf_ext) -> d_grad_x_out [Lb, 20].
  void run_trunk_backward_locked(const float* d_ddgram,      // optional [L, L, bins]
                                 const float* d_dpair_ext,   // optional [L, L, Cz]
                                 const float* d_dsingle_ext, // optional [L, Cs]
                                 const float* d_dtf_ext,     // optional [L, F]
                                 bool use_bf16,
                                 bool det,
                                 cudaStream_t stream,
                                 float* d_grad_x_out) {
    if (!cx.tape_valid) {
      throw std::runtime_error("MosaicEngine backward called without a valid forward tape");
    }
    g::setStream(stream);
    g::setDeterministic(det);
    g::ARENA.rewind(cx.tape_arena_mark);

    const int n = cx.L;
    const size_t nn = static_cast<size_t>(n) * n;
    const int Cz = te.C, Cs = te.Cs, Cm = te.Cm;
    const int n_msa = static_cast<int>(msa_blocks.size());
    const int n_pf = static_cast<int>(pf_blocks.size());

    float* dp = g::ARENA.zeros(nn * Cz);
    float* dsg = g::ARENA.zeros(static_cast<size_t>(n) * Cs);

    g::BF16 = false;
    if (d_ddgram) {
      g::af3::distogramBackward(dh, cx.d_pairs[n_msa + n_pf], n, d_ddgram, dp);
    }
    if (d_dpair_ext) g::add(dp, d_dpair_ext, nn * Cz);
    if (d_dsingle_ext) g::add(dsg, d_dsingle_ext, static_cast<size_t>(n) * Cs);

    // Pairformer backward (per-block rematerialization)
    for (int k = n_pf; k-- > 0;) {
      g::Scratch sc;
      float* op = g::ARENA.get(nn * Cz);
      float* os = g::ARENA.get(static_cast<size_t>(n) * Cs);
      g::BF16 = use_bf16;
      auto save = g::af3::pairformerForward(pf_blocks[k], dl,
                                            cx.d_pairs[n_msa + k], cx.d_singles[k],
                                            cx.d_pair_mask, cx.d_pair_mask, cx.d_seq_mask, nullptr,
                                            op, os, n);
      float* dpi = g::ARENA.zeros(nn * Cz);
      float* dsi = g::ARENA.zeros(static_cast<size_t>(n) * Cs);
      g::af3::pairformerBackward(pf_blocks[k], dl, save,
                                 cx.d_pair_mask, cx.d_pair_mask, cx.d_seq_mask,
                                 dp, dsg, dpi, dsi, nullptr);
      g::BF16 = false;
      GK(cudaMemcpyAsync(dp, dpi, nn * Cz * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      GK(cudaMemcpyAsync(dsg, dsi, static_cast<size_t>(n) * Cs * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    }

    float* dz_in = double_add ? g::cloneR(dp, nn * Cz) : nullptr;
    float* dm = g::ARENA.zeros(static_cast<size_t>(cx.S) * n * Cm);

    // MSA blocks backward (per-block rematerialization)
    for (int k = n_msa; k-- > 0;) {
      g::Scratch sc;
      float* om = g::ARENA.get(static_cast<size_t>(cx.S) * n * Cm);
      float* op = g::ARENA.get(nn * Cz);
      g::BF16 = use_bf16;
      auto save = g::af3::msaForward(msa_blocks[k], dl,
                                     cx.d_msas[k], cx.d_pairs[k],
                                     cx.d_msa_mask, cx.d_pair_mask, cx.d_pair_mask, cx.d_seq_mask,
                                     om, op, cx.S, n);
      float* dpi = g::ARENA.zeros(nn * Cz);
      float* dmi = g::ARENA.zeros(static_cast<size_t>(cx.S) * n * Cm);
      g::af3::msaBackward(msa_blocks[k], dl, save,
                          cx.d_msa_mask, cx.d_pair_mask, cx.d_pair_mask, cx.d_seq_mask,
                          dm, dp, dmi, dpi);
      g::BF16 = false;
      GK(cudaMemcpyAsync(dp, dpi, nn * Cz * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      GK(cudaMemcpyAsync(dm, dmi, static_cast<size_t>(cx.S) * n * Cm * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    }
    if (dz_in) g::add(dp, dz_in, nn * Cz);

    // TrunkEmbedder backward -> dtf [n, F]
    auto eb = make_embed_batch();
    float* dtf = g::ARENA.zeros(static_cast<size_t>(n) * te.F);
    g::af3::trunkEmbedBackward(te, eb, cx.em_save, cx.d_tf, dp, dsg, dm, dtf, nullptr, nullptr);
    if (d_dtf_ext) g::add(dtf, d_dtf_ext, static_cast<size_t>(n) * te.F);

    // Exact continuous PSSM gradient from dtf and dmsa[0]
    soft_input_bwd_k<<<g::blocks(static_cast<size_t>(cx.Lb) * kNumAA), 256, 0, stream>>>(
        dtf, dm,
        tfm.atomOnly ? tfm.sum.res.w : nullptr,
        tfm.atomOnly ? tfm.sum.prof.w : nullptr,
        te.msaW.w,
        d_grad_x_out,
        cx.Lb, te.F, Cm, cx.S, tfm.atomOnly);

    g::ARENA.rewind(cx.tape_arena_mark);
  }

  StepMetrics eval_loss_and_grad_locked(const float* h_x_binder,
                                        int recycles,
                                        const LossConfig& loss_cfg,
                                        float* h_grad_binder,
                                        float* out_distogram_host) {
    if (cx.L == 0) throw std::runtime_error("prepare_complex() must be called before eval_loss_and_grad()");
    const size_t n_x = static_cast<size_t>(cx.Lb) * kNumAA;
    GK(cudaMemcpyAsync(cx.d_x_binder, h_x_binder, n_x * sizeof(float), cudaMemcpyHostToDevice, g::STREAM));

    GK(cudaStreamSynchronize(g::STREAM));
    const auto t0 = std::chrono::steady_clock::now();

    run_trunk_forward_locked(cx.d_x_binder, recycles, fast_bf16, deterministic, g::STREAM);

    const int n = cx.L;
    const size_t nn = static_cast<size_t>(n) * n;
    const int n_msa = static_cast<int>(msa_blocks.size());
    const int n_pf = static_cast<int>(pf_blocks.size());

    // Optional ConfidenceHead forward when confidence losses are requested
    const bool run_conf = loss_cfg.needs_confidence() && has_confidence;
    g::af3::ConfidenceBatch cb{cx.d_ri, cx.d_ti, cx.d_asym, cx.d_ent, cx.d_sym, cx.d_bonds, cx.d_orders};
    g::af3::ConfidenceLogits conf_out{};
    g::af3::ConfidenceSave conf_save{};
    g::Arena::Mark before_loss = g::ARENA.mark();

    if (run_conf) {
      const bool prev_bf = g::BF16;
      g::BF16 = false;  // Confidence head runs FP32 (matching Boltz-2 / OpenFold3)
      conf_save = g::af3::confidenceForward(
          ch, cx.d_pairs[n_msa + n_pf], cx.d_singles[n_pf], cx.d_tf,
          cx.d_beta_coords, cx.d_seq_mask, cx.d_pair_mask, cx.d_pair_mask,
          n, conf_out, cb);
      g::BF16 = prev_bf;
    }

    GK(cudaStreamSynchronize(g::STREAM));
    const auto t1 = std::chrono::steady_clock::now();

    if (out_distogram_host) {
      GK(cudaMemcpy(out_distogram_host, cx.d_logits, nn * dh.bins * sizeof(float), cudaMemcpyDeviceToHost));
    }

    // Allocate loss cotangents in arena
    float* d_ddgram = g::ARENA.zeros(nn * dh.bins);
    float* d_dplddt = run_conf ? g::ARENA.zeros(static_cast<size_t>(n) * ch.dense * losses::kPlddtBins) : nullptr;
    float* d_dpae = run_conf ? g::ARENA.zeros(nn * losses::kPaeBins) : nullptr;

    StepMetrics met = losses::compute_losses_and_grads(
        g::STREAM,
        cx.d_logits,
        run_conf ? conf_out.plddt : nullptr,
        run_conf ? conf_out.pae : nullptr,
        cx.d_pb_slot,
        cx.d_epitope,
        n, cx.Lb, static_cast<int>(cx.epitope.size()),
        run_conf ? ch.dense : cx.dense,
        loss_cfg,
        d_ddgram, d_dplddt, d_dpae,
        cx.d_loss_scratch);

    // Backprop through ConfidenceHead if enabled
    float* d_dpair_conf = nullptr;
    float* d_dsingle_conf = nullptr;
    float* d_dtf_conf = nullptr;
    if (run_conf) {
      d_dpair_conf = g::ARENA.zeros(nn * te.C);
      d_dsingle_conf = g::ARENA.zeros(static_cast<size_t>(n) * te.Cs);
      d_dtf_conf = g::ARENA.zeros(static_cast<size_t>(n) * te.F);
      const bool prev_bf = g::BF16;
      g::BF16 = false;
      g::af3::confidenceBackward(
          ch, conf_save, cx.d_pairs[n_msa + n_pf], cx.d_singles[n_pf], cx.d_tf,
          cx.d_seq_mask, cx.d_pair_mask, cx.d_pair_mask,
          g::af3::ConfidenceLogits{nullptr, d_dpae, d_dplddt, nullptr},
          d_dpair_conf, d_dsingle_conf, d_dtf_conf, cb);
      g::BF16 = prev_bf;
    }

    // Backprop through trunk -> d_grad_x [Lb, 20]
    // Preserve d_ddgram / d_dpair_conf / d_dsingle_conf / d_dtf_conf across run_trunk_backward_locked
    // by advancing tape_arena_mark temporarily.
    const g::Arena::Mark saved_tape_mark = cx.tape_arena_mark;
    cx.tape_arena_mark = g::ARENA.mark();
    run_trunk_backward_locked(d_ddgram, d_dpair_conf, d_dsingle_conf, d_dtf_conf,
                              fast_bf16, deterministic, g::STREAM, cx.d_grad_x);
    cx.tape_arena_mark = saved_tape_mark;
    g::ARENA.rewind(before_loss);

    if (h_grad_binder) {
      GK(cudaMemcpyAsync(h_grad_binder, cx.d_grad_x, n_x * sizeof(float), cudaMemcpyDeviceToHost, g::STREAM));
    }
    GK(cudaStreamSynchronize(g::STREAM));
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

  if (cfg.steps1 > 0) {
    run_stage("stage1", cfg.steps1, cfg.stepsize1, cfg.scale1, cfg.momentum1);
  }
  if (cfg.steps2 > 0) {
    // Canonical Mosaic recipe: Stage 2 starts from Stage 1's best x
    x = best_x;
    x_prev = best_x;
    run_stage("stage2", cfg.steps2, cfg.stepsize2, cfg.scale2, cfg.momentum2);
  }

  // Final evaluation if total_steps == 0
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

  // Prepare complex with explicit discrete binder_seq so continuous one-hot matches discrete exactly
  impl_->prepare_complex_locked(Lb, target_seq, {}, binder_seq);
  const int n = impl_->cx.L;
  const size_t nn = static_cast<size_t>(n) * n;
  const int Cz = impl_->te.C, Cs = impl_->te.Cs, Cm = impl_->te.Cm;
  const int n_msa = static_cast<int>(impl_->msa_blocks.size());
  const int n_pf = static_cast<int>(impl_->pf_blocks.size());

  // 1. Strict FP32 forward parity against colabfold-cuda's independent inference port (af3/src/trunk.cuh)
  std::vector<float> x_oh(static_cast<size_t>(Lb) * kNumAA, 0.0f);
  for (int i = 0; i < Lb; ++i) x_oh[static_cast<size_t>(i) * kNumAA + ((i * 7 + 3) % kNumAA)] = 1.0f;

  GK(cudaMemcpy(impl_->cx.d_x_binder, x_oh.data(), x_oh.size() * sizeof(float), cudaMemcpyHostToDevice));
  impl_->run_trunk_forward_locked(impl_->cx.d_x_binder, /*recycles=*/0, /*use_bf16=*/false, /*det=*/true, g::STREAM);
  GK(cudaStreamSynchronize(g::STREAM));

  // Run independent reference af3/src/trunk.cuh msaBlock<float> + pairformerBlockAt<float> + distogramHalf
  // starting from the exact same z0/s0/msa0 tensors (re-populating M's GPU weights temporarily).
  {
    Trunk ref{};
    ref.n = n;
    ref.S = impl_->cx.S;
    ref.C = Cz;
    ref.Cm = Cm;
    ref.Cs = Cs;
    ref.swap = impl_->dl.swapTransposedBias;
    ref.divide = impl_->dl.divideByLength;
    ref.shardLo = -1;
    GK(cudaMalloc(&ref.pair, nn * Cz * sizeof(float)));
    GK(cudaMalloc(&ref.msa, static_cast<size_t>(ref.S) * n * Cm * sizeof(float)));
    GK(cudaMalloc(&ref.single, static_cast<size_t>(n) * Cs * sizeof(float)));
    GK(cudaMemcpy(ref.pair, impl_->cx.d_pairs[0], nn * Cz * sizeof(float), cudaMemcpyDeviceToDevice));
    GK(cudaMemcpy(ref.msa, impl_->cx.d_msas[0], static_cast<size_t>(ref.S) * n * Cm * sizeof(float), cudaMemcpyDeviceToDevice));
    GK(cudaMemcpy(ref.single, impl_->cx.d_singles[0], static_cast<size_t>(n) * Cs * sizeof(float), cudaMemcpyDeviceToDevice));
    ref.pairMask = impl_->cx.d_pair_mask;
    ref.seqMask = impl_->cx.d_seq_mask;
    ref.msaMask = impl_->cx.d_msa_mask;

    float* z_in_ref = nullptr;
    if (impl_->double_add) {
      GK(cudaMalloc(&z_in_ref, nn * Cz * sizeof(float)));
      GK(cudaMemcpy(z_in_ref, ref.pair, nn * Cz * sizeof(float), cudaMemcpyDeviceToDevice));
    }

    for (int k = 0; k < n_msa; ++k) msaBlock<float>(ref, k);
    if (impl_->double_add) {
      g::add(ref.pair, z_in_ref, nn * Cz);
      cudaFree(z_in_ref);
    }
    for (int k = 0; k < n_pf; ++k) pairformerBlock<float>(ref, k);

    float* ref_half = nullptr;
    float* ref_dgram = nullptr;
    GK(cudaMalloc(&ref_half, nn * impl_->dh.bins * sizeof(float)));
    GK(cudaMalloc(&ref_dgram, nn * impl_->dh.bins * sizeof(float)));
    distogramHalf(ref.pair, ref_half, nn, Cz, impl_->dh.bins);
    symmetriseK<<<blocks(nn * impl_->dh.bins), 256, 0, STREAM>>>(ref_half, ref_dgram, n, impl_->dh.bins);
    if (impl_->dh.scale != 1.0f) scaleK<<<blocks(nn * impl_->dh.bins), 256, 0, STREAM>>>(ref_dgram, impl_->dh.scale, nn * impl_->dh.bins);
    GK(cudaStreamSynchronize(STREAM));

    auto rel_rms_dev = [](const float* a_d, const float* b_d, size_t len) {
      std::vector<float> a(len), b(len);
      GK(cudaMemcpy(a.data(), a_d, len * sizeof(float), cudaMemcpyDeviceToHost));
      GK(cudaMemcpy(b.data(), b_d, len * sizeof(float), cudaMemcpyDeviceToHost));
      return g::relRms(a, b);
    };

    rep.trunk_pair_rel_rms = rel_rms_dev(impl_->cx.d_pairs[n_msa + n_pf], ref.pair, nn * Cz);
    rep.trunk_single_rel_rms = rel_rms_dev(impl_->cx.d_singles[n_pf], ref.single, static_cast<size_t>(n) * Cs);
    rep.distogram_rel_rms = rel_rms_dev(impl_->cx.d_logits, ref_dgram, nn * impl_->dh.bins);

    cudaFree(ref.pair);
    cudaFree(ref.msa);
    cudaFree(ref.single);
    cudaFree(ref_half);
    cudaFree(ref_dgram);
    impl_->unload_M_gpu();
  }

  // 2. Loss kernels directional finite-difference gradcheck (each of the 4 distogram losses individually + combined)
  {
    const size_t n_dg = nn * impl_->dh.bins;
    std::mt19937_64 rng_dg(12345ULL);
    std::normal_distribution<float> nd_dg(0.0f, 1.0f);
    std::vector<float> h_dgram(n_dg);
    for (size_t i = 0; i < n_dg; ++i) h_dgram[i] = nd_dg(rng_dg);

    float* d_dg = dev_alloc_copy(h_dgram);
    float* d_ddg = nullptr;
    GK(cudaMalloc(&d_ddg, n_dg * sizeof(float)));

    std::vector<LossConfig> cfgs(5);
    cfgs[0] = LossConfig{}; cfgs[0].w_bt_contact = 1.0f; cfgs[0].w_within_contact = 0.0f;
    cfgs[1] = LossConfig{}; cfgs[1].w_bt_contact = 0.0f; cfgs[1].w_within_contact = 1.0f;
    cfgs[2] = LossConfig{}; cfgs[2].w_bt_contact = 0.0f; cfgs[2].w_within_contact = 0.0f; cfgs[2].w_rg = 1.0f;
    cfgs[3] = LossConfig{}; cfgs[3].w_bt_contact = 0.0f; cfgs[3].w_within_contact = 0.0f; cfgs[3].w_helix = 1.0f;
    cfgs[4] = LossConfig{}; cfgs[4].w_bt_contact = 2.0f; cfgs[4].w_within_contact = 1.0f; cfgs[4].w_rg = 0.5f; cfgs[4].w_helix = 0.5f;

    double max_rel = 0.0;
    const float eps = 1e-2f;
    std::vector<float> h_ddg(n_dg), dir(n_dg), tmp_dg(n_dg);
    for (const auto& lcfg : cfgs) {
      GK(cudaMemcpy(d_dg, h_dgram.data(), n_dg * sizeof(float), cudaMemcpyHostToDevice));
      GK(cudaMemset(d_ddg, 0, n_dg * sizeof(float)));
      losses::compute_losses_and_grads(
          g::STREAM, d_dg, nullptr, nullptr, impl_->cx.d_pb_slot, impl_->cx.d_epitope,
          n, Lb, static_cast<int>(impl_->cx.epitope.size()), impl_->cx.dense,
          lcfg, d_ddg, nullptr, nullptr, impl_->cx.d_loss_scratch);
      GK(cudaMemcpy(h_ddg.data(), d_ddg, n_dg * sizeof(float), cudaMemcpyDeviceToHost));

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
      GK(cudaMemcpy(d_dg, tmp_dg.data(), n_dg * sizeof(float), cudaMemcpyHostToDevice));
      float lp = losses::compute_losses_and_grads(
                     g::STREAM, d_dg, nullptr, nullptr, impl_->cx.d_pb_slot, impl_->cx.d_epitope,
                     n, Lb, static_cast<int>(impl_->cx.epitope.size()), impl_->cx.dense,
                     lcfg, nullptr, nullptr, nullptr, impl_->cx.d_loss_scratch)
                     .total_loss;
      for (size_t i = 0; i < n_dg; ++i) tmp_dg[i] = h_dgram[i] - eps * dir[i];
      GK(cudaMemcpy(d_dg, tmp_dg.data(), n_dg * sizeof(float), cudaMemcpyHostToDevice));
      float lm = losses::compute_losses_and_grads(
                     g::STREAM, d_dg, nullptr, nullptr, impl_->cx.d_pb_slot, impl_->cx.d_epitope,
                     n, Lb, static_cast<int>(impl_->cx.epitope.size()), impl_->cx.dense,
                     lcfg, nullptr, nullptr, nullptr, impl_->cx.d_loss_scratch)
                     .total_loss;
      double fd = (static_cast<double>(lp) - static_cast<double>(lm)) / (2.0 * eps);
      double rel = std::fabs(fd - an) / std::max({std::fabs(fd), std::fabs(an), 1e-4});
      if (rel > max_rel) max_rel = rel;
    }
    rep.loss_fd_max_rel_err = max_rel;
    cudaFree(d_dg);
    cudaFree(d_ddg);
  }

  // 3. End-to-end continuous PSSM backward finite-difference check (FP32 --exact, recycles = 0)
  // Switch back to canonical poly-X binder conformer!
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

  // Finite-difference check on 10 coordinates spread across binder positions & amino acids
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

  // 4. Bitwise determinism check at recycles (FP32 --exact, setDeterministic(true))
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

  // 5. BF16 --fast gradient agreement vs FP32 --exact
  if (check_bf16) {
    impl_->fast_bf16 = true;
    impl_->deterministic = true;
    std::vector<float> g_bf16(x_soft.size(), 0.0f);
    impl_->eval_loss_and_grad_locked(x_soft.data(), recycles, lcfg_main, g_bf16.data(), nullptr);
    double d_bf = 0.0, n1 = 0.0, n2 = 0.0;
    for (size_t i = 0; i < g1.size(); ++i) {
      d_bf += static_cast<double>(g1[i]) * static_cast<double>(g_bf16[i]);
      n1 += static_cast<double>(g1[i]) * static_cast<double>(g1[i]);
      n2 += static_cast<double>(g_bf16[i]) * static_cast<double>(g_bf16[i]);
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
  b.vmm_mapped_mb = static_cast<double>(g::ARENA.mapped) / (1024.0 * 1024.0);
  return b;
}

size_t MosaicEngine::trim() {
  std::lock_guard<std::mutex> lock(impl_->mu);
  const size_t before = g::ARENA.mapped;
  g::ARENA.unmapPhysical();
  impl_->cx.tape_valid = false;
  const size_t after = g::ARENA.mapped;
  return (before > after) ? (before - after) : 0;
}

VmmStats MosaicEngine::vmm_stats() const {
  std::lock_guard<std::mutex> lock(impl_->mu);
  VmmStats st{};
  st.active = (g::ARENA.base != nullptr);
  st.mapped_bytes = g::ARENA.mapped;
  st.high_bytes = g::ARENA.high;
  st.reserved_bytes = g::ARENA.reserved;
  return st;
}

MosaicEngine& global_ffi_engine() {
  // Process-lifetime singleton intentionally heap-allocated so C++ static destructors
  // during dlclose do not call CUDA APIs after JAX's atexit tears down the CUDA context.
  static MosaicEngine* eng = new MosaicEngine();
  return *eng;
}

// ============================================================================
// Tier A: Zero-copy JAX XLA FFI custom-call handlers
// ============================================================================
// Friend bridge for XLA FFI handlers so Impl remains encapsulated
struct FfiBridge {
#ifdef VPROT_MOSAIC_WITH_XLA_FFI
  static xla::ffi::Error fwd(
      cudaStream_t stream,
      xla::ffi::BufferR2<xla::ffi::F32> x_binder,
      int32_t recycles,
      bool use_bf16,
      bool deterministic,
      xla::ffi::ResultBufferR3<xla::ffi::F32> out_dgram,
      xla::ffi::ResultBufferR3<xla::ffi::F32> out_pair,
      xla::ffi::ResultBufferR2<xla::ffi::F32> out_single,
      xla::ffi::ResultBufferR1<xla::ffi::S32> out_tape_id) {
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

    impl->run_trunk_forward_locked(x_binder.typed_data(), recycles, use_bf16, deterministic, stream);

    GK(cudaMemcpyAsync(out_dgram->typed_data(), impl->cx.d_logits,
                       nn * impl->dh.bins * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    GK(cudaMemcpyAsync(out_pair->typed_data(), impl->cx.d_pairs[n_msa + n_pf],
                       nn * impl->te.C * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    GK(cudaMemcpyAsync(out_single->typed_data(), impl->cx.d_singles[n_pf],
                       static_cast<size_t>(n) * impl->te.Cs * sizeof(float), cudaMemcpyDeviceToDevice, stream));

    int32_t tid[2] = {
        static_cast<int32_t>(impl->cx.tape_id & 0xffffffffULL),
        static_cast<int32_t>((impl->cx.tape_id >> 32) & 0xffffffffULL),
    };
    GK(cudaMemcpyAsync(out_tape_id->typed_data(), tid, sizeof(tid), cudaMemcpyHostToDevice, stream));
    return xla::ffi::Error::Success();
  }

  static xla::ffi::Error bwd(
      cudaStream_t stream,
      xla::ffi::BufferR2<xla::ffi::F32> x_binder,
      xla::ffi::BufferR1<xla::ffi::S32> tape_id_buf,
      xla::ffi::BufferR3<xla::ffi::F32> g_dgram,
      xla::ffi::BufferR3<xla::ffi::F32> g_pair,
      xla::ffi::BufferR2<xla::ffi::F32> g_single,
      bool use_bf16,
      bool deterministic,
      xla::ffi::ResultBufferR2<xla::ffi::F32> out_grad_x) {
    auto* impl = global_ffi_engine().impl_;
    std::lock_guard<std::mutex> lock(impl->mu);
    if (!impl->info.loaded || !impl->cx.tape_valid) {
      return xla::ffi::Error(xla::ffi::ErrorCode::kFailedPrecondition,
                             "vprot.design.mosaic: invalid forward tape in backward");
    }
    (void)x_binder;
    (void)tape_id_buf;
    impl->run_trunk_backward_locked(
        g_dgram.typed_data(), g_pair.typed_data(), g_single.typed_data(), nullptr,
        use_bf16, deterministic, stream, out_grad_x->typed_data());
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
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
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
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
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
