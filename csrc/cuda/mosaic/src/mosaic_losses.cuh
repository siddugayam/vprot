#pragma once
// Exact CUDA forward + backward kernels for Mosaic structure-prediction losses
// (BinderTargetContact, WithinBinderContact, DistogramRadiusOfGyration, HelixLoss,
//  DistogramIPTMProxy, PLDDTLoss, WithinBinderPAE, BinderTargetPAE, IPTMLoss)
// and simplex_APGM + exact Euclidean projection_simplex.
//
// Reference: escalante-bio/mosaic src/mosaic/losses/structure_prediction.py & optimizers.py

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "mosaic_engine.hpp"

namespace vprot {
namespace mosaic {
namespace losses {

constexpr int kDgramBins = 64;
constexpr int kPaeBins = 64;
constexpr int kPlddtBins = 50;

// Boltz-2 distogram bin centers: np.linspace(2.0, 22.0, 64)
__device__ __host__ __forceinline__ float dgram_bin_center(int b) {
  return 2.0f + static_cast<float>(b) * (20.0f / 63.0f);
}

// AF3 / Boltz-2 PAE bin centers: 64 bins covering [0, 32) A (step = 31 / 62 = 0.5)
__device__ __host__ __forceinline__ float pae_bin_center(int b) {
  constexpr float step = 31.0f / 62.0f;
  return (b < 63) ? (b * step + 0.5f * step) : (62.0f * step + 1.5f * step);
}

// pLDDT bin centers: (b + 0.5) / 50.0 in [0, 1]
__device__ __host__ __forceinline__ float plddt_bin_center(int b) {
  return (static_cast<float>(b) + 0.5f) / 50.0f;
}

// Compute contact_cross_entropy(logits[64], cutoff) and optionally accumulate its exact gradient into dlogits[64].
// Forward:
//   lsm[b] = logits[b] - logsumexp(logits)
//   p[b]   = exp(lsm[b])
//   P_in   = sum_{bins[b] < cutoff} p[b]
//   px[b]  = (bins[b] < cutoff) ? p[b] / P_in : 0
//   ce     = sum_{bins[b] < cutoff} px[b] * lsm[b]
// Backward (exact through BOTH px and lsm):
//   dlsm[b] = (bins[b] < cutoff) ? px[b] * (1 + lsm[b] - ce) : 0
//   d(ce)/d(logits[b]) = dlsm[b] - p[b]
__device__ __forceinline__ float contact_ce_fwd(const float* __restrict__ logits, float cutoff) {
  float mx = -1e30f;
  for (int b = 0; b < kDgramBins; ++b) mx = fmaxf(mx, logits[b]);
  double sum_exp = 0.0;
  for (int b = 0; b < kDgramBins; ++b) sum_exp += exp(static_cast<double>(logits[b] - mx));
  double lse = static_cast<double>(mx) + log(sum_exp);

  double mx_in = -1e30;
  for (int b = 0; b < kDgramBins; ++b) {
    if (dgram_bin_center(b) < cutoff) {
      double lsm = static_cast<double>(logits[b]) - lse;
      if (lsm > mx_in) mx_in = lsm;
    }
  }
  double sum_in = 0.0;
  for (int b = 0; b < kDgramBins; ++b) {
    if (dgram_bin_center(b) < cutoff) {
      double lsm = static_cast<double>(logits[b]) - lse;
      sum_in += exp(lsm - mx_in);
    }
  }
  double ce = 0.0;
  for (int b = 0; b < kDgramBins; ++b) {
    if (dgram_bin_center(b) < cutoff) {
      double lsm = static_cast<double>(logits[b]) - lse;
      double px = exp(lsm - mx_in) / fmax(sum_in, 1e-30);
      ce += px * lsm;
    }
  }
  return static_cast<float>(ce);
}

__device__ __forceinline__ void contact_ce_bwd(const float* __restrict__ logits,
                                               float cutoff,
                                               float g_ce,
                                               float* __restrict__ dlogits) {
  float mx = -1e30f;
  for (int b = 0; b < kDgramBins; ++b) mx = fmaxf(mx, logits[b]);
  double sum_exp = 0.0;
  for (int b = 0; b < kDgramBins; ++b) sum_exp += exp(static_cast<double>(logits[b] - mx));
  double lse = static_cast<double>(mx) + log(sum_exp);

  double mx_in = -1e30;
  for (int b = 0; b < kDgramBins; ++b) {
    if (dgram_bin_center(b) < cutoff) {
      double lsm = static_cast<double>(logits[b]) - lse;
      if (lsm > mx_in) mx_in = lsm;
    }
  }
  double sum_in = 0.0;
  double ce = 0.0;
  for (int b = 0; b < kDgramBins; ++b) {
    if (dgram_bin_center(b) < cutoff) {
      double lsm = static_cast<double>(logits[b]) - lse;
      sum_in += exp(lsm - mx_in);
    }
  }
  double inv_in = 1.0 / fmax(sum_in, 1e-30);
  for (int b = 0; b < kDgramBins; ++b) {
    if (dgram_bin_center(b) < cutoff) {
      double lsm = static_cast<double>(logits[b]) - lse;
      double px = exp(lsm - mx_in) * inv_in;
      ce += px * lsm;
    }
  }
  for (int b = 0; b < kDgramBins; ++b) {
    double lsm = static_cast<double>(logits[b]) - lse;
    double p = exp(lsm);
    double dlsm = 0.0;
    if (dgram_bin_center(b) < cutoff) {
      double px = exp(lsm - mx_in) * inv_in;
      dlsm = px * (1.0 + lsm - ce);
    }
    double grad = static_cast<double>(g_ce) * (dlsm - p);
    dlogits[b] += static_cast<float>(grad);
  }
}

// Contact log-probability: log(sum_{bins[b] < cutoff} softmax(logits)[b])
// Exact gradient: d(lp)/d(logits[b]) = (bins[b] < cutoff ? px[b] : 0) - p[b]
__device__ __forceinline__ float contact_logp_fwd_bwd(const float* __restrict__ logits,
                                                      float cutoff,
                                                      float g_lp,
                                                      float* __restrict__ dlogits) {
  float mx = -1e30f;
  for (int b = 0; b < kDgramBins; ++b) mx = fmaxf(mx, logits[b]);
  double sum_exp = 0.0;
  for (int b = 0; b < kDgramBins; ++b) sum_exp += exp(static_cast<double>(logits[b] - mx));
  double lse = static_cast<double>(mx) + log(sum_exp);

  double mx_in = -1e30;
  for (int b = 0; b < kDgramBins; ++b) {
    if (dgram_bin_center(b) < cutoff) {
      double lsm = static_cast<double>(logits[b]) - lse;
      if (lsm > mx_in) mx_in = lsm;
    }
  }
  double sum_in = 0.0;
  for (int b = 0; b < kDgramBins; ++b) {
    if (dgram_bin_center(b) < cutoff) {
      double lsm = static_cast<double>(logits[b]) - lse;
      sum_in += exp(lsm - mx_in);
    }
  }
  double lp = mx_in + log(fmax(sum_in, 1e-30));
  if (dlogits && g_lp != 0.0f) {
    double inv_in = 1.0 / fmax(sum_in, 1e-30);
    for (int b = 0; b < kDgramBins; ++b) {
      double lsm = static_cast<double>(logits[b]) - lse;
      double p = exp(lsm);
      double px = (dgram_bin_center(b) < cutoff) ? (exp(lsm - mx_in) * inv_in) : 0.0;
      dlogits[b] += static_cast<float>(static_cast<double>(g_lp) * (px - p));
    }
  }
  return static_cast<float>(lp);
}

// ---- Kernel 1: BinderTargetContact (one thread per binder residue i in [0, Lb))
// Also computes distogram_iptm_proxy = mean_i max_j P(d_ij < 8.0 A) over target residues.
__global__ void binder_target_contact_k(const float* __restrict__ dgram,  // [L, L, 64]
                                        const int* __restrict__ epitope,  // [E] target-local 0-based indices
                                        int L,
                                        int Lb,
                                        int E,
                                        float max_d,
                                        int top_k,
                                        float weight,
                                        float* __restrict__ ddgram,       // [L, L, 64] (accumulated)
                                        float* __restrict__ row_losses,   // [Lb]
                                        float* __restrict__ row_proxies)  // [Lb]
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= Lb || E <= 0) return;

  const int K = (top_k < E) ? top_k : E;
  // Maintain top-K (small K <= 32)
  constexpr int kMaxTop = 32;
  const int Keff = (K < kMaxTop) ? K : kMaxTop;
  float best_val[kMaxTop];
  int best_idx[kMaxTop];
  for (int r = 0; r < Keff; ++r) {
    best_val[r] = -1e30f;
    best_idx[r] = -1;
  }

  float max_p8 = 0.0f;
  for (int e = 0; e < E; ++e) {
    const int j = Lb + epitope[e];
    const float* lg = dgram + (static_cast<size_t>(i) * L + j) * kDgramBins;
    float ce = contact_ce_fwd(lg, max_d);

    // Track proxy P(d < 8 A)
    float mx = -1e30f;
    for (int b = 0; b < kDgramBins; ++b) mx = fmaxf(mx, lg[b]);
    float se = 0.0f, sin8 = 0.0f;
    for (int b = 0; b < kDgramBins; ++b) {
      float ex = expf(lg[b] - mx);
      se += ex;
      if (dgram_bin_center(b) < 8.0f) sin8 += ex;
    }
    float p8 = sin8 / fmaxf(se, 1e-30f);
    if (p8 > max_p8) max_p8 = p8;

    // Insert into top-Keff if larger than smallest element
    int min_pos = 0;
    float min_v = best_val[0];
    for (int r = 1; r < Keff; ++r) {
      if (best_val[r] < min_v) {
        min_v = best_val[r];
        min_pos = r;
      }
    }
    if (ce > min_v) {
      best_val[min_pos] = ce;
      best_idx[min_pos] = j;
    }
  }

  double sum_top = 0.0;
  for (int r = 0; r < Keff; ++r) sum_top += static_cast<double>(best_val[r]);
  row_losses[i] = static_cast<float>(-sum_top / static_cast<double>(Keff));
  row_proxies[i] = max_p8;

  if (ddgram && weight != 0.0f) {
    const float g_ce = -weight / static_cast<float>(Lb * Keff);
    for (int r = 0; r < Keff; ++r) {
      const int j = best_idx[r];
      if (j >= 0) {
        const size_t off = (static_cast<size_t>(i) * L + j) * kDgramBins;
        contact_ce_bwd(dgram + off, max_d, g_ce, ddgram + off);
      }
    }
  }
}

// ---- Kernel 2: WithinBinderContact (one thread per binder residue i in [0, Lb))
__global__ void within_binder_contact_k(const float* __restrict__ dgram,  // [L, L, 64]
                                        int L,
                                        int Lb,
                                        float max_d,
                                        int min_sep,
                                        int top_k,
                                        float weight,
                                        float* __restrict__ ddgram,
                                        float* __restrict__ row_losses) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= Lb) return;

  constexpr int kMaxTop = 64;
  int Keff = top_k;
  if (Keff > Lb) Keff = Lb;
  if (Keff > kMaxTop) Keff = kMaxTop;

  float best_val[kMaxTop];
  int best_j[kMaxTop];
  for (int r = 0; r < Keff; ++r) {
    best_val[r] = -1e30f;
    best_j[r] = -1;
  }

  for (int j = 0; j < Lb; ++j) {
    const float* lg = dgram + (static_cast<size_t>(i) * L + j) * kDgramBins;
    float val = contact_ce_fwd(lg, max_d);
    if (abs(i - j) <= min_sep) val -= 30.0f;

    int min_pos = 0;
    float min_v = best_val[0];
    for (int r = 1; r < Keff; ++r) {
      if (best_val[r] < min_v) {
        min_v = best_val[r];
        min_pos = r;
      }
    }
    if (val > min_v) {
      best_val[min_pos] = val;
      best_j[min_pos] = j;
    }
  }

  double sum_top = 0.0;
  for (int r = 0; r < Keff; ++r) sum_top += static_cast<double>(best_val[r]);
  row_losses[i] = static_cast<float>(-sum_top / static_cast<double>(Keff));

  if (ddgram && weight != 0.0f) {
    const float g_ce = -weight / static_cast<float>(Lb * Keff);
    for (int r = 0; r < Keff; ++r) {
      const int j = best_j[r];
      if (j >= 0) {
        const size_t off = (static_cast<size_t>(i) * L + j) * kDgramBins;
        contact_ce_bwd(dgram + off, max_d, g_ce, ddgram + off);
      }
    }
  }
}

// ---- Kernel 3: DistogramRadiusOfGyration (forward pass 1: sum E[d^2] over i != j in [0, Lb))
__global__ void rg_sum_d2_k(const float* __restrict__ dgram,
                            int L,
                            int Lb,
                            float* __restrict__ row_sum_d2) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= Lb) return;
  double s = 0.0;
  for (int j = 0; j < Lb; ++j) {
    if (i == j) continue;
    const float* lg = dgram + (static_cast<size_t>(i) * L + j) * kDgramBins;
    float mx = -1e30f;
    for (int b = 0; b < kDgramBins; ++b) mx = fmaxf(mx, lg[b]);
    double se = 0.0, ed2 = 0.0;
    for (int b = 0; b < kDgramBins; ++b) {
      double ex = exp(static_cast<double>(lg[b] - mx));
      double bc = static_cast<double>(dgram_bin_center(b));
      se += ex;
      ed2 += ex * (bc * bc);
    }
    s += ed2 / fmax(se, 1e-30);
  }
  row_sum_d2[i] = static_cast<float>(s);
}

__global__ void rg_bwd_k(const float* __restrict__ dgram,
                         int L,
                         int Lb,
                         float g_ed2,  // d(w * loss) / d(ed2[i, j])
                         float* __restrict__ ddgram) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(Lb) * Lb;
  if (idx >= total) return;
  const int i = static_cast<int>(idx / Lb);
  const int j = static_cast<int>(idx % Lb);
  if (i == j) return;
  const size_t off = (static_cast<size_t>(i) * L + j) * kDgramBins;
  const float* lg = dgram + off;
  float* dlg = ddgram + off;

  float mx = -1e30f;
  for (int b = 0; b < kDgramBins; ++b) mx = fmaxf(mx, lg[b]);
  double se = 0.0, ed2 = 0.0;
  for (int b = 0; b < kDgramBins; ++b) {
    double ex = exp(static_cast<double>(lg[b] - mx));
    double bc = static_cast<double>(dgram_bin_center(b));
    se += ex;
    ed2 += ex * (bc * bc);
  }
  double inv_se = 1.0 / fmax(se, 1e-30);
  ed2 *= inv_se;
  for (int b = 0; b < kDgramBins; ++b) {
    double p = exp(static_cast<double>(lg[b] - mx)) * inv_se;
    double bc = static_cast<double>(dgram_bin_center(b));
    dlg[b] += static_cast<float>(static_cast<double>(g_ed2) * p * (bc * bc - ed2));
  }
}

// ---- Kernel 4: HelixLoss (i, i+3 diagonal contact log probability)
__global__ void helix_fwd_k(const float* __restrict__ dgram,
                            int L,
                            int Lb,
                            float max_d,
                            float* __restrict__ diag_lp) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i + 3 >= Lb) return;
  const size_t off = (static_cast<size_t>(i) * L + (i + 3)) * kDgramBins;
  diag_lp[i] = contact_logp_fwd_bwd(dgram + off, max_d, 0.0f, nullptr);
}

__global__ void helix_bwd_k(const float* __restrict__ dgram,
                            int L,
                            int Lb,
                            float max_d,
                            float g_lp,
                            float* __restrict__ ddgram) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i + 3 >= Lb) return;
  const size_t off = (static_cast<size_t>(i) * L + (i + 3)) * kDgramBins;
  contact_logp_fwd_bwd(dgram + off, max_d, g_lp, ddgram + off);
}

// ---- Kernel 5: Confidence losses (PLDDT, WithinBinderPAE, BinderTargetPAE, IPTM)
// Boltz-2 ConfidenceHead produces plddt [L, dense, 50]; we read each residue's representative slot (e.g. CA/slot 1 or pb_slot).
__global__ void plddt_loss_k(const float* __restrict__ plddt_logits,  // [L, dense, 50]
                             const int* __restrict__ pb_slot,         // [L] slot index in [0, dense)
                             int Lb,
                             int dense,
                             float weight,
                             float* __restrict__ dplddt_logits,       // [L, dense, 50]
                             float* __restrict__ row_plddt) {         // [Lb]
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= Lb) return;
  int slot = pb_slot ? pb_slot[i] : 0;
  if (slot < 0 || slot >= dense) slot = 0;
  const size_t off = (static_cast<size_t>(i) * dense + slot) * kPlddtBins;
  const float* lg = plddt_logits + off;

  float mx = -1e30f;
  for (int b = 0; b < kPlddtBins; ++b) mx = fmaxf(mx, lg[b]);
  double se = 0.0, ev = 0.0;
  for (int b = 0; b < kPlddtBins; ++b) {
    double ex = exp(static_cast<double>(lg[b] - mx));
    se += ex;
    ev += ex * static_cast<double>(plddt_bin_center(b));
  }
  double inv_se = 1.0 / fmax(se, 1e-30);
  ev *= inv_se;
  row_plddt[i] = static_cast<float>(ev);

  if (dplddt_logits && weight != 0.0f) {
    float* dlg = dplddt_logits + off;
    double g = -static_cast<double>(weight) / static_cast<double>(Lb);
    for (int b = 0; b < kPlddtBins; ++b) {
      double p = exp(static_cast<double>(lg[b] - mx)) * inv_se;
      dlg[b] += static_cast<float>(g * p * (static_cast<double>(plddt_bin_center(b)) - ev));
    }
  }
}

__global__ void pae_iptm_loss_k(const float* __restrict__ pae_logits,  // [L, L, 64]
                                int L,
                                int Lb,
                                float w_within_pae,
                                float w_bt_pae,
                                float w_iptm,
                                float d0,
                                float* __restrict__ dpae_logits,       // [L, L, 64]
                                float* __restrict__ row_within_pae,    // [Lb]
                                float* __restrict__ row_bt_pae,        // [Lb]
                                float* __restrict__ row_iptm) {        // [Lb]
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= Lb) return;
  const int Lt = L - Lb;

  // 1. Within-binder PAE
  double sum_within = 0.0;
  const int n_within = (Lb > 1) ? (Lb - 1) : 1;
  for (int j = 0; j < Lb; ++j) {
    if (i == j) continue;
    const size_t off = (static_cast<size_t>(i) * L + j) * kPaeBins;
    const float* lg = pae_logits + off;
    float mx = -1e30f;
    for (int b = 0; b < kPaeBins; ++b) mx = fmaxf(mx, lg[b]);
    double se = 0.0, ev = 0.0;
    for (int b = 0; b < kPaeBins; ++b) {
      double ex = exp(static_cast<double>(lg[b] - mx));
      se += ex;
      ev += ex * static_cast<double>(pae_bin_center(b));
    }
    double inv_se = 1.0 / fmax(se, 1e-30);
    ev *= inv_se;
    sum_within += ev;
    if (dpae_logits && w_within_pae != 0.0f) {
      float* dlg = dpae_logits + off;
      double g = static_cast<double>(w_within_pae) / static_cast<double>(Lb * n_within);
      for (int b = 0; b < kPaeBins; ++b) {
        double p = exp(static_cast<double>(lg[b] - mx)) * inv_se;
        dlg[b] += static_cast<float>(g * p * (static_cast<double>(pae_bin_center(b)) - ev));
      }
    }
  }
  row_within_pae[i] = static_cast<float>(sum_within / static_cast<double>(n_within));

  // 2. Binder-Target PAE + iPTM (mean over binder->target interface)
  double sum_bt = 0.0;
  double sum_tm = 0.0;
  const double inv_d0_sq = 1.0 / (static_cast<double>(d0) * static_cast<double>(d0));
  for (int j = Lb; j < L; ++j) {
    const size_t off = (static_cast<size_t>(i) * L + j) * kPaeBins;
    const float* lg = pae_logits + off;
    float mx = -1e30f;
    for (int b = 0; b < kPaeBins; ++b) mx = fmaxf(mx, lg[b]);
    double se = 0.0, ev_pae = 0.0, ev_tm = 0.0;
    for (int b = 0; b < kPaeBins; ++b) {
      double ex = exp(static_cast<double>(lg[b] - mx));
      double bc = static_cast<double>(pae_bin_center(b));
      double tm = 1.0 / (1.0 + bc * bc * inv_d0_sq);
      se += ex;
      ev_pae += ex * bc;
      ev_tm += ex * tm;
    }
    double inv_se = 1.0 / fmax(se, 1e-30);
    ev_pae *= inv_se;
    ev_tm *= inv_se;
    sum_bt += ev_pae;
    sum_tm += ev_tm;

    if (dpae_logits && (w_bt_pae != 0.0f || w_iptm != 0.0f)) {
      float* dlg = dpae_logits + off;
      double g_pae = (Lt > 0) ? (static_cast<double>(w_bt_pae) / static_cast<double>(Lb * Lt)) : 0.0;
      double g_tm = (Lt > 0) ? (-static_cast<double>(w_iptm) / static_cast<double>(Lb * Lt)) : 0.0;
      for (int b = 0; b < kPaeBins; ++b) {
        double p = exp(static_cast<double>(lg[b] - mx)) * inv_se;
        double bc = static_cast<double>(pae_bin_center(b));
        double tm = 1.0 / (1.0 + bc * bc * inv_d0_sq);
        double dval = g_pae * p * (bc - ev_pae) + g_tm * p * (tm - ev_tm);
        dlg[b] += static_cast<float>(dval);
      }
    }
  }
  row_bt_pae[i] = (Lt > 0) ? static_cast<float>(sum_bt / static_cast<double>(Lt)) : 0.0f;
  row_iptm[i] = (Lt > 0) ? static_cast<float>(sum_tm / static_cast<double>(Lt)) : 0.0f;
}

// Host wrapper launching all enabled Mosaic losses and accumulating gradients into d_dgram, d_plddt, d_pae.
inline StepMetrics compute_losses_and_grads(cudaStream_t stream,
                                            const float* d_dgram,    // [L, L, 64]
                                            const float* d_plddt,    // optional [L, dense, 50]
                                            const float* d_pae,      // optional [L, L, 64]
                                            const int* d_pb_slot,    // optional [L]
                                            const int* d_epitope,    // [E]
                                            int L,
                                            int Lb,
                                            int E,
                                            int dense,
                                            const LossConfig& cfg,
                                            float* d_ddgram,         // [L, L, 64] (zeroed by caller)
                                            float* d_dplddt,         // optional [L, dense, 50]
                                            float* d_dpae,           // optional [L, L, 64]
                                            float* d_scratch) {      // >= 6 * Lb floats
  StepMetrics m{};
  if (Lb <= 0) return m;

  float* d_bt = d_scratch;
  float* d_proxy = d_scratch + Lb;
  float* d_within = d_scratch + 2 * Lb;
  float* d_rg = d_scratch + 3 * Lb;
  float* d_helix = d_scratch + 4 * Lb;

  const int thr = 128;
  const int blk_lb = (Lb + thr - 1) / thr;

  // 1. BinderTargetContact (always run to compute distogram_iptm_proxy too)
  if (E > 0) {
    binder_target_contact_k<<<blk_lb, thr, 0, stream>>>(
        d_dgram, d_epitope, L, Lb, E, cfg.bt_max_d, cfg.bt_top_k, cfg.w_bt_contact,
        d_ddgram, d_bt, d_proxy);
  } else {
    cudaMemsetAsync(d_bt, 0, Lb * sizeof(float), stream);
    cudaMemsetAsync(d_proxy, 0, Lb * sizeof(float), stream);
  }

  // 2. WithinBinderContact
  within_binder_contact_k<<<blk_lb, thr, 0, stream>>>(
      d_dgram, L, Lb, cfg.within_max_d, cfg.within_min_sep, cfg.within_top_k,
      cfg.w_within_contact, d_ddgram, d_within);

  // 3. DistogramRadiusOfGyration (if enabled)
  if (cfg.w_rg != 0.0f) {
    rg_sum_d2_k<<<blk_lb, thr, 0, stream>>>(d_dgram, L, Lb, d_rg);
  } else {
    cudaMemsetAsync(d_rg, 0, Lb * sizeof(float), stream);
  }

  // 4. HelixLoss (if enabled and Lb > 3)
  if (cfg.w_helix != 0.0f && Lb > 3) {
    helix_fwd_k<<<blk_lb, thr, 0, stream>>>(d_dgram, L, Lb, cfg.helix_max_d, d_helix);
  } else {
    cudaMemsetAsync(d_helix, 0, Lb * sizeof(float), stream);
  }

  std::vector<float> h_buf(5 * Lb, 0.0f);
  cudaMemcpyAsync(h_buf.data(), d_scratch, 5 * Lb * sizeof(float), cudaMemcpyDeviceToHost, stream);
  cudaStreamSynchronize(stream);

  double bt_sum = 0.0, px_sum = 0.0, wb_sum = 0.0, rg_d2_sum = 0.0, hx_sum = 0.0;
  for (int i = 0; i < Lb; ++i) {
    bt_sum += h_buf[i];
    px_sum += h_buf[Lb + i];
    wb_sum += h_buf[2 * Lb + i];
    rg_d2_sum += h_buf[3 * Lb + i];
    if (i + 3 < Lb) hx_sum += h_buf[4 * Lb + i];
  }
  m.bt_contact = static_cast<float>(bt_sum / Lb);
  m.distogram_iptm_proxy = static_cast<float>(px_sum / Lb);
  m.within_contact = static_cast<float>(wb_sum / Lb);

  if (cfg.w_rg != 0.0f) {
    double mean_d2 = rg_d2_sum / static_cast<double>(static_cast<size_t>(Lb) * Lb);
    double rg = std::sqrt(mean_d2 + 1e-8);
    double rg_th = 2.38 * std::pow(static_cast<double>(Lb), 0.365);
    double diff = rg - rg_th;
    double rg_loss = (diff >= 0.0) ? diff : (std::exp(diff) - 1.0);
    double dloss_drg = (diff >= 0.0) ? 1.0 : std::exp(diff);
    float g_ed2 = static_cast<float>(cfg.w_rg * dloss_drg * (0.5 / rg) /
                                     static_cast<double>(static_cast<size_t>(Lb) * Lb));
    m.rg_loss = static_cast<float>(rg_loss);
    if (d_ddgram) {
      const size_t total = static_cast<size_t>(Lb) * Lb;
      rg_bwd_k<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
          d_dgram, L, Lb, g_ed2, d_ddgram);
    }
  }

  if (cfg.w_helix != 0.0f && Lb > 3) {
    double val = hx_sum / static_cast<double>(Lb - 3);
    double z = static_cast<double>(cfg.helix_target) - val;
    double hloss = (z >= 0.0) ? z : (std::exp(z) - 1.0);
    double dloss_dval = -((z >= 0.0) ? 1.0 : std::exp(z));
    float g_lp = static_cast<float>(cfg.w_helix * dloss_dval / static_cast<double>(Lb - 3));
    m.helix_loss = static_cast<float>(hloss);
    if (d_ddgram) {
      helix_bwd_k<<<blk_lb, thr, 0, stream>>>(d_dgram, L, Lb, cfg.helix_max_d, g_lp, d_ddgram);
    }
  }

  // 5. Confidence losses (if enabled and confidence logits provided)
  if (d_plddt && d_pae && cfg.needs_confidence()) {
    float* d_pl_row = d_scratch;
    float* d_wp_row = d_scratch + Lb;
    float* d_bp_row = d_scratch + 2 * Lb;
    float* d_ip_row = d_scratch + 3 * Lb;
    plddt_loss_k<<<blk_lb, thr, 0, stream>>>(
        d_plddt, d_pb_slot, Lb, dense, cfg.w_plddt, d_dplddt, d_pl_row);
    const double n_d0 = std::max(27.0, static_cast<double>(L));
    const float d0 = static_cast<float>(1.24 * std::cbrt(n_d0 - 15.0) - 1.8);
    pae_iptm_loss_k<<<blk_lb, thr, 0, stream>>>(
        d_pae, L, Lb, cfg.w_within_pae, cfg.w_bt_pae, cfg.w_iptm, d0,
        d_dpae, d_wp_row, d_bp_row, d_ip_row);
    std::vector<float> hc(4 * Lb, 0.0f);
    cudaMemcpyAsync(hc.data(), d_scratch, 4 * Lb * sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    double pl_s = 0.0, wp_s = 0.0, bp_s = 0.0, ip_s = 0.0;
    for (int i = 0; i < Lb; ++i) {
      pl_s += hc[i];
      wp_s += hc[Lb + i];
      bp_s += hc[2 * Lb + i];
      ip_s += hc[3 * Lb + i];
    }
    m.mean_plddt = static_cast<float>(pl_s / Lb);
    m.plddt_loss = -m.mean_plddt;
    m.within_pae = static_cast<float>(wp_s / Lb);
    m.bt_pae = static_cast<float>(bp_s / Lb);
    m.mean_iptm = static_cast<float>(ip_s / Lb);
    m.iptm_loss = -m.mean_iptm;
  }

  m.total_loss = cfg.w_bt_contact * m.bt_contact +
                 cfg.w_within_contact * m.within_contact +
                 cfg.w_rg * m.rg_loss +
                 cfg.w_helix * m.helix_loss +
                 cfg.w_plddt * m.plddt_loss +
                 cfg.w_within_pae * m.within_pae +
                 cfg.w_bt_pae * m.bt_pae +
                 cfg.w_iptm * m.iptm_loss;
  return m;
}

// Exact Euclidean projection onto probability simplex Δ^{K} (Duchi et al. 2008 / Condat 2016)
inline void project_simplex_1d(float* v, int K) {
  float u[32];
  for (int i = 0; i < K; ++i) u[i] = v[i];
  std::sort(u, u + K, [](float a, float b) { return a > b; });
  double cssv = 0.0;
  double theta = 0.0;
  for (int i = 0; i < K; ++i) {
    cssv += static_cast<double>(u[i]);
    double t = (cssv - 1.0) / static_cast<double>(i + 1);
    if (static_cast<double>(u[i]) - t > 0.0) {
      theta = t;
    }
  }
  for (int i = 0; i < K; ++i) {
    float val = static_cast<float>(static_cast<double>(v[i]) - theta);
    v[i] = (val > 0.0f) ? val : 0.0f;
  }
}

// Canonical Mosaic Gumbel-softmax initialization: x0 = softmax(scale * Gumbel(0, 1))
inline void init_gumbel_simplex(std::vector<float>& x, int Lb, int seed, float scale) {
  x.resize(static_cast<size_t>(Lb) * kNumAA);
  std::mt19937_64 rng(static_cast<uint64_t>(seed) * 6364136223846793005ULL + 1442695040888963407ULL);
  std::uniform_real_distribution<double> uni(1e-7, 1.0 - 1e-7);
  for (int i = 0; i < Lb; ++i) {
    double logits[kNumAA];
    double mx = -1e30;
    for (int k = 0; k < kNumAA; ++k) {
      double u = uni(rng);
      double g = -std::log(-std::log(u));
      logits[k] = static_cast<double>(scale) * g;
      if (logits[k] > mx) mx = logits[k];
    }
    double se = 0.0;
    for (int k = 0; k < kNumAA; ++k) se += std::exp(logits[k] - mx);
    for (int k = 0; k < kNumAA; ++k) {
      x[static_cast<size_t>(i) * kNumAA + k] = static_cast<float>(std::exp(logits[k] - mx) / se);
    }
  }
}

// One step of Mosaic's simplex_APGM:
//   g = g - mean(g, axis=-1)
//   if ||g||_2 > sqrt(Lb): g *= sqrt(Lb) / ||g||_2
//   v = x + momentum * (x - x_prev)
//   x_new = projection_simplex(scale * (v - stepsize * g))
inline float simplex_apgm_step(std::vector<float>& x,
                               std::vector<float>& x_prev,
                               const std::vector<float>& raw_grad,
                               int Lb,
                               float stepsize,
                               float scale,
                               float momentum) {
  const size_t N = static_cast<size_t>(Lb) * kNumAA;
  std::vector<float> g(N);
  double norm_sq = 0.0;
  for (int i = 0; i < Lb; ++i) {
    double mean = 0.0;
    for (int k = 0; k < kNumAA; ++k) mean += static_cast<double>(raw_grad[static_cast<size_t>(i) * kNumAA + k]);
    mean /= static_cast<double>(kNumAA);
    for (int k = 0; k < kNumAA; ++k) {
      double gk = static_cast<double>(raw_grad[static_cast<size_t>(i) * kNumAA + k]) - mean;
      g[static_cast<size_t>(i) * kNumAA + k] = static_cast<float>(gk);
      norm_sq += gk * gk;
    }
  }
  const double grad_norm = std::sqrt(norm_sq);
  const double max_norm = std::sqrt(static_cast<double>(Lb));
  const double clip_coef = (grad_norm > max_norm && grad_norm > 0.0) ? (max_norm / grad_norm) : 1.0;

  std::vector<float> x_next(N);
  for (int i = 0; i < Lb; ++i) {
    for (int k = 0; k < kNumAA; ++k) {
      size_t idx = static_cast<size_t>(i) * kNumAA + k;
      double v = static_cast<double>(x[idx]) +
                 static_cast<double>(momentum) * (static_cast<double>(x[idx]) - static_cast<double>(x_prev[idx]));
      double upd = static_cast<double>(scale) * (v - static_cast<double>(stepsize) * clip_coef * static_cast<double>(g[idx]));
      x_next[idx] = static_cast<float>(upd);
    }
    project_simplex_1d(x_next.data() + static_cast<size_t>(i) * kNumAA, kNumAA);
  }
  x_prev.swap(x);
  x.swap(x_next);
  return static_cast<float>(grad_norm);
}

inline std::string argmax_sequence(const std::vector<float>& x, int Lb) {
  std::string seq(Lb, 'A');
  for (int i = 0; i < Lb; ++i) {
    int best = 0;
    float best_v = x[static_cast<size_t>(i) * kNumAA];
    for (int k = 1; k < kNumAA; ++k) {
      float v = x[static_cast<size_t>(i) * kNumAA + k];
      if (v > best_v) {
        best_v = v;
        best = k;
      }
    }
    seq[i] = kAAAlphabet[best];
  }
  return seq;
}

}  // namespace losses
}  // namespace mosaic
}  // namespace vprot
