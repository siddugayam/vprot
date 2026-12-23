#pragma once
// Exact unified-memory FP64-accumulated Mosaic structure-prediction losses & simplex_APGM
// (BinderTargetContact, WithinBinderContact, DistogramRadiusOfGyration, HelixLoss,
//  DistogramIPTMProxy, PLDDTLoss, WithinBinderPAE, BinderTargetPAE, IPTMLoss)
// Operates zero-copy on MTLResourceStorageModeShared buffers with zero atomics & bitwise determinism.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "mosaic_engine.hpp"

namespace vprot {
namespace mosaic {
namespace losses {

constexpr int kDgramBins = 64;
constexpr int kPaeBins = 64;
constexpr int kPlddtBins = 50;

inline float dgram_bin_center(int b) {
  return 2.0f + static_cast<float>(b) * (20.0f / 63.0f);
}

inline float pae_bin_center(int b) {
  constexpr float step = 31.0f / 62.0f;
  return (b < 63) ? (b * step + 0.5f * step) : (62.0f * step + 1.5f * step);
}

inline float plddt_bin_center(int b) {
  return (static_cast<float>(b) + 0.5f) / 50.0f;
}

inline float contact_ce_fwd(const float* logits, float cutoff) {
  float mx = -1e30f;
  for (int b = 0; b < kDgramBins; ++b) mx = std::max(mx, logits[b]);
  double sum_exp = 0.0;
  for (int b = 0; b < kDgramBins; ++b) sum_exp += std::exp(static_cast<double>(logits[b] - mx));
  double lse = static_cast<double>(mx) + std::log(sum_exp);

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
      sum_in += std::exp(lsm - mx_in);
    }
  }
  double ce = 0.0;
  double inv_in = 1.0 / std::max(sum_in, 1e-30);
  for (int b = 0; b < kDgramBins; ++b) {
    if (dgram_bin_center(b) < cutoff) {
      double lsm = static_cast<double>(logits[b]) - lse;
      double px = std::exp(lsm - mx_in) * inv_in;
      ce += px * lsm;
    }
  }
  return static_cast<float>(ce);
}

inline void contact_ce_bwd(const float* logits, float cutoff, float g_ce, float* dlogits) {
  float mx = -1e30f;
  for (int b = 0; b < kDgramBins; ++b) mx = std::max(mx, logits[b]);
  double sum_exp = 0.0;
  for (int b = 0; b < kDgramBins; ++b) sum_exp += std::exp(static_cast<double>(logits[b] - mx));
  double lse = static_cast<double>(mx) + std::log(sum_exp);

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
      sum_in += std::exp(lsm - mx_in);
    }
  }
  double inv_in = 1.0 / std::max(sum_in, 1e-30);
  double ce = 0.0;
  for (int b = 0; b < kDgramBins; ++b) {
    if (dgram_bin_center(b) < cutoff) {
      double lsm = static_cast<double>(logits[b]) - lse;
      double px = std::exp(lsm - mx_in) * inv_in;
      ce += px * lsm;
    }
  }
  for (int b = 0; b < kDgramBins; ++b) {
    double lsm = static_cast<double>(logits[b]) - lse;
    double p = std::exp(lsm);
    double dlsm = 0.0;
    if (dgram_bin_center(b) < cutoff) {
      double px = std::exp(lsm - mx_in) * inv_in;
      dlsm = px * (1.0 + lsm - ce);
    }
    dlogits[b] += static_cast<float>(static_cast<double>(g_ce) * (dlsm - p));
  }
}

inline float contact_logp_fwd_bwd(const float* logits, float cutoff, float g_lp, float* dlogits) {
  float mx = -1e30f;
  for (int b = 0; b < kDgramBins; ++b) mx = std::max(mx, logits[b]);
  double sum_exp = 0.0;
  for (int b = 0; b < kDgramBins; ++b) sum_exp += std::exp(static_cast<double>(logits[b] - mx));
  double lse = static_cast<double>(mx) + std::log(sum_exp);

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
      sum_in += std::exp(lsm - mx_in);
    }
  }
  double lp = mx_in + std::log(std::max(sum_in, 1e-30));
  if (dlogits && g_lp != 0.0f) {
    double inv_in = 1.0 / std::max(sum_in, 1e-30);
    for (int b = 0; b < kDgramBins; ++b) {
      double lsm = static_cast<double>(logits[b]) - lse;
      double p = std::exp(lsm);
      double px = (dgram_bin_center(b) < cutoff) ? (std::exp(lsm - mx_in) * inv_in) : 0.0;
      dlogits[b] += static_cast<float>(static_cast<double>(g_lp) * (px - p));
    }
  }
  return static_cast<float>(lp);
}

inline StepMetrics compute_losses_and_grads_cpu(const float* dgram,
                                                const float* plddt_logits,
                                                const float* pae_logits,
                                                const int* pb_slot,
                                                const int* epitope,
                                                int L,
                                                int Lb,
                                                int E,
                                                int dense,
                                                const LossConfig& cfg,
                                                float* ddgram,
                                                float* dplddt_logits,
                                                float* dpae_logits) {
  StepMetrics m{};
  if (Lb <= 0) return m;

  // 1. BinderTargetContact + distogram_iptm_proxy
  double bt_sum = 0.0, px_sum = 0.0;
  if (E > 0) {
    constexpr int kMaxTop = 32;
    const int Keff = std::min(std::min(cfg.bt_top_k, E), kMaxTop);
    for (int i = 0; i < Lb; ++i) {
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
        float ce = contact_ce_fwd(lg, cfg.bt_max_d);

        float mx = -1e30f;
        for (int b = 0; b < kDgramBins; ++b) mx = std::max(mx, lg[b]);
        double se = 0.0, sin8 = 0.0;
        for (int b = 0; b < kDgramBins; ++b) {
          double ex = std::exp(static_cast<double>(lg[b] - mx));
          se += ex;
          if (dgram_bin_center(b) < 8.0f) sin8 += ex;
        }
        float p8 = static_cast<float>(sin8 / std::max(se, 1e-30));
        if (p8 > max_p8) max_p8 = p8;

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
      bt_sum += (-sum_top / static_cast<double>(Keff));
      px_sum += static_cast<double>(max_p8);

      if (ddgram && cfg.w_bt_contact != 0.0f) {
        const float g_ce = -cfg.w_bt_contact / static_cast<float>(Lb * Keff);
        for (int r = 0; r < Keff; ++r) {
          const int j = best_idx[r];
          if (j >= 0) {
            const size_t off = (static_cast<size_t>(i) * L + j) * kDgramBins;
            contact_ce_bwd(dgram + off, cfg.bt_max_d, g_ce, ddgram + off);
          }
        }
      }
    }
  }
  m.bt_contact = static_cast<float>(bt_sum / Lb);
  m.distogram_iptm_proxy = static_cast<float>(px_sum / Lb);

  // 2. WithinBinderContact
  double wb_sum = 0.0;
  {
    constexpr int kMaxTop = 64;
    const int Keff = std::min(std::min(cfg.within_top_k, Lb), kMaxTop);
    for (int i = 0; i < Lb; ++i) {
      float best_val[kMaxTop];
      int best_j[kMaxTop];
      for (int r = 0; r < Keff; ++r) {
        best_val[r] = -1e30f;
        best_j[r] = -1;
      }
      for (int j = 0; j < Lb; ++j) {
        const float* lg = dgram + (static_cast<size_t>(i) * L + j) * kDgramBins;
        float val = contact_ce_fwd(lg, cfg.within_max_d);
        if (std::abs(i - j) <= cfg.within_min_sep) val -= 30.0f;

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
      wb_sum += (-sum_top / static_cast<double>(Keff));

      if (ddgram && cfg.w_within_contact != 0.0f) {
        const float g_ce = -cfg.w_within_contact / static_cast<float>(Lb * Keff);
        for (int r = 0; r < Keff; ++r) {
          const int j = best_j[r];
          if (j >= 0) {
            const size_t off = (static_cast<size_t>(i) * L + j) * kDgramBins;
            contact_ce_bwd(dgram + off, cfg.within_max_d, g_ce, ddgram + off);
          }
        }
      }
    }
  }
  m.within_contact = static_cast<float>(wb_sum / Lb);

  // 3. DistogramRadiusOfGyration
  if (cfg.w_rg != 0.0f) {
    double rg_d2_sum = 0.0;
    for (int i = 0; i < Lb; ++i) {
      for (int j = 0; j < Lb; ++j) {
        if (i == j) continue;
        const float* lg = dgram + (static_cast<size_t>(i) * L + j) * kDgramBins;
        float mx = -1e30f;
        for (int b = 0; b < kDgramBins; ++b) mx = std::max(mx, lg[b]);
        double se = 0.0, ed2 = 0.0;
        for (int b = 0; b < kDgramBins; ++b) {
          double ex = std::exp(static_cast<double>(lg[b] - mx));
          double bc = static_cast<double>(dgram_bin_center(b));
          se += ex;
          ed2 += ex * (bc * bc);
        }
        rg_d2_sum += ed2 / std::max(se, 1e-30);
      }
    }
    double mean_d2 = rg_d2_sum / static_cast<double>(static_cast<size_t>(Lb) * Lb);
    double rg = std::sqrt(mean_d2 + 1e-8);
    double rg_th = 2.38 * std::pow(static_cast<double>(Lb), 0.365);
    double diff = rg - rg_th;
    double rg_loss = (diff >= 0.0) ? diff : (std::exp(diff) - 1.0);
    double dloss_drg = (diff >= 0.0) ? 1.0 : std::exp(diff);
    double g_ed2 = static_cast<double>(cfg.w_rg) * dloss_drg * (0.5 / rg) /
                   static_cast<double>(static_cast<size_t>(Lb) * Lb);
    m.rg_loss = static_cast<float>(rg_loss);
    if (ddgram) {
      for (int i = 0; i < Lb; ++i) {
        for (int j = 0; j < Lb; ++j) {
          if (i == j) continue;
          const size_t off = (static_cast<size_t>(i) * L + j) * kDgramBins;
          const float* lg = dgram + off;
          float* dlg = ddgram + off;
          float mx = -1e30f;
          for (int b = 0; b < kDgramBins; ++b) mx = std::max(mx, lg[b]);
          double se = 0.0, ed2 = 0.0;
          for (int b = 0; b < kDgramBins; ++b) {
            double ex = std::exp(static_cast<double>(lg[b] - mx));
            double bc = static_cast<double>(dgram_bin_center(b));
            se += ex;
            ed2 += ex * (bc * bc);
          }
          double inv_se = 1.0 / std::max(se, 1e-30);
          ed2 *= inv_se;
          for (int b = 0; b < kDgramBins; ++b) {
            double p = std::exp(static_cast<double>(lg[b] - mx)) * inv_se;
            double bc = static_cast<double>(dgram_bin_center(b));
            dlg[b] += static_cast<float>(g_ed2 * p * (bc * bc - ed2));
          }
        }
      }
    }
  }

  // 4. HelixLoss
  if (cfg.w_helix != 0.0f && Lb > 3) {
    double hx_sum = 0.0;
    for (int i = 0; i + 3 < Lb; ++i) {
      const size_t off = (static_cast<size_t>(i) * L + (i + 3)) * kDgramBins;
      hx_sum += static_cast<double>(contact_logp_fwd_bwd(dgram + off, cfg.helix_max_d, 0.0f, nullptr));
    }
    double val = hx_sum / static_cast<double>(Lb - 3);
    double z = static_cast<double>(cfg.helix_target) - val;
    double hloss = (z >= 0.0) ? z : (std::exp(z) - 1.0);
    double dloss_dval = -((z >= 0.0) ? 1.0 : std::exp(z));
    float g_lp = static_cast<float>(cfg.w_helix * dloss_dval / static_cast<double>(Lb - 3));
    m.helix_loss = static_cast<float>(hloss);
    if (ddgram) {
      for (int i = 0; i + 3 < Lb; ++i) {
        const size_t off = (static_cast<size_t>(i) * L + (i + 3)) * kDgramBins;
        contact_logp_fwd_bwd(dgram + off, cfg.helix_max_d, g_lp, ddgram + off);
      }
    }
  }

  // 5. Confidence losses (PLDDT, WithinBinderPAE, BinderTargetPAE, IPTM)
  if (plddt_logits && pae_logits && cfg.needs_confidence()) {
    double pl_s = 0.0, wp_s = 0.0, bp_s = 0.0, ip_s = 0.0;
    const int Lt = L - Lb;
    const int n_within = (Lb > 1) ? (Lb - 1) : 1;
    const double n_d0 = std::max(27.0, static_cast<double>(L));
    const double d0 = 1.24 * std::cbrt(n_d0 - 15.0) - 1.8;
    const double inv_d0_sq = 1.0 / (d0 * d0);

    for (int i = 0; i < Lb; ++i) {
      int slot = pb_slot ? pb_slot[i] : 0;
      if (slot < 0 || slot >= dense) slot = 0;
      const size_t poff = (static_cast<size_t>(i) * dense + slot) * kPlddtBins;
      const float* plg = plddt_logits + poff;
      float mx = -1e30f;
      for (int b = 0; b < kPlddtBins; ++b) mx = std::max(mx, plg[b]);
      double se = 0.0, ev = 0.0;
      for (int b = 0; b < kPlddtBins; ++b) {
        double ex = std::exp(static_cast<double>(plg[b] - mx));
        se += ex;
        ev += ex * static_cast<double>(plddt_bin_center(b));
      }
      double inv_se = 1.0 / std::max(se, 1e-30);
      ev *= inv_se;
      pl_s += ev;
      if (dplddt_logits && cfg.w_plddt != 0.0f) {
        float* dlg = dplddt_logits + poff;
        double g = -static_cast<double>(cfg.w_plddt) / static_cast<double>(Lb);
        for (int b = 0; b < kPlddtBins; ++b) {
          double p = std::exp(static_cast<double>(plg[b] - mx)) * inv_se;
          dlg[b] += static_cast<float>(g * p * (static_cast<double>(plddt_bin_center(b)) - ev));
        }
      }

      double sum_within = 0.0;
      for (int j = 0; j < Lb; ++j) {
        if (i == j) continue;
        const size_t off = (static_cast<size_t>(i) * L + j) * kPaeBins;
        const float* lg = pae_logits + off;
        float m2 = -1e30f;
        for (int b = 0; b < kPaeBins; ++b) m2 = std::max(m2, lg[b]);
        double se2 = 0.0, ev2 = 0.0;
        for (int b = 0; b < kPaeBins; ++b) {
          double ex = std::exp(static_cast<double>(lg[b] - m2));
          se2 += ex;
          ev2 += ex * static_cast<double>(pae_bin_center(b));
        }
        double inv_se2 = 1.0 / std::max(se2, 1e-30);
        ev2 *= inv_se2;
        sum_within += ev2;
        if (dpae_logits && cfg.w_within_pae != 0.0f) {
          float* dlg = dpae_logits + off;
          double g = static_cast<double>(cfg.w_within_pae) / static_cast<double>(Lb * n_within);
          for (int b = 0; b < kPaeBins; ++b) {
            double p = std::exp(static_cast<double>(lg[b] - m2)) * inv_se2;
            dlg[b] += static_cast<float>(g * p * (static_cast<double>(pae_bin_center(b)) - ev2));
          }
        }
      }
      wp_s += sum_within / static_cast<double>(n_within);

      double sum_bt = 0.0, sum_tm = 0.0;
      for (int j = Lb; j < L; ++j) {
        const size_t off = (static_cast<size_t>(i) * L + j) * kPaeBins;
        const float* lg = pae_logits + off;
        float m2 = -1e30f;
        for (int b = 0; b < kPaeBins; ++b) m2 = std::max(m2, lg[b]);
        double se2 = 0.0, ev_pae = 0.0, ev_tm = 0.0;
        for (int b = 0; b < kPaeBins; ++b) {
          double ex = std::exp(static_cast<double>(lg[b] - m2));
          double bc = static_cast<double>(pae_bin_center(b));
          double tm = 1.0 / (1.0 + bc * bc * inv_d0_sq);
          se2 += ex;
          ev_pae += ex * bc;
          ev_tm += ex * tm;
        }
        double inv_se2 = 1.0 / std::max(se2, 1e-30);
        ev_pae *= inv_se2;
        ev_tm *= inv_se2;
        sum_bt += ev_pae;
        sum_tm += ev_tm;
        if (dpae_logits && (cfg.w_bt_pae != 0.0f || cfg.w_iptm != 0.0f)) {
          float* dlg = dpae_logits + off;
          double g_pae = (Lt > 0) ? (static_cast<double>(cfg.w_bt_pae) / static_cast<double>(Lb * Lt)) : 0.0;
          double g_tm = (Lt > 0) ? (-static_cast<double>(cfg.w_iptm) / static_cast<double>(Lb * Lt)) : 0.0;
          for (int b = 0; b < kPaeBins; ++b) {
            double p = std::exp(static_cast<double>(lg[b] - m2)) * inv_se2;
            double bc = static_cast<double>(pae_bin_center(b));
            double tm = 1.0 / (1.0 + bc * bc * inv_d0_sq);
            dlg[b] += static_cast<float>(g_pae * p * (bc - ev_pae) + g_tm * p * (tm - ev_tm));
          }
        }
      }
      if (Lt > 0) {
        bp_s += sum_bt / static_cast<double>(Lt);
        ip_s += sum_tm / static_cast<double>(Lt);
      }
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
