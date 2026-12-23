#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace vprot {
namespace mosaic {

constexpr int kNumAA = 20;
constexpr const char* kAAAlphabet = "ARNDCQEGHILKMFPSTWYV";
constexpr const char* kDefaultBarstarSeq =
    "KKAVINGEQIRSISDLHQTLKKELALPEYYGENLDALWDALTGWVEYPLVLEWRQFEQSKQLTENGAESVLQVFREAKAEGADITIILS";

struct ModelInfo {
  std::string family;
  std::string bundle_dir;
  int msa_blocks = 0;
  int pairformer_blocks = 0;
  int pair_dim = 0;
  int single_dim = 0;
  int msa_dim = 0;
  int target_feat_dim = 0;
  int distogram_bins = 64;
  int confidence_blocks = 0;
  bool has_confidence = false;
  bool atom_only = false;
  size_t total_params = 0;
  bool loaded = false;
};

struct LossConfig {
  float w_bt_contact = 2.0f;       // BinderTargetContact (default 2.0 per Mosaic Boltz-2 notebook)
  float w_within_contact = 1.0f;   // WithinBinderContact (default 1.0)
  float w_rg = 0.0f;               // DistogramRadiusOfGyration
  float w_helix = 0.0f;            // HelixLoss (i, i+3)
  float w_plddt = 0.0f;            // PLDDTLoss (requires ConfidenceHead)
  float w_within_pae = 0.0f;       // WithinBinderPAE (requires ConfidenceHead)
  float w_bt_pae = 0.0f;           // BinderTargetPAE (requires ConfidenceHead)
  float w_iptm = 0.0f;             // IPTMLoss / IPSAE (requires ConfidenceHead)

  float bt_max_d = 20.0f;
  int bt_top_k = 3;
  float within_max_d = 14.0f;
  int within_min_sep = 8;
  int within_top_k = 25;
  float helix_max_d = 6.0f;
  float helix_target = -2.0f;

  bool needs_confidence() const {
    return (w_plddt > 0.0f || w_within_pae > 0.0f || w_bt_pae > 0.0f || w_iptm > 0.0f);
  }
};

struct StepMetrics {
  float total_loss = 0.0f;
  float bt_contact = 0.0f;
  float within_contact = 0.0f;
  float rg_loss = 0.0f;
  float helix_loss = 0.0f;
  float plddt_loss = 0.0f;
  float within_pae = 0.0f;
  float bt_pae = 0.0f;
  float iptm_loss = 0.0f;
  float distogram_iptm_proxy = 0.0f;
  float mean_plddt = 0.0f;
  float mean_iptm = 0.0f;
  float grad_norm = 0.0f;
  double fwd_ms = 0.0;
  double bwd_ms = 0.0;
};

struct DesignConfig {
  std::string target_sequence = kDefaultBarstarSeq;
  int binder_length = 80;
  std::vector<int> epitope_0based;  // empty => all target residues
  int recycles = 1;                 // Boltz-2 canonical: 1 recycle (= 2 trunk passes, grad on last)
  int seed = 0;

  // Stage 1 (canonical Mosaic Boltz-2: 75 steps, stepsize=0.1, scale=1.0, momentum=0.0)
  int steps1 = 75;
  float stepsize1 = 0.1f;
  float scale1 = 1.0f;
  float momentum1 = 0.0f;

  // Stage 2 (canonical Mosaic Boltz-2: 50 steps, stepsize=0.5, scale=1.5, momentum=0.0)
  int steps2 = 50;
  float stepsize2 = 0.5f;
  float scale2 = 1.5f;
  float momentum2 = 0.0f;

  float x0_gumbel_scale = 0.5f;
  LossConfig loss{};
  std::string out_dir;
  bool verbose = false;
};

struct DesignResult {
  std::string binder_sequence;
  std::string target_sequence;
  float best_loss = 0.0f;
  float final_loss = 0.0f;
  StepMetrics best_metrics{};
  StepMetrics final_metrics{};
  int steps_completed = 0;
  double elapsed_ms = 0.0;
  std::vector<float> best_pssm;  // [binder_length * 20]
};

struct VerifyReport {
  double trunk_pair_rel_rms = 0.0;
  double trunk_single_rel_rms = 0.0;
  double distogram_rel_rms = 0.0;
  double loss_fd_max_rel_err = 0.0;
  double pssm_grad_cosine = 0.0;
  double pssm_grad_max_abs_err = 0.0;
  uint64_t det_diff_bits = 0;
  double bf16_grad_cosine = 0.0;
  bool passed = false;
};

struct BenchReport {
  int binder_length = 0;
  int target_length = 0;
  int total_tokens = 0;
  int recycles = 1;
  bool fast_bf16 = true;
  int iters = 0;
  double mean_step_ms = 0.0;
  double mean_fwd_ms = 0.0;
  double mean_bwd_ms = 0.0;
  double vmm_mapped_mb = 0.0;
};

struct VmmStats {
  bool active = false;
  size_t mapped_bytes = 0;
  size_t high_bytes = 0;
  size_t reserved_bytes = 0;
};

// Parse 1-based epitope spec like "12,15,40-48" into sorted unique 0-based indices within [0, target_len).
std::vector<int> parse_epitope_spec(const std::string& spec, int target_len);

// Projection onto probability simplex Δ^{K} (exact Euclidean projection, Condat / Duchi et al.).
void project_simplex_rows_host(float* x, int rows, int K);

class MosaicEngine {
 public:
  MosaicEngine();
  ~MosaicEngine();
  MosaicEngine(const MosaicEngine&) = delete;
  MosaicEngine& operator=(const MosaicEngine&) = delete;

  void load_bundle(const std::string& bundle_dir, const std::string& family = "boltz2");
  ModelInfo info() const;

  void set_precision(bool fast_bf16);
  bool fast_bf16() const;
  void set_deterministic(bool det);
  bool deterministic() const;

  // Prepare reusable static features for a (binder_length, target_sequence, epitope) complex.
  void prepare_complex(int binder_length,
                       const std::string& target_sequence,
                       const std::vector<int>& epitope_0based = {});

  // Evaluate trunk + losses + exact backward wrt continuous binder PSSM x_binder [Lb, 20].
  // Also optionally outputs distogram logits [L, L, 64] on host if out_distogram_host != nullptr.
  StepMetrics eval_loss_and_grad(const float* h_x_binder,
                                 int recycles,
                                 const LossConfig& loss_cfg,
                                 float* h_grad_binder,
                                 float* out_distogram_host = nullptr);

  // Run full 2-stage simplex_APGM minibinder design.
  DesignResult design(const DesignConfig& cfg);

  // Run strict FP32 parity vs colabfold-cuda runTrunk<float>, finite-diff gradcheck, determinism, BF16 check.
  VerifyReport verify(int binder_length = 24,
                      const std::string& target_seq = "",
                      int recycles = 1,
                      bool check_bf16 = true);

  // Benchmark forward+backward step latency.
  BenchReport bench(int binder_length = 80,
                    const std::string& target_seq = kDefaultBarstarSeq,
                    int recycles = 1,
                    int warmup = 1,
                    int iters = 3);

  // Unmap physical VMM arena pages; returns reclaimed bytes.
  size_t trim();
  VmmStats vmm_stats() const;

 private:
  friend struct FfiBridge;
  struct Impl;
  Impl* impl_ = nullptr;
};

// Process-global engine for Tier A XLA FFI custom calls (`vprot/design/mosaic/_core*.so`).
MosaicEngine& global_ffi_engine();

// XLA FFI handler symbols (returned as void* for nanobind capsule wrapping).
void* get_mosaic_af3_fwd_ffi_handler();
void* get_mosaic_af3_bwd_ffi_handler();

}  // namespace mosaic
}  // namespace vprot
