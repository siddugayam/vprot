#pragma once

#include <memory>
#include <string>
#include <vector>

#include "ef2inv_featurizer.hpp"
#include "ef2inv_types.hpp"

namespace vprot::ef2inv {

struct Ef2InvVerifyOutput {
    std::vector<float> distogram_logits; // [T * T * B]
    std::vector<float> structure_grad;   // [L_b * 20]
    std::vector<float> plm_grad;         // [L_b * 20]
    Ef2InvStepLosses losses;
};

struct Ef2InvGradCheckReport {
    double struct_max_rel_err = 0.0;
    double struct_cos = 0.0;
    double plm_max_rel_err = 0.0;
    double plm_cos = 0.0;
    bool passed = false;
};

class Ef2InvEngine {
public:
    Ef2InvEngine();
    ~Ef2InvEngine();
    Ef2InvEngine(const Ef2InvEngine&) = delete;
    Ef2InvEngine& operator=(const Ef2InvEngine&) = delete;

    // Load packed CUDW v1 ESMC + ESMFold2-Experimental weights (plus optional second replicate).
    void load_weights(const std::string& esmc_cudw,
                      const std::string& ef2_cudw,
                      const std::string& ef2_alt_cudw = "",
                      bool fast_mode = true);

    const Ef2InvModelInfo& info() const;
    bool vmm_active() const;
    double vmm_mapped_mb() const;
    double trim_scratch();

    // Run one forward+backward step for a fixed target+binder, given explicit logits,
    // temperature, hotspots, and explicit PLM masks [n_passes * L_b] (for exact oracle parity).
    void verify_step(const std::string& target_seq,
                     const std::string& binder_argmax_seq,
                     const std::vector<float>& logits,
                     float temperature,
                     const std::vector<int>& hotspot_idx,
                     const std::vector<uint8_t>& plm_masks,
                     int n_passes,
                     int num_loops,
                     float lm_dropout,
                     bool compat_drop_rope_grad,
                     const Ef2InvLossWeights& lw,
                     Ef2InvVerifyOutput& out,
                     int replicate_idx = 0);

    // Run central finite-difference gradient check on GPU for both structure_grad and plm_grad.
    Ef2InvGradCheckReport run_gradcheck(const std::string& target_seq,
                                        const std::string& binder_seq,
                                        const std::vector<float>& logits,
                                        float temperature,
                                        const std::vector<int>& hotspot_idx,
                                        const std::vector<uint8_t>& plm_masks,
                                        int n_passes,
                                        int num_loops,
                                        bool compat_drop_rope_grad,
                                        const Ef2InvLossWeights& lw,
                                        int n_probe_coords = 12,
                                        float eps = 1e-3f);

    // Full cosine-temperature SGD binder design loop (minibinder or antibody CDR grafting).
    Ef2InvDesignResult design(const Ef2InvDesignParams& params,
                              const Ef2InvLossWeights& lw = Ef2InvLossWeights{},
                              const std::vector<float>* init_logits_override = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace vprot::ef2inv
