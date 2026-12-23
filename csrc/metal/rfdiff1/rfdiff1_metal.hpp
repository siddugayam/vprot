#pragma once

#include "contig_map.hpp"
#include "cudw_reader.hpp"
#include "rfdiff_metal.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace vprot {
namespace rfdiff1 {

// Auto-detect RFdiffConfig dimensions (d_t1d, d_t2d, block counts, widths) from a CUDW v1 header.
rfantibody::RFdiffConfig detect_rfdiff1_config(const std::string& cudw_path);

// Register embedded RFdiff1 MSL shader on a MetalContext (MTLMathModeSafe when exact_math=true).
void register_rfdiff1_metal_shaders(metal::MetalContext& ctx, bool exact_math);

// Compute general d_t2d-channel t2d (44-dim standard RFdiffusion1, zero-padded if d_t2d > 44) on Metal.
void compute_xyz_to_t2d_general_metal(metal::MetalContext& ctx,
                                      const metal::MetalSlice& d_xyz_bb,  // [L, 3, 3]
                                      const metal::MetalSlice& d_t2d_out, // [L, L, d_t2d]
                                      int L,
                                      int d_t2d,
                                      metal::MetalArena& scratch);

struct RFdiff1TrajectoryOutput {
    std::vector<float> final_bb; // [L, 3, 3]
    std::vector<float> plddt;    // [L]
    float mean_plddt = 0.0f;
};

class RFdiff1Engine {
public:
    RFdiff1Engine();
    ~RFdiff1Engine();

    RFdiff1Engine(const RFdiff1Engine&) = delete;
    RFdiff1Engine& operator=(const RFdiff1Engine&) = delete;

    void load_weights(const std::string& cudw_path, bool fast_mode = true);

    void set_fast_mode(bool enabled);
    bool fast_mode() const { return engine_.fast_mode(); }

    const rfantibody::RFdiffConfig& config() const { return engine_.config(); }
    metal::MetalContext& ctx() { return engine_.ctx(); }
    metal::MetalMemStats vmm_stats() const { return engine_.vmm_stats(); }
    std::string device_name() const { return engine_.device_name(); }
    size_t trim_scratch();

    // Single denoising step (exact FP32 with MTLMathModeSafe or fast FP16 MPS).
    rfantibody::RFdiffStepOutput forward_step(const rfantibody::RFdiffStepInputs& in,
                                              bool use_cuda_graph = false,
                                              const rfantibody::RFdiffDebugDump* debug = nullptr) {
        return engine_.forward_step(in, use_cuda_graph, debug);
    }

    // Full T-step general RFdiffusion v1 SelfConditioning trajectory.
    RFdiff1TrajectoryOutput sample_trajectory(const float* xyz_init_bb,      // [L, 3, 3]
                                              const float* seq_init_onehot,  // [L, 22]
                                              const int32_t* idx_rf,         // [L]
                                              const uint8_t* diffusion_mask, // [L] (1 = fixed motif/target, 0 = diffused)
                                              const float* hotspots,         // [L] or nullptr
                                              int L,
                                              const rfantibody::ReverseDiffuserParams& diff_params,
                                              uint64_t seed,
                                              bool use_cuda_graph = true);

private:
    void ensure_t2d_buffers(int L, int d_t2d);
    size_t free_t2d_buffers();

    rfantibody::RFdiffAbEngine engine_;
    bool rf1_shaders_loaded_ = false;
    bool rf1_shaders_exact_ = true;

    metal::MetalArena t2d_arena_;
    int t2d_cap_L_ = 0;
    int t2d_cap_D_ = 0;
    size_t t2d_base_offset_ = 0;
    metal::MetalSlice d_px0_tmp_{};
    metal::MetalSlice d_t2d_tmp_{};
};

}  // namespace rfdiff1
}  // namespace vprot
