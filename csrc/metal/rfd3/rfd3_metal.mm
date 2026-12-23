#include "rfd3_metal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>

namespace vprot {
namespace metal {
extern const char* RFD3_METAL_MSL;
}  // namespace metal
}  // namespace vprot

namespace vprot {
namespace rfd3 {

using namespace vprot::metal;

namespace {

// ============================================================================
// Constant Parameter Structs (ABI-matched to rfd3_metal.metal)
// ============================================================================

struct Rfd3ElemParams {
    uint64_t total;
    uint64_t stride;
};

struct Rfd3NormParams {
    uint32_t rows;
    uint32_t cols;
    int32_t has_weight;
    int32_t pad;
};

struct Rfd3OuterSumParams {
    int32_t N;
    int32_t C;
};

struct Rfd3TokZToPllParams {
    int32_t L;
    int32_t I;
    int32_t C;
    int32_t pad;
};

struct Rfd3Concat2Params {
    uint64_t rows;
    uint32_t D;
    uint32_t pad;
};

struct Rfd3RpeParams {
    int32_t I;
    int32_t has_cyclic;
    int32_t cyclic_asym_id;
    int32_t cyclic_length;
};

struct Rfd3PosPairParams {
    int32_t N;
    int32_t C;
    int32_t has_extra_ok;
    int32_t pad;
};

struct Rfd3MotifDistParams {
    int32_t L;
    int32_t pad;
};

struct Rfd3PairPoolParams {
    int32_t L;
    int32_t I;
};

struct Rfd3GatherTokAtomParams {
    int32_t L;
    int32_t C;
};

struct Rfd3GatherCaParams {
    int32_t B;
    int32_t L;
    int32_t I;
    int32_t pad;
};

struct Rfd3DteConcatParams {
    int32_t B;
    int32_t I;
    int32_t has_x_self;
    int32_t pad;
};

struct Rfd3TimeParams {
    int32_t B;
    int32_t N;
    int32_t C;
    float t_scalar;
};

struct Rfd3ScatterMeanParams {
    int32_t B;
    int32_t L;
    int32_t I;
    int32_t C;
};

struct Rfd3GcaParams {
    int32_t B;
    int32_t I;
    int32_t L;
    int32_t pad;
};

struct Rfd3SparseIdxParams {
    int32_t B;
    int32_t N;
    int32_t K;
    int32_t n_seq_neigh;
    int32_t k_intra;
    int32_t k_inter;
};

struct Rfd3AttnParams {
    int32_t B;
    int32_t N;
    int32_t K;
    int32_t pad;
};

struct Rfd3SeqDecodeParams {
    int32_t B;
    int32_t I;
};

struct Rfd3NoiseParams {
    uint64_t seed;
    int32_t B;
    int32_t L;
    float scale;
    uint32_t step_id;
};

struct Rfd3EdmUpdateParams {
    int32_t B;
    int32_t L;
    int32_t L_ref;
    int32_t has_ref;
    float t_hat;
    float d_t;
    float step_scale;
    float cfg_scale;
};

struct Rfd3StripCoordsParams {
    int32_t B;
    int32_t L;
    int32_t L_ref;
    int32_t pad;
};

struct Rfd3SymParams {
    int32_t B;
    int32_t L;
    int32_t do_com_center;
    int32_t pad;
};

// ============================================================================
// Host Helpers (exact match to CUDA rfd3_engine.cu)
// ============================================================================

inline bool slices_alias(const MetalSlice& a, const MetalSlice& b) {
    return a.mtl_buf == b.mtl_buf && a.offset == b.offset;
}

std::vector<uint8_t> compute_build_index_mask_host(const std::vector<int32_t>& tok_idx,
                                                   int n_seq_neighbours,
                                                   int k_max,
                                                   const std::vector<int32_t>& chain_id,
                                                   const std::vector<uint8_t>& unidx_pair_mask,
                                                   int I_unidx) {
    const int L = static_cast<int>(tok_idx.size());
    k_max = std::min(k_max, L);
    int I = 0;
    for (int t : tok_idx) I = std::max(I, t + 1);

    std::vector<int> n_atoms_per_tok(I, 0);
    for (int l = 0; l < L; ++l) n_atoms_per_tok[tok_idx[l]]++;

    std::vector<uint8_t> mask(static_cast<size_t>(L) * L, 0);
    const int half_k = k_max / 2;
    for (int i = 0; i < L; ++i) {
        int ti = tok_idx[i];
        size_t row = static_cast<size_t>(i) * L;
        for (int j = 0; j < L; ++j) {
            if (std::abs(ti - tok_idx[j]) <= n_seq_neighbours && std::abs(i - j) <= half_k) {
                mask[row + j] = 1;
            }
        }
    }

    std::vector<int> n_q_per_tok(static_cast<size_t>(L) * I, 0);
    for (int i = 0; i < L; ++i) {
        size_t row = static_cast<size_t>(i) * L;
        size_t qrow = static_cast<size_t>(i) * I;
        for (int j = 0; j < L; ++j) {
            if (mask[row + j]) {
                n_q_per_tok[qrow + tok_idx[j]]++;
            }
        }
    }

    std::vector<int> n_atoms_full(static_cast<size_t>(I) * I, 0);
    for (int i = 0; i < L; ++i) {
        int ti = tok_idx[i];
        size_t qrow = static_cast<size_t>(i) * I;
        size_t frow = static_cast<size_t>(ti) * I;
        for (int tj = 0; tj < I; ++tj) {
            if (n_q_per_tok[qrow + tj] == n_atoms_per_tok[tj]) {
                n_atoms_full[frow + tj]++;
            }
        }
    }

    for (int i = 0; i < L; ++i) {
        int ti = tok_idx[i];
        int ci = chain_id[i];
        size_t row = static_cast<size_t>(i) * L;
        size_t frow = static_cast<size_t>(ti) * I;
        for (int j = 0; j < L; ++j) {
            if (!mask[row + j]) continue;
            int tj = tok_idx[j];
            bool full_ok = (n_atoms_full[frow + tj] == n_atoms_per_tok[ti]);
            bool same_ch = (ci == chain_id[j]);
            bool base_ok = (unidx_pair_mask[static_cast<size_t>(tj) * I_unidx + ti] == 0);
            mask[row + j] = (full_ok && same_ch && base_ok) ? 1 : 0;
        }
    }
    return mask;
}

std::vector<uint8_t> compute_base_mask_host(const std::vector<int32_t>& tok_idx,
                                            const std::vector<uint8_t>& unidx_pair_mask,
                                            int I_unidx) {
    const int L = static_cast<int>(tok_idx.size());
    std::vector<uint8_t> mask(static_cast<size_t>(L) * L, 1);
    for (int i = 0; i < L; ++i) {
        int ti = tok_idx[i];
        size_t row = static_cast<size_t>(i) * L;
        for (int j = 0; j < L; ++j) {
            int tj = tok_idx[j];
            mask[row + j] = (unidx_pair_mask[static_cast<size_t>(tj) * I_unidx + ti] == 0) ? 1 : 0;
        }
    }
    return mask;
}

std::vector<float> build_af3_noise_schedule(const Rfd3SamplerConfig& scfg) {
    int n = std::max(2, scfg.num_timesteps);
    std::vector<float> sched;
    sched.reserve(n);
    double s_max_inv_p = std::pow(static_cast<double>(scfg.s_max), 1.0 / scfg.p);
    double s_min_inv_p = std::pow(static_cast<double>(scfg.s_min), 1.0 / scfg.p);
    for (int i = 0; i < n; ++i) {
        double t = scfg.min_t + (scfg.max_t - scfg.min_t) * static_cast<double>(i) / static_cast<double>(n - 1);
        double val = static_cast<double>(scfg.sigma_data) *
                     std::pow(s_max_inv_p + t * (s_min_inv_p - s_max_inv_p), static_cast<double>(scfg.p));
        sched.push_back(static_cast<float>(val));
    }
    if (scfg.partial_diffusion && scfg.partial_t > 0.0f) {
        std::vector<float> filtered;
        for (float v : sched) {
            if (v <= scfg.partial_t) filtered.push_back(v);
        }
        if (filtered.size() >= 2) {
            sched = std::move(filtered);
        } else {
            sched = {sched.back(), sched.back()};
        }
    }
    return sched;
}

}  // namespace

// ============================================================================
// Rfd3WeightsMetal
// ============================================================================

void Rfd3WeightsMetal::load(const std::string& cudw_path, bool build_f16_shadow) {
    slab_.load(cudw_path);
    if (build_f16_shadow) {
        slab_.build_f16_shadow();
    }
    bind_all_weights();
}

MetalSlice Rfd3WeightsMetal::get_f32(const std::string& name, const std::vector<int64_t>& exp_shape) const {
    const auto& tv = slab_.get(name);
    if (tv.shape != exp_shape) {
        throw std::runtime_error("Shape mismatch for RFD3 tensor: " + name);
    }
    return tv.slice;
}

LinearW Rfd3WeightsMetal::get_linear(const std::string& prefix, int out_d, int in_d, bool has_bias) const {
    LinearW lw;
    std::string w_name = prefix + ".weight";
    lw.w_f32 = get_f32(w_name, {out_d, in_d});
    if (slab_.has_f16()) {
        lw.w_f16 = slab_.f16(w_name);
    }
    lw.out_dim = out_d;
    lw.in_dim = in_d;
    if (has_bias) {
        lw.bias = get_f32(prefix + ".bias", {out_d});
    }
    return lw;
}

TransitionW Rfd3WeightsMetal::get_transition(const std::string& p, int c, int n) const {
    TransitionW t;
    t.ln_w = get_f32(p + ".layer_norm_1.weight", {c});
    t.linear_1 = get_linear(p + ".linear_1", n * c, c, false);
    t.linear_2 = get_linear(p + ".linear_2", n * c, c, false);
    t.linear_3 = get_linear(p + ".linear_3", c, n * c, false);
    return t;
}

AdaLnW Rfd3WeightsMetal::get_adaln(const std::string& p, int c_a, int c_s) const {
    AdaLnW a;
    a.ln_s_w = get_f32(p + ".ln_s.weight", {c_s});
    a.to_gain = get_linear(p + ".to_gain.0", c_a, c_s, true);
    a.to_bias = get_linear(p + ".to_bias", c_a, c_s, false);
    return a;
}

CondTransitionW Rfd3WeightsMetal::get_cond_transition(const std::string& p, int c_a, int c_s) const {
    CondTransitionW t;
    t.ada_ln = get_adaln(p + ".ada_ln", c_a, c_s);
    t.linear_1 = get_linear(p + ".linear_1", 2 * c_a, c_a, false);
    t.linear_2 = get_linear(p + ".linear_2", 2 * c_a, c_a, false);
    t.linear_3 = get_linear(p + ".linear_3", c_a, 2 * c_a, false);
    t.linear_out_proj = get_linear(p + ".linear_output_project.0", c_a, c_s, true);
    return t;
}

GcaW Rfd3WeightsMetal::get_gca(const std::string& p, int c_q, int c_kv) const {
    GcaW g;
    g.ln_q_w = get_f32(p + ".ln_q.weight", {c_q});
    g.ln_kv_w = get_f32(p + ".ln_kv.weight", {c_kv});
    g.to_q = get_linear(p + ".to_q", 128, c_q, false);
    g.to_k = get_linear(p + ".to_k", 128, c_kv, false);
    g.to_v = get_linear(p + ".to_v", 128, c_kv, false);
    g.to_g = get_linear(p + ".to_g.0", 128, c_q, false);
    g.q_norm_w = get_f32(p + ".q_norm.weight", {128});
    g.k_norm_w = get_f32(p + ".k_norm.weight", {128});
    g.to_out = get_linear(p + ".to_out.0", c_q, 128, true);
    return g;
}

DowncastW Rfd3WeightsMetal::get_downcast(const std::string& p, int c_q, int c_kv, int c_s) const {
    DowncastW d;
    d.gca = get_gca(p + ".gca", c_q, c_kv);
    d.has_process_s = (c_s > 0);
    if (c_s > 0) {
        d.proc_s_ln = get_f32(p + ".process_s.0.weight", {c_s});
        d.proc_s_lin = get_linear(p + ".process_s.1", c_q, c_s, false);
    }
    return d;
}

PairformerBlockW Rfd3WeightsMetal::get_pairformer(const std::string& p) const {
    PairformerBlockW b;
    b.z_transition = get_transition(p + ".z_transition", kCz, 4);
    b.s_transition = get_transition(p + ".s_transition", kCs, 4);
    std::string apb = p + ".attention_pair_bias";
    b.attn_ln_0 = get_f32(apb + ".ln_0.weight", {kCz});
    b.attn_ln_1 = get_f32(apb + ".ln_1.weight", {kCs});
    b.to_q = get_linear(apb + ".to_q", kCs, kCs, true);
    b.to_k = get_linear(apb + ".to_k", kCs, kCs, false);
    b.to_k_ln = get_f32(apb + ".to_k.ln.weight", {kCs});
    b.to_v = get_linear(apb + ".to_v", kCs, kCs, false);
    b.to_v_ln = get_f32(apb + ".to_v.ln.weight", {kCs});
    b.to_b = get_linear(apb + ".to_b", 16, kCz, false);
    b.to_g = get_linear(apb + ".to_g.0", kCs, kCs, false);
    b.to_a = get_linear(apb + ".to_a", kCs, kCs, false);
    return b;
}

LocalAttnBlockW Rfd3WeightsMetal::get_local_attn_block(const std::string& p, int c_a, int c_s, int c_pair, int n_head) const {
    LocalAttnBlockW b;
    std::string apb = p + ".attention_pair_bias";
    b.ada_ln_1 = get_adaln(apb + ".ada_ln_1", c_a, c_s);
    b.to_q = get_linear(apb + ".to_q", c_a, c_a, false);
    b.to_k = get_linear(apb + ".to_k", c_a, c_a, false);
    b.to_v = get_linear(apb + ".to_v", c_a, c_a, false);
    b.to_g = get_linear(apb + ".to_g.0", c_a, c_a, false);
    b.to_b = get_linear(apb + ".to_b", n_head, c_pair, false);
    b.ln_q = get_f32(apb + ".ln_q.weight", {c_a});
    b.ln_k = get_f32(apb + ".ln_k.weight", {c_a});
    b.to_o = get_linear(apb + ".to_o", c_a, c_a, false);
    b.linear_out_proj = get_linear(apb + ".linear_output_project.0", c_a, c_s, true);
    b.transition = get_cond_transition(p + ".transition_block", c_a, c_s);
    return b;
}

Atom1dEmbedderW Rfd3WeightsMetal::get_atom_1d(const std::string& p, int out_c) const {
    Atom1dEmbedderW e;
    std::string b = p + ".embedders.";
    e.ref_atom_name_chars = get_linear(b + "ref_atom_name_chars", out_c, 256, false);
    e.ref_element = get_linear(b + "ref_element", out_c, 128, false);
    e.ref_charge = get_linear(b + "ref_charge", out_c, 1, false);
    e.ref_mask = get_linear(b + "ref_mask", out_c, 1, false);
    e.ref_is_motif_fixed_coord = get_linear(b + "ref_is_motif_atom_with_fixed_coord", out_c, 1, false);
    e.ref_is_motif_unindexed = get_linear(b + "ref_is_motif_atom_unindexed", out_c, 1, false);
    e.has_zero_occupancy = get_linear(b + "has_zero_occupancy", out_c, 1, false);
    e.ref_pos = get_linear(b + "ref_pos", out_c, 3, false);
    e.ref_atomwise_rasa = get_linear(b + "ref_atomwise_rasa", out_c, 3, false);
    e.active_donor = get_linear(b + "active_donor", out_c, 1, false);
    e.active_acceptor = get_linear(b + "active_acceptor", out_c, 1, false);
    e.is_atom_level_hotspot = get_linear(b + "is_atom_level_hotspot", out_c, 1, false);
    return e;
}

void Rfd3WeightsMetal::bind_all_weights() {
    const std::string ti = "token_initializer.";
    ti_token_1d.ref_motif_token_type = get_linear(ti + "token_1d_embedder.embedders.ref_motif_token_type", kCs, 3, false);
    ti_token_1d.restype = get_linear(ti + "token_1d_embedder.embedders.restype", kCs, 32, false);
    ti_token_1d.ref_plddt = get_linear(ti + "token_1d_embedder.embedders.ref_plddt", kCs, 1, false);
    ti_token_1d.is_non_loopy = get_linear(ti + "token_1d_embedder.embedders.is_non_loopy", kCs, 1, false);
    ti_atom_1d_1 = get_atom_1d(ti + "atom_1d_embedder_1", kCs);
    ti_atom_1d_2 = get_atom_1d(ti + "atom_1d_embedder_2", kCAtom);

    ti_trans_post_token = get_transition(ti + "transition_post_token", kCs, 2);
    ti_downcast_atom = get_downcast(ti + "downcast_atom", kCs, kCs, 0);
    ti_trans_post_atom = get_transition(ti + "transition_post_atom", kCs, 2);
    ti_proc_s_init_ln = get_f32(ti + "process_s_init.0.weight", {kCs});
    ti_proc_s_init_lin = get_linear(ti + "process_s_init.1", kCs, kCs, false);

    ti_to_z_init_i = get_linear(ti + "to_z_init_i", kCz, kCs, false);
    ti_to_z_init_j = get_linear(ti + "to_z_init_j", kCz, kCs, false);
    ti_rpe1 = get_linear(ti + "relative_position_encoding.linear", kCz, kRpeInDim, false);
    ti_rpe2 = get_linear(ti + "relative_position_encoding2.linear", kCz, kRpeInDim, false);
    ti_proc_token_bonds = get_linear(ti + "process_token_bonds", kCz, 1, false);
    ti_ref_pos_tok_inv_dist = get_linear(ti + "ref_pos_embedder_tok.process_inverse_dist", kCz, 1, false);
    ti_ref_pos_tok_valid_mask = get_linear(ti + "ref_pos_embedder_tok.process_valid_mask", kCz, 1, false);
    for (int b = 0; b < kInitPairformerBlocks; ++b) {
        ti_pairformer[b] = get_pairformer(ti + "transformer_stack." + std::to_string(b));
    }
    ti_proc_z_init_ln = get_f32(ti + "process_z_init.0.weight", {2 * kCz});
    ti_proc_z_init_lin = get_linear(ti + "process_z_init.1", kCz, 2 * kCz, false);
    ti_trans_1[0] = get_transition(ti + "transition_1.0", kCz, 2);
    ti_trans_1[1] = get_transition(ti + "transition_1.1", kCz, 2);

    ti_proc_s_trunk_ln = get_f32(ti + "process_s_trunk.0.weight", {kCs});
    ti_proc_s_trunk_lin = get_linear(ti + "process_s_trunk.1", kCAtom, kCs, false);
    ti_motif_pos_out_proj = get_linear(ti + "motif_pos_embedder.output_proj", kCAtomPair, 64, false);
    ti_motif_pos_valid_mask = get_linear(ti + "motif_pos_embedder.process_valid_mask", kCAtomPair, 1, false);
    ti_ref_pos_inv_dist = get_linear(ti + "ref_pos_embedder.process_inverse_dist", kCAtomPair, 1, false);
    ti_ref_pos_valid_mask = get_linear(ti + "ref_pos_embedder.process_valid_mask", kCAtomPair, 1, false);
    ti_proc_single_l = get_linear(ti + "process_single_l.1", kCAtomPair, kCAtom, false);
    ti_proc_single_m = get_linear(ti + "process_single_m.1", kCAtomPair, kCAtom, false);
    ti_proc_z_ln = get_f32(ti + "process_z.0.weight", {kCz});
    ti_proc_z_lin = get_linear(ti + "process_z.1", kCAtomPair, kCz, false);
    ti_pair_mlp[0] = get_linear(ti + "pair_mlp.1", kCAtomPair, kCAtomPair, false);
    ti_pair_mlp[1] = get_linear(ti + "pair_mlp.3", kCAtomPair, kCAtomPair, false);
    ti_pair_mlp[2] = get_linear(ti + "pair_mlp.5", kCAtomPair, kCAtomPair, false);
    ti_proc_pll = get_linear(ti + "process_pll", kCAtomPair, kCAtomPair, false);
    ti_proj_pll = get_linear(ti + "project_pll", kCz, kCAtomPair, false);

    const std::string dm = "diffusion_module.";
    dm_process_a = get_linear(dm + "process_a.linear", kCToken, 3, false);
    dm_process_r = get_linear(dm + "process_r", kCAtom, 3, false);
    dm_downcast_c = get_downcast(dm + "downcast_c", kCs, kCAtom, 0);
    dm_downcast_q = get_downcast(dm + "downcast_q", kCToken, kCAtom, kCs);
    for (int i = 0; i < 2; ++i) {
        std::string si = std::to_string(i);
        dm_fourier_w[i] = get_f32(dm + "fourier_embedding." + si + ".w", {kCTEmbed});
        dm_fourier_b[i] = get_f32(dm + "fourier_embedding." + si + ".b", {kCTEmbed});
        dm_proc_n_ln[i] = get_f32(dm + "process_n." + si + ".0.weight", {kCTEmbed});
        dm_proc_n_lin[i] = get_linear(dm + "process_n." + si + ".1", (i == 0 ? kCAtom : kCs), kCTEmbed, false);
    }
    dm_proc_c_ln = get_f32(dm + "process_c.0.weight", {kCAtom});
    dm_proc_c_lin = get_linear(dm + "process_c.1", kCAtom, kCAtom, false);

    for (int b = 0; b < kEncoderBlocks; ++b) {
        dm_encoder[b] = get_local_attn_block(
            dm + "encoder.blocks." + std::to_string(b), kCAtom, kCAtom, kCAtomPair, 4);
    }

    const std::string dte = dm + "diffusion_token_encoder.";
    dm_dte_trans_1[0] = get_transition(dte + "transition_1.0", kCs, 2);
    dm_dte_trans_1[1] = get_transition(dte + "transition_1.1", kCs, 2);
    dm_dte_proc_z_ln = get_f32(dte + "process_z.0.weight", {kCz + 2 * kDistoBins});
    dm_dte_proc_z_lin = get_linear(dte + "process_z.1", kCz, kCz + 2 * kDistoBins, false);
    dm_dte_trans_2[0] = get_transition(dte + "transition_2.0", kCz, 2);
    dm_dte_trans_2[1] = get_transition(dte + "transition_2.1", kCz, 2);
    for (int b = 0; b < kDiffPairformerBlocks; ++b) {
        dm_dte_pairformer[b] = get_pairformer(dte + "pairformer_stack." + std::to_string(b));
    }

    for (int b = 0; b < kTransformerBlocks; ++b) {
        dm_transformer[b] = get_local_attn_block(
            dm + "diffusion_transformer.blocks." + std::to_string(b), kCToken, kCs, kCz, 16);
    }

    const std::string dec = dm + "decoder.";
    for (int b = 0; b < kDecoderBlocks; ++b) {
        std::string sb = std::to_string(b);
        dm_decoder_upcast[b] = get_gca(dec + "upcast." + sb + ".gca", kCAtom, kCToken / kUpcastNSplit);
        dm_decoder_atom[b] = get_local_attn_block(
            dec + "atom_transformer." + sb, kCAtom, kCAtom, kCAtomPair, 4);
    }
    dm_decoder_downcast = get_downcast(dec + "downcast", kCToken, kCAtom, kCs);

    dm_to_r_update_ln = get_f32(dm + "to_r_update.0.weight", {kCAtom});
    dm_to_r_update_lin = get_linear(dm + "to_r_update.1", 3, kCAtom, false);
    dm_seq_head = get_linear(dm + "sequence_head.linear", kRestypeDim, kCToken, true);
    dm_seq_valid_mask = get_f32(dm + "sequence_head.valid_out_mask", {kRestypeDim});
}

// ============================================================================
// Rfd3Engine Lifecycle & Primitives
// ============================================================================

Rfd3Engine::Rfd3Engine(const Rfd3RuntimeConfig& cfg) : cfg_(cfg) {
    ctx_.register_source("rfd3_metal", RFD3_METAL_MSL, /*exact_math=*/cfg_.exact_fp32);
}

void Rfd3Engine::load_weights(const std::string& cudw_path) {
    weights_.load(cudw_path, /*build_f16_shadow=*/!cfg_.exact_fp32);
}

size_t Rfd3Engine::trim() {
    has_main_cache_ = false;
    has_ref_cache_ = false;
    main_cond_arena_.reset();
    ref_cond_arena_.reset();
    scratch_arena_.reset();
    f16_scratch_arena_.reset();
    return main_cond_arena_.trim_physical(0) +
           ref_cond_arena_.trim_physical(0) +
           scratch_arena_.trim_physical(0) +
           f16_scratch_arena_.trim_physical(0);
}

void Rfd3Engine::linear_op(const MetalSlice& x,
                           const LinearW& w,
                           const MetalSlice& y,
                           int M,
                           float beta,
                           bool apply_bias) {
    if (M <= 0) return;
    const MetalSlice* wf16 = (!cfg_.exact_fp32 && w.w_f16.valid()) ? &w.w_f16 : nullptr;
    const MetalSlice* bias = (apply_bias && w.bias.valid()) ? &w.bias : nullptr;
    MetalArena* f16_sc = (!cfg_.exact_fp32) ? &f16_scratch_arena_ : nullptr;
    ctx_.linear(M, w.out_dim, w.in_dim, x, w.w_f32, wf16, bias, y, active_mode(), f16_sc, 0, beta);
}

void Rfd3Engine::rmsnorm_op(const MetalSlice& x,
                            const MetalSlice& w,
                            const MetalSlice& y,
                            int rows, int cols) {
    if (rows <= 0) return;
    uint32_t tg = (cols <= 64) ? 64u : ((cols <= 128) ? 128u : 256u);
    CommonRmsNormParams p{
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(cols),
        1.1920928955078125e-7f,
        w.valid() ? 1 : 0,
    };
    ctx_.dispatch_grid("rmsnorm_f32_kernel",
                       static_cast<uint32_t>(rows), 1, 1,
                       tg, 1, 1,
                       {{x, 0}, {w, 1}, {y, 2}},
                       &p, sizeof(p), 3);
}

void Rfd3Engine::run_transition(const TransitionW& tw,
                                const MetalSlice& x,
                                const MetalSlice& residual_dst,
                                int rows, int c, int n_mult,
                                MetalArena& work_arena) {
    MetalArenaScope sc(work_arena);
    MetalSlice tmp_norm = work_arena.alloc<float>(static_cast<size_t>(rows) * c);
    MetalSlice tmp_a = work_arena.alloc<float>(static_cast<size_t>(rows) * (c * n_mult));
    MetalSlice tmp_b = work_arena.alloc<float>(static_cast<size_t>(rows) * (c * n_mult));

    rmsnorm_op(x, tw.ln_w, tmp_norm, rows, c);
    linear_op(tmp_norm, tw.linear_1, tmp_a, rows);
    linear_op(tmp_norm, tw.linear_2, tmp_b, rows);

    size_t hid = static_cast<size_t>(rows) * (c * n_mult);
    CommonSwiGluPairParams ep{static_cast<uint64_t>(hid)};
    ctx_.dispatch_1d("swiglu_pair_f32_kernel", hid, 256,
                     {{tmp_a, 0}, {tmp_b, 1}, {tmp_a, 2}},
                     &ep, sizeof(ep), 3);
    linear_op(tmp_a, tw.linear_3, residual_dst, rows, 1.0f);
}

void Rfd3Engine::run_adaln(const AdaLnW& aw,
                           const MetalSlice& a,
                           const MetalSlice& s,
                           const MetalSlice& out,
                           int rows, int c_a, int c_s,
                           const MetalSlice& tmp_snorm,
                           const MetalSlice& tmp_gain,
                           const MetalSlice& tmp_bias) {
    rmsnorm_op(s, aw.ln_s_w, tmp_snorm, rows, c_s);
    linear_op(tmp_snorm, aw.to_gain, tmp_gain, rows);
    linear_op(tmp_snorm, aw.to_bias, tmp_bias, rows);
    uint32_t tg = (c_a <= 128) ? 128u : 256u;
    Rfd3NormParams p{
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(c_a),
        0,
        0,
    };
    ctx_.dispatch_grid("rfd3_adaln_apply_kernel",
                       static_cast<uint32_t>(rows), 1, 1,
                       tg, 1, 1,
                       {{a, 0}, {tmp_gain, 1}, {tmp_bias, 2}, {out, 3}},
                       &p, sizeof(p), 4);
}

void Rfd3Engine::run_cond_transition(const CondTransitionW& tw,
                                     const MetalSlice& a,
                                     const MetalSlice& s,
                                     const MetalSlice& residual_dst,
                                     int rows, int c_a, int c_s,
                                     MetalArena& work_arena) {
    MetalArenaScope sc(work_arena);
    MetalSlice tmp_snorm = work_arena.alloc<float>(static_cast<size_t>(rows) * c_s);
    MetalSlice tmp_gain = work_arena.alloc<float>(static_cast<size_t>(rows) * c_a);
    MetalSlice tmp_bias = work_arena.alloc<float>(static_cast<size_t>(rows) * c_a);
    MetalSlice tmp_h = work_arena.alloc<float>(static_cast<size_t>(rows) * c_a);
    MetalSlice tmp_u = work_arena.alloc<float>(static_cast<size_t>(rows) * (2 * c_a));
    MetalSlice tmp_v = work_arena.alloc<float>(static_cast<size_t>(rows) * (2 * c_a));
    MetalSlice tmp_out = work_arena.alloc<float>(static_cast<size_t>(rows) * c_a);

    run_adaln(tw.ada_ln, a, s, tmp_h, rows, c_a, c_s, tmp_snorm, tmp_gain, tmp_bias);
    linear_op(tmp_h, tw.linear_1, tmp_u, rows);
    linear_op(tmp_h, tw.linear_2, tmp_v, rows);

    size_t hid = static_cast<size_t>(rows) * (2 * c_a);
    CommonSwiGluPairParams ep_hid{static_cast<uint64_t>(hid)};
    ctx_.dispatch_1d("swiglu_pair_f32_kernel", hid, 256,
                     {{tmp_u, 0}, {tmp_v, 1}, {tmp_u, 2}},
                     &ep_hid, sizeof(ep_hid), 3);
    linear_op(tmp_u, tw.linear_3, tmp_out, rows);
    linear_op(s, tw.linear_out_proj, tmp_gain, rows);

    size_t tot = static_cast<size_t>(rows) * c_a;
    Rfd3ElemParams ep_tot{static_cast<uint64_t>(tot), 0};
    ctx_.dispatch_1d("rfd3_gated_residual_add_kernel", tot, 256,
                     {{residual_dst, 0}, {tmp_out, 1}, {tmp_gain, 2}},
                     &ep_tot, sizeof(ep_tot), 3);
}

void Rfd3Engine::run_downcast(const DowncastW& dw,
                              const MetalSlice& q_atoms,
                              const MetalSlice& a_toks,
                              const MetalSlice* s_toks,
                              const MetalSlice& out_toks,
                              int B, int I, int L,
                              const MetalSlice& d_csr_offsets,
                              const MetalSlice& d_csr_indices,
                              MetalArena& work_arena) {
    MetalArenaScope sc(work_arena);
    const int c_q = dw.gca.to_q.in_dim;
    const int c_kv = dw.gca.to_k.in_dim;
    const int BI = B * I;
    const int BL = B * L;

    MetalSlice q_ln = work_arena.alloc<float>(static_cast<size_t>(BI) * c_q);
    MetalSlice kv_ln = work_arena.alloc<float>(static_cast<size_t>(BL) * c_kv);
    MetalSlice q_proj = work_arena.alloc<float>(static_cast<size_t>(BI) * 128);
    MetalSlice g_proj = work_arena.alloc<float>(static_cast<size_t>(BI) * 128);
    MetalSlice k_proj = work_arena.alloc<float>(static_cast<size_t>(BL) * 128);
    MetalSlice v_proj = work_arena.alloc<float>(static_cast<size_t>(BL) * 128);
    MetalSlice attn_out = work_arena.alloc<float>(static_cast<size_t>(BI) * 128);

    rmsnorm_op(a_toks, dw.gca.ln_q_w, q_ln, BI, c_q);
    rmsnorm_op(q_atoms, dw.gca.ln_kv_w, kv_ln, BL, c_kv);

    linear_op(q_ln, dw.gca.to_q, q_proj, BI);
    linear_op(q_ln, dw.gca.to_g, g_proj, BI);
    linear_op(kv_ln, dw.gca.to_k, k_proj, BL);
    linear_op(kv_ln, dw.gca.to_v, v_proj, BL);

    rmsnorm_op(q_proj, dw.gca.q_norm_w, q_proj, BI, 128);
    rmsnorm_op(k_proj, dw.gca.k_norm_w, k_proj, BL, 128);

    Rfd3GcaParams gp{B, I, L, 0};
    ctx_.dispatch_grid("rfd3_downcast_gca_attn_kernel",
                       static_cast<uint32_t>(BI * 4), 1, 1,
                       32, 1, 1,
                       {{q_proj, 0}, {k_proj, 1}, {v_proj, 2}, {g_proj, 3},
                        {d_csr_offsets, 4}, {d_csr_indices, 5}, {attn_out, 6}},
                       &gp, sizeof(gp), 7);

    if (!slices_alias(out_toks, a_toks)) {
        ctx_.copy(out_toks, a_toks, static_cast<size_t>(BI) * c_q * sizeof(float));
    }
    linear_op(attn_out, dw.gca.to_out, out_toks, BI, 1.0f, true);

    if (dw.has_process_s && s_toks != nullptr && s_toks->valid()) {
        const int c_s = dw.proc_s_lin.in_dim;
        // c_q >= c_s always (768 >= 384), reuse q_ln
        rmsnorm_op(*s_toks, dw.proc_s_ln, q_ln, BI, c_s);
        linear_op(q_ln, dw.proc_s_lin, out_toks, BI, 1.0f);
    }
}

void Rfd3Engine::run_upcast(const GcaW& gw,
                            const MetalSlice& q_atoms,
                            const MetalSlice& a_toks,
                            const MetalSlice& out_atoms,
                            int B, int I, int L,
                            const MetalSlice& d_tok_idx,
                            MetalArena& work_arena) {
    MetalArenaScope sc(work_arena);
    const int BL = B * L;
    const int BI3 = B * I * kUpcastNSplit;
    const int c_kv = kCToken / kUpcastNSplit;

    MetalSlice q_ln = work_arena.alloc<float>(static_cast<size_t>(BL) * kCAtom);
    MetalSlice kv_ln = work_arena.alloc<float>(static_cast<size_t>(BI3) * c_kv);
    MetalSlice q_proj = work_arena.alloc<float>(static_cast<size_t>(BL) * 128);
    MetalSlice g_proj = work_arena.alloc<float>(static_cast<size_t>(BL) * 128);
    MetalSlice k_proj = work_arena.alloc<float>(static_cast<size_t>(BI3) * 128);
    MetalSlice v_proj = work_arena.alloc<float>(static_cast<size_t>(BI3) * 128);
    MetalSlice attn_out = work_arena.alloc<float>(static_cast<size_t>(BL) * 128);

    rmsnorm_op(q_atoms, gw.ln_q_w, q_ln, BL, kCAtom);
    rmsnorm_op(a_toks, gw.ln_kv_w, kv_ln, BI3, c_kv);

    linear_op(q_ln, gw.to_q, q_proj, BL);
    linear_op(q_ln, gw.to_g, g_proj, BL);
    linear_op(kv_ln, gw.to_k, k_proj, BI3);
    linear_op(kv_ln, gw.to_v, v_proj, BI3);

    rmsnorm_op(q_proj, gw.q_norm_w, q_proj, BL, 128);
    rmsnorm_op(k_proj, gw.k_norm_w, k_proj, BI3, 128);

    Rfd3GcaParams gp{B, I, L, 0};
    ctx_.dispatch_grid("rfd3_upcast_gca_attn_kernel",
                       static_cast<uint32_t>(BL * 4), 1, 1,
                       32, 1, 1,
                       {{q_proj, 0}, {k_proj, 1}, {v_proj, 2}, {g_proj, 3},
                        {d_tok_idx, 4}, {attn_out, 5}},
                       &gp, sizeof(gp), 6);

    if (!slices_alias(out_atoms, q_atoms)) {
        ctx_.copy(out_atoms, q_atoms, static_cast<size_t>(BL) * kCAtom * sizeof(float));
    }
    linear_op(attn_out, gw.to_out, out_atoms, BL, 1.0f, true);
}

void Rfd3Engine::run_pairformer_block(const PairformerBlockW& pw,
                                      const MetalSlice& s_i,
                                      const MetalSlice& z_ii,
                                      int B, int I,
                                      MetalArena& work_arena) {
    const int BI = B * I;
    const int BII = B * I * I;

    // 1. Z += z_transition(Z)
    run_transition(pw.z_transition, z_ii, z_ii, BII, kCz, 4, work_arena);

    // 2. S += attention_pair_bias(S, Z)
    {
        MetalArenaScope sc(work_arena);
        MetalSlice s_norm = work_arena.alloc<float>(static_cast<size_t>(BI) * kCs);
        MetalSlice z_norm = work_arena.alloc<float>(static_cast<size_t>(BII) * kCz);
        MetalSlice b_iih = work_arena.alloc<float>(static_cast<size_t>(BII) * 16);
        MetalSlice q_ih = work_arena.alloc<float>(static_cast<size_t>(BI) * kCs);
        MetalSlice k_ih = work_arena.alloc<float>(static_cast<size_t>(BI) * kCs);
        MetalSlice v_ih = work_arena.alloc<float>(static_cast<size_t>(BI) * kCs);
        MetalSlice g_ih = work_arena.alloc<float>(static_cast<size_t>(BI) * kCs);
        MetalSlice attn_o = work_arena.alloc<float>(static_cast<size_t>(BI) * kCs);

        rmsnorm_op(s_i, pw.attn_ln_1, s_norm, BI, kCs);
        rmsnorm_op(z_ii, pw.attn_ln_0, z_norm, BII, kCz);
        linear_op(z_norm, pw.to_b, b_iih, BII);

        linear_op(s_norm, pw.to_q, q_ih, BI);
        linear_op(s_norm, pw.to_k, k_ih, BI);
        linear_op(s_norm, pw.to_v, v_ih, BI);
        linear_op(s_norm, pw.to_g, g_ih, BI);

        // Pairformer AttentionPairBiasPairformerDeepspeed applies RMSNorm(384) to K and V (NOT Q)
        rmsnorm_op(k_ih, pw.to_k_ln, k_ih, BI, kCs);
        rmsnorm_op(v_ih, pw.to_v_ln, v_ih, BI, kCs);

        Rfd3AttnParams ap{B, I, I, 0};
        ctx_.dispatch_grid("rfd3_pairformer_attn_kernel",
                           static_cast<uint32_t>(BI * 16), 1, 1,
                           32, 1, 1,
                           {{q_ih, 0}, {k_ih, 1}, {v_ih, 2}, {g_ih, 3}, {b_iih, 4}, {attn_o, 5}},
                           &ap, sizeof(ap), 6);
        linear_op(attn_o, pw.to_a, s_i, BI, 1.0f);
    }

    // 3. S += s_transition(S)
    run_transition(pw.s_transition, s_i, s_i, BI, kCs, 4, work_arena);
}

void Rfd3Engine::run_local_attn_block(const LocalAttnBlockW& bw,
                                      const MetalSlice& x,
                                      const MetalSlice& cond_s,
                                      const MetalSlice& pair_p,
                                      const MetalSlice& indices,
                                      int B, int N, int K,
                                      int c_a, int c_s, int /*c_pair*/, int n_head,
                                      bool is_atom_level,
                                      MetalArena& work_arena) {
    const int BN = B * N;

    // 1. LocalAttentionPairBias
    {
        MetalArenaScope sc(work_arena);
        MetalSlice tmp_snorm = work_arena.alloc<float>(static_cast<size_t>(BN) * c_s);
        MetalSlice tmp_gain = work_arena.alloc<float>(static_cast<size_t>(BN) * c_a);
        MetalSlice tmp_bias = work_arena.alloc<float>(static_cast<size_t>(BN) * c_a);
        MetalSlice x_norm = work_arena.alloc<float>(static_cast<size_t>(BN) * c_a);
        MetalSlice q_mat = work_arena.alloc<float>(static_cast<size_t>(BN) * c_a);
        MetalSlice k_mat = work_arena.alloc<float>(static_cast<size_t>(BN) * c_a);
        MetalSlice v_mat = work_arena.alloc<float>(static_cast<size_t>(BN) * c_a);
        MetalSlice g_mat = work_arena.alloc<float>(static_cast<size_t>(BN) * c_a);
        MetalSlice attn_o = work_arena.alloc<float>(static_cast<size_t>(BN) * c_a);

        run_adaln(bw.ada_ln_1, x, cond_s, x_norm, BN, c_a, c_s, tmp_snorm, tmp_gain, tmp_bias);

        linear_op(x_norm, bw.to_q, q_mat, BN);
        linear_op(x_norm, bw.to_k, k_mat, BN);
        linear_op(x_norm, bw.to_v, v_mat, BN);
        linear_op(x_norm, bw.to_g, g_mat, BN);

        rmsnorm_op(q_mat, bw.ln_q, q_mat, BN, c_a);
        rmsnorm_op(k_mat, bw.ln_k, k_mat, BN, c_a);

        Rfd3AttnParams ap{B, N, K, 0};
        if (is_atom_level) {
            ctx_.dispatch_grid("rfd3_atom_sparse_pairbias_attn_kernel",
                               static_cast<uint32_t>(BN * 4), 1, 1,
                               32, 1, 1,
                               {{q_mat, 0}, {k_mat, 1}, {v_mat, 2}, {g_mat, 3},
                                {pair_p, 4}, {bw.to_b.w_f32, 5}, {indices, 6}, {attn_o, 7}},
                               &ap, sizeof(ap), 8);
        } else {
            MetalSlice b_iih = work_arena.alloc<float>(static_cast<size_t>(B) * N * N * n_head);
            linear_op(pair_p, bw.to_b, b_iih, B * N * N);
            ctx_.dispatch_grid("rfd3_token_local_pairbias_attn_kernel",
                               static_cast<uint32_t>(BN * 16), 1, 1,
                               32, 1, 1,
                               {{q_mat, 0}, {k_mat, 1}, {v_mat, 2}, {g_mat, 3},
                                {b_iih, 4}, {indices, 5}, {attn_o, 6}},
                               &ap, sizeof(ap), 7);
        }

        linear_op(attn_o, bw.to_o, x_norm, BN);
        linear_op(cond_s, bw.linear_out_proj, tmp_gain, BN);

        size_t tot = static_cast<size_t>(BN) * c_a;
        Rfd3ElemParams ep{static_cast<uint64_t>(tot), 0};
        ctx_.dispatch_1d("rfd3_gated_residual_add_kernel", tot, 256,
                         {{x, 0}, {x_norm, 1}, {tmp_gain, 2}},
                         &ep, sizeof(ep), 3);
    }

    // 2. ConditionedTransitionBlock
    run_cond_transition(bw.transition, x, cond_s, x, BN, c_a, c_s, work_arena);
}

// ============================================================================
// TokenInitializer (runs once per design, cached in dedicated MetalArena)
// ============================================================================

void Rfd3Engine::prepare_design(const Rfd3Features& feat,
                                bool prepare_cfg_ref,
                                Rfd3InitOutputsHost* host_init_out) {
    main_cond_arena_.reset();
    ref_cond_arena_.reset();
    has_main_cache_ = false;
    has_ref_cache_ = false;

    init_cache_for_features(feat, main_cond_arena_, main_cache_, host_init_out);
    has_main_cache_ = true;

    if (prepare_cfg_ref) {
        Rfd3Features ref_feat = strip_features_for_cfg(feat);
        init_cache_for_features(ref_feat, ref_cond_arena_, ref_cache_, nullptr);
        has_ref_cache_ = true;
    }
}

void Rfd3Engine::init_cache_for_features(const Rfd3Features& feat,
                                         MetalArena& cond_arena,
                                         Rfd3InitCache& cache,
                                         Rfd3InitOutputsHost* host_out) {
    // Run one-time TokenInitializer in FP32 for lossless conditioning even in --fast mode
    const bool saved_exact = cfg_.exact_fp32;
    struct ExactGuard {
        bool& flag;
        bool prev;
        ~ExactGuard() { flag = prev; }
    } exact_guard{cfg_.exact_fp32, saved_exact};
    cfg_.exact_fp32 = true;

    const int I = feat.I;
    const int L = feat.L;
    cache = Rfd3InitCache{};
    cache.I = I;
    cache.L = L;
    cache.n_chains = feat.count_unique_chains();
    cache.k_atom = std::min(kAtomAttnKeys, L);
    cache.k_tok = std::min(kTokenAttnKeys, I);

    // Reserve cond_arena once before allocating any slices
    size_t sym_bytes = 0;
    if (feat.symmetry.active && feat.symmetry.num_transforms > 0) {
        sym_bytes = static_cast<size_t>(L) * 2 * sizeof(int32_t) +
                    static_cast<size_t>(feat.symmetry.num_transforms) * 12 * sizeof(float) + 4096;
    }
    size_t cond_need =
        (static_cast<size_t>(I) * kCs * 2 +
         static_cast<size_t>(I) * I * kCz +
         static_cast<size_t>(L) * kCAtom * 2 +
         static_cast<size_t>(L) * L * kCAtomPair +
         static_cast<size_t>(L) * 3) * sizeof(float) +
        (static_cast<size_t>(L) * 4 + static_cast<size_t>(I) * 5 + 16) * sizeof(int32_t) +
        (static_cast<size_t>(L) * L + static_cast<size_t>(I) * I + L + I) * sizeof(uint8_t) +
        sym_bytes + (4ULL << 20);
    cond_arena.reset();
    cond_arena.reserve(cond_need);

    cache.d_S_I = cond_arena.alloc<float>(static_cast<size_t>(I) * kCs);
    cache.d_Z_II = cond_arena.alloc<float>(static_cast<size_t>(I) * I * kCz);
    cache.d_Q_L_init = cond_arena.alloc<float>(static_cast<size_t>(L) * kCAtom);
    cache.d_C_L = cond_arena.alloc<float>(static_cast<size_t>(L) * kCAtom);
    cache.d_P_LL = cond_arena.alloc<float>(static_cast<size_t>(L) * L * kCAtomPair);
    cache.d_S_I_downcast = cond_arena.alloc<float>(static_cast<size_t>(I) * kCs);

    cache.d_atom_to_token = cond_arena.alloc<int32_t>(L);
    cache.d_ca_idx = cond_arena.alloc<int32_t>(I);
    cache.d_csr_offsets = cond_arena.alloc<int32_t>(I + 1);
    cache.d_csr_indices = cond_arena.alloc<int32_t>(L);
    cache.d_atom_chain_id = cond_arena.alloc<int32_t>(L);
    cache.d_tok_chain_id = cond_arena.alloc<int32_t>(I);
    cache.d_tok_arange = cond_arena.alloc<int32_t>(I);
    cache.d_is_fixed_atom = cond_arena.alloc<uint8_t>(L);
    cache.d_is_fixed_tok = cond_arena.alloc<uint8_t>(I);
    cache.d_atom_forced_mask = cond_arena.alloc<uint8_t>(static_cast<size_t>(L) * L);
    cache.d_tok_forced_mask = cond_arena.alloc<uint8_t>(static_cast<size_t>(I) * I);
    cache.d_coord_to_be_noised = cond_arena.alloc<float>(static_cast<size_t>(L) * 3);

    // Precompute atom & token chain IDs and attention masks on host
    std::vector<int32_t> atom_chain_id(L);
    for (int l = 0; l < L; ++l) atom_chain_id[l] = feat.asym_id[feat.atom_to_token_map[l]];
    std::vector<int32_t> tok_arange(I);
    for (int i = 0; i < I; ++i) tok_arange[i] = i;

    std::vector<uint8_t> h_atom_mask, h_tok_mask;
    if (cache.n_chains <= 3) {
        h_atom_mask = compute_build_index_mask_host(
            feat.atom_to_token_map, kAtomSeqNeigh, cache.k_atom, atom_chain_id, feat.unindexing_pair_mask, I);
        h_tok_mask = compute_build_index_mask_host(
            tok_arange, kTokenSeqNeigh, cache.k_tok, feat.asym_id, feat.unindexing_pair_mask, I);
    } else {
        h_atom_mask = compute_base_mask_host(feat.atom_to_token_map, feat.unindexing_pair_mask, I);
        h_tok_mask = compute_base_mask_host(tok_arange, feat.unindexing_pair_mask, I);
    }

    auto h2d = [](const MetalSlice& dst, const void* src, size_t bytes) {
        if (bytes > 0) std::memcpy(dst.cpu_ptr, src, bytes);
    };
    h2d(cache.d_atom_to_token, feat.atom_to_token_map.data(), static_cast<size_t>(L) * sizeof(int32_t));
    h2d(cache.d_ca_idx, feat.ca_atom_indices.data(), static_cast<size_t>(I) * sizeof(int32_t));
    h2d(cache.d_csr_offsets, feat.atom_csr_offsets.data(), static_cast<size_t>(I + 1) * sizeof(int32_t));
    h2d(cache.d_csr_indices, feat.atom_csr_indices.data(), static_cast<size_t>(L) * sizeof(int32_t));
    h2d(cache.d_atom_chain_id, atom_chain_id.data(), static_cast<size_t>(L) * sizeof(int32_t));
    h2d(cache.d_tok_chain_id, feat.asym_id.data(), static_cast<size_t>(I) * sizeof(int32_t));
    h2d(cache.d_tok_arange, tok_arange.data(), static_cast<size_t>(I) * sizeof(int32_t));
    h2d(cache.d_is_fixed_atom, feat.is_motif_atom_with_fixed_coord.data(), static_cast<size_t>(L) * sizeof(uint8_t));
    h2d(cache.d_is_fixed_tok, feat.is_motif_token_with_fully_fixed_coord.data(), static_cast<size_t>(I) * sizeof(uint8_t));
    h2d(cache.d_atom_forced_mask, h_atom_mask.data(), static_cast<size_t>(L) * L * sizeof(uint8_t));
    h2d(cache.d_tok_forced_mask, h_tok_mask.data(), static_cast<size_t>(I) * I * sizeof(uint8_t));
    h2d(cache.d_coord_to_be_noised, feat.coord_to_be_noised.data(), static_cast<size_t>(L) * 3 * sizeof(float));

    if (feat.symmetry.active && feat.symmetry.num_transforms > 0) {
        cache.has_symmetry = true;
        std::vector<int32_t> asu_src(L, -1);
        std::map<int32_t, std::vector<int32_t>> ent_asu;
        std::map<std::pair<int32_t, int32_t>, std::vector<int32_t>> ent_sub;
        bool held_motif = false;
        for (int l = 0; l < L; ++l) {
            int ent = feat.symmetry.sym_entity_id[l];
            int tid = feat.symmetry.sym_transform_id[l];
            if (ent == -1) continue;
            if (feat.symmetry.is_sym_asu[l]) {
                ent_asu[ent].push_back(l);
                if (feat.is_motif_atom_with_fixed_coord[l]) held_motif = true;
            }
            ent_sub[{ent, tid}].push_back(l);
        }
        cache.held_motif = held_motif;
        for (const auto& kv : ent_sub) {
            int ent = kv.first.first;
            const auto& sub_atoms = kv.second;
            auto it = ent_asu.find(ent);
            if (it == ent_asu.end() || it->second.size() != sub_atoms.size()) continue;
            for (size_t k = 0; k < sub_atoms.size(); ++k) {
                asu_src[sub_atoms[k]] = it->second[k];
            }
        }
        cache.d_asu_src_atom = cond_arena.alloc<int32_t>(L);
        cache.d_sym_transform_id = cond_arena.alloc<int32_t>(L);
        cache.d_sym_R = cond_arena.alloc<float>(static_cast<size_t>(feat.symmetry.num_transforms) * 9);
        cache.d_sym_t = cond_arena.alloc<float>(static_cast<size_t>(feat.symmetry.num_transforms) * 3);
        h2d(cache.d_asu_src_atom, asu_src.data(), static_cast<size_t>(L) * sizeof(int32_t));
        h2d(cache.d_sym_transform_id, feat.symmetry.sym_transform_id.data(), static_cast<size_t>(L) * sizeof(int32_t));
        h2d(cache.d_sym_R, feat.symmetry.transforms_R.data(), static_cast<size_t>(feat.symmetry.num_transforms) * 9 * sizeof(float));
        h2d(cache.d_sym_t, feat.symmetry.transforms_t.data(), static_cast<size_t>(feat.symmetry.num_transforms) * 3 * sizeof(float));
    }

    // Reserve scratch_arena_ for all TokenInitializer raw inputs & temporaries
    scratch_arena_.reset();
    size_t work_floats =
        std::max<size_t>(static_cast<size_t>(I) * I * (141 + 256 + 1152 + 64),
                         static_cast<size_t>(L) * L * 36 + static_cast<size_t>(L) * 2048) +
        static_cast<size_t>(L) * kCs + static_cast<size_t>(I) * 4096;
    size_t init_scratch_need =
        (static_cast<size_t>(L) * 430 + static_cast<size_t>(I) * I * 4 + static_cast<size_t>(I) * 96 + work_floats) *
            sizeof(float) + (16ULL << 20);
    scratch_arena_.reserve(init_scratch_need);

    // Upload raw 1D/2D feature arrays into scratch_arena_ BEFORE begin_batch()
    MetalSlice d_tok_motif_type = scratch_arena_.alloc<float>(static_cast<size_t>(I) * 3);
    MetalSlice d_tok_restype = scratch_arena_.alloc<float>(static_cast<size_t>(I) * 32);
    MetalSlice d_tok_plddt = scratch_arena_.alloc<float>(I);
    MetalSlice d_tok_nonloopy = scratch_arena_.alloc<float>(I);
    MetalSlice d_tok_bonds = scratch_arena_.alloc<float>(static_cast<size_t>(I) * I);
    MetalSlice d_asym = scratch_arena_.alloc<int32_t>(I);
    MetalSlice d_entity = scratch_arena_.alloc<int32_t>(I);
    MetalSlice d_residx = scratch_arena_.alloc<int32_t>(I);
    MetalSlice d_tokidx_f = scratch_arena_.alloc<int32_t>(I);
    MetalSlice d_symid = scratch_arena_.alloc<int32_t>(I);
    MetalSlice d_unidx_mask = scratch_arena_.alloc<uint8_t>(static_cast<size_t>(I) * I);

    MetalSlice d_a_chars = scratch_arena_.alloc<float>(static_cast<size_t>(L) * 256);
    MetalSlice d_a_elem = scratch_arena_.alloc<float>(static_cast<size_t>(L) * 128);
    MetalSlice d_a_charge = scratch_arena_.alloc<float>(L);
    MetalSlice d_a_mask = scratch_arena_.alloc<float>(L);
    MetalSlice d_a_fcoord = scratch_arena_.alloc<float>(L);
    MetalSlice d_a_unidx = scratch_arena_.alloc<float>(L);
    MetalSlice d_a_zocc = scratch_arena_.alloc<float>(L);
    MetalSlice d_a_refpos = scratch_arena_.alloc<float>(static_cast<size_t>(L) * 3);
    MetalSlice d_a_rasa = scratch_arena_.alloc<float>(static_cast<size_t>(L) * 3);
    MetalSlice d_a_donor = scratch_arena_.alloc<float>(L);
    MetalSlice d_a_accept = scratch_arena_.alloc<float>(L);
    MetalSlice d_a_hotspot = scratch_arena_.alloc<float>(L);
    MetalSlice d_a_motifpos = scratch_arena_.alloc<float>(static_cast<size_t>(L) * 3);
    MetalSlice d_a_uid = scratch_arena_.alloc<int32_t>(L);
    MetalSlice d_a_fseq = scratch_arena_.alloc<uint8_t>(L);
    MetalSlice d_ca_refpos = scratch_arena_.alloc<float>(static_cast<size_t>(I) * 3);
    MetalSlice d_ca_uid = scratch_arena_.alloc<int32_t>(I);

    h2d(d_tok_motif_type, feat.ref_motif_token_type.data(), static_cast<size_t>(I) * 3 * sizeof(float));
    h2d(d_tok_restype, feat.restype.data(), static_cast<size_t>(I) * 32 * sizeof(float));
    h2d(d_tok_plddt, feat.ref_plddt.data(), static_cast<size_t>(I) * sizeof(float));
    h2d(d_tok_nonloopy, feat.is_non_loopy.data(), static_cast<size_t>(I) * sizeof(float));
    h2d(d_tok_bonds, feat.token_bonds.data(), static_cast<size_t>(I) * I * sizeof(float));
    h2d(d_asym, feat.asym_id.data(), static_cast<size_t>(I) * sizeof(int32_t));
    h2d(d_entity, feat.entity_id.data(), static_cast<size_t>(I) * sizeof(int32_t));
    h2d(d_residx, feat.residue_index.data(), static_cast<size_t>(I) * sizeof(int32_t));
    h2d(d_tokidx_f, feat.token_index.data(), static_cast<size_t>(I) * sizeof(int32_t));
    h2d(d_symid, feat.sym_id.data(), static_cast<size_t>(I) * sizeof(int32_t));
    h2d(d_unidx_mask, feat.unindexing_pair_mask.data(), static_cast<size_t>(I) * I * sizeof(uint8_t));

    h2d(d_a_chars, feat.ref_atom_name_chars.data(), static_cast<size_t>(L) * 256 * sizeof(float));
    h2d(d_a_elem, feat.ref_element.data(), static_cast<size_t>(L) * 128 * sizeof(float));
    h2d(d_a_charge, feat.ref_charge.data(), static_cast<size_t>(L) * sizeof(float));
    h2d(d_a_mask, feat.ref_mask.data(), static_cast<size_t>(L) * sizeof(float));
    h2d(d_a_fcoord, feat.ref_is_motif_atom_with_fixed_coord.data(), static_cast<size_t>(L) * sizeof(float));
    h2d(d_a_unidx, feat.ref_is_motif_atom_unindexed.data(), static_cast<size_t>(L) * sizeof(float));
    h2d(d_a_zocc, feat.has_zero_occupancy.data(), static_cast<size_t>(L) * sizeof(float));
    h2d(d_a_refpos, feat.ref_pos.data(), static_cast<size_t>(L) * 3 * sizeof(float));
    h2d(d_a_rasa, feat.ref_atomwise_rasa.data(), static_cast<size_t>(L) * 3 * sizeof(float));
    h2d(d_a_donor, feat.active_donor.data(), static_cast<size_t>(L) * sizeof(float));
    h2d(d_a_accept, feat.active_acceptor.data(), static_cast<size_t>(L) * sizeof(float));
    h2d(d_a_hotspot, feat.is_atom_level_hotspot.data(), static_cast<size_t>(L) * sizeof(float));
    h2d(d_a_motifpos, feat.motif_pos.data(), static_cast<size_t>(L) * 3 * sizeof(float));
    h2d(d_a_uid, feat.ref_space_uid.data(), static_cast<size_t>(L) * sizeof(int32_t));
    h2d(d_a_fseq, feat.is_motif_atom_with_fixed_seq.data(), static_cast<size_t>(L) * sizeof(uint8_t));

    // Precompute CA ref_pos & ref_space_uid on host before GPU batch
    {
        float* ca_p = d_ca_refpos.ptr<float>();
        int32_t* ca_u = d_ca_uid.ptr<int32_t>();
        for (int i = 0; i < I; ++i) {
            int l = feat.ca_atom_indices[i];
            ca_p[i * 3 + 0] = feat.ref_pos[l * 3 + 0];
            ca_p[i * 3 + 1] = feat.ref_pos[l * 3 + 1];
            ca_p[i * 3 + 2] = feat.ref_pos[l * 3 + 2];
            ca_u[i] = feat.ref_space_uid[l];
        }
    }

    int has_cyc = feat.cyclic_asym_ids.empty() ? 0 : 1;
    int cyc_id = has_cyc ? feat.cyclic_asym_ids[0] : -1;
    int cyc_len = 0;
    if (has_cyc) {
        std::vector<int32_t> uniq_res;
        for (int i = 0; i < I; ++i) {
            if (feat.asym_id[i] == cyc_id) uniq_res.push_back(feat.residue_index[i]);
        }
        std::sort(uniq_res.begin(), uniq_res.end());
        uniq_res.erase(std::unique(uniq_res.begin(), uniq_res.end()), uniq_res.end());
        cyc_len = static_cast<int>(uniq_res.size());
    }

    auto run_atom_1d = [&](const Atom1dEmbedderW& ew, const MetalSlice& out_sl) {
        linear_op(d_a_chars, ew.ref_atom_name_chars, out_sl, L, 0.0f);
        linear_op(d_a_elem, ew.ref_element, out_sl, L, 1.0f);
        linear_op(d_a_charge, ew.ref_charge, out_sl, L, 1.0f);
        linear_op(d_a_mask, ew.ref_mask, out_sl, L, 1.0f);
        linear_op(d_a_fcoord, ew.ref_is_motif_fixed_coord, out_sl, L, 1.0f);
        linear_op(d_a_unidx, ew.ref_is_motif_unindexed, out_sl, L, 1.0f);
        linear_op(d_a_zocc, ew.has_zero_occupancy, out_sl, L, 1.0f);
        linear_op(d_a_refpos, ew.ref_pos, out_sl, L, 1.0f);
        linear_op(d_a_rasa, ew.ref_atomwise_rasa, out_sl, L, 1.0f);
        linear_op(d_a_donor, ew.active_donor, out_sl, L, 1.0f);
        linear_op(d_a_accept, ew.active_acceptor, out_sl, L, 1.0f);
        linear_op(d_a_hotspot, ew.is_atom_level_hotspot, out_sl, L, 1.0f);
    };

    const bool use_batch = cfg_.use_cuda_graphs;
    if (use_batch) ctx_.begin_batch();

    // 1. S_I = token_1d_embedder(f, I)
    linear_op(d_tok_motif_type, weights_.ti_token_1d.ref_motif_token_type, cache.d_S_I, I, 0.0f);
    linear_op(d_tok_restype, weights_.ti_token_1d.restype, cache.d_S_I, I, 1.0f);
    linear_op(d_tok_plddt, weights_.ti_token_1d.ref_plddt, cache.d_S_I, I, 1.0f);
    linear_op(d_tok_nonloopy, weights_.ti_token_1d.is_non_loopy, cache.d_S_I, I, 1.0f);

    // S_I += transition_post_token(S_I)
    run_transition(weights_.ti_trans_post_token, cache.d_S_I, cache.d_S_I, I, kCs, 2, scratch_arena_);

    // S_I = downcast_atom(Q_L=atom_1d_embedder_1(f, L), A_I=S_I)
    {
        MetalArenaScope sc(scratch_arena_);
        MetalSlice atom_emb1 = scratch_arena_.alloc<float>(static_cast<size_t>(L) * kCs);
        run_atom_1d(weights_.ti_atom_1d_1, atom_emb1);
        run_downcast(weights_.ti_downcast_atom, atom_emb1, cache.d_S_I, nullptr, cache.d_S_I,
                     1, I, L, cache.d_csr_offsets, cache.d_csr_indices, scratch_arena_);
    }

    // S_I += transition_post_atom(S_I)
    run_transition(weights_.ti_trans_post_atom, cache.d_S_I, cache.d_S_I, I, kCs, 2, scratch_arena_);

    // S_I = process_s_init(S_I)
    {
        MetalArenaScope sc(scratch_arena_);
        MetalSlice s_norm = scratch_arena_.alloc<float>(static_cast<size_t>(I) * kCs);
        rmsnorm_op(cache.d_S_I, weights_.ti_proc_s_init_ln, s_norm, I, kCs);
        linear_op(s_norm, weights_.ti_proc_s_init_lin, cache.d_S_I, I);
    }

    // 2. Z_init_II
    {
        MetalArenaScope sc(scratch_arena_);
        MetalSlice zi = scratch_arena_.alloc<float>(static_cast<size_t>(I) * kCz);
        MetalSlice zj = scratch_arena_.alloc<float>(static_cast<size_t>(I) * kCz);
        linear_op(cache.d_S_I, weights_.ti_to_z_init_i, zi, I);
        linear_op(cache.d_S_I, weights_.ti_to_z_init_j, zj, I);
        Rfd3OuterSumParams op{I, kCz};
        ctx_.dispatch_1d("rfd3_outer_sum_z_init_kernel",
                         static_cast<size_t>(I) * I * kCz, 256,
                         {{zi, 0}, {zj, 1}, {cache.d_Z_II, 2}},
                         &op, sizeof(op), 3);
    }

    // Build RPE features [I, I, 141] once (reused by rpe1 and rpe2)
    {
        MetalArenaScope sc_rpe(scratch_arena_);
        MetalSlice d_rpe_feats = scratch_arena_.alloc<float>(static_cast<size_t>(I) * I * kRpeInDim);
        Rfd3RpeParams rp{I, has_cyc, cyc_id, cyc_len};
        ctx_.dispatch_1d("rfd3_build_rpe_features_kernel",
                         static_cast<size_t>(I) * I, 256,
                         {{d_asym, 0}, {d_entity, 1}, {d_residx, 2}, {d_tokidx_f, 3},
                          {d_symid, 4}, {d_unidx_mask, 5}, {d_rpe_feats, 6}},
                         &rp, sizeof(rp), 7);
        linear_op(d_rpe_feats, weights_.ti_rpe1, cache.d_Z_II, I * I, 1.0f);

        // + process_token_bonds(token_bonds)
        linear_op(d_tok_bonds, weights_.ti_proc_token_bonds, cache.d_Z_II, I * I, 1.0f);

        // + ref_pos_embedder_tok(ref_pos[is_ca], same_uid[is_ca])
        {
            Rfd3PosPairParams pp{I, kCz, 0, 0};
            ctx_.dispatch_1d("rfd3_add_pos_pair_dist_embed_kernel",
                             static_cast<size_t>(I) * I * kCz, 256,
                             {{d_ca_refpos, 0}, {d_ca_uid, 1}, {MetalSlice{}, 2},
                              {weights_.ti_ref_pos_tok_inv_dist.w_f32, 3},
                              {weights_.ti_ref_pos_tok_valid_mask.w_f32, 4},
                              {cache.d_Z_II, 5}},
                             &pp, sizeof(pp), 6);
        }

        // 2x PairformerBlock(ti_pairformer)
        for (int b = 0; b < kInitPairformerBlocks; ++b) {
            run_pairformer_block(weights_.ti_pairformer[b], cache.d_S_I, cache.d_Z_II, 1, I, scratch_arena_);
        }

        // Z_init_II = process_z_init(cat([Z_init_II, rpe2(f)]))
        {
            MetalArenaScope sc2(scratch_arena_);
            MetalSlice rpe2_out = scratch_arena_.alloc<float>(static_cast<size_t>(I) * I * kCz);
            MetalSlice z_cat = scratch_arena_.alloc<float>(static_cast<size_t>(I) * I * (2 * kCz));
            linear_op(d_rpe_feats, weights_.ti_rpe2, rpe2_out, I * I);
            Rfd3Concat2Params cp{static_cast<uint64_t>(I) * I, static_cast<uint32_t>(kCz), 0};
            ctx_.dispatch_1d("rfd3_concat_last2_kernel",
                             static_cast<size_t>(I) * I * kCz, 256,
                             {{cache.d_Z_II, 0}, {rpe2_out, 1}, {z_cat, 2}},
                             &cp, sizeof(cp), 3);
            rmsnorm_op(z_cat, weights_.ti_proc_z_init_ln, z_cat, I * I, 2 * kCz);
            linear_op(z_cat, weights_.ti_proc_z_init_lin, cache.d_Z_II, I * I);
        }
    }

    // 2x Z_init_II += transition_1[b](Z_init_II)
    for (int b = 0; b < 2; ++b) {
        run_transition(weights_.ti_trans_1[b], cache.d_Z_II, cache.d_Z_II, I * I, kCz, 2, scratch_arena_);
    }

    // 3. Atom init: Q_L_init, C_L, P_LL
    run_atom_1d(weights_.ti_atom_1d_2, cache.d_Q_L_init);
    {
        MetalArenaScope sc(scratch_arena_);
        MetalSlice s_norm = scratch_arena_.alloc<float>(static_cast<size_t>(I) * kCs);
        MetalSlice s_trunk = scratch_arena_.alloc<float>(static_cast<size_t>(I) * kCAtom);
        rmsnorm_op(cache.d_S_I, weights_.ti_proc_s_trunk_ln, s_norm, I, kCs);
        linear_op(s_norm, weights_.ti_proc_s_trunk_lin, s_trunk, I);
        Rfd3GatherTokAtomParams gp{L, kCAtom};
        ctx_.dispatch_1d("rfd3_add_gather_token_to_atom_kernel",
                         static_cast<size_t>(L) * kCAtom, 256,
                         {{cache.d_Q_L_init, 0}, {s_trunk, 1}, {cache.d_atom_to_token, 2}, {cache.d_C_L, 3}},
                         &gp, sizeof(gp), 4);
    }

    // P_LL = motif_pos_embedder + ref_pos_embedder + single_l/m + process_z + pair_mlp
    {
        size_t ll = static_cast<size_t>(L) * L;
        size_t llc = ll * kCAtomPair;
        Rfd3MotifDistParams mp{L, 0};
        ctx_.dispatch_1d("rfd3_sinusoidal_motif_dist_embed_kernel", ll, 256,
                         {{d_a_motifpos, 0}, {cache.d_is_fixed_atom, 1},
                          {weights_.ti_motif_pos_out_proj.w_f32, 2},
                          {weights_.ti_motif_pos_valid_mask.w_f32, 3},
                          {cache.d_P_LL, 4}},
                         &mp, sizeof(mp), 5);

        Rfd3PosPairParams pp{L, kCAtomPair, 1, 0};
        ctx_.dispatch_1d("rfd3_add_pos_pair_dist_embed_kernel", llc, 256,
                         {{d_a_refpos, 0}, {d_a_uid, 1}, {d_a_fseq, 2},
                          {weights_.ti_ref_pos_inv_dist.w_f32, 3},
                          {weights_.ti_ref_pos_valid_mask.w_f32, 4},
                          {cache.d_P_LL, 5}},
                         &pp, sizeof(pp), 6);

        {
            MetalArenaScope sc(scratch_arena_);
            MetalSlice c_relu = scratch_arena_.alloc<float>(static_cast<size_t>(L) * kCAtom);
            MetalSlice pl = scratch_arena_.alloc<float>(static_cast<size_t>(L) * kCAtomPair);
            MetalSlice pm = scratch_arena_.alloc<float>(static_cast<size_t>(L) * kCAtomPair);
            size_t lc = static_cast<size_t>(L) * kCAtom;
            Rfd3ElemParams ep{static_cast<uint64_t>(lc), 0};
            ctx_.dispatch_1d("rfd3_relu_kernel", lc, 256,
                             {{cache.d_C_L, 0}, {c_relu, 1}},
                             &ep, sizeof(ep), 2);
            linear_op(c_relu, weights_.ti_proc_single_l, pl, L);
            linear_op(c_relu, weights_.ti_proc_single_m, pm, L);
            Rfd3OuterSumParams op{L, kCAtomPair};
            ctx_.dispatch_1d("rfd3_add_outer_sum_pll_kernel", llc, 256,
                             {{pl, 0}, {pm, 1}, {cache.d_P_LL, 2}},
                             &op, sizeof(op), 3);
        }

        {
            MetalArenaScope sc(scratch_arena_);
            MetalSlice z_norm = scratch_arena_.alloc<float>(static_cast<size_t>(I) * I * kCz);
            MetalSlice z_proj = scratch_arena_.alloc<float>(static_cast<size_t>(I) * I * kCAtomPair);
            rmsnorm_op(cache.d_Z_II, weights_.ti_proc_z_ln, z_norm, I * I, kCz);
            linear_op(z_norm, weights_.ti_proc_z_lin, z_proj, I * I);
            Rfd3TokZToPllParams tp{L, I, kCAtomPair, 0};
            ctx_.dispatch_1d("rfd3_add_token_z_to_pll_kernel", llc, 256,
                             {{z_proj, 0}, {cache.d_atom_to_token, 1}, {cache.d_P_LL, 2}},
                             &tp, sizeof(tp), 3);
        }

        // P_LL += pair_mlp(P_LL); Z_init_II += project_pll(pairwise_mean_pool(process_pll(P_LL)))
        {
            MetalArenaScope sc(scratch_arena_);
            MetalSlice mlp_a = scratch_arena_.alloc<float>(llc);
            MetalSlice mlp_b = scratch_arena_.alloc<float>(std::max(llc, static_cast<size_t>(I) * I * kCAtomPair));
            Rfd3ElemParams ep{static_cast<uint64_t>(llc), 0};
            ctx_.dispatch_1d("rfd3_relu_kernel", llc, 256, {{cache.d_P_LL, 0}, {mlp_a, 1}}, &ep, sizeof(ep), 2);
            linear_op(mlp_a, weights_.ti_pair_mlp[0], mlp_b, static_cast<int>(ll));
            ctx_.dispatch_1d("rfd3_relu_kernel", llc, 256, {{mlp_b, 0}, {mlp_a, 1}}, &ep, sizeof(ep), 2);
            linear_op(mlp_a, weights_.ti_pair_mlp[1], mlp_b, static_cast<int>(ll));
            ctx_.dispatch_1d("rfd3_relu_kernel", llc, 256, {{mlp_b, 0}, {mlp_a, 1}}, &ep, sizeof(ep), 2);
            linear_op(mlp_a, weights_.ti_pair_mlp[2], cache.d_P_LL, static_cast<int>(ll), 1.0f);

            linear_op(cache.d_P_LL, weights_.ti_proc_pll, mlp_a, static_cast<int>(ll));
            size_t iic = static_cast<size_t>(I) * I * kCAtomPair;
            Rfd3PairPoolParams pool_p{L, I};
            ctx_.dispatch_1d("rfd3_pairwise_mean_pool_csr_kernel", iic, 256,
                             {{mlp_a, 0}, {cache.d_csr_offsets, 1}, {cache.d_csr_indices, 2}, {mlp_b, 3}},
                             &pool_p, sizeof(pool_p), 4);
            linear_op(mlp_b, weights_.ti_proj_pll, cache.d_Z_II, I * I, 1.0f);
        }
    }

    // Precompute & cache S_I_downcast = dm_downcast_c(C_L, S_I) once per design
    run_downcast(weights_.dm_downcast_c, cache.d_C_L, cache.d_S_I, nullptr, cache.d_S_I_downcast,
                 1, I, L, cache.d_csr_offsets, cache.d_csr_indices, scratch_arena_);

    if (use_batch) ctx_.commit_and_wait();

    if (host_out != nullptr) {
        host_out->S_I.assign(cache.d_S_I.ptr<float>(), cache.d_S_I.ptr<float>() + static_cast<size_t>(I) * kCs);
        host_out->Z_II.assign(cache.d_Z_II.ptr<float>(), cache.d_Z_II.ptr<float>() + static_cast<size_t>(I) * I * kCz);
        host_out->Q_L_init.assign(cache.d_Q_L_init.ptr<float>(), cache.d_Q_L_init.ptr<float>() + static_cast<size_t>(L) * kCAtom);
        host_out->C_L.assign(cache.d_C_L.ptr<float>(), cache.d_C_L.ptr<float>() + static_cast<size_t>(L) * kCAtom);
        host_out->P_LL.assign(cache.d_P_LL.ptr<float>(), cache.d_P_LL.ptr<float>() + static_cast<size_t>(L) * L * kCAtomPair);
    }

    scratch_arena_.reset();
}

// ============================================================================
// RFD3DiffusionModule (Single-Step Execution)
// ============================================================================

size_t Rfd3Engine::estimate_step_scratch_bytes(int B, int I, int L) const {
    size_t BI = static_cast<size_t>(B) * I;
    size_t BL = static_cast<size_t>(B) * L;
    size_t BII = static_cast<size_t>(B) * I * I;

    size_t floats =
        BL * (3 * 3 + kCAtom * 4 + kCToken + kCTEmbed) +
        BI * (3 * 3 + kCToken * 2 + kCs * 2 + kCTEmbed) +
        BII * (kCz + 2 * kDistoBins + 16) +
        std::max<size_t>({
            BII * (kCz * 10 + 16) + BI * (kCs * 10),
            BI * (kCToken * 10 + kCs) + BII * 16,
            BL * (kCAtom * 12 + 128 * 4) + BI * (kCToken * 2 + 128 * 4),
            BI * 3 * (256 + 128 * 2) + BL * (kCAtom * 6)
        });
    size_t ints = BL * kAtomAttnKeys + BI * kTokenAttnKeys;
    return floats * sizeof(float) + ints * sizeof(int32_t) + (16ULL << 20);
}

size_t Rfd3Engine::estimate_step_f16_bytes(int B, int I, int L) const {
    size_t BI = static_cast<size_t>(B) * I;
    size_t BL = static_cast<size_t>(B) * L;
    size_t BII = static_cast<size_t>(B) * I * I;
    size_t max_elems = std::max<size_t>({
        BII * (4 * kCz),
        BI * (2 * kCToken),
        BL * (2 * kCAtom),
        BII * (kCz + 2 * kDistoBins)
    });
    return max_elems * sizeof(uint16_t) + (4ULL << 20);
}

void Rfd3Engine::run_diffusion_module_device(const Rfd3InitCache& cache,
                                             const MetalSlice& d_X_noisy,
                                             float t_val,
                                             const MetalSlice& d_X_out,
                                             const MetalSlice& d_seq_logits,
                                             const MetalSlice& d_seq_indices,
                                             int B,
                                             int n_recycle) {
    MetalArenaScope step_scope(scratch_arena_);
    const int I = cache.I;
    const int L = cache.L;
    const int BI = B * I;
    const int BL = B * L;
    const int BII = B * I * I;

    // Step-scoped buffers preserved across recycles
    MetalSlice d_atom_indices = scratch_arena_.alloc<int32_t>(static_cast<size_t>(BL) * cache.k_atom);
    MetalSlice d_tok_indices = scratch_arena_.alloc<int32_t>(static_cast<size_t>(BI) * cache.k_tok);
    MetalSlice d_R_unif = scratch_arena_.alloc<float>(static_cast<size_t>(BL) * 3);
    MetalSlice d_R_noisy = scratch_arena_.alloc<float>(static_cast<size_t>(BL) * 3);
    MetalSlice d_R_unif_ca = scratch_arena_.alloc<float>(static_cast<size_t>(BI) * 3);
    MetalSlice d_X_noisy_ca = scratch_arena_.alloc<float>(static_cast<size_t>(BI) * 3);
    MetalSlice d_X_self_ca = scratch_arena_.alloc<float>(static_cast<size_t>(BI) * 3);

    MetalSlice d_Q_L_base = scratch_arena_.alloc<float>(static_cast<size_t>(BL) * kCAtom);
    MetalSlice d_C_L_b = scratch_arena_.alloc<float>(static_cast<size_t>(BL) * kCAtom);
    MetalSlice d_S_I_base = scratch_arena_.alloc<float>(static_cast<size_t>(BI) * kCs);
    MetalSlice d_A_I_base = scratch_arena_.alloc<float>(static_cast<size_t>(BI) * kCToken);

    // Recycle-local buffers
    MetalSlice d_S_rec = scratch_arena_.alloc<float>(static_cast<size_t>(BI) * kCs);
    MetalSlice d_Z_rec = scratch_arena_.alloc<float>(static_cast<size_t>(BII) * kCz);
    MetalSlice d_A_rec = scratch_arena_.alloc<float>(static_cast<size_t>(BI) * kCToken);
    MetalSlice d_Q_rec = scratch_arena_.alloc<float>(static_cast<size_t>(BL) * kCAtom);

    // 1. Atom attention indices [B, L, k_atom]
    if (L <= cache.k_atom) {
        Rfd3SparseIdxParams sp{B, L, L, 0, 0, 0};
        ctx_.dispatch_1d("rfd3_fill_identity_indices_kernel",
                         static_cast<size_t>(BL) * L, 256,
                         {{d_atom_indices, 0}},
                         &sp, sizeof(sp), 1);
    } else if (cache.n_chains <= 3) {
        Rfd3SparseIdxParams sp{B, L, cache.k_atom, 0, 0, 0};
        ctx_.dispatch_grid("rfd3_sparse_attn_indices_regular_kernel",
                           static_cast<uint32_t>(BL), 1, 1,
                           128, 1, 1,
                           {{d_X_noisy, 0}, {cache.d_atom_forced_mask, 1}, {d_atom_indices, 2}},
                           &sp, sizeof(sp), 3);
    } else {
        int k_inter = std::max(32, cache.k_atom / 4);
        int k_intra = cache.k_atom - k_inter;
        Rfd3SparseIdxParams sp{B, L, cache.k_atom, kAtomSeqNeigh, k_intra, k_inter};
        ctx_.dispatch_grid("rfd3_sparse_attn_indices_interchain_kernel",
                           static_cast<uint32_t>(BL), 1, 1,
                           128, 1, 1,
                           {{d_X_noisy, 0}, {cache.d_atom_to_token, 1}, {cache.d_atom_chain_id, 2},
                            {cache.d_atom_forced_mask, 3}, {d_atom_indices, 4}},
                           &sp, sizeof(sp), 5);
    }

    // 2. Scale positions in
    {
        Rfd3TimeParams tp{B, L, 3, t_val};
        ctx_.dispatch_1d("rfd3_scale_positions_in_kernel",
                         static_cast<size_t>(BL) * 3, 256,
                         {{d_X_noisy, 0}, {cache.d_is_fixed_atom, 1}, {d_R_unif, 2}, {d_R_noisy, 3}},
                         &tp, sizeof(tp), 4);
    }

    // 3. A_I = process_a(R_noisy_L, tok_idx)
    {
        MetalArenaScope sc(scratch_arena_);
        MetalSlice tmp_a_atoms = scratch_arena_.alloc<float>(static_cast<size_t>(BL) * kCToken);
        linear_op(d_R_noisy, weights_.dm_process_a, tmp_a_atoms, BL);
        Rfd3ScatterMeanParams sm{B, L, I, kCToken};
        ctx_.dispatch_1d("rfd3_scatter_mean_csr_kernel",
                         static_cast<size_t>(BI) * kCToken, 256,
                         {{tmp_a_atoms, 0}, {cache.d_csr_offsets, 1}, {cache.d_csr_indices, 2}, {d_A_I_base, 3}},
                         &sm, sizeof(sm), 4);
    }

    // 4. Q_L = Q_L_init[None] + process_r(R_noisy_L)
    {
        linear_op(d_R_noisy, weights_.dm_process_r, d_Q_L_base, BL);
        size_t tot = static_cast<size_t>(BL) * kCAtom;
        Rfd3ElemParams ep{static_cast<uint64_t>(tot), static_cast<uint64_t>(L) * kCAtom};
        ctx_.dispatch_1d("rfd3_add_bcast_batch_kernel", tot, 256,
                         {{cache.d_Q_L_init, 0}, {d_Q_L_base, 1}},
                         &ep, sizeof(ep), 2);
    }

    // 5. C_L = C_L_init[None] + process_time_(t_L, 0); C_L += process_c(C_L)
    {
        MetalArenaScope sc(scratch_arena_);
        size_t tot_cl = static_cast<size_t>(BL) * kCAtom;
        Rfd3ElemParams ep_cp{static_cast<uint64_t>(tot_cl), static_cast<uint64_t>(L) * kCAtom};
        ctx_.dispatch_1d("rfd3_copy_bcast_batch_kernel", tot_cl, 256,
                         {{cache.d_C_L, 0}, {d_C_L_b, 1}},
                         &ep_cp, sizeof(ep_cp), 2);

        MetalSlice f_emb = scratch_arena_.alloc<float>(static_cast<size_t>(BL) * kCTEmbed);
        MetalSlice t_proj = scratch_arena_.alloc<float>(static_cast<size_t>(BL) * kCAtom);
        Rfd3TimeParams tp_f{B, L, kCTEmbed, t_val};
        ctx_.dispatch_1d("rfd3_fourier_time_embed_kernel",
                         static_cast<size_t>(BL) * kCTEmbed, 256,
                         {{cache.d_is_fixed_atom, 0}, {weights_.dm_fourier_w[0], 1},
                          {weights_.dm_fourier_b[0], 2}, {f_emb, 3}},
                         &tp_f, sizeof(tp_f), 4);
        rmsnorm_op(f_emb, weights_.dm_proc_n_ln[0], f_emb, BL, kCTEmbed);
        linear_op(f_emb, weights_.dm_proc_n_lin[0], t_proj, BL);

        Rfd3TimeParams tp_m{B, L, kCAtom, t_val};
        ctx_.dispatch_1d("rfd3_add_masked_time_kernel", tot_cl, 256,
                         {{d_C_L_b, 0}, {t_proj, 1}, {cache.d_is_fixed_atom, 2}},
                         &tp_m, sizeof(tp_m), 3);

        rmsnorm_op(d_C_L_b, weights_.dm_proc_c_ln, t_proj, BL, kCAtom);
        linear_op(t_proj, weights_.dm_proc_c_lin, d_C_L_b, BL, 1.0f);
    }

    // 6. S_I = S_I_downcast[None] + process_time_(t_I, 1)
    {
        MetalArenaScope sc(scratch_arena_);
        size_t tot_si = static_cast<size_t>(BI) * kCs;
        Rfd3ElemParams ep_cp{static_cast<uint64_t>(tot_si), static_cast<uint64_t>(I) * kCs};
        ctx_.dispatch_1d("rfd3_copy_bcast_batch_kernel", tot_si, 256,
                         {{cache.d_S_I_downcast, 0}, {d_S_I_base, 1}},
                         &ep_cp, sizeof(ep_cp), 2);

        MetalSlice f_emb = scratch_arena_.alloc<float>(static_cast<size_t>(BI) * kCTEmbed);
        MetalSlice t_proj = scratch_arena_.alloc<float>(static_cast<size_t>(BI) * kCs);
        Rfd3TimeParams tp_f{B, I, kCTEmbed, t_val};
        ctx_.dispatch_1d("rfd3_fourier_time_embed_kernel",
                         static_cast<size_t>(BI) * kCTEmbed, 256,
                         {{cache.d_is_fixed_tok, 0}, {weights_.dm_fourier_w[1], 1},
                          {weights_.dm_fourier_b[1], 2}, {f_emb, 3}},
                         &tp_f, sizeof(tp_f), 4);
        rmsnorm_op(f_emb, weights_.dm_proc_n_ln[1], f_emb, BI, kCTEmbed);
        linear_op(f_emb, weights_.dm_proc_n_lin[1], t_proj, BI);

        Rfd3TimeParams tp_m{B, I, kCs, t_val};
        ctx_.dispatch_1d("rfd3_add_masked_time_kernel", tot_si, 256,
                         {{d_S_I_base, 0}, {t_proj, 1}, {cache.d_is_fixed_tok, 2}},
                         &tp_m, sizeof(tp_m), 3);
    }

    // 7. Atom Encoder (3 blocks)
    for (int b = 0; b < kEncoderBlocks; ++b) {
        run_local_attn_block(weights_.dm_encoder[b], d_Q_L_base, d_C_L_b, cache.d_P_LL, d_atom_indices,
                             B, L, cache.k_atom, kCAtom, kCAtom, kCAtomPair, 4, true, scratch_arena_);
    }

    // 8. A_I = downcast_q(Q_L, A_I, S_I)
    run_downcast(weights_.dm_downcast_q, d_Q_L_base, d_A_I_base, &d_S_I_base, d_A_I_base,
                 B, I, L, cache.d_csr_offsets, cache.d_csr_indices, scratch_arena_);

    // Gather CA coords once for R_L_uniform and X_noisy
    {
        Rfd3GatherCaParams gp{B, L, I, 0};
        size_t tot_ca = static_cast<size_t>(BI) * 3;
        ctx_.dispatch_1d("rfd3_gather_ca_coords_kernel", tot_ca, 256,
                         {{d_R_unif, 0}, {cache.d_ca_idx, 1}, {d_R_unif_ca, 2}},
                         &gp, sizeof(gp), 3);
        ctx_.dispatch_1d("rfd3_gather_ca_coords_kernel", tot_ca, 256,
                         {{d_X_noisy, 0}, {cache.d_ca_idx, 1}, {d_X_noisy_ca, 2}},
                         &gp, sizeof(gp), 3);
    }

    // 9. Recycle loop (default n_recycle = 2)
    for (int rec = 0; rec < n_recycle; ++rec) {
        ctx_.copy(d_S_rec, d_S_I_base, static_cast<size_t>(BI) * kCs * sizeof(float));
        ctx_.copy(d_A_rec, d_A_I_base, static_cast<size_t>(BI) * kCToken * sizeof(float));
        ctx_.copy(d_Q_rec, d_Q_L_base, static_cast<size_t>(BL) * kCAtom * sizeof(float));

        // 9a. DiffusionTokenEncoder
        for (int b = 0; b < 2; ++b) {
            run_transition(weights_.dm_dte_trans_1[b], d_S_rec, d_S_rec, BI, kCs, 2, scratch_arena_);
        }

        {
            MetalArenaScope sc(scratch_arena_);
            constexpr int kCatDim = kCz + 2 * kDistoBins;
            MetalSlice z_cat = scratch_arena_.alloc<float>(static_cast<size_t>(BII) * kCatDim);
            Rfd3DteConcatParams dp{B, I, (rec == 0 ? 0 : 1), 0};
            ctx_.dispatch_1d("rfd3_build_dte_z_concat_kernel",
                             static_cast<size_t>(BII), 256,
                             {{cache.d_Z_II, 0}, {d_R_unif_ca, 1},
                              {(rec == 0 ? MetalSlice{} : d_X_self_ca), 2}, {z_cat, 3}},
                             &dp, sizeof(dp), 4);
            rmsnorm_op(z_cat, weights_.dm_dte_proc_z_ln, z_cat, BII, kCatDim);
            linear_op(z_cat, weights_.dm_dte_proc_z_lin, d_Z_rec, BII);
        }

        for (int b = 0; b < 2; ++b) {
            run_transition(weights_.dm_dte_trans_2[b], d_Z_rec, d_Z_rec, BII, kCz, 2, scratch_arena_);
        }

        for (int b = 0; b < kDiffPairformerBlocks; ++b) {
            run_pairformer_block(weights_.dm_dte_pairformer[b], d_S_rec, d_Z_rec, B, I, scratch_arena_);
        }

        // 9b. LocalTokenTransformer (18 blocks)
        const MetalSlice& tok_coords = (rec == 0) ? d_X_noisy_ca : d_X_self_ca;
        if (I <= cache.k_tok) {
            Rfd3SparseIdxParams sp{B, I, I, 0, 0, 0};
            ctx_.dispatch_1d("rfd3_fill_identity_indices_kernel",
                             static_cast<size_t>(BI) * I, 256,
                             {{d_tok_indices, 0}},
                             &sp, sizeof(sp), 1);
        } else if (cache.n_chains <= 3) {
            Rfd3SparseIdxParams sp{B, I, cache.k_tok, 0, 0, 0};
            ctx_.dispatch_grid("rfd3_sparse_attn_indices_regular_kernel",
                               static_cast<uint32_t>(BI), 1, 1,
                               128, 1, 1,
                               {{tok_coords, 0}, {cache.d_tok_forced_mask, 1}, {d_tok_indices, 2}},
                               &sp, sizeof(sp), 3);
        } else {
            int k_inter = std::max(32, cache.k_tok / 4);
            int k_intra = cache.k_tok - k_inter;
            Rfd3SparseIdxParams sp{B, I, cache.k_tok, kTokenSeqNeigh, k_intra, k_inter};
            ctx_.dispatch_grid("rfd3_sparse_attn_indices_interchain_kernel",
                               static_cast<uint32_t>(BI), 1, 1,
                               128, 1, 1,
                               {{tok_coords, 0}, {cache.d_tok_arange, 1}, {cache.d_tok_chain_id, 2},
                                {cache.d_tok_forced_mask, 3}, {d_tok_indices, 4}},
                               &sp, sizeof(sp), 5);
        }

        for (int b = 0; b < kTransformerBlocks; ++b) {
            run_local_attn_block(weights_.dm_transformer[b], d_A_rec, d_S_rec, d_Z_rec, d_tok_indices,
                                 B, I, cache.k_tok, kCToken, kCs, kCz, 16, false, scratch_arena_);
        }

        // 9c. CompactStreamingDecoder (3 blocks of Upcast + AtomTransformer, then Downcast)
        for (int b = 0; b < kDecoderBlocks; ++b) {
            run_upcast(weights_.dm_decoder_upcast[b], d_Q_rec, d_A_rec, d_Q_rec,
                       B, I, L, cache.d_atom_to_token, scratch_arena_);
            run_local_attn_block(weights_.dm_decoder_atom[b], d_Q_rec, d_C_L_b, cache.d_P_LL, d_atom_indices,
                                 B, L, cache.k_atom, kCAtom, kCAtom, kCAtomPair, 4, true, scratch_arena_);
        }
        if (rec == n_recycle - 1) {
            run_downcast(weights_.dm_decoder_downcast, d_Q_rec, d_A_rec, &d_S_rec, d_A_rec,
                         B, I, L, cache.d_csr_offsets, cache.d_csr_indices, scratch_arena_);
        }

        // 9d. Coordinate update & EDM output scaling
        {
            MetalArenaScope sc(scratch_arena_);
            MetalSlice q_norm = scratch_arena_.alloc<float>(static_cast<size_t>(BL) * kCAtom);
            MetalSlice r_upd = scratch_arena_.alloc<float>(static_cast<size_t>(BL) * 3);
            rmsnorm_op(d_Q_rec, weights_.dm_to_r_update_ln, q_norm, BL, kCAtom);
            linear_op(q_norm, weights_.dm_to_r_update_lin, r_upd, BL);
            Rfd3TimeParams tp{B, L, 3, t_val};
            ctx_.dispatch_1d("rfd3_scale_positions_out_kernel",
                             static_cast<size_t>(BL) * 3, 256,
                             {{r_upd, 0}, {d_X_noisy, 1}, {cache.d_is_fixed_atom, 2}, {d_X_out, 3}},
                             &tp, sizeof(tp), 4);
        }

        if (rec < n_recycle - 1) {
            Rfd3GatherCaParams gp{B, L, I, 0};
            ctx_.dispatch_1d("rfd3_gather_ca_coords_kernel",
                             static_cast<size_t>(BI) * 3, 256,
                             {{d_X_out, 0}, {cache.d_ca_idx, 1}, {d_X_self_ca, 2}},
                             &gp, sizeof(gp), 3);
        } else {
            linear_op(d_A_rec, weights_.dm_seq_head, d_seq_logits, BI);
            Rfd3SeqDecodeParams sp{B, I};
            ctx_.dispatch_1d("rfd3_decode_sequence_head_kernel",
                             static_cast<size_t>(BI), 256,
                             {{d_seq_logits, 0}, {weights_.dm_seq_valid_mask, 1}, {d_seq_indices, 2}},
                             &sp, sizeof(sp), 3);
        }
    }
}

// ============================================================================
// Public Single-Step Entrypoint (for exact FP32 oracle verification)
// ============================================================================

Rfd3StepOutputsHost Rfd3Engine::run_single_step(const float* h_X_noisy,
                                                int B,
                                                float t,
                                                int n_recycle,
                                                bool use_ref_cache) {
    const Rfd3InitCache& cache = use_ref_cache ? ref_cache_ : main_cache_;
    if (use_ref_cache ? !has_ref_cache_ : !has_main_cache_) {
        throw std::runtime_error("Rfd3Engine::run_single_step called before prepare_design");
    }

    const size_t bl = static_cast<size_t>(B) * cache.L;
    const size_t bi = static_cast<size_t>(B) * cache.I;

    size_t io_bytes = (bl * 3 * 2 + bi * kRestypeDim) * sizeof(float) + bi * sizeof(int32_t) + 4096;
    size_t step_need = estimate_step_scratch_bytes(B, cache.I, cache.L);
    scratch_arena_.reset();
    scratch_arena_.reserve(io_bytes + step_need);
    if (!cfg_.exact_fp32) {
        f16_scratch_arena_.reset();
        f16_scratch_arena_.reserve(estimate_step_f16_bytes(B, cache.I, cache.L));
    }

    MetalSlice d_x_in = scratch_arena_.alloc<float>(bl * 3);
    MetalSlice d_x_out = scratch_arena_.alloc<float>(bl * 3);
    MetalSlice d_seq_logits = scratch_arena_.alloc<float>(bi * kRestypeDim);
    MetalSlice d_seq_idx = scratch_arena_.alloc<int32_t>(bi);

    std::memcpy(d_x_in.cpu_ptr, h_X_noisy, bl * 3 * sizeof(float));

    const bool use_batch = cfg_.use_cuda_graphs;
    if (use_batch) ctx_.begin_batch();
    run_diffusion_module_device(cache, d_x_in, t, d_x_out, d_seq_logits, d_seq_idx, B, n_recycle);
    if (use_batch) ctx_.commit_and_wait();

    Rfd3StepOutputsHost out;
    out.X_L.assign(d_x_out.ptr<float>(), d_x_out.ptr<float>() + bl * 3);
    out.sequence_logits.assign(d_seq_logits.ptr<float>(), d_seq_logits.ptr<float>() + bi * kRestypeDim);
    out.sequence_indices.assign(d_seq_idx.ptr<int32_t>(), d_seq_idx.ptr<int32_t>() + bi);
    return out;
}

// ============================================================================
// Full EDM Sampler Rollout (AF3 solver + optional CFG + optional Symmetry)
// ============================================================================

Rfd3DesignResult Rfd3Engine::run_design(const Rfd3Features& feat,
                                        const Rfd3SamplerConfig& scfg,
                                        const float* h_init_unit_noise,
                                        const float* h_step_unit_noise,
                                        const std::vector<float>* custom_schedule) {
    auto t0 = std::chrono::steady_clock::now();

    const int B = std::max(1, scfg.n_designs);
    const bool use_cfg = scfg.use_cfg && (std::fabs(scfg.cfg_scale - 1.0f) > 1e-6f);
    prepare_design(feat, use_cfg, nullptr);

    const int I = main_cache_.I;
    const int L = main_cache_.L;
    const size_t bl = static_cast<size_t>(B) * L;
    const size_t bi = static_cast<size_t>(B) * I;
    const int L_ref = use_cfg ? ref_cache_.L : L;
    const int I_ref = use_cfg ? ref_cache_.I : I;
    const size_t bl_ref = static_cast<size_t>(B) * L_ref;
    const size_t bi_ref = static_cast<size_t>(B) * I_ref;

    std::vector<float> schedule = custom_schedule ? *custom_schedule : build_af3_noise_schedule(scfg);
    const int n_steps = static_cast<int>(schedule.size()) - 1;

    scratch_arena_.reset();
    size_t rollout_base_need =
        (bl * 3 * 5 + bi * kRestypeDim + bl_ref * 3 * 2 + bi_ref * kRestypeDim) * sizeof(float) +
        (bi + bi_ref) * sizeof(int32_t) + (4ULL << 20);
    size_t step_need = std::max(
        estimate_step_scratch_bytes(B, I, L),
        use_cfg ? estimate_step_scratch_bytes(B, I_ref, L_ref) : size_t(0));
    scratch_arena_.reserve(rollout_base_need + step_need);

    if (!cfg_.exact_fp32) {
        size_t f16_need = std::max(
            estimate_step_f16_bytes(B, I, L),
            use_cfg ? estimate_step_f16_bytes(B, I_ref, L_ref) : size_t(0));
        f16_scratch_arena_.reset();
        f16_scratch_arena_.reserve(f16_need);
    }

    MetalSlice d_x_cur = scratch_arena_.alloc<float>(bl * 3);
    MetalSlice d_x_noisy = scratch_arena_.alloc<float>(bl * 3);
    MetalSlice d_x_den = scratch_arena_.alloc<float>(bl * 3);
    MetalSlice d_x_sym_tmp = scratch_arena_.alloc<float>(bl * 3);
    MetalSlice d_unit_eps = h_step_unit_noise ? scratch_arena_.alloc<float>(bl * 3) : MetalSlice{};
    MetalSlice d_seq_logits = scratch_arena_.alloc<float>(bi * kRestypeDim);
    MetalSlice d_seq_idx = scratch_arena_.alloc<int32_t>(bi);

    MetalSlice d_x_noisy_ref = use_cfg ? scratch_arena_.alloc<float>(bl_ref * 3) : MetalSlice{};
    MetalSlice d_x_den_ref = use_cfg ? scratch_arena_.alloc<float>(bl_ref * 3) : MetalSlice{};
    MetalSlice d_seq_logits_ref = use_cfg ? scratch_arena_.alloc<float>(bi_ref * kRestypeDim) : MetalSlice{};
    MetalSlice d_seq_idx_ref = use_cfg ? scratch_arena_.alloc<int32_t>(bi_ref) : MetalSlice{};

    const size_t bl3 = bl * 3;
    const bool do_sym = scfg.use_symmetry && main_cache_.has_symmetry;
    const int sym_stop_step = static_cast<int>(std::floor(n_steps * scfg.sym_step_frac));
    const int sym_com = (scfg.partial_diffusion || main_cache_.held_motif) ? 0 : 1;
    const bool use_batch = cfg_.use_cuda_graphs;

    // Initialize X_L = base_coords + c0 * N(0, 1) * (~is_fixed)
    if (h_init_unit_noise != nullptr) {
        std::memcpy(d_x_noisy.cpu_ptr, h_init_unit_noise, bl3 * sizeof(float));
    }
    if (use_batch) ctx_.begin_batch();
    if (h_init_unit_noise != nullptr) {
        Rfd3ElemParams ep{static_cast<uint64_t>(bl3), static_cast<uint64_t>(L) * 3};
        ctx_.dispatch_1d("rfd3_copy_bcast_batch_kernel", bl3, 256,
                         {{main_cache_.d_coord_to_be_noised, 0}, {d_x_cur, 1}},
                         &ep, sizeof(ep), 2);
        Rfd3NoiseParams np{0, B, L, schedule[0], 0};
        ctx_.dispatch_1d("rfd3_add_given_noise_kernel", bl3, 256,
                         {{d_x_cur, 0}, {d_x_noisy, 1}, {main_cache_.d_is_fixed_atom, 2}, {d_x_cur, 3}},
                         &np, sizeof(np), 4);
    } else {
        size_t n4 = (bl3 + 3) / 4;
        Rfd3NoiseParams np{scfg.seed, B, L, schedule[0], 0};
        ctx_.dispatch_1d("rfd3_init_x_kernel", n4, 256,
                         {{main_cache_.d_coord_to_be_noised, 0}, {main_cache_.d_is_fixed_atom, 1}, {d_x_cur, 2}},
                         &np, sizeof(np), 3);
    }

    if (do_sym) {
        Rfd3SymParams sp{B, L, sym_com, 0};
        ctx_.dispatch_grid("rfd3_apply_symmetry_com_and_transform_kernel",
                           static_cast<uint32_t>(B), 1, 1,
                           256, 1, 1,
                           {{d_x_cur, 0}, {d_x_sym_tmp, 1}, {main_cache_.d_asu_src_atom, 2},
                            {main_cache_.d_sym_transform_id, 3}, {main_cache_.d_sym_R, 4},
                            {main_cache_.d_sym_t, 5}},
                           &sp, sizeof(sp), 6);
    }
    if (use_batch) ctx_.commit_and_wait();

    // EDM denoising loop (1 batched command buffer per step to stay well under macOS GPU watchdog)
    for (int step = 0; step < n_steps; ++step) {
        float c_tm1 = schedule[step];
        float c_t = schedule[step + 1];
        float gamma = (c_t > scfg.gamma_min) ? scfg.gamma_0 : 0.0f;
        float t_hat = c_tm1 * (gamma + 1.0f);
        float d_t = c_t - t_hat;
        float sigma_eps = scfg.noise_scale * std::sqrt(std::max(0.0f, t_hat * t_hat - c_tm1 * c_tm1));

        if (h_step_unit_noise != nullptr) {
            std::memcpy(d_unit_eps.cpu_ptr,
                        h_step_unit_noise + static_cast<size_t>(step) * bl3,
                        bl3 * sizeof(float));
        }

        if (use_batch) ctx_.begin_batch();

        if (h_step_unit_noise != nullptr) {
            Rfd3NoiseParams np{0, B, L, sigma_eps, 0};
            ctx_.dispatch_1d("rfd3_add_given_noise_kernel", bl3, 256,
                             {{d_x_cur, 0}, {d_unit_eps, 1}, {main_cache_.d_is_fixed_atom, 2}, {d_x_noisy, 3}},
                             &np, sizeof(np), 4);
        } else {
            size_t n4 = (bl3 + 3) / 4;
            Rfd3NoiseParams np{scfg.seed, B, L, sigma_eps, static_cast<uint32_t>(step + 1)};
            ctx_.dispatch_1d("rfd3_add_step_noise_kernel", n4, 256,
                             {{d_x_cur, 0}, {main_cache_.d_is_fixed_atom, 1}, {d_x_noisy, 2}},
                             &np, sizeof(np), 3);
        }

        if (do_sym && step < sym_stop_step) {
            Rfd3SymParams sp{B, L, sym_com, 0};
            ctx_.dispatch_grid("rfd3_apply_symmetry_com_and_transform_kernel",
                               static_cast<uint32_t>(B), 1, 1,
                               256, 1, 1,
                               {{d_x_noisy, 0}, {d_x_sym_tmp, 1}, {main_cache_.d_asu_src_atom, 2},
                                {main_cache_.d_sym_transform_id, 3}, {main_cache_.d_sym_R, 4},
                                {main_cache_.d_sym_t, 5}},
                               &sp, sizeof(sp), 6);
        }

        run_diffusion_module_device(main_cache_, d_x_noisy, t_hat, d_x_den,
                                    d_seq_logits, d_seq_idx, B, scfg.n_recycle);

        bool apply_cfg_step = use_cfg && (scfg.cfg_t_max < 0.0f || c_t > scfg.cfg_t_max);
        if (apply_cfg_step) {
            size_t bl_ref3 = bl_ref * 3;
            Rfd3StripCoordsParams scp{B, L, L_ref, 0};
            ctx_.dispatch_1d("rfd3_strip_coords_kernel", bl_ref3, 256,
                             {{d_x_noisy, 0}, {d_x_noisy_ref, 1}},
                             &scp, sizeof(scp), 2);
            run_diffusion_module_device(ref_cache_, d_x_noisy_ref, t_hat, d_x_den_ref,
                                        d_seq_logits_ref, d_seq_idx_ref, B, scfg.n_recycle);
        }

        {
            Rfd3EdmUpdateParams ep{
                B, L, L_ref, apply_cfg_step ? 1 : 0,
                t_hat, d_t, scfg.step_scale, scfg.cfg_scale,
            };
            ctx_.dispatch_1d("rfd3_edm_update_kernel", bl3, 256,
                             {{d_x_noisy, 0}, {d_x_den, 1},
                              {apply_cfg_step ? d_x_den_ref : MetalSlice{}, 2},
                              {d_x_cur, 3}},
                             &ep, sizeof(ep), 4);
        }

        if (do_sym && step < sym_stop_step) {
            Rfd3SymParams sp{B, L, sym_com, 0};
            ctx_.dispatch_grid("rfd3_apply_symmetry_com_and_transform_kernel",
                               static_cast<uint32_t>(B), 1, 1,
                               256, 1, 1,
                               {{d_x_cur, 0}, {d_x_sym_tmp, 1}, {main_cache_.d_asu_src_atom, 2},
                                {main_cache_.d_sym_transform_id, 3}, {main_cache_.d_sym_R, 4},
                                {main_cache_.d_sym_t, 5}},
                               &sp, sizeof(sp), 6);
        }

        if (use_batch) ctx_.commit_and_wait();
    }

    Rfd3DesignResult res;
    res.n_designs = B;
    res.I = I;
    res.L = L;
    res.X_L.assign(d_x_cur.ptr<float>(), d_x_cur.ptr<float>() + bl3);
    res.sequence_logits.assign(d_seq_logits.ptr<float>(), d_seq_logits.ptr<float>() + bi * kRestypeDim);
    res.sequence_indices.assign(d_seq_idx.ptr<int32_t>(), d_seq_idx.ptr<int32_t>() + bi);

    res.sequences.reserve(B);
    res.pdbs.reserve(B);
    res.cifs.reserve(B);
    res.metrics.reserve(B);
    for (int b = 0; b < B; ++b) {
        const float* xb = res.X_L.data() + static_cast<size_t>(b) * L * 3;
        const float* lb = res.sequence_logits.data() + static_cast<size_t>(b) * I * kRestypeDim;
        const int32_t* sb = res.sequence_indices.data() + static_cast<size_t>(b) * I;
        res.sequences.push_back(decode_sequence_string(feat, sb));
        res.pdbs.push_back(format_pdb(feat, xb, sb));
        res.cifs.push_back(format_mmcif(feat, xb, sb, "rfd3_design_" + std::to_string(b)));
        res.metrics.push_back(compute_design_metrics(b, feat, xb, lb));
    }

    auto t1 = std::chrono::steady_clock::now();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

}  // namespace rfd3
}  // namespace vprot
