#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "cudw_reader.hpp"
#include "rfd3_types.hpp"

namespace vprot {
namespace rfd3 {

// ============================================================================
// Structured Weight Views (FP32 master + optional BF16 shadow for 2D GEMMs)
// ============================================================================
struct LinearW {
    const float* w_f32 = nullptr;       // [out, in] row-major
    const __nv_bfloat16* w_bf16 = nullptr;
    const float* bias = nullptr;        // [out] or nullptr
    int out_dim = 0;
    int in_dim = 0;
};

struct TransitionW {
    const float* ln_w = nullptr;        // [c]
    LinearW linear_1;                   // [n*c, c]
    LinearW linear_2;                   // [n*c, c]
    LinearW linear_3;                   // [c, n*c]
};

struct AdaLnW {
    const float* ln_s_w = nullptr;      // [c_s]
    LinearW to_gain;                    // [c_a, c_s] + bias
    LinearW to_bias;                    // [c_a, c_s]
};

struct CondTransitionW {
    AdaLnW ada_ln;
    LinearW linear_1;                   // [2*c_a, c_a]
    LinearW linear_2;                   // [2*c_a, c_a]
    LinearW linear_3;                   // [c_a, 2*c_a]
    LinearW linear_out_proj;            // [c_a, c_s] + bias
};

struct GcaW {
    const float* ln_q_w = nullptr;      // [c_q]
    const float* ln_kv_w = nullptr;     // [c_kv]
    LinearW to_q;                       // [128, c_q]
    LinearW to_k;                       // [128, c_kv]
    LinearW to_v;                       // [128, c_kv]
    LinearW to_g;                       // [128, c_q]
    const float* q_norm_w = nullptr;    // [128]
    const float* k_norm_w = nullptr;    // [128]
    LinearW to_out;                     // [c_q, 128] + bias
};

struct DowncastW {
    GcaW gca;
    bool has_process_s = false;
    const float* proc_s_ln = nullptr;   // [c_s]
    LinearW proc_s_lin;                 // [c_tok, c_s]
};

struct PairformerBlockW {
    TransitionW z_transition;           // c=128, n=4
    TransitionW s_transition;           // c=384, n=4
    // AttentionPairBiasPairformerDeepspeed
    const float* attn_ln_0 = nullptr;   // [128]
    const float* attn_ln_1 = nullptr;   // [384]
    LinearW to_q;                       // [384, 384] + bias (NO norm!)
    LinearW to_k;                       // [384, 384]
    const float* to_k_ln = nullptr;     // [384]
    LinearW to_v;                       // [384, 384]
    const float* to_v_ln = nullptr;     // [384]
    LinearW to_b;                       // [16, 128]
    LinearW to_g;                       // [384, 384]
    LinearW to_a;                       // [384, 384]
};

struct LocalAttnBlockW {
    // LocalAttentionPairBias
    AdaLnW ada_ln_1;
    LinearW to_q;                       // [c_a, c_a]
    LinearW to_k;                       // [c_a, c_a]
    LinearW to_v;                       // [c_a, c_a]
    LinearW to_g;                       // [c_a, c_a]
    LinearW to_b;                       // [n_head, c_pair]
    const float* ln_q = nullptr;        // [c_a]
    const float* ln_k = nullptr;        // [c_a]
    LinearW to_o;                       // [c_a, c_a]
    LinearW linear_out_proj;            // [c_a, c_s] + bias
    // ConditionedTransitionBlock
    CondTransitionW transition;
};

struct Atom1dEmbedderW {
    LinearW ref_atom_name_chars;        // [C, 256]
    LinearW ref_element;                // [C, 128]
    LinearW ref_charge;                 // [C, 1]
    LinearW ref_mask;                   // [C, 1]
    LinearW ref_is_motif_fixed_coord;   // [C, 1]
    LinearW ref_is_motif_unindexed;     // [C, 1]
    LinearW has_zero_occupancy;         // [C, 1]
    LinearW ref_pos;                    // [C, 3]
    LinearW ref_atomwise_rasa;          // [C, 3]
    LinearW active_donor;               // [C, 1]
    LinearW active_acceptor;            // [C, 1]
    LinearW is_atom_level_hotspot;      // [C, 1]
};

struct Token1dEmbedderW {
    LinearW ref_motif_token_type;       // [384, 3]
    LinearW restype;                    // [384, 32]
    LinearW ref_plddt;                  // [384, 1]
    LinearW is_non_loopy;               // [384, 1]
};

// ============================================================================
// Complete RFdiffusion3 Weight Slab Owner (CUDW v1 -> GPU FP32 + BF16 shadow)
// ============================================================================
__global__ inline void f32_to_bf16_slab_kernel(const float* __restrict__ src,
                                               __nv_bfloat16* __restrict__ dst,
                                               size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __float2bfloat16(src[idx]);
    }
}

class Rfd3Weights {
public:
    // --- TokenInitializer ---
    Token1dEmbedderW ti_token_1d;
    Atom1dEmbedderW ti_atom_1d_1;       // out=384
    Atom1dEmbedderW ti_atom_1d_2;       // out=128
    TransitionW ti_trans_post_token;    // c=384, n=2
    DowncastW ti_downcast_atom;         // c_q=384, c_kv=384
    TransitionW ti_trans_post_atom;     // c=384, n=2
    const float* ti_proc_s_init_ln = nullptr;
    LinearW ti_proc_s_init_lin;         // [384, 384]

    LinearW ti_to_z_init_i;             // [128, 384]
    LinearW ti_to_z_init_j;             // [128, 384]
    LinearW ti_rpe1;                    // [128, 141]
    LinearW ti_rpe2;                    // [128, 141]
    LinearW ti_proc_token_bonds;        // [128, 1]
    LinearW ti_ref_pos_tok_inv_dist;    // [128, 1]
    LinearW ti_ref_pos_tok_valid_mask;  // [128, 1]
    PairformerBlockW ti_pairformer[kInitPairformerBlocks];
    const float* ti_proc_z_init_ln = nullptr;  // [256]
    LinearW ti_proc_z_init_lin;         // [128, 256]
    TransitionW ti_trans_1[2];          // c=128, n=2

    const float* ti_proc_s_trunk_ln = nullptr; // [384]
    LinearW ti_proc_s_trunk_lin;        // [128, 384]
    LinearW ti_motif_pos_out_proj;      // [16, 64]
    LinearW ti_motif_pos_valid_mask;    // [16, 1]
    LinearW ti_ref_pos_inv_dist;        // [16, 1]
    LinearW ti_ref_pos_valid_mask;      // [16, 1]
    LinearW ti_proc_single_l;           // [16, 128]
    LinearW ti_proc_single_m;           // [16, 128]
    const float* ti_proc_z_ln = nullptr;       // [128]
    LinearW ti_proc_z_lin;              // [16, 128]
    LinearW ti_pair_mlp[3];             // [16, 16] x 3
    LinearW ti_proc_pll;                // [16, 16]
    LinearW ti_proj_pll;                // [128, 16]

    // --- RFD3DiffusionModule ---
    LinearW dm_process_a;               // [768, 3]
    LinearW dm_process_r;               // [128, 3]
    DowncastW dm_downcast_c;            // c_q=384, c_kv=128
    DowncastW dm_downcast_q;            // c_q=768, c_kv=128, c_s=384
    const float* dm_fourier_w[2] = {nullptr, nullptr};  // [256]
    const float* dm_fourier_b[2] = {nullptr, nullptr};  // [256]
    const float* dm_proc_n_ln[2] = {nullptr, nullptr};  // [256]
    LinearW dm_proc_n_lin[2];           // [128, 256], [384, 256]
    const float* dm_proc_c_ln = nullptr; // [128]
    LinearW dm_proc_c_lin;              // [128, 128]

    LocalAttnBlockW dm_encoder[kEncoderBlocks];  // c_a=128, c_s=128, c_pair=16, H=4

    // DiffusionTokenEncoder
    TransitionW dm_dte_trans_1[2];      // c=384, n=2
    const float* dm_dte_proc_z_ln = nullptr;  // [258]
    LinearW dm_dte_proc_z_lin;          // [128, 258]
    TransitionW dm_dte_trans_2[2];      // c=128, n=2
    PairformerBlockW dm_dte_pairformer[kDiffPairformerBlocks];

    // LocalTokenTransformer (18 blocks: c_a=768, c_s=384, c_pair=128, H=16)
    LocalAttnBlockW dm_transformer[kTransformerBlocks];

    // CompactStreamingDecoder (3 blocks)
    GcaW dm_decoder_upcast[kDecoderBlocks];      // c_q=128, c_kv=256
    LocalAttnBlockW dm_decoder_atom[kDecoderBlocks];  // c_a=128, c_s=128, c_pair=16, H=4
    DowncastW dm_decoder_downcast;               // c_q=768, c_kv=128, c_s=384

    // Heads
    const float* dm_to_r_update_ln = nullptr;    // [128]
    LinearW dm_to_r_update_lin;                  // [3, 128]
    LinearW dm_seq_head;                         // [32, 768] + bias
    const float* dm_seq_valid_mask = nullptr;    // [32] (0.0 or 1.0)

    ~Rfd3Weights() { release(); }

    void release() {
        if (d_f32_slab_) { cudaFree(d_f32_slab_); d_f32_slab_ = nullptr; }
        if (d_bf16_slab_) { cudaFree(d_bf16_slab_); d_bf16_slab_ = nullptr; }
        slab_bytes_ = 0;
        bf16_bytes_ = 0;
        meta_map_.clear();
    }

    size_t f32_bytes() const { return slab_bytes_; }
    size_t bf16_bytes() const { return bf16_bytes_; }

    void load(const std::string& cudw_path, bool build_bf16_shadow) {
        release();
        std::ifstream f(cudw_path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open RFD3 CUDW weight file: " + cudw_path);
        CudwManifest manifest = parse_cudw_stream(f, cudw_path);

        std::vector<uint8_t> host_slab(manifest.slab_bytes);
        read_cudw_slab_into(f, manifest, host_slab.data(), cudw_path);

        cudaError_t err = cudaMalloc(&d_f32_slab_, manifest.slab_bytes);
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string("cudaMalloc RFD3 FP32 weights failed: ") +
                                     cudaGetErrorString(err));
        }
        err = cudaMemcpy(d_f32_slab_, host_slab.data(), manifest.slab_bytes, cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            release();
            throw std::runtime_error(std::string("cudaMemcpy RFD3 FP32 weights failed: ") +
                                     cudaGetErrorString(err));
        }
        slab_bytes_ = manifest.slab_bytes;

        if (build_bf16_shadow) {
            // Mirror slab at half byte offset (16B-aligned offsets -> 8B-aligned BF16 offsets)
            size_t total_f32 = manifest.slab_bytes / sizeof(float);
            bf16_bytes_ = total_f32 * sizeof(__nv_bfloat16);
            err = cudaMalloc(&d_bf16_slab_, bf16_bytes_);
            if (err != cudaSuccess) {
                release();
                throw std::runtime_error(std::string("cudaMalloc RFD3 BF16 shadow failed: ") +
                                         cudaGetErrorString(err));
            }
            int threads = 256;
            int blocks = static_cast<int>((total_f32 + threads - 1) / threads);
            f32_to_bf16_slab_kernel<<<blocks, threads>>>(
                reinterpret_cast<const float*>(d_f32_slab_), d_bf16_slab_, total_f32);
            err = cudaDeviceSynchronize();
            if (err != cudaSuccess) {
                release();
                throw std::runtime_error(std::string("BF16 shadow conversion failed: ") +
                                         cudaGetErrorString(err));
            }
        }

        for (const auto& t : manifest.tensors) {
            meta_map_[t.name] = t;
        }
        bind_all_weights();
    }

private:
    const float* get_f32(const std::string& name, const std::vector<int64_t>& exp_shape) const {
        auto it = meta_map_.find(name);
        if (it == meta_map_.end()) {
            throw std::runtime_error("Missing tensor in RFD3 CUDW: " + name);
        }
        if (it->second.shape != exp_shape) {
            throw std::runtime_error("Shape mismatch for RFD3 tensor: " + name);
        }
        return reinterpret_cast<const float*>(static_cast<const uint8_t*>(d_f32_slab_) + it->second.offset);
    }

    const __nv_bfloat16* get_bf16_for(const std::string& name) const {
        if (!d_bf16_slab_) return nullptr;
        auto it = meta_map_.at(name);
        return d_bf16_slab_ + (it.offset / sizeof(float));
    }

    LinearW get_linear(const std::string& prefix, int out_d, int in_d, bool has_bias = false) const {
        LinearW lw;
        std::string w_name = prefix + ".weight";
        lw.w_f32 = get_f32(w_name, {out_d, in_d});
        lw.w_bf16 = get_bf16_for(w_name);
        lw.out_dim = out_d;
        lw.in_dim = in_d;
        if (has_bias) {
            lw.bias = get_f32(prefix + ".bias", {out_d});
        }
        return lw;
    }

    TransitionW get_transition(const std::string& p, int c, int n) const {
        TransitionW t;
        t.ln_w = get_f32(p + ".layer_norm_1.weight", {c});
        t.linear_1 = get_linear(p + ".linear_1", n * c, c, false);
        t.linear_2 = get_linear(p + ".linear_2", n * c, c, false);
        t.linear_3 = get_linear(p + ".linear_3", c, n * c, false);
        return t;
    }

    AdaLnW get_adaln(const std::string& p, int c_a, int c_s) const {
        AdaLnW a;
        a.ln_s_w = get_f32(p + ".ln_s.weight", {c_s});
        a.to_gain = get_linear(p + ".to_gain.0", c_a, c_s, true);
        a.to_bias = get_linear(p + ".to_bias", c_a, c_s, false);
        return a;
    }

    CondTransitionW get_cond_transition(const std::string& p, int c_a, int c_s) const {
        CondTransitionW t;
        t.ada_ln = get_adaln(p + ".ada_ln", c_a, c_s);
        t.linear_1 = get_linear(p + ".linear_1", 2 * c_a, c_a, false);
        t.linear_2 = get_linear(p + ".linear_2", 2 * c_a, c_a, false);
        t.linear_3 = get_linear(p + ".linear_3", c_a, 2 * c_a, false);
        t.linear_out_proj = get_linear(p + ".linear_output_project.0", c_a, c_s, true);
        return t;
    }

    GcaW get_gca(const std::string& p, int c_q, int c_kv) const {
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

    DowncastW get_downcast(const std::string& p, int c_q, int c_kv, int c_s) const {
        DowncastW d;
        d.gca = get_gca(p + ".gca", c_q, c_kv);
        d.has_process_s = (c_s > 0);
        if (c_s > 0) {
            d.proc_s_ln = get_f32(p + ".process_s.0.weight", {c_s});
            d.proc_s_lin = get_linear(p + ".process_s.1", c_q, c_s, false);
        }
        return d;
    }

    PairformerBlockW get_pairformer(const std::string& p) const {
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

    LocalAttnBlockW get_local_attn_block(const std::string& p, int c_a, int c_s, int c_pair, int n_head) const {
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

    Atom1dEmbedderW get_atom_1d(const std::string& p, int out_c) const {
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

    void bind_all_weights() {
        // TokenInitializer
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

        // RFD3DiffusionModule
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

    void* d_f32_slab_ = nullptr;
    __nv_bfloat16* d_bf16_slab_ = nullptr;
    size_t slab_bytes_ = 0;
    size_t bf16_bytes_ = 0;
    std::unordered_map<std::string, CudwTensorMeta> meta_map_;
};

}  // namespace rfd3
}  // namespace vprot
