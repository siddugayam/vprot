#include "atlasfold_engine.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace vprot {
namespace atlasfold {

namespace {

// Exact host-side confidence metrics matching atlasfold/model/utils/confidence_metrics.py
void compute_softmax_probs(const float* logits, int rows, int K, std::vector<float>& probs) {
    probs.resize(static_cast<size_t>(rows) * K);
    for (int r = 0; r < rows; ++r) {
        const float* lr = logits + static_cast<size_t>(r) * K;
        float* pr = probs.data() + static_cast<size_t>(r) * K;
        float mx = lr[0];
        for (int k = 1; k < K; ++k) mx = std::max(mx, lr[k]);
        double sum = 0.0;
        for (int k = 0; k < K; ++k) {
            double e = std::exp(static_cast<double>(lr[k] - mx));
            pr[k] = static_cast<float>(e);
            sum += e;
        }
        float inv = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
        for (int k = 0; k < K; ++k) pr[k] *= inv;
    }
}

void compute_confidence_metrics_sample(const AtlasFoldFeatures& feat,
                                       const AtlasFoldConfig& fc,
                                       const float* plddt_logits,  // [L_pad, 50]
                                       const float* pae_logits,    // [L_pad, L_pad, 64]
                                       const float* pde_logits,    // [L_pad, L_pad, 64] or nullptr
                                       std::vector<float>& plddt_out,  // [L_pad]
                                       std::vector<float>& pae_out,    // [L_pad, L_pad]
                                       std::vector<float>& pde_out,    // [L_pad, L_pad] (if pde_logits)
                                       float& ptm_out,
                                       float& iptm_out) {
    const int L = feat.L_pad;
    const int LL = L * L;

    // 1. pLDDT
    std::vector<float> plddt_probs;
    compute_softmax_probs(plddt_logits, L, fc.num_plddt_bins, plddt_probs);
    plddt_out.assign(L, 0.0f);
    double d_plddt = 1.0 / static_cast<double>(fc.num_plddt_bins);
    for (int i = 0; i < L; ++i) {
        if (feat.seq_mask[i] < 0.5f) continue;
        double val = 0.0;
        for (int b = 0; b < fc.num_plddt_bins; ++b) {
            double center = (static_cast<double>(b) + 0.5) * d_plddt;
            val += static_cast<double>(plddt_probs[static_cast<size_t>(i) * fc.num_plddt_bins + b]) * center;
        }
        plddt_out[i] = static_cast<float>(val);
    }

    // 2. PAE + pTM + ipTM
    std::vector<float> pae_probs;
    compute_softmax_probs(pae_logits, LL, fc.num_pae_bins, pae_probs);
    pae_out.assign(LL, 0.0f);
    std::vector<double> pae_centers(fc.num_pae_bins);
    double d_pae = static_cast<double>(fc.max_pae_error) / static_cast<double>(fc.num_pae_bins);
    for (int b = 0; b < fc.num_pae_bins; ++b) {
        pae_centers[b] = (static_cast<double>(b) + 0.5) * d_pae;
    }

    double valid_n = 0.0;
    for (int i = 0; i < L; ++i) valid_n += (feat.seq_mask[i] > 0.5f) ? 1.0 : 0.0;
    double clipped_n = std::max(valid_n, 19.0);
    double d0 = 1.24 * std::cbrt(clipped_n - 15.0) - 1.8;
    std::vector<double> tm_per_bin(fc.num_pae_bins);
    for (int b = 0; b < fc.num_pae_bins; ++b) {
        tm_per_bin[b] = 1.0 / (1.0 + (pae_centers[b] * pae_centers[b]) / (d0 * d0));
    }

    double max_ptm = 0.0;
    double max_iptm = 0.0;
    for (int i = 0; i < L; ++i) {
        if (feat.seq_mask[i] < 0.5f) continue;
        double sum_tm = 0.0, cnt_tm = 0.0;
        double sum_itm = 0.0, cnt_itm = 0.0;
        for (int j = 0; j < L; ++j) {
            if (feat.seq_mask[j] < 0.5f) continue;
            const float* pr = pae_probs.data() + (static_cast<size_t>(i) * L + j) * fc.num_pae_bins;
            double e_pae = 0.0;
            double e_tm = 0.0;
            for (int b = 0; b < fc.num_pae_bins; ++b) {
                e_pae += static_cast<double>(pr[b]) * pae_centers[b];
                e_tm += static_cast<double>(pr[b]) * tm_per_bin[b];
            }
            pae_out[static_cast<size_t>(i) * L + j] = static_cast<float>(e_pae);
            sum_tm += e_tm;
            cnt_tm += 1.0;
            if (feat.asym_id[i] != feat.asym_id[j]) {
                sum_itm += e_tm;
                cnt_itm += 1.0;
            }
        }
        double ptm_i = sum_tm / (1e-8 + cnt_tm);
        double iptm_i = sum_itm / (1e-8 + cnt_itm);
        if (ptm_i > max_ptm) max_ptm = ptm_i;
        if (iptm_i > max_iptm) max_iptm = iptm_i;
    }
    ptm_out = static_cast<float>(max_ptm);
    iptm_out = static_cast<float>(max_iptm);

    // 3. PDE (multimer only)
    if (pde_logits != nullptr) {
        std::vector<float> pde_probs;
        compute_softmax_probs(pde_logits, LL, fc.num_pde_bins, pde_probs);
        pde_out.assign(LL, 0.0f);
        double d_pde = static_cast<double>(fc.max_pde_error) / static_cast<double>(fc.num_pde_bins);
        for (int i = 0; i < L; ++i) {
            if (feat.seq_mask[i] < 0.5f) continue;
            for (int j = 0; j < L; ++j) {
                if (feat.seq_mask[j] < 0.5f) continue;
                const float* pr = pde_probs.data() + (static_cast<size_t>(i) * L + j) * fc.num_pde_bins;
                double e_pde = 0.0;
                for (int b = 0; b < fc.num_pde_bins; ++b) {
                    e_pde += static_cast<double>(pr[b]) * ((static_cast<double>(b) + 0.5) * d_pde);
                }
                pde_out[static_cast<size_t>(i) * L + j] = static_cast<float>(e_pde);
            }
        }
    }
}

}  // namespace

// ============================================================================
// Public AtlasFoldEngine Entry Points
// ============================================================================

VerifyLmOut AtlasFoldEngine::verify_lm(const AtlasFoldFeatures& feat,
                                       const std::vector<uint8_t>* mlm_mask_opt) {
    if (!loaded_) throw std::runtime_error("AtlasFoldEngine weights not loaded");
    const int L = feat.L_pad;
    const int S = feat.lm_S;
    ensure_scratch_for_length(L, S, 1);

    ArenaScope sc(arena_);
    std::vector<int32_t> h_ids = feat.lm_input_ids;
    if (mlm_mask_opt != nullptr) {
        if (static_cast<int>(mlm_mask_opt->size()) != S) {
            throw std::runtime_error("mlm_mask size mismatch with lm_S");
        }
        for (int i = 0; i < S; ++i) {
            if ((*mlm_mask_opt)[i] && is_lm_aa_idx(h_ids[i])) {
                h_ids[i] = kLmMaskIdx;
            }
        }
    }

    int32_t* d_lm_ids = arena_.alloc<int32_t>(S);
    int32_t* d_lm_pos = arena_.alloc<int32_t>(S);
    int32_t* d_lm_seq = arena_.alloc<int32_t>(S);
    int32_t* d_seq_tok_idx = arena_.alloc<int32_t>(L);
    float* d_seq_mask = arena_.alloc<float>(L);
    float* d_pair_mask = arena_.alloc<float>(static_cast<size_t>(L) * L);
    int32_t* d_asym_id = arena_.alloc<int32_t>(L);

    CUDA_CHECK(cudaMemcpyAsync(d_lm_ids, h_ids.data(), S * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_lm_pos, feat.lm_pos_id.data(), S * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_lm_seq, feat.lm_seq_id.data(), S * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_seq_tok_idx, feat.seq_tok_idx.data(), L * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_seq_mask, feat.seq_mask.data(), L * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_asym_id, feat.asym_id.data(), L * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    launch_build_pair_mask(d_seq_mask, d_pair_mask, L, stream_);

    const auto& fc = weights_.fold_cfg;
    float* d_s_lm = arena_.alloc<float>(static_cast<size_t>(L) * fc.channel_lm);
    float* d_z_lm = arena_.alloc<float>(static_cast<size_t>(L) * L * fc.channel_z);

    run_lm_embedder_gpu(feat, d_lm_ids, d_lm_pos, d_lm_seq, d_seq_tok_idx,
                        d_seq_mask, d_pair_mask, d_asym_id, d_s_lm, d_z_lm);

    VerifyLmOut out;
    out.L_pad = L;
    out.c_lm = fc.channel_lm;
    out.c_z = fc.channel_z;
    out.s_lm.resize(static_cast<size_t>(L) * fc.channel_lm);
    out.z_lm.resize(static_cast<size_t>(L) * L * fc.channel_z);
    CUDA_CHECK(cudaMemcpyAsync(out.s_lm.data(), d_s_lm, out.s_lm.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(out.z_lm.data(), d_z_lm, out.z_lm.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    return out;
}

VerifyTrunkOut AtlasFoldEngine::verify_trunk(const AtlasFoldFeatures& feat,
                                             int num_recycles,
                                             float mlm_prob,
                                             uint64_t seed) {
    if (!loaded_) throw std::runtime_error("AtlasFoldEngine weights not loaded");
    const int L = feat.L_pad;
    const int S = feat.lm_S;
    ensure_scratch_for_length(L, S, 1);

    ArenaScope sc(arena_);
    const auto& fc = weights_.fold_cfg;

    float* d_aatype = arena_.alloc<float>(static_cast<size_t>(L) * kNumRestypes);
    float* d_seq_rel_pos = arena_.alloc<float>(static_cast<size_t>(L) * L * kSeqRelPosDim);
    float* d_seq_mask = arena_.alloc<float>(L);
    float* d_pair_mask = arena_.alloc<float>(static_cast<size_t>(L) * L);
    int32_t* d_asym_id = arena_.alloc<int32_t>(L);
    int32_t* d_seq_tok_idx = arena_.alloc<int32_t>(L);
    int32_t* d_lm_pos = arena_.alloc<int32_t>(S);
    int32_t* d_lm_seq = arena_.alloc<int32_t>(S);

    CUDA_CHECK(cudaMemcpyAsync(d_aatype, feat.aatype_onehot.data(), feat.aatype_onehot.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_seq_rel_pos, feat.seq_rel_pos.data(), feat.seq_rel_pos.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_seq_mask, feat.seq_mask.data(), L * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_asym_id, feat.asym_id.data(), L * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_seq_tok_idx, feat.seq_tok_idx.data(), L * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_lm_pos, feat.lm_pos_id.data(), S * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_lm_seq, feat.lm_seq_id.data(), S * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    launch_build_pair_mask(d_seq_mask, d_pair_mask, L, stream_);

    float* d_s = arena_.alloc<float>(static_cast<size_t>(L) * fc.channel_s);
    float* d_z = arena_.alloc<float>(static_cast<size_t>(L) * L * fc.channel_z);
    float* d_disto = arena_.alloc<float>(static_cast<size_t>(L) * L * fc.num_distogram_bins);

    run_trunk_gpu(feat, num_recycles, mlm_prob, seed,
                  d_aatype, d_seq_rel_pos, d_seq_mask, d_pair_mask,
                  d_asym_id, d_seq_tok_idx, d_lm_pos, d_lm_seq,
                  d_s, d_z);
    run_distogram_head_gpu(d_z, L, d_disto);

    VerifyTrunkOut out;
    out.L_pad = L;
    out.c_s = fc.channel_s;
    out.c_z = fc.channel_z;
    out.dist_bins = fc.num_distogram_bins;
    out.s.resize(static_cast<size_t>(L) * fc.channel_s);
    out.z.resize(static_cast<size_t>(L) * L * fc.channel_z);
    out.distogram.resize(static_cast<size_t>(L) * L * fc.num_distogram_bins);
    CUDA_CHECK(cudaMemcpyAsync(out.s.data(), d_s, out.s.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(out.z.data(), d_z, out.z.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(out.distogram.data(), d_disto, out.distogram.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    return out;
}

std::vector<float> AtlasFoldEngine::verify_diffusion_step(const AtlasFoldFeatures& feat,
                                                          const std::vector<float>& s_host,
                                                          const std::vector<float>& z_host,
                                                          const std::vector<float>& x_noisy_host,
                                                          float t_hat) {
    if (!loaded_) throw std::runtime_error("AtlasFoldEngine weights not loaded");
    const auto& fc = weights_.fold_cfg;
    const int L = feat.L_pad;
    const int W = L / 4;
    const int L_pad8 = ((L + 7) / 8) * 8;
    ensure_scratch_for_length(L, feat.lm_S, 1);

    ArenaScope sc(arena_);
    float* d_aatype = arena_.alloc<float>(static_cast<size_t>(L) * kNumRestypes);
    float* d_seq_rel_pos = arena_.alloc<float>(static_cast<size_t>(L) * L * kSeqRelPosDim);
    float* d_seq_mask = arena_.alloc<float>(L);
    float* d_atom14_mask = arena_.alloc<float>(static_cast<size_t>(L) * 14);
    float* d_s = arena_.alloc<float>(static_cast<size_t>(L) * fc.channel_s);
    float* d_z = arena_.alloc<float>(static_cast<size_t>(L) * L * fc.channel_z);
    float* d_x_noisy = arena_.alloc<float>(static_cast<size_t>(L) * 14 * 3);
    float* d_x_out = arena_.alloc<float>(static_cast<size_t>(L) * 14 * 3);

    CUDA_CHECK(cudaMemcpyAsync(d_aatype, feat.aatype_onehot.data(), feat.aatype_onehot.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_seq_rel_pos, feat.seq_rel_pos.data(), feat.seq_rel_pos.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_seq_mask, feat.seq_mask.data(), L * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_atom14_mask, feat.atom14_mask.data(), feat.atom14_mask.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_s, s_host.data(), s_host.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_z, z_host.data(), z_host.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_x_noisy, x_noisy_host.data(), x_noisy_host.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));

    float* d_pair_bias_f32 = arena_.alloc<float>(static_cast<size_t>(fc.diff_blocks) * fc.num_heads_diff * L * L);
    __half* d_pair_bias_h16 = fast_mode_
                                  ? arena_.alloc<__half>(static_cast<size_t>(fc.diff_blocks) * fc.num_heads_diff * L * L_pad8)
                                  : nullptr;
    run_pair_conditioning_gpu(d_z, d_seq_rel_pos, L, d_pair_bias_f32, d_pair_bias_h16);

    size_t atom_bias_sz = static_cast<size_t>(fc.atom_blocks) * W * fc.num_heads_atom * 56 * 168;
    float* d_enc_atom_bias = arena_.alloc<float>(atom_bias_sz);
    float* d_dec_atom_bias = arena_.alloc<float>(atom_bias_sz);
    float* d_atom_attn_mask = arena_.alloc<float>(static_cast<size_t>(W) * 56 * 168);
    run_atom_rel_pos_gpu(feat, d_aatype, L, d_enc_atom_bias, d_dec_atom_bias, d_atom_attn_mask);

    float* d_s_cond = arena_.alloc<float>(static_cast<size_t>(L) * fc.channel_s);
    float c_noise = 0.25f * std::log(std::max(t_hat / kSigmaData, 1e-20f));
    run_single_conditioning_gpu(d_s, d_aatype, L, c_noise, d_s_cond);

    run_diffusion_step_gpu(L, 1, d_aatype, d_seq_mask, d_atom14_mask,
                           d_x_noisy, t_hat, d_s_cond,
                           d_pair_bias_f32, d_pair_bias_h16,
                           d_enc_atom_bias, d_dec_atom_bias, d_atom_attn_mask,
                           d_x_out);

    std::vector<float> out(static_cast<size_t>(L) * 14 * 3);
    CUDA_CHECK(cudaMemcpyAsync(out.data(), d_x_out, out.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    return out;
}

VerifyConfidenceOut AtlasFoldEngine::verify_confidence(const AtlasFoldFeatures& feat,
                                                       const std::vector<float>& s_host,
                                                       const std::vector<float>& z_host,
                                                       const std::vector<float>& coords_host) {
    if (!loaded_) throw std::runtime_error("AtlasFoldEngine weights not loaded");
    const auto& fc = weights_.fold_cfg;
    const int L = feat.L_pad;
    const int LL = L * L;
    ensure_scratch_for_length(L, feat.lm_S, 1);

    ArenaScope sc(arena_);
    float* d_aatype = arena_.alloc<float>(static_cast<size_t>(L) * kNumRestypes);
    float* d_seq_mask = arena_.alloc<float>(L);
    float* d_pair_mask = arena_.alloc<float>(LL);
    int32_t* d_pseudo_beta = arena_.alloc<int32_t>(L);
    float* d_s = arena_.alloc<float>(static_cast<size_t>(L) * fc.channel_s);
    float* d_z = arena_.alloc<float>(static_cast<size_t>(LL) * fc.channel_z);
    float* d_coords = arena_.alloc<float>(static_cast<size_t>(L) * 14 * 3);

    CUDA_CHECK(cudaMemcpyAsync(d_aatype, feat.aatype_onehot.data(), feat.aatype_onehot.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_seq_mask, feat.seq_mask.data(), L * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_pseudo_beta, feat.pseudo_beta_idx.data(), L * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_s, s_host.data(), s_host.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_z, z_host.data(), z_host.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_coords, coords_host.data(), coords_host.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
    launch_build_pair_mask(d_seq_mask, d_pair_mask, L, stream_);

    float* d_plddt = arena_.alloc<float>(static_cast<size_t>(L) * fc.num_plddt_bins);
    float* d_exp = arena_.alloc<float>(static_cast<size_t>(L) * 37);
    float* d_pae = arena_.alloc<float>(static_cast<size_t>(LL) * fc.num_pae_bins);
    float* d_pde = fc.has_pde ? arena_.alloc<float>(static_cast<size_t>(LL) * fc.num_pde_bins) : nullptr;

    run_confidence_head_gpu(feat, 1, d_aatype, d_seq_mask, d_pair_mask, d_pseudo_beta,
                            d_s, d_z, d_coords, d_plddt, d_exp, d_pae, d_pde);

    VerifyConfidenceOut out;
    out.L_pad = L;
    out.plddt_logits.resize(static_cast<size_t>(L) * fc.num_plddt_bins);
    out.exp_res_logits.resize(static_cast<size_t>(L) * 37);
    out.pae_logits.resize(static_cast<size_t>(LL) * fc.num_pae_bins);
    CUDA_CHECK(cudaMemcpyAsync(out.plddt_logits.data(), d_plddt, out.plddt_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(out.exp_res_logits.data(), d_exp, out.exp_res_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(out.pae_logits.data(), d_pae, out.pae_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    if (fc.has_pde && d_pde) {
        out.pde_logits.resize(static_cast<size_t>(LL) * fc.num_pde_bins);
        CUDA_CHECK(cudaMemcpyAsync(out.pde_logits.data(), d_pde, out.pde_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    compute_confidence_metrics_sample(
        feat, fc, out.plddt_logits.data(), out.pae_logits.data(),
        fc.has_pde ? out.pde_logits.data() : nullptr,
        out.plddt, out.pae, out.pde, out.ptm, out.iptm);
    return out;
}

FoldResult AtlasFoldEngine::fold(const AtlasFoldFeatures& feat, const SamplingParams& params) {
    if (!loaded_) throw std::runtime_error("AtlasFoldEngine weights not loaded");
    auto t_start = std::chrono::steady_clock::now();

    const auto& fc = weights_.fold_cfg;
    const int L = feat.L_pad;
    const int Lu = feat.L_unpad;
    const int LL = L * L;
    const int S = feat.lm_S;
    const int N = std::max(1, params.num_samples);
    const int chunk_sz = (params.chunk_size > 0) ? std::min(N, params.chunk_size) : N;
    const int num_recycles = (params.num_recycles >= 0)
                                 ? params.num_recycles
                                 : (fc.is_multimer ? 10 : 4);

    ensure_scratch_for_length(L, S, chunk_sz);

    ArenaScope sc(arena_);
    float* d_aatype = arena_.alloc<float>(static_cast<size_t>(L) * kNumRestypes);
    float* d_seq_rel_pos = arena_.alloc<float>(static_cast<size_t>(LL) * kSeqRelPosDim);
    float* d_seq_mask = arena_.alloc<float>(L);
    float* d_pair_mask = arena_.alloc<float>(LL);
    float* d_atom14_mask = arena_.alloc<float>(static_cast<size_t>(L) * 14);
    int32_t* d_pseudo_beta = arena_.alloc<int32_t>(L);
    int32_t* d_asym_id = arena_.alloc<int32_t>(L);
    int32_t* d_seq_tok_idx = arena_.alloc<int32_t>(L);
    int32_t* d_lm_pos = arena_.alloc<int32_t>(S);
    int32_t* d_lm_seq = arena_.alloc<int32_t>(S);

    CUDA_CHECK(cudaMemcpyAsync(d_aatype, feat.aatype_onehot.data(), feat.aatype_onehot.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_seq_rel_pos, feat.seq_rel_pos.data(), feat.seq_rel_pos.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_seq_mask, feat.seq_mask.data(), L * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_atom14_mask, feat.atom14_mask.data(), feat.atom14_mask.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_pseudo_beta, feat.pseudo_beta_idx.data(), L * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_asym_id, feat.asym_id.data(), L * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_seq_tok_idx, feat.seq_tok_idx.data(), L * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_lm_pos, feat.lm_pos_id.data(), S * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_lm_seq, feat.lm_seq_id.data(), S * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    launch_build_pair_mask(d_seq_mask, d_pair_mask, L, stream_);

    float* d_s = arena_.alloc<float>(static_cast<size_t>(L) * fc.channel_s);
    float* d_z = arena_.alloc<float>(static_cast<size_t>(LL) * fc.channel_z);

    double lm_ms = 0.0, trunk_ms = 0.0;
    run_trunk_gpu(feat, num_recycles, params.mlm_prob, params.seed,
                  d_aatype, d_seq_rel_pos, d_seq_mask, d_pair_mask,
                  d_asym_id, d_seq_tok_idx, d_lm_pos, d_lm_seq,
                  d_s, d_z, &lm_ms, &trunk_ms);

    // Diffusion sampling
    auto td0 = std::chrono::steady_clock::now();
    float* d_coords = arena_.alloc<float>(static_cast<size_t>(N) * L * 14 * 3);
    run_diffusion_sampling_gpu(feat, params, d_aatype, d_seq_rel_pos,
                               d_seq_mask, d_atom14_mask, d_s, d_z, d_coords);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    auto td1 = std::chrono::steady_clock::now();
    double diff_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();

    // Confidence head
    auto tc0 = std::chrono::steady_clock::now();
    float* d_plddt = arena_.alloc<float>(static_cast<size_t>(N) * L * fc.num_plddt_bins);
    float* d_exp = arena_.alloc<float>(static_cast<size_t>(N) * L * 37);
    float* d_pae = arena_.alloc<float>(static_cast<size_t>(N) * LL * fc.num_pae_bins);
    float* d_pde = fc.has_pde ? arena_.alloc<float>(static_cast<size_t>(N) * LL * fc.num_pde_bins) : nullptr;
    run_confidence_head_gpu(feat, N, d_aatype, d_seq_mask, d_pair_mask, d_pseudo_beta,
                            d_s, d_z, d_coords, d_plddt, d_exp, d_pae, d_pde);

    std::vector<float> h_coords(static_cast<size_t>(N) * L * 14 * 3);
    std::vector<float> h_plddt_l(static_cast<size_t>(N) * L * fc.num_plddt_bins);
    std::vector<float> h_pae_l(static_cast<size_t>(N) * LL * fc.num_pae_bins);
    std::vector<float> h_pde_l;
    CUDA_CHECK(cudaMemcpyAsync(h_coords.data(), d_coords, h_coords.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(h_plddt_l.data(), d_plddt, h_plddt_l.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(h_pae_l.data(), d_pae, h_pae_l.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    if (fc.has_pde && d_pde) {
        h_pde_l.resize(static_cast<size_t>(N) * LL * fc.num_pde_bins);
        CUDA_CHECK(cudaMemcpyAsync(h_pde_l.data(), d_pde, h_pde_l.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    auto tc1 = std::chrono::steady_clock::now();
    double conf_ms = std::chrono::duration<double, std::milli>(tc1 - tc0).count();

    // Unpad outputs to [N, Lu, ...] & compute metrics
    FoldResult res;
    res.L = Lu;
    res.N = N;
    res.is_multimer = fc.is_multimer;
    res.chains = feat.chains;
    res.coords.resize(static_cast<size_t>(N) * Lu * 14 * 3);
    res.plddt.resize(static_cast<size_t>(N) * Lu);
    res.pae.resize(static_cast<size_t>(N) * Lu * Lu);
    if (fc.has_pde) res.pde.resize(static_cast<size_t>(N) * Lu * Lu);
    res.ptm.resize(N);
    res.iptm.resize(N);
    res.mean_plddt.resize(N);
    res.ranking_score.resize(N);

    for (int n = 0; n < N; ++n) {
        std::copy_n(h_coords.data() + static_cast<size_t>(n) * L * 14 * 3,
                    static_cast<size_t>(Lu) * 14 * 3,
                    res.coords.data() + static_cast<size_t>(n) * Lu * 14 * 3);

        std::vector<float> plddt_pad, pae_pad, pde_pad;
        float ptm = 0.0f, iptm = 0.0f;
        compute_confidence_metrics_sample(
            feat, fc,
            h_plddt_l.data() + static_cast<size_t>(n) * L * fc.num_plddt_bins,
            h_pae_l.data() + static_cast<size_t>(n) * LL * fc.num_pae_bins,
            fc.has_pde ? (h_pde_l.data() + static_cast<size_t>(n) * LL * fc.num_pde_bins) : nullptr,
            plddt_pad, pae_pad, pde_pad, ptm, iptm);

        double sum_pl = 0.0;
        for (int i = 0; i < Lu; ++i) {
            res.plddt[static_cast<size_t>(n) * Lu + i] = plddt_pad[i];
            sum_pl += plddt_pad[i];
            for (int j = 0; j < Lu; ++j) {
                res.pae[(static_cast<size_t>(n) * Lu + i) * Lu + j] =
                    pae_pad[static_cast<size_t>(i) * L + j];
                if (fc.has_pde) {
                    res.pde[(static_cast<size_t>(n) * Lu + i) * Lu + j] =
                        pde_pad[static_cast<size_t>(i) * L + j];
                }
            }
        }
        res.ptm[n] = ptm;
        res.iptm[n] = iptm;
        res.mean_plddt[n] = static_cast<float>(sum_pl / std::max(1, Lu));
        res.ranking_score[n] = (feat.chains.size() > 1) ? (0.8f * iptm + 0.2f * ptm) : ptm;
    }

    auto t_end = std::chrono::steady_clock::now();
    res.lm_ms = lm_ms;
    res.trunk_ms = trunk_ms;
    res.diffusion_ms = diff_ms;
    res.confidence_ms = conf_ms;
    res.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return res;
}

}  // namespace atlasfold
}  // namespace vprot
