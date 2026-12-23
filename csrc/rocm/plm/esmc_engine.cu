#include "esmc_engine.cuh"
#include "plm_common.cuh"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace vprot {
namespace plm {

// ============================================================================
// EsmcTokenizer
// ============================================================================

int32_t EsmcTokenizer::char_to_id(char c) {
    switch (static_cast<char>(std::toupper(static_cast<unsigned char>(c)))) {
        case 'L': return 4;
        case 'A': return 5;
        case 'G': return 6;
        case 'V': return 7;
        case 'S': return 8;
        case 'E': return 9;
        case 'R': return 10;
        case 'T': return 11;
        case 'I': return 12;
        case 'D': return 13;
        case 'P': return 14;
        case 'K': return 15;
        case 'Q': return 16;
        case 'N': return 17;
        case 'F': return 18;
        case 'Y': return 19;
        case 'M': return 20;
        case 'H': return 21;
        case 'W': return 22;
        case 'C': return 23;
        case 'X': return 24;
        case 'B': return 25;
        case 'U': return 26;
        case 'Z': return 27;
        case 'O': return 28;
        case '.': return 29;
        case '-': return 30;
        case '|': return 31;
        case '_': return 32;  // MASK_STR_SHORT
        default: return kUnkId;
    }
}

std::string EsmcTokenizer::id_to_token(int32_t id) {
    static const char* kVocab[33] = {
        "<cls>", "<pad>", "<eos>", "<unk>",
        "L", "A", "G", "V", "S", "E", "R", "T", "I", "D", "P", "K",
        "Q", "N", "F", "Y", "M", "H", "W", "C", "X", "B", "U", "Z",
        "O", ".", "-", "|", "<mask>"
    };
    if (id >= 0 && id < 33) return kVocab[id];
    return "<unk>";
}

std::vector<int32_t> EsmcTokenizer::encode(const std::string& seq, bool add_special_tokens) {
    std::vector<int32_t> ids;
    ids.reserve(seq.size() + 2);
    if (add_special_tokens) ids.push_back(kClsId);

    size_t i = 0;
    while (i < seq.size()) {
        if (seq[i] == '<') {
            if (seq.compare(i, 5, "<cls>") == 0) { ids.push_back(kClsId); i += 5; continue; }
            if (seq.compare(i, 5, "<pad>") == 0) { ids.push_back(kPadId); i += 5; continue; }
            if (seq.compare(i, 5, "<eos>") == 0) { ids.push_back(kEosId); i += 5; continue; }
            if (seq.compare(i, 5, "<unk>") == 0) { ids.push_back(kUnkId); i += 5; continue; }
            if (seq.compare(i, 6, "<mask>") == 0) { ids.push_back(kMaskId); i += 6; continue; }
        }
        char c = seq[i++];
        if (std::isspace(static_cast<unsigned char>(c))) continue;
        ids.push_back(char_to_id(c));
    }

    if (add_special_tokens) ids.push_back(kEosId);
    return ids;
}

// ============================================================================
// EsmcEngine
// ============================================================================

EsmcEngine::EsmcEngine() {
    HIP_CHECK(hipStreamCreate(&stream_));
    ROCBLAS_CHECK(cublasCreate(&cublas_));
    ROCBLAS_CHECK(rocblas_set_stream(cublas_, stream_));
}

EsmcEngine::~EsmcEngine() {
    graph_pool_.clear();
    arena_.release();
    weights_.release();
    if (cublas_) {
        (void)rocblas_destroy_handle(cublas_);
        cublas_ = nullptr;
    }
    if (stream_) {
        (void)hipStreamDestroy(stream_);
        stream_ = nullptr;
    }
}

void EsmcEngine::load_weights(const std::string& cudw_path, bool fast_mode) {
    graph_pool_.clear();
    arena_.trim_physical(0);
    weights_.load(cudw_path, stream_);
    fast_mode_ = fast_mode;
    use_fp16_fast_ = fast_mode_ && rocm_prefer_fp16_fast();

    bf16_shadow_ = BF16Shadow{};
    fp16_shadow_ = FP16Shadow{};

    if (fast_mode_) {
        ROCBLAS_CHECK(rocblas_set_atomics_mode(cublas_, rocblas_atomics_not_allowed));
        if (use_fp16_fast_) {
            weights_.build_fp16_shadow(stream_);
            fp16_shadow_.f32_base = weights_.raw_f32_base();
            fp16_shadow_.f32_count = weights_.raw_f32_count();
            fp16_shadow_.fp16_base = weights_.raw_fp16_base();
        } else {
            weights_.build_bf16_shadow(stream_);
            bf16_shadow_.f32_base = weights_.raw_f32_base();
            bf16_shadow_.f32_count = weights_.raw_f32_count();
            bf16_shadow_.bf16_base = weights_.raw_bf16_base();
        }
    } else {
        ROCBLAS_CHECK(rocblas_set_atomics_mode(cublas_, rocblas_atomics_not_allowed));
    }

    if (weights_.has("plm_config")) {
        const auto& tv = weights_.get("plm_config");
        if (tv.numel() < 8) {
            throw std::runtime_error("Invalid plm_config tensor in ESM-C CUDW");
        }
        int32_t meta[8] = {0};
        HIP_CHECK(hipMemcpy(meta, tv.i32(), 8 * sizeof(int32_t), hipMemcpyDeviceToHost));
        cfg_.hidden_size = meta[0];
        cfg_.num_layers = meta[1];
        cfg_.num_heads = meta[2];
        cfg_.head_dim = meta[3];
        cfg_.ffn_dim = meta[4];
        cfg_.vocab_size = meta[5];
        cfg_.scale_residue = (meta[6] != 0);
        cfg_.rope_base = (meta[7] > 0) ? static_cast<float>(meta[7]) : 10000.0f;
    } else {
        const auto& emb = weights_.get("embed.weight");
        cfg_.vocab_size = static_cast<int>(emb.shape[0]);
        cfg_.hidden_size = static_cast<int>(emb.shape[1]);
        cfg_.head_dim = 64;
        cfg_.num_heads = cfg_.hidden_size / cfg_.head_dim;
        int nl = 0;
        while (weights_.has("transformer.blocks." + std::to_string(nl) + ".attn.out_proj.weight")) {
            ++nl;
        }
        cfg_.num_layers = nl;
        cfg_.ffn_dim = static_cast<int>(weights_.get("transformer.blocks.0.ffn.3.weight").shape[1]);
        cfg_.scale_residue = true;
        cfg_.rope_base = 10000.0f;
    }

    if (cfg_.num_layers <= 0 || cfg_.hidden_size <= 0 || cfg_.num_heads * cfg_.head_dim != cfg_.hidden_size) {
        throw std::runtime_error("Invalid ESM-C architecture dimensions in CUDW");
    }

    embed_w_ = weights_.f32("embed.weight");
    final_norm_w_ = weights_.f32("transformer.norm.weight");
    sh0_w_ = weights_.f32("sequence_head.0.weight");
    sh0_b_ = weights_.f32("sequence_head.0.bias");
    sh2_w_ = weights_.f32("sequence_head.2.weight");
    sh2_b_ = weights_.f32("sequence_head.2.bias");
    sh3_w_ = weights_.f32("sequence_head.3.weight");
    sh3_b_ = weights_.f32("sequence_head.3.bias");

    layers_.resize(cfg_.num_layers);
    for (int l = 0; l < cfg_.num_layers; ++l) {
        std::string p = "transformer.blocks." + std::to_string(l) + ".";
        auto& lw = layers_[l];
        lw.attn_ln_w = weights_.f32(p + "attn.layernorm_qkv.0.weight");
        lw.attn_ln_b = weights_.f32(p + "attn.layernorm_qkv.0.bias");
        lw.qkv_w = weights_.f32(p + "attn.layernorm_qkv.1.weight");
        lw.q_ln_w = weights_.f32(p + "attn.q_ln.weight");
        lw.k_ln_w = weights_.f32(p + "attn.k_ln.weight");
        lw.out_proj_w = weights_.f32(p + "attn.out_proj.weight");
        lw.ffn_ln_w = weights_.f32(p + "ffn.0.weight");
        lw.ffn_ln_b = weights_.f32(p + "ffn.0.bias");
        lw.fc1_w = weights_.f32(p + "ffn.1.weight");
        lw.fc2_w = weights_.f32(p + "ffn.3.weight");
    }

    arena_.reserve(64ULL << 20);
    last_arena_epoch_ = arena_.mapping_epoch();
    loaded_ = true;
}

size_t EsmcEngine::estimate_scratch_bytes(int T, bool want_logits, bool has_seq_ids) const {
    size_t t = static_cast<size_t>(T);
    size_t D = static_cast<size_t>(cfg_.hidden_size);
    size_t F = static_cast<size_t>(cfg_.ffn_dim);
    size_t V = static_cast<size_t>(cfg_.vocab_size);
    size_t H = static_cast<size_t>(cfg_.num_heads);

    size_t bytes = 0;
    bytes += t * sizeof(int32_t) + 256;
    if (has_seq_ids) bytes += t * sizeof(int32_t) + 256;
    bytes += t * D * sizeof(float) + 256;
    if (want_logits) bytes += t * V * sizeof(float) + 256;

    bytes += t * D * sizeof(float) + 256;
    bytes += t * (3 * D) * sizeof(float) + 256;
    bytes += t * D * sizeof(float) + 256;
    bytes += t * D * sizeof(float) + 256;
    bytes += t * (2 * F) * sizeof(float) + 256;
    bytes += t * std::max(D, F) * sizeof(float) + 256;
    bytes += t * std::max(D, F) * sizeof(uint16_t) + 256;
    bytes += t * D * sizeof(float) + 256;

    if (!fast_mode_) {
        size_t full_scores = H * t * t * sizeof(float);
        size_t capped_scores = std::min(full_scores, std::max(size_t(256ULL << 20), t * t * sizeof(float)));
        bytes += capped_scores + 4096;
    }
    return bytes + (4ULL << 20);
}

void EsmcEngine::run_forward_kernels(int T,
                                     const int32_t* d_ids,
                                     const int32_t* d_seq_ids,
                                     bool want_logits,
                                     int capture_layer,
                                     float* d_out_hidden,
                                     float* d_out_logits) {
    ArenaScope sc(arena_);
    const int D = cfg_.hidden_size;
    const int H = cfg_.num_heads;
    const int D_h = cfg_.head_dim;
    const int F = cfg_.ffn_dim;
    const int V = cfg_.vocab_size;
    const float eps = cfg_.ln_eps;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D_h));
    const float inv_res_scale = cfg_.scale_residue
                                    ? (1.0f / std::sqrt(static_cast<float>(cfg_.num_layers) / 36.0f))
                                    : 1.0f;

    float* x = arena_.alloc<float>(static_cast<size_t>(T) * D);
    float* qkv = arena_.alloc<float>(static_cast<size_t>(T) * 3 * D);
    float* q_buf = arena_.alloc<float>(static_cast<size_t>(T) * D);
    float* k_buf = arena_.alloc<float>(static_cast<size_t>(T) * D);
    float* fc1_out = arena_.alloc<float>(static_cast<size_t>(T) * 2 * F);
    float* work_f32 = arena_.alloc<float>(static_cast<size_t>(T) * std::max(D, F));
    void* work_16 = fast_mode_
                        ? static_cast<void*>(arena_.alloc<uint16_t>(static_cast<size_t>(T) * std::max(D, F)))
                        : nullptr;
    auto* work_bf16 = reinterpret_cast<__hip_bfloat16*>(work_16);
    auto* work_fp16 = reinterpret_cast<__half*>(work_16);

    // 1. Token embedding lookup
    launch_embed_lookup_f32(d_ids, embed_w_, x, T, D, V, stream_);
    if (capture_layer == 0) {
        HIP_CHECK(hipMemcpyAsync(d_out_hidden, x, static_cast<size_t>(T) * D * sizeof(float),
                                 hipMemcpyDeviceToDevice, stream_));
    }

    int exact_hg = H;
    float* d_scores = nullptr;
    if (!fast_mode_) {
        size_t one_head_bytes = static_cast<size_t>(T) * T * sizeof(float);
        while (exact_hg > 1 && static_cast<size_t>(exact_hg) * one_head_bytes > (256ULL << 20)) {
            exact_hg = (exact_hg + 1) / 2;
        }
        d_scores = arena_.alloc<float>(static_cast<size_t>(exact_hg) * T * T);
    }

    // 2. Transformer blocks
    for (int l = 0; l < cfg_.num_layers; ++l) {
        const auto& lw = layers_[l];

        // 2a. Pre-LN + QKV projection
        if (fast_mode_) {
            if (use_fp16_fast_) {
                launch_plm_layernorm<__half>(x, lw.attn_ln_w, lw.attn_ln_b, work_fp16, T, D, eps, stream_);
                plm_linear_fp16_f32out(cublas_, stream_, work_fp16, fp16_shadow_.map(lw.qkv_w),
                                       nullptr, qkv, T, 3 * D, D);
            } else {
                launch_plm_layernorm<__hip_bfloat16>(x, lw.attn_ln_w, lw.attn_ln_b, work_bf16, T, D, eps, stream_);
                plm_linear_bf16_f32out(cublas_, stream_, work_bf16, bf16_shadow_.map(lw.qkv_w),
                                       nullptr, qkv, T, 3 * D, D);
            }
        } else {
            launch_plm_layernorm<float>(x, lw.attn_ln_w, lw.attn_ln_b, work_f32, T, D, eps, stream_);
            plm_linear_f32(cublas_, stream_, work_f32, lw.qkv_w, nullptr, qkv, T, 3 * D, D);
        }

        // 2b. Full-width QK LayerNorm (no bias) + NeoX split-half RoPE
        launch_plm_layernorm<float>(qkv, lw.q_ln_w, nullptr, q_buf, T, D, eps, stream_, 3 * D, D);
        launch_plm_layernorm<float>(qkv + D, lw.k_ln_w, nullptr, k_buf, T, D, eps, stream_, 3 * D, D);
        launch_rope_neox_f32(q_buf, T, H, D_h, D, 0, cfg_.rope_base, stream_);
        launch_rope_neox_f32(k_buf, T, H, D_h, D, 0, cfg_.rope_base, stream_);

        // 2c. Multi-head self-attention + output projection + scaled residual
        if (fast_mode_) {
            if (use_fp16_fast_) {
                launch_flash_attn_online<false, __half>(
                    q_buf, k_buf, qkv + 2 * D, d_seq_ids, work_fp16,
                    T, T, H, D_h, D, D, 3 * D, D, 0, attn_scale, stream_);
                plm_linear_fp16_f32out(cublas_, stream_, work_fp16, fp16_shadow_.map(lw.out_proj_w),
                                       nullptr, x, T, D, D, inv_res_scale, 1.0f);
            } else {
                launch_flash_attn_online<false, __hip_bfloat16>(
                    q_buf, k_buf, qkv + 2 * D, d_seq_ids, work_bf16,
                    T, T, H, D_h, D, D, 3 * D, D, 0, attn_scale, stream_);
                plm_linear_bf16_f32out(cublas_, stream_, work_bf16, bf16_shadow_.map(lw.out_proj_w),
                                       nullptr, x, T, D, D, inv_res_scale, 1.0f);
            }
        } else {
            for (int h0 = 0; h0 < H; h0 += exact_hg) {
                int g = std::min(exact_hg, H - h0);
                gemm_strided_batched_f32(
                    cublas_, false, true,
                    T, T, D_h,
                    q_buf + h0 * D_h, D, D_h,
                    k_buf + h0 * D_h, D, D_h,
                    d_scores, T, static_cast<int64_t>(T) * T, g,
                    1.0f, 0.0f);
                launch_attn_softmax_f32<false>(d_scores, d_seq_ids, T, T, g, 0, attn_scale, stream_);
                gemm_strided_batched_f32(
                    cublas_, false, false,
                    T, D_h, T,
                    d_scores, T, static_cast<int64_t>(T) * T,
                    qkv + 2 * D + h0 * D_h, 3 * D, D_h,
                    work_f32 + h0 * D_h, D, D_h, g,
                    1.0f, 0.0f);
            }
            plm_linear_f32(cublas_, stream_, work_f32, lw.out_proj_w,
                           nullptr, x, T, D, D, inv_res_scale, 1.0f);
        }

        // 2d. SwiGLU FFN + scaled residual
        if (fast_mode_) {
            if (use_fp16_fast_) {
                launch_plm_layernorm<__half>(x, lw.ffn_ln_w, lw.ffn_ln_b, work_fp16, T, D, eps, stream_);
                plm_linear_fp16_f32out(cublas_, stream_, work_fp16, fp16_shadow_.map(lw.fc1_w),
                                       nullptr, fc1_out, T, 2 * F, D);
                launch_swiglu_split<__half>(fc1_out, work_fp16, T, F, stream_);
                plm_linear_fp16_f32out(cublas_, stream_, work_fp16, fp16_shadow_.map(lw.fc2_w),
                                       nullptr, x, T, D, F, inv_res_scale, 1.0f);
            } else {
                launch_plm_layernorm<__hip_bfloat16>(x, lw.ffn_ln_w, lw.ffn_ln_b, work_bf16, T, D, eps, stream_);
                plm_linear_bf16_f32out(cublas_, stream_, work_bf16, bf16_shadow_.map(lw.fc1_w),
                                       nullptr, fc1_out, T, 2 * F, D);
                launch_swiglu_split<__hip_bfloat16>(fc1_out, work_bf16, T, F, stream_);
                plm_linear_bf16_f32out(cublas_, stream_, work_bf16, bf16_shadow_.map(lw.fc2_w),
                                       nullptr, x, T, D, F, inv_res_scale, 1.0f);
            }
        } else {
            launch_plm_layernorm<float>(x, lw.ffn_ln_w, lw.ffn_ln_b, work_f32, T, D, eps, stream_);
            plm_linear_f32(cublas_, stream_, work_f32, lw.fc1_w, nullptr, fc1_out, T, 2 * F, D);
            launch_swiglu_split<float>(fc1_out, work_f32, T, F, stream_);
            plm_linear_f32(cublas_, stream_, work_f32, lw.fc2_w, nullptr, x, T, D, F, inv_res_scale, 1.0f);
        }

        if (capture_layer == l + 1 && capture_layer < cfg_.num_layers) {
            HIP_CHECK(hipMemcpyAsync(d_out_hidden, x, static_cast<size_t>(T) * D * sizeof(float),
                                     hipMemcpyDeviceToDevice, stream_));
        }
    }

    // 3. Final LayerNorm (no bias)
    float* last_norm = (capture_layer < 0 || capture_layer >= cfg_.num_layers) ? d_out_hidden : q_buf;
    launch_plm_layernorm<float>(x, final_norm_w_, nullptr, last_norm, T, D, eps, stream_);

    // 4. Optional Sequence Head (Linear -> exact GELU -> LayerNorm -> Linear)
    if (want_logits && d_out_logits) {
        if (fast_mode_) {
            if (use_fp16_fast_) {
                launch_cast_f32_to_fp16(last_norm, work_fp16, static_cast<size_t>(T) * D, stream_);
                plm_linear_fp16_f32out(cublas_, stream_, work_fp16, fp16_shadow_.map(sh0_w_),
                                       nullptr, k_buf, T, D, D);
                launch_add_bias_gelu_exact_f32(k_buf, sh0_b_, T, D, stream_);
                launch_plm_layernorm<__half>(k_buf, sh2_w_, sh2_b_, work_fp16, T, D, eps, stream_);
                plm_linear_fp16_f32out(cublas_, stream_, work_fp16, fp16_shadow_.map(sh3_w_),
                                       sh3_b_, d_out_logits, T, V, D);
            } else {
                launch_cast_f32_to_bf16(last_norm, work_bf16, static_cast<size_t>(T) * D, stream_);
                plm_linear_bf16_f32out(cublas_, stream_, work_bf16, bf16_shadow_.map(sh0_w_),
                                       nullptr, k_buf, T, D, D);
                launch_add_bias_gelu_exact_f32(k_buf, sh0_b_, T, D, stream_);
                launch_plm_layernorm<__hip_bfloat16>(k_buf, sh2_w_, sh2_b_, work_bf16, T, D, eps, stream_);
                plm_linear_bf16_f32out(cublas_, stream_, work_bf16, bf16_shadow_.map(sh3_w_),
                                       sh3_b_, d_out_logits, T, V, D);
            }
        } else {
            plm_linear_f32(cublas_, stream_, last_norm, sh0_w_, nullptr, k_buf, T, D, D);
            launch_add_bias_gelu_exact_f32(k_buf, sh0_b_, T, D, stream_);
            launch_plm_layernorm<float>(k_buf, sh2_w_, sh2_b_, work_f32, T, D, eps, stream_);
            plm_linear_f32(cublas_, stream_, work_f32, sh3_w_, sh3_b_, d_out_logits, T, V, D);
        }
    }
}

void EsmcEngine::forward(const std::vector<int32_t>& ids,
                         const std::vector<int32_t>* seq_ids,
                         bool want_logits,
                         int capture_layer,
                         std::vector<float>& out_hidden,
                         std::vector<float>* out_logits) {
    if (!loaded_) throw std::runtime_error("EsmcEngine::forward called before load_weights");
    int T = static_cast<int>(ids.size());
    if (T <= 0) throw std::runtime_error("EsmcEngine::forward requires non-empty token ids");
    if (seq_ids && static_cast<int>(seq_ids->size()) != T) {
        throw std::runtime_error("EsmcEngine::forward seq_ids length mismatch");
    }

    int norm_layer = (capture_layer < 0 || capture_layer >= cfg_.num_layers) ? cfg_.num_layers : capture_layer;
    bool has_seq_ids = (seq_ids != nullptr);

    size_t need = estimate_scratch_bytes(T, want_logits, has_seq_ids);
    arena_.reserve(need);
    if (arena_.mapping_epoch() != last_arena_epoch_) {
        graph_pool_.clear();
        last_arena_epoch_ = arena_.mapping_epoch();
    }

    arena_.reset();
    int32_t* d_ids = arena_.alloc<int32_t>(T);
    int32_t* d_seq_ids = has_seq_ids ? arena_.alloc<int32_t>(T) : nullptr;
    float* d_out_hidden = arena_.alloc<float>(static_cast<size_t>(T) * cfg_.hidden_size);
    float* d_out_logits = want_logits ? arena_.alloc<float>(static_cast<size_t>(T) * cfg_.vocab_size) : nullptr;

    HIP_CHECK(hipMemcpyAsync(d_ids, ids.data(), static_cast<size_t>(T) * sizeof(int32_t),
                             hipMemcpyHostToDevice, stream_));
    if (has_seq_ids) {
        HIP_CHECK(hipMemcpyAsync(d_seq_ids, seq_ids->data(), static_cast<size_t>(T) * sizeof(int32_t),
                                 hipMemcpyHostToDevice, stream_));
    }

    if (plm_graphs_enabled()) {
        GraphKey key{
            static_cast<uint64_t>(T),
            static_cast<uint64_t>(norm_layer),
            (static_cast<uint64_t>(want_logits ? 1 : 0)) |
                (static_cast<uint64_t>(fast_mode_ ? 2 : 0)) |
                (static_cast<uint64_t>(has_seq_ids ? 4 : 0)) |
                (static_cast<uint64_t>(use_fp16_fast_ ? 8 : 0)),
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(arena_.base())),
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_ids)),
            arena_.mapping_epoch()
        };

        hipGraphExec_t exec = graph_pool_.get(key);
        if (exec) {
            HIP_CHECK(hipGraphLaunch(exec, stream_));
        } else {
            run_forward_kernels(T, d_ids, d_seq_ids, want_logits, norm_layer, d_out_hidden, d_out_logits);
            HIP_CHECK(hipStreamSynchronize(stream_));

            hipGraph_t graph = nullptr;
            {
                StreamCaptureGuard cap(stream_);
                run_forward_kernels(T, d_ids, d_seq_ids, want_logits, norm_layer, d_out_hidden, d_out_logits);
                cap.end(&graph);
            }
            hipGraphExec_t new_exec = nullptr;
            HIP_CHECK(hipGraphInstantiate(&new_exec, graph, nullptr, nullptr, 0));
            graph_pool_.put(key, graph, new_exec);
            HIP_CHECK(hipGraphLaunch(new_exec, stream_));
        }
    } else {
        run_forward_kernels(T, d_ids, d_seq_ids, want_logits, norm_layer, d_out_hidden, d_out_logits);
    }

    out_hidden.resize(static_cast<size_t>(T) * cfg_.hidden_size);
    HIP_CHECK(hipMemcpyAsync(out_hidden.data(), d_out_hidden,
                             out_hidden.size() * sizeof(float),
                             hipMemcpyDeviceToHost, stream_));
    if (want_logits && out_logits) {
        out_logits->resize(static_cast<size_t>(T) * cfg_.vocab_size);
        HIP_CHECK(hipMemcpyAsync(out_logits->data(), d_out_logits,
                                 out_logits->size() * sizeof(float),
                                 hipMemcpyDeviceToHost, stream_));
    }
    HIP_CHECK(hipStreamSynchronize(stream_));
}

std::vector<float> EsmcEngine::embed_sequence(const std::string& seq,
                                              int layer,
                                              const std::string& pool,
                                              int* out_res_len) {
    auto ids = EsmcTokenizer::encode(seq, true);
    int T = static_cast<int>(ids.size());
    int L = std::max(0, T - 2);
    if (out_res_len) *out_res_len = L;

    std::vector<float> hidden;
    forward(ids, nullptr, false, layer, hidden, nullptr);
    int D = cfg_.hidden_size;

    if (pool == "cls") {
        return std::vector<float>(hidden.begin(), hidden.begin() + D);
    }
    if (pool == "none") {
        if (L == 0) return {};
        return std::vector<float>(hidden.begin() + D, hidden.begin() + static_cast<size_t>(L + 1) * D);
    }
    if (pool == "mean") {
        std::vector<float> avg(D, 0.0f);
        if (L == 0) return avg;
        for (int i = 1; i <= L; ++i) {
            const float* row = hidden.data() + static_cast<size_t>(i) * D;
            for (int d = 0; d < D; ++d) avg[d] += row[d];
        }
        float inv = 1.0f / static_cast<float>(L);
        for (int d = 0; d < D; ++d) avg[d] *= inv;
        return avg;
    }
    throw std::runtime_error("Unknown ESM-C pool mode: " + pool + " (expected mean|cls|none)");
}

EsmcScoreResult EsmcEngine::score_sequence(const std::string& seq, bool masked) {
    auto ids = EsmcTokenizer::encode(seq, true);
    int T = static_cast<int>(ids.size());
    int L = std::max(0, T - 2);

    EsmcScoreResult res;
    res.sequence = seq;
    res.length = L;
    res.per_position_log_probs.resize(L, 0.0);
    if (L == 0) return res;

    std::vector<float> hidden, logits;
    int V = cfg_.vocab_size;

    if (!masked) {
        forward(ids, nullptr, true, -1, hidden, &logits);
        for (int i = 0; i < L; ++i) {
            int pos = i + 1;
            double lp = log_softmax_at(logits.data() + static_cast<size_t>(pos) * V, V, ids[pos]);
            res.per_position_log_probs[i] = lp;
            res.sum_log_prob += lp;
        }
    } else {
        std::vector<int32_t> masked_ids = ids;
        for (int i = 0; i < L; ++i) {
            int pos = i + 1;
            int32_t orig = masked_ids[pos];
            masked_ids[pos] = EsmcTokenizer::kMaskId;
            forward(masked_ids, nullptr, true, -1, hidden, &logits);
            double lp = log_softmax_at(logits.data() + static_cast<size_t>(pos) * V, V, orig);
            res.per_position_log_probs[i] = lp;
            res.sum_log_prob += lp;
            masked_ids[pos] = orig;
        }
    }

    res.mean_log_prob = res.sum_log_prob / static_cast<double>(L);
    res.perplexity = std::exp(-res.mean_log_prob);
    return res;
}

size_t EsmcEngine::trim_scratch() {
    graph_pool_.clear();
    arena_.reset();
    size_t reclaimed = arena_.trim_physical(0);
    last_arena_epoch_ = arena_.mapping_epoch();
    return reclaimed;
}

}  // namespace plm
}  // namespace vprot
