#include "progen2_engine.cuh"
#include "plm_common.cuh"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>

namespace vprot {
namespace plm {

// ============================================================================
// ProGen2Tokenizer
// ============================================================================

int32_t ProGen2Tokenizer::char_to_id(char c) {
    if (c == '1') return kDirNId;
    if (c == '2') return kDirCId;
    char u = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    switch (u) {
        case 'A': return 5;
        case 'B': return 6;
        case 'C': return 7;
        case 'D': return 8;
        case 'E': return 9;
        case 'F': return 10;
        case 'G': return 11;
        case 'H': return 12;
        case 'I': return 13;
        case 'K': return 14;
        case 'L': return 15;
        case 'M': return 16;
        case 'N': return 17;
        case 'O': return 18;
        case 'P': return 19;
        case 'Q': return 20;
        case 'R': return 21;
        case 'S': return 22;
        case 'T': return 23;
        case 'U': return 24;
        case 'V': return 25;
        case 'W': return 26;
        case 'X': return 27;
        case 'Y': return 28;
        case 'Z': return 29;
        default: return 27;
    }
}

std::string ProGen2Tokenizer::id_to_token(int32_t id) {
    static const char* kVocab[30] = {
        "<|pad|>", "<|bos|>", "<|eos|>", "1", "2",
        "A", "B", "C", "D", "E", "F", "G", "H", "I", "K",
        "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U",
        "V", "W", "X", "Y", "Z"
    };
    if (id >= 0 && id < 30) return kVocab[id];
    return "";
}

std::vector<int32_t> ProGen2Tokenizer::encode(const std::string& text) {
    std::vector<int32_t> ids;
    ids.reserve(text.size());
    size_t i = 0;
    while (i < text.size()) {
        if (text[i] == '<') {
            if (text.compare(i, 7, "<|pad|>") == 0) { ids.push_back(kPadId); i += 7; continue; }
            if (text.compare(i, 7, "<|bos|>") == 0) { ids.push_back(kBosId); i += 7; continue; }
            if (text.compare(i, 7, "<|eos|>") == 0) { ids.push_back(kEosId); i += 7; continue; }
        }
        char c = text[i++];
        if (std::isspace(static_cast<unsigned char>(c))) continue;
        ids.push_back(char_to_id(c));
    }
    return ids;
}

std::string ProGen2Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) {
    std::string out;
    out.reserve(ids.size());
    for (int32_t id : ids) {
        if (skip_special && (id == kPadId || id == kBosId || id == kEosId || id == kDirNId || id == kDirCId)) {
            continue;
        }
        out += id_to_token(id);
    }
    return out;
}

std::string ProGen2Tokenizer::strip_to_aa(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    for (char c : raw) {
        if (c >= 'A' && c <= 'Z' && c != 'J') out.push_back(c);
    }
    return out;
}

// ============================================================================
// ProGen2Engine
// ============================================================================

ProGen2Engine::ProGen2Engine() {
    HIP_CHECK(hipStreamCreate(&stream_));
    ROCBLAS_CHECK(cublasCreate(&cublas_));
    ROCBLAS_CHECK(rocblas_set_stream(cublas_, stream_));
}

ProGen2Engine::~ProGen2Engine() {
    graph_pool_.clear();
    release_kv_cache();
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

void ProGen2Engine::release_kv_cache() {
    if (d_kv_cache_) {
        HIP_CHECK(hipDeviceSynchronize());
        (void)hipFree(d_kv_cache_);
        d_kv_cache_ = nullptr;
    }
    kv_max_len_ = 0;
}

void ProGen2Engine::ensure_kv_cache(int max_len) {
    if (d_kv_cache_ && kv_max_len_ >= max_len) return;
    release_kv_cache();
    int alloc_len = std::max(max_len, 256);
    size_t elems = static_cast<size_t>(cfg_.n_layer) * 2ULL *
                   static_cast<size_t>(cfg_.n_head) *
                   static_cast<size_t>(alloc_len) *
                   static_cast<size_t>(cfg_.head_dim);
    HIP_CHECK(hipMalloc(&d_kv_cache_, elems * sizeof(float)));
    kv_max_len_ = alloc_len;
}

void ProGen2Engine::load_weights(const std::string& cudw_path, bool fast_mode) {
    graph_pool_.clear();
    release_kv_cache();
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
            throw std::runtime_error("Invalid plm_config tensor in ProGen2 CUDW");
        }
        int32_t meta[8] = {0};
        HIP_CHECK(hipMemcpy(meta, tv.i32(), 8 * sizeof(int32_t), hipMemcpyDeviceToHost));
        cfg_.embed_dim = meta[0];
        cfg_.n_layer = meta[1];
        cfg_.n_head = meta[2];
        cfg_.head_dim = meta[3];
        cfg_.inner_dim = meta[4];
        cfg_.rotary_dim = meta[5];
        cfg_.vocab_size = meta[6];
        cfg_.n_positions = meta[7];
    } else {
        throw std::runtime_error("ProGen2 CUDW requires self-describing 'plm_config' tensor");
    }

    if (cfg_.n_layer <= 0 || cfg_.embed_dim <= 0 ||
        cfg_.n_head * cfg_.head_dim != cfg_.embed_dim ||
        cfg_.rotary_dim <= 0 || cfg_.rotary_dim > cfg_.head_dim) {
        throw std::runtime_error("Invalid ProGen2 architecture dimensions in CUDW");
    }

    wte_w_ = weights_.f32("transformer.wte.weight");
    ln_f_w_ = weights_.f32("transformer.ln_f.weight");
    ln_f_b_ = weights_.f32("transformer.ln_f.bias");
    lm_head_w_ = weights_.f32("lm_head.weight");
    lm_head_b_ = weights_.f32("lm_head.bias");

    layers_.resize(cfg_.n_layer);
    for (int l = 0; l < cfg_.n_layer; ++l) {
        std::string p = "transformer.h." + std::to_string(l) + ".";
        auto& lw = layers_[l];
        lw.ln_1_w = weights_.f32(p + "ln_1.weight");
        lw.ln_1_b = weights_.f32(p + "ln_1.bias");
        lw.qkv_w = weights_.f32(p + "attn.qkv_proj.weight");
        lw.out_proj_w = weights_.f32(p + "attn.out_proj.weight");
        lw.fc_in_w = weights_.f32(p + "mlp.fc_in.weight");
        lw.fc_in_b = weights_.f32(p + "mlp.fc_in.bias");
        lw.fc_out_w = weights_.f32(p + "mlp.fc_out.weight");
        lw.fc_out_b = weights_.f32(p + "mlp.fc_out.bias");
    }

    arena_.reserve(64ULL << 20);
    last_arena_epoch_ = arena_.mapping_epoch();
    loaded_ = true;
}

size_t ProGen2Engine::estimate_scratch_bytes(int T, bool want_logits) const {
    size_t t = static_cast<size_t>(T);
    size_t E = static_cast<size_t>(cfg_.embed_dim);
    size_t I = static_cast<size_t>(cfg_.inner_dim);
    size_t V = static_cast<size_t>(cfg_.vocab_size);
    size_t H = static_cast<size_t>(cfg_.n_head);

    size_t bytes = 0;
    bytes += t * sizeof(int32_t) + 256;
    bytes += t * E * sizeof(float) + 256;
    if (want_logits) bytes += t * V * sizeof(float) + 256;

    bytes += t * E * sizeof(float) + 256;
    bytes += t * E * sizeof(float) + 256;
    bytes += t * (3 * E) * sizeof(float) + 256;
    bytes += t * I * sizeof(float) + 256;
    bytes += t * E * sizeof(float) + 256;
    bytes += t * E * sizeof(uint16_t) + 256;
    bytes += t * std::max(E, I) * sizeof(uint16_t) + 256;

    if (!fast_mode_) {
        size_t full_scores = H * t * t * sizeof(float);
        size_t capped_scores = std::min(full_scores, std::max(size_t(256ULL << 20), t * t * sizeof(float)));
        bytes += capped_scores + 4096;
    }
    return bytes + (4ULL << 20);
}

void ProGen2Engine::run_step_kernels(int T,
                                     int pos_offset,
                                     const int32_t* d_ids,
                                     bool want_logits,
                                     int capture_layer,
                                     bool use_kv_cache,
                                     float* d_out_hidden,
                                     float* d_out_logits) {
    ArenaScope sc(arena_);
    const int E = cfg_.embed_dim;
    const int H = cfg_.n_head;
    const int D_h = cfg_.head_dim;
    const int I = cfg_.inner_dim;
    const int V = cfg_.vocab_size;
    const int rot_dim = cfg_.rotary_dim;
    const float eps = cfg_.ln_eps;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D_h));

    float* x = arena_.alloc<float>(static_cast<size_t>(T) * E);
    float* h_ln = fast_mode_ ? nullptr : arena_.alloc<float>(static_cast<size_t>(T) * E);
    void* h_16 = fast_mode_ ? static_cast<void*>(arena_.alloc<uint16_t>(static_cast<size_t>(T) * E)) : nullptr;
    auto* h_bf16 = reinterpret_cast<__hip_bfloat16*>(h_16);
    auto* h_fp16 = reinterpret_cast<__half*>(h_16);
    float* qkv = arena_.alloc<float>(static_cast<size_t>(T) * 3 * E);
    float* mlp_h = arena_.alloc<float>(static_cast<size_t>(T) * I);
    float* ctx_f32 = fast_mode_ ? nullptr : arena_.alloc<float>(static_cast<size_t>(T) * E);
    void* work_16 = fast_mode_
                        ? static_cast<void*>(arena_.alloc<uint16_t>(static_cast<size_t>(T) * std::max(E, I)))
                        : nullptr;
    auto* work_bf16 = reinterpret_cast<__hip_bfloat16*>(work_16);
    auto* work_fp16 = reinterpret_cast<__half*>(work_16);

    // 1. Embedding lookup
    launch_embed_lookup_f32(d_ids, wte_w_, x, T, E, V, stream_);
    if (capture_layer == 0 && d_out_hidden) {
        HIP_CHECK(hipMemcpyAsync(d_out_hidden, x, static_cast<size_t>(T) * E * sizeof(float),
                                 hipMemcpyDeviceToDevice, stream_));
    }

    int exact_hg = H;
    float* d_scores = nullptr;
    bool is_decode_step = (use_kv_cache && T == 1 && pos_offset > 0);
    if (!fast_mode_ && !is_decode_step) {
        size_t one_head_bytes = static_cast<size_t>(T) * T * sizeof(float);
        while (exact_hg > 1 && static_cast<size_t>(exact_hg) * one_head_bytes > (256ULL << 20)) {
            exact_hg = (exact_hg + 1) / 2;
        }
        d_scores = arena_.alloc<float>(static_cast<size_t>(exact_hg) * T * T);
    }

    size_t kv_layer_stride = 2ULL * static_cast<size_t>(H) * kv_max_len_ * D_h;
    size_t kv_half_stride = static_cast<size_t>(H) * kv_max_len_ * D_h;

    // 2. GPT-J parallel attention + MLP transformer blocks
    for (int l = 0; l < cfg_.n_layer; ++l) {
        const auto& lw = layers_[l];

        // 2a. Shared pre-LayerNorm (ln_1)
        if (fast_mode_) {
            if (use_fp16_fast_) {
                launch_plm_layernorm<__half>(x, lw.ln_1_w, lw.ln_1_b, h_fp16, T, E, eps, stream_);
                plm_linear_fp16_f32out(cublas_, stream_, h_fp16, fp16_shadow_.map(lw.qkv_w),
                                       nullptr, qkv, T, 3 * E, E);
            } else {
                launch_plm_layernorm<__hip_bfloat16>(x, lw.ln_1_w, lw.ln_1_b, h_bf16, T, E, eps, stream_);
                plm_linear_bf16_f32out(cublas_, stream_, h_bf16, bf16_shadow_.map(lw.qkv_w),
                                       nullptr, qkv, T, 3 * E, E);
            }
        } else {
            launch_plm_layernorm<float>(x, lw.ln_1_w, lw.ln_1_b, h_ln, T, E, eps, stream_);
            plm_linear_f32(cublas_, stream_, h_ln, lw.qkv_w, nullptr, qkv, T, 3 * E, E);
        }

        // 2b. Partial interleaved GPT-J RoPE on Q and K
        launch_rope_interleaved_f32(qkv, T, H, D_h, rot_dim, 3 * E, pos_offset, cfg_.rope_base, stream_);
        launch_rope_interleaved_f32(qkv + E, T, H, D_h, rot_dim, 3 * E, pos_offset, cfg_.rope_base, stream_);

        // 2c. Optional KV cache write
        float* k_cache_l = nullptr;
        float* v_cache_l = nullptr;
        if (use_kv_cache) {
            k_cache_l = d_kv_cache_ + static_cast<size_t>(l) * kv_layer_stride;
            v_cache_l = k_cache_l + kv_half_stride;
            launch_write_kv_cache(qkv + E, qkv + 2 * E, k_cache_l, v_cache_l,
                                  T, H, D_h, 3 * E, kv_max_len_, pos_offset, stream_);
        }

        // 2d. Causal attention
        if (is_decode_step) {
            int total_len = pos_offset + 1;
            if (fast_mode_) {
                if (use_fp16_fast_) {
                    launch_decode_attn_kv<__half>(
                        qkv, k_cache_l, v_cache_l, work_fp16,
                        total_len, kv_max_len_, H, D_h, attn_scale, stream_);
                    plm_linear_fp16_f32out(cublas_, stream_, work_fp16, fp16_shadow_.map(lw.out_proj_w),
                                           nullptr, x, T, E, E, 1.0f, 1.0f);
                } else {
                    launch_decode_attn_kv<__hip_bfloat16>(
                        qkv, k_cache_l, v_cache_l, work_bf16,
                        total_len, kv_max_len_, H, D_h, attn_scale, stream_);
                    plm_linear_bf16_f32out(cublas_, stream_, work_bf16, bf16_shadow_.map(lw.out_proj_w),
                                           nullptr, x, T, E, E, 1.0f, 1.0f);
                }
            } else {
                launch_decode_attn_kv<float>(
                    qkv, k_cache_l, v_cache_l, ctx_f32,
                    total_len, kv_max_len_, H, D_h, attn_scale, stream_);
                plm_linear_f32(cublas_, stream_, ctx_f32, lw.out_proj_w,
                               nullptr, x, T, E, E, 1.0f, 1.0f);
            }
        } else if (fast_mode_) {
            if (use_fp16_fast_) {
                launch_flash_attn_online<true, __half>(
                    qkv, qkv + E, qkv + 2 * E, nullptr, work_fp16,
                    T, T, H, D_h, 3 * E, 3 * E, 3 * E, E, 0, attn_scale, stream_);
                plm_linear_fp16_f32out(cublas_, stream_, work_fp16, fp16_shadow_.map(lw.out_proj_w),
                                       nullptr, x, T, E, E, 1.0f, 1.0f);
            } else {
                launch_flash_attn_online<true, __hip_bfloat16>(
                    qkv, qkv + E, qkv + 2 * E, nullptr, work_bf16,
                    T, T, H, D_h, 3 * E, 3 * E, 3 * E, E, 0, attn_scale, stream_);
                plm_linear_bf16_f32out(cublas_, stream_, work_bf16, bf16_shadow_.map(lw.out_proj_w),
                                       nullptr, x, T, E, E, 1.0f, 1.0f);
            }
        } else {
            for (int h0 = 0; h0 < H; h0 += exact_hg) {
                int g = std::min(exact_hg, H - h0);
                gemm_strided_batched_f32(
                    cublas_, false, true,
                    T, T, D_h,
                    qkv + h0 * D_h, 3 * E, D_h,
                    qkv + E + h0 * D_h, 3 * E, D_h,
                    d_scores, T, static_cast<int64_t>(T) * T, g,
                    1.0f, 0.0f);
                launch_attn_softmax_f32<true>(d_scores, nullptr, T, T, g, 0, attn_scale, stream_);
                gemm_strided_batched_f32(
                    cublas_, false, false,
                    T, D_h, T,
                    d_scores, T, static_cast<int64_t>(T) * T,
                    qkv + 2 * E + h0 * D_h, 3 * E, D_h,
                    ctx_f32 + h0 * D_h, E, D_h, g,
                    1.0f, 0.0f);
            }
            plm_linear_f32(cublas_, stream_, ctx_f32, lw.out_proj_w,
                           nullptr, x, T, E, E, 1.0f, 1.0f);
        }

        // 2e. Parallel MLP branch on the SAME h_ln / h_16, accumulated directly into x
        if (fast_mode_) {
            if (use_fp16_fast_) {
                plm_linear_fp16_f32out(cublas_, stream_, h_fp16, fp16_shadow_.map(lw.fc_in_w),
                                       nullptr, mlp_h, T, I, E);
                launch_add_bias_gelu_new<__half>(mlp_h, lw.fc_in_b, work_fp16, T, I, stream_);
                plm_linear_fp16_f32out(cublas_, stream_, work_fp16, fp16_shadow_.map(lw.fc_out_w),
                                       lw.fc_out_b, x, T, E, I, 1.0f, 1.0f);
            } else {
                plm_linear_bf16_f32out(cublas_, stream_, h_bf16, bf16_shadow_.map(lw.fc_in_w),
                                       nullptr, mlp_h, T, I, E);
                launch_add_bias_gelu_new<__hip_bfloat16>(mlp_h, lw.fc_in_b, work_bf16, T, I, stream_);
                plm_linear_bf16_f32out(cublas_, stream_, work_bf16, bf16_shadow_.map(lw.fc_out_w),
                                       lw.fc_out_b, x, T, E, I, 1.0f, 1.0f);
            }
        } else {
            plm_linear_f32(cublas_, stream_, h_ln, lw.fc_in_w, nullptr, mlp_h, T, I, E);
            launch_add_bias_gelu_new<float>(mlp_h, lw.fc_in_b, mlp_h, T, I, stream_);
            plm_linear_f32(cublas_, stream_, mlp_h, lw.fc_out_w, lw.fc_out_b, x, T, E, I, 1.0f, 1.0f);
        }

        if (capture_layer == l + 1 && capture_layer < cfg_.n_layer && d_out_hidden) {
            HIP_CHECK(hipMemcpyAsync(d_out_hidden, x, static_cast<size_t>(T) * E * sizeof(float),
                                     hipMemcpyDeviceToDevice, stream_));
        }
    }

    // 3. Final LayerNorm (ln_f)
    float* last_norm = (capture_layer < 0 || capture_layer >= cfg_.n_layer) && d_out_hidden
                           ? d_out_hidden
                           : qkv;
    launch_plm_layernorm<float>(x, ln_f_w_, ln_f_b_, last_norm, T, E, eps, stream_);

    // 4. Optional LM head (Linear with bias -> [T, V])
    if (want_logits && d_out_logits) {
        if (fast_mode_) {
            if (use_fp16_fast_) {
                launch_cast_f32_to_fp16(last_norm, h_fp16, static_cast<size_t>(T) * E, stream_);
                plm_linear_fp16_f32out(cublas_, stream_, h_fp16, fp16_shadow_.map(lm_head_w_),
                                       lm_head_b_, d_out_logits, T, V, E);
            } else {
                launch_cast_f32_to_bf16(last_norm, h_bf16, static_cast<size_t>(T) * E, stream_);
                plm_linear_bf16_f32out(cublas_, stream_, h_bf16, bf16_shadow_.map(lm_head_w_),
                                       lm_head_b_, d_out_logits, T, V, E);
            }
        } else {
            plm_linear_f32(cublas_, stream_, last_norm, lm_head_w_, lm_head_b_, d_out_logits, T, V, E);
        }
    }
}

void ProGen2Engine::forward(const std::vector<int32_t>& ids,
                            bool want_logits,
                            int capture_layer,
                            std::vector<float>& out_hidden,
                            std::vector<float>* out_logits) {
    if (!loaded_) throw std::runtime_error("ProGen2Engine::forward called before load_weights");
    int T = static_cast<int>(ids.size());
    if (T <= 0) throw std::runtime_error("ProGen2Engine::forward requires non-empty token ids");

    int norm_layer = (capture_layer < 0 || capture_layer >= cfg_.n_layer) ? cfg_.n_layer : capture_layer;

    size_t need = estimate_scratch_bytes(T, want_logits);
    arena_.reserve(need);
    if (arena_.mapping_epoch() != last_arena_epoch_) {
        graph_pool_.clear();
        last_arena_epoch_ = arena_.mapping_epoch();
    }

    arena_.reset();
    int32_t* d_ids = arena_.alloc<int32_t>(T);
    float* d_out_hidden = arena_.alloc<float>(static_cast<size_t>(T) * cfg_.embed_dim);
    float* d_out_logits = want_logits ? arena_.alloc<float>(static_cast<size_t>(T) * cfg_.vocab_size) : nullptr;

    HIP_CHECK(hipMemcpyAsync(d_ids, ids.data(), static_cast<size_t>(T) * sizeof(int32_t),
                             hipMemcpyHostToDevice, stream_));

    if (plm_graphs_enabled()) {
        GraphKey key{
            static_cast<uint64_t>(T),
            static_cast<uint64_t>(norm_layer),
            (static_cast<uint64_t>(want_logits ? 1 : 0)) |
                (static_cast<uint64_t>(fast_mode_ ? 2 : 0)) |
                (static_cast<uint64_t>(use_fp16_fast_ ? 4 : 0)),
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(arena_.base())),
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_ids)),
            arena_.mapping_epoch()
        };

        hipGraphExec_t exec = graph_pool_.get(key);
        if (exec) {
            HIP_CHECK(hipGraphLaunch(exec, stream_));
        } else {
            run_step_kernels(T, 0, d_ids, want_logits, norm_layer, false, d_out_hidden, d_out_logits);
            HIP_CHECK(hipStreamSynchronize(stream_));

            hipGraph_t graph = nullptr;
            {
                StreamCaptureGuard cap(stream_);
                run_step_kernels(T, 0, d_ids, want_logits, norm_layer, false, d_out_hidden, d_out_logits);
                cap.end(&graph);
            }
            hipGraphExec_t new_exec = nullptr;
            HIP_CHECK(hipGraphInstantiate(&new_exec, graph, nullptr, nullptr, 0));
            graph_pool_.put(key, graph, new_exec);
            HIP_CHECK(hipGraphLaunch(new_exec, stream_));
        }
    } else {
        run_step_kernels(T, 0, d_ids, want_logits, norm_layer, false, d_out_hidden, d_out_logits);
    }

    out_hidden.resize(static_cast<size_t>(T) * cfg_.embed_dim);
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

std::vector<float> ProGen2Engine::embed_sequence(const std::string& seq,
                                                 int layer,
                                                 const std::string& pool,
                                                 bool add_bos_eos,
                                                 int* out_len) {
    std::string text = seq;
    bool wrapped = false;
    if (add_bos_eos && !text.empty() && text[0] != '1' && text[0] != '2') {
        text = "1" + text + "2";
        wrapped = true;
    }
    auto ids = ProGen2Tokenizer::encode(text);
    int T = static_cast<int>(ids.size());
    int start_idx = (wrapped && T >= 2) ? 1 : 0;
    int end_idx = (wrapped && T >= 2) ? (T - 1) : T;
    int L = std::max(0, end_idx - start_idx);
    if (out_len) *out_len = L;

    std::vector<float> hidden;
    forward(ids, false, layer, hidden, nullptr);
    int E = cfg_.embed_dim;

    if (pool == "last") {
        int last_pos = std::max(0, T - 1);
        return std::vector<float>(hidden.begin() + static_cast<size_t>(last_pos) * E,
                                  hidden.begin() + static_cast<size_t>(last_pos + 1) * E);
    }
    if (pool == "none") {
        if (L == 0) return {};
        return std::vector<float>(hidden.begin() + static_cast<size_t>(start_idx) * E,
                                  hidden.begin() + static_cast<size_t>(end_idx) * E);
    }
    if (pool == "mean") {
        std::vector<float> avg(E, 0.0f);
        if (L == 0) return avg;
        for (int i = start_idx; i < end_idx; ++i) {
            const float* row = hidden.data() + static_cast<size_t>(i) * E;
            for (int d = 0; d < E; ++d) avg[d] += row[d];
        }
        float inv = 1.0f / static_cast<float>(L);
        for (int d = 0; d < E; ++d) avg[d] *= inv;
        return avg;
    }
    throw std::runtime_error("Unknown ProGen2 pool mode: " + pool + " (expected mean|last|none)");
}

ProGen2ScoreResult ProGen2Engine::score_single_direction(const std::string& raw_text,
                                                         const std::string& orig_seq) {
    auto ids = ProGen2Tokenizer::encode(raw_text);
    int T = static_cast<int>(ids.size());
    ProGen2ScoreResult res;
    res.sequence = orig_seq;
    if (T < 2) return res;

    std::vector<float> hidden, logits;
    forward(ids, true, -1, hidden, &logits);
    int V = cfg_.vocab_size;

    res.length = T - 1;
    res.per_position_log_probs.resize(T - 1);
    for (int t = 0; t < T - 1; ++t) {
        double lp = log_softmax_at(logits.data() + static_cast<size_t>(t) * V, V, ids[t + 1]);
        res.per_position_log_probs[t] = lp;
        res.sum_log_prob += lp;
    }
    res.mean_log_prob = res.sum_log_prob / static_cast<double>(T - 1);
    res.perplexity = std::exp(-res.mean_log_prob);
    return res;
}

ProGen2ScoreResult ProGen2Engine::score_sequence(const std::string& seq,
                                                 bool bidirectional,
                                                 bool add_bos_eos) {
    std::string fwd_text = seq;
    if (add_bos_eos && !fwd_text.empty() && fwd_text[0] != '1' && fwd_text[0] != '2') {
        fwd_text = "1" + fwd_text + "2";
    }
    auto fwd = score_single_direction(fwd_text, seq);
    if (!bidirectional) return fwd;

    std::string core = ProGen2Tokenizer::strip_to_aa(seq);
    std::string rev_core(core.rbegin(), core.rend());
    std::string rev_text = "2" + rev_core + "1";
    auto rev = score_single_direction(rev_text, seq);

    ProGen2ScoreResult avg;
    avg.sequence = seq;
    avg.length = fwd.length;
    avg.sum_log_prob = 0.5 * (fwd.sum_log_prob + rev.sum_log_prob);
    avg.mean_log_prob = 0.5 * (fwd.mean_log_prob + rev.mean_log_prob);
    avg.perplexity = std::exp(-avg.mean_log_prob);
    avg.per_position_log_probs = fwd.per_position_log_probs;
    return avg;
}

namespace {

int32_t sample_next_token(const float* logits, int V, float temperature,
                          float top_p, int top_k, bool greedy, std::mt19937& rng,
                          double* out_log_prob) {
    int active_v = std::min(V, ProGen2Tokenizer::kActiveVocab);
    if (greedy || temperature <= 1e-6f) {
        int best = 0;
        float best_v = logits[0];
        for (int i = 1; i < active_v; ++i) {
            if (logits[i] > best_v) {
                best_v = logits[i];
                best = i;
            }
        }
        if (out_log_prob) *out_log_prob = log_softmax_at(logits, V, best);
        return best;
    }

    std::vector<std::pair<double, int>> items(active_v);
    float max_l = logits[0];
    for (int i = 1; i < active_v; ++i) {
        if (logits[i] > max_l) max_l = logits[i];
    }
    double sum_p = 0.0;
    for (int i = 0; i < active_v; ++i) {
        double p = std::exp(static_cast<double>(logits[i] - max_l) / static_cast<double>(temperature));
        items[i] = {p, i};
        sum_p += p;
    }
    for (auto& it : items) it.first /= sum_p;

    std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
    });

    int keep = active_v;
    if (top_k > 0 && top_k < keep) keep = top_k;
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        int cut = 1;
        for (int i = 0; i < keep; ++i) {
            cum += items[i].first;
            cut = i + 1;
            if (cum >= static_cast<double>(top_p)) break;
        }
        keep = cut;
    }

    double keep_sum = 0.0;
    for (int i = 0; i < keep; ++i) keep_sum += items[i].first;
    std::uniform_real_distribution<double> ud(0.0, keep_sum);
    double r = ud(rng);
    double acc = 0.0;
    int chosen = items[0].second;
    for (int i = 0; i < keep; ++i) {
        acc += items[i].first;
        if (r <= acc) {
            chosen = items[i].second;
            break;
        }
    }
    if (out_log_prob) *out_log_prob = log_softmax_at(logits, V, chosen);
    return chosen;
}

}  // namespace

std::vector<ProGen2GenerateSample> ProGen2Engine::generate(const ProGen2GenerateOptions& opts) {
    if (!loaded_) throw std::runtime_error("ProGen2Engine::generate called before load_weights");
    if (opts.num_samples < 1 || opts.num_samples > 256) {
        throw std::runtime_error("num_samples must be in [1, 256]");
    }
    if (opts.max_new_tokens < 1) {
        throw std::runtime_error("max_new_tokens must be >= 1");
    }

    std::string prompt = opts.prompt.empty() ? "1" : opts.prompt;
    auto prompt_ids = ProGen2Tokenizer::encode(prompt);
    if (prompt_ids.empty()) prompt_ids.push_back(ProGen2Tokenizer::kDirNId);

    int P = static_cast<int>(prompt_ids.size());
    int max_total = P + opts.max_new_tokens;
    int32_t terminal_dir = (prompt_ids[0] == ProGen2Tokenizer::kDirCId)
                               ? ProGen2Tokenizer::kDirNId
                               : ProGen2Tokenizer::kDirCId;

    ensure_kv_cache(max_total);
    arena_.reserve(estimate_scratch_bytes(std::max(P, 1), true));
    if (arena_.mapping_epoch() != last_arena_epoch_) {
        graph_pool_.clear();
        last_arena_epoch_ = arena_.mapping_epoch();
    }

    std::mt19937 rng(opts.seed);
    std::vector<ProGen2GenerateSample> results;
    results.reserve(opts.num_samples);
    std::vector<float> host_logits(cfg_.vocab_size);

    for (int s = 0; s < opts.num_samples; ++s) {
        ProGen2GenerateSample samp;
        samp.sample_idx = s;
        samp.token_ids = prompt_ids;

        arena_.reset();
        int32_t* d_ids = arena_.alloc<int32_t>(P);
        float* d_logits_prefill = arena_.alloc<float>(static_cast<size_t>(P) * cfg_.vocab_size);
        HIP_CHECK(hipMemcpyAsync(d_ids, prompt_ids.data(), static_cast<size_t>(P) * sizeof(int32_t),
                                 hipMemcpyHostToDevice, stream_));
        run_step_kernels(P, 0, d_ids, true, cfg_.n_layer, true, nullptr, d_logits_prefill);
        HIP_CHECK(hipMemcpyAsync(host_logits.data(),
                                 d_logits_prefill + static_cast<size_t>(P - 1) * cfg_.vocab_size,
                                 static_cast<size_t>(cfg_.vocab_size) * sizeof(float),
                                 hipMemcpyDeviceToHost, stream_));
        HIP_CHECK(hipStreamSynchronize(stream_));

        double sum_lp = 0.0;
        int n_gen = 0;
        for (int step = 0; step < opts.max_new_tokens; ++step) {
            double lp = 0.0;
            int32_t next_id = sample_next_token(
                host_logits.data(), cfg_.vocab_size,
                opts.temperature, opts.top_p, opts.top_k, opts.greedy, rng, &lp);
            samp.token_ids.push_back(next_id);
            sum_lp += lp;
            ++n_gen;

            if (opts.stop_on_terminal &&
                (next_id == ProGen2Tokenizer::kEosId || next_id == terminal_dir)) {
                break;
            }
            if (step + 1 == opts.max_new_tokens) break;

            int pos = P + step;
            arena_.reset();
            int32_t* d_tok = arena_.alloc<int32_t>(1);
            float* d_logits_step = arena_.alloc<float>(cfg_.vocab_size);
            HIP_CHECK(hipMemcpyAsync(d_tok, &next_id, sizeof(int32_t), hipMemcpyHostToDevice, stream_));
            run_step_kernels(1, pos, d_tok, true, cfg_.n_layer, true, nullptr, d_logits_step);
            HIP_CHECK(hipMemcpyAsync(host_logits.data(), d_logits_step,
                                     static_cast<size_t>(cfg_.vocab_size) * sizeof(float),
                                     hipMemcpyDeviceToHost, stream_));
            HIP_CHECK(hipStreamSynchronize(stream_));
        }

        samp.num_generated = n_gen;
        samp.sum_log_prob = sum_lp;
        samp.mean_log_prob = (n_gen > 0) ? (sum_lp / static_cast<double>(n_gen)) : 0.0;
        samp.perplexity = (n_gen > 0) ? std::exp(-samp.mean_log_prob) : 1.0;
        samp.raw_text = ProGen2Tokenizer::decode(samp.token_ids, false);
        samp.sequence = ProGen2Tokenizer::decode(samp.token_ids, true);
        results.push_back(std::move(samp));
    }

    return results;
}

void ProGen2Engine::verify_kv_greedy(const std::vector<int32_t>& prompt_ids,
                                     int num_steps,
                                     std::vector<int32_t>& out_gen_ids,
                                     std::vector<float>& out_step_logits) {
    if (!loaded_) throw std::runtime_error("ProGen2Engine::verify_kv_greedy called before load_weights");
    int P = static_cast<int>(prompt_ids.size());
    if (P <= 0 || num_steps <= 0) throw std::runtime_error("Invalid prompt/num_steps");

    ensure_kv_cache(P + num_steps);
    arena_.reserve(estimate_scratch_bytes(std::max(P, 1), true));
    if (arena_.mapping_epoch() != last_arena_epoch_) {
        graph_pool_.clear();
        last_arena_epoch_ = arena_.mapping_epoch();
    }

    int V = cfg_.vocab_size;
    out_gen_ids.clear();
    out_gen_ids.reserve(num_steps);
    out_step_logits.resize(static_cast<size_t>(num_steps) * V);
    std::vector<float> cur_logits(V);

    arena_.reset();
    int32_t* d_ids = arena_.alloc<int32_t>(P);
    float* d_logits_prefill = arena_.alloc<float>(static_cast<size_t>(P) * V);
    HIP_CHECK(hipMemcpyAsync(d_ids, prompt_ids.data(), static_cast<size_t>(P) * sizeof(int32_t),
                             hipMemcpyHostToDevice, stream_));
    run_step_kernels(P, 0, d_ids, true, cfg_.n_layer, true, nullptr, d_logits_prefill);
    HIP_CHECK(hipMemcpyAsync(cur_logits.data(),
                             d_logits_prefill + static_cast<size_t>(P - 1) * V,
                             static_cast<size_t>(V) * sizeof(float),
                             hipMemcpyDeviceToHost, stream_));
    HIP_CHECK(hipStreamSynchronize(stream_));

    for (int step = 0; step < num_steps; ++step) {
        std::memcpy(out_step_logits.data() + static_cast<size_t>(step) * V,
                    cur_logits.data(), static_cast<size_t>(V) * sizeof(float));
        int best = 0;
        for (int i = 1; i < V; ++i) {
            if (cur_logits[i] > cur_logits[best]) best = i;
        }
        out_gen_ids.push_back(best);
        if (step + 1 == num_steps) break;

        int pos = P + step;
        arena_.reset();
        int32_t* d_tok = arena_.alloc<int32_t>(1);
        float* d_logits_step = arena_.alloc<float>(V);
        HIP_CHECK(hipMemcpyAsync(d_tok, &best, sizeof(int32_t), hipMemcpyHostToDevice, stream_));
        run_step_kernels(1, pos, d_tok, true, cfg_.n_layer, true, nullptr, d_logits_step);
        HIP_CHECK(hipMemcpyAsync(cur_logits.data(), d_logits_step,
                                 static_cast<size_t>(V) * sizeof(float),
                                 hipMemcpyDeviceToHost, stream_));
        HIP_CHECK(hipStreamSynchronize(stream_));
    }
}

size_t ProGen2Engine::trim_scratch() {
    graph_pool_.clear();
    release_kv_cache();
    arena_.reset();
    size_t reclaimed = arena_.trim_physical(0);
    last_arena_epoch_ = arena_.mapping_epoch();
    return reclaimed;
}

}  // namespace plm
}  // namespace vprot
