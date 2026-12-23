#include "cuda_utils.cuh"
#include "graph_pool.cuh"
#include "vmm_arena.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace vprot;

namespace {

__global__ void saxpy_scale_kernel(const float* __restrict__ in,
                                   float* __restrict__ out,
                                   float alpha,
                                   float beta,
                                   size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = in[i] * alpha + beta;
    }
}

void require(bool cond, const char* msg) {
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(EXIT_FAILURE);
    }
}

}  // namespace

int main() {
    const bool dbg = (std::getenv("VPROT_VMM_DEBUG") != nullptr);
    auto trace = [dbg](const char* msg) {
        if (dbg) {
            fprintf(stderr, "[test-vmm] %s\n", msg);
            fflush(stderr);
        }
    };
    trace("start");
    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreate(&stream));

    VmmArena arena(2ULL << 30);  // 2 GiB VA reservation (0 physical if HIP VMM active)
    constexpr size_t kSmallBytes = 4ULL << 20;    // 4 MiB
    constexpr size_t kLargeBytes = 128ULL << 20;  // 128 MiB

    size_t free_before = 0, total_mem = 0;
    HIP_CHECK(hipMemGetInfo(&free_before, &total_mem));
    trace("meminfo ok");

    // 1. Reserve 4 MiB and capture a HIP Graph over buffers in [0, 4 MiB)
    arena.reserve(kSmallBytes);
    trace(arena.vmm_active() ? "reserve 4M ok (VMM)" : "reserve 4M ok (fallback)");
    const bool vmm_on = arena.vmm_active();
    const void* base_small = arena.base();
    uint64_t epoch_small = arena.mapping_epoch();
    require(base_small != nullptr, "HipArena base must be non-null");

    constexpr size_t kN = 262144;  // 1 MiB of floats
    arena.reset();
    float* d_in = arena.alloc<float>(kN);
    float* d_out = arena.alloc<float>(kN);

    std::vector<float> h_in(kN), h_out(kN);
    for (size_t i = 0; i < kN; ++i) h_in[i] = static_cast<float>(i % 1024) * 0.25f;
    HIP_CHECK(hipMemcpyAsync(d_in, h_in.data(), kN * sizeof(float), hipMemcpyHostToDevice, stream));
    HIP_CHECK(hipStreamSynchronize(stream));

    // Capture HIP Graph at 4 MiB mapping
    LruGraphPool pool(2);
    GraphKey key_a{kN, 1, 0, reinterpret_cast<uintptr_t>(arena.base()), arena.mapping_epoch(), 0};
    hipGraph_t g_a = nullptr;
    hipGraphExec_t exec_a = nullptr;
    {
        StreamCaptureGuard cap(stream);
        saxpy_scale_kernel<<<(kN + 255) / 256, 256, 0, stream>>>(d_in, d_out, 2.5f, 1.25f, kN);
        cap.end(&g_a);
    }
    HIP_CHECK(hipGraphInstantiate(&exec_a, g_a, nullptr, nullptr, 0));
    pool.put(key_a, g_a, exec_a);
    trace("capture+instantiate ok");

    // 2. Grow arena from 4 MiB -> 128 MiB
    bool base_preserved = false;
    float max_err = 0.0f;
    if (vmm_on) {
        arena.reserve(kLargeBytes);
        trace("grow 128M ok");
        const void* base_large = arena.base();
        uint64_t epoch_large = arena.mapping_epoch();
        require(base_large == base_small, "HIP VMM reserve(128 MiB) must preserve base() pointer");
        require(epoch_large == epoch_small, "HIP VMM growth must NOT increment mapping_epoch");
        require(arena.mapped_bytes() >= kLargeBytes, "HIP VMM mapped_bytes must be >= 128 MiB");
        base_preserved = true;

        // Touch newly mapped tail region
        {
            ArenaScope sc(arena);
            constexpr size_t kTailN = 16ULL * 1024 * 1024;
            float* d_tail = arena.alloc<float>(kTailN);
            HIP_CHECK(hipMemsetAsync(d_tail, 0, kTailN * sizeof(float), stream));
            saxpy_scale_kernel<<<(kTailN + 255) / 256, 256, 0, stream>>>(d_tail, d_tail, 1.0f, 3.5f, kTailN);
            float last_val = 0.0f;
            HIP_CHECK(hipMemcpyAsync(&last_val, d_tail + (kTailN - 1), sizeof(float), hipMemcpyDeviceToHost, stream));
            HIP_CHECK(hipStreamSynchronize(stream));
            require(std::fabs(last_val - 3.5f) < 1e-6f, "Tail physical page write/read failed");
            trace("tail kernel ok");
        }
    }

    // 3. Replay HIP Graph (without re-capture after VMM growth if VMM active)
    for (size_t i = 0; i < kN; ++i) h_in[i] = static_cast<float>((i * 7) % 1024) * 0.5f;
    HIP_CHECK(hipMemcpyAsync(d_in, h_in.data(), kN * sizeof(float), hipMemcpyHostToDevice, stream));
    hipGraphExec_t hit = pool.get(key_a);
    require(hit == exec_a, "LruGraphPool must hit key_a");
    HIP_CHECK(hipGraphLaunch(hit, stream));
    HIP_CHECK(hipMemcpyAsync(h_out.data(), d_out, kN * sizeof(float), hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    trace("graph replay ok");

    for (size_t i = 0; i < kN; ++i) {
        float ref = h_in[i] * 2.5f + 1.25f;
        float err = std::fabs(h_out[i] - ref);
        if (err > max_err) max_err = err;
    }
    require(max_err == 0.0f, "Replayed HIP Graph output must match bit-for-bit (0.0)");

    // 4. Verify LRU GraphPool eviction with capacity=2
    GraphKey key_b{kN, 2, 0, reinterpret_cast<uintptr_t>(arena.base()), arena.mapping_epoch(), 0};
    GraphKey key_c{kN, 3, 0, reinterpret_cast<uintptr_t>(arena.base()), arena.mapping_epoch(), 0};
    auto capture_scale = [&](float alpha, float beta, const GraphKey& k) {
        hipGraph_t g = nullptr;
        hipGraphExec_t ex = nullptr;
        StreamCaptureGuard cap(stream);
        saxpy_scale_kernel<<<(kN + 255) / 256, 256, 0, stream>>>(d_in, d_out, alpha, beta, kN);
        cap.end(&g);
        HIP_CHECK(hipGraphInstantiate(&ex, g, nullptr, nullptr, 0));
        pool.put(k, g, ex);
    };
    capture_scale(3.0f, 0.5f, key_b);
    require(pool.get(key_a) != nullptr, "key_a should still be cached");
    capture_scale(4.0f, -1.0f, key_c);
    require(pool.get(key_b) == nullptr, "key_b should have been LRU-evicted");
    require(pool.get(key_a) != nullptr, "key_a should remain after key_c insertion");
    require(pool.get(key_c) != nullptr, "key_c should be cached");
    auto pstats = pool.stats();
    require(pstats.evictions == 1 && pstats.entries == 2, "Unexpected GraphPool eviction stats");

    // 5. Grow (if fallback) and verify trim_physical(0) reclaims memory
    arena.reset();
    if (!vmm_on) {
        arena.reserve(kLargeBytes);
    }
    size_t free_after_grow = 0;
    HIP_CHECK(hipMemGetInfo(&free_after_grow, &total_mem));

    size_t reclaimed_partial = arena.trim_physical(kSmallBytes);
    size_t reclaimed_rest = arena.trim_physical(0);
    require(arena.mapped_bytes() == 0, "trim_physical(0) must release all mapped memory");
    size_t free_after_trim = 0;
    HIP_CHECK(hipMemGetInfo(&free_after_trim, &total_mem));
    size_t vram_recovered = (free_after_trim > free_after_grow) ? (free_after_trim - free_after_grow) : 0;

    // 6. Re-grow after full trim and verify clean operation
    pool.clear();
    arena.reserve(8ULL << 20);
    if (vmm_on) {
        require(arena.base() == base_small, "VA base should remain stable after trim(0) + re-grow");
    }
    float* d_check = arena.alloc<float>(1024);
    HIP_CHECK(hipMemsetAsync(d_check, 0, 1024 * sizeof(float), stream));
    saxpy_scale_kernel<<<4, 256, 0, stream>>>(d_check, d_check, 1.0f, 7.0f, 1024);
    float check_val = 0.0f;
    HIP_CHECK(hipMemcpyAsync(&check_val, d_check + 512, sizeof(float), hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    require(std::fabs(check_val - 7.0f) < 1e-6f, "Post-trim re-grow kernel check failed");

    const auto& arch = rocm_arch_info();
    auto vstats = arena.stats();
    printf("{\"ok\": true, \"arch\": \"%s\", \"warp_size\": %d, \"vmm_active\": %s, "
           "\"granularity_mb\": %.2f, \"va_reserved_mb\": %.2f, "
           "\"base_preserved\": %s, \"graph_replay_max_err\": %.3e, "
           "\"reclaimed_mb\": %.2f, \"driver_vram_recovered_mb\": %.2f, "
           "\"graph_pool_hits\": %llu, \"graph_pool_misses\": %llu, \"graph_pool_evictions\": %llu, "
           "\"grow_events\": %llu, \"trim_events\": %llu}\n",
           arch.gcn_arch_name.c_str(),
           arch.warp_size,
           vstats.vmm_active ? "true" : "false",
           vstats.granularity_bytes / (1024.0 * 1024.0),
           vstats.va_reserved_bytes / (1024.0 * 1024.0),
           base_preserved ? "true" : "false",
           max_err,
           (reclaimed_partial + reclaimed_rest) / (1024.0 * 1024.0),
           vram_recovered / (1024.0 * 1024.0),
           static_cast<unsigned long long>(pstats.hits),
           static_cast<unsigned long long>(pstats.misses),
           static_cast<unsigned long long>(pstats.evictions),
           static_cast<unsigned long long>(vstats.grow_events),
           static_cast<unsigned long long>(vstats.trim_events));

    pool.clear();
    arena.release();
    HIP_CHECK(hipStreamDestroy(stream));
    return 0;
}
