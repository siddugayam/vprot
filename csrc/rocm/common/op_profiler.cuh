#pragma once

#include "hip_compat.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vprot {

// Opt-in GPU op profiler activated ONLY when VPROT_PROFILE_OPS=1.
class OpProfiler {
public:
    struct Stat {
        double total_ms = 0.0;
        int64_t calls = 0;
    };

    static OpProfiler& instance() {
        static OpProfiler inst;
        return inst;
    }

    static bool enabled() {
        static const bool on = []() {
            const char* env = std::getenv("VPROT_PROFILE_OPS");
            return env && env[0] == '1';
        }();
        return on;
    }

    void record(const char* name, double ms) {
        auto& s = stats_[name];
        s.total_ms += ms;
        s.calls += 1;
    }

    void reset() { stats_.clear(); }

    void print_summary(const char* header = "vProt ROCm Op Profile") const {
        if (stats_.empty()) return;
        std::vector<std::pair<std::string, Stat>> items(stats_.begin(), stats_.end());
        double grand = 0.0;
        for (const auto& kv : items) grand += kv.second.total_ms;
        std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
            return a.second.total_ms > b.second.total_ms;
        });
        fprintf(stderr, "\n=== %s (sum=%.2f ms) ===\n", header, grand);
        fprintf(stderr, "%-32s %10s %8s %10s %7s\n", "Op", "Total(ms)", "Calls", "Avg(ms)", "Share");
        for (const auto& kv : items) {
            double avg = (kv.second.calls > 0) ? (kv.second.total_ms / kv.second.calls) : 0.0;
            double pct = (grand > 0.0) ? (100.0 * kv.second.total_ms / grand) : 0.0;
            fprintf(stderr, "%-32s %10.3f %8lld %10.4f %6.2f%%\n",
                    kv.first.c_str(), kv.second.total_ms,
                    static_cast<long long>(kv.second.calls), avg, pct);
        }
        fprintf(stderr, "==========================================\n");
    }

private:
    OpProfiler() = default;
    ~OpProfiler() {
        if (enabled() && !stats_.empty()) {
            print_summary();
        }
    }
    std::unordered_map<std::string, Stat> stats_;
};

class ScopedOpTimer {
public:
    ScopedOpTimer(const char* name, hipStream_t stream) : name_(name), stream_(stream), active_(false) {
        if (!OpProfiler::enabled()) return;
        hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(stream_, &cap) == hipSuccess && cap != hipStreamCaptureStatusNone) {
            return;
        }
        if (hipEventCreate(&start_) == hipSuccess) {
            if (hipEventCreate(&stop_) == hipSuccess) {
                (void)hipEventRecord(start_, stream_);
                active_ = true;
            } else {
                (void)hipEventDestroy(start_);
            }
        }
    }

    ~ScopedOpTimer() {
        if (!active_) return;
        (void)hipEventRecord(stop_, stream_);
        (void)hipEventSynchronize(stop_);
        float ms = 0.0f;
        (void)hipEventElapsedTime(&ms, start_, stop_);
        OpProfiler::instance().record(name_, static_cast<double>(ms));
        (void)hipEventDestroy(start_);
        (void)hipEventDestroy(stop_);
    }

private:
    const char* name_;
    hipStream_t stream_;
    hipEvent_t start_{};
    hipEvent_t stop_{};
    bool active_;
};

}  // namespace vprot

#define CUDESIGN_PROF_CONCAT_INNER(a, b) a##b
#define CUDESIGN_PROF_CONCAT(a, b) CUDESIGN_PROF_CONCAT_INNER(a, b)
#define VPROT_PROF_SCOPE(name, stream) \
    ::vprot::ScopedOpTimer CUDESIGN_PROF_CONCAT(_cd_prof_, __LINE__)(name, stream)
