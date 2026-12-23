#pragma once

#include "hip_compat.hpp"

#include <cstdint>
#include <list>
#include <unordered_map>

namespace vprot {

struct GraphKey {
    uint64_t k0 = 0;
    uint64_t k1 = 0;
    uint64_t k2 = 0;
    uint64_t k3 = 0;
    uint64_t k4 = 0;
    uint64_t k5 = 0;

    bool operator==(const GraphKey& o) const {
        return k0 == o.k0 && k1 == o.k1 && k2 == o.k2 &&
               k3 == o.k3 && k4 == o.k4 && k5 == o.k5;
    }
};

struct GraphKeyHash {
    size_t operator()(const GraphKey& k) const noexcept {
        auto mix = [](uint64_t h, uint64_t v) -> uint64_t {
            v ^= v >> 33;
            v *= 0xff51afd7ed558ccdULL;
            v ^= v >> 33;
            v *= 0xc4ceb9fe1a85ec53ULL;
            v ^= v >> 33;
            return h ^ (v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
        };
        uint64_t h = 0x123456789abcdef0ULL;
        h = mix(h, k.k0);
        h = mix(h, k.k1);
        h = mix(h, k.k2);
        h = mix(h, k.k3);
        h = mix(h, k.k4);
        h = mix(h, k.k5);
        return static_cast<size_t>(h);
    }
};

struct GraphPoolStats {
    size_t entries = 0;
    size_t capacity = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
};

// LRU cache of instantiated HIP Graphs keyed by bucket shape & arena mapping epoch.
class LruGraphPool {
public:
    explicit LruGraphPool(size_t max_entries = 16) : max_entries_(max_entries) {}
    ~LruGraphPool() { clear(); }

    LruGraphPool(const LruGraphPool&) = delete;
    LruGraphPool& operator=(const LruGraphPool&) = delete;

    hipGraphExec_t get(const GraphKey& key) {
        auto it = index_.find(key);
        if (it == index_.end()) {
            ++misses_;
            return nullptr;
        }
        lru_.splice(lru_.begin(), lru_, it->second);
        ++hits_;
        return it->second->exec;
    }

    void put(const GraphKey& key, hipGraph_t graph, hipGraphExec_t exec) {
        if (graph) (void)hipGraphDestroy(graph);
        if (max_entries_ == 0) {
            if (exec) (void)hipGraphExecDestroy(exec);
            return;
        }
        auto it = index_.find(key);
        if (it != index_.end()) {
            if (it->second->exec != exec && it->second->exec) {
                (void)hipGraphExecDestroy(it->second->exec);
            }
            it->second->exec = exec;
            lru_.splice(lru_.begin(), lru_, it->second);
            return;
        }
        while (lru_.size() >= max_entries_) {
            auto& victim = lru_.back();
            if (victim.exec) (void)hipGraphExecDestroy(victim.exec);
            index_.erase(victim.key);
            lru_.pop_back();
            ++evictions_;
        }
        lru_.push_front(Entry{key, exec});
        try {
            index_.emplace(key, lru_.begin());
        } catch (...) {
            if (lru_.front().exec) (void)hipGraphExecDestroy(lru_.front().exec);
            lru_.pop_front();
            throw;
        }
    }

    void clear() {
        for (auto& e : lru_) {
            if (e.exec) (void)hipGraphExecDestroy(e.exec);
        }
        lru_.clear();
        index_.clear();
    }

    void set_capacity(size_t max_entries) {
        max_entries_ = max_entries;
        while (lru_.size() > max_entries_) {
            auto& victim = lru_.back();
            if (victim.exec) (void)hipGraphExecDestroy(victim.exec);
            index_.erase(victim.key);
            lru_.pop_back();
            ++evictions_;
        }
    }

    size_t size() const { return lru_.size(); }
    size_t capacity() const { return max_entries_; }

    GraphPoolStats stats() const {
        return GraphPoolStats{lru_.size(), max_entries_, hits_, misses_, evictions_};
    }

private:
    struct Entry {
        GraphKey key;
        hipGraphExec_t exec = nullptr;
    };

    size_t max_entries_ = 16;
    std::list<Entry> lru_;
    std::unordered_map<GraphKey, std::list<Entry>::iterator, GraphKeyHash> index_;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t evictions_ = 0;
};

}  // namespace vprot
