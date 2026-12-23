#pragma once

#include "hip_compat.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace vprot {

struct VmmStats {
    bool vmm_active = false;
    size_t granularity_bytes = 0;
    size_t va_reserved_bytes = 0;
    size_t physical_mapped_bytes = 0;
    size_t current_used_bytes = 0;
    size_t peak_used_bytes = 0;
    size_t num_chunks = 0;
    uint64_t grow_events = 0;
    uint64_t trim_events = 0;
    uint64_t mapping_epoch = 0;
};

struct ScopedHipDevice {
    int prev_dev = -1;
    bool switched = false;
    explicit ScopedHipDevice(int target_dev) {
        if (target_dev < 0) return;
        int cur = -1;
        if (hipGetDevice(&cur) == hipSuccess && cur != target_dev) {
            if (hipSetDevice(target_dev) == hipSuccess) {
                prev_dev = cur;
                switched = true;
            }
        }
    }
    ~ScopedHipDevice() {
        if (switched && prev_dev >= 0) {
            (void)hipSetDevice(prev_dev);
        }
    }
    ScopedHipDevice(const ScopedHipDevice&) = delete;
    ScopedHipDevice& operator=(const ScopedHipDevice&) = delete;
};

using ScopedCudaDevice = ScopedHipDevice;

// HIP VMM-backed contiguous virtual-address scratch arena with automatic hipMalloc fallback.
// Exposes identical API/semantics to csrc/cuda/common/vmm_arena.cuh (VmmArena / DeviceArena).
class VmmArena {
public:
    static constexpr size_t kDefaultVaReserveBytes = 8ULL << 30;   // 8 GiB VA space (0 physical)
    static constexpr size_t kDefaultChunkStepBytes = 16ULL << 20;  // 16 MiB trim granularity

    explicit VmmArena(size_t va_reserve_bytes = 0) : requested_va_bytes_(va_reserve_bytes) {}
    ~VmmArena() { release(); }

    VmmArena(const VmmArena&) = delete;
    VmmArena& operator=(const VmmArena&) = delete;

    void reserve(size_t bytes) {
        if (bytes == 0) return;
        if (!initialized_) {
            init_device_and_va(bytes);
        }

        if (vmm_active_) {
            if (bytes <= mapped_bytes_) return;
            if (bytes > va_reserved_bytes_) {
                if (mapped_bytes_ == 0) {
                    release();
                    size_t doubled = (bytes > std::numeric_limits<size_t>::max() / 2)
                                         ? bytes
                                         : (bytes * 2);
                    requested_va_bytes_ = std::max(doubled, kDefaultVaReserveBytes);
                    init_device_and_va(bytes);
                } else {
                    if (offset_ > 0) {
                        throw std::runtime_error(
                            "HipArena: cannot fall back from VMM to hipMalloc while live allocations exist");
                    }
                    fallback_from_vmm(bytes);
                    return;
                }
            }
            if (vmm_active_) {
                grow_vmm_to(bytes);
                return;
            }
        }

        // Fallback hipMalloc path
        if (bytes <= mapped_bytes_) return;
        if (offset_ > 0) {
            throw std::runtime_error(
                "HipArena fallback: cannot reallocate hipMalloc buffer while live allocations exist");
        }
        ScopedHipDevice dev_guard(device_id_);
        if (base_) {
            hipError_t serr = hipDeviceSynchronize();
            if (serr != hipSuccess) {
                throw std::runtime_error(std::string("HipArena sync failed: ") + hipGetErrorString(serr));
            }
            (void)hipFree(base_);
            base_ = nullptr;
            mapped_bytes_ = 0;
        }
        hipError_t err = hipMalloc(&base_, bytes);
        if (err != hipSuccess) {
            throw std::runtime_error("HipArena fallback hipMalloc(" + std::to_string(bytes) +
                                     ") failed: " + hipGetErrorString(err));
        }
        mapped_bytes_ = bytes;
        offset_ = 0;
        ++grow_events_;
        ++mapping_epoch_;
    }

    void reset() { offset_ = 0; }

    void set_used(size_t pos) {
        if (pos > mapped_bytes_) {
            throw std::out_of_range("VmmArena::set_used exceeds mapped_bytes");
        }
        offset_ = pos;
        if (offset_ > peak_used_) peak_used_ = offset_;
    }

    template <typename T>
    T* alloc(size_t count) {
        if (count > std::numeric_limits<size_t>::max() / sizeof(T)) {
            throw std::overflow_error("VmmArena::alloc byte size overflow");
        }
        size_t bytes = count * sizeof(T);
        if (offset_ > std::numeric_limits<size_t>::max() - 255) {
            throw std::overflow_error("VmmArena::alloc alignment overflow");
        }
        size_t aligned = (offset_ + 255) & ~size_t(255);
        if (bytes > std::numeric_limits<size_t>::max() - aligned) {
            throw std::overflow_error("VmmArena::alloc offset+bytes overflow");
        }
        size_t need = aligned + bytes;
        if (need > mapped_bytes_) {
            if (vmm_active_ && need <= va_reserved_bytes_) {
                hipStreamCaptureStatus cap_status = hipStreamCaptureStatusNone;
                if (hipStreamIsCapturing(hipStreamLegacy, &cap_status) == hipSuccess &&
                    cap_status != hipStreamCaptureStatusNone) {
                    throw std::runtime_error(
                        "VmmArena::alloc attempted to grow during active HIP Graph capture; pre-reserve enough scratch");
                }
                grow_vmm_to(need);
            } else {
                throw std::runtime_error(
                    "DeviceArena overflow: need " + std::to_string(need) +
                    " bytes, mapped " + std::to_string(mapped_bytes_) + " bytes");
            }
        }
        T* ptr = reinterpret_cast<T*>(static_cast<uint8_t*>(base_) + aligned);
        offset_ = need;
        if (offset_ > peak_used_) peak_used_ = offset_;
        return ptr;
    }

    size_t trim_physical(size_t keep_bytes = 0) {
        if (!initialized_) return 0;
        size_t keep_floor = std::max(keep_bytes, offset_);
        ScopedHipDevice dev_guard(device_id_);

        if (vmm_active_) {
            size_t target = keep_floor == 0 ? 0 : align_up(keep_floor, granularity_);
            if (target >= mapped_bytes_) return 0;

            size_t new_count = chunks_.size();
            while (new_count > 0 && chunks_[new_count - 1].offset >= target) {
                --new_count;
            }
            if (new_count == chunks_.size()) return 0;

            hipError_t serr = hipDeviceSynchronize();
            if (serr != hipSuccess) {
                throw std::runtime_error(std::string("VmmArena::trim_physical sync failed: ") +
                                         hipGetErrorString(serr));
            }
            size_t reclaimed = 0;
            size_t actual_count = chunks_.size();
            for (size_t i = chunks_.size(); i > new_count; --i) {
                const auto& ch = chunks_[i - 1];
                void* chunk_ptr = static_cast<uint8_t*>(va_base_) + ch.offset;
                hipError_t ur = hipMemUnmap(chunk_ptr, ch.size);
                if (ur != hipSuccess) {
                    fprintf(stderr, "VmmArena::trim_physical hipMemUnmap failed (%s)\n",
                            hipGetErrorString(ur));
                    break;
                }
                hipError_t rr = hipMemRelease(ch.handle);
                if (rr != hipSuccess) {
                    fprintf(stderr, "VmmArena::trim_physical hipMemRelease failed (%s)\n",
                            hipGetErrorString(rr));
                }
                reclaimed += ch.size;
                actual_count = i - 1;
            }
            if (actual_count != chunks_.size()) {
                chunks_.resize(actual_count);
                mapped_bytes_ = chunks_.empty() ? 0 : (chunks_.back().offset + chunks_.back().size);
                ++trim_events_;
                ++mapping_epoch_;
            }
            return reclaimed;
        }

        if (keep_floor == 0 && base_) {
            hipError_t serr = hipDeviceSynchronize();
            if (serr != hipSuccess) {
                throw std::runtime_error(std::string("VmmArena::trim_physical sync failed: ") +
                                         hipGetErrorString(serr));
            }
            size_t reclaimed = mapped_bytes_;
            (void)hipFree(base_);
            base_ = nullptr;
            mapped_bytes_ = 0;
            offset_ = 0;
            ++trim_events_;
            ++mapping_epoch_;
            return reclaimed;
        }
        return 0;
    }

    size_t used() const { return offset_; }
    size_t capacity() const { return mapped_bytes_; }
    size_t mapped_bytes() const { return mapped_bytes_; }
    size_t va_reserved_bytes() const { return va_reserved_bytes_; }
    size_t peak_used_bytes() const { return peak_used_; }
    size_t granularity() const { return granularity_; }
    size_t num_chunks() const { return chunks_.size(); }
    bool vmm_active() const { return vmm_active_; }
    uint64_t mapping_epoch() const { return mapping_epoch_; }
    const void* base() const { return base_; }

    VmmStats stats() const {
        VmmStats s;
        s.vmm_active = vmm_active_;
        s.granularity_bytes = granularity_;
        s.va_reserved_bytes = va_reserved_bytes_;
        s.physical_mapped_bytes = mapped_bytes_;
        s.current_used_bytes = offset_;
        s.peak_used_bytes = peak_used_;
        s.num_chunks = chunks_.size();
        s.grow_events = grow_events_;
        s.trim_events = trim_events_;
        s.mapping_epoch = mapping_epoch_;
        return s;
    }

    void release() {
        if (!initialized_) return;
        ScopedHipDevice dev_guard(device_id_);
        if (vmm_active_) {
            if (!chunks_.empty()) {
                (void)hipDeviceSynchronize();
                for (auto it = chunks_.rbegin(); it != chunks_.rend(); ++it) {
                    void* chunk_ptr = static_cast<uint8_t*>(va_base_) + it->offset;
                    (void)hipMemUnmap(chunk_ptr, it->size);
                    (void)hipMemRelease(it->handle);
                }
                chunks_.clear();
            }
            if (va_base_ != nullptr && va_reserved_bytes_ > 0) {
                (void)hipMemAddressFree(va_base_, va_reserved_bytes_);
                va_base_ = nullptr;
            }
        } else if (base_) {
            (void)hipDeviceSynchronize();
            (void)hipFree(base_);
        }
        base_ = nullptr;
        va_reserved_bytes_ = 0;
        mapped_bytes_ = 0;
        offset_ = 0;
        vmm_active_ = false;
        initialized_ = false;
        ++mapping_epoch_;
    }

private:
    struct VmmChunk {
        hipMemGenericAllocationHandle_t handle = nullptr;
        size_t offset = 0;
        size_t size = 0;
    };

    static size_t align_up(size_t val, size_t gran) {
        if (gran <= 1) return val;
        if (val > std::numeric_limits<size_t>::max() - (gran - 1)) {
            throw std::overflow_error("VmmArena::align_up overflow");
        }
        return ((val + gran - 1) / gran) * gran;
    }

    static bool vmm_enabled_by_env() {
        // ROCm 7.14 HIP VMM (hipMemAddressReserve/hipMemCreate) can stall on gfx908 (MI100);
        // default to the clean hipMalloc arena (supports trim_physical(0) & HIP Graph replay)
        // and allow explicit opt-in via VPROT_ENABLE_HIP_VMM=1 on gfx90a/gfx942.
        const char* en = std::getenv("VPROT_ENABLE_HIP_VMM");
        if (en && (en[0] == '1' || en[0] == 't' || en[0] == 'T')) {
            const char* d1 = std::getenv("VPROT_DISABLE_VMM");
            if (d1 && (d1[0] == '1' || d1[0] == 't' || d1[0] == 'T')) return false;
            const char* d2 = std::getenv("CUDESIGN_DISABLE_VMM");
            if (d2 && (d2[0] == '1' || d2[0] == 't' || d2[0] == 'T')) return false;
            return true;
        }
        return false;
    }

    void init_device_and_va(size_t min_bytes) {
        initialized_ = true;
        vmm_active_ = false;
        granularity_ = 0;
        va_base_ = nullptr;
        va_reserved_bytes_ = 0;
        mapped_bytes_ = 0;

        if (hipFree(nullptr) != hipSuccess) return;
        int dev_id = 0;
        if (hipGetDevice(&dev_id) != hipSuccess) return;
        device_id_ = dev_id;

        if (!vmm_enabled_by_env()) return;

        int vmm_supported = 0;
        if (hipDeviceGetAttribute(&vmm_supported,
                                  hipDeviceAttributeVirtualMemoryManagementSupported,
                                  dev_id) != hipSuccess ||
            !vmm_supported) {
            return;
        }

        hipMemAllocationProp prop{};
        prop.type = hipMemAllocationTypePinned;
        prop.location.type = hipMemLocationTypeDevice;
        prop.location.id = dev_id;

        size_t gran = 0;
        if (hipMemGetAllocationGranularity(&gran, &prop, hipMemAllocationGranularityMinimum) !=
                hipSuccess ||
            gran == 0) {
            return;
        }
        granularity_ = gran;

        size_t min_aligned = align_up(min_bytes, granularity_);
        size_t va_req = requested_va_bytes_;
        if (va_req == 0) {
            va_req = kDefaultVaReserveBytes;
            const char* env_gb = std::getenv("VPROT_VMM_VA_GB");
            if (!env_gb) env_gb = std::getenv("CUDESIGN_VMM_VA_GB");
            if (env_gb) {
                char* endp = nullptr;
                long gb = std::strtol(env_gb, &endp, 10);
                if (endp != env_gb && *endp == '\0' && gb >= 1 && gb <= 256) {
                    va_req = static_cast<size_t>(gb) << 30;
                }
            }
        }
        va_req = std::max(align_up(va_req, granularity_), min_aligned);

        void* ptr = nullptr;
        hipError_t res = hipErrorOutOfMemory;
        while (true) {
            res = hipMemAddressReserve(&ptr, va_req, granularity_, nullptr, 0);
            if (res == hipSuccess) break;
            if (va_req <= min_aligned) break;
            size_t next_va = align_up(va_req / 2, granularity_);
            if (next_va < min_aligned) next_va = min_aligned;
            if (next_va >= va_req) break;
            va_req = next_va;
        }
        if (res != hipSuccess || ptr == nullptr) {
            return;
        }

        va_base_ = ptr;
        va_reserved_bytes_ = va_req;
        base_ = va_base_;
        vmm_active_ = true;
    }

    void grow_vmm_to(size_t bytes) {
        size_t target = align_up(bytes, granularity_);
        if (target <= mapped_bytes_) return;
        if (target > va_reserved_bytes_) {
            throw std::runtime_error(
                "VmmArena::grow_vmm_to target (" + std::to_string(target) +
                ") exceeds va_reserved_bytes (" + std::to_string(va_reserved_bytes_) + ")");
        }

        ScopedHipDevice dev_guard(device_id_);
        hipMemAllocationProp prop{};
        prop.type = hipMemAllocationTypePinned;
        prop.location.type = hipMemLocationTypeDevice;
        prop.location.id = device_id_;

        hipMemAccessDesc access{};
        access.location.type = hipMemLocationTypeDevice;
        access.location.id = device_id_;
        access.flags = hipMemAccessFlagsProtReadWrite;

        size_t chunk_step = align_up(std::max(granularity_, kDefaultChunkStepBytes), granularity_);
        size_t delta = target - mapped_bytes_;
        size_t expected_chunks = (delta + chunk_step - 1) / chunk_step;
        chunks_.reserve(chunks_.size() + expected_chunks);

        size_t start_chunks = chunks_.size();
        size_t cur = mapped_bytes_;

        while (cur < target) {
            size_t rem = target - cur;
            size_t sz = (rem > chunk_step) ? chunk_step : rem;
            sz = align_up(sz, granularity_);
            if (cur + sz > va_reserved_bytes_) {
                sz = va_reserved_bytes_ - cur;
            }
            if (sz == 0) {
                unwind_chunks(start_chunks);
                throw std::runtime_error("VmmArena::grow_vmm_to stalled with zero chunk size");
            }

            hipMemGenericAllocationHandle_t handle = nullptr;
            hipError_t r = hipMemCreate(&handle, sz, &prop, 0);
            if (r != hipSuccess) {
                unwind_chunks(start_chunks);
                throw std::runtime_error("VmmArena: hipMemCreate(" + std::to_string(sz) +
                                         ") failed: " + hipGetErrorString(r));
            }
            void* chunk_ptr = static_cast<uint8_t*>(va_base_) + cur;
            r = hipMemMap(chunk_ptr, sz, 0, handle, 0);
            if (r != hipSuccess) {
                (void)hipMemRelease(handle);
                unwind_chunks(start_chunks);
                throw std::runtime_error(std::string("VmmArena: hipMemMap failed: ") +
                                         hipGetErrorString(r));
            }
            r = hipMemSetAccess(chunk_ptr, sz, &access, 1);
            if (r != hipSuccess) {
                (void)hipMemUnmap(chunk_ptr, sz);
                (void)hipMemRelease(handle);
                unwind_chunks(start_chunks);
                throw std::runtime_error(std::string("VmmArena: hipMemSetAccess failed: ") +
                                         hipGetErrorString(r));
            }
            chunks_.push_back(VmmChunk{handle, cur, sz});
            cur += sz;
        }
        mapped_bytes_ = cur;
        ++grow_events_;
    }

    void unwind_chunks(size_t keep_count) {
        for (size_t i = chunks_.size(); i > keep_count; --i) {
            const auto& ch = chunks_[i - 1];
            void* chunk_ptr = static_cast<uint8_t*>(va_base_) + ch.offset;
            (void)hipMemUnmap(chunk_ptr, ch.size);
            (void)hipMemRelease(ch.handle);
        }
        chunks_.resize(keep_count);
    }

    void fallback_from_vmm(size_t bytes) {
        int saved_dev = device_id_;
        release();
        initialized_ = true;
        vmm_active_ = false;
        device_id_ = saved_dev;
        ScopedHipDevice dev_guard(device_id_);
        hipError_t err = hipMalloc(&base_, bytes);
        if (err != hipSuccess) {
            throw std::runtime_error("VmmArena fallback hipMalloc(" + std::to_string(bytes) +
                                     ") failed: " + hipGetErrorString(err));
        }
        mapped_bytes_ = bytes;
        offset_ = 0;
        ++grow_events_;
        ++mapping_epoch_;
    }

    bool initialized_ = false;
    bool vmm_active_ = false;
    int device_id_ = -1;
    size_t requested_va_bytes_ = 0;
    size_t granularity_ = 0;
    void* va_base_ = nullptr;
    size_t va_reserved_bytes_ = 0;
    void* base_ = nullptr;
    size_t mapped_bytes_ = 0;
    size_t offset_ = 0;
    size_t peak_used_ = 0;
    uint64_t grow_events_ = 0;
    uint64_t trim_events_ = 0;
    uint64_t mapping_epoch_ = 0;
    std::vector<VmmChunk> chunks_;
};

using HipArena = VmmArena;
using DeviceArena = VmmArena;

}  // namespace vprot
