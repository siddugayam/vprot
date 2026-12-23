#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace vprot {
namespace metal {

enum class PrecisionMode {
    Fast = 0,   // Default: FP16 MPSMatrixMultiplication + FP32 norms/accumulators
    Exact = 1,  // Opt-in: Strict IEEE FP32 oracle parity
};

// Matches csrc/common/vmm_arena.cuh VmmStats interface for serve_ipc reporting.
struct MetalMemStats {
    bool vmm_active = false;
    size_t virtual_reserved_bytes = 0;
    size_t physical_mapped_bytes = 0;
    size_t high_water_bytes = 0;
    size_t used_bytes = 0;
};

// Opaque handle to a shared MTLBuffer (MTLResourceStorageModeShared).
// Pure C++17 header: no Objective-C types exposed.
struct MetalBuffer {
    void* mtl_buf = nullptr;   // Retained id<MTLBuffer> (bridged)
    void* cpu_ptr = nullptr;   // [mtl_buf contents]
    size_t bytes = 0;

    MetalBuffer() = default;
    ~MetalBuffer();
    MetalBuffer(const MetalBuffer&) = delete;
    MetalBuffer& operator=(const MetalBuffer&) = delete;
    MetalBuffer(MetalBuffer&& other) noexcept;
    MetalBuffer& operator=(MetalBuffer&& other) noexcept;

    void allocate(size_t nbytes);
    void release();
    bool valid() const { return mtl_buf != nullptr; }

    template <typename T>
    T* data() { return reinterpret_cast<T*>(cpu_ptr); }
    template <typename T>
    const T* data() const { return reinterpret_cast<const T*>(cpu_ptr); }
};

// Lightweight view into a MetalBuffer at a 256-byte-aligned byte offset.
struct MetalSlice {
    void* mtl_buf = nullptr;
    void* cpu_ptr = nullptr;
    size_t offset = 0;
    size_t bytes = 0;

    bool valid() const { return mtl_buf != nullptr; }

    MetalSlice subslice(size_t byte_off, size_t nbytes) const {
        return MetalSlice{
            mtl_buf,
            cpu_ptr ? reinterpret_cast<uint8_t*>(cpu_ptr) + byte_off : nullptr,
            offset + byte_off,
            nbytes,
        };
    }

    template <typename T>
    T* ptr() const { return reinterpret_cast<T*>(cpu_ptr); }
};

// Bump-pointer scratch arena backed by a single MTLResourceStorageModeShared buffer.
// Supports ArenaScope RAII reclamation and trim_physical() for --serve IPC.
class MetalArena {
public:
    static constexpr size_t kAlign = 256;

    MetalArena() = default;
    ~MetalArena() { release(); }

    MetalArena(const MetalArena&) = delete;
    MetalArena& operator=(const MetalArena&) = delete;

    void reserve(size_t min_bytes);
    void reset() { used_ = 0; }
    size_t used() const { return used_; }
    void set_used(size_t u) { used_ = u; }

    MetalSlice alloc_bytes(size_t nbytes);

    template <typename T>
    MetalSlice alloc(size_t count) {
        size_t nbytes = (count == 0 ? 1 : count) * sizeof(T);
        return alloc_bytes(nbytes);
    }

    size_t trim_physical(size_t keep_bytes = 0);
    void release();
    MetalMemStats stats() const;

private:
    MetalBuffer buf_;
    size_t used_ = 0;
    size_t high_water_ = 0;
};

struct MetalArenaScope {
    MetalArena& arena;
    size_t saved;
    explicit MetalArenaScope(MetalArena& a) : arena(a), saved(a.used()) {}
    ~MetalArenaScope() { arena.set_used(saved); }
    MetalArenaScope(const MetalArenaScope&) = delete;
    MetalArenaScope& operator=(const MetalArenaScope&) = delete;
};

// Exact CUDW v1 binary weight loader directly into a single MTLResourceStorageModeShared slab.
// Optional FP16 shadow slab accelerates --fast MPSMatrixMultiplication.
struct MetalTensorView {
    std::string name;
    std::vector<int64_t> shape;
    uint32_t dtype = 0;  // 0=f32, 1=bf16, 2=f16, 3=i32, 4=i64
    uint64_t offset = 0;
    uint64_t nbytes = 0;
    MetalSlice slice;
    MetalSlice slice_f16;

    int64_t numel() const {
        int64_t n = 1;
        for (auto s : shape) n *= s;
        return n;
    }
};

class MetalWeightSlab {
public:
    MetalWeightSlab() = default;
    ~MetalWeightSlab() { release(); }

    MetalWeightSlab(const MetalWeightSlab&) = delete;
    MetalWeightSlab& operator=(const MetalWeightSlab&) = delete;

    void load(const std::string& path);
    void build_f16_shadow();
    void release();

    const MetalTensorView& get(const std::string& name) const;
    bool has(const std::string& name) const;

    MetalSlice f32(const std::string& name) const { return get(name).slice; }
    MetalSlice f16(const std::string& name) const;
    bool has_f16() const { return f16_buf_.valid(); }

    uint64_t total_bytes() const { return slab_bytes_ + f16_bytes_; }
    size_t num_tensors() const { return tensors_.size(); }

private:
    MetalBuffer slab_buf_;
    MetalBuffer f16_buf_;
    uint64_t slab_bytes_ = 0;
    uint64_t f16_bytes_ = 0;
    std::unordered_map<std::string, MetalTensorView> tensors_;
};

// Metal device, command queue, shader library, pipeline cache, and MPS GEMM dispatcher.
// Supports batching an entire forward/autoregressive loop into one MTLCommandBuffer.
class MetalContext {
public:
    MetalContext();
    ~MetalContext();

    MetalContext(const MetalContext&) = delete;
    MetalContext& operator=(const MetalContext&) = delete;

    // Compile and register a Metal shader source string (exact=true disables fast-math).
    void register_source(const std::string& tag, const char* msl_source, bool exact_math);

    // Begin/end a batched command buffer. Multiple kernels and MPS GEMMs share one command buffer.
    void begin_batch();
    void commit_and_wait();
    bool in_batch() const;

    // Buffer fill/copy in stream order inside the active command buffer (or immediate if not batched).
    void fill_zero(const MetalSlice& dst, size_t nbytes);
    void copy(const MetalSlice& dst, const MetalSlice& src, size_t nbytes);

    // Dispatch a compute kernel with buffer bindings + optional constant bytes + threadgroup memory.
    struct Binding {
        MetalSlice slice;
        uint32_t index;
    };

    void dispatch_1d(const std::string& kernel_name,
                     size_t total_threads,
                     uint32_t tg_size,
                     const std::vector<Binding>& buffers,
                     const void* params = nullptr,
                     size_t params_bytes = 0,
                     uint32_t params_index = 0,
                     size_t threadgroup_mem_bytes = 0);

    void dispatch_grid(const std::string& kernel_name,
                       uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                       uint32_t tg_x, uint32_t tg_y, uint32_t tg_z,
                       const std::vector<Binding>& buffers,
                       const void* params = nullptr,
                       size_t params_bytes = 0,
                       uint32_t params_index = 0,
                       size_t threadgroup_mem_bytes = 0);

    // Row-major GEMM: C[M, N] = alpha * A[M, K] @ B[N, K]^T + beta * C[M, N]
    // (PyTorch nn.Linear weight layout: B is [N, K] row-major).
    // If use_f16 is true, A and B are FP16 and C is FP32 (mixed-precision accumulation).
    void gemm_nt(int M, int N, int K,
                 const MetalSlice& A, const MetalSlice& B, const MetalSlice& C,
                 float alpha = 1.0f, float beta = 0.0f, bool use_f16 = false);

    // Strided batched row-major GEMM:
    //   C[b, M, N] = alpha * op(A[b]) @ op(B[b]) + beta * C[b, M, N] for b in [0, batch)
    //   A stored as [batch, transA ? K : M, transA ? M : K], strideA_elems between matrices.
    //   B stored as [batch, transB ? N : K, transB ? K : N], strideB_elems between matrices.
    //   C stored as [batch, M, N] (FP32), strideC_elems between matrices.
    void gemm_batched(int batch, bool transA, bool transB, int M, int N, int K,
                      const MetalSlice& A, size_t strideA_elems,
                      const MetalSlice& B, size_t strideB_elems,
                      const MetalSlice& C, size_t strideC_elems,
                      float alpha = 1.0f, float beta = 0.0f, bool use_f16 = false);

    // Convenience: cast FP32 slice [n] -> FP16 slice [n] on GPU.
    void cast_f32_to_f16(const MetalSlice& src_f32, const MetalSlice& dst_f16, size_t n);

    // Convenience: row-major Linear with optional bias and activation (0=none, 1=ReLU, 2=GELU).
    // In Fast mode with B_f16 valid and scratch_a_f16 provided, casts A->FP16 and runs FP16->FP32 MPS GEMM.
    void linear(int M, int N, int K,
                const MetalSlice& A,
                const MetalSlice& W_f32,
                const MetalSlice* W_f16,
                const MetalSlice* bias,
                const MetalSlice& Y,
                PrecisionMode mode,
                MetalArena* f16_scratch = nullptr,
                int act = 0,
                float beta = 0.0f);

    std::string device_name() const;
    size_t max_buffer_length() const;
    size_t recommended_working_set_bytes() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

// Shared POD parameter structs matching canonical kernels in csrc/metal/common/common_ops.metal.
struct CommonRmsNormParams {
    uint32_t rows;
    uint32_t cols;
    float eps;
    int32_t has_weight;
};

struct CommonSwiGluSplitParams {
    uint64_t rows;
    uint32_t F;
    int32_t gate_first;  // 1: silu(first)*second; 0: silu(second)*first
};

struct CommonSwiGluPairParams {
    uint64_t total;
};

}  // namespace metal
}  // namespace vprot
