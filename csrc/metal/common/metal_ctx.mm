#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "cudw_reader.hpp"
#include "metal_ctx.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

// Embedded common_ops.metal source generated at build time.
namespace vprot {
namespace metal {
extern const char* COMMON_OPS_MSL;
}  // namespace metal
}  // namespace vprot

namespace vprot {
namespace metal {

namespace {

id<MTLDevice> shared_device() {
    static id<MTLDevice> dev = nil;
    static std::once_flag once;
    std::call_once(once, []() {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            throw std::runtime_error("No Metal GPU device available on this macOS host");
        }
    });
    return dev;
}

// IEEE-754 float32 -> float16 conversion (host-side for weight slab shadow)
inline uint16_t f32_to_f16_bits(float f) {
    __fp16 h = static_cast<__fp16>(f);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

struct MpsGemmKey {
    int batch, M, N, K;
    uint32_t alpha_bits;
    uint32_t beta_bits;
    bool transA, transB, use_f16;
    bool operator==(const MpsGemmKey& o) const {
        return batch == o.batch && M == o.M && N == o.N && K == o.K &&
               alpha_bits == o.alpha_bits && beta_bits == o.beta_bits &&
               transA == o.transA && transB == o.transB && use_f16 == o.use_f16;
    }
};

struct MpsGemmKeyHash {
    size_t operator()(const MpsGemmKey& k) const {
        size_t h = static_cast<size_t>(k.M) * 73856093u;
        h ^= static_cast<size_t>(k.N) * 19349663u;
        h ^= static_cast<size_t>(k.K) * 83492791u;
        h ^= static_cast<size_t>(k.batch) * 49979687u;
        h ^= static_cast<size_t>(k.alpha_bits) * 2654435761u;
        h ^= static_cast<size_t>(k.beta_bits) * 2246822519u;
        h ^= (k.transA ? 1u : 0u) | (k.transB ? 2u : 0u) | (k.use_f16 ? 4u : 0u);
        return h;
    }
};

}  // namespace

void query_metal_memory_bytes(size_t* free_bytes, size_t* total_bytes) {
    @autoreleasepool {
        id<MTLDevice> dev = shared_device();
        size_t total = static_cast<size_t>([dev recommendedMaxWorkingSetSize]);
        if (total == 0) {
            total = static_cast<size_t>([[NSProcessInfo processInfo] physicalMemory]);
        }
        size_t used = static_cast<size_t>([dev currentAllocatedSize]);
        if (total_bytes) *total_bytes = total;
        if (free_bytes) *free_bytes = (total > used) ? (total - used) : 0;
    }
}

}  // namespace metal

namespace serve {
void vprot_metal_query_memory_bytes(size_t* free_bytes, size_t* total_bytes) {
    vprot::metal::query_metal_memory_bytes(free_bytes, total_bytes);
}
}  // namespace serve

namespace metal {

// ---------------------------------------------------------------------------
// MetalBuffer
// ---------------------------------------------------------------------------

MetalBuffer::~MetalBuffer() { release(); }

MetalBuffer::MetalBuffer(MetalBuffer&& other) noexcept
    : mtl_buf(other.mtl_buf), cpu_ptr(other.cpu_ptr), bytes(other.bytes) {
    other.mtl_buf = nullptr;
    other.cpu_ptr = nullptr;
    other.bytes = 0;
}

MetalBuffer& MetalBuffer::operator=(MetalBuffer&& other) noexcept {
    if (this != &other) {
        release();
        mtl_buf = other.mtl_buf;
        cpu_ptr = other.cpu_ptr;
        bytes = other.bytes;
        other.mtl_buf = nullptr;
        other.cpu_ptr = nullptr;
        other.bytes = 0;
    }
    return *this;
}

void MetalBuffer::allocate(size_t nbytes) {
    release();
    if (nbytes == 0) nbytes = 256;
    @autoreleasepool {
        id<MTLDevice> dev = shared_device();
        id<MTLBuffer> b = [dev newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
        if (!b) {
            // Make the failure actionable: report the device limits so users on 8-16 GB Macs
            // know to shrink the batch (e.g. `vprot-mpnn bench --B 128` at L=233 asks for ~4.2 GiB).
            auto gib = [](size_t v) {
                char s[32];
                std::snprintf(s, sizeof(s), "%.2f GiB", static_cast<double>(v) / (1024.0 * 1024.0 * 1024.0));
                return std::string(s);
            };
            throw std::runtime_error(
                "Metal newBufferWithLength failed for " + std::to_string(nbytes) + " bytes (" + gib(nbytes) +
                "); device maxBufferLength = " + gib(static_cast<size_t>([dev maxBufferLength])) +
                ", recommendedMaxWorkingSetSize = " + gib(static_cast<size_t>([dev recommendedMaxWorkingSetSize])) +
                ", currently allocated = " + gib(static_cast<size_t>([dev currentAllocatedSize])) +
                ". Reduce the batch size (--B) or sequence length.");
        }
        cpu_ptr = [b contents];
        bytes = nbytes;
        mtl_buf = (__bridge_retained void*)b;
    }
}

void MetalBuffer::release() {
    if (mtl_buf) {
        @autoreleasepool {
            id<MTLBuffer> b = (__bridge_transfer id<MTLBuffer>)mtl_buf;
            (void)b;
        }
        mtl_buf = nullptr;
        cpu_ptr = nullptr;
        bytes = 0;
    }
}

// ---------------------------------------------------------------------------
// MetalArena
// ---------------------------------------------------------------------------

void MetalArena::reserve(size_t min_bytes) {
    size_t aligned = (min_bytes + kAlign - 1) & ~(kAlign - 1);
    if (aligned <= buf_.bytes && buf_.valid()) return;
    size_t target = std::max(aligned, buf_.bytes * 2);
    if (target < 4096) target = 4096;
    @autoreleasepool {
        size_t max_buf = static_cast<size_t>([shared_device() maxBufferLength]);
        if (max_buf > 0 && aligned <= max_buf && target > max_buf) {
            target = (max_buf / kAlign) * kAlign;
        }
    }
    buf_.allocate(target);
    used_ = 0;
}

MetalSlice MetalArena::alloc_bytes(size_t nbytes) {
    size_t aligned = (nbytes + kAlign - 1) & ~(kAlign - 1);
    if (!buf_.valid() || used_ + aligned > buf_.bytes) {
        throw std::runtime_error("MetalArena overflow: need " +
                                 std::to_string(used_ + aligned) + " bytes, capacity " +
                                 std::to_string(buf_.bytes));
    }
    size_t off = used_;
    used_ += aligned;
    if (used_ > high_water_) high_water_ = used_;
    return MetalSlice{
        buf_.mtl_buf,
        reinterpret_cast<uint8_t*>(buf_.cpu_ptr) + off,
        off,
        nbytes,
    };
}

size_t MetalArena::trim_physical(size_t keep_bytes) {
    if (!buf_.valid()) return 0;
    size_t prev = buf_.bytes;
    if (keep_bytes == 0) {
        buf_.release();
        used_ = 0;
        return prev;
    }
    size_t aligned = (keep_bytes + kAlign - 1) & ~(kAlign - 1);
    if (aligned >= prev) return 0;
    buf_.allocate(aligned);
    used_ = 0;
    return prev - aligned;
}

void MetalArena::release() {
    buf_.release();
    used_ = 0;
    high_water_ = 0;
}

MetalMemStats MetalArena::stats() const {
    MetalMemStats s;
    s.vmm_active = false;
    s.virtual_reserved_bytes = buf_.bytes;
    s.physical_mapped_bytes = buf_.bytes;
    s.high_water_bytes = high_water_;
    s.used_bytes = used_;
    return s;
}

// ---------------------------------------------------------------------------
// MetalWeightSlab (exact CUDW v1 reader, zero-copy MTLResourceStorageModeShared)
// ---------------------------------------------------------------------------

void MetalWeightSlab::release() {
    slab_buf_.release();
    f16_buf_.release();
    slab_bytes_ = 0;
    f16_bytes_ = 0;
    tensors_.clear();
}

void MetalWeightSlab::load(const std::string& path) {
    release();
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("Failed to open weight pack: " + path);
    }
    CudwManifest manifest = parse_cudw_stream(f, path);

    // Zero-copy read directly into shared Metal unified memory buffer!
    slab_bytes_ = manifest.slab_bytes;
    slab_buf_.allocate(static_cast<size_t>(slab_bytes_));
    try {
        read_cudw_slab_into(f, manifest, slab_buf_.cpu_ptr, path);
    } catch (...) {
        release();
        throw;
    }

    auto* base = reinterpret_cast<uint8_t*>(slab_buf_.cpu_ptr);
    for (const auto& m : manifest.tensors) {
        MetalTensorView tv;
        tv.name = m.name;
        tv.shape = m.shape;
        tv.dtype = m.dtype;
        tv.offset = m.offset;
        tv.nbytes = m.nbytes;
        tv.slice = MetalSlice{
            slab_buf_.mtl_buf,
            base + m.offset,
            static_cast<size_t>(m.offset),
            static_cast<size_t>(m.nbytes),
        };
        tensors_[tv.name] = std::move(tv);
    }
}

void MetalWeightSlab::build_f16_shadow() {
    if (!slab_buf_.valid() || slab_bytes_ == 0 || f16_buf_.valid()) return;
    size_t n_f32 = static_cast<size_t>(slab_bytes_) / sizeof(float);
    f16_bytes_ = n_f32 * sizeof(uint16_t);
    f16_buf_.allocate(static_cast<size_t>(f16_bytes_));

    const float* src = slab_buf_.data<float>();
    uint16_t* dst = f16_buf_.data<uint16_t>();
    for (size_t i = 0; i < n_f32; ++i) {
        dst[i] = f32_to_f16_bits(src[i]);
    }

    auto* base16 = reinterpret_cast<uint8_t*>(f16_buf_.cpu_ptr);
    for (auto& kv : tensors_) {
        auto& e = kv.second;
        if (e.dtype == 0) {
            size_t off16 = static_cast<size_t>(e.offset / 2);
            size_t nb16 = static_cast<size_t>(e.nbytes / 2);
            e.slice_f16 = MetalSlice{
                f16_buf_.mtl_buf,
                base16 + off16,
                off16,
                nb16,
            };
        }
    }
}

const MetalTensorView& MetalWeightSlab::get(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        throw std::runtime_error("Missing tensor in Metal weight slab: " + name);
    }
    return it->second;
}

bool MetalWeightSlab::has(const std::string& name) const {
    return tensors_.find(name) != tensors_.end();
}

MetalSlice MetalWeightSlab::f16(const std::string& name) const {
    const auto& tv = get(name);
    if (!tv.slice_f16.valid()) {
        throw std::runtime_error("FP16 shadow not initialized for tensor: " + name);
    }
    return tv.slice_f16;
}

// ---------------------------------------------------------------------------
// MetalContext
// ---------------------------------------------------------------------------

struct MetalContext::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLCommandBuffer> active_cmd = nil;
    id<MTLComputeCommandEncoder> active_enc = nil;
    bool batch_mode = false;

    std::vector<id<MTLLibrary>> libraries;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines;
    std::unordered_map<MpsGemmKey, MPSMatrixMultiplication*, MpsGemmKeyHash> gemm_cache;

    MetalBuffer dummy_buf;  // 256B zero buffer for null optional bindings

    Impl() {
        device = shared_device();
        queue = [device newCommandQueue];
        if (!queue) {
            throw std::runtime_error("Failed to create MTLCommandQueue");
        }
        dummy_buf.allocate(256);
        std::memset(dummy_buf.cpu_ptr, 0, 256);
    }

    ~Impl() {
        end_encoder();
        if (active_cmd) {
            [active_cmd commit];
            [active_cmd waitUntilCompleted];
            active_cmd = nil;
        }
        gemm_cache.clear();
        pipelines.clear();
        libraries.clear();
        queue = nil;
        device = nil;
    }

    void end_encoder() {
        if (active_enc) {
            [active_enc endEncoding];
            active_enc = nil;
        }
    }

    id<MTLCommandBuffer> ensure_cmd() {
        if (!active_cmd) {
            active_cmd = [queue commandBuffer];
            if (!active_cmd) {
                throw std::runtime_error("Failed to allocate MTLCommandBuffer");
            }
        }
        return active_cmd;
    }

    id<MTLComputeCommandEncoder> ensure_compute_encoder() {
        ensure_cmd();
        if (!active_enc) {
            active_enc = [active_cmd computeCommandEncoder];
            if (!active_enc) {
                throw std::runtime_error("Failed to allocate MTLComputeCommandEncoder");
            }
        }
        return active_enc;
    }

    void flush_if_unbatched() {
        if (!batch_mode && active_cmd) {
            end_encoder();
            [active_cmd commit];
            [active_cmd waitUntilCompleted];
            if ([active_cmd status] == MTLCommandBufferStatusError) {
                NSError* err = [active_cmd error];
                std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown Metal error";
                active_cmd = nil;
                throw std::runtime_error("Metal command buffer error: " + msg);
            }
            active_cmd = nil;
        }
    }

    id<MTLComputePipelineState> get_pipeline(const std::string& name) {
        auto it = pipelines.find(name);
        if (it != pipelines.end()) return it->second;

        @autoreleasepool {
            NSString* fn_name = [NSString stringWithUTF8String:name.c_str()];
            id<MTLFunction> fn = nil;
            for (auto rit = libraries.rbegin(); rit != libraries.rend(); ++rit) {
                fn = [*rit newFunctionWithName:fn_name];
                if (fn) break;
            }
            if (!fn) {
                throw std::runtime_error("Metal kernel function not found: " + name);
            }
            NSError* err = nil;
            id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
            if (!pso) {
                std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown error";
                throw std::runtime_error("Failed to build pipeline for '" + name + "': " + msg);
            }
            pipelines[name] = pso;
            return pso;
        }
    }

    MPSMatrixMultiplication* get_mps_gemm(int batch, bool transA, bool transB,
                                          int M, int N, int K,
                                          float alpha, float beta, bool use_f16) {
        MpsGemmKey key{};
        key.batch = batch;
        key.M = M;
        key.N = N;
        key.K = K;
        std::memcpy(&key.alpha_bits, &alpha, sizeof(alpha));
        std::memcpy(&key.beta_bits, &beta, sizeof(beta));
        key.transA = transA;
        key.transB = transB;
        key.use_f16 = use_f16;

        auto it = gemm_cache.find(key);
        if (it != gemm_cache.end()) return it->second;

        // Limit cache growth for dynamic lengths
        if (gemm_cache.size() > 1024) {
            gemm_cache.clear();
        }
        MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc]
            initWithDevice:device
             transposeLeft:(transA ? YES : NO)
            transposeRight:(transB ? YES : NO)
                resultRows:static_cast<NSUInteger>(M)
             resultColumns:static_cast<NSUInteger>(N)
           interiorColumns:static_cast<NSUInteger>(K)
                     alpha:static_cast<double>(alpha)
                      beta:static_cast<double>(beta)];
        if (batch > 1) {
            mm.batchStart = 0;
            mm.batchSize = static_cast<NSUInteger>(batch);
        }
        gemm_cache[key] = mm;
        return mm;
    }
};

MetalContext::MetalContext() : impl_(new Impl()) {
    register_source("common_ops", COMMON_OPS_MSL, true);
}

MetalContext::~MetalContext() {
    delete impl_;
}

void MetalContext::register_source(const std::string& tag, const char* msl_source, bool exact_math) {
    @autoreleasepool {
        NSString* src = [NSString stringWithUTF8String:msl_source];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = exact_math ? MTLMathModeSafe : MTLMathModeFast;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = exact_math ? NO : YES;
#pragma clang diagnostic pop
        }
        NSError* err = nil;
        id<MTLLibrary> lib = [impl_->device newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown compile error";
            throw std::runtime_error("Metal shader compile failed (" + tag + "): " + msg);
        }
        impl_->libraries.push_back(lib);
        // Clear cached pipelines if a tag re-registers shaders with different math mode
        impl_->pipelines.clear();
    }
}

void MetalContext::begin_batch() {
    if (impl_->batch_mode) return;
    impl_->batch_mode = true;
    impl_->ensure_cmd();
}

void MetalContext::commit_and_wait() {
    impl_->batch_mode = false;
    if (!impl_->active_cmd) return;
    @autoreleasepool {
        impl_->end_encoder();
        id<MTLCommandBuffer> cb = impl_->active_cmd;
        impl_->active_cmd = nil;
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] == MTLCommandBufferStatusError) {
            NSError* err = [cb error];
            std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown Metal error";
            throw std::runtime_error("Metal batch command buffer error: " + msg);
        }
    }
}

bool MetalContext::in_batch() const {
    return impl_->batch_mode;
}

void MetalContext::fill_zero(const MetalSlice& dst, size_t nbytes) {
    if (nbytes == 0) return;
    @autoreleasepool {
        impl_->end_encoder();
        id<MTLCommandBuffer> cb = impl_->ensure_cmd();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)dst.mtl_buf;
        [blit fillBuffer:buf range:NSMakeRange(dst.offset, nbytes) value:0];
        [blit endEncoding];
        impl_->flush_if_unbatched();
    }
}

void MetalContext::copy(const MetalSlice& dst, const MetalSlice& src, size_t nbytes) {
    if (nbytes == 0) return;
    @autoreleasepool {
        impl_->end_encoder();
        id<MTLCommandBuffer> cb = impl_->ensure_cmd();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        id<MTLBuffer> sbuf = (__bridge id<MTLBuffer>)src.mtl_buf;
        id<MTLBuffer> dbuf = (__bridge id<MTLBuffer>)dst.mtl_buf;
        [blit copyFromBuffer:sbuf
                sourceOffset:src.offset
                    toBuffer:dbuf
           destinationOffset:dst.offset
                        size:nbytes];
        [blit endEncoding];
        impl_->flush_if_unbatched();
    }
}

void MetalContext::dispatch_1d(const std::string& kernel_name,
                               size_t total_threads,
                               uint32_t tg_size,
                               const std::vector<Binding>& buffers,
                               const void* params,
                               size_t params_bytes,
                               uint32_t params_index,
                               size_t threadgroup_mem_bytes) {
    if (total_threads == 0) return;
    uint32_t groups = static_cast<uint32_t>((total_threads + tg_size - 1) / tg_size);
    dispatch_grid(kernel_name, groups, 1, 1, tg_size, 1, 1,
                  buffers, params, params_bytes, params_index, threadgroup_mem_bytes);
}

void MetalContext::dispatch_grid(const std::string& kernel_name,
                                 uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                                 uint32_t tg_x, uint32_t tg_y, uint32_t tg_z,
                                 const std::vector<Binding>& buffers,
                                 const void* params,
                                 size_t params_bytes,
                                 uint32_t params_index,
                                 size_t threadgroup_mem_bytes) {
    if (grid_x == 0 || grid_y == 0 || grid_z == 0) return;
    @autoreleasepool {
        id<MTLComputePipelineState> pso = impl_->get_pipeline(kernel_name);
        id<MTLComputeCommandEncoder> enc = impl_->ensure_compute_encoder();
        [enc setComputePipelineState:pso];
        id<MTLBuffer> dummy = (__bridge id<MTLBuffer>)impl_->dummy_buf.mtl_buf;
        for (const auto& b : buffers) {
            if (b.slice.valid()) {
                id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.slice.mtl_buf;
                [enc setBuffer:mb offset:b.slice.offset atIndex:b.index];
            } else {
                [enc setBuffer:dummy offset:0 atIndex:b.index];
            }
        }
        if (params && params_bytes > 0) {
            [enc setBytes:params length:params_bytes atIndex:params_index];
        }
        if (threadgroup_mem_bytes > 0) {
            [enc setThreadgroupMemoryLength:threadgroup_mem_bytes atIndex:0];
        }
        [enc dispatchThreadgroups:MTLSizeMake(grid_x, grid_y, grid_z)
            threadsPerThreadgroup:MTLSizeMake(tg_x, tg_y, tg_z)];
        impl_->flush_if_unbatched();
    }
}

void MetalContext::gemm_nt(int M, int N, int K,
                           const MetalSlice& A, const MetalSlice& B, const MetalSlice& C,
                           float alpha, float beta, bool use_f16) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    @autoreleasepool {
        impl_->end_encoder();
        id<MTLCommandBuffer> cb = impl_->ensure_cmd();

        MPSDataType ab_dt = use_f16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
        size_t ab_elem = use_f16 ? 2 : 4;
        MPSDataType c_dt = MPSDataTypeFloat32;
        size_t c_elem = 4;

        MPSMatrixDescriptor* descA = [MPSMatrixDescriptor
            matrixDescriptorWithRows:static_cast<NSUInteger>(M)
                             columns:static_cast<NSUInteger>(K)
                            rowBytes:static_cast<NSUInteger>(K) * ab_elem
                            dataType:ab_dt];
        MPSMatrixDescriptor* descB = [MPSMatrixDescriptor
            matrixDescriptorWithRows:static_cast<NSUInteger>(N)
                             columns:static_cast<NSUInteger>(K)
                            rowBytes:static_cast<NSUInteger>(K) * ab_elem
                            dataType:ab_dt];
        MPSMatrixDescriptor* descC = [MPSMatrixDescriptor
            matrixDescriptorWithRows:static_cast<NSUInteger>(M)
                             columns:static_cast<NSUInteger>(N)
                            rowBytes:static_cast<NSUInteger>(N) * c_elem
                            dataType:c_dt];

        id<MTLBuffer> bufA = (__bridge id<MTLBuffer>)A.mtl_buf;
        id<MTLBuffer> bufB = (__bridge id<MTLBuffer>)B.mtl_buf;
        id<MTLBuffer> bufC = (__bridge id<MTLBuffer>)C.mtl_buf;

        MPSMatrix* matA = [[MPSMatrix alloc] initWithBuffer:bufA offset:A.offset descriptor:descA];
        MPSMatrix* matB = [[MPSMatrix alloc] initWithBuffer:bufB offset:B.offset descriptor:descB];
        MPSMatrix* matC = [[MPSMatrix alloc] initWithBuffer:bufC offset:C.offset descriptor:descC];

        MPSMatrixMultiplication* mm = impl_->get_mps_gemm(1, false, true, M, N, K, alpha, beta, use_f16);
        [mm encodeToCommandBuffer:cb leftMatrix:matA rightMatrix:matB resultMatrix:matC];
        impl_->flush_if_unbatched();
    }
}

void MetalContext::gemm_batched(int batch, bool transA, bool transB, int M, int N, int K,
                                const MetalSlice& A, size_t strideA_elems,
                                const MetalSlice& B, size_t strideB_elems,
                                const MetalSlice& C, size_t strideC_elems,
                                float alpha, float beta, bool use_f16) {
    if (batch <= 0 || M <= 0 || N <= 0 || K <= 0) return;
    @autoreleasepool {
        impl_->end_encoder();
        id<MTLCommandBuffer> cb = impl_->ensure_cmd();

        MPSDataType ab_dt = use_f16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
        size_t ab_elem = use_f16 ? 2 : 4;
        MPSDataType c_dt = MPSDataTypeFloat32;
        size_t c_elem = 4;

        NSUInteger rowsA = static_cast<NSUInteger>(transA ? K : M);
        NSUInteger colsA = static_cast<NSUInteger>(transA ? M : K);
        NSUInteger rowsB = static_cast<NSUInteger>(transB ? N : K);
        NSUInteger colsB = static_cast<NSUInteger>(transB ? K : N);

        MPSMatrixDescriptor* descA = [MPSMatrixDescriptor
            matrixDescriptorWithRows:rowsA
                             columns:colsA
                            matrices:static_cast<NSUInteger>(batch)
                            rowBytes:colsA * ab_elem
                         matrixBytes:strideA_elems * ab_elem
                            dataType:ab_dt];
        MPSMatrixDescriptor* descB = [MPSMatrixDescriptor
            matrixDescriptorWithRows:rowsB
                             columns:colsB
                            matrices:static_cast<NSUInteger>(batch)
                            rowBytes:colsB * ab_elem
                         matrixBytes:strideB_elems * ab_elem
                            dataType:ab_dt];
        MPSMatrixDescriptor* descC = [MPSMatrixDescriptor
            matrixDescriptorWithRows:static_cast<NSUInteger>(M)
                             columns:static_cast<NSUInteger>(N)
                            matrices:static_cast<NSUInteger>(batch)
                            rowBytes:static_cast<NSUInteger>(N) * c_elem
                         matrixBytes:strideC_elems * c_elem
                            dataType:c_dt];

        id<MTLBuffer> bufA = (__bridge id<MTLBuffer>)A.mtl_buf;
        id<MTLBuffer> bufB = (__bridge id<MTLBuffer>)B.mtl_buf;
        id<MTLBuffer> bufC = (__bridge id<MTLBuffer>)C.mtl_buf;

        MPSMatrix* matA = [[MPSMatrix alloc] initWithBuffer:bufA offset:A.offset descriptor:descA];
        MPSMatrix* matB = [[MPSMatrix alloc] initWithBuffer:bufB offset:B.offset descriptor:descB];
        MPSMatrix* matC = [[MPSMatrix alloc] initWithBuffer:bufC offset:C.offset descriptor:descC];

        MPSMatrixMultiplication* mm = impl_->get_mps_gemm(batch, transA, transB, M, N, K, alpha, beta, use_f16);
        [mm encodeToCommandBuffer:cb leftMatrix:matA rightMatrix:matB resultMatrix:matC];
        impl_->flush_if_unbatched();
    }
}

void MetalContext::cast_f32_to_f16(const MetalSlice& src_f32, const MetalSlice& dst_f16, size_t n) {
    if (n == 0) return;
    struct CastParams { uint64_t n; } p{static_cast<uint64_t>(n)};
    dispatch_1d("f32_to_f16_kernel", n, 256, {{src_f32, 0}, {dst_f16, 1}}, &p, sizeof(p), 2);
}

void MetalContext::linear(int M, int N, int K,
                          const MetalSlice& A,
                          const MetalSlice& W_f32,
                          const MetalSlice* W_f16,
                          const MetalSlice* bias,
                          const MetalSlice& Y,
                          PrecisionMode mode,
                          MetalArena* f16_scratch,
                          int act,
                          float beta) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    bool has_bias = (bias != nullptr && bias->valid());

    // In --fast mode, keep small-M autoregressive steps inside the active MTLComputeCommandEncoder
    // with a fused simdgroup-reduction kernel (zero MPS encoder switches + fused bias/act).
    // Above M=16, MPSMatrixMultiplication's matrix tiling is faster than 1-row-per-TG reduction.
    // In --exact mode, keep a uniform FP32 MPS path so B=1 and B=8 are bit-identical (0.000e+00).
    if (mode == PrecisionMode::Fast && M <= 16) {
        struct SmallLinearParams {
            uint32_t M;
            uint32_t N;
            uint32_t K;
            int32_t act;
            int32_t has_bias;
            float beta;
        } p{
            static_cast<uint32_t>(M),
            static_cast<uint32_t>(N),
            static_cast<uint32_t>(K),
            act,
            has_bias ? 1 : 0,
            beta,
        };
        MetalSlice b_slice = has_bias ? *bias : MetalSlice{};
        bool use_f16w = (mode == PrecisionMode::Fast) && (W_f16 != nullptr && W_f16->valid());
        const char* kname = use_f16w ? "linear_small_m_f16w_kernel" : "linear_small_m_f32_kernel";
        const MetalSlice& w_slice = use_f16w ? *W_f16 : W_f32;
        uint32_t gx = static_cast<uint32_t>((N + 3) / 4);
        dispatch_grid(kname, gx, static_cast<uint32_t>(M), 1,
                      128, 1, 1,
                      {{A, 0}, {w_slice, 1}, {b_slice, 2}, {Y, 3}},
                      &p, sizeof(p), 4);
        return;
    }

    // On Apple M4 Pro, FP32 MPSMatrixMultiplication outperforms cast(f32->f16) + FP16 MPS
    // whenever N is narrow (e.g. MPNN C=128) because activation cast bandwidth + compute-encoder
    // switch overhead outweighs the FP16 GEMM gain. Gate FP16 cast to high-arithmetic-intensity
    // GEMMs (N >= 512, K >= 256, >= 128M MACs) where FP16 compute dominates.
    bool run_f16 = (mode == PrecisionMode::Fast) &&
                   W_f16 != nullptr && W_f16->valid() &&
                   f16_scratch != nullptr &&
                   (K % 4 == 0) && (N % 4 == 0) &&
                   (N >= 512) && (K >= 256) &&
                   (static_cast<size_t>(M) * static_cast<size_t>(N) * static_cast<size_t>(K) >= 128ULL * 1024 * 1024);
    if (run_f16) {
        MetalArenaScope sc(*f16_scratch);
        MetalSlice A_f16 = f16_scratch->alloc<uint16_t>(static_cast<size_t>(M) * K);
        cast_f32_to_f16(A, A_f16, static_cast<size_t>(M) * K);
        gemm_nt(M, N, K, A_f16, *W_f16, Y, 1.0f, beta, true);
    } else {
        gemm_nt(M, N, K, A, W_f32, Y, 1.0f, beta, false);
    }

    if (has_bias || act != 0) {
        struct BiasActParams {
            uint32_t rows;
            uint32_t cols;
            int32_t act;
            int32_t has_bias;
        } p{
            static_cast<uint32_t>(M),
            static_cast<uint32_t>(N),
            act,
            has_bias ? 1 : 0,
        };
        MetalSlice b_slice = has_bias ? *bias : MetalSlice{};
        dispatch_1d("add_bias_act_kernel", static_cast<size_t>(M) * N, 256,
                    {{Y, 0}, {b_slice, 1}}, &p, sizeof(p), 2);
    }
}

std::string MetalContext::device_name() const {
    @autoreleasepool {
        return std::string([[impl_->device name] UTF8String]);
    }
}

size_t MetalContext::max_buffer_length() const {
    @autoreleasepool {
        return static_cast<size_t>([impl_->device maxBufferLength]);
    }
}

size_t MetalContext::recommended_working_set_bytes() const {
    @autoreleasepool {
        return static_cast<size_t>([impl_->device recommendedMaxWorkingSetSize]);
    }
}

}  // namespace metal
}  // namespace vprot
