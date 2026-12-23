#pragma once

#ifndef VPROT_ROCM_BACKEND
#define VPROT_ROCM_BACKEND 1
#endif

#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__ 1
#endif

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace vprot {

#define HIP_CHECK(call)                                                        \
    do {                                                                       \
        hipError_t err__ = (call);                                             \
        if (err__ != hipSuccess) {                                             \
            fprintf(stderr, "HIP error at %s:%d: %s\n", __FILE__, __LINE__,    \
                    hipGetErrorString(err__));                                 \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

#define ROCBLAS_CHECK(call)                                                    \
    do {                                                                       \
        rocblas_status st__ = (call);                                          \
        if (st__ != rocblas_status_success) {                                  \
            fprintf(stderr, "rocBLAS error at %s:%d: code %d (%s)\n",          \
                    __FILE__, __LINE__, static_cast<int>(st__),                \
                    rocblas_status_to_string(st__));                           \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

struct RocmArchInfo {
    int device_id = 0;
    std::string gcn_arch_name;
    int warp_size = 64;
    bool is_gfx908 = false;      // MI100 (CDNA1): fast FP16 Matrix Cores, narrow BF16 MFMA
    bool is_gfx90a = false;      // MI210/MI250X (CDNA2): full-rate BF16 & FP16 MFMA
    bool is_gfx942 = false;      // MI300X/MI325X (CDNA3): full-rate BF16, FP16, FP8
    bool is_rdna = false;        // RDNA3/4 (gfx11xx/gfx12xx): wave32
    bool prefer_fp16_fast = false;
    bool has_fast_bf16_mfma = false;
};

inline const RocmArchInfo& rocm_arch_info() {
    static RocmArchInfo info = []() {
        RocmArchInfo out;
        int dev = 0;
        if (hipGetDevice(&dev) != hipSuccess) {
            dev = 0;
        }
        out.device_id = dev;
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) == hipSuccess) {
            out.gcn_arch_name = (prop.gcnArchName[0] != '\0') ? prop.gcnArchName : "";
            out.warp_size = prop.warpSize > 0 ? prop.warpSize : 64;
        }
        const std::string& arch = out.gcn_arch_name;
        out.is_gfx908 = (arch.find("gfx908") != std::string::npos);
        out.is_gfx90a = (arch.find("gfx90a") != std::string::npos);
        out.is_gfx942 = (arch.find("gfx942") != std::string::npos ||
                         arch.find("gfx950") != std::string::npos);
        out.is_rdna = (arch.find("gfx10") != std::string::npos ||
                       arch.find("gfx11") != std::string::npos ||
                       arch.find("gfx12") != std::string::npos);
        out.has_fast_bf16_mfma = out.is_gfx90a || out.is_gfx942;
        out.prefer_fp16_fast = out.is_gfx908 || out.is_rdna;
        return out;
    }();
    return info;
}

inline bool rocm_prefer_fp16_fast() {
    const char* env = std::getenv("VPROT_ROCM_FAST_DTYPE");
    if (env) {
        if (std::strcmp(env, "fp16") == 0 || std::strcmp(env, "f16") == 0) return true;
        if (std::strcmp(env, "bf16") == 0) return false;
    }
    return rocm_arch_info().prefer_fp16_fast;
}

}  // namespace vprot

// ----------------------------------------------------------------------------
// Thin CUDA -> HIP source-compatibility aliases so wave64-safe C++/CUDA engine
// files can compile cleanly with hipcc without duplicating engine code.
// ----------------------------------------------------------------------------
#ifndef CUDA_CHECK
#define CUDA_CHECK(call) HIP_CHECK(call)
#endif
#ifndef CUBLAS_CHECK
#define CUBLAS_CHECK(call) ROCBLAS_CHECK(call)
#endif

using cudaError_t = hipError_t;
using cudaStream_t = hipStream_t;
using cudaEvent_t = hipEvent_t;
using cudaGraph_t = hipGraph_t;
using cudaGraphExec_t = hipGraphExec_t;
using cudaStreamCaptureStatus = hipStreamCaptureStatus;
using cudaMemcpyKind = hipMemcpyKind;

using cublasHandle_t = rocblas_handle;
using cublasStatus_t = rocblas_status;

using __nv_bfloat16 = __hip_bfloat16;
using __nv_bfloat162 = __hip_bfloat162;

static constexpr hipError_t cudaSuccess = hipSuccess;
static constexpr hipMemcpyKind cudaMemcpyHostToDevice = hipMemcpyHostToDevice;
static constexpr hipMemcpyKind cudaMemcpyDeviceToHost = hipMemcpyDeviceToHost;
static constexpr hipMemcpyKind cudaMemcpyDeviceToDevice = hipMemcpyDeviceToDevice;
static constexpr hipStreamCaptureMode cudaStreamCaptureModeThreadLocal =
    hipStreamCaptureModeThreadLocal;
static constexpr hipStreamCaptureStatus cudaStreamCaptureStatusNone =
    hipStreamCaptureStatusNone;
static constexpr rocblas_status CUBLAS_STATUS_SUCCESS = rocblas_status_success;

#ifndef cudaStreamLegacy
#define cudaStreamLegacy hipStreamLegacy
#endif

enum vprot_cublas_math_t {
    CUBLAS_DEFAULT_MATH = 0,
    CUBLAS_PEDANTIC_MATH = 1,
    CUBLAS_TF32_TENSOR_OP_MATH = 2
};

__host__ __device__ __forceinline__ __hip_bfloat16 __float2bfloat16_rn(float f) {
    return __float2bfloat16(f);
}

inline const char* cudaGetErrorString(hipError_t e) { return hipGetErrorString(e); }
inline hipError_t cudaGetLastError() { return hipGetLastError(); }
inline hipError_t cudaDeviceSynchronize() { return hipDeviceSynchronize(); }
inline hipError_t cudaGetDevice(int* dev) { return hipGetDevice(dev); }
inline hipError_t cudaSetDevice(int dev) { return hipSetDevice(dev); }
inline hipError_t cudaMemGetInfo(size_t* free_b, size_t* total_b) {
    return hipMemGetInfo(free_b, total_b);
}
template <typename T>
inline hipError_t cudaMalloc(T** ptr, size_t bytes) {
    return hipMalloc(reinterpret_cast<void**>(ptr), bytes);
}
inline hipError_t cudaFree(void* ptr) { return hipFree(ptr); }
inline hipError_t cudaMemcpy(void* dst, const void* src, size_t bytes, hipMemcpyKind kind) {
    return hipMemcpy(dst, src, bytes, kind);
}
inline hipError_t cudaMemcpyAsync(void* dst, const void* src, size_t bytes,
                                  hipMemcpyKind kind, hipStream_t stream = nullptr) {
    return hipMemcpyAsync(dst, src, bytes, kind, stream);
}
inline hipError_t cudaMemset(void* ptr, int val, size_t bytes) {
    return hipMemset(ptr, val, bytes);
}
inline hipError_t cudaMemsetAsync(void* ptr, int val, size_t bytes,
                                  hipStream_t stream = nullptr) {
    return hipMemsetAsync(ptr, val, bytes, stream);
}
inline hipError_t cudaStreamCreate(hipStream_t* s) { return hipStreamCreate(s); }
inline hipError_t cudaStreamDestroy(hipStream_t s) { return hipStreamDestroy(s); }
inline hipError_t cudaStreamSynchronize(hipStream_t s) { return hipStreamSynchronize(s); }
inline hipError_t cudaEventCreate(hipEvent_t* e) { return hipEventCreate(e); }
inline hipError_t cudaEventDestroy(hipEvent_t e) { return hipEventDestroy(e); }
inline hipError_t cudaEventRecord(hipEvent_t e, hipStream_t s = nullptr) {
    return hipEventRecord(e, s);
}
inline hipError_t cudaEventSynchronize(hipEvent_t e) { return hipEventSynchronize(e); }
inline hipError_t cudaEventElapsedTime(float* ms, hipEvent_t start, hipEvent_t stop) {
    return hipEventElapsedTime(ms, start, stop);
}
inline hipError_t cudaStreamBeginCapture(hipStream_t s, hipStreamCaptureMode mode) {
    return hipStreamBeginCapture(s, mode);
}
inline hipError_t cudaStreamEndCapture(hipStream_t s, hipGraph_t* g) {
    return hipStreamEndCapture(s, g);
}
inline hipError_t cudaStreamIsCapturing(hipStream_t s, hipStreamCaptureStatus* st) {
    return hipStreamIsCapturing(s, st);
}
inline hipError_t cudaGraphDestroy(hipGraph_t g) { return hipGraphDestroy(g); }
inline hipError_t cudaGraphExecDestroy(hipGraphExec_t ex) { return hipGraphExecDestroy(ex); }
inline hipError_t cudaGraphInstantiate(hipGraphExec_t* ex, hipGraph_t g,
                                       hipGraphNode_t* err_node, char* log_buf,
                                       size_t buf_sz) {
    return hipGraphInstantiate(ex, g, err_node, log_buf, buf_sz);
}
inline hipError_t cudaGraphLaunch(hipGraphExec_t ex, hipStream_t s) {
    return hipGraphLaunch(ex, s);
}

inline rocblas_status cublasCreate(rocblas_handle* h) {
    rocblas_status st = rocblas_create_handle(h);
    if (st == rocblas_status_success) {
        // Strict IEEE FP32 determinism: disable non-deterministic split-K atomics by default
        rocblas_set_atomics_mode(*h, rocblas_atomics_not_allowed);
    }
    return st;
}
inline rocblas_status cublasDestroy(rocblas_handle h) { return rocblas_destroy_handle(h); }
inline rocblas_status cublasSetStream(rocblas_handle h, hipStream_t s) {
    return rocblas_set_stream(h, s);
}
inline rocblas_status cublasSetMathMode(rocblas_handle h, vprot_cublas_math_t mode) {
    if (mode == CUBLAS_PEDANTIC_MATH) {
        return rocblas_set_atomics_mode(h, rocblas_atomics_not_allowed);
    }
    return rocblas_status_success;
}
