#pragma once

#include "hip_compat.hpp"

#include <rocblas/rocblas.h>
#include <cstdint>

namespace vprot {

// ============================================================================
// Strict IEEE FP32 & Matrix-Core (FP16 / BF16) Row-Major rocBLAS GEMM Helpers
// ============================================================================

// Row-major FP32 GEMM: C[M, N] = alpha * A[M, K] @ B^T[K, N] + beta * C[M, N]
// where A is [M, K] row-major, B is [N, K] row-major (PyTorch Linear weight layout).
inline void gemm_nn_t_f32(
    rocblas_handle handle,
    int M, int N, int K,
    const float* A, int lda,
    const float* B, int ldb,
    float* C, int ldc,
    float alpha = 1.0f, float beta = 0.0f) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    ROCBLAS_CHECK(rocblas_sgemm(
        handle,
        rocblas_operation_transpose,
        rocblas_operation_none,
        N, M, K,
        &alpha,
        B, ldb,
        A, lda,
        &beta,
        C, ldc));
}

// Row-major FP32 GEMM: C[M, N] = alpha * A[M, K] @ B[K, N] + beta * C[M, N]
inline void gemm_nn_f32(
    rocblas_handle handle,
    int M, int N, int K,
    const float* A, int lda,
    const float* B, int ldb,
    float* C, int ldc,
    float alpha = 1.0f, float beta = 0.0f) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    ROCBLAS_CHECK(rocblas_sgemm(
        handle,
        rocblas_operation_none,
        rocblas_operation_none,
        N, M, K,
        &alpha,
        B, ldb,
        A, lda,
        &beta,
        C, ldc));
}

// Row-major FP32 GEMM: C[M, N] = alpha * A^T[M, K] @ B[K, N] + beta * C[M, N]
// where A is [K, M] row-major, B is [K, N] row-major.
inline void gemm_tn_f32(
    rocblas_handle handle,
    int M, int N, int K,
    const float* A, int lda,
    const float* B, int ldb,
    float* C, int ldc,
    float alpha = 1.0f, float beta = 0.0f) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    ROCBLAS_CHECK(rocblas_sgemm(
        handle,
        rocblas_operation_none,
        rocblas_operation_transpose,
        N, M, K,
        &alpha,
        B, ldb,
        A, lda,
        &beta,
        C, ldc));
}

// Row-major strided batched FP32 GEMM:
// C[b, M, N] = alpha * opA(A[b]) @ opB(B[b]) + beta * C[b, M, N]
inline void gemm_strided_batched_f32(
    rocblas_handle handle,
    bool transA, bool transB,
    int M, int N, int K,
    const float* A, int lda, int64_t strideA,
    const float* B, int ldb, int64_t strideB,
    float* C, int ldc, int64_t strideC,
    int batch_count,
    float alpha = 1.0f, float beta = 0.0f) {
    if (M <= 0 || N <= 0 || K <= 0 || batch_count <= 0) return;
    ROCBLAS_CHECK(rocblas_sgemm_strided_batched(
        handle,
        transB ? rocblas_operation_transpose : rocblas_operation_none,
        transA ? rocblas_operation_transpose : rocblas_operation_none,
        N, M, K,
        &alpha,
        B, ldb, strideB,
        A, lda, strideA,
        &beta,
        C, ldc, strideC,
        batch_count));
}

// ============================================================================
// BF16 Matrix-Core GEMMs (FP32 accumulation) — full-rate on gfx90a / gfx942
// Row-major Y[M, N] = alpha * X[M, K] @ W[N, K]^T + beta * Y[M, N]
// ============================================================================
inline void gemm_bf16_nn_t_f32out(
    rocblas_handle handle,
    int M, int N, int K,
    const __hip_bfloat16* X,
    const __hip_bfloat16* W,
    float* Y,
    float alpha = 1.0f, float beta = 0.0f) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    ROCBLAS_CHECK(rocblas_gemm_ex(
        handle,
        rocblas_operation_transpose, rocblas_operation_none,
        N, M, K,
        &alpha,
        W, rocblas_datatype_bf16_r, K,
        X, rocblas_datatype_bf16_r, K,
        &beta,
        Y, rocblas_datatype_f32_r, N,
        Y, rocblas_datatype_f32_r, N,
        rocblas_datatype_f32_r,
        rocblas_gemm_algo_standard, 0, 0));
}

inline void gemm_bf16_nn_t_bf16out(
    rocblas_handle handle,
    int M, int N, int K,
    const __hip_bfloat16* X,
    const __hip_bfloat16* W,
    __hip_bfloat16* Y,
    float alpha = 1.0f, float beta = 0.0f) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    ROCBLAS_CHECK(rocblas_gemm_ex(
        handle,
        rocblas_operation_transpose, rocblas_operation_none,
        N, M, K,
        &alpha,
        W, rocblas_datatype_bf16_r, K,
        X, rocblas_datatype_bf16_r, K,
        &beta,
        Y, rocblas_datatype_bf16_r, N,
        Y, rocblas_datatype_bf16_r, N,
        rocblas_datatype_f32_r,
        rocblas_gemm_algo_standard, 0, 0));
}

// ============================================================================
// FP16 Matrix-Core GEMMs (FP32 accumulation) — full-rate on gfx908 (MI100)
// Row-major Y[M, N] = alpha * X[M, K] @ W[N, K]^T + beta * Y[M, N]
// ============================================================================
inline void gemm_fp16_nn_t_f32out(
    rocblas_handle handle,
    int M, int N, int K,
    const __half* X,
    const __half* W,
    float* Y,
    float alpha = 1.0f, float beta = 0.0f) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    ROCBLAS_CHECK(rocblas_gemm_ex(
        handle,
        rocblas_operation_transpose, rocblas_operation_none,
        N, M, K,
        &alpha,
        W, rocblas_datatype_f16_r, K,
        X, rocblas_datatype_f16_r, K,
        &beta,
        Y, rocblas_datatype_f32_r, N,
        Y, rocblas_datatype_f32_r, N,
        rocblas_datatype_f32_r,
        rocblas_gemm_algo_standard, 0, 0));
}

inline void gemm_fp16_nn_t_fp16out(
    rocblas_handle handle,
    int M, int N, int K,
    const __half* X,
    const __half* W,
    __half* Y,
    float alpha = 1.0f, float beta = 0.0f) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    ROCBLAS_CHECK(rocblas_gemm_ex(
        handle,
        rocblas_operation_transpose, rocblas_operation_none,
        N, M, K,
        &alpha,
        W, rocblas_datatype_f16_r, K,
        X, rocblas_datatype_f16_r, K,
        &beta,
        Y, rocblas_datatype_f16_r, N,
        Y, rocblas_datatype_f16_r, N,
        rocblas_datatype_f32_r,
        rocblas_gemm_algo_standard, 0, 0));
}

inline void gemm_fp16_strided_batched_f32out(
    rocblas_handle handle,
    bool transA, bool transB,
    int M, int N, int K,
    const __half* A, int lda, int64_t strideA,
    const __half* B, int ldb, int64_t strideB,
    float* C, int ldc, int64_t strideC,
    int batch_count,
    float alpha = 1.0f, float beta = 0.0f) {
    if (M <= 0 || N <= 0 || K <= 0 || batch_count <= 0) return;
    ROCBLAS_CHECK(rocblas_gemm_strided_batched_ex(
        handle,
        transB ? rocblas_operation_transpose : rocblas_operation_none,
        transA ? rocblas_operation_transpose : rocblas_operation_none,
        N, M, K,
        &alpha,
        B, rocblas_datatype_f16_r, ldb, strideB,
        A, rocblas_datatype_f16_r, lda, strideA,
        &beta,
        C, rocblas_datatype_f32_r, ldc, strideC,
        C, rocblas_datatype_f32_r, ldc, strideC,
        batch_count,
        rocblas_datatype_f32_r,
        rocblas_gemm_algo_standard, 0, 0));
}

inline void gemm_bf16_strided_batched_f32out(
    rocblas_handle handle,
    bool transA, bool transB,
    int M, int N, int K,
    const __hip_bfloat16* A, int lda, int64_t strideA,
    const __hip_bfloat16* B, int ldb, int64_t strideB,
    float* C, int ldc, int64_t strideC,
    int batch_count,
    float alpha = 1.0f, float beta = 0.0f) {
    if (M <= 0 || N <= 0 || K <= 0 || batch_count <= 0) return;
    ROCBLAS_CHECK(rocblas_gemm_strided_batched_ex(
        handle,
        transB ? rocblas_operation_transpose : rocblas_operation_none,
        transA ? rocblas_operation_transpose : rocblas_operation_none,
        N, M, K,
        &alpha,
        B, rocblas_datatype_bf16_r, ldb, strideB,
        A, rocblas_datatype_bf16_r, lda, strideA,
        &beta,
        C, rocblas_datatype_f32_r, ldc, strideC,
        C, rocblas_datatype_f32_r, ldc, strideC,
        batch_count,
        rocblas_datatype_f32_r,
        rocblas_gemm_algo_standard, 0, 0));
}

}  // namespace vprot
