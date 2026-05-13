#pragma once

#include <cublas_v2.h>
#include <stdexcept>
#include <algorithm>

namespace matlib::device::internal{

// Base template (unimplemented to catch unsupported types)
template<typename T>
cublasStatus_t cublas_gemm_strided_batched(
    cublasHandle_t handle, cublasOperation_t transA, cublasOperation_t transB,
    int m, int n, int k, const T* alpha, 
    const T* A, int lda, long long strideA,
    const T* B, int ldb, long long strideB, 
    const T* beta, 
    T* C, int ldc, long long strideC, int batchCount);

// Float specialization
template<>
cublasStatus_t cublas_gemm_strided_batched<float>(
    cublasHandle_t handle, cublasOperation_t transA, cublasOperation_t transB,
    int m, int n, int k, const float* alpha, 
    const float* A, int lda, long long strideA,
    const float* B, int ldb, long long strideB, 
    const float* beta, 
    float* C, int ldc, long long strideC, int batchCount) 
{
    return cublasSgemmStridedBatched(handle, transA, transB, m, n, k, alpha, A, lda, strideA, B, ldb, strideB, beta, C, ldc, strideC, batchCount);
}

// Double specialization
template<>
cublasStatus_t cublas_gemm_strided_batched<double>(
    cublasHandle_t handle, cublasOperation_t transA, cublasOperation_t transB,
    int m, int n, int k, const double* alpha, 
    const double* A, int lda, long long strideA,
    const double* B, int ldb, long long strideB, 
    const double* beta, 
    double* C, int ldc, long long strideC, int batchCount) 
{
    return cublasDgemmStridedBatched(handle, transA, transB, m, n, k, alpha, A, lda, strideA, B, ldb, strideB, beta, C, ldc, strideC, batchCount);
}
    
};