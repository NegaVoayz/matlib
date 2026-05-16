#pragma once
#include "fwd.hh"
#include "cuda_ops/gemm.hh"
#include "device_manager.hh"

namespace matlib::device::internal {

template<typename DerivedA, typename DerivedB, typename TA, typename TB>
requires std::convertible_to<TA, TB>
Matrix<typename std::remove_const_t<TA>> matmul_generic(const MatrixBase<DerivedA, TA>& A, const MatrixBase<DerivedB, TB>& B, cublasOperation_t opA, cublasOperation_t opB) {
    using T = std::remove_const_t<TA>;
    if (!A.is_contiguous()) {
        return matmul_generic(Matrix<T>(static_cast<const DerivedA&>(A)), B, opA, opB);
    }
    if (!B.is_contiguous()) {
        return matmul_generic(A, Matrix<T>(static_cast<const DerivedB&>(B)), opA, opB);
    }

    // 1. Dimensions considering transpositions
    const std::size_t rowsA = A.dim(0);
    const std::size_t colsA = A.dim(1);
    const std::size_t rowsB = B.dim(0);
    const std::size_t colsB = B.dim(1);

    // M: rows of op(A), N: cols of op(B), K: cols of op(A) == rows of op(B)
    const int M = static_cast<int>((opA == CUBLAS_OP_N) ? rowsA : colsA);
    const int K = static_cast<int>((opA == CUBLAS_OP_N) ? colsA : rowsA);
    const int K_B = static_cast<int>((opB == CUBLAS_OP_N) ? rowsB : colsB);
    const int N = static_cast<int>((opB == CUBLAS_OP_N) ? colsB : rowsB);

    check(K == K_B, "Matrix multiplication inner dimensions must match.");

    // 2. Compute slice sizes
    const std::size_t sliceA = rowsA * colsA;
    const std::size_t sliceB = rowsB * colsB;
    const std::size_t sliceC = static_cast<std::size_t>(M) * N;

    const std::size_t batchA = A.size() / sliceA;
    const std::size_t batchB = B.size() / sliceB;

    // 3. Prepare result dimensions
    // We base the higher-dimensional shape on the one with the larger batch count
    Shape ans_dim = batchA > batchB ? A.dim() : B.dim();
    ans_dim[0] = M; 
    ans_dim[1] = N;
    Matrix<T> C(ans_dim);

    // 4. Set Leading Dimensions (ld)
    // Memory is ALWAYS col-major, so ld is always the number of rows in memory layout
    const int lda = static_cast<int>(rowsA);
    const int ldb = static_cast<int>(rowsB);
    const int ldc = M;

    const T alpha = 1.0;
    const T beta  = 0.0;

    const T* A_ptr = A.data();
    const T* B_ptr = B.data();
    T* C_ptr = C.data();

    cublasHandle_t handle = DeviceManager::get_cublas_handle();

    // 5. Dispatch based on Batch shapes using strided batching tricks
    if (batchA == batchB) {
        cublas_gemm_strided_batched<T>(
            handle, opA, opB, M, N, K,
            &alpha, A_ptr, lda, sliceA,
            B_ptr, ldb, sliceB,
            &beta, C_ptr, ldc, sliceC, static_cast<int>(batchA));
    } 
    else if (batchA == 1) {
        cublas_gemm_strided_batched<T>(
            handle, opA, opB, M, N, K,
            &alpha, A_ptr, lda, 0,
            B_ptr, ldb, sliceB,
            &beta, C_ptr, ldc, sliceC, static_cast<int>(batchB));
    } 
    else if (batchB == 1) {
        cublas_gemm_strided_batched<T>(
            handle, opA, opB, M, N, K,
            &alpha, A_ptr, lda, sliceA,
            B_ptr, ldb, 0,
            &beta, C_ptr, ldc, sliceC, static_cast<int>(batchA));
    } 
    else if (batchB > batchA) { // Circular broadcasting for B > A
        long long strideA_cublas = 0;
        long long strideB_cublas = sliceB * batchA;
        long long strideC_cublas = sliceC * batchA;
        int num_batches = static_cast<int>(batchB / batchA);

        for (std::size_t i = 0; i < batchA; ++i) {
            cublas_gemm_strided_batched<T>(
                handle, opA, opB, M, N, K,
                &alpha, A_ptr + sliceA * i, lda, strideA_cublas,
                B_ptr + sliceB * i, ldb, strideB_cublas,
                &beta, C_ptr + sliceC * i, ldc, strideC_cublas, num_batches);
        }
    } 
    else { // Circular broadcasting for A > B (batchA > batchB)
        long long strideA_cublas = sliceA * batchB;
        long long strideB_cublas = 0;
        long long strideC_cublas = sliceC * batchB;
        int num_batches = static_cast<int>(batchA / batchB);

        for (std::size_t i = 0; i < batchB; ++i) {
            cublas_gemm_strided_batched<T>(
                handle, opA, opB, M, N, K,
                &alpha, A_ptr + sliceA * i, lda, strideA_cublas,
                B_ptr + sliceB * i, ldb, strideB_cublas,
                &beta, C_ptr + sliceC * i, ldc, strideC_cublas, num_batches);
        }
    }

    return C;
}
    
}