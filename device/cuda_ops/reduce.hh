#pragma once
#include "fwd.hh"
#include "traits.hh"
#include "gpu_buffer.hh"
#include "kernels/elem_wise.cuh"

namespace matlib::device::internal{

template<MatrixType MatA, MatrixType MatB, typename ReduceOp, typename BinaryOp>
void binary_reduce_to(MatA&& A, const MatB& B, const ReduceOp& reduce_op, const BinaryOp& binary_op) {
    using T = std::common_type_t<
        typename std::remove_cvref_t<MatA>::value_type,
        typename std::remove_cvref_t<MatB>::value_type
    >;
    const size_t sizeA = A.size();
    const size_t sizeB = B.size();
    
    const size_t block_size = 256;
    const size_t grid_size = (sizeA + block_size - 1) / block_size;
    
    kernels::strided_binary_reduce_inplace_kernel<<<grid_size, block_size>>>(
        A.data(), B.data(), sizeA, sizeA, sizeB / sizeA, reduce_op, binary_op
    );
}

template<MatrixType MatA, MatrixType MatB, typename ReduceOp, typename BinaryOp>
auto binary_reduce(const MatA& A, const MatB& B, const ReduceOp& reduce_op, const BinaryOp& binary_op) {
    using T = std::common_type_t<
        typename std::remove_cvref_t<MatA>::value_type,
        typename std::remove_cvref_t<MatB>::value_type
    >;
    Matrix<T> C(A.dim());
    const size_t sizeA = A.size();
    const size_t sizeB = B.size();
    
    const size_t block_size = 256;
    const size_t grid_size = (sizeA + block_size - 1) / block_size;
    
    kernels::strided_binary_reduce_kernel<<<grid_size, block_size>>>(
        C.data(), A.data(), B.data(), sizeA, sizeA, sizeB / sizeA, reduce_op, binary_op
    );

    return C;
}

template<MatrixType MatA, MatrixType MatB, typename ReduceOp, typename BinaryOp>
void reduce_binary_to(MatA&& A, const MatB& B, const ReduceOp& reduce_op, const BinaryOp& binary_op) {
    using T = std::common_type_t<
        typename std::remove_cvref_t<MatA>::value_type,
        typename std::remove_cvref_t<MatB>::value_type
    >;
    const size_t sizeA = A.size();
    const size_t sizeB = B.size();
    
    const size_t block_size = 256;
    const size_t grid_size = (sizeA + block_size - 1) / block_size;
    
    kernels::strided_reduce_binary_inplace_kernel<<<grid_size, block_size>>>(
        A.data(), B.data(), sizeA, sizeA, sizeB / sizeA, reduce_op, binary_op
    );
}

template<MatrixType MatA, MatrixType MatB, typename ReduceOp, typename BinaryOp>
auto reduce_binary(const MatA& A, const MatB& B, const ReduceOp& reduce_op, const BinaryOp& binary_op) {
    using T = std::common_type_t<
        typename std::remove_cvref_t<MatA>::value_type,
        typename std::remove_cvref_t<MatB>::value_type
    >;
    Matrix<T> C(A.dim());
    const size_t sizeA = A.size();
    const size_t sizeB = B.size();
    
    const size_t block_size = 256;
    const size_t grid_size = (sizeA + block_size - 1) / block_size;
    
    kernels::strided_reduce_binary_kernel<<<grid_size, block_size>>>(
        C.data(), A.data(), B.data(), sizeA, sizeA, sizeB / sizeA, reduce_op, binary_op
    );

    return C;
}
    
}