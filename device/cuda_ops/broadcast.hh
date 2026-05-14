#pragma once
#include "fwd.hh"
#include "traits.hh"
#include "kernels/elem_wise.cuh"

namespace matlib::device::internal {

template<MatrixType MatA, MatrixType MatB, typename Op>
void broadcast_to(MatA&& A, const MatB& B, const Op& op) {
    using T = std::common_type_t<
        typename std::remove_cvref_t<MatA>::value_type,
        typename std::remove_cvref_t<MatB>::value_type
    >;
    const size_t sizeA = A.size();
    const size_t sizeB = B.size();
    
    const size_t block_size = 256;
    const size_t grid_size = (sizeA + block_size - 1) / block_size;
    
    kernels::broadcast_inplace_kernel<<<grid_size, block_size>>>(
        A.data(), B.data(), sizeA, sizeB, op
    );
}

template<MatrixType MatA, MatrixType MatB, typename Op>
auto broadcast(const MatA& A, const MatB& B, const Op& op) {
    using T = std::common_type_t<
        typename std::remove_cvref_t<MatA>::value_type,
        typename std::remove_cvref_t<MatB>::value_type
    >;
    Matrix<T> C(A.dim());
    const size_t sizeA = A.size();
    const size_t sizeB = B.size();
    
    const size_t block_size = 256;
    const size_t grid_size = (sizeA + block_size - 1) / block_size;
    
    kernels::broadcast_kernel<<<grid_size, block_size>>>(
        C.data(), A.data(), B.data(), sizeA, sizeB, op
    );

    return C;
}

};