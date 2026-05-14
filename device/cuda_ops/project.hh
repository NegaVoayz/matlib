#pragma once
#include "fwd.hh"
#include "error.hh"
#include "traits.hh"
#include "kernels/elem_wise.cuh"

namespace matlib::device::internal{

template<MatrixType MatA, typename Op>
void project_to(MatA&& A, const Op& op) {
    using T = std::remove_cvref_t<MatA>::value_type;
    const size_t size = A.size();
    
    const size_t block_size = 256;
    const size_t grid_size = (size + block_size - 1) / block_size;
    
    kernels::map_inplace_kernel<<<grid_size, block_size>>>(
        A.data(), size, op
    );
}

template<MatrixType MatA, typename Op>
auto project(const MatA& A, const Op& op) {
    using T = std::remove_cvref_t<MatA>::value_type;
    Matrix<T> C(A.dim());
    const size_t size = A.size();
    
    const size_t block_size = 256;
    const size_t grid_size = (size + block_size - 1) / block_size;
    
    kernels::map_kernel<<<grid_size, block_size>>>(
        C.data(), A.data(), size, op
    );

    return C;
}

template<MatrixType MatA, MatrixType MatB, typename Op>
void project_binary_to(MatA&& A, const MatB& B, const Op& op) {
    using T = std::remove_cvref_t<MatA>::value_type;
    const size_t size = A.size();
    check(size == B.size(), "binary projection must be equal in size");
    
    const size_t block_size = 256;
    const size_t grid_size = (size + block_size - 1) / block_size;
    
    kernels::map_binary_inplace_kernel<<<grid_size, block_size>>>(
        A.data(), B.data(), size, op
    );
}

template<MatrixType MatA, MatrixType MatB, typename Op>
auto project_binary(const MatA& A, const MatB& B, const Op& op) {
    using T = std::remove_cvref_t<MatA>::value_type;
    Matrix<T> C(A.dim());
    const size_t size = A.size();
    check(size == B.size(), "binary projection must be equal in size");
    
    const size_t block_size = 256;
    const size_t grid_size = (size + block_size - 1) / block_size;
    
    kernels::map_binary_kernel<<<grid_size, block_size>>>(
        C.data(), A.data(), B.data(), size, op
    );

    return C;
}
    
};