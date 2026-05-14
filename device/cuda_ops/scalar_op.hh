#pragma once
#include "fwd.hh"
#include "traits.hh"
#include "kernels/elem_wise.cuh"

namespace matlib::device::internal{

template<typename T, typename Derived, typename Op>
void scalar_op_to(MatrixBase<Derived,T>&& mat, const T& c, const Op& op) {
    const size_t size = mat.size();
    
    const size_t block_size = 256;
    const size_t grid_size = (size + block_size - 1) / block_size;
    
    kernels::scalar_op_inplace_kernel<<<grid_size, block_size>>>(
        mat.data(), c, size, op
    );
}

template<typename T, typename Derived, typename Op>
auto scalar_op(const MatrixBase<Derived,T>& src, const T& c, const Op& op) {
    Matrix<T> result(src.dim());

    const size_t size = src.size();
    
    const size_t block_size = 256;
    const size_t grid_size = (size + block_size - 1) / block_size;
    
    kernels::scalar_op_kernel<<<grid_size, block_size>>>(
        result.data(), src.data(), c, size, op
    );

    return result;
}
    
};