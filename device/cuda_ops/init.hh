#pragma once

#include "fwd.hh"
#include "kernels/elem_wise.cuh"

namespace matlib::device::internal{

template<typename T>
void set_rand_normal(Matrix<T>& A, T stddev, unsigned long long seed) {
    const size_t size = A.size();
    
    const size_t block_size = 256;
    const size_t grid_size = (size + block_size - 1) / block_size;
    
    kernels::normal_init_kernel<<<grid_size, block_size>>>(
        A.data(), size, stddev, seed
    );
}

template<typename T>
void set_rand_binary(Matrix<T>& A, T scale, unsigned long long seed) {
    const size_t size = A.size();
    
    const size_t block_size = 256;
    const size_t grid_size = (size + block_size - 1) / block_size;
    
    kernels::binary_init_kernel<<<grid_size, block_size>>>(
        A.data(), size, scale, seed
    );
}

template<typename T, typename Derived>
void set_constant(MatrixBase<Derived, T>& A, T c) {
    const size_t size = A.size();
    
    const size_t block_size = 256;
    const size_t grid_size = (size + block_size - 1) / block_size;
    
    kernels::constant_init_kernel<<<grid_size, block_size>>>(
        A.data(), size, c
    );
}
    
};