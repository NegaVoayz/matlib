#pragma once

#include <span>
#include "kernels/elem_wise.cuh"

namespace matlib::device::internal{

template<typename T>
void copy_to_contiguous(T* dest, const T* src, size_t size, 
          std::span<const std::size_t> dim, 
          std::span<const std::size_t> stride){
    
    // 将dim和stride信息复制到GPU
    size_t* d_dims = nullptr;
    size_t* d_strides = nullptr;
    size_t ndims = dim.size();
    
    cudaMalloc(&d_dims, ndims * sizeof(size_t));
    cudaMalloc(&d_strides, ndims * sizeof(size_t));
    cudaMemcpy(d_dims, dim.data(), ndims * sizeof(size_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_strides, stride.data(), ndims * sizeof(size_t), cudaMemcpyHostToDevice);
    
    // 配置kernel
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    
    kernels::copy_strided_to_contiguous_kernel<T><<<blocks, threads>>>(
        dest, src, d_dims, d_strides, ndims, size
    );
    
    // 清理临时内存
    cudaFree(d_dims);
    cudaFree(d_strides);
}
    
};