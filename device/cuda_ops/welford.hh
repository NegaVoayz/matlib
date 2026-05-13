#pragma once
#include "matrix_base.hh"
#include "gpu_buffer.hh"
#include "kernels/welford.cuh"

namespace matlib::device::internal{

template<typename T, typename Derived, typename ReduceOp>
std::pair<T, T> mean_and_variance_welford(const MatrixBase<Derived,T>& input) {
    size_t N = input.size();
    
    if (N == 0) {
        return {T(0), T(0)};
    }
    
    constexpr size_t block_size = 256;
    size_t num_blocks = (N + block_size - 1) / block_size;
    
    // 分配 partial 数组
    GPUBuffer<kernels::WelfordState<T>> partial(num_blocks);
    
    // 第一级：每个 block 计算局部统计量
    kernels::welford_partial_kernel<<<num_blocks, block_size>>>(
        partial.data(),
        input.data(),
        N
    );
    
    // 第二级：归并 partial 结果
    constexpr size_t final_block_size = 256;
    size_t final_num_blocks = 1;
    
    GPUBuffer<T> mean(1);
    GPUBuffer<T> variance(1);
    
    kernels::welford_final_kernel<<<final_num_blocks, final_block_size>>>(
        mean.data(),
        variance.data(),
        partial.data(),
        num_blocks
    );
    
    // 拷贝结果
    T h_mean, h_var;
    cudaMemcpy(&h_mean, mean.data(), sizeof(T), cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_var, variance.data(), sizeof(T), cudaMemcpyDeviceToHost);
    
    return {h_mean, h_var};
}
    
};