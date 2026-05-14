#pragma once
#include "fwd.hh"
#include "gpu_buffer.hh"
#include "kernels/group.cuh"

namespace matlib::device::internal{

// 完整归约（多级）
template<typename T, typename Derived, typename ReduceOp>
T reduce(const MatrixBase<Derived,T>& input, const ReduceOp& op) {
    size_t N = input.size();
    
    if (N == 0) return op.template init<T>();
    
    constexpr size_t block_size = 256;
    size_t num_blocks = (N + block_size - 1) / block_size;
    
    // 分配 partial 数组
    GPUBuffer<T> partial(num_blocks);
    
    // 第一级：每个 block 归约
    kernels::reduce_partial_kernel<<<num_blocks, block_size>>>(
        partial.data(), input.data(), N, op
    );
    
    // 后续级别：继续归约直到只剩一个值
    while (num_blocks > 1) {
        size_t new_num_blocks = (num_blocks + block_size - 1) / block_size;
        GPUBuffer<T> new_partial(new_num_blocks);
        
        kernels::reduce_partial_kernel<<<new_num_blocks, block_size>>>(
            new_partial.data(), partial.data(), num_blocks, op
        );
        
        partial = std::move(new_partial);
        num_blocks = new_num_blocks;
    }
    
    // 拷贝结果
    T result;
    cudaMemcpy(&result, partial.data(), sizeof(T), cudaMemcpyDeviceToHost);
    return result;
}
    
};