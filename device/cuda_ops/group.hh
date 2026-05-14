#pragma once
#include "fwd.hh"
#include "common.hh"
#include "error.hh"
#include "gpu_buffer.hh"
#include "kernels/group.cuh"

namespace matlib::device::internal{

// 完整归约（多级）
template<typename T, typename Derived, typename ReduceOp>
T reduce(const MatrixBase<Derived,T>& input, const ReduceOp& op) {
    check(input.is_contiguous(), "reduce operation requires contiguity");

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

// partial group reduce kernel caller
template<typename T, typename ReduceOp>
void launch_partial_reduce(
    GPUSpan<T> output,
    GPUSpan<const T> input,
    size_t num_groups,
    size_t group_size,
    size_t reduce_size,
    const ReduceOp& op
) {
    check(reduce_size <= 512, "reduce_size for partial reduce kernel should be <= 512");
    size_t group_blocks = (group_size + reduce_size - 1) / reduce_size;
    size_t active_size = (reduce_size + 1) / 2;
    size_t block_size = active_size;
    size_t shared_mem_bytes = active_size * sizeof(T);
    
    kernels::group_reduce_partial_kernel<<<num_groups * group_blocks, 
                                            block_size, 
                                            shared_mem_bytes>>>(
        output.data(),
        input.data(),
        group_size,
        reduce_size,
        group_blocks,
        op
    );
}

// multi-reduce main
template<typename T, typename ReduceOp>
void group_reduce_iterative(
    GPUSpan<T> output,
    GPUSpan<const T> input,
    const ReduceOp& op
) {
    constexpr size_t MAX_REDUCE_SIZE = 512;
    size_t num_groups = output.size();
    size_t group_size = input.size() / num_groups;

    check(input.size() % output.size() == 0, "groups must be same in size");

    // too small, one shot
    if(group_size <= MAX_REDUCE_SIZE) {
        launch_partial_reduce(output, input, num_groups, 
                            group_size, group_size, op);
        return;
    }

    size_t current_group_size = group_size;
    
    GPUBuffer<T> current{};

    // initialize current buffer
    {
        size_t reduce_size = MAX_REDUCE_SIZE;
        size_t group_blocks = (current_group_size + reduce_size - 1) / reduce_size;
        size_t partial_count = num_groups * group_blocks;
        
        current = GPUBuffer<T>(partial_count);
        launch_partial_reduce(current.span(), input, num_groups, 
                              current_group_size, reduce_size, op);
        
        current_group_size = group_blocks;
    }
    
    while (current_group_size > MAX_REDUCE_SIZE) {
        size_t reduce_size = MAX_REDUCE_SIZE;
        size_t group_blocks = (current_group_size + reduce_size - 1) / reduce_size;
        size_t partial_count = num_groups * group_blocks;
        
        GPUBuffer<T> next(partial_count);
        launch_partial_reduce(next.span(), current.cspan(), num_groups, 
                              current_group_size, reduce_size, op);
        
        current = std::move(next);
        current_group_size = group_blocks;
    }
    
    // last stage
    launch_partial_reduce(output, current.cspan(), num_groups, 
                          current_group_size, current_group_size, op);
    return;
}

// 树形归约（多级）
template<typename T, typename Derived, typename ReduceOp>
Matrix<T> group_reduce(const MatrixBase<Derived,T>& input, const size_t flatten_cnt, const ReduceOp& op) {
    check(input.is_contiguous(), "reduce operation requires contiguity");
    check(input.size() != 0, "unable to reduce empty matrix");
    check(flatten_cnt <= input.dim().size(), "flatten_cnt too large");

    if(flatten_cnt == 0) { return input.copy(); }

    // contiguous, right?
    size_t group_size = flatten_cnt == input.dim().size() ? input.size() : input.stride()[flatten_cnt];

    Shape ans_dim;
    ans_dim.reserve(input.dim().size() - flatten_cnt);
    for(size_t i=flatten_cnt; i<input.dim().size(); ++i)
        ans_dim.push_back(input.dim()[i]);
    if(ans_dim.empty()) ans_dim.push_back(1);
    Matrix<T> result(ans_dim);

    group_reduce_iterative(result.span(), input.span(), op);

    return result;
}
    
};