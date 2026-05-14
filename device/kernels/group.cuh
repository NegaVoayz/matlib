#pragma once

namespace matlib::device::kernels {

    template<typename T, typename ReduceOp>
    __global__ void reduce_partial_kernel(
        T* __restrict__ partial,
        const T* __restrict__ input,
        size_t N,
        ReduceOp op
    ) {
        __shared__ T shared_mem[256];
        
        size_t tid = threadIdx.x;
        size_t idx = blockIdx.x * blockDim.x + tid;
        
        // 每个线程加载一个值
        T val = (idx < N) ? input[idx] : op.template init<T>();
        shared_mem[tid] = val;
        __syncthreads();
        
        // 块内归约
        for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                shared_mem[tid] = op(shared_mem[tid], shared_mem[tid + s]);
            }
            __syncthreads();
        }
        
        // 写入 partial 数组
        if (tid == 0) {
            partial[blockIdx.x] = shared_mem[0];
        }
    }
} // namespace kernels
