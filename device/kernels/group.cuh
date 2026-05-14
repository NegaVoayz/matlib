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

    template<typename T, typename ReduceOp>
    __global__ void group_reduce_partial_kernel(
        T* __restrict__ output,
        const T* __restrict__ input,
        size_t group_size,
        size_t reduce_size, // for each block: reduce_size --reduce-> 1
        size_t group_blocks,// blocks per group
        ReduceOp op
    ) {
        extern __shared__ T shared_mem[];
        
        size_t group_idx = blockIdx.x / group_blocks;
        size_t region_idx = blockIdx.x % group_blocks;
        size_t group_start = group_idx * group_size;
        size_t block_offset = group_start + reduce_size * region_idx;
        unsigned short thread_id = threadIdx.x;

        size_t active_size = 
            (((region_idx + 1 == group_blocks) ? 
              (group_size - reduce_size * region_idx) : 
              reduce_size) 
              + 1) / 2;
        
        // load and reduce by 2
        if (thread_id < active_size) {
            size_t left_idx = thread_id * 2;
            size_t right_idx = left_idx + 1;
            
            T left_val = input[block_offset + left_idx];
            
            if (right_idx < reduce_size) {
                T right_val = input[block_offset + right_idx];
                shared_mem[thread_id] = op(left_val, right_val);
            } else {
                // 奇数情况：只有一个元素
                shared_mem[thread_id] = left_val;
            }
        }
        __syncthreads();
        
        // tree reduce
        // e.g. 5 -> 3: (0,3) (1,4) (2); 3 -> 2: (0,2) (1); 2 -> 1: (0,1)
        while(active_size > 1) {
            size_t next_size = ((active_size + 1) >> 1);
            if (thread_id < (active_size >> 1)) {
                shared_mem[thread_id] = op(shared_mem[thread_id], shared_mem[next_size + thread_id]);
            }
            active_size = next_size;
            __syncthreads();
        }
        
        if(thread_id == 0) output[blockIdx.x] = shared_mem[0];
    }

} // namespace kernels
