#pragma once

#include <curand_kernel.h>

namespace matlib::device::kernels
{
    template<typename T, typename Op>
    __global__ void broadcast_inplace_kernel(
        T* __restrict__ dst,
        const T* __restrict__ src,
        size_t dst_size,
        size_t src_size,
        Op op
    ) {
        size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= dst_size) return;
        
        // op 会被内联，无函数调用开销
        dst[idx] = op(dst[idx], src[idx % src_size]);
    }

    template<typename T, typename Op>
    __global__ void broadcast_kernel(
        T* __restrict__ c,
        const T* __restrict__ a,
        const T* __restrict__ b,
        size_t sizeA,
        size_t sizeB,
        Op op
    ) {
        size_t idx = threadIdx.x + blockIdx.x * blockDim.x;
        if (idx >= sizeA) return;
        
        c[idx] = op(a[idx], b[idx % sizeB]);
    }

    // 通用的 reduce 操作：c[i] = sum_{k} binary_op(b[i + stride*k], a[i])
    template<typename T, typename ReduceOp, typename BinaryOp>
    __global__ void strided_binary_reduce_inplace_kernel(
        T* __restrict__ a,
        const T* __restrict__ b,
        size_t small_size,
        size_t stride,
        size_t repeat,
        ReduceOp reduce_op,
        BinaryOp binary_op
    ) {
        size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= small_size) return;
        
        T accum = reduce_op.template init<T>();
        T a_val = a[idx];
        size_t b_idx = idx;
        
        for (size_t k = 0; k < repeat; ++k) {
            T val = binary_op(a_val, b[b_idx]);
            accum = reduce_op(accum, val);
            b_idx += stride;
        }
        
        a[idx] = reduce_op.template finalize<T>(accum);
    }

    template<typename T, typename ReduceOp, typename BinaryOp>
    __global__ void strided_binary_reduce_kernel(
        T* __restrict__ c,
        const T* __restrict__ a,
        const T* __restrict__ b,
        size_t small_size,
        size_t stride,
        size_t repeat,
        ReduceOp reduce_op,
        BinaryOp binary_op
    ) {
        size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= small_size) return;
        
        T accum = reduce_op.template init<T>();
        T a_val = a[idx];
        size_t b_idx = idx;
        
        for (size_t k = 0; k < repeat; ++k) {
            T val = binary_op(b[b_idx], a_val);
            accum = reduce_op(accum, val);
            b_idx += stride;
        }
        
        c[idx] = reduce_op.template finalize<T>(accum);
    }

    // 通用的 reduce 操作：c[i] = sum_{k} binary_op(b[i + stride*k], a[i])
    template<typename T, typename ReduceOp, typename BinaryOp>
    __global__ void strided_reduce_binary_inplace_kernel(
        T* __restrict__ a,
        const T* __restrict__ b,
        size_t small_size,
        size_t stride,
        size_t repeat,
        ReduceOp reduce_op,
        BinaryOp binary_op
    ) {
        size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= small_size) return;
        
        T accum = reduce_op.template init<T>();
        size_t b_idx = idx;
        
        for (size_t k = 0; k < repeat; ++k) {
            accum = reduce_op(accum, b[b_idx]);
            b_idx += stride;
        }
        accum = reduce_op.template finalize<T>(accum);
        
        a[idx] = binary_op(a[idx], accum);
    }

    template<typename T, typename ReduceOp, typename BinaryOp>
    __global__ void strided_reduce_binary_kernel(
        T* __restrict__ c,
        const T* __restrict__ a,
        const T* __restrict__ b,
        size_t small_size,
        size_t stride,
        size_t repeat,
        ReduceOp reduce_op,
        BinaryOp binary_op
    ) {
        size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= small_size) return;
        
        T accum = reduce_op.template init<T>();
        size_t b_idx = idx;
        
        for (size_t k = 0; k < repeat; ++k) {
            accum = reduce_op(accum, b[b_idx]);
            b_idx += stride;
        }
        accum = reduce_op.template finalize<T>(accum);
        
        c[idx] = binary_op(a[idx], accum);
    }

    template<typename T, typename MapOp>
    __global__ void map_kernel(
        T* __restrict__ output,
        const T* __restrict__ input,
        size_t N,
        MapOp op
    ) {
        size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= N) return;
        
        output[idx] = op(input[idx]);
    }

    template<typename T, typename MapOp>
    __global__ void map_inplace_kernel(
        T* __restrict__ data,
        size_t N,
        MapOp op
    ) {
        size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= N) return;
        
        data[idx] = op(data[idx]);
    }
    
    template<typename T, typename BinaryOp>
    __global__ void map_binary_kernel(
        T* __restrict__ c,
        const T* __restrict__ a,
        const T* __restrict__ b,
        size_t N,
        BinaryOp op
    ) {
        size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= N) return;
        
        c[idx] = op(a[idx], b[idx]);
    }

    template<typename T, typename BinaryOp>
    __global__ void map_binary_inplace_kernel(
        T* __restrict__ a,
        const T* __restrict__ b,
        size_t N,
        BinaryOp op
    ) {
        size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= N) return;
        
        a[idx] = op(a[idx], b[idx]);
    }
    
    template<typename T, typename Op>
    __global__ void scalar_op_kernel(
        T* __restrict__ output,
        const T* __restrict__ input,
        T scalar,
        size_t N,
        Op op
    ) {
        size_t idx = threadIdx.x + blockIdx.x * blockDim.x;
        if (idx >= N) return;
        output[idx] = op(input[idx], scalar);
    }

    template<typename T, typename Op>
    __global__ void scalar_op_inplace_kernel(
        T* __restrict__ data,
        T scalar,
        size_t N,
        Op op
    ) {
        size_t idx = threadIdx.x + blockIdx.x * blockDim.x;
        if (idx >= N) return;
        data[idx] = op(data[idx], scalar);
    }

    template<typename T>
    __global__ void normal_init_kernel(T* data, size_t size, T stddev, unsigned long long seed) {
        size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= size) return;
        
        curandState state;
        curand_init(seed, idx, 0, &state);
        data[idx] = curand_normal(&state) * stddev;
    }

    template<typename T>
    __global__ void binary_init_kernel(T* data, size_t size, T scale, unsigned long long seed) {
        size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= size) return;
        
        curandState state;
        curand_init(seed, idx, 0, &state);
        data[idx] = curand_uniform(&state) > T(0.5) ? scale : -scale;
    }

    template<typename T>
    __global__ void constant_init_kernel(T* dest, size_t size, T c) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < size) dest[idx] = c;
    }

    template<typename T>
    __global__ void copy_strided_to_contiguous_kernel(
        T* dst,
        const T* src,
        const size_t* dims,
        const size_t* strides,
        size_t ndims,
        size_t total_size
    ) {
        size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= total_size) return;
        
        // 将线性索引idx转换为多维坐标，再计算源内存中的物理偏移
        size_t src_offset = 0;
        size_t remaining = idx;
        
        // 从最内层维度开始计算
        for (int d = ndims - 1; d >= 0; --d) {
            size_t dim_size = dims[d];
            size_t coord = remaining % dim_size;
            src_offset += coord * strides[d];
            remaining /= dim_size;
        }
        
        dst[idx] = src[src_offset];
    }
} // namespace kernels
