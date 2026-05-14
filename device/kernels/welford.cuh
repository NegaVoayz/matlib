#pragma once

namespace matlib::device::kernels {

    // Welford 算法状态
    template<typename T>
    struct WelfordState {
        T mean;
        T m2;  // 平方和累加器
        size_t count;
    };

    // 单线程 Welford 更新
    template<typename T>
    __device__ __forceinline__ WelfordState<T> welford_update(
        WelfordState<T> state,
        T x
    ) {
        state.count++;
        T delta = x - state.mean;
        state.mean += delta / state.count;
        state.m2 += delta * (x - state.mean);
        return state;
    }

    // 合并两个 Welford 状态（用于归约）
    template<typename T>
    __device__ __forceinline__ WelfordState<T> welford_merge(
        WelfordState<T> a,
        WelfordState<T> b
    ) {
        if (a.count == 0) return b;
        if (b.count == 0) return a;
        
        T total_count = a.count + b.count;
        T delta = b.mean - a.mean;
        
        T mean = a.mean + delta * b.count / total_count;
        
        // 合并 m2: m2 = m2_a + m2_b + delta^2 * n_a * n_b / (n_a + n_b)
        T m2 = a.m2 + b.m2 + delta * delta * a.count * b.count / total_count;
        
        return {mean, m2, total_count};
    }

    // Welford Kernel：每个 block 计算局部状态
    template<typename T>
    __global__ void welford_partial_kernel(
        WelfordState<T>* __restrict__ partial,
        const T* __restrict__ input,
        size_t N
    ) {
        __shared__ WelfordState<T> shared_state[256];
        
        size_t tid = threadIdx.x;
        size_t idx = blockIdx.x * blockDim.x + tid;
        
        // 初始化局部状态
        WelfordState<T> local_state = {T(0), T(0), 0};
        
        // 每个线程处理多个元素（跨步访问）
        for (size_t i = idx; i < N; i += blockDim.x * gridDim.x) {
            local_state = welford_update(local_state, input[i]);
        }
        
        // 存入共享内存
        shared_state[tid] = local_state;
        __syncthreads();
        
        // 块内归约（树形合并）
        for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                shared_state[tid] = welford_merge(
                    shared_state[tid],
                    shared_state[tid + s]
                );
            }
            __syncthreads();
        }
        
        // 输出 block 结果
        if (tid == 0) {
            partial[blockIdx.x] = shared_state[0];
        }
    }

    // 最终归约 kernel（合并 partial 结果）
    template<typename T>
    __global__ void welford_final_kernel(
        T* __restrict__ mean,
        T* __restrict__ variance,
        const WelfordState<T>* __restrict__ partial,
        size_t num_blocks
    ) {
        __shared__ WelfordState<T> shared_state[256];
        
        size_t tid = threadIdx.x;
        
        // 加载 partial 结果到共享内存
        WelfordState<T> local_state = {T(0), T(0), 0};
        for (size_t i = tid; i < num_blocks; i += blockDim.x) {
            local_state = welford_merge(local_state, partial[i]);
        }
        
        shared_state[tid] = local_state;
        __syncthreads();
        
        // 归约
        for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                shared_state[tid] = welford_merge(
                    shared_state[tid],
                    shared_state[tid + s]
                );
            }
            __syncthreads();
        }
        
        // 输出最终结果
        if (tid == 0 && num_blocks > 0) {
            WelfordState<T> result = shared_state[0];
            mean[0] = result.mean;
            variance[0] = result.m2 / result.count;  // 总体方差
            // 如果是样本方差：result.m2 / (result.count - 1)
        }
    }

} // namespace kernels