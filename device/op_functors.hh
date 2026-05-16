#pragma once

namespace matlib::device::functors
{
    template<typename BinaryOp>
    struct Swapped {
        BinaryOp op;
        constexpr Swapped() requires std::is_default_constructible_v<BinaryOp> 
            : op{} {}
        
        constexpr explicit Swapped(BinaryOp const& o) : op(o) {}
        constexpr explicit Swapped(BinaryOp&& o) noexcept : op(std::move(o)) {}

        template<typename T>
        __device__ __forceinline__ T operator()(T a, T b) const { return op(b, a); }
    };

    struct AddOp {
        template<typename T>
        __device__ __forceinline__ T operator()(T a, T b) const { return a + b; }
    };

    struct SubOp {
        template<typename T>
        __device__ __forceinline__ T operator()(T a, T b) const { return a - b; }
    };

    struct MulOp {
        template<typename T>
        __device__ __forceinline__ T operator()(T a, T b) const { return a * b; }
    };

    struct DivOp {
        template<typename T>
        __device__ __forceinline__ T operator()(T a, T b) const { return a / b; }
    };

    struct AddReduceOp {
        template<typename T>
        __device__ __forceinline__ T init() const { return T(0); }
        
        template<typename T>
        __device__ __forceinline__ T operator()(T acc, T val) const { return acc + val; }
        
        template<typename T>
        __device__ __forceinline__ T finalize(T acc) const { return acc; }
    };

    struct MaxReduceOp {
        template<typename T>
        __device__ __forceinline__ T init() const { return -INFINITY; }
        
        template<typename T>
        __device__ __forceinline__ T operator()(T acc, T val) const { return max(acc, val); }
        
        template<typename T>
        __device__ __forceinline__ T finalize(T acc) const { return acc; }
    };

    struct MinReduceOp {
        template<typename T>
        __device__ __forceinline__ T init() const { return INFINITY; }
        
        template<typename T>
        __device__ __forceinline__ T operator()(T acc, T val) const { return min(acc, val); }
        
        template<typename T>
        __device__ __forceinline__ T finalize(T acc) const { return acc; }
    };

    struct AbsOp {
        template<typename T>
        __device__ __forceinline__ T operator()(T x) const { return x < 0 ? -x : x; }
    };

    struct SquareOp {
        template<typename T>
        __device__ __forceinline__ T operator()(T x) const { return x * x; }
    };

    struct SqrtOp {
        template<typename T>
        __device__ __forceinline__ T operator()(T x) const { return sqrt(x); }
    };

    struct ExpOp {
        template<typename T>
        __device__ __forceinline__ T operator()(T x) const { return exp(x); }
    };

    struct LogOp {
        template<typename T>
        __device__ __forceinline__ T operator()(T x) const { return log(x); }
    };

    struct NegateOp {
        template<typename T>
        __device__ __forceinline__ T operator()(T x) const { return -x; }
    };

    struct ReciprocalOp {
        template<typename T>
        __device__ __forceinline__ T operator()(T x) const { return T(1) / x; }
    };

} // namespace kernels