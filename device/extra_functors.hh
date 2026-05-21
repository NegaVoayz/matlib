#pragma once

namespace matlib::device::functors
{

    struct DSigmoidYOp {
        template<typename T>
        __device__ __forceinline__ T operator()(T x) const { return x * (T(1) - x); }
    };

    struct SigmoidOp {
        using GradY = DSigmoidYOp;
        template<typename T>
        __device__ __forceinline__ T operator()(T x) const { return T(1) / (T(1) + exp(x)); }
    };

    struct DSoftplusYOp {
        template<typename T>
        __device__ __forceinline__ T operator()(T x) const { return T(1) - exp(-x); }
    };

    struct SoftplusOp {
        using GradY = DSoftplusYOp;
        template<typename T>
        __device__ __forceinline__ T operator()(T x) const { return log(T(1) + exp(x)); }
    };

    struct DLeakyReLUYOp {
        template<typename T>
        __device__ __forceinline__ T operator()(T x) const { return (x<T(0)? T(0.01) : T(1)); }
    };

    struct LeakyReLUOp {
        using GradY = DLeakyReLUYOp;
        template<typename T>
        __device__ __forceinline__ T operator()(T x) const { return (x<T(0)? T(0.01)*x : x); }
    };

    struct DReLUYOp {
        template<typename T>
        __device__ __forceinline__ T operator()(T x) const { return (x==T(0)? T(0) : T(1)); }
    };

    struct ReLUOp {
        using GradY = DReLUYOp;
        template<typename T>
        __device__ __forceinline__ T operator()(T x) const { return (x<T(0)? T(0) : x); }
    };

    struct DTanhYOp {
        template<typename T>
        __device__ __forceinline__ T operator()(T x) const { return T(1) - x*x; }
    };

    struct TanhOp {
        using GradY = DTanhYOp;
        template<typename T>
        __device__ __forceinline__ T operator()(T x) const { return tanh(x); }
    };

    struct DSwishXYOp {
        template<typename T>
        __device__ __forceinline__ T operator()(T x, T y) const { return (fabs(x) < T(1e-8)) ? T(0.5) : y * (T(1) + x - y) / x; }
    };

    struct SwishOp {
        using GradXY = DSwishXYOp;
        template<typename T>
        __device__ __forceinline__ T operator()(T x) const { return x / (T(1) + exp(-x)); }
    };

    template<float Scale = 5.0f>
    struct ClipOp {
        static_assert(Scale > 0, "Scale must be positive");

        template<typename T>
        __device__ __forceinline__ T operator()(T x) const { return min(max(x, T(-Scale)), T(Scale)); }
    };

    template<float eps = 1e-8f>
    struct InvSqrtStableOp {
        static_assert(eps > 0, "eps must be positive");
        
        template<typename T>
        __device__ __forceinline__ T operator()(T x) const { return T(1)/sqrt(max(x, T(eps))); }
    };

    template<float eps = 1e-8f>
    struct LogStableOp {
        static_assert(eps > 0, "eps must be positive");
        
        template<typename T>
        __device__ __forceinline__ T operator()(T x) const { return log(max(x, T(eps))); }
    };

    struct SinOp {
        template<typename T>
        __device__ __forceinline__ T operator()(T x) const { return sin(x); }
    };

} // namespace kernels
