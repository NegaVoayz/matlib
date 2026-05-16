#pragma once
#include "common.hh"
#include "matrix_base.hh"
#include "gpu_buffer.hh"

namespace matlib::device {

// Partial indexing - returns View
template<typename Derived, typename T>
template<typename... Args>
MatrixView<T> MatrixBase<Derived,T>::operator()(Args... args) {
    constexpr std::size_t num_args = sizeof...(args);
    const std::size_t rank = dim_.size();
    
    check(num_args <= rank, "Too many indices for matrix rank");

    Shape new_dims;
    Shape new_strides;
    std::size_t offset = 0;
    std::size_t total_size = 1;
    
    // Contiguity tracking: 
    // In Column-Major, we start with expected_stride = 1.
    // If a dimension's stride matches the expected_stride, it remains contiguous.
    bool new_is_contiguous = this->is_contiguous_;
    std::size_t expected_stride = 1;

    // Arguments are aligned to the right. 
    // If Rank=3 (X,Y,Z) and args is (z_idx), args_start_dim = 2 (Z).
    std::size_t args_start_dim = rank - num_args;

    // 1. Process implicit "All" for the leftmost dimensions (not covered by args)
    for (std::size_t i = 0; i < args_start_dim; ++i) {
        new_dims.push_back(dim_[i]);
        new_strides.push_back(stride_[i]);
        total_size *= dim_[i];
        
        if (new_is_contiguous) {
            if (stride_[i] != expected_stride) new_is_contiguous = false;
            else expected_stride *= dim_[i];
        }
    }

    // 2. Process the provided arguments using a Template Lambda and Fold Expression
    auto process_args = [&]<std::size_t... Is>(std::index_sequence<Is...>, auto&&... packed_args) {
        
        // Helper lambda to process a single argument
        auto handle_arg = [&](std::size_t arg_idx, auto&& arg) {
            std::size_t dim_idx = args_start_dim + arg_idx;
            using ArgT = std::remove_cvref_t<decltype(arg)>;

            if constexpr (std::is_integral_v<ArgT>) {
                // Scalar Index: Collapses dimension to 1
                check(static_cast<std::size_t>(arg) < dim_[dim_idx], "Index out of bounds");
                
                offset += static_cast<std::size_t>(arg) * stride_[dim_idx];
                new_dims.push_back(1);
                new_strides.push_back(stride_[dim_idx]);
                // expected_stride does not multiply by 1 here because we check 
                // contiguity based on the next "active" dimension's stride.
            }
            else if constexpr (std::is_same_v<ArgT, Range>) {
                // Range Index: Partial slice
                check(arg.start < arg.end && arg.end <= dim_[dim_idx], "Invalid range slice");
                
                offset += arg.start * stride_[dim_idx];
                std::size_t len = arg.end - arg.start;
                new_dims.push_back(len);
                new_strides.push_back(stride_[dim_idx]);
                total_size *= len;

                if (new_is_contiguous) {
                    if (stride_[dim_idx] != expected_stride) new_is_contiguous = false;
                    else expected_stride *= len;
                }
            }
            else if constexpr (std::is_same_v<ArgT, AllType>) {
                // "All" Placeholder: Keeps dimension as is
                new_dims.push_back(dim_[dim_idx]);
                new_strides.push_back(stride_[dim_idx]);
                total_size *= dim_[dim_idx];

                if (new_is_contiguous) {
                    if (stride_[dim_idx] != expected_stride) new_is_contiguous = false;
                    else expected_stride *= dim_[dim_idx];
                }
            }
        };

        // Unpack and handle each argument
        (handle_arg(Is, std::forward<decltype(packed_args)>(packed_args)), ...);
    };

    // Execute the lambda with the index sequence
    process_args(std::index_sequence_for<Args...>{}, std::forward<Args>(args)...);

    // 3. Create the view pointing to the sub-memory
    auto base_ptr = data();
    size_t new_size = new_is_contiguous ? total_size : (this->size() - offset);
    internal::GPUSpan<T> sub_span(base_ptr + offset, new_size);

    return MatrixView<T>(
        new_dims, 
        new_strides, 
        total_size, 
        new_is_contiguous,
        sub_span
    );
}

// Partial indexing - returns View
template<typename Derived, typename T>
template<typename... Args>
MatrixView<const T> MatrixBase<Derived,T>::operator()(Args... args) const {
    constexpr std::size_t num_args = sizeof...(args);
    const std::size_t rank = dim_.size();
    
    check(num_args <= rank, "Too many indices for matrix rank");

    Shape new_dims;
    Shape new_strides;
    std::size_t offset = 0;
    std::size_t total_size = 1;
    
    // Contiguity tracking: 
    // In Column-Major, we start with expected_stride = 1.
    // If a dimension's stride matches the expected_stride, it remains contiguous.
    bool new_is_contiguous = this->is_contiguous_;
    std::size_t expected_stride = 1;

    // Arguments are aligned to the right. 
    // If Rank=3 (X,Y,Z) and args is (z_idx), args_start_dim = 2 (Z).
    std::size_t args_start_dim = rank - num_args;

    // 1. Process implicit "All" for the leftmost dimensions (not covered by args)
    for (std::size_t i = 0; i < args_start_dim; ++i) {
        new_dims.push_back(dim_[i]);
        new_strides.push_back(stride_[i]);
        total_size *= dim_[i];
        
        if (new_is_contiguous) {
            if (stride_[i] != expected_stride) new_is_contiguous = false;
            else expected_stride *= dim_[i];
        }
    }

    // 2. Process the provided arguments using a Template Lambda and Fold Expression
    auto process_args = [&]<std::size_t... Is>(std::index_sequence<Is...>, auto&&... packed_args) {
        
        // Helper lambda to process a single argument
        auto handle_arg = [&](std::size_t arg_idx, auto&& arg) {
            std::size_t dim_idx = args_start_dim + arg_idx;
            using ArgT = std::remove_cvref_t<decltype(arg)>;

            if constexpr (std::is_integral_v<ArgT>) {
                // Scalar Index: Collapses dimension to 1
                check(static_cast<std::size_t>(arg) < dim_[dim_idx], "Index out of bounds");
                
                offset += static_cast<std::size_t>(arg) * stride_[dim_idx];
                new_dims.push_back(1);
                new_strides.push_back(stride_[dim_idx]);
                // expected_stride does not multiply by 1 here because we check 
                // contiguity based on the next "active" dimension's stride.
            }
            else if constexpr (std::is_same_v<ArgT, Range>) {
                // Range Index: Partial slice
                check(arg.start < arg.end && arg.end <= dim_[dim_idx], "Invalid range slice");
                
                offset += arg.start * stride_[dim_idx];
                std::size_t len = arg.end - arg.start;
                new_dims.push_back(len);
                new_strides.push_back(stride_[dim_idx]);
                total_size *= len;

                if (new_is_contiguous) {
                    if (stride_[dim_idx] != expected_stride) new_is_contiguous = false;
                    else expected_stride *= len;
                }
            }
            else if constexpr (std::is_same_v<ArgT, AllType>) {
                // "All" Placeholder: Keeps dimension as is
                new_dims.push_back(dim_[dim_idx]);
                new_strides.push_back(stride_[dim_idx]);
                total_size *= dim_[dim_idx];

                if (new_is_contiguous) {
                    if (stride_[dim_idx] != expected_stride) new_is_contiguous = false;
                    else expected_stride *= dim_[dim_idx];
                }
            }
        };

        // Unpack and handle each argument
        (handle_arg(Is, std::forward<decltype(packed_args)>(packed_args)), ...);
    };

    // Execute the lambda with the index sequence
    process_args(std::index_sequence_for<Args...>{}, std::forward<Args>(args)...);

    // 3. Create the view pointing to the sub-memory
    auto base_ptr = data();
    size_t new_size = new_is_contiguous ? total_size : (this->size() - offset);
    internal::GPUSpan<const T> sub_span(base_ptr + offset, new_size);

    return MatrixView<const T>(
        new_dims, 
        new_strides, 
        total_size, 
        new_is_contiguous,
        sub_span
    );
}
    
}