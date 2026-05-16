#pragma once
#include "matrix_base.hh"
#include "gpu_buffer.hh"

namespace matlib::device {

template<typename T>
class MatrixView : public MatrixBase<MatrixView<T>, T> {
public:
    using value_type = T;
    using Base = MatrixBase<MatrixView<T>, T>;
private:
    template<typename Derived, typename U>
    friend class MatrixBase;

    internal::GPUSpan<T> data_;
    
    template<typename Derived>
    MatrixView(MatrixBase<Derived,T>& origin) : Base(origin), data_(origin.span()) {}

    template<typename Derived>
    MatrixView(MatrixBase<Derived,T>& origin, const Shape& dim, const Shape& stride, const std::size_t size, const bool is_contiguous) 
        : Base(dim, stride, size, is_contiguous), data_(origin.span()) {}

    template<typename Derived>
    MatrixView(MatrixBase<Derived,T>& origin, Shape&& dim, Shape&& stride, const std::size_t size, const bool is_contiguous) noexcept 
        : Base(std::move(dim), std::move(stride), size, is_contiguous), data_(origin.span()) {}

    MatrixView(const Shape& dim, const Shape& stride, 
               const std::size_t size, const bool is_contiguous, internal::GPUSpan<T> data) 
        : Base(dim, stride, size, is_contiguous), data_(data) {}

    MatrixView(Shape&& dim, Shape&& stride, 
               const std::size_t size, const bool is_contiguous, internal::GPUSpan<T> data) noexcept 
        : Base(std::move(dim), std::move(stride), size, is_contiguous), data_(data) {}
public:
    internal::GPUSpan<T> span() noexcept { return data_; }
    internal::GPUSpan<const T> span() const noexcept { return internal::GPUSpan<const T>(data_.data(), data_.size()); }
    T* data() noexcept { return data_.data(); }
    const T* data()  const noexcept { return data_.data();} 

    template<MatrixType MatB>
    requires std::convertible_to<typename MatB::value_type, T>
    void copy_from(const MatB& other) {
        check(is_contiguous(), "copy_from() requires contiguity.");

        if(other.is_contiguous()) {
            copy_from(Matrix<T>(other));
            return;
        }
        auto src = other.span();
        cudaMemcpy(data_.data(), src.data(), 
                data_.size() * sizeof(T), 
                cudaMemcpyDeviceToDevice);
    }

    using Base::is_contiguous;
    using Base::operator=;
};

template<typename T>
class MatrixView<const T> : public MatrixBase<MatrixView<const T>, const T> {
public:
    using value_type = const T;
    using Base = MatrixBase<MatrixView<const T>, const T>;
private:
    template<typename Derived, typename U>
    friend class MatrixBase;

    internal::GPUSpan<const T> data_;
    
    template<typename Derived>
    MatrixView(const MatrixBase<Derived,T>& origin) : Base(origin), data_(origin.span()) {}

    template<typename Derived>
    MatrixView(const MatrixBase<Derived,T>& origin, const Shape& dim, const Shape& stride, const std::size_t size, const bool is_contiguous) 
        : Base(dim, stride, size, is_contiguous), data_(origin.span()) {}

    template<typename Derived>
    MatrixView(const MatrixBase<Derived,T>& origin, Shape&& dim, Shape&& stride, const std::size_t size, const bool is_contiguous) noexcept 
        : Base(std::move(dim), std::move(stride), size, is_contiguous), data_(origin.span()) {}

    MatrixView(const Shape& dim, const Shape& stride, 
               const std::size_t size, const bool is_contiguous, internal::GPUSpan<const T> data) 
        : Base(dim, stride, size, is_contiguous), data_(data) {}

    MatrixView(Shape&& dim, Shape&& stride, 
               const std::size_t size, const bool is_contiguous, internal::GPUSpan<const T> data) noexcept 
        : Base(std::move(dim), std::move(stride), size, is_contiguous), data_(data) {}
public:
    internal::GPUSpan<const T> span() const noexcept { return data_; }
    const T* data() const noexcept { return data_.data();} 
};

}