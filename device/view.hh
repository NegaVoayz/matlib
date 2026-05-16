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

    using Base::is_contiguous;
    using Base::operator=;
};

template<typename T>
class MatrixViewConst : public MatrixBase<MatrixViewConst<T>, T> {
public:
    using value_type = T;
    using Base = MatrixBase<MatrixViewConst<T>, T>;
private:
    template<typename Derived, typename U>
    friend class MatrixBase;

    internal::GPUSpan<const T> data_;
    
    template<typename Derived>
    MatrixViewConst(const MatrixBase<Derived,T>& origin) : Base(origin), data_(origin.span()) {}

    template<typename Derived>
    MatrixViewConst(const MatrixBase<Derived,T>& origin, const Shape& dim, const Shape& stride, const std::size_t size, const bool is_contiguous) 
        : Base(dim, stride, size, is_contiguous), data_(origin.span()) {}

    template<typename Derived>
    MatrixViewConst(const MatrixBase<Derived,T>& origin, Shape&& dim, Shape&& stride, const std::size_t size, const bool is_contiguous) noexcept 
        : Base(std::move(dim), std::move(stride), size, is_contiguous), data_(origin.span()) {}

    MatrixViewConst(const Shape& dim, const Shape& stride, 
               const std::size_t size, const bool is_contiguous, internal::GPUSpan<const T> data) 
        : Base(dim, stride, size, is_contiguous), data_(data) {}

    MatrixViewConst(Shape&& dim, Shape&& stride, 
               const std::size_t size, const bool is_contiguous, internal::GPUSpan<const T> data) noexcept 
        : Base(std::move(dim), std::move(stride), size, is_contiguous), data_(data) {}
public:
    internal::GPUSpan<const T> span() const noexcept { return data_; }
    const T* data() const noexcept { return data_.data();} 
};

}