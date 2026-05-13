#pragma once
#include "matrix_base.hh"

namespace matlib::host {

template<typename T>
class MatrixView : public MatrixBase<MatrixView<T>, T> {
public:
    using value_type = T;
    using Base = MatrixBase<MatrixView<T>, T>;
private:
    template<typename Derived, typename U>
    friend class MatrixBase;

    std::span<T> data_;
    
    template<typename Derived>
    MatrixView(MatrixBase<Derived,T>& origin) : Base(origin), data_(origin.data().begin(), origin.data().end()) {}

    template<typename Derived>
    MatrixView(MatrixBase<Derived,T>& origin, const Shape& dim, const Shape& stride, const std::size_t size, const bool is_contiguous) 
        : Base(dim, stride, size, is_contiguous), data_(origin.data().begin(), origin.data().end()) {}

    template<typename Derived>
    MatrixView(MatrixBase<Derived,T>& origin, Shape&& dim, Shape&& stride, const std::size_t size, const bool is_contiguous) 
        : Base(std::move(dim), std::move(stride), size, is_contiguous), data_(origin.data()) {}

    MatrixView(const Shape& dim, const Shape& stride, 
               const std::size_t size, const bool is_contiguous, std::span<T> data) 
        : Base(dim, stride, size, is_contiguous), data_(data) {}

    MatrixView(Shape&& dim, Shape&& stride, 
               const std::size_t size, const bool is_contiguous, std::span<T> data) 
        : Base(std::move(dim), std::move(stride), size, is_contiguous), data_(data) {}
public:

    T* data() { return data_.data(); }
    const T* data() const { return data_.data(); }
    
    std::span<T> span() { return data_; }
    std::span<const T> span() const { return data_; }

    using Base::is_contiguous;
    using Base::begin;
    using Base::end;
    const MatrixView<T>& operator=(const T& num) {
        if(is_contiguous()) std::fill(data_.begin(), data_.end(), num);
        else std::fill(begin(), end(), num);
        return *this;
    }
};

template<typename T>
class MatrixViewConst : public MatrixBase<MatrixViewConst<T>, T> {
public:
    using value_type = T;
    using Base = MatrixBase<MatrixViewConst<T>, T>;
private:
    template<typename Derived, typename U>
    friend class MatrixBase;

    std::span<const T> data_;
    
    template<typename Derived>
    MatrixViewConst(const MatrixBase<Derived,T>& origin) : Base(origin), data_(origin.data().cbegin(), origin.data().cend()) {}

    template<typename Derived>
    MatrixViewConst(const MatrixBase<Derived,T>& origin, const Shape& dim, const Shape& stride, const std::size_t size, const bool is_contiguous) 
        : Base(dim, stride, size, is_contiguous), data_(origin.data().cbegin(), origin.data().cend()) {}

    template<typename Derived>
    MatrixViewConst(const MatrixBase<Derived,T>& origin, Shape&& dim, Shape&& stride, const std::size_t size, const bool is_contiguous) 
        : Base(std::move(dim), std::move(stride), size, is_contiguous), data_(origin.data().cbegin(), origin.data().cend()) {}

    MatrixViewConst(const Shape& dim, const Shape& stride, 
               const std::size_t size, const bool is_contiguous, std::span<const T> data) 
        : Base(dim, stride, size, is_contiguous), data_(data) {}

    MatrixViewConst(Shape&& dim, Shape&& stride, 
               const std::size_t size, const bool is_contiguous, std::span<const T> data) 
        : Base(std::move(dim), std::move(stride), size, is_contiguous), data_(data) {}
public:

    const T* data() const { return data_.data(); }
    std::span<const T> span() const { return data_; }
};
    
};