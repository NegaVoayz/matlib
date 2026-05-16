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
    MatrixView(MatrixBase<Derived,T>& origin) : Base(origin), data_(origin.span().begin(), origin.span().end()) {}

    template<typename Derived>
    MatrixView(MatrixBase<Derived,T>& origin, const Shape& dim, const Shape& stride, const std::size_t size, const bool is_contiguous) 
        : Base(dim, stride, size, is_contiguous), data_(origin.span().begin(), origin.span().end()) {}

    template<typename Derived>
    MatrixView(MatrixBase<Derived,T>& origin, Shape&& dim, Shape&& stride, const std::size_t size, const bool is_contiguous) 
        : Base(std::move(dim), std::move(stride), size, is_contiguous), data_(origin.span()) {}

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
    using Base::operator=;

    template<typename Derived, typename SomeT>
    requires std::convertible_to<SomeT, T>
    void copy_from(const MatrixBase<Derived, SomeT>& other) {
        if(is_contiguous()) {
            auto dest = span();
            if(other.is_contiguous()) {
                auto src = other.span();
                std::copy(src.begin(),src.end(),dest.begin());
            } else {
                std::copy(other.begin(),other.end(),dest.begin());
            }
        } else {
            if(other.is_contiguous()) {
                auto src = other.span();
                std::copy(src.begin(),src.end(),begin());
            } else {
                std::copy(other.begin(),other.end(),begin());
            }
        }
    }

    const MatrixView<T>& operator=(const T& num) {
        if(is_contiguous()) std::fill(data_.begin(), data_.end(), num);
        else std::fill(begin(), end(), num);
        return *this;
    }
};

template<typename T>
class MatrixView<const T> : public MatrixBase<MatrixView<const T>, const T> {
public:
    using value_type = const T;
    using Base = MatrixBase<MatrixView<const T>, const T>;
private:
    template<typename Derived, typename U>
    friend class MatrixBase;

    std::span<const T> data_;
    
    template<typename Derived>
    MatrixView(const MatrixBase<Derived,T>& origin) : Base(origin), data_(origin.span().begin(), origin.span().end()) {}

    template<typename Derived>
    MatrixView(const MatrixBase<Derived,T>& origin, const Shape& dim, const Shape& stride, const std::size_t size, const bool is_contiguous) 
        : Base(dim, stride, size, is_contiguous), data_(origin.span().begin(), origin.span().end()) {}

    template<typename Derived>
    MatrixView(const MatrixBase<Derived,T>& origin, Shape&& dim, Shape&& stride, const std::size_t size, const bool is_contiguous) 
        : Base(std::move(dim), std::move(stride), size, is_contiguous), data_(origin.span().begin(), origin.span().end()) {}

    MatrixView(const Shape& dim, const Shape& stride, 
               const std::size_t size, const bool is_contiguous, std::span<const T> data) 
        : Base(dim, stride, size, is_contiguous), data_(data) {}

    MatrixView(Shape&& dim, Shape&& stride, 
               const std::size_t size, const bool is_contiguous, std::span<const T> data) 
        : Base(std::move(dim), std::move(stride), size, is_contiguous), data_(data) {}
public:

    const T* data() const { return data_.data(); }
    std::span<const T> span() const { return data_; }
};
    
}