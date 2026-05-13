#pragma once
#include "matrix_base.hh"

namespace matlib::host {

template<typename T>
class Matrix : public MatrixBase<Matrix<T>, T> {
public:
    using value_type = T;
    using Base = MatrixBase<Matrix<T>, T>;
private:
    friend Base;
    using Base::dim_;
    using Base::stride_;
    using Base::size_;
    using Base::is_contiguous_;
    std::vector<T> data_;
public:

    T* data() { return data_.data(); }
    const T* data() const { return data_.data(); }
    
    std::span<T> span() { return data_; }
    std::span<const T> span() const { return data_; }

    using Base::operator=;

    const Matrix& operator=(const Matrix& other) {
        dim_ = other.dim_;
        stride_ = other.stride_;
        size_ = other.size_;
        data_ = other.data_;
        return *this;
    }

    const Matrix& operator=(Matrix&& other) {
        dim_ = std::move(other.dim_);
        stride_ = std::move(other.stride_);
        size_ = std::move(other.size_);
        data_ = std::move(other.data_);
        return *this;
    }

    void save(std::ofstream& f) const {
        f.write(reinterpret_cast<const char*>(data_.data()), size_ * sizeof(T));
    }

    void load(std::ifstream& f) {
        f.read(reinterpret_cast<char*>(data_.data()), size_ * sizeof(T));
    }
    
    Matrix() : Base(), data_() {}
    
    Matrix(const std::initializer_list<std::size_t>& dim) : Base(dim), data_(size_) {}
    Matrix(const Shape& dim) : Base(dim), data_(size_) {}

    template<MatrixType Mat>
    Matrix(const Mat& other) : Base(other), data_(other.begin(), other.end()) { is_contiguous_ = true; }

    Matrix(const Matrix<T>& other) : Base(other), data_(other.data_) { is_contiguous_ = true; }

    Matrix(Matrix<T>&& other) noexcept : Base(std::move(other)), data_(std::move(other.data_)) { is_contiguous_ = true; }
};
    
};