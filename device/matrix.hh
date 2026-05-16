#pragma once
#include "common.hh"
#include "matrix_base.hh"
#include "gpu_buffer.hh"
#include "cuda_ops/init.hh"

namespace matlib::device {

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
    internal::GPUBuffer<T> data_;
public:

    internal::GPUSpan<T> span() { return data_.span(); }
    internal::GPUSpan<const T> span() const { return data_.cspan(); }
    T* data() { return data_.data(); }
    const T* data() const { return data_.data();} 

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
        std::vector<T> buff = data_.to_host();
        f.write(reinterpret_cast<const char*>(buff.data()), size_ * sizeof(T));
    }

    void load(std::ifstream& f) {
        std::vector<T> buff;
        buff.resize(size_);
        f.read(reinterpret_cast<char*>(buff.data()), size_ * sizeof(T));
        data_.to_device(buff);
    }

    Matrix() : Base(), data_() {}
    
    Matrix(const std::initializer_list<std::size_t>& dim) : Base(dim), data_(size_) {}
    Matrix(const Shape& dim) : Base(dim), data_(size_) {}
    Matrix(const Shape& dim, std::span<const T> src) : Base(dim), data_(src.size()) { 
        check(data_.size() == size_, "dim and vector size not match");
        data_.to_device(src);
    }

    template<MatrixType Mat>
    Matrix(const Mat& other) : Base(other.dim()) { 
        if (other.is_contiguous()) {
            data_ = internal::GPUBuffer(other.data(), other.size());
        } else {
            data_ = internal::GPUBuffer(other.data(), other.size(), other.dim(), other.stride());
        }
        is_contiguous_ = true; 
    }

    Matrix(const Matrix<T>& other) : Base(other.dim()), data_(other.data_) { is_contiguous_ = true; }

    Matrix(Matrix<T>&& other) noexcept : Base(std::move(other)), data_(std::move(other.data_)) {}

    void to_contiguous() { 
        if(is_contiguous_) return;
        Matrix<T> temp(*this);
        *this = std::move(temp);
    }

    Matrix<T>& SetRandXavier() {
        // V = 2 / (fan_in + fan_out)
        size_t fan_in = dim_.size() >= 2 ? dim_[1] : 1;
        size_t fan_out = dim_[0];
        T variance = T(2) / T(fan_in + fan_out);
        T stddev = std::sqrt(variance);
        internal::set_rand_normal(*this, stddev, ::matlib::internal::_gen());
        return *this;
    }

    Matrix<T>& SetRandHe() {        
        size_t fan_in = dim_.size() >= 2 ? dim_[1] : 1;
        T stddev = std::sqrt(T(2) / T(fan_in));
        internal::set_rand_normal(*this, stddev, ::matlib::internal::_gen());
        return *this;
    }
    
    Matrix<T>& SetRandLecun() {      
        size_t fan_in = dim_.size() >= 2 ? dim_[1] : 1;
        T stddev = std::sqrt(T(1) / T(fan_in));
        internal::set_rand_normal(*this, stddev, ::matlib::internal::_gen());
        return *this;
    }  
    
    Matrix<T>& SetRandBinary(T scale) {
        internal::set_rand_binary(*this, scale, ::matlib::internal::_gen());
        return *this;
    }
};
    
}