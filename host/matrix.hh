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
    Matrix(const Shape& dim, std::span<const T> src) : Base(dim), data_(src.begin(), src.end()) { check(data_.size() == size_, "dim and vector size not match"); }
    Matrix(const Shape& dim, std::vector<T>&& src) : Base(dim), data_(std::move(src)) { check(data_.size() == size_, "dim and vector size not match"); }

    template<MatrixType Mat>
    Matrix(const Mat& other) : Base(other.dim()), data_(other.begin(), other.end()) { is_contiguous_ = true; }

    Matrix(const Matrix<T>& other) : Base(other.dim()), data_(other.begin(), other.end()) { is_contiguous_ = true; }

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
        
        std::normal_distribution<T> dist(0.0, stddev);
        
        for (auto& val : data_)
            val = dist(internal::_gen);
        return *this;
    }

    Matrix<T>& SetRandHe() {        
        size_t fan_in = dim_.size() >= 2 ? dim_[1] : 1;
        T stddev = std::sqrt(T(2) / T(fan_in));
        
        std::normal_distribution<T> dist(0.0, stddev);
        
        for (auto& val : data_)
                val = dist(internal::_gen);
        return *this;
    }
    
    Matrix<T>& SetRandLecun() {      
        size_t fan_in = dim_.size() >= 2 ? dim_[1] : 1;
        T stddev = std::sqrt(T(1) / T(fan_in));
        std::normal_distribution<T> dist(0, stddev);
        
        for (auto& val : data_)
                val = dist(internal::_gen);
        return *this;
    }  
    
    Matrix<T>& SetRandBinary(T scale) {    
        static std::uniform_real_distribution<T> dist(0.0, 1.0);
        
        for (auto& val : data_)
                val = (dist(internal::_gen) < 0.5) ? -scale : scale;
        return *this;
    }  
};
    
}