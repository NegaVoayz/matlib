#pragma once
#include <span>
#include <vector>
#include <ranges>
#include <random>
#include <numeric>
#include <stdexcept>

#include <iostream>
#include <fstream>

#if USE_CUDA == 1
#include "device/fwd.hh"
#endif

#include "common.hh"
#include "error.hh"
#include "fwd.hh"
#include "traits.hh"
#include "op_functors.hh"

namespace matlib::host {

template<typename Derived, typename T>
class MatrixBase {
private:

    template<typename OtherDerived, typename U>
    friend class MatrixBase;

    friend Derived;

    Derived& derived() & { return static_cast<Derived&>(*this); }
    const Derived& derived() const& { return static_cast<const Derived&>(*this); }
    Derived&& derived() && { return static_cast<Derived&&>(*this); }
    const Derived&& derived() const&& { return static_cast<const Derived&&>(*this); }

    Shape dim_;
    Shape stride_;
    std::size_t size_;
    bool is_contiguous_;

protected:
    // Mapping: logical linear index -> physical offset for Column-Major
    std::size_t get_physical_offset(std::size_t logical_idx) const {
        std::size_t offset = 0;
        std::size_t remaining = logical_idx;
        // In Column-Major, we decompose from X (index 0) to Z (index N)
        for (std::size_t i = 0; i < dim_.size(); ++i) {
            std::size_t coord = remaining % dim_[i];
            offset += coord * stride_[i];
            remaining /= dim_[i];
        }
        return offset;
    }

    template<std::ranges::range ShapeInit>
    MatrixBase(const ShapeInit& dim)
        : is_contiguous_(true) {
        dim_.reserve(std::ranges::size(dim));
        std::ranges::copy(dim, std::back_inserter(dim_));

        std::size_t step = 1;
        stride_.reserve(dim_.size());
        for(const auto& axis : dim_) {
            stride_.push_back(step);
            step *= axis;
        }

        size_ = step;
    }

    MatrixBase() : dim_(), stride_(), size_(), is_contiguous_(true) {}

    MatrixBase(const Shape& dim, const Shape& stride, const std::size_t size, const bool is_contiguous)
        : dim_(dim), stride_(stride), size_(size), is_contiguous_(is_contiguous || size <= 1) {}

    MatrixBase(Shape&& dim, Shape&& stride, const std::size_t size, const bool is_contiguous)
        : dim_(std::move(dim)), stride_(std::move(stride)), size_(size), is_contiguous_(is_contiguous || size <= 1) {}

    template<typename DerivedOther>
    MatrixBase(const MatrixBase<DerivedOther, typename std::remove_const<T>::type>& other)
        : dim_(other.dim()), stride_(other.stride()), size_(other.size()), is_contiguous_(other.is_contiguous_) {}

    template<typename DerivedOther>
    MatrixBase(const MatrixBase<DerivedOther,const T>& other)
        : dim_(other.dim()), stride_(other.stride()), size_(other.size()), is_contiguous_(other.is_contiguous_) {}
        
    MatrixBase(const MatrixBase<Derived, typename std::remove_const<T>::type>& other)
        : dim_(other.dim()), stride_(other.stride()), size_(other.size()), is_contiguous_(other.is_contiguous_) {}

    MatrixBase(const MatrixBase<Derived,const T>& other)
        : dim_(other.dim()), stride_(other.stride()), size_(other.size()), is_contiguous_(other.is_contiguous_) {}

    MatrixBase(MatrixBase<Derived, typename std::remove_const<T>::type>&& other) noexcept
        : dim_(std::move(other.dim_)), stride_(std::move(other.stride_)), size_(other.size_), is_contiguous_(other.is_contiguous_) {}

    MatrixBase(MatrixBase<Derived,const T>&& other) noexcept
        : dim_(std::move(other.dim_)), stride_(std::move(other.stride_)), size_(other.size_), is_contiguous_(other.is_contiguous_) {}
public:
    template<bool IsConst>
    class Iterator;

    const Shape& dim() const { return dim_;  }

    const Shape& stride() const { return stride_;  }

    std::size_t dim(std::size_t idx) const { 
        if(idx>=dim_.size()) return 1;
        return dim_[idx];
    }

    std::size_t stride(std::size_t idx) const { 
        if(idx>=stride_.size()) return size_;
        return stride_[idx];
    }
    
    std::size_t size() const { return size_; }

    bool is_contiguous() const { return is_contiguous_; }

    T* data() { return derived().data(); }
    const T* data() const { return derived().data(); }
    
    std::span<T> span() { return derived().span(); }
    std::span<const T> span() const { return derived().span(); }

    // use carefully
    T& scalar() {
        check(size_ == 1, "Cannot convert vector into scalar");
        return *data();
    }
    const T& scalar() const {
        check(size_ == 1, "Cannot convert vector into scalar");
        return *data();
    }

    Matrix<T> copy() const { return Matrix<T>(derived()); }
    
    // view factory
    MatrixView<T> view() { return MatrixView<T>(*this); }
    MatrixView<const T> view() const { return MatrixView<const T>(*this); }

    MatrixView<T> flatten() {
        check(is_contiguous_, "Cannot flatten a non-contiguous MatrixView. "
                              "Use squeeze() or copy to a new Matrix first.");
        return MatrixView<T>({size_}, {1}, size_, true, this->span());
    }

    std::pair<Shape, Shape> flatten_shape(std::size_t dim_cnt) const {
        Shape new_dims(dim_.size() - dim_cnt + 1);
        Shape new_strides(stride_.size() - dim_cnt + 1);

        std::copy(dim_.begin()+dim_cnt, dim_.end(), new_dims.begin()+1);
        std::copy(stride_.begin()+dim_cnt, stride_.end(), new_strides.begin()+1);
        new_dims.front() = std::accumulate(dim_.begin(), dim_.begin() + dim_cnt, 1ull, std::multiplies<>());;
        new_strides.front() = stride_.front();
        return std::make_pair(new_dims, new_strides);
    }

    MatrixView<T> flatten(std::size_t dim_cnt) & {
        check(is_contiguous_, "Cannot flatten a non-contiguous MatrixView. "
                              "Use squeeze() or copy to a new Matrix first.");

        if (dim_cnt == 0) return view();
    
        check(dim_cnt <= dim().size(), "dim_cnt exceeds dimension");

        auto [new_dims, new_strides] = flatten_shape(dim_cnt);
        
        return MatrixView<T>(
            *this,
            std::move(new_dims),
            std::move(new_strides),
            size_,
            true
        );
    }

    MatrixView<const T> flatten(std::size_t dim_cnt) const& {
        check(is_contiguous_, "Cannot flatten a non-contiguous MatrixView. "
                              "Use squeeze() or copy to a new Matrix first.");

        if (dim_cnt == 0) return view();
    
        check(dim_cnt <= dim().size(), "dim_cnt exceeds dimension");

        auto [new_dims, new_strides] = flatten_shape(dim_cnt);
        
        return MatrixView<const T>(
            *this,
            std::move(new_dims),
            std::move(new_strides),
            size_,
            true
        );
    }

    Derived flatten(std::size_t dim_cnt) && {
        check(is_contiguous_, "Cannot flatten a non-contiguous MatrixView. "
                              "Use squeeze() or copy to a new Matrix first.");

        if (dim_cnt == 0) return view();
    
        check(dim_cnt <= dim().size(), "dim_cnt exceeds dimension");

        auto [new_dims, new_strides] = flatten_shape(dim_cnt);
        dim_ = std::move(new_dims);
        stride_ = std::move(new_strides);
        Derived result(std::move(derived()));
        return result;
    }
    
    MatrixView<T> squeeze() {
        Shape new_dims;
        Shape new_strides;
        
        for (size_t i = 0; i < dim().size(); i++) {
            if (dim()[i] != 1) {
                new_dims.push_back(dim()[i]);
                new_strides.push_back(stride()[i]);
            }
        }
        
        if (new_dims.empty()) {
            new_dims = {1};
            new_strides = {1};
        }
        
        return MatrixView<T>(
            *this,
            std::move(new_dims),
            std::move(new_strides),
            size_,
            true
        );
    }

    std::pair<Shape, Shape> unsqueeze_shape(std::size_t dim_id, Shape shape) const {
        Shape new_dims;
        Shape new_strides;

        const std::size_t new_dim_size = dim_.size() + shape.size() - 1;
        new_dims.reserve(new_dim_size);
        new_strides.reserve(new_dim_size);
        
        // code here
        for (std::size_t i = 0; i < dim_.size(); ++i) {
            if (i == dim_id) {
                // unsqueeze
                for (std::size_t s : shape) {
                    new_dims.push_back(s);
                }
            } else {
                new_dims.push_back(dim_[i]);
            }
        }

        for (std::size_t i = 0; i < dim_.size(); ++i) {
            if (i == dim_id) {
                // unsqueeze
                std::size_t step = stride_[dim_id];
                for (std::size_t s : shape) {
                    new_strides.push_back(step);
                    step *= s;
                }
            } else {
                new_strides.push_back(stride_[i]);
            }
        }
        
        return std::make_pair(new_dims, new_strides);
    }

    MatrixView<T> unsqueeze(std::size_t dim_id, Shape shape) & {
        auto [new_dims, new_strides] = unsqueeze_shape(dim_id, shape);
        
        return MatrixView<T>(
            *this,
            std::move(new_dims),
            std::move(new_strides),
            size_,
            true
        );
    }

    Derived unsqueeze(std::size_t dim_id, const Shape& new_shape) && {
        auto [new_dims, new_strides] = unsqueeze_shape(dim_id, new_shape);
        dim_ = std::move(new_dims);
        stride_ = std::move(new_strides);
        Derived result(std::move(derived()));
        return result;
    }

    MatrixView<T> reshape(Shape new_shape) & {
        Shape new_strides;
        new_strides.reserve(new_shape.size());
        std::size_t step = 1;
        for(const auto& dim : new_shape) {
            new_strides.push_back(step);
            step *= dim;
        }
        if(step != size_) std::cerr << "Warning: reshape changes size.\n";
        check(step <= size_, "reshape can't enlarge a matrix");
        return MatrixView<T>(
            *this,
            std::move(new_shape),
            std::move(new_strides),
            step,
            true
        );
    }

    Derived reshape(Shape new_shape) && {
        Shape new_strides;
        new_strides.reserve(new_shape.size());
        std::size_t step = 1;
        for(const auto& dim : new_shape) {
            new_strides.push_back(step);
            step *= dim;
        }
        if(step != size_) std::cerr << "Warning: reshape changes size.\n";
        check(step <= size_, "reshape can't enlarge a matrix");
        dim_ = std::move(new_shape);
        stride_ = std::move(new_strides);
        size_ = step;
        Derived result(std::move(derived()));
        return result;
    }

    Derived reshape_(Shape new_shape) {
        Shape new_strides;
        new_strides.reserve(new_shape.size());
        std::size_t step = 1;
        for(const auto& dim : new_shape) {
            new_strides.push_back(step);
            step *= dim;
        }
        if(step != size_) std::cerr << "Warning: reshape changes size.\n";
        check(step <= size_, "reshape can't enlarge a matrix");
        dim_ = std::move(new_shape);
        stride_ = std::move(new_strides);
        size_ = step;
        return derived();
    }

    MatrixView<T> transpose(std::size_t dim0 = 0, std::size_t dim1 = 1) & {
        Shape new_dims = dim_;
        Shape new_strides = stride_;

        std::swap(new_dims[dim0], new_dims[dim1]);
        std::swap(new_strides[dim0], new_strides[dim1]);
        
        return MatrixView<T>(
            *this,
            new_dims,
            new_strides,
            size_,
            false
        );
    }

    MatrixView<const T> transpose(std::size_t dim0 = 0, std::size_t dim1 = 1) const& {
        Shape new_dims = dim_;
        Shape new_strides = stride_;

        std::swap(new_dims[dim0], new_dims[dim1]);
        std::swap(new_strides[dim0], new_strides[dim1]);
        
        return MatrixView<const T>(
            *this,
            new_dims,
            new_strides,
            size_,
            false
        );
    }

    Derived transpose(std::size_t dim0 = 0, std::size_t dim1 = 1) && {
        Derived result(std::move(derived()));
        std::swap(result.dim_[dim0], result.dim_[dim1]);
        std::swap(result.stride_[dim0], result.stride_[dim1]);
        result.is_contiguous_ = false;
        return result;
    }

    template<typename DerivedOther>
    Derived& operator+=(const MatrixBase<DerivedOther,T>& other) {
        if(other.size() > size_) {
            auto i = begin();
            for(const auto& elem : other) {
                if(i==end()) i.restart();
                *i += elem;
                ++i;
            }
        } else {
            auto j = other.cbegin();
            for(auto& elem : *this) {
                if(j==other.cend()) j.restart();
                elem += *j;
                ++j;
            }
        }
        return derived();
    }

    template<typename DerivedOther>
    Derived& operator-=(const MatrixBase<DerivedOther,T>& other) {
        if(other.size() > size_) {
            auto i = begin();
            for(const auto& elem : other) {
                if(i==end()) i.restart();
                *i -= elem;
                ++i;
            }
        } else {
            auto j = other.cbegin();
            for(auto& elem : *this) {
                if(j==other.cend()) j.restart();
                elem -= *j;
                ++j;
            }
        }
        return derived();
    }

    template<typename Other>
    Matrix<T> hadamard(Other&& other) {
        return Hadamard(derived(), std::forward<Other>(other));
    }

    template<typename DerivedOther>
    Derived& hadamard_(const MatrixBase<DerivedOther,T>& other) {
        if(other.size() > size_) {
            auto i = begin();
            for(const auto& elem : other) {
                if(i==end()) i.restart();
                *i *= elem;
                ++i;
            }
        } else {
            auto j = other.cbegin();
            for(auto& elem : *this) {
                if(j==other.cend()) j.restart();
                elem *= *j;
                ++j;
            }
        }
        return derived();
    }

    template<MatrixType MatA, MatrixType MatB>
    friend auto operator+(MatA&& A, MatB&& B);

    template<MatrixType MatA, MatrixType MatB>
    friend auto operator-(MatA&& A, MatB&& B);

    template<MatrixType MatA, MatrixType MatB>
    friend auto Hadamard(MatA&& A, MatB&& B);

    template<typename Op>
    Matrix<T> scalarOperator(const T& c, const Op& op) const& {
        Matrix<T> result(derived());
        for(auto& elem : result.span())
            elem = op(elem, c);
        return result;
    }

    template<typename Op>
    Matrix<T> scalarOperator(const T& c, const Op& op) && {
        Matrix<T> result(std::move(derived()));
        for(auto& elem : result.span())
            elem = op(elem, c);
        return result;
    }

    Matrix<T> operator+(const T& c) {
        return scalarOperator(c, functors::AddOp());
    }
    
    Matrix<T> operator-(const T& c) {
        return scalarOperator(c, functors::SubOp());
    }

    Matrix<T> operator*(const T& c) {
        return scalarOperator(c, functors::MulOp());
    }

    Matrix<T> operator/(const T& c) {
        return scalarOperator(c, functors::DivOp());
    }

    Derived& operator+=(const T& c) noexcept {
        if(is_contiguous()) {
            for(auto& elem : span())
                elem += c;
        } else {
            for(auto& elem : *this)
                elem += c;
        }
        return derived();
    }
    
    Derived& operator-=(const T& c) noexcept {
        if(is_contiguous()) {
            for(auto& elem : span())
                elem -= c;
        } else {
            for(auto& elem : *this)
                elem -= c;
        }
        return derived();
    }

    Derived& operator*=(const T& c) noexcept {
        if(is_contiguous()) {
            for(auto& elem : span())
                elem *= c;
        } else {
            for(auto& elem : *this)
                elem *= c;
        }
        return derived();
    }

    Derived& operator/=(const T& c) noexcept {
        if(is_contiguous()) {
            for(auto& elem : span())
                elem /= c;
        } else {
            for(auto& elem : *this)
                elem /= c;
        }
        return derived();
    }

    template<typename Func>
    Matrix<T> map(Func&& f) const& {
        Matrix<T> result(dim_); // New matrix is always contiguous
        T* res_ptr = result.data();
        
        // Iterate over 'this' (could be a view) and write into 'result' (contiguous)
        for(const auto& elem : *this) {
            *(res_ptr++) = f(elem);
        }
        return result;
    }

    template<typename Func>
    Derived map(Func&& f) && {
        Derived result(std::move(derived()));
        if( result.is_contiguous() )
            for(auto& elem : result.span())
                elem = f(elem);
        else
            for(auto& elem : result)
                elem = f(elem);
        return result;
    }

    Matrix<T> abs() { return map(functors::AbsOp()); }

    Matrix<T> square() { return map(functors::SquareOp()); }

    Matrix<T> sqrt() { return map(functors::SqrtOp()); }

    Matrix<T> exp() { return map(functors::ExpOp()); }

    Matrix<T> log() { return map(functors::LogOp()); }

    Matrix<T> neg() { return map(functors::NegateOp()); }

    Matrix<T> rec() { return map(functors::ReciprocalOp()); }

    Matrix<T> operator-() { return neg(); }

    T sum() const noexcept {
        return std::accumulate(begin(), end(), T{});
    }

    T avg() const noexcept {
        return sum() / static_cast<T>(size_);
    }

    T max() const noexcept {
        T m = *data();
        for(const auto& elem : *this)
            if(m < elem) m = elem;
        return m;
    }

    T min() const noexcept {
        T m = *data();
        for(const auto& elem : *this)
            if(elem < m) m = elem;
        return m;
    }

    template<typename ReduceOp>
    Matrix<T> group_reduce(size_t flatten_cnt, const ReduceOp& op) const {
        if (!is_contiguous_) copy().group_reduce(flatten_cnt, op);

        size_t group_size = stride(flatten_cnt);

        Shape ans_dim;
        ans_dim.reserve(dim_.size() - flatten_cnt);
        for(size_t i=flatten_cnt; i<dim_.size(); ++i)
            ans_dim.push_back(dim_[i]);
        if(ans_dim.empty()) ans_dim.push_back(1);
        Matrix<T> result(ans_dim);
        size_t group_cnt = result.size();

        for(size_t group_id = 0; group_id < group_cnt; ++group_id) {
            T temp = op.init<T>();
            size_t offset = group_id * group_size;
            for(size_t elem_id = 0; elem_id < group_size; ++elem_id) {
                temp = op(temp, data()[offset + elem_id]);
            }
            result.data()[group_id] = temp;
        }
        return result;
    }

    Matrix<T> sum(size_t flatten_cnt) const {
        return group_reduce(flatten_cnt, functors::AddReduceOp());
    }

    Matrix<T> avg(size_t flatten_cnt) const {
        return sum(flatten_cnt) / stride(flatten_cnt);
    }

    Matrix<T> max(size_t flatten_cnt) const {
        return group_reduce(flatten_cnt, functors::MaxReduceOp());
    }

    Matrix<T> min(size_t flatten_cnt) const {
        return group_reduce(flatten_cnt, functors::MinReduceOp());
    }

    Derived& SetRand() {
        static std::uniform_real_distribution<T> dist(-1.0, 1.0);
        
        if(is_contiguous_)
            for (auto& val : span())
                val = dist(::matlib::internal::_gen);
        else
            for (auto& val : *this)
                val = dist(::matlib::internal::_gen);
        return derived();
    }

    const Derived& operator=(const T& num) {
        if(is_contiguous()) {
            std::span<T> span_ = span();
            std::fill(span_.begin(), span_.end(), num);
        }
        else std::fill(begin(), end(), num);
        return derived();
    }

    template<typename DerivedOther>
    const Derived& operator=(const MatrixBase<DerivedOther,T>& other) {
        std::copy(other.begin(), other.end(), begin());
        return derived();
    }
    
    // m,n n,p -> m,p
    template<typename DerivedOther>
    Matrix<T> operator*(const MatrixBase<DerivedOther, T>& other) const;

    // Partial indexing - returns View
    template<typename... Args>
    MatrixView<T> operator()(Args... args);
    // Partial indexing - returns View
    template<typename... Args>
    MatrixView<const T> operator()(Args... args) const;

    // Non-const iterators
    Iterator<false> begin() requires Mutable<Derived> { 
        return Iterator<false>(data(), this, false); 
    }
    
    Iterator<false> end() requires Mutable<Derived> { 
        // For contiguous, we can point to the physical end.
        // For non-contiguous, the pointer doesn't matter because we compare 'count_'.
        T* end_ptr = is_contiguous_ ? (data() + size_) : data();
        return Iterator<false>(end_ptr, this, true); 
    }

    // Const iterators
    Iterator<true> begin() const { 
        return Iterator<true>(data(), this, false); 
    }
    
    Iterator<true> end() const { 
        const T* end_ptr = is_contiguous_ ? (data() + size_) : data();
        return Iterator<true>(end_ptr, this, true); 
    }

    Iterator<true> cbegin() const { return begin(); }
    Iterator<true> cend()   const { return end(); }

    void print() const {
        std::cout << "Mat " << (uintptr_t)(data()) << ":\n- Dim: ";
        for(const auto& elem : dim_) std::cout<< elem << ' ';
        std::cout << "\n- Elem: ";
        if(is_contiguous())
            for(const auto& elem : span()) std::cout<< elem << ' ';
        else
            for(const auto& elem : *this) std::cout<< elem << ' ';
        std::cout << '\n';
    }

    #if USE_CUDA == 1
    ::matlib::device::Matrix<T> toDevice() const;
    #endif
};
    
}