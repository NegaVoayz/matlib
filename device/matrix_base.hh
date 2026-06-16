#pragma once
#include <cublas_v2.h>
#include <ranges>
#include <random>
#include <numeric>
#include <stdexcept>

#include <iostream>
#include <fstream>
#include "cuda_ops/broadcast.hh"
#include "cuda_ops/reduce.hh"
#include "cuda_ops/group.hh"
#include "cuda_ops/welford.hh"
#include "cuda_ops/scalar_op.hh"
#include "cuda_ops/project.hh"
#include "cuda_ops/init.hh"
#include "op_functors.hh"
#include "gpu_buffer.hh"

#include "error.hh"
#include "common.hh"

#include "fwd.hh"
#include "traits.hh"

#include "host/fwd.hh"

namespace matlib::device {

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
        
    MatrixBase(const MatrixBase<Derived, typename std::remove_const<T>::type>& other)
        : dim_(other.dim()), stride_(other.stride()), size_(other.size()), is_contiguous_(other.is_contiguous_) {}

    MatrixBase(MatrixBase<Derived, typename std::remove_const<T>::type>&& other) noexcept
        : dim_(std::move(other.dim_)), stride_(std::move(other.stride_)), size_(other.size_), is_contiguous_(other.is_contiguous_) {}
    template<typename DerivedOther>

    MatrixBase(const MatrixBase<DerivedOther, const T>& other)
        : dim_(other.dim()), stride_(other.stride()), size_(other.size()), is_contiguous_(other.is_contiguous_) {}
        
    MatrixBase(const MatrixBase<Derived, const T>& other)
        : dim_(other.dim()), stride_(other.stride()), size_(other.size()), is_contiguous_(other.is_contiguous_) {}

    MatrixBase(MatrixBase<Derived, const T>&& other) noexcept
        : dim_(std::move(other.dim_)), stride_(std::move(other.stride_)), size_(other.size_), is_contiguous_(other.is_contiguous_) {}
public:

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

    internal::GPUSpan<T> span() { return derived().span(); }
    internal::GPUSpan<const T> span() const { return derived().span(); }

    // use carefully
    T scalar() const {
        check(size_ == 1, "Cannot convert tensor into scalar");
        T result;
        cudaMemcpy(&result, data(), 
                   sizeof(T), 
                   cudaMemcpyDeviceToHost);
        return result;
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

        if (dim_cnt < 2) return view();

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

        if (dim_cnt < 2) return view();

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

        if (dim_cnt < 2) return Derived(std::move(derived()));
    
        check(dim_cnt <= dim().size(), "dim_cnt exceeds dimension");

        auto [new_dims, new_strides] = flatten_shape(dim_cnt);
        dim_ = std::move(new_dims);
        stride_ = std::move(new_strides);
        return Derived(std::move(derived()));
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

    std::pair<Shape, Shape> unsqueeze_shape(std::size_t dim_id) const {
        Shape new_dims;
        Shape new_strides;

        const std::size_t new_dim_size = dim_.size() + 1;
        new_dims.reserve(new_dim_size);
        new_strides.reserve(new_dim_size);
        
        // code here
        for (std::size_t i = 0; i < dim_.size(); ++i) {
            // unsqueeze
            if (i == dim_id)
                new_dims.push_back(1);
            new_dims.push_back(dim_[i]);
        }

        for (std::size_t i = 0; i < dim_.size(); ++i) {
            // unsqueeze
            if (i == dim_id) 
                new_strides.push_back(stride_[i]);
            new_strides.push_back(stride_[i]);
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

    MatrixView<T> unsqueeze(std::size_t dim_id) & {
        auto [new_dims, new_strides] = unsqueeze_shape(dim_id);
        
        return MatrixView<T>(
            *this,
            std::move(new_dims),
            std::move(new_strides),
            size_,
            true
        );
    }

    Derived unsqueeze(std::size_t dim_id) && {
        auto [new_dims, new_strides] = unsqueeze_shape(dim_id);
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
    Derived& operator+=(const MatrixBase<DerivedOther,T>& other) noexcept {
        check(is_contiguous_ && other.is_contiguous(), "non contiguous += not implemented");
        if(other.size() > size_) {
            internal::binary_reduce_to(derived(), other.derived(), functors::AddReduceOp(), functors::AddOp());
        } else {
            internal::broadcast_to(derived(), other.derived(), functors::AddOp());
        }
        return derived();
    }

    template<typename DerivedOther>
    Derived& operator-=(const MatrixBase<DerivedOther,T>& other) noexcept {
        check(is_contiguous_ && other.is_contiguous(), "non contiguous -= not implemented");
        if(other.size() > size_) {
            internal::binary_reduce_to(derived(), other.derived(), functors::AddReduceOp(), functors::SubOp());
        } else {
            internal::broadcast_to(derived(), other.derived(), functors::SubOp());
        }
        return derived();
    }

    template<typename Other>
    Matrix<T> hadamard(Other&& other) {
        return Hadamard(derived(), std::forward<Other>(other));
    }

    template<typename DerivedOther>
    Derived& hadamard_(const MatrixBase<DerivedOther,T>& other) noexcept {
        check(is_contiguous_, "non contiguous inplace hadamard not implemented");
        if(other.size() > size_) {
            internal::binary_reduce_to(derived(), other.derived(), functors::AddReduceOp(), functors::MulOp());
        } else {
            internal::broadcast_to(derived(), other.derived(), functors::MulOp());
        }
        return derived();
    }

    template<MatrixType MatA, MatrixType MatB>
    friend auto operator+(MatA&& A, MatB&& B);

    template<MatrixType MatA, MatrixType MatB>
    friend auto operator-(MatA&& A, MatB&& B);

    template<MatrixType MatA, MatrixType MatB>
    friend auto Hadamard(MatA&& A, MatB&& B);

    template<typename DerivedOther, typename ReduceOp = functors::AddReduceOp, typename BinaryOp = functors::AddOp>
    Matrix<T> accumulate(
        const MatrixBase<DerivedOther,T>& other, 
        const ReduceOp& reduce_op = ReduceOp(), 
        const BinaryOp& binary_op = BinaryOp()) const& {
        if (!other.is_contiguous())
            return accumulate(Matrix<T>(other.derived()), reduce_op, binary_op);
        if (is_contiguous_) {
            return internal::reduce_binary(derived(), other.derived(), reduce_op, binary_op);
        }
        Matrix<T> result(derived());
        internal::reduce_binary_to(result, other.derived(), reduce_op, binary_op);
        return result;
    }

    template<typename DerivedOther, typename ReduceOp = functors::AddReduceOp, typename BinaryOp = functors::AddOp>
    Matrix<T> accumulate(
        const MatrixBase<DerivedOther,T>& other, 
        const ReduceOp& reduce_op = ReduceOp(), 
        const BinaryOp& binary_op = BinaryOp()) && {
        if (!other.is_contiguous())
            return accumulate(Matrix<T>(other.derived()), reduce_op, binary_op);
        Matrix<T> result(std::move(derived()));
        internal::reduce_binary_to(result, other.derived(), reduce_op, binary_op);
        return result;
    }

    template<typename DerivedOther, typename ReduceOp = functors::AddReduceOp, typename BinaryOp = functors::AddOp>
    Derived accumulate_(
        const MatrixBase<DerivedOther,T>& other, 
        const ReduceOp& reduce_op = ReduceOp(), 
        const BinaryOp& binary_op = BinaryOp()) {
        check(is_contiguous_, "inplace accumulate requires contiguity");
        if (!other.is_contiguous())
            return accumulate_(Matrix<T>(other.derived()), reduce_op, binary_op);
        internal::reduce_binary_to(derived(), other.derived(), reduce_op, binary_op);
        return derived();
    }

    template<typename Op>
    Matrix<T> scalarOperator(const T& c, const Op& op) const& {
        if (is_contiguous_) {
            return internal::scalar_op(*this, c, op);
        }
        Matrix<T> result(derived());
        internal::scalar_op_to(result, c, op);
        return result;
    }

    template<typename Op>
    Matrix<T> scalarOperator(const T& c, const Op& op) && {
        Matrix<T> result(std::move(derived()));
        internal::scalar_op_to(result, c, op);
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
        check(is_contiguous_, "non contiguous += not implemented");
        internal::scalar_op_to(*this, c, functors::AddOp());
        return derived();
    }
    
    Derived& operator-=(const T& c) noexcept {
        check(is_contiguous_, "non contiguous -= not implemented");
        internal::scalar_op_to(*this, c, functors::SubOp());
        return derived();
    }

    Derived& operator*=(const T& c) noexcept {
        check(is_contiguous_, "non contiguous *= not implemented");
        internal::scalar_op_to(*this, c, functors::MulOp());
        return derived();
    }

    Derived& operator/=(const T& c) noexcept {
        check(is_contiguous_, "non contiguous /= not implemented");
        internal::scalar_op_to(*this, c, functors::DivOp());
        return derived();
    }

    template<typename MapOp>
    Matrix<T> map(const MapOp& op) const& {
        if(is_contiguous_)
            return internal::project(derived(), op);

        Matrix<T> result(derived());
        internal::project_to(result, op);
        return result;
    }

    template<typename MapOp>
    Matrix<T> map(const MapOp& op) && {
        if(is_contiguous_) {
            Matrix<T> result(std::move(derived()));
            internal::project_to(result, op);
            return result;
        }

        Matrix<T> result(derived());
        internal::project_to(result, op);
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
        return internal::reduce(*this, functors::AddReduceOp());
    }

    T avg() const noexcept {
        return sum() / static_cast<T>(size_);
    }

    T max() const noexcept {
        return internal::reduce(*this, functors::MaxReduceOp());
    }

    T min() const noexcept {
        return internal::reduce(*this, functors::MinReduceOp());
    }

    Matrix<T> sum(size_t flatten_cnt) const {
        return internal::group_reduce(*this, flatten_cnt, functors::AddReduceOp());
    }

    Matrix<T> avg(size_t flatten_cnt) const {
        return sum(flatten_cnt) / stride(flatten_cnt);
    }

    Matrix<T> max(size_t flatten_cnt) const {
        return internal::group_reduce(*this, flatten_cnt, functors::MaxReduceOp());
    }

    Matrix<T> min(size_t flatten_cnt) const {
        return internal::group_reduce(*this, flatten_cnt, functors::MinReduceOp());
    }

    const Derived& operator=(const T& num) {
        check(is_contiguous_, "non contiguous =T not implemented");
        internal::set_constant(*this, num);
        return derived();
    }

    template<typename DerivedOther>
    const Derived& operator=(const MatrixBase<DerivedOther,T>& other) {
        check(size() == other.size(), "=Mat size not match");
        check(is_contiguous_, "non contiguous =Mat not implemented");
        if (other.is_contiguous())
            cudaMemcpy(data(), other.data(), size() * sizeof(T), cudaMemcpyDefault);
        else
            internal::copy_to_contiguous(
                data(), 
                other.data(), 
                other.size(), 
                other.dim(), 
                other.stride());
        return derived();
    }
    
    // m,n n,p -> m,p
    template<typename DerivedOther, typename SomeT>
    requires std::convertible_to<SomeT, T>
    Matrix<typename std::remove_const_t<T>> operator*(const MatrixBase<DerivedOther, SomeT>& other) const;

    // Partial indexing - returns View
    template<typename... Args>
    MatrixView<T> operator()(Args... args);
    // Partial indexing - returns View
    template<typename... Args>
    MatrixView<const T> operator()(Args... args) const;

    ::matlib::host::Matrix<T> toHost() const;

    void print() const { toHost().print(); }
};
    
}