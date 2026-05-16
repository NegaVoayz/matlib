#pragma once
#include "matrix_base.hh"
#include "cuda_ops/scalar_op.hh"
#include "cuda_ops/broadcast.hh"
#include "op_functors.hh"

namespace matlib::device {

template<MatrixType MatA, MatrixType MatB, typename BinaryOp>
auto Map(MatA&& A, MatB&& B, BinaryOp&& op) {
    using T = std::common_type_t<
        typename std::remove_cvref_t<MatA>::value_type,
        typename std::remove_cvref_t<MatB>::value_type
    >;
    if(A.size() > B.size()) {
        if constexpr (!TempMatrix<MatA>) {
            return internal::broadcast(std::forward<MatA>(A), std::forward<MatB>(B), std::forward<BinaryOp>(op));
        }
        Matrix<T> ret(std::forward<MatA>(A));
        ret.to_contiguous();
        internal::broadcast_to(ret, std::forward<MatB>(B), op);
        return ret;
    }
    if(B.size() > A.size()) {
        if constexpr (!TempMatrix<MatA>) {
            return internal::broadcast(std::forward<MatB>(B), std::forward<MatA>(A), functors::Swapped(std::forward<BinaryOp>(op)));
        }
        Matrix<T> ret(std::forward<MatB>(B));
        ret.to_contiguous();
        internal::broadcast_to(ret, std::forward<MatB>(B), functors::Swapped(std::forward<BinaryOp>(op)));
        return ret;
    }

    // no circling for equally sized matrices A&B
    if constexpr (TempMatrix<MatA>) {
        Matrix<T> ret(std::forward<MatA>(A));
        ret.to_contiguous();
        internal::project_binary_to(ret, std::forward<MatB>(B), std::forward<BinaryOp>(op));
        return ret;
    }

    if constexpr (TempMatrix<MatB>) {
        Matrix<T> ret(std::forward<MatB>(B));
        ret.to_contiguous();
        internal::project_binary_to(ret, std::forward<MatA>(A), functors::Swapped(std::forward<BinaryOp>(op)));
        return ret;
    }

    return internal::project_binary(std::forward<MatA>(A), std::forward<MatB>(B), std::forward<BinaryOp>(op));
}

template<MatrixType MatA, MatrixType MatB>
auto operator+(MatA&& A, MatB&& B) {
    return Map(std::forward<MatA>(A), std::forward<MatB>(B), functors::AddOp());
}

template<MatrixType MatA, MatrixType MatB>
auto operator-(MatA&& A, MatB&& B) {
    return Map(std::forward<MatA>(A), std::forward<MatB>(B), functors::SubOp());
}

template<MatrixType MatB>
auto operator+(typename std::remove_cvref_t<MatB>::value_type a, MatB&& B) {
    using T = typename std::remove_cvref_t<MatB>::value_type;
    Matrix<T> ret(std::forward<MatB>(B));
    ret.to_contiguous();
    internal::scalar_op_to(ret, a, functors::Swapped<functors::AddOp>());
    return ret;
}

template<MatrixType MatB>
auto operator-(typename std::remove_cvref_t<MatB>::value_type a, MatB&& B) {
    using T = typename std::remove_cvref_t<MatB>::value_type;
    Matrix<T> ret(std::forward<MatB>(B));
    ret.to_contiguous();
    internal::scalar_op_to(ret, a, functors::Swapped<functors::SubOp>());
    return ret;
}

template<MatrixType MatB>
auto operator*(typename std::remove_cvref_t<MatB>::value_type a, MatB&& B) {
    using T = typename std::remove_cvref_t<MatB>::value_type;
    Matrix<T> ret(std::forward<MatB>(B));
    ret.to_contiguous();
    internal::scalar_op_to(ret, a, functors::Swapped<functors::MulOp>());
    return ret;
}

template<MatrixType MatB>
auto operator/(typename std::remove_cvref_t<MatB>::value_type a, MatB&& B) {
    using T = typename std::remove_cvref_t<MatB>::value_type;
    Matrix<T> ret(std::forward<MatB>(B));
    ret.to_contiguous();
    internal::scalar_op_to(ret, a, functors::Swapped<functors::DivOp>());
    return ret;
}

template<MatrixType MatA, MatrixType MatB>
auto Hadamard(MatA&& A, MatB&& B) {
    return Map(std::forward<MatA>(A), std::forward<MatB>(B), functors::MulOp());
}
    
}