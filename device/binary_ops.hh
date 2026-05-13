#pragma once
#include "matrix_base.hh"
#include "cuda_ops/scalar_op.hh"

namespace matlib::device {

template<MatrixType MatA, MatrixType MatB>
auto operator+(MatA&& A, MatB&& B) {
    using T = std::common_type_t<
        typename std::remove_cvref_t<MatA>::value_type,
        typename std::remove_cvref_t<MatB>::value_type
    >;
    if(A.size() > B.size()) {
        Matrix<T> ret(std::forward<MatA>(A));
        ret += B;
        return ret;
    }
    if(B.size() > A.size()) {
        Matrix<T> ret(std::forward<MatB>(B));
        ret += A;
        return ret;
    }

    if constexpr (TempMatrix<MatA>) {
        Matrix<T> ret(std::forward<MatA>(A));
        ret += B;
        return ret;
    } else {
        Matrix<T> ret(std::forward<MatB>(B));
        ret += A;
        return ret;
    }
}

template<MatrixType MatA, MatrixType MatB>
auto operator-(MatA&& A, MatB&& B) {
    using T = std::common_type_t<
        typename std::remove_cvref_t<MatA>::value_type,
        typename std::remove_cvref_t<MatB>::value_type
    >;
    if(A.size() > B.size()) {
        Matrix<T> ret(std::forward<MatA>(A));
        ret -= B;
        return ret;
    }
    if(B.size() > A.size()) {
        Matrix<T> ret(std::forward<MatB>(B));
        ret -= A;
        return ret;
    }

    if constexpr (TempMatrix<MatA>) {
        Matrix<T> ret(std::forward<MatA>(A));
        ret -= B;
        return ret;
    } else {
        Matrix<T> ret(std::forward<MatB>(B));
        ret -= A;
        return ret;
    }
}

template<MatrixType MatB>
auto operator+(typename std::remove_cvref_t<MatB>::value_type a, MatB&& B) {
    using T = typename std::remove_cvref_t<MatB>::value_type;
    Matrix<T> ret(std::forward<MatB>(B));
    internal::scalar_op_to(ret, a, kernels::AddOp());
    return ret;
}

template<MatrixType MatB>
auto operator-(typename std::remove_cvref_t<MatB>::value_type a, MatB&& B) {
    using T = typename std::remove_cvref_t<MatB>::value_type;
    Matrix<T> ret(std::forward<MatB>(B));
    internal::scalar_op_to(ret, a, kernels::SubInvOp());
    return ret;
}

template<MatrixType MatA, MatrixType MatB>
auto Hadamard(MatA&& A, MatB&& B) {
    using T = std::common_type_t<
        typename std::remove_cvref_t<MatA>::value_type,
        typename std::remove_cvref_t<MatB>::value_type
    >;
    if(A.size() > B.size()) {
        Matrix<T> ret(std::forward<MatA>(A));
        ret.hadamard_(B);
        return ret;
    }
    if(B.size() > A.size()) {
        Matrix<T> ret(std::forward<MatB>(B));
        ret.hadamard_(A);
        return ret;
    }

    if constexpr (TempMatrix<MatA>) {
        Matrix<T> ret(std::forward<MatA>(A));
        ret.hadamard_(B);
        return ret;
    } else {
        Matrix<T> ret(std::forward<MatB>(B));
        ret.hadamard_(A);
        return ret;
    }
}

//TODO: fix it
template<MatrixType MatA, MatrixType MatB, typename Func>
auto Map(MatA&& A, MatB&& B, Func f) {
    using T = std::common_type_t<
        typename std::remove_cvref_t<MatA>::value_type,
        typename std::remove_cvref_t<MatB>::value_type
    >;
    if(A.size() > B.size()) {
        Matrix<T> ret(std::forward<MatA>(A));
        auto it = B.cbegin();
        for(auto& elem : ret.data()) {
            if(it == B.cend()) it.restart();
            elem = f(elem, *it);
        }
        return ret;
    }
    if(B.size() > A.size()) {
        Matrix<T> ret(std::forward<MatB>(B));
        auto it = A.cbegin();
        for(auto& elem : ret.data()) {
            if(it == A.cend()) it.restart();
            elem = f(*it, elem);
        }
        return ret;
    }

    // no circling for equally sized matrices A&B
    if constexpr (TempMatrix<MatA>) {
        Matrix<T> ret(std::forward<MatA>(A));
        auto it = B.cbegin();
        for(auto& elem : ret.data()) {
            elem = f(elem, *it);
        }
        return ret;
    } else {
        Matrix<T> ret(std::forward<MatB>(B));
        auto it = A.cbegin();
        for(auto& elem : ret.data()) {
            elem = f(*it, elem);
        }
        return ret;
    }
}
    
};