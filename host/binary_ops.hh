#pragma once
#include "matrix_base.hh"

namespace matlib::host {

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
    for(auto& elem : ret.data()) elem = a + elem;
    return ret;
}

template<MatrixType MatB>
auto operator-(typename std::remove_cvref_t<MatB>::value_type a, MatB&& B) {
    using T = typename std::remove_cvref_t<MatB>::value_type;
    Matrix<T> ret(std::forward<MatB>(B));
    for(auto& elem : ret.data()) elem = a - elem;
    return ret;
}

template<MatrixType MatB>
auto operator-(MatB&& B) {
    using T = typename std::remove_cvref_t<MatB>::value_type;
    Matrix<T> ret(std::forward<MatB>(B));
    for(auto& elem : ret.data()) elem = -elem;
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
        for(auto& elem : ret.data()) {;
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

// m,n n,p -> m,p
template<typename Derived, typename T>
template<typename DerivedOther>
Matrix<T> MatrixBase<Derived,T>::operator*(const MatrixBase<DerivedOther, T>& other) const {
    // 1. Ensure both are contiguous for high-performance pointer math
    if (!this->is_contiguous_) {
        return Matrix<T>(derived()) * other;
    }
    if (!other.is_contiguous()) {
        return (*this) * Matrix<T>(other.derived());
    }

    // 2. Validate inner dimensions (M x N) * (N x P)
    const std::size_t M = dim_[0];
    const std::size_t N = dim_[1];
    const std::size_t P = other.dim(1);
    
    check(other.dim(0) == N, "Matrix multiplication inner dimensions must match.");

    // 3. Prepare result dimensions and batch logic
    // Example: {3,4, 5,6} * {4,2, 5,6} -> ans_dim = {3,2, 5,6}
    Shape ans_dim = size() > other.size() ? dim_ : other.dim();
    ans_dim[0] = M; ans_dim[1] = P;
    Matrix<T> C(ans_dim);

    // Batch calculations
    const std::size_t sliceA = M * N;
    const std::size_t sliceB = N * P;
    const std::size_t sliceC = M * P;

    const std::size_t sizeA = size();
    const std::size_t sizeB = other.size();
    const std::size_t sizeC = C.size();

    std::size_t offsetA = 0;
    std::size_t offsetB = 0;
    std::size_t offsetC = 0;

    const T* A_ptr = data().data();
    const T* B_ptr = other.data().data();
    T* C_ptr = C.data().data();

    // 4. Core Multi-Dimensional Batch Loop
    while (offsetC != sizeC) {
        if(offsetA == sizeA) offsetA = 0;
        if(offsetB == sizeB) offsetB = 0;
        // Find the start of the current 2D slice for A, B, and C
        const T* A_slice = A_ptr + offsetA;
        const T* B_slice = B_ptr + offsetB;
        T* C_slice = C_ptr + offsetC;

        // Standard 2D Gemm (Column-Major)
        // C[i, j] = sum(A[i, k] * B[k, j])
        for (std::size_t j = 0; j < P; ++j) {           // Columns of B/C
            const T* B_col = B_slice + j * N;
            T* C_col = C_slice + j * M;
            for (std::size_t i = 0; i < M; ++i) {       // Rows of A/C
                T sum{};
                for (std::size_t k = 0; k < N; ++k) {   // Inner dim
                    // Column-Major Indexing: [row + col * row_count]
                    // A[i, k] -> i + k * M
                    // B[k, j] -> k + j * N
                    sum += A_slice[i + k * M] * B_col[k];
                }
                // C[i, j] -> i + j * M
                C_col[i] = sum;
            }
        }
        
        offsetA += sliceA;
        offsetB += sliceB;
        offsetC += sliceC;
    }

    return C;
}

};