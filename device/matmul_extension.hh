#pragma once
#include "fwd.hh"
#include "matrix_base.hh"
#include "cuda_ops/matmul.hh"

namespace matlib::device {

template<typename Derived, typename T>
template<typename DerivedOther>
Matrix<T> MatrixBase<Derived,T>::operator*(const MatrixBase<DerivedOther, T>& other) const {
    return internal::matmul_generic(*this, other, CUBLAS_OP_N, CUBLAS_OP_N);
}

template<typename DerivedA, typename DerivedB, typename T>
Matrix<T> MatMul_AtB(const MatrixBase<DerivedA, T>& A, const MatrixBase<DerivedB, T>& B) {
    return internal::matmul_generic(A, B, CUBLAS_OP_T, CUBLAS_OP_N);
}

template<typename DerivedA, typename DerivedB, typename T>
Matrix<T> MatMul_ABt(const MatrixBase<DerivedA, T>& A, const MatrixBase<DerivedB, T>& B) {
    return internal::matmul_generic(A, B, CUBLAS_OP_N, CUBLAS_OP_T);
}

template<typename DerivedA, typename DerivedB, typename T>
Matrix<T> DotProduct(const MatrixBase<DerivedA, T>& A, const MatrixBase<DerivedB, T>& B) {
    return MatMul_AtB(A.unsqueeze(1), B.unsqueeze(1)).flatten(2);
}

template<typename DerivedImg, typename DerivedKer, typename T>
Matrix<T> Convolve(const MatrixBase<DerivedImg, T>& Img, const MatrixBase<DerivedKer, T>& Kernel) {
    //TODO: implement
    error("convolve not implemented");
}
    
};