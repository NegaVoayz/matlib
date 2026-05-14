#pragma once
#include "fwd.hh"
#include "matrix_base.hh"
#include "cuda_ops/matmul.hh"
#include "cuda_ops/group.hh"
#include "binary_ops.hh"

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

template<MatrixType MatA, MatrixType MatB>
auto DotProduct(MatA&& A, MatB&& B) {
    auto temp = Hadamard(std::forward<MatA>(A), std::forward<MatB>(B));
    return internal::group_reduce(temp, 1, functors::AddReduceOp());
}

template<typename DerivedImg, typename DerivedKer, typename T>
Matrix<T> Convolve(const MatrixBase<DerivedImg, T>& Img, const MatrixBase<DerivedKer, T>& Kernel) {
    //TODO: implement
    error("convolve not implemented");
}
    
}