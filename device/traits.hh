#pragma once
#include "fwd.hh"
#include <type_traits>

namespace matlib::device {

// Matrix Concept
template<typename T>
concept MatrixType = std::derived_from<std::remove_cvref_t<T>, MatrixBase<std::remove_cvref_t<T>, typename std::remove_cvref_t<T>::value_type>>;

// 1. check MatrixBase
template<typename T>
struct is_matrix_base_derived : std::bool_constant<MatrixType<T>> {};

// 2. check Matrix
template<typename T>
struct is_matrix : std::false_type {};

template<typename T>
struct is_matrix<MatrixBase<Matrix<T>,T>> : std::true_type {};

template<typename T>
struct is_matrix<Matrix<T>> : std::true_type {};

template<typename T>
struct is_matrix<const Matrix<T>> : std::true_type {};

// 3. check MatrixView
template<typename T>
struct is_matrix_view : std::false_type {};

template<typename T>
struct is_matrix_view<MatrixBase<MatrixView<T>,T>> : std::true_type {};

template<typename T>
struct is_matrix_view<MatrixView<T>> : std::true_type {};

// 3. check const MatrixView
template<typename T>
struct is_matrix_view_const : std::false_type {};

template<typename T>
struct is_matrix_view_const<MatrixBase<MatrixView<const T>,T>> : std::true_type {};

template<typename T>
struct is_matrix_view_const<MatrixView<const T>> : std::true_type {};

// Mutable Concept
template<typename T>
concept Mutable = !is_matrix_view_const<T>::value;

// TempMatrix Concept
template<typename T>
concept TempMatrix = MatrixType<T> &&  // should be some matrix
                     std::is_rvalue_reference_v<T&&> &&  // should be right value
                     is_matrix<std::remove_cvref_t<T>>::value; // should not be any view
    
}