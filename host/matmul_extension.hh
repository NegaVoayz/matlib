#pragma once
#include "fwd.hh"
#include "matrix_base.hh"

namespace matlib::host {

template<typename DerivedA, typename DerivedB, typename T>
Matrix<T> MatMul_AtB(const MatrixBase<DerivedA, T>& A, const MatrixBase<DerivedB, T>& B) {
    if (!A.is_contiguous()) {
        return MatMul_AtB(Matrix<T>(static_cast<const DerivedA&>(A)), B);
    }
    if (!B.is_contiguous()) {
        return MatMul_AtB(A, Matrix<T>(static_cast<const DerivedB&>(B)));
    }
    
    // A: (N x M), B: (N x P) -> C: (M x P)
    const std::size_t N = A.dim(0);
    const std::size_t M = A.dim(1);
    const std::size_t P = B.dim(1);
    check(B.dim(0) == N, "Inner dimensions mismatch for AtB");

    Shape ans_dim = A.size() > B.size() ? A.dim() : B.dim();
    ans_dim[0] = M; ans_dim[1] = P;
    Matrix<T> C(ans_dim);

    const std::size_t sliceA = N * M;
    const std::size_t sliceB = N * P;
    const std::size_t sliceC = M * P;

    const std::size_t sizeA = A.size();
    const std::size_t sizeB = B.size();
    const std::size_t sizeC = C.size();

    std::size_t offsetA = 0;
    std::size_t offsetB = 0;
    std::size_t offsetC = 0;

    const T* A_ptr = A.data().data();
    const T* B_ptr = B.data().data();
    T* C_ptr = C.data().data();

    while (offsetC != sizeC) {
        if(offsetA == sizeA) offsetA = 0;
        if(offsetB == sizeB) offsetB = 0;
        const T* A_slice = A_ptr + offsetA;
        const T* B_slice = B_ptr + offsetB;
        T* C_slice = C_ptr + offsetC;

        for (std::size_t j = 0; j < P; ++j) {
            const T* B_col = B_slice + j * N;
            T* C_col = C_slice + j * M;
            for (std::size_t i = 0; i < M; ++i) {
                T sum = 0;
                // Inner loop over N (the shared dimension)
                // Both A and B are accessed with stride 1 (k++)
                const T* A_col = A_slice + i * N; 
                for (std::size_t k = 0; k < N; ++k) {
                    sum += A_col[k] * B_col[k]; 
                }
                C_col[i] = sum;
            }
        }

        offsetA += sliceA;
        offsetB += sliceB;
        offsetC += sliceC;
    }
    return C;
}

template<typename DerivedA, typename DerivedB, typename T>
Matrix<T> MatMul_ABt(const MatrixBase<DerivedA, T>& A, const MatrixBase<DerivedB, T>& B) {
    if (!A.is_contiguous()) {
        return MatMul_ABt(Matrix<T>(static_cast<const DerivedA&>(A)), B);
    }
    if (!B.is_contiguous()) {
        return MatMul_ABt(A, Matrix<T>(static_cast<const DerivedB&>(B)));
    }
    // A: (M x N), B: (P x N) -> C: (M x P)
    const std::size_t M = A.dim(0);
    const std::size_t N = A.dim(1);
    const std::size_t P = B.dim(0);
    check(B.dim(1) == N, "Inner dimensions mismatch for ABt");

    Shape ans_dim = A.size() > B.size() ? A.dim() : B.dim(); 
    ans_dim[0] = M; ans_dim[1] = P;
    Matrix<T> C(ans_dim);
    C = static_cast<T>(0); // Ensure result is zeroed for accumulation

    const std::size_t sliceA = M * N;
    const std::size_t sliceB = P * N;
    const std::size_t sliceC = M * P;

    const std::size_t sizeA = A.size();
    const std::size_t sizeB = B.size();
    const std::size_t sizeC = C.size();

    std::size_t offsetA = 0;
    std::size_t offsetB = 0;
    std::size_t offsetC = 0;
    
    const T* A_ptr = A.data().data();
    const T* B_ptr = B.data().data();
    T* C_ptr = C.data().data();

    while (offsetC != sizeC) {
        if(offsetA == sizeA) offsetA = 0;
        if(offsetB == sizeB) offsetB = 0;

        const T* A_slice = A_ptr + offsetA;
        const T* B_slice = B_ptr + offsetB;
        T* C_slice = C_ptr + offsetC;

        for (std::size_t k = 0; k < N; ++k) {         // Shared dimension (slow)
            const T* A_col = A_slice + k * M;
            const T* B_col = B_slice + k * P;
            for (std::size_t j = 0; j < P; ++j) {     // Column of B and C
                const T B_val = B_col[j];          // Constant for the inner loop
                T* C_col = C_slice + j * M;
                
                // Innermost loop over M (the fast dimension)
                // Both A and C are accessed with stride 1 (i++)
                for (std::size_t i = 0; i < M; ++i) {
                    C_col[i] += A_col[i] * B_val;
                }
            }
        }

        offsetA += sliceA;
        offsetB += sliceB;
        offsetC += sliceC;
    }
    return C;
}

template<typename DerivedA, typename DerivedB, typename T>
Matrix<T> DotProduct(const MatrixBase<DerivedA, T>& A, const MatrixBase<DerivedB, T>& B) {
    if (!A.is_contiguous()) {
        return DotProduct(Matrix<T>(static_cast<const DerivedA&>(A)), B);
    }
    if (!B.is_contiguous()) {
        return DotProduct(A, Matrix<T>(static_cast<const DerivedB&>(B)));
    }
    if (A.size() < B.size()) {
        return DotProduct(B, A);
    }
    
    // A: (N), B: (N) -> C: (1)
    const std::size_t N = A.dim(0);
    check(B.dim(0) == N, "Inner dimensions mismatch for AtB");

    Shape ans_dim(A.dim());
    ans_dim[0] = 1;
    Matrix<T> C(ans_dim);

    const std::size_t sizeB = B.size();
    const std::size_t sizeC = C.size();

    std::size_t offsetA = 0;
    std::size_t offsetB = 0;
    std::size_t offsetC = 0;

    const T* A_ptr = A.data().data();
    const T* B_ptr = B.data().data();
    T* C_ptr = C.data().data();

    while (offsetC != sizeC) {
        if(offsetB == sizeB) offsetB = 0;
        const T* A_col = A_ptr + offsetA;
        const T* B_col = B_ptr + offsetB;

        T sum{};
        for (std::size_t k = 0; k < N; ++k)
            sum += A_col[k] * B_col[k];
        C_ptr[offsetC] = sum;

        offsetA += N;
        offsetB += N;
        offsetC ++;
    }
    return C;
}

template<typename Derived, typename T>
Matrix<T> im2col(const MatrixBase<Derived, T>& Img, const Shape& KernelShape) {
    if(!Img.is_contiguous()) return im2col(Matrix<T>(static_cast<const Derived&>(Img)), KernelShape);
    const std::size_t kw = KernelShape[0];
    const std::size_t kh = KernelShape[1];
    const std::size_t c_in = Img.dim(2);
    
    const std::size_t w_img = Img.dim(0);
    const std::size_t h_img = Img.dim(1);
    
    const std::size_t w_out = w_img - kw + 1;
    const std::size_t h_out = h_img - kh + 1;
    
    const std::size_t k_total = kw * kh * c_in;
    const std::size_t spatial_out = w_out * h_out;

    // Output: [PatchSize, NumWindows, Batch...]
    // PatchSize = Kw * Kh * Cin
    // NumWindows = W_out * H_out
    Shape res_dim = { k_total, spatial_out };
    res_dim.reserve(Img.dim().size()-1);
    for (std::size_t i = 3; i < Img.dim().size(); ++i) {
        res_dim.push_back(Img.dim(i));
    }
    
    Matrix<T> res(res_dim);
    
    const std::size_t spatial_img_stride = w_img * h_img;
    const std::size_t full_img_stride = spatial_img_stride * c_in;
    const std::size_t num_batches = Img.size() / full_img_stride;

    for (std::size_t b = 0; b < num_batches; ++b) {
        const T* img_ptr = Img.data().data() + (b * full_img_stride);
        T* res_ptr = res.data().data() + (b * (k_total * spatial_out));

        for (std::size_t y = 0; y < h_out; ++y) {
            for (std::size_t x = 0; x < w_out; ++x) {
                // Determine which column in the result we are filling
                std::size_t win_idx = x + y * w_out;
                T* col_ptr = res_ptr + (win_idx * k_total);

                // Flatten the [Kw, Kh, Cin] volume into the column
                for (std::size_t c = 0; c < c_in; ++c) {
                    const T* channel_ptr = img_ptr + (c * spatial_img_stride);
                    
                    for (std::size_t ky = 0; ky < kh; ++ky) {
                        for (std::size_t kx = 0; kx < kw; ++kx) {
                            // Column-Major Indexing
                            std::size_t col_idx = kx + (ky * kw) + (c * kw * kh);
                            std::size_t img_idx = (x + kx) + (y + ky) * w_img;
                            col_ptr[col_idx] = channel_ptr[img_idx];
                        }
                    }
                }
            }
        }
    }
    return res;
}

template<typename Derived, typename T>
Matrix<T> col2im(const MatrixBase<Derived, T>& Col, const Shape& KernelShape, const Shape& ImgDim) {
    if(!Col.is_contiguous()) return col2im(Matrix<T>(static_cast<const Derived&>(Col)), KernelShape, ImgDim);
    const std::size_t kw = KernelShape[0];
    const std::size_t kh = KernelShape[1];
    
    const std::size_t w_img = ImgDim[0];
    const std::size_t h_img = ImgDim[1];
    const std::size_t c_in  = ImgDim[2];
    
    const std::size_t w_out = w_img - kw + 1;
    const std::size_t h_out = h_img - kh + 1;
    
    const std::size_t k_total = kw * kh * c_in;
    const std::size_t spatial_out = w_out * h_out;

    // Output: [W_img, H_img, C_in, Batch...]
    Shape res_dim = { w_img, h_img, c_in };
    res_dim.reserve(Col.dim().size()+1);
    for (std::size_t i = 2; i < Col.dim().size(); ++i) { // Col is [k_total, spatial_out, batches...]
        res_dim.push_back(Col.dim(i));
    }

    Matrix<T> res(res_dim);
    res = static_cast<T>(0); // Crucial: Initialize with 0 for accumulation

    const std::size_t spatial_img_stride = w_img * h_img;
    const std::size_t full_img_stride = spatial_img_stride * c_in;
    const std::size_t num_batches = Col.size() / (k_total * spatial_out);

    for (std::size_t b = 0; b < num_batches; ++b) {
        const T* col_ptr = Col.data().data() + (b * (k_total * spatial_out));
        T* img_ptr = res.data().data() + (b * full_img_stride);

        for (std::size_t y = 0; y < h_out; ++y) {
            for (std::size_t x = 0; x < w_out; ++x) {
                std::size_t win_idx = x + y * w_out;
                const T* patch_ptr = col_ptr + (win_idx * k_total);

                // Accumulate the flattened column back into the [W, H, C] volume
                for (std::size_t c = 0; c < c_in; ++c) {
                    T* channel_ptr = img_ptr + (c * spatial_img_stride);
                    
                    for (std::size_t ky = 0; ky < kh; ++ky) {
                        for (std::size_t kx = 0; kx < kw; ++kx) {
                            std::size_t col_idx = kx + (ky * kw) + (c * kw * kh);
                            std::size_t img_idx = (x + kx) + (y + ky) * w_img;
                            channel_ptr[img_idx] += patch_ptr[col_idx];
                        }
                    }
                }
            }
        }
    }
    return res;
}
    
};