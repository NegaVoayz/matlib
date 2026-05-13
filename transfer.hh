#pragma once

#include "host/matrix_base.hh"
#include "device/matrix_base.hh"

namespace matlib {
    template<typename Derived, typename T>
    device::Matrix<T> host::MatrixBase<Derived,T>::toDevice() const {
        if(!is_contiguous_) return host::Matrix<T>(derived()).toDevice();
        device::Matrix<T> result(dim_);
        cudaMemcpy(result.data(), data(), 
                   size_ * sizeof(T), 
                   cudaMemcpyHostToDevice);
        return result;
    }

    template<typename Derived, typename T>
    host::Matrix<T> device::MatrixBase<Derived,T>::toHost() const {
        if(!is_contiguous_) return device::Matrix<T>(derived()).toHost();
        host::Matrix<T> result(dim_);
        cudaMemcpy(result.data(), data(), 
                   size_ * sizeof(T), 
                   cudaMemcpyDeviceToHost);
        return result;
    }
};