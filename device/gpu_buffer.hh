#pragma once

#include <span>
#include <cuda_runtime.h>
#include "cuda_ops/contiguity.hh"

namespace matlib::device::internal {

template<typename T>
class GPUSpan;

template<typename T>
class GPUBuffer;

template<typename T>
class GPUSpan {
private:
    T* d_ptr = nullptr;
    size_t size_ = 0;
    
public:
    GPUSpan(const GPUBuffer<T>& buff) : d_ptr(buff.data()), size_(buff.size()) {}
    GPUSpan(const GPUSpan<T>& span) : d_ptr(span.data()), size_(span.size()) {}
    GPUSpan(T* ptr, size_t size) : d_ptr(ptr), size_(size) {}
    GPUSpan(const T* ptr, size_t size) = delete;
    
    ~GPUSpan() = default;

    GPUSpan<T>& operator=(const GPUBuffer<T>& buff) {
        d_ptr = buff.data();
        size_ = buff.size();
        return *this;
    }

    GPUSpan<T>& operator=(const GPUSpan<T>& span) {
        d_ptr = span.data();
        size_ = span.size();
        return *this;
    }
    
    // 下载到 vector
    std::vector<T> to_host() const {
        std::vector<T> host_data(size_);
        cudaMemcpy(host_data.data(), d_ptr, 
                   size_ * sizeof(T), 
                   cudaMemcpyDeviceToHost);
        return host_data;
    }
    
    // 暴露非拥有视图
    GPUSpan<T> span() const {
        return GPUSpan<T>(d_ptr, size_);
    }

    operator GPUSpan<const T>() const {
        return GPUSpan<const T>(d_ptr, size_);
    }
    
    T* data() const { return d_ptr; }
    size_t size() const { return size_; }
};

template<typename T>
class GPUSpan<const T> {
private:
    const T* d_ptr = nullptr;
    size_t size_ = 0;
    
public:
    GPUSpan(const GPUBuffer<T>& buff) : d_ptr(buff.data()), size_(buff.size()) {}
    GPUSpan(const GPUSpan<const T>& span) : d_ptr(span.data()), size_(span.size()) {}
    
    // 从非 const GPUSpan 转换构造
    GPUSpan(const GPUSpan<T>& span) : d_ptr(span.data()), size_(span.size()) {}
    
    // 从 const 指针构造
    GPUSpan(const T* ptr, size_t size) : d_ptr(ptr), size_(size) {}
    
    ~GPUSpan() = default;
    
    GPUSpan<const T>& operator=(const GPUBuffer<T>& buff) {
        d_ptr = buff.data();
        size_ = buff.size();
        return *this;
    }
    
    GPUSpan<const T>& operator=(const GPUSpan<const T>& span) {
        d_ptr = span.data();
        size_ = span.size();
        return *this;
    }
    
    // 下载到 vector
    std::vector<T> to_host() const {
        std::vector<T> host_data(size_);
        cudaMemcpy(host_data.data(), d_ptr, 
                   size_ * sizeof(T), 
                   cudaMemcpyDeviceToHost);
        return host_data;
    }
    
    GPUSpan<const T> span() const { return *this; }
    
    const T* data() const { return d_ptr; }
    size_t size() const { return size_; }
    
    const T& operator[](size_t idx) const { return d_ptr[idx]; }
};

template<typename T>
class GPUBuffer {
private:
    T* d_ptr = nullptr;
    size_t size_ = 0;
    
public:
    GPUBuffer() = default;

    GPUBuffer(size_t elements) : size_(elements) {
        cudaMalloc(&d_ptr, size_ * sizeof(T));
    }
    
    ~GPUBuffer() {
        cudaFree(d_ptr);
    }

     // ========== 1. GPU pointer + size (direct D2D) ==========
    GPUBuffer(const T* gpu_src, size_t size) : size_(size) {
        cudaMalloc(&d_ptr, size * sizeof(T));
        cudaMemcpy(d_ptr, gpu_src, size * sizeof(T), cudaMemcpyDeviceToDevice);
    }
    
    // ========== 2. GPU pointer + stride + size (through kernel) ==========
    GPUBuffer(const T* gpu_src, size_t size, 
          std::span<const std::size_t> dim, 
          std::span<const std::size_t> stride) : size_(size) {
        
        cudaMalloc(&d_ptr, size * sizeof(T));
        
        copy_to_contiguous(d_ptr, gpu_src, size, dim, stride);
    }

    GPUBuffer(const std::span<T>& host_data) 
        : size_(host_data.size()) {
        cudaMalloc(&d_ptr, size_ * sizeof(T));
        cudaMemcpy(d_ptr, host_data.data(), 
                   size_ * sizeof(T), 
                   cudaMemcpyHostToDevice);
    }
    
    // copy
    GPUBuffer(const GPUBuffer& other) : size_(other.size_) {
        cudaMalloc(&d_ptr, other.size_ * sizeof(T));
        cudaMemcpy(d_ptr, other.d_ptr, other.size_ * sizeof(T), cudaMemcpyDeviceToDevice);
    }

    GPUBuffer& operator=(const GPUBuffer& other) {
        if(size_ != other.size_) {
            cudaFree(d_ptr);
            cudaMalloc(&d_ptr, other.size_ * sizeof(T));
            size_ = other.size_;
        }
        cudaMemcpy(d_ptr, other.d_ptr, other.size_ * sizeof(T), cudaMemcpyDeviceToDevice);
        return *this;
    }
    
    // move
    GPUBuffer(GPUBuffer&& other) noexcept 
        : d_ptr(std::exchange(other.d_ptr, nullptr))
        , size_(other.size_) {}
    
    GPUBuffer& operator=(GPUBuffer&& other) noexcept {
        if (this != &other) {
            cudaFree(d_ptr);
            d_ptr = std::exchange(other.d_ptr, nullptr);
            size_ = other.size_;
        }
        return *this;
    }

    void to_device(const T* host_ptr, size_t size) {
        if(size_ != size) {
            cudaFree(d_ptr);
            cudaMalloc(&d_ptr, size * sizeof(T));
            size_ = size;
        }
        cudaMemcpy(d_ptr, host_ptr, 
                   size_ * sizeof(T), 
                   cudaMemcpyHostToDevice);
    }

    void to_device(std::span<const T> src) {
        to_device(src.data(), src.size());
    }
    
    // 下载到 vector
    std::vector<T> to_host() const {
        std::vector<T> host_data(size_);
        cudaMemcpy(host_data.data(), d_ptr, 
                   size_ * sizeof(T), 
                   cudaMemcpyDeviceToHost);
        return host_data;
    }
    
    // 暴露非拥有视图
    GPUSpan<T> span() const {
        return GPUSpan<T>(d_ptr, size_);
    }
    
    GPUSpan<const T> cspan() const {
        return GPUSpan<const T>(d_ptr, size_);
    }

    operator GPUSpan<T>() const {
        return span();
    }

    operator GPUSpan<const T>() const {
        return cspan();
    }
    
    T* data() { return d_ptr; }
    const T* data() const { return d_ptr; }
    size_t size() const { return size_; }
};

}