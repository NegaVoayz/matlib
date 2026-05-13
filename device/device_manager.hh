#pragma once

#include <cublas_v2.h>
#include <iostream>

namespace matlib::device {

class DeviceManager {
private:
    cublasHandle_t handle = nullptr;
    
    DeviceManager() noexcept { 
        cublasCreate(&handle);
    }
    
    ~DeviceManager() noexcept {
        if (handle) cublasDestroy(handle);
    }
    
public:
    DeviceManager(const DeviceManager&) = delete;
    DeviceManager& operator=(const DeviceManager&) = delete;
    
    static DeviceManager& getInstance() noexcept {
        static DeviceManager mgr{};  // 函数内静态变量，线程安全
        return mgr;
    }
    
    static cublasHandle_t get_cublas_handle() noexcept {
        return getInstance().handle;
    }
};

};