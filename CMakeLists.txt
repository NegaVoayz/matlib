cmake_minimum_required(VERSION 3.18)
project(matlib LANGUAGES CXX)

# 构建选项
option(USE_CUDA "Enable CUDA GPU support" ON)

# 设置 C++ 标准
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 编译选项
if(MSVC)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /EHsc /Zc:preprocessor")
endif()

set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -g -O0")
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O2")

# CUDA 配置（可选）
if(USE_CUDA)
    # 启用 CUDA 语言支持
    enable_language(CUDA)
    
    # 设置 CUDA 工具包路径（你指定的路径）
    set(CUDA_TOOLKIT_ROOT_DIR "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2" CACHE PATH "CUDA Toolkit root directory")
    
    # 设置 CUDA 标准
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    
    # CUDA 编译选项
    if(MSVC)
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=/Zc:preprocessor")
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=/EHsc")
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=/execution-charset:utf-8")
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=/source-charset:utf-8")
    endif()
    
    set(CMAKE_CUDA_FLAGS_DEBUG "${CMAKE_CUDA_FLAGS_DEBUG} -g -G -O0")
    set(CMAKE_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE} -O2")
    
    # 设置 CUDA 架构（RTX 5070 - 预计 compute capability 12.0 或 12.x）
    set(CMAKE_CUDA_ARCHITECTURES "89-real;90-real;120-real" CACHE STRING "CUDA architectures")
    
    # 可选：生成可重定位设备代码
    # set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -rdc=true")
    
    message(STATUS "CUDA support: ENABLED")
    message(STATUS "  CUDA Toolkit: ${CUDA_TOOLKIT_ROOT_DIR}")
    message(STATUS "  CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
else()
    message(STATUS "CUDA support: DISABLED")
endif()

# 设置源文件目录结构
set(INCLUDE_ROOT ${CMAKE_CURRENT_SOURCE_DIR})

# 定义 INTERFACE 库
add_library(matlib INTERFACE)

# 公共 include 目录（根目录 + host 目录）
target_include_directories(matlib INTERFACE
    ${INCLUDE_ROOT}
    ${INCLUDE_ROOT}/host      # 允许直接 #include "matrix.hh"
)

# 根据 USE_CUDA 添加 device 目录
if(USE_CUDA)
    target_include_directories(matlib INTERFACE
        ${INCLUDE_ROOT}/device  # 允许直接 #include "matrix.hh" (device版本)
    )
endif()

# CUDA 相关配置
if(USE_CUDA)
    # CUDA include 目录
    target_include_directories(matlib INTERFACE
        ${CUDA_TOOLKIT_ROOT_DIR}/include
    )
    
    # CUDA 库路径
    target_link_directories(matlib INTERFACE
        ${CUDA_TOOLKIT_ROOT_DIR}/lib/x64
    )
    
    # 链接 CUDA 运行时库
    target_link_libraries(matlib INTERFACE cudart cublas)
    
    # 定义宏，用于条件编译
    target_compile_definitions(matlib INTERFACE USE_CUDA=1)

    set_target_properties(matlib PROPERTIES 
        INTERFACE_USE_CUDA TRUE
    )
else()
    # 定义宏，标识无 CUDA 环境
    target_compile_definitions(matlib INTERFACE USE_CUDA=0)

    set_target_properties(matlib PROPERTIES 
        INTERFACE_USE_CUDA FALSE
    )
endif()

# 测试可执行文件
option(BUILD_TESTS "Build test executables" ON)

if(BUILD_TESTS)
    # 查找所有测试源文件
    file(GLOB TEST_SOURCES "tests/*.cu" "tests/*.cpp" "tests/*.cc")
    
    foreach(test_file ${TEST_SOURCES})
        get_filename_component(test_name ${test_file} NAME_WE)
        
        if(USE_CUDA OR NOT (test_file MATCHES "\\.cu$"))
            if(test_file MATCHES "\\.cu$" AND NOT USE_CUDA)
                message(STATUS "Skipping CUDA test ${test_name} (USE_CUDA=OFF)")
                continue()
            endif()
            
            add_executable(${test_name} ${test_file})
            target_link_libraries(${test_name} matlib)
            target_include_directories(${test_name} PRIVATE 
                ${INCLUDE_ROOT}
                ${INCLUDE_ROOT}/host
            )
            
            if(USE_CUDA)
                target_include_directories(${test_name} PRIVATE 
                    ${INCLUDE_ROOT}/device
                )
            endif()
            
            # 设置 CUDA 架构（仅当文件是 .cu 且 USE_CUDA 启用时）
            if(USE_CUDA AND test_file MATCHES "\\.cu$")
                set_target_properties(${test_name} PROPERTIES
                    CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
                )
            endif()
            
            message(STATUS "Added test executable: ${test_name} from ${test_file}")
        endif()
    endforeach()
endif()

# 打印配置摘要
message(STATUS "")
message(STATUS "=== Configuration Summary ===")
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "USE_CUDA: ${USE_CUDA}")
if(USE_CUDA)
    message(STATUS "CUDA Standard: ${CMAKE_CUDA_STANDARD}")
endif()
message(STATUS "C++ Standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "Build tests: ${BUILD_TESTS}")
message(STATUS "==============================")