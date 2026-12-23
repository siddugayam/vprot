cmake_minimum_required(VERSION 3.21)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(vprot_genie3_rocm LANGUAGES CXX HIP)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_HIP_STANDARD 17)
    set(CMAKE_HIP_STANDARD_REQUIRED ON)
    if(NOT CMAKE_HIP_ARCHITECTURES)
        set(CMAKE_HIP_ARCHITECTURES "gfx908;gfx90a;gfx942")
    endif()
    find_package(hip REQUIRED)
    find_package(rocblas REQUIRED)
    find_package(rocsolver REQUIRED)
    set(VPROT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
else()
    set(VPROT_ROOT "${CMAKE_SOURCE_DIR}")
    find_package(rocsolver REQUIRED)
endif()

set(VPROT_ROCM_COMMON_DIR "${VPROT_ROOT}/csrc/rocm/common")
set(VPROT_COMMON_DIR      "${VPROT_ROOT}/csrc/common")
set(VPROT_CUDA_GENIE3_DIR "${VPROT_ROOT}/csrc/cuda/genie3")

add_library(vprot_genie3 STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/genie3_engine.hip"
)
target_include_directories(vprot_genie3 PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${VPROT_ROCM_COMMON_DIR}"
    "${VPROT_COMMON_DIR}"
    "${VPROT_CUDA_GENIE3_DIR}"
)
target_compile_definitions(vprot_genie3 PUBLIC
    VPROT_BACKEND_ROCM=1
    __HIP_PLATFORM_AMD__=1
)
target_compile_options(vprot_genie3 PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-O3>
)
target_link_libraries(vprot_genie3 PUBLIC
    roc::rocblas
    roc::rocsolver
    hip::host
)

add_executable(vprot-genie3
    "${CMAKE_CURRENT_SOURCE_DIR}/genie3_main.hip"
)
target_link_libraries(vprot-genie3 PRIVATE vprot_genie3)
target_compile_options(vprot-genie3 PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-O3>
)

message(STATUS "vprot-genie3 (ROCm/HIP) configured for architectures: ${CMAKE_HIP_ARCHITECTURES}")
