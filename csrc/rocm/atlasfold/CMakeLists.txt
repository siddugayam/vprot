cmake_minimum_required(VERSION 3.21)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(vprot_atlasfold_rocm LANGUAGES CXX HIP)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_HIP_STANDARD 17)
    set(CMAKE_HIP_STANDARD_REQUIRED ON)
    if(NOT CMAKE_HIP_ARCHITECTURES)
        set(CMAKE_HIP_ARCHITECTURES "gfx908;gfx90a;gfx942")
    endif()
    find_package(hip REQUIRED)
    find_package(rocblas REQUIRED)
    set(VPROT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
else()
    set(VPROT_ROOT "${CMAKE_SOURCE_DIR}")
endif()

set(VPROT_ROCM_COMMON_DIR    "${VPROT_ROOT}/csrc/rocm/common")
set(VPROT_COMMON_DIR         "${VPROT_ROOT}/csrc/common")
set(VPROT_CUDA_ATLASFOLD_DIR "${VPROT_ROOT}/csrc/cuda/atlasfold")

add_library(vprot_atlasfold STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/atlaslm_runner.hip"
    "${CMAKE_CURRENT_SOURCE_DIR}/atlasfold_trunk.hip"
    "${CMAKE_CURRENT_SOURCE_DIR}/atlasfold_diffusion.hip"
    "${CMAKE_CURRENT_SOURCE_DIR}/atlasfold_engine.hip"
)
target_include_directories(vprot_atlasfold PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${VPROT_ROCM_COMMON_DIR}"
    "${VPROT_COMMON_DIR}"
    "${VPROT_CUDA_ATLASFOLD_DIR}"
)
target_compile_definitions(vprot_atlasfold PUBLIC
    VPROT_BACKEND_ROCM=1
    __HIP_PLATFORM_AMD__=1
)
target_compile_options(vprot_atlasfold PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-O3>
)
target_link_libraries(vprot_atlasfold PUBLIC
    roc::rocblas
    hip::host
)

add_executable(vprot-atlasfold
    "${CMAKE_CURRENT_SOURCE_DIR}/atlasfold_main.hip"
)
target_link_libraries(vprot-atlasfold PRIVATE vprot_atlasfold)
target_compile_options(vprot-atlasfold PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-O3>
)

message(STATUS "vprot-atlasfold (ROCm/HIP) configured for architectures: ${CMAKE_HIP_ARCHITECTURES}")
