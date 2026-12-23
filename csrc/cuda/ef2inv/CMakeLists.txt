cmake_minimum_required(VERSION 3.24)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(vprot_ef2inv LANGUAGES CXX CUDA)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    if(NOT CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES "80;89;90;120")
    endif()
    find_package(CUDAToolkit REQUIRED)
    find_package(Threads REQUIRED)
endif()

get_filename_component(VPROT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)

add_library(vprot_ef2inv STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/ef2inv_engine.cu
)

target_include_directories(vprot_ef2inv PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${VPROT_ROOT}/csrc/common
    ${VPROT_ROOT}/csrc/cuda/common
    ${VPROT_ROOT}/third_party/colabfold-cuda/grad
)

target_compile_definitions(vprot_ef2inv PUBLIC VPROT_CUDA_BACKEND)

target_compile_options(vprot_ef2inv PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;--threads=4>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-O3,-fPIC>
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -fPIC>
)

target_link_libraries(vprot_ef2inv PUBLIC
    CUDA::cudart_static
    CUDA::cublas
    CUDA::cublasLt
    Threads::Threads
    ${CMAKE_DL_LIBS}
)

add_executable(vprot-ef2inv
    ${CMAKE_CURRENT_SOURCE_DIR}/ef2inv_main.cu
)

target_link_libraries(vprot-ef2inv PRIVATE
    vprot_ef2inv
    CUDA::cudart_static
    CUDA::cublas
    CUDA::cublasLt
    Threads::Threads
    ${CMAKE_DL_LIBS}
)

target_compile_options(vprot-ef2inv PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-O3>
)

set_target_properties(vprot-ef2inv PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    BUILD_RPATH "$ORIGIN;${CUDAToolkit_LIBRARY_DIR}"
)

message(STATUS "vprot-ef2inv configured for CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
