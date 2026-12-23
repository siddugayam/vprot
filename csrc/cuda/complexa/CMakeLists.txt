cmake_minimum_required(VERSION 3.24)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(vprot_complexa LANGUAGES CXX CUDA)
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

add_library(vprot_complexa STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/complexa_engine.cu
)

target_include_directories(vprot_complexa PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${VPROT_ROOT}/csrc/common
    ${VPROT_ROOT}/csrc/cuda/common
    ${VPROT_ROOT}/csrc/cuda/boltzgen
)

target_compile_definitions(vprot_complexa PUBLIC VPROT_CUDA_BACKEND)

target_compile_options(vprot_complexa PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-O3,-fPIC>
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -fPIC>
)

target_link_libraries(vprot_complexa PUBLIC
    CUDA::cudart_static
    CUDA::cublas
    Threads::Threads
    ${CMAKE_DL_LIBS}
)

add_executable(vprot-complexa
    ${CMAKE_CURRENT_SOURCE_DIR}/complexa_main.cu
)

target_link_libraries(vprot-complexa PRIVATE
    vprot_complexa
    CUDA::cudart_static
    CUDA::cublas
    Threads::Threads
    ${CMAKE_DL_LIBS}
)

target_compile_options(vprot-complexa PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-O3>
)

set_target_properties(vprot-complexa PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    BUILD_RPATH "$ORIGIN;${CUDAToolkit_LIBRARY_DIR}"
)

message(STATUS "vprot-complexa configured for CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
