cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(vprot_rfdiff1_standalone LANGUAGES CXX CUDA)

  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)

  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "80;89;90;120")
  endif()

  option(VPROT_STATIC_CUDART "Link CUDA runtime statically" ON)

  find_package(CUDAToolkit REQUIRED)
  set(CMAKE_BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}")
  if(VPROT_STATIC_CUDART)
    set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
    set(VPROT_CUDART_TARGET CUDA::cudart_static)
  else()
    set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
    set(VPROT_CUDART_TARGET CUDA::cudart)
  endif()
endif()

get_filename_component(VPROT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)

add_library(vprot_rfdiff1 STATIC
  "${VPROT_ROOT}/csrc/cuda/rfantibody/se3.cu"
  "${VPROT_ROOT}/csrc/cuda/rfantibody/rfdiff_engine.cu"
  rfdiff1_engine.cu
)
target_include_directories(vprot_rfdiff1 PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${VPROT_ROOT}/csrc/common"
  "${VPROT_ROOT}/csrc/cuda/common"
  "${VPROT_ROOT}/csrc/cuda/rfantibody"
)
target_compile_definitions(vprot_rfdiff1 PUBLIC VPROT_CUDA_BACKEND=1)
target_link_libraries(vprot_rfdiff1 PUBLIC
  ${VPROT_CUDART_TARGET}
  CUDA::cublas
  CUDA::cublasLt
  ${CMAKE_DL_LIBS}
)
target_compile_options(vprot_rfdiff1 PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -O3>
  $<$<COMPILE_LANGUAGE:CXX>:-O3>
)

add_executable(vprot-rfdiff1
  rfdiff1_main.cu
)
target_link_libraries(vprot-rfdiff1 PRIVATE vprot_rfdiff1)
target_compile_options(vprot-rfdiff1 PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -O3>
  $<$<COMPILE_LANGUAGE:CXX>:-O3>
)

message(STATUS "vprot-rfdiff1 configured for CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
