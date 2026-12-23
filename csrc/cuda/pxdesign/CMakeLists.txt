cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(vprot_pxdesign_standalone LANGUAGES CXX CUDA)

  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)

  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "80;89;90;120")
  endif()

  option(VPROT_STATIC_CUDART "Link CUDA runtime statically for portable prebuilt binaries" ON)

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

add_library(vprot_pxdesign STATIC
  pxdesign_engine.cu
)

target_include_directories(vprot_pxdesign PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${VPROT_ROOT}/csrc/common"
  "${VPROT_ROOT}/csrc/cuda/common"
  "${VPROT_ROOT}/csrc/cuda/boltzgen"
)

target_link_libraries(vprot_pxdesign PUBLIC
  ${VPROT_CUDART_TARGET}
  CUDA::cublas
  CUDA::cublasLt
  ${CMAKE_DL_LIBS}
)

target_compile_definitions(vprot_pxdesign PUBLIC VPROT_CUDA_BACKEND=1)
target_compile_options(vprot_pxdesign PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -O3>
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wno-unused-parameter>
)

add_executable(vprot-pxdesign
  pxdesign_main.cu
)
target_link_libraries(vprot-pxdesign PRIVATE vprot_pxdesign)
target_compile_options(vprot-pxdesign PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -O3>
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wno-unused-parameter>
)

message(STATUS "vprot-pxdesign configured for CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
