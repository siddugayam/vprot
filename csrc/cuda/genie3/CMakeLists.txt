cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(vprot_genie3_standalone LANGUAGES CXX CUDA)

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

add_library(vprot_genie3 STATIC
  genie3_engine.cu
)

target_include_directories(vprot_genie3 PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${VPROT_ROOT}/csrc/common"
  "${VPROT_ROOT}/csrc/cuda/common"
)

target_link_libraries(vprot_genie3 PUBLIC
  ${VPROT_CUDART_TARGET}
  CUDA::cublas
  CUDA::cublasLt
  CUDA::cusolver
  ${CMAKE_DL_LIBS}
)

target_compile_definitions(vprot_genie3 PUBLIC VPROT_CUDA_BACKEND=1)
target_compile_options(vprot_genie3 PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -O3>
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wno-unused-parameter>
)

add_executable(vprot-genie3
  genie3_main.cu
)
target_link_libraries(vprot-genie3 PRIVATE vprot_genie3)
target_compile_options(vprot-genie3 PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -O3>
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wno-unused-parameter>
)

message(STATUS "vprot-genie3 configured for CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
