cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(vprot_invfold LANGUAGES CXX CUDA)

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

if(NOT TARGET vprot_common)
  add_library(vprot_common INTERFACE)
  target_include_directories(vprot_common INTERFACE
    "${VPROT_ROOT}/csrc/common"
    "${VPROT_ROOT}/csrc/cuda/common"
  )
  target_link_libraries(vprot_common INTERFACE
    ${VPROT_CUDART_TARGET}
    CUDA::cublas
    CUDA::cublasLt
    ${CMAKE_DL_LIBS}
  )
  target_compile_definitions(vprot_common INTERFACE VPROT_CUDA_BACKEND=1)
  target_compile_options(vprot_common INTERFACE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
  )
endif()

add_library(vprot_invfold STATIC
  esm_if1.cu
  caliby.cu
)
target_include_directories(vprot_invfold PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}"
)
target_link_libraries(vprot_invfold PUBLIC vprot_common)
target_compile_options(vprot_invfold PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -O3>
  $<$<COMPILE_LANGUAGE:CXX>:-O3>
)

add_executable(vprot-esm-if1
  esm_if1_main.cu
)
target_link_libraries(vprot-esm-if1 PRIVATE vprot_invfold)
target_compile_options(vprot-esm-if1 PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -O3>
  $<$<COMPILE_LANGUAGE:CXX>:-O3>
)

add_executable(vprot-caliby
  caliby_main.cu
)
target_link_libraries(vprot-caliby PRIVATE vprot_invfold)
target_compile_options(vprot-caliby PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -O3>
  $<$<COMPILE_LANGUAGE:CXX>:-O3>
)

message(STATUS "vprot_invfold configured for CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
