cmake_minimum_required(VERSION 3.24)

# Supports both standalone builds (`cmake -S csrc/cuda/atlasfold -B build_atlasfold`)
# and subdirectory inclusion from root CMakeLists.txt (`add_subdirectory(csrc/cuda/atlasfold)`).
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(vprot_atlasfold LANGUAGES CXX CUDA)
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

  get_filename_component(VPROT_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)

  add_library(vprot_common INTERFACE)
  target_include_directories(vprot_common INTERFACE
    "${VPROT_ROOT_DIR}/csrc/common"
    "${VPROT_ROOT_DIR}/csrc/cuda/common"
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

add_library(vprot_atlasfold STATIC
  atlaslm_runner.cu
  atlasfold_trunk.cu
  atlasfold_diffusion.cu
  atlasfold_engine.cu
)
target_include_directories(vprot_atlasfold PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}"
)
target_link_libraries(vprot_atlasfold PUBLIC vprot_common)
target_compile_options(vprot_atlasfold PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -O3>
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
)

add_executable(vprot-atlasfold
  atlasfold_main.cu
)
target_link_libraries(vprot-atlasfold PRIVATE vprot_atlasfold)
target_compile_options(vprot-atlasfold PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -O3>
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
)
