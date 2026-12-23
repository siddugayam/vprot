cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(vprot_mosaic LANGUAGES CXX CUDA)

  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)

  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "80;89;90;120")
  endif()

  find_package(CUDAToolkit REQUIRED)
  set(_MOSAIC_FFI_DEFAULT ON)
else()
  if(DEFINED VPROT_BUILD_PYTHON)
    set(_MOSAIC_FFI_DEFAULT ${VPROT_BUILD_PYTHON})
  else()
    set(_MOSAIC_FFI_DEFAULT OFF)
  endif()
endif()

option(VPROT_MOSAIC_BUILD_FFI "Build nanobind JAX XLA FFI extension (_core)" ${_MOSAIC_FFI_DEFAULT})
option(VPROT_MOSAIC_STATIC_CUDART "Statically link CUDA runtime into _core to avoid JAX wheel conflicts" ON)

set(VPROT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
set(VPROT_COMMON_DIR "${VPROT_ROOT}/csrc/common")
set(VPROT_CUDA_COMMON_DIR "${VPROT_ROOT}/csrc/cuda/common")
set(COLABFOLD_ROOT "${VPROT_ROOT}/third_party/colabfold-cuda")
set(COLABFOLD_GRAD_DIR "${COLABFOLD_ROOT}/grad")
set(COLABFOLD_AF3_DIR "${COLABFOLD_ROOT}/af3/src")
set(COLABFOLD_FEAT_DIR "${COLABFOLD_ROOT}/cpp/featurise")

set(JAX_FFI_INCLUDE_DIR "")
if(VPROT_MOSAIC_BUILD_FFI)
  find_package(Python 3.12 COMPONENTS Interpreter Development.Module REQUIRED)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE NB_DIR
    RESULT_VARIABLE NB_RES
  )
  if(NOT NB_RES EQUAL 0)
    message(FATAL_ERROR "Failed to locate nanobind cmake dir via ${Python_EXECUTABLE}")
  endif()
  list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")
  find_package(nanobind CONFIG REQUIRED)

  execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "import jax.ffi; print(jax.ffi.include_dir())"
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE JAX_FFI_INCLUDE_DIR
    RESULT_VARIABLE JAX_RES
  )
  if(NOT JAX_RES EQUAL 0)
    message(FATAL_ERROR "Failed to locate jax.ffi include dir via ${Python_EXECUTABLE}")
  endif()
endif()

if(TARGET CUDA::cuda_driver)
  set(MOSAIC_CUDA_DRIVER_TARGET CUDA::cuda_driver)
else()
  find_library(MOSAIC_CUDA_DRIVER_LIB
    NAMES cuda
    HINTS
      "${CUDAToolkit_LIBRARY_DIR}"
      "${CUDAToolkit_LIBRARY_DIR}/stubs"
      "${CUDAToolkit_TARGET_DIR}/lib/stubs"
      "${CUDAToolkit_TARGET_DIR}/lib64/stubs"
    REQUIRED
  )
  set(MOSAIC_CUDA_DRIVER_TARGET "${MOSAIC_CUDA_DRIVER_LIB}")
endif()

# Core static CUDA library wrapping colabfold-cuda/grad/ AF3-lineage (Boltz-2, Protenix-2, OpenFold3)
add_library(vprot_mosaic_core STATIC
  src/mosaic_engine.cu
)
target_include_directories(vprot_mosaic_core PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_include_directories(vprot_mosaic_core PRIVATE
  "${VPROT_COMMON_DIR}"
  "${VPROT_CUDA_COMMON_DIR}"
  "${COLABFOLD_GRAD_DIR}"
  "${COLABFOLD_AF3_DIR}"
  "${COLABFOLD_FEAT_DIR}"
)
if(VPROT_MOSAIC_BUILD_FFI AND JAX_FFI_INCLUDE_DIR)
  target_include_directories(vprot_mosaic_core PRIVATE "${JAX_FFI_INCLUDE_DIR}")
  target_compile_definitions(vprot_mosaic_core PRIVATE VPROT_MOSAIC_WITH_XLA_FFI=1)
endif()

target_compile_options(vprot_mosaic_core PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --threads 0 --expt-relaxed-constexpr --default-stream per-thread -diag-suppress 940,2473 -Xcompiler=-O3,-Wall,-Wno-unused-function,-Wno-sign-compare,-Wno-unused-variable>
  $<$<COMPILE_LANGUAGE:CXX>:-O3>
)

if(VPROT_MOSAIC_STATIC_CUDART)
  set(MOSAIC_CUDART_TARGET CUDA::cudart_static)
  set_target_properties(vprot_mosaic_core PROPERTIES CUDA_RUNTIME_LIBRARY Static)
else()
  set(MOSAIC_CUDART_TARGET CUDA::cudart)
endif()

target_link_libraries(vprot_mosaic_core PUBLIC
  ${MOSAIC_CUDART_TARGET}
  CUDA::cublas
  CUDA::cublasLt
  CUDA::curand
  ${CMAKE_DL_LIBS}
)

# Tier B: Standalone zero-JAX native C++/CUDA binary
add_executable(vprot-mosaic
  src/mosaic_main.cu
)
target_include_directories(vprot-mosaic PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${VPROT_COMMON_DIR}"
)
target_compile_options(vprot-mosaic PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr --default-stream per-thread>
  $<$<COMPILE_LANGUAGE:CXX>:-O3>
)
target_link_libraries(vprot-mosaic PRIVATE vprot_mosaic_core)
set_target_properties(vprot-mosaic PROPERTIES
  BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}"
)
if(VPROT_MOSAIC_STATIC_CUDART)
  set_target_properties(vprot-mosaic PROPERTIES CUDA_RUNTIME_LIBRARY Static)
endif()

# Tier A: nanobind XLA FFI custom-call module for Python/JAX Mosaic acceleration
if(VPROT_MOSAIC_BUILD_FFI)
  nanobind_add_module(_core
    src/mosaic_ffi.cpp
  )
  target_include_directories(_core PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
  )
  target_link_libraries(_core PRIVATE vprot_mosaic_core)
  if(VPROT_MOSAIC_STATIC_CUDART)
    set_target_properties(_core PROPERTIES CUDA_RUNTIME_LIBRARY Static)
    target_link_options(_core PRIVATE "LINKER:--exclude-libs,ALL")
  endif()
  set_target_properties(_core PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${VPROT_ROOT}/vprot/design/mosaic"
    BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}"
  )
endif()
