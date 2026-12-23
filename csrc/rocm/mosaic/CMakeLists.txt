cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(vprot_mosaic_rocm LANGUAGES CXX HIP)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_HIP_STANDARD 17)
  set(CMAKE_HIP_STANDARD_REQUIRED ON)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
  if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
    set(CMAKE_HIP_ARCHITECTURES "gfx908;gfx90a;gfx942;gfx1100")
  endif()
  set(_MOSAIC_FFI_DEFAULT ON)
else()
  if(DEFINED VPROT_BUILD_PYTHON)
    set(_MOSAIC_FFI_DEFAULT ${VPROT_BUILD_PYTHON})
  else()
    set(_MOSAIC_FFI_DEFAULT OFF)
  endif()
endif()

option(VPROT_MOSAIC_BUILD_FFI "Build Tier A nanobind + JAX CPU-platform XLA FFI module (_core)" ${_MOSAIC_FFI_DEFAULT})

find_package(hip REQUIRED)
find_package(rocblas REQUIRED)

get_filename_component(VPROT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
set(VPROT_COMMON_DIR "${VPROT_ROOT}/csrc/common")
set(VPROT_ROCM_COMMON_DIR "${VPROT_ROOT}/csrc/rocm/common")
set(CUDA_MOSAIC_DIR "${VPROT_ROOT}/csrc/cuda/mosaic")
set(COLABFOLD_FEAT_DIR "${VPROT_ROOT}/third_party/colabfold-cuda/cpp/featurise")

set(JAX_FFI_INCLUDE_DIR "")
if(VPROT_MOSAIC_BUILD_FFI)
  find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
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
  if(NOT JAX_RES EQUAL 0 OR "${JAX_FFI_INCLUDE_DIR}" STREQUAL "")
    message(FATAL_ERROR "Failed to locate jax.ffi include dir via ${Python_EXECUTABLE}")
  endif()
endif()

# Core static HIP library implementing MosaicEngine + optional CPU-platform XLA FFI targeting MI100/CDNA/RDNA
add_library(vprot_mosaic_core STATIC
  "${CMAKE_CURRENT_SOURCE_DIR}/mosaic_engine_rocm.hip"
)
set_target_properties(vprot_mosaic_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(vprot_mosaic_core PUBLIC
  "${CUDA_MOSAIC_DIR}/include"
)
target_include_directories(vprot_mosaic_core PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${VPROT_COMMON_DIR}"
  "${VPROT_ROCM_COMMON_DIR}"
  "${COLABFOLD_FEAT_DIR}"
)
if(VPROT_MOSAIC_BUILD_FFI AND JAX_FFI_INCLUDE_DIR)
  target_include_directories(vprot_mosaic_core PRIVATE "${JAX_FFI_INCLUDE_DIR}")
  target_compile_definitions(vprot_mosaic_core PRIVATE VPROT_MOSAIC_WITH_XLA_FFI=1)
endif()
target_compile_options(vprot_mosaic_core PRIVATE
  $<$<COMPILE_LANGUAGE:HIP>:-O3 -Wall -Wno-unused-function -Wno-sign-compare -Wno-unused-variable>
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wno-unused-function>
)
target_link_libraries(vprot_mosaic_core PUBLIC
  hip::host
  roc::rocblas
  ${CMAKE_DL_LIBS}
)

# Tier B: Standalone zero-JAX native C++/HIP CLI + resident stdio daemon (vprot-mosaic)
set(MOSAIC_MAIN_SRC "${CUDA_MOSAIC_DIR}/src/mosaic_main.cu")
set_source_files_properties("${MOSAIC_MAIN_SRC}" PROPERTIES LANGUAGE CXX)

add_executable(vprot-mosaic "${MOSAIC_MAIN_SRC}")
target_include_directories(vprot-mosaic PRIVATE
  "${CUDA_MOSAIC_DIR}/include"
  "${VPROT_COMMON_DIR}"
)
target_compile_options(vprot-mosaic PRIVATE -O3 -Wall -Wno-unused-function)
target_link_libraries(vprot-mosaic PRIVATE vprot_mosaic_core)
set_target_properties(vprot-mosaic PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH_USE_ORIGIN TRUE
)

# Tier A: nanobind CPU-platform XLA FFI module (_core*.so)
if(VPROT_MOSAIC_BUILD_FFI)
  nanobind_add_module(_core NB_STATIC
    "${CUDA_MOSAIC_DIR}/src/mosaic_ffi.cpp"
  )
  target_include_directories(_core PRIVATE
    "${CUDA_MOSAIC_DIR}/include"
    "${JAX_FFI_INCLUDE_DIR}"
  )
  target_link_libraries(_core PRIVATE vprot_mosaic_core)
  set_target_properties(_core PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${VPROT_ROOT}/vprot/design/mosaic"
  )
endif()
