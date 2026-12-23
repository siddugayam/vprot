cmake_minimum_required(VERSION 3.24)

# Supports both standalone builds (`cmake -S csrc/rocm/rfdiff1 -B build_rfdiff1`)
# and subdirectory inclusion from root CMakeLists.txt (`add_subdirectory(csrc/rocm/rfdiff1)`).
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
    set(CMAKE_HIP_ARCHITECTURES "gfx908;gfx90a;gfx942;gfx1100" CACHE STRING "AMD GPU offload targets")
  endif()
  project(vprot_rfdiff1_rocm LANGUAGES CXX HIP)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_HIP_STANDARD 17)
  set(CMAKE_HIP_STANDARD_REQUIRED ON)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)

  if(DEFINED ENV{ROCM_PATH} AND EXISTS "$ENV{ROCM_PATH}")
    set(VPROT_ROCM_ROOT "$ENV{ROCM_PATH}")
  elseif(EXISTS "/opt/rocm")
    set(VPROT_ROCM_ROOT "/opt/rocm")
  else()
    set(VPROT_ROCM_ROOT "")
  endif()
  if(VPROT_ROCM_ROOT)
    list(APPEND CMAKE_PREFIX_PATH "${VPROT_ROCM_ROOT}")
    if(NOT CMAKE_BUILD_RPATH)
      set(CMAKE_BUILD_RPATH "${VPROT_ROCM_ROOT}/lib")
    endif()
  endif()

  find_package(hip REQUIRED)
  find_package(rocblas REQUIRED)
  find_package(Threads REQUIRED)
endif()

get_filename_component(VPROT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)

if(NOT TARGET vprot_rocm_common)
  add_library(vprot_rocm_common INTERFACE)
  target_include_directories(vprot_rocm_common INTERFACE
    "${VPROT_ROOT}/csrc/common"
    "${VPROT_ROOT}/csrc/rocm/common"
  )
  target_link_libraries(vprot_rocm_common INTERFACE
    hip::host
    roc::rocblas
    Threads::Threads
    ${CMAKE_DL_LIBS}
  )
  target_compile_definitions(vprot_rocm_common INTERFACE
    VPROT_ROCM_BACKEND=1
    __HIP_PLATFORM_AMD__=1
  )
  target_compile_options(vprot_rocm_common INTERFACE
    $<$<COMPILE_LANGUAGE:HIP>:-O3 -Wno-unused-result -Wno-unused-value -Wno-cuda-compat>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
  )
endif()

# Stage pure-C++ CLI main from csrc/cuda/rfdiff1 so `#include "rfdiff1_engine.cuh"`
# resolves against csrc/rocm/rfdiff1/ without duplicating CLI source files.
set(_RFDIFF1_MAIN_HIP "${CMAKE_CURRENT_BINARY_DIR}/generated/rfdiff1_main.hip")
configure_file("${VPROT_ROOT}/csrc/cuda/rfdiff1/rfdiff1_main.cu" "${_RFDIFF1_MAIN_HIP}" COPYONLY)

set(_RFDIFF1_LIB_SRCS rfdiff1_engine.cu)
set(_RFDIFF1_EXTRA_INCLUDES "")

if(NOT TARGET vprot_rfantibody)
  set(_RFAB_ROCM_DIR "${VPROT_ROOT}/csrc/rocm/rfantibody")
  set(_RFAB_CUDA_DIR "${VPROT_ROOT}/csrc/cuda/rfantibody")
  set(_RFAB_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated_rfab")
  file(MAKE_DIRECTORY "${_RFAB_GEN_DIR}")
  foreach(_f IN ITEMS se3.cuh rfdiff_engine.cuh ab_pose.hpp rfdiff_engine.cu)
    configure_file("${_RFAB_CUDA_DIR}/${_f}" "${_RFAB_GEN_DIR}/${_f}" COPYONLY)
  endforeach()
  list(APPEND _RFDIFF1_LIB_SRCS
    "${_RFAB_ROCM_DIR}/se3.hip"
    "${_RFAB_GEN_DIR}/rfdiff_engine.cu"
  )
  list(APPEND _RFDIFF1_EXTRA_INCLUDES
    "${_RFAB_ROCM_DIR}"
    "${_RFAB_GEN_DIR}"
  )
endif()

set_source_files_properties(
  ${_RFDIFF1_LIB_SRCS}
  "${_RFDIFF1_MAIN_HIP}"
  PROPERTIES LANGUAGE HIP
)

add_library(vprot_rfdiff1 STATIC
  ${_RFDIFF1_LIB_SRCS}
)
target_include_directories(vprot_rfdiff1 PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${VPROT_ROOT}/csrc/cuda/rfdiff1"
  ${_RFDIFF1_EXTRA_INCLUDES}
)
if(TARGET vprot_rfantibody)
  target_link_libraries(vprot_rfdiff1 PUBLIC vprot_rfantibody)
else()
  target_link_libraries(vprot_rfdiff1 PUBLIC vprot_rocm_common)
endif()

add_executable(vprot-rfdiff1
  "${_RFDIFF1_MAIN_HIP}"
)
target_link_libraries(vprot-rfdiff1 PRIVATE vprot_rfdiff1)

message(STATUS "vprot-rfdiff1 configured for AMD ROCm / HIP architectures: ${CMAKE_HIP_ARCHITECTURES}")
