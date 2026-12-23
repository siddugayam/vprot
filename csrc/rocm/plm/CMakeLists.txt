cmake_minimum_required(VERSION 3.24)

# Supports both standalone builds (`cmake -S csrc/rocm/plm -B build_plm`)
# and subdirectory inclusion from root CMakeLists.txt (`add_subdirectory(csrc/rocm/plm)`).
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
    set(CMAKE_HIP_ARCHITECTURES "gfx908;gfx90a;gfx942;gfx1100" CACHE STRING "AMD GPU offload targets")
  endif()
  project(vprot_plm_rocm LANGUAGES CXX HIP)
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

get_filename_component(VPROT_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)

if(NOT TARGET vprot_rocm_common)
  add_library(vprot_rocm_common INTERFACE)
  target_include_directories(vprot_rocm_common INTERFACE
    "${VPROT_ROOT_DIR}/csrc/common"
    "${VPROT_ROOT_DIR}/csrc/rocm/common"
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

# Stage pure-C++ CLI mains from csrc/cuda/plm so `#include "esmc_engine.cuh"`
# resolves against csrc/rocm/plm/ without duplicating CLI source files.
set(_ESMC_MAIN_HIP "${CMAKE_CURRENT_BINARY_DIR}/generated/esmc_main.hip")
set(_PROGEN2_MAIN_HIP "${CMAKE_CURRENT_BINARY_DIR}/generated/progen2_main.hip")
configure_file("${VPROT_ROOT_DIR}/csrc/cuda/plm/esmc_main.cu" "${_ESMC_MAIN_HIP}" COPYONLY)
configure_file("${VPROT_ROOT_DIR}/csrc/cuda/plm/progen2_main.cu" "${_PROGEN2_MAIN_HIP}" COPYONLY)

set_source_files_properties(
  esmc_engine.cu
  progen2_engine.cu
  "${_ESMC_MAIN_HIP}"
  "${_PROGEN2_MAIN_HIP}"
  PROPERTIES LANGUAGE HIP
)

add_library(vprot_plm STATIC
  esmc_engine.cu
  progen2_engine.cu
)
target_include_directories(vprot_plm PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}"
)
target_link_libraries(vprot_plm PUBLIC vprot_rocm_common)

add_executable(vprot-esmc
  "${_ESMC_MAIN_HIP}"
)
target_link_libraries(vprot-esmc PRIVATE vprot_plm)

add_executable(vprot-progen2
  "${_PROGEN2_MAIN_HIP}"
)
target_link_libraries(vprot-progen2 PRIVATE vprot_plm)
