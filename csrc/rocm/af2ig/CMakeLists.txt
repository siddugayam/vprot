cmake_minimum_required(VERSION 3.24)
project(af2ig_rocm_core LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 17)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT DEFINED CMAKE_HIP_ARCHITECTURES OR CMAKE_HIP_ARCHITECTURES STREQUAL "")
  set(CMAKE_HIP_ARCHITECTURES "gfx908;gfx90a;gfx942;gfx1100")
endif()

find_package(hip REQUIRED)
find_package(rocblas REQUIRED)
find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)

execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE NANOBIND_CMAKE_DIR
  RESULT_VARIABLE NANOBIND_RC
)
if(NOT NANOBIND_RC EQUAL 0)
  message(FATAL_ERROR "nanobind not found in ${Python_EXECUTABLE}.")
endif()
list(APPEND CMAKE_PREFIX_PATH "${NANOBIND_CMAKE_DIR}")
find_package(nanobind CONFIG REQUIRED)

set(VPROT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../..")

nanobind_add_module(
  _core_af2ig
  STABLE_ABI
  NB_STATIC
  "${CMAKE_CURRENT_SOURCE_DIR}/af2ig_core_rocm.hip"
  "${VPROT_ROOT}/csrc/rocm/bindcraft2/af2_hip_engine.hip"
)

target_include_directories(_core_af2ig PRIVATE
  "${VPROT_ROOT}/csrc/cuda/bindcraft2/include"
  "${VPROT_ROOT}/csrc/rocm/common"
  "${VPROT_ROOT}/csrc/rocm/bindcraft2"
  "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_compile_options(_core_af2ig PRIVATE
  $<$<COMPILE_LANGUAGE:HIP>:-O3 -Wno-unused-parameter -Wno-unused-function>
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wno-unused-parameter>
)

target_link_libraries(_core_af2ig PRIVATE
  hip::host
  roc::rocblas
)

set_target_properties(_core_af2ig PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${VPROT_ROOT}/vprot/design/af2ig"
  BUILD_RPATH_USE_ORIGIN TRUE
)
