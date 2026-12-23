cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(vprot_rfdiff1_metal_standalone LANGUAGES CXX OBJCXX)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

if(NOT DEFINED Python3_EXECUTABLE)
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
endif()

get_filename_component(VPROT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
set(_EMBED_MSL "${VPROT_ROOT}/csrc/metal/common/embed_msl.py")

# Standalone fallback when configured outside root CMakeLists.txt (or if RFantibody target wasn't built).
if(NOT TARGET vprot_metal_common)
  set(_COMMON_OPS_CPP "${CMAKE_CURRENT_BINARY_DIR}/generated/common_ops_msl.cpp")
  add_custom_command(
    OUTPUT "${_COMMON_OPS_CPP}"
    COMMAND "${Python3_EXECUTABLE}" "${_EMBED_MSL}"
            COMMON_OPS_MSL "${VPROT_ROOT}/csrc/metal/common/common_ops.metal" "${_COMMON_OPS_CPP}"
    DEPENDS "${VPROT_ROOT}/csrc/metal/common/common_ops.metal" "${_EMBED_MSL}"
    COMMENT "Embedding Metal shader common_ops.metal -> COMMON_OPS_MSL"
    VERBATIM
  )
  add_library(vprot_metal_common STATIC
    "${VPROT_ROOT}/csrc/metal/common/metal_ctx.mm"
    "${_COMMON_OPS_CPP}"
  )
  target_include_directories(vprot_metal_common PUBLIC
    "${VPROT_ROOT}/csrc/common"
    "${VPROT_ROOT}/csrc/metal/common"
  )
  target_compile_definitions(vprot_metal_common PUBLIC VPROT_METAL_BACKEND=1)
  target_compile_options(vprot_metal_common PRIVATE
    $<$<COMPILE_LANGUAGE:OBJCXX>:-O3 -fobjc-arc -Wall -Wno-unused-function>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
  )
  target_link_libraries(vprot_metal_common PUBLIC
    "-framework Metal"
    "-framework MetalPerformanceShaders"
    "-framework Foundation"
  )
endif()

if(NOT TARGET vprot_rfantibody)
  file(READ "${VPROT_ROOT}/csrc/cuda/rfantibody/ab_pose.hpp" _AB_POSE_SRC)
  string(REPLACE "#include \"rfdiff_engine.cuh\"" "#include \"rfdiff_metal.hpp\"" _AB_POSE_SRC "${_AB_POSE_SRC}")
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/generated/ab_pose.hpp" "${_AB_POSE_SRC}")

  set(_RF_METAL_CPP "${CMAKE_CURRENT_BINARY_DIR}/generated/rf_metal_msl.cpp")
  add_custom_command(
    OUTPUT "${_RF_METAL_CPP}"
    COMMAND "${Python3_EXECUTABLE}" "${_EMBED_MSL}"
            RF_METAL_MSL "${VPROT_ROOT}/csrc/metal/rfantibody/rf_metal.metal" "${_RF_METAL_CPP}"
    DEPENDS "${VPROT_ROOT}/csrc/metal/rfantibody/rf_metal.metal" "${_EMBED_MSL}"
    COMMENT "Embedding Metal shader rf_metal.metal -> RF_METAL_MSL"
    VERBATIM
  )
  add_library(vprot_rfantibody STATIC
    "${VPROT_ROOT}/csrc/metal/rfantibody/rf_ops_metal.mm"
    "${VPROT_ROOT}/csrc/metal/rfantibody/se3_metal.mm"
    "${VPROT_ROOT}/csrc/metal/rfantibody/rf2_metal.mm"
    "${VPROT_ROOT}/csrc/metal/rfantibody/rfdiff_metal.mm"
    "${_RF_METAL_CPP}"
  )
  target_include_directories(vprot_rfantibody PUBLIC
    "${VPROT_ROOT}/csrc/metal/rfantibody"
    "${CMAKE_CURRENT_BINARY_DIR}/generated"
  )
  target_link_libraries(vprot_rfantibody PUBLIC vprot_metal_common)
  target_compile_options(vprot_rfantibody PRIVATE
    $<$<COMPILE_LANGUAGE:OBJCXX>:-O3 -fobjc-arc -Wall -Wno-unused-function>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
  )
endif()

# Shim header so csrc/cuda/rfdiff1/contig_map.hpp can be #included directly without duplicating it.
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/generated/rfdiff_engine.cuh"
  "#pragma once\n#include \"rfdiff_metal.hpp\"\n"
)

set(_RFDIFF1_MSL_CPP "${CMAKE_CURRENT_BINARY_DIR}/generated/rfdiff1_metal_msl.cpp")
add_custom_command(
  OUTPUT "${_RFDIFF1_MSL_CPP}"
  COMMAND "${Python3_EXECUTABLE}" "${_EMBED_MSL}"
          RFDIFF1_METAL_MSL "${CMAKE_CURRENT_SOURCE_DIR}/rfdiff1_metal.metal" "${_RFDIFF1_MSL_CPP}"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/rfdiff1_metal.metal" "${_EMBED_MSL}"
  COMMENT "Embedding Metal shader rfdiff1_metal.metal -> RFDIFF1_METAL_MSL"
  VERBATIM
)

add_library(vprot_rfdiff1 STATIC
  rfdiff1_metal.mm
  "${_RFDIFF1_MSL_CPP}"
)
target_include_directories(vprot_rfdiff1 PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${CMAKE_CURRENT_BINARY_DIR}/generated"
  "${VPROT_ROOT}/csrc/cuda/rfdiff1"
)
target_link_libraries(vprot_rfdiff1 PUBLIC vprot_rfantibody)
target_compile_options(vprot_rfdiff1 PRIVATE
  $<$<COMPILE_LANGUAGE:OBJCXX>:-O3 -fobjc-arc -Wall -Wno-unused-function>
  $<$<COMPILE_LANGUAGE:CXX>:-O3>
)

add_executable(vprot-rfdiff1
  rfdiff1_main.mm
)
target_link_libraries(vprot-rfdiff1 PRIVATE vprot_rfdiff1)
target_compile_options(vprot-rfdiff1 PRIVATE
  $<$<COMPILE_LANGUAGE:OBJCXX>:-O3 -fobjc-arc -Wall -Wno-unused-function>
)
set_target_properties(vprot-rfdiff1 PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

message(STATUS "vprot-rfdiff1 configured for Apple Silicon Metal backend (arm64)")
