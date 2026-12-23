cmake_minimum_required(VERSION 3.24)

# Supports both standalone builds (`cmake -S csrc/metal/rfd3 -B build_metal_rfd3 -DPython3_EXECUTABLE=/usr/bin/python3`)
# and subdirectory inclusion from root CMakeLists.txt (`add_subdirectory(csrc/metal/rfd3)`).
get_filename_component(VPROT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(vprot_rfd3_metal_standalone LANGUAGES CXX OBJCXX)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

if(NOT DEFINED Python3_EXECUTABLE)
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
endif()

set(_EMBED_MSL "${VPROT_ROOT}/csrc/metal/common/embed_msl.py")

if(NOT TARGET vprot_metal_common)
  set(_COMMON_OPS_CPP "${CMAKE_CURRENT_BINARY_DIR}/generated/common_ops_msl.cpp")
  add_custom_command(
    OUTPUT "${_COMMON_OPS_CPP}"
    COMMAND "${Python3_EXECUTABLE}" "${_EMBED_MSL}"
            COMMON_OPS_MSL "${VPROT_ROOT}/csrc/metal/common/common_ops.metal" "${_COMMON_OPS_CPP}"
    DEPENDS "${VPROT_ROOT}/csrc/metal/common/common_ops.metal" "${VPROT_ROOT}/csrc/metal/common/common_math.metal" "${_EMBED_MSL}"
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

set(_RFD3_MSL_CPP "${CMAKE_CURRENT_BINARY_DIR}/generated/rfd3_metal_msl.cpp")
add_custom_command(
  OUTPUT "${_RFD3_MSL_CPP}"
  COMMAND "${Python3_EXECUTABLE}" "${_EMBED_MSL}"
          RFD3_METAL_MSL "${CMAKE_CURRENT_SOURCE_DIR}/rfd3_metal.metal" "${_RFD3_MSL_CPP}"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/rfd3_metal.metal" "${VPROT_ROOT}/csrc/metal/common/common_math.metal" "${_EMBED_MSL}"
  COMMENT "Embedding Metal shader csrc/metal/rfd3/rfd3_metal.metal -> RFD3_METAL_MSL"
  VERBATIM
)

add_library(vprot_rfd3 STATIC
  "${CMAKE_CURRENT_SOURCE_DIR}/rfd3_metal.mm"
  "${_RFD3_MSL_CPP}"
)
target_include_directories(vprot_rfd3 PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${VPROT_ROOT}/csrc/cuda/rfd3"
)
target_link_libraries(vprot_rfd3 PUBLIC vprot_metal_common)
target_compile_options(vprot_rfd3 PRIVATE
  $<$<COMPILE_LANGUAGE:OBJCXX>:-O3 -fobjc-arc -Wall -Wextra -Wno-unused-function>
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
)

add_executable(vprot-rfd3
  "${CMAKE_CURRENT_SOURCE_DIR}/rfd3_main.mm"
)
target_link_libraries(vprot-rfd3 PRIVATE vprot_rfd3)
target_compile_options(vprot-rfd3 PRIVATE
  $<$<COMPILE_LANGUAGE:OBJCXX>:-O3 -fobjc-arc -Wall -Wextra -Wno-unused-function>
)
set_target_properties(vprot-rfd3 PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

message(STATUS "vprot-rfd3 configured for Apple Silicon Metal backend (arm64)")
