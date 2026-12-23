cmake_minimum_required(VERSION 3.24)

# Supports both standalone builds (`cmake -S csrc/metal/complexa -B build_metal_complexa -DPython3_EXECUTABLE=/usr/bin/python3`)
# and subdirectory inclusion from root CMakeLists.txt (`add_subdirectory(csrc/metal/complexa)`).
get_filename_component(VPROT_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(vprot_complexa_metal LANGUAGES CXX OBJCXX)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

if(NOT Python3_EXECUTABLE)
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
endif()

if(NOT TARGET vprot_metal_common)
  set(_COMMON_OPS_MSL_CPP "${CMAKE_CURRENT_BINARY_DIR}/generated/common_ops_msl.cpp")
  add_custom_command(
    OUTPUT "${_COMMON_OPS_MSL_CPP}"
    COMMAND "${Python3_EXECUTABLE}"
            "${VPROT_ROOT_DIR}/csrc/metal/common/embed_msl.py"
            COMMON_OPS_MSL
            "${VPROT_ROOT_DIR}/csrc/metal/common/common_ops.metal"
            "${_COMMON_OPS_MSL_CPP}"
    DEPENDS "${VPROT_ROOT_DIR}/csrc/metal/common/common_ops.metal"
            "${VPROT_ROOT_DIR}/csrc/metal/common/common_math.metal"
            "${VPROT_ROOT_DIR}/csrc/metal/common/embed_msl.py"
    COMMENT "Embedding Metal shader common_ops.metal -> COMMON_OPS_MSL"
    VERBATIM
  )
  add_library(vprot_metal_common STATIC
    "${VPROT_ROOT_DIR}/csrc/metal/common/metal_ctx.mm"
    "${_COMMON_OPS_MSL_CPP}"
  )
  target_include_directories(vprot_metal_common PUBLIC
    "${VPROT_ROOT_DIR}/csrc/common"
    "${VPROT_ROOT_DIR}/csrc/metal/common"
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

set(COMPLEXA_METAL_MSL_CPP "${CMAKE_CURRENT_BINARY_DIR}/generated/complexa_metal_msl.cpp")
add_custom_command(
  OUTPUT "${COMPLEXA_METAL_MSL_CPP}"
  COMMAND "${Python3_EXECUTABLE}"
          "${VPROT_ROOT_DIR}/csrc/metal/common/embed_msl.py"
          COMPLEXA_METAL_MSL
          "${CMAKE_CURRENT_SOURCE_DIR}/complexa_metal.metal"
          "${COMPLEXA_METAL_MSL_CPP}"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/complexa_metal.metal"
          "${VPROT_ROOT_DIR}/csrc/metal/common/common_math.metal"
          "${VPROT_ROOT_DIR}/csrc/metal/common/embed_msl.py"
  COMMENT "Embedding Metal shader csrc/metal/complexa/complexa_metal.metal -> COMPLEXA_METAL_MSL"
  VERBATIM
)

add_library(vprot_complexa STATIC
  "${CMAKE_CURRENT_SOURCE_DIR}/complexa_engine.mm"
  "${COMPLEXA_METAL_MSL_CPP}"
)
add_library(vprot_complexa_metal ALIAS vprot_complexa)
target_include_directories(vprot_complexa PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${VPROT_ROOT_DIR}/csrc/cuda/complexa"
)
target_link_libraries(vprot_complexa PUBLIC vprot_metal_common)
target_compile_options(vprot_complexa PRIVATE
  $<$<COMPILE_LANGUAGE:OBJCXX>:-O3 -fobjc-arc -Wall -Wextra -Wno-unused-function>
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
)

add_executable(vprot-complexa
  "${CMAKE_CURRENT_SOURCE_DIR}/complexa_main.mm"
)
target_link_libraries(vprot-complexa PRIVATE vprot_complexa)
target_compile_options(vprot-complexa PRIVATE
  $<$<COMPILE_LANGUAGE:OBJCXX>:-O3 -fobjc-arc -Wall -Wextra -Wno-unused-function>
)
set_target_properties(vprot-complexa PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
