cmake_minimum_required(VERSION 3.24)

# Supports both standalone builds (`cmake -S csrc/metal/atlasfold -B build_metal_atlasfold -DPython3_EXECUTABLE=/usr/bin/python3`)
# and subdirectory inclusion from root CMakeLists.txt (`add_subdirectory(csrc/metal/atlasfold)`).
get_filename_component(VPROT_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(vprot_atlasfold_metal LANGUAGES CXX OBJCXX)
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

# Reuse vprot_plm (PLM_METAL_MSL) when available; fallback to embedding plm_metal.metal for standalone builds
if(TARGET vprot_plm)
  set(_ATLASFOLD_LINK_LIB vprot_plm)
  set(_ATLASFOLD_PLM_MSL_EXTRA "")
else()
  set(_PLM_FALLBACK_MSL_CPP "${CMAKE_CURRENT_BINARY_DIR}/generated/plm_metal_msl.cpp")
  add_custom_command(
    OUTPUT "${_PLM_FALLBACK_MSL_CPP}"
    COMMAND "${Python3_EXECUTABLE}"
            "${VPROT_ROOT_DIR}/csrc/metal/common/embed_msl.py"
            PLM_METAL_MSL
            "${VPROT_ROOT_DIR}/csrc/metal/plm/plm_metal.metal"
            "${_PLM_FALLBACK_MSL_CPP}"
    DEPENDS "${VPROT_ROOT_DIR}/csrc/metal/plm/plm_metal.metal"
            "${VPROT_ROOT_DIR}/csrc/metal/common/common_math.metal"
            "${VPROT_ROOT_DIR}/csrc/metal/common/embed_msl.py"
    COMMENT "Embedding Metal shader csrc/metal/plm/plm_metal.metal -> PLM_METAL_MSL"
    VERBATIM
  )
  set(_ATLASFOLD_LINK_LIB vprot_metal_common)
  set(_ATLASFOLD_PLM_MSL_EXTRA "${_PLM_FALLBACK_MSL_CPP}")
endif()

set(ATLASFOLD_METAL_MSL_CPP "${CMAKE_CURRENT_BINARY_DIR}/generated/atlasfold_metal_msl.cpp")
add_custom_command(
  OUTPUT "${ATLASFOLD_METAL_MSL_CPP}"
  COMMAND "${Python3_EXECUTABLE}"
          "${VPROT_ROOT_DIR}/csrc/metal/common/embed_msl.py"
          ATLASFOLD_METAL_MSL
          "${CMAKE_CURRENT_SOURCE_DIR}/atlasfold_metal.metal"
          "${ATLASFOLD_METAL_MSL_CPP}"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/atlasfold_metal.metal"
          "${VPROT_ROOT_DIR}/csrc/metal/common/embed_msl.py"
  COMMENT "Embedding Metal shader csrc/metal/atlasfold/atlasfold_metal.metal -> ATLASFOLD_METAL_MSL"
  VERBATIM
)

add_library(vprot_atlasfold STATIC
  "${CMAKE_CURRENT_SOURCE_DIR}/atlaslm_metal.mm"
  "${CMAKE_CURRENT_SOURCE_DIR}/atlasfold_trunk_metal.mm"
  "${CMAKE_CURRENT_SOURCE_DIR}/atlasfold_diffusion_metal.mm"
  "${CMAKE_CURRENT_SOURCE_DIR}/atlasfold_engine_metal.mm"
  "${ATLASFOLD_METAL_MSL_CPP}"
  ${_ATLASFOLD_PLM_MSL_EXTRA}
)
target_include_directories(vprot_atlasfold PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${VPROT_ROOT_DIR}/csrc/cuda/atlasfold"
)
target_link_libraries(vprot_atlasfold PUBLIC ${_ATLASFOLD_LINK_LIB})
target_compile_options(vprot_atlasfold PRIVATE
  $<$<COMPILE_LANGUAGE:OBJCXX>:-O3 -fobjc-arc -Wall -Wextra -Wno-unused-function>
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
)

add_executable(vprot-atlasfold
  "${CMAKE_CURRENT_SOURCE_DIR}/atlasfold_main.mm"
)
target_link_libraries(vprot-atlasfold PRIVATE vprot_atlasfold)
target_compile_options(vprot-atlasfold PRIVATE
  $<$<COMPILE_LANGUAGE:OBJCXX>:-O3 -fobjc-arc -Wall -Wextra -Wno-unused-function>
)
set_target_properties(vprot-atlasfold PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
