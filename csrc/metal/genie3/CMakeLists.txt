cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(vprot_genie3_metal LANGUAGES CXX OBJCXX)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_OBJCXX_STANDARD 17)
  set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

if(NOT Python3_EXECUTABLE)
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
endif()

get_filename_component(VPROT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
set(_EMBED_MSL "${VPROT_ROOT}/csrc/metal/common/embed_msl.py")

function(vprot_genie3_embed_metal out_cpp symbol_name abs_metal)
  set(gen_cpp "${CMAKE_CURRENT_BINARY_DIR}/generated/${out_cpp}")
  add_custom_command(
    OUTPUT "${gen_cpp}"
    COMMAND "${Python3_EXECUTABLE}"
            "${_EMBED_MSL}"
            "${symbol_name}" "${abs_metal}" "${gen_cpp}"
    DEPENDS "${abs_metal}" "${VPROT_ROOT}/csrc/metal/common/common_math.metal" "${_EMBED_MSL}"
    COMMENT "Embedding Metal shader ${abs_metal} -> ${symbol_name}"
    VERBATIM
  )
  set(${out_cpp}_PATH "${gen_cpp}" PARENT_SCOPE)
endfunction()

if(NOT TARGET vprot_metal_common)
  vprot_genie3_embed_metal(common_ops_msl.cpp COMMON_OPS_MSL
                           "${VPROT_ROOT}/csrc/metal/common/common_ops.metal")
  add_library(vprot_metal_common STATIC
    "${VPROT_ROOT}/csrc/metal/common/metal_ctx.mm"
    "${common_ops_msl.cpp_PATH}"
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

vprot_genie3_embed_metal(genie3_metal_msl.cpp GENIE3_METAL_MSL
                         "${CMAKE_CURRENT_SOURCE_DIR}/genie3_metal.metal")

add_library(vprot_genie3 STATIC
  genie3_metal.mm
  "${genie3_metal_msl.cpp_PATH}"
)
target_include_directories(vprot_genie3 PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${VPROT_ROOT}/csrc/cuda/genie3"
)
target_link_libraries(vprot_genie3 PUBLIC
  vprot_metal_common
  "-framework Accelerate"
)
target_compile_options(vprot_genie3 PRIVATE
  $<$<COMPILE_LANGUAGE:OBJCXX>:-O3 -fobjc-arc -Wall -Wno-unused-function>
  $<$<COMPILE_LANGUAGE:CXX>:-O3>
)

add_executable(vprot-genie3
  genie3_main.mm
)
target_link_libraries(vprot-genie3 PRIVATE vprot_genie3)
target_compile_options(vprot-genie3 PRIVATE
  $<$<COMPILE_LANGUAGE:OBJCXX>:-O3 -fobjc-arc -Wall -Wno-unused-function>
)

set_target_properties(vprot-genie3 PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

message(STATUS "vprot_genie3 configured for Apple Silicon Metal backend (arm64)")
