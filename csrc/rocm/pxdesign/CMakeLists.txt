cmake_minimum_required(VERSION 3.24)

get_filename_component(VPROT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  if(NOT DEFINED CMAKE_HIP_ARCHITECTURES OR CMAKE_HIP_ARCHITECTURES STREQUAL "")
    set(CMAKE_HIP_ARCHITECTURES "gfx908;gfx90a;gfx942;gfx1100" CACHE STRING "AMD GPU offload targets")
  endif()
  project(vprot_pxdesign_rocm LANGUAGES CXX HIP)

  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_HIP_STANDARD 17)
  set(CMAKE_HIP_STANDARD_REQUIRED ON)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

  find_package(hip REQUIRED)
  find_package(rocblas REQUIRED)
  find_package(Threads REQUIRED)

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
endif()

set(PXDESIGN_MAIN_SRC "${CMAKE_CURRENT_SOURCE_DIR}/pxdesign_main.hip")
set_source_files_properties(
  "${CMAKE_CURRENT_SOURCE_DIR}/pxdesign_engine.hip"
  "${PXDESIGN_MAIN_SRC}"
  PROPERTIES LANGUAGE HIP
)

add_library(vprot_pxdesign STATIC
  "${CMAKE_CURRENT_SOURCE_DIR}/pxdesign_engine.hip"
)
target_include_directories(vprot_pxdesign PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${VPROT_ROOT}/csrc/cuda/pxdesign"
)
target_link_libraries(vprot_pxdesign PUBLIC vprot_rocm_common)

add_executable(vprot-pxdesign
  "${PXDESIGN_MAIN_SRC}"
)
target_link_libraries(vprot-pxdesign PRIVATE vprot_pxdesign)

message(STATUS "vprot-pxdesign (ROCm/HIP) configured for architectures: ${CMAKE_HIP_ARCHITECTURES}")
