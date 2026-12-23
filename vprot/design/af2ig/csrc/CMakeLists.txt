cmake_minimum_required(VERSION 3.24)
project(vprot_af2ig_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

get_filename_component(VPROT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)

if(APPLE)
  enable_language(OBJCXX)
  set(CMAKE_OBJCXX_STANDARD 17)
  set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

  find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)

  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE NB_DIR
    RESULT_VARIABLE NB_RES
  )
  if(NOT NB_RES EQUAL 0)
    message(FATAL_ERROR "Failed to locate nanobind cmake dir")
  endif()
  list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")
  find_package(nanobind CONFIG REQUIRED)

  set(EMBED_MSL "${VPROT_ROOT}/csrc/metal/common/embed_msl.py")

  set(COMMON_OPS_MSL_CPP "${CMAKE_CURRENT_BINARY_DIR}/common_ops_msl.cpp")
  add_custom_command(
    OUTPUT "${COMMON_OPS_MSL_CPP}"
    COMMAND "${Python_EXECUTABLE}" "${EMBED_MSL}"
            COMMON_OPS_MSL
            "${VPROT_ROOT}/csrc/metal/common/common_ops.metal"
            "${COMMON_OPS_MSL_CPP}"
    DEPENDS "${VPROT_ROOT}/csrc/metal/common/common_ops.metal" "${EMBED_MSL}"
    COMMENT "Embedding common_ops.metal for AF2IG Metal _core_af2ig"
  )

  set(AF2_METAL_MSL_CPP "${CMAKE_CURRENT_BINARY_DIR}/af2_metal_msl.cpp")
  add_custom_command(
    OUTPUT "${AF2_METAL_MSL_CPP}"
    COMMAND "${Python_EXECUTABLE}" "${EMBED_MSL}"
            --multi --ns bc2::af2m
            AF2_METAL_MSL
            "${AF2_METAL_MSL_CPP}"
            "${VPROT_ROOT}/csrc/metal/bindcraft2/af2_metal.metal"
    DEPENDS "${VPROT_ROOT}/csrc/metal/bindcraft2/af2_metal.metal" "${EMBED_MSL}"
    COMMENT "Embedding af2_metal.metal for AF2IG Metal _core_af2ig"
  )

  nanobind_add_module(_core_af2ig
    NB_STATIC
    "${VPROT_ROOT}/csrc/metal/af2ig/af2ig_core_metal.mm"
    "${VPROT_ROOT}/csrc/metal/common/metal_ctx.mm"
    "${COMMON_OPS_MSL_CPP}"
    "${VPROT_ROOT}/csrc/metal/bindcraft2/af2_metal_engine.mm"
    "${AF2_METAL_MSL_CPP}"
  )
  target_include_directories(_core_af2ig PRIVATE
    "${VPROT_ROOT}/csrc/cuda/bindcraft2/include"
    "${VPROT_ROOT}/csrc/common"
    "${VPROT_ROOT}/csrc/metal/common"
    "${VPROT_ROOT}/csrc/metal/bindcraft2"
    "${CMAKE_CURRENT_BINARY_DIR}"
  )
  target_compile_options(_core_af2ig PRIVATE
    $<$<COMPILE_LANGUAGE:OBJCXX>:-O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter>
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wno-unused-parameter>
  )
  target_link_libraries(_core_af2ig PRIVATE
    "-framework Metal"
    "-framework MetalPerformanceShaders"
    "-framework Foundation"
  )
  set_target_properties(_core_af2ig PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/.."
  )
else()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)

  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "80;89;90;120")
  endif()

  option(AF2IG_STATIC_CUDART "Statically link CUDA runtime into _core_af2ig" ON)

  find_package(Python 3.12 COMPONENTS Interpreter Development.Module REQUIRED)
  find_package(CUDAToolkit REQUIRED)
  set(CMAKE_BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}")

  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE NB_DIR
    RESULT_VARIABLE NB_RES
  )
  if(NOT NB_RES EQUAL 0)
    message(FATAL_ERROR "Failed to locate nanobind cmake dir")
  endif()
  list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")
  find_package(nanobind CONFIG REQUIRED)

  set(COLABFOLD_GRAD_DIR "${VPROT_ROOT}/third_party/colabfold-cuda/grad")

  nanobind_add_module(_core_af2ig
    af2ig_core.cu
  )
  target_include_directories(_core_af2ig PRIVATE
    "${COLABFOLD_GRAD_DIR}"
  )
  target_compile_options(_core_af2ig PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O2 --threads 0 --expt-relaxed-constexpr --default-stream per-thread>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
  )

  if(AF2IG_STATIC_CUDART)
    set(AF2IG_CUDART_TARGET CUDA::cudart_static)
    set_target_properties(_core_af2ig PROPERTIES CUDA_RUNTIME_LIBRARY Static)
    target_link_options(_core_af2ig PRIVATE "LINKER:--exclude-libs,ALL")
  else()
    set(AF2IG_CUDART_TARGET CUDA::cudart)
  endif()

  target_link_libraries(_core_af2ig PRIVATE
    ${AF2IG_CUDART_TARGET}
    CUDA::cublas
    CUDA::cublasLt
    ${CMAKE_DL_LIBS}
  )

  set_target_properties(_core_af2ig PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/.."
  )
endif()
