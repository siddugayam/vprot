cmake_minimum_required(VERSION 3.24)

option(VPROT_ENABLE_ROCM "Build native AMD ROCm / HIP backend" OFF)

if(APPLE)
  project(vprot LANGUAGES CXX OBJCXX)
elseif(VPROT_ENABLE_ROCM)
  if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
    set(CMAKE_HIP_ARCHITECTURES "gfx908;gfx90a;gfx942;gfx1100" CACHE STRING "AMD GPU offload targets")
  endif()
  project(vprot LANGUAGES CXX HIP)
else()
  project(vprot LANGUAGES CXX CUDA)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(VPROT_BUILD_BOLTZGEN "Build native BoltzGen / BoltzIF engine" ON)
option(VPROT_BUILD_RFANTIBODY "Build native RFantibody engine" ON)
option(VPROT_BUILD_MPNN "Build native ProteinMPNN / AbMPNN engine" ON)
option(VPROT_BUILD_RELAX "Build native Amber99SB GPU relaxer (omm-relax)" ON)
option(VPROT_BUILD_PLM "Build native PLM engines (vprot-esmc, vprot-progen2)" ON)
option(VPROT_BUILD_INVFOLD "Build native Inverse Folding engines (vprot-esm-if1, vprot-caliby)" ON)
option(VPROT_BUILD_RFDIFF1 "Build native general RFdiffusion1 engine (vprot-rfdiff1)" ON)
option(VPROT_BUILD_PXDESIGN "Build native PXDesign engine (vprot-pxdesign)" ON)
option(VPROT_BUILD_GENIE3 "Build native Genie 3 engine (vprot-genie3)" ON)
option(VPROT_BUILD_ATLASFOLD "Build native AtlasFold engine (vprot-atlasfold)" ON)
option(VPROT_BUILD_COMPLEXA "Build native Proteina-Complexa engine (vprot-complexa)" ON)
option(VPROT_BUILD_RFD3 "Build native RFdiffusion3 engine (vprot-rfd3)" ON)
option(VPROT_BUILD_EF2INV "Build native ESMFold2 differentiable binder design engine (vprot-ef2inv)" ON)
option(VPROT_BUILD_MOSAIC "Build native Mosaic differentiable binder design engine (vprot-mosaic)" ON)
option(VPROT_STATIC_CUDART "Link CUDA runtime statically for portable prebuilt binaries" ON)
option(VPROT_BUILD_PYTHON "Build nanobind Python bindings" OFF)

if(APPLE)
  find_package(Python3 COMPONENTS Interpreter REQUIRED)

  function(vprot_embed_metal out_cpp symbol_name metal_file)
    set(_embed_script "${CMAKE_SOURCE_DIR}/csrc/metal/common/embed_msl.py")
    set(_common_math "${CMAKE_SOURCE_DIR}/csrc/metal/common/common_math.metal")
    set(gen_cpp "${CMAKE_CURRENT_BINARY_DIR}/generated/${out_cpp}")
    set(_inputs "")
    foreach(_mf IN ITEMS "${metal_file}" ${ARGN})
      if(IS_ABSOLUTE "${_mf}")
        list(APPEND _inputs "${_mf}")
      else()
        list(APPEND _inputs "${CMAKE_CURRENT_SOURCE_DIR}/${_mf}")
      endif()
    endforeach()
    list(LENGTH _inputs _n_inputs)
    if(_n_inputs GREATER 1)
      add_custom_command(
        OUTPUT "${gen_cpp}"
        COMMAND "${Python3_EXECUTABLE}" "${_embed_script}"
                --multi "${symbol_name}" "${gen_cpp}" ${_inputs}
        DEPENDS ${_inputs} "${_embed_script}" "${_common_math}"
        COMMENT "Embedding Metal shaders -> ${symbol_name}"
        VERBATIM
      )
    else()
      list(GET _inputs 0 _abs_metal)
      add_custom_command(
        OUTPUT "${gen_cpp}"
        COMMAND "${Python3_EXECUTABLE}" "${_embed_script}"
                "${symbol_name}" "${_abs_metal}" "${gen_cpp}"
        DEPENDS "${_abs_metal}" "${_embed_script}" "${_common_math}"
        COMMENT "Embedding Metal shader ${metal_file} -> ${symbol_name}"
        VERBATIM
      )
    endif()
    set(${out_cpp}_PATH "${gen_cpp}" PARENT_SCOPE)
  endfunction()

  vprot_embed_metal(common_ops_msl.cpp COMMON_OPS_MSL csrc/metal/common/common_ops.metal)

  add_library(vprot_metal_common STATIC
    csrc/metal/common/metal_ctx.mm
    "${common_ops_msl.cpp_PATH}"
  )
  target_include_directories(vprot_metal_common PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/common"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/metal/common"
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

  if(VPROT_BUILD_MPNN)
    vprot_embed_metal(mpnn_metal_msl.cpp MPNN_METAL_MSL csrc/metal/mpnn/mpnn_metal.metal)
    add_library(vprot_mpnn STATIC
      csrc/metal/mpnn/mpnn_metal.mm
      "${mpnn_metal_msl.cpp_PATH}"
    )
    target_include_directories(vprot_mpnn PUBLIC
      "${CMAKE_CURRENT_SOURCE_DIR}/csrc/metal/mpnn"
    )
    target_link_libraries(vprot_mpnn PUBLIC vprot_metal_common)
    target_compile_options(vprot_mpnn PRIVATE
      $<$<COMPILE_LANGUAGE:OBJCXX>:-O3 -fobjc-arc -Wall -Wno-unused-function>
      $<$<COMPILE_LANGUAGE:CXX>:-O3>
    )

    add_executable(vprot-mpnn
      csrc/metal/mpnn/mpnn_main.mm
    )
    target_link_libraries(vprot-mpnn PRIVATE vprot_mpnn)
    target_compile_options(vprot-mpnn PRIVATE
      $<$<COMPILE_LANGUAGE:OBJCXX>:-O3 -fobjc-arc>
    )
  endif()

  if(VPROT_BUILD_BOLTZGEN)
    vprot_embed_metal(boltz_embedder_msl.cpp BOLTZ_EMBEDDER_METAL_MSL csrc/metal/boltzgen/boltz_embedder_metal.metal)
    vprot_embed_metal(boltzif_metal_msl.cpp BOLTZIF_METAL_MSL csrc/metal/boltzgen/boltzif_metal.metal)
    vprot_embed_metal(boltzgen_metal_msl.cpp BOLTZGEN_METAL_MSL csrc/metal/boltzgen/boltzgen_metal.metal)
    add_library(vprot_boltzif STATIC
      csrc/metal/boltzgen/boltz_embedder_metal.mm
      csrc/metal/boltzgen/boltzif_metal.mm
      csrc/metal/boltzgen/boltzgen_metal.mm
      "${boltz_embedder_msl.cpp_PATH}"
      "${boltzif_metal_msl.cpp_PATH}"
      "${boltzgen_metal_msl.cpp_PATH}"
    )
    target_include_directories(vprot_boltzif PUBLIC
      "${CMAKE_CURRENT_SOURCE_DIR}/csrc/metal/boltzgen"
    )
    target_link_libraries(vprot_boltzif PUBLIC vprot_metal_common)
    target_compile_options(vprot_boltzif PRIVATE
      $<$<COMPILE_LANGUAGE:OBJCXX>:-O3 -fobjc-arc -Wall -Wno-unused-function>
      $<$<COMPILE_LANGUAGE:CXX>:-O3>
    )

    add_executable(vprot-boltzif
      csrc/metal/boltzgen/boltzif_main.mm
    )
    target_link_libraries(vprot-boltzif PRIVATE vprot_boltzif)
    target_compile_options(vprot-boltzif PRIVATE
      $<$<COMPILE_LANGUAGE:OBJCXX>:-O3 -fobjc-arc>
    )

    add_executable(vprot-boltzgen
      csrc/metal/boltzgen/boltzgen_main.mm
    )
    target_link_libraries(vprot-boltzgen PRIVATE vprot_boltzif)
    target_compile_options(vprot-boltzgen PRIVATE
      $<$<COMPILE_LANGUAGE:OBJCXX>:-O3 -fobjc-arc>
    )
  endif()

  if(VPROT_BUILD_RELAX AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/colabfold-metal/cpp/relax/pipeline.h")
    set(CF_METAL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/colabfold-metal")
    set(RELAX_GEMM_SRC "${CMAKE_CURRENT_BINARY_DIR}/generated/cf_metal_gemm_msl.cpp")
    set(RELAX_TENSOR_SRC "${CMAKE_CURRENT_BINARY_DIR}/generated/cf_metal_tensor_msl.cpp")
    set(RELAX_PORT_SRC "${CMAKE_CURRENT_BINARY_DIR}/generated/vprot_relax_msl.cpp")
    add_custom_command(
      OUTPUT "${RELAX_GEMM_SRC}"
      COMMAND "${Python3_EXECUTABLE}"
              "${CMAKE_CURRENT_SOURCE_DIR}/csrc/metal/common/embed_msl.py"
              --multi --ns mt --strip-includes GEMM_SOURCE "${RELAX_GEMM_SRC}"
              "${CF_METAL_DIR}/core/args.h" "${CF_METAL_DIR}/core/gemm.metal"
      DEPENDS "${CF_METAL_DIR}/core/args.h" "${CF_METAL_DIR}/core/gemm.metal"
              "${CMAKE_CURRENT_SOURCE_DIR}/csrc/metal/common/embed_msl.py"
      VERBATIM
    )
    add_custom_command(
      OUTPUT "${RELAX_TENSOR_SRC}"
      COMMAND "${Python3_EXECUTABLE}"
              "${CMAKE_CURRENT_SOURCE_DIR}/csrc/metal/common/embed_msl.py"
              --multi --ns mt --strip-includes TENSOR_SOURCE "${RELAX_TENSOR_SRC}"
              "${CF_METAL_DIR}/core/args.h" "${CF_METAL_DIR}/core/gemm_tensor.metal"
      DEPENDS "${CF_METAL_DIR}/core/args.h" "${CF_METAL_DIR}/core/gemm_tensor.metal"
              "${CMAKE_CURRENT_SOURCE_DIR}/csrc/metal/common/embed_msl.py"
      VERBATIM
    )
    add_custom_command(
      OUTPUT "${RELAX_PORT_SRC}"
      COMMAND "${Python3_EXECUTABLE}"
              "${CMAKE_CURRENT_SOURCE_DIR}/csrc/metal/common/embed_msl.py"
              --multi --ns vprot::metal --strip-includes RELAX_METAL_MSL "${RELAX_PORT_SRC}"
              "${CF_METAL_DIR}/core/args.h" "${CF_METAL_DIR}/af2/kernels.h"
              "${CF_METAL_DIR}/core/common.metal" "${CF_METAL_DIR}/af2/relax.metal"
      DEPENDS "${CF_METAL_DIR}/core/args.h" "${CF_METAL_DIR}/af2/kernels.h"
              "${CF_METAL_DIR}/core/common.metal" "${CF_METAL_DIR}/af2/relax.metal"
              "${CMAKE_CURRENT_SOURCE_DIR}/csrc/metal/common/embed_msl.py"
      VERBATIM
    )

    add_executable(vprot-relax
      csrc/metal/relax/relax_main.mm
      "${CF_METAL_DIR}/core/core.mm"
      "${CF_METAL_DIR}/core/host.cpp"
      "${CF_METAL_DIR}/cpp/relax/lbfgs/lbfgs.cpp"
      "${RELAX_GEMM_SRC}"
      "${RELAX_TENSOR_SRC}"
      "${RELAX_PORT_SRC}"
    )
    target_include_directories(vprot-relax PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/csrc/common"
      "${CF_METAL_DIR}/core"
      "${CF_METAL_DIR}/af2"
      "${CF_METAL_DIR}/cpp/relax"
    )
    target_link_libraries(vprot-relax PRIVATE vprot_metal_common)
    target_compile_options(vprot-relax PRIVATE
      $<$<COMPILE_LANGUAGE:OBJCXX>:-O2 -fobjc-arc -Wall -Wno-unused-function -Wno-deprecated-declarations -Wno-unused-result>
      $<$<COMPILE_LANGUAGE:CXX>:-O2 -Wno-unused-function>
    )
  endif()

  if(VPROT_BUILD_RFANTIBODY)
    file(READ "${CMAKE_CURRENT_SOURCE_DIR}/csrc/cuda/rfantibody/ab_pose.hpp" _AB_POSE_SRC)
    string(REPLACE "#include \"rfdiff_engine.cuh\"" "#include \"rfdiff_metal.hpp\"" _AB_POSE_SRC "${_AB_POSE_SRC}")
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/generated/ab_pose.hpp" "${_AB_POSE_SRC}")

    vprot_embed_metal(rf_metal_msl.cpp RF_METAL_MSL csrc/metal/rfantibody/rf_metal.metal)
    add_library(vprot_rfantibody STATIC
      csrc/metal/rfantibody/rf_ops_metal.mm
      csrc/metal/rfantibody/se3_metal.mm
      csrc/metal/rfantibody/rf2_metal.mm
      csrc/metal/rfantibody/rfdiff_metal.mm
      "${rf_metal_msl.cpp_PATH}"
    )
    target_include_directories(vprot_rfantibody PUBLIC
      "${CMAKE_CURRENT_SOURCE_DIR}/csrc/metal/rfantibody"
      "${CMAKE_CURRENT_BINARY_DIR}/generated"
    )
    target_link_libraries(vprot_rfantibody PUBLIC vprot_metal_common)
    target_compile_options(vprot_rfantibody PRIVATE
      $<$<COMPILE_LANGUAGE:OBJCXX>:-O3 -fobjc-arc -Wall -Wno-unused-function>
      $<$<COMPILE_LANGUAGE:CXX>:-O3>
    )

    add_executable(vprot-test-se3
      csrc/metal/rfantibody/test_se3_main.mm
    )
    target_link_libraries(vprot-test-se3 PRIVATE vprot_rfantibody)
    target_compile_options(vprot-test-se3 PRIVATE
      $<$<COMPILE_LANGUAGE:OBJCXX>:-O3 -fobjc-arc>
    )

    add_executable(vprot-rf2
      csrc/metal/rfantibody/rf2_main.mm
    )
    target_link_libraries(vprot-rf2 PRIVATE vprot_rfantibody)
    target_compile_options(vprot-rf2 PRIVATE
      $<$<COMPILE_LANGUAGE:OBJCXX>:-O3 -fobjc-arc>
    )

    add_executable(vprot-rfdiff
      csrc/metal/rfantibody/rfdiff_main.mm
    )
    target_link_libraries(vprot-rfdiff PRIVATE vprot_rfantibody)
    target_compile_options(vprot-rfdiff PRIVATE
      $<$<COMPILE_LANGUAGE:OBJCXX>:-O3 -fobjc-arc>
    )

    if(VPROT_BUILD_MPNN)
      add_executable(vprot-rfab
        csrc/metal/rfantibody/pipeline_main.mm
      )
      target_link_libraries(vprot-rfab PRIVATE vprot_rfantibody vprot_mpnn)
      target_compile_options(vprot-rfab PRIVATE
        $<$<COMPILE_LANGUAGE:OBJCXX>:-O3 -fobjc-arc>
      )
    endif()
  endif()

  if(VPROT_BUILD_PLM AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/metal/plm/CMakeLists.txt")
    add_subdirectory(csrc/metal/plm)
  endif()

  if(VPROT_BUILD_ATLASFOLD AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/metal/atlasfold/CMakeLists.txt")
    add_subdirectory(csrc/metal/atlasfold)
  endif()

  if(VPROT_BUILD_INVFOLD AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/metal/invfold/CMakeLists.txt")
    add_subdirectory(csrc/metal/invfold)
  endif()

  if(VPROT_BUILD_RFDIFF1 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/metal/rfdiff1/CMakeLists.txt")
    add_subdirectory(csrc/metal/rfdiff1)
  endif()

  if(VPROT_BUILD_PXDESIGN AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/metal/pxdesign/CMakeLists.txt")
    add_subdirectory(csrc/metal/pxdesign)
  endif()

  if(VPROT_BUILD_GENIE3 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/metal/genie3/CMakeLists.txt")
    add_subdirectory(csrc/metal/genie3)
  endif()

  if(VPROT_BUILD_COMPLEXA AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/metal/complexa/CMakeLists.txt")
    add_subdirectory(csrc/metal/complexa)
  endif()

  if(VPROT_BUILD_RFD3 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/metal/rfd3/CMakeLists.txt")
    add_subdirectory(csrc/metal/rfd3)
  endif()

  if(VPROT_BUILD_EF2INV AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/metal/ef2inv/CMakeLists.txt")
    add_subdirectory(csrc/metal/ef2inv)
  endif()

  if(VPROT_BUILD_MOSAIC AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/metal/mosaic/CMakeLists.txt")
    add_subdirectory(csrc/metal/mosaic)
  endif()

  message(STATUS "vProt configured for Apple Silicon Metal backend (arm64)")
  return()
endif()

if(VPROT_ENABLE_ROCM)
  set(CMAKE_HIP_STANDARD 17)
  set(CMAKE_HIP_STANDARD_REQUIRED ON)
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

  if(NOT DEFINED CMAKE_HIP_ARCHITECTURES OR CMAKE_HIP_ARCHITECTURES STREQUAL "")
    set(CMAKE_HIP_ARCHITECTURES "gfx908;gfx90a;gfx942;gfx1100")
  endif()

  if(DEFINED ENV{ROCM_PATH} AND EXISTS "$ENV{ROCM_PATH}")
    set(VPROT_ROCM_ROOT "$ENV{ROCM_PATH}")
  elseif(EXISTS "/opt/rocm")
    set(VPROT_ROCM_ROOT "/opt/rocm")
  else()
    set(VPROT_ROCM_ROOT "")
  endif()
  if(VPROT_ROCM_ROOT)
    list(APPEND CMAKE_PREFIX_PATH "${VPROT_ROCM_ROOT}")
    list(APPEND CMAKE_BUILD_RPATH "${VPROT_ROCM_ROOT}/lib")
    get_filename_component(_VPROT_ROCM_PARENT "${VPROT_ROCM_ROOT}" DIRECTORY)
    if(EXISTS "${_VPROT_ROCM_PARENT}/lib")
      list(APPEND CMAKE_BUILD_RPATH "${_VPROT_ROCM_PARENT}/lib")
    endif()
    list(REMOVE_DUPLICATES CMAKE_BUILD_RPATH)
  endif()

  find_package(hip REQUIRED)
  find_package(rocblas REQUIRED)
  find_package(hipblaslt QUIET)
  find_package(Threads REQUIRED)

  function(vprot_rocm_mark_hip)
    foreach(_src IN LISTS ARGN)
      set_source_files_properties("${_src}" PROPERTIES LANGUAGE HIP)
    endforeach()
  endfunction()

  add_library(vprot_rocm_common INTERFACE)
  target_include_directories(vprot_rocm_common INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/common"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/rocm/common"
  )
  target_link_libraries(vprot_rocm_common INTERFACE
    hip::host
    roc::rocblas
    Threads::Threads
    ${CMAKE_DL_LIBS}
  )
  if(hipblaslt_FOUND)
    target_link_libraries(vprot_rocm_common INTERFACE roc::hipblaslt)
    target_compile_definitions(vprot_rocm_common INTERFACE VPROT_ROCM_HAS_HIPBLASLT=1)
  endif()
  target_compile_definitions(vprot_rocm_common INTERFACE
    VPROT_ROCM_BACKEND=1
    __HIP_PLATFORM_AMD__=1
  )
  target_compile_options(vprot_rocm_common INTERFACE
    $<$<COMPILE_LANGUAGE:HIP>:-O3 -Wno-unused-result -Wno-unused-value -Wno-cuda-compat>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
  )

  # Alias vprot_common -> vprot_rocm_common for shared engine targets
  add_library(vprot_common ALIAS vprot_rocm_common)

  vprot_rocm_mark_hip(csrc/rocm/common/test_vmm_main.hip)
  add_executable(vprot-test-vmm
    csrc/rocm/common/test_vmm_main.hip
  )
  target_link_libraries(vprot-test-vmm PRIVATE vprot_rocm_common)

  if(VPROT_BUILD_MPNN)
    vprot_rocm_mark_hip(
      csrc/cuda/mpnn/mpnn.cu
      csrc/cuda/mpnn/main.cu
    )
    add_library(vprot_mpnn STATIC
      csrc/cuda/mpnn/mpnn.cu
    )
    target_include_directories(vprot_mpnn PUBLIC
      "${CMAKE_CURRENT_SOURCE_DIR}/csrc/cuda/mpnn"
    )
    target_link_libraries(vprot_mpnn PUBLIC vprot_rocm_common)

    add_executable(vprot-mpnn
      csrc/cuda/mpnn/main.cu
    )
    target_link_libraries(vprot-mpnn PRIVATE vprot_mpnn)
  endif()

  if(VPROT_BUILD_RFANTIBODY AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/rocm/rfantibody/CMakeLists.txt")
    add_subdirectory(csrc/rocm/rfantibody)
  endif()

  if(VPROT_BUILD_BOLTZGEN AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/rocm/boltzgen/CMakeLists.txt")
    add_subdirectory(csrc/rocm/boltzgen)
  endif()

  if(VPROT_BUILD_RELAX AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/rocm/relax/CMakeLists.txt")
    add_subdirectory(csrc/rocm/relax)
  endif()

  if(VPROT_BUILD_PLM AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/rocm/plm/CMakeLists.txt")
    add_subdirectory(csrc/rocm/plm)
  endif()

  if(VPROT_BUILD_INVFOLD AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/rocm/invfold/CMakeLists.txt")
    add_subdirectory(csrc/rocm/invfold)
  endif()

  if(VPROT_BUILD_RFDIFF1 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/rocm/rfdiff1/CMakeLists.txt")
    add_subdirectory(csrc/rocm/rfdiff1)
  endif()

  if(VPROT_BUILD_PXDESIGN AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/rocm/pxdesign/CMakeLists.txt")
    add_subdirectory(csrc/rocm/pxdesign)
  endif()

  if(VPROT_BUILD_GENIE3 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/rocm/genie3/CMakeLists.txt")
    add_subdirectory(csrc/rocm/genie3)
  endif()

  if(VPROT_BUILD_ATLASFOLD AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/rocm/atlasfold/CMakeLists.txt")
    add_subdirectory(csrc/rocm/atlasfold)
  endif()

  if(VPROT_BUILD_COMPLEXA AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/rocm/complexa/CMakeLists.txt")
    add_subdirectory(csrc/rocm/complexa)
  endif()

  if(VPROT_BUILD_RFD3 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/rocm/rfd3/CMakeLists.txt")
    add_subdirectory(csrc/rocm/rfd3)
  endif()

  if(VPROT_BUILD_EF2INV AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/rocm/ef2inv/CMakeLists.txt")
    add_subdirectory(csrc/rocm/ef2inv)
  endif()

  if(VPROT_BUILD_MOSAIC AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/rocm/mosaic/CMakeLists.txt")
    add_subdirectory(csrc/rocm/mosaic)
  endif()

  message(STATUS "vProt configured for AMD ROCm / HIP architectures: ${CMAKE_HIP_ARCHITECTURES}")
  return()
endif()

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "80;89;90;120;121")
endif()

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
set(CMAKE_BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}")
if(VPROT_STATIC_CUDART)
  set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
  set(VPROT_CUDART_TARGET CUDA::cudart_static)
else()
  set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
  set(VPROT_CUDART_TARGET CUDA::cudart)
endif()

add_library(vprot_common INTERFACE)
target_include_directories(vprot_common INTERFACE
  "${CMAKE_CURRENT_SOURCE_DIR}/csrc/common"
  "${CMAKE_CURRENT_SOURCE_DIR}/csrc/cuda/common"
)
if(VPROT_BUILD_BOLTZGEN)
  target_include_directories(vprot_common INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/colabfold-cuda/af3/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/colabfold-cuda/grad"
  )
endif()
target_link_libraries(vprot_common INTERFACE
  ${VPROT_CUDART_TARGET}
  CUDA::cublas
  CUDA::cublasLt
  ${CMAKE_DL_LIBS}
)
target_compile_definitions(vprot_common INTERFACE VPROT_CUDA_BACKEND=1)
target_compile_options(vprot_common INTERFACE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3>
  $<$<COMPILE_LANGUAGE:CXX>:-O3>
)

add_executable(vprot-test-vmm
  csrc/cuda/common/test_vmm_main.cu
)
target_link_libraries(vprot-test-vmm PRIVATE vprot_common)
target_compile_options(vprot-test-vmm PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -O3>
  $<$<COMPILE_LANGUAGE:CXX>:-O3>
)

if(VPROT_BUILD_MPNN)
  add_library(vprot_mpnn STATIC
    csrc/cuda/mpnn/mpnn.cu
  )
  target_include_directories(vprot_mpnn PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/cuda/mpnn"
  )
  target_link_libraries(vprot_mpnn PUBLIC vprot_common)
  target_compile_options(vprot_mpnn PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -O3>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
  )

  add_executable(vprot-mpnn
    csrc/cuda/mpnn/main.cu
  )
  target_link_libraries(vprot-mpnn PRIVATE vprot_mpnn)
endif()

if(VPROT_BUILD_RFANTIBODY)
  add_library(vprot_rfantibody STATIC
    csrc/cuda/rfantibody/se3.cu
    csrc/cuda/rfantibody/rf2_engine.cu
    csrc/cuda/rfantibody/rfdiff_engine.cu
  )
  target_include_directories(vprot_rfantibody PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/cuda/rfantibody"
  )
  target_link_libraries(vprot_rfantibody PUBLIC vprot_common)
  target_compile_options(vprot_rfantibody PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -O3>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
  )

  add_executable(vprot-test-se3
    csrc/cuda/rfantibody/test_se3_main.cu
  )
  target_link_libraries(vprot-test-se3 PRIVATE vprot_rfantibody)

  add_executable(vprot-rf2
    csrc/cuda/rfantibody/rf2_main.cu
  )
  target_link_libraries(vprot-rf2 PRIVATE vprot_rfantibody)

  add_executable(vprot-rfdiff
    csrc/cuda/rfantibody/rfdiff_main.cu
  )
  target_link_libraries(vprot-rfdiff PRIVATE vprot_rfantibody)

  if(VPROT_BUILD_MPNN)
    add_executable(vprot-rfab
      csrc/cuda/rfantibody/pipeline_main.cu
    )
    target_link_libraries(vprot-rfab PRIVATE vprot_rfantibody vprot_mpnn)
  endif()
endif()

if(VPROT_BUILD_BOLTZGEN)
  add_library(vprot_boltzgen STATIC
    csrc/cuda/boltzgen/boltz_embedder.cu
    csrc/cuda/boltzgen/boltzif_engine.cu
    csrc/cuda/boltzgen/boltzgen_trunk.cu
    csrc/cuda/boltzgen/boltzgen_diffusion.cu
  )
  target_include_directories(vprot_boltzgen PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/cuda/boltzgen"
  )
  target_link_libraries(vprot_boltzgen PUBLIC vprot_common)
  target_compile_options(vprot_boltzgen PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -O3>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
  )

  add_executable(vprot-boltzif
    csrc/cuda/boltzgen/boltzif_main.cu
  )
  target_link_libraries(vprot-boltzif PRIVATE vprot_boltzgen)

  add_executable(vprot-boltzgen
    csrc/cuda/boltzgen/boltzgen_main.cu
  )
  target_link_libraries(vprot-boltzgen PRIVATE vprot_boltzgen)
endif()

if(VPROT_BUILD_RELAX AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/colabfold-cuda/omm/relax/pipeline.h")
  add_executable(vprot-relax
    csrc/cuda/relax/relax_main.cu
    third_party/colabfold-cuda/omm/relax/lbfgs/lbfgs.cpp
  )
  target_include_directories(vprot-relax PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/common"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/cuda/common"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/colabfold-cuda/omm/relax"
  )
  target_compile_definitions(vprot-relax PRIVATE VPROT_CUDA_BACKEND=1)
  target_link_libraries(vprot-relax PRIVATE ${VPROT_CUDART_TARGET} ${CMAKE_DL_LIBS})
  target_compile_options(vprot-relax PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
  )
endif()

if(VPROT_BUILD_PLM AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/cuda/plm/CMakeLists.txt")
  add_subdirectory(csrc/cuda/plm)
endif()

if(VPROT_BUILD_INVFOLD AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/cuda/invfold/CMakeLists.txt")
  add_subdirectory(csrc/cuda/invfold)
endif()

if(VPROT_BUILD_RFDIFF1 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/cuda/rfdiff1/CMakeLists.txt")
  add_subdirectory(csrc/cuda/rfdiff1)
endif()

if(VPROT_BUILD_PXDESIGN AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/cuda/pxdesign/CMakeLists.txt")
  add_subdirectory(csrc/cuda/pxdesign)
endif()

if(VPROT_BUILD_GENIE3 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/cuda/genie3/CMakeLists.txt")
  add_subdirectory(csrc/cuda/genie3)
endif()

if(VPROT_BUILD_ATLASFOLD AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/cuda/atlasfold/CMakeLists.txt")
  add_subdirectory(csrc/cuda/atlasfold)
endif()

if(VPROT_BUILD_COMPLEXA AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/cuda/complexa/CMakeLists.txt")
  add_subdirectory(csrc/cuda/complexa)
endif()

if(VPROT_BUILD_RFD3 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/cuda/rfd3/CMakeLists.txt")
  add_subdirectory(csrc/cuda/rfd3)
endif()

if(VPROT_BUILD_EF2INV AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/cuda/ef2inv/CMakeLists.txt")
  add_subdirectory(csrc/cuda/ef2inv)
endif()

if(VPROT_BUILD_MOSAIC AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/cuda/mosaic/CMakeLists.txt")
  add_subdirectory(csrc/cuda/mosaic)
endif()

message(STATUS "vProt configured for CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
