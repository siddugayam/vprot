get_filename_component(VPROT_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
set(CUDA_BOLTZGEN_DIR "${VPROT_ROOT_DIR}/csrc/cuda/boltzgen")

# Stage wave64-safe unmodified BoltzGen/BoltzIF headers & sources into the build
# directory so local quoted `#include "boltz_ops.cuh"` resolves cleanly against
# csrc/rocm/boltzgen/boltz_ops.cuh without modifying csrc/cuda/.
set(_BG_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated_boltzgen")
file(MAKE_DIRECTORY "${_BG_GEN_DIR}")

foreach(_f IN ITEMS
  boltz_embedder.cuh
  boltzif_engine.cuh
  boltzgen_engine.cuh
  boltz_embedder.cu
  boltzif_engine.cu
  boltzgen_diffusion.cu
  boltzif_main.cu
  boltzgen_main.cu
)
  configure_file("${CUDA_BOLTZGEN_DIR}/${_f}" "${_BG_GEN_DIR}/${_f}" COPYONLY)
endforeach()

set(_BG_LIB_SRCS
  "${_BG_GEN_DIR}/boltz_embedder.cu"
  "${_BG_GEN_DIR}/boltzif_engine.cu"
  "${CMAKE_CURRENT_SOURCE_DIR}/boltzgen_trunk.hip"
  "${_BG_GEN_DIR}/boltzgen_diffusion.cu"
)
set(_BG_IF_MAIN "${_BG_GEN_DIR}/boltzif_main.cu")
set(_BG_MAIN    "${_BG_GEN_DIR}/boltzgen_main.cu")

set_source_files_properties(
  ${_BG_LIB_SRCS}
  "${_BG_IF_MAIN}"
  "${_BG_MAIN}"
  PROPERTIES LANGUAGE HIP
)

add_library(vprot_boltzgen STATIC ${_BG_LIB_SRCS})
target_include_directories(vprot_boltzgen PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${_BG_GEN_DIR}"
)
target_link_libraries(vprot_boltzgen PUBLIC vprot_rocm_common)

add_executable(vprot-boltzif "${_BG_IF_MAIN}")
target_link_libraries(vprot-boltzif PRIVATE vprot_boltzgen)

add_executable(vprot-boltzgen "${_BG_MAIN}")
target_link_libraries(vprot-boltzgen PRIVATE vprot_boltzgen)
