get_filename_component(VPROT_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
set(OMM_RELAX_DIR "${VPROT_ROOT_DIR}/third_party/colabfold-cuda/omm/relax")

if(NOT EXISTS "${OMM_RELAX_DIR}/pipeline.h")
  message(WARNING "Skipping vprot-relax (ROCm): ${OMM_RELAX_DIR}/pipeline.h not found")
  return()
endif()

# Mirror unmodified host-side omm-relax headers into the build directory so their
# local `#include "lbfgs_gpu.cuh"` resolves against csrc/rocm/relax/ first without
# modifying third_party/.
set(_RELAX_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated_relax")
file(MAKE_DIRECTORY "${_RELAX_GEN_DIR}")
configure_file("${OMM_RELAX_DIR}/pipeline.h"   "${_RELAX_GEN_DIR}/pipeline.h"   COPYONLY)
configure_file("${OMM_RELAX_DIR}/cleanup.h"    "${_RELAX_GEN_DIR}/cleanup.h"    COPYONLY)
configure_file("${OMM_RELAX_DIR}/minimize.h"   "${_RELAX_GEN_DIR}/minimize.h"   COPYONLY)
configure_file("${OMM_RELAX_DIR}/violations.h" "${_RELAX_GEN_DIR}/violations.h" COPYONLY)

set_source_files_properties(
  "${CMAKE_CURRENT_SOURCE_DIR}/relax_main.hip"
  PROPERTIES LANGUAGE HIP
)

add_executable(vprot-relax
  "${CMAKE_CURRENT_SOURCE_DIR}/relax_main.hip"
  "${OMM_RELAX_DIR}/lbfgs/lbfgs.cpp"
)

target_include_directories(vprot-relax PRIVATE
  "${_RELAX_GEN_DIR}"
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${OMM_RELAX_DIR}"
)

target_link_libraries(vprot-relax PRIVATE vprot_rocm_common)
