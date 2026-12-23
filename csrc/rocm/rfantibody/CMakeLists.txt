get_filename_component(VPROT_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
set(CUDA_RFAB_DIR "${VPROT_ROOT_DIR}/csrc/cuda/rfantibody")

# Stage wave64-safe unmodified RFantibody headers & sources into the build
# directory so local quoted `#include "rf2_ops.cuh"` resolves cleanly against
# csrc/rocm/rfantibody/rf2_ops.cuh without modifying csrc/cuda/.
set(_RF_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated_rfantibody")
file(MAKE_DIRECTORY "${_RF_GEN_DIR}")

foreach(_f IN ITEMS
  se3.cuh
  rf2_engine.cuh
  rfdiff_engine.cuh
  ab_pose.hpp
  rf2_engine.cu
  rfdiff_engine.cu
  test_se3_main.cu
  rf2_main.cu
  rfdiff_main.cu
  pipeline_main.cu
)
  configure_file("${CUDA_RFAB_DIR}/${_f}" "${_RF_GEN_DIR}/${_f}" COPYONLY)
endforeach()

set(_RF_LIB_SRCS
  "${CMAKE_CURRENT_SOURCE_DIR}/se3.hip"
  "${_RF_GEN_DIR}/rf2_engine.cu"
  "${_RF_GEN_DIR}/rfdiff_engine.cu"
)
set(_RF_SE3_MAIN  "${_RF_GEN_DIR}/test_se3_main.cu")
set(_RF_RF2_MAIN  "${_RF_GEN_DIR}/rf2_main.cu")
set(_RF_DIFF_MAIN "${_RF_GEN_DIR}/rfdiff_main.cu")
set(_RF_PIPE_MAIN "${_RF_GEN_DIR}/pipeline_main.cu")

set_source_files_properties(
  ${_RF_LIB_SRCS}
  "${_RF_SE3_MAIN}"
  "${_RF_RF2_MAIN}"
  "${_RF_DIFF_MAIN}"
  "${_RF_PIPE_MAIN}"
  PROPERTIES LANGUAGE HIP
)

add_library(vprot_rfantibody STATIC ${_RF_LIB_SRCS})
target_include_directories(vprot_rfantibody PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${_RF_GEN_DIR}"
)
target_link_libraries(vprot_rfantibody PUBLIC vprot_rocm_common)

add_executable(vprot-test-se3 "${_RF_SE3_MAIN}")
target_link_libraries(vprot-test-se3 PRIVATE vprot_rfantibody)

add_executable(vprot-rf2 "${_RF_RF2_MAIN}")
target_link_libraries(vprot-rf2 PRIVATE vprot_rfantibody)

add_executable(vprot-rfdiff "${_RF_DIFF_MAIN}")
target_link_libraries(vprot-rfdiff PRIVATE vprot_rfantibody)

if(TARGET vprot_mpnn)
  add_executable(vprot-rfab "${_RF_PIPE_MAIN}")
  target_link_libraries(vprot-rfab PRIVATE vprot_rfantibody vprot_mpnn)
endif()
