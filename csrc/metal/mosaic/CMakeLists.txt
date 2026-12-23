cmake_minimum_required(VERSION 3.22)
project(vprot_mosaic_metal LANGUAGES CXX OBJCXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 17)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

option(VPROT_MOSAIC_BUILD_FFI "Build Tier A nanobind + JAX XLA FFI module (_core)" OFF)

get_filename_component(VPROT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
set(METAL_COMMON_DIR "${VPROT_ROOT}/csrc/metal/common")
set(CUDA_MOSAIC_DIR  "${VPROT_ROOT}/csrc/cuda/mosaic")
set(CF_METAL_FEAT_DIR "${VPROT_ROOT}/third_party/colabfold-metal/cpp/featurise")

find_package(Python3 REQUIRED COMPONENTS Interpreter)

# Reuse vprot_metal_common when included from root CMakeLists.txt, else build locally
if(NOT TARGET vprot_metal_common)
    set(COMMON_OPS_MSL_CPP "${CMAKE_CURRENT_BINARY_DIR}/common_ops_msl.cpp")
    add_custom_command(
        OUTPUT "${COMMON_OPS_MSL_CPP}"
        COMMAND "${Python3_EXECUTABLE}" "${METAL_COMMON_DIR}/embed_msl.py"
                COMMON_OPS_MSL
                "${METAL_COMMON_DIR}/common_ops.metal"
                "${COMMON_OPS_MSL_CPP}"
        DEPENDS "${METAL_COMMON_DIR}/common_ops.metal"
                "${METAL_COMMON_DIR}/common_math.metal"
                "${METAL_COMMON_DIR}/embed_msl.py"
        COMMENT "Embedding common_ops.metal into common_ops_msl.cpp"
    )
    add_library(vprot_metal_common STATIC
        "${METAL_COMMON_DIR}/metal_ctx.mm"
        "${COMMON_OPS_MSL_CPP}"
    )
    set_target_properties(vprot_metal_common PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_include_directories(vprot_metal_common PUBLIC
        "${METAL_COMMON_DIR}"
        "${VPROT_ROOT}/csrc/common"
    )
    target_compile_options(vprot_metal_common PRIVATE
        -O3 -fobjc-arc -Wall -Wno-unused-function -Wno-deprecated-declarations
    )
    target_link_libraries(vprot_metal_common PUBLIC
        "-framework Metal"
        "-framework Foundation"
        "-framework MetalPerformanceShaders"
    )
endif()

# Embed mosaic_metal.metal -> mosaic_metal_msl.cpp via embed_msl.py (Xcode CLT runtime MSL)
set(MOSAIC_MSL_CPP "${CMAKE_CURRENT_BINARY_DIR}/mosaic_metal_msl.cpp")
add_custom_command(
    OUTPUT "${MOSAIC_MSL_CPP}"
    COMMAND "${Python3_EXECUTABLE}" "${METAL_COMMON_DIR}/embed_msl.py"
            MOSAIC_METAL_MSL
            "${CMAKE_CURRENT_SOURCE_DIR}/mosaic_metal.metal"
            "${MOSAIC_MSL_CPP}"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/mosaic_metal.metal"
            "${METAL_COMMON_DIR}/common_math.metal"
            "${METAL_COMMON_DIR}/embed_msl.py"
    COMMENT "Embedding mosaic_metal.metal into mosaic_metal_msl.cpp"
)

# Optional zstd link (dlopen fallback also handles Homebrew/system libzstd.1.dylib)
find_library(ZSTD_LIBRARY NAMES zstd HINTS /opt/homebrew/lib /usr/local/lib)

# ----------------------------------------------------------------------------
# Core library: MosaicEngine Metal (shared by Tier B CLI and Tier A XLA FFI)
# ----------------------------------------------------------------------------
add_library(vprot_mosaic_core STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/mosaic_engine_metal.mm"
    "${MOSAIC_MSL_CPP}"
)
set_target_properties(vprot_mosaic_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(vprot_mosaic_core PUBLIC
    "${CUDA_MOSAIC_DIR}/include"
    "${METAL_COMMON_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_BINARY_DIR}"
    "${VPROT_ROOT}/csrc/common"
    "${CF_METAL_FEAT_DIR}"
)
target_compile_options(vprot_mosaic_core PRIVATE
    -O3 -fobjc-arc -Wall -Wno-unused-function -Wno-deprecated-declarations
)
target_link_libraries(vprot_mosaic_core PUBLIC
    vprot_metal_common
    "-framework Metal"
    "-framework Foundation"
    "-framework MetalPerformanceShaders"
    dl
)
if(ZSTD_LIBRARY)
    target_link_libraries(vprot_mosaic_core PUBLIC "${ZSTD_LIBRARY}")
endif()

# ----------------------------------------------------------------------------
# Tier B: Standalone native C++/Metal CLI + resident stdio daemon (vprot-mosaic)
# Reuses pure C++ mosaic_main.cu directly as CXX!
# ----------------------------------------------------------------------------
set(MOSAIC_MAIN_SRC "${CUDA_MOSAIC_DIR}/src/mosaic_main.cu")
set_source_files_properties("${MOSAIC_MAIN_SRC}" PROPERTIES LANGUAGE CXX)

add_executable(vprot-mosaic "${MOSAIC_MAIN_SRC}")
set_target_properties(vprot-mosaic PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    CXX_STANDARD 17
)
target_include_directories(vprot-mosaic PRIVATE
    "${CUDA_MOSAIC_DIR}/include"
    "${VPROT_ROOT}/csrc/common"
)
target_compile_options(vprot-mosaic PRIVATE
    -O3 -Wall -Wno-unused-function
)
target_link_libraries(vprot-mosaic PRIVATE vprot_mosaic_core)

# ----------------------------------------------------------------------------
# Tier A (optional): JAX CPU-platform XLA FFI + nanobind module (_core*.so)
# ----------------------------------------------------------------------------
if(VPROT_MOSAIC_BUILD_FFI)
    find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)

    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        OUTPUT_VARIABLE NB_DIR
        RESULT_VARIABLE NB_RC
    )
    if(NOT NB_RC EQUAL 0)
        message(FATAL_ERROR "nanobind not found in ${Python_EXECUTABLE}")
    endif()
    list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")
    find_package(nanobind CONFIG REQUIRED)

    execute_process(
        COMMAND "${Python_EXECUTABLE}" -c "import jax.ffi; print(jax.ffi.include_dir())"
        OUTPUT_STRIP_TRAILING_WHITESPACE
        OUTPUT_VARIABLE XLA_FFI_INC
        RESULT_VARIABLE XLA_RC
    )
    if(NOT XLA_RC EQUAL 0 OR "${XLA_FFI_INC}" STREQUAL "")
        message(FATAL_ERROR "jax.ffi.include_dir() failed in ${Python_EXECUTABLE}")
    endif()
    message(STATUS "vprot-mosaic Metal XLA FFI include dir: ${XLA_FFI_INC}")

    target_compile_definitions(vprot_mosaic_core PRIVATE VPROT_MOSAIC_WITH_XLA_FFI=1)
    target_include_directories(vprot_mosaic_core PRIVATE "${XLA_FFI_INC}")

    nanobind_add_module(_core NB_STATIC
        "${CUDA_MOSAIC_DIR}/src/mosaic_ffi.cpp"
    )
    target_include_directories(_core PRIVATE
        "${CUDA_MOSAIC_DIR}/include"
        "${XLA_FFI_INC}"
    )
    target_link_libraries(_core PRIVATE vprot_mosaic_core)

    set_target_properties(_core PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${VPROT_ROOT}/vprot/design/mosaic"
    )
endif()
