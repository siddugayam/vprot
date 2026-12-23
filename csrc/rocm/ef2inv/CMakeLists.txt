cmake_minimum_required(VERSION 3.21)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(vprot_ef2inv_rocm LANGUAGES CXX HIP)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_HIP_STANDARD 17)
    set(CMAKE_HIP_STANDARD_REQUIRED ON)
    if(NOT CMAKE_HIP_ARCHITECTURES)
        set(CMAKE_HIP_ARCHITECTURES "gfx908;gfx90a;gfx942;gfx1100")
    endif()
    find_package(hip REQUIRED)
    find_package(rocblas REQUIRED)
endif()

set(VPROT_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../..")

set(EF2INV_HIP_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/ef2inv_engine.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/ef2inv_main.hip
)

set_source_files_properties(${EF2INV_HIP_SOURCES} PROPERTIES LANGUAGE HIP)

add_executable(vprot-ef2inv ${EF2INV_HIP_SOURCES})

target_include_directories(vprot-ef2inv PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${VPROT_ROOT_DIR}/csrc/rocm/common
    ${VPROT_ROOT_DIR}/csrc/common
    ${VPROT_ROOT_DIR}/csrc/cuda/ef2inv
)

target_compile_definitions(vprot-ef2inv PRIVATE VPROT_ROCM_BACKEND=1)
target_compile_options(vprot-ef2inv PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-O3>
)

target_link_libraries(vprot-ef2inv PRIVATE
    roc::rocblas
    hip::host
)

set_target_properties(vprot-ef2inv PROPERTIES
    CXX_STANDARD 17
    HIP_STANDARD 17
    HIP_ARCHITECTURES "${CMAKE_HIP_ARCHITECTURES}"
)
