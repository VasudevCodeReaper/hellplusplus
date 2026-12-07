cmake_minimum_required(VERSION 3.20)

project(hellplusplus
    VERSION 0.3.0
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(hell_core STATIC
    src/lexer.cpp
    src/parser.cpp
    src/checker.cpp
    src/ir.cpp
    src/tensor.cpp
    src/runtime.cpp
)

target_include_directories(hell_core PUBLIC src)

add_executable(hellc src/main.cpp)
if (WIN32)
    enable_language(RC)
    target_sources(hellc PRIVATE src/hellc.rc)
    set_source_files_properties(src/hellc.rc PROPERTIES
        OBJECT_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/branding/hellplusplus.ico"
    )
endif()
target_link_libraries(hellc PRIVATE hell_core)
target_compile_definitions(hellc PRIVATE HELL_VERSION="${PROJECT_VERSION}")

function(hell_enable_warnings target)
    if (MSVC)
        target_compile_options(${target} PRIVATE /W4)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endfunction()

hell_enable_warnings(hell_core)
hell_enable_warnings(hellc)

option(HELL_USE_OPENBLAS "Use the OpenBLAS SGEMM kernel" OFF)
if (HELL_USE_OPENBLAS)
    set(OpenBLAS_ROOT "" CACHE PATH "Path to the OpenBLAS installation")
    find_path(OPENBLAS_INCLUDE_DIR
        NAMES openblas_config.h
        HINTS "${OpenBLAS_ROOT}"
        PATH_SUFFIXES include include/openblas openblas openblas-pthread openblas-openmp
    )
    find_library(OPENBLAS_LIBRARY
        NAMES openblas libopenblas
        HINTS "${OpenBLAS_ROOT}"
        PATH_SUFFIXES lib lib64
    )

    if (NOT OPENBLAS_LIBRARY OR NOT EXISTS "${OPENBLAS_INCLUDE_DIR}/cblas.h")
        message(FATAL_ERROR "OpenBLAS with CBLAS is required. Set OpenBLAS_ROOT to its installation folder.")
    endif()

    target_compile_definitions(hell_core PRIVATE HELL_USE_OPENBLAS)
    target_include_directories(hell_core PRIVATE "${OPENBLAS_INCLUDE_DIR}")
    target_link_libraries(hell_core PRIVATE "${OPENBLAS_LIBRARY}")
    message(STATUS "HELL++ matmul backend: OpenBLAS")
elseif (MINGW)
    # Include the compiler's C++ runtime so hellc can run outside the build environment.
    target_link_options(hellc PRIVATE -static)
endif()

install(TARGETS hellc RUNTIME DESTINATION bin)

add_executable(hell_matmul_bench EXCLUDE_FROM_ALL benchmarks/matmul.cpp)
target_link_libraries(hell_matmul_bench PRIVATE hell_core)
hell_enable_warnings(hell_matmul_bench)

include(CTest)
if (BUILD_TESTING)
    add_executable(hell_runtime_tests tests/runtime_tests.cpp)
    target_link_libraries(hell_runtime_tests PRIVATE hell_core)
    hell_enable_warnings(hell_runtime_tests)
    add_test(NAME runtime COMMAND hell_runtime_tests)

    function(hell_cli_test name file)
        add_test(
            NAME ${name}
            COMMAND "${CMAKE_COMMAND}"
                "-DHELLC=$<TARGET_FILE:hellc>"
                "-DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/examples/${file}"
                "-DCASE=${name}"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_test.cmake"
        )
    endfunction()

    hell_cli_test(legacy_ir linear.hell)
    hell_cli_test(bad_matmul bad_matmul.hell)
    hell_cli_test(bad_token invalid.hell)
    hell_cli_test(cpu_matmul matmul_cpu.hell)
    hell_cli_test(xor_ir xor_mlp.hell)
    hell_cli_test(xor_training xor_mlp.hell)
    hell_cli_test(run_unbound linear.hell)
endif()
