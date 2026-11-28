cmake_minimum_required(VERSION 3.20)
project(d3x LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Optimization flags
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")

# -march=native tunes for the build machine (about 2x faster gravity with AVX2/AVX-512),
# but the binary may not run on other CPUs. Local builds use it; for wheels you distribute
# set D3X_PORTABLE=1 in the environment: `D3X_PORTABLE=1 uv build` (CI does this).
# An environment variable rather than a cached -D option, so a portable build does not
# stick to the build directory and slow down later local builds.
if(DEFINED ENV{D3X_PORTABLE} AND NOT "$ENV{D3X_PORTABLE}" STREQUAL "0")
    set(D3X_NATIVE OFF)
else()
    set(D3X_NATIVE ON)
endif()
message(STATUS "d3x: -march=native ${D3X_NATIVE}")

function(d3x_compile_options target)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        # -fopenmp-simd honours `#pragma omp simd` (vectorised gravity) without the OpenMP runtime
        target_compile_options(${target} PRIVATE -Wall -Wextra -fopenmp-simd)
        if(D3X_NATIVE)
            target_compile_options(${target} PRIVATE -march=native)
        endif()
    endif()
endfunction()

# Core library sources
set(D3X_SOURCES
    core/src/world.cpp
    core/src/gravity.cpp
    core/src/integrators.cpp
)

# Python extension module. pybind11 is required for the package build (scikit-build-core
# provides it); a plain CMake build without it still builds the C++ tests.
find_package(pybind11 CONFIG QUIET)
if(pybind11_FOUND)
    pybind11_add_module(_core
        ${D3X_SOURCES}
        core/bindings/module.cpp
    )
    target_include_directories(_core PRIVATE ${CMAKE_SOURCE_DIR}/core/include)
    d3x_compile_options(_core)

    # Install the extension module to the Python package
    install(TARGETS _core LIBRARY DESTINATION d3x)

    # Stub generation (run manually or via post-build)
    find_package(Python COMPONENTS Interpreter REQUIRED)
    add_custom_target(stubs
        COMMAND ${Python_EXECUTABLE} -m pybind11_stubgen d3x._core
                --output-dir ${CMAKE_SOURCE_DIR}/src
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        DEPENDS _core
        COMMENT "Generating Python type stubs"
    )
elseif(SKBUILD)
    message(FATAL_ERROR "pybind11 not found")
else()
    message(STATUS "pybind11 not found: skipping the Python module")
endif()

# C++ tests (optional, fetches doctest):
#   cmake -S . -B build/cpp -DBUILD_TESTS=ON && cmake --build build/cpp && ./build/cpp/d3x_tests
option(BUILD_TESTS "Build C++ tests" OFF)

if(BUILD_TESTS)
    enable_testing()

    # Fetch doctest
    include(FetchContent)
    FetchContent_Declare(
        doctest
        GIT_REPOSITORY https://github.com/doctest/doctest.git
        GIT_TAG v2.4.12
    )
    FetchContent_MakeAvailable(doctest)

    # Test executable
    add_executable(d3x_tests
        ${D3X_SOURCES}
        tests/cpp/test_main.cpp
        tests/cpp/test_orbits.cpp
    )

    target_include_directories(d3x_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/core/include
    )

    target_link_libraries(d3x_tests PRIVATE doctest::doctest)
    d3x_compile_options(d3x_tests)

    add_test(NAME d3x_tests COMMAND d3x_tests)
endif()
