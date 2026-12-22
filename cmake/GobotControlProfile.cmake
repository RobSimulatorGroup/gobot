# Standalone Gobot `control` SDK profile (M1.1).
#
# Short-circuits the root CMakeLists.txt before Linux-only checks, system Eigen3
# discovery, Python, MuJoCo, Assimp, OpenUSD, EGL, SDL2, ImGui, and GPU blocks so
# both Linux and macOS build a clean, self-contained IEEE-754 f64 control SDK
# (`libgobot.a` by default, or `libgobot.so` / `libgobot.dylib`) with zero
# initialized submodules and zero ambient system Eigen fallbacks.

if(PROJECT_SOURCE_DIR STREQUAL PROJECT_BINARY_DIR)
    message(FATAL_ERROR
        "In-source builds are not allowed. Please configure a separate build directory.")
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(GOB_BUILD_TESTS "Build standalone Gobot control SDK tests" OFF)
option(GOB_CONTROL_BUILD_SHARED
       "Build libgobot as a shared library under GOB_BUILD_PROFILE=control (default OFF -> static libgobot.a)"
       OFF)
option(GOB_CONTROL_ALLOC_CHECK
       "Enable opt-in allocation-check build flag for control targets (never overrides global operator new by default)"
       OFF)
set(GOB_VERSION_COMMIT "" CACHE STRING
    "Git commit or build identifier embedded in Gobot version output")

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_C_EXTENSIONS OFF)

# Pinned curated vendored Eigen 3.4.0 (MPL-2.0 / BSD-only, zero system fallback).
set(GOBOT_VENDORED_EIGEN_DIR "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/eigen")
if(NOT EXISTS "${GOBOT_VENDORED_EIGEN_DIR}/Eigen/Core")
    message(FATAL_ERROR
        "Missing pinned vendored Eigen 3.4.0 headers under '${GOBOT_VENDORED_EIGEN_DIR}'.")
endif()

foreach(GOBOT_FORBIDDEN_LGPL_FILE IN ITEMS
        "${GOBOT_VENDORED_EIGEN_DIR}/COPYING.LGPL"
        "${GOBOT_VENDORED_EIGEN_DIR}/unsupported/Eigen/src/IterativeSolvers/ConstrainedConjGrad.h"
        "${GOBOT_VENDORED_EIGEN_DIR}/unsupported/Eigen/src/IterativeSolvers/IterationController.h")
    if(EXISTS "${GOBOT_FORBIDDEN_LGPL_FILE}")
        message(FATAL_ERROR
            "Forbidden LGPL-2.1 file detected in curated Eigen tree: '${GOBOT_FORBIDDEN_LGPL_FILE}'.")
    endif()
endforeach()

add_library(gobot_vendored_eigen INTERFACE)
target_include_directories(gobot_vendored_eigen SYSTEM INTERFACE "${GOBOT_VENDORED_EIGEN_DIR}")
target_compile_definitions(gobot_vendored_eigen INTERFACE EIGEN_MPL2_ONLY)

if(GOB_CONTROL_BUILD_SHARED OR BUILD_SHARED_LIBS)
    set(GOBOT_CONTROL_IS_SHARED ON)
    set(GOBOT_CONTROL_IS_SHARED_BOOL "TRUE")
    set(GOBOT_CONTROL_LIB_TYPE SHARED)
else()
    set(GOBOT_CONTROL_IS_SHARED OFF)
    set(GOBOT_CONTROL_IS_SHARED_BOOL "FALSE")
    set(GOBOT_CONTROL_LIB_TYPE STATIC)
endif()

# Internal pure-C++ control core target (testable without linking the full Engine).
add_library(gobot_core OBJECT
    "${CMAKE_CURRENT_SOURCE_DIR}/src/gobot/control/control_sdk.cpp"
)

target_compile_features(gobot_core PRIVATE cxx_std_20)
set_target_properties(gobot_core
    PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        CXX_VISIBILITY_PRESET hidden
        C_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
)

target_include_directories(gobot_core
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(gobot_core
    PRIVATE
        gobot_vendored_eigen
)

target_compile_definitions(gobot_core
    PRIVATE
        GOBOT_CONTROL_PROFILE_CONTROL=1
        GOBOT_CONTROL_VERSION_MAJOR=${PROJECT_VERSION_MAJOR}
        GOBOT_CONTROL_VERSION_MINOR=${PROJECT_VERSION_MINOR}
        GOBOT_CONTROL_VERSION_PATCH=${PROJECT_VERSION_PATCH}
        GOBOT_CONTROL_VERSION_STRING="${PROJECT_VERSION}"
        GOBOT_CONTROL_VERSION_COMMIT="${GOB_VERSION_COMMIT}"
)

if(GOBOT_CONTROL_IS_SHARED)
    target_compile_definitions(gobot_core
        PRIVATE
            GOBOT_CONTROL_SHARED=1
            GOBOT_CONTROL_BUILDING=1
    )
endif()

if(GOB_CONTROL_ALLOC_CHECK)
    target_compile_definitions(gobot_core PRIVATE GOBOT_CONTROL_ALLOC_CHECK=1)
endif()

# Precision IEEE-754 f64 discipline (ADR 0062 §3):
# - Forbid implicit FMA contraction (-ffp-contract=off) and fast-math reassociation.
# - Preserve explicit std::fma() calls inside precision numerical algorithms.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(gobot_core
        PRIVATE
            -ffp-contract=off
            -fno-fast-math
            -Wall
            -Wextra
            -Wpedantic
    )
elseif(MSVC)
    target_compile_options(gobot_core
        PRIVATE
            /fp:precise
            /W4
    )
endif()

# Unified installable library output (`libgobot.a` / `libgobot.so` / `libgobot.dylib`).
add_library(gobot ${GOBOT_CONTROL_LIB_TYPE}
    $<TARGET_OBJECTS:gobot_core>
)
add_library(Gobot::gobot ALIAS gobot)

set_target_properties(gobot
    PROPERTIES
        OUTPUT_NAME "gobot"
        POSITION_INDEPENDENT_CODE ON
        LINKER_LANGUAGE CXX
        CXX_VISIBILITY_PRESET hidden
        C_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
)

target_include_directories(gobot
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

if(GOBOT_CONTROL_IS_SHARED)
    target_compile_definitions(gobot PUBLIC GOBOT_CONTROL_SHARED=1)
    set_target_properties(gobot
        PROPERTIES
            VERSION "${PROJECT_VERSION}"
            SOVERSION "${PROJECT_VERSION_MAJOR}"
    )
    if(APPLE)
        set_target_properties(gobot
            PROPERTIES
                MACOSX_RPATH ON
                INSTALL_NAME_DIR "@rpath"
        )
    elseif(UNIX)
        set_target_properties(gobot
            PROPERTIES
                INSTALL_RPATH "$ORIGIN"
        )
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            target_link_options(gobot PRIVATE -Wl,--no-undefined)
        endif()
    endif()
else()
    if(UNIX AND NOT APPLE)
        target_link_libraries(gobot PRIVATE m)
    endif()
endif()

# Relocatable install rules & CMake package config (`find_package(Gobot CONFIG REQUIRED)`).
install(TARGETS gobot
    EXPORT GobotTargets
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
)

install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/include/gobot/control"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/gobot"
    FILES_MATCHING
    PATTERN "*.h"
    PATTERN "*.hpp"
)

install(EXPORT GobotTargets
    FILE GobotTargets.cmake
    NAMESPACE Gobot::
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/Gobot"
)

configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/GobotConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/GobotConfig.cmake"
    INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/Gobot"
    NO_SET_AND_CHECK_MACRO
    NO_CHECK_REQUIRED_COMPONENTS_MACRO
)

write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/GobotConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY SameMajorVersion
)

install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/GobotConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/GobotConfigVersion.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/Gobot"
)

install(FILES
    "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/gobot"
)

install(FILES
    "${GOBOT_VENDORED_EIGEN_DIR}/COPYING.MPL2"
    "${GOBOT_VENDORED_EIGEN_DIR}/COPYING.BSD"
    "${GOBOT_VENDORED_EIGEN_DIR}/COPYING.README"
    "${GOBOT_VENDORED_EIGEN_DIR}/PROVENANCE.md"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/gobot/eigen"
)

message(STATUS
    "Configured Gobot standalone control SDK (${GOBOT_CONTROL_LIB_TYPE}, pinned Eigen 3.4.0, f64 + -ffp-contract=off)")

if(GOB_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests/control)
endif()
