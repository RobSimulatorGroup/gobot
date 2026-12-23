# Standalone Gobot `control` SDK profile (M1.1–M1.4).
#
# Short-circuits the root CMakeLists.txt before Linux-only checks, system Eigen3
# discovery, Python, MuJoCo, Assimp, OpenUSD, EGL, SDL2, ImGui, and GPU blocks so
# Linux (and future macOS) builds a clean, self-contained IEEE-754 f64 control
# SDK (`libgobot.a` by default, or `libgobot.so` / `libgobot.dylib`) with zero
# initialized submodules and zero ambient system Eigen/ProxSuite/Coal fallbacks.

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
       "Enable opt-in C++ operator new/delete and Eigen EIGEN_NO_MALLOC instrumentation (default OFF)"
       OFF)
option(GOB_CONTROL_DISABLE_SIMD
       "Force scalar collision support kernels instead of SSE2 (portability & differential testing, default OFF)"
       OFF)
set(GOB_VERSION_COMMIT "" CACHE STRING
    "Git commit or build identifier embedded in Gobot version output")

# Reject global fast-math / FP-contraction flags before compiling or linking.
# On GCC/Clang, passing `-ffast-math` or `-Ofast` to the shared-library link
# step pulls in `crtfastmath.o`, whose global constructor sets FTZ/DAZ across
# the caller's process and silently corrupts subnormal arithmetic.
function(gobot_control_check_flag_string SOURCE_NAME RAW_FLAGS)
    if(NOT RAW_FLAGS)
        return()
    endif()
    set(FLAG_TOKENS "")
    separate_arguments(FLAG_TOKENS UNIX_COMMAND "${RAW_FLAGS}")
    foreach(TOKEN IN LISTS FLAG_TOKENS)
        if(TOKEN MATCHES "^(-ffast-math|-Ofast|-funsafe-math-optimizations|-ffinite-math-only|-fassociative-math|-freciprocal-math|-fno-signed-zeros|-fno-trapping-math|-fno-honor-infinities|-fno-honor-nans|-fapprox-func|-ffp-contract=fast|-ffp-contract=on|-ffp-contract=fast-honor-pragmas|-menable-unsafe-fp-math|-menable-no-infs|-menable-no-nans|/fp:fast)$")
            message(FATAL_ERROR
                "GOB_BUILD_PROFILE=control forbids unsafe floating-point flag '${TOKEN}' "
                "(found in ${SOURCE_NAME}). Strict IEEE-754 f64 rounding without fast-math "
                "or crtfastmath.o FTZ/DAZ contamination is required (ADR 0062 §3).")
        endif()
    endforeach()
endfunction()

foreach(GOBOT_FLAG_VAR IN ITEMS
        CMAKE_CXX_FLAGS
        CMAKE_CXX_FLAGS_DEBUG
        CMAKE_CXX_FLAGS_RELEASE
        CMAKE_CXX_FLAGS_RELWITHDEBINFO
        CMAKE_CXX_FLAGS_MINSIZEREL
        CMAKE_C_FLAGS
        CMAKE_C_FLAGS_DEBUG
        CMAKE_C_FLAGS_RELEASE
        CMAKE_C_FLAGS_RELWITHDEBINFO
        CMAKE_C_FLAGS_MINSIZEREL
        CMAKE_SHARED_LINKER_FLAGS
        CMAKE_SHARED_LINKER_FLAGS_DEBUG
        CMAKE_SHARED_LINKER_FLAGS_RELEASE
        CMAKE_SHARED_LINKER_FLAGS_RELWITHDEBINFO
        CMAKE_SHARED_LINKER_FLAGS_MINSIZEREL
        CMAKE_EXE_LINKER_FLAGS
        CMAKE_MODULE_LINKER_FLAGS)
    gobot_control_check_flag_string("${GOBOT_FLAG_VAR}" "${${GOBOT_FLAG_VAR}}")
endforeach()
if(CMAKE_BUILD_TYPE)
    string(TOUPPER "${CMAKE_BUILD_TYPE}" GOBOT_UPPER_BUILD_TYPE)
    gobot_control_check_flag_string("CMAKE_CXX_FLAGS_${GOBOT_UPPER_BUILD_TYPE}"
                                    "${CMAKE_CXX_FLAGS_${GOBOT_UPPER_BUILD_TYPE}}")
    gobot_control_check_flag_string("CMAKE_C_FLAGS_${GOBOT_UPPER_BUILD_TYPE}"
                                    "${CMAKE_C_FLAGS_${GOBOT_UPPER_BUILD_TYPE}}")
    gobot_control_check_flag_string("CMAKE_SHARED_LINKER_FLAGS_${GOBOT_UPPER_BUILD_TYPE}"
                                    "${CMAKE_SHARED_LINKER_FLAGS_${GOBOT_UPPER_BUILD_TYPE}}")
endif()
foreach(GOBOT_ENV_FLAG_VAR IN ITEMS CXXFLAGS CFLAGS LDFLAGS)
    gobot_control_check_flag_string("ENV{${GOBOT_ENV_FLAG_VAR}}" "$ENV{${GOBOT_ENV_FLAG_VAR}}")
endforeach()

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

# Use regular (non-SYSTEM) `BEFORE` include directory so `-I<repo>/3rdparty/eigen`
# always precedes ambient `-I/usr/include/eigen3` in CXXFLAGS/CMAKE_CXX_FLAGS
# and cannot be shadowed by a same-version system Eigen install.
add_library(gobot_vendored_eigen INTERFACE)
target_include_directories(gobot_vendored_eigen BEFORE INTERFACE "${GOBOT_VENDORED_EIGEN_DIR}")
target_compile_definitions(gobot_vendored_eigen INTERFACE EIGEN_MPL2_ONLY)

# Pinned vendored ProxSuite v0.8.4 headers (BSD-2-Clause, private to gobot_core).
set(GOBOT_VENDORED_PROXSUITE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/proxsuite")
if(NOT EXISTS "${GOBOT_VENDORED_PROXSUITE_DIR}/include/proxsuite/proxqp/dense/dense.hpp")
    message(FATAL_ERROR
        "Missing pinned vendored ProxSuite v0.8.4 headers under '${GOBOT_VENDORED_PROXSUITE_DIR}'.")
endif()
foreach(GOBOT_PROXSUITE_META IN ITEMS
        "${GOBOT_VENDORED_PROXSUITE_DIR}/LICENSE"
        "${GOBOT_VENDORED_PROXSUITE_DIR}/PROVENANCE.md")
    if(NOT EXISTS "${GOBOT_PROXSUITE_META}")
        message(FATAL_ERROR
            "Missing ProxSuite provenance/license file: '${GOBOT_PROXSUITE_META}'.")
    endif()
endforeach()

set(GOBOT_GENERATED_INCLUDE_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated/include")
file(MAKE_DIRECTORY "${GOBOT_GENERATED_INCLUDE_DIR}/proxsuite")
file(WRITE "${GOBOT_GENERATED_INCLUDE_DIR}/proxsuite/config.hpp"
"#ifndef PROXSUITE_CONFIG_HH
#define PROXSUITE_CONFIG_HH
#define PROXSUITE_VERSION \"0.8.4\"
#define PROXSUITE_MAJOR_VERSION 0
#define PROXSUITE_MINOR_VERSION 8
#define PROXSUITE_PATCH_VERSION 4
#define PROXSUITE_VERSION_AT_LEAST(major, minor, patch) \\
  (PROXSUITE_MAJOR_VERSION > (major) || \\
   (PROXSUITE_MAJOR_VERSION == (major) && \\
    (PROXSUITE_MINOR_VERSION > (minor) || \\
     (PROXSUITE_MINOR_VERSION == (minor) && PROXSUITE_PATCH_VERSION >= (patch)))))
#define PROXSUITE_DLLAPI
#define PROXSUITE_LOCAL
#endif
")

add_library(gobot_vendored_proxsuite INTERFACE)
target_include_directories(gobot_vendored_proxsuite
    BEFORE INTERFACE
        "${GOBOT_GENERATED_INCLUDE_DIR}"
        "${GOBOT_VENDORED_PROXSUITE_DIR}/include"
)

# Pinned curated real-time Coal v3.0.4 subset (BSD-3-Clause, zero Boost/Assimp/
# OctoMap/Qhull, compiled privately under `namespace gobot_coal_rt` so static
# `libgobot.a` and dynamic `libgobot.so` never collide with planning `libcoal.so`).
set(GOBOT_VENDORED_COAL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/coal_rt")
if(NOT EXISTS "${GOBOT_VENDORED_COAL_DIR}/include/coal/narrowphase/gjk.h")
    message(FATAL_ERROR
        "Missing pinned curated real-time Coal subset under '${GOBOT_VENDORED_COAL_DIR}'.")
endif()
foreach(GOBOT_COAL_META IN ITEMS
        "${GOBOT_VENDORED_COAL_DIR}/LICENSE"
        "${GOBOT_VENDORED_COAL_DIR}/PROVENANCE.md")
    if(NOT EXISTS "${GOBOT_COAL_META}")
        message(FATAL_ERROR
            "Missing Coal provenance/license file: '${GOBOT_COAL_META}'.")
    endif()
endforeach()

file(MAKE_DIRECTORY "${GOBOT_GENERATED_INCLUDE_DIR}/coal")
file(WRITE "${GOBOT_GENERATED_INCLUDE_DIR}/coal/config.hh"
"#ifndef COAL_CONFIG_HH
#define COAL_CONFIG_HH
#define COAL_VERSION \"3.0.4\"
#define COAL_MAJOR_VERSION 3
#define COAL_MINOR_VERSION 0
#define COAL_PATCH_VERSION 4
#define COAL_VERSION_AT_LEAST(major, minor, patch) \\
  (COAL_MAJOR_VERSION > (major) || \\
   (COAL_MAJOR_VERSION == (major) && \\
    (COAL_MINOR_VERSION > (minor) || \\
     (COAL_MINOR_VERSION == (minor) && COAL_PATCH_VERSION >= (patch)))))
/* All export macros intentionally empty so private Coal objects strictly obey
 * `-fvisibility=hidden` and never export symbols out of libgobot.so. */
#define COAL_DLLIMPORT
#define COAL_DLLEXPORT
#define COAL_DLLLOCAL
#define COAL_DLLAPI
#define COAL_LOCAL
#define COAL_UNUSED_VARIABLE(var) (void)(var)
#endif
")
file(WRITE "${GOBOT_GENERATED_INCLUDE_DIR}/coal/deprecated.hh"
"#ifndef COAL_DEPRECATED_HH
#define COAL_DEPRECATED_HH
#define COAL_DEPRECATED
#define COAL_DEPRECATED_MESSAGE(msg)
#endif
")
file(WRITE "${GOBOT_GENERATED_INCLUDE_DIR}/coal/warning.hh"
"#ifndef COAL_WARNING_HH
#define COAL_WARNING_HH
#define COAL_WARN(msg)
#endif
")

set(GOBOT_VENDORED_COAL_SOURCES
    "${GOBOT_VENDORED_COAL_DIR}/src/narrowphase/gjk.cpp"
    "${GOBOT_VENDORED_COAL_DIR}/src/narrowphase/minkowski_difference.cpp"
    "${GOBOT_VENDORED_COAL_DIR}/src/narrowphase/support_functions.cpp"
    "${GOBOT_VENDORED_COAL_DIR}/src/shape/geometric_shapes.cpp"
    "${GOBOT_VENDORED_COAL_DIR}/src/shape/geometric_shapes_utility.cpp"
    "${GOBOT_VENDORED_COAL_DIR}/src/shape/convex.cpp"
    "${GOBOT_VENDORED_COAL_DIR}/src/distance/box_halfspace.cpp"
    "${GOBOT_VENDORED_COAL_DIR}/src/distance/box_sphere.cpp"
    "${GOBOT_VENDORED_COAL_DIR}/src/distance/capsule_capsule.cpp"
    "${GOBOT_VENDORED_COAL_DIR}/src/distance/capsule_halfspace.cpp"
    "${GOBOT_VENDORED_COAL_DIR}/src/distance/convex_halfspace.cpp"
    "${GOBOT_VENDORED_COAL_DIR}/src/distance/cylinder_halfspace.cpp"
    "${GOBOT_VENDORED_COAL_DIR}/src/distance/ellipsoid_halfspace.cpp"
    "${GOBOT_VENDORED_COAL_DIR}/src/distance/halfspace_halfspace.cpp"
    "${GOBOT_VENDORED_COAL_DIR}/src/distance/sphere_capsule.cpp"
    "${GOBOT_VENDORED_COAL_DIR}/src/distance/sphere_cylinder.cpp"
    "${GOBOT_VENDORED_COAL_DIR}/src/distance/sphere_halfspace.cpp"
    "${GOBOT_VENDORED_COAL_DIR}/src/distance/sphere_sphere.cpp"
    "${GOBOT_VENDORED_COAL_DIR}/src/intersect.cpp"
    "${GOBOT_VENDORED_COAL_DIR}/src/collision_object.cpp"
    "${GOBOT_VENDORED_COAL_DIR}/src/collision_data.cpp"
    "${GOBOT_VENDORED_COAL_DIR}/src/math/transform.cpp"
    "${GOBOT_VENDORED_COAL_DIR}/src/BV/AABB.cpp"
    "${GOBOT_VENDORED_COAL_DIR}/src/BV/OBB.cpp"
    "${GOBOT_VENDORED_COAL_DIR}/src/BV/RSS.cpp"
    "${GOBOT_VENDORED_COAL_DIR}/src/BV/OBBRSS.cpp"
    "${GOBOT_VENDORED_COAL_DIR}/src/BV/kIOS.cpp"
    "${GOBOT_VENDORED_COAL_DIR}/src/BV/kDOP.cpp"
    "${GOBOT_VENDORED_COAL_DIR}/src/BVH/BV_fitter.cpp"
    "${GOBOT_VENDORED_COAL_DIR}/src/BVH/BV_splitter.cpp"
    "${GOBOT_VENDORED_COAL_DIR}/src/BVH/BVH_model.cpp"
    "${GOBOT_VENDORED_COAL_DIR}/src/BVH/BVH_utility.cpp"
)

add_library(gobot_vendored_coal OBJECT ${GOBOT_VENDORED_COAL_SOURCES})
target_compile_features(gobot_vendored_coal PRIVATE cxx_std_20)
set_target_properties(gobot_vendored_coal
    PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        CXX_VISIBILITY_PRESET hidden
        C_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
)
target_include_directories(gobot_vendored_coal
    BEFORE PRIVATE
        "${GOBOT_GENERATED_INCLUDE_DIR}"
        "${GOBOT_VENDORED_COAL_DIR}/include"
        "${GOBOT_VENDORED_EIGEN_DIR}"
)
target_link_libraries(gobot_vendored_coal PRIVATE gobot_vendored_eigen)
# Private namespace isolation (`coal` -> `gobot_coal_rt`): scoped strictly to
# `gobot_vendored_coal` and `collision_coal.cpp`, never exposed to public headers.
target_compile_definitions(gobot_vendored_coal
    PRIVATE
        coal=gobot_coal_rt
)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(gobot_vendored_coal
        PRIVATE
            -ffp-contract=off
            -fno-fast-math
            -fno-unsafe-math-optimizations
            -fexceptions
            -w
    )
elseif(MSVC)
    target_compile_options(gobot_vendored_coal
        PRIVATE
            /fp:precise
            /EHsc
            /w
    )
endif()
if(GOB_CONTROL_ALLOC_CHECK)
    target_compile_definitions(gobot_vendored_coal
        PRIVATE
            GOBOT_CONTROL_ALLOC_CHECK=1
            EIGEN_NO_MALLOC
    )
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
        target_compile_options(gobot_vendored_coal
            PRIVATE
                -UNDEBUG
                -include
                "${CMAKE_CURRENT_SOURCE_DIR}/src/gobot/control/alloc_check.hpp"
        )
    elseif(MSVC)
        target_compile_options(gobot_vendored_coal
            PRIVATE
                /UNDEBUG
                /FI"${CMAKE_CURRENT_SOURCE_DIR}/src/gobot/control/alloc_check.hpp"
        )
    endif()
endif()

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
set(GOBOT_CORE_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/src/gobot/control/alloc_check.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/gobot/control/collision_coal.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/gobot/control/control_sdk.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/gobot/control/qp_certifier.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/gobot/control/qp_proxqp.cpp"
)
add_library(gobot_core OBJECT ${GOBOT_CORE_SOURCES})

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
    BEFORE PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${GOBOT_VENDORED_EIGEN_DIR}"
        "${GOBOT_GENERATED_INCLUDE_DIR}"
        "${GOBOT_VENDORED_PROXSUITE_DIR}/include"
        "${GOBOT_VENDORED_COAL_DIR}/include"
)

target_link_libraries(gobot_core
    PRIVATE
        gobot_vendored_eigen
        gobot_vendored_proxsuite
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

if(GOB_CONTROL_ALLOC_CHECK)
    target_compile_definitions(gobot_core
        PRIVATE
            GOBOT_CONTROL_ALLOC_CHECK=1
            EIGEN_NO_MALLOC
    )
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
        target_compile_options(gobot_core PRIVATE -UNDEBUG)
    elseif(MSVC)
        target_compile_options(gobot_core PRIVATE /UNDEBUG)
    endif()
endif()

if(GOB_CONTROL_DISABLE_SIMD)
    target_compile_definitions(gobot_core PRIVATE GOBOT_CONTROL_DISABLE_SIMD=1)
endif()

if(GOBOT_CONTROL_IS_SHARED)
    target_compile_definitions(gobot_core
        PRIVATE
            GOBOT_CONTROL_SHARED=1
            GOBOT_CONTROL_BUILDING=1
    )
endif()

# Precision IEEE-754 f64 discipline (ADR 0062 §3):
# - Forbid implicit FMA contraction (-ffp-contract=off) and fast-math reassociation.
# - Preserve explicit std::fma() calls inside precision numerical algorithms.
# - Keep control_sdk.cpp and qp_certifier.cpp strictly `-fno-exceptions`; enable
#   exceptions ONLY on `qp_proxqp.cpp` (ProxSuite v0.8.4 internal constructors)
#   and on `alloc_check.cpp` when `GOB_CONTROL_ALLOC_CHECK=ON` (`std::bad_alloc`),
#   with `try/catch(...)` barriers at every `extern "C"` boundary so zero
#   exceptions ever cross the C ABI.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(gobot_core
        PRIVATE
            -ffp-contract=off
            -fno-fast-math
            -fno-unsafe-math-optimizations
            -Wall
            -Wextra
            -Wpedantic
    )
    set_source_files_properties(
        "${CMAKE_CURRENT_SOURCE_DIR}/src/gobot/control/control_sdk.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/gobot/control/qp_certifier.cpp"
        PROPERTIES COMPILE_OPTIONS "-fno-exceptions"
    )
    set_source_files_properties(
        "${CMAKE_CURRENT_SOURCE_DIR}/src/gobot/control/qp_proxqp.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/gobot/control/collision_coal.cpp"
        PROPERTIES COMPILE_OPTIONS "-fexceptions;-Wno-maybe-uninitialized"
    )
    if(GOB_CONTROL_ALLOC_CHECK)
        set_source_files_properties(
            "${CMAKE_CURRENT_SOURCE_DIR}/src/gobot/control/alloc_check.cpp"
            PROPERTIES COMPILE_OPTIONS "-fexceptions"
        )
    else()
        set_source_files_properties(
            "${CMAKE_CURRENT_SOURCE_DIR}/src/gobot/control/alloc_check.cpp"
            PROPERTIES COMPILE_OPTIONS "-fno-exceptions"
        )
    endif()
elseif(MSVC)
    target_compile_options(gobot_core
        PRIVATE
            /fp:precise
            /EHsc
            /W4
    )
endif()

# Unified installable library output (`libgobot.a` / `libgobot.so` / `libgobot.dylib`).
add_library(gobot ${GOBOT_CONTROL_LIB_TYPE}
    $<TARGET_OBJECTS:gobot_core>
    $<TARGET_OBJECTS:gobot_vendored_coal>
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

# Propagate C++20 requirement to C++ consumers while leaving pure-C11 targets unaffected.
target_compile_features(gobot
    INTERFACE
        cxx_std_20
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
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
        # Belt-and-suspenders: never pull in crtfastmath.o when linking libgobot.
        target_link_options(gobot PRIVATE -fno-fast-math)
    endif()
    if(APPLE)
        set_target_properties(gobot
            PROPERTIES
                MACOSX_RPATH ON
                INSTALL_NAME_DIR "@rpath"
        )
        target_link_options(gobot PRIVATE -Wl,-exported_symbol,_gobot_*)
    elseif(UNIX)
        set_target_properties(gobot
            PROPERTIES
                INSTALL_RPATH "$ORIGIN"
                LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/gobot_control.version"
        )
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            target_link_options(gobot
                PRIVATE
                    -Wl,--no-undefined
                    "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/cmake/gobot_control.version"
            )
        endif()
    endif()
else()
    if(APPLE)
        target_link_libraries(gobot PRIVATE c++)
    elseif(UNIX)
        target_link_libraries(gobot PRIVATE stdc++ m)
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

install(FILES
    "${GOBOT_VENDORED_PROXSUITE_DIR}/LICENSE"
    "${GOBOT_VENDORED_PROXSUITE_DIR}/PROVENANCE.md"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/gobot/proxsuite"
)

install(FILES
    "${GOBOT_VENDORED_COAL_DIR}/LICENSE"
    "${GOBOT_VENDORED_COAL_DIR}/PROVENANCE.md"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/gobot/coal"
)

message(STATUS
    "Configured Gobot standalone control SDK (${GOBOT_CONTROL_LIB_TYPE}, pinned Eigen 3.4.0 + ProxSuite 0.8.4 + Coal-RT 3.0.4 [gobot_coal_rt], f64 + -ffp-contract=off, ALLOC_CHECK=${GOB_CONTROL_ALLOC_CHECK})")

if(GOB_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests/control)
endif()
