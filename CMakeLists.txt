cmake_minimum_required (VERSION 3.16)

# GOB_REAL_T_IS_DOUBLE has been removed: Gobot now builds exclusively in
# IEEE-754 double precision (RealType = double). Independently validate both
# normal/effective variable scope and CACHE scope so a parent project setting
# `set(GOB_REAL_T_IS_DOUBLE ON)` cannot shadow a stale `OFF` cache entry.
# Re-invoked immediately after each profile's `project()` so values introduced
# via `CMAKE_TOOLCHAIN_FILE` or project-include hooks cannot bypass the guard.
function(gobot_check_legacy_real_t_precision_guard)
    set(_gobot_legacy_real_t_guard_deprecated FALSE)
    if(DEFINED GOB_REAL_T_IS_DOUBLE)
        string(TOUPPER "${GOB_REAL_T_IS_DOUBLE}" _gobot_real_t_var_upper)
        if(NOT _gobot_real_t_var_upper MATCHES "^(ON|TRUE|YES|Y|1)$")
            message(FATAL_ERROR
                "GOB_REAL_T_IS_DOUBLE has been removed; Gobot now builds exclusively in double precision (RealType = double). "
                "Refusing unsupported value GOB_REAL_T_IS_DOUBLE='${GOB_REAL_T_IS_DOUBLE}'. "
                "Remove GOB_REAL_T_IS_DOUBLE from your CMake arguments/scripts/toolchain and reconfigure in a clean build directory.")
        endif()
        set(_gobot_legacy_real_t_guard_deprecated TRUE)
    endif()
    if(DEFINED CACHE{GOB_REAL_T_IS_DOUBLE})
        string(TOUPPER "$CACHE{GOB_REAL_T_IS_DOUBLE}" _gobot_real_t_cache_upper)
        if(NOT _gobot_real_t_cache_upper MATCHES "^(ON|TRUE|YES|Y|1)$")
            message(FATAL_ERROR
                "GOB_REAL_T_IS_DOUBLE has been removed; Gobot now builds exclusively in double precision (RealType = double). "
                "Detected stale or unsupported cache entry CACHE{GOB_REAL_T_IS_DOUBLE}='$CACHE{GOB_REAL_T_IS_DOUBLE}'. "
                "Clear the old build directory (or remove GOB_REAL_T_IS_DOUBLE from CMakeCache.txt) and reconfigure cleanly.")
        endif()
        set(_gobot_legacy_real_t_guard_deprecated TRUE)
    endif()
    if(_gobot_legacy_real_t_guard_deprecated)
        get_property(_gobot_already_warned GLOBAL PROPERTY _GOBOT_LEGACY_REAL_T_DEPRECATION_EMITTED)
        if(NOT _gobot_already_warned)
            set_property(GLOBAL PROPERTY _GOBOT_LEGACY_REAL_T_DEPRECATION_EMITTED TRUE)
            message(DEPRECATION
                "GOB_REAL_T_IS_DOUBLE is deprecated and no longer required: Gobot now builds exclusively in double precision (RealType = double). "
                "Remove -DGOB_REAL_T_IS_DOUBLE=ON from your build scripts.")
        endif()
    endif()
endfunction()

gobot_check_legacy_real_t_precision_guard()

set(GOB_BUILD_PROFILE "desktop" CACHE STRING
    "Gobot build profile: desktop (full engine/editor/python) or control (standalone f64 robotics control SDK)")
set_property(CACHE GOB_BUILD_PROFILE PROPERTY STRINGS desktop control)
if(NOT GOB_BUILD_PROFILE STREQUAL "desktop" AND NOT GOB_BUILD_PROFILE STREQUAL "control")
    message(FATAL_ERROR
        "Unsupported GOB_BUILD_PROFILE='${GOB_BUILD_PROFILE}'. Expected 'desktop' or 'control'.")
endif()

option(GOB_BUILD_DEPENDENCIES_ONLY
       "configure only the isolated Gobot dependency SDK build"
       OFF)
if(GOB_BUILD_DEPENDENCIES_ONLY)
    if(GOB_BUILD_PROFILE STREQUAL "control")
        message(FATAL_ERROR
            "GOB_BUILD_DEPENDENCIES_ONLY cannot be combined with GOB_BUILD_PROFILE=control.")
    endif()
    if(CMAKE_VERSION VERSION_LESS 3.27)
        message(FATAL_ERROR "The Gobot dependency build requires CMake 3.27 or newer.")
    endif()
    project(gobot_dependencies NONE)
    gobot_check_legacy_real_t_precision_guard()
    include(cmake/GobotDependencies.cmake)
    return()
endif()

if(GOB_BUILD_PROFILE STREQUAL "control")
    project(gobot VERSION 0.1.20 LANGUAGES C CXX)
    gobot_check_legacy_real_t_precision_guard()
    include(cmake/GobotControlProfile.cmake)
    return()
endif()

option(GOB_BUILD_LIBUIPC "build the libuipc CUDA IPC solver module" ON)
set(GOB_LIBUIPC_PREBUILT_ROOT "" CACHE PATH
        "CMake install prefix containing a prebuilt Release libuipc runtime bundle")
if(GOB_LIBUIPC_PREBUILT_ROOT AND NOT GOB_BUILD_LIBUIPC)
    message(FATAL_ERROR
        "GOB_LIBUIPC_PREBUILT_ROOT requires GOB_BUILD_LIBUIPC=ON.")
endif()
if(GOB_BUILD_LIBUIPC)
    if(CMAKE_VERSION VERSION_LESS 3.26)
        message(FATAL_ERROR
            "GOB_BUILD_LIBUIPC requires CMake 3.26 or newer. Use the CMake executable from Gobot's project environment.")
    endif()
    if(NOT GOB_LIBUIPC_PREBUILT_ROOT)
        set(GOBOT_LIBUIPC_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/libuipc")
        if(NOT EXISTS "${GOBOT_LIBUIPC_SOURCE_DIR}/CMakeLists.txt")
            message(FATAL_ERROR
                "The libuipc submodule is missing. Initialize it with: git submodule update --init --recursive 3rdparty/libuipc")
        endif()
        set(GOBOT_LIBUIPC_BINARY_DIR "${CMAKE_BINARY_DIR}/3rdparty/libuipc")
    endif()
endif()

project (gobot VERSION 0.1.20)
gobot_check_legacy_real_t_precision_guard()

set(CMAKE_POLICY_VERSION_MINIMUM 3.5)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(GOBOT_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
set(GOBOT_VERSION "${PROJECT_VERSION}")
set(GOBOT_VERSION_COMMIT "" CACHE STRING "Git commit or build identifier embedded in Gobot version output")

option(GOB_BUILD_TESTS "build tests" OFF)
option(GOB_BUILD_COAL "build the Coal CPU collision backend for motion planning" ON)
option(GOB_BUILD_TOPPRA "build the optional upstream C++ TOPP-RA time-parameterization backend" ON)
option(GOB_BUILD_OPENUSD "build OpenUSD scene importer support" OFF)
option(GOB_BUNDLE_OPENUSD_RUNTIME
       "install the OpenUSD runtime libraries and plugin resources with Gobot"
       ON)
option(GOB_BUILD_ASSIMP "build mesh import support through Assimp" ON)
option(GOB_BUILD_MUJOCO "build MuJoCo CPU physics backend support" ON)
option(GOB_BUILD_EGL "build EGL headless OpenGL rendering support" ON)
option(GOB_BUILD_LUISA_RENDERER "build the optional LuisaCompute CUDA viewport renderer module" OFF)
option(GOB_BUILD_GSPLAT_INFERENCE "build Gaussian Splatting inference support into the Luisa renderer" ON)
option(GOB_FETCH_MUJOCO "download MuJoCo from the official GitHub repository when GOB_BUILD_MUJOCO is ON and no local SDK/package is found" ON)
option(GOB_FORCE_FETCH_MUJOCO "use the pinned fetched MuJoCo even when an SDK/package is discoverable" OFF)
option(GOB_ENABLE_TRACY "enable Tracy profiler instrumentation" OFF)
option(GOB_ENABLE_X86_AVX2 "enable x86-64 AVX2/FMA instructions on gobot_public_abi" ON)
set(GOB_MUJOCO_ROOT "" CACHE PATH "MuJoCo SDK or install prefix. Supports either a CMake package install or an extracted SDK with include/ and lib/.")
set(GOB_OPENUSD_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/build/openusd/install" CACHE PATH
        "OpenUSD install prefix containing pxrConfig.cmake.")
set(GOB_TRACY_ROOT "" CACHE PATH "Tracy install prefix or source checkout used when GOB_ENABLE_TRACY is ON")
set(GOB_LUISA_COMPUTE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/build/luisa_compute/install" CACHE PATH
        "LuisaCompute install prefix used by the optional CUDA renderer module")
set(GOB_LIBUIPC_CUDA_ARCHITECTURES "native" CACHE STRING
        "CUDA architectures used by the optional libuipc solver module")
set(GOB_LIBUIPC_CUDA_DIAGNOSTIC_SUPPRESSIONS "" CACHE STRING
        "Comma-separated NVCC diagnostic IDs suppressed only for the optional libuipc CUDA target")
set(GOB_GSPLAT_INFERENCE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/build/gsplat_inference/install" CACHE PATH
        "Prebuilt gsplat CUDA inference library install prefix")
set(GOB_MUJOCO_GIT_TAG "3.17.0" CACHE STRING "MuJoCo release tag used when GOB_FETCH_MUJOCO is ON")
set(GOB_ASSIMP_IMPORTERS "COLLADA;OBJ;STL;PLY;GLTF" CACHE STRING "Assimp importers enabled for Gobot mesh import")

if(NOT UNIX OR APPLE)
    message(FATAL_ERROR "Only Linux is supported.")
endif()

if(GOB_LIBUIPC_PREBUILT_ROOT)
    if(NOT CMAKE_BUILD_TYPE STREQUAL "Release")
        message(FATAL_ERROR
            "GOB_LIBUIPC_PREBUILT_ROOT requires CMAKE_BUILD_TYPE=Release.")
    endif()
    get_filename_component(GOB_LIBUIPC_PREBUILT_ROOT
        "${GOB_LIBUIPC_PREBUILT_ROOT}" ABSOLUTE
        BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    set(GOB_LIBUIPC_PREBUILT_ROOT "${GOB_LIBUIPC_PREBUILT_ROOT}" CACHE PATH
        "CMake install prefix containing a prebuilt Release libuipc runtime bundle" FORCE)
    include(cmake/GobotLibuipcRuntime.cmake)
    gobot_use_libuipc_prebuilt_bundle("${GOB_LIBUIPC_PREBUILT_ROOT}")
endif()

include(cmake/CPM.cmake)

if(PROJECT_SOURCE_DIR STREQUAL PROJECT_BINARY_DIR)
    message(FATAL_ERROR "In-source builds not allowed. Please make a new directory (called a build directory) and run CMake from there.")
endif()

find_package(Eigen3 REQUIRED)

set(GOBOT_EGL_TARGET "")
if(GOB_BUILD_EGL)
    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
        pkg_check_modules(GOBOT_EGL QUIET IMPORTED_TARGET egl)
    endif()
    if(TARGET PkgConfig::GOBOT_EGL)
        set(GOBOT_EGL_TARGET PkgConfig::GOBOT_EGL)
    else()
        find_path(GOBOT_EGL_INCLUDE_DIR NAMES EGL/egl.h)
        find_library(GOBOT_EGL_LIBRARY NAMES EGL)
        if(GOBOT_EGL_INCLUDE_DIR AND GOBOT_EGL_LIBRARY)
            add_library(gobot_egl_sdk UNKNOWN IMPORTED GLOBAL)
            set_target_properties(gobot_egl_sdk
                PROPERTIES
                    IMPORTED_LOCATION "${GOBOT_EGL_LIBRARY}"
                    INTERFACE_INCLUDE_DIRECTORIES "${GOBOT_EGL_INCLUDE_DIR}"
            )
            set(GOBOT_EGL_TARGET gobot_egl_sdk)
        endif()
    endif()
    if(GOBOT_EGL_TARGET)
        message(STATUS "Gobot EGL headless rendering enabled with target: ${GOBOT_EGL_TARGET}")
    else()
        message(WARNING "GOB_BUILD_EGL is ON, but EGL was not found. Python RGB capture will report unavailable.")
    endif()
endif()

CPMFindPackage(
    NAME nlohmann_json
    VERSION 3.11.3
    GITHUB_REPOSITORY nlohmann/json
    OPTIONS "JSON_BuildTests OFF"
)

# RenderBuffer exposes the backend-neutral Python DLPack protocol even when
# the optional Luisa renderer is disabled. Keep that ABI dependency explicit
# instead of borrowing LuisaCompute's private Python binding header.
CPMAddPackage(
    NAME dlpack
    VERSION 1.0
    GITHUB_REPOSITORY dmlc/dlpack
    GIT_TAG bbd2f4d32427e548797929af08cfe2a9cbb3cf12
    OPTIONS
        "BUILD_DOCS OFF"
        "BUILD_MOCK OFF"
)
if(NOT TARGET dlpack::dlpack)
    message(FATAL_ERROR "The pinned DLPack dependency did not define dlpack::dlpack.")
endif()

if(GOB_BUILD_OPENUSD)
    # Older editable-build caches stored this value as an empty string. Repair
    # that cache entry when OpenUSD is enabled, while preserving any explicit
    # non-empty SDK path supplied by the caller.
    if(NOT GOB_OPENUSD_ROOT)
        set(GOB_OPENUSD_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/build/openusd/install"
            CACHE PATH "OpenUSD install prefix containing pxrConfig.cmake." FORCE)
    endif()
    if(CMAKE_VERSION VERSION_LESS 3.27)
        message(FATAL_ERROR
            "GOB_BUILD_OPENUSD requires CMake 3.27 or newer. "
            "Use the project build environment or set CMAKE_BIN when building the SDK.")
    endif()
    if(GOB_OPENUSD_ROOT)
        # OpenUSD's exported package may delegate oneTBB discovery to CMake.
        # The cached SDK helper installs oneTBB into the same prefix, so prime
        # TBB_DIR before loading pxrConfig.cmake. Clear cached package paths so
        # changing GOB_OPENUSD_ROOT cannot silently retain a previous SDK.
        unset(TBB_DIR CACHE)
        unset(pxr_DIR CACHE)
        find_package(TBB CONFIG QUIET
            PATHS
                "${GOB_OPENUSD_ROOT}"
                "${GOB_OPENUSD_ROOT}/lib/cmake/TBB"
                "${GOB_OPENUSD_ROOT}/lib64/cmake/TBB"
            NO_DEFAULT_PATH)
        find_package(pxr CONFIG QUIET
            PATHS
                "${GOB_OPENUSD_ROOT}"
                "${GOB_OPENUSD_ROOT}/lib/cmake/pxr"
                "${GOB_OPENUSD_ROOT}/lib64/cmake/pxr"
            NO_DEFAULT_PATH)
    endif()
    if(NOT pxr_FOUND)
        find_package(pxr REQUIRED CONFIG)
    endif()

    if(TARGET usd_m)
        set(GOBOT_OPENUSD_TARGETS usd_m)
    else()
        set(GOBOT_OPENUSD_TARGETS usd usdGeom usdShade usdPhysics sdf tf vt gf)
        foreach(GOBOT_OPENUSD_TARGET IN LISTS GOBOT_OPENUSD_TARGETS)
            if(NOT TARGET ${GOBOT_OPENUSD_TARGET})
                message(FATAL_ERROR
                    "OpenUSD package was found, but required target '${GOBOT_OPENUSD_TARGET}' is missing. "
                    "Set GOB_OPENUSD_ROOT to a complete OpenUSD install prefix.")
            endif()
        endforeach()
    endif()

    set(GOBOT_OPENUSD_RUNTIME_ROOT "")
    foreach(GOBOT_OPENUSD_PREFIX IN ITEMS
            "${GOB_OPENUSD_ROOT}"
            "${pxr_DIR}"
            "${pxr_DIR}/../.."
            "${pxr_DIR}/../../..")
        cmake_path(ABSOLUTE_PATH GOBOT_OPENUSD_PREFIX
                   NORMALIZE OUTPUT_VARIABLE GOBOT_OPENUSD_PREFIX_NORMALIZED)
        if(EXISTS "${GOBOT_OPENUSD_PREFIX_NORMALIZED}/lib/usd/plugInfo.json")
            set(GOBOT_OPENUSD_RUNTIME_ROOT "${GOBOT_OPENUSD_PREFIX_NORMALIZED}")
            break()
        elseif(EXISTS "${GOBOT_OPENUSD_PREFIX_NORMALIZED}/lib64/usd/plugInfo.json")
            set(GOBOT_OPENUSD_RUNTIME_ROOT "${GOBOT_OPENUSD_PREFIX_NORMALIZED}")
            break()
        endif()
    endforeach()
    if(GOB_BUNDLE_OPENUSD_RUNTIME AND NOT GOBOT_OPENUSD_RUNTIME_ROOT)
        message(FATAL_ERROR
            "OpenUSD runtime resources could not be found beside pxrConfig.cmake. "
            "Set GOB_OPENUSD_ROOT to the SDK prefix, or explicitly disable "
            "GOB_BUNDLE_OPENUSD_RUNTIME for a system-managed OpenUSD install.")
    endif()
    message(STATUS "Gobot OpenUSD scene import enabled from: ${pxr_DIR}")
endif()

set(GOBOT_TRACY_TARGET "")
if(GOB_ENABLE_TRACY)
    set(GOBOT_TRACY_ROOT_CANDIDATE "${GOB_TRACY_ROOT}")
    if(NOT GOBOT_TRACY_ROOT_CANDIDATE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/tracy/public/TracyClient.cpp")
        set(GOBOT_TRACY_ROOT_CANDIDATE "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/tracy")
    endif()

    find_package(Tracy CONFIG QUIET)

    if(NOT TARGET Tracy::TracyClient AND GOBOT_TRACY_ROOT_CANDIDATE)
        find_package(Tracy CONFIG QUIET
            PATHS
                "${GOBOT_TRACY_ROOT_CANDIDATE}"
                "${GOBOT_TRACY_ROOT_CANDIDATE}/lib/cmake/Tracy"
                "${GOBOT_TRACY_ROOT_CANDIDATE}/lib64/cmake/Tracy"
            NO_DEFAULT_PATH
        )
    endif()

    if(TARGET Tracy::TracyClient)
        set(GOBOT_TRACY_TARGET Tracy::TracyClient)
    elseif(GOBOT_TRACY_ROOT_CANDIDATE AND EXISTS "${GOBOT_TRACY_ROOT_CANDIDATE}/public/TracyClient.cpp")
        add_library(gobot_tracy_client STATIC "${GOBOT_TRACY_ROOT_CANDIDATE}/public/TracyClient.cpp")
        target_include_directories(gobot_tracy_client PUBLIC "${GOBOT_TRACY_ROOT_CANDIDATE}/public")
        target_compile_definitions(gobot_tracy_client PUBLIC TRACY_ENABLE=1)
        set(GOBOT_TRACY_TARGET gobot_tracy_client)
    endif()

    if(GOBOT_TRACY_TARGET)
        message(STATUS "Gobot Tracy profiling enabled with target: ${GOBOT_TRACY_TARGET}")
    else()
        message(FATAL_ERROR
            "GOB_ENABLE_TRACY is ON, but Tracy was not found.\n"
            "Provide a package/prefix with -DGOB_TRACY_ROOT=/path/to/tracy or -DCMAKE_PREFIX_PATH=/path/to/tracy,\n"
            "or initialize the optional 3rdparty/tracy submodule."
        )
    endif()
endif()

find_package(Threads REQUIRED)

set(GOBOT_MUJOCO_TARGET "")
if(GOB_BUILD_MUJOCO)
    if(NOT GOB_FORCE_FETCH_MUJOCO)
        set(GOBOT_MUJOCO_SEARCH_ROOTS "")
        if(GOB_MUJOCO_ROOT)
            # Accept either the MuJoCo package directory itself or its
            # site-packages parent. Prefer the active Python package over a
            # stale compatibility SDK that may also live in site-packages/lib.
            if(EXISTS "${GOB_MUJOCO_ROOT}/mujoco/include/mujoco/mujoco.h")
                list(APPEND GOBOT_MUJOCO_SEARCH_ROOTS "${GOB_MUJOCO_ROOT}/mujoco")
            endif()
            list(APPEND GOBOT_MUJOCO_SEARCH_ROOTS "${GOB_MUJOCO_ROOT}")
        endif()

        # Python MuJoCo wheels contain both the public headers and the shared
        # library. Editable uv/pip builds run CMake in an isolated build
        # environment, so CMAKE_PREFIX_PATH alone cannot see the project's
        # runtime virtual environment.
        set(GOBOT_MUJOCO_VIRTUAL_ENVS "")
        if(DEFINED ENV{VIRTUAL_ENV} AND NOT "$ENV{VIRTUAL_ENV}" STREQUAL "")
            list(APPEND GOBOT_MUJOCO_VIRTUAL_ENVS "$ENV{VIRTUAL_ENV}")
        endif()
        if(DEFINED ENV{UV_PROJECT_ENVIRONMENT} AND NOT "$ENV{UV_PROJECT_ENVIRONMENT}" STREQUAL "")
            list(APPEND GOBOT_MUJOCO_VIRTUAL_ENVS "$ENV{UV_PROJECT_ENVIRONMENT}")
        endif()
        if(DEFINED SKBUILD_STATE AND SKBUILD_STATE STREQUAL "editable")
            list(APPEND GOBOT_MUJOCO_VIRTUAL_ENVS "${CMAKE_CURRENT_SOURCE_DIR}/.venv")
        endif()
        list(REMOVE_DUPLICATES GOBOT_MUJOCO_VIRTUAL_ENVS)

        foreach(GOBOT_MUJOCO_VIRTUAL_ENV IN LISTS GOBOT_MUJOCO_VIRTUAL_ENVS)
            get_filename_component(GOBOT_MUJOCO_VIRTUAL_ENV
                "${GOBOT_MUJOCO_VIRTUAL_ENV}" ABSOLUTE
                BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
            file(GLOB GOBOT_MUJOCO_PYTHON_PACKAGE_ROOTS
                LIST_DIRECTORIES TRUE
                "${GOBOT_MUJOCO_VIRTUAL_ENV}/lib/python*/site-packages/mujoco")
            foreach(GOBOT_MUJOCO_PYTHON_PACKAGE_ROOT IN LISTS GOBOT_MUJOCO_PYTHON_PACKAGE_ROOTS)
                if(EXISTS "${GOBOT_MUJOCO_PYTHON_PACKAGE_ROOT}/include/mujoco/mujoco.h")
                    list(APPEND GOBOT_MUJOCO_SEARCH_ROOTS "${GOBOT_MUJOCO_PYTHON_PACKAGE_ROOT}")
                endif()
            endforeach()
        endforeach()

        # If Python3_EXECUTABLE is configured (e.g. hosted CI with setup-python
        # outside a virtualenv), also probe its installed mujoco wheel so Gobot
        # links against the exact same libmujoco SONAME/ABI as Python's mujoco.
        if(DEFINED Python3_EXECUTABLE AND EXISTS "${Python3_EXECUTABLE}")
            execute_process(
                COMMAND "${Python3_EXECUTABLE}" -c
                    "import importlib.util, os; spec = importlib.util.find_spec('mujoco'); locs = list(spec.submodule_search_locations or ()) if spec else []; print(os.path.realpath(locs[0]) if locs else '')"
                RESULT_VARIABLE GOBOT_MUJOCO_PY_RESULT
                OUTPUT_VARIABLE GOBOT_MUJOCO_PY_DIR
                ERROR_QUIET
                OUTPUT_STRIP_TRAILING_WHITESPACE
            )
            if(GOBOT_MUJOCO_PY_RESULT EQUAL 0 AND GOBOT_MUJOCO_PY_DIR
               AND EXISTS "${GOBOT_MUJOCO_PY_DIR}/include/mujoco/mujoco.h")
                list(APPEND GOBOT_MUJOCO_SEARCH_ROOTS "${GOBOT_MUJOCO_PY_DIR}")
            endif()
        endif()

        # PEP 517 installs build requirements into an isolated site-packages
        # directory and places that directory in CMAKE_PREFIX_PATH. Keep this
        # after virtualenv discovery so editable builds use stable include and
        # library paths once the project environment has been synchronized.
        foreach(GOBOT_MUJOCO_CMAKE_PREFIX IN LISTS CMAKE_PREFIX_PATH)
            if(EXISTS "${GOBOT_MUJOCO_CMAKE_PREFIX}/mujoco/include/mujoco/mujoco.h")
                list(APPEND GOBOT_MUJOCO_SEARCH_ROOTS
                    "${GOBOT_MUJOCO_CMAKE_PREFIX}/mujoco")
            endif()
        endforeach()
        list(REMOVE_DUPLICATES GOBOT_MUJOCO_SEARCH_ROOTS)

        set(GOBOT_MUJOCO_CONFIG_PATHS "")
        foreach(GOBOT_MUJOCO_SEARCH_ROOT IN LISTS GOBOT_MUJOCO_SEARCH_ROOTS)
            list(APPEND GOBOT_MUJOCO_CONFIG_PATHS
                "${GOBOT_MUJOCO_SEARCH_ROOT}"
                "${GOBOT_MUJOCO_SEARCH_ROOT}/lib/cmake/mujoco"
                "${GOBOT_MUJOCO_SEARCH_ROOT}/lib64/cmake/mujoco")
        endforeach()

        if(NOT GOBOT_MUJOCO_TARGET)
            set(GOBOT_MUJOCO_INCLUDE_HINTS "")
            set(GOBOT_MUJOCO_LIBRARY_HINTS "")
            foreach(GOBOT_MUJOCO_SEARCH_ROOT IN LISTS GOBOT_MUJOCO_SEARCH_ROOTS)
                list(APPEND GOBOT_MUJOCO_INCLUDE_HINTS
                    "${GOBOT_MUJOCO_SEARCH_ROOT}/include"
                    "${GOBOT_MUJOCO_SEARCH_ROOT}")
                list(APPEND GOBOT_MUJOCO_LIBRARY_HINTS
                    "${GOBOT_MUJOCO_SEARCH_ROOT}/lib"
                    "${GOBOT_MUJOCO_SEARCH_ROOT}/lib64"
                    "${GOBOT_MUJOCO_SEARCH_ROOT}/bin"
                    "${GOBOT_MUJOCO_SEARCH_ROOT}")
            endforeach()

            # Prefer an exact SDK root over a stale system/CMake package. Clear
            # cached discovery results whenever explicit roots are available.
            if(GOBOT_MUJOCO_SEARCH_ROOTS)
                set(GOBOT_MUJOCO_INCLUDE_DIR "")
                set(GOBOT_MUJOCO_LIBRARY "")
            endif()
            foreach(GOBOT_MUJOCO_INCLUDE_HINT IN LISTS GOBOT_MUJOCO_INCLUDE_HINTS)
                if(EXISTS "${GOBOT_MUJOCO_INCLUDE_HINT}/mujoco/mujoco.h")
                    set(GOBOT_MUJOCO_INCLUDE_DIR "${GOBOT_MUJOCO_INCLUDE_HINT}")
                    break()
                endif()
            endforeach()

            # PyPI's mujoco package intentionally ships only its SONAME file,
            # for example libmujoco.so.3.17.0, without a development symlink.
            foreach(GOBOT_MUJOCO_LIBRARY_HINT IN LISTS GOBOT_MUJOCO_LIBRARY_HINTS)
                set(GOBOT_MUJOCO_VERSIONED_LIBRARY
                    "${GOBOT_MUJOCO_LIBRARY_HINT}/libmujoco.so.${GOB_MUJOCO_GIT_TAG}")
                if(EXISTS "${GOBOT_MUJOCO_VERSIONED_LIBRARY}")
                    set(GOBOT_MUJOCO_LIBRARY "${GOBOT_MUJOCO_VERSIONED_LIBRARY}")
                    break()
                endif()
            endforeach()

            if(NOT GOBOT_MUJOCO_INCLUDE_DIR)
                find_path(GOBOT_MUJOCO_INCLUDE_DIR
                    NAMES mujoco/mujoco.h
                    HINTS ${GOBOT_MUJOCO_INCLUDE_HINTS}
                )
            endif()
            if(NOT GOBOT_MUJOCO_LIBRARY)
                find_library(GOBOT_MUJOCO_LIBRARY
                    NAMES mujoco
                    HINTS ${GOBOT_MUJOCO_LIBRARY_HINTS}
                )
            endif()

            if(GOBOT_MUJOCO_INCLUDE_DIR AND GOBOT_MUJOCO_LIBRARY)
                add_library(gobot_mujoco_sdk SHARED IMPORTED GLOBAL)
                set_target_properties(gobot_mujoco_sdk
                    PROPERTIES
                        IMPORTED_LOCATION "${GOBOT_MUJOCO_LIBRARY}"
                        INTERFACE_INCLUDE_DIRECTORIES "${GOBOT_MUJOCO_INCLUDE_DIR}"
                )
                set(GOBOT_MUJOCO_TARGET gobot_mujoco_sdk)
                message(STATUS "Gobot MuJoCo backend enabled with SDK library: ${GOBOT_MUJOCO_LIBRARY}")
            endif()
        endif()

        if(NOT GOBOT_MUJOCO_TARGET AND GOBOT_MUJOCO_CONFIG_PATHS)
            find_package(mujoco CONFIG QUIET
                PATHS ${GOBOT_MUJOCO_CONFIG_PATHS}
                NO_DEFAULT_PATH
            )
            if(TARGET mujoco::mujoco)
                set(GOBOT_MUJOCO_TARGET mujoco::mujoco)
            elseif(TARGET mujoco)
                set(GOBOT_MUJOCO_TARGET mujoco)
            endif()
        endif()

        if(NOT GOBOT_MUJOCO_TARGET)
            find_package(mujoco CONFIG QUIET)
            if(TARGET mujoco::mujoco)
                set(GOBOT_MUJOCO_TARGET mujoco::mujoco)
            elseif(TARGET mujoco)
                set(GOBOT_MUJOCO_TARGET mujoco)
            endif()
        endif()
    endif()

    if(NOT GOBOT_MUJOCO_TARGET AND (GOB_FETCH_MUJOCO OR GOB_FORCE_FETCH_MUJOCO))
        include(FetchContent)
        # MuJoCo examples build sample apps through GLFW. Keep this disabled for
        # wheel builds so packaged Python distributions do not need extra
        # desktop build tools.
        set(MUJOCO_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
        set(MUJOCO_BUILD_SIMULATE OFF CACHE BOOL "" FORCE)
        set(MUJOCO_BUILD_STUDIO OFF CACHE BOOL "" FORCE)
        set(MUJOCO_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(MUJOCO_TEST_PYTHON_UTIL OFF CACHE BOOL "" FORCE)
        set(MUJOCO_WITH_USD OFF CACHE BOOL "" FORCE)
        set(MUJOCO_USE_FILAMENT OFF CACHE BOOL "" FORCE)
        set(SUPPORTS_GOLD FALSE CACHE BOOL "Disable gold for fetched MuJoCo; it does not support CMake linker dependency files." FORCE)

        FetchContent_Declare(
            mujoco
            GIT_REPOSITORY https://github.com/google-deepmind/mujoco.git
            GIT_TAG "${GOB_MUJOCO_GIT_TAG}"
            GIT_SHALLOW TRUE
        )
        FetchContent_MakeAvailable(mujoco)

        if(TARGET mujoco::mujoco)
            set(GOBOT_MUJOCO_TARGET mujoco::mujoco)
        elseif(TARGET mujoco)
            set(GOBOT_MUJOCO_TARGET mujoco)
        endif()
    endif()

    if(GOBOT_MUJOCO_TARGET)
        # Imported SDKs can have a matching version string but missing batch
        # symbols. Probe headers and linkage before compiling engine targets.
        get_target_property(GOBOT_MUJOCO_IS_IMPORTED ${GOBOT_MUJOCO_TARGET} IMPORTED)
        if(GOBOT_MUJOCO_IS_IMPORTED)
            include(CheckCXXSourceCompiles)
            set(CMAKE_REQUIRED_LIBRARIES ${GOBOT_MUJOCO_TARGET})
            unset(GOBOT_MUJOCO_HAS_BATCH CACHE)
            check_cxx_source_compiles("#include <mujoco/mujoco.h>
#include <mujoco/mjbatch.h>
#if mjVERSION_HEADER < 3017000
#error MuJoCo 3.17 or later required
#endif
int main() { mjBatchConfig c; mjb_defaultConfig(&c);
  auto volatile make = &mjb_makeBatch; auto volatile step = &mjb_step; auto volatile apply = &mjb_apply;
  auto volatile field = &mjb_stateComponent; auto volatile expand = &mjb_expand;
  return !(make && step && apply && field && expand); }" GOBOT_MUJOCO_HAS_BATCH)
            unset(CMAKE_REQUIRED_LIBRARIES)
            if(NOT GOBOT_MUJOCO_HAS_BATCH)
                message(FATAL_ERROR "Gobot requires MuJoCo 3.17+ with the native mjBatch API. Update GOB_MUJOCO_ROOT and rebuild against the matching Python MuJoCo package.")
            endif()
        endif()
        message(STATUS "Gobot MuJoCo backend enabled with target: ${GOBOT_MUJOCO_TARGET}")
    else()
        message(FATAL_ERROR
            "GOB_BUILD_MUJOCO is ON, but MuJoCo was not found.\n"
            "Provide a local SDK/package with -DGOB_MUJOCO_ROOT=/path/to/mujoco or -DCMAKE_PREFIX_PATH=/path/to/mujoco,\n"
            "or allow CMake to fetch the pinned official release with -DGOB_FETCH_MUJOCO=ON."
        )
    endif()
endif()

set(GOBOT_ASSIMP_TARGET "")
if(GOB_BUILD_ASSIMP)
    set(GOBOT_ASSIMP_SUBMODULE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/assimp")
    if(EXISTS "${GOBOT_ASSIMP_SUBMODULE_DIR}/CMakeLists.txt")
        if(CMAKE_VERSION VERSION_LESS 3.22)
            message(WARNING "3rdparty/assimp requires CMake 3.22 or newer; falling back to system assimp package.")
        else()
            set(GOBOT_RESTORE_BUILD_SHARED_LIBS OFF)
            if(DEFINED BUILD_SHARED_LIBS)
                set(GOBOT_RESTORE_BUILD_SHARED_LIBS ON)
                set(GOBOT_PRE_ASSIMP_BUILD_SHARED_LIBS "${BUILD_SHARED_LIBS}")
            endif()
            set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build package with shared libraries." FORCE)
            set(ASSIMP_BUILD_TESTS OFF CACHE BOOL "" FORCE)
            set(ASSIMP_BUILD_ASSIMP_TOOLS OFF CACHE BOOL "" FORCE)
            set(ASSIMP_BUILD_SAMPLES OFF CACHE BOOL "" FORCE)
            set(ASSIMP_BUILD_DOCS OFF CACHE BOOL "" FORCE)
            set(ASSIMP_INSTALL OFF CACHE BOOL "" FORCE)
            set(ASSIMP_WARNINGS_AS_ERRORS OFF CACHE BOOL "" FORCE)
            set(ASSIMP_INJECT_DEBUG_POSTFIX OFF CACHE BOOL "" FORCE)
            set(ASSIMP_IGNORE_GIT_HASH ON CACHE BOOL "" FORCE)
            set(ASSIMP_NO_EXPORT ON CACHE BOOL "" FORCE)
            set(ASSIMP_BUILD_ZLIB ON CACHE BOOL "" FORCE)
            set(ASSIMP_BUILD_MINIZIP ON CACHE BOOL "" FORCE)
            set(UNZIP_FOUND OFF CACHE BOOL "" FORCE)
            set(UNZIP_LIBRARIES "" CACHE STRING "" FORCE)
            set(UNZIP_INCLUDE_DIRS "" CACHE STRING "" FORCE)
            set(ASSIMP_BUILD_ALL_IMPORTERS_BY_DEFAULT OFF CACHE BOOL "" FORCE)
            set(ASSIMP_BUILD_ALL_EXPORTERS_BY_DEFAULT OFF CACHE BOOL "" FORCE)
            foreach(GOBOT_ASSIMP_IMPORTER IN LISTS GOB_ASSIMP_IMPORTERS)
                set("ASSIMP_BUILD_${GOBOT_ASSIMP_IMPORTER}_IMPORTER" ON CACHE BOOL "" FORCE)
            endforeach()

            add_subdirectory("${GOBOT_ASSIMP_SUBMODULE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/3rdparty/assimp" EXCLUDE_FROM_ALL)
            if(GOBOT_RESTORE_BUILD_SHARED_LIBS)
                set(BUILD_SHARED_LIBS "${GOBOT_PRE_ASSIMP_BUILD_SHARED_LIBS}" CACHE BOOL "Build package with shared libraries." FORCE)
            else()
                unset(BUILD_SHARED_LIBS CACHE)
            endif()
            if(TARGET assimp::assimp)
                set(GOBOT_ASSIMP_TARGET assimp::assimp)
            elseif(TARGET assimp)
                set(GOBOT_ASSIMP_TARGET assimp)
            endif()
        endif()
    endif()

    if(NOT GOBOT_ASSIMP_TARGET)
        find_package(assimp QUIET)
        if(TARGET assimp::assimp)
            set(GOBOT_ASSIMP_TARGET assimp::assimp)
        elseif(TARGET assimp)
            set(GOBOT_ASSIMP_TARGET assimp)
        endif()
    endif()

    if(GOBOT_ASSIMP_TARGET)
        message(STATUS "Gobot mesh import enabled with Assimp target: ${GOBOT_ASSIMP_TARGET}")
    else()
        message(WARNING "GOB_BUILD_ASSIMP is ON, but Assimp was not found. Mesh import support will be disabled.")
    endif()
endif()

set(GOBOT_RESTORE_BUILD_SHARED_LIBS OFF)
if(DEFINED BUILD_SHARED_LIBS)
    set(GOBOT_RESTORE_BUILD_SHARED_LIBS ON)
    set(GOBOT_PRE_LOGGING_BUILD_SHARED_LIBS "${BUILD_SHARED_LIBS}")
endif()
set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build package with shared libraries." FORCE)
set(FMT_INSTALL OFF CACHE BOOL "" FORCE)
set(SPDLOG_BUILD_SHARED OFF CACHE BOOL "Build spdlog as a static library." FORCE)
set(SPDLOG_BUILD_PIC ON CACHE BOOL "Build spdlog with position independent code." FORCE)
set(SPDLOG_INSTALL OFF CACHE BOOL "" FORCE)
CPMAddPackage("gh:fmtlib/fmt#10.1.1")

CPMAddPackage(
    NAME spdlog
    GITHUB_REPOSITORY gabime/spdlog
    VERSION 1.13.0
    OPTIONS "SPDLOG_FMT_EXTERNAL ON"
)
if(GOBOT_RESTORE_BUILD_SHARED_LIBS)
    set(BUILD_SHARED_LIBS "${GOBOT_PRE_LOGGING_BUILD_SHARED_LIBS}" CACHE BOOL "Build package with shared libraries." FORCE)
else()
    unset(BUILD_SHARED_LIBS CACHE)
endif()

CPMAddPackage("gh:Neargye/magic_enum@0.9.5")
if(magic_enum_SOURCE_DIR)
    target_include_directories(magic_enum INTERFACE ${magic_enum_SOURCE_DIR}/include)
endif()
CPMAddPackage("gh:jarro2783/cxxopts@3.0.0")

find_package(Python3 QUIET COMPONENTS Interpreter Development.Module Development.Embed)
if(NOT Python3_FOUND)
    find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
endif()
set(GOBOT_PYTHON_LIBRARY "" CACHE FILEPATH
        "Optional default libpython path compiled into gobot_editor; runtime GOBOT_PYTHON_LIBRARY overrides it.")
if(NOT GOBOT_PYTHON_LIBRARY)
    set(GOBOT_INFERRED_PYTHON_LIBRARY "")
    if(TARGET Python3::Python)
        foreach(GOBOT_PYTHON_LOCATION_PROPERTY
                IMPORTED_LOCATION
                IMPORTED_LOCATION_RELEASE
                IMPORTED_LOCATION_RELWITHDEBINFO
                IMPORTED_LOCATION_MINSIZEREL
                IMPORTED_LOCATION_DEBUG)
            if(NOT GOBOT_INFERRED_PYTHON_LIBRARY)
                get_target_property(GOBOT_PYTHON_LOCATION
                        Python3::Python
                        ${GOBOT_PYTHON_LOCATION_PROPERTY})
                if(GOBOT_PYTHON_LOCATION AND EXISTS "${GOBOT_PYTHON_LOCATION}" AND NOT IS_DIRECTORY "${GOBOT_PYTHON_LOCATION}")
                    set(GOBOT_INFERRED_PYTHON_LIBRARY "${GOBOT_PYTHON_LOCATION}")
                endif()
            endif()
        endforeach()
    endif()
    if(NOT GOBOT_INFERRED_PYTHON_LIBRARY AND Python3_LIBRARIES)
        foreach(GOBOT_PYTHON_LOCATION IN LISTS Python3_LIBRARIES)
            if(EXISTS "${GOBOT_PYTHON_LOCATION}" AND NOT IS_DIRECTORY "${GOBOT_PYTHON_LOCATION}")
                set(GOBOT_INFERRED_PYTHON_LIBRARY "${GOBOT_PYTHON_LOCATION}")
                break()
            endif()
        endforeach()
    endif()
    if(NOT GOBOT_INFERRED_PYTHON_LIBRARY AND Python3_LIBRARY_RELEASE)
        if(EXISTS "${Python3_LIBRARY_RELEASE}" AND NOT IS_DIRECTORY "${Python3_LIBRARY_RELEASE}")
            set(GOBOT_INFERRED_PYTHON_LIBRARY "${Python3_LIBRARY_RELEASE}")
        endif()
    endif()
    if(GOBOT_INFERRED_PYTHON_LIBRARY)
        set(GOBOT_PYTHON_LIBRARY "${GOBOT_INFERRED_PYTHON_LIBRARY}" CACHE FILEPATH
                "Optional default libpython path compiled into gobot_editor; runtime GOBOT_PYTHON_LIBRARY overrides it." FORCE)
    endif()
endif()
if(GOBOT_PYTHON_LIBRARY)
    message(STATUS "Gobot editor default Python library: ${GOBOT_PYTHON_LIBRARY}")
    if(IS_DIRECTORY "${GOBOT_PYTHON_LIBRARY}")
        set(GOBOT_PYTHON_LIBRARY_DIR "${GOBOT_PYTHON_LIBRARY}")
    else()
        get_filename_component(GOBOT_PYTHON_LIBRARY_DIR "${GOBOT_PYTHON_LIBRARY}" DIRECTORY)
    endif()
endif()
set(PYBIND11_FINDPYTHON ON)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/pybind11/CMakeLists.txt")
    add_subdirectory(3rdparty/pybind11)
else()
    CPMAddPackage(
        NAME pybind11
        GITHUB_REPOSITORY pybind/pybind11
        VERSION 2.13.6
        OPTIONS "PYBIND11_TEST OFF"
    )
endif()

INCLUDE(GenerateExportHeader)

add_subdirectory(3rdparty)

find_program(GOBOT_XXD_EXECUTABLE NAMES xxd)
if(NOT GOBOT_XXD_EXECUTABLE)
    message(FATAL_ERROR
        "Required tool 'xxd' was not found on PATH (needed to generate editor_icon_svg.hpp). "
        "Install the 'xxd' or 'vim-common' package and reconfigure.")
endif()

set(GOBOT_GENERATED_DIR "${PROJECT_BINARY_DIR}/generated/gobot/generated")
set(GOBOT_EDITOR_ICON_HEADER "${GOBOT_GENERATED_DIR}/editor_icon_svg.hpp")
add_custom_command(
        OUTPUT "${GOBOT_EDITOR_ICON_HEADER}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${GOBOT_GENERATED_DIR}"
        COMMAND "${GOBOT_XXD_EXECUTABLE}" -i
                "icon.svg"
                "${GOBOT_EDITOR_ICON_HEADER}"
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/icon.svg"
        VERBATIM)
add_custom_target(gobot_editor_resources DEPENDS "${GOBOT_EDITOR_ICON_HEADER}")

function(gobot_install_license_files SOURCE_DIR LICENSE_DIR_NAME)
    if(NOT EXISTS "${SOURCE_DIR}")
        return()
    endif()

    set(GOBOT_LICENSE_FILES)
    foreach(GOBOT_LICENSE_FILE
            LICENSE
            LICENSE.MIT
            LICENSE.MPL2
            LICENSE.GPL
            LICENSE.rst
            LICENSE.txt
            LICENSE.md
            COPYING
            COPYING.txt
            COPYING.md
            NOTICE
            NOTICE.txt
            NOTICE.md
            LICENSES_THIRD_PARTY.md)
        if(EXISTS "${SOURCE_DIR}/${GOBOT_LICENSE_FILE}")
            list(APPEND GOBOT_LICENSE_FILES "${SOURCE_DIR}/${GOBOT_LICENSE_FILE}")
        endif()
    endforeach()

    if(ARGC GREATER 2)
        set(GOBOT_LICENSE_COMPONENTS ${ARGN})
    else()
        set(GOBOT_LICENSE_COMPONENTS python)
    endif()
    foreach(GOBOT_LICENSE_COMPONENT IN LISTS GOBOT_LICENSE_COMPONENTS)
        if(GOBOT_LICENSE_FILES)
            install(FILES ${GOBOT_LICENSE_FILES}
                    DESTINATION "gobot/licenses/${LICENSE_DIR_NAME}"
                    COMPONENT "${GOBOT_LICENSE_COMPONENT}")
        endif()
    endforeach()
endfunction()

file(GLOB_RECURSE SOURCE_CORE CONFIGURE_DEPENDS "src/gobot/core/*.cpp")
file(GLOB_RECURSE SOURCE_SCENE CONFIGURE_DEPENDS "src/gobot/scene/*.cpp")
file(GLOB_RECURSE SOURCE_PHYSICS CONFIGURE_DEPENDS "src/gobot/physics/*.cpp")
file(GLOB_RECURSE SOURCE_SIMULATION CONFIGURE_DEPENDS "src/gobot/simulation/*.cpp")
set(SOURCE_PHYSICS_MUJOCO
        "${CMAKE_CURRENT_SOURCE_DIR}/src/gobot/physics/backends/mujoco_bundle_loader.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/gobot/physics/backends/mujoco_physics_world.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/gobot/physics/backends/mujoco_physics_world_state.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/gobot/physics/backends/mujoco_physics_world_robot_batch.cpp")
set(SOURCE_PHYSICS_MUJOCO_COMPILER
        "${CMAKE_CURRENT_SOURCE_DIR}/src/gobot/physics/backends/mujoco_scene_compiler.cpp")
set(SOURCE_PHYSICS_SCENE_COMPILER
        "${CMAKE_CURRENT_SOURCE_DIR}/src/gobot/physics/physics_scene_compiler.cpp")
set(SOURCE_PHYSICS_IPC_COMPILER
        "${CMAKE_CURRENT_SOURCE_DIR}/src/gobot/physics/ipc_scene_compiler.cpp")
set(SOURCE_RESOURCE_MJCF
        "${CMAKE_CURRENT_SOURCE_DIR}/src/gobot/core/io/resource_format_mjcf.cpp")
list(REMOVE_ITEM SOURCE_PHYSICS ${SOURCE_PHYSICS_MUJOCO})
list(REMOVE_ITEM SOURCE_PHYSICS ${SOURCE_PHYSICS_MUJOCO_COMPILER})
list(REMOVE_ITEM SOURCE_PHYSICS ${SOURCE_PHYSICS_SCENE_COMPILER} ${SOURCE_PHYSICS_IPC_COMPILER})
list(REMOVE_ITEM SOURCE_CORE ${SOURCE_RESOURCE_MJCF})
file(GLOB_RECURSE SOURCE_DRIVERS CONFIGURE_DEPENDS "src/gobot/drivers/*.cpp")
file(GLOB_RECURSE SOURCE_OPENGL_DRIVERS CONFIGURE_DEPENDS "src/gobot/drivers/opengl/*.cpp")
list(REMOVE_ITEM SOURCE_OPENGL_DRIVERS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/gobot/drivers/opengl/imgui_renderer.cpp")
foreach(GOBOT_OPENGL_DRIVER_SOURCE IN LISTS SOURCE_OPENGL_DRIVERS)
    list(REMOVE_ITEM SOURCE_DRIVERS "${GOBOT_OPENGL_DRIVER_SOURCE}")
endforeach()
file(GLOB_RECURSE SOURCE_RENDERING CONFIGURE_DEPENDS "src/gobot/rendering/*.cpp")
file(GLOB_RECURSE SOURCE_EDITOR CONFIGURE_DEPENDS "src/gobot/editor/*.cpp")
file(GLOB_RECURSE SOURCE_MAIN CONFIGURE_DEPENDS "src/gobot/main/*.cpp")
set(SOURCE_APP_RUNTIME
        "${CMAKE_CURRENT_SOURCE_DIR}/src/gobot/main/engine_context.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/gobot/main/runtime_scene_owner.cpp")
list(REMOVE_ITEM SOURCE_MAIN ${SOURCE_APP_RUNTIME})
set(SOURCE_PYTHON_RUNTIME
        src/gobot/python/python_app_context.cpp)
set(SOURCE_EDITOR_SCENE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/gobot/scene/imgui_node.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/gobot/scene/imgui_window.cpp")
list(REMOVE_ITEM SOURCE_SCENE ${SOURCE_EDITOR_SCENE})

add_library(gobot_public_abi INTERFACE)
target_compile_features(gobot_public_abi INTERFACE cxx_std_20)
target_link_libraries(gobot_public_abi INTERFACE Eigen3::Eigen)
# Keep the x86-64 AVX2/FMA ABI baseline consistent across libgobot, modules, and
# pre-audited official scene digests (e.g. G1 SuperMimic assets). Set
# -DGOB_ENABLE_X86_AVX2=OFF for generic x86-64 CPUs without AVX2/FMA.
if(GOB_ENABLE_X86_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(gobot_public_abi INTERFACE
            "$<$<COMPILE_LANGUAGE:CXX>:-mbmi2;-mlzcnt;-mpclmul;-mfma;-mf16c;-mavx2>")
    elseif(MSVC)
        target_compile_options(gobot_public_abi INTERFACE
            "$<$<COMPILE_LANGUAGE:CXX>:/arch:AVX2>")
    endif()
endif()

function(gobot_configure_engine_object_target TARGET_NAME)
    target_compile_options(${TARGET_NAME} PRIVATE
            "-fno-gnu-unique"
            "-Wno-volatile"
            "-Wno-deprecated-enum-enum-conversion")
    target_include_directories(${TARGET_NAME}
            PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/include
                ${PROJECT_BINARY_DIR}
                ${PROJECT_BINARY_DIR}/generated)
    target_link_libraries(${TARGET_NAME}
            PRIVATE
                gobot_public_abi
                RTTR::Core
                spdlog::spdlog
                fmt::fmt
                Eigen3::Eigen
                magic_enum::magic_enum
                nlohmann_json::nlohmann_json)
    target_compile_definitions(${TARGET_NAME}
            PRIVATE
                GOBOT_VERSION_MAJOR=${PROJECT_VERSION_MAJOR}
                GOBOT_VERSION_MINOR=${PROJECT_VERSION_MINOR}
                GOBOT_VERSION_PATCH=${PROJECT_VERSION_PATCH}
                GOBOT_VERSION="${PROJECT_VERSION}"
                GOBOT_VERSION_COMMIT="${GOBOT_VERSION_COMMIT}")
endfunction()

add_library(gobot_physics_core OBJECT ${SOURCE_PHYSICS})
gobot_configure_engine_object_target(gobot_physics_core)

add_library(gobot_physics_scene_compile OBJECT ${SOURCE_PHYSICS_SCENE_COMPILER})
gobot_configure_engine_object_target(gobot_physics_scene_compile)

add_library(gobot_physics_ipc_compile OBJECT ${SOURCE_PHYSICS_IPC_COMPILER})
gobot_configure_engine_object_target(gobot_physics_ipc_compile)

add_library(gobot_simulation_core OBJECT ${SOURCE_SIMULATION})
gobot_configure_engine_object_target(gobot_simulation_core)

add_library(gobot_physics_mujoco_cpu OBJECT ${SOURCE_PHYSICS_MUJOCO})
gobot_configure_engine_object_target(gobot_physics_mujoco_cpu)

add_library(gobot_physics_mujoco_compile OBJECT ${SOURCE_PHYSICS_MUJOCO_COMPILER})
gobot_configure_engine_object_target(gobot_physics_mujoco_compile)

add_library(gobot_resource_mjcf OBJECT ${SOURCE_RESOURCE_MJCF})
gobot_configure_engine_object_target(gobot_resource_mjcf)

if(GOB_BUILD_MUJOCO)
    target_compile_definitions(gobot_physics_mujoco_cpu PRIVATE GOBOT_HAS_MUJOCO=1)
    target_compile_definitions(gobot_physics_mujoco_compile PRIVATE GOBOT_HAS_MUJOCO=1)
    target_compile_definitions(gobot_resource_mjcf PRIVATE GOBOT_HAS_MUJOCO=1)
    target_link_libraries(gobot_physics_mujoco_cpu PRIVATE ${GOBOT_MUJOCO_TARGET})
    target_link_libraries(gobot_physics_mujoco_compile PRIVATE ${GOBOT_MUJOCO_TARGET})
    target_link_libraries(gobot_resource_mjcf PRIVATE ${GOBOT_MUJOCO_TARGET})
endif()

# Export evaluated target dependencies for the architecture regression check.
set(GOBOT_PHYSICS_DEPENDENCY_MANIFEST "")
foreach(GOBOT_PHYSICS_TARGET IN ITEMS
        gobot_physics_core gobot_physics_scene_compile gobot_physics_ipc_compile
        gobot_physics_mujoco_compile gobot_physics_mujoco_cpu)
    string(APPEND GOBOT_PHYSICS_DEPENDENCY_MANIFEST
        "${GOBOT_PHYSICS_TARGET}|$<JOIN:$<TARGET_PROPERTY:${GOBOT_PHYSICS_TARGET},SOURCES>,;>|$<JOIN:$<TARGET_PROPERTY:${GOBOT_PHYSICS_TARGET},INCLUDE_DIRECTORIES>,;>|$<JOIN:$<TARGET_PROPERTY:${GOBOT_PHYSICS_TARGET},LINK_LIBRARIES>,;>\n")
endforeach()
file(GENERATE OUTPUT "${PROJECT_BINARY_DIR}/physics_dependencies_$<CONFIG>.txt"
     CONTENT "${GOBOT_PHYSICS_DEPENDENCY_MANIFEST}")

# https://github.com/bincrafters/community/issues/466#issuecomment-426265654
add_library(gobot SHARED
        ${SOURCE_CORE}
        ${SOURCE_RENDERING}
        ${SOURCE_SCENE}
        ${SOURCE_OPENGL_DRIVERS}
        ${SOURCE_APP_RUNTIME}
        ${SOURCE_PYTHON_RUNTIME}
        $<TARGET_OBJECTS:gobot_physics_core>
        $<TARGET_OBJECTS:gobot_physics_scene_compile>
        $<TARGET_OBJECTS:gobot_physics_ipc_compile>
        $<TARGET_OBJECTS:gobot_simulation_core>
        $<TARGET_OBJECTS:gobot_physics_mujoco_cpu>
        $<TARGET_OBJECTS:gobot_physics_mujoco_compile>
        $<TARGET_OBJECTS:gobot_resource_mjcf>)
target_compile_options(gobot PUBLIC "-fno-gnu-unique" "-Wno-volatile" "-Wno-deprecated-enum-enum-conversion")

# https://forum.qt.io/topic/97296/export-qobject-based-class-from-dll/2
GENERATE_EXPORT_HEADER(gobot)

target_include_directories(gobot
    PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${PROJECT_BINARY_DIR}
    ${PROJECT_BINARY_DIR}/generated
)

target_link_libraries(gobot
    PUBLIC
        gobot_public_abi
        RTTR::Core
        stb
        gli
        spdlog::spdlog
        fmt::fmt
        Eigen3::Eigen
        magic_enum::magic_enum
        nlohmann_json::nlohmann_json
        glad
)
target_compile_definitions(gobot PUBLIC
        GOBOT_VERSION_MAJOR=${PROJECT_VERSION_MAJOR}
        GOBOT_VERSION_MINOR=${PROJECT_VERSION_MINOR}
        GOBOT_VERSION_PATCH=${PROJECT_VERSION_PATCH}
        GOBOT_VERSION="${PROJECT_VERSION}"
        GOBOT_VERSION_COMMIT="${GOBOT_VERSION_COMMIT}")

if(GOB_ENABLE_TRACY AND GOBOT_TRACY_TARGET)
    target_compile_definitions(gobot PUBLIC GOBOT_ENABLE_TRACY=1 TRACY_ENABLE=1)
    target_link_libraries(gobot PUBLIC ${GOBOT_TRACY_TARGET})
endif()

if(GOB_BUILD_OPENUSD)
    target_compile_definitions(gobot PRIVATE GOBOT_HAS_OPENUSD=1)
    target_link_libraries(gobot PRIVATE ${GOBOT_OPENUSD_TARGETS})
endif()

if(GOB_BUILD_ASSIMP AND GOBOT_ASSIMP_TARGET)
    target_compile_definitions(gobot PUBLIC GOBOT_HAS_ASSIMP=1)
    target_link_libraries(gobot PUBLIC ${GOBOT_ASSIMP_TARGET})
endif()

if(GOB_BUILD_MUJOCO)
    target_link_libraries(gobot PRIVATE ${GOBOT_MUJOCO_TARGET} Threads::Threads)
endif()

target_link_libraries(gobot PRIVATE ${CMAKE_DL_LIBS})

if(GOB_BUILD_EGL AND GOBOT_EGL_TARGET)
    target_compile_definitions(gobot PUBLIC GOBOT_HAS_EGL=1)
    target_link_libraries(gobot PUBLIC ${GOBOT_EGL_TARGET})
endif()

target_compile_definitions(gobot PUBLIC GOBOT_HAS_PYTHON=1 GOBOT_HAS_PYTHON_EMBED=1)
set(GOBOT_PYTHON_BINDING_SOURCES
        src/gobot/python/python_manual_bindings.cpp
        src/gobot/python/manual_bindings/manual_binding_api.cpp
        src/gobot/python/manual_bindings/manual_binding_simulation_session.cpp
        src/gobot/python/manual_bindings/manual_binding_simulation_worker.cpp
        src/gobot/python/manual_bindings/manual_binding_scene_bundle_runtime.cpp
        src/gobot/python/manual_bindings/manual_binding_app_context.cpp
        src/gobot/python/manual_bindings/manual_binding_app_context_batch.cpp
        src/gobot/python/manual_bindings/manual_binding_external_simulation.cpp
        src/gobot/python/manual_bindings/manual_binding_locomotion_batch.cpp
        src/gobot/python/manual_bindings/manual_binding_common.cpp
        src/gobot/python/manual_bindings/manual_binding_helpers.cpp
        src/gobot/python/manual_bindings/manual_binding_scene_io_helpers.cpp
        src/gobot/python/manual_bindings/manual_binding_value_helpers.cpp
        src/gobot/python/manual_bindings/manual_binding_physics_state_helpers.cpp
        src/gobot/python/manual_bindings/manual_binding_ipc_scene.cpp
        src/gobot/python/manual_bindings/manual_binding_ipc_solver.cpp
        src/gobot/python/manual_bindings/manual_binding_tactile.cpp
        src/gobot/python/manual_bindings/manual_binding_module_functions.cpp
        src/gobot/python/manual_bindings/manual_binding_robot.cpp
        src/gobot/python/manual_bindings/manual_binding_scene_nodes.cpp
        src/gobot/python/manual_bindings/manual_binding_sensors_terrain.cpp
        src/gobot/python/python_reflected_bindings.cpp
        src/gobot/python/python_variant_bridge.cpp)
target_sources(gobot PRIVATE src/gobot/python/python_script_runner.cpp)
if(TARGET pybind11::embed)
    target_link_libraries(gobot PUBLIC pybind11::embed)
else()
    target_link_libraries(gobot PUBLIC pybind11::pybind11)
    if(TARGET Python3::Python)
        target_link_libraries(gobot PUBLIC Python3::Python)
    endif()
endif()

add_library(gobot_python_bindings OBJECT ${GOBOT_PYTHON_BINDING_SOURCES})
target_link_libraries(gobot_python_bindings PRIVATE gobot pybind11::headers dlpack::dlpack)
set_target_properties(gobot_python_bindings
    PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        CXX_VISIBILITY_PRESET "hidden"
        VISIBILITY_INLINES_HIDDEN ON
        INTERPROCEDURAL_OPTIMIZATION OFF
)

set(GOBOT_PYBIND11_MODULE_OPTIONS)
if(SKBUILD AND SKBUILD_STATE STREQUAL "editable")
    # Editable rebuilds favor link speed; release wheels keep pybind11's LTO extras.
    list(APPEND GOBOT_PYBIND11_MODULE_OPTIONS NO_EXTRAS)
endif()
pybind11_add_module(gobot_python MODULE ${GOBOT_PYBIND11_MODULE_OPTIONS}
        src/gobot/python/python_module.cpp
        $<TARGET_OBJECTS:gobot_python_bindings>
)
target_link_libraries(gobot_python PRIVATE gobot dlpack::dlpack)
set_target_properties(gobot_python
    PROPERTIES
        OUTPUT_NAME "_core"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python/gobot"
        INSTALL_RPATH "$ORIGIN"
)
set(GOBOT_INSTALL_RPATH "$ORIGIN")
if(GOB_BUILD_OPENUSD AND GOB_BUNDLE_OPENUSD_RUNTIME)
    list(APPEND GOBOT_INSTALL_RPATH "$ORIGIN/openusd/lib")
endif()
set_target_properties(gobot PROPERTIES INSTALL_RPATH "${GOBOT_INSTALL_RPATH}")
set(GOBOT_PYTHON_PACKAGE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/python/gobot")
set(GOBOT_PYTHON_CLI_PACKAGE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/python/gobot_cli")
add_custom_target(gobot_python_package
        COMMAND ${CMAKE_COMMAND} -E rm -f
                "${CMAKE_BINARY_DIR}/python/gobot/sim.py"
                "${CMAKE_BINARY_DIR}/python/gobot/sim.pyi"
        COMMAND ${CMAKE_COMMAND} -E rm -rf
                "${CMAKE_BINARY_DIR}/python/gobot/sim"
        COMMAND ${CMAKE_COMMAND} -E rm -rf
                "${CMAKE_BINARY_DIR}/python/gobot/rl"
        COMMAND ${CMAKE_COMMAND} -E rm -rf
                "${CMAKE_BINARY_DIR}/python/gobot/ipc"
        COMMAND ${CMAKE_COMMAND} -E copy_directory
                "${GOBOT_PYTHON_PACKAGE_DIR}"
                "${CMAKE_BINARY_DIR}/python/gobot"
        COMMAND ${CMAKE_COMMAND} -E copy_directory
                "${GOBOT_PYTHON_CLI_PACKAGE_DIR}"
                "${CMAKE_BINARY_DIR}/python/gobot_cli"
        COMMENT "Copying Gobot Python package files"
)
add_dependencies(gobot_python gobot_python_package)
if(GOB_BUILD_COAL)
    add_subdirectory(modules/coal)
    add_dependencies(gobot_python _coal_native)
endif()
install(TARGETS gobot_python gobot
        RUNTIME DESTINATION "gobot" COMPONENT python
        LIBRARY DESTINATION "gobot" COMPONENT python)
if(GOB_BUILD_OPENUSD AND GOB_BUNDLE_OPENUSD_RUNTIME)
    if(EXISTS "${GOBOT_OPENUSD_RUNTIME_ROOT}/lib/usd/plugInfo.json")
        set(GOBOT_OPENUSD_RUNTIME_LIBDIR "${GOBOT_OPENUSD_RUNTIME_ROOT}/lib")
    else()
        set(GOBOT_OPENUSD_RUNTIME_LIBDIR "${GOBOT_OPENUSD_RUNTIME_ROOT}/lib64")
    endif()
    file(GLOB GOBOT_OPENUSD_RUNTIME_LIBRARIES
         "${GOBOT_OPENUSD_RUNTIME_LIBDIR}/libusd_*.so*")
    if(NOT GOBOT_OPENUSD_RUNTIME_LIBRARIES)
        message(FATAL_ERROR
            "No shared OpenUSD runtime libraries were found in "
            "${GOBOT_OPENUSD_RUNTIME_LIBDIR}.")
    endif()
    install(FILES ${GOBOT_OPENUSD_RUNTIME_LIBRARIES}
            DESTINATION "gobot/openusd/lib"
            COMPONENT python)
    install(DIRECTORY "${GOBOT_OPENUSD_RUNTIME_LIBDIR}/usd"
            DESTINATION "gobot/openusd/lib"
            COMPONENT python)
    if(EXISTS "${GOBOT_OPENUSD_RUNTIME_ROOT}/plugin")
        install(DIRECTORY "${GOBOT_OPENUSD_RUNTIME_ROOT}/plugin"
                DESTINATION "gobot/openusd"
                COMPONENT python)
    endif()
    if(TARGET TBB::tbb)
        install(FILES "$<TARGET_FILE:TBB::tbb>"
                DESTINATION "gobot/openusd/lib"
                COMPONENT python
                RENAME "$<TARGET_SONAME_FILE_NAME:TBB::tbb>")
    else()
        message(FATAL_ERROR "Bundled OpenUSD requires the imported TBB::tbb target.")
    endif()
    if(NOT EXISTS "${GOBOT_OPENUSD_RUNTIME_ROOT}/share/licenses/OpenUSD/LICENSE.txt" OR
       NOT EXISTS "${GOBOT_OPENUSD_RUNTIME_ROOT}/share/licenses/oneTBB/LICENSE.txt")
        message(FATAL_ERROR
            "Bundling OpenUSD requires OpenUSD and oneTBB license files below "
            "${GOBOT_OPENUSD_RUNTIME_ROOT}/share/licenses. Build the SDK with "
            "cmake --workflow --preset dependencies-openusd, or disable "
            "GOB_BUNDLE_OPENUSD_RUNTIME.")
    endif()
    install(DIRECTORY "${GOBOT_OPENUSD_RUNTIME_ROOT}/share/licenses"
            DESTINATION "gobot/openusd/share"
            COMPONENT python)
endif()
if(NOT SKBUILD)
    # scikit-build-core installs these through wheel.packages. Keeping a second
    # CMake copy makes editable imports resolve to stale wheel staging files.
    install(DIRECTORY "${GOBOT_PYTHON_PACKAGE_DIR}/"
            DESTINATION "gobot" COMPONENT python
            FILES_MATCHING
            PATTERN "__pycache__" EXCLUDE
            PATTERN "*.pyc" EXCLUDE
            PATTERN "*.py"
            PATTERN "*.pyi"
            PATTERN "py.typed"
            PATTERN "LICENSE-*")
    install(DIRECTORY "${GOBOT_PYTHON_CLI_PACKAGE_DIR}/"
            DESTINATION "gobot_cli" COMPONENT python
            FILES_MATCHING
            PATTERN "__pycache__" EXCLUDE
            PATTERN "*.pyc" EXCLUDE
            PATTERN "*.py")
endif()
set(GOBOT_MUJOCO_LICENSE_SOURCE_DIR "")
if(GOB_BUILD_MUJOCO AND GOBOT_MUJOCO_TARGET)
    install(FILES "$<TARGET_FILE:${GOBOT_MUJOCO_TARGET}>" DESTINATION "gobot" COMPONENT python)
    get_target_property(GOBOT_MUJOCO_IMPORTED_LOCATION "${GOBOT_MUJOCO_TARGET}" IMPORTED_LOCATION)
    if(GOBOT_MUJOCO_IMPORTED_LOCATION)
        # The PyPI MuJoCo SDK keeps its licenses in the sibling dist-info
        # directory. Gobot copies that SDK's shared library into its wheel, so
        # retain the matching license payload as well.
        get_filename_component(GOBOT_MUJOCO_PACKAGE_DIR
            "${GOBOT_MUJOCO_IMPORTED_LOCATION}" DIRECTORY)
        get_filename_component(GOBOT_MUJOCO_SITE_PACKAGES_DIR
            "${GOBOT_MUJOCO_PACKAGE_DIR}" DIRECTORY)
        file(GLOB GOBOT_MUJOCO_DIST_LICENSE_DIRS LIST_DIRECTORIES TRUE
            "${GOBOT_MUJOCO_SITE_PACKAGES_DIR}/mujoco-${GOB_MUJOCO_GIT_TAG}.dist-info/licenses")
        foreach(GOBOT_MUJOCO_DIST_LICENSE_DIR IN LISTS GOBOT_MUJOCO_DIST_LICENSE_DIRS)
            if(EXISTS "${GOBOT_MUJOCO_DIST_LICENSE_DIR}/LICENSE")
                set(GOBOT_MUJOCO_LICENSE_SOURCE_DIR
                    "${GOBOT_MUJOCO_DIST_LICENSE_DIR}")
                break()
            endif()
        endforeach()

        execute_process(
                COMMAND "${CMAKE_OBJDUMP}" -p "${GOBOT_MUJOCO_IMPORTED_LOCATION}"
                OUTPUT_VARIABLE GOBOT_MUJOCO_OBJDUMP
                ERROR_QUIET)
        if(GOBOT_MUJOCO_OBJDUMP MATCHES "SONAME[ \t]+([^ \t\r\n]+)")
            set(GOBOT_MUJOCO_SONAME "${CMAKE_MATCH_1}")
            get_filename_component(GOBOT_MUJOCO_LIBRARY_DIR "${GOBOT_MUJOCO_IMPORTED_LOCATION}" DIRECTORY)
            set(GOBOT_MUJOCO_SONAME_PATH "${GOBOT_MUJOCO_LIBRARY_DIR}/${GOBOT_MUJOCO_SONAME}")
            if(EXISTS "${GOBOT_MUJOCO_SONAME_PATH}" AND
               NOT "${GOBOT_MUJOCO_SONAME_PATH}" STREQUAL "${GOBOT_MUJOCO_IMPORTED_LOCATION}")
                install(FILES "${GOBOT_MUJOCO_SONAME_PATH}" DESTINATION "gobot" COMPONENT python)
            endif()
        endif()
    endif()
endif()
gobot_install_license_files("${CMAKE_CURRENT_SOURCE_DIR}" "gobot")
if(GOB_BUILD_COAL)
    gobot_install_license_files("${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/coal" "coal")
endif()
gobot_install_license_files("${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/assimp" "assimp")
gobot_install_license_files("${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/ImGuiColorTextEdit" "ImGuiColorTextEdit")
gobot_install_license_files("${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/imgui" "imgui")
gobot_install_license_files("${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/meshoptimizer" "meshoptimizer")
gobot_install_license_files("${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/pybind11" "pybind11")
gobot_install_license_files("${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/rttr" "rttr")
gobot_install_license_files("${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/stb" "stb")
if(SDL2_SOURCE_DIR)
    gobot_install_license_files("${SDL2_SOURCE_DIR}" "SDL2")
endif()
if(fmt_SOURCE_DIR)
    gobot_install_license_files("${fmt_SOURCE_DIR}" "fmt")
endif()
if(spdlog_SOURCE_DIR)
    gobot_install_license_files("${spdlog_SOURCE_DIR}" "spdlog")
endif()
if(nlohmann_json_SOURCE_DIR)
    gobot_install_license_files("${nlohmann_json_SOURCE_DIR}" "nlohmann_json")
endif()
if(magic_enum_SOURCE_DIR)
    gobot_install_license_files("${magic_enum_SOURCE_DIR}" "magic_enum")
endif()
if(cxxopts_SOURCE_DIR)
    gobot_install_license_files("${cxxopts_SOURCE_DIR}" "cxxopts")
endif()
if(dlpack_SOURCE_DIR)
    gobot_install_license_files("${dlpack_SOURCE_DIR}" "dlpack")
endif()
if(mujoco_SOURCE_DIR)
    set(GOBOT_MUJOCO_LICENSE_SOURCE_DIR "${mujoco_SOURCE_DIR}")
endif()
if(GOBOT_MUJOCO_LICENSE_SOURCE_DIR)
    gobot_install_license_files("${GOBOT_MUJOCO_LICENSE_SOURCE_DIR}" "mujoco")
elseif(SKBUILD AND GOB_BUILD_MUJOCO AND GOBOT_MUJOCO_TARGET)
    message(FATAL_ERROR
        "The MuJoCo runtime is being bundled without its license files. "
        "Install the pinned mujoco==${GOB_MUJOCO_GIT_TAG} build requirement "
        "or provide a complete MuJoCo SDK.")
endif()

set(SHADER_COMPILE_TARGET GobotShaderCompile)
add_subdirectory(shader)
# Why doesn't work for include
add_dependencies(gobot ${SHADER_COMPILE_TARGET})
target_include_directories(gobot
        PUBLIC
        shader/generated
        )



set(GOBOT_PYTHON_EMBED_SOURCE src/gobot/python/python_embed_module.cpp)

file(GLOB_RECURSE SOURCE_PLATFORM CONFIGURE_DEPENDS "src/gobot/platform/linux/*.cpp")
list(REMOVE_ITEM SOURCE_PLATFORM
        "${CMAKE_CURRENT_SOURCE_DIR}/src/gobot/platform/linux/gobot_linux.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/gobot/platform/linux/gobot_editor_launcher.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/gobot/platform/linux/gobot_editor_runtime.cpp"
)

add_library(gobot_editor_runtime SHARED
        ${SOURCE_DRIVERS}
        ${SOURCE_MAIN}
        ${SOURCE_EDITOR}
        ${SOURCE_EDITOR_SCENE}
        ${SOURCE_PLATFORM}
        ${GOBOT_PYTHON_EMBED_SOURCE}
        $<TARGET_OBJECTS:gobot_python_bindings>
        3rdparty/ImGuiColorTextEdit/TextEditor.cpp
        src/gobot/platform/editor_embedded_resources.cpp
        src/gobot/platform/linux/gobot_editor_runtime.cpp
)
add_dependencies(gobot_editor_runtime gobot_editor_resources gobot_python_package)
if(GOB_BUILD_COAL)
    add_dependencies(gobot_editor_runtime _coal_native)
    target_link_libraries(gobot_editor_runtime PUBLIC gobot_planning)
    target_compile_definitions(gobot_editor_runtime PUBLIC GOBOT_HAS_PLANNING=1)
endif()
target_include_directories(gobot_editor_runtime PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/ImGuiColorTextEdit)
target_compile_definitions(gobot_editor_runtime PRIVATE
        GOBOT_ROOT_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(gobot_editor_runtime PRIVATE
        gobot
        pybind11::pybind11
        imgui-gobot
        glad
        SDL2::SDL2
        cxxopts::cxxopts
        dlpack::dlpack)
set_target_properties(gobot_editor_runtime
    PROPERTIES
        OUTPUT_NAME "gobot_editor_runtime"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python/gobot"
        INSTALL_RPATH "$ORIGIN"
)
install(TARGETS gobot_editor_runtime
        LIBRARY DESTINATION "gobot" COMPONENT python)

add_executable(gobot_editor
        src/gobot/platform/linux/gobot_editor_launcher.cpp
)
add_dependencies(gobot_editor gobot_editor_runtime)
target_compile_definitions(gobot_editor PRIVATE
        GOBOT_DEFAULT_PYTHON_LIBRARY="${GOBOT_PYTHON_LIBRARY}"
        GOBOT_DEFAULT_PYTHON_VERSION_MAJOR=${Python3_VERSION_MAJOR}
        GOBOT_DEFAULT_PYTHON_VERSION_MINOR=${Python3_VERSION_MINOR})
target_link_libraries(gobot_editor PRIVATE
        ${CMAKE_DL_LIBS})
set_target_properties(gobot_editor
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python/gobot"
        BUILD_RPATH "${CMAKE_BINARY_DIR}/python/gobot;${CMAKE_BINARY_DIR};${CMAKE_BINARY_DIR}/lib"
        INSTALL_RPATH "$ORIGIN"
)
add_custom_command(TARGET gobot_editor POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E create_symlink
                "python/gobot/$<TARGET_FILE_NAME:gobot_editor>"
                "${CMAKE_BINARY_DIR}/$<TARGET_FILE_NAME:gobot_editor>")

install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/examples/"
        DESTINATION "gobot/examples" COMPONENT python
        PATTERN "__pycache__" EXCLUDE
        PATTERN "*.pyc" EXCLUDE
        PATTERN "logs" EXCLUDE
        PATTERN "gaussian_splatting/assets" EXCLUDE
        PATTERN "g1_track/assets" EXCLUDE
        PATTERN "g1_supermimic/assets" EXCLUDE
        PATTERN "g1_velocity/assets" EXCLUDE
        PATTERN "g1_velocity/policies" EXCLUDE
        PATTERN "cartpole/policies" EXCLUDE
        PATTERN "*.ptx" EXCLUDE
        PATTERN "go1/policies" EXCLUDE)
install(FILES
        "${CMAKE_CURRENT_SOURCE_DIR}/examples/go1/policies/go1_velocity.onnx"
        DESTINATION "gobot/examples/go1/policies" COMPONENT python)
install(FILES
        "${CMAKE_CURRENT_SOURCE_DIR}/examples/g1_velocity/policies/g1_velocity.onnx"
        "${CMAKE_CURRENT_SOURCE_DIR}/examples/g1_velocity/policies/g1_velocity.onnx.manifest.json"
        "${CMAKE_CURRENT_SOURCE_DIR}/examples/g1_velocity/policies/g1_velocity.verification.json"
        DESTINATION "gobot/examples/g1_velocity/policies" COMPONENT python)
install(TARGETS gobot_editor
        RUNTIME DESTINATION "gobot" COMPONENT python)

add_executable(gobot_scene_export
        src/gobot/tools/gobot_scene_export_main.cpp
)
target_link_libraries(gobot_scene_export PRIVATE
        gobot
        cxxopts::cxxopts)
set(GOBOT_SCENE_EXPORT_INSTALL_RPATH "$ORIGIN")
if(GOB_BUILD_OPENUSD AND GOB_BUNDLE_OPENUSD_RUNTIME)
    list(APPEND GOBOT_SCENE_EXPORT_INSTALL_RPATH "$ORIGIN/openusd/lib")
endif()
set_target_properties(gobot_scene_export
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_BINARY_DIR};${CMAKE_BINARY_DIR}/lib;${CMAKE_BINARY_DIR}/python/gobot"
        INSTALL_RPATH "${GOBOT_SCENE_EXPORT_INSTALL_RPATH}"
)
install(TARGETS gobot_scene_export
        RUNTIME DESTINATION "gobot" COMPONENT python)

add_executable(gobot_bundle_run
        src/gobot/tools/gobot_bundle_run_main.cpp
)
target_link_libraries(gobot_bundle_run PRIVATE
        gobot
        cxxopts::cxxopts)
set(GOBOT_BUNDLE_RUN_INSTALL_RPATH "$ORIGIN")
if(GOB_BUILD_OPENUSD AND GOB_BUNDLE_OPENUSD_RUNTIME)
    list(APPEND GOBOT_BUNDLE_RUN_INSTALL_RPATH "$ORIGIN/openusd/lib")
endif()
set_target_properties(gobot_bundle_run
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_BINARY_DIR};${CMAKE_BINARY_DIR}/lib;${CMAKE_BINARY_DIR}/python/gobot"
        INSTALL_RPATH "${GOBOT_BUNDLE_RUN_INSTALL_RPATH}"
)
install(TARGETS gobot_bundle_run
        RUNTIME DESTINATION "gobot" COMPONENT python)

if(GOB_BUILD_LUISA_RENDERER)
    add_subdirectory(modules/luisa_renderer)
endif()

if(GOB_BUILD_LIBUIPC AND NOT GOB_LIBUIPC_PREBUILT_ROOT)
    # libuipc enables CUDA in its nested build. Resolve nvcc through the Toolkit
    # search first so standard CUDA installs work without modifying PATH.
    find_package(CUDAToolkit REQUIRED)
    if(NOT CMAKE_CUDA_COMPILER AND NOT "$ENV{CUDACXX}")
        set(CMAKE_CUDA_COMPILER "${CUDAToolkit_NVCC_EXECUTABLE}")
    endif()
    include(cmake/GobotLibuipcDependencies.cmake)

    set(UIPC_BUILD_GUI OFF CACHE BOOL "" FORCE)
    set(UIPC_BUILD_PYBIND OFF CACHE BOOL "" FORCE)
    set(UIPC_BUILD_PYTHON_WHEEL OFF CACHE BOOL "" FORCE)
    set(UIPC_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(UIPC_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(UIPC_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
    set(UIPC_DEV_MODE ON CACHE BOOL "" FORCE)
    set(UIPC_WITH_USD_SUPPORT OFF CACHE BOOL "" FORCE)
    set(UIPC_WITH_VDB_SUPPORT OFF CACHE BOOL "" FORCE)
    set(UIPC_WITH_CUDA_BACKEND ON CACHE BOOL "" FORCE)
    set(UIPC_CUDA_ARCHITECTURES "${GOB_LIBUIPC_CUDA_ARCHITECTURES}" CACHE STRING "" FORCE)
    set(UIPC_INSTALL_DIR "gobot/libuipc" CACHE PATH "" FORCE)
    # Editable builds may leave libuipc's cached interpreter pointing at a
    # deleted uv build environment. Reuse Gobot's active Python interpreter.
    set(UIPC_PYTHON_EXECUTABLE_PATH "${Python3_EXECUTABLE}"
        CACHE FILEPATH "Python executable used by embedded libuipc" FORCE)

    # libuipc currently requires CMAKE_TOOLCHAIN_FILE to be non-empty even
    # when every dependency is already available. This inert compatibility
    # file prevents its CMake code from invoking a package manager.
    if(NOT CMAKE_TOOLCHAIN_FILE)
        set(CMAKE_TOOLCHAIN_FILE
            "${CMAKE_CURRENT_SOURCE_DIR}/cmake/GobotLibuipcToolchain.cmake")
    endif()

    # scikit-build exposes its wheel mode to every subdirectory through these
    # variables. libuipc interprets that as a request to build pyuipc, install
    # pybind11-stubgen at configure time, and copy a vcpkg runtime. Gobot embeds
    # only the C++ libraries, so isolate the nested project from that state.
    set(GOBOT_LIBUIPC_SAVED_SKBUILD_DEFINED FALSE)
    set(GOBOT_LIBUIPC_SAVED_SKBUILD_CACHE_DEFINED FALSE)
    if(DEFINED SKBUILD)
        set(GOBOT_LIBUIPC_SAVED_SKBUILD_DEFINED TRUE)
        set(GOBOT_LIBUIPC_SAVED_SKBUILD "${SKBUILD}")
    endif()
    if(DEFINED CACHE{SKBUILD})
        set(GOBOT_LIBUIPC_SAVED_SKBUILD_CACHE_DEFINED TRUE)
        set(GOBOT_LIBUIPC_SAVED_SKBUILD_CACHE "$CACHE{SKBUILD}")
    endif()
    set(GOBOT_LIBUIPC_SAVED_PROJECT_VERSION_DEFINED FALSE)
    set(GOBOT_LIBUIPC_SAVED_PROJECT_VERSION_CACHE_DEFINED FALSE)
    if(DEFINED SKBUILD_PROJECT_VERSION)
        set(GOBOT_LIBUIPC_SAVED_PROJECT_VERSION_DEFINED TRUE)
        set(GOBOT_LIBUIPC_SAVED_PROJECT_VERSION "${SKBUILD_PROJECT_VERSION}")
    endif()
    if(DEFINED CACHE{SKBUILD_PROJECT_VERSION})
        set(GOBOT_LIBUIPC_SAVED_PROJECT_VERSION_CACHE_DEFINED TRUE)
        set(GOBOT_LIBUIPC_SAVED_PROJECT_VERSION_CACHE
            "$CACHE{SKBUILD_PROJECT_VERSION}")
    endif()
    unset(SKBUILD)
    unset(SKBUILD CACHE)
    unset(SKBUILD_PROJECT_VERSION)
    unset(SKBUILD_PROJECT_VERSION CACHE)

    add_subdirectory("${GOBOT_LIBUIPC_SOURCE_DIR}"
                     "${GOBOT_LIBUIPC_BINARY_DIR}"
                     EXCLUDE_FROM_ALL)

    if(GOB_LIBUIPC_CUDA_DIAGNOSTIC_SUPPRESSIONS AND TARGET cuda)
        target_compile_options(cuda PRIVATE
            "$<$<COMPILE_LANGUAGE:CUDA>:--diag-suppress=${GOB_LIBUIPC_CUDA_DIAGNOSTIC_SUPPRESSIONS}>")
    endif()

    if(TARGET pyuipc)
        message(FATAL_ERROR
            "Embedded libuipc unexpectedly enabled pyuipc. Gobot ships only "
            "the C++ IPC runtime and must not run Python package installation "
            "from the nested project.")
    endif()

    if(GOBOT_LIBUIPC_SAVED_SKBUILD_CACHE_DEFINED)
        set(SKBUILD "${GOBOT_LIBUIPC_SAVED_SKBUILD_CACHE}"
            CACHE STRING "scikit-build mode" FORCE)
    endif()
    if(GOBOT_LIBUIPC_SAVED_SKBUILD_DEFINED)
        set(SKBUILD "${GOBOT_LIBUIPC_SAVED_SKBUILD}")
    endif()
    if(GOBOT_LIBUIPC_SAVED_PROJECT_VERSION_CACHE_DEFINED)
        set(SKBUILD_PROJECT_VERSION
            "${GOBOT_LIBUIPC_SAVED_PROJECT_VERSION_CACHE}"
            CACHE STRING "scikit-build project version" FORCE)
    endif()
    if(GOBOT_LIBUIPC_SAVED_PROJECT_VERSION_DEFINED)
        set(SKBUILD_PROJECT_VERSION
            "${GOBOT_LIBUIPC_SAVED_PROJECT_VERSION}")
    endif()

    # vcpkg's flat install prefix used to make these undeclared includes
    # visible to uipc_io. Keep them target-scoped in the Gobot build.
    target_link_libraries(uipc_io PRIVATE igl::igl_core)
    target_include_directories(uipc_io PRIVATE "${TINYGLTF_INCLUDE_DIRS}")
    add_subdirectory(modules/libuipc_solver)
endif()

if (GOB_BUILD_TESTS)
    enable_testing()
    include(GoogleTest)
    add_subdirectory(tests)
endif ()
