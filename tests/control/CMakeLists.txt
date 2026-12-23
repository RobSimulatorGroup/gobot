# Standalone unit tests for `GOB_BUILD_PROFILE=control` (zero external submodules required).

find_package(Threads REQUIRED)

add_executable(test_control_c_abi
    test_control_c_abi.c
)
set_target_properties(test_control_c_abi
    PROPERTIES
        C_STANDARD 11
        C_STANDARD_REQUIRED ON
        C_EXTENSIONS OFF
)
target_link_libraries(test_control_c_abi PRIVATE Gobot::gobot)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_control_c_abi PRIVATE m)
endif()
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(test_control_c_abi PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME ControlSdk.CAbi COMMAND test_control_c_abi)

add_executable(test_control_sdk_cpp
    test_control_sdk_cpp.cpp
)
# Intentionally omit CXX_STANDARD here so we verify Gobot::gobot propagates cxx_std_20.
target_link_libraries(test_control_sdk_cpp PRIVATE Gobot::gobot Threads::Threads)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_control_sdk_cpp PRIVATE m)
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(test_control_sdk_cpp PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME ControlSdk.CppFacade COMMAND test_control_sdk_cpp)

# Also verify internal `gobot_core` objects can be unit-tested directly without
# linking the full Engine.
add_executable(test_control_core_objects
    test_control_sdk_cpp.cpp
    $<TARGET_OBJECTS:gobot_core>
    $<TARGET_OBJECTS:gobot_vendored_coal>
)
set_target_properties(test_control_core_objects
    PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
)
target_include_directories(test_control_core_objects
    PRIVATE
        "${PROJECT_SOURCE_DIR}/include"
)
target_link_libraries(test_control_core_objects PRIVATE Threads::Threads)
if(GOBOT_CONTROL_IS_SHARED)
    target_compile_definitions(test_control_core_objects PRIVATE GOBOT_CONTROL_SHARED=1)
endif()
if(UNIX AND NOT APPLE)
    target_link_libraries(test_control_core_objects PRIVATE m)
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(test_control_core_objects PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME ControlSdk.CoreObjectsDirect COMMAND test_control_core_objects)

# Zero-allocation + EIGEN_NO_MALLOC test compiled directly against control_sdk.cpp
# with -UNDEBUG so Eigen's compile-time EIGEN_NO_MALLOC assertion stays active even
# under Release builds.
add_executable(test_control_zero_alloc
    test_control_zero_alloc.cpp
    "${PROJECT_SOURCE_DIR}/src/gobot/control/control_sdk.cpp"
)
target_compile_features(test_control_zero_alloc PRIVATE cxx_std_20)
set_target_properties(test_control_zero_alloc
    PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
)
target_include_directories(test_control_zero_alloc
    BEFORE PRIVATE
        "${PROJECT_SOURCE_DIR}/include"
        "${GOBOT_VENDORED_EIGEN_DIR}"
)
target_link_libraries(test_control_zero_alloc PRIVATE gobot_vendored_eigen)
target_compile_definitions(test_control_zero_alloc
    PRIVATE
        EIGEN_NO_MALLOC
        GOBOT_CONTROL_PROFILE_CONTROL=1
        GOBOT_CONTROL_VERSION_MAJOR=${PROJECT_VERSION_MAJOR}
        GOBOT_CONTROL_VERSION_MINOR=${PROJECT_VERSION_MINOR}
        GOBOT_CONTROL_VERSION_PATCH=${PROJECT_VERSION_PATCH}
        GOBOT_CONTROL_VERSION_STRING="${PROJECT_VERSION}"
)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_control_zero_alloc PRIVATE m)
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(test_control_zero_alloc
        PRIVATE
            -UNDEBUG
            -ffp-contract=off
            -fno-fast-math
            -fno-unsafe-math-optimizations
            -fno-exceptions
            -Wall
            -Wextra
            -Wpedantic
    )
endif()
add_test(NAME ControlSdk.ZeroAllocCore COMMAND test_control_zero_alloc)

add_executable(test_control_qp
    test_control_qp.cpp
)
target_link_libraries(test_control_qp PRIVATE Gobot::gobot Threads::Threads)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_control_qp PRIVATE m)
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(test_control_qp PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME ControlSdk.QpAndCertifier COMMAND test_control_qp)

add_executable(test_control_collision
    test_control_collision.cpp
)
target_include_directories(test_control_collision
    PRIVATE
        "${PROJECT_SOURCE_DIR}/src"
)
target_link_libraries(test_control_collision PRIVATE Gobot::gobot Threads::Threads)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_control_collision PRIVATE m)
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(test_control_collision PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME ControlSdk.CollisionCoal COMMAND test_control_collision)

add_executable(test_control_box_determinism
    test_control_box_determinism.cpp
)
target_link_libraries(test_control_box_determinism PRIVATE Gobot::gobot Threads::Threads)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_control_box_determinism PRIVATE m)
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(test_control_box_determinism PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME ControlSdk.BoxDeterminism COMMAND test_control_box_determinism)

# Forced-scalar vs default SSE2 differential parity test: builds a standalone
# scalar copy of `collision_coal.cpp` with `GOBOT_CONTROL_DISABLE_SIMD=1` and
# compares every case bit-for-bit against production `Gobot::gobot`.
add_executable(test_control_collision_simd_default
    test_control_collision_simd_parity.cpp
)
target_link_libraries(test_control_collision_simd_default PRIVATE Gobot::gobot Threads::Threads)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_control_collision_simd_default PRIVATE m)
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(test_control_collision_simd_default PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(test_control_collision_simd_scalar
    test_control_collision_simd_parity.cpp
    "${PROJECT_SOURCE_DIR}/src/gobot/control/alloc_check.cpp"
    "${PROJECT_SOURCE_DIR}/src/gobot/control/collision_coal.cpp"
    "${PROJECT_SOURCE_DIR}/src/gobot/control/control_sdk.cpp"
    $<TARGET_OBJECTS:gobot_vendored_coal>
)
target_compile_features(test_control_collision_simd_scalar PRIVATE cxx_std_20)
set_target_properties(test_control_collision_simd_scalar
    PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
)
target_include_directories(test_control_collision_simd_scalar
    BEFORE PRIVATE
        "${PROJECT_SOURCE_DIR}/include"
        "${GOBOT_VENDORED_EIGEN_DIR}"
        "${GOBOT_GENERATED_INCLUDE_DIR}"
        "${GOBOT_VENDORED_COAL_DIR}/include"
)
target_link_libraries(test_control_collision_simd_scalar
    PRIVATE
        gobot_vendored_eigen
        Threads::Threads
)
target_compile_definitions(test_control_collision_simd_scalar
    PRIVATE
        GOBOT_TEST_SCALAR_BUILD=1
        GOBOT_CONTROL_DISABLE_SIMD=1
        GOBOT_CONTROL_PROFILE_CONTROL=1
        GOBOT_CONTROL_VERSION_MAJOR=${PROJECT_VERSION_MAJOR}
        GOBOT_CONTROL_VERSION_MINOR=${PROJECT_VERSION_MINOR}
        GOBOT_CONTROL_VERSION_PATCH=${PROJECT_VERSION_PATCH}
        GOBOT_CONTROL_VERSION_STRING="${PROJECT_VERSION}"
        GOBOT_CONTROL_VERSION_COMMIT="${GOB_VERSION_COMMIT}"
)
if(GOB_CONTROL_ALLOC_CHECK)
    target_compile_definitions(test_control_collision_simd_scalar
        PRIVATE
            GOBOT_CONTROL_ALLOC_CHECK=1
            EIGEN_NO_MALLOC
    )
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
        target_compile_options(test_control_collision_simd_scalar PRIVATE -UNDEBUG)
    elseif(MSVC)
        target_compile_options(test_control_collision_simd_scalar PRIVATE /UNDEBUG)
    endif()
endif()
if(UNIX AND NOT APPLE)
    target_link_libraries(test_control_collision_simd_scalar PRIVATE m)
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(test_control_collision_simd_scalar
        PRIVATE
            -ffp-contract=off
            -fno-fast-math
            -fno-unsafe-math-optimizations
            -fexceptions
            -Wall
            -Wextra
            -Wpedantic
            -Wno-maybe-uninitialized
    )
endif()
add_test(
    NAME ControlSdk.CollisionSimdScalarParity
    COMMAND test_control_collision_simd_default --compare "$<TARGET_FILE:test_control_collision_simd_scalar>"
)

add_library(gobot_companion_alloc_test_lib STATIC
    companion_alloc_lib.cpp
)
target_compile_features(gobot_companion_alloc_test_lib PRIVATE cxx_std_20)
set_target_properties(gobot_companion_alloc_test_lib
    PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(gobot_companion_alloc_test_lib PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(test_control_alloc_check
    test_control_alloc_check.cpp
)
target_link_libraries(test_control_alloc_check
    PRIVATE
        Gobot::gobot
        gobot_companion_alloc_test_lib
        Threads::Threads
)
if(GOB_CONTROL_ALLOC_CHECK)
    target_include_directories(test_control_alloc_check
        BEFORE PRIVATE
            "${PROJECT_SOURCE_DIR}/src"
            "${GOBOT_VENDORED_EIGEN_DIR}"
    )
    target_link_libraries(test_control_alloc_check PRIVATE gobot_vendored_eigen)
    target_compile_definitions(test_control_alloc_check
        PRIVATE
            GOBOT_CONTROL_ALLOC_CHECK=1
            EIGEN_NO_MALLOC
    )
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
        target_compile_options(test_control_alloc_check PRIVATE -UNDEBUG)
    elseif(MSVC)
        target_compile_options(test_control_alloc_check PRIVATE /UNDEBUG)
    endif()
endif()
if(UNIX AND NOT APPLE)
    target_link_libraries(test_control_alloc_check PRIVATE m)
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(test_control_alloc_check PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME ControlSdk.AllocCheckAndMultiLib COMMAND test_control_alloc_check)

add_executable(test_control_fp_env_bits
    test_control_fp_env_bits.cpp
)
set_target_properties(test_control_fp_env_bits
    PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
)
target_include_directories(test_control_fp_env_bits
    PRIVATE
        "${PROJECT_SOURCE_DIR}/src"
)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(test_control_fp_env_bits PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME ControlSdk.FpEnvBits COMMAND test_control_fp_env_bits)

if(GOBOT_CONTROL_IS_SHARED AND UNIX)
    add_executable(test_control_dlopen_fp_env
        test_control_dlopen_fp_env.c
    )
    set_target_properties(test_control_dlopen_fp_env
        PROPERTIES
            C_STANDARD 11
            C_STANDARD_REQUIRED ON
            C_EXTENSIONS OFF
    )
    target_include_directories(test_control_dlopen_fp_env
        PRIVATE
            "${PROJECT_SOURCE_DIR}/include"
    )
    target_link_libraries(test_control_dlopen_fp_env PRIVATE ${CMAKE_DL_LIBS})
    if(UNIX AND NOT APPLE)
        target_link_libraries(test_control_dlopen_fp_env PRIVATE m)
    endif()
    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
        target_compile_options(test_control_dlopen_fp_env PRIVATE -ffp-contract=off -Wall -Wextra -Wpedantic)
    endif()
    add_test(
        NAME ControlSdk.DlopenPreservesSubnormals
        COMMAND test_control_dlopen_fp_env "$<TARGET_FILE:gobot>"
    )
endif()
