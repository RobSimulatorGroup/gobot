# Standalone unit tests for `GOB_BUILD_PROFILE=control` (zero external submodules required).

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
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(test_control_c_abi PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME ControlSdk.CAbi COMMAND test_control_c_abi)

add_executable(test_control_sdk_cpp
    test_control_sdk_cpp.cpp
)
# Intentionally omit CXX_STANDARD here so we verify Gobot::gobot propagates cxx_std_20.
target_link_libraries(test_control_sdk_cpp PRIVATE Gobot::gobot)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(test_control_sdk_cpp PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME ControlSdk.CppFacade COMMAND test_control_sdk_cpp)

# Also verify internal `gobot_core` objects can be unit-tested directly without
# linking the full Engine.
add_executable(test_control_core_objects
    test_control_sdk_cpp.cpp
    $<TARGET_OBJECTS:gobot_core>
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
