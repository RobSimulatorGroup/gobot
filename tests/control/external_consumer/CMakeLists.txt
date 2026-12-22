cmake_minimum_required(VERSION 3.16)
project(my_robot_consumer LANGUAGES C CXX)

find_package(Gobot CONFIG REQUIRED)

if(NOT DEFINED GOBOT_BUILD_PROFILE OR NOT GOBOT_BUILD_PROFILE STREQUAL "control")
    message(FATAL_ERROR
        "Expected GOBOT_BUILD_PROFILE=control from GobotConfig.cmake, got '${GOBOT_BUILD_PROFILE}'")
endif()

# Intentionally do NOT set CXX_STANDARD on `my_robot`: this verifies that the
# installed `Gobot::gobot` target propagates its C++20 requirement automatically
# (even when the consumer configures with `-DCMAKE_CXX_STANDARD=14`).
add_executable(my_robot
    main.cpp
    c_abi_check.c
)
set_target_properties(my_robot
    PROPERTIES
        C_STANDARD 11
        C_STANDARD_REQUIRED ON
        C_EXTENSIONS OFF
)
target_link_libraries(my_robot PRIVATE Gobot::gobot)
