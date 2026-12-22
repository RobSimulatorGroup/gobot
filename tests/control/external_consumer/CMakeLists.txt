cmake_minimum_required(VERSION 3.16)
project(my_robot_consumer LANGUAGES C CXX)

find_package(Gobot CONFIG REQUIRED)

if(NOT DEFINED GOBOT_BUILD_PROFILE OR NOT GOBOT_BUILD_PROFILE STREQUAL "control")
    message(FATAL_ERROR
        "Expected GOBOT_BUILD_PROFILE=control from GobotConfig.cmake, got '${GOBOT_BUILD_PROFILE}'")
endif()

add_executable(my_robot
    main.cpp
    c_abi_check.c
)
set_target_properties(my_robot
    PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        C_STANDARD 11
        C_STANDARD_REQUIRED ON
        C_EXTENSIONS OFF
)
target_link_libraries(my_robot PRIVATE Gobot::gobot)
