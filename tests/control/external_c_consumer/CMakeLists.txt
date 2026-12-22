cmake_minimum_required(VERSION 3.16)
project(my_c_robot_consumer LANGUAGES C)

find_package(Gobot CONFIG REQUIRED)

add_executable(my_c_robot
    main.c
)
set_target_properties(my_c_robot
    PROPERTIES
        C_STANDARD 11
        C_STANDARD_REQUIRED ON
        C_EXTENSIONS OFF
)
target_link_libraries(my_c_robot PRIVATE Gobot::gobot)
