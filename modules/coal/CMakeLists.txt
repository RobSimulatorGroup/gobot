# Isolate Coal's upstream build options and dependency targets from the engine.
include(ExternalProject)
set(coal_source "${GOBOT_ROOT_DIR}/3rdparty/coal")
if(NOT EXISTS "${coal_source}/cmake/base.cmake")
    message(FATAL_ERROR "Initialize Coal with git submodule update --init --recursive 3rdparty/coal")
endif()
set(coal_build "${CMAKE_CURRENT_BINARY_DIR}/upstream")
set(coal_lib "${coal_build}/lib/libcoal.so")
ExternalProject_Add(gobot_coal_sdk SOURCE_DIR "${coal_source}" BINARY_DIR "${coal_build}"
    CMAKE_ARGS -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
               -DCMAKE_CXX_STANDARD=17 -DBUILD_TESTING=OFF -DBUILD_PYTHON_INTERFACE=OFF
               -DCOAL_ENABLE_MESH_LOADER=OFF -DCOAL_ENABLE_SERIALIZATION=OFF
               -DCOAL_HAS_QHULL=OFF -DCOAL_TURN_ASSERT_INTO_EXCEPTION=ON
               -DCMAKE_DISABLE_FIND_PACKAGE_octomap=ON -DINSTALL_DOCUMENTATION=OFF
    BUILD_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --target coal
    INSTALL_COMMAND "" BUILD_ALWAYS TRUE BUILD_BYPRODUCTS "${coal_lib}")

if(NOT TARGET TBB::tbb)
    find_package(TBB CONFIG QUIET)
endif()

# Standalone C++ motion planning library (no Python/pybind11 dependency) for C++ engine,
# editor tools, C++ unit tests, and the thin Python binding module.
add_library(gobot_planning SHARED
    planning_lib.cpp
    planning_types.cpp
    planning_shapes.cpp
    planning_esdf.cpp
    planning_qp.cpp
    planning_retime.cpp
    planning_retime_toppra.cpp
    planning_scurve.cpp
    planning_world.cpp
    planning_world_algorithms.cpp
    planning_sqp.cpp
    planning_manifold.cpp
    planning_cartesian.cpp
    planning_planner.cpp
    planning_online.cpp)
add_dependencies(gobot_planning gobot_coal_sdk)
target_include_directories(gobot_planning PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_include_directories(gobot_planning SYSTEM PUBLIC "${coal_source}/include" "${coal_build}/include")
target_link_libraries(gobot_planning PUBLIC gobot_public_abi "${coal_lib}")
if(GOB_BUILD_TOPPRA)
    include(GenerateExportHeader)
    set(toppra_root "${GOBOT_ROOT_DIR}/3rdparty/toppra")
    set(toppra_src "${toppra_root}/src")
    set(toppra_gen "${CMAKE_CURRENT_BINARY_DIR}/toppra_gen")
    add_library(gobot_toppra STATIC
        "${toppra_src}/toppra/algorithm.cpp"
        "${toppra_src}/toppra/algorithm/toppra.cpp"
        "${toppra_src}/toppra/constraint.cpp"
        "${toppra_src}/toppra/constraint/linear_joint_acceleration.cpp"
        "${toppra_src}/toppra/constraint/linear_joint_velocity.cpp"
        "${toppra_src}/toppra/geometric_path.cpp"
        "${toppra_src}/toppra/geometric_path/piecewise_poly_path.cpp"
        "${toppra_src}/toppra/parametrizer.cpp"
        "${toppra_src}/toppra/parametrizer/const_accel.cpp"
        "${toppra_src}/toppra/parametrizer/spline.cpp"
        "${toppra_src}/toppra/solver.cpp"
        "${toppra_src}/toppra/solver/seidel.cpp"
    )
    set_property(TARGET gobot_toppra PROPERTY POSITION_INDEPENDENT_CODE ON)
    file(MAKE_DIRECTORY "${toppra_gen}/toppra")
    generate_export_header(gobot_toppra
        BASE_NAME toppra
        EXPORT_FILE_NAME "${toppra_gen}/toppra/export.hpp"
        STATIC_DEFINE TOPPRA_STATIC_DEFINE
    )
    target_compile_definitions(gobot_toppra PUBLIC TOPPRA_STATIC_DEFINE)
    target_include_directories(gobot_toppra SYSTEM PUBLIC "${toppra_src}" "${toppra_gen}")
    target_link_libraries(gobot_toppra PUBLIC Eigen3::Eigen PRIVATE gobot_public_abi)
    target_link_libraries(gobot_planning PRIVATE gobot_toppra)
    target_compile_definitions(gobot_planning PUBLIC GOBOT_PLANNING_HAS_TOPPRA=1)
    install(FILES "${toppra_root}/LICENSE" DESTINATION gobot/licenses RENAME TOPPRA-LICENSE.txt COMPONENT python)
endif()
if(TARGET TBB::tbb)
    target_link_libraries(gobot_planning PRIVATE TBB::tbb)
    target_compile_definitions(gobot_planning PUBLIC GOBOT_PLANNING_HAS_TBB=1)
endif()
set_target_properties(gobot_planning PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python/gobot"
    BUILD_RPATH "${coal_build}/lib"
    INSTALL_RPATH "$ORIGIN")

# Thin pybind11 wrapper over gobot_planning.
pybind11_add_module(_coal_native MODULE NO_EXTRAS planning_collision.cpp)
target_link_libraries(_coal_native PRIVATE gobot_planning)
set_target_properties(_coal_native PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python/gobot"
    INSTALL_RPATH "$ORIGIN")

install(TARGETS gobot_planning _coal_native LIBRARY DESTINATION gobot COMPONENT python)
install(DIRECTORY "${coal_build}/lib/" DESTINATION gobot COMPONENT python FILES_MATCHING PATTERN "libcoal.so*")
