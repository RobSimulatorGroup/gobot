# Discover serially in CTest: concurrent post-build discovery can overwrite
# the shared GoogleTest JSON output in affected CMake toolchains.
set(CMAKE_GTEST_DISCOVER_TESTS_DISCOVERY_MODE PRE_TEST)

#https://modern-cmake-cn.github.io/Modern-CMake-zh_CN/chapters/testing/googletest.html

add_subdirectory("${PROJECT_SOURCE_DIR}/3rdparty/googletest" "3rdparty/googletest")

mark_as_advanced(
        BUILD_GMOCK BUILD_GTEST BUILD_SHARED_LIBS
        gmock_build_tests gtest_build_samples gtest_build_tests
        gtest_disable_pthreads gtest_force_shared_crt gtest_hide_internal_symbols
)
message(STATUS "gtest configured correctly")

if(GOB_BUILD_MUJOCO)
    find_package(Threads REQUIRED)
    add_executable(test_mujoco_batch physics/test_mujoco_batch.cpp)
    target_link_libraries(test_mujoco_batch PRIVATE gtest_main ${GOBOT_MUJOCO_TARGET} Threads::Threads)
    target_include_directories(test_mujoco_batch PRIVATE "${PROJECT_SOURCE_DIR}/src/gobot/physics/backends")
    target_compile_features(test_mujoco_batch PRIVATE cxx_std_20)
    gtest_discover_tests(test_mujoco_batch)
endif()

if(GOB_BUILD_COAL)
    find_package(Threads REQUIRED)
    add_executable(test_motion_planning_cpp planning/test_motion_planning_cpp.cpp)
    target_link_libraries(test_motion_planning_cpp PRIVATE gtest_main gobot_planning Threads::Threads)
    gtest_discover_tests(test_motion_planning_cpp)

    add_executable(test_planning_thread_pool_fallback
        planning/test_planning_thread_pool_fallback.cpp
        "${PROJECT_SOURCE_DIR}/modules/coal/planning_types.cpp")
    add_dependencies(test_planning_thread_pool_fallback gobot_coal_sdk)
    target_include_directories(test_planning_thread_pool_fallback PRIVATE
        "${PROJECT_SOURCE_DIR}/modules/coal")
    target_include_directories(test_planning_thread_pool_fallback SYSTEM PRIVATE
        "${PROJECT_SOURCE_DIR}/3rdparty/coal/include"
        "${CMAKE_BINARY_DIR}/modules/coal/upstream/include")
    target_link_libraries(test_planning_thread_pool_fallback PRIVATE
        gtest_main
        gobot_public_abi
        "${CMAKE_BINARY_DIR}/modules/coal/upstream/lib/libcoal.so"
        Threads::Threads)
    set_target_properties(test_planning_thread_pool_fallback PROPERTIES
        BUILD_RPATH "${CMAKE_BINARY_DIR}/modules/coal/upstream/lib")
    gtest_discover_tests(test_planning_thread_pool_fallback)
endif()

add_library(gobot_test_support
        support/test_main.cpp
        support/test_render_backend.cpp)
target_compile_options(gobot_test_support PUBLIC "${GOBOT_COMPILE_OPTIONS}")
target_include_directories(gobot_test_support PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/support")
target_link_libraries(gobot_test_support PUBLIC gtest gmock gobot)
if(GOB_BUILD_MUJOCO AND GOBOT_MUJOCO_TARGET)
    target_compile_definitions(gobot_test_support PUBLIC GOBOT_HAS_MUJOCO=1)
endif()

macro(package_add_test TESTNAME FILES)
    add_executable(${TESTNAME} ${FILES} ${ARGN})
    target_compile_options(${TESTNAME} PUBLIC "${GOBOT_COMPILE_OPTIONS}")
    target_link_libraries(${TESTNAME} gtest gmock)
    if (MSVC)
        target_link_libraries(${TESTNAME} -Wl,--whole-archive gobot_test_support)
    else ()
        target_link_libraries(${TESTNAME} -Wl,--no-as-needed gobot_test_support)
    endif ()
    
    # gtest_discover_tests replaces gtest_add_tests,
    # see https://cmake.org/cmake/help/v3.10/module/GoogleTest.html for more options to pass to it
    gtest_discover_tests(${TESTNAME}
            EXTRA_ARGS --gtest_color=yes
            WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
            )
    set_target_properties(${TESTNAME} PROPERTIES FOLDER tests)
endmacro()

package_add_test(test_ref_counted core/test_ref_counted.cpp )
package_add_test(test_registration core/test_registration.cpp )
package_add_test(test_project_setting core/test_project_setting.cpp )
package_add_test(test_resource core/io/test_resource.cpp)
package_add_test(test_image core/io/test_image.cpp)
package_add_test(test_matrix core/math/test_matrix.cpp)
package_add_test(test_geometry core/math/test_geometry.cpp)
package_add_test(test_pcg_random core/math/test_pcg_random.cpp)
package_add_test(test_string_utils core/test_string_utils.cpp)
package_add_test(test_input core/test_input.cpp)
package_add_test(test_event core/test_event.cpp)
package_add_test(test_engine_context main/test_engine_context.cpp)
package_add_test(test_tactile_sensor_processor simulation/test_tactile_sensor_processor.cpp)
package_add_test(test_physics_debug_preview simulation/test_physics_debug_preview.cpp)
package_add_test(test_physics_step_result simulation/test_physics_step_result.cpp)
# The session contract is independently testable without Gobot, SDKs or Python.
add_executable(test_simulation_session simulation/test_simulation_session.cpp
        simulation/test_simulation_data_worker.cpp)
target_compile_features(test_simulation_session PRIVATE cxx_std_20)
target_include_directories(test_simulation_session PRIVATE "${PROJECT_SOURCE_DIR}/include")
target_link_libraries(test_simulation_session PRIVATE gtest_main)
gtest_discover_tests(test_simulation_session)
package_add_test(test_simulation_worker simulation/test_simulation_worker.cpp)
package_add_test(test_object_db core/test_object_db.cpp)
package_add_test(test_variant_serializer core/io/test_variant_serializer.cpp)
package_add_test(test_resource_format_scene core/io/test_resource_format_scene.cpp)
package_add_test(test_resource_format_mesh core/io/test_resource_format_mesh.cpp)
package_add_test(test_resource_format_usd core/io/test_resource_format_usd.cpp)
package_add_test(test_resource_format_mjcf core/io/test_resource_format_mjcf.cpp)
if(GOB_BUILD_MUJOCO AND GOBOT_MUJOCO_TARGET)
    target_link_libraries(test_resource_format_mjcf ${GOBOT_MUJOCO_TARGET})
endif()
package_add_test(test_resource_format_urdf core/io/test_resource_format_urdf.cpp)
package_add_test(test_resource_format_gaussian_splat core/io/test_resource_format_gaussian_splat.cpp)
package_add_test(test_rid core/test_rid.cpp)

package_add_test(test_sdl_window core/window/test_sdl_window.cpp)

package_add_test(test_node_path scene/test_node_path.cpp)
package_add_test(test_box_mesh scene/test_primitive_mesh.cpp)
package_add_test(test_node scene/test_node.cpp)
package_add_test(test_scene_tree scene/test_scene_tree.cpp)
package_add_test(test_node_complex scene/test_node_complex.cpp)
package_add_test(test_node_3d scene/test_node_3d.cpp)
package_add_test(test_camera_3d scene/test_camera_3d.cpp)
package_add_test(test_scene_command scene/test_scene_command.cpp)
package_add_test(test_scene_override_repair scene/test_scene_override_repair.cpp)
package_add_test(test_mesh_instance_3d scene/test_mesh_instance_3d.cpp)
package_add_test(test_collision_shape_3d scene/test_collision_shape_3d.cpp)
package_add_test(test_terrain_3d scene/test_terrain_3d.cpp)
package_add_test(test_node_creation_registry scene/test_node_creation_registry.cpp)
package_add_test(test_robot_nodes scene/test_robot_nodes.cpp)
package_add_test(test_attachment_pad_3d scene/test_attachment_pad_3d.cpp)
package_add_test(test_resource_creation_registry scene/test_resource_creation_registry.cpp)
package_add_test(test_packed_scene scene/test_packed_scene.cpp)
package_add_test(test_render_product rendering/test_render_product.cpp)
package_add_test(test_asset_thumbnail_service rendering/test_asset_thumbnail_service.cpp)
package_add_test(test_camera_observations rendering/test_camera_observations.cpp)
package_add_test(test_render_resource_lifetime rendering/test_render_resource_lifetime.cpp)
package_add_test(test_render_scene_preparation rendering/test_render_scene_preparation.cpp)
if(GOB_BUILD_LUISA_RENDERER)
    add_library(gobot_test_luisa_bad_abi MODULE
            rendering/fake_luisa_renderer_bad_abi.cpp)
    target_compile_options(gobot_test_luisa_bad_abi PUBLIC "${GOBOT_COMPILE_OPTIONS}")
    target_link_libraries(gobot_test_luisa_bad_abi PRIVATE gobot)
    set_target_properties(gobot_test_luisa_bad_abi PROPERTIES
            FOLDER tests
            OUTPUT_NAME "gobot_test_luisa_bad_abi")

    package_add_test(test_luisa_renderer_module rendering/test_luisa_renderer_module.cpp)
    target_compile_definitions(test_luisa_renderer_module PRIVATE
            GOBOT_TEST_LUISA_MODULE_PATH="$<TARGET_FILE:gobot_luisa_renderer>"
            GOBOT_TEST_LUISA_BAD_ABI_MODULE_PATH="$<TARGET_FILE:gobot_test_luisa_bad_abi>"
            GOBOT_TEST_HAS_GSPLAT_INFERENCE=$<BOOL:${GOB_BUILD_GSPLAT_INFERENCE}>)
    target_link_libraries(test_luisa_renderer_module ${CMAKE_DL_LIBS})
    add_dependencies(test_luisa_renderer_module
            gobot_luisa_renderer
            gobot_test_luisa_bad_abi)
endif()
package_add_test(test_edited_scene
        editor/test_edited_scene.cpp
        ${PROJECT_SOURCE_DIR}/src/gobot/editor/edited_scene.cpp)
add_executable(test_editor_dock_layout editor/test_editor_dock_layout.cpp)
target_include_directories(test_editor_dock_layout PRIVATE
        "${PROJECT_SOURCE_DIR}/include"
        "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(test_editor_dock_layout PRIVATE gtest_main imgui)
gtest_discover_tests(test_editor_dock_layout)
add_executable(test_editor_layout_foundation editor/test_editor_layout_foundation.cpp)
target_compile_options(test_editor_layout_foundation PUBLIC "${GOBOT_COMPILE_OPTIONS}")
target_include_directories(test_editor_layout_foundation PRIVATE
        "${PROJECT_SOURCE_DIR}/src"
        ${PROJECT_SOURCE_DIR}/3rdparty/ImGuiColorTextEdit
        ${PROJECT_SOURCE_DIR}/3rdparty/imgui
        ${PROJECT_SOURCE_DIR}/3rdparty/imgui_extension)
target_link_libraries(test_editor_layout_foundation gtest gmock gobot_editor_runtime imgui)
if (MSVC)
    target_link_libraries(test_editor_layout_foundation -Wl,--whole-archive gobot_test_support)
else ()
    target_link_libraries(test_editor_layout_foundation -Wl,--no-as-needed gobot_test_support)
endif ()
add_dependencies(test_editor_layout_foundation gobot_python)
gtest_discover_tests(test_editor_layout_foundation
        EXTRA_ARGS --gtest_color=yes
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
set_target_properties(test_editor_layout_foundation PROPERTIES FOLDER tests)
add_executable(test_editor_workspace_persistence editor/test_editor_workspace_persistence.cpp)
target_compile_options(test_editor_workspace_persistence PUBLIC "${GOBOT_COMPILE_OPTIONS}")
target_include_directories(test_editor_workspace_persistence PRIVATE
        "${PROJECT_SOURCE_DIR}/src"
        ${PROJECT_SOURCE_DIR}/3rdparty/ImGuiColorTextEdit
        ${PROJECT_SOURCE_DIR}/3rdparty/imgui
        ${PROJECT_SOURCE_DIR}/3rdparty/imgui_extension)
target_link_libraries(test_editor_workspace_persistence gtest gmock gobot_editor_runtime imgui)
if (MSVC)
    target_link_libraries(test_editor_workspace_persistence -Wl,--whole-archive gobot_test_support)
else ()
    target_link_libraries(test_editor_workspace_persistence -Wl,--no-as-needed gobot_test_support)
endif ()
add_dependencies(test_editor_workspace_persistence gobot_python)
gtest_discover_tests(test_editor_workspace_persistence
        EXTRA_ARGS --gtest_color=yes
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
set_target_properties(test_editor_workspace_persistence PROPERTIES FOLDER tests)
add_executable(test_editor_s247c_responsive_and_transient editor/test_editor_s247c_responsive_and_transient.cpp)
target_compile_options(test_editor_s247c_responsive_and_transient PUBLIC "${GOBOT_COMPILE_OPTIONS}")
target_include_directories(test_editor_s247c_responsive_and_transient PRIVATE
        "${PROJECT_SOURCE_DIR}/src"
        ${PROJECT_SOURCE_DIR}/3rdparty/ImGuiColorTextEdit
        ${PROJECT_SOURCE_DIR}/3rdparty/imgui
        ${PROJECT_SOURCE_DIR}/3rdparty/imgui_extension)
target_link_libraries(test_editor_s247c_responsive_and_transient gtest gmock gobot_editor_runtime imgui)
if (MSVC)
    target_link_libraries(test_editor_s247c_responsive_and_transient -Wl,--whole-archive gobot_test_support)
else ()
    target_link_libraries(test_editor_s247c_responsive_and_transient -Wl,--no-as-needed gobot_test_support)
endif ()
add_dependencies(test_editor_s247c_responsive_and_transient gobot_python)
gtest_discover_tests(test_editor_s247c_responsive_and_transient
        EXTRA_ARGS --gtest_color=yes
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
set_target_properties(test_editor_s247c_responsive_and_transient PROPERTIES FOLDER tests)
add_executable(test_editor_s247e_ux_polish editor/test_editor_s247e_ux_polish.cpp)
target_compile_options(test_editor_s247e_ux_polish PUBLIC "${GOBOT_COMPILE_OPTIONS}")
target_include_directories(test_editor_s247e_ux_polish PRIVATE
        "${PROJECT_SOURCE_DIR}/src"
        ${PROJECT_SOURCE_DIR}/3rdparty/ImGuiColorTextEdit
        ${PROJECT_SOURCE_DIR}/3rdparty/imgui
        ${PROJECT_SOURCE_DIR}/3rdparty/imgui_extension)
target_link_libraries(test_editor_s247e_ux_polish gtest gmock gobot_editor_runtime imgui)
if (MSVC)
    target_link_libraries(test_editor_s247e_ux_polish -Wl,--whole-archive gobot_test_support)
else ()
    target_link_libraries(test_editor_s247e_ux_polish -Wl,--no-as-needed gobot_test_support)
endif ()
add_dependencies(test_editor_s247e_ux_polish gobot_python)
gtest_discover_tests(test_editor_s247e_ux_polish
        EXTRA_ARGS --gtest_color=yes
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
set_target_properties(test_editor_s247e_ux_polish PROPERTIES FOLDER tests)
add_executable(test_node3d_editor_camera
        editor/test_node3d_editor_camera.cpp)
target_include_directories(test_node3d_editor_camera PRIVATE
        ${CMAKE_SOURCE_DIR}/3rdparty/imgui
        ${CMAKE_SOURCE_DIR}/3rdparty/imgui_extension)
target_compile_options(test_node3d_editor_camera PUBLIC "${GOBOT_COMPILE_OPTIONS}")
target_link_libraries(test_node3d_editor_camera gtest gmock gobot_editor_runtime)
if (MSVC)
    target_link_libraries(test_node3d_editor_camera -Wl,--whole-archive gobot_test_support)
else ()
    target_link_libraries(test_node3d_editor_camera -Wl,--no-as-needed gobot_test_support)
endif ()
gtest_discover_tests(test_node3d_editor_camera
        EXTRA_ARGS --gtest_color=yes
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
set_target_properties(test_node3d_editor_camera PROPERTIES FOLDER tests)
add_executable(test_editor_interactions
        editor/test_editor_interactions.cpp
        editor/test_editor_play_and_proxy.cpp
        editor/test_editor_inspector_containers.cpp
        editor/test_editor_inspector_math_precision.cpp
        editor/test_editor_inspector_multiselect.cpp
        editor/test_editor_override_repair.cpp
        editor/test_editor_robot_scene_authoring.cpp)
target_compile_options(test_editor_interactions PUBLIC "${GOBOT_COMPILE_OPTIONS}")
target_include_directories(test_editor_interactions PRIVATE
        ${PROJECT_SOURCE_DIR}/3rdparty/ImGuiColorTextEdit
        ${PROJECT_SOURCE_DIR}/3rdparty/imgui
        ${PROJECT_SOURCE_DIR}/3rdparty/imgui_extension)
target_link_libraries(test_editor_interactions gtest gmock gobot_editor_runtime imgui)
if (MSVC)
    target_link_libraries(test_editor_interactions -Wl,--whole-archive gobot_test_support)
else ()
    target_link_libraries(test_editor_interactions -Wl,--no-as-needed gobot_test_support)
endif ()
add_dependencies(test_editor_interactions gobot_python)
gtest_discover_tests(test_editor_interactions
        EXTRA_ARGS --gtest_color=yes
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
set_target_properties(test_editor_interactions PROPERTIES FOLDER tests)
add_executable(test_editor_modular_asset_authoring
        editor/test_editor_modular_asset_authoring.cpp)
target_compile_options(test_editor_modular_asset_authoring PUBLIC "${GOBOT_COMPILE_OPTIONS}")
target_include_directories(test_editor_modular_asset_authoring PRIVATE
        ${PROJECT_SOURCE_DIR}/3rdparty/ImGuiColorTextEdit
        ${PROJECT_SOURCE_DIR}/3rdparty/imgui
        ${PROJECT_SOURCE_DIR}/3rdparty/imgui_extension)
target_link_libraries(test_editor_modular_asset_authoring gtest gmock gobot_editor_runtime imgui)
if (MSVC)
    target_link_libraries(test_editor_modular_asset_authoring -Wl,--whole-archive gobot_test_support)
else ()
    target_link_libraries(test_editor_modular_asset_authoring -Wl,--no-as-needed gobot_test_support)
endif ()
gtest_discover_tests(test_editor_modular_asset_authoring
        EXTRA_ARGS --gtest_color=yes
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
set_target_properties(test_editor_modular_asset_authoring PROPERTIES FOLDER tests)
add_executable(test_editor_scene_bundle_workflow
        editor/test_editor_scene_bundle_workflow.cpp)
target_compile_options(test_editor_scene_bundle_workflow PUBLIC "${GOBOT_COMPILE_OPTIONS}")
target_include_directories(test_editor_scene_bundle_workflow PRIVATE
        ${PROJECT_SOURCE_DIR}/3rdparty/ImGuiColorTextEdit
        ${PROJECT_SOURCE_DIR}/3rdparty/imgui
        ${PROJECT_SOURCE_DIR}/3rdparty/imgui_extension)
target_link_libraries(test_editor_scene_bundle_workflow gtest gmock gobot_editor_runtime imgui)
if (MSVC)
    target_link_libraries(test_editor_scene_bundle_workflow -Wl,--whole-archive gobot_test_support)
else ()
    target_link_libraries(test_editor_scene_bundle_workflow -Wl,--no-as-needed gobot_test_support)
endif ()
gtest_discover_tests(test_editor_scene_bundle_workflow
        EXTRA_ARGS --gtest_color=yes
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
set_target_properties(test_editor_scene_bundle_workflow PROPERTIES FOLDER tests)
add_executable(test_editor_asset_browser
        editor/test_editor_asset_browser.cpp)
target_compile_options(test_editor_asset_browser PUBLIC "${GOBOT_COMPILE_OPTIONS}")
target_include_directories(test_editor_asset_browser PRIVATE
        ${PROJECT_SOURCE_DIR}/3rdparty/ImGuiColorTextEdit
        ${PROJECT_SOURCE_DIR}/3rdparty/imgui
        ${PROJECT_SOURCE_DIR}/3rdparty/imgui_extension)
target_link_libraries(test_editor_asset_browser gtest gmock gobot_editor_runtime imgui)
if (MSVC)
    target_link_libraries(test_editor_asset_browser -Wl,--whole-archive gobot_test_support)
else ()
    target_link_libraries(test_editor_asset_browser -Wl,--no-as-needed gobot_test_support)
endif ()
gtest_discover_tests(test_editor_asset_browser
        EXTRA_ARGS --gtest_color=yes
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
set_target_properties(test_editor_asset_browser PROPERTIES FOLDER tests)
add_executable(test_ik_ghost_preview
        editor/test_ik_ghost_preview.cpp)
target_compile_options(test_ik_ghost_preview PUBLIC "${GOBOT_COMPILE_OPTIONS}")
target_compile_definitions(test_ik_ghost_preview PRIVATE
        GOBOT_ROOT_DIR="${PROJECT_SOURCE_DIR}")
target_link_libraries(test_ik_ghost_preview gtest gmock gobot_editor_runtime)
if (MSVC)
    target_link_libraries(test_ik_ghost_preview -Wl,--whole-archive gobot_test_support)
else ()
    target_link_libraries(test_ik_ghost_preview -Wl,--no-as-needed gobot_test_support)
endif ()
gtest_discover_tests(test_ik_ghost_preview
        EXTRA_ARGS --gtest_color=yes
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
set_target_properties(test_ik_ghost_preview PROPERTIES FOLDER tests)
add_executable(test_motion_planning_session
        editor/test_motion_planning_session.cpp)
target_compile_options(test_motion_planning_session PUBLIC "${GOBOT_COMPILE_OPTIONS}")
target_compile_definitions(test_motion_planning_session PRIVATE
        GOBOT_ROOT_DIR="${PROJECT_SOURCE_DIR}")
target_link_libraries(test_motion_planning_session gtest gmock gobot_editor_runtime)
if (MSVC)
    target_link_libraries(test_motion_planning_session -Wl,--whole-archive gobot_test_support)
else ()
    target_link_libraries(test_motion_planning_session -Wl,--no-as-needed gobot_test_support)
endif ()
gtest_discover_tests(test_motion_planning_session
        EXTRA_ARGS --gtest_color=yes
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
set_target_properties(test_motion_planning_session PROPERTIES FOLDER tests)
add_executable(test_trajectory_execution_session
        editor/test_trajectory_execution_session.cpp)
target_compile_options(test_trajectory_execution_session PUBLIC "${GOBOT_COMPILE_OPTIONS}")
target_compile_definitions(test_trajectory_execution_session PRIVATE
        GOBOT_ROOT_DIR="${PROJECT_SOURCE_DIR}")
target_include_directories(test_trajectory_execution_session PRIVATE
        ${PROJECT_SOURCE_DIR}/3rdparty/imgui)
target_link_libraries(test_trajectory_execution_session gtest gmock gobot_editor_runtime imgui)
if (MSVC)
    target_link_libraries(test_trajectory_execution_session -Wl,--whole-archive gobot_test_support)
else ()
    target_link_libraries(test_trajectory_execution_session -Wl,--no-as-needed gobot_test_support)
endif ()
gtest_discover_tests(test_trajectory_execution_session
        EXTRA_ARGS --gtest_color=yes
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
set_target_properties(test_trajectory_execution_session PROPERTIES FOLDER tests)
add_executable(test_project_hook_runner
        editor/test_project_hook_runner.cpp)
target_compile_options(test_project_hook_runner PUBLIC "${GOBOT_COMPILE_OPTIONS}")
target_compile_definitions(test_project_hook_runner
        PRIVATE GOBOT_TEST_PYTHON_EXECUTABLE="${Python3_EXECUTABLE}")
target_link_libraries(test_project_hook_runner gtest gmock gobot_editor_runtime)
if (MSVC)
    target_link_libraries(test_project_hook_runner -Wl,--whole-archive gobot_test_support)
else ()
    target_link_libraries(test_project_hook_runner -Wl,--no-as-needed gobot_test_support)
endif ()
gtest_discover_tests(test_project_hook_runner
        EXTRA_ARGS --gtest_color=yes
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
set_target_properties(test_project_hook_runner PROPERTIES FOLDER tests)
package_add_test(test_editor_type_icons
        editor/test_type_icons.cpp
        ${PROJECT_SOURCE_DIR}/src/gobot/editor/imgui/type_icons.cpp)
target_include_directories(test_editor_type_icons PRIVATE
        ${PROJECT_SOURCE_DIR}/3rdparty/imgui_extension)
package_add_test(test_example_project_discovery
        editor/test_example_project_discovery.cpp
        ${PROJECT_SOURCE_DIR}/src/gobot/editor/example_project_discovery.cpp)
add_executable(test_python_panel
        editor/test_python_panel.cpp)
get_filename_component(GOBOT_TEST_BASE_PYTHON_EXECUTABLE
        "${Python3_EXECUTABLE}" REALPATH)
set(GOBOT_TEST_EMBEDDED_PYTHON_PATHS "${CMAKE_BINARY_DIR}/python")
foreach(GOBOT_TEST_DEPENDENCY_PATH IN ITEMS "${Python3_SITEARCH}" "${Python3_SITELIB}")
    if(GOBOT_TEST_DEPENDENCY_PATH)
        list(APPEND GOBOT_TEST_EMBEDDED_PYTHON_PATHS "${GOBOT_TEST_DEPENDENCY_PATH}")
    endif()
endforeach()
list(REMOVE_DUPLICATES GOBOT_TEST_EMBEDDED_PYTHON_PATHS)
list(JOIN GOBOT_TEST_EMBEDDED_PYTHON_PATHS ":" GOBOT_TEST_EMBEDDED_PYTHON_PATH)
target_compile_definitions(test_editor_interactions
        PRIVATE
            GOBOT_TEST_PYTHON_PATH="${GOBOT_TEST_EMBEDDED_PYTHON_PATH}"
            GOBOT_TEST_PYTHON_EXECUTABLE="${GOBOT_TEST_BASE_PYTHON_EXECUTABLE}")
target_compile_definitions(test_editor_s247e_ux_polish
        PRIVATE
            GOBOT_ROOT_DIR="${PROJECT_SOURCE_DIR}"
            GOBOT_TEST_PYTHON_PATH="${GOBOT_TEST_EMBEDDED_PYTHON_PATH}"
            GOBOT_TEST_PYTHON_EXECUTABLE="${GOBOT_TEST_BASE_PYTHON_EXECUTABLE}")
target_compile_options(test_python_panel PUBLIC "${GOBOT_COMPILE_OPTIONS}")
target_compile_definitions(test_python_panel
        PRIVATE
            GOBOT_TEST_BUILD_PYTHON_DIR="${CMAKE_BINARY_DIR}/python"
            GOBOT_TEST_PYTHON_PATH="${GOBOT_TEST_EMBEDDED_PYTHON_PATH}"
            GOBOT_TEST_PYTHON_EXECUTABLE="${GOBOT_TEST_BASE_PYTHON_EXECUTABLE}")
target_include_directories(test_python_panel PRIVATE
        ${PROJECT_SOURCE_DIR}/3rdparty/ImGuiColorTextEdit
        ${PROJECT_SOURCE_DIR}/3rdparty/imgui
        ${PROJECT_SOURCE_DIR}/3rdparty/imgui_extension)
target_link_libraries(test_python_panel gtest gmock gobot_editor_runtime)
if (MSVC)
    target_link_libraries(test_python_panel -Wl,--whole-archive gobot_test_support)
else ()
    target_link_libraries(test_python_panel -Wl,--no-as-needed gobot_test_support)
endif ()
gtest_discover_tests(test_python_panel
        EXTRA_ARGS --gtest_color=yes
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
set_target_properties(test_python_panel PROPERTIES FOLDER tests)
add_executable(test_scene_play_session
        editor/test_scene_play_session.cpp
        ${PROJECT_SOURCE_DIR}/src/gobot/editor/scene_play_session.cpp
        ${PROJECT_SOURCE_DIR}/src/gobot/editor/python_script_sync.cpp)
target_compile_options(test_scene_play_session PUBLIC "${GOBOT_COMPILE_OPTIONS}")
target_compile_definitions(test_scene_play_session
        PRIVATE
            GOBOT_ROOT_DIR="${PROJECT_SOURCE_DIR}"
            GOBOT_TEST_BUILD_PYTHON_DIR="${CMAKE_BINARY_DIR}/python"
            GOBOT_TEST_PYTHON_PATH="${GOBOT_TEST_EMBEDDED_PYTHON_PATH}"
            GOBOT_TEST_PYTHON_EXECUTABLE="${GOBOT_TEST_BASE_PYTHON_EXECUTABLE}")
if(GOB_BUILD_COAL)
    target_compile_definitions(test_scene_play_session PRIVATE GOBOT_HAS_COAL=1)
endif()
target_link_libraries(test_scene_play_session gtest gmock)
if (MSVC)
    target_link_libraries(test_scene_play_session -Wl,--whole-archive gobot_test_support)
else ()
    target_link_libraries(test_scene_play_session -Wl,--no-as-needed gobot_test_support)
endif ()
add_dependencies(test_scene_play_session gobot_python)
gtest_discover_tests(test_scene_play_session
        EXTRA_ARGS --gtest_color=yes
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
set_target_properties(test_scene_play_session PROPERTIES FOLDER tests)
add_executable(test_scene_play_session_e2e
        editor/test_scene_play_session_e2e.cpp
        ${PROJECT_SOURCE_DIR}/src/gobot/editor/scene_play_session.cpp)
target_compile_options(test_scene_play_session_e2e PUBLIC "${GOBOT_COMPILE_OPTIONS}")
target_compile_definitions(test_scene_play_session_e2e
        PRIVATE
            GOBOT_ROOT_DIR="${PROJECT_SOURCE_DIR}"
            GOBOT_TEST_BUILD_PYTHON_DIR="${CMAKE_BINARY_DIR}/python"
            GOBOT_TEST_PYTHON_PATH="${GOBOT_TEST_EMBEDDED_PYTHON_PATH}"
            GOBOT_TEST_PYTHON_EXECUTABLE="${GOBOT_TEST_BASE_PYTHON_EXECUTABLE}")
target_link_libraries(test_scene_play_session_e2e gtest gmock)
if (MSVC)
    target_link_libraries(test_scene_play_session_e2e -Wl,--whole-archive gobot_test_support)
else ()
    target_link_libraries(test_scene_play_session_e2e -Wl,--no-as-needed gobot_test_support)
endif ()
add_dependencies(test_scene_play_session_e2e gobot_python)
gtest_discover_tests(test_scene_play_session_e2e
        EXTRA_ARGS --gtest_color=yes
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
set_target_properties(test_scene_play_session_e2e PROPERTIES FOLDER tests)
package_add_test(test_python_simulation_runtime simulation/test_python_simulation_runtime.cpp)
target_compile_definitions(test_python_simulation_runtime PRIVATE
        GOBOT_TEST_PYTHON_PATH="${GOBOT_TEST_EMBEDDED_PYTHON_PATH}"
        GOBOT_TEST_PYTHON_EXECUTABLE="${GOBOT_TEST_BASE_PYTHON_EXECUTABLE}")
add_dependencies(test_python_simulation_runtime gobot_python)
package_add_test(test_python_script_runner python/test_python_script_runner.cpp)
target_compile_definitions(test_python_script_runner PRIVATE
        GOBOT_TEST_PYTHON_PATH="${GOBOT_TEST_EMBEDDED_PYTHON_PATH}"
        GOBOT_TEST_PYTHON_EXECUTABLE="${GOBOT_TEST_BASE_PYTHON_EXECUTABLE}")
add_dependencies(test_python_script_runner gobot_python)
package_add_test(test_physics_server physics/test_physics_server.cpp)
target_compile_definitions(test_physics_server PRIVATE
        GOBOT_ROOT_DIR="${PROJECT_SOURCE_DIR}")
package_add_test(test_sensor_timing_and_reset_isolation
        physics/test_sensor_timing_and_reset_isolation.cpp)
if(GOB_BUILD_MUJOCO AND GOBOT_MUJOCO_TARGET)
    target_link_libraries(test_sensor_timing_and_reset_isolation ${GOBOT_MUJOCO_TARGET})
endif()
add_executable(test_modular_robot_assembly
        physics/test_modular_robot_assembly.cpp)
target_compile_options(test_modular_robot_assembly PUBLIC "${GOBOT_COMPILE_OPTIONS}")
target_compile_definitions(test_modular_robot_assembly PRIVATE
        GOBOT_ROOT_DIR="${PROJECT_SOURCE_DIR}")
target_link_libraries(test_modular_robot_assembly gtest gmock gobot_editor_runtime)
if(GOB_BUILD_MUJOCO AND GOBOT_MUJOCO_TARGET)
    target_link_libraries(test_modular_robot_assembly ${GOBOT_MUJOCO_TARGET})
endif()
if (MSVC)
    target_link_libraries(test_modular_robot_assembly -Wl,--whole-archive gobot_test_support)
else ()
    target_link_libraries(test_modular_robot_assembly -Wl,--no-as-needed gobot_test_support)
endif ()
gtest_discover_tests(test_modular_robot_assembly
        EXTRA_ARGS --gtest_color=yes
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
set_target_properties(test_modular_robot_assembly PROPERTIES FOLDER tests)
package_add_test(test_dynamic_attachments physics/test_dynamic_attachments.cpp)
package_add_test(test_dynamic_attachments_zero_alloc physics/test_dynamic_attachments_zero_alloc.cpp)
package_add_test(test_attachment_pad_engagement physics/test_attachment_pad_engagement.cpp)
package_add_test(test_attachment_pad_wrench physics/test_attachment_pad_wrench.cpp)
package_add_test(test_attachment_pad_overload physics/test_attachment_pad_overload.cpp)
package_add_test(test_joint_controller physics/test_joint_controller.cpp)
package_add_test(test_ipc_scene_compiler physics/test_ipc_scene_compiler.cpp)

add_library(gobot_test_ipc_solver_module MODULE
        physics/fake_ipc_solver_module.cpp)
target_compile_options(gobot_test_ipc_solver_module PUBLIC "${GOBOT_COMPILE_OPTIONS}")
target_include_directories(gobot_test_ipc_solver_module PRIVATE
        ${PROJECT_SOURCE_DIR}/include)
set_target_properties(gobot_test_ipc_solver_module PROPERTIES
        FOLDER tests
        OUTPUT_NAME "gobot_test_ipc_solver_module")

add_library(gobot_test_ipc_solver_bad_abi MODULE
        physics/fake_ipc_solver_bad_abi.cpp)
target_compile_options(gobot_test_ipc_solver_bad_abi PUBLIC "${GOBOT_COMPILE_OPTIONS}")
target_include_directories(gobot_test_ipc_solver_bad_abi PRIVATE
        ${PROJECT_SOURCE_DIR}/include)
set_target_properties(gobot_test_ipc_solver_bad_abi PROPERTIES
        FOLDER tests
        OUTPUT_NAME "gobot_test_ipc_solver_bad_abi")

package_add_test(test_ipc_solver physics/test_ipc_solver.cpp)
target_compile_definitions(test_ipc_solver PRIVATE
        GOBOT_TEST_IPC_SOLVER_MODULE_PATH="$<TARGET_FILE:gobot_test_ipc_solver_module>"
        GOBOT_TEST_IPC_SOLVER_BAD_ABI_PATH="$<TARGET_FILE:gobot_test_ipc_solver_bad_abi>")
target_link_libraries(test_ipc_solver ${CMAKE_DL_LIBS})
add_dependencies(test_ipc_solver
        gobot_test_ipc_solver_module
        gobot_test_ipc_solver_bad_abi)

package_add_test(test_simulation_server simulation/test_simulation_server.cpp)
package_add_test(test_dual_arm_manipulation_e2e simulation/test_dual_arm_manipulation_e2e.cpp)
package_add_test(test_physics_settings_and_initial_state
        simulation/test_physics_settings_and_initial_state.cpp
        ${PROJECT_SOURCE_DIR}/src/gobot/editor/scene_play_session.cpp)
if(GOB_BUILD_MUJOCO AND GOBOT_MUJOCO_TARGET)
    target_link_libraries(test_physics_settings_and_initial_state ${GOBOT_MUJOCO_TARGET})
endif()
package_add_test(test_asset_index scene/test_asset_index.cpp)
package_add_test(test_asset_thumbnail_cache scene/test_asset_thumbnail_cache.cpp)
package_add_test(test_readonly_scene_consumption scene/test_readonly_scene_consumption.cpp)
target_compile_definitions(test_readonly_scene_consumption PRIVATE
        GOBOT_SCENE_EXPORT_BIN="$<TARGET_FILE:gobot_scene_export>")
add_dependencies(test_readonly_scene_consumption gobot_scene_export)
if(GOB_BUILD_MUJOCO AND GOBOT_MUJOCO_TARGET)
    target_link_libraries(test_readonly_scene_consumption ${GOBOT_MUJOCO_TARGET})
endif()
package_add_test(test_scene_bundle_workflow scene/test_scene_bundle_workflow.cpp)
target_compile_definitions(test_scene_bundle_workflow PRIVATE
        GOBOT_SCENE_EXPORT_BIN="$<TARGET_FILE:gobot_scene_export>")
add_dependencies(test_scene_bundle_workflow gobot_scene_export)
if(GOB_BUILD_MUJOCO AND GOBOT_MUJOCO_TARGET)
    target_link_libraries(test_scene_bundle_workflow ${GOBOT_MUJOCO_TARGET})
endif()
package_add_test(test_scene_bundle_reader scene/test_scene_bundle_reader.cpp)
if(GOB_BUILD_MUJOCO AND GOBOT_MUJOCO_TARGET)
    target_link_libraries(test_scene_bundle_reader ${GOBOT_MUJOCO_TARGET})
endif()
package_add_test(test_scene_bundle_runtime simulation/test_scene_bundle_runtime.cpp)
target_compile_definitions(test_scene_bundle_runtime PRIVATE
        GOBOT_BUNDLE_RUN_BIN="$<TARGET_FILE:gobot_bundle_run>")
add_dependencies(test_scene_bundle_runtime gobot_bundle_run)
package_add_test(test_simulation_scene_sync simulation/test_simulation_scene_sync.cpp)
package_add_test(test_locomotion_command_runtime simulation/test_locomotion_command_runtime.cpp)
package_add_test(test_locomotion_batch_runtime simulation/test_locomotion_batch_runtime.cpp)

set(GOBOT_PYTHON_TEST_PATH "${CMAKE_BINARY_DIR}/python:${CMAKE_SOURCE_DIR}")
if(Python3_SITELIB)
    string(APPEND GOBOT_PYTHON_TEST_PATH ":${Python3_SITELIB}")
endif()
if(Python3_SITEARCH AND NOT Python3_SITEARCH STREQUAL Python3_SITELIB)
    string(APPEND GOBOT_PYTHON_TEST_PATH ":${Python3_SITEARCH}")
endif()
# Tests use -S to ignore editable-install .pth hooks. Query the same
# interpreter first so Debian dist-packages and other real dependencies remain visible.
execute_process(
        COMMAND ${Python3_EXECUTABLE} -c
                "import os, sys; print(os.pathsep.join(dict.fromkeys(p for p in sys.path if 'site-packages' in p or 'dist-packages' in p)))"
        RESULT_VARIABLE GOBOT_PYTHON_DEPENDENCY_PATH_RESULT
        OUTPUT_VARIABLE GOBOT_PYTHON_DEPENDENCY_PATH
        OUTPUT_STRIP_TRAILING_WHITESPACE
)
if(GOBOT_PYTHON_DEPENDENCY_PATH_RESULT EQUAL 0 AND GOBOT_PYTHON_DEPENDENCY_PATH)
    string(APPEND GOBOT_PYTHON_TEST_PATH ":${GOBOT_PYTHON_DEPENDENCY_PATH}")
endif()
set(GOBOT_PYTHON_TEST_ENV
        "HOME=/tmp/gobot-test-home;PYTHONNOUSERSITE=1;PYTHONPATH=${GOBOT_PYTHON_TEST_PATH}")
string(APPEND GOBOT_PYTHON_TEST_ENV
        ";GOBOT_TEST_BUILD_PYTHON_DIR=${CMAKE_BINARY_DIR}/python")
if(GOBOT_PYTHON_LIBRARY_DIR)
    string(APPEND GOBOT_PYTHON_TEST_ENV
            ";LD_LIBRARY_PATH=${GOBOT_PYTHON_LIBRARY_DIR}:${CMAKE_BINARY_DIR}/python/gobot")
endif()

add_test(
        NAME test_architecture_dependencies
        COMMAND ${Python3_EXECUTABLE} -S
                ${CMAKE_CURRENT_SOURCE_DIR}/architecture/test_dependency_boundaries.py
                --build-dir "${CMAKE_BINARY_DIR}" --config "$<CONFIG>"
)
set_tests_properties(test_architecture_dependencies
        PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

add_test(
        NAME test_gaussian_splat_sample
        COMMAND ${Python3_EXECUTABLE} -S
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_gaussian_splat_sample.py
)
set_tests_properties(test_gaussian_splat_sample
        PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

add_test(
        NAME test_newton_g1_assets
        COMMAND ${Python3_EXECUTABLE} -S
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_newton_g1_assets.py
)
set_tests_properties(test_newton_g1_assets
        PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

add_test(
        NAME test_newton_g1_example
        COMMAND ${Python3_EXECUTABLE} -S
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_newton_g1_example.py
)
set_tests_properties(test_newton_g1_example
        PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

add_test(
        NAME test_python_newton_g1_gpu
        COMMAND ${Python3_EXECUTABLE} -S
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_newton_g1_gpu.py
)
set_tests_properties(test_python_newton_g1_gpu
        PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
            RESOURCE_LOCK gobot_cuda
            SKIP_RETURN_CODE 77
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)

add_test(
        NAME test_python_editor_launcher
        COMMAND ${Python3_EXECUTABLE} -S
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_editor_launcher.py
)
set_tests_properties(test_python_editor_launcher
        PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)

add_test(
        NAME test_python_scene_export_cli
        COMMAND ${Python3_EXECUTABLE} -S
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_scene_export_cli.py
)
set_tests_properties(test_python_scene_export_cli
        PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};GOBOT_SCENE_EXPORT_BIN=$<TARGET_FILE:gobot_scene_export>"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)

add_test(
        NAME test_python_bundle_run_cli
        COMMAND ${Python3_EXECUTABLE} -S
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_bundle_run_cli.py
)
set_tests_properties(test_python_bundle_run_cli
        PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};GOBOT_BUNDLE_RUN_BIN=$<TARGET_FILE:gobot_bundle_run>"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)

add_test(
        NAME test_python_scene_bundle_runtime
        COMMAND ${Python3_EXECUTABLE} -S
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_scene_bundle_runtime.py
)
set_tests_properties(test_python_scene_bundle_runtime
        PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};GOBOT_SCENE_EXPORT_BIN=$<TARGET_FILE:gobot_scene_export>;GOBOT_BUNDLE_RUN_BIN=$<TARGET_FILE:gobot_bundle_run>"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)

add_test(
        NAME test_python_build_backend
        COMMAND ${Python3_EXECUTABLE} -S
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_build_backend.py
)
set_tests_properties(test_python_build_backend
        PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)

set(GOBOT_PRECISION_CONTRACT_TEST_ENV
        "${GOBOT_PYTHON_TEST_ENV};CUDA_VISIBLE_DEVICES=;PYTEST_DISABLE_PLUGIN_AUTOLOAD=1;GOBOT_TEST_CMAKE_EXECUTABLE=${CMAKE_COMMAND}")
if(GOB_BUILD_MUJOCO)
    string(APPEND GOBOT_PRECISION_CONTRACT_TEST_ENV ";GOBOT_TEST_EXPECT_MUJOCO=1")
endif()
add_test(
        NAME test_python_precision_contract
        COMMAND ${Python3_EXECUTABLE} -S
                ${CMAKE_CURRENT_SOURCE_DIR}/python/run_required_pytest.py -q
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_precision_contract.py
)
set_tests_properties(test_python_precision_contract
        PROPERTIES
            ENVIRONMENT "${GOBOT_PRECISION_CONTRACT_TEST_ENV}"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)

add_test(
        NAME test_python_release_wheel
        COMMAND ${Python3_EXECUTABLE} -S
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_release_wheel.py
)
set_tests_properties(test_python_release_wheel
        PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)

add_test(
        NAME test_python_bindings_smoke
        COMMAND ${Python3_EXECUTABLE} -S ${CMAKE_CURRENT_SOURCE_DIR}/python/test_python_bindings_smoke.py
)
set_tests_properties(test_python_bindings_smoke
        PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)
add_test(
        NAME test_python_scene_groups_and_queries
        COMMAND ${Python3_EXECUTABLE} -S
                ${CMAKE_CURRENT_SOURCE_DIR}/python/run_required_pytest.py -q
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_scene_groups_and_queries.py
)
set_tests_properties(test_python_scene_groups_and_queries
        PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)
add_test(
        NAME test_python_render_product
        COMMAND ${Python3_EXECUTABLE} -S ${CMAKE_CURRENT_SOURCE_DIR}/python/test_render_product.py
)
set_tests_properties(test_python_render_product
        PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
            SKIP_RETURN_CODE 77
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)
add_test(
        NAME test_python_camera_observations
        COMMAND ${Python3_EXECUTABLE} -S ${CMAKE_CURRENT_SOURCE_DIR}/python/test_camera_observations.py
)
set_tests_properties(test_python_camera_observations
        PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)
add_test(
        NAME test_python_dual_arm_manipulation_e2e
        COMMAND ${Python3_EXECUTABLE} -S ${CMAKE_CURRENT_SOURCE_DIR}/python/test_dual_arm_manipulation_e2e.py
)
set_tests_properties(test_python_dual_arm_manipulation_e2e
        PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)
add_test(
        NAME test_python_raster_pipeline
        COMMAND ${Python3_EXECUTABLE} -S ${CMAKE_CURRENT_SOURCE_DIR}/python/test_raster_pipeline.py
)
set_tests_properties(test_python_raster_pipeline
        PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
            SKIP_RETURN_CODE 77
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)
if(GOB_BUILD_LUISA_RENDERER)
    add_test(
            NAME test_python_render_product_cuda
            COMMAND ${Python3_EXECUTABLE} -S
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_render_product_cuda.py
    )
    set_tests_properties(test_python_render_product_cuda
            PROPERTIES
                ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};GOBOT_RUN_LUISA_GPU_TEST=1;GOBOT_LUISA_RENDERER_LIBRARY=$<TARGET_FILE:gobot_luisa_renderer>"
                RESOURCE_LOCK gobot_cuda
                SKIP_RETURN_CODE 77
                WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    )
endif()
add_test(
        NAME test_python_policy_manifest
        COMMAND ${Python3_EXECUTABLE} -S ${CMAKE_CURRENT_SOURCE_DIR}/python/test_policy_manifest.py
)
set_tests_properties(test_python_policy_manifest
        PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)
add_test(
        NAME test_python_newton_provider
        COMMAND ${Python3_EXECUTABLE} -S
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_newton_provider.py
)
set_tests_properties(test_python_newton_provider
        PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
            RESOURCE_LOCK gobot_cuda
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)
add_test(
        NAME test_python_provider_play_session
        COMMAND ${Python3_EXECUTABLE} -S
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_provider_play_session.py
)
set_tests_properties(test_python_provider_play_session
        PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)
add_test(
        NAME test_python_robot_batch_view
        COMMAND ${Python3_EXECUTABLE} -S
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_robot_batch_view.py
)
set_tests_properties(test_python_robot_batch_view
        PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)
add_test(
        NAME test_python_libuipc_provider
        COMMAND ${Python3_EXECUTABLE} -S
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_libuipc_provider.py
)
set_tests_properties(test_python_libuipc_provider
        PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)
add_test(
        NAME test_python_scene_repro_test_utils
        COMMAND ${Python3_EXECUTABLE} -S
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_scene_repro_test_utils.py
)
set_tests_properties(test_python_scene_repro_test_utils
        PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)
add_test(
        NAME test_python_libuipc_examples
        COMMAND ${Python3_EXECUTABLE} -S
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_libuipc_examples.py
)
set_tests_properties(test_python_libuipc_examples
        PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)
add_test(
        NAME test_python_dual_arm_rope_twist_example
        COMMAND ${Python3_EXECUTABLE} -S
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_dual_arm_rope_twist_example.py
)
set_tests_properties(test_python_dual_arm_rope_twist_example
        PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
            SKIP_RETURN_CODE 77
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)
add_test(NAME test_python_rope_trial
        COMMAND ${Python3_EXECUTABLE} -S ${CMAKE_CURRENT_SOURCE_DIR}/python/test_rope_trial.py)
set_tests_properties(test_python_rope_trial PROPERTIES
        ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
        SKIP_RETURN_CODE 77
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
foreach(example_contract conveyor_trial libuipc_grasp node_script_reference)
    add_test(NAME test_python_${example_contract}
            COMMAND ${Python3_EXECUTABLE} -S ${CMAKE_CURRENT_SOURCE_DIR}/python/test_${example_contract}.py)
    set_tests_properties(test_python_${example_contract} PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
endforeach()
add_test(
        NAME test_python_conveyor_packages_example
        COMMAND ${Python3_EXECUTABLE} -S
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_conveyor_packages_example.py
)
set_tests_properties(test_python_conveyor_packages_example
        PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
            SKIP_RETURN_CODE 77
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)
add_test(
        NAME test_python_conveyor_mujoco_ipc
        COMMAND ${Python3_EXECUTABLE} -S
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_conveyor_mujoco_ipc.py
)
set_tests_properties(test_python_conveyor_mujoco_ipc
        PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
            RESOURCE_LOCK gobot_cuda
            SKIP_RETURN_CODE 77
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)
add_test(
        NAME test_python_mujoco_ipc_provider
        COMMAND ${Python3_EXECUTABLE} -S
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_mujoco_ipc_provider.py
)
set_tests_properties(test_python_mujoco_ipc_provider
        PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
            SKIP_RETURN_CODE 77
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)
add_test(NAME test_python_tactile_scene
        COMMAND ${Python3_EXECUTABLE} -S ${CMAKE_CURRENT_SOURCE_DIR}/python/test_tactile_scene.py)
set_tests_properties(test_python_tactile_scene PROPERTIES
        ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

add_test(NAME test_python_tactile_gelsight
        COMMAND ${Python3_EXECUTABLE} -S ${CMAKE_CURRENT_SOURCE_DIR}/python/test_tactile_gelsight.py)
set_tests_properties(test_python_tactile_gelsight PROPERTIES
        ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
        RESOURCE_LOCK gobot_cuda SKIP_RETURN_CODE 77
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

if(GOB_BUILD_LIBUIPC)
    add_test(
            NAME test_python_libuipc_gpu
            COMMAND ${Python3_EXECUTABLE} -S
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_libuipc_gpu.py
    )
    set_tests_properties(test_python_libuipc_gpu
            PROPERTIES
                ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
                RESOURCE_LOCK gobot_cuda
                SKIP_RETURN_CODE 77
                WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    )
    add_test(
            NAME test_python_libuipc_batch_gpu
            COMMAND ${Python3_EXECUTABLE} -S
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_libuipc_batch_gpu.py
    )
    set_tests_properties(test_python_libuipc_batch_gpu
            PROPERTIES
                ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
                RESOURCE_LOCK gobot_cuda
                SKIP_RETURN_CODE 77
                WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    )
    set(GOBOT_DUAL_ARM_ROPE_TWIST_GPU_TEST_ENV
            "${GOBOT_PYTHON_TEST_ENV}")
    if(TARGET gobot_libuipc_solver)
        string(APPEND GOBOT_DUAL_ARM_ROPE_TWIST_GPU_TEST_ENV
                ";GOBOT_LIBUIPC_TEST_MODULE_PATH=$<TARGET_FILE:gobot_libuipc_solver>")
    endif()
    add_test(
            NAME test_python_dual_arm_rope_twist_gpu
            COMMAND ${Python3_EXECUTABLE} -S
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_dual_arm_rope_twist_gpu.py
    )
    set_tests_properties(test_python_dual_arm_rope_twist_gpu
            PROPERTIES
                ENVIRONMENT "${GOBOT_DUAL_ARM_ROPE_TWIST_GPU_TEST_ENV}"
                RESOURCE_LOCK gobot_cuda
                SKIP_RETURN_CODE 77
                WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    )
    add_test(
            NAME test_python_dual_arm_rope_twist_soak_gpu
            COMMAND ${Python3_EXECUTABLE} -S
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_dual_arm_rope_twist_soak_gpu.py
    )
    set_tests_properties(test_python_dual_arm_rope_twist_soak_gpu
            PROPERTIES
                ENVIRONMENT "${GOBOT_DUAL_ARM_ROPE_TWIST_GPU_TEST_ENV}"
                RESOURCE_LOCK gobot_cuda
                SKIP_RETURN_CODE 77
                WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    )
    add_test(
            NAME test_python_rope_async_runtime
            COMMAND ${Python3_EXECUTABLE} -S
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/run_required_pytest.py
                    --require-env=GOBOT_RUN_WARP_IPC_GPU_TEST -q
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_rope_async_runtime.py
    )
    set_tests_properties(test_python_rope_async_runtime
            PROPERTIES
                ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
                SKIP_RETURN_CODE 77
                RESOURCE_LOCK gobot_cuda
                WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    )
endif()
add_test(
        NAME test_python_terrain_generation_scene
        COMMAND ${Python3_EXECUTABLE} -S ${CMAKE_CURRENT_SOURCE_DIR}/python/test_terrain_generation_scene.py
)
set_tests_properties(test_python_terrain_generation_scene
        PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)
if(GOB_BUILD_MUJOCO AND GOB_BUILD_COAL)
    add_test(NAME test_python_motion_planning
            COMMAND ${Python3_EXECUTABLE} -S -m pytest -q
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_motion_planning.py)
    set_tests_properties(test_python_motion_planning PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};CUDA_VISIBLE_DEVICES=;PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
endif()

if(GOB_BUILD_MUJOCO)
    add_test(NAME test_python_scene_torch_fk
            COMMAND ${Python3_EXECUTABLE} -S -m pytest -q
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_scene_torch_fk.py)
    set_tests_properties(test_python_scene_torch_fk PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};CUDA_VISIBLE_DEVICES=;PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

    add_test(NAME test_python_training
            COMMAND ${Python3_EXECUTABLE} -S -m pytest -q
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_unified_training.py
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_training_tasks.py
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_training_behavior.py
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_mjlab_training.py
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_velocity_reliability.py
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_locomotion_numerics.py
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_generic_velocity_training.py
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_velocity_parameters.py
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_motion_schema.py)
    set_tests_properties(test_python_training PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};CUDA_VISIBLE_DEVICES=;PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
endif()
add_test(NAME test_python_shared_velocity_cpu
         COMMAND ${Python3_EXECUTABLE} -S ${CMAKE_CURRENT_SOURCE_DIR}/python/test_shared_velocity.py --integration)
set_tests_properties(test_python_shared_velocity_cpu PROPERTIES
    ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77)
add_test(NAME test_python_shared_velocity_gpu
         COMMAND ${Python3_EXECUTABLE} -S ${CMAKE_CURRENT_SOURCE_DIR}/python/test_shared_velocity_gpu.py)
set_tests_properties(test_python_shared_velocity_gpu PROPERTIES
    ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" RESOURCE_LOCK gobot_cuda SKIP_RETURN_CODE 77)
add_test(NAME test_python_shared_velocity
         COMMAND ${Python3_EXECUTABLE} -S ${CMAKE_CURRENT_SOURCE_DIR}/python/test_shared_velocity.py)
set_tests_properties(test_python_shared_velocity PROPERTIES
    ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
add_test(
        NAME test_velocity_env
        COMMAND ${Python3_EXECUTABLE} -S ${CMAKE_CURRENT_SOURCE_DIR}/python/test_velocity_env.py
)
if(GOB_BUILD_MUJOCO)
    add_test(NAME test_python_cartpole_example
            COMMAND ${Python3_EXECUTABLE} -S ${CMAKE_CURRENT_SOURCE_DIR}/python/test_cartpole_example.py)
    set_tests_properties(test_python_cartpole_example PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
endif()
set_tests_properties(test_velocity_env
        PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
            SKIP_RETURN_CODE 77
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)

add_test(
        NAME test_python_go1_reference_fixture
        COMMAND ${Python3_EXECUTABLE} -S
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_go1_reference_fixture.py
)
set_tests_properties(test_python_go1_reference_fixture
        PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)

add_test(
        NAME test_python_go1_warp_benchmark_admission
        COMMAND ${Python3_EXECUTABLE} -S
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_go1_warp_benchmark_admission.py
)
set_tests_properties(test_python_go1_warp_benchmark_admission
        PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)

if(GOB_BUILD_MUJOCO AND GOBOT_MUJOCO_TARGET)
    add_test(
            NAME test_python_mujoco_warp_provider
            COMMAND ${Python3_EXECUTABLE} -S
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_mujoco_warp_provider.py
    )
    set_tests_properties(test_python_mujoco_warp_provider
            PROPERTIES
                ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
                RESOURCE_LOCK gobot_cuda
                WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    )

    add_test(
            NAME test_python_go1_mujoco_warp_env
            COMMAND ${Python3_EXECUTABLE} -S
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_go1_mujoco_warp_env.py
    )
    set_tests_properties(test_python_go1_mujoco_warp_env
            PROPERTIES
                ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
                RESOURCE_LOCK gobot_cuda
                SKIP_RETURN_CODE 77
                WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    )

    add_test(
            NAME test_python_go1_reference_parity
            COMMAND ${Python3_EXECUTABLE} -S
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_go1_reference_parity.py
    )
    set_tests_properties(test_python_go1_reference_parity
            PROPERTIES
                ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
                RESOURCE_LOCK gobot_cuda
                SKIP_RETURN_CODE 77
                WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    )
endif()

if(GOB_BUILD_MUJOCO AND GOBOT_MUJOCO_TARGET)
    add_test(
            NAME test_python_go1_mujoco_sensor_smoke
            COMMAND ${Python3_EXECUTABLE} -S
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/smoke_real_scene.py
                    --project examples/go1
                    --scene res://go1_scene.jscn
                    --backend mujoco
                    --steps 600
                    --expect-go1-stand
                    --expect-go1-sensors
    )
    set_tests_properties(test_python_go1_mujoco_sensor_smoke
            PROPERTIES
                ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV}"
                WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    )
endif()

# Coverage guard: verify all tests/python/test_*.py files and GPU gates are accounted for.
add_test(NAME test_python_test_registry
        COMMAND ${Python3_EXECUTABLE} -S
                ${CMAKE_CURRENT_SOURCE_DIR}/python/run_required_pytest.py -q
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_python_test_registry.py)
set_tests_properties(test_python_test_registry PROPERTIES
        ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};CUDA_VISIBLE_DEVICES=;PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

# Core runtime, provider, and tooling CPU tests (no MuJoCo build requirement).
add_test(NAME test_python_rl_common
        COMMAND ${Python3_EXECUTABLE} -S
                ${CMAKE_CURRENT_SOURCE_DIR}/python/run_required_pytest.py -q
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_rl_common.py)
set_tests_properties(test_python_rl_common PROPERTIES
        ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};CUDA_VISIBLE_DEVICES=;PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

add_test(NAME test_python_simulation_runtime_core
        COMMAND ${Python3_EXECUTABLE} -S
                ${CMAKE_CURRENT_SOURCE_DIR}/python/run_required_pytest.py -q
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_simulation_runtime.py
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_simulation_scene_snapshot.py
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_simulation_session.py
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_simulation_state_frame.py
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_budget_window.py
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_cluster_launchers.py
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_editor_runtime_report.py
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_locomotion_capabilities.py
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_warp_kernel_cache.py
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_libuipc_async_play.py
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_conveyor_ipc_batch_benchmark.py)
set_tests_properties(test_python_simulation_runtime_core PROPERTIES
        ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};CUDA_VISIBLE_DEVICES=;PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

add_test(NAME test_python_locomotion_budget
        COMMAND ${Python3_EXECUTABLE} -S
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_locomotion_budget.py)
set_tests_properties(test_python_locomotion_budget PROPERTIES
        ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};CUDA_VISIBLE_DEVICES="
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

# CPU subsets of mixed CPU/GPU provider tests (GPU cases run with required execution in gpu-ci.yml).
add_test(NAME test_python_simulation_runtime_torch_cpu
        COMMAND ${Python3_EXECUTABLE} -S
                ${CMAKE_CURRENT_SOURCE_DIR}/python/run_required_pytest.py -q
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_simulation_runtime_torch.py
                -k test_torch_first_import_on_worker_cpu)
set_tests_properties(test_python_simulation_runtime_torch_cpu PROPERTIES
        ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};CUDA_VISIBLE_DEVICES=;PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

add_test(NAME test_python_mujoco_warp_epa_cpu
        COMMAND ${Python3_EXECUTABLE} -S
                ${CMAKE_CURRENT_SOURCE_DIR}/python/run_required_pytest.py -q
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_mujoco_warp_epa.py
                -k test_epa_overflow_is_not_a_solver_iteration_limit)
set_tests_properties(test_python_mujoco_warp_epa_cpu PROPERTIES
        ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};CUDA_VISIBLE_DEVICES=;PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

add_test(NAME test_python_newton_vbd_provider_cpu
        COMMAND ${Python3_EXECUTABLE} -S
                ${CMAKE_CURRENT_SOURCE_DIR}/python/run_required_pytest.py -q
                ${CMAKE_CURRENT_SOURCE_DIR}/python/test_newton_vbd_provider.py
                -k "test_engine_snapshot or test_config_and_collision or test_authored_mailer or test_scoped_deterministic")
set_tests_properties(test_python_newton_vbd_provider_cpu PROPERTIES
        ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};CUDA_VISIBLE_DEVICES=;PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

if(GOB_BUILD_MUJOCO)
    add_test(NAME test_python_mujoco_and_rl_cpu
            COMMAND ${Python3_EXECUTABLE} -S
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/run_required_pytest.py -q
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_mujoco_spawn.py
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_contact_timing.py
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_g1_amp.py
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_mjlab_training_statistics.py
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_natural_locomotion.py
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_supermimic.py
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_supermimic_model_audit.py
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_supermimic_reference_data.py
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_tracking_distributed.py
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_tracking_playback.py
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_tracking_ppo.py
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_deployable_observations.py
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_locomotion_diagnostics.py
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_locomotion_terrain_grid.py
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_training_terrain.py)
    set_tests_properties(test_python_mujoco_and_rl_cpu PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};CUDA_VISIBLE_DEVICES=;PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

    add_test(NAME test_python_example_asset_downloads_cpu
            COMMAND ${Python3_EXECUTABLE} -S
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/run_required_pytest.py -q
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_example_asset_downloads.py
                    -k "not (test_real_release_archive and not resolver)")
    set_tests_properties(test_python_example_asset_downloads_cpu PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};CUDA_VISIBLE_DEVICES=;PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

    # SuperMimic asset-optional suites: run all CPU unit tests, allowing skips only for absent external datasets.
    add_test(NAME test_python_supermimic_optional_assets_cpu
            COMMAND ${Python3_EXECUTABLE} -S
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/run_required_pytest.py --allow-skipped -q
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_supermimic_data.py
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_supermimic_distributed.py
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_supermimic_evaluation.py
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_supermimic_play.py)
    set_tests_properties(test_python_supermimic_optional_assets_cpu PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};CUDA_VISIBLE_DEVICES=;PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

    # CPU subsets of mixed CPU/GPU RL & physics suites (zero-skip enforced).
    add_test(NAME test_python_articulation_batch_cpu
            COMMAND ${Python3_EXECUTABLE} -S
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/run_required_pytest.py -q
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_articulation_batch.py
                    -k "not gpu")
    set_tests_properties(test_python_articulation_batch_cpu PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};CUDA_VISIBLE_DEVICES=;PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

    add_test(NAME test_python_tracking_cpu
            COMMAND ${Python3_EXECUTABLE} -S
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/run_required_pytest.py -q
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_tracking.py
                    -k "not gpu")
    set_tests_properties(test_python_tracking_cpu PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};CUDA_VISIBLE_DEVICES=;PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

    add_test(NAME test_python_motion_amp_cpu
            COMMAND ${Python3_EXECUTABLE} -S
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/run_required_pytest.py --allow-skipped -q
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_motion_amp.py
                    -k "not mujoco-warp")
    set_tests_properties(test_python_motion_amp_cpu PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};CUDA_VISIBLE_DEVICES=;PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

    add_test(NAME test_python_locomotion_assessment_cpu
            COMMAND ${Python3_EXECUTABLE} -S
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/run_required_pytest.py -q
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_locomotion_assessment.py
                    -k "not mujoco-warp")
    set_tests_properties(test_python_locomotion_assessment_cpu PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};CUDA_VISIBLE_DEVICES=;PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

    add_test(NAME test_python_transition_observations_cpu
            COMMAND ${Python3_EXECUTABLE} -S
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/run_required_pytest.py -q
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_transition_observations.py
                    -k "not warp")
    set_tests_properties(test_python_transition_observations_cpu PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};CUDA_VISIBLE_DEVICES=;PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

    add_test(NAME test_python_locomotion_command_transitions_cpu
            COMMAND ${Python3_EXECUTABLE} -S
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/run_required_pytest.py -q
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_locomotion_command_transitions.py
                    -k "not warp and not test_stand_exit_pure_run_telemetry_and_legacy_6elem_compat")
    set_tests_properties(test_python_locomotion_command_transitions_cpu PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};CUDA_VISIBLE_DEVICES=;PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

    add_test(NAME test_python_locomotion_gait_clock_cpu
            COMMAND ${Python3_EXECUTABLE} -S
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/run_required_pytest.py -q
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_locomotion_gait_clock.py
                    -k "not warp")
    set_tests_properties(test_python_locomotion_gait_clock_cpu PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};CUDA_VISIBLE_DEVICES=;PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

    add_test(NAME test_python_locomotion_symmetry_cpu
            COMMAND ${Python3_EXECUTABLE} -S
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/run_required_pytest.py -q
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_locomotion_symmetry.py
                    -k "not warp")
    set_tests_properties(test_python_locomotion_symmetry_cpu PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};CUDA_VISIBLE_DEVICES=;PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

    add_test(NAME test_python_training_log_cpu
            COMMAND ${Python3_EXECUTABLE} -S
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/run_required_pytest.py -q
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_training_log.py
                    -k "not test_warp_")
    set_tests_properties(test_python_training_log_cpu PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};CUDA_VISIBLE_DEVICES=;PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

    add_test(NAME test_python_locomotion_domain_randomization_cpu
            COMMAND ${Python3_EXECUTABLE} -S
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/run_required_pytest.py -q
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_locomotion_domain_randomization.py
                    -k "not warp")
    set_tests_properties(test_python_locomotion_domain_randomization_cpu PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};CUDA_VISIBLE_DEVICES=;PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

    add_test(NAME test_python_locomotion_conditional_amp_cpu
            COMMAND ${Python3_EXECUTABLE} -S
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/run_required_pytest.py -q
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_locomotion_conditional_amp.py
                    -k "not warp")
    set_tests_properties(test_python_locomotion_conditional_amp_cpu PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};CUDA_VISIBLE_DEVICES=;PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

    add_test(NAME test_python_locomotion_turn_anchor_cpu
            COMMAND ${Python3_EXECUTABLE} -S
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/run_required_pytest.py -q
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_locomotion_turn_anchor.py
                    -k "not warp and not cuda")
    set_tests_properties(test_python_locomotion_turn_anchor_cpu PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};CUDA_VISIBLE_DEVICES=;PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

    add_test(NAME test_python_locomotion_turn_in_place_kernel_cpu
            COMMAND ${Python3_EXECUTABLE} -S
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/run_required_pytest.py -q
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_locomotion_turn_in_place_kernel.py
                    -k "not warp")
    set_tests_properties(test_python_locomotion_turn_in_place_kernel_cpu PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};CUDA_VISIBLE_DEVICES=;PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

    add_test(NAME test_python_locomotion_cycle_velocity_reward_cpu
            COMMAND ${Python3_EXECUTABLE} -S
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/run_required_pytest.py -q
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_locomotion_cycle_velocity_reward.py
                    -k "not warp")
    set_tests_properties(test_python_locomotion_cycle_velocity_reward_cpu PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};CUDA_VISIBLE_DEVICES=;PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

    add_test(NAME test_python_locomotion_history_amp_symmetry_cpu
            COMMAND ${Python3_EXECUTABLE} -S
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/run_required_pytest.py -q
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_locomotion_history_amp_symmetry.py
                    -k "not warp and not cuda")
    set_tests_properties(test_python_locomotion_history_amp_symmetry_cpu PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};CUDA_VISIBLE_DEVICES=;PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

    add_test(NAME test_python_locomotion_rough_warmstart_cpu
            COMMAND ${Python3_EXECUTABLE} -S
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/run_required_pytest.py -q
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_locomotion_rough_warmstart.py
                    -k "not warp and not playback")
    set_tests_properties(test_python_locomotion_rough_warmstart_cpu PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};CUDA_VISIBLE_DEVICES=;PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

    add_test(NAME test_python_locomotion_straight_heading_anchor_cpu
            COMMAND ${Python3_EXECUTABLE} -S
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/run_required_pytest.py -q
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_locomotion_straight_heading_anchor.py
                    -k "not warp")
    set_tests_properties(test_python_locomotion_straight_heading_anchor_cpu PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};CUDA_VISIBLE_DEVICES=;PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

    add_test(NAME test_python_locomotion_heading_hold_cpu
            COMMAND ${Python3_EXECUTABLE} -S
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/run_required_pytest.py -q
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_locomotion_heading_hold.py
                    -k "not warp and not playback")
    set_tests_properties(test_python_locomotion_heading_hold_cpu PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};CUDA_VISIBLE_DEVICES=;PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

    add_test(NAME test_python_ipc_articulation_ab_cpu
            COMMAND ${Python3_EXECUTABLE} -S
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/run_required_pytest.py -q
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_ipc_articulation_ab.py
                    -k test_probe_scene_compiles_from_gobot_and_has_coupled_inertia)
    set_tests_properties(test_python_ipc_articulation_ab_cpu PROPERTIES
            ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};CUDA_VISIBLE_DEVICES=;PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

    if(GOB_BUILD_MUJOCO)
        add_test(NAME test_python_dynamic_attachments
                COMMAND ${Python3_EXECUTABLE} -S
                        ${CMAKE_CURRENT_SOURCE_DIR}/python/run_required_pytest.py -q
                        ${CMAKE_CURRENT_SOURCE_DIR}/python/test_dynamic_attachments.py)
        set_tests_properties(test_python_dynamic_attachments PROPERTIES
                ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};CUDA_VISIBLE_DEVICES=;PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
                WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

        add_test(NAME test_python_physics_settings_and_initial_state
                COMMAND ${Python3_EXECUTABLE} -S
                        ${CMAKE_CURRENT_SOURCE_DIR}/python/test_physics_settings_and_initial_state.py)
        set_tests_properties(test_python_physics_settings_and_initial_state PROPERTIES
                ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};CUDA_VISIBLE_DEVICES="
                WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

        add_test(NAME test_python_readonly_scene_consumption
                COMMAND ${Python3_EXECUTABLE} -S
                        ${CMAKE_CURRENT_SOURCE_DIR}/python/test_readonly_scene_consumption.py)
        set_tests_properties(test_python_readonly_scene_consumption PROPERTIES
                ENVIRONMENT "${GOBOT_PYTHON_TEST_ENV};CUDA_VISIBLE_DEVICES="
                WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    endif()
endif()
