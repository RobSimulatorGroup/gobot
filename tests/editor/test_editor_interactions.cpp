/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include <gobot/core/config/project_setting.hpp>
#include <gobot/core/events/event.hpp>
#include <gobot/core/events/key_event.hpp>
#include <gobot/core/events/mouse_event.hpp>
#include <gobot/core/os/input.hpp>
#include <gobot/core/registration.hpp>
#include <gobot/core/io/python_script.hpp>
#include <gobot/core/io/resource.hpp>
#include <gobot/core/io/resource_format_mesh.hpp>
#include <gobot/core/io/resource_format_scene.hpp>
#include <gobot/core/io/resource_loader.hpp>
#include <gobot/core/io/resource_saver.hpp>
#include <gobot/editor/edited_scene.hpp>
#include <gobot/editor/editor.hpp>
#include <gobot/editor/editor_viewport_renderer.hpp>
#include <gobot/editor/node3d_editor.hpp>
#include <gobot/editor/imgui/inspector_panel.hpp>
#include <gobot/editor/imgui/physics_panel.hpp>
#include <gobot/editor/imgui/python_panel.hpp>
#include <gobot/editor/imgui/resource_panel.hpp>
#include <gobot/editor/imgui/scene_editor_panel.hpp>
#include <gobot/editor/imgui/scene_view_3d_panel.hpp>
#include <gobot/editor/property_inspector/editor_inspector.hpp>
#include <gobot/editor/property_inspector/editor_property_builtin.hpp>
#include <gobot/editor/property_inspector/editor_property_container.hpp>
#include <gobot/editor/property_inspector/editor_property_math.hpp>
#include <gobot/editor/property_inspector/editor_property_resource.hpp>
#include <gobot/editor/property_inspector/variant_data_model.hpp>
#include <gobot/main/engine_context.hpp>
#include <gobot/rendering/render_server.hpp>
#include <gobot/simulation/simulation_server.hpp>
#include <gobot/scene/camera_3d.hpp>
#include <gobot/scene/joint_3d.hpp>
#include <gobot/scene/light_3d.hpp>
#include <gobot/scene/link_3d.hpp>
#include <gobot/scene/mesh_instance_3d.hpp>
#include <gobot/scene/node_3d.hpp>
#include <gobot/scene/robot_3d.hpp>
#include <gobot/scene/sensor_3d.hpp>
#include <gobot/scene/terrain_3d.hpp>
#include <gobot/scene/resources/array_mesh.hpp>
#include <gobot/scene/resources/box_shape_3d.hpp>
#include <gobot/scene/resources/joint_actuator_config.hpp>
#include <gobot/scene/resources/material.hpp>
#include <gobot/scene/resources/packed_scene.hpp>
#include <gobot/scene/resources/physics_material_3d.hpp>
#include <gobot/scene/resources/primitive_mesh.hpp>
#include <gobot/scene/resources/sphere_shape_3d.hpp>
#include <gobot/scene/resources/texture.hpp>
#include <gobot/scene/scene_command.hpp>
#include <gobot/scene/scene_tree.hpp>
#include <gobot/scene/window.hpp>
#include "imgui.h"
#include "imgui_extension/icon_fonts/icons_material_design_icons.h"

namespace {

bool ContainsName(const std::vector<std::string>& names, const std::string& target) {
    return std::find(names.begin(), names.end(), target) != names.end();
}

} // namespace

TEST(TestEditorInteractions, ViewportPickingSupportsPlaneMeshAndMultiSurfaceArrayMesh) {
    auto render_server = std::make_unique<gobot::RenderServer>();
    auto* tree = gobot::Object::New<gobot::SceneTree>(false);
    tree->Initialize();
    gobot::EditorViewportRenderer renderer;

    auto* root = gobot::Object::New<gobot::Node3D>();
    root->SetName("Root");
    tree->GetRoot()->AddChild(root);

    auto* plane_node = gobot::Object::New<gobot::MeshInstance3D>();
    plane_node->SetName("FloorPlane");
    auto plane = gobot::MakeRef<gobot::PlaneMesh>();
    plane->SetSize({2.0, 2.0});
    plane_node->SetMesh(plane);
    plane_node->SetPosition({-4.0, 0.0, 0.0});
    root->AddChild(plane_node);

    auto* multi_node = gobot::Object::New<gobot::MeshInstance3D>();
    multi_node->SetName("MultiSurface");
    auto multi_mesh = gobot::MakeRef<gobot::ArrayMesh>();
    gobot::MeshSurfaceData s0;
    s0.vertices = {{-1.0, -1.0, 0.0}, {1.0, -1.0, 0.0}, {0.0, 1.0, 0.0}};
    s0.indices = {0, 1, 2};
    gobot::MeshSurfaceData s1;
    s1.vertices = {{4.0, -1.0, 0.0}, {6.0, -1.0, 0.0}, {5.0, 1.0, 0.0}};
    s1.indices = {0, 1, 2};
    multi_mesh->SetSurfaces({s0, s1});
    multi_node->SetMesh(multi_mesh);
    multi_node->SetPosition({0.0, 0.0, 0.0});
    root->AddChild(multi_node);

    gobot::Camera3D camera;
    camera.SetPerspective(60.0, 0.1, 100.0);
    camera.SetAspect(1.0);
    const ImVec2 vp_pos{0.0f, 0.0f};
    const ImVec2 vp_size{200.0f, 200.0f};
    const ImVec2 vp_center{100.0f, 100.0f};

    // Aim straight down at PlaneMesh center (-4, 0, 0)
    camera.SetViewMatrix({-4.0, 0.0, 5.0}, {-4.0, 0.0, 0.0}, {0.0, 1.0, 0.0});
    gobot::Vector3 hit_point = gobot::Vector3::Zero();
    gobot::Node* picked = renderer.PickNode(root, &camera, vp_pos, vp_size, vp_center, &hit_point, true, true);
    EXPECT_EQ(picked, plane_node);
    EXPECT_NEAR(hit_point.x(), -4.0, 1e-3);
    EXPECT_NEAR(hit_point.z(), 0.0, 1e-3);

    // Aim outside PlaneMesh bounds (-6, 0, 0)
    camera.SetViewMatrix({-6.0, 0.0, 5.0}, {-6.0, 0.0, 0.0}, {0.0, 1.0, 0.0});
    EXPECT_EQ(renderer.PickNode(root, &camera, vp_pos, vp_size, vp_center, nullptr, true, true), nullptr);

    // Aim directly at surface 1 of the multi-surface ArrayMesh at (5, 0, 0)
    camera.SetViewMatrix({5.0, 0.0, 5.0}, {5.0, 0.0, 0.0}, {0.0, 1.0, 0.0});
    picked = renderer.PickNode(root, &camera, vp_pos, vp_size, vp_center, &hit_point, true, true);
    EXPECT_EQ(picked, multi_node);
    EXPECT_NEAR(hit_point.x(), 5.0, 1e-3);

    // Aim at the empty gap between surface 0 and surface 1 at (2.5, 0, 0) with surface_only=true
    camera.SetViewMatrix({2.5, 0.0, 5.0}, {2.5, 0.0, 0.0}, {0.0, 1.0, 0.0});
    EXPECT_EQ(renderer.PickNode(root, &camera, vp_pos, vp_size, vp_center, nullptr, true, true), nullptr);

    tree->GetRoot()->RemoveChild(root);
    gobot::Object::Delete(root);
    tree->Finalize();
    gobot::Object::Delete(tree);
}

TEST(TestEditorInteractions, SceneTreeAndResourceFiltersPreserveMatchingDescendants) {
    auto* root = gobot::Object::New<gobot::Node3D>();
    root->SetName("World");
    auto* robot = gobot::Object::New<gobot::Node3D>();
    robot->SetName("Robot");
    auto* foot = gobot::Object::New<gobot::Node3D>();
    foot->SetName("LeftFootSensor");
    auto* unrelated = gobot::Object::New<gobot::Node3D>();
    unrelated->SetName("CameraRig");
    robot->AddChild(foot);
    root->AddChild(robot);
    root->AddChild(unrelated);

    EXPECT_TRUE(gobot::SceneEditorPanel::NodeOrDescendantMatchesFilter(root, "foot"));
    EXPECT_TRUE(gobot::SceneEditorPanel::NodeOrDescendantMatchesFilter(robot, "foot"));
    EXPECT_TRUE(gobot::SceneEditorPanel::NodeOrDescendantMatchesFilter(foot, "foot"));
    EXPECT_FALSE(gobot::SceneEditorPanel::NodeOrDescendantMatchesFilter(unrelated, "foot"));

    const std::filesystem::path project_dir =
            std::filesystem::temp_directory_path() / "gobot_resource_filter_unique_root_name";
    std::filesystem::remove_all(project_dir);
    std::filesystem::create_directories(project_dir / "assets" / "robots");
    std::filesystem::create_directories(project_dir / "scripts");
    { std::ofstream(project_dir / "assets" / "robots" / "arm_mesh.obj") << "# obj\n"; }
    { std::ofstream(project_dir / "scripts" / "control.py") << "# py\n"; }

    gobot::ProjectSettings project_settings;
    ASSERT_TRUE(project_settings.SetProjectPath(project_dir.string()));
    auto* panel = gobot::Object::New<gobot::ResourcePanel>();
    panel->Refresh();

    gobot::DirectoryInformation* base = panel->GetBaseProjectDirectory();
    ASSERT_NE(base, nullptr);
    // Searching by leaf file name keeps ancestor folders visible.
    EXPECT_TRUE(gobot::ResourcePanel::DirectoryOrDescendantMatchesFilter(base, "arm_mesh"));
    // Searching by the absolute project directory name does not falsely match every file.
    EXPECT_FALSE(gobot::ResourcePanel::DirectoryOrDescendantMatchesFilter(
            base, "gobot_resource_filter_unique_root_name"));

    gobot::Object::Delete(panel);
    gobot::Object::Delete(root);
    std::filesystem::remove_all(project_dir);
}

TEST(TestEditorInteractions, InspectorFilterHidesUnmatchedPropertiesAndEmptySections) {
    auto default_plugin = gobot::MakeRef<gobot::EditorInspectorDefaultPlugin>();
    gobot::EditorInspector::AddInspectorPlugin(default_plugin);

    auto* node = gobot::Object::New<gobot::Node3D>();
    node->SetName("TestNode3D");
    gobot::Variant variant(node);
    auto* inspector = gobot::Object::New<gobot::EditorInspector>(variant);

    const auto all_properties = inspector->GetVisiblePropertyNames();
    const auto all_sections = inspector->GetVisibleSectionNames();
    ASSERT_TRUE(ContainsName(all_properties, "position"));
    ASSERT_FALSE(all_sections.empty());

    inspector->SetPropertyFilter("position");
    const auto filtered_properties = inspector->GetVisiblePropertyNames();
    const auto filtered_sections = inspector->GetVisibleSectionNames();
    EXPECT_TRUE(ContainsName(filtered_properties, "position"));
    EXPECT_FALSE(ContainsName(filtered_properties, "scale"));
    EXPECT_TRUE(ContainsName(filtered_sections, "Node3D"));
    EXPECT_FALSE(ContainsName(filtered_sections, "Node"));

    // Verify the actual virtual Begin() override on EditorBuiltInProperty respects the filter.
    ImGuiContext* imgui_ctx = ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(800.0f, 600.0f);
    unsigned char* font_pixels = nullptr;
    int font_w = 0;
    int font_h = 0;
    io.Fonts->GetTexDataAsRGBA32(&font_pixels, &font_w, &font_h);
    ImGui::NewFrame();
    ImGui::Begin("InspectorFilterTest");
    bool checked_position = false;
    bool checked_scale = false;
    for (std::size_t i = 0; i < inspector->GetChildCount(); ++i) {
        auto* section = gobot::Object::PointerCastTo<gobot::EditorInspectorSection>(
                inspector->GetChild(static_cast<int>(i)));
        if (section == nullptr) {
            continue;
        }
        const bool section_visible = section->IsFilteredVisible();
        if (section->GetSectionType() == gobot::Type::get<gobot::Node3D>()) {
            EXPECT_TRUE(section_visible);
        } else {
            EXPECT_FALSE(section_visible);
        }
        if (section_visible) {
            for (std::size_t j = 0; j < section->GetChildCount(); ++j) {
                auto* prop = dynamic_cast<gobot::EditorBuiltInProperty*>(
                        section->GetChild(static_cast<int>(j)));
                if (prop == nullptr) {
                    continue;
                }
                const std::string prop_name = prop->GetPropertyName();
                if (prop_name == "position") {
                    checked_position = true;
                    const bool began = prop->Begin();
                    EXPECT_TRUE(began);
                    if (began) {
                        prop->End();
                    }
                } else if (prop_name == "scale") {
                    checked_scale = true;
                    const bool began = prop->Begin();
                    EXPECT_FALSE(began);
                    if (began) {
                        prop->End();
                    }
                }
            }
        }
    }
    ImGui::End();
    ImGui::EndFrame();
    ImGui::DestroyContext(imgui_ctx);
    EXPECT_TRUE(checked_position);
    EXPECT_TRUE(checked_scale);

    inspector->SetPropertyFilter("no_such_property_xyz");
    EXPECT_TRUE(inspector->GetVisiblePropertyNames().empty());
    EXPECT_TRUE(inspector->GetVisibleSectionNames().empty());

    inspector->SetPropertyFilter("");
    EXPECT_EQ(inspector->GetVisiblePropertyNames().size(), all_properties.size());

    gobot::Object::Delete(inspector);
    gobot::Object::Delete(node);
    gobot::EditorInspector::RemoveInspectorPlugin(default_plugin);
}

TEST(TestEditorInteractions, ResolveSelectionAfterCommandPreservesLiveNodeAndFallsBackOnDelete) {
    auto* root = gobot::Object::New<gobot::Node3D>();
    root->SetName("Root");
    auto* child = gobot::Object::New<gobot::Node3D>();
    child->SetName("Child");
    root->AddChild(child);

    const gobot::ObjectID child_id = child->GetInstanceId();
    EXPECT_EQ(gobot::Editor::ResolveSelectionAfterCommand(root, child_id), child);

    root->RemoveChild(child);
    EXPECT_EQ(gobot::Editor::ResolveSelectionAfterCommand(root, child_id), root);

    gobot::Object::Delete(child);
    EXPECT_EQ(gobot::Editor::ResolveSelectionAfterCommand(root, child_id), root);

    gobot::Object::Delete(root);
}

TEST(TestEditorInteractions, MovingReferencedMeshDirectoryUpdatesSceneAndSupportsUndo) {
#ifndef GOBOT_HAS_ASSIMP
    GTEST_SKIP() << "Assimp support is not enabled.";
#else
    const std::filesystem::path project_dir =
            std::filesystem::temp_directory_path() / "gobot_resource_move_directory_test";
    std::filesystem::remove_all(project_dir);
    std::filesystem::create_directories(project_dir / "assets" / "meshes");
    std::filesystem::create_directories(project_dir / "archive");
    std::filesystem::create_directories(project_dir / "scenes");

    gobot::ProjectSettings project_settings;
    ASSERT_TRUE(project_settings.SetProjectPath(project_dir.string()));
    auto render_server = std::make_unique<gobot::RenderServer>();

    auto scene_loader = gobot::MakeRef<gobot::ResourceFormatLoaderScene>();
    auto scene_saver = gobot::MakeRef<gobot::ResourceFormatSaverScene>();
    auto mesh_loader = gobot::MakeRef<gobot::ResourceFormatLoaderMesh>();
    auto ply_saver = gobot::MakeRef<gobot::ResourceFormatSaverPLY>();
    gobot::ResourceLoader::AddResourceFormatLoader(scene_loader, true);
    gobot::ResourceLoader::AddResourceFormatLoader(mesh_loader, true);
    gobot::ResourceSaver::AddResourceFormatSaver(scene_saver, true);
    gobot::ResourceSaver::AddResourceFormatSaver(ply_saver, true);

    // Create a mesh resource inside res://assets/meshes/part.ply
    auto source_mesh = gobot::MakeRef<gobot::ArrayMesh>();
    source_mesh->SetSurface(
            {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}},
            {0, 1, 2});
    ASSERT_TRUE(gobot::ResourceSaver::Save(source_mesh, "res://assets/meshes/part.ply"));
    auto cached_mesh = gobot::dynamic_pointer_cast<gobot::ArrayMesh>(
            gobot::ResourceLoader::Load("res://assets/meshes/part.ply",
                                        "ArrayMesh",
                                        gobot::ResourceFormatLoader::CacheMode::Reuse));
    ASSERT_TRUE(cached_mesh.IsValid());

    // Save a scene referencing res://assets/meshes/part.ply
    auto* scene_root = gobot::Object::New<gobot::Node3D>();
    scene_root->SetName("World");
    auto* mesh_node = gobot::Object::New<gobot::MeshInstance3D>();
    mesh_node->SetName("Part");
    mesh_node->SetMesh(cached_mesh);
    scene_root->AddChild(mesh_node);
    auto packed = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(packed->Pack(scene_root));
    ASSERT_TRUE(gobot::ResourceSaver::Save(packed, "res://scenes/world.jscn"));
    gobot::Object::Delete(scene_root);

    // Move parent directory res://assets/meshes into res://archive using RenameResourceFileCommand
    // and verify ResourcePanel::MoveFile validation + selection restoration.
    gobot::SceneCommandStack stack;
    ASSERT_TRUE(stack.Execute(std::make_unique<gobot::RenameResourceFileCommand>(
            "res://assets/meshes", "res://archive/meshes")));
    EXPECT_FALSE(std::filesystem::exists(project_dir / "assets" / "meshes"));
    EXPECT_TRUE(std::filesystem::exists(project_dir / "archive" / "meshes" / "part.ply"));
    EXPECT_EQ(cached_mesh->GetPath(), "res://archive/meshes/part.ply");

    // Reload scene after directory move and verify mesh resolves from moved location.
    {
        auto reloaded = gobot::dynamic_pointer_cast<gobot::PackedScene>(
                gobot::ResourceLoader::Load("res://scenes/world.jscn",
                                            "PackedScene",
                                            gobot::ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(reloaded.IsValid());
        gobot::Node* root = reloaded->Instantiate();
        ASSERT_NE(root, nullptr);
        ASSERT_EQ(root->GetChildCount(), 1);
        auto* part = gobot::Object::PointerCastTo<gobot::MeshInstance3D>(root->GetChild(0));
        ASSERT_NE(part, nullptr);
        ASSERT_TRUE(part->GetMesh().IsValid());
        EXPECT_EQ(part->GetMesh()->GetPath(), "res://archive/meshes/part.ply");
        gobot::Object::Delete(root);
    }

    // Undo directory move and verify scene reloads cleanly from original path.
    ASSERT_TRUE(stack.Undo());
    EXPECT_TRUE(std::filesystem::exists(project_dir / "assets" / "meshes" / "part.ply"));
    EXPECT_FALSE(std::filesystem::exists(project_dir / "archive" / "meshes"));
    EXPECT_EQ(cached_mesh->GetPath(), "res://assets/meshes/part.ply");
    {
        auto reloaded = gobot::dynamic_pointer_cast<gobot::PackedScene>(
                gobot::ResourceLoader::Load("res://scenes/world.jscn",
                                            "PackedScene",
                                            gobot::ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(reloaded.IsValid());
        gobot::Node* root = reloaded->Instantiate();
        ASSERT_NE(root, nullptr);
        ASSERT_EQ(root->GetChildCount(), 1);
        auto* part = gobot::Object::PointerCastTo<gobot::MeshInstance3D>(root->GetChild(0));
        ASSERT_NE(part, nullptr);
        ASSERT_TRUE(part->GetMesh().IsValid());
        EXPECT_EQ(part->GetMesh()->GetPath(), "res://assets/meshes/part.ply");
        gobot::Object::Delete(root);
    }

    // Verify ResourcePanel::MoveFile moves directory, restores selection after Refresh(),
    // and rejects moving a directory into its own descendant or overwriting existing targets.
    auto* panel = gobot::Object::New<gobot::ResourcePanel>();
    panel->Refresh();
    EXPECT_FALSE(panel->MoveFile("res://assets", "res://assets/meshes"));
    ASSERT_TRUE(panel->MoveFile("res://assets/meshes", "res://archive"));
    EXPECT_EQ(panel->GetSelectedResourceLocalPath(), "res://archive/meshes");
    EXPECT_TRUE(std::filesystem::exists(project_dir / "archive" / "meshes" / "part.ply"));

    gobot::Object::Delete(panel);
    cached_mesh.Reset();
    source_mesh.Reset();
    gobot::ResourceLoader::RemoveResourceFormatLoader(scene_loader);
    gobot::ResourceLoader::RemoveResourceFormatLoader(mesh_loader);
    gobot::ResourceSaver::RemoveResourceFormatSaver(scene_saver);
    gobot::ResourceSaver::RemoveResourceFormatSaver(ply_saver);
    std::filesystem::remove_all(project_dir);
#endif
}

TEST(TestEditorInteractions, MovingUncachedOpenSceneMeshAndActiveScenePathAndRelativeLinks) {
#ifndef GOBOT_HAS_ASSIMP
    GTEST_SKIP() << "Assimp support is not enabled.";
#else
    const std::filesystem::path project_dir =
            std::filesystem::temp_directory_path() / "gobot_resource_move_review_regressions";
    std::filesystem::remove_all(project_dir);
    std::filesystem::create_directories(project_dir / "assets" / "meshes");
    std::filesystem::create_directories(project_dir / "scenes" / "sub");
    std::filesystem::create_directories(project_dir / "scenes" / "shared");
    std::filesystem::create_directories(project_dir / "archive" / "deep");

    gobot::ProjectSettings project_settings;
    ASSERT_TRUE(project_settings.SetProjectPath(project_dir.string()));
    auto render_server = std::make_unique<gobot::RenderServer>();
    gobot::SimulationServer simulation_server;
    gobot::EngineContext context(&project_settings, &simulation_server);

    auto scene_loader = gobot::MakeRef<gobot::ResourceFormatLoaderScene>();
    auto scene_saver = gobot::MakeRef<gobot::ResourceFormatSaverScene>();
    auto mesh_loader = gobot::MakeRef<gobot::ResourceFormatLoaderMesh>();
    auto ply_saver = gobot::MakeRef<gobot::ResourceFormatSaverPLY>();
    gobot::ResourceLoader::AddResourceFormatLoader(scene_loader, true);
    gobot::ResourceLoader::AddResourceFormatLoader(mesh_loader, true);
    gobot::ResourceSaver::AddResourceFormatSaver(scene_saver, true);
    gobot::ResourceSaver::AddResourceFormatSaver(ply_saver, true);

    // 1. Save a mesh and a scene referencing it, then reload the scene with CacheMode::Ignore
    // so the open scene holds a non-cached mesh resource with its resource path intact.
    {
        auto source_mesh = gobot::MakeRef<gobot::ArrayMesh>();
        source_mesh->SetSurface({{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}}, {0, 1, 2});
        ASSERT_TRUE(gobot::ResourceSaver::Save(source_mesh, "res://assets/meshes/part.ply"));
        auto temp_mesh = gobot::dynamic_pointer_cast<gobot::ArrayMesh>(
                gobot::ResourceLoader::Load("res://assets/meshes/part.ply",
                                            "ArrayMesh",
                                            gobot::ResourceFormatLoader::CacheMode::Reuse));
        ASSERT_TRUE(temp_mesh.IsValid());
        auto* temp_root = gobot::Object::New<gobot::Node3D>();
        temp_root->SetName("World");
        auto* temp_part = gobot::Object::New<gobot::MeshInstance3D>();
        temp_part->SetName("Part");
        temp_part->SetMesh(temp_mesh);
        temp_root->AddChild(temp_part);
        auto initial_packed = gobot::MakeRef<gobot::PackedScene>();
        ASSERT_TRUE(initial_packed->Pack(temp_root));
        ASSERT_TRUE(gobot::ResourceSaver::Save(initial_packed, "res://scenes/world.jscn"));
        gobot::Object::Delete(temp_root);
    }
    ASSERT_FALSE(gobot::ResourceCache::Has("res://assets/meshes/part.ply"));

    auto ignored_scene = gobot::dynamic_pointer_cast<gobot::PackedScene>(
            gobot::ResourceLoader::Load("res://scenes/world.jscn",
                                        "PackedScene",
                                        gobot::ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(ignored_scene.IsValid());
    gobot::Node* scene_root = ignored_scene->Instantiate();
    ASSERT_NE(scene_root, nullptr);
    ASSERT_EQ(scene_root->GetChildCount(), 1);
    auto* part = gobot::Object::PointerCastTo<gobot::MeshInstance3D>(scene_root->GetChild(0));
    ASSERT_NE(part, nullptr);
    gobot::Ref<gobot::Mesh> private_mesh = part->GetMesh();
    ASSERT_TRUE(private_mesh.IsValid());
    ASSERT_EQ(private_mesh->GetPath(), "res://assets/meshes/part.ply");
    ASSERT_FALSE(gobot::ResourceCache::Has("res://assets/meshes/part.ply"));

    std::string observed_scene_path = "res://scenes/world.jscn";
    context.SetSceneChangedCallback([&]() {
        if (!context.GetScenePath().empty()) {
            observed_scene_path = context.GetScenePath();
        }
    });
    context.SetSceneRoot(scene_root, false, "res://scenes/world.jscn");

    // Move assets/meshes -> archive/meshes and re-save the open scene; saved .jscn must reference moved path.
    ASSERT_TRUE(context.ExecuteSceneCommand(std::make_unique<gobot::RenameResourceFileCommand>(
            "res://assets/meshes", "res://archive/meshes", scene_root->GetInstanceId())));
    EXPECT_EQ(private_mesh->GetPath(), "res://archive/meshes/part.ply");
    {
        auto resaved = gobot::MakeRef<gobot::PackedScene>();
        ASSERT_TRUE(resaved->Pack(scene_root));
        ASSERT_TRUE(gobot::ResourceSaver::Save(resaved, context.GetScenePath()));
        std::ifstream f(project_dir / "scenes" / "world.jscn");
        std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        EXPECT_NE(content.find("res://archive/meshes/part.ply"), std::string::npos);
        EXPECT_EQ(content.find("res://assets/meshes/part.ply"), std::string::npos);
    }

    // 2. Move the currently open scene file; EngineContext path must follow Do/Save/Undo/Redo.
    ASSERT_TRUE(context.ExecuteSceneCommand(std::make_unique<gobot::RenameResourceFileCommand>(
            "res://scenes/world.jscn", "res://archive/world.jscn", scene_root->GetInstanceId())));
    EXPECT_EQ(context.GetScenePath(), "res://archive/world.jscn");
    EXPECT_EQ(observed_scene_path, "res://archive/world.jscn");
    {
        auto resaved = gobot::MakeRef<gobot::PackedScene>();
        ASSERT_TRUE(resaved->Pack(scene_root));
        ASSERT_TRUE(gobot::ResourceSaver::Save(resaved, context.GetScenePath()));
    }
    EXPECT_FALSE(std::filesystem::exists(project_dir / "scenes" / "world.jscn"));
    EXPECT_TRUE(std::filesystem::exists(project_dir / "archive" / "world.jscn"));

    ASSERT_TRUE(context.UndoSceneCommand());
    EXPECT_EQ(context.GetScenePath(), "res://scenes/world.jscn");
    EXPECT_EQ(observed_scene_path, "res://scenes/world.jscn");
    EXPECT_TRUE(std::filesystem::exists(project_dir / "scenes" / "world.jscn"));
    EXPECT_FALSE(std::filesystem::exists(project_dir / "archive" / "world.jscn"));

    ASSERT_TRUE(context.RedoSceneCommand());
    EXPECT_EQ(context.GetScenePath(), "res://archive/world.jscn");
    EXPECT_EQ(observed_scene_path, "res://archive/world.jscn");

    // 3. Moving a scene directory preserves relative external links (e.g. ../shared/control.py) across Do and Undo.
    {
        std::ofstream(project_dir / "scenes" / "shared" / "control.py") << "# shared script\n";
        std::ofstream(project_dir / "scenes" / "sub" / "rel_scene.jscn") << R"({
    "__VERSION__": 2,
    "__META_TYPE__": "SCENE",
    "__TYPE__": "PackedScene",
    "__EXT_RESOURCES__": [
        { "__ID__": "ext_1", "__TYPE__": "PythonScript", "__PATH__": "../shared/control.py" }
    ],
    "__SUB_RESOURCES__": [],
    "__NODES__": [
        { "type": "Node3D", "name": "Root", "parent": -1, "properties": {} }
    ]
})";
    }
    gobot::SceneCommandStack rel_stack;
    ASSERT_TRUE(rel_stack.Execute(std::make_unique<gobot::RenameResourceFileCommand>(
            "res://scenes/sub", "res://archive/deep/sub")));
    {
        std::ifstream moved_in(project_dir / "archive" / "deep" / "sub" / "rel_scene.jscn");
        ASSERT_TRUE(moved_in.is_open());
        gobot::Json moved_json;
        moved_in >> moved_json;
        const std::string updated_rel = moved_json["__EXT_RESOURCES__"][0]["__PATH__"];
        const std::filesystem::path resolved =
                ((project_dir / "archive" / "deep" / "sub") / updated_rel).lexically_normal();
        EXPECT_EQ(resolved, (project_dir / "scenes" / "shared" / "control.py").lexically_normal());
    }
    ASSERT_TRUE(rel_stack.Undo());
    {
        std::ifstream undone_in(project_dir / "scenes" / "sub" / "rel_scene.jscn");
        ASSERT_TRUE(undone_in.is_open());
        gobot::Json undone_json;
        undone_in >> undone_json;
        EXPECT_EQ(undone_json["__EXT_RESOURCES__"][0]["__PATH__"], "../shared/control.py");
    }

    context.ClearScene();
    gobot::Object::Delete(scene_root);
    private_mesh.Reset();
    ignored_scene.Reset();
    gobot::ResourceLoader::RemoveResourceFormatLoader(scene_loader);
    gobot::ResourceLoader::RemoveResourceFormatLoader(mesh_loader);
    gobot::ResourceSaver::RemoveResourceFormatSaver(scene_saver);
    gobot::ResourceSaver::RemoveResourceFormatSaver(ply_saver);
    std::filesystem::remove_all(project_dir);
#endif
}

TEST(TestEditorInteractions, move_updates_external_jres_references_for_cold_reload_and_undo) {
    const auto project_dir =
            std::filesystem::temp_directory_path() /
            ("gobot-jres-move-test-" + gobot::Resource::GenerateResourceUniqueId());
    std::filesystem::create_directories(project_dir / "assets");
    std::filesystem::create_directories(project_dir / "shared");
    std::filesystem::create_directories(project_dir / "archive");

    gobot::ProjectSettings project_settings;
    ASSERT_TRUE(project_settings.SetProjectPath(project_dir.string()));

    auto render_server = std::make_unique<gobot::RenderServer>();
    auto scene_loader = gobot::MakeRef<gobot::ResourceFormatLoaderScene>();
    auto scene_saver = gobot::MakeRef<gobot::ResourceFormatSaverScene>();
    gobot::ResourceLoader::AddResourceFormatLoader(scene_loader, true);
    gobot::ResourceSaver::AddResourceFormatSaver(scene_saver, true);

    {
        auto material = gobot::MakeRef<gobot::PBRMaterial3D>();
        material->SetAlbedo({1.0f, 0.0f, 0.0f, 1.0f});
        material->SetPathWithoutCache("res://assets/red.jres");
        ASSERT_TRUE(gobot::ResourceSaver::Save(material, "res://assets/red.jres"));

        auto mesh = gobot::MakeRef<gobot::BoxMesh>();
        mesh->SetMaterial(material);
        mesh->SetPathWithoutCache("res://shared/part.jres");
        ASSERT_TRUE(gobot::ResourceSaver::Save(mesh, "res://shared/part.jres"));

        auto* root = gobot::Object::New<gobot::Node3D>();
        root->SetName("World");
        auto* part = gobot::Object::New<gobot::MeshInstance3D>();
        part->SetName("Part");
        part->SetMesh(mesh);
        root->AddChild(part);

        auto packed = gobot::MakeRef<gobot::PackedScene>();
        ASSERT_TRUE(packed->Pack(root));
        ASSERT_TRUE(gobot::ResourceSaver::Save(packed, "res://world.jscn"));
        gobot::Object::Delete(root);
    }

    auto* edited = gobot::Object::New<gobot::EditedScene>();
    ASSERT_TRUE(edited->LoadFromPath("res://world.jscn"));

    gobot::RenameResourceFileCommand move(
            "res://assets", "res://archive/assets", edited->GetRoot()->GetInstanceId());
    ASSERT_TRUE(move.Do());
    ASSERT_TRUE(edited->SaveToPath("res://world.jscn"));

    auto* part = gobot::Object::PointerCastTo<gobot::MeshInstance3D>(edited->GetRoot()->GetChild(0));
    ASSERT_NE(part, nullptr);
    auto box = gobot::dynamic_pointer_cast<gobot::BoxMesh>(part->GetMesh());
    ASSERT_TRUE(box.IsValid());
    ASSERT_TRUE(box->GetMaterial().IsValid());
    EXPECT_EQ(box->GetMaterial()->GetPath(), "res://archive/assets/red.jres");

    {
        gobot::Json stored_mesh;
        std::ifstream(project_dir / "shared" / "part.jres") >> stored_mesh;
        ASSERT_TRUE(stored_mesh.contains("__EXT_RESOURCES__"));
        ASSERT_FALSE(stored_mesh["__EXT_RESOURCES__"].empty());
        EXPECT_EQ(stored_mesh["__EXT_RESOURCES__"][0]["__PATH__"], "res://archive/assets/red.jres");
    }

    auto cold_moved = gobot::ResourceLoader::Load(
            "res://world.jscn", "PackedScene", gobot::ResourceFormatLoader::CacheMode::Ignore);
    EXPECT_TRUE(cold_moved.IsValid());
    cold_moved.Reset();

    ASSERT_TRUE(move.Undo());
    ASSERT_TRUE(edited->SaveToPath("res://world.jscn"));
    EXPECT_EQ(box->GetMaterial()->GetPath(), "res://assets/red.jres");

    {
        gobot::Json undone_mesh;
        std::ifstream(project_dir / "shared" / "part.jres") >> undone_mesh;
        ASSERT_TRUE(undone_mesh.contains("__EXT_RESOURCES__"));
        ASSERT_FALSE(undone_mesh["__EXT_RESOURCES__"].empty());
        EXPECT_EQ(undone_mesh["__EXT_RESOURCES__"][0]["__PATH__"], "res://assets/red.jres");
    }

    auto cold_undone = gobot::ResourceLoader::Load(
            "res://world.jscn", "PackedScene", gobot::ResourceFormatLoader::CacheMode::Ignore);
    EXPECT_TRUE(cold_undone.IsValid());
    cold_undone.Reset();

    box.Reset();
    gobot::Object::Delete(edited);
    gobot::ResourceLoader::RemoveResourceFormatLoader(scene_loader);
    gobot::ResourceSaver::RemoveResourceFormatSaver(scene_saver);
    std::filesystem::remove_all(project_dir);
}

TEST(TestEditorInteractions, moving_open_script_syncs_python_panel_path_across_save_undo_redo) {
    const auto project_dir =
            std::filesystem::temp_directory_path() /
            ("gobot-python-panel-move-test-" + gobot::Resource::GenerateResourceUniqueId());
    std::filesystem::create_directories(project_dir / "scripts");
    std::filesystem::create_directories(project_dir / "archive");
    {
        std::ofstream(project_dir / "scripts" / "control.py") << "print('on disk')\n";
    }

    gobot::ProjectSettings project_settings;
    ASSERT_TRUE(project_settings.SetProjectPath(project_dir.string()));

    auto render_server = std::make_unique<gobot::RenderServer>();
    gobot::SimulationServer simulation;
    auto* tree = gobot::Object::New<gobot::SceneTree>(false);
    tree->Initialize();
    auto* editor = gobot::Object::New<gobot::Editor>();
    ImGui::GetIO().IniFilename = nullptr;

    gobot::PythonPanel* python_panel = nullptr;
    for (std::size_t i = 0; i < editor->GetChildCount(); ++i) {
        if (auto* panel = gobot::Object::PointerCastTo<gobot::PythonPanel>(editor->GetChild(i))) {
            python_panel = panel;
            break;
        }
    }
    ASSERT_NE(python_panel, nullptr);

    ASSERT_TRUE(python_panel->OpenScript("res://scripts/control.py"));
    python_panel->SetEditorTextForTesting("print('unsaved edit')\n");
    const std::string draft = python_panel->GetEditorTextForTesting();
    EXPECT_TRUE(python_panel->IsScriptDirty());

    auto* resources = gobot::Object::New<gobot::ResourcePanel>();
    ASSERT_TRUE(resources->MoveFile("res://scripts/control.py", "res://archive"));
    EXPECT_EQ(python_panel->GetScriptLocalPath(), "res://archive/control.py");
    EXPECT_EQ(python_panel->GetEditorTextForTesting(), draft);
    EXPECT_TRUE(python_panel->IsScriptDirty());
    EXPECT_FALSE(python_panel->IsScriptExternallyModified());

    auto& io = ImGui::GetIO();
    io.ConfigFlags &= ~ImGuiConfigFlags_ViewportsEnable;
    io.DisplaySize = ImVec2(800, 600);
    io.DeltaTime = 1.0f / 60.0f;
    unsigned char* pixels = nullptr;
    int width = 0;
    int height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
    auto draw_panel = [&]() {
        ImGui::NewFrame();
        ImGui::SetNextWindowSize(ImVec2(760, 520));
        ImGui::SetNextWindowFocus();
        ImGui::Begin("ReviewPythonPanel");
        python_panel->OnImGuiContent();
        ImGui::End();
        ImGui::EndFrame();
    };
    draw_panel();
    io.AddKeyEvent(ImGuiMod_Ctrl, true);
    io.AddKeyEvent(ImGuiKey_S, true);
    draw_panel();
    io.AddKeyEvent(ImGuiKey_S, false);
    io.AddKeyEvent(ImGuiMod_Ctrl, false);

    EXPECT_FALSE(std::filesystem::exists(project_dir / "scripts" / "control.py"));
    {
        std::ifstream moved_script(project_dir / "archive" / "control.py");
        ASSERT_TRUE(moved_script.is_open());
        const std::string moved_text((std::istreambuf_iterator<char>(moved_script)), {});
        EXPECT_EQ(moved_text, draft);
    }

    ASSERT_TRUE(editor->GetEngineContext()->UndoSceneCommand());
    EXPECT_EQ(python_panel->GetScriptLocalPath(), "res://scripts/control.py");
    EXPECT_TRUE(std::filesystem::exists(project_dir / "scripts" / "control.py"));
    EXPECT_FALSE(std::filesystem::exists(project_dir / "archive" / "control.py"));

    ASSERT_TRUE(editor->GetEngineContext()->RedoSceneCommand());
    EXPECT_EQ(python_panel->GetScriptLocalPath(), "res://archive/control.py");
    EXPECT_TRUE(std::filesystem::exists(project_dir / "archive" / "control.py"));

    // Also verify moving the parent directory updates PythonPanel path.
    ASSERT_TRUE(resources->MoveFile("res://archive", "res://scripts"));
    EXPECT_EQ(python_panel->GetScriptLocalPath(), "res://scripts/archive/control.py");
    ASSERT_TRUE(editor->GetEngineContext()->UndoSceneCommand());
    EXPECT_EQ(python_panel->GetScriptLocalPath(), "res://archive/control.py");

    gobot::Object::Delete(resources);
    gobot::Object::Delete(editor);
    tree->Finalize();
    gobot::Object::Delete(tree);
    std::filesystem::remove_all(project_dir);
}

TEST(TestEditorInteractions, p12_property_data_model_equal_to_source_authors_override_and_undoes) {
    using namespace gobot;

    auto* src_robot = Object::New<Node3D>();
    src_robot->SetName("Robot");
    auto* src_knee = Object::New<Joint3D>();
    src_knee->SetName("Knee");
    src_knee->SetDriveStiffness(100.0);
    src_robot->AddChild(src_knee);
    auto robot_prefab = MakeRef<PackedScene>();
    ASSERT_TRUE(robot_prefab->Pack(src_robot));
    Object::Delete(src_robot);

    // 1. Headless PropertyDataModel (no Editor singleton): equal-to-source edit still creates override.
    auto* headless_world = Object::New<Node3D>();
    headless_world->SetName("HeadlessWorld");
    Node* headless_robot = robot_prefab->Instantiate();
    ASSERT_NE(headless_robot, nullptr);
    headless_robot->SetName("Robot_A");
    headless_robot->SetSceneInstance(robot_prefab);
    headless_world->AddChild(headless_robot);
    auto* headless_knee = Object::PointerCastTo<Joint3D>(headless_robot->GetNodeOrNull(NodePath("Knee")));
    ASSERT_NE(headless_knee, nullptr);
    ASSERT_FALSE(headless_robot->HasPropertyOverride(NodePath("Knee"), "drive_stiffness"));

    {
        Variant knee_var(headless_knee);
        VariantCache cache(knee_var);
        const Property stiffness_prop = headless_knee->GetType().get_property("drive_stiffness");
        ASSERT_TRUE(stiffness_prop.is_valid());
        PropertyDataModel model(cache, stiffness_prop);
        ASSERT_TRUE(model.SetValue(Variant(100.0)));
        EXPECT_TRUE(headless_robot->HasPropertyOverride(NodePath("Knee"), "drive_stiffness"));
        EXPECT_DOUBLE_EQ(headless_knee->GetDriveStiffness(), 100.0);
    }
    Object::Delete(headless_world);

    // 2. Editor-backed PropertyDataModel: equal-to-source edit creates an undoable command; repeated equal edit is no-op.
    ProjectSettings settings;
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    ASSERT_NE(editor->GetEditedSceneRoot(), nullptr);
    ASSERT_NE(editor->GetEngineContext(), nullptr);

    Node* robot = robot_prefab->Instantiate();
    ASSERT_NE(robot, nullptr);
    robot->SetName("Robot_A");
    robot->SetSceneInstance(robot_prefab);
    editor->GetEditedSceneRoot()->AddChild(robot);
    auto* context = editor->GetEngineContext();

    auto* knee = Object::PointerCastTo<Joint3D>(robot->GetNodeOrNull(NodePath("Knee")));
    ASSERT_NE(knee, nullptr);
    ASSERT_FALSE(robot->HasPropertyOverride(NodePath("Knee"), "drive_stiffness"));

    {
        Variant knee_var(knee);
        VariantCache cache(knee_var);
        const Property stiffness_prop = knee->GetType().get_property("drive_stiffness");
        ASSERT_TRUE(stiffness_prop.is_valid());
        PropertyDataModel model(cache, stiffness_prop);

        ASSERT_TRUE(model.SetValue(Variant(100.0)));
        EXPECT_TRUE(robot->HasPropertyOverride(NodePath("Knee"), "drive_stiffness"));
        const std::size_t version_after_author = context->GetSceneCommandVersion();

        // Already overridden with 100.0 -> setting 100.0 again does not push a duplicate command.
        ASSERT_TRUE(model.SetValue(Variant(100.0)));
        EXPECT_EQ(context->GetSceneCommandVersion(), version_after_author);

        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_FALSE(robot->HasPropertyOverride(NodePath("Knee"), "drive_stiffness"));

        ASSERT_TRUE(context->RedoSceneCommand());
        EXPECT_TRUE(robot->HasPropertyOverride(NodePath("Knee"), "drive_stiffness"));
    }

    // 3. PropertyDataModel blocks renaming inherited nodes and allows replacing a Rejected override with source value.
    {
        Variant knee_var(knee);
        VariantCache cache(knee_var);
        const Property name_prop = knee->GetType().get_property("name");
        ASSERT_TRUE(name_prop.is_valid());
        PropertyDataModel name_model(cache, name_prop);
        EXPECT_FALSE(name_model.SetValue(Variant(std::string("RenamedKnee"))));
        EXPECT_EQ(knee->GetName(), "Knee");
    }

    SceneState::NodeData rejected_data;
    rejected_data.parent = -1;
    rejected_data.name = "Robot_Rejected";
    rejected_data.type = "Node3D";
    rejected_data.instance = robot_prefab;
    rejected_data.overrides.push_back({NodePath("Knee"), "drive_stiffness", Variant(-5.0)});
    auto rejected_world = MakeRef<PackedScene>();
    rejected_world->GetState()->AddNode(rejected_data);
    Node* rejected_robot = rejected_world->Instantiate();
    ASSERT_NE(rejected_robot, nullptr);
    editor->GetEditedSceneRoot()->AddChild(rejected_robot);
    auto* rejected_knee = Object::PointerCastTo<Joint3D>(rejected_robot->GetNodeOrNull(NodePath("Knee")));
    ASSERT_NE(rejected_knee, nullptr);
    ASSERT_DOUBLE_EQ(rejected_knee->GetDriveStiffness(), 100.0);

    {
        Variant knee_var(rejected_knee);
        VariantCache cache(knee_var);
        const Property stiffness_prop = rejected_knee->GetType().get_property("drive_stiffness");
        ASSERT_TRUE(stiffness_prop.is_valid());
        PropertyDataModel stiffness_model(cache, stiffness_prop);

        // Live value is already 100.0, but override is Rejected (-5.0); setting 100.0 replaces it cleanly.
        ASSERT_TRUE(stiffness_model.SetValue(Variant(100.0)));
        PropertyOverride record;
        ASSERT_TRUE(rejected_robot->TryGetPropertyOverrideRecord(NodePath("Knee"), "drive_stiffness", &record));
        EXPECT_EQ(record.status, PropertyOverrideStatus::Applied);
        EXPECT_DOUBLE_EQ(record.value.convert<double>(), 100.0);

        ASSERT_TRUE(context->UndoSceneCommand());
        ASSERT_TRUE(rejected_robot->TryGetPropertyOverrideRecord(NodePath("Knee"), "drive_stiffness", &record));
        EXPECT_EQ(record.status, PropertyOverrideStatus::Rejected);
        EXPECT_DOUBLE_EQ(record.value.convert<double>(), -5.0);
        EXPECT_DOUBLE_EQ(rejected_knee->GetDriveStiffness(), 100.0);
    }

    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
}

TEST(TestEditorInteractions, p12g_inspector_locks_joint_and_driven_child_transforms_in_motion_mode) {
    using namespace gobot;

    ProjectSettings settings;
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    ASSERT_NE(editor->GetEditedSceneRoot(), nullptr);
    ASSERT_NE(editor->GetEngineContext(), nullptr);

    auto* src_robot = Object::New<Robot3D>();
    src_robot->SetName("Robot");
    auto* src_slider = Object::New<Joint3D>();
    src_slider->SetName("Slider");
    src_slider->SetJointType(JointType::Prismatic);
    src_slider->SetAxis(Vector3(1.0, 0.0, 0.0));
    src_slider->SetLowerLimit(0.0);
    src_slider->SetUpperLimit(10.0);
    src_robot->AddChild(src_slider);
    auto* src_link = Object::New<Link3D>();
    src_link->SetName("Link");
    src_slider->AddChild(src_link);

    auto asset = MakeRef<PackedScene>();
    ASSERT_TRUE(asset->Pack(src_robot));
    Object::Delete(src_robot);

    auto* robot = Object::PointerCastTo<Robot3D>(asset->Instantiate());
    ASSERT_NE(robot, nullptr);
    robot->SetSceneInstance(asset);
    editor->GetEditedSceneRoot()->AddChild(robot);

    auto* slider = Object::PointerCastTo<Joint3D>(robot->GetNodeOrNull(NodePath("Slider")));
    auto* link = Object::PointerCastTo<Link3D>(robot->GetNodeOrNull(NodePath("Slider/Link")));
    ASSERT_NE(slider, nullptr);
    ASSERT_NE(link, nullptr);

    Variant robot_var(robot);
    VariantCache robot_cache(robot_var);
    PropertyDataModel robot_pos(robot_cache, robot->GetType().get_property("position"));
    PropertyDataModel robot_mode(robot_cache, robot->GetType().get_property("mode"));

    Variant slider_var(slider);
    VariantCache slider_cache(slider_var);
    PropertyDataModel slider_pos(slider_cache, slider->GetType().get_property("position"));
    PropertyDataModel slider_q(slider_cache, slider->GetType().get_property("joint_position"));
    PropertyDataModel slider_axis(slider_cache, slider->GetType().get_property("axis"));

    Variant link_var(link);
    VariantCache link_cache(link_var);
    PropertyDataModel link_pos(link_cache, link->GetType().get_property("position"));
    PropertyDataModel link_rot(link_cache, link->GetType().get_property("rotation_degrees"));
    PropertyDataModel link_scale(link_cache, link->GetType().get_property("scale"));
    PropertyDataModel link_mass(link_cache, link->GetType().get_property("mass"));

    // Assembly mode: transforms are editable.
    EXPECT_FALSE(slider_pos.IsPropertyReadOnly());
    EXPECT_FALSE(link_pos.IsPropertyReadOnly());
    EXPECT_FALSE(link_rot.IsPropertyReadOnly());
    EXPECT_FALSE(link_scale.IsPropertyReadOnly());
    ASSERT_TRUE(link_pos.SetValue(Variant(Vector3(1.0, 0.0, 0.0))));
    EXPECT_TRUE(link->GetPosition().isApprox(Vector3(1.0, 0.0, 0.0), 1.0e-5));

    // Motion mode: Joint3D and driven child assembly transforms become read-only and reject writes.
    ASSERT_TRUE(robot_mode.SetValue(Variant(RobotMode::Motion)));
    ASSERT_TRUE(slider_q.SetValue(Variant(2.0)));
    ASSERT_TRUE(link->GetPosition().isApprox(Vector3(3.0, 0.0, 0.0), 1.0e-5));

    EXPECT_TRUE(slider_pos.IsPropertyReadOnly());
    EXPECT_TRUE(link_pos.IsPropertyReadOnly());
    EXPECT_TRUE(link_rot.IsPropertyReadOnly());
    EXPECT_TRUE(link_scale.IsPropertyReadOnly());
    EXPECT_FALSE(robot_pos.IsPropertyReadOnly());
    EXPECT_FALSE(slider_q.IsPropertyReadOnly());
    EXPECT_FALSE(slider_axis.IsPropertyReadOnly());
    EXPECT_FALSE(link_mass.IsPropertyReadOnly());

    EXPECT_FALSE(slider_pos.SetValue(Variant(Vector3(4.0, 0.0, 0.0))));
    EXPECT_FALSE(link_pos.SetValue(Variant(Vector3(9.0, 0.0, 0.0))));
    EXPECT_FALSE(link_rot.SetValue(Variant(Vector3(0.0, 0.0, 30.0))));
    EXPECT_FALSE(link_scale.SetValue(Variant(Vector3(2.0, 2.0, 2.0))));
    EXPECT_TRUE(slider->GetPosition().isApprox(Vector3(0.0, 0.0, 0.0), 1.0e-5));
    EXPECT_TRUE(link->GetPosition().isApprox(Vector3(3.0, 0.0, 0.0), 1.0e-5));

    // Robot root position, joint axis, and link mass stay editable in Motion mode.
    ASSERT_TRUE(robot_pos.SetValue(Variant(Vector3(2.0, 0.0, 0.0))));
    ASSERT_TRUE(slider_axis.SetValue(Variant(Vector3(0.0, 1.0, 0.0))));
    ASSERT_TRUE(link_mass.SetValue(Variant(5.0)));
    EXPECT_TRUE(robot->GetPosition().isApprox(Vector3(2.0, 0.0, 0.0), 1.0e-5));
    EXPECT_TRUE(link->GetPosition().isApprox(Vector3(1.0, 2.0, 0.0), 1.0e-5));
    EXPECT_DOUBLE_EQ(link->GetMass(), 5.0);

    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
}

TEST(TestEditorInteractions, p13a_scene_tree_instance_expansion_selection_badges_and_guards) {
    using namespace gobot;

    ProjectSettings settings;
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    ASSERT_NE(editor->GetEditedSceneRoot(), nullptr);

    // Nested Hand prefab inside Robot prefab.
    auto* hand_src = Object::New<Node3D>();
    hand_src->SetName("Hand");
    auto* finger_src = Object::New<Joint3D>();
    finger_src->SetName("FingerJoint");
    hand_src->AddChild(finger_src);
    auto hand_prefab = MakeRef<PackedScene>();
    ASSERT_TRUE(hand_prefab->Pack(hand_src));
    hand_prefab->SetPath("res://hand.jscn", true);
    Object::Delete(hand_src);

    auto* robot_src = Object::New<Robot3D>();
    robot_src->SetName("Robot");
    auto* knee_src = Object::New<Joint3D>();
    knee_src->SetName("LeftKneeJoint");
    knee_src->SetDriveStiffness(100.0);
    robot_src->AddChild(knee_src);
    Node* hand_inst = hand_prefab->Instantiate();
    ASSERT_NE(hand_inst, nullptr);
    hand_inst->SetSceneInstance(hand_prefab);
    robot_src->AddChild(hand_inst);
    auto robot_prefab = MakeRef<PackedScene>();
    ASSERT_TRUE(robot_prefab->Pack(robot_src));
    robot_prefab->SetPath("res://robot.jscn", true);
    Object::Delete(robot_src);

    // Build World with Robot_A (overrides + unresolved warning) and Robot_B.
    SceneState::NodeData robot_a_data;
    robot_a_data.type = "Robot3D";
    robot_a_data.name = "Robot_A";
    robot_a_data.parent = -1;
    robot_a_data.instance = robot_prefab;
    robot_a_data.overrides.push_back({NodePath("."), "position", Variant(Vector3(2.0, 0.0, 0.0))});
    robot_a_data.overrides.push_back({NodePath("LeftKneeJoint"), "drive_stiffness", Variant(80.0)});
    robot_a_data.overrides.push_back({
            NodePath("MissingJoint"), "drive_stiffness", Variant(), Json(50.0), PropertyOverrideStatus::Unresolved});
    auto robot_a_scene = MakeRef<PackedScene>();
    robot_a_scene->GetState()->AddNode(robot_a_data);

    Node* robot_a = robot_a_scene->Instantiate();
    Node* robot_b = robot_prefab->Instantiate();
    ASSERT_NE(robot_a, nullptr);
    ASSERT_NE(robot_b, nullptr);
    robot_b->SetName("Robot_B");
    robot_b->SetSceneInstance(robot_prefab);
    Node* world = editor->GetEditedSceneRoot();
    world->AddChild(robot_a);
    world->AddChild(robot_b);

    Node* knee_a = robot_a->GetNodeOrNull(NodePath("LeftKneeJoint"));
    Node* hand_a = robot_a->GetNodeOrNull(NodePath("Hand"));
    Node* finger_a = robot_a->GetNodeOrNull(NodePath("Hand/FingerJoint"));
    Node* knee_b = robot_b->GetNodeOrNull(NodePath("LeftKneeJoint"));
    ASSERT_NE(knee_a, nullptr);
    ASSERT_NE(hand_a, nullptr);
    ASSERT_NE(finger_a, nullptr);
    ASSERT_NE(knee_b, nullptr);

    // 1. SceneTree filter penetrates scene instances to locate inherited joints.
    EXPECT_TRUE(SceneEditorPanel::NodeOrDescendantMatchesFilter(world, "leftknee"));
    EXPECT_TRUE(SceneEditorPanel::NodeOrDescendantMatchesFilter(robot_a, "finger"));
    EXPECT_FALSE(SceneEditorPanel::NodeOrDescendantMatchesFilter(robot_a, "nonexistent_node"));

    // 2. Editor::SetSelected selects exact inherited descendants without folding back to the instance root.
    editor->SetSelected(knee_a);
    EXPECT_EQ(editor->GetSelected(), knee_a);
    editor->SetSelected(finger_a);
    EXPECT_EQ(editor->GetSelected(), finger_a);

    // 3. Two-stage viewport pick policy:
    //    - From outside Robot_A, picking knee_a or finger_a selects outermost instance root Robot_A.
    EXPECT_EQ(Editor::ResolveViewportPickSelection(knee_a, nullptr, world), robot_a);
    EXPECT_EQ(Editor::ResolveViewportPickSelection(finger_a, world, world), robot_a);
    EXPECT_EQ(Editor::ResolveViewportPickSelection(knee_a, robot_b, world), robot_a);
    //    - Once Robot_A (or a descendant of Robot_A) is already selected, picking selects the actual node.
    EXPECT_EQ(Editor::ResolveViewportPickSelection(knee_a, robot_a, world), knee_a);
    EXPECT_EQ(Editor::ResolveViewportPickSelection(finger_a, knee_a, world), finger_a);
    //    - Clicking a different robot folds to that other robot's outermost root first.
    EXPECT_EQ(Editor::ResolveViewportPickSelection(knee_b, knee_a, world), robot_b);

    // 4. Display metadata (badges and override counts).
    const SceneTreeNodeDisplayInfo robot_a_info = SceneEditorPanel::DescribeNode(robot_a, world);
    EXPECT_TRUE(robot_a_info.is_instance_root);
    EXPECT_TRUE(robot_a_info.is_outermost_instance_root);
    EXPECT_FALSE(robot_a_info.is_inherited);
    EXPECT_EQ(robot_a_info.direct_override_count, 1u);
    EXPECT_EQ(robot_a_info.subtree_override_count, 2u);
    EXPECT_EQ(robot_a_info.unresolved_override_count, 1u);
    EXPECT_EQ(robot_a_info.source_scene_path, "res://robot.jscn");

    const SceneTreeNodeDisplayInfo knee_a_info = SceneEditorPanel::DescribeNode(knee_a, world);
    EXPECT_FALSE(knee_a_info.is_instance_root);
    EXPECT_TRUE(knee_a_info.is_inherited);
    EXPECT_EQ(knee_a_info.direct_override_count, 1u);
    EXPECT_EQ(knee_a_info.relative_override_path, "LeftKneeJoint");

    const SceneTreeNodeDisplayInfo hand_a_info = SceneEditorPanel::DescribeNode(hand_a, world);
    EXPECT_TRUE(hand_a_info.is_instance_root);
    EXPECT_FALSE(hand_a_info.is_outermost_instance_root);
    EXPECT_TRUE(hand_a_info.is_inherited);

    // 5. Structural read-only guards: outermost root can rename/delete (not add child); inherited cannot rename/delete/add child.
    EXPECT_TRUE(SceneEditorPanel::CanRenameNode(robot_a, world, false));
    EXPECT_TRUE(SceneEditorPanel::CanDeleteNode(robot_a, world, false));
    EXPECT_FALSE(SceneEditorPanel::CanAddChildToNode(robot_a, world, false));

    EXPECT_FALSE(SceneEditorPanel::CanRenameNode(knee_a, world, false));
    EXPECT_FALSE(SceneEditorPanel::CanDeleteNode(knee_a, world, false));
    EXPECT_FALSE(SceneEditorPanel::CanAddChildToNode(knee_a, world, false));

    EXPECT_FALSE(SceneEditorPanel::CanRenameNode(hand_a, world, false));
    EXPECT_FALSE(SceneEditorPanel::CanDeleteNode(hand_a, world, false));
    EXPECT_FALSE(SceneEditorPanel::CanAddChildToNode(hand_a, world, false));

    // Plain Motion Robot3D and its non-driven BaseLink allow auxiliary children, while a locked Joint3D (and its driven subtree) do not.
    auto* plain_robot = Object::New<Robot3D>();
    plain_robot->SetName("PlainRobot");
    auto* plain_base_link = Object::New<Link3D>();
    plain_base_link->SetName("PlainBaseLink");
    plain_robot->AddChild(plain_base_link);
    auto* plain_joint = Object::New<Joint3D>();
    plain_joint->SetName("PlainSlider");
    plain_joint->SetJointType(JointType::Prismatic);
    plain_joint->SetAxis(Vector3(1.0, 0.0, 0.0));
    auto* plain_link = Object::New<Link3D>();
    plain_link->SetName("PlainLink");
    plain_joint->AddChild(plain_link);
    plain_robot->AddChild(plain_joint);
    world->AddChild(plain_robot);
    plain_robot->SetMode(RobotMode::Motion);
    plain_joint->SetJointPosition(1.5);
    EXPECT_TRUE(SceneEditorPanel::CanAddChildToNode(plain_robot, world, false));
    EXPECT_TRUE(SceneEditorPanel::CanAddChildToNode(plain_base_link, world, false));
    EXPECT_FALSE(SceneEditorPanel::CanAddChildToNode(plain_joint, world, false));
    EXPECT_FALSE(SceneEditorPanel::CanAddChildToNode(plain_link, world, false));

    // Inspector top name property is read-only for inherited descendants and writable for outermost instance root.
    {
        Variant knee_var(knee_a);
        VariantCache knee_cache(knee_var);
        PropertyDataModel knee_name(knee_cache, knee_a->GetType().get_property("name"));
        EXPECT_TRUE(knee_name.IsPropertyReadOnly());

        Variant robot_var(robot_a);
        VariantCache robot_cache(robot_var);
        PropertyDataModel robot_name(robot_cache, robot_a->GetType().get_property("name"));
        EXPECT_FALSE(robot_name.IsPropertyReadOnly());
    }

    // 6. Headless ImGui draw of SceneEditorPanel with expanded instance and badges succeeds cleanly.
    {
        auto* panel = Object::New<SceneEditorPanel>();
        ImGuiIO& io = ImGui::GetIO();
        io.DisplaySize = ImVec2(800.0f, 600.0f);
        unsigned char* font_pixels = nullptr;
        int font_w = 0;
        int font_h = 0;
        io.Fonts->GetTexDataAsRGBA32(&font_pixels, &font_w, &font_h);

        editor->SetSelected(knee_a);
        ImGui::NewFrame();
        ImGui::Begin("P13aSceneTreeRenderTest");
        panel->DrawNode(world);
        ImGui::End();
        ImGui::EndFrame();
        Object::Delete(panel);
    }

    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
}

TEST(TestEditorInteractions, p13b_inspector_property_provenance_revert_to_source_and_reset_to_default) {
    using namespace gobot;

    ProjectSettings settings;
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    auto* context = editor->GetEngineContext();
    Node* world = editor->GetEditedSceneRoot();
    ASSERT_NE(context, nullptr);
    ASSERT_NE(world, nullptr);

    // 1. Plain non-instance node: ClassDefault -> ModifiedFromDefault -> ResetToDefault + Undo/Redo.
    auto* plain_joint = Object::New<Joint3D>();
    plain_joint->SetName("PlainJoint");
    world->AddChild(plain_joint);
    const double default_stiffness = plain_joint->GetDriveStiffness();
    const auto joint_defaults = PropertyDataModel::CollectDefaultPropertyValues(plain_joint->GetType());
    {
        Variant var(plain_joint);
        VariantCache cache(var);
        PropertyDataModel model(cache, plain_joint->GetType().get_property("drive_stiffness"), &joint_defaults);

        auto info = model.GetProvenanceInfo();
        EXPECT_EQ(info.provenance, PropertyProvenance::ClassDefault);
        EXPECT_FALSE(info.can_reset_to_default);
        EXPECT_FALSE(info.can_revert_to_source);

        ASSERT_TRUE(model.SetValue(Variant(default_stiffness + 45.0)));
        info = model.GetProvenanceInfo();
        EXPECT_EQ(info.provenance, PropertyProvenance::ModifiedFromDefault);
        EXPECT_TRUE(info.can_reset_to_default);

        ASSERT_TRUE(model.ResetToDefault());
        EXPECT_DOUBLE_EQ(plain_joint->GetDriveStiffness(), default_stiffness);
        EXPECT_EQ(model.GetProvenanceInfo().provenance, PropertyProvenance::ClassDefault);

        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_DOUBLE_EQ(plain_joint->GetDriveStiffness(), default_stiffness + 45.0);
        EXPECT_EQ(model.GetProvenanceInfo().provenance, PropertyProvenance::ModifiedFromDefault);
    }

    // 2. Scene instance node: InheritedValue, equal-to-source AuthoredOverride, ResetToDefault vs RevertToSource, Motion lock, RejectedOverride.
    auto* src_robot = Object::New<Robot3D>();
    src_robot->SetName("Bot");
    auto* src_slider = Object::New<Joint3D>();
    src_slider->SetName("Slider");
    src_slider->SetJointType(JointType::Prismatic);
    src_slider->SetAxis(Vector3(1.0, 0.0, 0.0));
    src_slider->SetLowerLimit(0.0);
    src_slider->SetUpperLimit(10.0);
    src_slider->SetDriveStiffness(default_stiffness + 100.0);
    auto* src_link = Object::New<Link3D>();
    src_link->SetName("Link");
    src_slider->AddChild(src_link);
    src_robot->AddChild(src_slider);
    auto asset = MakeRef<PackedScene>();
    ASSERT_TRUE(asset->Pack(src_robot));
    Object::Delete(src_robot);

    SceneState::NodeData bot_data;
    bot_data.type = "Robot3D";
    bot_data.name = "Bot_A";
    bot_data.parent = -1;
    bot_data.instance = asset;
    bot_data.overrides.push_back({NodePath("Slider"), "drive_damping", Variant(-3.0)}); // Rejected
    auto bot_world = MakeRef<PackedScene>();
    bot_world->GetState()->AddNode(bot_data);
    Node* bot = bot_world->Instantiate();
    ASSERT_NE(bot, nullptr);
    world->AddChild(bot);

    auto* slider = Object::PointerCastTo<Joint3D>(bot->GetNodeOrNull(NodePath("Slider")));
    auto* link = Object::PointerCastTo<Link3D>(bot->GetNodeOrNull(NodePath("Slider/Link")));
    ASSERT_NE(slider, nullptr);
    ASSERT_NE(link, nullptr);

    {
        Variant slider_var(slider);
        VariantCache slider_cache(slider_var);
        PropertyDataModel stiffness_model(
                slider_cache, slider->GetType().get_property("drive_stiffness"), &joint_defaults);

        // Inherited non-default value from source asset.
        auto info = stiffness_model.GetProvenanceInfo();
        EXPECT_EQ(info.provenance, PropertyProvenance::InheritedValue);
        EXPECT_FALSE(info.can_revert_to_source);
        EXPECT_TRUE(info.can_reset_to_default);

        // Explicitly authoring the exact same value as source MUST classify as AuthoredOverride.
        ASSERT_TRUE(stiffness_model.SetValue(Variant(default_stiffness + 100.0)));
        info = stiffness_model.GetProvenanceInfo();
        EXPECT_EQ(info.provenance, PropertyProvenance::AuthoredOverride);
        EXPECT_TRUE(info.can_revert_to_source);

        // Revert to Source clears the equal-to-source override; Undo restores it.
        ASSERT_TRUE(stiffness_model.RevertToSource());
        EXPECT_FALSE(bot->HasPropertyOverride(NodePath("Slider"), "drive_stiffness"));
        EXPECT_EQ(stiffness_model.GetProvenanceInfo().provenance, PropertyProvenance::InheritedValue);
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_TRUE(bot->HasPropertyOverride(NodePath("Slider"), "drive_stiffness"));
        EXPECT_EQ(stiffness_model.GetProvenanceInfo().provenance, PropertyProvenance::AuthoredOverride);

        // Reset to Default writes the class default as an AuthoredOverride; Revert to Source returns to 100.
        ASSERT_TRUE(stiffness_model.ResetToDefault());
        EXPECT_DOUBLE_EQ(slider->GetDriveStiffness(), default_stiffness);
        EXPECT_EQ(stiffness_model.GetProvenanceInfo().provenance, PropertyProvenance::AuthoredOverride);
        ASSERT_TRUE(stiffness_model.RevertToSource());
        EXPECT_DOUBLE_EQ(slider->GetDriveStiffness(), default_stiffness + 100.0);
        EXPECT_EQ(stiffness_model.GetProvenanceInfo().provenance, PropertyProvenance::InheritedValue);

        // Rejected override classifies as RejectedOverride and RevertToSource clears it with Undo fidelity.
        PropertyDataModel damping_model(
                slider_cache, slider->GetType().get_property("drive_damping"), &joint_defaults);
        auto damping_info = damping_model.GetProvenanceInfo();
        EXPECT_EQ(damping_info.provenance, PropertyProvenance::RejectedOverride);
        EXPECT_TRUE(damping_info.can_revert_to_source);
        ASSERT_TRUE(damping_model.RevertToSource());
        EXPECT_FALSE(bot->HasPropertyOverride(NodePath("Slider"), "drive_damping"));
        ASSERT_TRUE(context->UndoSceneCommand());
        PropertyOverride restored_rej;
        ASSERT_TRUE(bot->TryGetPropertyOverrideRecord(NodePath("Slider"), "drive_damping", &restored_rej));
        EXPECT_EQ(restored_rej.status, PropertyOverrideStatus::Rejected);
    }

    // Motion mode disables RevertToSource on locked Link.position override while preserving provenance.
    {
        Variant link_var(link);
        VariantCache link_cache(link_var);
        PropertyDataModel link_pos(link_cache, link->GetType().get_property("position"));
        ASSERT_TRUE(link_pos.SetValue(Variant(Vector3(3.0, 0.0, 0.0))));

        Variant bot_var(bot);
        VariantCache bot_cache(bot_var);
        PropertyDataModel bot_mode(bot_cache, bot->GetType().get_property("mode"));
        ASSERT_TRUE(bot_mode.SetValue(Variant(RobotMode::Motion)));
        Variant slider_var(slider);
        VariantCache slider_cache(slider_var);
        PropertyDataModel slider_q(slider_cache, slider->GetType().get_property("joint_position"));
        ASSERT_TRUE(slider_q.SetValue(Variant(2.0)));

        const auto locked_info = link_pos.GetProvenanceInfo();
        EXPECT_EQ(locked_info.provenance, PropertyProvenance::AuthoredOverride);
        EXPECT_FALSE(locked_info.can_revert_to_source);
        EXPECT_FALSE(locked_info.can_reset_to_default);
        EXPECT_FALSE(locked_info.disabled_reason.empty());
        EXPECT_FALSE(link_pos.RevertToSource());
        EXPECT_TRUE(bot->HasPropertyOverride(NodePath("Slider/Link"), "position"));
    }

    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
}

TEST(TestEditorInteractions, p13c_resource_make_unique_and_shared_subfield_lock) {
    using namespace gobot;

    const std::filesystem::path temp_dir =
            std::filesystem::temp_directory_path() / "gobot_p13c_make_unique_test";
    std::filesystem::remove_all(temp_dir);
    std::filesystem::create_directories(temp_dir);

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(temp_dir.string()));
    RenderServer render_server;
    SimulationServer simulation;
    auto scene_loader = MakeRef<ResourceFormatLoaderScene>();
    auto scene_saver = MakeRef<ResourceFormatSaverScene>();
    ResourceLoader::AddResourceFormatLoader(scene_loader, true);
    ResourceSaver::AddResourceFormatSaver(scene_saver, true);
    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    auto* context = editor->GetEngineContext();
    Node* world = editor->GetEditedSceneRoot();

    // Source robot asset with shared built-in material (with built-in albedo texture) and actuator_config.
    auto src_mat = MakeRef<PBRMaterial3D>();
    src_mat->SetAlbedo(Color(0.2f, 0.3f, 0.8f, 1.0f));
    src_mat->SetAlbedoTexture(MakeRef<Texture2D>());
    auto src_actuator = MakeRef<JointActuatorConfig>();
    src_actuator->SetStrengthScale(1.0);

    auto* src_robot = Object::New<Robot3D>();
    src_robot->SetName("Robot");
    auto* src_mesh = Object::New<MeshInstance3D>();
    src_mesh->SetName("BodyMesh");
    src_mesh->SetMaterial(src_mat);
    auto* src_knee = Object::New<Joint3D>();
    src_knee->SetName("Knee");
    src_knee->SetActuatorConfig(src_actuator);
    src_robot->AddChild(src_mesh);
    src_robot->AddChild(src_knee);

    auto robot_asset = MakeRef<PackedScene>();
    ASSERT_TRUE(robot_asset->Pack(src_robot));
    ASSERT_TRUE(ResourceSaver::Save(robot_asset, "res://robot.jscn"));
    Object::Delete(src_robot);
    robot_asset = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load("res://robot.jscn", "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(robot_asset.IsValid());

    Node* robot_a = robot_asset->Instantiate();
    Node* robot_b = robot_asset->Instantiate();
    ASSERT_NE(robot_a, nullptr);
    ASSERT_NE(robot_b, nullptr);
    robot_a->SetName("Robot_A");
    robot_b->SetName("Robot_B");
    robot_a->SetSceneInstance(robot_asset);
    robot_b->SetSceneInstance(robot_asset);
    world->AddChild(robot_a);
    world->AddChild(robot_b);

    auto* mesh_a = Object::PointerCastTo<MeshInstance3D>(robot_a->GetNodeOrNull(NodePath("BodyMesh")));
    auto* mesh_b = Object::PointerCastTo<MeshInstance3D>(robot_b->GetNodeOrNull(NodePath("BodyMesh")));
    auto* knee_a = Object::PointerCastTo<Joint3D>(robot_a->GetNodeOrNull(NodePath("Knee")));
    auto* knee_b = Object::PointerCastTo<Joint3D>(robot_b->GetNodeOrNull(NodePath("Knee")));
    ASSERT_NE(mesh_a, nullptr);
    ASSERT_NE(mesh_b, nullptr);
    ASSERT_NE(knee_a, nullptr);
    ASSERT_NE(knee_b, nullptr);

    // 1. Inherited resources without override are detected as shared, while parent property slot remains writable.
    const auto inherited_mat_sharing = EditorPropertyResource::InspectResourceSharing(
            mesh_a->GetMaterial().Get(), mesh_a, "material", world);
    EXPECT_TRUE(inherited_mat_sharing.is_shared);
    EXPECT_TRUE(inherited_mat_sharing.is_inherited_without_override);

    Variant mesh_a_var(mesh_a);
    VariantCache mesh_a_cache(mesh_a_var);
    PropertyDataModel mat_a_model(mesh_a_cache, mesh_a->GetType().get_property("material"));
    EXPECT_FALSE(mat_a_model.IsPropertyReadOnly());
    EXPECT_TRUE(EditorPropertyResource::CanMakeUnique(&mat_a_model));

    Variant knee_a_var(knee_a);
    VariantCache knee_a_cache(knee_a_var);
    PropertyDataModel act_a_model(knee_a_cache, knee_a->GetType().get_property("actuator_config"));
    EXPECT_TRUE(EditorPropertyResource::CanMakeUnique(&act_a_model));

    // 2. Make Unique on Robot_A's material and actuator_config isolates them and unlocks sub-fields.
    const Material* orig_mat_ptr = mesh_a->GetMaterial().Get();
    const JointActuatorConfig* orig_act_ptr = knee_a->GetActuatorConfig().Get();
    ASSERT_TRUE(EditorPropertyResource::MakeUnique(&mat_a_model));
    ASSERT_TRUE(EditorPropertyResource::MakeUnique(&act_a_model));

    ASSERT_TRUE(mesh_a->GetMaterial().IsValid());
    EXPECT_NE(mesh_a->GetMaterial().Get(), orig_mat_ptr);
    EXPECT_EQ(mesh_b->GetMaterial().Get(), orig_mat_ptr);
    EXPECT_TRUE(robot_a->HasPropertyOverride(NodePath("BodyMesh"), "material"));

    ASSERT_TRUE(knee_a->GetActuatorConfig().IsValid());
    EXPECT_NE(knee_a->GetActuatorConfig().Get(), orig_act_ptr);
    EXPECT_EQ(knee_b->GetActuatorConfig().Get(), orig_act_ptr);
    EXPECT_TRUE(robot_a->HasPropertyOverride(NodePath("Knee"), "actuator_config"));

    EXPECT_FALSE(EditorPropertyResource::InspectResourceSharing(
            mesh_a->GetMaterial().Get(), mesh_a, "material", world).is_shared);
    EXPECT_FALSE(EditorPropertyResource::InspectResourceSharing(
            knee_a->GetActuatorConfig().Get(), knee_a, "actuator_config", world).is_shared);

    // Nested built-in Texture2D cloned by Make Unique must NOT be double-counted against its own override record.
    auto unique_mat_a = dynamic_pointer_cast<PBRMaterial3D>(mesh_a->GetMaterial());
    auto orig_mat_b = dynamic_pointer_cast<PBRMaterial3D>(mesh_b->GetMaterial());
    ASSERT_TRUE(unique_mat_a.IsValid() && orig_mat_b.IsValid());
    ASSERT_TRUE(unique_mat_a->GetAlbedoTexture().IsValid());
    EXPECT_NE(unique_mat_a->GetAlbedoTexture().Get(), orig_mat_b->GetAlbedoTexture().Get());
    EXPECT_FALSE(EditorPropertyResource::InspectResourceSharing(
            unique_mat_a->GetAlbedoTexture().Get(), nullptr, "albedo_texture", world).is_shared);

    // By contrast, a shallow clone still referencing the source PackedScene's built-in texture remains locked.
    EXPECT_TRUE(EditorPropertyResource::InspectResourceSharing(
            orig_mat_b->GetAlbedoTexture().Get(), nullptr, "albedo_texture", world).is_shared);

    unique_mat_a->SetAlbedo(Color(0.95f, 0.1f, 0.1f, 1.0f));
    knee_a->GetActuatorConfig()->SetStrengthScale(0.42);

    // Sibling Robot_B retains original source values.
    EXPECT_FLOAT_EQ(dynamic_pointer_cast<PBRMaterial3D>(mesh_b->GetMaterial())->GetAlbedo().red(), 0.2f);
    EXPECT_DOUBLE_EQ(knee_b->GetActuatorConfig()->GetStrengthScale(), 1.0);

    // Round-trip save/load preserves Make Unique isolation on disk (.jscn v4).
    auto world_packed = MakeRef<PackedScene>();
    ASSERT_TRUE(world_packed->Pack(world));
    ASSERT_TRUE(ResourceSaver::Save(world_packed, "res://world_make_unique.jscn"));
    auto reloaded_world_scene = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load("res://world_make_unique.jscn", "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(reloaded_world_scene.IsValid());
    Node* reloaded_world = reloaded_world_scene->Instantiate();
    ASSERT_NE(reloaded_world, nullptr);
    auto* rl_mesh_a = Object::PointerCastTo<MeshInstance3D>(reloaded_world->GetNodeOrNull(NodePath("Robot_A/BodyMesh")));
    auto* rl_mesh_b = Object::PointerCastTo<MeshInstance3D>(reloaded_world->GetNodeOrNull(NodePath("Robot_B/BodyMesh")));
    auto* rl_knee_a = Object::PointerCastTo<Joint3D>(reloaded_world->GetNodeOrNull(NodePath("Robot_A/Knee")));
    auto* rl_knee_b = Object::PointerCastTo<Joint3D>(reloaded_world->GetNodeOrNull(NodePath("Robot_B/Knee")));
    ASSERT_NE(rl_mesh_a, nullptr);
    ASSERT_NE(rl_mesh_b, nullptr);
    ASSERT_NE(rl_knee_a, nullptr);
    ASSERT_NE(rl_knee_b, nullptr);
    EXPECT_FLOAT_EQ(dynamic_pointer_cast<PBRMaterial3D>(rl_mesh_a->GetMaterial())->GetAlbedo().red(), 0.95f);
    EXPECT_FLOAT_EQ(dynamic_pointer_cast<PBRMaterial3D>(rl_mesh_b->GetMaterial())->GetAlbedo().red(), 0.2f);
    EXPECT_NEAR(rl_knee_a->GetActuatorConfig()->GetStrengthScale(), 0.42, 1.0e-5);
    EXPECT_NEAR(rl_knee_b->GetActuatorConfig()->GetStrengthScale(), 1.0, 1.0e-5);
    Object::Delete(reloaded_world);

    // 3. Explicit counterexample: two instances explicitly referencing the SAME built-in resource with Applied overrides
    //    must BOTH be detected as shared (cannot judge exclusivity only by built-in + has_override).
    Variant mesh_b_var(mesh_b);
    VariantCache mesh_b_cache(mesh_b_var);
    PropertyDataModel mat_b_model(mesh_b_cache, mesh_b->GetType().get_property("material"));
    ASSERT_TRUE(mat_b_model.SetValue(Variant(mesh_a->GetMaterial())));
    ASSERT_TRUE(robot_a->HasPropertyOverride(NodePath("BodyMesh"), "material"));
    ASSERT_TRUE(robot_b->HasPropertyOverride(NodePath("BodyMesh"), "material"));
    EXPECT_EQ(mesh_a->GetMaterial().Get(), mesh_b->GetMaterial().Get());

    const auto shared_a = EditorPropertyResource::InspectResourceSharing(
            mesh_a->GetMaterial().Get(), mesh_a, "material", world);
    const auto shared_b = EditorPropertyResource::InspectResourceSharing(
            mesh_b->GetMaterial().Get(), mesh_b, "material", world);
    EXPECT_TRUE(shared_a.is_shared);
    EXPECT_TRUE(shared_a.is_referenced_elsewhere_in_scene);
    EXPECT_TRUE(shared_b.is_shared);
    EXPECT_TRUE(shared_b.is_referenced_elsewhere_in_scene);
    // Its nested texture is now also shared across Robot_A and Robot_B.
    EXPECT_TRUE(EditorPropertyResource::InspectResourceSharing(
            unique_mat_a->GetAlbedoTexture().Get(), nullptr, "albedo_texture", world).is_shared);

    // Making Robot_B unique restores exclusivity for both.
    ASSERT_TRUE(EditorPropertyResource::MakeUnique(&mat_b_model));
    EXPECT_FALSE(EditorPropertyResource::InspectResourceSharing(
            mesh_a->GetMaterial().Get(), mesh_a, "material", world).is_shared);
    EXPECT_FALSE(EditorPropertyResource::InspectResourceSharing(
            mesh_b->GetMaterial().Get(), mesh_b, "material", world).is_shared);

    // Undo restores shared pointer cleanly.
    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_EQ(mesh_a->GetMaterial().Get(), mesh_b->GetMaterial().Get());

    // 4. Two plain nodes sharing a built-in resource and an external resource are detected as shared.
    auto plain_shared_mat = MakeRef<PBRMaterial3D>();
    auto* plain_a = Object::New<MeshInstance3D>();
    plain_a->SetName("PlainA");
    plain_a->SetMaterial(plain_shared_mat);
    auto* plain_b = Object::New<MeshInstance3D>();
    plain_b->SetName("PlainB");
    plain_b->SetMaterial(plain_shared_mat);
    world->AddChild(plain_a);
    world->AddChild(plain_b);
    EXPECT_TRUE(EditorPropertyResource::InspectResourceSharing(
            plain_shared_mat.Get(), plain_a, "material", world).is_shared);

    auto external_mat = MakeRef<PBRMaterial3D>();
    external_mat->SetPath("res://shared_external_mat.jres", true);
    auto* plain_ext = Object::New<MeshInstance3D>();
    plain_ext->SetName("PlainExt");
    plain_ext->SetMaterial(external_mat);
    world->AddChild(plain_ext);
    const auto ext_info = EditorPropertyResource::InspectResourceSharing(
            external_mat.Get(), plain_ext, "material", world);
    EXPECT_TRUE(ext_info.is_shared);
    EXPECT_TRUE(ext_info.is_external);

    // 5. ClearResource is undoable.
    Variant plain_ext_var(plain_ext);
    VariantCache plain_ext_cache(plain_ext_var);
    PropertyDataModel plain_ext_mat_model(plain_ext_cache, plain_ext->GetType().get_property("material"));
    ASSERT_TRUE(EditorPropertyResource::ClearResource(&plain_ext_mat_model));
    EXPECT_FALSE(plain_ext->GetMaterial().IsValid());
    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_EQ(plain_ext->GetMaterial().Get(), external_mat.Get());

    // 6. Headless ImGui render of EditorInspector on a node with a shared resource renders without errors.
    {
        auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
        EditorInspector::AddInspectorPlugin(default_plugin);
        Variant plain_a_var(plain_a);
        auto* inspector = Object::New<EditorInspector>(plain_a_var);

        ImGuiIO& io = ImGui::GetIO();
        io.DisplaySize = ImVec2(800.0f, 600.0f);
        unsigned char* font_pixels = nullptr;
        int font_w = 0;
        int font_h = 0;
        io.Fonts->GetTexDataAsRGBA32(&font_pixels, &font_w, &font_h);

        ImGui::NewFrame();
        ImGui::Begin("P13cResourceInspectorRenderTest");
        inspector->OnImGui();
        ImGui::End();
        ImGui::EndFrame();

        Object::Delete(inspector);
        EditorInspector::RemoveInspectorPlugin(default_plugin);
    }

    // 7. Play Mode nested resource edits via PropertyDataModel neither dirty the edited scene
    //    nor push dead-resource commands onto the authoring Undo stack.
    {
        auto* edited_parent = editor->GetEditedSceneRoot()->GetParent();
        ASSERT_NE(edited_parent, nullptr);
        editor->RemoveChild(edited_parent);
        tree->GetRoot()->AddChild(edited_parent);

        // Author a normal edit before Play so we can verify Undo still works after Stop.
        auto edited_plain_box = MakeRef<BoxMesh>();
        edited_plain_box->SetSize({1.0, 1.0, 1.0});
        plain_a->SetMesh(edited_plain_box);

        Variant plain_a_var(plain_a);
        VariantCache plain_a_cache(plain_a_var);
        PropertyDataModel plain_a_pos(plain_a_cache, plain_a->GetType().get_property("position"));
        ASSERT_TRUE(plain_a_pos.SetValue(Variant(Vector3(3.0, 0.0, 0.0)), false));
        ASSERT_TRUE(plain_a->GetPosition().isApprox(Vector3(3.0, 0.0, 0.0), 1.0e-5));
        context->MarkSceneClean();
        const std::size_t cmd_version_before_play = context->GetSceneCommandVersion();

        ASSERT_TRUE(editor->StartScenePlaySession());
        auto* live_knee = Object::PointerCastTo<Joint3D>(
                editor->GetActiveSceneRoot()->GetNodeOrNull(NodePath("Robot_A/Knee")));
        auto* live_plain_a = Object::PointerCastTo<MeshInstance3D>(
                editor->GetActiveSceneRoot()->GetNodeOrNull(NodePath("PlainA")));
        auto* live_body_b = Object::PointerCastTo<MeshInstance3D>(
                editor->GetActiveSceneRoot()->GetNodeOrNull(NodePath("Robot_B/BodyMesh")));
        ASSERT_NE(live_knee, nullptr);
        ASSERT_NE(live_plain_a, nullptr);
        ASSERT_NE(live_body_b, nullptr);
        ASSERT_TRUE(editor->IsRuntimeNode(live_knee));
        auto* live_config = live_knee->GetActuatorConfig().Get();
        ASSERT_NE(live_config, nullptr);
        ASSERT_NE(live_config, knee_a->GetActuatorConfig().Get());
        EXPECT_TRUE(editor->IsRuntimeObject(live_config));

        // Isolated runtime BoxMesh must NOT be misclassified as shared by Inspector during Play Mode,
        // whereas shared textures and external resources remain read-only.
        auto live_box = dynamic_pointer_cast<BoxMesh>(live_plain_a->GetMesh());
        ASSERT_TRUE(live_box.IsValid());
        EXPECT_NE(live_box.Get(), edited_plain_box.Get());
        EXPECT_TRUE(editor->IsRuntimeObject(live_box.Get()));
        const auto live_box_sharing =
                EditorPropertyResource::InspectRuntimeResourceSharing(live_box.Get(), editor);
        EXPECT_FALSE(live_box_sharing.is_shared);
        EXPECT_FALSE(live_box_sharing.is_external);

        auto live_body_mat = dynamic_pointer_cast<PBRMaterial3D>(live_body_b->GetMaterial());
        ASSERT_TRUE(live_body_mat.IsValid());
        ASSERT_TRUE(live_body_mat->GetAlbedoTexture().IsValid());
        const auto live_tex_sharing = EditorPropertyResource::InspectRuntimeResourceSharing(
                live_body_mat->GetAlbedoTexture().Get(), editor);
        EXPECT_TRUE(live_tex_sharing.is_shared);
        EXPECT_FALSE(live_tex_sharing.is_external);

        const auto live_ext_sharing =
                EditorPropertyResource::InspectRuntimeResourceSharing(external_mat.Get(), editor);
        EXPECT_TRUE(live_ext_sharing.is_shared);
        EXPECT_TRUE(live_ext_sharing.is_external);

        {
            // Editing isolated runtime BoxMesh::size via PropertyDataModel mutates only runtime copy.
            Variant box_var(static_cast<Resource*>(live_box.Get()));
            VariantCache box_cache(box_var);
            PropertyDataModel box_size_field(box_cache, live_box->GetType().get_property("size"));
            EXPECT_TRUE(box_size_field.IsRuntimeTarget());
            ASSERT_TRUE(box_size_field.SetValue(Variant(Vector3(4.0, 2.0, 1.0))));
            EXPECT_TRUE(live_box->GetSize().isApprox(Vector3(4.0, 2.0, 1.0), 1.0e-5));
            EXPECT_TRUE(edited_plain_box->GetSize().isApprox(Vector3(1.0, 1.0, 1.0), 1.0e-5));
            EXPECT_NE(live_box->GetGeometryCacheId(), edited_plain_box->GetGeometryCacheId());
            EXPECT_FALSE(context->IsSceneDirty());
            EXPECT_EQ(context->GetSceneCommandVersion(), cmd_version_before_play);
        }

        {
            // Direct PropertyDataModel construction (without explicit is_runtime_object flag).
            Variant cfg_var(static_cast<Resource*>(live_config));
            VariantCache cfg_cache(cfg_var);
            PropertyDataModel strength_field(cfg_cache, live_config->GetType().get_property("strength_scale"));
            EXPECT_TRUE(strength_field.IsRuntimeTarget());
            ASSERT_TRUE(strength_field.SetValue(Variant(0.2)));
            EXPECT_NEAR(live_config->GetStrengthScale(), 0.2, 1.0e-5);
            EXPECT_NEAR(knee_a->GetActuatorConfig()->GetStrengthScale(), 0.42, 1.0e-5);
            EXPECT_FALSE(context->IsSceneDirty());
            EXPECT_EQ(context->GetSceneCommandVersion(), cmd_version_before_play);
        }

        // Also verify Inspector headless rendering on the runtime node does not dirty the edited scene.
        {
            auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
            EditorInspector::AddInspectorPlugin(default_plugin);
            Variant live_var(live_knee);
            auto* runtime_inspector = Object::New<EditorInspector>(live_var);
            ImGui::NewFrame();
            ImGui::Begin("P13cRuntimeResourceInspectorTest");
            runtime_inspector->OnImGui();
            ImGui::End();
            ImGui::EndFrame();
            Object::Delete(runtime_inspector);
            EditorInspector::RemoveInspectorPlugin(default_plugin);
        }

        editor->StopScenePlaySession();
        EXPECT_FALSE(context->IsSceneDirty());
        EXPECT_EQ(context->GetSceneCommandVersion(), cmd_version_before_play);

        // Pre-Play Undo must succeed cleanly (not blocked by a dead runtime resource command).
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_TRUE(plain_a->GetPosition().isApprox(Vector3::Zero(), 1.0e-5));

        tree->GetRoot()->RemoveChild(edited_parent);
        editor->AddChild(edited_parent);
    }

    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    ResourceLoader::RemoveResourceFormatLoader(scene_loader);
    ResourceSaver::RemoveResourceFormatSaver(scene_saver);
    std::filesystem::remove_all(temp_dir);
}

TEST(TestEditorInteractions, p13c_play_inspector_locks_shadowed_source_texture_reinstantiated_in_play_mode) {
    using namespace gobot;

    const std::filesystem::path temp_dir =
            std::filesystem::temp_directory_path() / "gobot_p13c_shadowed_play_tex_test";
    std::filesystem::remove_all(temp_dir);
    std::filesystem::create_directories(temp_dir);

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(temp_dir.string()));
    RenderServer render_server;
    SimulationServer simulation;
    auto scene_loader = MakeRef<ResourceFormatLoaderScene>();
    auto scene_saver = MakeRef<ResourceFormatSaverScene>();
    ResourceLoader::AddResourceFormatLoader(scene_loader, true);
    ResourceSaver::AddResourceFormatSaver(scene_saver, true);
    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    auto* context = editor->GetEngineContext();
    Node* world = editor->GetEditedSceneRoot();

    // Source asset with built-in PBRMaterial3D -> built-in Texture2D (min_filter = Linear).
    auto src_tex = MakeRef<Texture2D>();
    src_tex->SetMinFilter(TextureFilter::Linear);
    auto src_mat = MakeRef<PBRMaterial3D>();
    src_mat->SetAlbedo(Color(0.2f, 0.4f, 0.8f, 1.0f));
    src_mat->SetAlbedoTexture(src_tex);

    auto* src_root = Object::New<Node3D>();
    src_root->SetName("AssetRoot");
    auto* src_visual = Object::New<MeshInstance3D>();
    src_visual->SetName("Visual");
    src_visual->SetMaterial(src_mat);
    src_root->AddChild(src_visual);

    auto asset = MakeRef<PackedScene>();
    ASSERT_TRUE(asset->Pack(src_root));
    ASSERT_TRUE(ResourceSaver::Save(asset, "res://shadowed_asset.jscn"));
    Object::Delete(src_root);
    asset = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load("res://shadowed_asset.jscn", "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(asset.IsValid());

    Node* inst = asset->Instantiate();
    ASSERT_NE(inst, nullptr);
    inst->SetName("AssetInst");
    inst->SetSceneInstance(asset);
    world->AddChild(inst);

    auto* inst_visual = Object::PointerCastTo<MeshInstance3D>(inst->GetNodeOrNull(NodePath("Visual")));
    ASSERT_NE(inst_visual, nullptr);

    // Override Visual.material in the edited scene so the source material and source texture
    // are completely shadowed from edited_root's live node properties.
    auto override_mat = MakeRef<PBRMaterial3D>();
    override_mat->SetAlbedo(Color(0.9f, 0.1f, 0.1f, 1.0f));
    Variant inst_vis_var(inst_visual);
    VariantCache inst_vis_cache(inst_vis_var);
    PropertyDataModel inst_mat_model(inst_vis_cache, inst_visual->GetType().get_property("material"));
    ASSERT_TRUE(inst_mat_model.SetValue(Variant(Ref<Material>(override_mat)), false));
    ASSERT_EQ(inst_visual->GetMaterial().Get(), override_mat.Get());

    auto* edited_parent = editor->GetEditedSceneRoot()->GetParent();
    ASSERT_NE(edited_parent, nullptr);
    editor->RemoveChild(edited_parent);
    tree->GetRoot()->AddChild(edited_parent);
    context->MarkSceneClean();
    const std::size_t cmd_version_before_play = context->GetSceneCommandVersion();

    ASSERT_TRUE(editor->StartScenePlaySession());
    Node* runtime_root = editor->GetActiveSceneRoot();
    ASSERT_NE(runtime_root, nullptr);

    // Re-instantiate the same source asset inside the running Play scene.
    Node* spawned = asset->Instantiate();
    ASSERT_NE(spawned, nullptr);
    spawned->SetName("SpawnedInPlay");
    runtime_root->AddChild(spawned);

    auto* spawned_visual = Object::PointerCastTo<MeshInstance3D>(spawned->GetNodeOrNull(NodePath("Visual")));
    ASSERT_NE(spawned_visual, nullptr);
    auto spawned_mat = dynamic_pointer_cast<PBRMaterial3D>(spawned_visual->GetMaterial());
    ASSERT_TRUE(spawned_mat.IsValid());
    auto spawned_tex = spawned_mat->GetAlbedoTexture();
    ASSERT_TRUE(spawned_tex.IsValid());
    ASSERT_EQ(spawned_tex->GetMinFilter(), TextureFilter::Linear);

    // Neither the re-instantiated source material nor its shadowed source texture is runtime-owned.
    EXPECT_FALSE(editor->IsRuntimeObject(spawned_mat.Get()));
    EXPECT_FALSE(editor->IsRuntimeObject(spawned_tex.Get()));
    const auto mat_sharing = EditorPropertyResource::InspectRuntimeResourceSharing(spawned_mat.Get(), editor);
    const auto tex_sharing = EditorPropertyResource::InspectRuntimeResourceSharing(spawned_tex.Get(), editor);
    EXPECT_TRUE(mat_sharing.is_shared);
    EXPECT_TRUE(tex_sharing.is_shared);

    // Attempting to edit the locked texture filter via Play Inspector's PropertyDataModel fails.
    {
        Variant tex_var(static_cast<Resource*>(spawned_tex.Get()));
        VariantCache tex_cache(tex_var);
        PropertyDataModel filter_model(
                tex_cache,
                spawned_tex->GetType().get_property("min_filter"),
                nullptr,
                tex_sharing.is_shared,
                tex_sharing.reason,
                true);
        EXPECT_TRUE(filter_model.IsPropertyReadOnly());
        EXPECT_FALSE(filter_model.SetValue(Variant(TextureFilter::Nearest), false));
        EXPECT_EQ(spawned_tex->GetMinFilter(), TextureFilter::Linear);
    }

    // Calling Make Unique on the runtime node's material slot creates runtime-owned copies that
    // CAN be edited freely without mutating the source asset or dirtying the edited scene.
    {
        Variant spawned_vis_var(spawned_visual);
        VariantCache spawned_vis_cache(spawned_vis_var);
        PropertyDataModel spawned_mat_model(
                spawned_vis_cache, spawned_visual->GetType().get_property("material"));
        EXPECT_TRUE(spawned_mat_model.IsRuntimeTarget());
        ASSERT_TRUE(EditorPropertyResource::CanMakeUnique(&spawned_mat_model));
        ASSERT_TRUE(EditorPropertyResource::MakeUnique(&spawned_mat_model));

        auto unique_mat = dynamic_pointer_cast<PBRMaterial3D>(spawned_visual->GetMaterial());
        ASSERT_TRUE(unique_mat.IsValid());
        EXPECT_NE(unique_mat.Get(), spawned_mat.Get());
        auto unique_tex = unique_mat->GetAlbedoTexture();
        ASSERT_TRUE(unique_tex.IsValid());
        EXPECT_NE(unique_tex.Get(), spawned_tex.Get());

        EXPECT_TRUE(editor->IsRuntimeObject(unique_mat.Get()));
        EXPECT_TRUE(editor->IsRuntimeObject(unique_tex.Get()));
        EXPECT_FALSE(EditorPropertyResource::InspectRuntimeResourceSharing(unique_mat.Get(), editor).is_shared);
        EXPECT_FALSE(EditorPropertyResource::InspectRuntimeResourceSharing(unique_tex.Get(), editor).is_shared);

        Variant unique_tex_var(static_cast<Resource*>(unique_tex.Get()));
        VariantCache unique_tex_cache(unique_tex_var);
        PropertyDataModel unique_filter_model(
                unique_tex_cache, unique_tex->GetType().get_property("min_filter"));
        EXPECT_TRUE(unique_filter_model.IsRuntimeTarget());
        ASSERT_TRUE(unique_filter_model.SetValue(Variant(TextureFilter::Nearest), false));
        EXPECT_EQ(unique_tex->GetMinFilter(), TextureFilter::Nearest);
        EXPECT_EQ(spawned_tex->GetMinFilter(), TextureFilter::Linear);
        EXPECT_FALSE(context->IsSceneDirty());
        EXPECT_EQ(context->GetSceneCommandVersion(), cmd_version_before_play);
    }

    editor->StopScenePlaySession();
    EXPECT_FALSE(context->IsSceneDirty());
    EXPECT_EQ(context->GetSceneCommandVersion(), cmd_version_before_play);

    // Reverting the edited scene's override back to source must reveal the untouched Linear filter.
    ASSERT_TRUE(inst_mat_model.RevertToSource());
    auto restored_mat = dynamic_pointer_cast<PBRMaterial3D>(inst_visual->GetMaterial());
    ASSERT_TRUE(restored_mat.IsValid());
    ASSERT_TRUE(restored_mat->GetAlbedoTexture().IsValid());
    EXPECT_EQ(restored_mat->GetAlbedoTexture()->GetMinFilter(), TextureFilter::Linear);

    tree->GetRoot()->RemoveChild(edited_parent);
    editor->AddChild(edited_parent);
    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    ResourceLoader::RemoveResourceFormatLoader(scene_loader);
    ResourceSaver::RemoveResourceFormatSaver(scene_saver);
    std::filesystem::remove_all(temp_dir);
}

TEST(TestEditorInteractions, p13d_inspector_override_warnings_delete_and_rebind) {
    using namespace gobot;

    ProjectSettings settings;
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    auto* context = editor->GetEngineContext();
    Node* world = editor->GetEditedSceneRoot();

    auto* src_robot = Object::New<Robot3D>();
    src_robot->SetName("Robot");
    auto* knee_new = Object::New<Joint3D>();
    knee_new->SetName("KneeNew");
    knee_new->SetDriveStiffness(100.0);
    auto* visual = Object::New<MeshInstance3D>();
    visual->SetName("Visual");
    src_robot->AddChild(knee_new);
    src_robot->AddChild(visual);
    auto asset = MakeRef<PackedScene>();
    ASSERT_TRUE(asset->Pack(src_robot));
    Object::Delete(src_robot);

    SceneState::NodeData robot_data;
    robot_data.type = "Robot3D";
    robot_data.name = "Robot_Warn";
    robot_data.parent = -1;
    robot_data.instance = asset;
    robot_data.overrides.push_back({
            NodePath("KneeOld"), "drive_stiffness", Variant(), Json(77.0), PropertyOverrideStatus::Unresolved});
    robot_data.overrides.push_back({
            NodePath("KneeNew"), "drive_stiffness", Variant(-9.0), std::nullopt, PropertyOverrideStatus::Rejected});
    auto world_scene = MakeRef<PackedScene>();
    world_scene->GetState()->AddNode(robot_data);
    Node* robot = world_scene->Instantiate();
    ASSERT_NE(robot, nullptr);
    world->AddChild(robot);

    auto* live_knee = Object::PointerCastTo<Joint3D>(robot->GetNodeOrNull(NodePath("KneeNew")));
    ASSERT_NE(live_knee, nullptr);
    ASSERT_DOUBLE_EQ(live_knee->GetDriveStiffness(), 100.0);

    // 1. CollectOverrideWarnings returns both Unresolved and Rejected entries on outermost instance root.
    const auto warnings = EditorInspector::CollectOverrideWarnings(robot, world);
    ASSERT_EQ(warnings.size(), 2u);
    EXPECT_EQ(warnings[0].status, PropertyOverrideStatus::Unresolved);
    EXPECT_EQ(static_cast<std::string>(warnings[0].target), "KneeOld");
    EXPECT_EQ(warnings[1].status, PropertyOverrideStatus::Rejected);
    EXPECT_EQ(static_cast<std::string>(warnings[1].target), "KneeNew");
    // Inherited descendants do not own override warnings.
    EXPECT_TRUE(EditorInspector::CollectOverrideWarnings(live_knee, world).empty());

    // 2. CollectRebindCandidates finds KneeNew.drive_stiffness for KneeOld.drive_stiffness (77.0).
    PropertyOverride unresolved_record;
    ASSERT_TRUE(robot->TryGetPropertyOverrideRecord(NodePath("KneeOld"), "drive_stiffness", &unresolved_record));
    const auto candidates = EditorInspector::CollectRebindCandidates(robot, unresolved_record, false);
    ASSERT_EQ(candidates.size(), 1u);
    EXPECT_EQ(static_cast<std::string>(candidates[0].target), "KneeNew");
    EXPECT_EQ(candidates[0].property, "drive_stiffness");
    EXPECT_TRUE(candidates[0].exact_property_match);

    // 3. Rebind via EditorInspector helper is command-backed and undoable.
    ASSERT_TRUE(EditorInspector::RebindOverrideWarning(
            robot, NodePath("KneeOld"), "drive_stiffness", NodePath("KneeNew"), "drive_stiffness", context));
    EXPECT_DOUBLE_EQ(live_knee->GetDriveStiffness(), 77.0);
    EXPECT_TRUE(EditorInspector::CollectOverrideWarnings(robot, world).empty());

    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_DOUBLE_EQ(live_knee->GetDriveStiffness(), 100.0);
    EXPECT_EQ(EditorInspector::CollectOverrideWarnings(robot, world).size(), 2u);

    // 4. Delete warning via EditorInspector helper is command-backed and undoable.
    ASSERT_TRUE(EditorInspector::DeleteOverrideWarning(robot, NodePath("KneeOld"), "drive_stiffness", context));
    EXPECT_EQ(EditorInspector::CollectOverrideWarnings(robot, world).size(), 1u);
    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_EQ(EditorInspector::CollectOverrideWarnings(robot, world).size(), 2u);

    // 5. Headless ImGui frame render of EditorInspector with warnings active succeeds cleanly.
    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);
    Variant robot_var(robot);
    auto* inspector = Object::New<EditorInspector>(robot_var);

    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(800.0f, 600.0f);
    unsigned char* font_pixels = nullptr;
    int font_w = 0;
    int font_h = 0;
    io.Fonts->GetTexDataAsRGBA32(&font_pixels, &font_w, &font_h);

    ImGui::NewFrame();
    ImGui::Begin("P13dWarningsRenderTest");
    inspector->OnImGui();
    ImGui::End();
    ImGui::EndFrame();

    Object::Delete(inspector);
    EditorInspector::RemoveInspectorPlugin(default_plugin);
    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
}

TEST(TestEditorInteractions, p13c_play_start_and_reset_remap_or_clear_selection_without_dirtying_edited_scene) {
    using namespace gobot;

    ProjectSettings settings;
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    auto* context = editor->GetEngineContext();
    Node* edited_root = editor->GetEditedSceneRoot();

    auto mat_a = MakeRef<PBRMaterial3D>();
    mat_a->SetAlbedo(Color(0.1f, 0.2f, 0.8f, 1.0f));
    auto mat_b = MakeRef<PBRMaterial3D>();
    mat_b->SetAlbedo(Color(0.2f, 0.8f, 0.2f, 1.0f));

    auto* edited_mesh_a = Object::New<MeshInstance3D>();
    edited_mesh_a->SetName("MeshA");
    edited_mesh_a->SetMesh(MakeRef<BoxMesh>());
    edited_mesh_a->SetMaterial(mat_a);
    edited_root->AddChild(edited_mesh_a);

    auto* edited_mesh_b = Object::New<MeshInstance3D>();
    edited_mesh_b->SetName("MeshB");
    edited_mesh_b->SetMesh(MakeRef<BoxMesh>());
    edited_mesh_b->SetMaterial(mat_b);
    edited_root->AddChild(edited_mesh_b);

    auto* edited_parent = edited_root->GetParent();
    ASSERT_NE(edited_parent, nullptr);
    editor->RemoveChild(edited_parent);
    tree->GetRoot()->AddChild(edited_parent);

    // Select an edited node before starting Play Mode (with zero runtime pose control targets).
    editor->SetSelected(edited_mesh_a);
    ASSERT_EQ(editor->GetSelected(), edited_mesh_a);
    context->MarkSceneClean();
    const std::size_t cmd_version_before = context->GetSceneCommandVersion();

    // 1. StartScenePlaySession must remap selection to the runtime clone (never keep edited_mesh_a).
    ASSERT_TRUE(editor->StartScenePlaySession());
    Node* selected_in_play = editor->GetSelected();
    ASSERT_NE(selected_in_play, nullptr);
    EXPECT_NE(selected_in_play, edited_mesh_a);
    EXPECT_TRUE(editor->IsRuntimeNode(selected_in_play));
    EXPECT_EQ(selected_in_play->GetName(), "MeshA");

    // Inspector edits on editor->GetSelected() must mutate only the runtime clone and not dirty edited scene.
    {
        auto replacement_mat = MakeRef<PBRMaterial3D>();
        replacement_mat->SetAlbedo(Color(0.9f, 0.1f, 0.1f, 1.0f));
        Variant sel_var(selected_in_play);
        VariantCache sel_cache(sel_var);
        PropertyDataModel mat_model(sel_cache, selected_in_play->GetType().get_property("material"));
        EXPECT_TRUE(mat_model.IsRuntimeTarget());
        ASSERT_TRUE(mat_model.SetValue(Variant(Ref<Material>(replacement_mat)), false));
        auto* runtime_mesh_a = Object::PointerCastTo<MeshInstance3D>(selected_in_play);
        ASSERT_NE(runtime_mesh_a, nullptr);
        EXPECT_EQ(runtime_mesh_a->GetMaterial().Get(), replacement_mat.Get());
        EXPECT_EQ(edited_mesh_a->GetMaterial().Get(), mat_a.Get());
        EXPECT_FALSE(context->IsSceneDirty());
        EXPECT_EQ(context->GetSceneCommandVersion(), cmd_version_before);
    }

    // 2. Selecting an edited node while Play Mode is running must remap to its runtime clone.
    editor->SetSelected(edited_mesh_b);
    Node* remapped_b = editor->GetSelected();
    ASSERT_NE(remapped_b, nullptr);
    EXPECT_NE(remapped_b, edited_mesh_b);
    EXPECT_TRUE(editor->IsRuntimeNode(remapped_b));
    EXPECT_EQ(remapped_b->GetName(), "MeshB");

    // 3. ResetScenePlaySession remaps selection to the fresh runtime clone (never back to edited scene).
    ASSERT_TRUE(editor->ResetScenePlaySession());
    Node* selected_after_reset = editor->GetSelected();
    ASSERT_NE(selected_after_reset, nullptr);
    EXPECT_NE(selected_after_reset, edited_mesh_b);
    EXPECT_NE(selected_after_reset, remapped_b);
    EXPECT_TRUE(editor->IsRuntimeNode(selected_after_reset));
    EXPECT_EQ(selected_after_reset->GetName(), "MeshB");

    // 4. If a runtime-only node is selected and Reset runs, selection must clear to nullptr
    //    (not fall back to an edited-scene node).
    auto* runtime_only = Object::New<Node3D>();
    runtime_only->SetName("RuntimeOnly");
    editor->GetActiveSceneRoot()->AddChild(runtime_only);
    editor->SetSelected(runtime_only);
    ASSERT_EQ(editor->GetSelected(), runtime_only);

    ASSERT_TRUE(editor->ResetScenePlaySession());
    EXPECT_EQ(editor->GetSelected(), nullptr);

    // 5. StopScenePlaySession restores edited selection and leaves edited materials untouched & clean.
    editor->StopScenePlaySession();
    EXPECT_EQ(editor->GetSelected(), edited_root);
    EXPECT_EQ(edited_mesh_a->GetMaterial().Get(), mat_a.Get());
    EXPECT_EQ(edited_mesh_b->GetMaterial().Get(), mat_b.Get());
    EXPECT_FALSE(context->IsSceneDirty());
    EXPECT_EQ(context->GetSceneCommandVersion(), cmd_version_before);

    // 6. Starting with MeshA selected and stopping maps selection back to edited MeshA cleanly.
    editor->SetSelected(edited_mesh_a);
    ASSERT_TRUE(editor->StartScenePlaySession());
    ASSERT_TRUE(editor->IsRuntimeNode(editor->GetSelected()));
    editor->StopScenePlaySession();
    EXPECT_EQ(editor->GetSelected(), edited_mesh_a);

    tree->GetRoot()->RemoveChild(edited_parent);
    editor->AddChild(edited_parent);
    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
}

TEST(TestEditorInteractions, p13c_play_blocks_add_ground_and_add_scene_without_mutating_edited_scene) {
    using namespace gobot;

    const std::filesystem::path temp_dir =
            std::filesystem::temp_directory_path() / "gobot_p13c_play_add_guards";
    std::filesystem::remove_all(temp_dir);
    std::filesystem::create_directories(temp_dir);

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(temp_dir.string()));
    auto scene_loader = MakeRef<ResourceFormatLoaderScene>();
    auto scene_saver = MakeRef<ResourceFormatSaverScene>();
    ResourceLoader::AddResourceFormatLoader(scene_loader);
    ResourceSaver::AddResourceFormatSaver(scene_saver);

    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    auto* context = editor->GetEngineContext();
    Node* edited_root = editor->GetEditedSceneRoot();

    // Create an external child scene on disk for AddSceneToEditedScene.
    const std::string child_scene_path = "res://add_scene_guard_child.jscn";
    {
        auto* child_src = Object::New<Node3D>();
        child_src->SetName("ExtraProp");
        auto child_packed = MakeRef<PackedScene>();
        ASSERT_TRUE(child_packed->Pack(child_src));
        ASSERT_TRUE(ResourceSaver::Save(child_packed, child_scene_path));
        Object::Delete(child_src);
    }

    auto* edited_mesh = Object::New<MeshInstance3D>();
    edited_mesh->SetName("MeshA");
    edited_mesh->SetMesh(MakeRef<BoxMesh>());
    edited_root->AddChild(edited_mesh);

    auto* edited_parent = edited_root->GetParent();
    ASSERT_NE(edited_parent, nullptr);
    editor->RemoveChild(edited_parent);
    tree->GetRoot()->AddChild(edited_parent);

    editor->SetSelected(edited_mesh);
    context->MarkSceneClean();
    const std::size_t edited_child_count_before = edited_root->GetChildCount();
    const std::size_t cmd_version_before = context->GetSceneCommandVersion();

    ASSERT_TRUE(editor->StartScenePlaySession());
    Node* selected_in_play = editor->GetSelected();
    ASSERT_NE(selected_in_play, nullptr);
    ASSERT_TRUE(editor->IsRuntimeNode(selected_in_play));

    // Edit > Add Ground and File > Add Scene must be blocked during Play Mode without mutating or selecting edited nodes.
    EXPECT_FALSE(editor->AddGroundToEditedScene());
    EXPECT_EQ(edited_root->GetChildCount(), edited_child_count_before);
    EXPECT_FALSE(context->IsSceneDirty());
    EXPECT_EQ(context->GetSceneCommandVersion(), cmd_version_before);
    EXPECT_EQ(editor->GetSelected(), selected_in_play);
    EXPECT_TRUE(editor->IsRuntimeNode(editor->GetSelected()));

    EXPECT_FALSE(editor->AddSceneToEditedScene(child_scene_path));
    EXPECT_EQ(edited_root->GetChildCount(), edited_child_count_before);
    EXPECT_FALSE(context->IsSceneDirty());
    EXPECT_EQ(context->GetSceneCommandVersion(), cmd_version_before);
    EXPECT_EQ(editor->GetSelected(), selected_in_play);
    EXPECT_TRUE(editor->IsRuntimeNode(editor->GetSelected()));

    // After Stop, both actions work normally against the edited scene again.
    editor->StopScenePlaySession();
    EXPECT_FALSE(context->IsSceneDirty());
    EXPECT_EQ(edited_root->GetChildCount(), edited_child_count_before);
    ASSERT_TRUE(editor->AddGroundToEditedScene());
    EXPECT_EQ(edited_root->GetChildCount(), edited_child_count_before + 2u);
    ASSERT_NE(editor->GetSelected(), nullptr);
    EXPECT_EQ(editor->GetSelected()->GetName(), "ground_visual");
    ASSERT_TRUE(editor->AddSceneToEditedScene(child_scene_path));
    EXPECT_EQ(edited_root->GetChildCount(), edited_child_count_before + 3u);
    ASSERT_NE(editor->GetSelected(), nullptr);
    EXPECT_EQ(editor->GetSelected()->GetName(), "ExtraProp");

    tree->GetRoot()->RemoveChild(edited_parent);
    editor->AddChild(edited_parent);
    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    ResourceLoader::RemoveResourceFormatLoader(scene_loader);
    ResourceSaver::RemoveResourceFormatSaver(scene_saver);
    std::filesystem::remove_all(temp_dir);
}

TEST(TestEditorInteractions, p13c_inspector_locks_texture_shared_across_slots_of_same_material) {
    using namespace gobot;

    ProjectSettings settings;
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    Node* edited_root = editor->GetEditedSceneRoot();

    // 1. Same PBRMaterial3D reusing one built-in Texture2D in both albedo_texture and normal_texture.
    auto shared_tex = MakeRef<Texture2D>();
    shared_tex->SetMinFilter(TextureFilter::Linear);

    auto mat = MakeRef<PBRMaterial3D>();
    mat->SetAlbedoTexture(shared_tex);
    mat->SetNormalTexture(shared_tex);

    auto* mesh_node = Object::New<MeshInstance3D>();
    mesh_node->SetName("TexturedMesh");
    auto single_surface_mesh = MakeRef<ArrayMesh>();
    auto single_mesh_mat = MakeRef<PBRMaterial3D>();
    MeshSurfaceData single_surf;
    single_surf.vertices = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}};
    single_surf.indices = {0, 1, 2};
    single_surface_mesh->SetSurfaces({single_surf});
    single_surface_mesh->SetMaterial(single_mesh_mat);
    mesh_node->SetMesh(single_surface_mesh);
    mesh_node->SetMaterial(mat);
    edited_root->AddChild(mesh_node);

    // Material itself is exclusive to mesh_node, and single-surface ArrayMesh's sole material is not falsely shared.
    EXPECT_FALSE(EditorPropertyResource::InspectResourceSharing(
            mat.Get(), mesh_node, "material", edited_root).is_shared);
    const auto single_mesh_mat_sharing = EditorPropertyResource::InspectResourceSharing(
            single_mesh_mat.Get(), nullptr, "material", edited_root);
    EXPECT_FALSE(single_mesh_mat_sharing.is_shared) << single_mesh_mat_sharing.reason;

    // Shared texture referenced by both albedo_texture and normal_texture MUST be locked as shared.
    const auto tex_sharing = EditorPropertyResource::InspectResourceSharing(
            shared_tex.Get(), nullptr, "albedo_texture", edited_root);
    EXPECT_TRUE(tex_sharing.is_shared);
    EXPECT_TRUE(tex_sharing.is_referenced_elsewhere_in_scene);

    // Two surfaces of one ArrayMesh sharing the same PBRMaterial3D must lock that material as shared.
    auto multi_shared_mat = MakeRef<PBRMaterial3D>();
    auto multi_mesh = MakeRef<ArrayMesh>();
    MeshSurfaceData s0 = single_surf;
    s0.material = multi_shared_mat;
    MeshSurfaceData s1 = single_surf;
    s1.material = multi_shared_mat;
    multi_mesh->SetSurfaces({s0, s1});
    auto* multi_node = Object::New<MeshInstance3D>();
    multi_node->SetName("MultiSurfMesh");
    multi_node->SetMesh(multi_mesh);
    edited_root->AddChild(multi_node);
    EXPECT_TRUE(EditorPropertyResource::InspectResourceSharing(
            multi_shared_mat.Get(), nullptr, "material", edited_root).is_shared);

    // Calling Make Unique on albedo_texture unlocks both albedo_texture and normal_texture independently.
    Variant mat_var(static_cast<Resource*>(mat.Get()));
    VariantCache mat_cache(mat_var);
    PropertyDataModel albedo_tex_model(mat_cache, mat->GetType().get_property("albedo_texture"));
    ASSERT_TRUE(EditorPropertyResource::CanMakeUnique(&albedo_tex_model));
    ASSERT_TRUE(EditorPropertyResource::MakeUnique(&albedo_tex_model));
    ASSERT_TRUE(mat->GetAlbedoTexture().IsValid());
    EXPECT_NE(mat->GetAlbedoTexture().Get(), mat->GetNormalTexture().Get());
    EXPECT_EQ(mat->GetNormalTexture().Get(), shared_tex.Get());
    EXPECT_FALSE(EditorPropertyResource::InspectResourceSharing(
            mat->GetAlbedoTexture().Get(), nullptr, "albedo_texture", edited_root).is_shared);
    EXPECT_FALSE(EditorPropertyResource::InspectResourceSharing(
            mat->GetNormalTexture().Get(), nullptr, "normal_texture", edited_root).is_shared);

    mat->GetAlbedoTexture()->SetMinFilter(TextureFilter::Nearest);
    EXPECT_EQ(mat->GetNormalTexture()->GetMinFilter(), TextureFilter::Linear);

    // 2. Play Mode InspectRuntimeResourceSharing also detects a runtime texture shared across two slots.
    mat->SetAlbedoTexture(shared_tex);
    auto* edited_parent = edited_root->GetParent();
    ASSERT_NE(edited_parent, nullptr);
    editor->RemoveChild(edited_parent);
    tree->GetRoot()->AddChild(edited_parent);

    ASSERT_TRUE(editor->StartScenePlaySession());
    auto* runtime_mesh = Object::PointerCastTo<MeshInstance3D>(
            editor->GetActiveSceneRoot()->GetNodeOrNull(NodePath("TexturedMesh")));
    ASSERT_NE(runtime_mesh, nullptr);
    Variant rt_vis_var(runtime_mesh);
    VariantCache rt_vis_cache(rt_vis_var);
    PropertyDataModel rt_mat_model(rt_vis_cache, runtime_mesh->GetType().get_property("material"));
    ASSERT_TRUE(EditorPropertyResource::MakeUnique(&rt_mat_model));
    auto rt_mat = dynamic_pointer_cast<PBRMaterial3D>(runtime_mesh->GetMaterial());
    ASSERT_TRUE(rt_mat.IsValid());
    ASSERT_TRUE(rt_mat->GetAlbedoTexture().IsValid());
    EXPECT_EQ(rt_mat->GetAlbedoTexture().Get(), rt_mat->GetNormalTexture().Get());
    EXPECT_TRUE(editor->IsRuntimeObject(rt_mat->GetAlbedoTexture().Get()));
    EXPECT_TRUE(EditorPropertyResource::InspectRuntimeResourceSharing(
            rt_mat->GetAlbedoTexture().Get(), editor).is_shared);

    editor->StopScenePlaySession();
    tree->GetRoot()->RemoveChild(edited_parent);
    editor->AddChild(edited_parent);
    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
}

namespace gobot {

class SharingScanContainerProbeNode : public Node3D {
    GOBCLASS(SharingScanContainerProbeNode, Node3D)
public:
    static inline int non_resource_getter_calls = 0;
    static inline int resource_container_getter_calls = 0;

    void SetHeavyPatches(const std::vector<TerrainMeshPatch>& patches) { heavy_patches_ = patches; }
    [[nodiscard]] const std::vector<TerrainMeshPatch>& GetHeavyPatches() const {
        ++non_resource_getter_calls;
        return heavy_patches_;
    }

    void SetMaterialList(const std::vector<Ref<Material>>& materials) { material_list_ = materials; }
    [[nodiscard]] const std::vector<Ref<Material>>& GetMaterialList() const {
        ++resource_container_getter_calls;
        return material_list_;
    }

private:
    std::vector<TerrainMeshPatch> heavy_patches_;
    std::vector<Ref<Material>> material_list_;
};

class P14BContainerTestNode : public Node3D {
    GOBCLASS(P14BContainerTestNode, Node3D)
public:
    P14BContainerTestNode() = default;

    void SetFixedWeights(const std::array<double, 3>& weights) { fixed_weights_ = weights; }
    const std::array<double, 3>& GetFixedWeights() const { return fixed_weights_; }

    void SetMaterialSlots(const std::vector<Ref<Material>>& slots) { material_slots_ = slots; }
    const std::vector<Ref<Material>>& GetMaterialSlots() const { return material_slots_; }

    void SetNamedGains(const std::map<std::string, double>& gains) { named_gains_ = gains; }
    const std::map<std::string, double>& GetNamedGains() const {
        ++named_gains_getter_calls_;
        return named_gains_;
    }
    void ResetNamedGainsGetterCalls() const { named_gains_getter_calls_ = 0; }
    [[nodiscard]] int GetNamedGainsGetterCalls() const { return named_gains_getter_calls_; }

    void SetUnorderedCounts(const std::unordered_map<std::string, int>& counts) { unordered_counts_ = counts; }
    const std::unordered_map<std::string, int>& GetUnorderedCounts() const { return unordered_counts_; }

    void SetTagSet(const std::set<std::string>& tags) { tag_set_ = tags; }
    const std::set<std::string>& GetTagSet() const { return tag_set_; }

    void SetBulkIndices(const std::vector<std::uint32_t>& indices) { bulk_indices_ = indices; }
    const std::vector<std::uint32_t>& GetBulkIndices() const {
        ++bulk_indices_getter_calls_;
        return bulk_indices_;
    }
    void ResetBulkIndicesGetterCalls() const { bulk_indices_getter_calls_ = 0; }
    [[nodiscard]] int GetBulkIndicesGetterCalls() const { return bulk_indices_getter_calls_; }

    void SetNamedOffsets(const std::map<std::string, Vector3>& offsets) { named_offsets_ = offsets; }
    const std::map<std::string, Vector3>& GetNamedOffsets() const { return named_offsets_; }

    void SetVecItems(const std::vector<Vector3>& items) { vec_items_ = items; }
    const std::vector<Vector3>& GetVecItems() const { return vec_items_; }

    void SetLockEdits(bool locked) { lock_edits_ = locked; }
    [[nodiscard]] bool GetLockEdits() const { return lock_edits_; }

    bool CanEditProperty(const std::string& property_name,
                         std::string* out_reason = nullptr) const override {
        if (lock_edits_) {
            if (out_reason != nullptr) {
                *out_reason = "Locked by test read-only guard.";
            }
            return false;
        }
        return Node3D::CanEditProperty(property_name, out_reason);
    }

private:
    std::array<double, 3> fixed_weights_{1.0, 2.0, 3.0};
    std::vector<Ref<Material>> material_slots_;
    std::map<std::string, double> named_gains_{{"alpha", 1.5}, {"beta", 2.5}};
    mutable int named_gains_getter_calls_{0};
    std::unordered_map<std::string, int> unordered_counts_{{"zeta", 3}, {"alpha", 1}, {"mid", 2}};
    std::set<std::string> tag_set_{"arm", "left"};
    std::vector<std::uint32_t> bulk_indices_;
    mutable int bulk_indices_getter_calls_{0};
    std::map<std::string, Vector3> named_offsets_{{"p0", Vector3(1.0, 2.0, 3.0)}};
    std::vector<Vector3> vec_items_{Vector3(1.0, 2.0, 3.0)};
    bool lock_edits_{false};
};

class P14CSilentRejectCoupledNode : public Node3D {
    GOBCLASS(P14CSilentRejectCoupledNode, Node3D)
public:
    P14CSilentRejectCoupledNode() = default;

    void SetOuterValue(RealType value) {
        if (reject_below_twenty_ && value < static_cast<RealType>(20.0)) {
            return;
        }
        outer_value_ = value;
        inner_value_ = std::min(inner_value_, outer_value_);
    }
    RealType GetOuterValue() const { return outer_value_; }

    void SetInnerValue(RealType value) {
        inner_value_ = std::min(value, outer_value_);
    }
    RealType GetInnerValue() const { return inner_value_; }

    void SetRejectBelowTwenty(bool reject) { reject_below_twenty_ = reject; }
    bool GetRejectBelowTwenty() const { return reject_below_twenty_; }

private:
    RealType outer_value_{static_cast<RealType>(40.0)};
    RealType inner_value_{static_cast<RealType>(25.0)};
    bool reject_below_twenty_{false};
};

class P14SilentRejectSpotLight3D : public SpotLight3D {
    GOBCLASS(P14SilentRejectSpotLight3D, SpotLight3D)
public:
    P14SilentRejectSpotLight3D() = default;

    RealType GetOuterAngleChecked() const {
        return SpotLight3D::GetOuterAngle();
    }

    void SetOuterAngleChecked(RealType angle) {
        if (reject_all_writes_ || (reject_below_twenty_ && angle < static_cast<RealType>(20.0))) {
            return;
        }
        SpotLight3D::SetOuterAngle(angle);
    }

    void SetRejectBelowTwenty(bool reject) { reject_below_twenty_ = reject; }
    [[nodiscard]] bool GetRejectBelowTwenty() const { return reject_below_twenty_; }

    void SetRejectAllWrites(bool reject) { reject_all_writes_ = reject; }
    [[nodiscard]] bool GetRejectAllWrites() const { return reject_all_writes_; }

    void SetAllowCanEditChecks(int count) { remaining_can_edit_allows_ = count; }

    bool CanEditProperty(const std::string& property_name,
                         std::string* out_reason = nullptr) const override {
        if (remaining_can_edit_allows_ >= 0) {
            if (remaining_can_edit_allows_ == 0) {
                if (out_reason != nullptr) {
                    *out_reason = "Blocked by test edit lock.";
                }
                return false;
            }
            --remaining_can_edit_allows_;
        }
        return SpotLight3D::CanEditProperty(property_name, out_reason);
    }

private:
    bool reject_below_twenty_{false};
    bool reject_all_writes_{false};
    mutable int remaining_can_edit_allows_{-1};
};

class P14R5AssocEdgeTestNode : public Node3D {
    GOBCLASS(P14R5AssocEdgeTestNode, Node3D)
public:
    P14R5AssocEdgeTestNode() = default;

    void SetMultiValues(const std::multimap<int, int>& values) { multi_values_ = values; }
    const std::multimap<int, int>& GetMultiValues() const { return multi_values_; }

    void SetUnorderedMultiValues(const std::unordered_multimap<int, int>& values) {
        unordered_multi_values_ = values;
    }
    const std::unordered_multimap<int, int>& GetUnorderedMultiValues() const {
        return unordered_multi_values_;
    }

    void SetMultiTags(const std::multiset<int>& tags) { multi_tags_ = tags; }
    const std::multiset<int>& GetMultiTags() const { return multi_tags_; }

    void SetU64Keys(const std::map<std::uint64_t, int>& keys) { u64_keys_ = keys; }
    const std::map<std::uint64_t, int>& GetU64Keys() const { return u64_keys_; }

    void SetI64Keys(const std::map<std::int64_t, int>& keys) { i64_keys_ = keys; }
    const std::map<std::int64_t, int>& GetI64Keys() const { return i64_keys_; }

    void SetU8Keys(const std::map<std::uint8_t, int>& keys) { u8_keys_ = keys; }
    const std::map<std::uint8_t, int>& GetU8Keys() const { return u8_keys_; }

    void SetI8Keys(const std::map<std::int8_t, int>& keys) { i8_keys_ = keys; }
    const std::map<std::int8_t, int>& GetI8Keys() const { return i8_keys_; }

private:
    std::multimap<int, int> multi_values_;
    std::unordered_multimap<int, int> unordered_multi_values_;
    std::multiset<int> multi_tags_;
    std::map<std::uint64_t, int> u64_keys_;
    std::map<std::int64_t, int> i64_keys_;
    std::map<std::uint8_t, int> u8_keys_;
    std::map<std::int8_t, int> i8_keys_;
};

} // namespace gobot

GOBOT_REGISTRATION {
    gobot::Class_<gobot::SharingScanContainerProbeNode>("SharingScanContainerProbeNode")
            .constructor()(CtorAsRawPtr)
            .property("heavy_patches",
                      &gobot::SharingScanContainerProbeNode::GetHeavyPatches,
                      &gobot::SharingScanContainerProbeNode::SetHeavyPatches)
            .property("material_list",
                      &gobot::SharingScanContainerProbeNode::GetMaterialList,
                      &gobot::SharingScanContainerProbeNode::SetMaterialList);

    gobot::Class_<gobot::P14BContainerTestNode>("P14BContainerTestNode")
            .constructor()(CtorAsRawPtr)
            .property("fixed_weights",
                      &gobot::P14BContainerTestNode::GetFixedWeights,
                      &gobot::P14BContainerTestNode::SetFixedWeights)
            .property("material_slots",
                      &gobot::P14BContainerTestNode::GetMaterialSlots,
                      &gobot::P14BContainerTestNode::SetMaterialSlots)
            .property("named_gains",
                      &gobot::P14BContainerTestNode::GetNamedGains,
                      &gobot::P14BContainerTestNode::SetNamedGains)
            .property("unordered_counts",
                      &gobot::P14BContainerTestNode::GetUnorderedCounts,
                      &gobot::P14BContainerTestNode::SetUnorderedCounts)
            .property("tag_set",
                      &gobot::P14BContainerTestNode::GetTagSet,
                      &gobot::P14BContainerTestNode::SetTagSet)
            .property("bulk_indices",
                      &gobot::P14BContainerTestNode::GetBulkIndices,
                      &gobot::P14BContainerTestNode::SetBulkIndices)
            .property("named_offsets",
                      &gobot::P14BContainerTestNode::GetNamedOffsets,
                      &gobot::P14BContainerTestNode::SetNamedOffsets)
            .property("vec_items",
                      &gobot::P14BContainerTestNode::GetVecItems,
                      &gobot::P14BContainerTestNode::SetVecItems);

    gobot::Class_<gobot::P14CSilentRejectCoupledNode>("P14CSilentRejectCoupledNode")
            .constructor()(CtorAsRawPtr)
            .property("outer_value",
                      &gobot::P14CSilentRejectCoupledNode::GetOuterValue,
                      &gobot::P14CSilentRejectCoupledNode::SetOuterValue)(
                    gobot::AddMetaPropertyInfo(gobot::PropertyInfo().SetRestorePriority(20)))
            .property("inner_value",
                      &gobot::P14CSilentRejectCoupledNode::GetInnerValue,
                      &gobot::P14CSilentRejectCoupledNode::SetInnerValue)(
                    gobot::AddMetaPropertyInfo(
                            gobot::PropertyInfo()
                                .SetRestorePriority(30)
                                .SetDependsOn({"outer_value"})))
            .property("reject_below_twenty",
                      &gobot::P14CSilentRejectCoupledNode::GetRejectBelowTwenty,
                      &gobot::P14CSilentRejectCoupledNode::SetRejectBelowTwenty);

    gobot::Class_<gobot::P14SilentRejectSpotLight3D>("P14SilentRejectSpotLight3D")
            .constructor()(CtorAsRawPtr)
            .property("outer_angle",
                      &gobot::P14SilentRejectSpotLight3D::GetOuterAngleChecked,
                      &gobot::P14SilentRejectSpotLight3D::SetOuterAngleChecked);

    gobot::Class_<gobot::P14R5AssocEdgeTestNode>("P14R5AssocEdgeTestNode")
            .constructor()(CtorAsRawPtr)
            .property("multi_values",
                      &gobot::P14R5AssocEdgeTestNode::GetMultiValues,
                      &gobot::P14R5AssocEdgeTestNode::SetMultiValues)
            .property("unordered_multi_values",
                      &gobot::P14R5AssocEdgeTestNode::GetUnorderedMultiValues,
                      &gobot::P14R5AssocEdgeTestNode::SetUnorderedMultiValues)
            .property("multi_tags",
                      &gobot::P14R5AssocEdgeTestNode::GetMultiTags,
                      &gobot::P14R5AssocEdgeTestNode::SetMultiTags)
            .property("u64_keys",
                      &gobot::P14R5AssocEdgeTestNode::GetU64Keys,
                      &gobot::P14R5AssocEdgeTestNode::SetU64Keys)
            .property("i64_keys",
                      &gobot::P14R5AssocEdgeTestNode::GetI64Keys,
                      &gobot::P14R5AssocEdgeTestNode::SetI64Keys)
            .property("u8_keys",
                      &gobot::P14R5AssocEdgeTestNode::GetU8Keys,
                      &gobot::P14R5AssocEdgeTestNode::SetU8Keys)
            .property("i8_keys",
                      &gobot::P14R5AssocEdgeTestNode::GetI8Keys,
                      &gobot::P14R5AssocEdgeTestNode::SetI8Keys);
}

TEST(TestEditorInteractions, p13c_play_selection_tracks_object_id_and_clears_when_runtime_node_deleted) {
    using namespace gobot;

    ProjectSettings settings;
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    Node* edited_root = editor->GetEditedSceneRoot();

    auto* edited_mesh = Object::New<MeshInstance3D>();
    edited_mesh->SetName("MeshA");
    edited_mesh->SetMesh(MakeRef<BoxMesh>());
    edited_root->AddChild(edited_mesh);

    auto* edited_parent = edited_root->GetParent();
    ASSERT_NE(edited_parent, nullptr);
    editor->RemoveChild(edited_parent);
    tree->GetRoot()->AddChild(edited_parent);

    editor->SetSelected(edited_mesh);
    ASSERT_TRUE(editor->StartScenePlaySession());
    Node* runtime_root = editor->GetActiveSceneRoot();
    Node* runtime_mesh = editor->GetSelected();
    ASSERT_NE(runtime_root, nullptr);
    ASSERT_NE(runtime_mesh, nullptr);
    ASSERT_TRUE(editor->IsRuntimeNode(runtime_mesh));

    // 1. Deleting the currently selected runtime node must cause GetSelected() to return nullptr (never dangling).
    const ObjectID deleted_id = runtime_mesh->GetInstanceId();
    runtime_root->RemoveChild(runtime_mesh);
    Object::Delete(runtime_mesh);
    EXPECT_EQ(ObjectDB::GetInstance(deleted_id), nullptr);
    EXPECT_EQ(editor->GetSelected(), nullptr);

    // 2. Detaching a selected runtime node from the runtime tree also clears GetSelected() during Play Mode.
    auto* runtime_temp = Object::New<Node3D>();
    runtime_temp->SetName("RuntimeTemp");
    runtime_root->AddChild(runtime_temp);
    editor->SetSelected(runtime_temp);
    ASSERT_EQ(editor->GetSelected(), runtime_temp);
    runtime_root->RemoveChild(runtime_temp);
    EXPECT_EQ(editor->GetSelected(), nullptr);
    Object::Delete(runtime_temp);

    // 3. ResetScenePlaySession and StopScenePlaySession succeed safely after selected runtime node deletion.
    ASSERT_TRUE(editor->ResetScenePlaySession());
    EXPECT_EQ(editor->GetSelected(), nullptr);
    editor->StopScenePlaySession();
    EXPECT_EQ(editor->GetSelected(), edited_root);

    tree->GetRoot()->RemoveChild(edited_parent);
    editor->AddChild(edited_parent);
    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
}

TEST(TestEditorInteractions, p13c_inspector_sharing_scan_skips_non_resource_containers) {
    using namespace gobot;

    ProjectSettings settings;
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    Node* edited_root = editor->GetEditedSceneRoot();

    auto mat = MakeRef<PBRMaterial3D>();
    auto* mesh_node = Object::New<MeshInstance3D>();
    mesh_node->SetName("HeroMesh");
    mesh_node->SetMesh(MakeRef<BoxMesh>());
    mesh_node->SetMaterial(mat);
    edited_root->AddChild(mesh_node);

    auto* terrain = Object::New<Terrain3D>();
    terrain->SetName("HeavyTerrain");
    TerrainMeshPatch patch;
    patch.vertices = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}};
    patch.indices = {0, 1, 2};
    terrain->SetMeshPatches({patch});
    edited_root->AddChild(terrain);

    auto* probe_node = Object::New<SharingScanContainerProbeNode>();
    probe_node->SetName("ContainerProbe");
    probe_node->SetHeavyPatches({patch});
    edited_root->AddChild(probe_node);

    SharingScanContainerProbeNode::non_resource_getter_calls = 0;
    SharingScanContainerProbeNode::resource_container_getter_calls = 0;

    // Scanning scene sharing must NOT invoke getters for non-resource containers like std::vector<TerrainMeshPatch>.
    const auto exclusive_info = EditorPropertyResource::InspectResourceSharing(
            mat.Get(), mesh_node, "material", edited_root);
    EXPECT_FALSE(exclusive_info.is_shared);
    EXPECT_EQ(SharingScanContainerProbeNode::non_resource_getter_calls, 0);
    EXPECT_GT(SharingScanContainerProbeNode::resource_container_getter_calls, 0);

    // Containers that DO hold Ref<Resource> elements are still scanned and lock shared resources.
    SharingScanContainerProbeNode::non_resource_getter_calls = 0;
    SharingScanContainerProbeNode::resource_container_getter_calls = 0;
    probe_node->SetMaterialList({mat});
    const auto shared_info = EditorPropertyResource::InspectResourceSharing(
            mat.Get(), mesh_node, "material", edited_root);
    EXPECT_TRUE(shared_info.is_shared);
    EXPECT_TRUE(shared_info.is_referenced_elsewhere_in_scene);
    EXPECT_EQ(SharingScanContainerProbeNode::non_resource_getter_calls, 0);
    EXPECT_GT(SharingScanContainerProbeNode::resource_container_getter_calls, 0);

    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
}

TEST(TestEditorInteractions, p13c_editor_pause_and_resume_preserves_declared_play_backend_and_world) {
    using namespace gobot;

    const std::filesystem::path project_dir =
            std::filesystem::temp_directory_path() / "gobot_p13c_editor_pause_resume_declared_backend";
    std::filesystem::remove_all(project_dir);
    std::filesystem::create_directories(project_dir);

    setenv("PYTHONNOUSERSITE", "1", 1);
    setenv("GOBOT_PYTHON_EXECUTABLE", GOBOT_TEST_PYTHON_EXECUTABLE, 1);
    setenv("PYTHONPATH", GOBOT_TEST_PYTHON_PATH, 1);
    setenv("HOME", "/tmp/gobot-test-home", 1);

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(project_dir.string()));
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;

    Node* edited_root = editor->GetEditedSceneRoot();
    ASSERT_NE(edited_root, nullptr);
    Node* edited_parent = edited_root->GetParent();
    ASSERT_NE(edited_parent, nullptr);
    editor->RemoveChild(edited_parent);
    tree->GetRoot()->AddChild(edited_parent);

    const std::string source =
            "import gobot\n"
            "class Script(gobot.NodeScript):\n"
            "    play_backend = gobot.PhysicsBackendType.Null\n";
    {
        std::ofstream script_out(project_dir / "declare_null.py");
        ASSERT_TRUE(script_out.good());
        script_out << source;
    }
    auto script = MakeRef<PythonScript>();
    script->SetPath("res://declare_null.py", false);
    script->SetSourceCode(source);
    edited_root->SetScript(script);

    // 1. Fresh Editor::PlayScene() applies declared Null backend and builds a Null physics world.
    ASSERT_TRUE(editor->PlayScene()) << editor->GetScenePlaySessionLastError();
    EXPECT_TRUE(editor->IsScenePlaySessionRunning());
    EXPECT_EQ(simulation.GetBackendType(), PhysicsBackendType::Null);
    EXPECT_FALSE(simulation.IsPaused());
    ASSERT_TRUE(simulation.HasWorld());
    PhysicsWorld* initial_world = simulation.GetWorld().Get();
    Node* initial_runtime_root = editor->GetActiveSceneRoot();
    ASSERT_NE(initial_world, nullptr);
    ASSERT_NE(initial_runtime_root, nullptr);

    // 2. Pause -> Step -> Resume via Editor::PlayScene() must reuse the existing world and Null backend.
    ASSERT_TRUE(editor->PauseScene());
    EXPECT_TRUE(simulation.IsPaused());
    EXPECT_TRUE(editor->IsScenePlaySessionRunning());
    EXPECT_EQ(simulation.GetBackendType(), PhysicsBackendType::Null);

    ASSERT_TRUE(editor->StepScene());
    EXPECT_EQ(simulation.GetBackendType(), PhysicsBackendType::Null);
    EXPECT_EQ(simulation.GetWorld().Get(), initial_world);
    EXPECT_EQ(simulation.GetFrameCount(), 1u);

    ASSERT_TRUE(editor->PlayScene()) << editor->GetScenePlaySessionLastError();
    EXPECT_TRUE(editor->IsScenePlaySessionRunning());
    EXPECT_FALSE(simulation.IsPaused());
    EXPECT_EQ(simulation.GetBackendType(), PhysicsBackendType::Null);
    EXPECT_EQ(simulation.GetWorld().Get(), initial_world);
    EXPECT_EQ(editor->GetActiveSceneRoot(), initial_runtime_root);
    EXPECT_EQ(simulation.GetFrameCount(), 1u);

    // 3. ResetScenePlaySession() also preserves the declared Null backend on the fresh runtime clone.
    ASSERT_TRUE(editor->ResetScenePlaySession()) << editor->GetScenePlaySessionLastError();
    EXPECT_TRUE(editor->IsScenePlaySessionRunning());
    EXPECT_EQ(simulation.GetBackendType(), PhysicsBackendType::Null);
    EXPECT_TRUE(simulation.HasWorld());

    // 4. StopScene() stops the session and restores the prior backend (MuJoCoCpu when available).
    ASSERT_TRUE(editor->StopScene());
    EXPECT_FALSE(editor->IsScenePlaySessionRunning());
    const PhysicsBackendInfo mujoco_info = PhysicsServer::GetBackendInfo(PhysicsBackendType::MuJoCoCpu);
    if (mujoco_info.available) {
        EXPECT_EQ(simulation.GetBackendType(), PhysicsBackendType::MuJoCoCpu);
    }

    tree->GetRoot()->RemoveChild(edited_parent);
    editor->AddChild(edited_parent);
    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    std::filesystem::remove_all(project_dir);
}

TEST(TestEditorInteractions, p13c_physics_panel_draw_preserves_stop_backend_restoration) {
    using namespace gobot;

    const std::filesystem::path project_dir =
            std::filesystem::temp_directory_path() / "gobot_p13c_physics_panel_draw_backend";
    std::filesystem::remove_all(project_dir);
    std::filesystem::create_directories(project_dir);

    setenv("PYTHONNOUSERSITE", "1", 1);
    setenv("GOBOT_PYTHON_EXECUTABLE", GOBOT_TEST_PYTHON_EXECUTABLE, 1);
    setenv("PYTHONPATH", GOBOT_TEST_PYTHON_PATH, 1);
    setenv("HOME", "/tmp/gobot-test-home", 1);

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(project_dir.string()));
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();
    auto* editor = Object::New<Editor>();

    auto& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.DisplaySize = ImVec2(800.0f, 600.0f);
    unsigned char* pixels = nullptr;
    int width = 0;
    int height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);

    auto* panel = Object::New<PhysicsPanel>();
    auto draw_panel = [&]() {
        ImGui::NewFrame();
        ImGui::Begin("PhysicsPanelTest");
        panel->OnImGuiContent();
        ImGui::End();
        ImGui::EndFrame();
    };

    Node* edited_root = editor->GetEditedSceneRoot();
    ASSERT_NE(edited_root, nullptr);
    Node* edited_parent = edited_root->GetParent();
    ASSERT_NE(edited_parent, nullptr);
    editor->RemoveChild(edited_parent);
    tree->GetRoot()->AddChild(edited_parent);

    const std::string source =
            "import gobot\n"
            "class Script(gobot.NodeScript):\n"
            "    play_backend = gobot.PhysicsBackendType.Null\n";
    {
        std::ofstream script_out(project_dir / "declare_null.py");
        ASSERT_TRUE(script_out.good());
        script_out << source;
    }
    auto script = MakeRef<PythonScript>();
    script->SetPath("res://declare_null.py", false);
    script->SetSourceCode(source);
    edited_root->SetScript(script);

    simulation.SetBackendType(PhysicsBackendType::MuJoCoCpu);
    draw_panel();
    EXPECT_EQ(simulation.GetBackendType(), PhysicsBackendType::MuJoCoCpu);
    EXPECT_EQ(panel->GetSelectedBackend(), PhysicsBackendType::MuJoCoCpu);
    EXPECT_EQ(panel->GetDisplayedBackend(), PhysicsBackendType::MuJoCoCpu);

    // During Play (and Pause), PhysicsPanel displays the runtime Null backend without clobbering
    // the pre-Play selection or mutating SimulationServer.
    ASSERT_TRUE(editor->PlayScene()) << editor->GetScenePlaySessionLastError();
    draw_panel();
    EXPECT_EQ(simulation.GetBackendType(), PhysicsBackendType::Null);
    EXPECT_EQ(panel->GetDisplayedBackend(), PhysicsBackendType::Null);
    EXPECT_EQ(panel->GetSelectedBackend(), PhysicsBackendType::MuJoCoCpu);

    ASSERT_TRUE(editor->PauseScene());
    draw_panel();
    EXPECT_EQ(simulation.GetBackendType(), PhysicsBackendType::Null);
    EXPECT_EQ(panel->GetDisplayedBackend(), PhysicsBackendType::Null);
    EXPECT_EQ(panel->GetSelectedBackend(), PhysicsBackendType::MuJoCoCpu);

    // After StopScene() restores MuJoCoCpu, redrawing PhysicsPanel must NOT overwrite it back to Null.
    ASSERT_TRUE(editor->StopScene());
    EXPECT_EQ(simulation.GetBackendType(), PhysicsBackendType::MuJoCoCpu);
    draw_panel();
    EXPECT_EQ(simulation.GetBackendType(), PhysicsBackendType::MuJoCoCpu);
    EXPECT_EQ(panel->GetSelectedBackend(), PhysicsBackendType::MuJoCoCpu);
    EXPECT_EQ(panel->GetDisplayedBackend(), PhysicsBackendType::MuJoCoCpu);

    // Passive redraws when idle also never overwrite an externally selected backend.
    simulation.SetBackendType(PhysicsBackendType::Null);
    draw_panel();
    EXPECT_EQ(simulation.GetBackendType(), PhysicsBackendType::Null);
    EXPECT_EQ(panel->GetSelectedBackend(), PhysicsBackendType::Null);
    EXPECT_EQ(panel->GetDisplayedBackend(), PhysicsBackendType::Null);

    Object::Delete(panel);
    tree->GetRoot()->RemoveChild(edited_parent);
    editor->AddChild(edited_parent);
    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    std::filesystem::remove_all(project_dir);
}

namespace gobot {
namespace {

class P13CProxyOwnerTestNode : public Node3D {
    GOBCLASS(P13CProxyOwnerTestNode, Node3D)
public:
    Ref<Resource> resource;
    Ref<Resource> GetResource() const { return resource; }
    void SetResource(const Ref<Resource>& value) { resource = value; }
};

class P13CProxyHolderTestResource : public Resource {
    GOBCLASS(P13CProxyHolderTestResource, Resource)
public:
    Ref<Resource> GetMaterial() const { return material_; }
    void SetMaterial(const Ref<Resource>& value) { material_ = value; }

    Ref<Resource> GetTexture() const { return texture_; }
    void SetTexture(const Ref<Resource>& value) { texture_ = value; }

    float GetGain() const { return gain_; }
    void SetGain(float value) { gain_ = value; }

private:
    Ref<Resource> material_;
    Ref<Resource> texture_;
    float gain_{1.0f};
};

class P13CDelegatingProxyTestResource : public Resource {
    GOBCLASS(P13CDelegatingProxyTestResource, Resource)
public:
    [[nodiscard]] bool ShouldCloneForRuntimeScene() const override { return true; }

    Ref<Resource> GetHolder() const { return holder_; }
    void SetHolder(const Ref<Resource>& value) {
        holder_ = dynamic_pointer_cast<P13CProxyHolderTestResource>(value);
    }

    Ref<Resource> GetDirectMaterial() const { return direct_material_; }
    void SetDirectMaterial(const Ref<Resource>& value) { direct_material_ = value; }

    Ref<Resource> GetProxyMaterial() const {
        return holder_.IsValid() ? holder_->GetMaterial() : Ref<Resource>{};
    }
    void SetProxyMaterial(const Ref<Resource>& value) {
        if (holder_.IsValid()) {
            holder_->SetMaterial(value);
        }
    }

    Ref<Resource> GetProxyTexture() const {
        return holder_.IsValid() ? holder_->GetTexture() : Ref<Resource>{};
    }
    void SetProxyTexture(const Ref<Resource>& value) {
        if (holder_.IsValid()) {
            holder_->SetTexture(value);
        }
    }

    float GetProxyGain() const {
        return holder_.IsValid() ? holder_->GetGain() : 0.0f;
    }
    void SetProxyGain(float value) {
        if (holder_.IsValid()) {
            holder_->SetGain(value);
        }
    }

private:
    Ref<P13CProxyHolderTestResource> holder_;
    Ref<Resource> direct_material_;
};

class P13CReverseDelegatingProxyTestResource : public Resource {
    GOBCLASS(P13CReverseDelegatingProxyTestResource, Resource)
public:
    [[nodiscard]] bool ShouldCloneForRuntimeScene() const override { return true; }

    Ref<Resource> GetProxyMaterial() const {
        return holder_.IsValid() ? holder_->GetMaterial() : Ref<Resource>{};
    }
    void SetProxyMaterial(const Ref<Resource>& value) {
        if (holder_.IsValid()) {
            holder_->SetMaterial(value);
        }
    }

    Ref<Resource> GetProxyTexture() const {
        return holder_.IsValid() ? holder_->GetTexture() : Ref<Resource>{};
    }
    void SetProxyTexture(const Ref<Resource>& value) {
        if (holder_.IsValid()) {
            holder_->SetTexture(value);
        }
    }

    float GetProxyGain() const {
        return holder_.IsValid() ? holder_->GetGain() : 0.0f;
    }
    void SetProxyGain(float value) {
        if (holder_.IsValid()) {
            holder_->SetGain(value);
        }
    }

    Ref<Resource> GetHolder() const { return holder_; }
    void SetHolder(const Ref<Resource>& value) {
        holder_ = dynamic_pointer_cast<P13CProxyHolderTestResource>(value);
    }

private:
    Ref<P13CProxyHolderTestResource> holder_;
};

class P13CIndependentProxyTestResource : public P13CDelegatingProxyTestResource {
    GOBCLASS(P13CIndependentProxyTestResource, P13CDelegatingProxyTestResource)
public:
    Ref<Resource> Clone(bool copy_subresource = false) const override {
        if (copy_subresource) {
            return Resource::Clone(true);
        }
        auto copy = MakeRef<P13CIndependentProxyTestResource>();
        copy->SetHolder(GetHolder());
        copy->SetDirectMaterial(GetDirectMaterial());
        return copy;
    }
};

class P13CNonIsolatedProxyTestResource : public P13CDelegatingProxyTestResource {
    GOBCLASS(P13CNonIsolatedProxyTestResource, P13CDelegatingProxyTestResource)
public:
    [[nodiscard]] bool ShouldCloneForRuntimeScene() const override { return false; }
};

void RegisterP13CProxyInspectorTestTypes() {
    static bool registered = false;
    if (registered) {
        return;
    }
    registered = true;
    Class_<P13CProxyOwnerTestNode>("P13CProxyOwnerTestNode")
            .constructor()(CtorAsRawPtr)
            .property("owner", &P13CProxyOwnerTestNode::GetResource, &P13CProxyOwnerTestNode::SetResource);
    Class_<P13CProxyHolderTestResource>("P13CProxyHolderTestResource")
            .constructor()(CtorAsRawPtr)
            .property("material", &P13CProxyHolderTestResource::GetMaterial, &P13CProxyHolderTestResource::SetMaterial)
            .property("texture", &P13CProxyHolderTestResource::GetTexture, &P13CProxyHolderTestResource::SetTexture)
            .property("gain", &P13CProxyHolderTestResource::GetGain, &P13CProxyHolderTestResource::SetGain);
    Class_<P13CDelegatingProxyTestResource>("P13CDelegatingProxyTestResource")
            .constructor()(CtorAsRawPtr)
            .property("holder", &P13CDelegatingProxyTestResource::GetHolder, &P13CDelegatingProxyTestResource::SetHolder)(
                    RuntimeOwnedPropertySetters())
            .property("direct_material", &P13CDelegatingProxyTestResource::GetDirectMaterial, &P13CDelegatingProxyTestResource::SetDirectMaterial)(
                    RuntimeOwnedPropertySetters())
            .property("proxy_material", &P13CDelegatingProxyTestResource::GetProxyMaterial, &P13CDelegatingProxyTestResource::SetProxyMaterial)
            .property("proxy_texture", &P13CDelegatingProxyTestResource::GetProxyTexture, &P13CDelegatingProxyTestResource::SetProxyTexture)
            .property("proxy_gain", &P13CDelegatingProxyTestResource::GetProxyGain, &P13CDelegatingProxyTestResource::SetProxyGain);
    Class_<P13CReverseDelegatingProxyTestResource>("P13CReverseDelegatingProxyTestResource")
            .constructor()(CtorAsRawPtr)
            .property("proxy_material", &P13CReverseDelegatingProxyTestResource::GetProxyMaterial, &P13CReverseDelegatingProxyTestResource::SetProxyMaterial)
            .property("proxy_texture", &P13CReverseDelegatingProxyTestResource::GetProxyTexture, &P13CReverseDelegatingProxyTestResource::SetProxyTexture)
            .property("proxy_gain", &P13CReverseDelegatingProxyTestResource::GetProxyGain, &P13CReverseDelegatingProxyTestResource::SetProxyGain)
            .property("holder", &P13CReverseDelegatingProxyTestResource::GetHolder, &P13CReverseDelegatingProxyTestResource::SetHolder);
    Class_<P13CIndependentProxyTestResource>("P13CIndependentProxyTestResource")
            .constructor()(CtorAsRawPtr);
    Class_<P13CNonIsolatedProxyTestResource>("P13CNonIsolatedProxyTestResource")
            .constructor()(CtorAsRawPtr);
}

} // namespace
} // namespace gobot

TEST(TestEditorInteractions, p13c_runtime_inspector_blocks_shared_proxy_slot_writes) {
    using namespace gobot;

    RegisterP13CProxyInspectorTestTypes();

    const std::filesystem::path project_dir =
            std::filesystem::temp_directory_path() / "gobot_p13c_runtime_proxy_slot_guard";
    std::filesystem::remove_all(project_dir);
    std::filesystem::create_directories(project_dir);

    setenv("PYTHONNOUSERSITE", "1", 1);
    setenv("GOBOT_PYTHON_EXECUTABLE", GOBOT_TEST_PYTHON_EXECUTABLE, 1);
    setenv("PYTHONPATH", GOBOT_TEST_PYTHON_PATH, 1);
    setenv("HOME", "/tmp/gobot-test-home", 1);

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(project_dir.string()));
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;

    Node* edited_root = editor->GetEditedSceneRoot();
    ASSERT_NE(edited_root, nullptr);
    Node* edited_parent = edited_root->GetParent();
    ASSERT_NE(edited_parent, nullptr);
    editor->RemoveChild(edited_parent);
    tree->GetRoot()->AddChild(edited_parent);

    const std::string source =
            "import gobot\n"
            "class Script(gobot.NodeScript):\n"
            "    play_backend = gobot.PhysicsBackendType.Null\n";
    {
        std::ofstream script_out(project_dir / "declare_null.py");
        ASSERT_TRUE(script_out.good());
        script_out << source;
    }
    auto script = MakeRef<PythonScript>();
    script->SetPath("res://declare_null.py", false);
    script->SetSourceCode(source);
    edited_root->SetScript(script);

    auto material = MakeRef<PBRMaterial3D>();
    auto replacement_material = MakeRef<PBRMaterial3D>();
    auto direct_material = MakeRef<PBRMaterial3D>();
    auto texture = MakeRef<Texture2D>();
    auto replacement_texture = MakeRef<Texture2D>();

    auto holder = MakeRef<P13CProxyHolderTestResource>();
    holder->SetPathWithoutCache("res://p13c_source_external_holder.jres");
    holder->SetMaterial(material);
    holder->SetTexture(texture);
    holder->SetGain(7.5f);

    auto* delegating_node = Object::New<P13CProxyOwnerTestNode>();
    delegating_node->SetName("DelegatingProxyNode");
    auto delegating_owner = MakeRef<P13CDelegatingProxyTestResource>();
    delegating_owner->SetHolder(holder);
    delegating_owner->SetDirectMaterial(direct_material);
    delegating_node->SetResource(delegating_owner);
    edited_root->AddChild(delegating_node);

    auto* reverse_node = Object::New<P13CProxyOwnerTestNode>();
    reverse_node->SetName("ReverseProxyNode");
    auto reverse_owner = MakeRef<P13CReverseDelegatingProxyTestResource>();
    reverse_owner->SetHolder(holder);
    reverse_node->SetResource(reverse_owner);
    edited_root->AddChild(reverse_node);

    auto* independent_node = Object::New<P13CProxyOwnerTestNode>();
    independent_node->SetName("IndependentProxyNode");
    auto independent_owner = MakeRef<P13CIndependentProxyTestResource>();
    independent_owner->SetHolder(holder);
    independent_owner->SetDirectMaterial(direct_material);
    independent_node->SetResource(independent_owner);
    edited_root->AddChild(independent_node);

    auto* non_isolated_node = Object::New<P13CProxyOwnerTestNode>();
    non_isolated_node->SetName("NonIsolatedProxyNode");
    auto non_isolated_owner = MakeRef<P13CNonIsolatedProxyTestResource>();
    non_isolated_owner->SetHolder(holder);
    non_isolated_node->SetResource(non_isolated_owner);
    edited_root->AddChild(non_isolated_node);

    auto empty_holder = MakeRef<P13CProxyHolderTestResource>();
    empty_holder->SetPathWithoutCache("res://p13c_source_empty_external_holder.jres");
    empty_holder->SetGain(0.0f);

    auto* empty_proxy_node = Object::New<P13CProxyOwnerTestNode>();
    empty_proxy_node->SetName("EmptyProxyNode");
    auto empty_proxy_owner = MakeRef<P13CDelegatingProxyTestResource>();
    empty_proxy_owner->SetHolder(empty_holder);
    empty_proxy_node->SetResource(empty_proxy_owner);
    edited_root->AddChild(empty_proxy_node);

    ASSERT_TRUE(editor->PlayScene()) << editor->GetScenePlaySessionLastError();

    auto assert_proxy_slot_blocked = [&](Resource* runtime_res, const std::string& prop_name, const Variant& new_val, bool is_resource_slot) {
        SCOPED_TRACE(std::string(runtime_res->GetClassStringName()) + "." + prop_name);
        Variant target(runtime_res);
        VariantCache cache(target);
        PropertyDataModel model(cache, runtime_res->GetType().get_property(prop_name));
        EXPECT_TRUE(model.IsRuntimeTarget());
        EXPECT_TRUE(model.IsPropertyReadOnly());
        EXPECT_FALSE(model.GetProvenanceInfo().disabled_reason.empty());
        EXPECT_FALSE(model.SetValue(new_val, false));
        if (is_resource_slot) {
            EXPECT_FALSE(EditorPropertyResource::CanMakeUnique(&model));
            EXPECT_FALSE(EditorPropertyResource::MakeUnique(&model));
            EXPECT_FALSE(EditorPropertyResource::ClearResource(&model));
        }
    };

    // 1. Delegating proxy: proxy_material, proxy_texture, proxy_gain are blocked; owned direct_material stays writable.
    auto* live_delegating = Object::PointerCastTo<P13CProxyOwnerTestNode>(
            editor->GetActiveSceneRoot()->GetNodeOrNull(NodePath("DelegatingProxyNode")));
    ASSERT_NE(live_delegating, nullptr);
    auto runtime_delegating = dynamic_pointer_cast<P13CDelegatingProxyTestResource>(live_delegating->resource);
    ASSERT_TRUE(runtime_delegating.IsValid());
    ASSERT_NE(runtime_delegating.Get(), delegating_owner.Get());
    EXPECT_TRUE(editor->IsRuntimeObject(runtime_delegating.Get()));
    EXPECT_FALSE(editor->IsRuntimeObject(holder.Get()));
    EXPECT_FALSE(EditorPropertyResource::InspectRuntimeResourceSharing(runtime_delegating.Get(), editor).is_shared);

    assert_proxy_slot_blocked(runtime_delegating.Get(), "proxy_material", Variant(Ref<Resource>(replacement_material)), true);
    assert_proxy_slot_blocked(runtime_delegating.Get(), "proxy_texture", Variant(Ref<Resource>(replacement_texture)), true);
    assert_proxy_slot_blocked(runtime_delegating.Get(), "proxy_gain", Variant(99.0f), false);
    EXPECT_EQ(holder->GetMaterial().Get(), material.Get());
    EXPECT_EQ(holder->GetTexture().Get(), texture.Get());
    EXPECT_FLOAT_EQ(holder->GetGain(), 7.5f);

    {
        Variant target(runtime_delegating.Get());
        VariantCache cache(target);
        PropertyDataModel direct_model(cache, runtime_delegating->GetType().get_property("direct_material"));
        EXPECT_TRUE(direct_model.IsRuntimeTarget());
        EXPECT_FALSE(direct_model.IsPropertyReadOnly());
        EXPECT_TRUE(EditorPropertyResource::ClearResource(&direct_model));
        EXPECT_FALSE(runtime_delegating->GetDirectMaterial().IsValid());
        EXPECT_EQ(delegating_owner->GetDirectMaterial().Get(), direct_material.Get());
    }

    // 2. Reverse registration order delegating proxy: proxy_material, proxy_texture, proxy_gain all blocked.
    auto* live_reverse = Object::PointerCastTo<P13CProxyOwnerTestNode>(
            editor->GetActiveSceneRoot()->GetNodeOrNull(NodePath("ReverseProxyNode")));
    ASSERT_NE(live_reverse, nullptr);
    auto runtime_reverse = dynamic_pointer_cast<P13CReverseDelegatingProxyTestResource>(live_reverse->resource);
    ASSERT_TRUE(runtime_reverse.IsValid());
    ASSERT_NE(runtime_reverse.Get(), reverse_owner.Get());
    assert_proxy_slot_blocked(runtime_reverse.Get(), "proxy_material", Variant(Ref<Resource>(replacement_material)), true);
    assert_proxy_slot_blocked(runtime_reverse.Get(), "proxy_texture", Variant(Ref<Resource>(replacement_texture)), true);
    assert_proxy_slot_blocked(runtime_reverse.Get(), "proxy_gain", Variant(42.0f), false);
    EXPECT_EQ(holder->GetMaterial().Get(), material.Get());
    EXPECT_EQ(holder->GetTexture().Get(), texture.Get());
    EXPECT_FLOAT_EQ(holder->GetGain(), 7.5f);

    // 3. Independent shallow Clone(false) proxy: unverified reflected slots are also blocked in Play Inspector.
    auto* live_independent = Object::PointerCastTo<P13CProxyOwnerTestNode>(
            editor->GetActiveSceneRoot()->GetNodeOrNull(NodePath("IndependentProxyNode")));
    ASSERT_NE(live_independent, nullptr);
    auto runtime_independent = dynamic_pointer_cast<P13CIndependentProxyTestResource>(live_independent->resource);
    ASSERT_TRUE(runtime_independent.IsValid());
    ASSERT_NE(runtime_independent.Get(), independent_owner.Get());
    assert_proxy_slot_blocked(runtime_independent.Get(), "proxy_material", Variant(Ref<Resource>(replacement_material)), true);
    EXPECT_EQ(holder->GetMaterial().Get(), material.Get());

    // 4. Make Unique during Play Mode on a non-isolated proxy resource also marks its shared proxy slots read-only.
    auto* live_non_isolated = Object::PointerCastTo<P13CProxyOwnerTestNode>(
            editor->GetActiveSceneRoot()->GetNodeOrNull(NodePath("NonIsolatedProxyNode")));
    ASSERT_NE(live_non_isolated, nullptr);
    ASSERT_EQ(live_non_isolated->resource.Get(), non_isolated_owner.Get());
    {
        Variant node_target(live_non_isolated);
        VariantCache node_cache(node_target);
        PropertyDataModel owner_model(node_cache, live_non_isolated->GetType().get_property("owner"));
        ASSERT_TRUE(owner_model.IsRuntimeTarget());
        ASSERT_TRUE(EditorPropertyResource::MakeUnique(&owner_model));
    }
    auto unique_runtime = dynamic_pointer_cast<P13CNonIsolatedProxyTestResource>(live_non_isolated->resource);
    ASSERT_TRUE(unique_runtime.IsValid());
    ASSERT_NE(unique_runtime.Get(), non_isolated_owner.Get());
    EXPECT_TRUE(editor->IsRuntimeObject(unique_runtime.Get()));
    assert_proxy_slot_blocked(unique_runtime.Get(), "proxy_material", Variant(Ref<Resource>(replacement_material)), true);
    assert_proxy_slot_blocked(unique_runtime.Get(), "proxy_texture", Variant(Ref<Resource>(replacement_texture)), true);
    assert_proxy_slot_blocked(unique_runtime.Get(), "proxy_gain", Variant(123.0f), false);
    EXPECT_EQ(holder->GetMaterial().Get(), material.Get());
    EXPECT_EQ(holder->GetTexture().Get(), texture.Get());
    EXPECT_FLOAT_EQ(holder->GetGain(), 7.5f);

    auto* live_empty = Object::PointerCastTo<P13CProxyOwnerTestNode>(
            editor->GetActiveSceneRoot()->GetNodeOrNull(NodePath("EmptyProxyNode")));
    ASSERT_NE(live_empty, nullptr);
    auto runtime_empty = dynamic_pointer_cast<P13CDelegatingProxyTestResource>(live_empty->resource);
    ASSERT_TRUE(runtime_empty.IsValid());
    ASSERT_NE(runtime_empty.Get(), empty_proxy_owner.Get());
    {
        Variant node_target(live_empty);
        VariantCache node_cache(node_target);
        PropertyDataModel owner_model(node_cache, live_empty->GetType().get_property("owner"));
        for (bool make_unique : {false, true}) {
            SCOPED_TRACE(make_unique);
            if (make_unique) {
                ASSERT_TRUE(EditorPropertyResource::MakeUnique(&owner_model));
                auto unique = dynamic_pointer_cast<P13CDelegatingProxyTestResource>(live_empty->resource);
                ASSERT_TRUE(unique.IsValid());
                ASSERT_NE(unique.Get(), runtime_empty.Get());
                runtime_empty = std::move(unique);
            }
            EXPECT_EQ(runtime_empty->GetHolder().Get(), empty_holder.Get());
            EXPECT_FALSE(runtime_empty->IsRuntimePropertyReadOnly("proxy_material"));
            EXPECT_FALSE(runtime_empty->IsRuntimePropertyReadOnly("proxy_gain"));
            assert_proxy_slot_blocked(runtime_empty.Get(), "proxy_material", Variant(Ref<Resource>(replacement_material)), true);
            assert_proxy_slot_blocked(runtime_empty.Get(), "proxy_texture", Variant(Ref<Resource>(replacement_texture)), true);
            assert_proxy_slot_blocked(runtime_empty.Get(), "proxy_gain", Variant(123.0f), false);

            Variant target(runtime_empty.Get());
            VariantCache cache(target);
            PropertyDataModel direct_model(cache, runtime_empty->GetType().get_property("direct_material"));
            EXPECT_FALSE(direct_model.IsPropertyReadOnly());
            EXPECT_FALSE(runtime_empty->GetDirectMaterial().IsValid());
            ASSERT_TRUE(direct_model.SetValue(Variant(Ref<Resource>(replacement_material)), false));
            EXPECT_EQ(runtime_empty->GetDirectMaterial().Get(), replacement_material.Get());
            ASSERT_TRUE(EditorPropertyResource::ClearResource(&direct_model));
        }
    }

    ASSERT_TRUE(editor->StopScene());
    EXPECT_EQ(holder->GetMaterial().Get(), material.Get());
    EXPECT_EQ(holder->GetTexture().Get(), texture.Get());
    EXPECT_FLOAT_EQ(holder->GetGain(), 7.5f);
    EXPECT_EQ(delegating_owner->GetProxyMaterial().Get(), material.Get());
    EXPECT_EQ(delegating_owner->GetDirectMaterial().Get(), direct_material.Get());
    EXPECT_FALSE(empty_holder->GetMaterial().IsValid());
    EXPECT_FALSE(empty_holder->GetTexture().IsValid());
    EXPECT_FLOAT_EQ(empty_holder->GetGain(), 0.0f);
    EXPECT_FALSE(empty_proxy_owner->GetDirectMaterial().IsValid());

    tree->GetRoot()->RemoveChild(edited_parent);
    editor->AddChild(edited_parent);
    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    std::filesystem::remove_all(project_dir);
}

TEST(TestEditorInteractions, P14aInspectorMetadataGroupingConditionalVisibilityAndFilterSync) {
    using namespace gobot;

    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);

    // 1. Joint3D grouping, default_open, Continuous hiding limits while preserving values,
    //    Fixed hiding motion/limits/drive, drive_mode & affine_actuator_enabled conditions.
    auto* joint = Object::New<Joint3D>();
    joint->SetName("KneeJoint");
    joint->SetJointType(JointType::Revolute);
    joint->SetLowerLimit(-1.25);
    joint->SetUpperLimit(2.5);
    joint->SetDriveMode(JointDriveMode::Position);
    joint->SetAffineActuatorEnabled(false);

    Variant joint_var(joint);
    auto* inspector = Object::New<EditorInspector>(joint_var);

    const auto revolute_props = inspector->GetVisiblePropertyNames();
    const auto revolute_groups = inspector->GetVisibleGroupNames();
    EXPECT_TRUE(ContainsName(revolute_groups, "Kinematics"));
    EXPECT_TRUE(ContainsName(revolute_groups, "Limits"));
    EXPECT_TRUE(ContainsName(revolute_groups, "Dynamics"));
    EXPECT_TRUE(ContainsName(revolute_groups, "Drive"));
    EXPECT_TRUE(ContainsName(revolute_groups, "Affine Actuator"));

    EXPECT_TRUE(ContainsName(revolute_props, "joint_position"));
    EXPECT_TRUE(ContainsName(revolute_props, "initial_position"));
    EXPECT_TRUE(ContainsName(revolute_props, "lower_limit"));
    EXPECT_TRUE(ContainsName(revolute_props, "upper_limit"));
    EXPECT_TRUE(ContainsName(revolute_props, "drive_stiffness"));
    EXPECT_TRUE(ContainsName(revolute_props, "affine_actuator_enabled"));
    EXPECT_FALSE(ContainsName(revolute_props, "affine_actuator_control_gain"));

    // Verify Affine Actuator group is collapsed by default while Kinematics is open.
    bool checked_kinematics_open = false;
    bool checked_affine_collapsed = false;
    for (std::size_t i = 0; i < inspector->GetChildCount(); ++i) {
        auto* section = Object::PointerCastTo<EditorInspectorSection>(inspector->GetChild(static_cast<int>(i)));
        if (section == nullptr || section->GetSectionType() != Type::get<Joint3D>()) {
            continue;
        }
        for (std::size_t j = 0; j < section->GetChildCount(); ++j) {
            auto* group = Object::PointerCastTo<EditorInspectorGroup>(section->GetChild(static_cast<int>(j)));
            if (group == nullptr) {
                continue;
            }
            if (group->GetGroupName() == "Kinematics") {
                checked_kinematics_open = group->IsDefaultOpen();
            } else if (group->GetGroupName() == "Affine Actuator") {
                checked_affine_collapsed = !group->IsDefaultOpen();
            }
        }
    }
    EXPECT_TRUE(checked_kinematics_open);
    EXPECT_TRUE(checked_affine_collapsed);

    // Continuous hides lower_limit/upper_limit without discarding stored values; Revolute restores display.
    joint->SetJointType(JointType::Continuous);
    const auto continuous_props = inspector->GetVisiblePropertyNames();
    EXPECT_FALSE(ContainsName(continuous_props, "lower_limit"));
    EXPECT_FALSE(ContainsName(continuous_props, "upper_limit"));
    EXPECT_TRUE(ContainsName(continuous_props, "joint_position"));
    EXPECT_DOUBLE_EQ(joint->GetLowerLimit(), -1.25);
    EXPECT_DOUBLE_EQ(joint->GetUpperLimit(), 2.5);

    // Active filter stays synced when condition flips from hidden -> visible without re-invoking SetPropertyFilter.
    inspector->SetPropertyFilter("lower");
    EXPECT_FALSE(ContainsName(inspector->GetVisiblePropertyNames(), "lower_limit"));
    EXPECT_FALSE(ContainsName(inspector->GetVisibleGroupNames(), "Limits"));
    joint->SetJointType(JointType::Revolute);
    EXPECT_TRUE(ContainsName(inspector->GetVisiblePropertyNames(), "lower_limit"));
    EXPECT_TRUE(ContainsName(inspector->GetVisibleGroupNames(), "Limits"));
    EXPECT_DOUBLE_EQ(joint->GetLowerLimit(), -1.25);
    EXPECT_DOUBLE_EQ(joint->GetUpperLimit(), 2.5);

    // Group-name filtering matches conditional properties inside that group.
    joint->SetAffineActuatorEnabled(true);
    inspector->SetPropertyFilter("Affine");
    EXPECT_TRUE(ContainsName(inspector->GetVisiblePropertyNames(), "affine_actuator_control_gain"));
    inspector->SetPropertyFilter("");

    // Passive drive hides drive_stiffness/drive_damping; Fixed hides non-fixed groups.
    joint->SetDriveMode(JointDriveMode::Passive);
    EXPECT_FALSE(ContainsName(inspector->GetVisiblePropertyNames(), "drive_stiffness"));
    EXPECT_FALSE(ContainsName(inspector->GetVisiblePropertyNames(), "drive_damping"));

    joint->SetJointType(JointType::Fixed);
    const auto fixed_props = inspector->GetVisiblePropertyNames();
    const auto fixed_groups = inspector->GetVisibleGroupNames();
    EXPECT_TRUE(ContainsName(fixed_props, "joint_type"));
    EXPECT_TRUE(ContainsName(fixed_props, "parent_link"));
    EXPECT_FALSE(ContainsName(fixed_props, "axis"));
    EXPECT_FALSE(ContainsName(fixed_props, "joint_position"));
    EXPECT_FALSE(ContainsName(fixed_props, "drive_mode"));
    EXPECT_FALSE(ContainsName(fixed_groups, "Limits"));
    EXPECT_FALSE(ContainsName(fixed_groups, "Dynamics"));
    EXPECT_FALSE(ContainsName(fixed_groups, "Drive"));
    EXPECT_FALSE(ContainsName(fixed_groups, "Affine Actuator"));

    // 2. Link3D, RayCastSensor3D, SpotLight3D conditional visibility.
    auto* link = Object::New<Link3D>();
    link->SetHasInertial(false);
    Variant link_var(link);
    auto* link_inspector = Object::New<EditorInspector>(link_var);
    EXPECT_FALSE(ContainsName(link_inspector->GetVisiblePropertyNames(), "mass"));
    link->SetHasInertial(true);
    EXPECT_TRUE(ContainsName(link_inspector->GetVisiblePropertyNames(), "mass"));

    auto* ray_sensor = Object::New<RayCastSensor3D>();
    ray_sensor->SetPatternMode(RayPatternMode::Grid);
    Variant ray_var(ray_sensor);
    auto* ray_inspector = Object::New<EditorInspector>(ray_var);
    EXPECT_TRUE(ContainsName(ray_inspector->GetVisiblePropertyNames(), "grid_size"));
    EXPECT_TRUE(ContainsName(ray_inspector->GetVisiblePropertyNames(), "grid_resolution"));
    ray_sensor->SetPatternMode(RayPatternMode::Custom);
    EXPECT_FALSE(ContainsName(ray_inspector->GetVisiblePropertyNames(), "grid_size"));
    EXPECT_FALSE(ContainsName(ray_inspector->GetVisiblePropertyNames(), "grid_resolution"));

    auto* spot = Object::New<SpotLight3D>();
    spot->SetShadowEnabled(false);
    Variant spot_var(spot);
    auto* spot_inspector = Object::New<EditorInspector>(spot_var);
    EXPECT_FALSE(ContainsName(spot_inspector->GetVisiblePropertyNames(), "shadow_bias"));
    spot->SetShadowEnabled(true);
    EXPECT_TRUE(ContainsName(spot_inspector->GetVisiblePropertyNames(), "shadow_bias"));

    // 3. Headless ImGui frame render inside SceneTree exercises every Section/Group/Property Begin/End.
    joint->SetJointType(JointType::Revolute);
    joint->SetDriveMode(JointDriveMode::Position);
    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();
    tree->GetRoot()->AddChild(inspector);
    tree->GetRoot()->AddChild(link_inspector);
    tree->GetRoot()->AddChild(spot_inspector);

    ImGuiContext* imgui_ctx = ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(900.0f, 700.0f);
    unsigned char* font_pixels = nullptr;
    int font_w = 0;
    int font_h = 0;
    io.Fonts->GetTexDataAsRGBA32(&font_pixels, &font_w, &font_h);
    ImGui::NewFrame();
    ImGui::Begin("P14aMetadataRenderTest");
    inspector->OnImGui();
    link_inspector->OnImGui();
    spot_inspector->OnImGui();
    ImGui::End();
    ImGui::EndFrame();
    ImGui::DestroyContext(imgui_ctx);

    tree->GetRoot()->RemoveChild(inspector);
    tree->GetRoot()->RemoveChild(link_inspector);
    tree->GetRoot()->RemoveChild(spot_inspector);
    Object::Delete(inspector);
    Object::Delete(link_inspector);
    Object::Delete(ray_inspector);
    Object::Delete(spot_inspector);
    Object::Delete(joint);
    Object::Delete(link);
    Object::Delete(ray_sensor);
    Object::Delete(spot);
    tree->Finalize();
    Object::Delete(tree);
    EditorInspector::RemoveInspectorPlugin(default_plugin);
}

TEST(TestEditorInteractions, P14aInspectorMetadataUnitRulesAndRadiansDegreesConversion) {
    using namespace gobot;

    auto* joint = Object::New<Joint3D>();
    joint->SetJointType(JointType::Revolute);
    Variant joint_var(joint);
    VariantCache cache(joint_var);

    PropertyDataModel pos_model(cache, joint->GetType().get_property("joint_position"));
    PropertyDataModel init_pos_model(cache, joint->GetType().get_property("initial_position"));
    PropertyDataModel vel_model(cache, joint->GetType().get_property("velocity_limit"));
    PropertyDataModel effort_model(cache, joint->GetType().get_property("effort_limit"));

    // Revolute: deg / deg/s / Nm with radian <-> degree conversion on position and velocity.
    EXPECT_EQ(pos_model.GetDisplayUnit().unit, "deg");
    EXPECT_TRUE(pos_model.GetDisplayUnit().radians_as_degrees);
    EXPECT_EQ(init_pos_model.GetDisplayUnit().unit, "deg");
    EXPECT_TRUE(init_pos_model.GetDisplayUnit().radians_as_degrees);
    EXPECT_EQ(vel_model.GetDisplayUnit().unit, "deg/s");
    EXPECT_TRUE(vel_model.GetDisplayUnit().radians_as_degrees);
    EXPECT_EQ(effort_model.GetDisplayUnit().unit, "Nm");
    EXPECT_FALSE(effort_model.GetDisplayUnit().radians_as_degrees);

    constexpr double kHalfPi = 1.5707963267948966;
    EXPECT_NEAR(pos_model.ToDisplayScalar(kHalfPi), 90.0, 1.0e-6);
    double stored = 0.0;
    ASSERT_TRUE(pos_model.FromDisplayScalar(90.0, &stored));
    EXPECT_NEAR(stored, kHalfPi, 1.0e-6);
    EXPECT_FALSE(pos_model.FromDisplayScalar(std::numeric_limits<double>::quiet_NaN(), &stored));
    EXPECT_FALSE(pos_model.FromDisplayScalar(std::numeric_limits<double>::infinity(), &stored));

    // Prismatic: m / m/s / N with identity scaling.
    joint->SetJointType(JointType::Prismatic);
    EXPECT_EQ(pos_model.GetDisplayUnit().unit, "m");
    EXPECT_FALSE(pos_model.GetDisplayUnit().radians_as_degrees);
    EXPECT_EQ(init_pos_model.GetDisplayUnit().unit, "m");
    EXPECT_FALSE(init_pos_model.GetDisplayUnit().radians_as_degrees);
    EXPECT_EQ(vel_model.GetDisplayUnit().unit, "m/s");
    EXPECT_FALSE(vel_model.GetDisplayUnit().radians_as_degrees);
    EXPECT_EQ(effort_model.GetDisplayUnit().unit, "N");
    EXPECT_NEAR(pos_model.ToDisplayScalar(2.5), 2.5, 1.0e-9);
    ASSERT_TRUE(pos_model.FromDisplayScalar(2.5, &stored));
    EXPECT_NEAR(stored, 2.5, 1.0e-9);

    // Camera3D and SpotLight3D range metadata checks.
    auto* cam = Object::New<Camera3D>();
    Variant cam_var(cam);
    VariantCache cam_cache(cam_var);
    PropertyDataModel fov_model(cam_cache, cam->GetType().get_property("fov_y"));
    EXPECT_EQ(fov_model.GetDisplayUnit().unit, "deg");
    EXPECT_FALSE(fov_model.GetDisplayUnit().radians_as_degrees);
    ASSERT_TRUE(fov_model.GetPropertyInfo().range.has_value());
    EXPECT_TRUE(fov_model.GetPropertyInfo().range->use_slider);
    EXPECT_DOUBLE_EQ(*fov_model.GetPropertyInfo().range->min, 1.0);
    EXPECT_DOUBLE_EQ(*fov_model.GetPropertyInfo().range->max, 179.0);

    Object::Delete(cam);
    Object::Delete(joint);
}

TEST(TestEditorInteractions, P14aNestedResourceInspectorMetadataGroupingAndConditionalVisibility) {
    using namespace gobot;

    auto render_server = std::make_unique<RenderServer>();
    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);

    auto mat = MakeRef<PBRMaterial3D>();
    mat->SetAlphaMode(AlphaMode::Opaque);
    mat->SetNormalTexture(Ref<Texture2D>());
    mat->SetOcclusionTexture(Ref<Texture2D>());

    auto visible = EditorPropertyResource::GetVisibleNestedPropertyNames(mat.Get());
    EXPECT_TRUE(ContainsName(visible, "albedo"));
    EXPECT_TRUE(ContainsName(visible, "metallic"));
    EXPECT_TRUE(ContainsName(visible, "roughness"));
    EXPECT_FALSE(ContainsName(visible, "alpha_cutoff"));
    EXPECT_FALSE(ContainsName(visible, "normal_scale"));
    EXPECT_FALSE(ContainsName(visible, "occlusion_strength"));

    mat->SetAlphaMode(AlphaMode::Mask);
    auto normal_tex = MakeRef<Texture2D>();
    auto occ_tex = MakeRef<Texture2D>();
    mat->SetNormalTexture(normal_tex);
    mat->SetOcclusionTexture(occ_tex);

    visible = EditorPropertyResource::GetVisibleNestedPropertyNames(mat.Get());
    EXPECT_TRUE(ContainsName(visible, "alpha_cutoff"));
    EXPECT_TRUE(ContainsName(visible, "normal_scale"));
    EXPECT_TRUE(ContainsName(visible, "occlusion_strength"));

    auto* mesh_node = Object::New<MeshInstance3D>();
    mesh_node->SetName("MatHolder");
    mesh_node->SetMaterial(mat);

    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();
    Variant mesh_var(mesh_node);
    auto* inspector = Object::New<EditorInspector>(mesh_var);
    tree->GetRoot()->AddChild(inspector);

    ImGuiContext* imgui_ctx = ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(900.0f, 700.0f);
    unsigned char* font_pixels = nullptr;
    int font_w = 0;
    int font_h = 0;
    io.Fonts->GetTexDataAsRGBA32(&font_pixels, &font_w, &font_h);
    ImGui::NewFrame();
    ImGui::Begin("P14aNestedResourceRenderTest");
    inspector->OnImGui();
    ImGui::End();
    ImGui::EndFrame();
    ImGui::DestroyContext(imgui_ctx);

    tree->GetRoot()->RemoveChild(inspector);
    Object::Delete(inspector);
    Object::Delete(mesh_node);
    tree->Finalize();
    Object::Delete(tree);
    EditorInspector::RemoveInspectorPlugin(default_plugin);
}

TEST(TestEditorInteractions, P14bSequenceContainerLimitImpedanceFixedConstraintsAndSampleOffsets) {
    using namespace gobot;

    const auto project_dir = std::filesystem::temp_directory_path() / "gobot_p14b_seq_containers_test";
    std::filesystem::remove_all(project_dir);
    std::filesystem::create_directories(project_dir);
    ProjectSettings project_settings;
    ASSERT_TRUE(project_settings.SetProjectPath(project_dir.string()));

    RenderServer render_server;
    SimulationServer simulation;
    auto scene_loader = MakeRef<ResourceFormatLoaderScene>();
    auto scene_saver = MakeRef<ResourceFormatSaverScene>();
    ResourceLoader::AddResourceFormatLoader(scene_loader, true);
    ResourceSaver::AddResourceFormatSaver(scene_saver, true);
    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);

    // Save source scene with Joint3D and RayCastSensor3D.
    {
        auto* src_root = Object::New<Node3D>();
        src_root->SetName("AssetRoot");
        auto* src_joint = Object::New<Joint3D>();
        src_joint->SetName("Knee");
        src_joint->SetJointType(JointType::Revolute);
        src_joint->SetDriveMode(JointDriveMode::Position);
        src_root->AddChild(src_joint);

        auto* src_ray = Object::New<RayCastSensor3D>();
        src_ray->SetName("Scanner");
        src_ray->SetPatternMode(RayPatternMode::Custom);
        src_ray->SetSampleOffsets({Vector3(0.0, 0.0, 0.0), Vector3(1.0, 0.0, 0.0)});
        src_root->AddChild(src_ray);

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(src_root));
        ASSERT_TRUE(ResourceSaver::Save(packed, "res://asset.jscn"));
        Object::Delete(src_root);
    }

    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    tree->GetRoot()->AddChild(editor);
    EngineContext* context = editor->GetEngineContext();
    ASSERT_NE(context, nullptr);

    // 1. Plain Joint3D: limit_impedance is fixed-size (5) with semantic labels and coupled validation.
    auto* plain_joint = Object::New<Joint3D>();
    plain_joint->SetName("PlainKnee");
    plain_joint->SetJointType(JointType::Revolute);
    plain_joint->SetDriveMode(JointDriveMode::Position);
    editor->GetEditedSceneRoot()->AddChild(plain_joint);

    Variant plain_joint_var(plain_joint);
    VariantCache plain_joint_cache(plain_joint_var);
    PropertyDataModel impedance_prop(plain_joint_cache, plain_joint->GetType().get_property("limit_impedance"));
    SequenceContainerDataModel impedance_seq(&impedance_prop);

    EXPECT_EQ(impedance_seq.GetSize(), 5u);
    EXPECT_FALSE(impedance_seq.CanResize());
    EXPECT_FALSE(impedance_seq.CanAddElement());
    EXPECT_FALSE(impedance_seq.CanRemoveElement());
    EXPECT_FALSE(impedance_seq.CanReorderElements());
    EXPECT_FALSE(impedance_seq.CanClear());
    EXPECT_EQ(impedance_seq.GetElementLabel(0), "min");
    EXPECT_EQ(impedance_seq.GetElementLabel(1), "max");
    EXPECT_EQ(impedance_seq.GetElementLabel(2), "width");
    EXPECT_EQ(impedance_seq.GetElementLabel(3), "midpoint");
    EXPECT_EQ(impedance_seq.GetElementLabel(4), "power");

    // Structural mutations are rejected without touching state or Undo stack.
    EXPECT_FALSE(impedance_seq.AppendDefaultElement());
    EXPECT_FALSE(impedance_seq.InsertElement(0, Variant(0.5)));
    EXPECT_FALSE(impedance_seq.RemoveElement(0));
    EXPECT_FALSE(impedance_seq.MoveElement(0, 1));
    EXPECT_FALSE(impedance_seq.Resize(6));
    EXPECT_FALSE(impedance_seq.Clear());
    EXPECT_FALSE(context->CanUndoSceneCommand());

    // Coupled-constraint rejection (min > max, power < 1, NaN) on plain node fails cleanly.
    const auto original_impedance = plain_joint->GetLimitImpedance();
    EXPECT_FALSE(impedance_seq.SetElementValue(0, Variant(0.99))); // min=0.99 > max=0.95
    EXPECT_FALSE(impedance_seq.SetElementValue(4, Variant(0.5)));  // power < 1
    EXPECT_FALSE(impedance_seq.SetElementValue(2, Variant(std::numeric_limits<double>::quiet_NaN())));
    EXPECT_EQ(plain_joint->GetLimitImpedance(), original_impedance);
    EXPECT_FALSE(context->CanUndoSceneCommand());

    // Valid element update succeeds and supports Undo/Redo.
    ASSERT_TRUE(impedance_seq.SetElementValue(0, Variant(0.85)));
    EXPECT_NEAR(plain_joint->GetLimitImpedance()[0], 0.85, 1.0e-5);
    EXPECT_EQ(impedance_prop.GetProvenanceInfo().provenance, PropertyProvenance::ModifiedFromDefault);
    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_NEAR(plain_joint->GetLimitImpedance()[0], original_impedance[0], 1.0e-5);
    EXPECT_EQ(impedance_prop.GetProvenanceInfo().provenance, PropertyProvenance::ClassDefault);
    ASSERT_TRUE(context->RedoSceneCommand());
    EXPECT_NEAR(plain_joint->GetLimitImpedance()[0], 0.85, 1.0e-5);

    // 2. Scene instance: edit limit_impedance & RayCastSensor3D::sample_offsets, verify Override + v4 round-trip + Revert.
    ASSERT_TRUE(editor->AddSceneToEditedScene("res://asset.jscn"));
    Node* inst_root = editor->GetEditedSceneRoot()->GetNodeOrNull(NodePath("AssetRoot"));
    ASSERT_NE(inst_root, nullptr);
    auto* inst_joint = Object::PointerCastTo<Joint3D>(inst_root->GetNodeOrNull(NodePath("Knee")));
    auto* inst_ray = Object::PointerCastTo<RayCastSensor3D>(inst_root->GetNodeOrNull(NodePath("Scanner")));
    ASSERT_NE(inst_joint, nullptr);
    ASSERT_NE(inst_ray, nullptr);

    Variant inst_joint_var(inst_joint);
    VariantCache inst_joint_cache(inst_joint_var);
    PropertyDataModel inst_imp_prop(inst_joint_cache, inst_joint->GetType().get_property("limit_impedance"));
    SequenceContainerDataModel inst_imp_seq(&inst_imp_prop);
    EXPECT_FALSE(inst_imp_seq.SetElementValue(0, Variant(0.98))); // rejected
    EXPECT_FALSE(inst_root->HasPropertyOverride(NodePath("Knee"), "limit_impedance"));
    ASSERT_TRUE(inst_imp_seq.SetElementValue(0, Variant(0.8)));
    EXPECT_TRUE(inst_root->HasPropertyOverride(NodePath("Knee"), "limit_impedance"));
    EXPECT_EQ(inst_imp_prop.GetProvenanceInfo().provenance, PropertyProvenance::AuthoredOverride);

    // Free-length sequence container: RayCastSensor3D::sample_offsets.
    Variant inst_ray_var(inst_ray);
    VariantCache inst_ray_cache(inst_ray_var);
    PropertyDataModel ray_offsets_prop(inst_ray_cache, inst_ray->GetType().get_property("sample_offsets"));
    SequenceContainerDataModel ray_offsets_seq(&ray_offsets_prop);
    EXPECT_TRUE(ray_offsets_seq.CanResize());
    EXPECT_TRUE(ray_offsets_seq.CanAddElement());
    EXPECT_TRUE(ray_offsets_seq.CanRemoveElement());
    EXPECT_TRUE(ray_offsets_seq.CanReorderElements());
    EXPECT_TRUE(ray_offsets_seq.CanClear());
    EXPECT_EQ(ray_offsets_seq.GetSize(), 2u);

    // Reject non-finite Vector3.
    EXPECT_FALSE(ray_offsets_seq.SetElementValue(
            0, Variant(Vector3(std::numeric_limits<RealType>::quiet_NaN(), 0.0, 0.0))));
    EXPECT_EQ(inst_ray->GetSampleOffsets().size(), 2u);

    ASSERT_TRUE(ray_offsets_seq.AppendDefaultElement());
    ASSERT_EQ(ray_offsets_seq.GetSize(), 3u);
    ASSERT_TRUE(ray_offsets_seq.SetElementValue(2, Variant(Vector3(2.0, 3.0, 4.0))));
    ASSERT_TRUE(ray_offsets_seq.MoveElement(2, 0));
    EXPECT_TRUE(inst_ray->GetSampleOffsets()[0].isApprox(Vector3(2.0, 3.0, 4.0)));
    ASSERT_TRUE(ray_offsets_seq.RemoveElement(1));
    ASSERT_EQ(inst_ray->GetSampleOffsets().size(), 2u);
    EXPECT_TRUE(inst_ray->GetSampleOffsets()[0].isApprox(Vector3(2.0, 3.0, 4.0)));
    EXPECT_TRUE(inst_ray->GetSampleOffsets()[1].isApprox(Vector3(1.0, 0.0, 0.0)));

    // Undo / Redo across Remove -> Move -> Set -> Append.
    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_EQ(inst_ray->GetSampleOffsets().size(), 3u);
    ASSERT_TRUE(context->RedoSceneCommand());
    EXPECT_EQ(inst_ray->GetSampleOffsets().size(), 2u);

    // Verify EditorInspector exposes limit_impedance, gear, and sample_offsets with container widgets.
    auto* joint_inspector = Object::New<EditorInspector>(inst_joint_var);
    EXPECT_TRUE(ContainsName(joint_inspector->GetVisiblePropertyNames(), "limit_impedance"));
    EXPECT_TRUE(ContainsName(joint_inspector->GetVisiblePropertyNames(), "gear"));
    auto* ray_inspector = Object::New<EditorInspector>(inst_ray_var);
    EXPECT_TRUE(ContainsName(ray_inspector->GetVisiblePropertyNames(), "sample_offsets"));

    // Save world as .jscn v4 and reload; verify container overrides round-trip faithfully.
    ASSERT_TRUE(editor->SaveEditedScene("res://world.jscn"));
    Ref<PackedScene> reloaded_scene = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load("res://world.jscn", "", ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(reloaded_scene.IsValid());
    Node* reloaded_world = reloaded_scene->Instantiate();
    ASSERT_NE(reloaded_world, nullptr);
    auto* reloaded_joint = Object::PointerCastTo<Joint3D>(reloaded_world->GetNodeOrNull(NodePath("AssetRoot/Knee")));
    auto* reloaded_ray = Object::PointerCastTo<RayCastSensor3D>(reloaded_world->GetNodeOrNull(NodePath("AssetRoot/Scanner")));
    ASSERT_NE(reloaded_joint, nullptr);
    ASSERT_NE(reloaded_ray, nullptr);
    EXPECT_NEAR(reloaded_joint->GetLimitImpedance()[0], 0.8, 1.0e-5);
    ASSERT_EQ(reloaded_ray->GetSampleOffsets().size(), 2u);
    EXPECT_TRUE(reloaded_ray->GetSampleOffsets()[0].isApprox(Vector3(2.0, 3.0, 4.0)));
    EXPECT_TRUE(reloaded_ray->GetSampleOffsets()[1].isApprox(Vector3(1.0, 0.0, 0.0)));
    Object::Delete(reloaded_world);

    // Revert to Source restores inherited container values.
    ASSERT_TRUE(inst_imp_prop.RevertToSource());
    EXPECT_NEAR(inst_joint->GetLimitImpedance()[0], 0.9, 1.0e-5);
    ASSERT_TRUE(ray_offsets_prop.RevertToSource());
    ASSERT_EQ(inst_ray->GetSampleOffsets().size(), 2u);
    EXPECT_TRUE(inst_ray->GetSampleOffsets()[0].isApprox(Vector3(0.0, 0.0, 0.0)));

    // Play Mode direct write path also enforces limit_impedance validation without mutating edited scene.
    ASSERT_TRUE(editor->StartScenePlaySession());
    auto* live_joint = Object::PointerCastTo<Joint3D>(
            editor->GetActiveSceneRoot()->GetNodeOrNull(NodePath("PlainKnee")));
    ASSERT_NE(live_joint, nullptr);
    Variant live_joint_var(live_joint);
    VariantCache live_joint_cache(live_joint_var);
    PropertyDataModel live_imp_prop(live_joint_cache, live_joint->GetType().get_property("limit_impedance"));
    SequenceContainerDataModel live_imp_seq(&live_imp_prop);
    EXPECT_FALSE(live_imp_seq.SetElementValue(0, Variant(0.99))); // rejected in Play direct path
    EXPECT_NEAR(live_joint->GetLimitImpedance()[0], 0.85, 1.0e-5);
    ASSERT_TRUE(live_imp_seq.SetElementValue(0, Variant(0.75)));
    EXPECT_NEAR(live_joint->GetLimitImpedance()[0], 0.75, 1.0e-5);
    ASSERT_TRUE(editor->StopScene());
    EXPECT_NEAR(plain_joint->GetLimitImpedance()[0], 0.85, 1.0e-5);

    Object::Delete(joint_inspector);
    Object::Delete(ray_inspector);
    tree->GetRoot()->RemoveChild(editor);
    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    EditorInspector::RemoveInspectorPlugin(default_plugin);
    ResourceLoader::RemoveResourceFormatLoader(scene_loader);
    ResourceSaver::RemoveResourceFormatSaver(scene_saver);
    std::filesystem::remove_all(project_dir);
}

TEST(TestEditorInteractions, P14bAssociativeFixedArrayResourceVectorAndLargePaginationContainers) {
    using namespace gobot;

    const auto project_dir = std::filesystem::temp_directory_path() / "gobot_p14b_assoc_containers_test";
    std::filesystem::remove_all(project_dir);
    std::filesystem::create_directories(project_dir);
    ProjectSettings project_settings;
    ASSERT_TRUE(project_settings.SetProjectPath(project_dir.string()));

    RenderServer render_server;
    SimulationServer simulation;
    auto scene_loader = MakeRef<ResourceFormatLoaderScene>();
    auto scene_saver = MakeRef<ResourceFormatSaverScene>();
    ResourceLoader::AddResourceFormatLoader(scene_loader, true);
    ResourceSaver::AddResourceFormatSaver(scene_saver, true);
    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);

    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    tree->GetRoot()->AddChild(editor);
    EngineContext* context = editor->GetEngineContext();
    ASSERT_NE(context, nullptr);

    auto* node = Object::New<P14BContainerTestNode>();
    node->SetName("ContainerHost");
    std::vector<std::uint32_t> bulk(100);
    for (std::uint32_t i = 0; i < 100; ++i) {
        bulk[i] = i * 2u;
    }
    node->SetBulkIndices(bulk);
    editor->GetEditedSceneRoot()->AddChild(node);

    Variant node_var(node);
    VariantCache node_cache(node_var);

    // 1. Fixed std::array<double, 3>: non-dynamic, editable elements, Undo/Redo works.
    PropertyDataModel fixed_prop(node_cache, node->GetType().get_property("fixed_weights"));
    SequenceContainerDataModel fixed_seq(&fixed_prop);
    EXPECT_FALSE(fixed_seq.IsDynamic());
    EXPECT_FALSE(fixed_seq.CanResize());
    EXPECT_EQ(fixed_seq.GetSize(), 3u);
    ASSERT_TRUE(fixed_seq.SetElementValue(1, Variant(9.5)));
    EXPECT_DOUBLE_EQ(node->GetFixedWeights()[1], 9.5);
    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_DOUBLE_EQ(node->GetFixedWeights()[1], 2.0);
    ASSERT_TRUE(context->RedoSceneCommand());
    EXPECT_DOUBLE_EQ(node->GetFixedWeights()[1], 9.5);

    // 2. std::vector<Ref<Material>>: resource references persist via .jscn SubResources.
    PropertyDataModel mats_prop(node_cache, node->GetType().get_property("material_slots"));
    SequenceContainerDataModel mats_seq(&mats_prop);
    auto mat = MakeRef<PBRMaterial3D>();
    mat->SetRoughness(0.35);
    ASSERT_TRUE(mats_seq.InsertElement(0, Variant(Ref<Material>(mat))));
    ASSERT_EQ(node->GetMaterialSlots().size(), 1u);
    EXPECT_EQ(node->GetMaterialSlots()[0].Get(), mat.Get());

    // 3. std::map<std::string, double>: insert, duplicate rejection, set value, rename key, remove, Undo/Redo.
    PropertyDataModel map_prop(node_cache, node->GetType().get_property("named_gains"));
    AssociativeContainerDataModel map_model(&map_prop);
    EXPECT_FALSE(map_model.IsKeyOnlyType());
    EXPECT_EQ(map_model.GetSize(), 2u);
    EXPECT_FALSE(map_model.InsertEntry(Variant(std::string("alpha")), Variant(99.0))); // duplicate rejected
    EXPECT_DOUBLE_EQ(node->GetNamedGains().at("alpha"), 1.5);

    ASSERT_TRUE(map_model.InsertEntry(Variant(std::string("gamma")), Variant(4.5)));
    EXPECT_EQ(node->GetNamedGains().size(), 3u);
    EXPECT_DOUBLE_EQ(node->GetNamedGains().at("gamma"), 4.5);

    ASSERT_TRUE(map_model.SetEntryValue(Variant(std::string("gamma")), Variant(7.25)));
    EXPECT_DOUBLE_EQ(node->GetNamedGains().at("gamma"), 7.25);

    // Non-finite map value rejected.
    EXPECT_FALSE(map_model.SetEntryValue(
            Variant(std::string("gamma")), Variant(std::numeric_limits<double>::infinity())));
    EXPECT_DOUBLE_EQ(node->GetNamedGains().at("gamma"), 7.25);

    // Rename key: duplicate target rejected, unique target succeeds atomically.
    EXPECT_FALSE(map_model.RenameKey(Variant(std::string("gamma")), Variant(std::string("alpha"))));
    ASSERT_TRUE(map_model.RenameKey(Variant(std::string("gamma")), Variant(std::string("delta"))));
    EXPECT_FALSE(node->GetNamedGains().contains("gamma"));
    EXPECT_DOUBLE_EQ(node->GetNamedGains().at("delta"), 7.25);

    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_TRUE(node->GetNamedGains().contains("gamma"));
    EXPECT_FALSE(node->GetNamedGains().contains("delta"));
    ASSERT_TRUE(context->RedoSceneCommand());
    EXPECT_DOUBLE_EQ(node->GetNamedGains().at("delta"), 7.25);

    // 4. std::unordered_map deterministic sorted display order.
    PropertyDataModel umap_prop(node_cache, node->GetType().get_property("unordered_counts"));
    AssociativeContainerDataModel umap_model(&umap_prop);
    const auto sorted_entries = umap_model.GetSortedEntries();
    ASSERT_EQ(sorted_entries.size(), 3u);
    EXPECT_EQ(sorted_entries[0].key.to_string(), "alpha");
    EXPECT_EQ(sorted_entries[1].key.to_string(), "mid");
    EXPECT_EQ(sorted_entries[2].key.to_string(), "zeta");

    // 5. std::set<std::string> key-only operations + duplicate rejection.
    PropertyDataModel set_prop(node_cache, node->GetType().get_property("tag_set"));
    AssociativeContainerDataModel set_model(&set_prop);
    EXPECT_TRUE(set_model.IsKeyOnlyType());
    EXPECT_FALSE(set_model.InsertKey(Variant(std::string("arm"))));
    ASSERT_TRUE(set_model.InsertKey(Variant(std::string("right"))));
    EXPECT_TRUE(node->GetTagSet().contains("right"));
    ASSERT_TRUE(set_model.RenameKey(Variant(std::string("right")), Variant(std::string("wrist"))));
    EXPECT_TRUE(node->GetTagSet().contains("wrist"));
    EXPECT_FALSE(node->GetTagSet().contains("right"));
    ASSERT_TRUE(set_model.RemoveKey(Variant(std::string("left"))));
    EXPECT_FALSE(node->GetTagSet().contains("left"));

    // 6. Save & reload .jscn v4 with sequence, associative, and resource-vector properties.
    ASSERT_TRUE(editor->SaveEditedScene("res://containers.jscn"));
    Ref<PackedScene> loaded = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load("res://containers.jscn", "", ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(loaded.IsValid());
    Node* loaded_root = loaded->Instantiate();
    ASSERT_NE(loaded_root, nullptr);
    auto* loaded_node = Object::PointerCastTo<P14BContainerTestNode>(
            loaded_root->GetNodeOrNull(NodePath("ContainerHost")));
    ASSERT_NE(loaded_node, nullptr);
    EXPECT_DOUBLE_EQ(loaded_node->GetFixedWeights()[1], 9.5);
    ASSERT_EQ(loaded_node->GetMaterialSlots().size(), 1u);
    ASSERT_TRUE(loaded_node->GetMaterialSlots()[0].IsValid());
    EXPECT_DOUBLE_EQ(loaded_node->GetNamedGains().at("delta"), 7.25);
    EXPECT_TRUE(loaded_node->GetTagSet().contains("wrist"));
    EXPECT_FALSE(loaded_node->GetTagSet().contains("left"));
    EXPECT_EQ(loaded_node->GetBulkIndices().size(), 100u);
    Object::Delete(loaded_root);

    // 7. Headless ImGui render of all container widgets (including 100-item paginated vector).
    auto* inspector = Object::New<EditorInspector>(node_var);
    tree->GetRoot()->AddChild(inspector);
    ImGuiContext* imgui_ctx = ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(900.0f, 700.0f);
    unsigned char* font_pixels = nullptr;
    int font_w = 0;
    int font_h = 0;
    io.Fonts->GetTexDataAsRGBA32(&font_pixels, &font_w, &font_h);
    ImGui::NewFrame();
    ImGui::Begin("P14bContainerRenderTest");
    inspector->OnImGui();
    ImGui::End();
    ImGui::EndFrame();
    ImGui::DestroyContext(imgui_ctx);

    tree->GetRoot()->RemoveChild(inspector);
    Object::Delete(inspector);
    tree->GetRoot()->RemoveChild(editor);
    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    EditorInspector::RemoveInspectorPlugin(default_plugin);
    ResourceLoader::RemoveResourceFormatLoader(scene_loader);
    ResourceSaver::RemoveResourceFormatSaver(scene_saver);
    std::filesystem::remove_all(project_dir);
}

namespace {

gobot::EditorBuiltInProperty* FindInspectorPropertyEditor(gobot::Node* node, const std::string& property_name) {
    if (node == nullptr) {
        return nullptr;
    }
    if (auto* prop = dynamic_cast<gobot::EditorBuiltInProperty*>(node);
        prop != nullptr && prop->GetPropertyName() == property_name) {
        return prop;
    }
    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        if (auto* found = FindInspectorPropertyEditor(node->GetChild(static_cast<int>(i)), property_name)) {
            return found;
        }
    }
    return nullptr;
}

} // namespace

TEST(TestEditorInteractions, p14c_multi_object_inspector_partial_readonly_undo_revert_reset_and_play_rollback) {
    using namespace gobot;

    auto scene_loader = MakeRef<ResourceFormatLoaderScene>();
    auto scene_saver = MakeRef<ResourceFormatSaverScene>();
    ResourceLoader::AddResourceFormatLoader(scene_loader, true);
    ResourceSaver::AddResourceFormatSaver(scene_saver, true);

    const std::filesystem::path project_dir =
            std::filesystem::temp_directory_path() / "gobot_p14c_multi_object_inspector_test";
    std::filesystem::remove_all(project_dir);
    std::filesystem::create_directories(project_dir);

    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(project_dir.string()));
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    auto* context = editor->GetEngineContext();
    Node* world = editor->GetEditedSceneRoot();
    ASSERT_NE(context, nullptr);
    ASSERT_NE(world, nullptr);

    // Save a reusable robot source scene with a joint at default stiffness=0, position=(2,0,0).
    Ref<PackedScene> robot_asset;
    {
        auto* src_robot = Object::New<Robot3D>();
        src_robot->SetName("RobotAsset");
        auto* src_joint = Object::New<Joint3D>();
        src_joint->SetName("Hip");
        src_joint->SetPosition(Vector3(2.0, 0.0, 0.0));
        src_joint->SetDriveStiffness(static_cast<RealType>(50.0));
        src_robot->AddChild(src_joint);

        robot_asset = MakeRef<PackedScene>();
        ASSERT_TRUE(robot_asset->Pack(src_robot));
        ASSERT_TRUE(ResourceSaver::Save(robot_asset, "res://robot_p14c.jscn"));
        robot_asset = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load("res://robot_p14c.jscn", "", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(robot_asset.IsValid());
        Object::Delete(src_robot);
    }

    // Build 3 joints: plain, scene-instance, and Motion-locked (position read-only).
    auto* plain_joint = Object::New<Joint3D>();
    plain_joint->SetName("PlainJoint");
    plain_joint->SetPosition(Vector3(1.0, 0.0, 0.0));
    plain_joint->SetDriveStiffness(static_cast<RealType>(10.0));
    world->AddChild(plain_joint);

    Node* inst_robot = robot_asset->Instantiate();
    ASSERT_NE(inst_robot, nullptr);
    inst_robot->SetName("InstRobotA");
    inst_robot->SetSceneInstance(robot_asset);
    world->AddChild(inst_robot);
    auto* inst_joint = Object::PointerCastTo<Joint3D>(inst_robot->GetNodeOrNull(NodePath("Hip")));
    ASSERT_NE(inst_joint, nullptr);

    auto* locked_robot = Object::New<Robot3D>();
    locked_robot->SetName("LockedRobot");
    auto* locked_joint = Object::New<Joint3D>();
    locked_joint->SetName("LockedJoint");
    locked_joint->SetPosition(Vector3(3.0, 0.0, 0.0));
    locked_joint->SetDriveStiffness(static_cast<RealType>(20.0));
    locked_robot->AddChild(locked_joint);
    world->AddChild(locked_robot);
    locked_robot->SetMode(RobotMode::Motion);
    locked_joint->SetJointPosition(static_cast<RealType>(0.5));
    ASSERT_FALSE(locked_joint->CanEditProperty("position"));

    // 1. Homogeneous multi-target inspector: partial read-only summary + atomic batch write + 1-step Undo.
    auto* inspector = Object::New<EditorInspector>(std::vector<Variant>{
            Variant(plain_joint), Variant(inst_joint), Variant(locked_joint)});
    tree->GetRoot()->AddChild(inspector);
    ASSERT_TRUE(inspector->IsMultiTarget());
    EXPECT_EQ(inspector->GetTargetCount(), 3u);

    auto* pos_editor = FindInspectorPropertyEditor(inspector, "position");
    ASSERT_NE(pos_editor, nullptr);
    PropertyDataModel* pos_model = pos_editor->GetPropertyDataModel();
    ASSERT_NE(pos_model, nullptr);
    EXPECT_TRUE(pos_model->HasMixedValues());
    const PropertyProvenanceInfo pos_prov = pos_model->GetProvenanceInfo();
    EXPECT_EQ(pos_prov.writable_target_count, 2u);
    EXPECT_EQ(pos_prov.readonly_target_count, 1u);
    EXPECT_EQ(pos_prov.multi_edit_summary, "Will modify 2/3 nodes (1 read-only)");

    ASSERT_TRUE(pos_model->SetValue(Variant(Vector3(5.0, 6.0, 7.0)), false, 0));
    EXPECT_TRUE(plain_joint->GetPosition().isApprox(Vector3(5.0, 6.0, 7.0), 1.0e-5));
    EXPECT_TRUE(inst_joint->GetPosition().isApprox(Vector3(5.0, 6.0, 7.0), 1.0e-5));
    EXPECT_TRUE(inst_robot->HasPropertyOverride(NodePath("Hip"), "position"));
    EXPECT_TRUE(locked_joint->GetPosition().isApprox(Vector3(3.0, 0.0, 0.0), 1.0e-5));

    // Single Undo restores both writable targets and clears the instance override.
    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_FALSE(context->CanUndoSceneCommand());
    EXPECT_TRUE(plain_joint->GetPosition().isApprox(Vector3(1.0, 0.0, 0.0), 1.0e-5));
    EXPECT_TRUE(inst_joint->GetPosition().isApprox(Vector3(2.0, 0.0, 0.0), 1.0e-5));
    EXPECT_FALSE(inst_robot->HasPropertyOverride(NodePath("Hip"), "position"));

    ASSERT_TRUE(context->RedoSceneCommand());
    EXPECT_TRUE(plain_joint->GetPosition().isApprox(Vector3(5.0, 6.0, 7.0), 1.0e-5));
    EXPECT_TRUE(inst_joint->GetPosition().isApprox(Vector3(5.0, 6.0, 7.0), 1.0e-5));

    // 2. RevertToSource and ResetToDefault skip already-default scene-instance targets (no spurious override).
    auto* inst_robot_default = robot_asset->Instantiate();
    ASSERT_NE(inst_robot_default, nullptr);
    inst_robot_default->SetName("InstRobotDefault");
    inst_robot_default->SetSceneInstance(robot_asset);
    world->AddChild(inst_robot_default);
    auto* inst_joint_default = Object::PointerCastTo<Joint3D>(inst_robot_default->GetNodeOrNull(NodePath("Hip")));
    ASSERT_NE(inst_joint_default, nullptr);
    plain_joint->SetDriveDamping(static_cast<RealType>(12.0));
    ASSERT_TRUE(inst_robot->SetPropertyOverride(NodePath("Hip"), "drive_stiffness", Variant(static_cast<RealType>(88.0))));

    auto* insp_reset = Object::New<EditorInspector>(std::vector<Variant>{
            Variant(plain_joint), Variant(inst_joint), Variant(inst_joint_default)});
    tree->GetRoot()->AddChild(insp_reset);

    auto* stiff_editor = FindInspectorPropertyEditor(insp_reset, "drive_stiffness");
    ASSERT_NE(stiff_editor, nullptr);
    ASSERT_TRUE(stiff_editor->GetPropertyDataModel()->RevertToSource());
    EXPECT_FALSE(inst_robot->HasPropertyOverride(NodePath("Hip"), "drive_stiffness"));
    EXPECT_NEAR(inst_joint->GetDriveStiffness(), 50.0, 1.0e-5);
    EXPECT_NEAR(plain_joint->GetDriveStiffness(), 10.0, 1.0e-5);

    auto* damp_editor = FindInspectorPropertyEditor(insp_reset, "drive_damping");
    ASSERT_NE(damp_editor, nullptr);
    ASSERT_TRUE(damp_editor->GetPropertyDataModel()->ResetToDefault());
    EXPECT_NEAR(plain_joint->GetDriveDamping(), 0.0, 1.0e-5);
    EXPECT_FALSE(inst_robot_default->HasPropertyOverride(NodePath("Hip"), "drive_damping"));

    tree->GetRoot()->RemoveChild(insp_reset);
    Object::Delete(insp_reset);
    tree->GetRoot()->RemoveChild(inspector);
    Object::Delete(inspector);

    // 3. Play Mode direct-write atomic rollback (including dependent properties AND silent-reject void setter).
    auto* coupled_a = Object::New<P14CSilentRejectCoupledNode>();
    coupled_a->SetName("CoupledA");
    coupled_a->SetOuterValue(static_cast<RealType>(40.0));
    coupled_a->SetInnerValue(static_cast<RealType>(25.0));
    coupled_a->SetRejectBelowTwenty(false);
    world->AddChild(coupled_a);

    auto* coupled_b = Object::New<P14CSilentRejectCoupledNode>();
    coupled_b->SetName("CoupledB");
    coupled_b->SetOuterValue(static_cast<RealType>(45.0));
    coupled_b->SetInnerValue(static_cast<RealType>(30.0));
    coupled_b->SetRejectBelowTwenty(true);
    world->AddChild(coupled_b);

    auto* spot_a = Object::New<SpotLight3D>();
    spot_a->SetName("PlaySpotA");
    spot_a->SetOuterAngle(static_cast<RealType>(40.0));
    spot_a->SetInnerAngle(static_cast<RealType>(25.0));
    world->AddChild(spot_a);

    auto* spot_b = Object::New<SpotLight3D>();
    spot_b->SetName("PlaySpotB");
    spot_b->SetOuterAngle(static_cast<RealType>(35.0));
    spot_b->SetInnerAngle(static_cast<RealType>(20.0));
    world->AddChild(spot_b);

    auto* edited_parent = world->GetParent();
    ASSERT_NE(edited_parent, nullptr);
    editor->RemoveChild(edited_parent);
    tree->GetRoot()->AddChild(edited_parent);
    context->MarkSceneClean();

    ASSERT_TRUE(editor->StartScenePlaySession());
    Node* runtime_root = editor->GetActiveSceneRoot();
    ASSERT_NE(runtime_root, nullptr);
    auto* rt_a = Object::PointerCastTo<P14CSilentRejectCoupledNode>(runtime_root->GetNodeOrNull(NodePath("CoupledA")));
    auto* rt_b = Object::PointerCastTo<P14CSilentRejectCoupledNode>(runtime_root->GetNodeOrNull(NodePath("CoupledB")));
    auto* rt_spot_a = Object::PointerCastTo<SpotLight3D>(runtime_root->GetNodeOrNull(NodePath("PlaySpotA")));
    auto* rt_spot_b = Object::PointerCastTo<SpotLight3D>(runtime_root->GetNodeOrNull(NodePath("PlaySpotB")));
    ASSERT_NE(rt_a, nullptr);
    ASSERT_NE(rt_b, nullptr);
    ASSERT_NE(rt_spot_a, nullptr);
    ASSERT_NE(rt_spot_b, nullptr);
    ASSERT_TRUE(editor->IsRuntimeNode(rt_a));
    ASSERT_TRUE(editor->IsRuntimeNode(rt_b));

    // Silent-reject setter on rt_b fails mid-batch -> rt_a must roll back BOTH outer_value and dependent inner_value!
    Variant rt_va(rt_a);
    Variant rt_vb(rt_b);
    VariantCache rt_ca(rt_va);
    VariantCache rt_cb(rt_vb);
    PropertyDataModel rt_coupled_model(
            {&rt_ca, &rt_cb},
            rt_a->GetType().get_property("outer_value"));
    EXPECT_FALSE(rt_coupled_model.SetValue(Variant(static_cast<RealType>(10.0)), false, 0));
    EXPECT_NEAR(rt_a->GetOuterValue(), 40.0, 1.0e-5);
    EXPECT_NEAR(rt_a->GetInnerValue(), 25.0, 1.0e-5);
    EXPECT_NEAR(rt_b->GetOuterValue(), 45.0, 1.0e-5);
    EXPECT_NEAR(rt_b->GetInnerValue(), 30.0, 1.0e-5);
    EXPECT_FALSE(editor->IsSceneDirty());

    // Valid write on Play runtime targets succeeds without dirtying edited scene.
    ASSERT_TRUE(rt_coupled_model.SetValue(Variant(static_cast<RealType>(22.0)), false, 0));
    EXPECT_NEAR(rt_a->GetOuterValue(), 22.0, 1.0e-5);
    EXPECT_NEAR(rt_a->GetInnerValue(), 22.0, 1.0e-5);
    EXPECT_NEAR(rt_b->GetOuterValue(), 22.0, 1.0e-5);
    EXPECT_NEAR(rt_b->GetInnerValue(), 22.0, 1.0e-5);
    EXPECT_FALSE(editor->IsSceneDirty());

    // Runtime SpotLight3D batch where second target gets NaN rejects atomically without modifying first light.
    Variant rt_sa_v(rt_spot_a);
    Variant rt_sb_v(rt_spot_b);
    VariantCache rt_sa_c(rt_sa_v);
    VariantCache rt_sb_c(rt_sb_v);
    PropertyDataModel rt_spot_model(
            {&rt_sa_c, &rt_sb_c},
            rt_spot_a->GetType().get_property("outer_angle"));
    EXPECT_FALSE(rt_spot_model.ApplyPerTargetValues(
            [](std::size_t idx, Variant* out_val) -> PropertyTargetApplyDecision {
                *out_val = idx == 0
                        ? Variant(static_cast<RealType>(10.0))
                        : Variant(std::numeric_limits<RealType>::quiet_NaN());
                return PropertyTargetApplyDecision::Write;
            },
            "PlaySpotInvalidBatch",
            false,
            0));
    EXPECT_NEAR(rt_spot_a->GetOuterAngle(), 40.0, 1.0e-5);
    EXPECT_NEAR(rt_spot_a->GetInnerAngle(), 25.0, 1.0e-5);

    editor->StopScenePlaySession();
    EXPECT_NEAR(coupled_a->GetOuterValue(), 40.0, 1.0e-5);
    EXPECT_NEAR(coupled_a->GetInnerValue(), 25.0, 1.0e-5);

    tree->GetRoot()->RemoveChild(edited_parent);
    editor->AddChild(edited_parent);
    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    EditorInspector::RemoveInspectorPlugin(default_plugin);
    ResourceLoader::RemoveResourceFormatLoader(scene_loader);
    ResourceSaver::RemoveResourceFormatSaver(scene_saver);
    std::filesystem::remove_all(project_dir);
}

TEST(TestEditorInteractions, p14c_heterogeneous_selection_vector_axis_unit_conflict_and_make_unique) {
    using namespace gobot;

    auto scene_loader = MakeRef<ResourceFormatLoaderScene>();
    auto scene_saver = MakeRef<ResourceFormatSaverScene>();
    ResourceLoader::AddResourceFormatLoader(scene_loader, true);
    ResourceSaver::AddResourceFormatSaver(scene_saver, true);

    const std::filesystem::path project_dir =
            std::filesystem::temp_directory_path() / "gobot_p14c_heterogeneous_selection_test";
    std::filesystem::remove_all(project_dir);
    std::filesystem::create_directories(project_dir);

    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(project_dir.string()));
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    auto* context = editor->GetEngineContext();
    Node* world = editor->GetEditedSceneRoot();

    // 1. Heterogeneous selection: Joint3D + MeshInstance3D -> common Node3D + Node sections only.
    auto* joint_rev = Object::New<Joint3D>();
    joint_rev->SetName("JointRev");
    joint_rev->SetJointType(JointType::Revolute);
    joint_rev->SetPosition(Vector3(1.0, 2.0, 3.0));
    world->AddChild(joint_rev);

    auto shared_mat = MakeRef<PBRMaterial3D>();
    shared_mat->SetRoughness(static_cast<RealType>(0.4));

    auto* mesh_a = Object::New<MeshInstance3D>();
    mesh_a->SetName("MeshA");
    mesh_a->SetMesh(MakeRef<BoxMesh>());
    mesh_a->SetMaterial(shared_mat);
    mesh_a->SetPosition(Vector3(10.0, 20.0, 30.0));
    world->AddChild(mesh_a);

    {
        auto* hetero_insp = Object::New<EditorInspector>(std::vector<Variant>{
                Variant(joint_rev), Variant(mesh_a)});
        tree->GetRoot()->AddChild(hetero_insp);

        const auto sections = hetero_insp->GetVisibleSectionNames();
        const auto props = hetero_insp->GetVisiblePropertyNames();
        EXPECT_TRUE(ContainsName(sections, "Node3D"));
        EXPECT_TRUE(ContainsName(sections, "Node"));
        EXPECT_FALSE(ContainsName(sections, "Joint3D"));
        EXPECT_FALSE(ContainsName(sections, "MeshInstance3D"));
        EXPECT_TRUE(ContainsName(props, "position"));
        EXPECT_FALSE(ContainsName(props, "joint_position"));
        EXPECT_FALSE(ContainsName(props, "material"));

        // Single-axis Vector3 edit preserves each node's distinct X and Y coordinates!
        auto* pos_ed = FindInspectorPropertyEditor(hetero_insp, "position");
        ASSERT_NE(pos_ed, nullptr);
        PropertyDataModel* pos_model = pos_ed->GetPropertyDataModel();
        EXPECT_TRUE(pos_model->HasMixedVectorComponent(0));
        EXPECT_TRUE(pos_model->HasMixedVectorComponent(1));
        EXPECT_TRUE(pos_model->HasMixedVectorComponent(2));

        ASSERT_TRUE(pos_model->SetVectorComponent(2, 99.0, false, 0));
        EXPECT_TRUE(joint_rev->GetPosition().isApprox(Vector3(1.0, 2.0, 99.0), 1.0e-5));
        EXPECT_TRUE(mesh_a->GetPosition().isApprox(Vector3(10.0, 20.0, 99.0), 1.0e-5));
        EXPECT_TRUE(pos_model->HasMixedVectorComponent(0));
        EXPECT_FALSE(pos_model->HasMixedVectorComponent(2));

        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_TRUE(joint_rev->GetPosition().isApprox(Vector3(1.0, 2.0, 3.0), 1.0e-5));
        EXPECT_TRUE(mesh_a->GetPosition().isApprox(Vector3(10.0, 20.0, 30.0), 1.0e-5));

        tree->GetRoot()->RemoveChild(hetero_insp);
        Object::Delete(hetero_insp);
    }

    // 2. Unit conflict (Revolute deg vs Prismatic m) disables joint_position; Continuous hides limits across selection.
    auto* joint_pris = Object::New<Joint3D>();
    joint_pris->SetName("JointPris");
    joint_pris->SetJointType(JointType::Prismatic);
    joint_pris->SetJointPosition(static_cast<RealType>(0.25));
    world->AddChild(joint_pris);

    {
        auto* unit_insp = Object::New<EditorInspector>(std::vector<Variant>{
                Variant(joint_rev), Variant(joint_pris)});
        tree->GetRoot()->AddChild(unit_insp);

        auto* q_ed = FindInspectorPropertyEditor(unit_insp, "joint_position");
        ASSERT_NE(q_ed, nullptr);
        PropertyDataModel* q_model = q_ed->GetPropertyDataModel();
        EXPECT_TRUE(q_model->GetDisplayUnit().has_conflict);
        EXPECT_TRUE(q_model->IsPropertyReadOnly());
        EXPECT_FALSE(q_model->SetValue(Variant(static_cast<RealType>(0.5)), false, 0));
        EXPECT_NEAR(joint_rev->GetJointPosition(), 0.0, 1.0e-5);
        EXPECT_NEAR(joint_pris->GetJointPosition(), 0.25, 1.0e-5);

        // Continuous + Revolute: lower_limit / upper_limit hidden via AND intersection.
        joint_pris->SetJointType(JointType::Continuous);
        auto* lower_ed = FindInspectorPropertyEditor(unit_insp, "lower_limit");
        ASSERT_NE(lower_ed, nullptr);
        EXPECT_FALSE(lower_ed->IsConditionallyVisible());
        joint_pris->SetJointType(JointType::Revolute);
        EXPECT_TRUE(lower_ed->IsConditionallyVisible());

        tree->GetRoot()->RemoveChild(unit_insp);
        Object::Delete(unit_insp);
    }

    // 3. Multi-target MakeUnique & ClearResource skip null scene-instance targets (no spurious override).
    auto* mesh_b = Object::New<MeshInstance3D>();
    mesh_b->SetName("MeshB");
    mesh_b->SetMesh(MakeRef<BoxMesh>());
    mesh_b->SetMaterial(shared_mat);
    world->AddChild(mesh_b);

    Ref<PackedScene> empty_mesh_asset;
    {
        auto* src_mesh = Object::New<MeshInstance3D>();
        src_mesh->SetName("EmptyMatMesh");
        src_mesh->SetMesh(MakeRef<BoxMesh>());
        empty_mesh_asset = MakeRef<PackedScene>();
        ASSERT_TRUE(empty_mesh_asset->Pack(src_mesh));
        ASSERT_TRUE(ResourceSaver::Save(empty_mesh_asset, "res://empty_mesh_p14c.jscn"));
        empty_mesh_asset = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load("res://empty_mesh_p14c.jscn", "", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(empty_mesh_asset.IsValid());
        Object::Delete(src_mesh);
    }
    auto* mesh_c = Object::PointerCastTo<MeshInstance3D>(empty_mesh_asset->Instantiate());
    ASSERT_NE(mesh_c, nullptr);
    mesh_c->SetName("MeshCInst");
    mesh_c->SetSceneInstance(empty_mesh_asset);
    world->AddChild(mesh_c);
    ASSERT_FALSE(mesh_c->GetMaterial().IsValid());

    {
        auto* mat_insp = Object::New<EditorInspector>(std::vector<Variant>{
                Variant(mesh_a), Variant(mesh_b), Variant(mesh_c)});
        tree->GetRoot()->AddChild(mat_insp);

        auto* mat_ed = FindInspectorPropertyEditor(mat_insp, "material");
        ASSERT_NE(mat_ed, nullptr);
        PropertyDataModel* mat_model = mat_ed->GetPropertyDataModel();
        ASSERT_TRUE(EditorPropertyResource::CanMakeUnique(mat_model));
        ASSERT_TRUE(EditorPropertyResource::MakeUnique(mat_model));

        ASSERT_TRUE(mesh_a->GetMaterial().IsValid());
        ASSERT_TRUE(mesh_b->GetMaterial().IsValid());
        EXPECT_NE(mesh_a->GetMaterial().Get(), shared_mat.Get());
        EXPECT_NE(mesh_b->GetMaterial().Get(), shared_mat.Get());
        EXPECT_NE(mesh_a->GetMaterial().Get(), mesh_b->GetMaterial().Get());
        EXPECT_FALSE(mesh_c->GetMaterial().IsValid());
        EXPECT_FALSE(mesh_c->HasPropertyOverride(NodePath("."), "material"));

        // Single Undo restores original shared material on both mesh_a and mesh_b.
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_EQ(mesh_a->GetMaterial().Get(), shared_mat.Get());
        EXPECT_EQ(mesh_b->GetMaterial().Get(), shared_mat.Get());

        // ClearResource clears mesh_a and mesh_b without authoring a spurious override on mesh_c.
        ASSERT_TRUE(EditorPropertyResource::ClearResource(mat_model));
        EXPECT_FALSE(mesh_a->GetMaterial().IsValid());
        EXPECT_FALSE(mesh_b->GetMaterial().IsValid());
        EXPECT_FALSE(mesh_c->HasPropertyOverride(NodePath("."), "material"));

        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_EQ(mesh_a->GetMaterial().Get(), shared_mat.Get());
        EXPECT_EQ(mesh_b->GetMaterial().Get(), shared_mat.Get());

        tree->GetRoot()->RemoveChild(mat_insp);
        Object::Delete(mat_insp);
    }

    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    EditorInspector::RemoveInspectorPlugin(default_plugin);
    ResourceLoader::RemoveResourceFormatLoader(scene_loader);
    ResourceSaver::RemoveResourceFormatSaver(scene_saver);
    std::filesystem::remove_all(project_dir);
}

TEST(TestEditorInteractions, p14c_multi_target_containers_per_target_edit_and_length_mismatch) {
    using namespace gobot;

    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);

    ProjectSettings settings;
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    auto* context = editor->GetEngineContext();
    Node* world = editor->GetEditedSceneRoot();

    // 1. Fixed-length coupled sequence container: Joint3D::limit_impedance (5 elements).
    auto* joint_a = Object::New<Joint3D>();
    joint_a->SetName("JointA");
    joint_a->SetLimitImpedance({static_cast<RealType>(0.90), static_cast<RealType>(0.95),
                                static_cast<RealType>(0.001), static_cast<RealType>(0.5),
                                static_cast<RealType>(2.0)});
    world->AddChild(joint_a);

    auto* joint_b = Object::New<Joint3D>();
    joint_b->SetName("JointB");
    joint_b->SetLimitImpedance({static_cast<RealType>(0.88), static_cast<RealType>(0.99),
                                static_cast<RealType>(0.002), static_cast<RealType>(0.4),
                                static_cast<RealType>(3.0)});
    world->AddChild(joint_b);

    {
        Variant va(joint_a);
        Variant vb(joint_b);
        VariantCache ca(va);
        VariantCache cb(vb);
        PropertyDataModel imp_prop({&ca, &cb}, joint_a->GetType().get_property("limit_impedance"));
        SequenceContainerDataModel imp_seq(&imp_prop);

        EXPECT_FALSE(imp_seq.CanAddElement());
        EXPECT_FALSE(imp_seq.CanRemoveElement());
        EXPECT_FALSE(imp_seq.CanReorderElements());
        EXPECT_FALSE(imp_seq.CanClear());
        EXPECT_TRUE(imp_seq.CanSetElement(0));
        EXPECT_TRUE(imp_seq.HasMixedElement(0));

        // Edit index 0: each joint keeps its own [1..4] elements!
        ASSERT_TRUE(imp_seq.SetElementValue(0, Variant(static_cast<RealType>(0.85))));
        EXPECT_NEAR(joint_a->GetLimitImpedance()[0], 0.85, 1.0e-5);
        EXPECT_NEAR(joint_a->GetLimitImpedance()[1], 0.95, 1.0e-5);
        EXPECT_NEAR(joint_a->GetLimitImpedance()[4], 2.0, 1.0e-5);
        EXPECT_NEAR(joint_b->GetLimitImpedance()[0], 0.85, 1.0e-5);
        EXPECT_NEAR(joint_b->GetLimitImpedance()[1], 0.99, 1.0e-5);
        EXPECT_NEAR(joint_b->GetLimitImpedance()[4], 3.0, 1.0e-5);

        // Index 0 = 0.97 is valid for joint_b (max=0.99) but invalid for joint_a (max=0.95) -> atomic reject!
        EXPECT_FALSE(imp_seq.SetElementValue(0, Variant(static_cast<RealType>(0.97))));
        EXPECT_NEAR(joint_a->GetLimitImpedance()[0], 0.85, 1.0e-5);
        EXPECT_NEAR(joint_b->GetLimitImpedance()[0], 0.85, 1.0e-5);

        // Single Undo restores both joints' original index 0 values.
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_NEAR(joint_a->GetLimitImpedance()[0], 0.90, 1.0e-5);
        EXPECT_NEAR(joint_b->GetLimitImpedance()[0], 0.88, 1.0e-5);
    }

    // 2. Variable-length sequence container with mismatched lengths: RayCastSensor3D::sample_offsets.
    auto* sensor_a = Object::New<RayCastSensor3D>();
    sensor_a->SetName("SensorA");
    sensor_a->SetSampleOffsets({Vector3(1.0, 0.0, 0.0), Vector3(0.0, 2.0, 0.0), Vector3(0.0, 0.0, 3.0)});
    world->AddChild(sensor_a);

    auto* sensor_b = Object::New<RayCastSensor3D>();
    sensor_b->SetName("SensorB");
    sensor_b->SetSampleOffsets({Vector3(4.0, 5.0, 6.0)});
    world->AddChild(sensor_b);

    {
        Variant va(sensor_a);
        Variant vb(sensor_b);
        VariantCache ca(va);
        VariantCache cb(vb);
        PropertyDataModel offsets_prop({&ca, &cb}, sensor_a->GetType().get_property("sample_offsets"));
        SequenceContainerDataModel offsets_seq(&offsets_prop);

        EXPECT_TRUE(offsets_seq.HasMixedSizes());
        EXPECT_TRUE(offsets_seq.CanSetElement(0));
        EXPECT_FALSE(offsets_seq.CanSetElement(1));
        EXPECT_FALSE(offsets_seq.CanSetElement(2));
        EXPECT_TRUE(offsets_seq.CanRemoveElementAt(0));
        EXPECT_FALSE(offsets_seq.CanRemoveElementAt(2));
        EXPECT_FALSE(offsets_seq.CanMoveElement(0, 1));

        // Edit index 0 modifies each sensor's own vector without overwriting sensor_a's [1] and [2].
        ASSERT_TRUE(offsets_seq.SetElementValue(0, Variant(Vector3(7.0, 8.0, 9.0))));
        ASSERT_EQ(sensor_a->GetSampleOffsets().size(), 3u);
        ASSERT_EQ(sensor_b->GetSampleOffsets().size(), 1u);
        EXPECT_TRUE(sensor_a->GetSampleOffsets()[0].isApprox(Vector3(7.0, 8.0, 9.0), 1.0e-5));
        EXPECT_TRUE(sensor_a->GetSampleOffsets()[1].isApprox(Vector3(0.0, 2.0, 0.0), 1.0e-5));
        EXPECT_TRUE(sensor_a->GetSampleOffsets()[2].isApprox(Vector3(0.0, 0.0, 3.0), 1.0e-5));
        EXPECT_TRUE(sensor_b->GetSampleOffsets()[0].isApprox(Vector3(7.0, 8.0, 9.0), 1.0e-5));

        // Out-of-bounds index on sensor_b is rejected without mutating either sensor.
        EXPECT_FALSE(offsets_seq.SetElementValue(2, Variant(Vector3(1.0, 1.0, 1.0))));
        EXPECT_TRUE(sensor_a->GetSampleOffsets()[2].isApprox(Vector3(0.0, 0.0, 3.0), 1.0e-5));

        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_TRUE(sensor_a->GetSampleOffsets()[0].isApprox(Vector3(1.0, 0.0, 0.0), 1.0e-5));
        EXPECT_TRUE(sensor_b->GetSampleOffsets()[0].isApprox(Vector3(4.0, 5.0, 6.0), 1.0e-5));
    }

    // 3. Multi-target associative container: shared key editable per-target, missing key rejected cleanly.
    auto* map_a = Object::New<P14BContainerTestNode>();
    map_a->SetName("MapA");
    map_a->SetNamedGains({{"alpha", 1.5}, {"only_a", 10.0}});
    world->AddChild(map_a);

    auto* map_b = Object::New<P14BContainerTestNode>();
    map_b->SetName("MapB");
    map_b->SetNamedGains({{"alpha", 2.5}, {"only_b", 20.0}});
    world->AddChild(map_b);

    {
        Variant va(map_a);
        Variant vb(map_b);
        VariantCache ca(va);
        VariantCache cb(vb);
        PropertyDataModel map_prop({&ca, &cb}, map_a->GetType().get_property("named_gains"));
        AssociativeContainerDataModel map_model(&map_prop);

        EXPECT_TRUE(map_model.CanSetEntryValue(Variant(std::string("alpha"))));
        EXPECT_FALSE(map_model.CanSetEntryValue(Variant(std::string("only_a"))));
        EXPECT_FALSE(map_model.CanRemoveKey(Variant(std::string("only_a"))));

        ASSERT_TRUE(map_model.SetEntryValue(Variant(std::string("alpha")), Variant(9.0)));
        EXPECT_DOUBLE_EQ(map_a->GetNamedGains().at("alpha"), 9.0);
        EXPECT_DOUBLE_EQ(map_a->GetNamedGains().at("only_a"), 10.0);
        EXPECT_DOUBLE_EQ(map_b->GetNamedGains().at("alpha"), 9.0);
        EXPECT_DOUBLE_EQ(map_b->GetNamedGains().at("only_b"), 20.0);

        EXPECT_FALSE(map_model.SetEntryValue(Variant(std::string("only_a")), Variant(50.0)));
        EXPECT_DOUBLE_EQ(map_a->GetNamedGains().at("only_a"), 10.0);

        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_DOUBLE_EQ(map_a->GetNamedGains().at("alpha"), 1.5);
        EXPECT_DOUBLE_EQ(map_b->GetNamedGains().at("alpha"), 2.5);
    }

    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    EditorInspector::RemoveInspectorPlugin(default_plugin);
}

TEST(TestEditorInteractions, p14c_scene_tree_imgui_multi_select_input_and_play_selection_sync) {
    using namespace gobot;

    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);

    ProjectSettings settings;
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    Node* edited_root = editor->GetEditedSceneRoot();
    ASSERT_NE(edited_root, nullptr);

    auto* node_a = Object::New<Node3D>();
    node_a->SetName("NodeA");
    edited_root->AddChild(node_a);

    auto* node_b = Object::New<Node3D>();
    node_b->SetName("NodeB");
    edited_root->AddChild(node_b);

    auto* node_c = Object::New<Node3D>();
    node_c->SetName("NodeC");
    edited_root->AddChild(node_c);

    auto* scene_panel = Object::New<SceneEditorPanel>();
    auto* inspector_panel = Object::New<InspectorPanel>();

    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(900.0f, 700.0f);
    while (io.Fonts->Fonts.Size < 2) {
        io.Fonts->AddFontDefault();
    }
    unsigned char* font_pixels = nullptr;
    int font_w = 0;
    int font_h = 0;
    io.Fonts->GetTexDataAsRGBA32(&font_pixels, &font_w, &font_h);

    auto render_frame = [&]() {
        io.DeltaTime = 1.0f / 60.0f;
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(420.0f, 600.0f), ImGuiCond_Always);
        ImGui::Begin("P14cSceneTreeInput");
        scene_panel->OnImGuiContent();
        ImGui::End();

        ImGui::SetNextWindowPos(ImVec2(440.0f, 0.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(420.0f, 600.0f), ImGuiCond_Always);
        ImGui::Begin("P14cInspectorPanel");
        inspector_panel->OnImGuiContent();
        ImGui::End();
        ImGui::EndFrame();
    };

    // Warmup frames so tree rows render and settle layout.
    render_frame();
    render_frame();

    auto get_row_click_pos = [&](const Node* node) -> ImVec2 {
        float x0 = 0.0f, y0 = 0.0f, x1 = 0.0f, y1 = 0.0f;
        EXPECT_TRUE(scene_panel->TryGetLastRenderedNodeRowRect(
                node->GetInstanceId(), &x0, &y0, &x1, &y1));
        return ImVec2(x0 + (x1 - x0) * 0.35f, 0.5f * (y0 + y1));
    };

    const ImVec2 pos_a = get_row_click_pos(node_a);
    const ImVec2 pos_b = get_row_click_pos(node_b);
    const ImVec2 pos_c = get_row_click_pos(node_c);

    // 1. Plain click NodeA -> single selection {NodeA}, Primary = NodeA.
    io.AddMousePosEvent(pos_a.x, pos_a.y);
    render_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_frame();
    EXPECT_EQ(editor->GetSelectionCount(), 1u);
    EXPECT_EQ(editor->GetSelected(), node_a);

    // 2. Ctrl + Left Press on NodeB -> {NodeA, NodeB}, Primary = NodeB.
    io.AddMousePosEvent(pos_b.x, pos_b.y);
    render_frame();
    io.AddKeyEvent(ImGuiMod_Ctrl, true);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_frame();
    EXPECT_EQ(editor->GetSelectionCount(), 2u);
    EXPECT_TRUE(editor->IsSelected(node_a));
    EXPECT_TRUE(editor->IsSelected(node_b));
    EXPECT_EQ(editor->GetSelected(), node_b);

    // 3. Release Ctrl and Left mouse button on NodeB -> MUST preserve {NodeA, NodeB} (no collapse!).
    io.AddKeyEvent(ImGuiMod_Ctrl, false);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_frame();
    EXPECT_EQ(editor->GetSelectionCount(), 2u);
    EXPECT_TRUE(editor->IsSelected(node_a));
    EXPECT_TRUE(editor->IsSelected(node_b));
    EXPECT_EQ(editor->GetSelected(), node_b);

    // 4. Right-click already-selected NodeA -> preserves {NodeA, NodeB}, promotes Primary to NodeA, opens NodeContext.
    io.AddMousePosEvent(pos_a.x, pos_a.y);
    render_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Right, true);
    render_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Right, false);
    render_frame();
    EXPECT_EQ(editor->GetSelectionCount(), 2u);
    EXPECT_TRUE(editor->IsSelected(node_a));
    EXPECT_TRUE(editor->IsSelected(node_b));
    EXPECT_EQ(editor->GetSelected(), node_a);

    // Next frame: NodeContext popup is open and STILL does not collapse selection!
    render_frame();
    EXPECT_TRUE(scene_panel->IsNodeContextPopupOpen());
    EXPECT_EQ(editor->GetSelectionCount(), 2u);
    EXPECT_TRUE(editor->IsSelected(node_a));
    EXPECT_TRUE(editor->IsSelected(node_b));
    EXPECT_EQ(editor->GetSelected(), node_a);

    // Close popup with Escape.
    io.AddKeyEvent(ImGuiKey_Escape, true);
    render_frame();
    io.AddKeyEvent(ImGuiKey_Escape, false);
    render_frame();
    EXPECT_FALSE(scene_panel->IsNodeContextPopupOpen());

    // 4b. Dragging an already-selected row away and releasing back on the same row must NOT collapse multi-selection.
    io.AddMousePosEvent(pos_a.x, pos_a.y);
    render_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_frame();
    EXPECT_EQ(editor->GetSelectionCount(), 2u);
    io.AddMousePosEvent(pos_a.x + 48.0f, pos_a.y + 32.0f);
    render_frame();
    io.AddMousePosEvent(pos_a.x, pos_a.y);
    render_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_frame();
    EXPECT_EQ(editor->GetSelectionCount(), 2u);
    EXPECT_TRUE(editor->IsSelected(node_a));
    EXPECT_TRUE(editor->IsSelected(node_b));

    // Wait past double-click window before performing a separate plain click on NodeA.
    io.DeltaTime = 0.5f;
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(420.0f, 600.0f), ImGuiCond_Always);
    ImGui::Begin("P14cSceneTreeInput");
    scene_panel->OnImGuiContent();
    ImGui::End();
    ImGui::EndFrame();

    // 5. Plain click NodeA (press preserves multi-selection for drag, release collapses to single), then Shift+Click NodeC.
    io.AddMousePosEvent(pos_a.x, pos_a.y);
    render_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_frame();
    EXPECT_EQ(editor->GetSelectionCount(), 2u);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_frame();
    EXPECT_EQ(editor->GetSelectionCount(), 1u);
    EXPECT_EQ(editor->GetSelected(), node_a);

    io.AddMousePosEvent(pos_c.x, pos_c.y);
    render_frame();
    io.AddKeyEvent(ImGuiMod_Shift, true);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    io.AddKeyEvent(ImGuiMod_Shift, false);
    render_frame();
    EXPECT_EQ(editor->GetSelectionCount(), 3u);
    EXPECT_TRUE(editor->IsSelected(node_a));
    EXPECT_TRUE(editor->IsSelected(node_b));
    EXPECT_TRUE(editor->IsSelected(node_c));
    EXPECT_EQ(editor->GetSelected(), node_c);

    // 6. Play Mode multi-selection sync & runtime node deletion safety.
    auto* edited_parent = edited_root->GetParent();
    ASSERT_NE(edited_parent, nullptr);
    editor->RemoveChild(edited_parent);
    tree->GetRoot()->AddChild(edited_parent);

    editor->SetSelectedNodes({node_a, node_b}, node_b);
    ASSERT_TRUE(editor->StartScenePlaySession());
    Node* runtime_root = editor->GetActiveSceneRoot();
    ASSERT_NE(runtime_root, nullptr);
    Node* rt_a = runtime_root->GetNodeOrNull(NodePath("NodeA"));
    Node* rt_b = runtime_root->GetNodeOrNull(NodePath("NodeB"));
    ASSERT_NE(rt_a, nullptr);
    ASSERT_NE(rt_b, nullptr);
    EXPECT_EQ(editor->GetSelectionCount(), 2u);
    EXPECT_TRUE(editor->IsSelected(rt_a));
    EXPECT_TRUE(editor->IsSelected(rt_b));
    EXPECT_EQ(editor->GetSelected(), rt_b);

    // Deleting runtime primary node removes it safely without dangling pointers.
    runtime_root->RemoveChild(rt_b);
    Object::Delete(rt_b);
    EXPECT_EQ(editor->GetSelectionCount(), 1u);
    EXPECT_EQ(editor->GetSelected(), rt_a);

    editor->StopScenePlaySession();
    EXPECT_EQ(editor->GetSelectionCount(), 1u);
    EXPECT_EQ(editor->GetSelected(), node_a);

    Object::Delete(inspector_panel);
    Object::Delete(scene_panel);
    tree->GetRoot()->RemoveChild(edited_parent);
    editor->AddChild(edited_parent);
    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    EditorInspector::RemoveInspectorPlugin(default_plugin);
}

TEST(TestEditorInteractions, p14_batch_write_in_outer_tx_is_atomic_and_physics_material_fixed_impedance_rejects) {
    using namespace gobot;

    ProjectSettings settings;
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    Node* edited_root = editor->GetEditedSceneRoot();
    auto* context = editor->GetEngineContext();
    ASSERT_NE(context, nullptr);

    auto* marker = Object::New<Node3D>();
    marker->SetName("Marker");
    edited_root->AddChild(marker);

    auto* spot_a = Object::New<SpotLight3D>();
    spot_a->SetName("SpotA");
    spot_a->SetOuterAngle(static_cast<RealType>(40.0));
    spot_a->SetInnerAngle(static_cast<RealType>(25.0));
    edited_root->AddChild(spot_a);

    auto* spot_b = Object::New<P14SilentRejectSpotLight3D>();
    spot_b->SetName("SpotB");
    spot_b->SetOuterAngle(static_cast<RealType>(40.0));
    spot_b->SetInnerAngle(static_cast<RealType>(25.0));
    spot_b->SetRejectBelowTwenty(true);
    edited_root->AddChild(spot_b);

    // 1. Failed multi-target batch inside an already-open outer transaction must roll back spot_a
    //    completely (including dependent inner_angle) and must NOT leak into the outer transaction.
    ASSERT_TRUE(context->BeginSceneTransaction("OuterTx"));
    ASSERT_TRUE(context->ExecuteSceneCommand(std::make_unique<SetNodePropertyCommand>(
            marker->GetInstanceId(), "position", Variant(Vector3(1.0, 2.0, 3.0)))));

    {
        Variant va(spot_a);
        Variant vb(spot_b);
        VariantCache ca(va);
        VariantCache cb(vb);
        PropertyDataModel outer_model(
                {&ca, &cb},
                Type::get<SpotLight3D>().get_property("outer_angle"));
        EXPECT_FALSE(outer_model.SetValue(Variant(static_cast<RealType>(10.0)), false, 0));
    }

    EXPECT_NEAR(spot_a->GetOuterAngle(), 40.0, 1.0e-5);
    EXPECT_NEAR(spot_a->GetInnerAngle(), 25.0, 1.0e-5);
    EXPECT_NEAR(spot_b->GetOuterAngle(), 40.0, 1.0e-5);
    EXPECT_NEAR(spot_b->GetInnerAngle(), 25.0, 1.0e-5);

    // Committing outer transaction commits Marker only, never the failed batch.
    ASSERT_TRUE(context->CommitSceneTransaction());
    EXPECT_TRUE(marker->GetPosition().isApprox(Vector3(1.0, 2.0, 3.0), 1.0e-5));
    EXPECT_NEAR(spot_a->GetOuterAngle(), 40.0, 1.0e-5);
    EXPECT_NEAR(spot_a->GetInnerAngle(), 25.0, 1.0e-5);

    // 2. PhysicsMaterial3D::contact_impedance has fixed-size=5 metadata and silent-reject resource setters fail cleanly.
    auto phys_mat = MakeRef<PhysicsMaterial3D>();
    const std::vector<RealType> original_imp = phys_mat->GetContactImpedance();
    ASSERT_EQ(original_imp.size(), 5u);

    Variant mat_var(phys_mat.Get());
    VariantCache mat_cache(mat_var);
    const Property imp_prop = phys_mat->GetType().get_property("contact_impedance");
    ASSERT_TRUE(imp_prop.is_valid());
    PropertyDataModel imp_model(mat_cache, imp_prop);
    EXPECT_EQ(imp_model.GetPropertyInfo().container_info.fixed_size, std::optional<std::size_t>(5u));
    EXPECT_FALSE(imp_model.GetPropertyInfo().container_info.resizable);

    SequenceContainerDataModel imp_seq(&imp_model);
    EXPECT_FALSE(imp_seq.CanAddElement());
    EXPECT_FALSE(imp_seq.CanRemoveElement());
    EXPECT_FALSE(imp_seq.CanClear());
    EXPECT_FALSE(imp_seq.CanReorderElements());
    EXPECT_FALSE(imp_seq.AppendDefaultElement());
    EXPECT_FALSE(imp_seq.RemoveElement(0));
    EXPECT_EQ(imp_seq.GetElementLabel(0), "min");
    EXPECT_EQ(imp_seq.GetElementLabel(4), "power");

    // Direct invalid length (6 elements) and invalid coupled impedance curve must return false.
    std::vector<RealType> six_elems = original_imp;
    six_elems.push_back(static_cast<RealType>(1.0));
    EXPECT_FALSE(imp_model.SetValue(Variant(six_elems), false, 0));
    EXPECT_EQ(phys_mat->GetContactImpedance(), original_imp);

    const std::vector<RealType> bad_curve = {
            static_cast<RealType>(0.98), static_cast<RealType>(0.95),
            static_cast<RealType>(0.001), static_cast<RealType>(0.5), static_cast<RealType>(2.0)};
    EXPECT_FALSE(imp_model.SetValue(Variant(bad_curve), false, 0));
    EXPECT_EQ(phys_mat->GetContactImpedance(), original_imp);

    // Runtime/headless direct path on resource silent-reject setter also returns false.
    PropertyDataModel runtime_imp_model(mat_cache, imp_prop, nullptr, false, {}, true);
    EXPECT_FALSE(runtime_imp_model.SetValue(Variant(six_elems), false, 0));
    EXPECT_FALSE(runtime_imp_model.SetValue(Variant(bad_curve), false, 0));
    EXPECT_EQ(phys_mat->GetContactImpedance(), original_imp);

    // Invalid contact_friction_mode on resource also returns false instead of falsely succeeding.
    PropertyDataModel mode_model(mat_cache, phys_mat->GetType().get_property("contact_friction_mode"));
    EXPECT_FALSE(mode_model.SetValue(Variant(std::string("not_a_mode")), false, 0));
    EXPECT_EQ(phys_mat->GetContactFrictionMode(), "auto");

    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
}

TEST(TestEditorInteractions, p14_container_imgui_add_button_stable_open_state_and_pagination_clamp) {
    using namespace gobot;

    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);

    ProjectSettings settings;
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    Node* edited_root = editor->GetEditedSceneRoot();

    auto* sensor = Object::New<RayCastSensor3D>();
    sensor->SetName("RaySensor");
    sensor->SetSampleOffsets({Vector3(1.0, 0.0, 0.0)});
    edited_root->AddChild(sensor);

    auto* map_node = Object::New<P14BContainerTestNode>();
    map_node->SetName("MapNode");
    edited_root->AddChild(map_node);

    Variant sensor_var(sensor);
    VariantCache sensor_cache(sensor_var);
    auto* seq_editor = Object::New<EditorPropertySequenceContainer>(
            TypeCategory::Array,
            std::make_unique<PropertyDataModel>(
                    sensor_cache,
                    sensor->GetType().get_property("sample_offsets")));

    Variant map_var(map_node);
    VariantCache map_cache(map_var);
    auto* map_editor = Object::New<EditorPropertyAssociativeContainer>(
            TypeCategory::Dictionary,
            std::make_unique<PropertyDataModel>(
                    map_cache,
                    map_node->GetType().get_property("named_gains")));

    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(900.0f, 900.0f);
    while (io.Fonts->Fonts.Size < 2) {
        io.Fonts->AddFontDefault();
    }
    unsigned char* font_pixels = nullptr;
    int font_w = 0;
    int font_h = 0;
    io.Fonts->GetTexDataAsRGBA32(&font_pixels, &font_w, &font_h);

    ImVec2 seq_origin{0.0f, 0.0f};
    float seq_height = 0.0f;
    float frame_h = 0.0f;
    float header_click_x = 0.0f;
    float add_click_x = 0.0f;
    float next_page_x = 0.0f;
    float page_row_y = 0.0f;

    auto render_seq_frame = [&]() {
        io.DeltaTime = 1.0f / 60.0f;
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(480.0f, 820.0f), ImGuiCond_Always);
        ImGui::Begin("P14ContainerUI");
        seq_origin = ImGui::GetCursorScreenPos();
        frame_h = ImGui::GetFrameHeight();
        const std::string label = fmt::format("Array [{}]", sensor->GetSampleOffsets().size());
        const ImGuiStyle& st = ImGui::GetStyle();
        const float text_w = ImGui::GetFontSize() + ImGui::CalcTextSize(label.c_str()).x + st.FramePadding.x * 2.0f;
        header_click_x = seq_origin.x + 12.0f;
        add_click_x = seq_origin.x + text_w + st.FramePadding.x + st.ItemSpacing.x +
                      ImGui::CalcTextSize(ICON_MDI_PLUS).x * 0.5f + st.FramePadding.x;

        // Pagination row coordinates when count > 32.
        const float indent_x = seq_origin.x + st.IndentSpacing;
        page_row_y = seq_origin.y + frame_h + st.ItemSpacing.y + ImGui::GetFontSize() * 0.5f;
        const std::string page_text = fmt::format("0-31 / {} (p.1/2)", sensor->GetSampleOffsets().size());
        const float prev_w = ImGui::CalcTextSize("<").x + st.FramePadding.x * 2.0f;
        const float page_text_w = ImGui::CalcTextSize(page_text.c_str()).x;
        next_page_x = indent_x + prev_w + st.ItemSpacing.x + page_text_w + st.ItemSpacing.x +
                      ImGui::CalcTextSize(">").x * 0.5f + st.FramePadding.x;

        seq_editor->OnImGuiContent();
        seq_height = ImGui::GetCursorScreenPos().y - seq_origin.y;
        ImGui::End();
        ImGui::EndFrame();
    };

    auto click_at = [&](float x, float y) {
        io.AddMousePosEvent(x, y);
        render_seq_frame();
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
        render_seq_frame();
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
        render_seq_frame();
    };

    render_seq_frame();
    render_seq_frame();
    const float closed_height = seq_height;

    // 1. Clicking '+' while collapsed must append an element and MUST NOT be stolen by header to expand.
    click_at(add_click_x, seq_origin.y + frame_h * 0.5f);
    EXPECT_EQ(sensor->GetSampleOffsets().size(), 2u);
    EXPECT_NEAR(seq_height, closed_height, 2.0f);

    // 2. Clicking header opens the container; clicking '+' again appends AND keeps container open (no collapse on count change).
    click_at(header_click_x, seq_origin.y + frame_h * 0.5f);
    EXPECT_GT(seq_height, closed_height + frame_h);

    click_at(add_click_x, seq_origin.y + frame_h * 0.5f);
    EXPECT_EQ(sensor->GetSampleOffsets().size(), 3u);
    EXPECT_GT(seq_height, closed_height + frame_h * 2.0f);

    // 3. Populate 33 items, navigate to page 2 (index 1), delete item 32 -> drops to 32 items and clamps back to page 0!
    std::vector<Vector3> offsets33;
    offsets33.reserve(33);
    for (int i = 0; i < 33; ++i) {
        offsets33.emplace_back(static_cast<RealType>(i), 0.0, 0.0);
    }
    sensor->SetSampleOffsets(offsets33);
    render_seq_frame();
    EXPECT_EQ(seq_editor->GetCurrentPageIndex(), 0u);

    click_at(next_page_x, page_row_y);
    EXPECT_EQ(seq_editor->GetCurrentPageIndex(), 1u);

    // On page 1 (only item 32), removing item 32 must clamp page_index back to 0 so page isn't empty.
    const float page2_height_before = seq_height;
    ASSERT_TRUE(seq_editor->GetContainerModel().RemoveElement(32));
    render_seq_frame();
    EXPECT_EQ(sensor->GetSampleOffsets().size(), 32u);
    EXPECT_EQ(seq_editor->GetCurrentPageIndex(), 0u);
    EXPECT_GT(seq_height, page2_height_before + frame_h * 10.0f);

    // 4. Associative container also clamps page_index when dropping from 33 entries to 32 entries.
    std::map<std::string, double> gains33;
    for (int i = 0; i < 33; ++i) {
        gains33[fmt::format("k{:02d}", i)] = static_cast<double>(i);
    }
    map_node->SetNamedGains(gains33);
    auto render_map_frame = [&]() {
        io.DeltaTime = 1.0f / 60.0f;
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(480.0f, 820.0f), ImGuiCond_Always);
        ImGui::Begin("P14MapContainerUI");
        map_editor->OnImGuiContent();
        ImGui::End();
        ImGui::EndFrame();
    };
    render_map_frame();
    ASSERT_TRUE(map_editor->GetContainerModel().RemoveKey(Variant(std::string("k32"))));
    render_map_frame();
    EXPECT_EQ(map_node->GetNamedGains().size(), 32u);
    EXPECT_EQ(map_editor->GetCurrentPageIndex(), 0u);

    Object::Delete(seq_editor);
    Object::Delete(map_editor);
    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    EditorInspector::RemoveInspectorPlugin(default_plugin);
}

TEST(TestEditorInteractions, p14_viewport_ctrl_click_toggles_selection_and_nested_material_drag_is_one_undo) {
    using namespace gobot;

    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);

    ProjectSettings settings;
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    Node* edited_root = editor->GetEditedSceneRoot();
    auto* context = editor->GetEngineContext();
    ASSERT_NE(context, nullptr);

    auto* box_a = Object::New<MeshInstance3D>();
    box_a->SetName("BoxA");
    box_a->SetMesh(MakeRef<BoxMesh>());
    box_a->SetPosition(Vector3(-2.0, 0.0, 0.0));
    auto mat_a = MakeRef<PBRMaterial3D>();
    mat_a->SetMetallic(static_cast<RealType>(0.0));
    box_a->SetMaterial(mat_a);
    edited_root->AddChild(box_a);

    auto* box_b = Object::New<MeshInstance3D>();
    box_b->SetName("BoxB");
    box_b->SetMesh(MakeRef<BoxMesh>());
    box_b->SetPosition(Vector3(2.0, 0.0, 0.0));
    edited_root->AddChild(box_b);

    auto* edited_parent = edited_root->GetParent();
    ASSERT_NE(edited_parent, nullptr);
    editor->RemoveChild(edited_parent);
    tree->GetRoot()->AddChild(edited_parent);

    auto* node3d_editor = Node3DEditor::GetInstance();
    ASSERT_NE(node3d_editor, nullptr);
    node3d_editor->ApplySceneViewState({
            .eye = Vector3(0.0, -8.0, 0.0),
            .at = Vector3(0.0, 0.0, 0.0),
            .up = Vector3::UnitZ(),
            .fov_y = 50.0,
    });
    auto* camera = node3d_editor->GetCamera3D();
    ASSERT_NE(camera, nullptr);
    const ImVec2 vp_pos{0.0f, 0.0f};
    const ImVec2 vp_size{800.0f, 600.0f};
    camera->SetAspect(static_cast<RealType>(vp_size.x / vp_size.y));

    auto project_world = [&](const Vector3& world_pt) -> ImVec2 {
        const Matrix4 vp = camera->GetProjectionMatrix() * camera->GetViewMatrix();
        const Vector4 clip = vp * Vector4(world_pt.x(), world_pt.y(), world_pt.z(), 1.0);
        const double ndc_x = clip.x() / clip.w();
        const double ndc_y = clip.y() / clip.w();
        return ImVec2(
                vp_pos.x + static_cast<float>((ndc_x * 0.5 + 0.5) * vp_size.x),
                vp_pos.y + static_cast<float>((0.5 - ndc_y * 0.5) * vp_size.y));
    };

    auto* viewport_panel = Object::New<SceneView3DPanel>();

    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(900.0f, 700.0f);
    while (io.Fonts->Fonts.Size < 2) {
        io.Fonts->AddFontDefault();
    }
    unsigned char* font_pixels = nullptr;
    int font_w = 0;
    int font_h = 0;
    io.Fonts->GetTexDataAsRGBA32(&font_pixels, &font_w, &font_h);

    auto tick_viewport = [&]() {
        io.DeltaTime = 1.0f / 60.0f;
        ImGui::NewFrame();
        viewport_panel->ProcessViewportInput(edited_root, vp_pos, vp_size, true, false);
        ImGui::EndFrame();
    };

    const ImVec2 screen_a = project_world(box_a->GetGlobalTransform().translation());
    const ImVec2 screen_b = project_world(box_b->GetGlobalTransform().translation());

    // 1. Plain left-click BoxA -> selects BoxA.
    io.AddMousePosEvent(screen_a.x, screen_a.y);
    tick_viewport();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    tick_viewport();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    tick_viewport();
    EXPECT_EQ(editor->GetSelectionCount(), 1u);
    EXPECT_EQ(editor->GetSelected(), box_a);

    // 2. Ctrl+LeftClick BoxB -> toggles BoxB into multi-selection {BoxA, BoxB} on release (not press).
    io.AddMousePosEvent(screen_b.x, screen_b.y);
    tick_viewport();
    io.AddKeyEvent(ImGuiMod_Ctrl, true);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    tick_viewport();
    EXPECT_EQ(editor->GetSelectionCount(), 1u);
    EXPECT_EQ(editor->GetSelected(), box_a);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    tick_viewport();
    EXPECT_EQ(editor->GetSelectionCount(), 2u);
    EXPECT_TRUE(editor->IsSelected(box_a));
    EXPECT_TRUE(editor->IsSelected(box_b));
    EXPECT_EQ(editor->GetSelected(), box_b);
    io.AddKeyEvent(ImGuiMod_Ctrl, false);
    tick_viewport();

    // 3. Ctrl+LeftClick BoxB again -> toggles BoxB off on release -> {BoxA}.
    io.AddKeyEvent(ImGuiMod_Ctrl, true);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    tick_viewport();
    EXPECT_EQ(editor->GetSelectionCount(), 2u);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    tick_viewport();
    EXPECT_EQ(editor->GetSelectionCount(), 1u);
    EXPECT_EQ(editor->GetSelected(), box_a);
    io.AddKeyEvent(ImGuiMod_Ctrl, false);
    tick_viewport();

    // 3a. Ctrl+LeftClick with small jitter (3 px < 6 px threshold) toggles selection WITHOUT rotating camera.
    {
        static Input* test_input = Input::GetInstance() != nullptr ? Input::GetInstance() : Object::New<Input>();
        test_input->Reset();
        const Vector3 eye_before = camera->GetViewMatrixEye();
        const Vector3 at_before = camera->GetViewMatrixAt();

        const int start_x = static_cast<int>(screen_b.x);
        const int start_y = static_cast<int>(screen_b.y);
        const int jitter_x = start_x + 3;
        const int jitter_y = start_y;

        Event::Fire(MouseMovedEvent(start_x, start_y, 0, 0, MouseButtonMask{}));
        io.AddMousePosEvent(static_cast<float>(start_x), static_cast<float>(start_y));
        tick_viewport();
        node3d_editor->UpdateCamera(1.0 / 60.0);

        Event::Fire(KeyPressedEvent(KeyCode::LeftCtrl, KeyModifiers::None, 0));
        Event::Fire(MouseButtonPressedEvent(MouseButton::Left, 0, 0, MouseButtonClickMode::Single));
        io.AddKeyEvent(ImGuiMod_Ctrl, true);
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
        tick_viewport();
        node3d_editor->UpdateCamera(1.0 / 60.0);

        Event::Fire(MouseMovedEvent(jitter_x, jitter_y, 0, 0, MouseButtonMask{}));
        io.AddMousePosEvent(static_cast<float>(jitter_x), static_cast<float>(jitter_y));
        tick_viewport();
        node3d_editor->UpdateCamera(1.0 / 60.0);

        Event::Fire(MouseButtonReleasedEvent(MouseButton::Left, 0, 0, MouseButtonClickMode::Single));
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
        tick_viewport();
        node3d_editor->UpdateCamera(1.0 / 60.0);

        Event::Fire(KeyReleasedEvent(KeyCode::LeftCtrl, KeyModifiers::None));
        io.AddKeyEvent(ImGuiMod_Ctrl, false);
        tick_viewport();

        EXPECT_TRUE(camera->GetViewMatrixEye().isApprox(eye_before, 1.0e-6))
                << "Ctrl+LeftClick with 3 px jitter (< 6 px threshold) must not rotate camera.";
        EXPECT_TRUE(camera->GetViewMatrixAt().isApprox(at_before, 1.0e-6));
        EXPECT_EQ(editor->GetSelectionCount(), 2u);
        EXPECT_TRUE(editor->IsSelected(box_a));
        EXPECT_TRUE(editor->IsSelected(box_b));

        // Reset selection back to {BoxA} for Step 3b.
        editor->SetSelected(box_a);
        io.AddMousePosEvent(screen_b.x, screen_b.y);
        tick_viewport();
    }

    // 3b. Ctrl+LeftDrag starting on a model (BoxB) must orbit camera and MUST NOT change selection.
    {
        static Input* test_input = Input::GetInstance() != nullptr ? Input::GetInstance() : Object::New<Input>();
        test_input->Reset();
        const Vector3 eye_before = camera->GetViewMatrixEye();

        const int start_x = static_cast<int>(screen_b.x);
        const int start_y = static_cast<int>(screen_b.y);
        const int drag_x = start_x + 48;
        const int drag_y = start_y;

        Event::Fire(MouseMovedEvent(start_x, start_y, 0, 0, MouseButtonMask{}));
        io.AddMousePosEvent(screen_b.x, screen_b.y);
        tick_viewport();

        Event::Fire(KeyPressedEvent(KeyCode::LeftCtrl, KeyModifiers::None, 0));
        Event::Fire(MouseButtonPressedEvent(MouseButton::Left, 0, 0, MouseButtonClickMode::Single));
        io.AddKeyEvent(ImGuiMod_Ctrl, true);
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
        tick_viewport();
        node3d_editor->UpdateCamera(1.0 / 60.0);

        Event::Fire(MouseMovedEvent(drag_x, drag_y, 0, 0, MouseButtonMask{}));
        io.AddMousePosEvent(static_cast<float>(drag_x), static_cast<float>(drag_y));
        tick_viewport();
        node3d_editor->UpdateCamera(1.0 / 60.0);

        Event::Fire(MouseButtonReleasedEvent(MouseButton::Left, 0, 0, MouseButtonClickMode::Single));
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
        tick_viewport();
        node3d_editor->UpdateCamera(1.0 / 60.0);

        Event::Fire(KeyReleasedEvent(KeyCode::LeftCtrl, KeyModifiers::None));
        io.AddKeyEvent(ImGuiMod_Ctrl, false);
        tick_viewport();

        EXPECT_GT((camera->GetViewMatrixEye() - eye_before).norm(), 1.0e-3)
                << "Ctrl+LeftDrag starting on a model must orbit the camera.";
        EXPECT_EQ(editor->GetSelectionCount(), 1u)
                << "Ctrl+LeftDrag starting on a model must not toggle selection.";
        EXPECT_EQ(editor->GetSelected(), box_a);
        EXPECT_FALSE(editor->IsSelected(box_b));

        // Restore camera for subsequent projection checks.
        node3d_editor->ApplySceneViewState({
                .eye = Vector3(0.0, -8.0, 0.0),
                .at = Vector3(0.0, 0.0, 0.0),
                .up = Vector3::UnitZ(),
                .fov_y = 50.0,
        });
    }

    // 3c. Ctrl+LeftClick on an already-selected NON-PRIMARY inherited mesh must deselect that mesh
    //     rather than adding the scene instance root.
    {
        auto* proto_root = Object::New<Node3D>();
        proto_root->SetName("ProtoRobot");
        auto* proto_mesh = Object::New<MeshInstance3D>();
        proto_mesh->SetName("InheritedBox");
        proto_mesh->SetMesh(MakeRef<BoxMesh>());
        proto_root->AddChild(proto_mesh);

        Ref<PackedScene> proto_scene = MakeRef<PackedScene>();
        ASSERT_TRUE(proto_scene->Pack(proto_root));
        Object::Delete(proto_root);

        auto* inst = Object::PointerCastTo<Node3D>(proto_scene->Instantiate());
        ASSERT_NE(inst, nullptr);
        inst->SetName("RobotInst");
        inst->SetSceneInstance(proto_scene);
        inst->SetPosition(Vector3(0.0, 0.0, 2.0));
        edited_root->AddChild(inst);
        auto* inherited_mesh = Object::PointerCastTo<MeshInstance3D>(inst->GetNodeOrNull(NodePath("InheritedBox")));
        ASSERT_NE(inherited_mesh, nullptr);
        ASSERT_EQ(Node::FindOutermostSceneInstance(inherited_mesh, edited_root), inst);

        editor->SetSelectedNodes({inherited_mesh, box_a}, box_a);
        ASSERT_EQ(editor->GetSelectionCount(), 2u);
        ASSERT_EQ(editor->GetSelected(), box_a);
        ASSERT_TRUE(editor->IsSelected(inherited_mesh));
        ASSERT_FALSE(editor->IsSelected(inst));

        const ImVec2 screen_inst = project_world(inherited_mesh->GetGlobalTransform().translation());
        io.AddMousePosEvent(screen_inst.x, screen_inst.y);
        tick_viewport();
        io.AddKeyEvent(ImGuiMod_Ctrl, true);
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
        tick_viewport();
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
        tick_viewport();
        io.AddKeyEvent(ImGuiMod_Ctrl, false);
        tick_viewport();

        EXPECT_EQ(editor->GetSelectionCount(), 1u);
        EXPECT_EQ(editor->GetSelected(), box_a);
        EXPECT_FALSE(editor->IsSelected(inherited_mesh));
        EXPECT_FALSE(editor->IsSelected(inst));

        // Restore pointer to BoxB for Alt+Click test below.
        io.AddMousePosEvent(screen_b.x, screen_b.y);
        tick_viewport();
    }

    // 4. Alt+LeftClick BoxB stays camera modifier -> does NOT alter selection.
    io.AddKeyEvent(ImGuiMod_Alt, true);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    tick_viewport();
    EXPECT_EQ(editor->GetSelectionCount(), 1u);
    EXPECT_EQ(editor->GetSelected(), box_a);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    tick_viewport();
    io.AddKeyEvent(ImGuiMod_Alt, false);
    tick_viewport();

    // 5. Nested PBRMaterial3D slider drag ('metallic') must merge into ONE Undo step across frames.
    editor->SetSelected(box_a);
    Variant box_a_var(box_a);
    VariantCache box_a_cache(box_a_var);
    auto* res_editor = Object::New<EditorPropertyResource>(
            TypeCategory::Ref,
            std::make_unique<PropertyDataModel>(
                    box_a_cache,
                    box_a->GetType().get_property("material")));

    float res_content_height = 0.0f;
    auto render_res_frame = [&]() {
        io.DeltaTime = 1.0f / 60.0f;
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(420.0f, 600.0f), ImGuiCond_Always);
        ImGui::Begin("P14NestedResDrag");
        const float y0 = ImGui::GetCursorScreenPos().y;
        res_editor->OnImGui();
        res_content_height = ImGui::GetCursorScreenPos().y - y0;
        ImGui::End();
        ImGui::EndFrame();
    };

    // Warmup frames so nested resource editor builds and lays out Surface -> Metallic slider.
    render_res_frame();
    render_res_frame();
    const float open_res_height = res_content_height;

    // Probe Y coordinate of the 'metallic' slider in the value column; re-open any header clicked during scan.
    float metallic_slider_y = -1.0f;
    const float probe_x_left = 250.0f;
    const float probe_x_mid = 305.0f;
    const float probe_x_right = 365.0f;
    for (float y = 50.0f; y < 300.0f; y += 6.0f) {
        const RealType before = mat_a->GetMetallic();
        io.AddMousePosEvent(probe_x_mid, y);
        render_res_frame();
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
        render_res_frame();
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
        render_res_frame();
        if (std::abs(mat_a->GetMetallic() - before) > 1.0e-3) {
            metallic_slider_y = y;
            while (context->CanUndoSceneCommand()) {
                ASSERT_TRUE(context->UndoSceneCommand());
            }
            break;
        }
        if (context->CanUndoSceneCommand()) {
            ASSERT_TRUE(context->UndoSceneCommand());
        }
        if (res_content_height < open_res_height - 10.0f) {
            io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
            render_res_frame();
            io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
            render_res_frame();
        }
    }
    ASSERT_GT(metallic_slider_y, 0.0f) << "Could not locate nested PBRMaterial3D::metallic slider.";
    ASSERT_NEAR(mat_a->GetMetallic(), 0.0, 1.0e-5);
    ASSERT_FALSE(context->CanUndoSceneCommand());

    // Continuous drag across 3 distinct X positions while keeping mouse button held down.
    io.AddMousePosEvent(probe_x_left, metallic_slider_y);
    render_res_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_res_frame();
    const RealType v1 = mat_a->GetMetallic();
    EXPECT_GT(v1, 0.0);

    io.AddMousePosEvent(probe_x_mid, metallic_slider_y);
    render_res_frame();
    const RealType v2 = mat_a->GetMetallic();
    EXPECT_GT(v2, v1);

    io.AddMousePosEvent(probe_x_right, metallic_slider_y);
    render_res_frame();
    const RealType v3 = mat_a->GetMetallic();
    EXPECT_GT(v3, v2);

    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_res_frame();

    // A SINGLE Undo must revert the entire drag straight back to 0.0 (not intermediate v2 or v1!).
    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_NEAR(mat_a->GetMetallic(), 0.0, 1.0e-5);
    EXPECT_FALSE(context->CanUndoSceneCommand());

    // Two distinct drags must produce two distinct Undo steps.
    io.AddMousePosEvent(probe_x_left, metallic_slider_y);
    render_res_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_res_frame();
    io.AddMousePosEvent(probe_x_mid, metallic_slider_y);
    render_res_frame();
    const RealType after_drag1 = mat_a->GetMetallic();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_res_frame();

    io.AddMousePosEvent(probe_x_mid, metallic_slider_y);
    render_res_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_res_frame();
    io.AddMousePosEvent(probe_x_right, metallic_slider_y);
    render_res_frame();
    const RealType after_drag2 = mat_a->GetMetallic();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_res_frame();
    EXPECT_GT(after_drag2, after_drag1);

    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_NEAR(mat_a->GetMetallic(), after_drag1, 1.0e-5);
    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_NEAR(mat_a->GetMetallic(), 0.0, 1.0e-5);
    EXPECT_FALSE(context->CanUndoSceneCommand());

    Object::Delete(res_editor);
    Object::Delete(viewport_panel);
    tree->GetRoot()->RemoveChild(edited_parent);
    editor->AddChild(edited_parent);
    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    EditorInspector::RemoveInspectorPlugin(default_plugin);
}

TEST(TestEditorInteractions,
     p14_review_r2_multi_container_axis_atomic_revert_resource_clamp_and_large_array_paging) {
    using namespace gobot;

    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);

    ProjectSettings settings;
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    Node* edited_root = editor->GetEditedSceneRoot();
    auto* context = editor->GetEngineContext();
    ASSERT_NE(context, nullptr);

    // 1. Multi-selection container Vector3 editing must only apply the dragged axis to each target,
    //    preserving untouched axes (Y, Z) per target and merging the drag into one Undo step.
    auto* sensor_a = Object::New<RayCastSensor3D>();
    sensor_a->SetName("RayA");
    sensor_a->SetSampleOffsets({Vector3(1.0, 2.0, 3.0)});
    edited_root->AddChild(sensor_a);

    auto* sensor_b = Object::New<RayCastSensor3D>();
    sensor_b->SetName("RayB");
    sensor_b->SetSampleOffsets({Vector3(4.0, 5.0, 6.0)});
    edited_root->AddChild(sensor_b);

    Variant var_a(sensor_a);
    Variant var_b(sensor_b);
    VariantCache cache_a(var_a);
    VariantCache cache_b(var_b);
    auto multi_offsets_model = std::make_unique<PropertyDataModel>(
            std::vector<VariantCache*>{&cache_a, &cache_b},
            sensor_a->GetType().get_property("sample_offsets"),
            nullptr);
    auto* seq_editor = Object::New<EditorPropertySequenceContainer>(
            TypeCategory::Array, std::move(multi_offsets_model));

    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(900.0f, 900.0f);
    while (io.Fonts->Fonts.Size < 2) {
        io.Fonts->AddFontDefault();
    }
    unsigned char* font_pixels = nullptr;
    int font_w = 0;
    int font_h = 0;
    io.Fonts->GetTexDataAsRGBA32(&font_pixels, &font_w, &font_h);

    ImVec2 seq_origin{0.0f, 0.0f};
    float frame_h = 0.0f;
    auto render_multi_seq = [&]() {
        io.DeltaTime = 1.0f / 60.0f;
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(480.0f, 400.0f), ImGuiCond_Always);
        ImGui::Begin("P14MultiSeqDrag");
        seq_origin = ImGui::GetCursorScreenPos();
        frame_h = ImGui::GetFrameHeight();
        seq_editor->OnImGuiContent();
        ImGui::End();
        ImGui::EndFrame();
    };

    render_multi_seq();
    render_multi_seq();
    // Click header to open array.
    io.AddMousePosEvent(seq_origin.x + 12.0f, seq_origin.y + frame_h * 0.5f);
    render_multi_seq();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_multi_seq();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_multi_seq();

    // Drag ONLY the X component of row 0 horizontally across 2 frames.
    const ImGuiStyle& st = ImGui::GetStyle();
    const float row0_y = seq_origin.y + frame_h + st.ItemSpacing.y + frame_h * 0.5f;
    const float label_w = ImGui::CalcTextSize("[0] *").x;
    const float x_drag_start = seq_origin.x + st.IndentSpacing + label_w + st.ItemSpacing.x + 16.0f;

    io.AddMousePosEvent(x_drag_start, row0_y);
    render_multi_seq();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_multi_seq();
    io.AddMousePosEvent(x_drag_start + 25.0f, row0_y);
    render_multi_seq();
    io.AddMousePosEvent(x_drag_start + 50.0f, row0_y);
    render_multi_seq();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_multi_seq();

    const Vector3 a_after = sensor_a->GetSampleOffsets()[0];
    const Vector3 b_after = sensor_b->GetSampleOffsets()[0];
    EXPECT_GT(a_after.x(), 1.5);
    EXPECT_NEAR(a_after.x(), b_after.x(), 1.0e-5);
    EXPECT_NEAR(a_after.y(), 2.0, 1.0e-5);
    EXPECT_NEAR(a_after.z(), 3.0, 1.0e-5);
    EXPECT_NEAR(b_after.y(), 5.0, 1.0e-5) << "Multi-select container X drag must not clobber target B's Y.";
    EXPECT_NEAR(b_after.z(), 6.0, 1.0e-5) << "Multi-select container X drag must not clobber target B's Z.";

    // Single Undo must revert the entire multi-frame drag on both sensors back to original vectors.
    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_TRUE(sensor_a->GetSampleOffsets()[0].isApprox(Vector3(1.0, 2.0, 3.0), 1.0e-5));
    EXPECT_TRUE(sensor_b->GetSampleOffsets()[0].isApprox(Vector3(4.0, 5.0, 6.0), 1.0e-5));
    EXPECT_FALSE(context->CanUndoSceneCommand());

    // Also verify associative container per-component multi-target edit preserves untouched axes.
    auto* map_a = Object::New<P14BContainerTestNode>();
    map_a->SetName("MapA");
    map_a->SetNamedOffsets({{"p0", Vector3(1.0, 2.0, 3.0)}});
    edited_root->AddChild(map_a);

    auto* map_b = Object::New<P14BContainerTestNode>();
    map_b->SetName("MapB");
    map_b->SetNamedOffsets({{"p0", Vector3(4.0, 5.0, 6.0)}});
    edited_root->AddChild(map_b);

    Variant map_var_a(map_a);
    Variant map_var_b(map_b);
    VariantCache map_cache_a(map_var_a);
    VariantCache map_cache_b(map_var_b);
    PropertyDataModel multi_map_prop(
            std::vector<VariantCache*>{&map_cache_a, &map_cache_b},
            map_a->GetType().get_property("named_offsets"),
            nullptr);
    AssociativeContainerDataModel multi_map_model(&multi_map_prop);
    ASSERT_TRUE(multi_map_model.SetEntryValueComponents(
            Variant(std::string("p0")), Variant(Vector3(9.5, 2.0, 3.0)), 1u << 0u, false, 0));
    EXPECT_TRUE(map_a->GetNamedOffsets().at("p0").isApprox(Vector3(9.5, 2.0, 3.0), 1.0e-5));
    EXPECT_TRUE(map_b->GetNamedOffsets().at("p0").isApprox(Vector3(9.5, 5.0, 6.0), 1.0e-5));
    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_TRUE(map_a->GetNamedOffsets().at("p0").isApprox(Vector3(1.0, 2.0, 3.0), 1.0e-5));
    EXPECT_TRUE(map_b->GetNamedOffsets().at("p0").isApprox(Vector3(4.0, 5.0, 6.0), 1.0e-5));

    // 2. Batch RevertToSource inside an already-open outer transaction must roll back completely
    //    when a later target rejects clearing, while preserving unrelated outer transaction edits.
    auto* proto_light = Object::New<P14SilentRejectSpotLight3D>();
    proto_light->SetName("SpotProto");
    proto_light->SetOuterAngle(static_cast<RealType>(40.0));
    proto_light->SetInnerAngle(static_cast<RealType>(25.0));
    Ref<PackedScene> light_scene = MakeRef<PackedScene>();
    ASSERT_TRUE(light_scene->Pack(proto_light));
    Object::Delete(proto_light);

    auto* inst_a = Object::PointerCastTo<P14SilentRejectSpotLight3D>(light_scene->Instantiate());
    auto* inst_b = Object::PointerCastTo<P14SilentRejectSpotLight3D>(light_scene->Instantiate());
    ASSERT_NE(inst_a, nullptr);
    ASSERT_NE(inst_b, nullptr);
    inst_a->SetName("SpotInstA");
    inst_a->SetSceneInstance(light_scene);
    inst_b->SetName("SpotInstB");
    inst_b->SetSceneInstance(light_scene);
    edited_root->AddChild(inst_a);
    edited_root->AddChild(inst_b);

    ASSERT_TRUE(inst_a->SetPropertyOverride(NodePath("."), "outer_angle", Variant(static_cast<RealType>(20.0))));
    ASSERT_TRUE(inst_b->SetPropertyOverride(NodePath("."), "outer_angle", Variant(static_cast<RealType>(20.0))));
    // Allow provenance inspection to include inst_b in the batch, then reject inside ClearPropertyOverride().
    inst_b->SetAllowCanEditChecks(1);

    auto* unrelated = Object::New<Node3D>();
    unrelated->SetName("UnrelatedNode");
    edited_root->AddChild(unrelated);

    Variant ia_var(inst_a);
    Variant ib_var(inst_b);
    VariantCache ia_cache(ia_var);
    VariantCache ib_cache(ib_var);
    PropertyDataModel multi_revert_model(
            std::vector<VariantCache*>{&ia_cache, &ib_cache},
            inst_a->GetType().get_property("outer_angle"),
            nullptr);

    ASSERT_TRUE(context->BeginSceneTransaction("OuterEditTx"));
    ASSERT_TRUE(context->ExecuteSceneCommand(std::make_unique<SetNodePropertyCommand>(
            unrelated->GetInstanceId(), "position", Variant(Vector3(7.0, 0.0, 0.0)))));
    EXPECT_FALSE(multi_revert_model.RevertToSource());
    EXPECT_TRUE(inst_a->HasPropertyOverride(NodePath("."), "outer_angle"))
            << "Failed batch RevertToSource inside outer transaction must roll back first instance override.";
    EXPECT_NEAR(inst_a->GetOuterAngle(), 20.0, 1.0e-5);
    EXPECT_TRUE(inst_b->HasPropertyOverride(NodePath("."), "outer_angle"));
    EXPECT_NEAR(inst_b->GetOuterAngle(), 20.0, 1.0e-5);
    ASSERT_TRUE(context->IsInSceneTransaction());
    ASSERT_TRUE(context->CommitSceneTransaction());
    EXPECT_TRUE(unrelated->GetPosition().isApprox(Vector3(7.0, 0.0, 0.0), 1.0e-5));
    EXPECT_TRUE(inst_a->HasPropertyOverride(NodePath("."), "outer_angle"));
    EXPECT_NEAR(inst_a->GetOuterAngle(), 20.0, 1.0e-5);

    // 3. Valid resource clamping onto the current value must succeed (not be misclassified as silent reject),
    //    while genuinely invalid values must still be rejected.
    auto pbr = MakeRef<PBRMaterial3D>();
    pbr->SetMetallic(static_cast<RealType>(1.0));
    Variant effective;
    EXPECT_TRUE(Node::ApplyValidatedPropertyValue(
            pbr.Get(), "metallic", Variant(static_cast<RealType>(1.5)), &effective));
    EXPECT_NEAR(effective.convert<RealType>(), 1.0, 1.0e-5);
    EXPECT_NEAR(pbr->GetMetallic(), 1.0, 1.0e-5);

    pbr->SetMetallic(static_cast<RealType>(0.0));
    Variant pbr_var(pbr.Get());
    VariantCache pbr_cache(pbr_var);
    PropertyDataModel pbr_metallic_model(pbr_cache, pbr->GetType().get_property("metallic"));
    EXPECT_TRUE(pbr_metallic_model.SetValue(Variant(static_cast<RealType>(-0.5)), false));
    EXPECT_NEAR(pbr->GetMetallic(), 0.0, 1.0e-5);

    auto box_mesh = MakeRef<BoxMesh>();
    box_mesh->SetSize(Vector3(0.0, 1.0, 1.0));
    EXPECT_TRUE(Node::ApplyValidatedPropertyValue(
            box_mesh.Get(), "size", Variant(Vector3(-2.0, 1.0, 1.0)), &effective));
    EXPECT_TRUE(box_mesh->GetSize().isApprox(Vector3(0.0, 1.0, 1.0), 1.0e-5));

    auto cyl_mesh = MakeRef<CylinderMesh>();
    cyl_mesh->SetRadialSegments(3);
    EXPECT_TRUE(Node::ApplyValidatedPropertyValue(cyl_mesh.Get(), "radial_segments", Variant(1), &effective));
    EXPECT_EQ(cyl_mesh->GetRadialSegments(), 3);
    EXPECT_FALSE(Node::ApplyValidatedPropertyValue(
            cyl_mesh.Get(), "radius", Variant(static_cast<RealType>(-1.0)), &effective));

    auto phys_mat = MakeRef<PhysicsMaterial3D>();
    EXPECT_FALSE(Node::ApplyValidatedPropertyValue(
            phys_mat.Get(), "contact_impedance",
            Variant(std::vector<RealType>{0.9, 0.95, 0.001}), &effective));
    EXPECT_TRUE(Node::ApplyValidatedPropertyValue(
            phys_mat.Get(), "contact_impedance",
            Variant(std::vector<RealType>{0.85, 0.95, 0.001, 0.5, 2.0}), &effective));

    auto box_shape = MakeRef<BoxShape3D>();
    EXPECT_FALSE(Node::ApplyValidatedPropertyValue(
            box_shape.Get(), "size", Variant(Vector3(-1.0, 1.0, 1.0)), &effective));
    auto sphere_shape = MakeRef<SphereShape3D>();
    EXPECT_FALSE(Node::ApplyValidatedPropertyValue(
            sphere_shape.Get(), "radius", Variant(-0.25f), &effective));

    // 4. Large 1,000,000-element sequence container paged rendering must snapshot once per frame
    //    instead of copying the entire array on every visible row.
    auto* bulk_node = Object::New<P14BContainerTestNode>();
    bulk_node->SetName("BulkNode");
    std::vector<std::uint32_t> million_indices(1'000'000u);
    for (std::uint32_t k = 0; k < 1'000'000u; ++k) {
        million_indices[k] = k;
    }
    bulk_node->SetBulkIndices(million_indices);
    edited_root->AddChild(bulk_node);

    Variant bulk_var(bulk_node);
    VariantCache bulk_cache(bulk_var);
    auto* bulk_editor = Object::New<EditorPropertySequenceContainer>(
            TypeCategory::Array,
            std::make_unique<PropertyDataModel>(
                    bulk_cache,
                    bulk_node->GetType().get_property("bulk_indices")));

    ImVec2 bulk_origin{0.0f, 0.0f};
    auto render_bulk_frame = [&]() {
        io.DeltaTime = 1.0f / 60.0f;
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(480.0f, 820.0f), ImGuiCond_Always);
        ImGui::Begin("P14LargeArrayPaging");
        bulk_origin = ImGui::GetCursorScreenPos();
        frame_h = ImGui::GetFrameHeight();
        bulk_editor->OnImGuiContent();
        ImGui::End();
        ImGui::EndFrame();
    };

    render_bulk_frame();
    // Open header so all 32 paginated rows render.
    io.AddMousePosEvent(bulk_origin.x + 12.0f, bulk_origin.y + frame_h * 0.5f);
    render_bulk_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_bulk_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_bulk_frame();

    bulk_node->ResetBulkIndicesGetterCalls();
    render_bulk_frame();
    EXPECT_EQ(bulk_node->GetBulkIndicesGetterCalls(), 1)
            << "Rendering a 32-row page of a 1,000,000-element array must snapshot the container once per frame.";

    Object::Delete(bulk_editor);
    Object::Delete(seq_editor);
    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    EditorInspector::RemoveInspectorPlugin(default_plugin);
}

TEST(TestEditorInteractions,
     p14_review_r3_readonly_primary_drag_accumulation_and_large_map_paging) {
    using namespace gobot;

    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);

    ProjectSettings settings;
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    Node* edited_root = editor->GetEditedSceneRoot();
    auto* context = editor->GetEngineContext();
    ASSERT_NE(context, nullptr);

    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(900.0f, 900.0f);
    while (io.Fonts->Fonts.Size < 2) {
        io.Fonts->AddFontDefault();
    }
    unsigned char* font_pixels = nullptr;
    int font_w = 0;
    int font_h = 0;
    io.Fonts->GetTexDataAsRGBA32(&font_pixels, &font_w, &font_h);

    // 1. Sequence container multi-select with READ-ONLY primary (X=1) and WRITABLE secondary (X=4):
    //    dragging +20 px on two consecutive frames must accumulate on the writable target without stalling.
    auto* seq_primary = Object::New<P14BContainerTestNode>();
    seq_primary->SetName("SeqLockedPrimary");
    seq_primary->SetVecItems({Vector3(1.0, 2.0, 3.0)});
    seq_primary->SetLockEdits(true);
    edited_root->AddChild(seq_primary);

    auto* seq_secondary = Object::New<P14BContainerTestNode>();
    seq_secondary->SetName("SeqWritableSecondary");
    seq_secondary->SetVecItems({Vector3(4.0, 5.0, 6.0)});
    edited_root->AddChild(seq_secondary);

    Variant seq_var_a(seq_primary);
    Variant seq_var_b(seq_secondary);
    VariantCache seq_cache_a(seq_var_a);
    VariantCache seq_cache_b(seq_var_b);
    auto seq_prop = std::make_unique<PropertyDataModel>(
            std::vector<VariantCache*>{&seq_cache_a, &seq_cache_b},
            seq_primary->GetType().get_property("vec_items"),
            nullptr);
    auto* seq_editor = Object::New<EditorPropertySequenceContainer>(
            TypeCategory::Array, std::move(seq_prop));

    ImVec2 seq_origin{0.0f, 0.0f};
    float frame_h = 0.0f;
    auto render_seq = [&]() {
        io.DeltaTime = 1.0f / 60.0f;
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(480.0f, 400.0f), ImGuiCond_Always);
        ImGui::Begin("P14R3ReadOnlyPrimarySeq");
        seq_origin = ImGui::GetCursorScreenPos();
        frame_h = ImGui::GetFrameHeight();
        seq_editor->OnImGuiContent();
        ImGui::End();
        ImGui::EndFrame();
    };

    render_seq();
    render_seq();
    io.AddMousePosEvent(seq_origin.x + 12.0f, seq_origin.y + frame_h * 0.5f);
    render_seq();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_seq();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_seq();

    const ImGuiStyle& st = ImGui::GetStyle();
    const float seq_row0_y = seq_origin.y + frame_h + st.ItemSpacing.y + frame_h * 0.5f;
    const float seq_label_w = ImGui::CalcTextSize("[0] *").x;
    const float seq_x_start = seq_origin.x + st.IndentSpacing + seq_label_w + st.ItemSpacing.x + 16.0f;

    io.AddMousePosEvent(seq_x_start, seq_row0_y);
    render_seq();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_seq();
    io.AddMousePosEvent(seq_x_start + 20.0f, seq_row0_y);
    render_seq();
    const double seq_x_frame1 = seq_secondary->GetVecItems()[0].x();

    io.AddMousePosEvent(seq_x_start + 40.0f, seq_row0_y);
    render_seq();
    const double seq_x_frame2 = seq_secondary->GetVecItems()[0].x();

    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_seq();

    EXPECT_TRUE(seq_primary->GetVecItems()[0].isApprox(Vector3(1.0, 2.0, 3.0), 1.0e-5))
            << "Locked primary container target must not be mutated.";
    EXPECT_GT(seq_x_frame1, 4.5);
    EXPECT_GT(seq_x_frame2, seq_x_frame1 + 0.5)
            << "Second drag frame must accumulate instead of resetting to locked primary value.";
    EXPECT_NEAR(seq_secondary->GetVecItems()[0].y(), 5.0, 1.0e-5);
    EXPECT_NEAR(seq_secondary->GetVecItems()[0].z(), 6.0, 1.0e-5);

    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_TRUE(seq_secondary->GetVecItems()[0].isApprox(Vector3(4.0, 5.0, 6.0), 1.0e-5));
    EXPECT_FALSE(context->CanUndoSceneCommand());

    // 2. Associative container multi-select with READ-ONLY primary and WRITABLE secondary:
    //    dragging map entry X across two frames must also accumulate cleanly.
    auto* map_primary = Object::New<P14BContainerTestNode>();
    map_primary->SetName("MapLockedPrimary");
    map_primary->SetNamedOffsets({{"p0", Vector3(1.0, 2.0, 3.0)}});
    map_primary->SetLockEdits(true);
    edited_root->AddChild(map_primary);

    auto* map_secondary = Object::New<P14BContainerTestNode>();
    map_secondary->SetName("MapWritableSecondary");
    map_secondary->SetNamedOffsets({{"p0", Vector3(4.0, 5.0, 6.0)}});
    edited_root->AddChild(map_secondary);

    Variant map_var_a(map_primary);
    Variant map_var_b(map_secondary);
    VariantCache map_cache_a(map_var_a);
    VariantCache map_cache_b(map_var_b);
    auto map_prop = std::make_unique<PropertyDataModel>(
            std::vector<VariantCache*>{&map_cache_a, &map_cache_b},
            map_primary->GetType().get_property("named_offsets"),
            nullptr);
    auto* map_editor = Object::New<EditorPropertyAssociativeContainer>(
            TypeCategory::Dictionary, std::move(map_prop));

    ImVec2 map_origin{0.0f, 0.0f};
    float map_avail_w = 0.0f;
    auto render_map = [&]() {
        io.DeltaTime = 1.0f / 60.0f;
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(480.0f, 400.0f), ImGuiCond_Always);
        ImGui::Begin("P14R3ReadOnlyPrimaryMap");
        map_origin = ImGui::GetCursorScreenPos();
        map_avail_w = ImGui::GetContentRegionAvail().x;
        frame_h = ImGui::GetFrameHeight();
        map_editor->OnImGuiContent();
        ImGui::End();
        ImGui::EndFrame();
    };

    render_map();
    render_map();
    io.AddMousePosEvent(map_origin.x + 12.0f, map_origin.y + frame_h * 0.5f);
    render_map();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_map();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_map();

    // Row 0 sits below header + "New key..." Add row.
    const float map_row0_y = map_origin.y + (frame_h + st.ItemSpacing.y) * 2.0f + frame_h * 0.5f;
    const float inner_avail = std::max(
            40.0f,
            (map_avail_w - st.IndentSpacing) - (frame_h + st.ItemInnerSpacing.x));
    const float key_w = std::max(40.0f, inner_avail * 0.38f);
    const float map_x_start = map_origin.x + st.IndentSpacing + key_w + st.ItemInnerSpacing.x + 16.0f;

    io.AddMousePosEvent(map_x_start, map_row0_y);
    render_map();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_map();
    io.AddMousePosEvent(map_x_start + 20.0f, map_row0_y);
    render_map();
    const double map_x_frame1 = map_secondary->GetNamedOffsets().at("p0").x();

    io.AddMousePosEvent(map_x_start + 40.0f, map_row0_y);
    render_map();
    const double map_x_frame2 = map_secondary->GetNamedOffsets().at("p0").x();

    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_map();

    EXPECT_TRUE(map_primary->GetNamedOffsets().at("p0").isApprox(Vector3(1.0, 2.0, 3.0), 1.0e-5));
    EXPECT_GT(map_x_frame1, 4.5);
    EXPECT_GT(map_x_frame2, map_x_frame1 + 0.5);
    EXPECT_NEAR(map_secondary->GetNamedOffsets().at("p0").y(), 5.0, 1.0e-5);
    EXPECT_NEAR(map_secondary->GetNamedOffsets().at("p0").z(), 6.0, 1.0e-5);

    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_TRUE(map_secondary->GetNamedOffsets().at("p0").isApprox(Vector3(4.0, 5.0, 6.0), 1.0e-5));
    EXPECT_FALSE(context->CanUndoSceneCommand());

    // 3. Regular Vector3 multi-select with READ-ONLY primary and WRITABLE secondary starting at equal value:
    //    dragging X across two frames must stay active (not flip to mixed input mid-drag) and accumulate.
    auto* vec_primary = Object::New<P14BContainerTestNode>();
    vec_primary->SetName("VecLockedPrimary");
    vec_primary->SetPosition(Vector3(1.0, 2.0, 3.0));
    vec_primary->SetLockEdits(true);
    edited_root->AddChild(vec_primary);

    auto* vec_secondary = Object::New<P14BContainerTestNode>();
    vec_secondary->SetName("VecWritableSecondary");
    vec_secondary->SetPosition(Vector3(1.0, 2.0, 3.0));
    edited_root->AddChild(vec_secondary);

    Variant vec_var_a(vec_primary);
    Variant vec_var_b(vec_secondary);
    VariantCache vec_cache_a(vec_var_a);
    VariantCache vec_cache_b(vec_var_b);
    auto vec_prop = std::make_unique<PropertyDataModel>(
            std::vector<VariantCache*>{&vec_cache_a, &vec_cache_b},
            vec_primary->GetType().get_property("position"),
            nullptr);
    const TypeCategory pos_category = GetTypeCategory(vec_primary->GetType().get_property("position").get_type());
    auto* vec_editor = Object::New<EditorPropertyVector3>(
            pos_category, std::move(vec_prop));

    ImVec2 vec_origin{0.0f, 0.0f};
    auto render_vec = [&]() {
        io.DeltaTime = 1.0f / 60.0f;
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(480.0f, 200.0f), ImGuiCond_Always);
        ImGui::Begin("P14R3ReadOnlyPrimaryVec3");
        vec_origin = ImGui::GetCursorScreenPos();
        frame_h = ImGui::GetFrameHeight();
        vec_editor->OnImGuiContent();
        ImGui::End();
        ImGui::EndFrame();
    };

    render_vec();
    render_vec();
    const float vec_y = vec_origin.y + frame_h * 0.5f;
    const float vec_x_start = vec_origin.x + (frame_h + 3.0f) + 16.0f;

    io.AddMousePosEvent(vec_x_start, vec_y);
    render_vec();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_vec();
    io.AddMousePosEvent(vec_x_start + 20.0f, vec_y);
    render_vec();
    const double vec_x_frame1 = vec_secondary->GetPosition().x();

    io.AddMousePosEvent(vec_x_start + 40.0f, vec_y);
    render_vec();
    const double vec_x_frame2 = vec_secondary->GetPosition().x();

    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_vec();

    EXPECT_TRUE(vec_primary->GetPosition().isApprox(Vector3(1.0, 2.0, 3.0), 1.0e-5));
    EXPECT_GT(vec_x_frame1, 1.5);
    EXPECT_GT(vec_x_frame2, vec_x_frame1 + 0.5);
    EXPECT_NEAR(vec_secondary->GetPosition().y(), 2.0, 1.0e-5);
    EXPECT_NEAR(vec_secondary->GetPosition().z(), 3.0, 1.0e-5);

    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_TRUE(vec_secondary->GetPosition().isApprox(Vector3(1.0, 2.0, 3.0), 1.0e-5));
    EXPECT_FALSE(context->CanUndoSceneCommand());

    // 4. Large associative container paging (100,000 entries):
    //    verify exact sorted page slices for both std::map and std::unordered_map,
    //    single getter snapshot per frame, and fast page queries.
    auto* large_map_node = Object::New<P14BContainerTestNode>();
    large_map_node->SetName("LargeMapNode");
    constexpr std::size_t kLargeMapSize = 100'000u;
    std::map<std::string, double> large_ordered;
    std::unordered_map<std::string, int> large_unordered;
    large_unordered.reserve(kLargeMapSize);
    for (std::size_t i = 0; i < kLargeMapSize; ++i) {
        const std::string key = fmt::format("k{:06d}", i);
        large_ordered.emplace(key, static_cast<double>(i));
        large_unordered.emplace(key, static_cast<int>(i));
    }
    large_map_node->SetNamedGains(large_ordered);
    large_map_node->SetUnorderedCounts(large_unordered);
    edited_root->AddChild(large_map_node);

    Variant large_var(large_map_node);
    VariantCache large_cache(large_var);
    PropertyDataModel ordered_prop(large_cache, large_map_node->GetType().get_property("named_gains"));
    AssociativeContainerDataModel ordered_model(&ordered_prop);
    {
        AssociativeContainerDataModel::ScopedReadSnapshot snap(&ordered_model);
        std::size_t total = 0;
        const auto p0 = ordered_model.GetSortedEntriesPage(0, 32, &total);
        EXPECT_EQ(total, kLargeMapSize);
        ASSERT_EQ(p0.size(), 32u);
        EXPECT_EQ(p0.front().key.to_string(), "k000000");
        EXPECT_DOUBLE_EQ(p0.front().value.to_double(), 0.0);
        EXPECT_EQ(p0.back().key.to_string(), "k000031");
        EXPECT_DOUBLE_EQ(p0.back().value.to_double(), 31.0);

        const auto p_last = ordered_model.GetSortedEntriesPage(kLargeMapSize - 32u, 32, &total);
        ASSERT_EQ(p_last.size(), 32u);
        EXPECT_EQ(p_last.front().key.to_string(), "k099968");
        EXPECT_EQ(p_last.back().key.to_string(), "k099999");
    }

    PropertyDataModel unordered_prop(large_cache, large_map_node->GetType().get_property("unordered_counts"));
    AssociativeContainerDataModel unordered_model(&unordered_prop);
    {
        AssociativeContainerDataModel::ScopedReadSnapshot snap(&unordered_model);
        std::size_t total = 0;
        const auto p0 = unordered_model.GetSortedEntriesPage(0, 32, &total);
        EXPECT_EQ(total, kLargeMapSize);
        ASSERT_EQ(p0.size(), 32u);
        EXPECT_EQ(p0.front().key.to_string(), "k000000");
        EXPECT_EQ(p0.front().value.to_int32(), 0);
        EXPECT_EQ(p0.back().key.to_string(), "k000031");
        EXPECT_EQ(p0.back().value.to_int32(), 31);

        const auto p_mid = unordered_model.GetSortedEntriesPage(50'000u, 32, &total);
        ASSERT_EQ(p_mid.size(), 32u);
        EXPECT_EQ(p_mid.front().key.to_string(), "k050000");
        EXPECT_EQ(p_mid.front().value.to_int32(), 50000);
        EXPECT_EQ(p_mid.back().key.to_string(), "k050031");
        EXPECT_EQ(p_mid.back().value.to_int32(), 50031);
    }

    // Verify rendering an open page of the 100k map snapshots once per frame.
    auto* large_map_editor = Object::New<EditorPropertyAssociativeContainer>(
            TypeCategory::Dictionary,
            std::make_unique<PropertyDataModel>(
                    large_cache,
                    large_map_node->GetType().get_property("named_gains")));
    ImVec2 large_origin{0.0f, 0.0f};
    auto render_large_map = [&]() {
        io.DeltaTime = 1.0f / 60.0f;
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(480.0f, 820.0f), ImGuiCond_Always);
        ImGui::Begin("P14R3LargeMapPaging");
        large_origin = ImGui::GetCursorScreenPos();
        frame_h = ImGui::GetFrameHeight();
        large_map_editor->OnImGuiContent();
        ImGui::End();
        ImGui::EndFrame();
    };
    render_large_map();
    io.AddMousePosEvent(large_origin.x + 12.0f, large_origin.y + frame_h * 0.5f);
    render_large_map();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_large_map();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_large_map();

    large_map_node->ResetNamedGainsGetterCalls();
    render_large_map();
    EXPECT_EQ(large_map_node->GetNamedGainsGetterCalls(), 1);

    // FormatVariantPreview on a 100k map must return exact first 3 entries.
    const std::string ordered_preview = PropertyDataModel::FormatVariantPreview(Variant(large_ordered), 128);
    EXPECT_NE(ordered_preview.find("\"k000000\""), std::string::npos);
    EXPECT_NE(ordered_preview.find("\"k000002\""), std::string::npos);
    EXPECT_NE(ordered_preview.find("100000 entries"), std::string::npos);

    Object::Delete(large_map_editor);
    Object::Delete(vec_editor);
    Object::Delete(map_editor);
    Object::Delete(seq_editor);
    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    EditorInspector::RemoveInspectorPlugin(default_plugin);
}

TEST(TestEditorInteractions, p14_review_r4_assoc_exact_key_order_nan_heap_and_long_key_drag_undo) {
    using namespace gobot;
    // 1. Exact 64-bit unsigned integer key ordering across bounded-heap and nth_element pages.
    {
        constexpr std::uint64_t kBase = std::uint64_t{1} << 63;
        std::unordered_map<std::uint64_t, int> values;
        for (int index = 0; index < 128; ++index) {
            values.emplace(kBase + static_cast<std::uint64_t>(index), index);
        }
        Variant input(values);
        VariantCache cache(input);
        AssociativeContainerDataModel model(cache);

        std::set<std::uint64_t> seen;
        for (std::size_t offset = 0; offset < values.size(); offset += 32) {
            std::size_t total = 0;
            const auto entries = model.GetSortedEntriesPage(offset, 32, &total);
            EXPECT_EQ(total, values.size());
            ASSERT_EQ(entries.size(), 32u);
            for (std::size_t row = 0; row < entries.size(); ++row) {
                const std::uint64_t key = entries[row].key.to_uint64();
                EXPECT_EQ(key, kBase + offset + row);
                EXPECT_EQ(entries[row].value.to_int32(), static_cast<int>(offset + row));
                seen.insert(key);
            }
        }
        EXPECT_EQ(seen.size(), values.size());

        const std::string preview = PropertyDataModel::FormatVariantPreview(input, 128);
        EXPECT_NE(preview.find("9223372036854...: 0"), std::string::npos) << preview;
        EXPECT_NE(preview.find(": 1"), std::string::npos) << preview;
        EXPECT_NE(preview.find(": 2"), std::string::npos) << preview;
    }

    // 2. Exact 64-bit signed integer key ordering (high positive and low negative values).
    {
        constexpr std::int64_t kHighBase = std::int64_t{1} << 62;
        constexpr std::int64_t kLowBase = std::numeric_limits<std::int64_t>::min() + 1000;
        std::unordered_map<std::int64_t, int> values;
        std::vector<std::int64_t> expected_keys;
        for (int i = 0; i < 64; ++i) {
            const std::int64_t lo = kLowBase + i;
            const std::int64_t hi = kHighBase + i;
            values.emplace(lo, i);
            values.emplace(hi, 64 + i);
            expected_keys.push_back(lo);
            expected_keys.push_back(hi);
        }
        std::sort(expected_keys.begin(), expected_keys.end());
        Variant input(values);
        VariantCache cache(input);
        AssociativeContainerDataModel model(cache);

        std::size_t idx = 0;
        for (std::size_t offset = 0; offset < values.size(); offset += 32) {
            const auto entries = model.GetSortedEntriesPage(offset, 32);
            ASSERT_EQ(entries.size(), 32u);
            for (const auto& entry : entries) {
                EXPECT_EQ(entry.key.to_int64(), expected_keys[idx++]);
            }
        }
        EXPECT_EQ(idx, expected_keys.size());
    }

    // 3. NaN keys must sort after all finite keys in both bounded-heap and nth_element paths,
    //    and every entry (including duplicate NaN keys) must partition cleanly across pages.
    {
        std::unordered_map<double, int> values;
        values.reserve(200);
        const double nan_key = std::numeric_limits<double>::quiet_NaN();
        const auto nan_bucket = values.bucket(nan_key);
        double min_finite = -1.0;
        for (int index = 0; values.size() < 160u; ++index) {
            if (values.bucket(static_cast<double>(index)) == nan_bucket) {
                continue;
            }
            if (values.empty()) {
                min_finite = static_cast<double>(index);
            }
            values.emplace(static_cast<double>(index), index);
        }
        for (int index = 0; index < 40; ++index) {
            values.emplace(nan_key, 10000 + index);
        }
        ASSERT_EQ(values.size(), 200u);
        ASSERT_TRUE(std::isnan(values.begin()->first));

        Variant input(values);
        VariantCache cache(input);
        AssociativeContainerDataModel model(cache);

        std::set<int> seen_payloads;
        std::size_t finite_seen = 0;
        std::size_t nan_seen = 0;
        double prev_finite = -std::numeric_limits<double>::infinity();
        for (std::size_t offset = 0; offset < values.size(); offset += 32) {
            const auto entries = model.GetSortedEntriesPage(offset, 32);
            ASSERT_EQ(entries.size(), std::min<std::size_t>(32u, values.size() - offset));
            if (offset == 0) {
                EXPECT_DOUBLE_EQ(entries.front().key.to_double(), min_finite);
            }
            for (const auto& entry : entries) {
                const double k = entry.key.to_double();
                if (std::isnan(k)) {
                    EXPECT_EQ(finite_seen, 160u) << "All finite keys must precede NaN keys";
                    ++nan_seen;
                } else {
                    EXPECT_EQ(nan_seen, 0u);
                    EXPECT_GT(k, prev_finite);
                    prev_finite = k;
                    ++finite_seen;
                }
                seen_payloads.insert(entry.value.to_int32());
            }
        }
        EXPECT_EQ(finite_seen, 160u);
        EXPECT_EQ(nan_seen, 40u);
        EXPECT_EQ(seen_payloads.size(), values.size());

        const std::string preview = PropertyDataModel::FormatVariantPreview(input, 128);
        EXPECT_EQ(preview.find("nan"), std::string::npos);
        EXPECT_EQ(preview.find("NaN"), std::string::npos);
    }

    // 4. Map drag gesture identity uses exact entry keys, not truncated sort_key previews:
    //    two long keys sharing the same 128-char preview must keep a multi-frame drag as 1 Undo step.
    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);

    ProjectSettings settings;
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    EngineContext* context = editor->GetEngineContext();
    ASSERT_NE(context, nullptr);
    Node* edited_root = editor->GetEditedSceneRoot();
    ASSERT_NE(edited_root, nullptr);

    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(900.0f, 900.0f);
    while (io.Fonts->Fonts.Size < 2) {
        io.Fonts->AddFontDefault();
    }
    unsigned char* font_pixels = nullptr;
    int font_w = 0;
    int font_h = 0;
    io.Fonts->GetTexDataAsRGBA32(&font_pixels, &font_w, &font_h);

    const std::string prefix(150, 'a');
    const std::string key_a = prefix + 'a';
    const std::string key_b = prefix + 'b';
    auto* node = Object::New<P14BContainerTestNode>();
    node->SetName("LongKeyMapNode");
    edited_root->AddChild(node);
    node->SetNamedOffsets({{key_a, Vector3(1.0, 2.0, 3.0)}, {key_b, Vector3(4.0, 5.0, 6.0)}});

    Variant node_var(node);
    VariantCache node_cache(node_var);
    auto prop = std::make_unique<PropertyDataModel>(node_cache, node->GetType().get_property("named_offsets"));
    AssociativeContainerDataModel model(prop.get());
    const auto initial_entries = model.GetSortedEntriesPage(0, 2);
    ASSERT_EQ(initial_entries.size(), 2u);
    ASSERT_EQ(initial_entries[0].sort_key, initial_entries[1].sort_key);

    auto* widget = Object::New<EditorPropertyAssociativeContainer>(TypeCategory::Dictionary, std::move(prop));
    ImVec2 first_component{0.0f, 0.0f};
    auto draw = [&]() {
        io.DeltaTime = 1.0f / 60.0f;
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(520.0f, 400.0f), ImGuiCond_Always);
        ImGui::Begin("P14R4LongKeyMapDrag");
        const ImVec2 origin = ImGui::GetCursorScreenPos();
        const ImGuiStyle& style = ImGui::GetStyle();
        const float row_h = ImGui::GetFrameHeight();
        const float button_w = model.CanRemoveEntry() ? (row_h + style.ItemInnerSpacing.x) : 0.0f;
        const float avail_w = ImGui::GetContentRegionAvail().x - style.IndentSpacing - button_w;
        const float key_w = std::max(40.0f, avail_w * 0.38f);
        const float row_index = model.CanAddEntry() ? 2.0f : 1.0f;
        first_component = ImVec2(origin.x + style.IndentSpacing + key_w + style.ItemInnerSpacing.x + 16.0f,
                                 origin.y + row_index * (row_h + style.ItemSpacing.y) + row_h * 0.5f);
        ImGui::SetNextItemOpen(true, ImGuiCond_Always);
        widget->OnImGuiContent();
        ImGui::End();
        ImGui::EndFrame();
    };

    draw();
    io.AddMousePosEvent(first_component.x, first_component.y);
    draw();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    draw();
    io.AddMousePosEvent(first_component.x + 20.0f, first_component.y);
    draw();
    const double first_x = node->GetNamedOffsets().at(key_a).x();
    io.AddMousePosEvent(first_component.x + 40.0f, first_component.y);
    draw();
    const double second_x = node->GetNamedOffsets().at(key_a).x();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    draw();

    EXPECT_GT(first_x, 1.0);
    EXPECT_GT(second_x, first_x);
    EXPECT_DOUBLE_EQ(node->GetNamedOffsets().at(key_b).x(), 4.0);
    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_DOUBLE_EQ(node->GetNamedOffsets().at(key_a).x(), 1.0);
    EXPECT_FALSE(context->CanUndoSceneCommand());

    Object::Delete(widget);
    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    EditorInspector::RemoveInspectorPlugin(default_plugin);
}

TEST(TestEditorInteractions, p14_review_r5_multimap_duplicate_key_mutations_blocked_and_unique_keys_work) {
    using namespace gobot;

    ProjectSettings settings;
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();

    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);

    auto* editor = Object::New<Editor>();
    tree->GetRoot()->AddChild(editor);
    EngineContext* context = editor->GetEngineContext();
    ASSERT_NE(context, nullptr);

    Node* edited_root = editor->GetEditedSceneRoot();
    ASSERT_NE(edited_root, nullptr);

    auto* node_a = Object::New<P14R5AssocEdgeTestNode>();
    node_a->SetName("MultiA");
    edited_root->AddChild(node_a);

    const std::multimap<int, int> initial_multi{{1, 10}, {1, 20}, {2, 30}};
    node_a->SetMultiValues(initial_multi);

    {
        Variant node_var(node_a);
        VariantCache node_cache(node_var);
        PropertyDataModel prop(node_cache, node_a->GetType().get_property("multi_values"));
        AssociativeContainerDataModel model(&prop);

        ASSERT_EQ(model.GetSortedEntries().size(), 3u);
        EXPECT_TRUE(model.HasDuplicateKey(Variant(1)));
        EXPECT_FALSE(model.CanSetEntryValue(Variant(1)));
        EXPECT_FALSE(model.CanRenameKey(Variant(1)));
        EXPECT_FALSE(model.CanRemoveKey(Variant(1)));
        Variant ambig_val;
        EXPECT_FALSE(model.TryGetValue(Variant(1), &ambig_val));

        EXPECT_FALSE(model.SetEntryValue(Variant(1), Variant(42)));
        EXPECT_EQ(node_a->GetMultiValues(), initial_multi);
        EXPECT_FALSE(model.RenameKey(Variant(1), Variant(3)));
        EXPECT_EQ(node_a->GetMultiValues(), initial_multi);
        EXPECT_FALSE(model.RemoveKey(Variant(1)));
        EXPECT_EQ(node_a->GetMultiValues(), initial_multi);
        EXPECT_FALSE(context->CanUndoSceneCommand());

        // Unique key 2 in the same multimap remains safely editable, preserving sibling duplicates.
        EXPECT_FALSE(model.HasDuplicateKey(Variant(2)));
        EXPECT_TRUE(model.CanSetEntryValue(Variant(2)));
        EXPECT_TRUE(model.CanRenameKey(Variant(2)));
        EXPECT_TRUE(model.CanRemoveKey(Variant(2)));
        Variant unique_val;
        ASSERT_TRUE(model.TryGetValue(Variant(2), &unique_val));
        EXPECT_EQ(unique_val.to_int32(), 30);

        ASSERT_TRUE(model.SetEntryValue(Variant(2), Variant(99)));
        EXPECT_EQ(node_a->GetMultiValues(), (std::multimap<int, int>{{1, 10}, {1, 20}, {2, 99}}));
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_EQ(node_a->GetMultiValues(), initial_multi);
        ASSERT_TRUE(context->RedoSceneCommand());
        EXPECT_EQ(node_a->GetMultiValues(), (std::multimap<int, int>{{1, 10}, {1, 20}, {2, 99}}));
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_EQ(node_a->GetMultiValues(), initial_multi);

        EXPECT_FALSE(model.RenameKey(Variant(2), Variant(1)));
        EXPECT_EQ(node_a->GetMultiValues(), initial_multi);
        ASSERT_TRUE(model.RenameKey(Variant(2), Variant(3)));
        EXPECT_EQ(node_a->GetMultiValues(), (std::multimap<int, int>{{1, 10}, {1, 20}, {3, 30}}));
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_EQ(node_a->GetMultiValues(), initial_multi);

        ASSERT_TRUE(model.RemoveKey(Variant(2)));
        EXPECT_EQ(node_a->GetMultiValues(), (std::multimap<int, int>{{1, 10}, {1, 20}}));
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_EQ(node_a->GetMultiValues(), initial_multi);

        ASSERT_TRUE(model.InsertEntry(Variant(4), Variant(40)));
        EXPECT_EQ(node_a->GetMultiValues(), (std::multimap<int, int>{{1, 10}, {1, 20}, {2, 30}, {4, 40}}));
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_EQ(node_a->GetMultiValues(), initial_multi);
    }

    // Also verify unordered_multimap and multiset duplicate-key protection.
    {
        const std::unordered_multimap<int, int> initial_umulti{{1, 10}, {1, 20}, {2, 30}};
        node_a->SetUnorderedMultiValues(initial_umulti);
        Variant node_var(node_a);
        VariantCache node_cache(node_var);
        PropertyDataModel prop(node_cache, node_a->GetType().get_property("unordered_multi_values"));
        AssociativeContainerDataModel model(&prop);

        EXPECT_TRUE(model.HasDuplicateKey(Variant(1)));
        EXPECT_FALSE(model.SetEntryValue(Variant(1), Variant(42)));
        EXPECT_FALSE(model.RenameKey(Variant(1), Variant(3)));
        EXPECT_FALSE(model.RemoveKey(Variant(1)));
        EXPECT_EQ(node_a->GetUnorderedMultiValues().size(), 3u);
        ASSERT_TRUE(model.SetEntryValue(Variant(2), Variant(77)));
        EXPECT_EQ(node_a->GetUnorderedMultiValues().count(1), 2u);
        EXPECT_EQ(node_a->GetUnorderedMultiValues().find(2)->second, 77);
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_EQ(node_a->GetUnorderedMultiValues().find(2)->second, 30);
    }
    {
        const std::multiset<int> initial_tags{1, 1, 2};
        node_a->SetMultiTags(initial_tags);
        Variant node_var(node_a);
        VariantCache node_cache(node_var);
        PropertyDataModel prop(node_cache, node_a->GetType().get_property("multi_tags"));
        AssociativeContainerDataModel model(&prop);

        EXPECT_TRUE(model.HasDuplicateKey(Variant(1)));
        EXPECT_FALSE(model.CanRenameKey(Variant(1)));
        EXPECT_FALSE(model.CanRemoveKey(Variant(1)));
        EXPECT_FALSE(model.RenameKey(Variant(1), Variant(3)));
        EXPECT_FALSE(model.RemoveKey(Variant(1)));
        EXPECT_EQ(node_a->GetMultiTags(), initial_tags);
        ASSERT_TRUE(model.RenameKey(Variant(2), Variant(3)));
        EXPECT_EQ(node_a->GetMultiTags(), (std::multiset<int>{1, 1, 3}));
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_EQ(node_a->GetMultiTags(), initial_tags);
    }

    // Multi-target: if any writable target has duplicate key 1, key 1 is blocked for the batch.
    {
        auto* node_b = Object::New<P14R5AssocEdgeTestNode>();
        node_b->SetName("MultiB");
        edited_root->AddChild(node_b);
        const std::multimap<int, int> a_only_unique{{1, 10}, {2, 30}};
        const std::multimap<int, int> b_has_dup{{1, 10}, {1, 20}, {2, 40}};
        node_a->SetMultiValues(a_only_unique);
        node_b->SetMultiValues(b_has_dup);

        Variant primary_var(node_a);
        VariantCache primary_cache(primary_var);
        Variant secondary_var(node_b);
        VariantCache secondary_cache(secondary_var);
        PropertyDataModel prop(std::vector<VariantCache*>{&primary_cache, &secondary_cache},
                               node_a->GetType().get_property("multi_values"));
        AssociativeContainerDataModel model(&prop);

        EXPECT_TRUE(model.HasDuplicateKey(Variant(1)));
        EXPECT_FALSE(model.CanSetEntryValue(Variant(1)));
        EXPECT_FALSE(model.CanRenameKey(Variant(1)));
        EXPECT_FALSE(model.CanRemoveKey(Variant(1)));
        EXPECT_FALSE(model.SetEntryValue(Variant(1), Variant(55)));
        EXPECT_FALSE(model.RenameKey(Variant(1), Variant(9)));
        EXPECT_FALSE(model.RemoveKey(Variant(1)));
        EXPECT_EQ(node_a->GetMultiValues(), a_only_unique);
        EXPECT_EQ(node_b->GetMultiValues(), b_has_dup);

        ASSERT_TRUE(model.SetEntryValue(Variant(2), Variant(88)));
        EXPECT_EQ(node_a->GetMultiValues(), (std::multimap<int, int>{{1, 10}, {2, 88}}));
        EXPECT_EQ(node_b->GetMultiValues(), (std::multimap<int, int>{{1, 10}, {1, 20}, {2, 88}}));
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_EQ(node_a->GetMultiValues(), a_only_unique);
        EXPECT_EQ(node_b->GetMultiValues(), b_has_dup);
    }

    // Inspector UI: clicking the disabled remove button on a duplicate-key row does not delete siblings.
    {
        ImGuiIO& io = ImGui::GetIO();
        io.DisplaySize = ImVec2(900.0f, 900.0f);
        while (io.Fonts->Fonts.Size < 2) {
            io.Fonts->AddFontDefault();
        }
        unsigned char* font_pixels = nullptr;
        int font_w = 0;
        int font_h = 0;
        io.Fonts->GetTexDataAsRGBA32(&font_pixels, &font_w, &font_h);

        node_a->SetMultiValues(initial_multi);
        Variant node_var(node_a);
        VariantCache node_cache(node_var);
        auto prop = std::make_unique<PropertyDataModel>(
                node_cache, node_a->GetType().get_property("multi_values"));
        auto* widget = Object::New<EditorPropertyAssociativeContainer>(
                TypeCategory::Dictionary, std::move(prop));

        ImVec2 first_remove_btn{0.0f, 0.0f};
        auto draw = [&]() {
            io.DeltaTime = 1.0f / 60.0f;
            ImGui::NewFrame();
            ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_Always);
            ImGui::SetNextWindowSize(ImVec2(520.0f, 400.0f), ImGuiCond_Always);
            ImGui::Begin("P14R5MultiMapUI");
            const ImVec2 origin = ImGui::GetCursorScreenPos();
            const ImGuiStyle& style = ImGui::GetStyle();
            const float row_h = ImGui::GetFrameHeight();
            const float avail_x = ImGui::GetContentRegionAvail().x;
            first_remove_btn = ImVec2(
                    origin.x + avail_x - row_h * 0.5f,
                    origin.y + 2.0f * (row_h + style.ItemSpacing.y) + row_h * 0.5f);
            ImGui::SetNextItemOpen(true, ImGuiCond_Always);
            widget->OnImGuiContent();
            ImGui::End();
            ImGui::EndFrame();
        };

        draw();
        io.AddMousePosEvent(first_remove_btn.x, first_remove_btn.y);
        draw();
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
        draw();
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
        draw();
        EXPECT_EQ(node_a->GetMultiValues(), initial_multi);

        Object::Delete(widget);
    }

    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    EditorInspector::RemoveInspectorPlugin(default_plugin);
}

TEST(TestEditorInteractions, p14_review_r5_inspector_signed_unsigned_integer_keys_and_bounds) {
    using namespace gobot;

    ProjectSettings settings;
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>(false);
    tree->Initialize();

    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);

    auto* editor = Object::New<Editor>();
    tree->GetRoot()->AddChild(editor);
    EngineContext* context = editor->GetEngineContext();
    ASSERT_NE(context, nullptr);

    Node* edited_root = editor->GetEditedSceneRoot();
    ASSERT_NE(edited_root, nullptr);

    auto* node = Object::New<P14R5AssocEdgeTestNode>();
    node->SetName("IntKeyNode");
    edited_root->AddChild(node);

    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(900.0f, 900.0f);
    while (io.Fonts->Fonts.Size < 2) {
        io.Fonts->AddFontDefault();
    }
    unsigned char* font_pixels = nullptr;
    int font_w = 0;
    int font_h = 0;
    io.Fonts->GetTexDataAsRGBA32(&font_pixels, &font_w, &font_h);

    auto type_and_enter_at = [&](const std::function<void()>& draw_fn,
                                 const ImVec2& target_pos,
                                 const std::string& text) {
        io.AddMousePosEvent(target_pos.x, target_pos.y);
        draw_fn();
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
        draw_fn();
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
        draw_fn();
        ASSERT_TRUE(io.WantTextInput);
        io.AddInputCharactersUTF8(text.c_str());
        draw_fn();
        io.AddKeyEvent(ImGuiKey_Enter, true);
        draw_fn();
        io.AddKeyEvent(ImGuiKey_Enter, false);
        draw_fn();
    };

    // 1. uint64_t map: accept full unsigned 64-bit range, reject overflow/negative/garbage, and inline rename.
    {
        Variant node_var(node);
        VariantCache node_cache(node_var);
        auto prop = std::make_unique<PropertyDataModel>(
                node_cache, node->GetType().get_property("u64_keys"));
        auto* widget = Object::New<EditorPropertyAssociativeContainer>(
                TypeCategory::Dictionary, std::move(prop));

        ImVec2 add_box{0.0f, 0.0f};
        ImVec2 first_row_key_box{0.0f, 0.0f};
        auto draw = [&]() {
            io.DeltaTime = 1.0f / 60.0f;
            ImGui::NewFrame();
            ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_Always);
            ImGui::SetNextWindowSize(ImVec2(520.0f, 400.0f), ImGuiCond_Always);
            ImGui::Begin("P14R5U64Keys");
            const ImVec2 origin = ImGui::GetCursorScreenPos();
            const ImGuiStyle& style = ImGui::GetStyle();
            const float row_h = ImGui::GetFrameHeight();
            add_box = ImVec2(origin.x + style.IndentSpacing + 16.0f,
                             origin.y + (row_h + style.ItemSpacing.y) + row_h * 0.5f);
            first_row_key_box = ImVec2(origin.x + style.IndentSpacing + 16.0f,
                                       origin.y + 2.0f * (row_h + style.ItemSpacing.y) + row_h * 0.5f);
            ImGui::SetNextItemOpen(true, ImGuiCond_Always);
            widget->OnImGuiContent();
            ImGui::End();
            ImGui::EndFrame();
        };

        draw();
        constexpr std::uint64_t kHighBit = std::uint64_t{1} << 63;
        type_and_enter_at(draw, add_box, "9223372036854775808");
        EXPECT_TRUE(node->GetU64Keys().contains(kHighBit));
        EXPECT_FALSE(node->GetU64Keys().contains(std::uint64_t{9223372036854775807ULL}));

        type_and_enter_at(draw, add_box, "18446744073709551615");
        EXPECT_TRUE(node->GetU64Keys().contains(std::numeric_limits<std::uint64_t>::max()));
        EXPECT_EQ(node->GetU64Keys().size(), 2u);

        // Overflow, negative, and trailing garbage must all be rejected cleanly.
        type_and_enter_at(draw, add_box, "18446744073709551616");
        type_and_enter_at(draw, add_box, "-1");
        type_and_enter_at(draw, add_box, "42abc");
        EXPECT_EQ(node->GetU64Keys().size(), 2u);

        // Inline rename of an existing uint64_t key: reject overflow/negative, accept valid high-bit key.
        node->SetU64Keys({{5ULL, 77}});
        draw();
        type_and_enter_at(draw, first_row_key_box, "18446744073709551616");
        EXPECT_EQ(node->GetU64Keys(), (std::map<std::uint64_t, int>{{5ULL, 77}}));
        type_and_enter_at(draw, first_row_key_box, "-1");
        EXPECT_EQ(node->GetU64Keys(), (std::map<std::uint64_t, int>{{5ULL, 77}}));
        type_and_enter_at(draw, first_row_key_box, "9223372036854775809");
        EXPECT_EQ(node->GetU64Keys(), (std::map<std::uint64_t, int>{{kHighBit + 1ULL, 77}}));
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_EQ(node->GetU64Keys(), (std::map<std::uint64_t, int>{{5ULL, 77}}));

        Object::Delete(widget);
    }

    // 2. int64_t map: accept INT64_MIN, reject INT64_MAX + 1 and INT64_MIN - 1 without clamping.
    {
        Variant node_var(node);
        VariantCache node_cache(node_var);
        auto prop = std::make_unique<PropertyDataModel>(
                node_cache, node->GetType().get_property("i64_keys"));
        auto* widget = Object::New<EditorPropertyAssociativeContainer>(
                TypeCategory::Dictionary, std::move(prop));

        ImVec2 add_box{0.0f, 0.0f};
        auto draw = [&]() {
            io.DeltaTime = 1.0f / 60.0f;
            ImGui::NewFrame();
            ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_Always);
            ImGui::SetNextWindowSize(ImVec2(520.0f, 400.0f), ImGuiCond_Always);
            ImGui::Begin("P14R5I64Keys");
            const ImVec2 origin = ImGui::GetCursorScreenPos();
            const ImGuiStyle& style = ImGui::GetStyle();
            const float row_h = ImGui::GetFrameHeight();
            add_box = ImVec2(origin.x + style.IndentSpacing + 16.0f,
                             origin.y + (row_h + style.ItemSpacing.y) + row_h * 0.5f);
            ImGui::SetNextItemOpen(true, ImGuiCond_Always);
            widget->OnImGuiContent();
            ImGui::End();
            ImGui::EndFrame();
        };

        draw();
        type_and_enter_at(draw, add_box, "9223372036854775808");
        type_and_enter_at(draw, add_box, "-9223372036854775809");
        EXPECT_TRUE(node->GetI64Keys().empty());
        type_and_enter_at(draw, add_box, "-9223372036854775808");
        EXPECT_EQ(node->GetI64Keys().size(), 1u);
        EXPECT_TRUE(node->GetI64Keys().contains(std::numeric_limits<std::int64_t>::min()));

        Object::Delete(widget);
    }

    // 3. Narrow uint8_t and int8_t maps: reject out-of-range values rather than clamping.
    {
        Variant node_var(node);
        VariantCache node_cache(node_var);
        auto u8_prop = std::make_unique<PropertyDataModel>(
                node_cache, node->GetType().get_property("u8_keys"));
        auto* u8_widget = Object::New<EditorPropertyAssociativeContainer>(
                TypeCategory::Dictionary, std::move(u8_prop));

        ImVec2 add_box{0.0f, 0.0f};
        auto draw_u8 = [&]() {
            io.DeltaTime = 1.0f / 60.0f;
            ImGui::NewFrame();
            ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_Always);
            ImGui::SetNextWindowSize(ImVec2(520.0f, 400.0f), ImGuiCond_Always);
            ImGui::Begin("P14R5U8Keys");
            const ImVec2 origin = ImGui::GetCursorScreenPos();
            const ImGuiStyle& style = ImGui::GetStyle();
            const float row_h = ImGui::GetFrameHeight();
            add_box = ImVec2(origin.x + style.IndentSpacing + 16.0f,
                             origin.y + (row_h + style.ItemSpacing.y) + row_h * 0.5f);
            ImGui::SetNextItemOpen(true, ImGuiCond_Always);
            u8_widget->OnImGuiContent();
            ImGui::End();
            ImGui::EndFrame();
        };

        draw_u8();
        type_and_enter_at(draw_u8, add_box, "256");
        type_and_enter_at(draw_u8, add_box, "-1");
        EXPECT_TRUE(node->GetU8Keys().empty());
        type_and_enter_at(draw_u8, add_box, "255");
        EXPECT_EQ(node->GetU8Keys(), (std::map<std::uint8_t, int>{{255u, 0}}));
        Object::Delete(u8_widget);

        auto i8_prop = std::make_unique<PropertyDataModel>(
                node_cache, node->GetType().get_property("i8_keys"));
        auto* i8_widget = Object::New<EditorPropertyAssociativeContainer>(
                TypeCategory::Dictionary, std::move(i8_prop));

        auto draw_i8 = [&]() {
            io.DeltaTime = 1.0f / 60.0f;
            ImGui::NewFrame();
            ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_Always);
            ImGui::SetNextWindowSize(ImVec2(520.0f, 400.0f), ImGuiCond_Always);
            ImGui::Begin("P14R5I8Keys");
            const ImVec2 origin = ImGui::GetCursorScreenPos();
            const ImGuiStyle& style = ImGui::GetStyle();
            const float row_h = ImGui::GetFrameHeight();
            add_box = ImVec2(origin.x + style.IndentSpacing + 16.0f,
                             origin.y + (row_h + style.ItemSpacing.y) + row_h * 0.5f);
            ImGui::SetNextItemOpen(true, ImGuiCond_Always);
            i8_widget->OnImGuiContent();
            ImGui::End();
            ImGui::EndFrame();
        };

        draw_i8();
        type_and_enter_at(draw_i8, add_box, "128");
        type_and_enter_at(draw_i8, add_box, "-129");
        EXPECT_TRUE(node->GetI8Keys().empty());
        type_and_enter_at(draw_i8, add_box, "-128");
        EXPECT_EQ(node->GetI8Keys(), (std::map<std::int8_t, int>{{static_cast<std::int8_t>(-128), 0}}));
        Object::Delete(i8_widget);
    }

    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    EditorInspector::RemoveInspectorPlugin(default_plugin);
}
