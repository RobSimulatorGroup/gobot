/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include <gobot/core/config/project_setting.hpp>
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
#include <gobot/editor/imgui/physics_panel.hpp>
#include <gobot/editor/imgui/python_panel.hpp>
#include <gobot/editor/imgui/resource_panel.hpp>
#include <gobot/editor/imgui/scene_editor_panel.hpp>
#include <gobot/editor/property_inspector/editor_inspector.hpp>
#include <gobot/editor/property_inspector/editor_property_builtin.hpp>
#include <gobot/editor/property_inspector/editor_property_resource.hpp>
#include <gobot/editor/property_inspector/variant_data_model.hpp>
#include <gobot/main/engine_context.hpp>
#include <gobot/rendering/render_server.hpp>
#include <gobot/simulation/simulation_server.hpp>
#include <gobot/scene/camera_3d.hpp>
#include <gobot/scene/joint_3d.hpp>
#include <gobot/scene/link_3d.hpp>
#include <gobot/scene/mesh_instance_3d.hpp>
#include <gobot/scene/node_3d.hpp>
#include <gobot/scene/robot_3d.hpp>
#include <gobot/scene/terrain_3d.hpp>
#include <gobot/scene/resources/array_mesh.hpp>
#include <gobot/scene/resources/joint_actuator_config.hpp>
#include <gobot/scene/resources/material.hpp>
#include <gobot/scene/resources/packed_scene.hpp>
#include <gobot/scene/resources/primitive_mesh.hpp>
#include <gobot/scene/resources/texture.hpp>
#include <gobot/scene/scene_command.hpp>
#include <gobot/scene/scene_tree.hpp>
#include <gobot/scene/window.hpp>
#include "imgui.h"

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
