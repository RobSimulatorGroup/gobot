/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include <gobot/core/config/project_setting.hpp>
#include <gobot/core/io/resource.hpp>
#include <gobot/core/io/resource_format_mesh.hpp>
#include <gobot/core/io/resource_format_scene.hpp>
#include <gobot/core/io/resource_loader.hpp>
#include <gobot/core/io/resource_saver.hpp>
#include <gobot/editor/edited_scene.hpp>
#include <gobot/editor/editor.hpp>
#include <gobot/editor/editor_viewport_renderer.hpp>
#include <gobot/editor/imgui/python_panel.hpp>
#include <gobot/editor/imgui/resource_panel.hpp>
#include <gobot/editor/imgui/scene_editor_panel.hpp>
#include <gobot/editor/property_inspector/editor_inspector.hpp>
#include <gobot/editor/property_inspector/editor_property_builtin.hpp>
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
#include <gobot/scene/resources/array_mesh.hpp>
#include <gobot/scene/resources/material.hpp>
#include <gobot/scene/resources/packed_scene.hpp>
#include <gobot/scene/resources/primitive_mesh.hpp>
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
