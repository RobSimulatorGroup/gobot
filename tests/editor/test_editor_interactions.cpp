/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "editor_test_helpers.hpp"
#include "gobot/core/io/resource_format_urdf.hpp"
#include "gobot/core/io/scene_document_migration.hpp"
#include "gobot/editor/imgui/imgui_utilities.hpp"
#include "gobot/editor/property_inspector/editor_property_math.hpp"
#include "gobot/scene/link_3d.hpp"
#include "gobot/scene/rigid_body_3d.hpp"
#include "gobot/scene/scene_identity.hpp"
#include "imgui_internal.h"

using gobot::test_editor::ContainsName;
using gobot::test_editor::FindInspectorPropertyEditor;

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

TEST(TestEditorInteractions, ViewportPickingSupportsPlaneMeshAndMultiSurfaceArrayMesh) {
    auto render_server = std::make_unique<gobot::RenderServer>();
    auto* tree = gobot::Object::New<gobot::SceneTree>();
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
    io.IniFilename = nullptr;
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
    "__VERSION__": 1,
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
    auto* tree = gobot::Object::New<gobot::SceneTree>();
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
    auto* tree = Object::New<SceneTree>();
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
    auto* tree = Object::New<SceneTree>();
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
    auto* tree = Object::New<SceneTree>();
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

    // 5. Structural guards: outermost root can rename/delete/add local child; inherited cannot rename/delete,
    //    but CAN accept local children when not Motion-locked.
    EXPECT_TRUE(SceneEditorPanel::CanRenameNode(robot_a, world, false));
    EXPECT_TRUE(SceneEditorPanel::CanDeleteNode(robot_a, world, false));
    EXPECT_TRUE(SceneEditorPanel::CanAddChildToNode(robot_a, world, false));

    EXPECT_FALSE(SceneEditorPanel::CanRenameNode(knee_a, world, false));
    EXPECT_FALSE(SceneEditorPanel::CanDeleteNode(knee_a, world, false));
    EXPECT_TRUE(SceneEditorPanel::CanAddChildToNode(knee_a, world, false));

    EXPECT_FALSE(SceneEditorPanel::CanRenameNode(hand_a, world, false));
    EXPECT_FALSE(SceneEditorPanel::CanDeleteNode(hand_a, world, false));
    EXPECT_TRUE(SceneEditorPanel::CanAddChildToNode(hand_a, world, false));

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
    auto* tree = Object::New<SceneTree>();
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
    auto* tree = Object::New<SceneTree>();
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
    auto* tree = Object::New<SceneTree>();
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
    auto* tree = Object::New<SceneTree>();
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
    auto* tree = Object::New<SceneTree>();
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
    const ObjectID remapped_b_id = remapped_b->GetInstanceId();

    // 3. ResetScenePlaySession remaps selection to the fresh runtime clone (never back to edited scene).
    ASSERT_TRUE(editor->ResetScenePlaySession());
    Node* selected_after_reset = editor->GetSelected();
    ASSERT_NE(selected_after_reset, nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(remapped_b_id), nullptr);
    EXPECT_NE(selected_after_reset, edited_mesh_b);
    EXPECT_NE(selected_after_reset->GetInstanceId(), remapped_b_id);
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
    auto* tree = Object::New<SceneTree>();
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
    auto* tree = Object::New<SceneTree>();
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

TEST(TestEditorInteractions, p21b2_six_category_describe_node_reparent_drop_mount_cycle_and_viewport_picking) {
    using namespace gobot;

    const std::filesystem::path temp_dir =
            std::filesystem::temp_directory_path() / "gobot_p21b2_editor_six_cat";
    std::error_code ec;
    std::filesystem::remove_all(temp_dir, ec);
    std::filesystem::create_directories(temp_dir, ec);
    ASSERT_FALSE(ec);

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(temp_dir.string()));
    RenderServer render_server;
    ResourceSaver saver;
    ResourceLoader loader;
    auto scene_saver = MakeRef<ResourceFormatSaverScene>();
    auto scene_loader = MakeRef<ResourceFormatLoaderScene>();
    ResourceSaver::AddResourceFormatSaver(scene_saver);
    ResourceLoader::AddResourceFormatLoader(scene_loader);
    struct Cleanup {
        Ref<ResourceFormatSaverScene> saver;
        Ref<ResourceFormatLoaderScene> loader;
        std::filesystem::path dir;
        ~Cleanup() {
            ResourceSaver::RemoveResourceFormatSaver(saver);
            ResourceLoader::RemoveResourceFormatLoader(loader);
            std::error_code cleanup_ec;
            std::filesystem::remove_all(dir, cleanup_ec);
        }
    } cleanup{scene_saver, scene_loader, temp_dir};

    const std::string hand_path = "res://hand.jscn";
    const std::string robot_path = "res://robot.jscn";
    const std::string gripper_path = "res://gripper.jscn";
    const std::string world_path = "res://world.jscn";

    {
        auto* hand = Object::New<Node3D>();
        hand->SetName("Hand");
        auto* palm = Object::New<Node3D>();
        palm->SetName("Palm");
        hand->AddChild(palm);
        auto p = MakeRef<PackedScene>();
        ASSERT_TRUE(p->Pack(hand));
        ASSERT_TRUE(ResourceSaver::Save(p, hand_path));
        Object::Delete(hand);
    }
    auto hand_scene = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(hand_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(hand_scene.IsValid());

    {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("Robot");
        auto* wrist = Object::New<Link3D>();
        wrist->SetName("Wrist");
        robot->AddChild(wrist);
        Node* inh_hand = hand_scene->Instantiate();
        ASSERT_NE(inh_hand, nullptr);
        inh_hand->SetSceneInstance(hand_scene);
        wrist->AddChild(inh_hand);
        auto p = MakeRef<PackedScene>();
        ASSERT_TRUE(p->Pack(robot));
        ASSERT_TRUE(ResourceSaver::Save(p, robot_path));
        Object::Delete(robot);
    }

    {
        auto* gripper = Object::New<Node3D>();
        gripper->SetName("Gripper");
        auto* finger = Object::New<Joint3D>();
        finger->SetName("Finger");
        finger->SetDriveStiffness(static_cast<RealType>(60.0));
        gripper->AddChild(finger);
        auto p = MakeRef<PackedScene>();
        ASSERT_TRUE(p->Pack(gripper));
        ASSERT_TRUE(ResourceSaver::Save(p, gripper_path));
        Object::Delete(gripper);
    }

    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    Node* world = editor->GetEditedSceneRoot();
    ASSERT_NE(world, nullptr);

    auto* light = Object::New<Node3D>();
    light->SetName("Light");
    world->AddChild(light);

    // Mount Robot at scene root and Gripper locally under Robot/Wrist via Editor::AddSceneToEditedScene(path, parent).
    ASSERT_TRUE(editor->AddSceneToEditedScene(robot_path));
    Node* robot = world->GetNodeOrNull(NodePath("Robot"));
    ASSERT_NE(robot, nullptr);
    Node* wrist = robot->GetNodeOrNull(NodePath("Wrist"));
    Node* inh_hand = robot->GetNodeOrNull(NodePath("Wrist/Hand"));
    ASSERT_NE(wrist, nullptr);
    ASSERT_NE(inh_hand, nullptr);

    // Add local regular child RGBCamera under Wrist.
    auto* cam = Object::New<Camera3D>();
    cam->SetName("RGBCamera");
    wrist->AddChild(cam);

    // Add local nested instance Gripper under Wrist via Editor::AddSceneToEditedScene(gripper_path, wrist).
    ASSERT_TRUE(editor->AddSceneToEditedScene(gripper_path, wrist));
    Node* gripper = wrist->GetNodeOrNull(NodePath("Gripper"));
    ASSERT_NE(gripper, nullptr);
    Node* finger = gripper->GetNodeOrNull(NodePath("Finger"));
    ASSERT_NE(finger, nullptr);

    // Add an override + unresolved attachment on Robot AND separately on local nested Gripper.
    ASSERT_TRUE(robot->SetPropertyOverride(NodePath("Wrist"), "semantic_label", Variant(std::string("robot_ov"))));
    {
        UnresolvedInstanceAttachment att;
        att.parent_subpath = NodePath("OldLink");
        att.node_name = "LostCam";
        att.node_type = "Camera3D";
        att.subtree = MakeRef<PackedScene>();
        robot->AddUnresolvedInstanceAttachment(std::move(att));
    }
    ASSERT_TRUE(gripper->SetPropertyOverride(NodePath("Finger"), "drive_stiffness", Variant(static_cast<RealType>(120.0))));
    {
        UnresolvedInstanceAttachment att;
        att.parent_subpath = NodePath("MissingTip");
        att.node_name = "TipSensor";
        att.node_type = "Node3D";
        att.subtree = MakeRef<PackedScene>();
        gripper->AddUnresolvedInstanceAttachment(std::move(att));
    }

    // 1. DescribeNode matches all 6 categories accurately (owning instance, NOT outermost!).
    const auto light_info = SceneEditorPanel::DescribeNode(light, world);
    EXPECT_FALSE(light_info.is_instance_root);
    EXPECT_FALSE(light_info.is_inherited);
    EXPECT_FALSE(light_info.is_local_child);

    const auto robot_info = SceneEditorPanel::DescribeNode(robot, world);
    EXPECT_TRUE(robot_info.is_outermost_instance_root);
    EXPECT_FALSE(robot_info.is_local_child);
    EXPECT_EQ(robot_info.subtree_override_count, 1u);
    EXPECT_EQ(robot_info.unresolved_attachment_count, 1u);
    EXPECT_EQ(robot_info.source_scene_path, robot_path);

    const auto wrist_info = SceneEditorPanel::DescribeNode(wrist, world);
    EXPECT_TRUE(wrist_info.is_inherited);
    EXPECT_FALSE(wrist_info.is_local_child);
    EXPECT_EQ(wrist_info.direct_override_count, 1u);
    EXPECT_EQ(wrist_info.relative_override_path, "Wrist");

    const auto cam_info = SceneEditorPanel::DescribeNode(cam, world);
    EXPECT_TRUE(cam_info.is_local_child);
    EXPECT_FALSE(cam_info.is_inherited);
    EXPECT_FALSE(cam_info.is_instance_root);
    EXPECT_EQ(cam_info.enclosing_instance_name, "Robot");
    EXPECT_TRUE(cam_info.source_scene_path.empty());
    EXPECT_TRUE(cam_info.relative_override_path.empty());
    EXPECT_EQ(cam_info.direct_override_count, 0u);

    const auto gripper_info = SceneEditorPanel::DescribeNode(gripper, world);
    EXPECT_TRUE(gripper_info.is_local_child);
    EXPECT_TRUE(gripper_info.is_instance_root);
    EXPECT_TRUE(gripper_info.is_outermost_instance_root);
    EXPECT_FALSE(gripper_info.is_inherited);
    EXPECT_EQ(gripper_info.enclosing_instance_name, "Robot");
    EXPECT_EQ(gripper_info.source_scene_path, gripper_path);
    EXPECT_EQ(gripper_info.subtree_override_count, 1u);
    EXPECT_EQ(gripper_info.unresolved_attachment_count, 1u);

    const auto finger_info = SceneEditorPanel::DescribeNode(finger, world);
    EXPECT_TRUE(finger_info.is_inherited);
    EXPECT_FALSE(finger_info.is_local_child);
    EXPECT_EQ(finger_info.source_scene_path, gripper_path);
    EXPECT_EQ(finger_info.relative_override_path, "Finger");
    EXPECT_EQ(finger_info.direct_override_count, 1u);

    // 2. CanDragNode & CanReparentNode enforce inherited lock while allowing local children & local instances.
    EXPECT_FALSE(SceneEditorPanel::CanDragNode(wrist, world, false));
    EXPECT_FALSE(SceneEditorPanel::CanDragNode(inh_hand, world, false));
    EXPECT_FALSE(SceneEditorPanel::CanDragNode(finger, world, false));
    EXPECT_TRUE(SceneEditorPanel::CanDragNode(cam, world, false));
    EXPECT_TRUE(SceneEditorPanel::CanDragNode(gripper, world, false));
    EXPECT_TRUE(SceneEditorPanel::CanReparentNode(cam, world, world, false));
    EXPECT_TRUE(SceneEditorPanel::CanReparentNode(light, wrist, world, false));
    EXPECT_FALSE(SceneEditorPanel::CanReparentNode(wrist, world, world, false));
    EXPECT_FALSE(SceneEditorPanel::CanReparentNode(gripper, finger, world, false)); // Cycle!

    // 3. Two-stage viewport picking folds local child and local nested instance descendants to outermost Robot.
    EXPECT_EQ(Editor::ResolveViewportPickSelection(cam, nullptr, world), robot);
    EXPECT_EQ(Editor::ResolveViewportPickSelection(finger, nullptr, world), robot);
    EXPECT_EQ(Editor::ResolveViewportPickSelection(cam, robot, world), cam);
    EXPECT_EQ(Editor::ResolveViewportPickSelection(finger, robot, world), finger);

    // 4. Transitive cycle check in Editor::AddSceneToEditedScene blocks adding a scene referencing current_scene_path_.
    ASSERT_TRUE(editor->SaveEditedScene(world_path));
    ASSERT_TRUE(editor->OpenSceneFromPath(world_path));
    EXPECT_FALSE(editor->AddSceneToEditedScene(world_path));
    // Also create a scene B referencing world_path and verify adding B into open world_path is blocked!
    const std::string wrapper_path = "res://wrapper_of_world.jscn";
    {
        auto loaded_world = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(world_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
        ASSERT_TRUE(loaded_world.IsValid());
        auto* wrap = Object::New<Node3D>();
        wrap->SetName("Wrap");
        Node* w_inst = loaded_world->Instantiate();
        ASSERT_NE(w_inst, nullptr);
        w_inst->SetSceneInstance(loaded_world);
        wrap->AddChild(w_inst);
        auto pw = MakeRef<PackedScene>();
        ASSERT_TRUE(pw->Pack(wrap));
        ASSERT_TRUE(ResourceSaver::Save(pw, wrapper_path));
        Object::Delete(wrap);
    }
    EXPECT_FALSE(editor->AddSceneToEditedScene(wrapper_path));

    // Also verify AddSceneToEditedScene safely selects the added node even when history limit is 0
    // (command is destroyed immediately inside ExecuteSceneCommand).
    editor->GetEngineContext()->SetSceneCommandHistoryLimit(0);
    ASSERT_TRUE(editor->AddSceneToEditedScene(gripper_path));
    ASSERT_NE(editor->GetSelected(), nullptr);
    EXPECT_TRUE(editor->GetSelected()->GetSceneInstance().IsValid());
    editor->GetEngineContext()->SetSceneCommandHistoryLimit(256);

    // 5. Headless SceneEditorPanel draw with all 6 categories & badges succeeds cleanly.
    {
        auto* panel = Object::New<SceneEditorPanel>();
        ImGuiIO& io = ImGui::GetIO();
        io.DisplaySize = ImVec2(800.0f, 600.0f);
        unsigned char* font_pixels = nullptr;
        int font_w = 0;
        int font_h = 0;
        io.Fonts->GetTexDataAsRGBA32(&font_pixels, &font_w, &font_h);
        ImGui::NewFrame();
        panel->OnImGui();
        ImGui::EndFrame();
        Object::Delete(panel);
    }

    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
}

TEST(TestEditorInteractions, p21b2_inspector_rebind_pruning_unresolved_attachments_and_sharing_lock) {
    using namespace gobot;

    ProjectSettings settings;
    RenderServer render_server;
    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    auto* context = editor->GetEngineContext();
    Node* world = editor->GetEditedSceneRoot();

    // Source robot with BaseLink + Slider(Prismatic) -> Wrist -> InheritedCam.
    auto robot_scene = MakeRef<PackedScene>();
    {
        auto* src_robot = Object::New<Robot3D>();
        src_robot->SetName("Robot");
        auto* base_link = Object::New<Link3D>();
        base_link->SetName("BaseLink");
        auto* slider = Object::New<Joint3D>();
        slider->SetName("Slider");
        slider->SetJointType(JointType::Prismatic);
        slider->SetAxis(Vector3(1.0, 0.0, 0.0));
        auto* wrist = Object::New<Link3D>();
        wrist->SetName("Wrist");
        auto* inh_cam = Object::New<Camera3D>();
        inh_cam->SetName("RGBCam");
        inh_cam->SetFovy(static_cast<RealType>(50.0));
        wrist->AddChild(inh_cam);
        slider->AddChild(wrist);
        src_robot->AddChild(base_link);
        src_robot->AddChild(slider);
        ASSERT_TRUE(robot_scene->Pack(src_robot));
        Object::Delete(src_robot);
    }

    // Instantiate Robot from a wrapper scene carrying a dangling override OldCam.fov_y = 75.0.
    auto world_wrapper = MakeRef<PackedScene>();
    SceneState::NodeData robot_data;
    robot_data.type = "Robot3D";
    robot_data.name = "Robot";
    robot_data.parent = -1;
    robot_data.instance = robot_scene;
    robot_data.overrides.push_back({
            NodePath("OldCam"),
            "fov_y",
            Variant(static_cast<RealType>(75.0)),
            std::nullopt,
            PropertyOverrideStatus::Applied});
    world_wrapper->GetState()->AddNode(robot_data);
    auto* robot = Object::PointerCastTo<Robot3D>(world_wrapper->Instantiate());
    ASSERT_NE(robot, nullptr);
    world->AddChild(robot);

    // Attach a local Camera3D under BaseLink (MUST be excluded from Robot's override Rebind candidates!).
    Node* base_link = robot->GetNodeOrNull(NodePath("BaseLink"));
    ASSERT_NE(base_link, nullptr);
    auto* local_cam = Object::New<Camera3D>();
    local_cam->SetName("LocalCam");
    base_link->AddChild(local_cam);

    PropertyOverride dangling;
    ASSERT_TRUE(robot->TryGetPropertyOverrideRecord(NodePath("OldCam"), "fov_y", &dangling));
    ASSERT_EQ(dangling.status, PropertyOverrideStatus::Unresolved);

    // 1. CollectRebindCandidates MUST include inherited Slider/Wrist/RGBCam and EXCLUDE LocalCam!
    const auto rebind_candidates = EditorInspector::CollectRebindCandidates(robot, dangling, false);
    ASSERT_EQ(rebind_candidates.size(), 1u);
    EXPECT_EQ(static_cast<std::string>(rebind_candidates[0].target), "Slider/Wrist/RGBCam");

    // 2. Add an unresolved local attachment carrying a MeshInstance3D with a built-in material shared with a live node.
    auto shared_mat = MakeRef<PBRMaterial3D>();
    shared_mat->SetAlbedo(Color(0.9f, 0.2f, 0.1f, 1.0f));
    auto unique_local_mat = MakeRef<PBRMaterial3D>();
    unique_local_mat->SetAlbedo(Color(0.1f, 0.9f, 0.2f, 1.0f));

    auto* local_mesh_unique = Object::New<MeshInstance3D>();
    local_mesh_unique->SetName("UniqueLocalMesh");
    local_mesh_unique->SetMaterial(unique_local_mat);
    base_link->AddChild(local_mesh_unique);

    auto* live_mesh_shared = Object::New<MeshInstance3D>();
    live_mesh_shared->SetName("LiveSharedMesh");
    live_mesh_shared->SetMaterial(shared_mat);
    world->AddChild(live_mesh_shared);

    auto attachment_slice = MakeRef<PackedScene>();
    {
        auto* lost_mesh = Object::New<MeshInstance3D>();
        lost_mesh->SetName("RGBCam");
        lost_mesh->SetMaterial(shared_mat);
        ASSERT_TRUE(attachment_slice->Pack(lost_mesh));
        Object::Delete(lost_mesh);
    }

    UnresolvedInstanceAttachment unresolved_att;
    unresolved_att.parent_subpath = NodePath("Slider/Wrist");
    unresolved_att.node_name = "RGBCam";
    unresolved_att.node_type = "MeshInstance3D";
    unresolved_att.reason = UnresolvedAttachmentReason::NameConflict;
    unresolved_att.subtree = attachment_slice;
    const std::uint64_t att_id = robot->AddUnresolvedInstanceAttachment(unresolved_att);

    // 3. Shared-resource lock: unique local child material is NOT locked; material shared with unresolved attachment IS locked!
    EXPECT_FALSE(EditorPropertyResource::InspectResourceSharing(
            unique_local_mat.Get(), local_mesh_unique, "material", world).is_shared);
    const auto shared_info = EditorPropertyResource::InspectResourceSharing(
            shared_mat.Get(), live_mesh_shared, "material", world);
    EXPECT_TRUE(shared_info.is_shared);
    EXPECT_TRUE(shared_info.is_referenced_by_source_scene);

    // 4. CollectUnresolvedAttachmentWarnings & CollectReattachParentCandidates (with Motion lock via CanEditChildren!).
    const auto att_warnings = EditorInspector::CollectUnresolvedAttachmentWarnings(robot, world);
    ASSERT_EQ(att_warnings.size(), 1u);
    EXPECT_EQ(att_warnings[0].attachment_id, att_id);
    EXPECT_EQ(att_warnings[0].reason, UnresolvedAttachmentReason::NameConflict);
    EXPECT_TRUE(EditorInspector::CollectUnresolvedAttachmentWarnings(base_link, world).empty());

    // Lock Slider in Motion mode: Slider and its driven Wrist/RGBCam MUST be filtered out by CanEditChildren(probe)!
    auto* slider = Object::PointerCastTo<Joint3D>(robot->GetNodeOrNull(NodePath("Slider")));
    ASSERT_NE(slider, nullptr);
    robot->SetMode(RobotMode::Motion);
    slider->SetJointPosition(static_cast<RealType>(1.0));
    ASSERT_TRUE(slider->IsMotionEditLocked());

    UnresolvedInstanceAttachment live_att;
    ASSERT_TRUE(robot->TryGetUnresolvedInstanceAttachment(att_id, &live_att));
    const auto motion_candidates = EditorInspector::CollectReattachParentCandidates(robot, live_att);
    for (const auto& c : motion_candidates) {
        const std::string p = static_cast<std::string>(c.parent_subpath);
        EXPECT_NE(p, "Slider");
        EXPECT_NE(p, "Slider/Wrist");
        EXPECT_NE(p, "Slider/Wrist/RGBCam");
        EXPECT_NE(p, "BaseLink/LocalCam"); // Local children excluded!
    }
    EXPECT_GE(motion_candidates.size(), 2u); // "." and "BaseLink"

    // Switch back to Assembly: Slider/Wrist appears first (matches original parent) with has_name_conflict & suggested_name "RGBCam2"!
    robot->SetMode(RobotMode::Assembly);
    const auto asm_candidates = EditorInspector::CollectReattachParentCandidates(robot, live_att);
    ASSERT_FALSE(asm_candidates.empty());
    EXPECT_EQ(static_cast<std::string>(asm_candidates[0].parent_subpath), "Slider/Wrist");
    EXPECT_TRUE(asm_candidates[0].matches_original_parent);
    EXPECT_TRUE(asm_candidates[0].has_name_conflict);
    EXPECT_EQ(asm_candidates[0].suggested_name, "RGBCam2");

    // 5. Reattach via EditorInspector helper (with suggested name) + Undo + Delete + Undo.
    EXPECT_FALSE(EditorInspector::ReattachUnresolvedAttachmentWarning(
            robot, att_id, "Slider/Wrist", "RGBCam", context)); // Conflict rejected!
    ASSERT_TRUE(EditorInspector::ReattachUnresolvedAttachmentWarning(
            robot, att_id, "Slider/Wrist", "RGBCam2", context));
    EXPECT_TRUE(EditorInspector::CollectUnresolvedAttachmentWarnings(robot, world).empty());
    EXPECT_NE(robot->GetNodeOrNull(NodePath("Slider/Wrist/RGBCam2")), nullptr);

    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_EQ(EditorInspector::CollectUnresolvedAttachmentWarnings(robot, world).size(), 1u);
    EXPECT_EQ(robot->GetNodeOrNull(NodePath("Slider/Wrist/RGBCam2")), nullptr);

    ASSERT_TRUE(EditorInspector::DeleteUnresolvedAttachmentWarning(robot, att_id, context));
    EXPECT_TRUE(EditorInspector::CollectUnresolvedAttachmentWarnings(robot, world).empty());
    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_EQ(EditorInspector::CollectUnresolvedAttachmentWarnings(robot, world).size(), 1u);

    // 6. Headless ImGui render of EditorInspector with both Override and Attachment warnings succeeds cleanly.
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
    ImGui::Begin("P21b2WarningsRenderTest");
    inspector->OnImGui();
    ImGui::End();
    ImGui::EndFrame();

    Object::Delete(inspector);
    EditorInspector::RemoveInspectorPlugin(default_plugin);
    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
}

TEST(TestEditorInteractions, p22_editor_export_flattened_snapshot_overwrite_guard_and_non_destructive) {
    using namespace gobot;

    const auto tmp_dir = std::filesystem::temp_directory_path() / "gobot_p22_editor_export_test";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(tmp_dir.string()));
    RenderServer render_server;
    SimulationServer simulation;
    ResourceSaver saver;
    ResourceLoader loader;
    auto scene_saver = MakeRef<ResourceFormatSaverScene>();
    auto scene_loader = MakeRef<ResourceFormatLoaderScene>();
    ResourceSaver::AddResourceFormatSaver(scene_saver);
    ResourceLoader::AddResourceFormatLoader(scene_loader);
    struct SceneFormatCleanup {
        Ref<ResourceFormatSaverScene> saver;
        Ref<ResourceFormatLoaderScene> loader;
        std::filesystem::path dir;
        ~SceneFormatCleanup() {
            ResourceSaver::RemoveResourceFormatSaver(saver);
            ResourceLoader::RemoveResourceFormatLoader(loader);
            std::error_code cleanup_ec;
            std::filesystem::remove_all(dir, cleanup_ec);
        }
    } cleanup{scene_saver, scene_loader, tmp_dir};

    const std::string hand_path = "res://p22_ed_hand.jscn";
    const std::string robot_path = "res://p22_ed_robot.jscn";
    const std::string world_path = "res://p22_ed_world.jscn";
    const std::string snapshot_path = "res://p22_ed_snapshot.jscn";

    {
        auto* hand = Object::New<Node3D>();
        hand->SetName("Hand");
        auto* tip = Object::New<Node3D>();
        tip->SetName("Tip");
        hand->AddChild(tip);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(hand));
        ASSERT_TRUE(ResourceSaver::Save(packed, hand_path));
        Object::Delete(hand);
    }
    {
        Ref<PackedScene> hand_asset = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(hand_path, "PackedScene", ResourceFormatLoader::CacheMode::Reuse));
        ASSERT_TRUE(hand_asset.IsValid());
        auto* robot = Object::New<Node3D>();
        robot->SetName("Robot");
        Node* hand_inst = hand_asset->Instantiate();
        hand_inst->SetSceneInstance(hand_asset);
        robot->AddChild(hand_inst);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(robot));
        ASSERT_TRUE(ResourceSaver::Save(packed, robot_path));
        Object::Delete(robot);
    }
    {
        Ref<PackedScene> robot_asset = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(robot_path, "PackedScene", ResourceFormatLoader::CacheMode::Reuse));
        ASSERT_TRUE(robot_asset.IsValid());
        auto* world = Object::New<Node3D>();
        world->SetName("World");
        Node* robot_inst = robot_asset->Instantiate();
        robot_inst->SetSceneInstance(robot_asset);
        world->AddChild(robot_inst);

        auto lost_slice = MakeRef<PackedScene>();
        {
            auto* lost = Object::New<Node3D>();
            lost->SetName("LostCam");
            ASSERT_TRUE(lost_slice->Pack(lost));
            Object::Delete(lost);
        }
        UnresolvedInstanceAttachment att;
        att.parent_subpath = NodePath("MissingMount");
        att.node_name = "LostCam";
        att.node_type = "Node3D";
        att.reason = UnresolvedAttachmentReason::MissingParent;
        att.subtree = lost_slice;
        robot_inst->AddUnresolvedInstanceAttachment(att);

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(world, PackedScene::PackMode::Authoring));
        ASSERT_TRUE(ResourceSaver::Save(packed, world_path));
        Object::Delete(world);
    }

    auto read_bytes = [&](const std::string& res_path) -> std::string {
        std::ifstream in(settings.GlobalizePath(res_path), std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    };
    const std::string world_bytes_before = read_bytes(world_path);
    const std::string robot_bytes_before = read_bytes(robot_path);
    const std::string hand_bytes_before = read_bytes(hand_path);

    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;

    ASSERT_TRUE(editor->OpenSceneFromPath(world_path));
    Node* world = editor->GetEditedSceneRoot();
    ASSERT_NE(world, nullptr);
    Node* robot = world->GetNodeOrNull(NodePath("Robot"));
    ASSERT_NE(robot, nullptr);

    // Verify RTTR parameterless EditedScene::pack() remains invocable without explicit PackMode arg.
    {
        auto* edited_scene_node = Object::PointerCastTo<EditedScene>(world->GetParent());
        ASSERT_NE(edited_scene_node, nullptr);
        const Method pack_method = Type::get<EditedScene>().get_method("pack");
        ASSERT_TRUE(pack_method.is_valid());
        const Variant packed_result = pack_method.invoke(edited_scene_node);
        ASSERT_TRUE(packed_result.is_valid());
        EXPECT_TRUE(packed_result.convert<Ref<PackedScene>>().IsValid());
    }

    // Dirty the edited scene via an authored override command.
    ASSERT_TRUE(editor->GetEngineContext()->ExecuteSceneCommand(
            std::make_unique<SetNodePropertyCommand>(
                    robot->GetInstanceId(), "position", Variant(Vector3(3.0, 0.0, 0.0)))));
    ASSERT_TRUE(editor->IsSceneDirty());
    const std::size_t cmd_version_before = editor->GetEngineContext()->GetSceneCommandVersion();

    // Overwrite guards must reject overwriting the open authored scene, direct source scene, and nested source scene.
    EXPECT_FALSE(editor->ExportFlattenedSnapshot(world_path));
    EXPECT_FALSE(editor->ExportFlattenedSnapshot(robot_path));
    EXPECT_FALSE(editor->ExportFlattenedSnapshot(hand_path));
    EXPECT_EQ(read_bytes(world_path), world_bytes_before);
    EXPECT_EQ(read_bytes(robot_path), robot_bytes_before);
    EXPECT_EQ(read_bytes(hand_path), hand_bytes_before);

    // Export to an independent snapshot file succeeds and leaves editor state completely untouched.
    FlattenedExportReport report;
    ASSERT_TRUE(editor->ExportFlattenedSnapshot(snapshot_path, &report));
    EXPECT_EQ(report.flattened_instance_count, 2u);
    EXPECT_EQ(report.excluded_unresolved_attachments, 1u);
    EXPECT_TRUE(report.HasWarnings());

    EXPECT_EQ(editor->GetCurrentScenePath(), world_path);
    EXPECT_TRUE(editor->IsSceneDirty());
    EXPECT_EQ(editor->GetEngineContext()->GetSceneCommandVersion(), cmd_version_before);
    EXPECT_TRUE(robot->GetSceneInstance().IsValid());
    EXPECT_EQ(robot->GetUnresolvedInstanceAttachments().size(), 1u);

    // Overwriting an existing independent snapshot file IS allowed.
    ASSERT_TRUE(editor->ExportFlattenedSnapshot(snapshot_path));

    // Export is blocked while Play Mode is running.
    Node* edited_parent = world->GetParent();
    ASSERT_NE(edited_parent, nullptr);
    editor->RemoveChild(edited_parent);
    tree->GetRoot()->AddChild(edited_parent);
    ASSERT_TRUE(editor->StartScenePlaySession());
    EXPECT_FALSE(editor->ExportFlattenedSnapshot("res://p22_ed_during_play.jscn"));
    editor->StopScenePlaySession();
    tree->GetRoot()->RemoveChild(edited_parent);
    editor->AddChild(edited_parent);

    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
}

TEST(TestEditorInteractions, p22_flatten_single_and_sibling_instances_protect_cached_and_undo_retained_materials) {
    using namespace gobot;

    const auto tmp_dir = std::filesystem::temp_directory_path() / "gobot_p22_editor_flatten_sharing_test";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(tmp_dir.string()));
    RenderServer render_server;
    ResourceSaver saver;
    ResourceLoader loader;
    auto scene_saver = MakeRef<ResourceFormatSaverScene>();
    auto scene_loader = MakeRef<ResourceFormatLoaderScene>();
    ResourceSaver::AddResourceFormatSaver(scene_saver);
    ResourceLoader::AddResourceFormatLoader(scene_loader);
    struct SceneFormatCleanup {
        Ref<ResourceFormatSaverScene> saver;
        Ref<ResourceFormatLoaderScene> loader;
        std::filesystem::path dir;
        ~SceneFormatCleanup() {
            ResourceSaver::RemoveResourceFormatSaver(saver);
            ResourceLoader::RemoveResourceFormatLoader(loader);
            std::error_code cleanup_ec;
            std::filesystem::remove_all(dir, cleanup_ec);
        }
    } cleanup{scene_saver, scene_loader, tmp_dir};

    const std::string robot_path = "res://p22_share_robot.jscn";
    const std::string world_single_path = "res://p22_share_world_single.jscn";

    {
        auto* robot = Object::New<Node3D>();
        robot->SetName("Robot");
        auto* body = Object::New<MeshInstance3D>();
        body->SetName("BodyMesh");
        body->SetMesh(MakeRef<BoxMesh>());
        auto mat = MakeRef<PBRMaterial3D>();
        mat->SetAlbedo(Color(0.2f, 0.3f, 0.4f, 1.0f));
        body->SetMaterial(mat);
        robot->AddChild(body);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(robot));
        ASSERT_TRUE(ResourceSaver::Save(packed, robot_path));
        Object::Delete(robot);
    }
    {
        Ref<PackedScene> robot_asset = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(robot_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(robot_asset.IsValid());
        robot_asset->SetPathWithoutCache(robot_path);

        auto* world = Object::New<Node3D>();
        world->SetName("World");
        Node* robot_a = robot_asset->Instantiate();
        ASSERT_NE(robot_a, nullptr);
        robot_a->SetName("Robot_A");
        robot_a->SetSceneInstance(robot_asset);
        world->AddChild(robot_a);

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(world, PackedScene::PackMode::Authoring));
        ASSERT_TRUE(ResourceSaver::Save(packed, world_single_path));
        Object::Delete(world);
    }

    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;

    // Part A: Open existing WorldSingle containing ONLY ONE Robot instance via CacheMode::Ignore.
    ASSERT_TRUE(editor->OpenSceneFromPath(world_single_path));
    Node* world = editor->GetEditedSceneRoot();
    Node* robot_a = world->GetNodeOrNull(NodePath("Robot_A"));
    auto* body_a = Object::PointerCastTo<MeshInstance3D>(world->GetNodeOrNull(NodePath("Robot_A/BodyMesh")));
    ASSERT_NE(robot_a, nullptr);
    ASSERT_NE(body_a, nullptr);
    ASSERT_TRUE(body_a->GetMaterial().IsValid());

    // Confirm CacheMode::Ignore left the source sub-resource uncached in ResourceCache.
    EXPECT_FALSE(body_a->GetMaterial()->IsCachedInResourceCache());

    // SceneEditorPanel permission checks.
    EXPECT_TRUE(SceneEditorPanel::CanFlattenSceneInstance(robot_a, world, false));
    EXPECT_FALSE(SceneEditorPanel::CanFlattenSceneInstance(robot_a, world, true));
    EXPECT_FALSE(SceneEditorPanel::CanFlattenSceneInstance(body_a, world, false));
    EXPECT_FALSE(SceneEditorPanel::CanFlattenSceneInstance(world, world, false));

    // Flatten Robot_A in-place via command stack.
    EngineContext* context = editor->GetEngineContext();
    ASSERT_NE(context, nullptr);
    ASSERT_TRUE(context->ExecuteSceneCommand(
            std::make_unique<FlattenSceneInstanceCommand>(robot_a->GetInstanceId())));
    ASSERT_FALSE(robot_a->GetSceneInstance().IsValid());

    // Even with NO sibling instance and IsCachedInResourceCache() == false, the undo-stack snapshot
    // still holds Robot.jscn, so Inspector MUST keep the material locked as [Shared]!
    const auto after_flatten_sharing = EditorPropertyResource::InspectResourceSharing(
            body_a->GetMaterial().Get(), body_a, "material", world);
    EXPECT_TRUE(after_flatten_sharing.is_shared);
    EXPECT_TRUE(after_flatten_sharing.is_referenced_by_source_scene);

    // Make Unique clones the material, unlocks it, and editing the clone does NOT corrupt the source material.
    const Material* orig_mat_ptr = body_a->GetMaterial().Get();
    Variant body_var(body_a);
    VariantCache body_cache(body_var);
    PropertyDataModel mat_model(body_cache, body_a->GetType().get_property("material"));
    ASSERT_TRUE(EditorPropertyResource::MakeUnique(&mat_model));
    ASSERT_NE(body_a->GetMaterial().Get(), orig_mat_ptr);
    EXPECT_FALSE(EditorPropertyResource::InspectResourceSharing(
            body_a->GetMaterial().Get(), body_a, "material", world).is_shared);

    auto cloned_mat = dynamic_pointer_cast<PBRMaterial3D>(body_a->GetMaterial());
    ASSERT_TRUE(cloned_mat.IsValid());
    cloned_mat->SetAlbedo(Color(0.95f, 0.05f, 0.05f, 1.0f));

    // Undo Make Unique -> Undo Flatten: original source asset material & inherited property are 100% intact!
    ASSERT_TRUE(context->UndoSceneCommand()); // undo Make Unique
    EXPECT_EQ(body_a->GetMaterial().Get(), orig_mat_ptr);
    ASSERT_TRUE(context->UndoSceneCommand()); // undo Flatten
    EXPECT_TRUE(robot_a->GetSceneInstance().IsValid());
    auto restored_mat = dynamic_pointer_cast<PBRMaterial3D>(body_a->GetMaterial());
    ASSERT_TRUE(restored_mat.IsValid());
    EXPECT_NEAR(restored_mat->GetAlbedo().red(), 0.2f, 1e-4f);
    EXPECT_NEAR(restored_mat->GetAlbedo().green(), 0.3f, 1e-4f);
    EXPECT_NEAR(restored_mat->GetAlbedo().blue(), 0.4f, 1e-4f);

    // Redo Flatten, save flattened world, and reopen via OpenSceneFromPath (CacheMode::Ignore, clean undo stack):
    // now the local embedded material is truly exclusive and unlocked!
    ASSERT_TRUE(context->RedoSceneCommand());
    ASSERT_FALSE(robot_a->GetSceneInstance().IsValid());
    ASSERT_TRUE(editor->SaveCurrentScene());
    ASSERT_TRUE(editor->OpenSceneFromPath(world_single_path));
    auto* reopened_body = Object::PointerCastTo<MeshInstance3D>(
            editor->GetEditedSceneRoot()->GetNodeOrNull(NodePath("Robot_A/BodyMesh")));
    ASSERT_NE(reopened_body, nullptr);
    ASSERT_TRUE(reopened_body->GetMaterial().IsValid());
    EXPECT_FALSE(EditorPropertyResource::InspectResourceSharing(
            reopened_body->GetMaterial().Get(), reopened_body, "material", editor->GetEditedSceneRoot()).is_shared);

    // Part B: Add two sibling instances via AddSceneToEditedScene (CacheMode::Reuse).
    // Flatten Robot_1 -> locked by sibling & cache. Remove Robot_2 and clear undo history -> STILL locked by ResourceCache!
    ASSERT_TRUE(editor->NewEditedScene());
    ASSERT_TRUE(editor->AddSceneToEditedScene(robot_path));
    ASSERT_TRUE(editor->AddSceneToEditedScene(robot_path));
    Node* new_world = editor->GetEditedSceneRoot();
    ASSERT_EQ(new_world->GetChildCount(), 2u);
    Node* r1 = new_world->GetChild(0);
    Node* r2 = new_world->GetChild(1);
    auto* r1_body = Object::PointerCastTo<MeshInstance3D>(r1->GetNodeOrNull(NodePath("BodyMesh")));
    ASSERT_NE(r1_body, nullptr);
    ASSERT_TRUE(r1_body->GetMaterial().IsValid());
    EXPECT_TRUE(r1_body->GetMaterial()->IsCachedInResourceCache());

    ASSERT_TRUE(context->ExecuteSceneCommand(
            std::make_unique<FlattenSceneInstanceCommand>(r1->GetInstanceId())));
    EXPECT_TRUE(EditorPropertyResource::InspectResourceSharing(
            r1_body->GetMaterial().Get(), r1_body, "material", new_world).is_shared);

    ASSERT_TRUE(context->ExecuteSceneCommand(
            std::make_unique<RemoveChildNodeCommand>(new_world->GetInstanceId(), r2->GetInstanceId(), true)));
    context->MarkSceneDirtyBaseline(); // clears undo stack
    const auto cache_locked = EditorPropertyResource::InspectResourceSharing(
            r1_body->GetMaterial().Get(), r1_body, "material", new_world);
    EXPECT_TRUE(cache_locked.is_shared);
    EXPECT_TRUE(cache_locked.is_referenced_by_source_scene);

    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
}

TEST(TestEditorInteractions, p22_4_editor_export_guard_relative_path_disk_deps_and_undo_retained_sources) {
    using namespace gobot;

    const auto tmp_dir = std::filesystem::temp_directory_path() / "gobot_p22_4_editor_guard_test";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir / "sub", ec);

    struct ScopedCwdAndCleanup {
        std::filesystem::path old_cwd;
        std::filesystem::path dir;
        Ref<ResourceFormatSaverScene> saver;
        Ref<ResourceFormatLoaderScene> loader;
        ~ScopedCwdAndCleanup() {
            std::error_code restore_ec;
            std::filesystem::current_path(old_cwd, restore_ec);
            if (saver.IsValid()) {
                ResourceSaver::RemoveResourceFormatSaver(saver);
            }
            if (loader.IsValid()) {
                ResourceLoader::RemoveResourceFormatLoader(loader);
            }
            std::filesystem::remove_all(dir, restore_ec);
        }
    };

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(tmp_dir.string()));
    RenderServer render_server;
    SimulationServer simulation;
    ResourceSaver saver;
    ResourceLoader loader;
    auto scene_saver = MakeRef<ResourceFormatSaverScene>();
    auto scene_loader = MakeRef<ResourceFormatLoaderScene>();
    ResourceSaver::AddResourceFormatSaver(scene_saver);
    ResourceLoader::AddResourceFormatLoader(scene_loader);
    ScopedCwdAndCleanup guard{std::filesystem::current_path(), tmp_dir, scene_saver, scene_loader};

    const std::string tip_path = "res://p22_4_tip.jscn";
    const std::string hand_path = "res://p22_4_hand.jscn";
    const std::string new_hand_path = "res://p22_4_new_hand.jscn";
    const std::string robot_path = "res://sub/p22_4_robot.jscn";
    const std::string other_robot_path = "res://p22_4_other_robot.jscn";
    const std::string world_path = "res://p22_4_world.jscn";

    {
        auto* tip = Object::New<Node3D>();
        tip->SetName("Tip");
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(tip));
        ASSERT_TRUE(ResourceSaver::Save(packed, tip_path));
        Object::Delete(tip);
    }
    {
        auto* hand = Object::New<Node3D>();
        hand->SetName("Hand");
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(hand));
        ASSERT_TRUE(ResourceSaver::Save(packed, hand_path));
        Object::Delete(hand);
    }
    {
        Ref<PackedScene> tip_asset = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(tip_path, "PackedScene", ResourceFormatLoader::CacheMode::Reuse));
        ASSERT_TRUE(tip_asset.IsValid());
        auto* new_hand = Object::New<Node3D>();
        new_hand->SetName("NewHand");
        Node* tip_inst = tip_asset->Instantiate();
        tip_inst->SetSceneInstance(tip_asset);
        new_hand->AddChild(tip_inst);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(new_hand));
        ASSERT_TRUE(ResourceSaver::Save(packed, new_hand_path));
        Object::Delete(new_hand);
    }
    {
        Ref<PackedScene> hand_asset = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(hand_path, "PackedScene", ResourceFormatLoader::CacheMode::Reuse));
        ASSERT_TRUE(hand_asset.IsValid());
        auto* robot = Object::New<Node3D>();
        robot->SetName("Robot");
        Node* hand_inst = hand_asset->Instantiate();
        hand_inst->SetSceneInstance(hand_asset);
        robot->AddChild(hand_inst);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(robot));
        ASSERT_TRUE(ResourceSaver::Save(packed, robot_path));
        Object::Delete(robot);
    }
    {
        Ref<PackedScene> new_hand_asset = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(new_hand_path, "PackedScene", ResourceFormatLoader::CacheMode::Reuse));
        ASSERT_TRUE(new_hand_asset.IsValid());
        auto* other_robot = Object::New<Node3D>();
        other_robot->SetName("OtherRobot");
        Node* new_hand_inst = new_hand_asset->Instantiate();
        new_hand_inst->SetSceneInstance(new_hand_asset);
        other_robot->AddChild(new_hand_inst);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(other_robot));
        ASSERT_TRUE(ResourceSaver::Save(packed, other_robot_path));
        Object::Delete(other_robot);
    }
    {
        Ref<PackedScene> robot_asset = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(robot_path, "PackedScene", ResourceFormatLoader::CacheMode::Reuse));
        ASSERT_TRUE(robot_asset.IsValid());
        auto* world = Object::New<Node3D>();
        world->SetName("World");
        Node* robot_inst = robot_asset->Instantiate();
        robot_inst->SetSceneInstance(robot_asset);
        world->AddChild(robot_inst);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(world, PackedScene::PackMode::Authoring));
        ASSERT_TRUE(ResourceSaver::Save(packed, world_path));
        Object::Delete(world);
    }

    auto read_bytes = [&](const std::string& res_path) -> std::string {
        std::ifstream in(settings.GlobalizePath(res_path), std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    };
    const std::string world_bytes_before = read_bytes(world_path);
    const std::string robot_bytes_before = read_bytes(robot_path);
    const std::string other_robot_bytes_before = read_bytes(other_robot_path);
    const std::string hand_bytes_before = read_bytes(hand_path);
    const std::string new_hand_bytes_before = read_bytes(new_hand_path);
    const std::string tip_bytes_before = read_bytes(tip_path);

    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;

    ASSERT_TRUE(editor->OpenSceneFromPath(world_path));
    Node* world = editor->GetEditedSceneRoot();
    Node* robot = world->GetNodeOrNull(NodePath("Robot"));
    ASSERT_NE(world, nullptr);
    ASSERT_NE(robot, nullptr);

    // 1. Plain relative path from process CWD inside project's sub/ directory MUST resolve consistently
    //    between overwrite guard and actual write: source asset is blocked, distinct relative file succeeds in sub/.
    std::filesystem::current_path(tmp_dir / "sub");
    EXPECT_FALSE(editor->ExportFlattenedSnapshot("p22_4_robot.jscn"));
    EXPECT_EQ(read_bytes(robot_path), robot_bytes_before);

    EXPECT_TRUE(editor->ExportFlattenedSnapshot("p22_4_rel_ok.jscn"));
    EXPECT_TRUE(std::filesystem::exists(tmp_dir / "sub" / "p22_4_rel_ok.jscn"));
    EXPECT_FALSE(std::filesystem::exists(tmp_dir / "p22_4_rel_ok.jscn"));
    std::filesystem::current_path(guard.old_cwd);

    // 2. Externally update Robot.jscn on disk so it now references NewHand.jscn -> Tip.jscn.
    //    While World stays open with stale in-memory Robot, guard MUST block NewHand, transitive Tip, AND old Hand.
    {
        std::string updated_robot = robot_bytes_before;
        const std::size_t pos = updated_robot.find(hand_path);
        ASSERT_NE(pos, std::string::npos);
        updated_robot.replace(pos, hand_path.size(), new_hand_path);
        std::ofstream out(settings.GlobalizePath(robot_path), std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(out.is_open());
        out << updated_robot;
    }
    EXPECT_FALSE(editor->ExportFlattenedSnapshot(new_hand_path));
    EXPECT_FALSE(editor->ExportFlattenedSnapshot(tip_path));
    EXPECT_FALSE(editor->ExportFlattenedSnapshot(hand_path));
    EXPECT_EQ(read_bytes(new_hand_path), new_hand_bytes_before);
    EXPECT_EQ(read_bytes(tip_path), tip_bytes_before);
    EXPECT_EQ(read_bytes(hand_path), hand_bytes_before);

    // Restore original Robot.jscn bytes.
    {
        std::ofstream out(settings.GlobalizePath(robot_path), std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(out.is_open());
        out << robot_bytes_before;
    }

    // 2b. Externally update the currently open World.jscn file on disk so it now references
    //     OtherRobot.jscn -> NewHand.jscn -> Tip.jscn. Even though in-memory World still points to
    //     Robot.jscn, the guard MUST protect the open scene's latest on-disk recursive dependencies too.
    {
        std::string updated_world = world_bytes_before;
        const std::size_t pos = updated_world.find(robot_path);
        ASSERT_NE(pos, std::string::npos);
        updated_world.replace(pos, robot_path.size(), other_robot_path);
        std::ofstream out(settings.GlobalizePath(world_path), std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(out.is_open());
        out << updated_world;
    }
    {
        Ref<PackedScene> fresh_world = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(world_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(fresh_world.IsValid());
        Node* fresh_root = fresh_world->Instantiate();
        ASSERT_NE(fresh_root, nullptr);
        ASSERT_NE(fresh_root->GetNodeOrNull(NodePath("Robot/NewHand/Tip")), nullptr);
        Object::Delete(fresh_root);
    }
    EXPECT_FALSE(editor->ExportFlattenedSnapshot(other_robot_path));
    EXPECT_FALSE(editor->ExportFlattenedSnapshot(new_hand_path));
    EXPECT_FALSE(editor->ExportFlattenedSnapshot(tip_path));
    EXPECT_FALSE(editor->ExportFlattenedSnapshot(robot_path));
    EXPECT_EQ(read_bytes(other_robot_path), other_robot_bytes_before);
    EXPECT_EQ(read_bytes(new_hand_path), new_hand_bytes_before);
    EXPECT_EQ(read_bytes(tip_path), tip_bytes_before);
    EXPECT_EQ(read_bytes(robot_path), robot_bytes_before);

    // Restore original World.jscn bytes.
    {
        std::ofstream out(settings.GlobalizePath(world_path), std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(out.is_open());
        out << world_bytes_before;
    }

    // 3. Verify Undo-stack protection and on-disk open-scene protection independently:
    // 3a. Flatten Robot and save World so ONLY the undo stack still retains Robot.jscn -> Hand.jscn.
    EngineContext* context = editor->GetEngineContext();
    ASSERT_NE(context, nullptr);
    ASSERT_TRUE(context->ExecuteSceneCommand(
            std::make_unique<FlattenSceneInstanceCommand>(robot->GetInstanceId())));
    ASSERT_FALSE(robot->GetSceneInstance().IsValid());
    ASSERT_TRUE(editor->SaveCurrentScene());

    EXPECT_FALSE(editor->ExportFlattenedSnapshot(robot_path));
    EXPECT_FALSE(editor->ExportFlattenedSnapshot(hand_path));
    EXPECT_EQ(read_bytes(robot_path), robot_bytes_before);
    EXPECT_EQ(read_bytes(hand_path), hand_bytes_before);

    // Also verify uppercase .JSCN export produces a valid reloadable SCENE file.
    const std::string upper_snapshot_path = "res://p22_4_UPPER_SNAPSHOT.JSCN";
    ASSERT_TRUE(editor->ExportFlattenedSnapshot(upper_snapshot_path));
    {
        Ref<PackedScene> reloaded_upper = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(upper_snapshot_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(reloaded_upper.IsValid());
        Node* upper_root = reloaded_upper->Instantiate();
        ASSERT_NE(upper_root, nullptr);
        EXPECT_NE(upper_root->GetNodeOrNull(NodePath("Robot/Hand")), nullptr);
        Object::Delete(upper_root);
    }

    // 3b. Restore Robot via Undo & save World so disk World.jscn references Robot.jscn again, then
    //     Redo Flatten and clear undo history WITHOUT saving World. Now ONLY disk World.jscn
    //     references Robot.jscn -> Hand.jscn; overwrite guard MUST still block both!
    ASSERT_TRUE(context->UndoSceneCommand());
    ASSERT_TRUE(robot->GetSceneInstance().IsValid());
    ASSERT_TRUE(editor->SaveCurrentScene());
    ASSERT_TRUE(context->RedoSceneCommand());
    ASSERT_FALSE(robot->GetSceneInstance().IsValid());
    context->MarkSceneDirtyBaseline();

    EXPECT_FALSE(editor->ExportFlattenedSnapshot(robot_path));
    EXPECT_FALSE(editor->ExportFlattenedSnapshot(hand_path));
    EXPECT_EQ(read_bytes(robot_path), robot_bytes_before);
    EXPECT_EQ(read_bytes(hand_path), hand_bytes_before);

    // 3c. Once World is saved without the Robot reference AND undo history is empty, overwriting
    //     robot_path is no longer blocked.
    ASSERT_TRUE(editor->SaveCurrentScene());
    EXPECT_TRUE(editor->ExportFlattenedSnapshot(robot_path));

    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
}

TEST(TestEditorInteractions,
     p22_6_editor_export_guard_protects_symlink_aliased_scene_deps_in_both_orders) {
    using namespace gobot;

    const std::filesystem::path project_dir =
            std::filesystem::temp_directory_path() / "gobot_p22_6_editor_symlink_alias_guard";
    std::error_code ec;
    std::filesystem::remove_all(project_dir, ec);
    std::filesystem::create_directories(project_dir / "A", ec);
    std::filesystem::create_directories(project_dir / "B", ec);
    ASSERT_FALSE(ec);

    struct ScopedCleanup {
        std::filesystem::path dir;
        Ref<ResourceFormatSaverScene> saver;
        Ref<ResourceFormatLoaderScene> loader;
        ~ScopedCleanup() {
            if (saver.IsValid()) {
                ResourceSaver::RemoveResourceFormatSaver(saver);
            }
            if (loader.IsValid()) {
                ResourceLoader::RemoveResourceFormatLoader(loader);
            }
            std::error_code cleanup_ec;
            std::filesystem::remove_all(dir, cleanup_ec);
        }
    };

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(project_dir.string()));
    RenderServer render_server;
    SimulationServer simulation;
    ResourceSaver saver;
    ResourceLoader loader;
    auto scene_saver = MakeRef<ResourceFormatSaverScene>();
    auto scene_loader = MakeRef<ResourceFormatLoaderScene>();
    ResourceSaver::AddResourceFormatSaver(scene_saver);
    ResourceLoader::AddResourceFormatLoader(scene_loader);
    ScopedCleanup cleanup_guard{project_dir, scene_saver, scene_loader};

    auto read_bytes = [&](const std::string& res_path) -> std::string {
        std::ifstream in(settings.GlobalizePath(res_path), std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    };

    const std::string hand_a_path = "res://A/Hand.jscn";
    const std::string hand_b_path = "res://B/Hand.jscn";
    const std::string shared_path = "res://shared.jscn";
    const std::string robot_a_path = "res://A/Robot.jscn";
    const std::string robot_b_path = "res://B/Robot.jscn";
    const std::string world_path = "res://World.jscn";

    auto save_hand = [](const std::string& path, const std::string& tip_name) {
        auto* hand = Object::New<Node3D>();
        hand->SetName("Hand");
        auto* tip = Object::New<Node3D>();
        tip->SetName(tip_name);
        hand->AddChild(tip);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(hand));
        ASSERT_TRUE(ResourceSaver::Save(packed, path));
        Object::Delete(hand);
    };

    save_hand(hand_a_path, "TipA");
    save_hand(hand_b_path, "TipB");

    // shared.jscn references relative "Hand.jscn", resolved relative to A/Robot.jscn and B/Robot.jscn.
    {
        Ref<PackedScene> hand_a = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(hand_a_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(hand_a.IsValid());
        hand_a->SetPathWithoutCache(hand_a_path);
        auto* robot = Object::New<Node3D>();
        robot->SetName("Robot");
        Node* hand_inst = hand_a->Instantiate();
        ASSERT_NE(hand_inst, nullptr);
        hand_inst->SetSceneInstance(hand_a);
        robot->AddChild(hand_inst);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(robot));
        ASSERT_TRUE(ResourceSaver::Save(packed, shared_path));
        Object::Delete(robot);

        std::ifstream in(settings.GlobalizePath(shared_path));
        ASSERT_TRUE(in.is_open());
        Json doc = Json::parse(in);
        ASSERT_TRUE(doc.contains("__EXT_RESOURCES__") && doc["__EXT_RESOURCES__"].is_array());
        ASSERT_EQ(doc["__EXT_RESOURCES__"].size(), 1u);
        doc["__EXT_RESOURCES__"][0]["__PATH__"] = "Hand.jscn";
        std::ofstream out(settings.GlobalizePath(shared_path), std::ios::trunc);
        ASSERT_TRUE(out.is_open());
        out << doc.dump(2);
    }

    std::filesystem::create_symlink("../shared.jscn", project_dir / "A" / "Robot.jscn", ec);
    if (ec) {
        GTEST_SKIP() << "Filesystem does not support symlinks: " << ec.message();
    }
    std::filesystem::create_symlink("../shared.jscn", project_dir / "B" / "Robot.jscn", ec);
    ASSERT_FALSE(ec);

    // Save an initial empty World.jscn and open it in Editor.
    {
        auto* world = Object::New<Node3D>();
        world->SetName("World");
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(world));
        ASSERT_TRUE(ResourceSaver::Save(packed, world_path));
        Object::Delete(world);
    }

    const std::string hand_a_bytes_before = read_bytes(hand_a_path);
    const std::string hand_b_bytes_before = read_bytes(hand_b_path);
    const std::string shared_bytes_before = read_bytes(shared_path);

    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    ASSERT_TRUE(editor->OpenSceneFromPath(world_path));

    auto write_world_referencing = [&](const std::string& first_robot_path,
                                       const std::string& second_robot_path) {
        Ref<PackedScene> first = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(first_robot_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        Ref<PackedScene> second = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(second_robot_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(first.IsValid());
        ASSERT_TRUE(second.IsValid());
        first->SetPathWithoutCache(first_robot_path);
        second->SetPathWithoutCache(second_robot_path);

        auto* world = Object::New<Node3D>();
        world->SetName("World");
        Node* r1 = first->Instantiate();
        Node* r2 = second->Instantiate();
        ASSERT_NE(r1, nullptr);
        ASSERT_NE(r2, nullptr);
        r1->SetName("Robot1");
        r2->SetName("Robot2");
        r1->SetSceneInstance(first);
        r2->SetSceneInstance(second);
        world->AddChild(r1);
        world->AddChild(r2);

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(world));
        ASSERT_TRUE(ResourceSaver::Save(packed, world_path));
        Object::Delete(world);
    };

    // Test both A -> B and B -> A external updates to the open World.jscn on disk.
    for (const auto& [first_robot, second_robot] :
         std::vector<std::pair<std::string, std::string>>{
                 {robot_a_path, robot_b_path},
                 {robot_b_path, robot_a_path}}) {
        write_world_referencing(first_robot, second_robot);

        // Sanity-check that CacheMode::Ignore loads both A/Hand/TipA and B/Hand/TipB.
        Ref<PackedScene> fresh_world = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(world_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(fresh_world.IsValid());
        Node* fresh_root = fresh_world->Instantiate();
        ASSERT_NE(fresh_root, nullptr);
        const bool first_is_a = (first_robot == robot_a_path);
        EXPECT_NE(fresh_root->GetNodeOrNull(NodePath(first_is_a ? "Robot1/Hand/TipA" : "Robot1/Hand/TipB")),
                  nullptr);
        EXPECT_NE(fresh_root->GetNodeOrNull(NodePath(first_is_a ? "Robot2/Hand/TipB" : "Robot2/Hand/TipA")),
                  nullptr);
        Object::Delete(fresh_root);

        EXPECT_FALSE(editor->ExportFlattenedSnapshot(hand_a_path));
        EXPECT_FALSE(editor->ExportFlattenedSnapshot(hand_b_path));
        EXPECT_FALSE(editor->ExportFlattenedSnapshot(shared_path));
        EXPECT_FALSE(editor->ExportFlattenedSnapshot(robot_a_path));
        EXPECT_FALSE(editor->ExportFlattenedSnapshot(robot_b_path));
        EXPECT_EQ(read_bytes(hand_a_path), hand_a_bytes_before);
        EXPECT_EQ(read_bytes(hand_b_path), hand_b_bytes_before);
        EXPECT_EQ(read_bytes(shared_path), shared_bytes_before);
    }

    // Independent snapshot export path remains allowed.
    EXPECT_TRUE(editor->ExportFlattenedSnapshot("res://p22_6_snapshot.jscn"));

    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
}

TEST(TestEditorInteractions,
     p22_7_editor_export_guard_protects_nested_dotdot_symlink_aliases_and_fails_closed_on_incomplete_scan) {
    using namespace gobot;

    const auto tmp_dir = std::filesystem::temp_directory_path() / "gobot_p22_7_nested_alias_editor_test";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir / "shared", ec);
    std::filesystem::create_directories(tmp_dir / "X" / "Y", ec);
    std::filesystem::create_directories(tmp_dir / "Next", ec);
    std::filesystem::create_directories(tmp_dir / "loop_dir", ec);
    ASSERT_FALSE(ec);

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(tmp_dir.string()));
    RenderServer render_server;
    SimulationServer simulation;
    ResourceSaver saver;
    ResourceLoader loader;
    auto scene_saver = MakeRef<ResourceFormatSaverScene>();
    auto scene_loader = MakeRef<ResourceFormatLoaderScene>();
    ResourceSaver::AddResourceFormatSaver(scene_saver);
    ResourceLoader::AddResourceFormatLoader(scene_loader);
    struct SceneCleanup {
        Ref<ResourceFormatSaverScene> saver;
        Ref<ResourceFormatLoaderScene> loader;
        std::filesystem::path dir;
        ~SceneCleanup() {
            ResourceSaver::RemoveResourceFormatSaver(saver);
            ResourceLoader::RemoveResourceFormatLoader(loader);
            std::error_code cleanup_ec;
            std::filesystem::remove_all(dir, cleanup_ec);
        }
    } cleanup{scene_saver, scene_loader, tmp_dir};

    std::filesystem::create_directory_symlink("../../shared", tmp_dir / "X" / "Y" / "link", ec);
    if (ec) {
        GTEST_SKIP() << "Filesystem does not support directory symlinks: " << ec.message();
    }
    std::filesystem::create_directory_symlink("../shared", tmp_dir / "X" / "Next", ec);
    ASSERT_FALSE(ec);

    auto write_scene_json = [&](const std::string& res_path,
                                const std::string& root_name,
                                const std::string& child_name,
                                const std::vector<std::string>& ext_paths) {
        Json ext_resources = Json::array();
        Json nodes = Json::array({
                {{"type", "Node3D"}, {"name", root_name}, {"parent", -1}}
        });
        if (!child_name.empty()) {
            nodes.push_back({{"type", "Node3D"}, {"name", child_name}, {"parent", 0}});
        }
        for (std::size_t i = 0; i < ext_paths.size(); ++i) {
            const std::string id = std::to_string(i + 1);
            ext_resources.push_back({
                    {"__ID__", id},
                    {"__TYPE__", "PackedScene"},
                    {"__PATH__", ext_paths[i]}
            });
            nodes.push_back({
                    {"type", "Node3D"},
                    {"name", i == 0 ? "Hand" : ("Hand" + std::to_string(i + 1))},
                    {"parent", 0},
                    {"instance", "ExtResource(" + id + ")"}
            });
        }
        Json doc = {
                {"__VERSION__", gobot::kSceneDocumentCurrentVersion},
                {"__META_TYPE__", "SCENE"},
                {"__TYPE__", "PackedScene"},
                {"__EXT_RESOURCES__", ext_resources},
                {"__SUB_RESOURCES__", Json::array()},
                {"__NODES__", nodes}
        };
        std::ofstream out(settings.GlobalizePath(res_path), std::ios::trunc);
        ASSERT_TRUE(out.is_open());
        out << doc.dump(2);
    };

    auto read_bytes = [&](const std::string& res_path) -> std::string {
        std::ifstream in(settings.GlobalizePath(res_path), std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    };

    const std::string world_path = "res://World.jscn";
    const std::string shared_robot_path = "res://shared/Robot.jscn";
    const std::string next_robot_path = "res://Next/Robot.jscn";
    const std::string snapshot_ok_path = "res://p22_7_snapshot_ok.jscn";
    const std::string snapshot_blocked_path = "res://p22_7_snapshot_blocked.jscn";

    write_scene_json(next_robot_path, "Hand", "Tip", {});
    write_scene_json(shared_robot_path, "Robot", "", {"../../Next/Robot.jscn"});
    write_scene_json(world_path, "World", "", {});

    const std::string next_bytes_before = read_bytes(next_robot_path);
    const std::string shared_bytes_before = read_bytes(shared_robot_path);

    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    ASSERT_TRUE(editor->OpenSceneFromPath(world_path));

    // 1. Externally update open World.jscn to reference X/Y/link/Robot.jscn -> X/Next/Robot.jscn -> Next/Robot.jscn.
    write_scene_json(world_path, "World", "", {"X/Y/link/Robot.jscn"});
    {
        Ref<PackedScene> fresh = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(world_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(fresh.IsValid());
        Node* fresh_root = fresh->Instantiate();
        ASSERT_NE(fresh_root, nullptr);
        EXPECT_NE(fresh_root->GetNodeOrNull(NodePath("Hand/Hand/Hand/Tip")), nullptr);
        Object::Delete(fresh_root);
    }

    EXPECT_FALSE(editor->ExportFlattenedSnapshot(next_robot_path));
    EXPECT_FALSE(editor->ExportFlattenedSnapshot(shared_robot_path));
    EXPECT_EQ(read_bytes(next_robot_path), next_bytes_before);
    EXPECT_EQ(read_bytes(shared_robot_path), shared_bytes_before);
    EXPECT_TRUE(editor->ExportFlattenedSnapshot(snapshot_ok_path));

    // 2. Externally update open World.jscn to reference a directory symlink loop (loop_dir/sub -> .).
    //    Because dependency scanning cannot complete, Editor MUST fail closed and refuse exporting
    //    even to an unrelated snapshot path.
    std::filesystem::create_directory_symlink(".", tmp_dir / "loop_dir" / "sub", ec);
    ASSERT_FALSE(ec);
    const std::string loop_scene = "res://loop_dir/Loop.jscn";
    write_scene_json(loop_scene, "Loop", "", {"sub/Loop.jscn"});
    write_scene_json(world_path, "World", "", {"loop_dir/Loop.jscn"});

    EXPECT_FALSE(editor->ExportFlattenedSnapshot(snapshot_blocked_path));
    EXPECT_FALSE(std::filesystem::exists(settings.GlobalizePath(snapshot_blocked_path)));

    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
}

TEST(TestEditorInteractions,
     p22_8_editor_export_fails_closed_on_missing_cyclic_or_malformed_disk_dependencies) {
    using namespace gobot;

    const auto tmp_dir =
            std::filesystem::temp_directory_path() / "gobot_p22_8_editor_dep_validation_test";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir / "sub", ec);
    ASSERT_FALSE(ec);

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(tmp_dir.string()));
    RenderServer render_server;
    SimulationServer simulation;
    ResourceSaver saver;
    ResourceLoader loader;
    auto scene_saver = MakeRef<ResourceFormatSaverScene>();
    auto scene_loader = MakeRef<ResourceFormatLoaderScene>();
    ResourceSaver::AddResourceFormatSaver(scene_saver);
    ResourceLoader::AddResourceFormatLoader(scene_loader);
    struct SceneFormatCleanup {
        Ref<ResourceFormatSaverScene> saver;
        Ref<ResourceFormatLoaderScene> loader;
        std::filesystem::path dir;
        ~SceneFormatCleanup() {
            ResourceSaver::RemoveResourceFormatSaver(saver);
            ResourceLoader::RemoveResourceFormatLoader(loader);
            std::error_code cleanup_ec;
            std::filesystem::remove_all(dir, cleanup_ec);
        }
    } cleanup{scene_saver, scene_loader, tmp_dir};

    auto read_bytes = [&](const std::string& res_path) -> std::string {
        std::ifstream in(settings.GlobalizePath(res_path), std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    };
    auto write_text = [&](const std::string& res_path, const std::string& content) {
        std::ofstream out(settings.GlobalizePath(res_path), std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(out.is_open());
        out << content;
        ASSERT_TRUE(out.good());
    };

    const std::string hand_path = "res://Hand.jscn";
    const std::string robot_path = "res://sub/Robot.jscn";
    const std::string world_path = "res://World.jscn";
    const std::string snapshot_path = "res://Snapshot.jscn";

    {
        auto* hand = Object::New<Node3D>();
        hand->SetName("Hand");
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(hand));
        ASSERT_TRUE(ResourceSaver::Save(packed, hand_path));
        Object::Delete(hand);
    }
    {
        Ref<PackedScene> hand_asset = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(hand_path, "PackedScene", ResourceFormatLoader::CacheMode::Reuse));
        ASSERT_TRUE(hand_asset.IsValid());
        auto* robot = Object::New<Node3D>();
        robot->SetName("Robot");
        Node* hand_inst = hand_asset->Instantiate();
        hand_inst->SetSceneInstance(hand_asset);
        robot->AddChild(hand_inst);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(robot));
        ASSERT_TRUE(ResourceSaver::Save(packed, robot_path));
        Object::Delete(robot);
    }
    {
        Ref<PackedScene> robot_asset = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(robot_path, "PackedScene", ResourceFormatLoader::CacheMode::Reuse));
        ASSERT_TRUE(robot_asset.IsValid());
        auto* world = Object::New<Node3D>();
        world->SetName("World");
        Node* robot_inst = robot_asset->Instantiate();
        robot_inst->SetSceneInstance(robot_asset);
        world->AddChild(robot_inst);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(world));
        ASSERT_TRUE(ResourceSaver::Save(packed, world_path));
        Object::Delete(world);
    }

    const std::string hand_bytes_before = read_bytes(hand_path);
    const std::string robot_bytes_before = read_bytes(robot_path);

    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;

    ASSERT_TRUE(editor->OpenSceneFromPath(world_path));

    // Baseline: healthy dependency graph exports cleanly to independent snapshot.
    ASSERT_TRUE(editor->ExportFlattenedSnapshot(snapshot_path));
    const std::string snapshot_bytes_before = read_bytes(snapshot_path);

    // 1. Missing Hand.jscn on disk -> Editor export must fail closed and leave snapshot untouched.
    std::filesystem::rename(settings.GlobalizePath(hand_path), tmp_dir / "Hand_moved.jscn", ec);
    ASSERT_FALSE(ec);
    EXPECT_FALSE(editor->ExportFlattenedSnapshot(snapshot_path));
    EXPECT_EQ(read_bytes(snapshot_path), snapshot_bytes_before);

    // 2. Normal dependency cycle Robot -> Hand -> Robot -> Editor export must fail closed.
    {
        std::string cyclic_hand = robot_bytes_before;
        const std::size_t pos = cyclic_hand.find(hand_path);
        ASSERT_NE(pos, std::string::npos);
        cyclic_hand.replace(pos, hand_path.size(), robot_path);
        write_text(hand_path, cyclic_hand);
    }
    EXPECT_FALSE(editor->ExportFlattenedSnapshot(snapshot_path));
    EXPECT_EQ(read_bytes(snapshot_path), snapshot_bytes_before);

    // 3. Malformed __EXT_RESOURCES__: [null] -> Editor export must fail closed.
    {
        std::string malformed = hand_bytes_before;
        const std::size_t bracket = malformed.find('[', malformed.find("__EXT_RESOURCES__"));
        ASSERT_NE(bracket, std::string::npos);
        malformed.insert(bracket + 1, "null");
        write_text(hand_path, malformed);
    }
    EXPECT_FALSE(editor->ExportFlattenedSnapshot(snapshot_path));
    EXPECT_EQ(read_bytes(snapshot_path), snapshot_bytes_before);

    // 4. Restoring healthy Hand.jscn allows exporting again.
    write_text(hand_path, hand_bytes_before);
    EXPECT_TRUE(editor->ExportFlattenedSnapshot(snapshot_path));

    // 5. P2.2-9: Missing direct dependency (Robot.jscn moved away) or unresolved instance ExtResource ID
    //    inside Robot.jscn MUST also fail closed and leave snapshot untouched.
    const std::string snapshot_after_restore = read_bytes(snapshot_path);
    std::filesystem::rename(settings.GlobalizePath(robot_path), tmp_dir / "Robot_moved.jscn", ec);
    ASSERT_FALSE(ec);
    EXPECT_FALSE(editor->ExportFlattenedSnapshot(snapshot_path));
    EXPECT_EQ(read_bytes(snapshot_path), snapshot_after_restore);

    std::filesystem::rename(tmp_dir / "Robot_moved.jscn", settings.GlobalizePath(robot_path), ec);
    ASSERT_FALSE(ec);
    {
        Json mismatched_robot = Json::parse(robot_bytes_before);
        ASSERT_TRUE(mismatched_robot["__EXT_RESOURCES__"].is_array());
        ASSERT_FALSE(mismatched_robot["__EXT_RESOURCES__"].empty());
        mismatched_robot["__EXT_RESOURCES__"][0]["__ID__"] =
                "changed_" + mismatched_robot["__EXT_RESOURCES__"][0]["__ID__"].get<std::string>();
        write_text(robot_path, mismatched_robot.dump(2));
    }
    EXPECT_FALSE(editor->ExportFlattenedSnapshot(snapshot_path));
    EXPECT_EQ(read_bytes(snapshot_path), snapshot_after_restore);

    write_text(robot_path, robot_bytes_before);
    EXPECT_TRUE(editor->ExportFlattenedSnapshot(snapshot_path));

    // 6. P2.2-10: Out-of-range parent index or incompatible resource reference type inside Robot.jscn
    //    MUST also fail closed during ExportFlattenedSnapshot and preserve the existing snapshot.
    const std::string snapshot_after_p22_9 = read_bytes(snapshot_path);
    {
        Json bad_parent_robot = Json::parse(robot_bytes_before);
        bad_parent_robot["__NODES__"][1]["parent"] = 999;
        write_text(robot_path, bad_parent_robot.dump(2));
    }
    EXPECT_FALSE(editor->ExportFlattenedSnapshot(snapshot_path));
    EXPECT_EQ(read_bytes(snapshot_path), snapshot_after_p22_9);

    {
        Json bad_ref_type_robot = Json::parse(robot_bytes_before);
        bad_ref_type_robot["__NODES__"].push_back({
                {"type", "MeshInstance3D"},
                {"name", "BadMatMesh"},
                {"parent", 0},
                {"properties", {{"material", bad_ref_type_robot["__NODES__"][1]["instance"]}}}
        });
        write_text(robot_path, bad_ref_type_robot.dump(2));
    }
    EXPECT_FALSE(editor->ExportFlattenedSnapshot(snapshot_path));
    EXPECT_EQ(read_bytes(snapshot_path), snapshot_after_p22_9);

    write_text(robot_path, robot_bytes_before);
    EXPECT_TRUE(editor->ExportFlattenedSnapshot(snapshot_path));

    // 7. P2.2-11: Read-only properties on nodes/sub-resources and embedded SubResource PackedScene
    //    instances inside Robot.jscn MUST fail closed and preserve the existing snapshot.
    const std::string snapshot_after_p22_10 = read_bytes(snapshot_path);
    {
        Json ro_node_robot = Json::parse(robot_bytes_before);
        ro_node_robot["__NODES__"][0]["properties"]["child_count"] = 0;
        write_text(robot_path, ro_node_robot.dump(2));
    }
    EXPECT_FALSE(editor->ExportFlattenedSnapshot(snapshot_path));
    EXPECT_EQ(read_bytes(snapshot_path), snapshot_after_p22_10);

    {
        Json ro_sub_robot = Json::parse(robot_bytes_before);
        ro_sub_robot["__SUB_RESOURCES__"] = Json::array({
                {{"__TYPE__", "BoxMesh"}, {"__ID__", "box_ro"}, {"use_count", 1}}
        });
        write_text(robot_path, ro_sub_robot.dump(2));
    }
    EXPECT_FALSE(editor->ExportFlattenedSnapshot(snapshot_path));
    EXPECT_EQ(read_bytes(snapshot_path), snapshot_after_p22_10);

    {
        Json empty_sub_scene_robot = Json::parse(robot_bytes_before);
        empty_sub_scene_robot["__SUB_RESOURCES__"] = Json::array({
                {{"__TYPE__", "PackedScene"}, {"__ID__", "empty"}}
        });
        empty_sub_scene_robot["__NODES__"][1]["instance"] = "SubResource(empty)";
        write_text(robot_path, empty_sub_scene_robot.dump(2));
    }
    EXPECT_FALSE(editor->ExportFlattenedSnapshot(snapshot_path));
    EXPECT_EQ(read_bytes(snapshot_path), snapshot_after_p22_10);

    write_text(robot_path, robot_bytes_before);
    EXPECT_TRUE(editor->ExportFlattenedSnapshot(snapshot_path));
    {
        Ref<PackedScene> reloaded_snapshot = dynamic_pointer_cast<PackedScene>(ResourceLoader::Load(
                snapshot_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(reloaded_snapshot.IsValid());
        Node* instantiated_snapshot = reloaded_snapshot->Instantiate();
        ASSERT_NE(instantiated_snapshot, nullptr);
        EXPECT_NE(instantiated_snapshot->GetNodeOrNull(NodePath("Robot/Hand")), nullptr);
        Object::Delete(instantiated_snapshot);
    }

    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
}

TEST(TestEditorInteractions, scene_tree_badges_and_narrow_row_layout_avoid_overlap) {
    using namespace gobot;

    // 1. Badge policy: restrained Godot/Unity style — no "Instance" / "Nested Instance" / "Inherited"
    //    text pills next to node names; compact right-aligned Override (pencil + count), Warning (alert
    //    icon), and Local (+) indicators with detailed hover summaries.
    {
        SceneTreeNodeDisplayInfo inherited_plain;
        inherited_plain.is_inherited = true;
        inherited_plain.is_inside_instance = true;
        inherited_plain.source_scene_path = "res://g1.jscn";
        EXPECT_TRUE(SceneEditorPanel::BuildNodeBadges(inherited_plain, false).empty());

        SceneTreeNodeDisplayInfo inherited_overridden = inherited_plain;
        inherited_overridden.direct_override_count = 2;
        inherited_overridden.direct_rejected_override_count = 1;
        inherited_overridden.override_summaries = {"drive_stiffness", "drive_damping"};
        inherited_overridden.warning_summaries = {"lower_limit (rejected)"};
        const auto overridden_badges = SceneEditorPanel::BuildNodeBadges(inherited_overridden, false);
        ASSERT_EQ(overridden_badges.size(), 2u);
        EXPECT_EQ(overridden_badges[0].kind, SceneTreeBadgeKind::Override);
        EXPECT_FALSE(overridden_badges[0].icon.empty());
        EXPECT_EQ(overridden_badges[0].text, "2");
        EXPECT_EQ(overridden_badges[0].tooltip_lines.size(), 2u);
        EXPECT_EQ(overridden_badges[1].kind, SceneTreeBadgeKind::Warning);
        EXPECT_FALSE(overridden_badges[1].icon.empty());
        EXPECT_TRUE(overridden_badges[1].text.empty());  // Single warning renders as clean icon only.
        EXPECT_FALSE(overridden_badges[1].tooltip_title.empty());
        EXPECT_EQ(overridden_badges[1].tooltip_lines.size(), 1u);

        // Inherited nested instance without overrides/warnings uses right-side open-scene icon only.
        SceneTreeNodeDisplayInfo inherited_nested = inherited_plain;
        inherited_nested.is_instance_root = true;
        inherited_nested.source_scene_path = "res://hand.jscn";
        EXPECT_TRUE(SceneEditorPanel::BuildNodeBadges(inherited_nested, false).empty());

        // Plain outermost instance root without overrides/warnings also emits 0 text badges.
        SceneTreeNodeDisplayInfo plain_outermost_root;
        plain_outermost_root.is_instance_root = true;
        plain_outermost_root.is_outermost_instance_root = true;
        plain_outermost_root.source_scene_path = "res://g1.jscn";
        EXPECT_TRUE(SceneEditorPanel::BuildNodeBadges(plain_outermost_root, false).empty());

        // Outermost instance root with overrides and multiple warnings emits Override + Warning only.
        SceneTreeNodeDisplayInfo outermost_root = plain_outermost_root;
        outermost_root.subtree_override_count = 7;
        outermost_root.override_summaries = {"position", "rotation"};
        outermost_root.unresolved_override_count = 1;
        outermost_root.rejected_override_count = 1;
        outermost_root.warning_summaries = {"Missing.pos (unresolved)", "Joint.damping (rejected)"};
        const auto root_badges = SceneEditorPanel::BuildNodeBadges(outermost_root, false);
        ASSERT_EQ(root_badges.size(), 2u);
        EXPECT_EQ(root_badges[0].kind, SceneTreeBadgeKind::Override);
        EXPECT_FALSE(root_badges[0].icon.empty());
        EXPECT_EQ(root_badges[0].text, "7");
        ASSERT_EQ(root_badges[0].tooltip_lines.size(), 3u);
        EXPECT_EQ(root_badges[0].tooltip_lines.back(), "... and 5 more");
        EXPECT_EQ(root_badges[1].kind, SceneTreeBadgeKind::Warning);
        EXPECT_FALSE(root_badges[1].icon.empty());
        EXPECT_EQ(root_badges[1].text, "2");
        EXPECT_EQ(root_badges[1].tooltip_lines.size(), 2u);
        EXPECT_TRUE(SceneEditorPanel::BuildNodeBadges(outermost_root, true).empty());

        // Local child inside instance gets a subtle icon-only '+' indicator.
        SceneTreeNodeDisplayInfo local_child;
        local_child.is_local_child = true;
        local_child.is_inside_instance = true;
        local_child.enclosing_instance_name = "g1";
        const auto local_badges = SceneEditorPanel::BuildNodeBadges(local_child, false);
        ASSERT_EQ(local_badges.size(), 1u);
        EXPECT_EQ(local_badges[0].kind, SceneTreeBadgeKind::Local);
        EXPECT_FALSE(local_badges[0].icon.empty());
        EXPECT_TRUE(local_badges[0].text.empty());
    }

    // 2. Pure row layout math: right-aligned status indicators + fixed right buttons,
    //    ellipsis truncation, badge priority, zero overlap.
    {
        SceneTreeRowLayoutInput narrow_long;
        narrow_long.name_start_x = 120.0f;
        narrow_long.row_end_x = 260.0f;
        narrow_long.full_name_width = 180.0f;
        narrow_long.min_name_width = 40.0f;
        narrow_long.item_spacing_x = 8.0f;
        narrow_long.badge_spacing_x = 4.0f;
        narrow_long.button_width = 22.0f;
        narrow_long.button_spacing_x = 4.0f;
        narrow_long.has_visibility_button = true;

        const SceneTreeRowLayout layout = SceneEditorPanel::ComputeNodeRowLayout(narrow_long);
        EXPECT_FLOAT_EQ(layout.visibility_button_x, 238.0f);
        EXPECT_FLOAT_EQ(layout.actions_left_x, 238.0f);
        EXPECT_FLOAT_EQ(layout.content_max_x, 230.0f);
        EXPECT_FLOAT_EQ(layout.name_max_x, 230.0f);
        EXPECT_TRUE(layout.name_truncated);
        EXPECT_FLOAT_EQ(layout.name_width, 110.0f);
        EXPECT_LE(layout.content_end_x, layout.name_max_x);
        EXPECT_LT(layout.content_end_x, layout.actions_left_x);

        // Wide row places status indicators flush right before actions, never glued to short node name.
        SceneTreeRowLayoutInput wide_with_badges = narrow_long;
        wide_with_badges.name_start_x = 60.0f;
        wide_with_badges.row_end_x = 340.0f;
        wide_with_badges.full_name_width = 24.0f;
        wide_with_badges.has_open_instance_button = true;
        wide_with_badges.badge_kinds = {SceneTreeBadgeKind::Override, SceneTreeBadgeKind::Warning};
        wide_with_badges.badge_widths = {34.0f, 18.0f};
        // vis=318, open=292, actions_left=292, content_max=284.
        // badges cluster = 34 + 4 + 18 = 56 => badges_left = 228, xs = [228, 266], name_max = 220.
        const SceneTreeRowLayout wide_layout = SceneEditorPanel::ComputeNodeRowLayout(wide_with_badges);
        ASSERT_EQ(wide_layout.visible_badge_indices.size(), 2u);
        ASSERT_EQ(wide_layout.visible_badge_xs.size(), 2u);
        EXPECT_FLOAT_EQ(wide_layout.badges_left_x, 228.0f);
        EXPECT_FLOAT_EQ(wide_layout.visible_badge_xs[0], 228.0f);
        EXPECT_FLOAT_EQ(wide_layout.visible_badge_xs[1], 266.0f);
        EXPECT_FLOAT_EQ(wide_layout.visible_badge_xs[1] + 18.0f, wide_layout.content_max_x);
        EXPECT_FLOAT_EQ(wide_layout.name_max_x, 220.0f);
        EXPECT_FALSE(wide_layout.name_truncated);
        EXPECT_FLOAT_EQ(wide_layout.content_end_x, 84.0f);
        EXPECT_LT(wide_layout.content_end_x, wide_layout.badges_left_x);

        // Tight row with Local + Override + Warning prioritizes Warning over lower-priority badges.
        SceneTreeRowLayoutInput tight_badges = narrow_long;
        tight_badges.name_start_x = 80.0f;
        tight_badges.has_open_instance_button = true;
        tight_badges.has_script_button = true;
        tight_badges.badge_kinds = {
                SceneTreeBadgeKind::Local,
                SceneTreeBadgeKind::Override,
                SceneTreeBadgeKind::Warning};
        tight_badges.badge_widths = {18.0f, 36.0f, 20.0f};
        // row_end=260, 3 buttons => vis=238, open=212, script=186, content_max=178, avail=98.
        // badge_budget = 98 - 40 - 8 = 50.
        // Priority order: Warning (20 <= 50, kept), Override (4 + 36 = 40 -> 60 > 50, skipped),
        // Local (4 + 18 = 22 -> 42 <= 50, kept). Display order preserved: [0 (Local), 2 (Warning)].
        const SceneTreeRowLayout tight_layout = SceneEditorPanel::ComputeNodeRowLayout(tight_badges);
        EXPECT_FLOAT_EQ(tight_layout.visibility_button_x, 238.0f);
        EXPECT_FLOAT_EQ(tight_layout.open_instance_button_x, 212.0f);
        EXPECT_FLOAT_EQ(tight_layout.script_button_x, 186.0f);
        ASSERT_EQ(tight_layout.visible_badge_indices.size(), 2u);
        EXPECT_EQ(tight_layout.visible_badge_indices[0], 0u);
        EXPECT_EQ(tight_layout.visible_badge_indices[1], 2u);
        ASSERT_EQ(tight_layout.visible_badge_xs.size(), 2u);
        EXPECT_FLOAT_EQ(tight_layout.badges_left_x, 136.0f);
        EXPECT_FLOAT_EQ(tight_layout.visible_badge_xs[0], 136.0f);
        EXPECT_FLOAT_EQ(tight_layout.visible_badge_xs[1], 158.0f);
        EXPECT_FLOAT_EQ(tight_layout.name_max_x, 128.0f);
        EXPECT_TRUE(tight_layout.name_truncated);
        EXPECT_LE(tight_layout.content_end_x, tight_layout.name_max_x);
        EXPECT_LT(tight_layout.content_end_x, tight_layout.badges_left_x);

        // Extreme collapse: name_start_x past content_max_x degrades safely with zero name width and no badges.
        SceneTreeRowLayoutInput collapsed = tight_badges;
        collapsed.name_start_x = 210.0f;
        const SceneTreeRowLayout collapsed_layout = SceneEditorPanel::ComputeNodeRowLayout(collapsed);
        EXPECT_FLOAT_EQ(collapsed_layout.name_width, 0.0f);
        EXPECT_TRUE(collapsed_layout.visible_badge_indices.empty());
        EXPECT_TRUE(collapsed_layout.visible_badge_xs.empty());
        EXPECT_TRUE(collapsed_layout.name_truncated);
    }

    // 3. Headless ImGui draw inside a narrow panel (220px) with deeply nested inherited robot nodes.
    ProjectSettings settings;
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;

    auto g1_scene = MakeRef<PackedScene>();
    {
        auto* g1_src = Object::New<Robot3D>();
        g1_src->SetName("g1");
        auto* arm = Object::New<Node3D>();
        arm->SetName("right_shoulder_yaw_link");
        g1_src->AddChild(arm);
        auto* visual = Object::New<Node3D>();
        visual->SetName("right_shoulder_yaw_link_visual_60");
        arm->AddChild(visual);
        auto* wrist = Object::New<Node3D>();
        wrist->SetName("right_wrist_roll_joint");
        arm->AddChild(wrist);
        auto* imu = Object::New<Node3D>();
        imu->SetName("imu");
        g1_src->AddChild(imu);

        ASSERT_TRUE(g1_scene->Pack(g1_src));
        g1_scene->SetPath("res://g1_layout_test.jscn", true);
        Object::Delete(g1_src);
    }

    Node* world = editor->GetEditedSceneRoot();
    ASSERT_NE(world, nullptr);
    Node* g1_inst = g1_scene->Instantiate();
    ASSERT_NE(g1_inst, nullptr);
    g1_inst->SetSceneInstance(g1_scene);
    world->AddChild(g1_inst);

    Node* visual_node = g1_inst->GetNodeOrNull(NodePath("right_shoulder_yaw_link/right_shoulder_yaw_link_visual_60"));
    Node* wrist_node = g1_inst->GetNodeOrNull(NodePath("right_shoulder_yaw_link/right_wrist_roll_joint"));
    Node* imu_node = g1_inst->GetNodeOrNull(NodePath("imu"));
    ASSERT_NE(visual_node, nullptr);
    ASSERT_NE(wrist_node, nullptr);
    ASSERT_NE(imu_node, nullptr);

    // Add a direct override on wrist_node and a local child under g1_inst.
    g1_inst->SetPropertyOverride(
            NodePath("right_shoulder_yaw_link/right_wrist_roll_joint"),
            "position",
            Variant(Vector3(1.0, 2.0, 3.0)));
    auto* local_cam = Object::New<Node3D>();
    local_cam->SetName("local_debug_camera");
    g1_inst->AddChild(local_cam);

    {
        auto* panel = Object::New<SceneEditorPanel>();
        ImGuiIO& io = ImGui::GetIO();
        io.DisplaySize = ImVec2(800.0f, 600.0f);
        unsigned char* font_pixels = nullptr;
        int font_w = 0;
        int font_h = 0;
        io.Fonts->GetTexDataAsRGBA32(&font_pixels, &font_w, &font_h);

        // Selecting a deep node triggers pending_reveal_node_ so g1_inst expands automatically in OnImGui.
        editor->SetSelected(visual_node);
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(220.0f, 500.0f));
        panel->OnImGui();
        ImGui::EndFrame();

        SceneTreeRowLayout g1_layout{};
        SceneTreeRowLayout visual_layout{};
        SceneTreeRowLayout wrist_layout{};
        SceneTreeRowLayout imu_layout{};
        SceneTreeRowLayout local_layout{};
        ASSERT_TRUE(panel->TryGetLastRenderedNodeRowLayout(g1_inst->GetInstanceId(), &g1_layout));
        ASSERT_TRUE(panel->TryGetLastRenderedNodeRowLayout(visual_node->GetInstanceId(), &visual_layout));
        ASSERT_TRUE(panel->TryGetLastRenderedNodeRowLayout(wrist_node->GetInstanceId(), &wrist_layout));
        ASSERT_TRUE(panel->TryGetLastRenderedNodeRowLayout(imu_node->GetInstanceId(), &imu_layout));
        ASSERT_TRUE(panel->TryGetLastRenderedNodeRowLayout(local_cam->GetInstanceId(), &local_layout));

        // DescribeNode captures detailed override summaries for hover tooltips.
        const SceneTreeNodeDisplayInfo g1_info = SceneEditorPanel::DescribeNode(g1_inst, world);
        ASSERT_EQ(g1_info.override_summaries.size(), 1u);
        EXPECT_EQ(g1_info.override_summaries[0], "right_shoulder_yaw_link/right_wrist_roll_joint.position");
        const SceneTreeNodeDisplayInfo wrist_info = SceneEditorPanel::DescribeNode(wrist_node, world);
        ASSERT_EQ(wrist_info.override_summaries.size(), 1u);
        EXPECT_EQ(wrist_info.override_summaries[0], "position");

        // Instance root reserves right-aligned override indicator + open-instance + visibility with zero overlap.
        EXPECT_LT(g1_layout.open_instance_button_x, g1_layout.visibility_button_x);
        ASSERT_EQ(g1_layout.visible_badge_indices.size(), 1u);
        ASSERT_EQ(g1_layout.visible_badge_xs.size(), 1u);
        EXPECT_LT(g1_layout.content_end_x, g1_layout.badges_left_x);
        EXPECT_LT(g1_layout.badges_left_x, g1_layout.open_instance_button_x);
        EXPECT_LE(g1_layout.content_end_x, g1_layout.name_max_x + 0.01f);

        // Long inherited node truncates cleanly, shows 0 badges, and stays strictly left of the eye icon.
        EXPECT_TRUE(visual_layout.name_truncated);
        EXPECT_TRUE(visual_layout.visible_badge_indices.empty());
        EXPECT_LE(visual_layout.content_end_x, visual_layout.name_max_x + 0.01f);
        EXPECT_LT(visual_layout.content_end_x, visual_layout.actions_left_x);

        // Plain short inherited node ("imu") has 0 badges and is not truncated.
        EXPECT_FALSE(imu_layout.name_truncated);
        EXPECT_TRUE(imu_layout.visible_badge_indices.empty());
        EXPECT_LT(imu_layout.content_end_x, imu_layout.actions_left_x);

        // Overridden inherited node stays strictly left of its right-aligned override badge and eye icon.
        EXPECT_LE(wrist_layout.content_end_x, wrist_layout.name_max_x + 0.01f);
        EXPECT_LT(wrist_layout.content_end_x, wrist_layout.actions_left_x);

        // Local child stays strictly left of its right-aligned '+' indicator and eye icon.
        EXPECT_LE(local_layout.content_end_x, local_layout.name_max_x + 0.01f);
        EXPECT_LT(local_layout.content_end_x, local_layout.actions_left_x);

        // 4. Inline rename stays on the exact same single row as the node (never drops to a 2nd line).
        auto* sibling = Object::New<Node3D>();
        sibling->SetName("terrain_world");
        world->AddChild(sibling);

        editor->SetSelected(g1_inst);
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(320.0f, 500.0f));
        panel->OnImGui();
        ImGui::EndFrame();

        float normal_g1_min_y = 0.0f;
        float normal_g1_max_y = 0.0f;
        float normal_sib_min_y = 0.0f;
        ASSERT_TRUE(panel->TryGetLastRenderedNodeRowRect(
                g1_inst->GetInstanceId(), nullptr, &normal_g1_min_y, nullptr, &normal_g1_max_y));
        ASSERT_TRUE(panel->TryGetLastRenderedNodeRowRect(
                sibling->GetInstanceId(), nullptr, &normal_sib_min_y, nullptr, nullptr));

        panel->BeginInlineRename(g1_inst);
        EXPECT_EQ(panel->GetInlineRenameNodeId(), g1_inst->GetInstanceId());
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(320.0f, 500.0f));
        panel->OnImGui();
        ImGui::EndFrame();

        float rename_g1_min_y = 0.0f;
        float rename_g1_max_y = 0.0f;
        float rename_sib_min_y = 0.0f;
        ASSERT_TRUE(panel->TryGetLastRenderedNodeRowRect(
                g1_inst->GetInstanceId(), nullptr, &rename_g1_min_y, nullptr, &rename_g1_max_y));
        ASSERT_TRUE(panel->TryGetLastRenderedNodeRowRect(
                sibling->GetInstanceId(), nullptr, &rename_sib_min_y, nullptr, nullptr));
        EXPECT_NEAR(rename_g1_min_y, normal_g1_min_y, 1.0f);
        EXPECT_NEAR(rename_g1_max_y, normal_g1_max_y, 2.0f);
        EXPECT_NEAR(rename_sib_min_y, normal_sib_min_y, 2.0f);

        Object::Delete(panel);
    }

    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
}

TEST(TestEditorInteractions, p3_2c_inspector_groups_editing_provenance_multiselect_undo_and_play_readonly) {
    using namespace gobot;

    const std::filesystem::path temp_dir =
            std::filesystem::temp_directory_path() / "gobot_p3_2c_inspector_groups";
    std::error_code ec;
    std::filesystem::remove_all(temp_dir, ec);
    std::filesystem::create_directories(temp_dir, ec);
    ASSERT_FALSE(ec);

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(temp_dir.string()));
    SimulationServer simulation_server;
    RenderServer render_server;
    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    tree->GetRoot()->AddChild(editor);

    // Tag an Editor UI node outside the user scene to prove Inspector autocomplete never leaks Editor UI groups.
    ASSERT_TRUE(editor->AddToGroup("editor_internal_only", true));

    Node* edited_root = editor->GetEditedSceneRoot();
    ASSERT_NE(edited_root, nullptr);
    EngineContext* context = editor->GetEngineContext();
    ASSERT_NE(context, nullptr);

    // Mount edited scene inside tree (matching live editor topology).
    auto* edited_parent = edited_root->GetParent();
    ASSERT_NE(edited_parent, nullptr);
    editor->RemoveChild(edited_parent);
    tree->GetRoot()->AddChild(edited_parent);

    // 1. Plain node: add/remove/clear via SceneCommandStack, runtime preservation, autocomplete isolation.
    auto* node_a = Object::New<Node3D>();
    node_a->SetName("NodeA");
    edited_root->AddChild(node_a);

    auto* node_b = Object::New<Node3D>();
    node_b->SetName("NodeB");
    ASSERT_TRUE(node_b->AddToGroup("scene_peer_group", true));
    edited_root->AddChild(node_b);

    context->MarkSceneClean();

    Variant var_a(node_a);
    auto* inspector_a = Object::New<EditorInspector>(var_a);

    InspectorGroupsSummary summary = inspector_a->InspectGroups();
    EXPECT_TRUE(summary.visible);
    EXPECT_FALSE(summary.read_only);
    EXPECT_FALSE(summary.is_multi_target);
    EXPECT_EQ(summary.provenance, PropertyProvenance::ClassDefault);
    EXPECT_TRUE(summary.chips.empty());
    EXPECT_EQ(summary.autocomplete_suggestions, (std::vector<std::string>{"scene_peer_group"}));

    // Invalid group names are rejected with an error notice and zero dirtying.
    EXPECT_FALSE(inspector_a->AddPersistentGroupToTargets(" bad"));
    EXPECT_FALSE(inspector_a->GetGroupsErrorNotice().empty());
    EXPECT_FALSE(inspector_a->AddPersistentGroupToTargets(""));
    EXPECT_FALSE(inspector_a->AddPersistentGroupToTargets("\xFF"));
    EXPECT_FALSE(context->IsSceneDirty());

    // Valid add goes through SceneCommandStack.
    ASSERT_TRUE(inspector_a->AddPersistentGroupToTargets("robots"));
    EXPECT_TRUE(context->IsSceneDirty());
    EXPECT_EQ(context->GetUndoSceneCommandName(), "Add Group 'robots'");
    EXPECT_EQ(node_a->GetPersistentGroups(), (std::vector<std::string>{"robots"}));
    // Duplicate add is a no-op.
    EXPECT_FALSE(inspector_a->AddPersistentGroupToTargets("robots"));

    // Runtime-only group displays with runtime_only=true and cannot be removed via Inspector persistent remove.
    ASSERT_TRUE(node_a->AddToGroup("rt_live", false));
    summary = inspector_a->InspectGroups();
    EXPECT_EQ(summary.provenance, PropertyProvenance::ModifiedFromDefault);
    ASSERT_EQ(summary.chips.size(), 2u);
    EXPECT_EQ(summary.chips[0].name, "robots");
    EXPECT_TRUE(summary.chips[0].has_persistent);
    EXPECT_FALSE(summary.chips[0].has_runtime);
    EXPECT_EQ(summary.chips[1].name, "rt_live");
    EXPECT_TRUE(summary.chips[1].runtime_only);
    EXPECT_FALSE(inspector_a->RemovePersistentGroupFromTargets("rt_live"));
    EXPECT_TRUE(node_a->IsInRuntimeGroup("rt_live"));

    // Promoting runtime-only -> dual-flag and removing persistent keeps runtime membership intact.
    ASSERT_TRUE(inspector_a->AddPersistentGroupToTargets("rt_live"));
    EXPECT_TRUE(node_a->IsInPersistentGroup("rt_live"));
    EXPECT_TRUE(node_a->IsInRuntimeGroup("rt_live"));
    ASSERT_TRUE(inspector_a->RemovePersistentGroupFromTargets("rt_live"));
    EXPECT_FALSE(node_a->IsInPersistentGroup("rt_live"));
    EXPECT_TRUE(node_a->IsInRuntimeGroup("rt_live"));
    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_TRUE(node_a->IsInPersistentGroup("rt_live"));
    EXPECT_TRUE(node_a->IsInRuntimeGroup("rt_live"));

    // Clear persistent groups keeps runtime group intact and is undoable.
    ASSERT_TRUE(inspector_a->ClearPersistentGroupsOnTargets());
    EXPECT_TRUE(node_a->GetPersistentGroups().empty());
    EXPECT_TRUE(node_a->IsInRuntimeGroup("rt_live"));
    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_EQ(node_a->GetPersistentGroups(), (std::vector<std::string>{"robots", "rt_live"}));

    // 2. Scene instance node: Inherited -> Override -> Explicit Empty Override -> Revert to Source + Undo.
    auto* prefab_src = Object::New<Robot3D>();
    prefab_src->SetName("PrefabBot");
    ASSERT_TRUE(prefab_src->AddToGroup("src_robots", true));
    auto* prefab_arm = Object::New<Link3D>();
    prefab_arm->SetName("Arm");
    ASSERT_TRUE(prefab_arm->AddToGroup("src_arms", true));
    prefab_src->AddChild(prefab_arm);
    auto prefab = MakeRef<PackedScene>();
    ASSERT_TRUE(prefab->Pack(prefab_src));
    Object::Delete(prefab_src);

    auto* bot_inst = Object::PointerCastTo<Robot3D>(prefab->Instantiate());
    ASSERT_NE(bot_inst, nullptr);
    bot_inst->SetName("BotInst");
    bot_inst->SetSceneInstance(prefab);
    edited_root->AddChild(bot_inst);

    Variant var_inst(bot_inst);
    auto* inspector_inst = Object::New<EditorInspector>(var_inst);
    summary = inspector_inst->InspectGroups();
    EXPECT_TRUE(summary.is_scene_instance_property);
    EXPECT_EQ(summary.provenance, PropertyProvenance::InheritedValue);
    EXPECT_FALSE(summary.can_revert_to_source);
    EXPECT_TRUE(summary.can_clear_all);

    ASSERT_TRUE(inspector_inst->AddPersistentGroupToTargets("team_alpha"));
    summary = inspector_inst->InspectGroups();
    EXPECT_EQ(summary.provenance, PropertyProvenance::AuthoredOverride);
    EXPECT_TRUE(summary.can_revert_to_source);
    EXPECT_FALSE(summary.has_explicit_empty_override);
    EXPECT_TRUE(bot_inst->HasPropertyOverride(NodePath("."), "groups"));

    ASSERT_TRUE(inspector_inst->ClearPersistentGroupsOnTargets());
    summary = inspector_inst->InspectGroups();
    EXPECT_EQ(summary.provenance, PropertyProvenance::AuthoredOverride);
    EXPECT_TRUE(summary.has_explicit_empty_override);
    EXPECT_TRUE(summary.can_revert_to_source);
    EXPECT_FALSE(summary.can_clear_all);
    EXPECT_TRUE(bot_inst->GetPersistentGroups().empty());

    ASSERT_TRUE(inspector_inst->RevertGroupsToSource());
    summary = inspector_inst->InspectGroups();
    EXPECT_EQ(summary.provenance, PropertyProvenance::InheritedValue);
    EXPECT_FALSE(summary.can_revert_to_source);
    EXPECT_FALSE(bot_inst->HasPropertyOverride(NodePath("."), "groups"));
    EXPECT_EQ(bot_inst->GetPersistentGroups(), (std::vector<std::string>{"src_robots"}));

    // Undo Revert restores the explicit empty override.
    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_TRUE(bot_inst->HasPropertyOverride(NodePath("."), "groups"));
    EXPECT_TRUE(bot_inst->GetPersistentGroups().empty());
    ASSERT_TRUE(context->RedoSceneCommand());
    EXPECT_EQ(bot_inst->GetPersistentGroups(), (std::vector<std::string>{"src_robots"}));

    // 3. Multi-select editing wraps into a single CompoundSceneCommand with partial membership metadata.
    std::vector<Variant> multi_targets{Variant(node_a), Variant(node_b)};
    auto* inspector_multi = Object::New<EditorInspector>(std::move(multi_targets));
    summary = inspector_multi->InspectGroups();
    EXPECT_TRUE(summary.is_multi_target);
    EXPECT_EQ(summary.target_count, 2u);
    EXPECT_NE(std::find(summary.autocomplete_suggestions.begin(),
                        summary.autocomplete_suggestions.end(),
                        "scene_peer_group"),
              summary.autocomplete_suggestions.end());

    ASSERT_TRUE(inspector_multi->AddPersistentGroupToTargets("shared_batch"));
    EXPECT_EQ(context->GetUndoSceneCommandName(), "Add Group 'shared_batch' (2 nodes)");
    EXPECT_TRUE(node_a->IsInPersistentGroup("shared_batch"));
    EXPECT_TRUE(node_b->IsInPersistentGroup("shared_batch"));
    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_FALSE(node_a->IsInPersistentGroup("shared_batch"));
    EXPECT_FALSE(node_b->IsInPersistentGroup("shared_batch"));
    ASSERT_TRUE(context->RedoSceneCommand());
    EXPECT_TRUE(node_a->IsInPersistentGroup("shared_batch"));
    EXPECT_TRUE(node_b->IsInPersistentGroup("shared_batch"));

    ASSERT_TRUE(inspector_multi->RemovePersistentGroupFromTargets("shared_batch"));
    EXPECT_EQ(context->GetUndoSceneCommandName(), "Remove Group 'shared_batch' (2 nodes)");
    EXPECT_FALSE(node_a->IsInPersistentGroup("shared_batch"));
    EXPECT_FALSE(node_b->IsInPersistentGroup("shared_batch"));
    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_TRUE(node_a->IsInPersistentGroup("shared_batch"));
    EXPECT_TRUE(node_b->IsInPersistentGroup("shared_batch"));

    // Smoke-render DrawGroupsSection in headless ImGui (Edit Mode).
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(900.0f, 700.0f);
    while (io.Fonts->Fonts.Size < 2) {
        io.Fonts->AddFontDefault();
    }
    unsigned char* font_pixels = nullptr;
    int font_w = 0;
    int font_h = 0;
    io.Fonts->GetTexDataAsRGBA32(&font_pixels, &font_w, &font_h);
    io.DeltaTime = 1.0f / 60.0f;
    ImGui::NewFrame();
    ImGui::Begin("InspectorGroupsEditSmoke");
    inspector_a->OnImGuiContent();
    inspector_inst->OnImGuiContent();
    inspector_multi->OnImGuiContent();
    ImGui::End();
    ImGui::EndFrame();

    // 4. Play Mode: runtime node inspector is read-only and distinguishes persistent vs [Runtime] groups.
    ASSERT_TRUE(editor->StartScenePlaySession());
    Node* runtime_root = editor->GetActiveSceneRoot();
    ASSERT_NE(runtime_root, nullptr);
    Node* rt_node_a = runtime_root->GetNodeOrNull(NodePath("NodeA"));
    ASSERT_NE(rt_node_a, nullptr);
    ASSERT_TRUE(rt_node_a->AddToGroup("play_runtime_only", false));

    Variant var_rt(rt_node_a);
    auto* inspector_rt = Object::New<EditorInspector>(var_rt);
    summary = inspector_rt->InspectGroups();
    EXPECT_TRUE(summary.visible);
    EXPECT_TRUE(summary.read_only);
    EXPECT_FALSE(summary.can_revert_to_source);
    EXPECT_FALSE(summary.can_clear_all);
    bool found_rt_chip = false;
    bool found_persist_chip = false;
    for (const auto& chip : summary.chips) {
        if (chip.name == "play_runtime_only") {
            found_rt_chip = true;
            EXPECT_TRUE(chip.runtime_only);
            EXPECT_TRUE(chip.has_runtime);
            EXPECT_FALSE(chip.has_persistent);
        }
        if (chip.name == "robots") {
            found_persist_chip = true;
            EXPECT_TRUE(chip.has_persistent);
            EXPECT_FALSE(chip.has_runtime);
        }
        EXPECT_NE(chip.name, "editor_internal_only");
    }
    EXPECT_TRUE(found_rt_chip);
    EXPECT_TRUE(found_persist_chip);

    EXPECT_FALSE(inspector_rt->AddPersistentGroupToTargets("blocked_in_play"));
    EXPECT_FALSE(inspector_rt->RemovePersistentGroupFromTargets("robots"));
    EXPECT_FALSE(inspector_rt->ClearPersistentGroupsOnTargets());
    EXPECT_FALSE(inspector_rt->RevertGroupsToSource());
    EXPECT_TRUE(inspector_a->InspectGroups().read_only);
    EXPECT_FALSE(inspector_a->AddPersistentGroupToTargets("blocked_edit_in_play"));

    ImGui::NewFrame();
    ImGui::Begin("InspectorGroupsPlaySmoke");
    inspector_rt->OnImGuiContent();
    ImGui::End();
    ImGui::EndFrame();

    Object::Delete(inspector_rt);
    editor->StopScenePlaySession();
    EXPECT_FALSE(node_a->IsInGroup("play_runtime_only"));

    Object::Delete(inspector_multi);
    Object::Delete(inspector_inst);
    Object::Delete(inspector_a);

    tree->GetRoot()->RemoveChild(edited_parent);
    editor->AddChild(edited_parent);
    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    std::filesystem::remove_all(temp_dir, ec);
}

TEST(TestEditorInteractions, p3_2c_scene_editor_panel_group_and_type_filter_strictly_scoped_to_scene_root) {
    using namespace gobot;

    // 1. Filter query parser coverage.
    EXPECT_EQ(SceneEditorPanel::ParseFilterQuery("").mode, SceneTreeFilterPlan::Mode::All);
    EXPECT_EQ(SceneEditorPanel::ParseFilterQuery("   ").mode, SceneTreeFilterPlan::Mode::All);
    {
        const auto plan = SceneEditorPanel::ParseFilterQuery("Arm");
        EXPECT_EQ(plan.mode, SceneTreeFilterPlan::Mode::NameSubstring);
        EXPECT_EQ(plan.argument, "Arm");
    }
    {
        const auto plan = SceneEditorPanel::ParseFilterQuery("group:robots");
        EXPECT_EQ(plan.mode, SceneTreeFilterPlan::Mode::Group);
        EXPECT_EQ(plan.argument, "robots");
    }
    {
        const auto plan = SceneEditorPanel::ParseFilterQuery("  G: foot_sensors  ");
        EXPECT_EQ(plan.mode, SceneTreeFilterPlan::Mode::Group);
        EXPECT_EQ(plan.argument, "foot_sensors");
    }
    {
        const auto plan = SceneEditorPanel::ParseFilterQuery("TYPE: Joint3D");
        EXPECT_EQ(plan.mode, SceneTreeFilterPlan::Mode::Type);
        EXPECT_EQ(plan.argument, "Joint3D");
    }
    {
        const auto plan = SceneEditorPanel::ParseFilterQuery("t:Light3D");
        EXPECT_EQ(plan.mode, SceneTreeFilterPlan::Mode::Type);
        EXPECT_EQ(plan.argument, "Light3D");
    }

    // 2. Null scene_root MUST return empty matches (never fall back to whole-tree queries).
    EXPECT_TRUE(SceneEditorPanel::CollectDirectFilterMatches(nullptr, "group:robots").empty());
    EXPECT_TRUE(SceneEditorPanel::CollectDirectFilterMatches(nullptr, "type:Node3D").empty());
    EXPECT_TRUE(SceneEditorPanel::CollectDirectFilterMatches(nullptr, "type:ImGuiNode").empty());
    EXPECT_TRUE(SceneEditorPanel::CollectDirectFilterMatches(nullptr, "Robot").empty());

    const std::filesystem::path temp_dir =
            std::filesystem::temp_directory_path() / "gobot_p3_2c_scene_panel_filter";
    std::error_code ec;
    std::filesystem::remove_all(temp_dir, ec);
    std::filesystem::create_directories(temp_dir, ec);
    ASSERT_FALSE(ec);

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(temp_dir.string()));
    SimulationServer simulation_server;
    RenderServer render_server;
    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    tree->GetRoot()->AddChild(editor);

    // Attach a sibling Editor-side node outside edited_root tagged with the SAME group and types.
    auto* editor_leak_probe = Object::New<Joint3D>();
    editor_leak_probe->SetName("EditorLeakJoint");
    ASSERT_TRUE(editor_leak_probe->AddToGroup("robots", true));
    ASSERT_TRUE(editor_leak_probe->AddToGroup("editor_only", true));
    editor->AddChild(editor_leak_probe);

    Node* edited_root = editor->GetEditedSceneRoot();
    ASSERT_NE(edited_root, nullptr);
    auto* edited_parent = edited_root->GetParent();
    ASSERT_NE(edited_parent, nullptr);
    editor->RemoveChild(edited_parent);
    tree->GetRoot()->AddChild(edited_parent);

    auto* robot = Object::New<Robot3D>();
    robot->SetName("HeroBot");
    ASSERT_TRUE(robot->AddToGroup("robots", true));
    edited_root->AddChild(robot);

    auto* joint = Object::New<Joint3D>();
    joint->SetName("ElbowJoint");
    ASSERT_TRUE(joint->AddToGroup("actuated", true));
    robot->AddChild(joint);

    auto* light = Object::New<PointLight3D>();
    light->SetName("KeyLight");
    edited_root->AddChild(light);

    auto* cam = Object::New<Camera3D>();
    cam->SetName("MainCam");
    ASSERT_TRUE(cam->AddToGroup("cameras", false));
    edited_root->AddChild(cam);

    // 3. Direct filter matches strictly scoped to edited_root (zero Editor UI leakage).
    EXPECT_EQ(SceneEditorPanel::CollectDirectFilterMatches(edited_root, "group:robots"),
              (std::vector<Node*>{robot}));
    EXPECT_EQ(SceneEditorPanel::CollectDirectFilterMatches(edited_root, "g:cameras"),
              (std::vector<Node*>{cam}));
    EXPECT_TRUE(SceneEditorPanel::CollectDirectFilterMatches(edited_root, "group:editor_only").empty());
    EXPECT_TRUE(SceneEditorPanel::CollectDirectFilterMatches(edited_root, "group:").empty());
    EXPECT_TRUE(SceneEditorPanel::CollectDirectFilterMatches(edited_root, "type:").empty());
    EXPECT_TRUE(SceneEditorPanel::CollectDirectFilterMatches(edited_root, "type:ImGuiNode").empty());
    EXPECT_EQ(SceneEditorPanel::CollectDirectFilterMatches(edited_root, "type:Joint3D"),
              (std::vector<Node*>{joint}));
    EXPECT_EQ(SceneEditorPanel::CollectDirectFilterMatches(edited_root, "t:Light3D"),
              (std::vector<Node*>{light}));

    // 4. Ancestor/descendant matching + out-of-scope rejection.
    EXPECT_TRUE(SceneEditorPanel::NodeOrDescendantMatchesFilter(robot, "group:actuated", edited_root));
    EXPECT_FALSE(SceneEditorPanel::NodeOrDescendantMatchesFilter(light, "group:actuated", edited_root));
    EXPECT_TRUE(SceneEditorPanel::NodeOrDescendantMatchesFilter(edited_root, "t:PointLight3D", edited_root));
    EXPECT_FALSE(SceneEditorPanel::NodeOrDescendantMatchesFilter(editor_leak_probe, "group:robots", edited_root));
    EXPECT_FALSE(SceneEditorPanel::NodeOrDescendantMatchesFilter(editor_leak_probe, "type:Joint3D", edited_root));

    tree->GetRoot()->RemoveChild(edited_parent);
    editor->AddChild(edited_parent);
    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    std::filesystem::remove_all(temp_dir, ec);
}

TEST(TestEditorInteractions, p3_2c_inspector_groups_special_names_have_unique_ids_and_literal_labels) {
    using namespace gobot;

    const std::filesystem::path temp_dir =
            std::filesystem::temp_directory_path() / "gobot_p3_2c_inspector_groups_special_names";
    std::error_code ec;
    std::filesystem::remove_all(temp_dir, ec);
    std::filesystem::create_directories(temp_dir, ec);

    ProjectSettings project_settings;
    ASSERT_TRUE(project_settings.SetProjectPath(temp_dir.string()));
    SimulationServer simulation_server;
    RenderServer render_server;

    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    tree->GetRoot()->AddChild(editor);

    EngineContext* context = editor->GetEngineContext();
    ASSERT_NE(context, nullptr);
    Node* edited_root = editor->GetEditedSceneRoot();
    ASSERT_NE(edited_root, nullptr);

    auto* edited_parent = edited_root->GetParent();
    ASSERT_NE(edited_parent, nullptr);
    editor->RemoveChild(edited_parent);
    tree->GetRoot()->AddChild(edited_parent);

    // Valid special group names that trigger ImGui ID collision or '##'/'###' truncation if passed raw.
    const std::vector<std::string> target_groups = {
            "a###same",
            "arm##left",
            "arm##right",
            "b###same",
            "x",
    };
    const std::vector<std::string> peer_only_groups = {
            "peer##left",
            "peer##right",
    };

    auto* node_a = Object::New<Node3D>();
    node_a->SetName("NodeA");
    for (const std::string& g : target_groups) {
        ASSERT_TRUE(Node::IsValidGroupName(g));
        ASSERT_TRUE(node_a->AddToGroup(g, true));
    }
    ASSERT_TRUE(node_a->AddToGroup("rt##only", false));
    edited_root->AddChild(node_a);

    auto* node_b = Object::New<Node3D>();
    node_b->SetName("NodeB");
    for (const std::string& g : target_groups) {
        ASSERT_TRUE(node_b->AddToGroup(g, true));
    }
    for (const std::string& g : peer_only_groups) {
        ASSERT_TRUE(Node::IsValidGroupName(g));
        ASSERT_TRUE(node_b->AddToGroup(g, true));
    }
    edited_root->AddChild(node_b);
    context->MarkSceneClean();

    Variant var_a(node_a);
    auto* inspector_a = Object::New<EditorInspector>(var_a);

    ImGuiIO& io = ImGui::GetIO();
    const bool prev_highlight_conflicts = io.ConfigDebugHighlightIdConflicts;
    io.ConfigDebugHighlightIdConflicts = true;
    io.DisplaySize = ImVec2(1440.0f, 700.0f);
    while (io.Fonts->Fonts.Size < 2) {
        io.Fonts->AddFontDefault();
    }
    unsigned char* font_pixels = nullptr;
    int font_w = 0;
    int font_h = 0;
    io.Fonts->GetTexDataAsRGBA32(&font_pixels, &font_w, &font_h);

    ImVec2 section_origin{};
    float frame_h = 0.0f;
    float text_h = 0.0f;
    ImVec2 frame_pad{};
    ImVec2 item_spacing{};

    auto render_frame = [&](bool capture_log = false, std::string* out_log = nullptr) {
        io.DeltaTime = 1.0f / 60.0f;
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(1400.0f, 600.0f), ImGuiCond_Always);
        ImGui::Begin("InspectorGroupsSpecialNamesUI",
                     nullptr,
                     ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse);
        section_origin = ImGui::GetCursorScreenPos();
        frame_h = ImGui::GetFrameHeight();
        text_h = ImGui::GetTextLineHeight();
        frame_pad = ImGui::GetStyle().FramePadding;
        item_spacing = ImGui::GetStyle().ItemSpacing;
        if (capture_log) {
            ImGui::LogToBuffer();
        }
        inspector_a->OnImGuiContent();
        if (capture_log) {
            if (out_log != nullptr) {
                *out_log = GImGui->LogBuffer.c_str();
            }
            ImGui::LogFinish();
        }
        ImGui::End();
        ImGui::EndFrame();
    };

    // Warm up layout and capture exact rendered button labels.
    render_frame();
    std::string rendered_log;
    render_frame(/*capture_log=*/true, &rendered_log);

    // 1. Literal label verification: '##' and '###' must NOT be stripped or truncated.
    EXPECT_NE(rendered_log.find("[ a###same ]"), std::string::npos) << rendered_log;
    EXPECT_NE(rendered_log.find("[ arm##left ]"), std::string::npos) << rendered_log;
    EXPECT_NE(rendered_log.find("[ arm##right ]"), std::string::npos) << rendered_log;
    EXPECT_NE(rendered_log.find("[ b###same ]"), std::string::npos) << rendered_log;
    EXPECT_NE(rendered_log.find("[ rt##only [Runtime] ]"), std::string::npos) << rendered_log;
    EXPECT_NE(rendered_log.find("[ x ] [ x ]"), std::string::npos) << rendered_log;
    EXPECT_NE(rendered_log.find("[ peer##left ]"), std::string::npos) << rendered_log;
    EXPECT_NE(rendered_log.find("[ peer##right ]"), std::string::npos) << rendered_log;
    EXPECT_NE(rendered_log.find("[ rt##only ]"), std::string::npos) << rendered_log;
    EXPECT_EQ(rendered_log.find("[ arm ]"), std::string::npos) << rendered_log;
    EXPECT_EQ(rendered_log.find("[ a ]"), std::string::npos) << rendered_log;
    EXPECT_EQ(rendered_log.find("[ b ]"), std::string::npos) << rendered_log;
    EXPECT_EQ(rendered_log.find("[ peer ]"), std::string::npos) << rendered_log;
    EXPECT_EQ(rendered_log.find("[ rt ]"), std::string::npos) << rendered_log;

    // Helper to compute current chip / remove / suggestion button X spans on their single wide rows.
    struct ButtonSpan {
        std::string name;
        float x_min{0.0f};
        float x_max{0.0f};
        float y_mid{0.0f};
        bool removable{false};
        float remove_x_min{0.0f};
        float remove_x_max{0.0f};
    };

    auto compute_chip_spans = [&]() {
        const InspectorGroupsSummary summary = inspector_a->InspectGroups();
        const float chips_y =
                section_origin.y + frame_h + item_spacing.y +
                (summary.can_clear_all ? (text_h + item_spacing.y) : 0.0f);
        const float y_mid = chips_y + text_h * 0.5f;
        const float remove_w = ImGui::CalcTextSize("x", nullptr, false).x + frame_pad.x * 2.0f;

        std::vector<ButtonSpan> spans;
        float x = section_origin.x;
        for (const auto& chip : summary.chips) {
            std::string label = chip.name;
            if (chip.has_runtime) {
                label += " [Runtime]";
            }
            const float chip_w =
                    ImGui::CalcTextSize(label.data(), label.data() + label.size(), false).x +
                    frame_pad.x * 2.0f;
            ButtonSpan span;
            span.name = chip.name;
            span.x_min = x;
            span.x_max = x + chip_w;
            span.y_mid = y_mid;
            span.removable = !summary.read_only && chip.has_persistent;
            x += chip_w;
            if (span.removable) {
                x += 2.0f;
                span.remove_x_min = x;
                span.remove_x_max = x + remove_w;
                x += remove_w;
            }
            x += item_spacing.x;
            spans.push_back(std::move(span));
        }
        return spans;
    };

    auto compute_suggestion_spans = [&]() {
        const InspectorGroupsSummary summary = inspector_a->InspectGroups();
        const float chips_y =
                section_origin.y + frame_h + item_spacing.y +
                (summary.can_clear_all ? (text_h + item_spacing.y) : 0.0f);
        const float input_y = chips_y + text_h + item_spacing.y;
        const float sugg_y = input_y + frame_h + item_spacing.y;
        const float y_mid = sugg_y + text_h * 0.5f;

        std::vector<ButtonSpan> spans;
        float x = section_origin.x +
                  ImGui::CalcTextSize("Existing:", nullptr, false).x +
                  item_spacing.x;
        const std::size_t count = std::min<std::size_t>(summary.autocomplete_suggestions.size(), 6u);
        for (std::size_t i = 0; i < count; ++i) {
            const std::string& sugg = summary.autocomplete_suggestions[i];
            const float w =
                    ImGui::CalcTextSize(sugg.data(), sugg.data() + sugg.size(), false).x +
                    frame_pad.x * 2.0f;
            ButtonSpan span;
            span.name = sugg;
            span.x_min = x;
            span.x_max = x + w;
            span.y_mid = y_mid;
            x += w + item_spacing.x;
            spans.push_back(std::move(span));
        }
        return spans;
    };

    auto hover_and_verify_unique_id = [&](float x, float y) -> ImGuiID {
        io.AddMousePosEvent(x, y);
        render_frame();
        render_frame();
        EXPECT_NE(GImGui->HoveredId, 0u);
        EXPECT_EQ(GImGui->HoveredIdPreviousFrameItemCount, 1);
        EXPECT_EQ(GImGui->DebugDrawIdConflictsId, 0u);
        return GImGui->HoveredId;
    };

    auto click_at = [&](float x, float y) {
        io.AddMousePosEvent(x, y);
        render_frame();
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
        render_frame();
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
        render_frame();
    };

    // 2. Every chip, delete button, and autocomplete button has a globally unique non-colliding ImGui ID,
    //    and '##'/'###' chips occupy their full literal text width (not truncated at '##').
    const std::vector<ButtonSpan> initial_chips = compute_chip_spans();
    ASSERT_EQ(initial_chips.size(), 6u);
    const std::vector<ButtonSpan> initial_suggs = compute_suggestion_spans();
    ASSERT_EQ(initial_suggs.size(), 3u);  // peer##left, peer##right, rt##only (runtime-only can be promoted)

    std::set<ImGuiID> observed_ids;
    std::map<std::string, ImGuiID> chip_ids;
    std::map<std::string, ImGuiID> remove_ids;
    for (const auto& span : initial_chips) {
        const ImGuiID chip_id =
                hover_and_verify_unique_id((span.x_min + span.x_max) * 0.5f, span.y_mid);
        EXPECT_TRUE(observed_ids.insert(chip_id).second) << "Duplicate chip ID for " << span.name;
        chip_ids[span.name] = chip_id;

        // Probe near the right end of '##'/'###' labels (strictly beyond where ImGui truncation would end).
        if (span.name.find("##") != std::string::npos) {
            const ImGuiID suffix_id =
                    hover_and_verify_unique_id(span.x_max - frame_pad.x - 2.0f, span.y_mid);
            EXPECT_EQ(suffix_id, chip_id) << "Truncated clickable width for " << span.name;
        }

        if (span.removable) {
            const ImGuiID rem_id = hover_and_verify_unique_id(
                    (span.remove_x_min + span.remove_x_max) * 0.5f, span.y_mid);
            EXPECT_TRUE(observed_ids.insert(rem_id).second) << "Duplicate remove ID for " << span.name;
            remove_ids[span.name] = rem_id;
        }
    }
    for (const auto& span : initial_suggs) {
        const ImGuiID sugg_id =
                hover_and_verify_unique_id((span.x_min + span.x_max) * 0.5f, span.y_mid);
        EXPECT_TRUE(observed_ids.insert(sugg_id).second) << "Duplicate suggestion ID for " << span.name;
        const ImGuiID suffix_id =
                hover_and_verify_unique_id(span.x_max - frame_pad.x - 2.0f, span.y_mid);
        EXPECT_EQ(suffix_id, sugg_id) << "Truncated clickable width for suggestion " << span.name;
    }

    EXPECT_EQ(observed_ids.size(), 14u);  // 6 chips + 5 remove buttons + 3 suggestions
    EXPECT_NE(chip_ids["x"], remove_ids["x"]);
    EXPECT_NE(chip_ids["arm##left"], chip_ids["arm##right"]);
    EXPECT_NE(chip_ids["a###same"], chip_ids["b###same"]);

    auto find_span = [](const std::vector<ButtonSpan>& spans, const std::string& name) -> const ButtonSpan& {
        for (const auto& s : spans) {
            if (s.name == name) {
                return s;
            }
        }
        ADD_FAILURE() << "Missing span for " << name;
        return spans.front();
    };

    // 3. Clicking the 'x' chip button MUST NOT trigger the 'x' remove button.
    {
        const auto& x_span = find_span(initial_chips, "x");
        click_at((x_span.x_min + x_span.x_max) * 0.5f, x_span.y_mid);
        EXPECT_TRUE(node_a->IsInPersistentGroup("x"));
        EXPECT_FALSE(context->IsSceneDirty());

        // Clicking the 'x' remove button removes ONLY 'x' via SceneCommandStack.
        click_at((x_span.remove_x_min + x_span.remove_x_max) * 0.5f, x_span.y_mid);
        EXPECT_FALSE(node_a->IsInPersistentGroup("x"));
        EXPECT_TRUE(node_a->IsInPersistentGroup("arm##left"));
        EXPECT_TRUE(node_a->IsInPersistentGroup("arm##right"));
        EXPECT_TRUE(context->IsSceneDirty());
        EXPECT_EQ(context->GetUndoSceneCommandName(), "Remove Group 'x'");
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_TRUE(node_a->IsInPersistentGroup("x"));
        ASSERT_TRUE(context->RedoSceneCommand());
        EXPECT_FALSE(node_a->IsInPersistentGroup("x"));
    }

    // 4. Removing 'arm##right' leaves 'arm##left' intact; removing 'a###same' leaves 'b###same' intact.
    {
        render_frame();
        const auto chips_after_x = compute_chip_spans();
        const auto& arm_right = find_span(chips_after_x, "arm##right");
        click_at((arm_right.remove_x_min + arm_right.remove_x_max) * 0.5f, arm_right.y_mid);
        EXPECT_FALSE(node_a->IsInPersistentGroup("arm##right"));
        EXPECT_TRUE(node_a->IsInPersistentGroup("arm##left"));

        render_frame();
        const auto chips_after_arm = compute_chip_spans();
        const auto& a_triple = find_span(chips_after_arm, "a###same");
        click_at((a_triple.remove_x_min + a_triple.remove_x_max) * 0.5f, a_triple.y_mid);
        EXPECT_FALSE(node_a->IsInPersistentGroup("a###same"));
        EXPECT_TRUE(node_a->IsInPersistentGroup("b###same"));
    }

    // 5. Clicking autocomplete suggestions with '##'/'###' adds the exact full literal group name.
    {
        render_frame();
        const auto suggs = compute_suggestion_spans();
        const auto& peer_right = find_span(suggs, "peer##right");
        click_at((peer_right.x_min + peer_right.x_max) * 0.5f, peer_right.y_mid);
        EXPECT_TRUE(node_a->IsInPersistentGroup("peer##right"));
        EXPECT_FALSE(node_a->IsInPersistentGroup("peer##left"));
        EXPECT_FALSE(node_a->IsInPersistentGroup("peer"));

        render_frame();
        const auto suggs2 = compute_suggestion_spans();
        const auto& arm_right_sugg = find_span(suggs2, "arm##right");
        click_at((arm_right_sugg.x_min + arm_right_sugg.x_max) * 0.5f, arm_right_sugg.y_mid);
        EXPECT_TRUE(node_a->IsInPersistentGroup("arm##right"));
        EXPECT_FALSE(node_a->IsInPersistentGroup("arm"));

        render_frame();
        const auto suggs3 = compute_suggestion_spans();
        const auto& a_triple_sugg = find_span(suggs3, "a###same");
        click_at((a_triple_sugg.x_min + a_triple_sugg.x_max) * 0.5f, a_triple_sugg.y_mid);
        EXPECT_TRUE(node_a->IsInPersistentGroup("a###same"));
        EXPECT_FALSE(node_a->IsInPersistentGroup("a"));
    }

    // Restore mouse and debug config cleanly.
    io.AddMousePosEvent(-1.0f, -1.0f);
    render_frame();
    io.ConfigDebugHighlightIdConflicts = prev_highlight_conflicts;

    Object::Delete(inspector_a);
    tree->GetRoot()->RemoveChild(edited_parent);
    editor->AddChild(edited_parent);
    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
    std::filesystem::remove_all(temp_dir, ec);
}

TEST(TestEditorInteractions, JointHandleDisplayModesAndPickingParity) {
    using namespace gobot;

    auto render_server = std::make_unique<RenderServer>();
    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    EditorViewportRenderer renderer;

    auto* world = Object::New<Node3D>();
    world->SetName("World");
    tree->GetRoot()->AddChild(world);

    auto* robot = Object::New<Robot3D>();
    robot->SetName("DualArmBot");
    world->AddChild(robot);

    auto* base_link = Object::New<Link3D>();
    base_link->SetName("base_link");
    robot->AddChild(base_link);

    auto* body_joint = Object::New<Joint3D>();
    body_joint->SetName("body_joint");
    body_joint->SetJointType(JointType::Prismatic);
    body_joint->SetAxis(Vector3::UnitZ());
    base_link->AddChild(body_joint);

    auto* torso_link = Object::New<Link3D>();
    torso_link->SetName("torso_link");
    body_joint->AddChild(torso_link);

    auto* left_shoulder = Object::New<Joint3D>();
    left_shoulder->SetName("left_shoulder");
    left_shoulder->SetJointType(JointType::Revolute);
    left_shoulder->SetAxis(Vector3::UnitY());
    left_shoulder->SetPosition({0.0, 0.3, 0.0});
    torso_link->AddChild(left_shoulder);

    auto* left_arm_link = Object::New<Link3D>();
    left_arm_link->SetName("left_arm_link");
    left_shoulder->AddChild(left_arm_link);

    auto* left_mount = Object::New<Joint3D>();
    left_mount->SetName("left_mount");
    left_mount->SetJointType(JointType::Fixed);
    left_arm_link->AddChild(left_mount);

    auto* left_tool_robot = Object::New<Robot3D>();
    left_tool_robot->SetName("left_tool");
    left_mount->AddChild(left_tool_robot);

    auto* left_jaw = Object::New<Joint3D>();
    left_jaw->SetName("left_jaw");
    left_jaw->SetJointType(JointType::Revolute);
    left_jaw->SetAxis(Vector3::UnitX());
    left_tool_robot->AddChild(left_jaw);

    auto* left_jaw_mesh = Object::New<MeshInstance3D>();
    left_jaw_mesh->SetName("left_jaw_visual");
    auto box = MakeRef<BoxMesh>();
    box->SetSize({0.5, 0.5, 0.5});
    left_jaw_mesh->SetMesh(box);
    left_jaw->AddChild(left_jaw_mesh);

    auto* right_shoulder = Object::New<Joint3D>();
    right_shoulder->SetName("right_shoulder");
    right_shoulder->SetJointType(JointType::Revolute);
    right_shoulder->SetAxis(Vector3::UnitY());
    right_shoulder->SetPosition({0.0, -0.3, 0.0});
    torso_link->AddChild(right_shoulder);

    auto* right_arm_link = Object::New<Link3D>();
    right_arm_link->SetName("right_arm_link");
    right_shoulder->AddChild(right_arm_link);

    auto* prop_body = Object::New<RigidBody3D>();
    prop_body->SetName("PropBox");
    prop_body->SetPosition({2.0, 0.0, 0.0});
    world->AddChild(prop_body);

    const std::unordered_set<const Node*> empty_sel;

    // 1. SelectedChain hides all handles when nothing, world, robot root, or unrelated prop is selected.
    for (const Node* sel : std::vector<const Node*>{nullptr, world, robot, base_link, prop_body}) {
        std::unordered_set<const Node*> sel_set;
        if (sel != nullptr) {
            sel_set.insert(sel);
        }
        EXPECT_FALSE(EditorViewportRenderer::ShouldShowJointHandle(
                body_joint, JointHandleDisplayMode::SelectedChain, sel, sel_set));
        EXPECT_FALSE(EditorViewportRenderer::ShouldShowJointHandle(
                left_shoulder, JointHandleDisplayMode::SelectedChain, sel, sel_set));
        EXPECT_FALSE(EditorViewportRenderer::ShouldShowJointHandle(
                left_mount, JointHandleDisplayMode::SelectedChain, sel, sel_set));
        EXPECT_FALSE(EditorViewportRenderer::ShouldShowJointHandle(
                left_jaw, JointHandleDisplayMode::SelectedChain, sel, sel_set));
        EXPECT_FALSE(EditorViewportRenderer::ShouldShowJointHandle(
                right_shoulder, JointHandleDisplayMode::SelectedChain, sel, sel_set));
    }

    // 2. Selecting body_joint shows ONLY body_joint (not the 4 descendant arm/tool joints).
    {
        const std::unordered_set<const Node*> sel_set{body_joint};
        EXPECT_TRUE(EditorViewportRenderer::ShouldShowJointHandle(
                body_joint, JointHandleDisplayMode::SelectedChain, body_joint, sel_set));
        EXPECT_FALSE(EditorViewportRenderer::ShouldShowJointHandle(
                left_shoulder, JointHandleDisplayMode::SelectedChain, body_joint, sel_set));
        EXPECT_FALSE(EditorViewportRenderer::ShouldShowJointHandle(
                right_shoulder, JointHandleDisplayMode::SelectedChain, body_joint, sel_set));
    }

    // 3. Selecting a descendant mesh inside a mounted tool shows its entire movable ancestor chain
    //    across the mount boundary, excludes Fixed ancestors, and hides the opposite arm.
    {
        const std::unordered_set<const Node*> sel_set{left_jaw_mesh};
        EXPECT_TRUE(EditorViewportRenderer::ShouldShowJointHandle(
                left_jaw, JointHandleDisplayMode::SelectedChain, left_jaw_mesh, sel_set));
        EXPECT_TRUE(EditorViewportRenderer::ShouldShowJointHandle(
                left_shoulder, JointHandleDisplayMode::SelectedChain, left_jaw_mesh, sel_set));
        EXPECT_TRUE(EditorViewportRenderer::ShouldShowJointHandle(
                body_joint, JointHandleDisplayMode::SelectedChain, left_jaw_mesh, sel_set));
        EXPECT_FALSE(EditorViewportRenderer::ShouldShowJointHandle(
                left_mount, JointHandleDisplayMode::SelectedChain, left_jaw_mesh, sel_set));
        EXPECT_FALSE(EditorViewportRenderer::ShouldShowJointHandle(
                right_shoulder, JointHandleDisplayMode::SelectedChain, left_jaw_mesh, sel_set));
    }

    // 4. Directly selecting a Fixed mount joint focuses on that Fixed joint directly
    //    (without cluttering with ancestor/descendant joints).
    {
        const std::unordered_set<const Node*> sel_set{left_mount};
        EXPECT_TRUE(EditorViewportRenderer::ShouldShowJointHandle(
                left_mount, JointHandleDisplayMode::SelectedChain, left_mount, sel_set));
        EXPECT_FALSE(EditorViewportRenderer::ShouldShowJointHandle(
                left_shoulder, JointHandleDisplayMode::SelectedChain, left_mount, sel_set));
        EXPECT_FALSE(EditorViewportRenderer::ShouldShowJointHandle(
                body_joint, JointHandleDisplayMode::SelectedChain, left_mount, sel_set));
        EXPECT_FALSE(EditorViewportRenderer::ShouldShowJointHandle(
                left_jaw, JointHandleDisplayMode::SelectedChain, left_mount, sel_set));
        EXPECT_FALSE(EditorViewportRenderer::ShouldShowJointHandle(
                right_shoulder, JointHandleDisplayMode::SelectedChain, left_mount, sel_set));
    }

    // 5. Hovered / active motion-target joints remain visible in SelectedChain, All shows everything,
    //    and Hidden hides everything.
    EXPECT_TRUE(EditorViewportRenderer::ShouldShowJointHandle(
            right_shoulder, JointHandleDisplayMode::SelectedChain, nullptr, empty_sel, nullptr, right_shoulder));
    EXPECT_TRUE(EditorViewportRenderer::ShouldShowJointHandle(
            right_shoulder, JointHandleDisplayMode::All, nullptr, empty_sel));
    EXPECT_FALSE(EditorViewportRenderer::ShouldShowJointHandle(
            right_shoulder, JointHandleDisplayMode::Hidden, right_shoulder, {right_shoulder}, right_shoulder, right_shoulder));

    // 6. PickNode parity: hidden joint circles must not hijack clicks over a mesh behind them.
    Camera3D camera;
    camera.SetPerspective(60.0, 0.1, 100.0);
    camera.SetAspect(1.0);
    const ImVec2 vp_pos{0.0f, 0.0f};
    const ImVec2 vp_size{200.0f, 200.0f};
    const ImVec2 vp_center{100.0f, 100.0f};
    camera.SetViewMatrix({0.0, 0.3, 4.0}, {0.0, 0.3, 0.0}, {0.0, 1.0, 0.0});

    // Aim straight at left_jaw_mesh / left_jaw / left_shoulder at (0, 0.3, 0):
    Node* picked_all = renderer.PickNode(
            world, &camera, vp_pos, vp_size, vp_center, nullptr, false, false, JointHandleDisplayMode::All);
    EXPECT_NE(Object::PointerCastTo<Joint3D>(picked_all), nullptr);

    Node* picked_hidden = renderer.PickNode(
            world, &camera, vp_pos, vp_size, vp_center, nullptr, false, false, JointHandleDisplayMode::Hidden);
    EXPECT_EQ(picked_hidden, left_jaw_mesh);

    Node* picked_unselected_chain = renderer.PickNode(
            world, &camera, vp_pos, vp_size, vp_center, nullptr, false, false, JointHandleDisplayMode::SelectedChain);
    EXPECT_EQ(picked_unselected_chain, left_jaw_mesh);

    Node* picked_motion_target = renderer.PickNode(
            world, &camera, vp_pos, vp_size, vp_center, nullptr, false, false,
            JointHandleDisplayMode::SelectedChain, left_jaw);
    EXPECT_EQ(picked_motion_target, left_jaw);

    // 7. SceneView3DPanel defaults to SelectedChain and round-trips mode changes.
    auto* viewport_panel = Object::New<SceneView3DPanel>();
    EXPECT_EQ(viewport_panel->GetJointHandleDisplayMode(), JointHandleDisplayMode::SelectedChain);
    viewport_panel->SetJointHandleDisplayMode(JointHandleDisplayMode::All);
    EXPECT_EQ(viewport_panel->GetJointHandleDisplayMode(), JointHandleDisplayMode::All);
    viewport_panel->SetJointHandleDisplayMode(JointHandleDisplayMode::Hidden);
    EXPECT_EQ(viewport_panel->GetJointHandleDisplayMode(), JointHandleDisplayMode::Hidden);
    Object::Delete(viewport_panel);

    tree->GetRoot()->RemoveChild(world);
    Object::Delete(world);
    tree->Finalize();
    Object::Delete(tree);
}

TEST(TestEditorInteractions, PropertyLabelLayoutPreventsInlineActionOverlap) {
    using namespace gobot;

    // Wide cell: full label fits with gap before right-pinned action icon.
    const auto wide = ImGuiUtilities::ComputePropertyLabelLayout(180.0f, 90.0f, 22.0f, 4.0f, true);
    EXPECT_TRUE(wide.show_action);
    EXPECT_FALSE(wide.label_truncated);
    EXPECT_FLOAT_EQ(wide.label_width, 90.0f);
    EXPECT_FLOAT_EQ(wide.action_x, 158.0f);
    EXPECT_LE(wide.label_width + 4.0f, wide.action_x);

    // Narrow cell with long property name ("inertia_orientation"): truncated strictly left of action icon.
    const auto narrow = ImGuiUtilities::ComputePropertyLabelLayout(110.0f, 145.0f, 22.0f, 4.0f, true);
    EXPECT_TRUE(narrow.show_action);
    EXPECT_TRUE(narrow.label_truncated);
    EXPECT_FLOAT_EQ(narrow.action_x, 88.0f);
    EXPECT_FLOAT_EQ(narrow.label_width, 84.0f);
    EXPECT_LE(narrow.label_width + 4.0f, narrow.action_x);

    // Extreme collapse: available width smaller than action button degrades cleanly without overlap.
    const auto tiny = ImGuiUtilities::ComputePropertyLabelLayout(16.0f, 145.0f, 22.0f, 4.0f, true);
    EXPECT_FALSE(tiny.show_action);
    EXPECT_TRUE(tiny.label_truncated);
    EXPECT_FLOAT_EQ(tiny.label_width, 16.0f);

    // Headless ImGui BeginPropertyGrid smoke test in a narrow window.
    ImGuiContext* imgui_ctx = ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.DisplaySize = ImVec2(400.0f, 300.0f);
    unsigned char* pixels = nullptr;
    int w = 0;
    int h = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &w, &h);

    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
    ImGui::SetNextWindowSize(ImVec2(180.0f, 200.0f));
    ASSERT_TRUE(ImGui::Begin("NarrowPropertyGridTest"));
    ImGuiUtilities::PropertyGridRowOptions opts;
    opts.show_accent_bar = true;
    opts.accent_color = ImVec4(0.24f, 0.62f, 0.98f, 0.95f);
    opts.inline_action_icon = ICON_MDI_RESTORE;
    opts.inline_action_tooltip = "Reset to Default";
    if (ImGuiUtilities::BeginPropertyGrid("inertia_orientation", "Principal inertia orientation", true, opts)) {
        float val = 0.0f;
        ImGui::DragFloat("##val", &val);
        ImGuiUtilities::EndPropertyGrid();
    }
    ImGui::End();
    ImGui::EndFrame();
    ImGui::DestroyContext(imgui_ctx);
}

TEST(TestEditorInteractions, SceneTreeRevealScrollsDeepSelectionAndSeparatesPlayBanner) {
    using namespace gobot;

    // 1. Pure horizontal reveal scroll math.
    {
        float target_x = -1.0f;
        // Already visible shallow row -> no scroll jitter.
        EXPECT_FALSE(SceneEditorPanel::ComputeRevealScrollTargetX(
                24.0f, 140.0f, 0.0f, 260.0f, 20.0f, &target_x));

        // Deep row extending past right viewport edge -> scrolls right without hiding the arrow.
        EXPECT_TRUE(SceneEditorPanel::ComputeRevealScrollTargetX(
                180.0f, 340.0f, 0.0f, 220.0f, 20.0f, &target_x));
        EXPECT_GT(target_x, 0.0f);
        EXPECT_LE(target_x, 160.0f);

        // Selecting a shallow row while scrolled right -> snaps cleanly back to 0.
        EXPECT_TRUE(SceneEditorPanel::ComputeRevealScrollTargetX(
                24.0f, 140.0f, 140.0f, 220.0f, 20.0f, &target_x));
        EXPECT_FLOAT_EQ(target_x, 0.0f);
    }

    // 2. Headless ImGui deep hierarchy auto-reveal (vertical + horizontal scroll) and Play banner.
    ProjectSettings settings;
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;

    Node* world = editor->GetEditedSceneRoot();
    ASSERT_NE(world, nullptr);

    // Add many siblings above the deep chain so the deep leaf is off-screen vertically too.
    for (int i = 0; i < 25; ++i) {
        auto* filler = Object::New<Node3D>();
        filler->SetName("filler_prop_" + std::to_string(i));
        world->AddChild(filler);
    }

    Node* cursor = world;
    for (int depth = 0; depth < 14; ++depth) {
        auto* link = Object::New<Node3D>();
        link->SetName("kinematic_chain_node_level_" + std::to_string(depth));
        cursor->AddChild(link);
        cursor = link;
    }
    Node* deep_leaf = cursor;

    {
        auto* panel = Object::New<SceneEditorPanel>();
        ImGuiIO& io = ImGui::GetIO();
        io.DisplaySize = ImVec2(800.0f, 600.0f);
        unsigned char* pixels = nullptr;
        int w = 0;
        int h = 0;
        io.Fonts->GetTexDataAsRGBA32(&pixels, &w, &h);

        auto render_tree_frame = [&](float* out_scroll_x, float* out_scroll_y) {
            ImGui::NewFrame();
            ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
            ImGui::SetNextWindowSize(ImVec2(220.0f, 200.0f));
            panel->OnImGui();
            ImGuiContext& g = *GImGui;
            for (::ImGuiWindow* win : g.Windows) {
                if (win != nullptr && std::string(win->Name).find("/Nodes_") != std::string::npos) {
                    if (out_scroll_x != nullptr) *out_scroll_x = win->Scroll.x;
                    if (out_scroll_y != nullptr) *out_scroll_y = win->Scroll.y;
                    break;
                }
            }
            ImGui::EndFrame();
        };

        float scroll_x = 0.0f;
        float scroll_y = 0.0f;
        editor->SetSelected(world);
        render_tree_frame(&scroll_x, &scroll_y);
        render_tree_frame(&scroll_x, &scroll_y);
        EXPECT_FLOAT_EQ(scroll_x, 0.0f);

        // Select deep off-screen leaf: Frame 1 expands & targets scroll, Frame 2 applies ScrollX & ScrollY.
        editor->SetSelected(deep_leaf);
        render_tree_frame(&scroll_x, &scroll_y);
        render_tree_frame(&scroll_x, &scroll_y);
        EXPECT_GT(scroll_y, 0.0f);
        EXPECT_GT(scroll_x, 0.0f);

        // Deep leaf retains readable name width and non-overlapping right action slot.
        SceneTreeRowLayout deep_layout{};
        ASSERT_TRUE(panel->TryGetLastRenderedNodeRowLayout(deep_leaf->GetInstanceId(), &deep_layout));
        EXPECT_GE(deep_layout.name_width, 80.0f);
        EXPECT_LT(deep_layout.content_end_x, deep_layout.actions_left_x);

        // Returning selection to root snaps horizontal scroll cleanly back to 0.
        editor->SetSelected(world);
        render_tree_frame(&scroll_x, &scroll_y);
        render_tree_frame(&scroll_x, &scroll_y);
        EXPECT_FLOAT_EQ(scroll_x, 0.0f);

        Object::Delete(panel);
    }

    Object::Delete(editor);
    tree->Finalize();
    Object::Delete(tree);
}

TEST(TestEditorInteractions, QuaternionEditorPrecisionAndAdaptiveLayout) {
    using namespace gobot;

    // 1. Verify robotics-grade default precision, drag speed, and no-round flags.
    EXPECT_STREQ(EditorPropertyQuaternion::kDefaultDisplayFormat, "%.4f");
    EXPECT_FLOAT_EQ(EditorPropertyQuaternion::kDefaultDragSpeed, 0.001f);
    EXPECT_NE(EditorPropertyQuaternion::kDefaultDragFlags & ImGuiSliderFlags_AlwaysClamp, 0);
    EXPECT_NE(EditorPropertyQuaternion::kDefaultDragFlags & ImGuiSliderFlags_NoRoundToFormat, 0);

    // 2. Verify adaptive 4-col / 2x2 / 1x4 layout guarantees unclipped "%.4f" display width.
    constexpr float kBtnW = 26.0f;
    constexpr float kMinValW = 64.0f;
    constexpr float kGap = 4.0f;
    {
        const auto wide = EditorPropertyQuaternion::ComputeFieldLayout(420.0f, kBtnW, kMinValW, kGap);
        EXPECT_EQ(wide.columns, 4);
        EXPECT_GE(wide.input_width, kMinValW);
        EXPECT_LE(4.0f * (wide.button_width + wide.input_width) + 3.0f * kGap, 420.0f + 0.01f);

        const auto standard = EditorPropertyQuaternion::ComputeFieldLayout(250.0f, kBtnW, kMinValW, kGap);
        EXPECT_EQ(standard.columns, 2);
        EXPECT_GE(standard.input_width, kMinValW);
        EXPECT_LE(2.0f * (standard.button_width + standard.input_width) + kGap, 250.0f + 0.01f);

        const auto narrow = EditorPropertyQuaternion::ComputeFieldLayout(140.0f, kBtnW, kMinValW, kGap);
        EXPECT_EQ(narrow.columns, 1);
        EXPECT_FLOAT_EQ(narrow.input_width, 140.0f - kBtnW);
    }

    // 3. Headless ImGui verification on Link3D::inertia_orientation (double-precision Quaternion):
    //    - 2x2 layout at default Inspector width, 4x1 at wide width.
    //    - Fine drag uses 0.001 step without rounding to display precision (ImGuiSliderFlags_NoRoundToFormat).
    //    - Ctrl+Click exact typing preserves full >4-decimal precision without float truncation.
    auto* link = Object::New<Link3D>();
    link->SetName("precision_link");
    // Choose a unit quaternion whose qx sits well away from any 1e-4 rounding grid point.
    const Quaternion initial_q = Quaternion(0.98, 0.12345678, 0.05432109, -0.09876543).normalized();
    link->SetInertiaOrientation(initial_q);

    Variant link_variant(link);
    VariantCache cache(link_variant);
    const Property prop = cache.type.get_property("inertia_orientation");
    ASSERT_TRUE(prop.is_valid());
    auto model = std::make_unique<PropertyDataModel>(cache, prop);
    const TypeCategory quat_category =
            std::is_same_v<Quaternion::Scalar, double> ? TypeCategory::Quaterniond : TypeCategory::Quaternionf;
    auto* quat_editor = Object::New<EditorPropertyQuaternion>(quat_category, std::move(model));

    ImGuiContext* imgui_ctx = ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.DisplaySize = ImVec2(800.0f, 600.0f);
    unsigned char* pixels = nullptr;
    int font_w = 0;
    int font_h = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &font_w, &font_h);

    auto draw_in_width = [&](float win_w, ImVec2* out_qx_center) {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(win_w, 240.0f));
        ASSERT_TRUE(ImGui::Begin("QuaternionInspectorTest"));
        const ImVec2 content_start = ImGui::GetCursorScreenPos();
        const float frame_h = ImGui::GetFrameHeight();
        quat_editor->OnImGuiContent();
        if (out_qx_center != nullptr) {
            const auto layout = quat_editor->GetLastFieldLayout();
            *out_qx_center = ImVec2(
                    content_start.x + layout.button_width + layout.input_width * 0.5f,
                    content_start.y + frame_h * 0.5f);
        }
        ImGui::End();
        ImGui::EndFrame();
    };

    // Default Inspector value-column width (~250px inside ~266px window) -> 2x2 grid with comfortable width.
    ImVec2 qx_center{};
    draw_in_width(266.0f, &qx_center);
    EXPECT_EQ(quat_editor->GetLastFieldLayout().columns, 2);
    EXPECT_GE(quat_editor->GetLastFieldLayout().input_width, 75.0f);

    // Wide Inspector value-column width (~520px) -> 4-column single row.
    draw_in_width(520.0f, nullptr);
    EXPECT_EQ(quat_editor->GetLastFieldLayout().columns, 4);

    // Switch back to default 266px width and perform a 5-pixel horizontal drag on qx
    // (past ImGui's MouseDragThreshold * 0.5 = 3 px).
    draw_in_width(266.0f, &qx_center);
    io.MousePos = qx_center;
    draw_in_width(266.0f, nullptr);
    io.MouseDown[0] = true;
    draw_in_width(266.0f, nullptr);

    constexpr float kDragPixels = 5.0f;
    io.MousePos = ImVec2(qx_center.x + kDragPixels, qx_center.y);
    draw_in_width(266.0f, nullptr);
    io.MouseDown[0] = false;
    draw_in_width(266.0f, nullptr);

    const Quaternion after_drag = link->GetInertiaOrientation();
    const double expected_delta = static_cast<double>(kDragPixels * EditorPropertyQuaternion::kDefaultDragSpeed);
    Quaternion expected_unrounded = initial_q;
    expected_unrounded.x() += static_cast<Quaternion::Scalar>(expected_delta);
    expected_unrounded.normalize();
    Quaternion expected_rounded_4 = initial_q;
    expected_rounded_4.x() = static_cast<Quaternion::Scalar>(
            std::round((static_cast<double>(initial_q.x()) + expected_delta) * 10000.0) / 10000.0);
    expected_rounded_4.normalize();

    // 5 px drag at speed 0.001f produces an unrounded ~0.005 adjustment (not rounded to %.4f, not 0.5).
    EXPECT_NEAR(after_drag.x(), expected_unrounded.x(), 1e-6);
    EXPECT_GT(std::abs(after_drag.x() - expected_rounded_4.x()), 1e-5);
    EXPECT_NEAR(after_drag.norm(), 1.0, 1e-12);

    // Verify exact numeric input via Ctrl+Click + typing an 8-decimal value without float truncation.
    const Quaternion before_input = link->GetInertiaOrientation();
    io.MousePos = qx_center;
    io.AddKeyEvent(ImGuiMod_Ctrl, true);
    io.MouseDown[0] = true;
    draw_in_width(266.0f, nullptr);
    io.MouseDown[0] = false;
    io.AddKeyEvent(ImGuiMod_Ctrl, false);
    io.AddInputCharactersUTF8("0.12345678");
    io.AddKeyEvent(ImGuiKey_Enter, true);
    draw_in_width(266.0f, nullptr);
    io.AddKeyEvent(ImGuiKey_Enter, false);
    draw_in_width(266.0f, nullptr);

    Quaternion expected_after_input = before_input;
    expected_after_input.x() = static_cast<Quaternion::Scalar>(0.12345678);
    expected_after_input.normalize();
    const Quaternion after_input = link->GetInertiaOrientation();
    const double input_tol = std::is_same_v<Quaternion::Scalar, double> ? 1e-10 : 1e-6;
    EXPECT_NEAR(after_input.x(), expected_after_input.x(), input_tol);
    EXPECT_NEAR(after_input.y(), expected_after_input.y(), input_tol);
    EXPECT_NEAR(after_input.z(), expected_after_input.z(), input_tol);
    EXPECT_NEAR(after_input.w(), expected_after_input.w(), input_tol);

    ImGui::DestroyContext(imgui_ctx);
    Object::Delete(quat_editor);
    Object::Delete(link);
}

TEST(TestEditorInteractions, s46b_import_robot_marks_dirty_baseline_and_failure_preserves_scene) {
    using namespace gobot;

    const std::filesystem::path project_dir =
            std::filesystem::temp_directory_path() / "gobot_s46b_import_robot_dirty";
    std::error_code ec;
    std::filesystem::remove_all(project_dir, ec);
    std::filesystem::create_directories(project_dir, ec);
    ASSERT_FALSE(ec);

    struct ScopedCleanup {
        std::filesystem::path dir;
        Ref<ResourceFormatSaverScene> scene_saver;
        Ref<ResourceFormatLoaderScene> scene_loader;
        Ref<ResourceFormatLoaderURDF> urdf_loader;
        ~ScopedCleanup() {
            if (urdf_loader.IsValid()) ResourceLoader::RemoveResourceFormatLoader(urdf_loader);
            if (scene_loader.IsValid()) ResourceLoader::RemoveResourceFormatLoader(scene_loader);
            if (scene_saver.IsValid()) ResourceSaver::RemoveResourceFormatSaver(scene_saver);
            std::error_code rm_ec;
            std::filesystem::remove_all(dir, rm_ec);
        }
    } cleanup{project_dir, {}, {}, {}};

    cleanup.scene_saver = MakeRef<ResourceFormatSaverScene>();
    cleanup.scene_loader = MakeRef<ResourceFormatLoaderScene>();
    cleanup.urdf_loader = MakeRef<ResourceFormatLoaderURDF>();
    ResourceSaver::AddResourceFormatSaver(cleanup.scene_saver);
    ResourceLoader::AddResourceFormatLoader(cleanup.scene_loader);
    ResourceLoader::AddResourceFormatLoader(cleanup.urdf_loader);

    const std::filesystem::path urdf_file = project_dir / "imported_arm.urdf";
    {
        std::ofstream ofs(urdf_file);
        ASSERT_TRUE(ofs.is_open());
        ofs << R"XML(<?xml version="1.0"?>
<robot name="imported_arm">
  <link name="base_link">
    <inertial>
      <mass value="1.0"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/>
    </inertial>
  </link>
  <link name="arm_link">
    <inertial>
      <mass value="0.5"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/>
    </inertial>
  </link>
  <joint name="joint1" type="revolute">
    <parent link="base_link"/>
    <child link="arm_link"/>
    <origin xyz="0 0 0.2" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-1.5" upper="1.5" effort="10" velocity="2"/>
  </joint>
</robot>
)XML";
    }

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(project_dir.string()));
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    tree->GetRoot()->AddChild(editor);

    auto* context = editor->GetEngineContext();
    ASSERT_NE(context, nullptr);

    // 1. Prepare a clean saved scene with an anchor node and an existing undoable command.
    auto* anchor = Object::New<Node3D>();
    anchor->SetName("OriginalAnchor");
    ASSERT_TRUE(context->ExecuteSceneCommand(std::make_unique<AddChildNodeCommand>(
            editor->GetEditedSceneRoot()->GetInstanceId(), anchor->GetInstanceId(), true)));
    ASSERT_TRUE(editor->SaveEditedScene("res://original_scene.jscn"));
    ASSERT_TRUE(editor->OpenSceneFromPath("res://original_scene.jscn"));
    ASSERT_TRUE(context->ExecuteSceneCommand(std::make_unique<RenameNodeCommand>(
            editor->GetEditedSceneRoot()->GetNodeOrNull(NodePath("OriginalAnchor"))->GetInstanceId(),
            "OriginalAnchorRenamed")));
    ASSERT_TRUE(editor->SaveCurrentScene());
    ASSERT_FALSE(editor->IsSceneDirty());
    ASSERT_TRUE(context->CanUndoSceneCommand());

    const ObjectID orig_root_id = editor->GetEditedSceneRoot()->GetInstanceId();
    const std::uint64_t orig_version = editor->GetSceneChangeVersion();
    const std::string orig_path = editor->GetCurrentScenePath();

    // 2. Empty/cancelled path and nonexistent URDF path MUST NOT pollute original scene.
    editor->RequestImportSceneFromPath("");
    EXPECT_EQ(editor->GetEditedSceneRoot()->GetInstanceId(), orig_root_id);
    EXPECT_FALSE(editor->IsSceneDirty());
    EXPECT_EQ(editor->GetSceneChangeVersion(), orig_version);
    EXPECT_EQ(editor->GetCurrentScenePath(), orig_path);
    EXPECT_TRUE(context->CanUndoSceneCommand());

    editor->RequestImportSceneFromPath("res://does_not_exist.urdf");
    EXPECT_EQ(editor->GetEditedSceneRoot()->GetInstanceId(), orig_root_id);
    EXPECT_NE(editor->GetEditedSceneRoot()->GetNodeOrNull(NodePath("OriginalAnchorRenamed")), nullptr);
    EXPECT_FALSE(editor->IsSceneDirty());
    EXPECT_EQ(editor->GetSceneChangeVersion(), orig_version);
    EXPECT_EQ(editor->GetCurrentScenePath(), orig_path);
    EXPECT_TRUE(context->CanUndoSceneCommand());
    EXPECT_TRUE(editor->GetAuthoringStatusNotice().active);
    EXPECT_TRUE(editor->GetAuthoringStatusNotice().is_error);

    // In-memory drop import failure also leaves original scene clean and undo stack untouched.
    std::string drop_err;
    EXPECT_FALSE(editor->ImportRobotModelToEditedSceneAtTransform(
            "res://does_not_exist.urdf", editor->GetEditedSceneRoot(), Affine3::Identity(), false, &drop_err));
    EXPECT_FALSE(drop_err.empty());
    EXPECT_FALSE(editor->IsSceneDirty());
    EXPECT_EQ(editor->GetSceneChangeVersion(), orig_version);

    // 3. Valid RequestImportSceneFromPath marks the newly imported scene dirty with a clean
    //    empty undo history, stays dirty after edit+undo, and clears only on explicit save.
    editor->RequestImportSceneFromPath("res://imported_arm.urdf");
    EXPECT_TRUE(editor->IsSceneDirty());
    EXPECT_EQ(editor->GetCurrentScenePath(), "res://imported_arm.jscn");
    EXPECT_NE(editor->GetSceneViewTitle().find("(*)"), std::string::npos);
    EXPECT_FALSE(context->CanUndoSceneCommand());
    EXPECT_FALSE(context->CanRedoSceneCommand());
    auto* imported_robot = Object::PointerCastTo<Robot3D>(editor->GetEditedSceneRoot());
    ASSERT_NE(imported_robot, nullptr);

    ASSERT_TRUE(context->ExecuteSceneCommand(std::make_unique<SetNodePropertyCommand>(
            imported_robot->GetInstanceId(), "position", Variant(Vector3(1.0, 0.0, 0.0)))));
    EXPECT_TRUE(editor->IsSceneDirty());
    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_TRUE(editor->IsSceneDirty());

    // Requesting another import while dirty defers behind unsaved-changes confirmation and keeps scene intact.
    const ObjectID imported_root_id = editor->GetEditedSceneRoot()->GetInstanceId();
    editor->RequestImportSceneFromPath("res://original_scene.jscn");
    EXPECT_EQ(editor->GetEditedSceneRoot()->GetInstanceId(), imported_root_id);
    EXPECT_TRUE(editor->IsSceneDirty());

    // Saving clears dirty state; subsequent edit + undo returns cleanly to saved state.
    ASSERT_TRUE(editor->SaveCurrentScene());
    EXPECT_FALSE(editor->IsSceneDirty());
    EXPECT_EQ(editor->GetSceneViewTitle().find("(*)"), std::string::npos);
    ASSERT_TRUE(context->ExecuteSceneCommand(std::make_unique<SetNodePropertyCommand>(
            imported_robot->GetInstanceId(), "position", Variant(Vector3(2.0, 0.0, 0.0)))));
    EXPECT_TRUE(editor->IsSceneDirty());
    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_FALSE(editor->IsSceneDirty());

    tree->Finalize();
    Object::Delete(tree);
}

TEST(TestEditorInteractions, s46b_robot_mode_edit_transaction_undo_redo_and_play_isolation) {
    using namespace gobot;

    const std::filesystem::path project_dir =
            std::filesystem::temp_directory_path() / "gobot_s46b_robot_mode_tx";
    std::error_code ec;
    std::filesystem::remove_all(project_dir, ec);
    std::filesystem::create_directories(project_dir, ec);
    ASSERT_FALSE(ec);

    struct ScopedCleanup {
        std::filesystem::path dir;
        Ref<ResourceFormatSaverScene> scene_saver;
        Ref<ResourceFormatLoaderScene> scene_loader;
        ~ScopedCleanup() {
            if (scene_loader.IsValid()) ResourceLoader::RemoveResourceFormatLoader(scene_loader);
            if (scene_saver.IsValid()) ResourceSaver::RemoveResourceFormatSaver(scene_saver);
            std::error_code rm_ec;
            std::filesystem::remove_all(dir, rm_ec);
        }
    } cleanup{project_dir, {}, {}};

    cleanup.scene_saver = MakeRef<ResourceFormatSaverScene>();
    cleanup.scene_loader = MakeRef<ResourceFormatLoaderScene>();
    ResourceSaver::AddResourceFormatSaver(cleanup.scene_saver);
    ResourceLoader::AddResourceFormatLoader(cleanup.scene_loader);

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(project_dir.string()));
    Input input;
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    tree->GetRoot()->AddChild(editor);

    auto* context = editor->GetEngineContext();
    ASSERT_NE(context, nullptr);

    auto make_authored_robot = [](const std::string& name) -> Robot3D* {
        auto* bot = Object::New<Robot3D>();
        bot->SetName(name);
        bot->SetMode(RobotMode::Assembly);
        auto* base = Object::New<Link3D>();
        base->SetName("base");
        bot->AddChild(base);
        auto* slider = Object::New<Joint3D>();
        slider->SetName("slider");
        slider->SetJointType(JointType::Prismatic);
        slider->SetParentLink("base");
        slider->SetChildLink("carriage");
        slider->SetAxis(Vector3(1.0, 0.0, 0.0));
        slider->SetLowerLimit(static_cast<RealType>(0.0));
        slider->SetUpperLimit(static_cast<RealType>(5.0));
        base->AddChild(slider);
        auto* carriage = Object::New<Link3D>();
        carriage->SetName("carriage");
        carriage->SetPosition(Vector3(1.0, 0.0, 0.0));
        carriage->SetHasInertial(true);
        carriage->SetMass(static_cast<RealType>(1.0));
        carriage->SetInertiaDiagonal(Vector3(0.05, 0.05, 0.05));
        slider->AddChild(carriage);
        return bot;
    };

    // Save a modular robot asset so we also test scene-instance property override authoring for mode.
    {
        auto* asset_bot = make_authored_robot("ModularBot");
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(asset_bot));
        ASSERT_TRUE(ResourceSaver::Save(packed, "res://modular_bot.jscn"));
        Object::Delete(asset_bot);
    }

    auto* local_bot = make_authored_robot("LocalBot");
    editor->GetEditedSceneRoot()->AddChild(local_bot);
    ASSERT_TRUE(editor->AddSceneToEditedScene("res://modular_bot.jscn"));
    ASSERT_TRUE(editor->SaveEditedScene("res://mode_workcell.jscn"));
    ASSERT_TRUE(editor->OpenSceneFromPath("res://mode_workcell.jscn"));

    auto* bot = Object::PointerCastTo<Robot3D>(
            editor->GetEditedSceneRoot()->GetNodeOrNull(NodePath("LocalBot")));
    auto* slider = Object::PointerCastTo<Joint3D>(
            editor->GetEditedSceneRoot()->GetNodeOrNull(NodePath("LocalBot/base/slider")));
    auto* carriage = Object::PointerCastTo<Link3D>(
            editor->GetEditedSceneRoot()->GetNodeOrNull(NodePath("LocalBot/base/slider/carriage")));
    auto* inst_bot = Object::PointerCastTo<Robot3D>(
            editor->GetEditedSceneRoot()->GetNodeOrNull(NodePath("ModularBot")));
    ASSERT_NE(bot, nullptr);
    ASSERT_NE(slider, nullptr);
    ASSERT_NE(carriage, nullptr);
    ASSERT_NE(inst_bot, nullptr);
    ASSERT_EQ(bot->GetMode(), RobotMode::Assembly);
    ASSERT_EQ(inst_bot->GetMode(), RobotMode::Assembly);
    ASSERT_FALSE(editor->IsSceneDirty());

    // 1. Selecting the already-active mode is a clean no-op (no spurious dirty or Undo entry).
    const std::uint64_t clean_version = editor->GetSceneChangeVersion();
    EXPECT_TRUE(editor->SetRobotMode(bot, RobotMode::Assembly));
    EXPECT_FALSE(editor->IsSceneDirty());
    EXPECT_EQ(editor->GetSceneChangeVersion(), clean_version);
    EXPECT_FALSE(context->CanUndoSceneCommand());

    // 2. Switching Assembly -> Motion -> pose joint -> Assembly routes through SceneCommandStack
    //    and restores kinematic state and dirty flag cleanly across Undo/Redo.
    ASSERT_TRUE(editor->SetRobotMode(bot, RobotMode::Motion));
    EXPECT_EQ(bot->GetMode(), RobotMode::Motion);
    EXPECT_TRUE(editor->IsSceneDirty());
    EXPECT_GT(editor->GetSceneChangeVersion(), clean_version);
    EXPECT_TRUE(context->CanUndoSceneCommand());
    EXPECT_EQ(context->GetUndoSceneCommandName(), "Set Robot Mode (Motion)");

    ASSERT_TRUE(context->ExecuteSceneCommand(std::make_unique<SetNodePropertyCommand>(
            slider->GetInstanceId(), "joint_position", Variant(static_cast<RealType>(2.0)))));
    EXPECT_TRUE(carriage->GetPosition().isApprox(Vector3(3.0, 0.0, 0.0), 1.0e-5));

    ASSERT_TRUE(editor->SetRobotMode(bot, RobotMode::Assembly));
    EXPECT_EQ(bot->GetMode(), RobotMode::Assembly);
    EXPECT_EQ(context->GetUndoSceneCommandName(), "Set Robot Mode (Assembly)");
    EXPECT_TRUE(carriage->GetPosition().isApprox(Vector3(1.0, 0.0, 0.0), 1.0e-5));

    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_EQ(bot->GetMode(), RobotMode::Motion);
    EXPECT_TRUE(carriage->GetPosition().isApprox(Vector3(3.0, 0.0, 0.0), 1.0e-5));

    ASSERT_TRUE(context->UndoSceneCommand());
    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_EQ(bot->GetMode(), RobotMode::Assembly);
    EXPECT_FALSE(editor->IsSceneDirty());

    // 3. Redo + save + reopen confirms persisted mode round-trips cleanly.
    ASSERT_TRUE(context->RedoSceneCommand());
    EXPECT_EQ(bot->GetMode(), RobotMode::Motion);
    EXPECT_TRUE(editor->IsSceneDirty());
    ASSERT_TRUE(editor->SaveCurrentScene());
    ASSERT_TRUE(editor->OpenSceneFromPath("res://mode_workcell.jscn"));
    bot = Object::PointerCastTo<Robot3D>(
            editor->GetEditedSceneRoot()->GetNodeOrNull(NodePath("LocalBot")));
    inst_bot = Object::PointerCastTo<Robot3D>(
            editor->GetEditedSceneRoot()->GetNodeOrNull(NodePath("ModularBot")));
    ASSERT_NE(bot, nullptr);
    ASSERT_NE(inst_bot, nullptr);
    EXPECT_EQ(bot->GetMode(), RobotMode::Motion);

    // 4. Linked scene-instance Robot3D mode edit authors a PropertyOverride and Undo removes it cleanly.
    ASSERT_FALSE(editor->IsSceneDirty());
    ASSERT_TRUE(editor->SetRobotMode(inst_bot, RobotMode::Motion));
    EXPECT_EQ(inst_bot->GetMode(), RobotMode::Motion);
    EXPECT_TRUE(inst_bot->HasPropertyOverride(NodePath("."), "mode"));
    EXPECT_TRUE(editor->IsSceneDirty());
    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_EQ(inst_bot->GetMode(), RobotMode::Assembly);
    EXPECT_FALSE(inst_bot->HasPropertyOverride(NodePath("."), "mode"));
    EXPECT_FALSE(editor->IsSceneDirty());

    // 5. Play Mode isolation: runtime automatic Motion activation on an Assembly robot NEVER
    //    marks the edited scene dirty or touches Undo/Redo, and SetRobotMode rejects Play writes.
    ASSERT_TRUE(editor->SetRobotMode(bot, RobotMode::Assembly));
    ASSERT_TRUE(editor->SaveCurrentScene());
    ASSERT_TRUE(editor->OpenSceneFromPath("res://mode_workcell.jscn"));
    bot = Object::PointerCastTo<Robot3D>(
            editor->GetEditedSceneRoot()->GetNodeOrNull(NodePath("LocalBot")));
    ASSERT_NE(bot, nullptr);
    ASSERT_EQ(bot->GetMode(), RobotMode::Assembly);
    ASSERT_FALSE(editor->IsSceneDirty());
    ASSERT_FALSE(context->CanUndoSceneCommand());
    ASSERT_FALSE(context->CanRedoSceneCommand());
    const std::uint64_t pre_play_version = editor->GetSceneChangeVersion();

    ScenePlayStartOptions opts;
    opts.run_node_scripts = false;
    opts.override_backend = PhysicsBackendType::Null;
    ASSERT_TRUE(editor->PlayScene(opts)) << editor->GetScenePlaySessionLastError();
    auto* rt_bot = Object::PointerCastTo<Robot3D>(
            editor->GetActiveSceneRoot()->GetNodeOrNull(NodePath("LocalBot")));
    ASSERT_NE(rt_bot, nullptr);
    EXPECT_EQ(rt_bot->GetMode(), RobotMode::Motion);
    EXPECT_EQ(bot->GetMode(), RobotMode::Assembly);
    EXPECT_FALSE(editor->SetRobotMode(bot, RobotMode::Motion));
    EXPECT_FALSE(editor->SetRobotMode(rt_bot, RobotMode::Assembly));

    ASSERT_EQ(editor->ResetScenePlaySessionWithStatus(), ScenePlayResetResult::Completed);
    rt_bot = Object::PointerCastTo<Robot3D>(
            editor->GetActiveSceneRoot()->GetNodeOrNull(NodePath("LocalBot")));
    ASSERT_NE(rt_bot, nullptr);
    EXPECT_EQ(rt_bot->GetMode(), RobotMode::Motion);
    ASSERT_TRUE(editor->StopScene());

    EXPECT_EQ(bot->GetMode(), RobotMode::Assembly);
    EXPECT_FALSE(editor->IsSceneDirty());
    EXPECT_EQ(editor->GetSceneChangeVersion(), pre_play_version);
    EXPECT_FALSE(context->CanUndoSceneCommand());
    EXPECT_FALSE(context->CanRedoSceneCommand());

    tree->Finalize();
    Object::Delete(tree);
}

TEST(TestEditorInteractions, s47a2_editor_export_flattened_snapshot_rejects_identity_conflicts_preserving_file_and_edit_state) {
    using namespace gobot;

    const auto tmp_dir = std::filesystem::temp_directory_path() / "gobot_s47a2_editor_flat_conflict_test";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(tmp_dir.string()));
    RenderServer render_server;
    SimulationServer simulation;
    ResourceSaver saver;
    ResourceLoader loader;
    auto scene_saver = MakeRef<ResourceFormatSaverScene>();
    auto scene_loader = MakeRef<ResourceFormatLoaderScene>();
    ResourceSaver::AddResourceFormatSaver(scene_saver);
    ResourceLoader::AddResourceFormatLoader(scene_loader);
    struct SceneFormatCleanup {
        Ref<ResourceFormatSaverScene> saver;
        Ref<ResourceFormatLoaderScene> loader;
        std::filesystem::path dir;
        ~SceneFormatCleanup() {
            ResourceSaver::RemoveResourceFormatSaver(saver);
            ResourceLoader::RemoveResourceFormatLoader(loader);
            std::error_code cleanup_ec;
            std::filesystem::remove_all(dir, cleanup_ec);
        }
    } cleanup{scene_saver, scene_loader, tmp_dir};

    const std::string tool_path = "res://s47a2_tool.jscn";
    const std::string world_path = "res://s47a2_workcell.jscn";
    const std::string snapshot_path = "res://s47a2_snapshot.jscn";

    // 1. Author a reusable tool scene with child stable_ids and a workcell mounting it twice.
    {
        auto* tool = Object::New<Node3D>();
        tool->SetName("SharedTool");
        auto* palm = Object::New<Link3D>();
        palm->SetName("palm");
        palm->SetStableId("palm");
        auto* tip = Object::New<Node3D>();
        tip->SetName("tip_pad");
        tip->SetStableId("tip_pad");
        palm->AddChild(tip);
        tool->AddChild(palm);

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(tool));
        ASSERT_TRUE(ResourceSaver::Save(packed, tool_path));
        Object::Delete(tool);
    }
    {
        Ref<PackedScene> tool_asset = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(tool_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
        ASSERT_TRUE(tool_asset.IsValid());

        auto* world = Object::New<Node3D>();
        world->SetName("Workcell");
        world->SetStableId("workcell");

        Node* left = tool_asset->Instantiate();
        ASSERT_NE(left, nullptr);
        left->SetName("LeftTool");
        left->SetSceneInstance(tool_asset);
        left->SetStableId("left_tool");
        ASSERT_TRUE(left->SetPropertyOverride(NodePath("."), "stable_id", Variant(std::string("left_tool"))));
        world->AddChild(left);

        Node* right = tool_asset->Instantiate();
        ASSERT_NE(right, nullptr);
        right->SetName("RightTool");
        right->SetSceneInstance(tool_asset);
        right->SetStableId("right_tool");
        ASSERT_TRUE(right->SetPropertyOverride(NodePath("."), "stable_id", Variant(std::string("right_tool"))));
        world->AddChild(right);

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(world, PackedScene::PackMode::Authoring));
        ASSERT_TRUE(ResourceSaver::Save(packed, world_path));
        Object::Delete(world);
    }

    const std::string sentinel = "PREEXISTING_SNAPSHOT_BYTES_MUST_NOT_CHANGE\n";
    {
        std::ofstream out(settings.GlobalizePath(snapshot_path), std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(out.is_open());
        out.write(sentinel.data(), static_cast<std::streamsize>(sentinel.size()));
    }
    auto read_bytes = [&](const std::string& res_path) -> std::string {
        std::ifstream in(settings.GlobalizePath(res_path), std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    };

    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    ImGui::GetIO().IniFilename = nullptr;
    tree->GetRoot()->AddChild(editor);

    ASSERT_TRUE(editor->OpenSceneFromPath(world_path));
    EngineContext* context = editor->GetEngineContext();
    ASSERT_NE(context, nullptr);
    Node* world = editor->GetEditedSceneRoot();
    ASSERT_NE(world, nullptr);
    auto* left_tool = Object::PointerCastTo<Node3D>(world->GetNodeOrNull(NodePath("LeftTool")));
    auto* right_tool = Object::PointerCastTo<Node3D>(world->GetNodeOrNull(NodePath("RightTool")));
    Node* left_palm = world->GetNodeOrNull(NodePath("LeftTool/palm"));
    Node* right_palm = world->GetNodeOrNull(NodePath("RightTool/palm"));
    ASSERT_NE(left_tool, nullptr);
    ASSERT_NE(right_tool, nullptr);
    ASSERT_NE(left_palm, nullptr);
    ASSERT_NE(right_palm, nullptr);

    // 2. Clean-scene conflict rejection: target file bytes, dirty flag, Undo/Redo stack, and live IDs unchanged.
    ASSERT_FALSE(editor->IsSceneDirty());
    ASSERT_FALSE(context->CanUndoSceneCommand());
    ASSERT_FALSE(context->CanRedoSceneCommand());
    const std::uint64_t clean_change_ver = editor->GetSceneChangeVersion();
    const std::size_t clean_cmd_ver = context->GetSceneCommandVersion();
    {
        FlattenedExportReport report;
        EXPECT_FALSE(editor->ExportFlattenedSnapshot(snapshot_path, &report));
        EXPECT_TRUE(report.HasIdentityConflicts());
        ASSERT_EQ(report.identity_conflicts.size(), 2u);
        EXPECT_NE(report.error.find("palm"), std::string::npos) << report.error;
        EXPECT_NE(report.error.find("/Workcell/LeftTool/palm"), std::string::npos) << report.error;
        EXPECT_NE(report.error.find("/Workcell/RightTool/palm"), std::string::npos) << report.error;
        EXPECT_NE(report.error.find("tip_pad"), std::string::npos) << report.error;
        EXPECT_EQ(read_bytes(snapshot_path), sentinel);
        EXPECT_FALSE(editor->IsSceneDirty());
        EXPECT_EQ(editor->GetCurrentScenePath(), world_path);
        EXPECT_EQ(editor->GetSceneChangeVersion(), clean_change_ver);
        EXPECT_EQ(context->GetSceneCommandVersion(), clean_cmd_ver);
        EXPECT_FALSE(context->CanUndoSceneCommand());
        EXPECT_FALSE(context->CanRedoSceneCommand());
        EXPECT_EQ(left_palm->GetStableId(), "palm");
        EXPECT_EQ(right_palm->GetStableId(), "palm");
        EXPECT_TRUE(left_tool->GetSceneInstance().IsValid());
        EXPECT_TRUE(right_tool->GetSceneInstance().IsValid());
    }

    // 3. Dirty-scene with active Undo AND Redo entries: failed export must leave all editor state untouched.
    ASSERT_TRUE(context->ExecuteSceneCommand(
            std::make_unique<SetNodePropertyCommand>(
                    left_tool->GetInstanceId(), "position", Variant(Vector3(1.0, 0.0, 0.0)), false, "Move LeftTool")));
    ASSERT_TRUE(context->ExecuteSceneCommand(
            std::make_unique<SetNodePropertyCommand>(
                    right_tool->GetInstanceId(), "position", Variant(Vector3(-1.0, 0.0, 0.0)), false, "Move RightTool")));
    ASSERT_TRUE(context->UndoSceneCommand());
    ASSERT_TRUE(editor->IsSceneDirty());
    ASSERT_TRUE(context->CanUndoSceneCommand());
    ASSERT_TRUE(context->CanRedoSceneCommand());
    const std::uint64_t dirty_change_ver = editor->GetSceneChangeVersion();
    const std::size_t dirty_cmd_ver = context->GetSceneCommandVersion();
    const std::string undo_name_before = context->GetUndoSceneCommandName();
    const std::string redo_name_before = context->GetRedoSceneCommandName();
    const Vector3 left_pos_before = left_tool->GetPosition();
    {
        FlattenedExportReport report;
        EXPECT_FALSE(editor->ExportFlattenedSnapshot(snapshot_path, &report));
        EXPECT_TRUE(report.HasIdentityConflicts());
        EXPECT_EQ(read_bytes(snapshot_path), sentinel);
        EXPECT_TRUE(editor->IsSceneDirty());
        EXPECT_EQ(editor->GetCurrentScenePath(), world_path);
        EXPECT_EQ(editor->GetSceneChangeVersion(), dirty_change_ver);
        EXPECT_EQ(context->GetSceneCommandVersion(), dirty_cmd_ver);
        EXPECT_TRUE(context->CanUndoSceneCommand());
        EXPECT_TRUE(context->CanRedoSceneCommand());
        EXPECT_EQ(context->GetUndoSceneCommandName(), undo_name_before);
        EXPECT_EQ(context->GetRedoSceneCommandName(), redo_name_before);
        EXPECT_TRUE(left_tool->GetPosition().isApprox(left_pos_before, static_cast<RealType>(1e-6)));
        EXPECT_EQ(left_palm->GetStableId(), "palm");
        EXPECT_EQ(right_palm->GetStableId(), "palm");
    }

    // 4. Author unique stable_id overrides on descendants via Undoable commands -> export succeeds and reloads cleanly.
    Node* left_tip = world->GetNodeOrNull(NodePath("LeftTool/palm/tip_pad"));
    Node* right_tip = world->GetNodeOrNull(NodePath("RightTool/palm/tip_pad"));
    ASSERT_NE(left_tip, nullptr);
    ASSERT_NE(right_tip, nullptr);
    ASSERT_TRUE(context->ExecuteSceneCommand(
            std::make_unique<SetNodePropertyCommand>(
                    left_palm->GetInstanceId(), "stable_id", Variant(std::string("left_palm")), false)));
    ASSERT_TRUE(context->ExecuteSceneCommand(
            std::make_unique<SetNodePropertyCommand>(
                    left_tip->GetInstanceId(), "stable_id", Variant(std::string("left_tip_pad")), false)));
    ASSERT_TRUE(context->ExecuteSceneCommand(
            std::make_unique<SetNodePropertyCommand>(
                    right_palm->GetInstanceId(), "stable_id", Variant(std::string("right_palm")), false)));
    ASSERT_TRUE(context->ExecuteSceneCommand(
            std::make_unique<SetNodePropertyCommand>(
                    right_tip->GetInstanceId(), "stable_id", Variant(std::string("right_tip_pad")), false)));

    FlattenedExportReport ok_report;
    ASSERT_TRUE(editor->ExportFlattenedSnapshot(snapshot_path, &ok_report)) << ok_report.error;
    EXPECT_FALSE(ok_report.HasIdentityConflicts());
    EXPECT_TRUE(ok_report.error.empty());
    EXPECT_EQ(ok_report.flattened_instance_count, 2u);
    EXPECT_NE(read_bytes(snapshot_path), sentinel);
    EXPECT_TRUE(left_tool->GetSceneInstance().IsValid());
    EXPECT_TRUE(right_tool->GetSceneInstance().IsValid());

    Ref<PackedScene> reloaded = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(snapshot_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(reloaded.IsValid());
    Node* flat_root = reloaded->Instantiate();
    ASSERT_NE(flat_root, nullptr);
    EXPECT_EQ(ResolveNodeStableIdentity(flat_root->GetNodeOrNull(NodePath("LeftTool/palm")), flat_root).stable_key,
              "left_palm");
    EXPECT_EQ(ResolveNodeStableIdentity(flat_root->GetNodeOrNull(NodePath("LeftTool/palm/tip_pad")), flat_root).stable_key,
              "left_tip_pad");
    EXPECT_EQ(ResolveNodeStableIdentity(flat_root->GetNodeOrNull(NodePath("RightTool/palm")), flat_root).stable_key,
              "right_palm");
    EXPECT_EQ(ResolveNodeStableIdentity(flat_root->GetNodeOrNull(NodePath("RightTool/palm/tip_pad")), flat_root).stable_key,
              "right_tip_pad");
    EXPECT_EQ(ResolveNodeStableIdentity(flat_root->GetNodeOrNull(NodePath("LeftTool/palm")), flat_root).stable_id,
              ResolveNodeStableIdentity(left_palm, world).stable_id);
    EXPECT_EQ(ResolveNodeStableIdentity(flat_root->GetNodeOrNull(NodePath("RightTool/palm")), flat_root).stable_id,
              ResolveNodeStableIdentity(right_palm, world).stable_id);
    Object::Delete(flat_root);

    tree->Finalize();
    Object::Delete(tree);
}

TEST(editor_interactions, s47a3_ctrl_shift_z_redo_preserves_ctrl_y_and_guards_key_release_order) {
    using namespace gobot;
    ProjectSettings project_settings;
    Input input;
    RenderServer render_server;
    SimulationServer simulation;

    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    tree->GetRoot()->AddChild(editor);
    ImGui::GetIO().DisplaySize = ImVec2(1600.0f, 1000.0f);

    auto step_frames = [&](int count = 2) {
        for (int i = 0; i < count; ++i) {
            tree->Process(1.0 / 60.0);
        }
    };
    step_frames(3);

    auto* root = editor->GetEditedSceneRoot();
    ASSERT_NE(root, nullptr);
    auto* target_a = Object::New<Node3D>();
    target_a->SetName("InitA");
    root->AddChild(target_a);
    auto* target_b = Object::New<Node3D>();
    target_b->SetName("InitB");
    root->AddChild(target_b);

    EngineContext* context = editor->GetEngineContext();
    ASSERT_NE(context, nullptr);
    ASSERT_TRUE(context->ExecuteSceneCommand(
            std::make_unique<RenameNodeCommand>(target_a->GetInstanceId(), "RenamedA")));
    ASSERT_TRUE(context->ExecuteSceneCommand(
            std::make_unique<RenameNodeCommand>(target_b->GetInstanceId(), "RenamedB")));
    ASSERT_EQ(target_a->GetName(), "RenamedA");
    ASSERT_EQ(target_b->GetName(), "RenamedB");

    ImGuiIO& io = ImGui::GetIO();

    // 1. Ctrl+Z undoes target_b (RenamedB -> InitB); holding Ctrl+Z must not double-undo, and
    //    pressing Shift before releasing Z must NOT trigger a phantom Redo!
    io.AddKeyEvent(ImGuiMod_Ctrl, true);
    io.AddKeyEvent(ImGuiKey_Z, true);
    step_frames(3);
    EXPECT_EQ(target_b->GetName(), "InitB");
    EXPECT_EQ(target_a->GetName(), "RenamedA");

    io.AddKeyEvent(ImGuiMod_Shift, true);
    step_frames(2);
    EXPECT_EQ(target_b->GetName(), "InitB");
    EXPECT_EQ(target_a->GetName(), "RenamedA");

    io.AddKeyEvent(ImGuiKey_Z, false);
    io.AddKeyEvent(ImGuiMod_Shift, false);
    step_frames(2);

    // Second Ctrl+Z undoes target_a (RenamedA -> InitA).
    io.AddKeyEvent(ImGuiKey_Z, true);
    step_frames(2);
    EXPECT_EQ(target_a->GetName(), "InitA");
    EXPECT_EQ(target_b->GetName(), "InitB");
    io.AddKeyEvent(ImGuiKey_Z, false);
    io.AddKeyEvent(ImGuiMod_Ctrl, false);
    step_frames(2);

    // 2. Ctrl+Shift+Z redoes target_a (InitA -> RenamedA); holding must not double-redo; releasing
    //    Shift BEFORE releasing Z (common human release order) MUST NOT trigger a phantom Undo!
    io.AddKeyEvent(ImGuiMod_Ctrl, true);
    io.AddKeyEvent(ImGuiMod_Shift, true);
    io.AddKeyEvent(ImGuiKey_Z, true);
    step_frames(3);
    EXPECT_EQ(target_a->GetName(), "RenamedA");
    EXPECT_EQ(target_b->GetName(), "InitB");

    io.AddKeyEvent(ImGuiMod_Shift, false);
    step_frames(2);
    EXPECT_EQ(target_a->GetName(), "RenamedA");
    EXPECT_EQ(target_b->GetName(), "InitB");

    io.AddKeyEvent(ImGuiKey_Z, false);
    step_frames(2);

    // Re-pressing Shift+Z while keeping Ctrl held redoes target_b (InitB -> RenamedB).
    io.AddKeyEvent(ImGuiMod_Shift, true);
    io.AddKeyEvent(ImGuiKey_Z, true);
    step_frames(2);
    EXPECT_EQ(target_a->GetName(), "RenamedA");
    EXPECT_EQ(target_b->GetName(), "RenamedB");
    io.AddKeyEvent(ImGuiKey_Z, false);
    io.AddKeyEvent(ImGuiMod_Shift, false);
    io.AddKeyEvent(ImGuiMod_Ctrl, false);
    step_frames(2);

    // 3. Ctrl+Y legacy Redo binding remains fully preserved.
    ASSERT_TRUE(context->UndoSceneCommand());
    ASSERT_EQ(target_b->GetName(), "InitB");
    io.AddKeyEvent(ImGuiMod_Ctrl, true);
    io.AddKeyEvent(ImGuiKey_Y, true);
    step_frames(2);
    EXPECT_EQ(target_b->GetName(), "RenamedB");
    io.AddKeyEvent(ImGuiKey_Y, false);
    io.AddKeyEvent(ImGuiMod_Ctrl, false);
    step_frames(2);

    // 4. Ctrl+Alt+Z and Ctrl+Alt+Shift+Z are ignored.
    io.AddKeyEvent(ImGuiMod_Ctrl, true);
    io.AddKeyEvent(ImGuiMod_Alt, true);
    io.AddKeyEvent(ImGuiKey_Z, true);
    step_frames(2);
    EXPECT_EQ(target_b->GetName(), "RenamedB");
    io.AddKeyEvent(ImGuiMod_Shift, true);
    step_frames(2);
    EXPECT_EQ(target_b->GetName(), "RenamedB");
    io.AddKeyEvent(ImGuiKey_Z, false);
    io.AddKeyEvent(ImGuiMod_Shift, false);
    io.AddKeyEvent(ImGuiMod_Alt, false);
    io.AddKeyEvent(ImGuiMod_Ctrl, false);
    step_frames(2);

    // 5. While Play Mode is active, Ctrl+Z / Ctrl+Shift+Z / Ctrl+Y are all blocked.
    ASSERT_TRUE(context->UndoSceneCommand());
    ASSERT_EQ(target_b->GetName(), "InitB");
    ScenePlayStartOptions play_opts;
    play_opts.run_node_scripts = false;
    play_opts.override_backend = PhysicsBackendType::Null;
    ASSERT_TRUE(editor->PlayScene(play_opts)) << editor->GetScenePlaySessionLastError();
    step_frames(2);

    io.AddKeyEvent(ImGuiMod_Ctrl, true);
    io.AddKeyEvent(ImGuiMod_Shift, true);
    io.AddKeyEvent(ImGuiKey_Z, true);
    step_frames(2);
    EXPECT_EQ(target_b->GetName(), "InitB");
    io.AddKeyEvent(ImGuiKey_Z, false);
    io.AddKeyEvent(ImGuiMod_Shift, false);
    io.AddKeyEvent(ImGuiKey_Y, true);
    step_frames(2);
    EXPECT_EQ(target_b->GetName(), "InitB");
    io.AddKeyEvent(ImGuiKey_Y, false);
    io.AddKeyEvent(ImGuiKey_Z, true);
    step_frames(2);
    EXPECT_EQ(target_a->GetName(), "RenamedA");
    io.AddKeyEvent(ImGuiKey_Z, false);
    io.AddKeyEvent(ImGuiMod_Ctrl, false);
    step_frames(2);

    ASSERT_TRUE(editor->StopScene());
    step_frames(2);

    // 6. WantTextInput blocks Ctrl+Z / Ctrl+Shift+Z / Ctrl+Y so typing inside text fields is unaffected.
    auto step_frames_with_text_input = [&](int count) {
        for (int i = 0; i < count; ++i) {
            ImGui::GetCurrentContext()->WantTextInputNextFrame = 1;
            tree->Process(1.0 / 60.0);
        }
    };
    io.AddKeyEvent(ImGuiMod_Ctrl, true);
    io.AddKeyEvent(ImGuiMod_Shift, true);
    io.AddKeyEvent(ImGuiKey_Z, true);
    step_frames_with_text_input(2);
    EXPECT_EQ(target_b->GetName(), "InitB");
    io.AddKeyEvent(ImGuiKey_Z, false);
    io.AddKeyEvent(ImGuiMod_Shift, false);
    io.AddKeyEvent(ImGuiKey_Y, true);
    step_frames_with_text_input(2);
    EXPECT_EQ(target_b->GetName(), "InitB");
    io.AddKeyEvent(ImGuiKey_Y, false);
    io.AddKeyEvent(ImGuiKey_Z, true);
    step_frames_with_text_input(2);
    EXPECT_EQ(target_a->GetName(), "RenamedA");
    io.AddKeyEvent(ImGuiKey_Z, false);
    io.AddKeyEvent(ImGuiMod_Ctrl, false);
    step_frames(2);

    // 7. After Stop and outside text input, Ctrl+Shift+Z resumes working cleanly.
    io.AddKeyEvent(ImGuiMod_Ctrl, true);
    io.AddKeyEvent(ImGuiMod_Shift, true);
    io.AddKeyEvent(ImGuiKey_Z, true);
    step_frames(2);
    EXPECT_EQ(target_b->GetName(), "RenamedB");
    io.AddKeyEvent(ImGuiKey_Z, false);
    io.AddKeyEvent(ImGuiMod_Shift, false);
    io.AddKeyEvent(ImGuiMod_Ctrl, false);
    step_frames(1);

    tree->Finalize();
    Object::Delete(tree);
}
