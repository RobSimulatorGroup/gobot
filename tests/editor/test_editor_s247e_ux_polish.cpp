/* SPDX-License-Identifier: Apache-2.0 */

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/io/resource_format_scene.hpp"
#include "gobot/core/io/resource_loader.hpp"
#include "gobot/core/io/resource_saver.hpp"
#include "gobot/core/os/input.hpp"
#include "gobot/editor/editor.hpp"
#include "gobot/editor/imgui/asset_browser_panel.hpp"
#include "gobot/editor/imgui/inspector_panel.hpp"
#include "gobot/editor/imgui/scene_view_3d_panel.hpp"
#include "gobot/editor/node3d_editor.hpp"
#include "gobot/main/engine_context.hpp"
#include "gobot/rendering/render_server.hpp"
#include "gobot/scene/collision_shape_3d.hpp"
#include "gobot/scene/joint_3d.hpp"
#include "gobot/scene/link_3d.hpp"
#include "gobot/scene/mesh_instance_3d.hpp"
#include "gobot/scene/resources/primitive_mesh.hpp"
#include "gobot/scene/resources/box_shape_3d.hpp"
#include "gobot/scene/resources/packed_scene.hpp"
#include "gobot/scene/resources/plane_shape_3d.hpp"
#include "gobot/scene/rigid_body_3d.hpp"
#include "gobot/scene/robot_3d.hpp"
#include "gobot/scene/scene_tree.hpp"
#include "gobot/simulation/simulation_server.hpp"
#include "imgui.h"
#include "imgui_internal.h"

namespace {

std::atomic<std::uint64_t> g_s247e_dir_counter{1};

class ScopedTempDir {
public:
    explicit ScopedTempDir(const std::string& prefix) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const auto id = g_s247e_dir_counter.fetch_add(1, std::memory_order_relaxed);
        path_ = std::filesystem::temp_directory_path() /
                (prefix + "_" + std::to_string(stamp) + "_" + std::to_string(id));
        std::filesystem::create_directories(path_);
    }

    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }

    const std::filesystem::path& Path() const { return path_; }

private:
    std::filesystem::path path_;
};

void WriteTextFile(const std::filesystem::path& path, const std::string& content) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(ofs.is_open()) << path;
    ofs << content;
}

bool SaveNodeAsJscn(gobot::Node* root, const std::string& res_path) {
    auto packed = gobot::MakeRef<gobot::PackedScene>();
    if (!packed->Pack(root)) {
        gobot::Object::Delete(root);
        return false;
    }
    const bool ok = gobot::ResourceSaver::Save(packed, res_path);
    gobot::Object::Delete(root);
    return ok;
}

struct S247eEditorFixture {
    gobot::ProjectSettings project_settings;
    gobot::Input input;
    gobot::RenderServer render_server;
    gobot::SimulationServer simulation;
    gobot::Ref<gobot::ResourceFormatLoaderScene> scene_loader;
    gobot::Ref<gobot::ResourceFormatSaverScene> scene_saver;
    gobot::SceneTree* tree{nullptr};
    gobot::Editor* editor{nullptr};

    explicit S247eEditorFixture(const std::filesystem::path& project_dir,
                                ImVec2 display_size = ImVec2(1600.0f, 1000.0f)) {
        scene_loader = gobot::MakeRef<gobot::ResourceFormatLoaderScene>();
        scene_saver = gobot::MakeRef<gobot::ResourceFormatSaverScene>();
        gobot::ResourceLoader::AddResourceFormatLoader(scene_loader, true);
        gobot::ResourceSaver::AddResourceFormatSaver(scene_saver, true);
        if (!project_dir.empty()) {
            EXPECT_TRUE(project_settings.SetProjectPath(project_dir.string()));
        }
        tree = gobot::Object::New<gobot::SceneTree>();
        tree->Initialize();
        editor = gobot::Object::New<gobot::Editor>();
        tree->GetRoot()->AddChild(editor);
        ImGui::GetIO().DisplaySize = display_size;
    }

    ~S247eEditorFixture() {
        if (tree != nullptr) {
            if (editor != nullptr) {
                editor->StopScenePlaySession();
            }
            tree->Finalize();
            gobot::Object::Delete(tree);
            tree = nullptr;
            editor = nullptr;
        }
        gobot::ResourceSaver::RemoveResourceFormatSaver(scene_saver);
        gobot::ResourceLoader::RemoveResourceFormatLoader(scene_loader);
    }

    void StepFrames(int count = 3) {
        for (int i = 0; i < count; ++i) {
            tree->Process(1.0 / 60.0);
        }
    }
};

gobot::Robot3D* BuildHumanoidSizedRobot(const std::string& name,
                                        const gobot::Vector3& base_pos = gobot::Vector3(0.0, 0.0, 0.7)) {
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName(name);
    robot->SetMode(gobot::RobotMode::Assembly);

    auto* torso = gobot::Object::New<gobot::Link3D>();
    torso->SetName("pelvis");
    torso->SetPosition(base_pos);
    torso->SetMass(static_cast<gobot::RealType>(12.0));
    torso->SetInertiaDiagonal(gobot::Vector3(0.2, 0.2, 0.2));

    auto* vis = gobot::Object::New<gobot::MeshInstance3D>();
    vis->SetName("body_visual");
    auto mesh = gobot::MakeRef<gobot::BoxMesh>();
    mesh->SetSize(gobot::Vector3(0.36, 0.44, 1.32));
    vis->SetMesh(mesh);
    torso->AddChild(vis);

    auto* col = gobot::Object::New<gobot::CollisionShape3D>();
    col->SetName("body_collision");
    auto shape = gobot::MakeRef<gobot::BoxShape3D>();
    shape->SetSize(gobot::Vector3(0.36, 0.44, 1.32));
    col->SetShape(shape);
    torso->AddChild(col);

    robot->AddChild(torso);
    return robot;
}

TEST(TestEditorS247eUxPolish,
     DefaultRobotFramingExcludesTerrainAndPreservesSavedCameraAcrossSwitchAndPlay) {
    ScopedTempDir proj("gobot_s247e_framing");
    WriteTextFile(proj.Path() / "project.gobot", "{}\n");

    S247eEditorFixture f(proj.Path());
    f.StepFrames(3);

    // 1. Scene with 1.32m Robot3D + massive 40m x 40m terrain + infinite ground plane.
    {
        auto* root = gobot::Object::New<gobot::Node3D>();
        root->SetName("RobotWithTerrain");
        root->AddChild(BuildHumanoidSizedRobot("hero_bot", gobot::Vector3(0.0, 0.0, 0.68)));

        auto* terrain_world = gobot::Object::New<gobot::Node3D>();
        terrain_world->SetName("terrain_world");
        auto* terrain_slab = gobot::Object::New<gobot::MeshInstance3D>();
        terrain_slab->SetName("terrain");
        auto big_mesh = gobot::MakeRef<gobot::BoxMesh>();
        big_mesh->SetSize(gobot::Vector3(40.0, 40.0, 0.2));
        terrain_slab->SetMesh(big_mesh);
        terrain_world->AddChild(terrain_slab);
        root->AddChild(terrain_world);

        auto* ground = gobot::Object::New<gobot::CollisionShape3D>();
        ground->SetName("ground");
        ground->SetShape(gobot::MakeRef<gobot::PlaneShape3D>());
        root->AddChild(ground);

        ASSERT_TRUE(SaveNodeAsJscn(root, "res://robot_with_terrain.jscn"));
    }

    // Opening scene WITHOUT saved editor_scene_views frames the robot tightly (excluding 40m terrain).
    ASSERT_TRUE(f.editor->OpenSceneFromPath("res://robot_with_terrain.jscn"));
    f.StepFrames(3);

    gobot::Vector3 subj_min = gobot::Vector3::Zero();
    gobot::Vector3 subj_max = gobot::Vector3::Zero();
    ASSERT_TRUE(gobot::Node3DEditor::ComputeDefaultSceneSubjectBounds(
            f.editor->GetEditedSceneRoot(), &subj_min, &subj_max));
    const gobot::Vector3 subj_ext = subj_max - subj_min;
    // Bounds match the ~1.32m robot, NOT the 40m terrain!
    EXPECT_LT(subj_ext.x(), 1.0);
    EXPECT_LT(subj_ext.y(), 1.0);
    EXPECT_NEAR(subj_ext.z(), 1.32, 0.05);

    const gobot::EditorSceneViewState framed = f.editor->GetNode3dEditor()->GetSceneViewState();
    const gobot::Vector3 expected_center = (subj_min + subj_max) * static_cast<gobot::RealType>(0.5);
    const gobot::Vector3 expected_target(expected_center.x(),
                                         expected_center.y(),
                                         expected_center.z() + subj_ext.z() * static_cast<gobot::RealType>(0.04));
    EXPECT_TRUE(framed.at.isApprox(expected_target, 1.0e-3));
    EXPECT_DOUBLE_EQ(framed.fov_y, 45.0);
    const double framed_dist = (framed.eye - framed.at).norm();
    EXPECT_GT(framed_dist, 1.4);
    EXPECT_LT(framed_dist, 4.0); // Tight hero framing (~2.7m), NOT default 12.8m ResetCamera!

    // 2. User adjusts camera -> workspace switching, maximize, and Play/Pause/Stop MUST NOT reset camera!
    const gobot::EditorSceneViewState user_cam{
            .eye = gobot::Vector3(3.4, 2.2, 1.9),
            .at = gobot::Vector3(0.15, -0.1, 0.6),
            .up = gobot::Vector3::UnitZ(),
            .fov_y = 52.0,
    };
    f.editor->GetNode3dEditor()->ApplySceneViewState(user_cam);
    f.StepFrames(2);

    f.editor->ApplyWorkspacePreset(gobot::EditorWorkspacePreset::Simulation);
    f.StepFrames(3);
    EXPECT_TRUE(f.editor->GetNode3dEditor()->GetSceneViewState().eye.isApprox(user_cam.eye, 1.0e-5));
    EXPECT_TRUE(f.editor->GetNode3dEditor()->GetSceneViewState().at.isApprox(user_cam.at, 1.0e-5));
    EXPECT_DOUBLE_EQ(f.editor->GetNode3dEditor()->GetSceneViewState().fov_y, 52.0);

    ASSERT_TRUE(f.editor->ToggleMaximizeViewport());
    f.StepFrames(2);
    ASSERT_TRUE(f.editor->ToggleMaximizeViewport());
    f.StepFrames(2);
    EXPECT_TRUE(f.editor->GetNode3dEditor()->GetSceneViewState().eye.isApprox(user_cam.eye, 1.0e-5));

    ASSERT_TRUE(f.editor->PlayScene()) << f.editor->GetScenePlaySessionLastError();
    f.editor->AdvancePlayPhysics(0.02);
    f.StepFrames(2);
    EXPECT_TRUE(f.editor->GetNode3dEditor()->GetSceneViewState().eye.isApprox(user_cam.eye, 1.0e-5));
    f.editor->PauseScene();
    f.StepFrames(2);
    EXPECT_TRUE(f.editor->GetNode3dEditor()->GetSceneViewState().eye.isApprox(user_cam.eye, 1.0e-5));
    f.editor->StopScene();
    f.StepFrames(2);
    EXPECT_TRUE(f.editor->GetNode3dEditor()->GetSceneViewState().eye.isApprox(user_cam.eye, 1.0e-5));

    // 3. Valid saved camera in project.gobot MUST be honored on reopen (default framing never overrides it!).
    ASSERT_TRUE(f.project_settings.SaveEditorSceneViewState("res://robot_with_terrain.jscn", user_cam));
    ASSERT_TRUE(f.editor->OpenSceneFromPath("res://robot_with_terrain.jscn"));
    f.StepFrames(2);
    const gobot::EditorSceneViewState reopened = f.editor->GetNode3dEditor()->GetSceneViewState();
    EXPECT_TRUE(reopened.eye.isApprox(user_cam.eye, 1.0e-5));
    EXPECT_TRUE(reopened.at.isApprox(user_cam.at, 1.0e-5));
    EXPECT_DOUBLE_EQ(reopened.fov_y, 52.0);

    // 4. Prop-only scene (no Robot3D) frames compact prop while still excluding 40m flat ground!
    {
        auto* root = gobot::Object::New<gobot::Node3D>();
        root->SetName("PropOnly");
        auto* crate = gobot::Object::New<gobot::MeshInstance3D>();
        crate->SetName("crate");
        crate->SetPosition(gobot::Vector3(1.0, 0.5, 0.25));
        auto box = gobot::MakeRef<gobot::BoxMesh>();
        box->SetSize(gobot::Vector3(0.5, 0.5, 0.5));
        crate->SetMesh(box);
        root->AddChild(crate);

        auto* flat_slab = gobot::Object::New<gobot::MeshInstance3D>();
        flat_slab->SetName("studio_backdrop");
        auto huge = gobot::MakeRef<gobot::BoxMesh>();
        huge->SetSize(gobot::Vector3(50.0, 50.0, 0.1));
        flat_slab->SetMesh(huge);
        root->AddChild(flat_slab);

        ASSERT_TRUE(SaveNodeAsJscn(root, "res://prop_only.jscn"));
        ASSERT_TRUE(f.editor->OpenSceneFromPath("res://prop_only.jscn"));
        f.StepFrames(2);

        gobot::Vector3 pmin = gobot::Vector3::Zero();
        gobot::Vector3 pmax = gobot::Vector3::Zero();
        ASSERT_TRUE(gobot::Node3DEditor::ComputeDefaultSceneSubjectBounds(
                f.editor->GetEditedSceneRoot(), &pmin, &pmax));
        EXPECT_NEAR((pmax - pmin).x(), 0.5, 0.05);
        EXPECT_NEAR((pmin.x() + pmax.x()) * 0.5, 1.0, 0.05);
        const gobot::EditorSceneViewState prop_cam = f.editor->GetNode3dEditor()->GetSceneViewState();
        EXPECT_NEAR(prop_cam.at.x(), 1.0, 0.05);
        EXPECT_LT((prop_cam.eye - prop_cam.at).norm(), 3.0);
    }
}

TEST(TestEditorS247eUxPolish,
     AssetBrowserDefaultsToVisualFirstSortingWhileKeepingScriptsAndNameSortAccessible) {
    ScopedTempDir proj("gobot_s247e_visual_sort");
    WriteTextFile(proj.Path() / "project.gobot", "{}\n");
    WriteTextFile(proj.Path() / "a_config.py", "# python config\n");
    WriteTextFile(proj.Path() / "b_notes.txt", "readme notes\n");
    WriteTextFile(proj.Path() / "x_prop.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n");

    S247eEditorFixture f(proj.Path());
    ASSERT_TRUE(SaveNodeAsJscn(BuildHumanoidSizedRobot("ZetaBot"), "res://z_robot.jscn"));

    auto* browser = dynamic_cast<gobot::AssetBrowserPanel*>(
            f.editor->FindEditorPanelNodeById("###asset_browser"));
    ASSERT_NE(browser, nullptr);
    EXPECT_EQ(browser->GetSortField(), gobot::AssetSortField::VisualFirst);

    browser->NotifyProjectChanged(proj.Path().string());
    ASSERT_TRUE(browser->WaitForIndexIdleForTesting());
    f.StepFrames(3);

    const auto snap = browser->GetSnapshot();
    ASSERT_NE(snap, nullptr);
    const auto& indices = browser->GetFilteredEntryIndices();
    ASSERT_GE(indices.size(), 4u);

    auto find_pos = [&](const std::string& res_path) -> std::size_t {
        for (std::size_t i = 0; i < indices.size(); ++i) {
            if (snap->entries[indices[i]].res_path == res_path) {
                return i;
            }
        }
        return indices.size();
    };

    const std::size_t pos_robot = find_pos("res://z_robot.jscn");
    const std::size_t pos_mesh = find_pos("res://x_prop.obj");
    const std::size_t pos_script = find_pos("res://a_config.py");
    const std::size_t pos_notes = find_pos("res://b_notes.txt");

    // All files remain accessible, with visual assets (Robot -> Mesh) strictly ahead of Scripts & Other!
    EXPECT_LT(pos_robot, indices.size());
    EXPECT_LT(pos_mesh, indices.size());
    EXPECT_LT(pos_script, indices.size());
    EXPECT_LT(pos_notes, indices.size());
    EXPECT_LT(pos_robot, pos_mesh);
    EXPECT_LT(pos_mesh, pos_script);
    EXPECT_LT(pos_script, pos_notes);

    // Switching sort mode to NameAsc restores alphabetical ordering (a_config.py first).
    browser->SetSortField(gobot::AssetSortField::NameAsc);
    f.StepFrames(2);
    ASSERT_FALSE(browser->GetFilteredEntryIndices().empty());
    EXPECT_EQ(snap->entries[browser->GetFilteredEntryIndices().front()].res_path, "res://a_config.py");

    // Category filter still reaches Scripts cleanly even in VisualFirst mode.
    browser->SetSortField(gobot::AssetSortField::VisualFirst);
    browser->SetCategoryFilter(gobot::RoboticsAssetCategory::Script);
    f.StepFrames(2);
    ASSERT_EQ(browser->GetFilteredEntryIndices().size(), 1u);
    EXPECT_EQ(snap->entries[browser->GetFilteredEntryIndices().front()].res_path, "res://a_config.py");
}

TEST(TestEditorS247eUxPolish,
     InspectorNarrowLayoutAndFloatingViewportToolbarStayCleanAndClearOfViewCube) {
    S247eEditorFixture f({}, ImVec2(1600.0f, 1000.0f));
    f.StepFrames(3);

    auto* robot = BuildHumanoidSizedRobot("InspectBot");
    f.editor->GetEditedSceneRoot()->AddChild(robot);
    f.editor->SetSelected(robot);

    // Exercise Inspector + Viewport Selection Badge + Floating Toolbar across wide, medium, and narrow sizes.
    for (const ImVec2 sz : {ImVec2(1600.0f, 1000.0f), ImVec2(1100.0f, 760.0f), ImVec2(740.0f, 700.0f)}) {
        ImGui::GetIO().DisplaySize = sz;
        f.StepFrames(3);
    }

    // Verify Scripting narrow viewport toolbar container pill stays clear of top-right ViewCube.
    ImGui::GetIO().DisplaySize = ImVec2(1600.0f, 1000.0f);
    f.editor->ApplyWorkspacePreset(gobot::EditorWorkspacePreset::Scripting);
    f.StepFrames(4);

    ::ImGuiWindow* vp_win = ImGui::FindWindowByName("###scene_view3d");
    ASSERT_NE(vp_win, nullptr);
    auto* scene_view = dynamic_cast<gobot::SceneView3DPanel*>(
            f.editor->FindEditorPanelNodeById("###scene_view3d"));
    ASSERT_NE(scene_view, nullptr);

    ImGui::NewFrame();
    ImGui::SetNextWindowPos(vp_win->Pos);
    ImGui::SetNextWindowSize(vp_win->Size);
    if (ImGui::Begin("###probe_s247e_toolbar")) {
        const ImVec2 origin(ImGui::GetWindowPos().x + 8.0f, ImGui::GetWindowPos().y + 8.0f);
        const ImVec2 tb_size = scene_view->GetToolBarSize(origin);
        const float view_cube_left = ImGui::GetWindowPos().x + ImGui::GetWindowWidth() - 128.0f;
        EXPECT_LE(origin.x + tb_size.x, view_cube_left + 1.0f);
        EXPECT_GT(tb_size.y, 40.0f);
    }
    ImGui::End();
    ImGui::EndFrame();
}

} // namespace
