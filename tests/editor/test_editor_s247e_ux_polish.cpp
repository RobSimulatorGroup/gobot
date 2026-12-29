/* SPDX-License-Identifier: Apache-2.0 */

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/io/python_script.hpp"
#include "gobot/core/io/resource.hpp"
#include "gobot/core/io/resource_format_scene.hpp"
#include "gobot/core/io/resource_loader.hpp"
#include "gobot/core/io/resource_saver.hpp"
#include "gobot/core/os/input.hpp"
#include "gobot/editor/editor.hpp"
#include "gobot/editor/imgui/asset_browser_panel.hpp"
#include "gobot/editor/imgui/default_dock_layout.hpp"
#include "gobot/editor/imgui/inspector_panel.hpp"
#include "gobot/editor/imgui/motion_planning_panel.hpp"
#include "gobot/editor/imgui/python_panel.hpp"
#include "gobot/editor/imgui/scene_bundle_panel.hpp"
#include "gobot/editor/imgui/scene_editor_panel.hpp"
#include "gobot/editor/imgui/scene_view_3d_panel.hpp"
#include "gobot/editor/motion_planning_session.hpp"
#include "gobot/editor/node3d_editor.hpp"
#include "gobot/editor/planning_scene_bridge.hpp"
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
#include "gobot/scene/scene_command.hpp"
#include "gobot/scene/scene_initializer.hpp"
#include "gobot/scene/scene_tree.hpp"
#include "gobot/simulation/simulation_server.hpp"
#include "imgui.h"
#include "imgui_internal.h"
#include <imgui_extension/gizmos/ImGuizmo.h>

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

void SetEnvPortable(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

std::string ReadTextFile(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return {};
    }
    return {std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>()};
}

struct PythonCounterState {
    int ready{0};
    int process{0};
    int physics{0};
    int exit{0};
    bool valid{false};
};

PythonCounterState ParsePythonCounts(const std::string& raw) {
    PythonCounterState s;
    std::stringstream ss(raw);
    char c1 = 0;
    char c2 = 0;
    char c3 = 0;
    if ((ss >> s.ready >> c1 >> s.process >> c2 >> s.physics >> c3 >> s.exit) &&
        c1 == ',' && c2 == ',' && c3 == ',') {
        s.valid = true;
    }
    return s;
}

gobot::Robot3D* FindFirstRobotRecursive(gobot::Node* node) {
    if (node == nullptr) {
        return nullptr;
    }
    if (auto* robot = gobot::Object::PointerCastTo<gobot::Robot3D>(node)) {
        return robot;
    }
    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        if (auto* r = FindFirstRobotRecursive(node->GetChild(static_cast<int>(i)))) {
            return r;
        }
    }
    return nullptr;
}

void EnsureAllSceneLoadersInitialized() {
    static const bool initialized = [] {
        gobot::SceneInitializer::Init();
        return true;
    }();
    (void)initialized;
}

TEST(TestEditorS247eUxPolish,
     WorkspaceSwitchPreservesActivePythonSessionAndScriptBuffer) {
    ScopedTempDir proj("gobot_s247_combined_python");
    ScopedTempDir cfg("gobot_s247_combined_python_cfg");
    WriteTextFile(proj.Path() / "project.gobot", "{}\n");

    SetEnvPortable("PYTHONNOUSERSITE", "1");
    SetEnvPortable("GOBOT_PYTHON_EXECUTABLE", GOBOT_TEST_PYTHON_EXECUTABLE);
    SetEnvPortable("PYTHONPATH", GOBOT_TEST_PYTHON_PATH);

    const std::string script_source = R"PY(
import pathlib
import gobot

class Script(gobot.NodeScript):
    play_backend = gobot.PhysicsBackendType.Null

    def __init__(self):
        super().__init__()
        self.ready_count = 0
        self.process_count = 0
        self.physics_count = 0
        self.exit_count = 0

    def _write(self):
        p = pathlib.Path(self.context.project_path) / "counts.txt"
        p.write_text(f"{self.ready_count},{self.process_count},{self.physics_count},{self.exit_count}")

    def _ready(self):
        self.ready_count += 1
        self._write()

    def _process(self, delta):
        del delta
        self.process_count += 1
        self._write()

    def _physics_process(self, delta):
        del delta
        self.physics_count += 1
        self._write()

    def _exit_tree(self):
        self.exit_count += 1
        self._write()
)PY";
    WriteTextFile(proj.Path() / "scripts" / "live_session.py", script_source);

    S247eEditorFixture f(proj.Path());
    ASSERT_TRUE(f.editor->EnableWorkspacePersistenceForTesting(cfg.Path()));
    f.StepFrames(3);

    auto script = gobot::MakeRef<gobot::PythonScript>();
    script->SetPath("res://scripts/live_session.py", false);
    script->SetSourceCode(script_source);
    f.editor->GetEditedSceneRoot()->SetScript(script);

    // Open and edit the script inside Scripting so Default keeps its factory panel visibility (closed).
    ASSERT_TRUE(f.editor->SwitchWorkspace("scripting"));
    f.StepFrames(3);
    ASSERT_TRUE(f.editor->OpenPythonScriptFromPath("res://scripts/live_session.py"));
    auto* python_panel = dynamic_cast<gobot::PythonPanel*>(
            f.editor->FindEditorPanelNodeById("###python"));
    ASSERT_NE(python_panel, nullptr);
    EXPECT_TRUE(python_panel->IsOpened());
    const std::string unsaved_marker = "# unsaved-buffer-survives-workspace-switch";
    python_panel->SetEditorTextForTesting(script_source + "\n" + unsaved_marker + "\n");
    ASSERT_TRUE(python_panel->IsScriptDirty());
    f.StepFrames(2);

    ASSERT_TRUE(f.editor->PlayScene()) << f.editor->GetScenePlaySessionLastError();
    ASSERT_TRUE(f.editor->IsScenePlaySessionRunning());
    gobot::Node* const initial_runtime_root = f.editor->GetActiveSceneRoot();
    gobot::PhysicsWorld* const initial_world = f.simulation.GetWorld().Get();
    ASSERT_NE(initial_runtime_root, nullptr);
    ASSERT_NE(initial_world, nullptr);

    EXPECT_GT(f.editor->AdvancePlayPhysics(0.04), 0);
    f.StepFrames(2);
    PythonCounterState prev = ParsePythonCounts(ReadTextFile(proj.Path() / "counts.txt"));
    ASSERT_TRUE(prev.valid);
    EXPECT_EQ(prev.ready, 1);
    EXPECT_EQ(prev.exit, 0);
    EXPECT_GT(prev.process, 0);
    EXPECT_GT(prev.physics, 0);

    const std::vector<std::string> sequence = {
            "default",
            "simulation",
            "motion_planning",
            "asset_authoring",
            "scripting",
            "default",
    };

    for (const std::string& ws_id : sequence) {
        ASSERT_TRUE(f.editor->SwitchWorkspace(ws_id)) << ws_id;
        f.StepFrames(3);
        EXPECT_EQ(f.editor->GetActiveWorkspaceId(), ws_id);
        const bool expected_python_open = (ws_id == "scripting" || ws_id == "simulation");
        EXPECT_EQ(python_panel->IsOpened(), expected_python_open) << ws_id;

        EXPECT_TRUE(f.editor->IsScenePlaySessionRunning()) << ws_id;
        EXPECT_EQ(f.editor->GetActiveSceneRoot(), initial_runtime_root) << ws_id;
        EXPECT_EQ(f.simulation.GetWorld().Get(), initial_world) << ws_id;

        EXPECT_GT(f.editor->AdvancePlayPhysics(0.04), 0) << ws_id;
        f.StepFrames(2);

        const PythonCounterState cur = ParsePythonCounts(ReadTextFile(proj.Path() / "counts.txt"));
        ASSERT_TRUE(cur.valid) << ws_id;
        EXPECT_EQ(cur.ready, 1) << "Python session must not restart on switch to " << ws_id;
        EXPECT_EQ(cur.exit, 0) << "Python session must not exit on switch to " << ws_id;
        EXPECT_GT(cur.process, prev.process) << ws_id;
        EXPECT_GT(cur.physics, prev.physics) << ws_id;
        prev = cur;

        EXPECT_EQ(python_panel->GetScriptLocalPath(), "res://scripts/live_session.py") << ws_id;
        EXPECT_TRUE(python_panel->IsScriptDirty()) << ws_id;
        EXPECT_NE(python_panel->GetEditorTextForTesting().find(unsaved_marker), std::string::npos) << ws_id;
    }

    // Transient maximize & bottom-drawer collapse during active Python Play session.
    ASSERT_TRUE(f.editor->ToggleMaximizeViewport());
    f.StepFrames(2);
    EXPECT_GT(f.editor->AdvancePlayPhysics(0.04), 0);
    f.StepFrames(2);
    ASSERT_TRUE(f.editor->ToggleMaximizeViewport());
    f.StepFrames(2);
    ASSERT_TRUE(f.editor->ToggleBottomDrawer());
    f.StepFrames(2);
    EXPECT_GT(f.editor->AdvancePlayPhysics(0.04), 0);
    f.StepFrames(2);
    ASSERT_TRUE(f.editor->ToggleBottomDrawer());
    f.StepFrames(2);

    const PythonCounterState after_transient = ParsePythonCounts(ReadTextFile(proj.Path() / "counts.txt"));
    ASSERT_TRUE(after_transient.valid);
    EXPECT_EQ(after_transient.ready, 1);
    EXPECT_EQ(after_transient.exit, 0);
    EXPECT_GT(after_transient.process, prev.process);
    EXPECT_GT(after_transient.physics, prev.physics);
    EXPECT_TRUE(f.editor->IsScenePlaySessionRunning());
    EXPECT_EQ(f.editor->GetActiveSceneRoot(), initial_runtime_root);
    EXPECT_EQ(f.simulation.GetWorld().Get(), initial_world);

    ASSERT_TRUE(f.editor->StopScene());
    EXPECT_FALSE(f.editor->IsScenePlaySessionRunning());
    const PythonCounterState stopped = ParsePythonCounts(ReadTextFile(proj.Path() / "counts.txt"));
    ASSERT_TRUE(stopped.valid);
    EXPECT_EQ(stopped.ready, 1);
    EXPECT_EQ(stopped.exit, 1);
    EXPECT_EQ(python_panel->GetScriptLocalPath(), "res://scripts/live_session.py");
    EXPECT_TRUE(python_panel->IsScriptDirty());
    EXPECT_NE(python_panel->GetEditorTextForTesting().find(unsaved_marker), std::string::npos);
}

TEST(TestEditorS247eUxPolish,
     WorkspaceSwitchPreservesPlannedMotionTrajectoryAndPreviewState) {
#if !defined(GOBOT_HAS_PLANNING)
    GTEST_SKIP() << "Motion planning is disabled in this build.";
#else
    EnsureAllSceneLoadersInitialized();
    const std::filesystem::path panda_src =
            std::filesystem::path(GOBOT_ROOT_DIR) / "examples" / "panda_trajopt";
    ASSERT_TRUE(std::filesystem::exists(panda_src / "world.jscn")) << panda_src;

    ScopedTempDir proj("gobot_s247_combined_motion_planning");
    ScopedTempDir cfg("gobot_s247_combined_motion_planning_cfg");
    std::filesystem::copy(panda_src, proj.Path(), std::filesystem::copy_options::recursive);

    S247eEditorFixture f(proj.Path());
    ASSERT_TRUE(f.editor->EnableWorkspacePersistenceForTesting(cfg.Path()));
    f.StepFrames(3);

    ASSERT_TRUE(f.editor->OpenSceneFromPath("res://world.jscn"));
    f.StepFrames(3);

    ASSERT_TRUE(f.editor->SwitchWorkspace("motion_planning"));
    f.StepFrames(3);
    EXPECT_EQ(f.editor->GetActiveWorkspaceId(), "motion_planning");

    auto* mp_panel = dynamic_cast<gobot::MotionPlanningPanel*>(
            f.editor->FindEditorPanelNodeById("###motion_planning"));
    ASSERT_NE(mp_panel, nullptr);
    EXPECT_TRUE(mp_panel->IsOpened());
    mp_panel->SetExecutionTelemetryChannel(2);
    mp_panel->SetExecutionTelemetryJointIndex(3);

    auto* planner = f.editor->GetMotionPlanningSession();
    auto* bridge = f.editor->GetPlanningSceneBridge();
    ASSERT_NE(planner, nullptr);
    ASSERT_NE(bridge, nullptr);

    gobot::Robot3D* panda = FindFirstRobotRecursive(f.editor->GetEditedSceneRoot());
    ASSERT_NE(panda, nullptr);
    const gobot::ObjectID pinned_id = panda->GetInstanceId();
    planner->SetPinnedRobotId(pinned_id);
    f.StepFrames(2);

    Eigen::VectorXd start_q = bridge->GetCurrentJointPositions();
    ASSERT_GE(start_q.size(), 7);
    const double ready_vals[] = {0.0, -0.5, 0.0, -1.8, 0.0, 1.5, 0.785};
    for (int i = 0; i < 7; ++i) {
        start_q(i) = ready_vals[i];
    }
    Eigen::VectorXd goal_q = start_q;
    goal_q(0) += 0.35;
    planner->SetStartJointPositions(start_q);
    planner->SetGoalJointPositions(goal_q);

    gobot::MotionPlanningConfig mp_cfg = planner->GetConfig();
    mp_cfg.strict_ccd = true;
    mp_cfg.waypoints = 12;
    mp_cfg.timeout_s = 10.0;
    planner->SetConfig(mp_cfg);

    ASSERT_TRUE(planner->StartPlan());
    ASSERT_TRUE(planner->WaitForIdle(std::chrono::seconds(10)));
    f.StepFrames(2);

    const gobot::MotionPlanningDiagnostics diag0 = planner->GetDiagnostics();
    ASSERT_EQ(diag0.status, gobot::MotionPlanningStatus::Ready) << diag0.status_message;
    ASSERT_TRUE(planner->HasTrajectory());
    ASSERT_GT(diag0.trajectory_duration_s, 0.0);
    const auto dbg0 = planner->GetDebugOverlayData();
    ASSERT_FALSE(dbg0.ee_path_points.empty());
    ASSERT_FALSE(dbg0.is_stale);

    ASSERT_TRUE(planner->StartPreview());
    f.StepFrames(2);
    ASSERT_TRUE(planner->GetTimelineState().visible);
    ASSERT_TRUE(planner->GetTimelineState().playing);
    ASSERT_FALSE(planner->GetPreviewOverlayMeshes().empty());

    const double expected_duration = diag0.trajectory_duration_s;
    const std::size_t expected_ee_count = dbg0.ee_path_points.size();
    const gobot::Vector3 expected_ee_first = dbg0.ee_path_points.front();
    const gobot::Vector3 expected_ee_last = dbg0.ee_path_points.back();
    const double initial_preview_time = planner->GetTimelineState().current_time_s;

    auto verify_trajectory_intact = [&](const std::string& label) {
        EXPECT_EQ(planner->GetStatus(), gobot::MotionPlanningStatus::Ready) << label;
        EXPECT_TRUE(planner->HasTrajectory()) << label;
        EXPECT_DOUBLE_EQ(planner->GetDiagnostics().trajectory_duration_s, expected_duration) << label;
        EXPECT_EQ(planner->GetPinnedRobotId(), pinned_id) << label;
        const auto dbg = planner->GetDebugOverlayData();
        EXPECT_FALSE(dbg.is_stale) << label;
        ASSERT_EQ(dbg.ee_path_points.size(), expected_ee_count) << label;
        EXPECT_TRUE(dbg.ee_path_points.front().isApprox(expected_ee_first, 1.0e-9)) << label;
        EXPECT_TRUE(dbg.ee_path_points.back().isApprox(expected_ee_last, 1.0e-9)) << label;
        EXPECT_TRUE(planner->GetTimelineState().visible) << label;
        EXPECT_TRUE(planner->GetTimelineState().playing) << label;
        EXPECT_FALSE(planner->GetPreviewOverlayMeshes().empty()) << label;
    };

    for (const std::string& ws_id :
         std::vector<std::string>{"default", "simulation", "scripting", "asset_authoring", "motion_planning"}) {
        ASSERT_TRUE(f.editor->SwitchWorkspace(ws_id)) << ws_id;
        f.StepFrames(3);
        EXPECT_EQ(f.editor->GetActiveWorkspaceId(), ws_id);
        EXPECT_EQ(mp_panel->IsOpened(), ws_id == "motion_planning") << ws_id;
        verify_trajectory_intact(ws_id);
    }

    ASSERT_TRUE(f.editor->ToggleMaximizeViewport());
    f.StepFrames(2);
    verify_trajectory_intact("maximized_viewport");
    ASSERT_TRUE(f.editor->ToggleMaximizeViewport());
    f.StepFrames(2);
    verify_trajectory_intact("unmaximized_viewport");
    ASSERT_TRUE(f.editor->ToggleBottomDrawer());
    f.StepFrames(2);
    verify_trajectory_intact("bottom_drawer_collapsed");
    ASSERT_TRUE(f.editor->ToggleBottomDrawer());
    f.StepFrames(2);
    verify_trajectory_intact("bottom_drawer_expanded");

    EXPECT_TRUE(mp_panel->IsOpened());
    EXPECT_EQ(mp_panel->GetExecutionTelemetryChannel(), 2);
    EXPECT_EQ(mp_panel->GetExecutionTelemetryJointIndex(), 3);
    EXPECT_NE(planner->GetTimelineState().current_time_s, initial_preview_time);
    planner->StopPreview();
#endif
}

TEST(TestEditorS247eUxPolish,
     WorkspaceSwitchPreservesUnsavedSceneEditsSelectionAndGizmoState) {
    ScopedTempDir proj("gobot_s247_combined_authoring");
    ScopedTempDir cfg("gobot_s247_combined_authoring_cfg");
    WriteTextFile(proj.Path() / "project.gobot", "{}\n");

    const gobot::Vector3 initial_box_pos(1.0, 0.0, 0.25);
    const gobot::Vector3 unsaved_box_pos(1.45, -0.35, 0.62);

    S247eEditorFixture f(proj.Path());
    ASSERT_TRUE(f.editor->EnableWorkspacePersistenceForTesting(cfg.Path()));
    f.StepFrames(3);

    {
        auto* root = gobot::Object::New<gobot::Node3D>();
        root->SetName("WorkcellRoot");

        auto* arm_mount = gobot::Object::New<gobot::Node3D>();
        arm_mount->SetName("arm_mount");
        arm_mount->SetPosition(gobot::Vector3(0.0, 0.0, 0.5));
        root->AddChild(arm_mount);

        auto* target_box = gobot::Object::New<gobot::MeshInstance3D>();
        target_box->SetName("target_box");
        target_box->SetPosition(initial_box_pos);
        auto box_mesh = gobot::MakeRef<gobot::BoxMesh>();
        box_mesh->SetSize(gobot::Vector3(0.4, 0.3, 0.25));
        target_box->SetMesh(box_mesh);
        root->AddChild(target_box);

        ASSERT_TRUE(SaveNodeAsJscn(root, "res://workcell.jscn"));
    }

    const std::string saved_scene_bytes = ReadTextFile(proj.Path() / "workcell.jscn");
    ASSERT_FALSE(saved_scene_bytes.empty());

    ASSERT_TRUE(f.editor->OpenSceneFromPath("res://workcell.jscn"));
    f.StepFrames(3);
    ASSERT_FALSE(f.editor->IsSceneDirty());

    gobot::Node3D* root = f.editor->GetEditedSceneRoot();
    ASSERT_NE(root, nullptr);
    auto find_child = [](gobot::Node* parent, std::string_view name) -> gobot::Node3D* {
        for (std::size_t i = 0; i < parent->GetChildCount(); ++i) {
            gobot::Node* child = parent->GetChild(static_cast<int>(i));
            if (child != nullptr && child->GetName() == name) {
                return dynamic_cast<gobot::Node3D*>(child);
            }
        }
        return nullptr;
    };
    gobot::Node3D* arm_mount = find_child(root, "arm_mount");
    gobot::Node3D* target_box = find_child(root, "target_box");
    ASSERT_NE(arm_mount, nullptr);
    ASSERT_NE(target_box, nullptr);

    // Apply an unsaved transform edit through the Editor/EngineContext undoable command stack.
    gobot::Affine3 edited_tf = target_box->GetTransform();
    edited_tf.translation() = unsaved_box_pos;
    ASSERT_TRUE(f.editor->GetEngineContext()->ExecuteSceneCommand(
            std::make_unique<gobot::SetNode3DTransformCommand>(
                    target_box->GetInstanceId(), edited_tf, /*global_space=*/false)));
    ASSERT_TRUE(f.editor->IsSceneDirty());
    ASSERT_TRUE(f.editor->GetEngineContext()->CanUndoSceneCommand());
    ASSERT_TRUE(target_box->GetPosition().isApprox(unsaved_box_pos, 1.0e-6));

    // Configure multi-selection, Gizmo state, and custom camera pose.
    f.editor->SetSelectedNodes({arm_mount, target_box}, target_box);
    auto* node3d = f.editor->GetNode3dEditor();
    ASSERT_NE(node3d, nullptr);
    node3d->SetImGuizmoOperation(static_cast<uint32_t>(ImGuizmo::ROTATE));
    node3d->SetGizmoMode(gobot::Node3DEditor::GizmoMode::World);
    node3d->SnapGuizmo() = true;
    const gobot::EditorSceneViewState custom_cam{
            .eye = gobot::Vector3(2.8, -1.9, 1.6),
            .at = gobot::Vector3(0.5, -0.1, 0.4),
            .up = gobot::Vector3::UnitZ(),
            .fov_y = 48.0,
    };
    node3d->ApplySceneViewState(custom_cam);
    f.StepFrames(2);

    auto verify_authoring_state = [&](const std::string& label) {
        EXPECT_TRUE(f.editor->IsSceneDirty()) << label;
        EXPECT_TRUE(f.editor->GetEngineContext()->CanUndoSceneCommand()) << label;
        EXPECT_TRUE(target_box->GetPosition().isApprox(unsaved_box_pos, 1.0e-6)) << label;
        EXPECT_EQ(f.editor->GetSelected(), target_box) << label;
        const auto selected = f.editor->GetSelectedNodes();
        ASSERT_EQ(selected.size(), 2u) << label;
        EXPECT_EQ(selected[0], arm_mount) << label;
        EXPECT_EQ(selected[1], target_box) << label;
        EXPECT_EQ(node3d->GetImGuizmoOperation(), static_cast<uint32_t>(ImGuizmo::ROTATE)) << label;
        EXPECT_EQ(node3d->GetGizmoMode(), gobot::Node3DEditor::GizmoMode::World) << label;
        EXPECT_TRUE(node3d->SnapGuizmo()) << label;
        EXPECT_TRUE(node3d->GetSceneViewState().eye.isApprox(custom_cam.eye, 1.0e-5)) << label;
        EXPECT_TRUE(node3d->GetSceneViewState().at.isApprox(custom_cam.at, 1.0e-5)) << label;
        EXPECT_DOUBLE_EQ(node3d->GetSceneViewState().fov_y, 48.0) << label;
    };

    for (const std::string& ws_id : std::vector<std::string>{
                 "asset_authoring", "simulation", "motion_planning", "scripting", "default"}) {
        ASSERT_TRUE(f.editor->SwitchWorkspace(ws_id)) << ws_id;
        f.StepFrames(3);
        EXPECT_EQ(f.editor->GetActiveWorkspaceId(), ws_id);
        verify_authoring_state(ws_id);
    }

    // Save custom layout, switch away and back, plus transient maximize & bottom drawer.
    std::string custom_ws_id;
    std::string err;
    ASSERT_TRUE(f.editor->SaveCurrentLayoutAs("Authoring Lab", &custom_ws_id, &err)) << err;
    f.StepFrames(2);
    verify_authoring_state("custom_saved");

    ASSERT_TRUE(f.editor->SwitchWorkspace("simulation"));
    f.StepFrames(3);
    verify_authoring_state("after_custom_to_simulation");

    ASSERT_TRUE(f.editor->SwitchWorkspace(custom_ws_id));
    f.StepFrames(3);
    verify_authoring_state("back_to_custom");

    ASSERT_TRUE(f.editor->ToggleMaximizeViewport());
    f.StepFrames(2);
    verify_authoring_state("maximized");
    ASSERT_TRUE(f.editor->ToggleMaximizeViewport());
    f.StepFrames(2);
    verify_authoring_state("unmaximized");
    ASSERT_TRUE(f.editor->ToggleBottomDrawer());
    f.StepFrames(2);
    verify_authoring_state("bottom_collapsed");
    ASSERT_TRUE(f.editor->ToggleBottomDrawer());
    f.StepFrames(2);
    verify_authoring_state("bottom_expanded");

    // Workspace switching must never silently write or alter the unsaved scene file on disk.
    EXPECT_EQ(ReadTextFile(proj.Path() / "workcell.jscn"), saved_scene_bytes);

    // Undo / Redo stack remains completely intact after all workspace transitions.
    ASSERT_TRUE(f.editor->GetEngineContext()->UndoSceneCommand());
    f.StepFrames(2);
    EXPECT_FALSE(f.editor->IsSceneDirty());
    EXPECT_TRUE(target_box->GetPosition().isApprox(initial_box_pos, 1.0e-6));

    ASSERT_TRUE(f.editor->GetEngineContext()->RedoSceneCommand());
    f.StepFrames(2);
    EXPECT_TRUE(f.editor->IsSceneDirty());
    EXPECT_TRUE(target_box->GetPosition().isApprox(unsaved_box_pos, 1.0e-6));
}

TEST(TestEditorS247eUxPolish,
     S47a3HiDpi169NarrowPanelsWrapCleanlyWhilePreservingDefaultLShapedLayout) {
    ScopedTempDir proj("gobot_s47a3_hidpi_panels");
    WriteTextFile(proj.Path() / "project.gobot", "{}\n");

    S247eEditorFixture f(proj.Path(), ImVec2(1600.0f, 1000.0f));
    f.StepFrames(4);

    // Populate a simple robot scene and a few assets so AssetBrowser list view & SceneBundlePanel have real content.
    {
        auto* root = gobot::Object::New<gobot::Node3D>();
        root->SetName("HiDpiWorkcell");
        root->AddChild(BuildHumanoidSizedRobot("hero_bot", gobot::Vector3(0.0, 0.0, 0.68)));
        ASSERT_TRUE(SaveNodeAsJscn(root, "res://hidpi_workcell.jscn"));
    }
    ASSERT_TRUE(f.editor->OpenSceneFromPath("res://hidpi_workcell.jscn"));
    auto* browser = f.editor->GetAssetBrowserPanel();
    auto* bundle_panel = dynamic_cast<gobot::SceneBundlePanel*>(
            f.editor->FindEditorPanelNodeById("###scene_bundle"));
    auto* scene_panel = dynamic_cast<gobot::SceneEditorPanel*>(
            f.editor->FindEditorPanelNodeById("###scene_editor"));
    ASSERT_NE(browser, nullptr);
    ASSERT_NE(bundle_panel, nullptr);
    ASSERT_NE(scene_panel, nullptr);
    browser->RefreshIndex(true);
    ASSERT_TRUE(browser->WaitForIndexIdleForTesting());
    browser->SetViewMode(gobot::AssetBrowserPanel::ViewMode::List);
    f.StepFrames(3);

    // 1. Baseline 1600x1000 @ 1.0x: default L-shaped topology intact, 5 list columns, top bar uncollapsed & zero overlap.
    {
        const auto m_1x = f.editor->GetLastTopBarMetrics();
        EXPECT_FALSE(m_1x.collapsed_to_dropdown);
        EXPECT_LT(m_1x.left_menu_end_x, m_1x.workspace_start_x);
        EXPECT_LT(m_1x.workspace_end_x, m_1x.play_toolbar_start_x);
        EXPECT_LE(m_1x.play_toolbar_end_x, m_1x.window_width + 1.0f);
        EXPECT_EQ(browser->GetLastListColumnCount(), 5);
        EXPECT_LE(browser->GetLastToolbarOverflowX(), 1.0f);
    }

    // 2. Simulate real 1.69x HiDPI metrics (both UI scale override and FontGlobalScale) across 1600x1000 & 1280x720.
    const float prev_font_scale = ImGui::GetIO().FontGlobalScale;
    struct FontScaleRestore {
        gobot::Editor* ed;
        float prev;
        ~FontScaleRestore() {
            ImGui::GetIO().FontGlobalScale = prev;
            if (ed != nullptr) {
                ed->SetUIScaleOverrideForTesting(0.0f);
            }
        }
    } restore_guard{f.editor, prev_font_scale};

    constexpr float kHiDpiScale = 1.69f;
    ImGui::GetIO().FontGlobalScale = kHiDpiScale;
    f.editor->SetUIScaleOverrideForTesting(kHiDpiScale);

    // Populate live validation report and an output dir so every SceneBundlePanel row is active.
    bundle_panel->SetOutputBundleDir((proj.Path() / "out_bundle").string());
    bundle_panel->SetVerifyBundleDir((proj.Path() / "out_bundle").string());
    (void)bundle_panel->TriggerValidate(gobot::SceneBundleValidationSource::LiveScene);

    for (const ImVec2 sz : {ImVec2(1600.0f, 1000.0f), ImVec2(1280.0f, 720.0f)}) {
        ImGui::GetIO().DisplaySize = sz;
        f.editor->ApplyWorkspacePreset(gobot::EditorWorkspacePreset::Default);
        f.StepFrames(4);

        // Default L-shaped topology preserved (SceneEditor left, Viewport center, Inspector right, AssetBrowser/Bundle bottom).
        auto dock_of = [](const char* pid) -> ImGuiDockNode* {
            if (::ImGuiWindow* w = ImGui::FindWindowByName(pid)) {
                if (w->DockId != 0) return ImGui::DockBuilderGetNode(w->DockId);
            }
            if (ImGuiWindowSettings* s = ImGui::FindWindowSettingsByID(ImHashStr(pid))) {
                return ImGui::DockBuilderGetNode(s->DockId);
            }
            return nullptr;
        };
        ASSERT_NE(dock_of("###scene_editor"), nullptr);
        ASSERT_NE(dock_of("###scene_view3d"), nullptr);
        ASSERT_NE(dock_of("###inspector"), nullptr);
        ASSERT_NE(dock_of("###asset_browser"), nullptr);
        ASSERT_NE(dock_of("###scene_bundle"), nullptr);
        EXPECT_EQ(dock_of("###asset_browser")->ID, dock_of("###scene_bundle")->ID);
        EXPECT_LT(dock_of("###scene_editor")->Pos.x, dock_of("###scene_view3d")->Pos.x);
        EXPECT_LT(dock_of("###scene_view3d")->Pos.x, dock_of("###inspector")->Pos.x);

        // Top bar (including the new Reset button) has zero overlap and zero right-edge overflow.
        const auto m_top = f.editor->GetLastTopBarMetrics();
        EXPECT_LT(m_top.left_menu_end_x, m_top.workspace_start_x) << sz.x << "x" << sz.y;
        EXPECT_LT(m_top.workspace_end_x, m_top.play_toolbar_start_x) << sz.x << "x" << sz.y;
        EXPECT_LE(m_top.play_toolbar_end_x, m_top.window_width + 1.0f) << sz.x << "x" << sz.y;

        // AssetBrowser toolbar wraps cleanly and List View scales Type column + adapts column count.
        f.editor->FocusAssetBrowserPanel();
        browser->SetViewMode(gobot::AssetBrowserPanel::ViewMode::List);
        f.StepFrames(3);
        EXPECT_LE(browser->GetLastToolbarOverflowX(), 1.0f) << sz.x << "x" << sz.y;
        EXPECT_GE(browser->GetLastListTypeColumnWidth(), 92.0f * kHiDpiScale - 1.0f)
                << sz.x << "x" << sz.y;
        if (sz.x <= 1280.0f) {
            EXPECT_LE(browser->GetLastListColumnCount(), 3)
                    << "Narrow 1280x720 @ 1.69x list view should drop low-priority columns";
        }

        // SceneBundlePanel Validate / Export / Audit tabs wrap cleanly with zero control overflow!
        for (const auto tab : {gobot::SceneBundlePanel::Tab::Validate,
                               gobot::SceneBundlePanel::Tab::Export,
                               gobot::SceneBundlePanel::Tab::Audit}) {
            bundle_panel->OpenAndFocusTab(tab, /*trigger_default_action=*/false);
            f.StepFrames(3);
            const auto lm = bundle_panel->GetLastLayoutMetrics();
            EXPECT_GT(lm.avail_width, 100.0f) << sz.x << "x" << sz.y;
            EXPECT_LE(lm.max_control_overflow_x, 1.0f)
                    << "SceneBundlePanel overflowed at " << sz.x << "x" << sz.y
                    << " tab=" << static_cast<int>(tab);
            if (tab == gobot::SceneBundlePanel::Tab::Validate) {
                EXPECT_TRUE(lm.validate_controls_wrapped)
                        << "Validate controls should wrap cleanly at 1.69x HiDPI";
            }
        }

        // SceneEditorPanel Play Mode read-only banner adapts & wraps with zero horizontal overflow!
        gobot::ScenePlayStartOptions play_opts;
        play_opts.run_node_scripts = false;
        play_opts.override_backend = gobot::PhysicsBackendType::Null;
        ASSERT_TRUE(f.editor->PlayScene(play_opts)) << f.editor->GetScenePlaySessionLastError();
        f.StepFrames(3);
        EXPECT_FALSE(scene_panel->GetLastReadOnlyBannerText().empty()) << sz.x << "x" << sz.y;
        EXPECT_LE(scene_panel->GetLastReadOnlyBannerOverflowX(), 1.0f)
                << "Runtime read-only banner clipped at " << sz.x << "x" << sz.y;
        ASSERT_TRUE(f.editor->StopScene());
        f.StepFrames(2);
    }
}

} // namespace
