/* SPDX-License-Identifier: Apache-2.0 */

#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <gobot/core/config/project_setting.hpp>
#include <gobot/core/os/input.hpp>
#include <gobot/editor/edited_scene.hpp>
#include <gobot/editor/editor.hpp>
#include <gobot/editor/imgui/asset_browser_panel.hpp>
#include <gobot/editor/imgui/console_panel.hpp>
#include <gobot/editor/imgui/imgui_manager.hpp>
#include <gobot/editor/imgui/inspector_panel.hpp>
#include <gobot/editor/imgui/python_panel.hpp>
#include <gobot/editor/imgui/scene_view_3d_panel.hpp>
#include <gobot/editor/node3d_editor.hpp>
#include <gobot/main/engine_context.hpp>
#include <gobot/rendering/render_server.hpp>
#include <gobot/scene/attachment_pad_3d.hpp>
#include <gobot/scene/camera_3d.hpp>
#include <gobot/scene/collision_shape_3d.hpp>
#include <gobot/scene/imgui_window.hpp>
#include <gobot/scene/joint_3d.hpp>
#include <gobot/scene/link_3d.hpp>
#include <gobot/scene/node_3d.hpp>
#include <gobot/scene/resources/box_shape_3d.hpp>
#include <gobot/scene/robot_3d.hpp>
#include <gobot/scene/scene_tree.hpp>
#include <gobot/simulation/simulation_server.hpp>

#include "gobot/editor/imgui/default_dock_layout.hpp"
#include "imgui.h"
#include "imgui_internal.h"

namespace {

class ScopedEnvVar {
public:
    ScopedEnvVar(const char* name, const std::string& value) : name_(name) {
        if (const char* old = std::getenv(name_)) {
            had_old_ = true;
            old_value_ = old;
        }
#ifdef _WIN32
        _putenv_s(name_, value.c_str());
#else
        setenv(name_, value.c_str(), 1);
#endif
    }

    ~ScopedEnvVar() {
#ifdef _WIN32
        if (had_old_) {
            _putenv_s(name_, old_value_.c_str());
        } else {
            _putenv_s(name_, "");
        }
#else
        if (had_old_) {
            setenv(name_, old_value_.c_str(), 1);
        } else {
            unsetenv(name_);
        }
#endif
    }

private:
    const char* name_;
    bool had_old_{false};
    std::string old_value_;
};

class ScopedTempDir {
public:
    explicit ScopedTempDir(const std::string& prefix) {
        const auto base = std::filesystem::temp_directory_path();
        path_ = base / (prefix + "_" + std::to_string(std::rand()));
        std::filesystem::remove_all(path_);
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

std::string ReadFileText(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

struct HeadlessEditorFixture {
    gobot::ProjectSettings settings;
    gobot::Input input;
    gobot::RenderServer render_server;
    gobot::SimulationServer simulation;
    gobot::SceneTree* tree{nullptr};
    gobot::Editor* editor{nullptr};

    explicit HeadlessEditorFixture(ImVec2 display_size = ImVec2(1600.0f, 900.0f)) {
        tree = gobot::Object::New<gobot::SceneTree>();
        tree->Initialize();
        editor = gobot::Object::New<gobot::Editor>();
        tree->GetRoot()->AddChild(editor);
        ImGui::GetIO().DisplaySize = display_size;
    }

    ~HeadlessEditorFixture() {
        if (tree != nullptr) {
            tree->Finalize();
            gobot::Object::Delete(tree);
            tree = nullptr;
            editor = nullptr;
        }
    }

    void StepFrames(int count = 3) {
        for (int i = 0; i < count; ++i) {
            tree->Process(1.0 / 60.0);
        }
    }

    ImGuiDockNode* DockFor(const char* panel_id) const {
        if (ImGuiWindow* win = ImGui::FindWindowByName(panel_id)) {
            if (win->DockId != 0) {
                return ImGui::DockBuilderGetNode(win->DockId);
            }
        }
        if (ImGuiWindowSettings* s = ImGui::FindWindowSettingsByID(ImHashStr(panel_id))) {
            return ImGui::DockBuilderGetNode(s->DockId);
        }
        return nullptr;
    }
};

TEST(TestEditorLayoutFoundation, HeadlessImGuiManagerIsolatesUserIniAndDisablesOsViewportsByDefault) {
    ScopedTempDir fake_home("gobot_s247a_home");
    ScopedTempDir fake_cfg("gobot_s247a_cfg");
    ScopedTempDir fake_cwd("gobot_s247a_cwd");

    const std::filesystem::path sentinel_ini = fake_cfg.Path() / "imgui.ini";
    const std::string sentinel_content = "[Window][user_sentinel]\nPos=42,42\nSize=400,300\n";
    {
        std::ofstream ofs(sentinel_ini, std::ios::binary);
        ofs << sentinel_content;
    }

    ScopedEnvVar env_home("HOME", fake_home.Path().string());
    ScopedEnvVar env_cfg("GOBOT_CONFIG_DIR", fake_cfg.Path().string());
    const auto prev_cwd = std::filesystem::current_path();
    std::filesystem::current_path(fake_cwd.Path());

    EXPECT_EQ(gobot::ImGuiManager::ResolveConfigDirectory(), fake_cfg.Path());
    EXPECT_EQ(gobot::ImGuiManager::ResolveDefaultImGuiIniPath(), sentinel_ini.string());
    EXPECT_FALSE(gobot::ImGuiManager::IsOsFloatingViewportsEnabledByDefault());

    {
        HeadlessEditorFixture f;
        ASSERT_NE(f.editor->GetImGuiManager(), nullptr);
        EXPECT_TRUE(f.editor->GetImGuiManager()->IsHeadless());
        EXPECT_EQ(ImGui::GetIO().IniFilename, nullptr);
        EXPECT_FALSE(f.editor->GetImGuiManager()->IsOsFloatingViewportsEnabled());
        EXPECT_EQ(ImGui::GetIO().ConfigFlags & ImGuiConfigFlags_ViewportsEnable, 0);
        f.StepFrames(3);
    }

    std::filesystem::current_path(prev_cwd);
    EXPECT_EQ(ReadFileText(sentinel_ini), sentinel_content);
    EXPECT_FALSE(std::filesystem::exists(fake_cwd.Path() / "imgui.ini"));
    EXPECT_FALSE(std::filesystem::exists(fake_home.Path() / ".gobot" / "imgui.ini"));
}

TEST(TestEditorLayoutFoundation, SceneView3DIsNonClosableAndConsoleHasTitleBar) {
    HeadlessEditorFixture f;
    f.StepFrames(2);

    auto* viewport_panel =
            gobot::Object::PointerCastTo<gobot::ImGuiWindow>(f.editor->FindEditorPanelNodeById("###scene_view3d"));
    ASSERT_NE(viewport_panel, nullptr);
    EXPECT_FALSE(viewport_panel->IsClosable());
    EXPECT_FALSE(f.editor->IsEditorPanelClosable("###scene_view3d"));
    EXPECT_TRUE(viewport_panel->IsOpened());
    viewport_panel->SetOpen(false);
    EXPECT_TRUE(viewport_panel->IsOpened());
    f.editor->SetEditorPanelOpen("###scene_view3d", false);
    EXPECT_TRUE(f.editor->IsEditorPanelOpen("###scene_view3d"));

    auto* console_panel =
            gobot::Object::PointerCastTo<gobot::ImGuiWindow>(f.editor->FindEditorPanelNodeById("###console"));
    ASSERT_NE(console_panel, nullptr);
    EXPECT_TRUE(console_panel->IsClosable());
    EXPECT_EQ(console_panel->GetImGuiWindowFlags() & ImGuiWindowFlags_NoTitleBar, 0);
}

TEST(TestEditorLayoutFoundation, DefaultStartupAndResetRestoreVisibilityPositionAndActiveTabs) {
    HeadlessEditorFixture f;
    f.StepFrames(5);

    // Verify Default preset visibility: 7 open, 4 secondary closed.
    for (const auto& state : gobot::GetEditorWorkspacePresetPanelStates(gobot::EditorWorkspacePreset::Default)) {
        auto* panel = f.editor->FindEditorPanelNodeById(state.id);
        ASSERT_NE(panel, nullptr) << "Missing panel: " << state.id;
        EXPECT_EQ(f.editor->IsEditorPanelOpen(state.id), state.default_open)
                << "Unexpected default visibility for " << state.id;
        ASSERT_NE(f.DockFor(state.id), nullptr) << "Panel not docked: " << state.id;
    }

    // Verify L-shaped dock grouping and selected tabs persist across multiple frames.
    ASSERT_EQ(f.DockFor("###inspector"), f.DockFor("###physics"));
    ASSERT_EQ(f.DockFor("###asset_browser"), f.DockFor("###console"));
    ASSERT_EQ(f.DockFor("###scene_editor"), f.DockFor("###resources"));
    EXPECT_EQ(f.DockFor("###inspector")->SelectedTabId,
              gobot::detail::ComputeEditorPanelTabId("###inspector"));
    EXPECT_EQ(f.DockFor("###asset_browser")->SelectedTabId,
              gobot::detail::ComputeEditorPanelTabId("###asset_browser"));
    EXPECT_EQ(f.DockFor("###scene_editor")->SelectedTabId,
              gobot::detail::ComputeEditorPanelTabId("###scene_editor"));
    EXPECT_EQ(f.DockFor("###inspector")->VisibleWindow, ImGui::FindWindowByName("###inspector"));
    EXPECT_EQ(f.DockFor("###asset_browser")->VisibleWindow, ImGui::FindWindowByName("###asset_browser"));
    EXPECT_EQ(f.DockFor("###scene_editor")->VisibleWindow, ImGui::FindWindowByName("###scene_editor"));

    // Mutate visibility, move Physics out, focus Physics, open Python.
    f.editor->SetEditorPanelOpen("###inspector", false);
    f.editor->SetEditorPanelOpen("###asset_browser", false);
    f.editor->SetEditorPanelOpen("###python", true);
    ImGui::DockBuilderDockWindow("###physics", f.DockFor("###scene_view3d")->ID);
    ImGui::SetWindowFocus("###physics");
    f.StepFrames(2);
    EXPECT_FALSE(f.editor->IsEditorPanelOpen("###inspector"));
    EXPECT_FALSE(f.editor->IsEditorPanelOpen("###asset_browser"));
    EXPECT_TRUE(f.editor->IsEditorPanelOpen("###python"));
    EXPECT_NE(f.DockFor("###physics"), f.DockFor("###inspector"));

    // ResetCurrentLayout must restore position, visibility, and active tabs cleanly.
    f.editor->ResetCurrentLayout();
    f.StepFrames(5);

    EXPECT_TRUE(f.editor->IsEditorPanelOpen("###inspector"));
    EXPECT_TRUE(f.editor->IsEditorPanelOpen("###asset_browser"));
    EXPECT_FALSE(f.editor->IsEditorPanelOpen("###python"));
    EXPECT_EQ(f.DockFor("###inspector"), f.DockFor("###physics"));
    EXPECT_EQ(f.DockFor("###asset_browser"), f.DockFor("###console"));
    EXPECT_EQ(f.DockFor("###inspector")->SelectedTabId,
              gobot::detail::ComputeEditorPanelTabId("###inspector"));
    EXPECT_EQ(f.DockFor("###asset_browser")->SelectedTabId,
              gobot::detail::ComputeEditorPanelTabId("###asset_browser"));
    EXPECT_EQ(f.DockFor("###scene_editor")->SelectedTabId,
              gobot::detail::ComputeEditorPanelTabId("###scene_editor"));
    EXPECT_EQ(f.DockFor("###inspector")->VisibleWindow, ImGui::FindWindowByName("###inspector"));
    EXPECT_EQ(f.DockFor("###asset_browser")->VisibleWindow, ImGui::FindWindowByName("###asset_browser"));
    EXPECT_EQ(f.DockFor("###scene_editor")->VisibleWindow, ImGui::FindWindowByName("###scene_editor"));
}

TEST(TestEditorLayoutFoundation, WorkspacePresetSwitchingDuringPlayPreservesSceneSimulationSelectionAndCamera) {
    HeadlessEditorFixture f;
    f.StepFrames(2);

    // Populate edited scene with ground + Robot3D so MuJoCo Play starts cleanly.
    gobot::Node3D* root = f.editor->GetEditedSceneRoot();
    ASSERT_NE(root, nullptr);
    ASSERT_TRUE(f.editor->AddGroundToEditedScene());
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("LayoutProbeRobot");
    root->AddChild(robot);
    auto* base_link = gobot::Object::New<gobot::Link3D>();
    base_link->SetName("base_link");
    base_link->SetMass(1.0);
    base_link->SetPosition({0.0, 0.0, 0.5});
    robot->AddChild(base_link);
    auto* shape_node = gobot::Object::New<gobot::CollisionShape3D>();
    shape_node->SetName("base_box");
    auto box = gobot::MakeRef<gobot::BoxShape3D>();
    box->SetSize(gobot::Vector3(0.2, 0.2, 0.2));
    shape_node->SetShape(box);
    base_link->AddChild(shape_node);
    f.editor->SetSelected(robot);

    gobot::EditorSceneViewState custom_cam;
    custom_cam.eye = gobot::Vector3(3.25, -4.5, 2.75);
    custom_cam.at = gobot::Vector3(0.5, 0.25, 0.4);
    custom_cam.up = gobot::Vector3(0.0, 0.0, 1.0);
    custom_cam.fov_y = 62.0;
    f.editor->GetNode3dEditor()->ApplySceneViewState(custom_cam);
    const gobot::EditorSceneViewState cam_before = f.editor->GetNode3dEditor()->GetSceneViewState();

    auto* python_panel = dynamic_cast<gobot::PythonPanel*>(f.editor->FindEditorPanelNodeById("###python"));
    ASSERT_NE(python_panel, nullptr);
    python_panel->SetEditorTextForTesting("# unsaved controller draft\nx = 42\n");
    const std::string draft_before = python_panel->GetEditorTextForTesting();

    const std::uint64_t scene_epoch_before = f.editor->GetEngineContext()->GetSceneEpoch();
    ASSERT_TRUE(f.editor->PlayScene()) << f.editor->GetScenePlaySessionLastError();
    ASSERT_TRUE(f.editor->IsScenePlaySessionRunning());
    f.editor->AdvancePlayPhysics(0.02);
    const std::uint64_t sim_frames_before = f.simulation.GetFrameCount();
    const gobot::PhysicsWorld* sim_world_before = f.simulation.GetWorld().Get();
    ASSERT_NE(sim_world_before, nullptr);
    ASSERT_GT(sim_frames_before, 0u);
    const auto* runtime_tree_before = f.editor->GetRuntimeSceneTree();
    ASSERT_NE(runtime_tree_before, nullptr);
    const gobot::Node* selected_before = f.editor->GetSelected();
    ASSERT_NE(selected_before, nullptr);

    // Switch through all 5 workspace presets and reset while Play Mode is running (P1-1).
    const std::array<gobot::EditorWorkspacePreset, 5> sequence = {{
            gobot::EditorWorkspacePreset::AssetAuthoring,
            gobot::EditorWorkspacePreset::Simulation,
            gobot::EditorWorkspacePreset::MotionPlanning,
            gobot::EditorWorkspacePreset::Scripting,
            gobot::EditorWorkspacePreset::Default,
    }};
    for (gobot::EditorWorkspacePreset preset : sequence) {
        f.editor->ApplyWorkspacePreset(preset);
        f.StepFrames(5);
        EXPECT_EQ(f.editor->GetActiveWorkspacePreset(), preset);
        EXPECT_EQ(f.editor->GetEngineContext()->GetSceneEpoch(), scene_epoch_before);
        EXPECT_TRUE(f.editor->IsScenePlaySessionRunning());
        EXPECT_EQ(f.editor->GetRuntimeSceneTree(), runtime_tree_before);
        EXPECT_EQ(f.simulation.GetWorld().Get(), sim_world_before);
        EXPECT_GE(f.simulation.GetFrameCount(), sim_frames_before);
        EXPECT_EQ(f.editor->GetSelected(), selected_before);
        EXPECT_EQ(python_panel->GetEditorTextForTesting(), draft_before);

        const gobot::EditorSceneViewState cam_now = f.editor->GetNode3dEditor()->GetSceneViewState();
        EXPECT_NEAR((cam_now.eye - cam_before.eye).norm(), 0.0, 1e-6);
        EXPECT_NEAR((cam_now.at - cam_before.at).norm(), 0.0, 1e-6);
        EXPECT_NEAR(cam_now.fov_y, cam_before.fov_y, 1e-6);

        // Verify newly-appearing secondary panels do not steal the active tab on frames N+1..N+4.
        for (const auto& state : gobot::GetEditorWorkspacePresetPanelStates(preset)) {
            EXPECT_EQ(f.editor->IsEditorPanelOpen(state.id), state.default_open)
                    << "Visibility mismatch for " << state.id;
            if (state.default_open && state.selected_tab) {
                ImGuiDockNode* node = f.DockFor(state.id);
                ASSERT_NE(node, nullptr) << "Missing dock node for " << state.id;
                EXPECT_EQ(node->SelectedTabId, gobot::detail::ComputeEditorPanelTabId(state.id))
                        << "Selected tab drifted for " << state.id;
                EXPECT_EQ(node->VisibleWindow, ImGui::FindWindowByName(state.id))
                        << "VisibleWindow drifted for " << state.id;
            }
        }
    }

    f.editor->StopScene();
}

TEST(TestEditorLayoutFoundation, StartupRecoveryRunsOnceAndDoesNotFightUserUndocking) {
    HeadlessEditorFixture f;

    // Pre-seed a legacy persisted dock tree BEFORE Editor's first BeginDockSpace() frame:
    // - ###inspector and ###scene_editor are orphaned (DockId == 0)
    // - ###asset_browser and ###scene_bundle are completely absent
    const ImGuiID dockspace_id = gobot::ComputeEditorDockspaceId();
    EXPECT_EQ(dockspace_id, 0x3CF1C18Du);
    ImGui::DockBuilderRemoveNode(dockspace_id);
    ImGui::DockBuilderAddNode(dockspace_id, ImGuiDockNodeFlags_None);
    if (ImGuiDockNode* created = ImGui::DockBuilderGetNode(dockspace_id)) {
        created->SetLocalFlags(created->LocalFlags | ImGuiDockNodeFlags_DockSpace);
    }
    ImGui::DockBuilderSetNodeSize(dockspace_id, ImVec2(1600.0f, 872.0f));
    ImGuiID main = dockspace_id;
    ImGuiID left = ImGui::DockBuilderSplitNode(main, ImGuiDir_Left, 0.20f, nullptr, &main);
    ImGuiID right = ImGui::DockBuilderSplitNode(main, ImGuiDir_Right, 0.28f, nullptr, &main);
    ImGuiID bottom = ImGui::DockBuilderSplitNode(main, ImGuiDir_Down, 0.25f, nullptr, &main);
    ImGui::DockBuilderDockWindow("###scene_view3d", main);
    ImGui::DockBuilderDockWindow("###resources", left);
    ImGui::DockBuilderDockWindow("###physics", right);
    ImGui::DockBuilderDockWindow("###console", bottom);
    ImGui::DockBuilderFinish(dockspace_id);

    ImGuiWindowSettings* orphan_inspector = ImGui::CreateNewWindowSettings("###inspector");
    orphan_inspector->DockId = 0;
    ImGuiWindowSettings* orphan_scene_tree = ImGui::CreateNewWindowSettings("###scene_editor");
    orphan_scene_tree->DockId = 0;

    f.StepFrames(3);

    // One-shot startup recovery docked both orphans and all missing panels without rebuilding the tree.
    const gobot::EditorDockSanitizeReport report = f.editor->GetLastDockSanitizeReport();
    EXPECT_FALSE(report.rebuilt_dockspace);
    EXPECT_GE(report.recovered_orphan_count, 2u);
    EXPECT_GE(report.recovered_missing_count, 5u);
    EXPECT_EQ(f.DockFor("###inspector"), f.DockFor("###physics"));
    EXPECT_EQ(f.DockFor("###scene_editor"), f.DockFor("###resources"));
    EXPECT_EQ(f.DockFor("###asset_browser"), f.DockFor("###console"));
    EXPECT_EQ(f.DockFor("###scene_bundle"), f.DockFor("###console"));

    // Subsequent frames must NOT re-run auto-redocking if the user moves/undocks a panel (P1-2).
    const std::size_t prev_orphan_count = report.recovered_orphan_count;
    ImGui::DockBuilderDockWindow("###console", f.DockFor("###scene_view3d")->ID);
    f.StepFrames(3);
    EXPECT_EQ(f.DockFor("###console"), f.DockFor("###scene_view3d"));
    EXPECT_EQ(f.editor->GetLastDockSanitizeReport().recovered_orphan_count, prev_orphan_count);
}

TEST(TestEditorLayoutFoundation, RepeatedInspectorSelectionDoesNotGrowSerializedIni) {
    HeadlessEditorFixture f;
    gobot::Node3D* root = f.editor->GetEditedSceneRoot();
    ASSERT_NE(root, nullptr);

    std::vector<gobot::Node*> nodes;
    nodes.push_back(root);
    for (int i = 0; i < 4; ++i) {
        auto* n = gobot::Object::New<gobot::Node3D>();
        n->SetName("Node_" + std::to_string(i));
        root->AddChild(n);
        nodes.push_back(n);
    }
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("ProbeRobot");
    root->AddChild(robot);
    nodes.push_back(robot);

    auto* link = gobot::Object::New<gobot::Link3D>();
    link->SetName("BaseLink");
    robot->AddChild(link);
    nodes.push_back(link);

    auto* joint = gobot::Object::New<gobot::Joint3D>();
    joint->SetName("ArmJoint");
    link->AddChild(joint);
    nodes.push_back(joint);

    auto* pad = gobot::Object::New<gobot::AttachmentPad3D>();
    pad->SetName("PadA");
    link->AddChild(pad);
    nodes.push_back(pad);

    auto* cam = gobot::Object::New<gobot::Camera3D>();
    cam->SetName("WristCam");
    link->AddChild(cam);
    nodes.push_back(cam);

    f.StepFrames(2);

    std::vector<std::size_t> ini_sizes;
    for (int round = 0; round < 3; ++round) {
        for (gobot::Node* node : nodes) {
            f.editor->SetSelected(node);
            f.StepFrames(2);
        }
        std::size_t ini_len = 0;
        const char* ini_raw = ImGui::SaveIniSettingsToMemory(&ini_len);
        ASSERT_NE(ini_raw, nullptr);
        const std::string ini_str(ini_raw, ini_len);
        EXPECT_EQ(ini_str.find("[Table]"), std::string::npos)
                << "Leaked [Table] section found in serialized INI on round " << round;
        EXPECT_EQ(ini_str.find("[Window][gobot_dockspace_v2]"), std::string::npos)
                << "Leaked dockspace host window section found in serialized INI";
        EXPECT_EQ(ini_str.find("filebrowser_"), std::string::npos);
        ini_sizes.push_back(ini_len);
    }

    ASSERT_EQ(ini_sizes.size(), 3u);
    // Once all active panels are settled in round 0, subsequent selection rounds must not grow INI size.
    EXPECT_EQ(ini_sizes[1], ini_sizes[2]);
    EXPECT_LT(ini_sizes[2], 4096u);
}

TEST(TestEditorLayoutFoundation, LiveEditorRecoversDisconnectedMonitorFloatingTabGroup) {
    // 1. Default mode: floating Inspector+Physics group on a disconnected secondary monitor
    //    at (4100, 300) is redocked back into the main DockSpace across live Editor frames.
    {
        HeadlessEditorFixture f(ImVec2(1280.0f, 720.0f));
        const ImGuiID dockspace_id = gobot::ComputeEditorDockspaceId();
        gobot::BuildDefaultEditorDockLayout(dockspace_id, ImVec2(1280.0f, 692.0f), 1.0f);

        const ImGuiID floating_group = ImHashStr("LiveDisconnectedFloatingTabGroup");
        ImGui::DockBuilderRemoveNode(floating_group);
        ImGui::DockBuilderAddNode(floating_group, ImGuiDockNodeFlags_None);
        ImGui::DockBuilderSetNodePos(floating_group, ImVec2(4100.0f, 300.0f));
        ImGui::DockBuilderSetNodeSize(floating_group, ImVec2(380.0f, 480.0f));
        ImGui::DockBuilderDockWindow("###inspector", floating_group);
        ImGui::DockBuilderDockWindow("###physics", floating_group);
        ImGui::DockBuilderFinish(floating_group);

        f.StepFrames(4);

        const gobot::EditorDockSanitizeReport report = f.editor->GetLastDockSanitizeReport();
        EXPECT_FALSE(report.rebuilt_dockspace);
        EXPECT_GE(report.recovered_orphan_count, 2u);
        ASSERT_NE(f.DockFor("###inspector"), nullptr);
        ASSERT_NE(f.DockFor("###physics"), nullptr);
        EXPECT_EQ(ImGui::DockNodeGetRootNode(f.DockFor("###inspector"))->ID, dockspace_id);
        EXPECT_EQ(ImGui::DockNodeGetRootNode(f.DockFor("###physics"))->ID, dockspace_id);
        ImGuiWindow* insp_win = ImGui::FindWindowByName("###inspector");
        ASSERT_NE(insp_win, nullptr);
        EXPECT_GE(insp_win->Pos.x, 0.0f);
        EXPECT_LT(insp_win->Pos.x, 1280.0f);
    }

    // 2. Custom mode: floating Inspector+Physics tab group stays grouped and floating,
    //    and its live HostWindow/DockNode settles cleanly inside [0..1280, 0..720].
    {
        HeadlessEditorFixture f(ImVec2(1280.0f, 720.0f));
        f.editor->SetDockSanitizeMode(gobot::EditorDockSanitizeMode::Custom);
        const ImGuiID dockspace_id = gobot::ComputeEditorDockspaceId();
        gobot::BuildDefaultEditorDockLayout(dockspace_id, ImVec2(1280.0f, 692.0f), 1.0f);

        const ImGuiID floating_group = ImHashStr("LiveDisconnectedCustomFloatingTabGroup");
        ImGui::DockBuilderRemoveNode(floating_group);
        ImGui::DockBuilderAddNode(floating_group, ImGuiDockNodeFlags_None);
        ImGui::DockBuilderSetNodePos(floating_group, ImVec2(4100.0f, 300.0f));
        ImGui::DockBuilderSetNodeSize(floating_group, ImVec2(380.0f, 480.0f));
        ImGui::DockBuilderDockWindow("###inspector", floating_group);
        ImGui::DockBuilderDockWindow("###physics", floating_group);
        gobot::detail::SetDockNodeSelectedTab(floating_group, "###physics");
        ImGui::DockBuilderFinish(floating_group);

        f.StepFrames(4);

        const gobot::EditorDockSanitizeReport report = f.editor->GetLastDockSanitizeReport();
        EXPECT_FALSE(report.rebuilt_dockspace);
        EXPECT_EQ(report.recovered_orphan_count, 0u);
        EXPECT_EQ(report.clamped_floating_count, 1u);

        ImGuiDockNode* insp_node = f.DockFor("###inspector");
        ImGuiDockNode* phys_node = f.DockFor("###physics");
        ASSERT_NE(insp_node, nullptr);
        EXPECT_EQ(insp_node, phys_node);
        EXPECT_EQ(ImGui::DockNodeGetRootNode(insp_node)->ID, floating_group);
        EXPECT_GE(insp_node->Pos.x, 0.0f);
        EXPECT_LE(insp_node->Pos.x + insp_node->Size.x, 1280.0f);
        EXPECT_GE(insp_node->Pos.y, 0.0f);
        EXPECT_LE(insp_node->Pos.y + insp_node->Size.y, 720.0f);
        ASSERT_NE(insp_node->HostWindow, nullptr);
        EXPECT_GE(insp_node->HostWindow->Pos.x, 0.0f);
        EXPECT_LE(insp_node->HostWindow->Pos.x + insp_node->HostWindow->Size.x, 1280.0f);
    }
}

} // namespace
