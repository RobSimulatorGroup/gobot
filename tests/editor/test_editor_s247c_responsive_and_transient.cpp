/* SPDX-License-Identifier: Apache-2.0 */

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/os/input.hpp"
#include "gobot/editor/editor.hpp"
#include "gobot/editor/imgui/asset_browser_panel.hpp"
#include "gobot/editor/imgui/default_dock_layout.hpp"
#include "gobot/editor/imgui/editor_workspace_manager.hpp"
#include "gobot/editor/imgui/imgui_manager.hpp"
#include "gobot/editor/imgui/python_panel.hpp"
#include "gobot/editor/imgui/scene_view_3d_panel.hpp"
#include "gobot/editor/node3d_editor.hpp"
#include "gobot/main/engine_context.hpp"
#include "gobot/rendering/render_server.hpp"
#include "gobot/scene/collision_shape_3d.hpp"
#include "gobot/scene/link_3d.hpp"
#include "gobot/scene/resources/box_shape_3d.hpp"
#include "gobot/scene/robot_3d.hpp"
#include "gobot/scene/scene_tree.hpp"
#include "gobot/simulation/simulation_server.hpp"
#include "imgui.h"
#include "imgui_internal.h"

namespace {

std::atomic<std::uint64_t> g_s247c_dir_counter{1};

class ScopedTempDir {
public:
    explicit ScopedTempDir(const std::string& prefix) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const auto id = g_s247c_dir_counter.fetch_add(1, std::memory_order_relaxed);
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

std::string ReadText(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

struct S247cEditorFixture {
    gobot::ProjectSettings project_settings;
    gobot::Input input;
    gobot::RenderServer render_server;
    gobot::SimulationServer simulation;
    gobot::SceneTree* tree{nullptr};
    gobot::Editor* editor{nullptr};

    explicit S247cEditorFixture(const std::filesystem::path& config_dir = {},
                                ImVec2 display_size = ImVec2(1600.0f, 1000.0f)) {
        tree = gobot::Object::New<gobot::SceneTree>();
        tree->Initialize();
        editor = gobot::Object::New<gobot::Editor>();
        tree->GetRoot()->AddChild(editor);
        ImGui::GetIO().DisplaySize = display_size;
        if (!config_dir.empty()) {
            EXPECT_TRUE(editor->EnableWorkspacePersistenceForTesting(config_dir));
        }
    }

    ~S247cEditorFixture() { Shutdown(); }

    void Shutdown() {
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
        if (::ImGuiWindow* win = ImGui::FindWindowByName(panel_id)) {
            if (win->DockId != 0) {
                return ImGui::DockBuilderGetNode(win->DockId);
            }
        }
        if (ImGuiWindowSettings* s = ImGui::FindWindowSettingsByID(ImHashStr(panel_id))) {
            return ImGui::DockBuilderGetNode(s->DockId);
        }
        return nullptr;
    }

    ImVec2 WindowSizeFor(const char* panel_id) const {
        if (ImGuiDockNode* n = DockFor(panel_id)) {
            if (n->Size.x > 0.0f && n->Size.y > 0.0f) {
                return n->Size;
            }
        }
        if (::ImGuiWindow* win = ImGui::FindWindowByName(panel_id)) {
            return win->Size;
        }
        return ImVec2(0.0f, 0.0f);
    }
};

TEST(TestEditorS247cResponsiveAndTransient,
     ShiftSpaceMaximizeAndRestorePreservesSplitRatiosTabsPlaySessionAndPersistence) {
    ScopedTempDir cfg("gobot_s247c_maximize");
    {
        S247cEditorFixture f(cfg.Path(), ImVec2(1600.0f, 1000.0f));
        f.StepFrames(4);
        ASSERT_FALSE(f.editor->IsPanelMaximized());

        // Customize active tabs on right and bottom columns so we verify 100% lossless restore.
        ASSERT_NE(f.DockFor("###inspector"), nullptr);
        ASSERT_NE(f.DockFor("###asset_browser"), nullptr);
        gobot::detail::SetDockNodeSelectedTab(f.DockFor("###inspector")->ID, "###physics");
        gobot::detail::SetDockNodeSelectedTab(f.DockFor("###asset_browser")->ID, "###console");
        f.StepFrames(3);

        const ImVec2 vp_before = f.WindowSizeFor("###scene_view3d");
        const ImVec2 right_before = f.WindowSizeFor("###inspector");
        const ImVec2 bottom_before = f.WindowSizeFor("###asset_browser");
        ASSERT_GT(vp_before.x, 400.0f);
        ASSERT_GT(right_before.x, 250.0f);
        ASSERT_GT(bottom_before.y, 140.0f);

        // Start a live MuJoCo Play session with selection and unsaved Python draft (P1-1).
        ASSERT_TRUE(f.editor->AddGroundToEditedScene());
        auto* root = f.editor->GetEditedSceneRoot();
        auto* robot = gobot::Object::New<gobot::Robot3D>();
        robot->SetName("MaxProbeRobot");
        auto* link = gobot::Object::New<gobot::Link3D>();
        link->SetName("base_link");
        auto* col = gobot::Object::New<gobot::CollisionShape3D>();
        auto box = gobot::MakeRef<gobot::BoxShape3D>();
        box->SetSize(gobot::Vector3(0.2, 0.2, 0.2));
        col->SetShape(box);
        link->AddChild(col);
        robot->AddChild(link);
        root->AddChild(robot);
        f.editor->SetSelected(robot);
        auto* py = dynamic_cast<gobot::PythonPanel*>(f.editor->FindEditorPanelNodeById("###python"));
        ASSERT_NE(py, nullptr);
        py->SetEditorTextForTesting("# maximize live buffer\nx = 42\n");
        const std::string draft_before = py->GetEditorTextForTesting();

        const auto epoch_before = f.editor->GetEngineContext()->GetSceneEpoch();
        ASSERT_TRUE(f.editor->PlayScene()) << f.editor->GetScenePlaySessionLastError();
        f.editor->AdvancePlayPhysics(0.02);
        const auto* world_before = f.simulation.GetWorld().Get();
        ASSERT_NE(world_before, nullptr);
        const gobot::Node* selected_before = f.editor->GetSelected();

        // Trigger Shift+Space to maximize the focused 3D Viewport.
        ImGui::GetIO().AddKeyEvent(ImGuiMod_Shift, true);
        ImGui::GetIO().AddKeyEvent(ImGuiKey_Space, true);
        f.StepFrames(2);
        ImGui::GetIO().AddKeyEvent(ImGuiKey_Space, false);
        ImGui::GetIO().AddKeyEvent(ImGuiMod_Shift, false);
        f.StepFrames(3);

        EXPECT_TRUE(f.editor->IsPanelMaximized());
        EXPECT_EQ(f.editor->GetMaximizedPanelId(), "###scene_view3d");
        const ImVec2 vp_max = f.WindowSizeFor("###scene_view3d");
        EXPECT_GT(vp_max.x, 1550.0f);
        EXPECT_GT(vp_max.y, 880.0f);
        // Logical panel open flags are NOT mutated by transient maximize!
        EXPECT_TRUE(f.editor->IsEditorPanelOpen("###inspector"));
        EXPECT_TRUE(f.editor->IsEditorPanelOpen("###asset_browser"));
        EXPECT_TRUE(f.editor->IsEditorPanelOpen("###scene_editor"));
        // Play session, scene epoch, physics world, selection, and Python draft remain untouched!
        EXPECT_TRUE(f.editor->IsScenePlaySessionRunning());
        EXPECT_EQ(f.editor->GetEngineContext()->GetSceneEpoch(), epoch_before);
        EXPECT_EQ(f.simulation.GetWorld().Get(), world_before);
        EXPECT_EQ(f.editor->GetSelected(), selected_before);
        EXPECT_EQ(py->GetEditorTextForTesting(), draft_before);

        // Persisting while maximized MUST save the pre-maximize multi-panel layout (never single-panel!).
        ASSERT_TRUE(f.editor->FlushWorkspacePersistenceNow(
                gobot::EditorWorkspaceSaveReason::ExplicitUserSave));
        const auto* saved_rec = f.editor->GetWorkspaceManager()->FindWorkspace("default");
        ASSERT_NE(saved_rec, nullptr);
        ASSERT_FALSE(saved_rec->ini_filename.empty());
        const std::string saved_ini = ReadText(cfg.Path() / "layouts" / saved_rec->ini_filename);
        EXPECT_NE(saved_ini.find("[Window][inspector]"), std::string::npos);
        EXPECT_NE(saved_ini.find("[Window][asset_browser]"), std::string::npos);

        // Press Shift+Space again to restore exact pre-maximize dock layout & tabs!
        ImGui::GetIO().AddKeyEvent(ImGuiMod_Shift, true);
        ImGui::GetIO().AddKeyEvent(ImGuiKey_Space, true);
        f.StepFrames(2);
        ImGui::GetIO().AddKeyEvent(ImGuiKey_Space, false);
        ImGui::GetIO().AddKeyEvent(ImGuiMod_Shift, false);
        f.StepFrames(3);

        EXPECT_FALSE(f.editor->IsPanelMaximized());
        const ImVec2 vp_restored = f.WindowSizeFor("###scene_view3d");
        const ImVec2 right_restored = f.WindowSizeFor("###inspector");
        const ImVec2 bottom_restored = f.WindowSizeFor("###asset_browser");
        EXPECT_NEAR(vp_restored.x, vp_before.x, 4.0f);
        EXPECT_NEAR(vp_restored.y, vp_before.y, 4.0f);
        EXPECT_NEAR(right_restored.x, right_before.x, 4.0f);
        EXPECT_NEAR(bottom_restored.y, bottom_before.y, 4.0f);
        ASSERT_NE(f.DockFor("###scene_editor"), nullptr);
        ASSERT_NE(f.DockFor("###inspector"), nullptr);
        ASSERT_NE(f.DockFor("###asset_browser"), nullptr);
        EXPECT_EQ(f.DockFor("###scene_editor")->SelectedTabId,
                  gobot::detail::ComputeEditorPanelTabId("###scene_editor"));
        EXPECT_EQ(f.DockFor("###inspector")->SelectedTabId,
                  gobot::detail::ComputeEditorPanelTabId("###physics"));
        EXPECT_EQ(f.DockFor("###asset_browser")->SelectedTabId,
                  gobot::detail::ComputeEditorPanelTabId("###console"));

        // Maximizing a non-central panel (Inspector), then switching workspace auto-exits maximize.
        ASSERT_TRUE(f.editor->ToggleMaximizePanel("###inspector"));
        f.StepFrames(3);
        EXPECT_TRUE(f.editor->IsPanelMaximized());
        EXPECT_EQ(f.editor->GetMaximizedPanelId(), "###inspector");
        EXPECT_GT(f.WindowSizeFor("###inspector").x, 1550.0f);

        ASSERT_TRUE(f.editor->SwitchWorkspace("simulation"));
        f.StepFrames(4);
        EXPECT_FALSE(f.editor->IsPanelMaximized());
        EXPECT_EQ(f.editor->GetActiveWorkspaceId(), "simulation");
        EXPECT_TRUE(f.editor->IsEditorPanelOpen("###physics"));
        EXPECT_GT(f.WindowSizeFor("###scene_view3d").x, 400.0f);

        f.editor->StopScene();
    }
}

TEST(TestEditorS247cResponsiveAndTransient,
     CtrlGraveBottomDrawerCollapseExpandsViewportAndRestoresWithoutPersistingCollapsed) {
    ScopedTempDir cfg("gobot_s247c_bottom_drawer");
    ImVec2 saved_bottom_size(0.0f, 0.0f);
    {
        S247cEditorFixture f(cfg.Path(), ImVec2(1600.0f, 1000.0f));
        f.StepFrames(4);
        ASSERT_FALSE(f.editor->IsBottomDrawerCollapsed());

        // Select Console tab inside bottom drawer so we verify active tab survives collapse/restore.
        ASSERT_NE(f.DockFor("###asset_browser"), nullptr);
        gobot::detail::SetDockNodeSelectedTab(f.DockFor("###asset_browser")->ID, "###console");
        f.StepFrames(3);

        const ImVec2 vp_before = f.WindowSizeFor("###scene_view3d");
        saved_bottom_size = f.WindowSizeFor("###asset_browser");
        ASSERT_GT(saved_bottom_size.y, 150.0f);

        // Press Ctrl+` to collapse the bottom drawer.
        ImGui::GetIO().AddKeyEvent(ImGuiMod_Ctrl, true);
        ImGui::GetIO().AddKeyEvent(ImGuiKey_GraveAccent, true);
        f.StepFrames(2);
        ImGui::GetIO().AddKeyEvent(ImGuiKey_GraveAccent, false);
        ImGui::GetIO().AddKeyEvent(ImGuiMod_Ctrl, false);
        f.StepFrames(3);

        EXPECT_TRUE(f.editor->IsBottomDrawerCollapsed());
        // Logical open flags remain true so workspace persistence never closes bottom panels!
        EXPECT_TRUE(f.editor->IsEditorPanelOpen("###asset_browser"));
        EXPECT_TRUE(f.editor->IsEditorPanelOpen("###console"));
        // 3D Viewport reclaims the bottom drawer's vertical height!
        const ImVec2 vp_collapsed = f.WindowSizeFor("###scene_view3d");
        EXPECT_GT(vp_collapsed.y, vp_before.y + saved_bottom_size.y - 24.0f);

        // Press Ctrl+` again to restore the bottom drawer at exact previous height & active tab.
        ImGui::GetIO().AddKeyEvent(ImGuiMod_Ctrl, true);
        ImGui::GetIO().AddKeyEvent(ImGuiKey_GraveAccent, true);
        f.StepFrames(2);
        ImGui::GetIO().AddKeyEvent(ImGuiKey_GraveAccent, false);
        ImGui::GetIO().AddKeyEvent(ImGuiMod_Ctrl, false);
        f.StepFrames(3);

        EXPECT_FALSE(f.editor->IsBottomDrawerCollapsed());
        const ImVec2 vp_restored = f.WindowSizeFor("###scene_view3d");
        const ImVec2 bottom_restored = f.WindowSizeFor("###asset_browser");
        EXPECT_NEAR(vp_restored.y, vp_before.y, 4.0f);
        EXPECT_NEAR(bottom_restored.y, saved_bottom_size.y, 4.0f);
        ASSERT_NE(f.DockFor("###asset_browser"), nullptr);
        EXPECT_EQ(f.DockFor("###asset_browser")->SelectedTabId,
                  gobot::detail::ComputeEditorPanelTabId("###console"));

        // Collapse again and explicitly focus Asset Browser -> auto-expands bottom drawer!
        ASSERT_TRUE(f.editor->SetBottomDrawerCollapsed(true));
        f.StepFrames(3);
        EXPECT_TRUE(f.editor->IsBottomDrawerCollapsed());
        f.editor->FocusAssetBrowserPanel();
        f.StepFrames(3);
        EXPECT_FALSE(f.editor->IsBottomDrawerCollapsed());

        // Collapse again and shut down Editor -> restarting MUST restore expanded bottom drawer!
        ASSERT_TRUE(f.editor->SetBottomDrawerCollapsed(true));
        f.StepFrames(3);
        EXPECT_TRUE(f.editor->IsBottomDrawerCollapsed());
        f.Shutdown();
    }

    // Reopen fresh Editor against same config_dir -> bottom drawer is NOT collapsed!
    {
        S247cEditorFixture f2(cfg.Path(), ImVec2(1600.0f, 1000.0f));
        f2.StepFrames(4);
        EXPECT_FALSE(f2.editor->IsBottomDrawerCollapsed());
        EXPECT_TRUE(f2.editor->IsEditorPanelOpen("###asset_browser"));
        EXPECT_TRUE(f2.editor->IsEditorPanelOpen("###console"));
        EXPECT_NEAR(f2.WindowSizeFor("###asset_browser").y, saved_bottom_size.y, 8.0f);
    }
}

TEST(TestEditorS247cResponsiveAndTransient, DedicatedStatusBarReservesDockHeightWithZeroOverlap) {
    S247cEditorFixture f({}, ImVec2(1600.0f, 1000.0f));
    for (const ImVec2 sz : {ImVec2(1600.0f, 1000.0f), ImVec2(900.0f, 700.0f), ImVec2(620.0f, 640.0f)}) {
        ImGui::GetIO().DisplaySize = sz;
        f.StepFrames(3);
        const auto m = f.editor->GetLastStatusBarMetrics();
        EXPECT_TRUE(m.visible);
        EXPECT_GE(m.height, 24.0f);
        EXPECT_NEAR(m.width, sz.x, 1.0f);
        EXPECT_LE(m.left_end_x, m.right_start_x + 1.0f)
                << "Status bar overlapped at " << sz.x << "x" << sz.y;

        // DockSpace root stays strictly above the bottom status bar.
        ImGuiDockNode* root = ImGui::DockBuilderGetNode(gobot::ComputeEditorDockspaceId());
        ASSERT_NE(root, nullptr);
        EXPECT_LE(root->Pos.y + root->Size.y, sz.y - m.height + 2.0f);
    }
}

TEST(TestEditorS247cResponsiveAndTransient,
     CrossResolutionAndDpiChangesRescaleProportionallyAndEnforceViewportFloor) {
    ScopedTempDir cfg("gobot_s247c_dpi_rescale");

    // 1. Live window shrink 2560x1440 -> 1280x720 rescales proportionally & preserves >=42% viewport floor!
    {
        S247cEditorFixture f(cfg.Path(), ImVec2(2560.0f, 1440.0f));
        f.StepFrames(4);
        ASSERT_GT(f.WindowSizeFor("###scene_view3d").x, 1100.0f);

        // Persist the 2560x1440 layout to disk for the cross-restart check below.
        ASSERT_TRUE(f.editor->SetEditorPanelOpen("###python", true));
        f.StepFrames(2);
        ASSERT_TRUE(f.editor->FlushWorkspacePersistenceNow(
                gobot::EditorWorkspaceSaveReason::ExplicitUserSave));

        // Live shrink from 2560x1440 -> 1280x720.
        ImGui::GetIO().DisplaySize = ImVec2(1280.0f, 720.0f);
        f.StepFrames(4);
        const auto r_shrink = f.editor->GetLastDockRescaleReport();
        EXPECT_TRUE(r_shrink.rescaled);
        const ImVec2 vp_1280 = f.WindowSizeFor("###scene_view3d");
        EXPECT_GE(vp_1280.x, 1280.0f * 0.41f)
                << "Viewport width crushed after 2560->1280 shrink: " << vp_1280.x;
        const float dock_h_720 = 720.0f - ImGui::GetFrameHeight() - f.editor->GetLastStatusBarMetrics().height;
        EXPECT_GE(vp_1280.y, dock_h_720 * 0.45f)
                << "Viewport height crushed after 1440->720 shrink: " << vp_1280.y;

        // Small jitter (<15% delta, 1280 -> 1220) does NOT fight user layout with unnecessary rescaling.
        const std::size_t prev_scaled = r_shrink.scaled_node_count;
        ImGui::GetIO().DisplaySize = ImVec2(1220.0f, 700.0f);
        f.StepFrames(3);
        EXPECT_EQ(f.editor->GetLastDockRescaleReport().scaled_node_count, prev_scaled);

        // DPI scale jump (1.0x -> 2.0x on 2560x1440) triggers rescale cleanly.
        ImGui::GetIO().DisplaySize = ImVec2(2560.0f, 1440.0f);
        f.editor->SetUIScaleOverrideForTesting(2.0f);
        f.StepFrames(4);
        EXPECT_TRUE(f.editor->GetLastDockRescaleReport().rescaled);
        EXPECT_GE(f.WindowSizeFor("###scene_view3d").x, 2560.0f * 0.40f);
        f.editor->SetUIScaleOverrideForTesting(0.0f);
    }

    // 2. Cold restart loading persisted 2560x1440 layout directly onto a 1280x720 display!
    {
        S247cEditorFixture f_small(cfg.Path(), ImVec2(1280.0f, 720.0f));
        f_small.StepFrames(4);
        EXPECT_TRUE(f_small.editor->GetLastDockRescaleReport().rescaled);
        const ImVec2 vp_reopen = f_small.WindowSizeFor("###scene_view3d");
        EXPECT_GE(vp_reopen.x, 1280.0f * 0.41f);
        const float dock_h = 720.0f - ImGui::GetFrameHeight() - f_small.editor->GetLastStatusBarMetrics().height;
        EXPECT_GE(vp_reopen.y, dock_h * 0.45f);
    }
}

TEST(TestEditorS247cResponsiveAndTransient,
     ResponsiveAssetBrowserAdaptsAcrossThreeTwoAndSinglePaneTiers) {
    S247cEditorFixture f({}, ImVec2(1600.0f, 1000.0f));
    f.StepFrames(4);
    auto* browser = f.editor->GetAssetBrowserPanel();
    ASSERT_NE(browser, nullptr);

    // Wide tier (>=1000dp): Default bottom drawer (~75% of 1600 = 1200px) -> 3-pane (Left + Grid + Details).
    EXPECT_EQ(browser->GetLastResponsiveTier(), gobot::AssetBrowserResponsiveTier::Wide);
    EXPECT_TRUE(browser->IsEffectiveLeftPaneVisible());
    EXPECT_TRUE(browser->IsEffectiveDetailsDrawerVisible());

    // Medium tier (650..1000dp): shrink window to 1120x800 (~820px bottom drawer) -> 2-pane (Left + Grid, Details collapsed).
    ImGui::GetIO().DisplaySize = ImVec2(1120.0f, 800.0f);
    f.StepFrames(4);
    EXPECT_EQ(browser->GetLastResponsiveTier(), gobot::AssetBrowserResponsiveTier::Medium);
    EXPECT_TRUE(browser->IsEffectiveLeftPaneVisible());
    EXPECT_FALSE(browser->IsEffectiveDetailsDrawerVisible());

    // Compact tier (<650dp): shrink window to 760x700 (~540px bottom drawer) -> Grid-first single pane!
    ImGui::GetIO().DisplaySize = ImVec2(760.0f, 700.0f);
    f.StepFrames(4);
    EXPECT_EQ(browser->GetLastResponsiveTier(), gobot::AssetBrowserResponsiveTier::Compact);
    EXPECT_FALSE(browser->IsEffectiveLeftPaneVisible());
    EXPECT_FALSE(browser->IsEffectiveDetailsDrawerVisible());

    // Restoring to wide 1600x1000 automatically restores Wide 3-pane without losing user Wide preference!
    ImGui::GetIO().DisplaySize = ImVec2(1600.0f, 1000.0f);
    f.StepFrames(4);
    EXPECT_EQ(browser->GetLastResponsiveTier(), gobot::AssetBrowserResponsiveTier::Wide);
    EXPECT_TRUE(browser->IsEffectiveLeftPaneVisible());
    EXPECT_TRUE(browser->IsEffectiveDetailsDrawerVisible());
}

TEST(TestEditorS247cResponsiveAndTransient,
     NarrowScriptingViewportToolbarWrapsClearOfViewCube) {
    S247cEditorFixture f({}, ImVec2(1600.0f, 1000.0f));
    f.editor->ApplyWorkspacePreset(gobot::EditorWorkspacePreset::Scripting);
    f.StepFrames(4);

    ::ImGuiWindow* vp_win = ImGui::FindWindowByName("###scene_view3d");
    ASSERT_NE(vp_win, nullptr);
    ASSERT_GT(vp_win->Size.x, 300.0f);

    // Inspect SceneView3DPanel toolbar sizing inside the Scripting viewport context.
    auto* scene_view = dynamic_cast<gobot::SceneView3DPanel*>(
            f.editor->FindEditorPanelNodeById("###scene_view3d"));
    ASSERT_NE(scene_view, nullptr);

    // Start a temporary frame query inside vp_win bounds to check GetToolBarSize stays clear of ViewCube (136px).
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(vp_win->Pos);
    ImGui::SetNextWindowSize(vp_win->Size);
    if (ImGui::Begin("###probe_scripting_vp")) {
        const ImVec2 origin(ImGui::GetWindowPos().x + 8.0f, ImGui::GetWindowPos().y + 8.0f);
        const ImVec2 tb_size = scene_view->GetToolBarSize(origin);
        const float view_cube_left = ImGui::GetWindowPos().x + ImGui::GetWindowWidth() - 128.0f;
        EXPECT_LE(origin.x + tb_size.x, view_cube_left + 1.0f)
                << "Viewport toolbar overlapped top-right ViewCube in Scripting preset!";
        EXPECT_GT(tb_size.y, 36.0f)
                << "Expected narrow Scripting toolbar to wrap onto >=2 rows clear of ViewCube.";
    }
    ImGui::End();
    ImGui::EndFrame();
}

TEST(TestEditorS247cResponsiveAndTransient,
     BottomDrawerCollapseFollowsLiveDockTreeAcrossRedockedAndCustomLayouts) {
    // 1) User redocks Asset Browser to Left column and Inspector into Bottom drawer:
    //    collapsing bottom drawer must KEEP Asset Browser visible on Left and COLLAPSE Inspector
    //    inside the bottom drawer, then restore Inspector cleanly back to bottom!
    {
        S247cEditorFixture f({}, ImVec2(1600.0f, 1000.0f));
        f.StepFrames(4);

        ImGuiDockNode* left_node = f.DockFor("###scene_editor");
        ImGuiDockNode* bottom_node = f.DockFor("###console");
        ASSERT_NE(left_node, nullptr);
        ASSERT_NE(bottom_node, nullptr);
        const ImGuiID left_node_id = left_node->ID;
        const ImGuiID bottom_node_id = bottom_node->ID;

        // Move Asset Browser -> Left column, and Inspector -> Bottom drawer.
        ImGui::DockBuilderDockWindow("###asset_browser", left_node_id);
        ImGui::DockBuilderDockWindow("###inspector", bottom_node_id);
        f.StepFrames(4);

        ASSERT_EQ(f.DockFor("###asset_browser")->ID, left_node_id);
        ASSERT_EQ(f.DockFor("###inspector")->ID, bottom_node_id);

        const float vp_height_before = f.WindowSizeFor("###scene_view3d").y;
        const float bottom_height_before = f.WindowSizeFor("###console").y;
        ASSERT_GT(bottom_height_before, 120.0f);

        ASSERT_TRUE(f.editor->SetBottomDrawerCollapsed(true));
        f.StepFrames(3);
        ASSERT_TRUE(f.editor->IsBottomDrawerCollapsed());

        // Asset Browser (redocked to Left) MUST remain rendered (not render-suppressed)!
        auto* asset_win = gobot::Object::PointerCastTo<gobot::ImGuiWindow>(
                f.editor->FindEditorPanelNodeById("###asset_browser"));
        auto* inspector_win = gobot::Object::PointerCastTo<gobot::ImGuiWindow>(
                f.editor->FindEditorPanelNodeById("###inspector"));
        auto* console_win = gobot::Object::PointerCastTo<gobot::ImGuiWindow>(
                f.editor->FindEditorPanelNodeById("###console"));
        ASSERT_NE(asset_win, nullptr);
        ASSERT_NE(inspector_win, nullptr);
        ASSERT_NE(console_win, nullptr);
        EXPECT_FALSE(asset_win->IsRenderSuppressed());
        EXPECT_TRUE(inspector_win->IsRenderSuppressed());
        EXPECT_TRUE(console_win->IsRenderSuppressed());

        // Because Inspector was ALSO collapsed with the bottom drawer, viewport reclaims full height!
        EXPECT_GT(f.WindowSizeFor("###scene_view3d").y,
                  vp_height_before + bottom_height_before - 24.0f);

        // Explicitly re-opening/focusing redocked Inspector auto-expands the bottom drawer!
        ASSERT_TRUE(f.editor->SetEditorPanelOpen("###inspector", true));
        f.StepFrames(3);
        EXPECT_FALSE(f.editor->IsBottomDrawerCollapsed());
        EXPECT_FALSE(inspector_win->IsRenderSuppressed());
        EXPECT_FALSE(console_win->IsRenderSuppressed());
        ASSERT_NE(f.DockFor("###inspector"), nullptr);
        EXPECT_EQ(f.DockFor("###inspector")->ID, bottom_node_id);
        ASSERT_NE(f.DockFor("###asset_browser"), nullptr);
        EXPECT_EQ(f.DockFor("###asset_browser")->ID, left_node_id);
    }

    // 2) Custom horizontal-only layout (Left | Viewport | Right, no bottom split beneath Viewport):
    //    collapsing bottom drawer must be a clean no-op and hide ZERO side panels!
    {
        S247cEditorFixture f({}, ImVec2(1600.0f, 1000.0f));
        f.StepFrames(3);

        const ImGuiID dockspace_id = gobot::ComputeEditorDockspaceId();
        ImGuiID main = gobot::detail::CreateFreshDockspaceRoot(dockspace_id, ImVec2(1600.0f, 940.0f));
        ImGuiID left = ImGui::DockBuilderSplitNode(main, ImGuiDir_Left, 0.22f, nullptr, &main);
        ImGuiID right = ImGui::DockBuilderSplitNode(main, ImGuiDir_Right, 0.25f, nullptr, &main);
        ImGui::DockBuilderDockWindow("###scene_view3d", main);
        ImGui::DockBuilderDockWindow("###scene_editor", left);
        ImGui::DockBuilderDockWindow("###asset_browser", left);
        ImGui::DockBuilderDockWindow("###console", right);
        ImGui::DockBuilderDockWindow("###inspector", right);
        ImGui::DockBuilderFinish(dockspace_id);
        f.StepFrames(4);

        ASSERT_TRUE(f.editor->SetBottomDrawerCollapsed(true));
        f.StepFrames(3);
        EXPECT_FALSE(f.editor->IsBottomDrawerCollapsed());
        for (const char* pid : {"###scene_editor", "###asset_browser", "###console", "###inspector"}) {
            auto* w = gobot::Object::PointerCastTo<gobot::ImGuiWindow>(
                    f.editor->FindEditorPanelNodeById(pid));
            ASSERT_NE(w, nullptr);
            EXPECT_FALSE(w->IsRenderSuppressed()) << "Panel should not be collapsed: " << pid;
        }
    }

    // 3) Custom full-width bottom layout (Root splits Y into [Left|Viewport|Right] over [Physics]):
    //    collapsing bottom drawer must detect and collapse Physics and reclaim full bottom height!
    {
        S247cEditorFixture f({}, ImVec2(1600.0f, 1000.0f));
        f.StepFrames(3);
        ASSERT_TRUE(f.editor->SetEditorPanelOpen("###physics", true));
        ASSERT_TRUE(f.editor->SetEditorPanelOpen("###asset_browser", false));
        ASSERT_TRUE(f.editor->SetEditorPanelOpen("###console", false));
        ASSERT_TRUE(f.editor->SetEditorPanelOpen("###scene_bundle", false));

        const ImGuiID dockspace_id = gobot::ComputeEditorDockspaceId();
        ImGuiID main = gobot::detail::CreateFreshDockspaceRoot(dockspace_id, ImVec2(1600.0f, 940.0f));
        ImGuiID bottom = ImGui::DockBuilderSplitNode(main, ImGuiDir_Down, 0.28f, nullptr, &main);
        ImGuiID left = ImGui::DockBuilderSplitNode(main, ImGuiDir_Left, 0.20f, nullptr, &main);
        ImGuiID right = ImGui::DockBuilderSplitNode(main, ImGuiDir_Right, 0.25f, nullptr, &main);
        ImGui::DockBuilderDockWindow("###scene_view3d", main);
        ImGui::DockBuilderDockWindow("###scene_editor", left);
        ImGui::DockBuilderDockWindow("###inspector", right);
        ImGui::DockBuilderDockWindow("###physics", bottom);
        ImGui::DockBuilderFinish(dockspace_id);
        f.StepFrames(4);

        const float vp_before = f.WindowSizeFor("###scene_view3d").y;
        const float phys_h = f.WindowSizeFor("###physics").y;
        ASSERT_GT(phys_h, 150.0f);

        ASSERT_TRUE(f.editor->SetBottomDrawerCollapsed(true));
        f.StepFrames(3);
        EXPECT_TRUE(f.editor->IsBottomDrawerCollapsed());
        auto* phys_win = gobot::Object::PointerCastTo<gobot::ImGuiWindow>(
                f.editor->FindEditorPanelNodeById("###physics"));
        ASSERT_NE(phys_win, nullptr);
        EXPECT_TRUE(phys_win->IsRenderSuppressed());
        EXPECT_GT(f.WindowSizeFor("###scene_view3d").y, vp_before + phys_h - 24.0f);

        ASSERT_TRUE(f.editor->SetBottomDrawerCollapsed(false));
        f.StepFrames(3);
        EXPECT_FALSE(f.editor->IsBottomDrawerCollapsed());
        EXPECT_FALSE(phys_win->IsRenderSuppressed());
        EXPECT_NEAR(f.WindowSizeFor("###scene_view3d").y, vp_before, 4.0f);
    }
}

} // namespace
