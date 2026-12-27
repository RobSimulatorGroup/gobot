#include "gobot/editor/imgui/default_dock_layout.hpp"

#include <gtest/gtest.h>

#include <array>
#include <set>
#include <string>

namespace {

class EditorDockLayoutTest : public testing::Test {
protected:
    void SetUp() override {
        context_ = ImGui::CreateContext();
        ImGui::GetIO().IniFilename = nullptr;
        ImGui::GetIO().ConfigFlags |= ImGuiConfigFlags_DockingEnable;
    }

    void TearDown() override { ImGui::DestroyContext(context_); }

    ImGuiDockNode* Dock(const char* name) {
        const auto* settings = ImGui::FindWindowSettingsByID(ImHashStr(name));
        return settings ? ImGui::DockBuilderGetNode(settings->DockId) : nullptr;
    }

    ImGuiContext* context_ = nullptr;
    const ImGuiID dockspace_ = ImHashStr("DefaultLayoutTest");
};

TEST_F(EditorDockLayoutTest, PanelRegistryCoversAllElevenPanelsWithNonClosableViewport) {
    const auto& registry = gobot::GetEditorPanelRegistry();
    ASSERT_EQ(registry.size(), 11u);

    std::set<std::string> ids;
    std::set<std::string> slugs;
    for (const auto& entry : registry) {
        ASSERT_NE(entry.id, nullptr);
        ASSERT_NE(entry.slug, nullptr);
        ASSERT_NE(entry.display_name, nullptr);
        EXPECT_TRUE(ids.insert(entry.id).second) << "Duplicate panel id: " << entry.id;
        EXPECT_TRUE(slugs.insert(entry.slug).second) << "Duplicate panel slug: " << entry.slug;
        EXPECT_EQ(gobot::FindEditorPanelDescriptor(entry.id), &entry);
        EXPECT_EQ(gobot::FindEditorPanelDescriptor(entry.slug), &entry);
        EXPECT_TRUE(gobot::IsRegisteredEditorPanelWindowName(entry.id));
        EXPECT_TRUE(gobot::IsRegisteredEditorPanelWindowName(entry.slug));
        EXPECT_TRUE(gobot::IsRegisteredEditorPanelWindowName(std::string("Icon Title") + entry.id));

        if (std::string_view(entry.id) == "###scene_view3d") {
            EXPECT_FALSE(entry.closable);
        } else {
            EXPECT_TRUE(entry.closable) << "Expected panel to be closable: " << entry.id;
        }
    }

    EXPECT_FALSE(gobot::IsRegisteredEditorPanelWindowName("gobot_dockspace_v2"));
    EXPECT_FALSE(gobot::IsRegisteredEditorPanelWindowName("Import Robot##filebrowser_12345"));
    EXPECT_FALSE(gobot::IsRegisteredEditorPanelWindowName("SceneBundleHeadlessHost"));

    // Every built-in preset must define an explicit state entry for all 11 registered panels.
    for (const auto& spec : gobot::GetAllEditorWorkspaceLayoutSpecs()) {
        EXPECT_EQ(gobot::FindEditorWorkspacePresetById(spec.id), spec.preset);
        const auto& states = gobot::GetEditorWorkspacePresetPanelStates(spec.preset);
        std::set<std::string> covered;
        for (const auto& st : states) {
            EXPECT_TRUE(covered.insert(st.id).second) << "Duplicate state in preset " << spec.id;
            if (std::string_view(st.id) == "###scene_view3d") {
                EXPECT_TRUE(st.default_open);
            }
        }
        EXPECT_EQ(covered, ids) << "Preset " << spec.id << " missing panel states";
    }
}

TEST_F(EditorDockLayoutTest, DefaultLShapedTopologyAndActiveTabs) {
    gobot::BuildDefaultEditorDockLayout(dockspace_, ImVec2(1600.0f, 872.0f), 1.0f);

    auto* viewport = Dock("###scene_view3d");
    auto* scene_editor = Dock("###scene_editor");
    auto* resources = Dock("###resources");
    auto* inspector = Dock("###inspector");
    auto* physics = Dock("###physics");
    auto* tactile = Dock("###tactile");
    auto* motion_planning = Dock("###motion_planning");
    auto* asset_browser = Dock("###asset_browser");
    auto* console = Dock("###console");
    auto* scene_bundle = Dock("###scene_bundle");
    auto* python = Dock("###python");

    ASSERT_NE(viewport, nullptr);
    ASSERT_NE(scene_editor, nullptr);
    ASSERT_NE(resources, nullptr);
    ASSERT_NE(inspector, nullptr);
    ASSERT_NE(physics, nullptr);
    ASSERT_NE(tactile, nullptr);
    ASSERT_NE(motion_planning, nullptr);
    ASSERT_NE(asset_browser, nullptr);
    ASSERT_NE(console, nullptr);
    ASSERT_NE(scene_bundle, nullptr);
    ASSERT_NE(python, nullptr);

    // Left column: SceneTree + Resources tabbed together (SceneTree selected).
    EXPECT_EQ(scene_editor, resources);
    EXPECT_EQ(scene_editor->SelectedTabId, gobot::detail::ComputeEditorPanelTabId("###scene_editor"));
    EXPECT_EQ(ImGui::FindWindowSettingsByID(ImHashStr("###scene_editor"))->DockOrder, 0);
    EXPECT_EQ(ImGui::FindWindowSettingsByID(ImHashStr("###resources"))->DockOrder, 1);

    // Right column (L-shape full height): Inspector + Physics (and pre-docked secondary panels), Inspector selected.
    EXPECT_EQ(inspector, physics);
    EXPECT_EQ(inspector, tactile);
    EXPECT_EQ(inspector, motion_planning);
    EXPECT_EQ(inspector->SelectedTabId, gobot::detail::ComputeEditorPanelTabId("###inspector"));
    EXPECT_EQ(ImGui::FindWindowSettingsByID(ImHashStr("###inspector"))->DockOrder, 0);
    EXPECT_EQ(ImGui::FindWindowSettingsByID(ImHashStr("###physics"))->DockOrder, 1);
    EXPECT_GT(inspector->Pos.x, viewport->Pos.x);
    EXPECT_NEAR(inspector->Size.y, 872.0f, 4.0f);

    // Bottom wide drawer spans Left + Center (~75% width); Asset Browser selected at tab 0.
    EXPECT_EQ(asset_browser, console);
    EXPECT_EQ(asset_browser, scene_bundle);
    EXPECT_EQ(asset_browser, python);
    EXPECT_EQ(asset_browser->SelectedTabId, gobot::detail::ComputeEditorPanelTabId("###asset_browser"));
    EXPECT_EQ(ImGui::FindWindowSettingsByID(ImHashStr("###asset_browser"))->DockOrder, 0);
    EXPECT_EQ(ImGui::FindWindowSettingsByID(ImHashStr("###console"))->DockOrder, 1);
    EXPECT_EQ(ImGui::FindWindowSettingsByID(ImHashStr("###scene_bundle"))->DockOrder, 2);
    EXPECT_EQ(ImGui::FindWindowSettingsByID(ImHashStr("###python"))->DockOrder, 3);
    EXPECT_FLOAT_EQ(asset_browser->Pos.x, scene_editor->Pos.x);
    EXPECT_GT(asset_browser->Pos.y, viewport->Pos.y);
    EXPECT_GT(asset_browser->Size.x, viewport->Size.x + 200.0f);
    EXPECT_NEAR(asset_browser->Size.x, 1200.0f, 12.0f);

    // Proportions at 1600x872: Left ~304, Viewport ~896x636, Right ~400x872, Bottom ~1200x235.
    EXPECT_GE(scene_editor->Size.x, 290.0f);
    EXPECT_GE(inspector->Size.x, 380.0f);
    EXPECT_GE(viewport->Size.x, 1600.0f * 0.50f);
    EXPECT_GE(viewport->Size.y, 872.0f * 0.65f);
    EXPECT_GE(asset_browser->Size.y, 200.0f);
}

TEST_F(EditorDockLayoutTest, ResetRestoresDefaultTopologyAndSelectedTabs) {
    gobot::BuildDefaultEditorDockLayout(dockspace_, ImVec2(1600.0f, 900.0f));
    ImGui::DockBuilderDockWindow("###inspector", Dock("###scene_view3d")->ID);
    ImGui::DockBuilderDockWindow("###asset_browser", Dock("###scene_editor")->ID);
    EXPECT_NE(Dock("###inspector"), Dock("###physics"));
    EXPECT_NE(Dock("###asset_browser"), Dock("###console"));

    gobot::BuildDefaultEditorDockLayout(dockspace_, ImVec2(1600.0f, 900.0f));
    ASSERT_NE(Dock("###inspector"), nullptr);
    ASSERT_NE(Dock("###asset_browser"), nullptr);
    EXPECT_EQ(Dock("###inspector"), Dock("###physics"));
    EXPECT_EQ(Dock("###asset_browser"), Dock("###console"));
    EXPECT_EQ(Dock("###inspector")->SelectedTabId, gobot::detail::ComputeEditorPanelTabId("###inspector"));
    EXPECT_EQ(Dock("###asset_browser")->SelectedTabId, gobot::detail::ComputeEditorPanelTabId("###asset_browser"));
    EXPECT_EQ(Dock("###scene_editor")->SelectedTabId, gobot::detail::ComputeEditorPanelTabId("###scene_editor"));
}

TEST_F(EditorDockLayoutTest, AllFivePresetsMatchTopologyAndPerWorkspaceViewportFloorsAcrossResolutions) {
    struct ResolutionCase {
        const char* label;
        ImVec2 size;
        float ui_scale;
    };
    const std::array<ResolutionCase, 5> cases = {{
            {"1280x720@1x", ImVec2(1280.0f, 694.0f), 1.0f},
            {"1600x900@1x", ImVec2(1600.0f, 872.0f), 1.0f},
            {"1920x1080@1x", ImVec2(1920.0f, 1052.0f), 1.0f},
            {"2560x1440@1x", ImVec2(2560.0f, 1412.0f), 1.0f},
            {"3840x2160@2x", ImVec2(3840.0f, 2104.0f), 2.0f},
    }};

    for (const auto& spec : gobot::GetAllEditorWorkspaceLayoutSpecs()) {
        for (const auto& res : cases) {
            SCOPED_TRACE(std::string(spec.id) + " @ " + res.label);
            gobot::BuildEditorWorkspaceDockLayout(dockspace_, res.size, spec.preset, res.ui_scale);

            // All 11 panels must be pre-docked into valid dock nodes (zero orphans).
            for (const auto& panel : gobot::GetEditorPanelRegistry()) {
                ASSERT_NE(Dock(panel.id), nullptr) << "Panel missing dock node: " << panel.id;
            }

            auto* viewport = Dock("###scene_view3d");
            ASSERT_NE(viewport, nullptr);
            // Honor per-workspace 3D viewport minimum floors (P2-1).
            EXPECT_GE(viewport->Size.x, res.size.x * spec.min_viewport_width_ratio - 4.0f);
            EXPECT_GE(viewport->Size.y, res.size.y * spec.min_viewport_height_ratio - 4.0f);

            if (spec.preset == gobot::EditorWorkspacePreset::AssetAuthoring) {
                EXPECT_EQ(Dock("###asset_browser"), Dock("###scene_bundle"));
                EXPECT_EQ(Dock("###asset_browser"), Dock("###console"));
                EXPECT_EQ(Dock("###asset_browser")->SelectedTabId,
                          gobot::detail::ComputeEditorPanelTabId("###asset_browser"));
                EXPECT_GT(Dock("###asset_browser")->Size.y, res.size.y * 0.32f);
            } else if (spec.preset == gobot::EditorWorkspacePreset::Simulation) {
                auto* physics = Dock("###physics");
                auto* tactile = Dock("###tactile");
                auto* inspector = Dock("###inspector");
                EXPECT_EQ(physics, tactile);
                EXPECT_NE(physics, inspector);
                EXPECT_FLOAT_EQ(physics->Pos.x, inspector->Pos.x);
                EXPECT_LT(physics->Pos.y, inspector->Pos.y);
                EXPECT_EQ(physics->SelectedTabId, gobot::detail::ComputeEditorPanelTabId("###physics"));
                EXPECT_EQ(inspector->SelectedTabId, gobot::detail::ComputeEditorPanelTabId("###inspector"));
                EXPECT_EQ(Dock("###console"), Dock("###python"));
                EXPECT_EQ(Dock("###console")->SelectedTabId, gobot::detail::ComputeEditorPanelTabId("###console"));
            } else if (spec.preset == gobot::EditorWorkspacePreset::MotionPlanning) {
                auto* planning = Dock("###motion_planning");
                auto* inspector = Dock("###inspector");
                auto* physics = Dock("###physics");
                EXPECT_NE(planning, inspector);
                EXPECT_EQ(inspector, physics);
                EXPECT_FLOAT_EQ(planning->Pos.x, inspector->Pos.x);
                EXPECT_LT(planning->Pos.y, inspector->Pos.y);
                EXPECT_GT(planning->Size.y, inspector->Size.y);
                EXPECT_EQ(planning->SelectedTabId,
                          gobot::detail::ComputeEditorPanelTabId("###motion_planning"));
                EXPECT_EQ(inspector->SelectedTabId, gobot::detail::ComputeEditorPanelTabId("###inspector"));
                EXPECT_EQ(Dock("###console")->SelectedTabId, gobot::detail::ComputeEditorPanelTabId("###console"));
            } else if (spec.preset == gobot::EditorWorkspacePreset::Scripting) {
                auto* resources = Dock("###resources");
                auto* scene_editor = Dock("###scene_editor");
                auto* python = Dock("###python");
                auto* console = Dock("###console");
                auto* inspector = Dock("###inspector");
                EXPECT_EQ(resources, scene_editor);
                EXPECT_EQ(resources->SelectedTabId, gobot::detail::ComputeEditorPanelTabId("###resources"));
                EXPECT_NEAR(resources->Size.y, res.size.y, 4.0f);
                EXPECT_GT(python->Pos.x, resources->Pos.x);
                EXPECT_LT(python->Pos.x, viewport->Pos.x);
                EXPECT_FLOAT_EQ(python->Pos.x, console->Pos.x);
                EXPECT_LT(python->Pos.y, console->Pos.y);
                EXPECT_FLOAT_EQ(viewport->Pos.x, inspector->Pos.x);
                EXPECT_LT(viewport->Pos.y, inspector->Pos.y);
                EXPECT_EQ(python->SelectedTabId, gobot::detail::ComputeEditorPanelTabId("###python"));
                EXPECT_EQ(console->SelectedTabId, gobot::detail::ComputeEditorPanelTabId("###console"));
                EXPECT_EQ(inspector->SelectedTabId, gobot::detail::ComputeEditorPanelTabId("###inspector"));
            }
        }
    }
}

TEST_F(EditorDockLayoutTest, UpgradeFromOlderLayoutAutoDocksAssetBrowserIntoBottomDock) {
    ImGui::DockBuilderRemoveNode(dockspace_);
    ImGui::DockBuilderAddNode(dockspace_);
    ImGui::DockBuilderSetNodeSize(dockspace_, ImVec2(1600, 900));
    ImGuiID main = dockspace_;
    ImGuiID bottom = ImGui::DockBuilderSplitNode(main, ImGuiDir_Down, 0.22f, nullptr, &main);
    ImGui::DockBuilderDockWindow("###scene_view3d", main);
    ImGui::DockBuilderDockWindow("###console", bottom);
    ImGui::DockBuilderDockWindow("###python", bottom);
    ImGui::DockBuilderDockWindow("###scene_bundle", bottom);
    ImGui::DockBuilderGetNode(bottom)->SelectedTabId = gobot::detail::ComputeEditorPanelTabId("###console");
    ImGui::DockBuilderFinish(dockspace_);

    ASSERT_EQ(Dock("###asset_browser"), nullptr);
    EXPECT_TRUE(gobot::EnsureEditorPanelDockedWithPeers(
            "###asset_browser", {"###console", "###scene_bundle", "###python"}, 3));
    ASSERT_NE(Dock("###asset_browser"), nullptr);
    EXPECT_EQ(Dock("###asset_browser"), Dock("###console"));
    EXPECT_EQ(ImGui::FindWindowSettingsByID(ImHashStr("###asset_browser"))->DockOrder, 3);
    EXPECT_EQ(Dock("###console")->SelectedTabId, gobot::detail::ComputeEditorPanelTabId("###console"));

    // Subsequent calls respect saved settings (will not override if the user moves Asset Browser elsewhere).
    ImGui::DockBuilderDockWindow("###asset_browser", Dock("###scene_view3d")->ID);
    EXPECT_FALSE(gobot::EnsureEditorPanelDockedWithPeers(
            "###asset_browser", {"###console", "###scene_bundle", "###python"}, 3));
    EXPECT_EQ(Dock("###asset_browser"), Dock("###scene_view3d"));
}

TEST_F(EditorDockLayoutTest, SanitizeRecoversMissingAndOrphanPanelsFromLegacyLayout) {
    // Reproduce real legacy ~/.gobot/imgui.ini failure mode:
    // - ###asset_browser and ###scene_bundle missing entirely
    // - ###inspector and ###scene_editor present as orphan floating windows (DockId == 0)
    ImGui::DockBuilderRemoveNode(dockspace_);
    ImGui::DockBuilderAddNode(dockspace_);
    ImGui::DockBuilderSetNodeSize(dockspace_, ImVec2(1600.0f, 900.0f));
    ImGuiID main = dockspace_;
    ImGuiID left = ImGui::DockBuilderSplitNode(main, ImGuiDir_Left, 0.20f, nullptr, &main);
    ImGuiID right = ImGui::DockBuilderSplitNode(main, ImGuiDir_Right, 0.28f, nullptr, &main);
    ImGuiID bottom = ImGui::DockBuilderSplitNode(main, ImGuiDir_Down, 0.25f, nullptr, &main);
    ImGui::DockBuilderDockWindow("###scene_view3d", main);
    ImGui::DockBuilderDockWindow("###resources", left);
    ImGui::DockBuilderDockWindow("###physics", right);
    ImGui::DockBuilderDockWindow("###console", bottom);
    ImGui::DockBuilderGetNode(bottom)->SelectedTabId = gobot::detail::ComputeEditorPanelTabId("###console");
    ImGui::DockBuilderFinish(dockspace_);

    // Create orphan floating settings (DockId == 0) for Inspector and SceneTree.
    ImGuiWindowSettings* orphan_inspector = ImGui::CreateNewWindowSettings("###inspector");
    orphan_inspector->DockId = 0;
    orphan_inspector->Pos = ImVec2ih(500, 200);
    orphan_inspector->Size = ImVec2ih(480, 640);
    ImGuiWindowSettings* orphan_scene_tree = ImGui::CreateNewWindowSettings("###scene_editor");
    orphan_scene_tree->DockId = 0;
    orphan_scene_tree->Pos = ImVec2ih(300, 120);
    orphan_scene_tree->Size = ImVec2ih(420, 600);

    ASSERT_EQ(Dock("###inspector"), nullptr);
    ASSERT_EQ(Dock("###scene_editor"), nullptr);
    ASSERT_EQ(Dock("###asset_browser"), nullptr);
    ASSERT_EQ(Dock("###scene_bundle"), nullptr);

    const gobot::EditorDockSanitizeReport report = gobot::SanitizeAndRecoverEditorDockLayout(
            dockspace_, ImVec2(0.0f, 28.0f), ImVec2(1600.0f, 872.0f),
            gobot::EditorWorkspacePreset::Default, 1.0f, gobot::EditorDockSanitizeMode::Default);

    EXPECT_FALSE(report.rebuilt_dockspace);
    EXPECT_GE(report.recovered_orphan_count, 2u);
    EXPECT_GE(report.recovered_missing_count, 5u);

    // Every single registered panel is now docked into its intended sibling dock node.
    for (const auto& panel : gobot::GetEditorPanelRegistry()) {
        ASSERT_NE(Dock(panel.id), nullptr) << "Unrecovered panel: " << panel.id;
    }
    EXPECT_EQ(Dock("###inspector"), Dock("###physics"));
    EXPECT_EQ(Dock("###scene_editor"), Dock("###resources"));
    EXPECT_EQ(Dock("###asset_browser"), Dock("###console"));
    EXPECT_EQ(Dock("###scene_bundle"), Dock("###console"));
    // Existing selected tab in bottom dock was preserved.
    EXPECT_EQ(Dock("###console")->SelectedTabId, gobot::detail::ComputeEditorPanelTabId("###console"));
}

TEST_F(EditorDockLayoutTest, CustomSanitizeModePreservesIntentionalFloatingAndClampsOffscreen) {
    gobot::BuildDefaultEditorDockLayout(dockspace_, ImVec2(1600.0f, 900.0f));

    // User intentionally undocked Python on-screen, and left Tactile on a disconnected 2nd monitor.
    ImGuiWindowSettings* python_settings = ImGui::FindWindowSettingsByID(ImHashStr("###python"));
    ASSERT_NE(python_settings, nullptr);
    python_settings->DockId = 0;
    python_settings->Pos = ImVec2ih(260, 140);
    python_settings->Size = ImVec2ih(520, 360);

    ImGuiWindowSettings* tactile_settings = ImGui::FindWindowSettingsByID(ImHashStr("###tactile"));
    ASSERT_NE(tactile_settings, nullptr);
    tactile_settings->DockId = 0;
    tactile_settings->Pos = ImVec2ih(3200, 180);  // Off-screen (disconnected secondary display)
    tactile_settings->Size = ImVec2ih(400, 300);

    const gobot::EditorDockSanitizeReport report = gobot::SanitizeAndRecoverEditorDockLayout(
            dockspace_, ImVec2(0.0f, 28.0f), ImVec2(1600.0f, 872.0f),
            gobot::EditorWorkspacePreset::Default, 1.0f, gobot::EditorDockSanitizeMode::Custom);

    EXPECT_FALSE(report.rebuilt_dockspace);
    EXPECT_EQ(report.recovered_orphan_count, 0u);
    EXPECT_EQ(report.clamped_floating_count, 1u);

    // Intentional in-bounds floating window stays floating at its exact position.
    EXPECT_EQ(python_settings->DockId, 0u);
    EXPECT_EQ(python_settings->Pos.x, 260);
    EXPECT_EQ(python_settings->Pos.y, 140);

    // Off-screen floating window stays floating in Custom mode but is clamped back into [0..1600, 28..900].
    EXPECT_EQ(tactile_settings->DockId, 0u);
    EXPECT_GE(tactile_settings->Pos.x, 0);
    EXPECT_LE(tactile_settings->Pos.x + tactile_settings->Size.x, 1600);
    EXPECT_GE(tactile_settings->Pos.y, 28);
    EXPECT_LE(tactile_settings->Pos.y + tactile_settings->Size.y, 900);
}

TEST_F(EditorDockLayoutTest, SanitizeRebuildsWhenDockspaceNodeIsMissing) {
    ASSERT_EQ(ImGui::DockBuilderGetNode(dockspace_), nullptr);
    const gobot::EditorDockSanitizeReport report = gobot::SanitizeAndRecoverEditorDockLayout(
            dockspace_, ImVec2(0.0f, 28.0f), ImVec2(1920.0f, 1052.0f),
            gobot::EditorWorkspacePreset::Default, 1.0f, gobot::EditorDockSanitizeMode::Default);
    EXPECT_TRUE(report.rebuilt_dockspace);
    ASSERT_NE(ImGui::DockBuilderGetNode(dockspace_), nullptr);
    for (const auto& panel : gobot::GetEditorPanelRegistry()) {
        EXPECT_NE(Dock(panel.id), nullptr);
    }
}

TEST_F(EditorDockLayoutTest, WhitelistIniSanitizerStripsLeakedTablesModalsAndHostWindows) {
    std::string raw_ini =
            "[Window][scene_view3d]\n"
            "Pos=304,28\n"
            "Size=896,636\n"
            "Collapsed=0\n"
            "DockId=0x00000001,0\n\n"
            "[Window][inspector]\n"
            "Pos=1200,28\n"
            "Size=400,872\n"
            "Collapsed=0\n"
            "DockId=0x00000002,0\n\n"
            "[Window][gobot_dockspace_v2]\n"
            "Pos=0,28\n"
            "Size=1600,872\n\n"
            "[Window][Import Robot##filebrowser_99601641187088]\n"
            "Pos=400,200\n"
            "Size=700,450\n\n"
            "[Window][Create New Node]\n"
            "Pos=400,200\n"
            "Size=820,620\n\n"
            "[Window][SceneBundleHeadlessHost]\n"
            "Pos=0,0\n"
            "Size=1200,800\n\n";
    for (int i = 0; i < 120; ++i) {
        raw_ini += "[Table][0x0000" + std::to_string(1000 + i) + ",2]\n"
                   "Column 0  Weight=0.5800\n"
                   "Column 1  Weight=1.0000\n\n";
    }
    raw_ini +=
            "[Docking][Data]\n"
            "DockSpace ID=0x3CF1C18D Pos=0,28 Size=1600,872 Split=X\n";

    gobot::EditorIniSanitizeStats stats;
    const std::string sanitized = gobot::SanitizeEditorIniSettings(raw_ini, &stats);

    EXPECT_EQ(stats.kept_window_sections, 2u);
    EXPECT_EQ(stats.kept_docking_sections, 1u);
    EXPECT_EQ(stats.removed_table_sections, 120u);
    EXPECT_EQ(stats.removed_window_sections, 4u);
    EXPECT_NE(sanitized.find("[Window][scene_view3d]"), std::string::npos);
    EXPECT_NE(sanitized.find("[Window][inspector]"), std::string::npos);
    EXPECT_NE(sanitized.find("[Docking][Data]"), std::string::npos);
    EXPECT_EQ(sanitized.find("[Table]"), std::string::npos);
    EXPECT_EQ(sanitized.find("filebrowser_"), std::string::npos);
    EXPECT_EQ(sanitized.find("Create New Node"), std::string::npos);
    EXPECT_EQ(sanitized.find("gobot_dockspace_v2"), std::string::npos);
    EXPECT_EQ(sanitized.find("SceneBundleHeadlessHost"), std::string::npos);

    // Must load back into ImGui cleanly without errors.
    ImGui::LoadIniSettingsFromMemory(sanitized.c_str(), sanitized.size());
    EXPECT_NE(ImGui::FindWindowSettingsByID(ImHashStr("###scene_view3d")), nullptr);
    EXPECT_NE(ImGui::FindWindowSettingsByID(ImHashStr("###inspector")), nullptr);
    EXPECT_EQ(ImGui::FindWindowSettingsByID(ImHashStr("Create New Node")), nullptr);
}

TEST_F(EditorDockLayoutTest, FloatingTabGroupOffscreenRecoversInAllSanitizeModes) {
    const ImVec2 work_pos(0.0f, 0.0f);
    const ImVec2 work_size(1280.0f, 720.0f);

    for (gobot::EditorDockSanitizeMode mode : {gobot::EditorDockSanitizeMode::Default,
                                               gobot::EditorDockSanitizeMode::Locked,
                                               gobot::EditorDockSanitizeMode::Custom}) {
        SCOPED_TRACE(static_cast<int>(mode));
        gobot::BuildDefaultEditorDockLayout(dockspace_, work_size, 1.0f);

        // Combine Inspector + Physics into an external floating tab group on a disconnected 2nd monitor.
        const ImGuiID floating_group_id = ImHashStr("FloatingTabGroupTest");
        ImGui::DockBuilderRemoveNode(floating_group_id);
        ImGui::DockBuilderAddNode(floating_group_id, ImGuiDockNodeFlags_None);
        ImGui::DockBuilderSetNodePos(floating_group_id, ImVec2(4100.0f, 300.0f));
        ImGui::DockBuilderSetNodeSize(floating_group_id, ImVec2(380.0f, 520.0f));
        ImGui::DockBuilderDockWindow("###inspector", floating_group_id);
        ImGui::DockBuilderDockWindow("###physics", floating_group_id);
        gobot::detail::SetDockNodeSelectedTab(floating_group_id, "###physics");
        ImGui::DockBuilderFinish(floating_group_id);

        ASSERT_EQ(Dock("###inspector"), Dock("###physics"));
        ASSERT_EQ(ImGui::DockNodeGetRootNode(Dock("###inspector"))->ID, floating_group_id);
        ASSERT_FLOAT_EQ(Dock("###inspector")->Pos.x, 4100.0f);

        const gobot::EditorDockSanitizeReport report = gobot::SanitizeAndRecoverEditorDockLayout(
                dockspace_, work_pos, work_size,
                gobot::EditorWorkspacePreset::Default, 1.0f, mode);

        EXPECT_FALSE(report.rebuilt_dockspace);

        if (mode == gobot::EditorDockSanitizeMode::Custom) {
            // Custom mode preserves the floating tab group + selected tab, and clamps it visibly on-screen.
            EXPECT_EQ(report.recovered_orphan_count, 0u);
            EXPECT_EQ(report.clamped_floating_count, 1u);
            ImGuiDockNode* insp_dock = Dock("###inspector");
            ImGuiDockNode* phys_dock = Dock("###physics");
            ASSERT_NE(insp_dock, nullptr);
            EXPECT_EQ(insp_dock, phys_dock);
            EXPECT_EQ(ImGui::DockNodeGetRootNode(insp_dock)->ID, floating_group_id);
            EXPECT_EQ(insp_dock->SelectedTabId, gobot::detail::ComputeEditorPanelTabId("###physics"));
            EXPECT_GE(insp_dock->Pos.x, 0.0f);
            EXPECT_LE(insp_dock->Pos.x + insp_dock->Size.x, 1280.0f);
            EXPECT_GE(insp_dock->Pos.y, 0.0f);
            EXPECT_LE(insp_dock->Pos.y + insp_dock->Size.y, 720.0f);
            EXPECT_GE(ImGui::FindWindowSettingsByID(ImHashStr("###inspector"))->Pos.x, 0);
            EXPECT_LE(ImGui::FindWindowSettingsByID(ImHashStr("###inspector"))->Pos.x, 1280 - 80);
        } else {
            // Default & Locked modes redock external floating groups back into the main DockSpace
            // and prune the now-empty floating group root node.
            EXPECT_EQ(report.recovered_orphan_count, 2u);
            EXPECT_EQ(report.clamped_floating_count, 0u);
            ImGuiDockNode* insp_dock = Dock("###inspector");
            ImGuiDockNode* phys_dock = Dock("###physics");
            ASSERT_NE(insp_dock, nullptr);
            ASSERT_NE(phys_dock, nullptr);
            EXPECT_EQ(ImGui::DockNodeGetRootNode(insp_dock)->ID, dockspace_);
            EXPECT_EQ(ImGui::DockNodeGetRootNode(phys_dock)->ID, dockspace_);
            EXPECT_EQ(insp_dock, Dock("###tactile"));
            EXPECT_EQ(phys_dock, Dock("###tactile"));
            EXPECT_EQ(ImGui::DockBuilderGetNode(floating_group_id), nullptr);
            EXPECT_GE(ImGui::FindWindowSettingsByID(ImHashStr("###inspector"))->Pos.x, 0);
            EXPECT_LE(ImGui::FindWindowSettingsByID(ImHashStr("###inspector"))->Pos.x, 1280);
        }
    }
}

TEST_F(EditorDockLayoutTest, FloatingSplitGroupOffscreenPreservesSplitInCustomAndRedocksInDefault) {
    const ImVec2 work_pos(0.0f, 28.0f);
    const ImVec2 work_size(1280.0f, 692.0f);

    for (gobot::EditorDockSanitizeMode mode : {gobot::EditorDockSanitizeMode::Default,
                                               gobot::EditorDockSanitizeMode::Locked,
                                               gobot::EditorDockSanitizeMode::Custom}) {
        SCOPED_TRACE(static_cast<int>(mode));
        gobot::BuildDefaultEditorDockLayout(dockspace_, work_size, 1.0f);

        // Create a floating split group on a removed secondary monitor (huge + off-screen: 1800x900 @ (4100, 300)).
        const ImGuiID floating_root_id = ImHashStr("FloatingSplitGroupTest");
        ImGui::DockBuilderRemoveNode(floating_root_id);
        ImGui::DockBuilderAddNode(floating_root_id, ImGuiDockNodeFlags_None);
        ImGui::DockBuilderSetNodePos(floating_root_id, ImVec2(4100.0f, 300.0f));
        ImGui::DockBuilderSetNodeSize(floating_root_id, ImVec2(1800.0f, 900.0f));
        ImGuiID right_half = 0;
        ImGuiID left_half = ImGui::DockBuilderSplitNode(
                floating_root_id, ImGuiDir_Left, 0.45f, nullptr, &right_half);
        ImGui::DockBuilderDockWindow("###inspector", left_half);
        ImGui::DockBuilderDockWindow("###physics", right_half);
        ImGui::DockBuilderDockWindow("###tactile", right_half);
        ImGui::DockBuilderFinish(floating_root_id);

        // Also move Motion Planning out so ALL RightPrimary panels live in the floating split group
        // (verifying FindFallbackDockNodeForSlot never routes back into the floating group!).
        ImGui::DockBuilderDockWindow("###motion_planning", left_half);

        ASSERT_EQ(ImGui::DockNodeGetRootNode(Dock("###inspector"))->ID, floating_root_id);
        ASSERT_EQ(ImGui::DockNodeGetRootNode(Dock("###physics"))->ID, floating_root_id);
        ASSERT_NE(Dock("###inspector"), Dock("###physics"));

        const gobot::EditorDockSanitizeReport report = gobot::SanitizeAndRecoverEditorDockLayout(
                dockspace_, work_pos, work_size,
                gobot::EditorWorkspacePreset::Default, 1.0f, mode);

        EXPECT_FALSE(report.rebuilt_dockspace);

        if (mode == gobot::EditorDockSanitizeMode::Custom) {
            EXPECT_EQ(report.recovered_orphan_count, 0u);
            EXPECT_EQ(report.clamped_floating_count, 1u);
            ImGuiDockNode* root = ImGui::DockBuilderGetNode(floating_root_id);
            ASSERT_NE(root, nullptr);
            EXPECT_TRUE(root->IsSplitNode());
            EXPECT_EQ(ImGui::DockNodeGetRootNode(Dock("###inspector"))->ID, floating_root_id);
            EXPECT_EQ(ImGui::DockNodeGetRootNode(Dock("###physics"))->ID, floating_root_id);
            EXPECT_NE(Dock("###inspector"), Dock("###physics"));
            EXPECT_EQ(Dock("###physics"), Dock("###tactile"));
            EXPECT_GE(root->Pos.x, work_pos.x);
            EXPECT_LE(root->Pos.x + root->Size.x, work_pos.x + work_size.x);
            EXPECT_GE(root->Pos.y, work_pos.y);
            EXPECT_LE(root->Pos.y + root->Size.y, work_pos.y + work_size.y);
        } else {
            EXPECT_EQ(report.recovered_orphan_count, 4u);
            EXPECT_EQ(report.clamped_floating_count, 0u);
            for (const char* id : {"###inspector", "###physics", "###tactile", "###motion_planning"}) {
                ImGuiDockNode* node = Dock(id);
                ASSERT_NE(node, nullptr) << id;
                EXPECT_EQ(ImGui::DockNodeGetRootNode(node)->ID, dockspace_) << id;
            }
            EXPECT_EQ(ImGui::DockBuilderGetNode(floating_root_id), nullptr);
        }
    }
}

TEST_F(EditorDockLayoutTest, CustomModeLeavesInBoundsFloatingGroupUntouchedAndClampsDisconnectedMonitor) {
    const ImVec2 work_pos(0.0f, 28.0f);
    const ImVec2 work_size(1280.0f, 692.0f);
    gobot::BuildDefaultEditorDockLayout(dockspace_, work_size, 1.0f);

    // Group A: intentional on-screen floating tab group (must stay untouched).
    const ImGuiID on_screen_group = ImHashStr("OnScreenFloatingGroup");
    ImGui::DockBuilderRemoveNode(on_screen_group);
    ImGui::DockBuilderAddNode(on_screen_group, ImGuiDockNodeFlags_None);
    ImGui::DockBuilderSetNodePos(on_screen_group, ImVec2(140.0f, 100.0f));
    ImGui::DockBuilderSetNodeSize(on_screen_group, ImVec2(340.0f, 420.0f));
    ImGui::DockBuilderDockWindow("###python", on_screen_group);
    ImGui::DockBuilderDockWindow("###console", on_screen_group);
    ImGui::DockBuilderFinish(on_screen_group);

    // Group B: off-screen floating group on a disconnected left-hand monitor (-1920, -200).
    const ImGuiID left_monitor_group = ImHashStr("DisconnectedLeftMonitorGroup");
    ImGui::DockBuilderRemoveNode(left_monitor_group);
    ImGui::DockBuilderAddNode(left_monitor_group, ImGuiDockNodeFlags_None);
    ImGui::DockBuilderSetNodePos(left_monitor_group, ImVec2(-1920.0f, -200.0f));
    ImGui::DockBuilderSetNodeSize(left_monitor_group, ImVec2(360.0f, 440.0f));
    ImGui::DockBuilderDockWindow("###inspector", left_monitor_group);
    ImGui::DockBuilderDockWindow("###physics", left_monitor_group);
    ImGui::DockBuilderFinish(left_monitor_group);

    const gobot::EditorDockSanitizeReport report = gobot::SanitizeAndRecoverEditorDockLayout(
            dockspace_, work_pos, work_size,
            gobot::EditorWorkspacePreset::Default, 1.0f, gobot::EditorDockSanitizeMode::Custom);

    EXPECT_EQ(report.recovered_orphan_count, 0u);
    EXPECT_EQ(report.clamped_floating_count, 1u);

    // On-screen group stays at exact user coordinates.
    ImGuiDockNode* a = ImGui::DockBuilderGetNode(on_screen_group);
    ASSERT_NE(a, nullptr);
    EXPECT_FLOAT_EQ(a->Pos.x, 140.0f);
    EXPECT_FLOAT_EQ(a->Pos.y, 100.0f);

    // Disconnected left-monitor group moves cleanly into visible work area while staying grouped.
    ImGuiDockNode* b = ImGui::DockBuilderGetNode(left_monitor_group);
    ASSERT_NE(b, nullptr);
    EXPECT_EQ(Dock("###inspector"), b);
    EXPECT_EQ(Dock("###physics"), b);
    EXPECT_GE(b->Pos.x, work_pos.x);
    EXPECT_LE(b->Pos.x + b->Size.x, work_pos.x + work_size.x);
    EXPECT_GE(b->Pos.y, work_pos.y);
    EXPECT_LE(b->Pos.y + b->Size.y, work_pos.y + work_size.y);
}

} // namespace
