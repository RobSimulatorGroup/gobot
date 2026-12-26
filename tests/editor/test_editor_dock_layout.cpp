#include "gobot/editor/imgui/default_dock_layout.hpp"
#include <gtest/gtest.h>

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

TEST_F(EditorDockLayoutTest, PhysicsAndTactileShareTheBottomRightDock) {
    gobot::BuildDefaultEditorDockLayout(dockspace_, ImVec2(1600, 900));
    auto* physics = Dock("###physics");
    auto* tactile = Dock("###tactile");
    auto* motion_planning = Dock("###motion_planning");
    auto* inspector = Dock("###inspector");
    auto* viewport = Dock("###scene_view3d");
    ASSERT_NE(physics, nullptr);
    ASSERT_NE(inspector, nullptr);
    ASSERT_NE(viewport, nullptr);
    EXPECT_EQ(physics, tactile);
    EXPECT_EQ(physics, motion_planning);
    EXPECT_FLOAT_EQ(physics->Pos.x, inspector->Pos.x);
    EXPECT_GT(physics->Pos.y, inspector->Pos.y);
    EXPECT_GT(physics->Pos.x, viewport->Pos.x);
    EXPECT_GT(physics->Size.y, inspector->Size.y);
    EXPECT_EQ(physics->SelectedTabId, ImHashStr("###physics"));
    EXPECT_EQ(ImGui::FindWindowSettingsByID(ImHashStr("###physics"))->DockOrder, 0);
    EXPECT_EQ(ImGui::FindWindowSettingsByID(ImHashStr("###tactile"))->DockOrder, 1);
    EXPECT_EQ(ImGui::FindWindowSettingsByID(ImHashStr("###motion_planning"))->DockOrder, 2);
}

TEST_F(EditorDockLayoutTest, ResetRestoresTheDefaultSimulationDock) {
    gobot::BuildDefaultEditorDockLayout(dockspace_, ImVec2(1600, 900));
    ImGui::DockBuilderDockWindow("###physics", Dock("###scene_view3d")->ID);
    EXPECT_NE(Dock("###physics"), Dock("###tactile"));
    gobot::BuildDefaultEditorDockLayout(dockspace_, ImVec2(1600, 900));
    ASSERT_NE(Dock("###physics"), nullptr);
    ASSERT_NE(Dock("###inspector"), nullptr);
    EXPECT_EQ(Dock("###physics"), Dock("###tactile"));
    EXPECT_GT(Dock("###physics")->Pos.y, Dock("###inspector")->Pos.y);
    EXPECT_EQ(Dock("###physics")->SelectedTabId, ImHashStr("###physics"));
}

TEST_F(EditorDockLayoutTest, BottomDockTabsConsoleAndPythonAndWidensSceneTree) {
    gobot::BuildDefaultEditorDockLayout(dockspace_, ImVec2(1600, 900));
    auto* console = Dock("###console");
    auto* python = Dock("###python");
    auto* scene_bundle = Dock("###scene_bundle");
    auto* asset_browser = Dock("###asset_browser");
    auto* resources = Dock("###resources");
    auto* scene_editor = Dock("###scene_editor");
    auto* viewport = Dock("###scene_view3d");
    auto* inspector = Dock("###inspector");
    ASSERT_NE(console, nullptr);
    ASSERT_NE(python, nullptr);
    ASSERT_NE(scene_bundle, nullptr);
    ASSERT_NE(asset_browser, nullptr);
    ASSERT_NE(resources, nullptr);
    ASSERT_NE(scene_editor, nullptr);
    ASSERT_NE(viewport, nullptr);
    ASSERT_NE(inspector, nullptr);

    // Console, Python, Scene Bundle, and Asset Browser share the wide bottom dock (Console selected by default),
    // while Resources stays intact in the left column below SceneTree.
    EXPECT_EQ(console, python);
    EXPECT_EQ(console, scene_bundle);
    EXPECT_EQ(console, asset_browser);
    EXPECT_NE(resources, console);
    EXPECT_FLOAT_EQ(resources->Pos.x, scene_editor->Pos.x);
    EXPECT_GT(resources->Pos.y, scene_editor->Pos.y);
    EXPECT_EQ(console->SelectedTabId, ImHashStr("###console"));
    EXPECT_EQ(ImGui::FindWindowSettingsByID(ImHashStr("###console"))->DockOrder, 0);
    EXPECT_EQ(ImGui::FindWindowSettingsByID(ImHashStr("###python"))->DockOrder, 1);
    EXPECT_EQ(ImGui::FindWindowSettingsByID(ImHashStr("###scene_bundle"))->DockOrder, 2);
    EXPECT_EQ(ImGui::FindWindowSettingsByID(ImHashStr("###asset_browser"))->DockOrder, 3);

    // Wider SceneTree (19% of 1600 = 304px), generous Right Dock (>= 440px so Physics/Inspector never clip),
    // and taller 3D viewport (78% of 900 = 702px).
    EXPECT_GE(scene_editor->Size.x, 300.0f);
    EXPECT_GE(inspector->Size.x, 440.0f);
    EXPECT_GE(viewport->Size.y, 680.0f);
    EXPECT_LT(console->Size.y, 240.0f);
    EXPECT_GT(console->Pos.y, viewport->Pos.y);
}

TEST_F(EditorDockLayoutTest, UpgradeFromOlderLayoutAutoDocksAssetBrowserIntoBottomDock) {
    // Simulate an older persisted imgui.ini that has Console/Python/Scene Bundle docked at the bottom
    // but no saved entry for ###asset_browser yet.
    ImGui::DockBuilderRemoveNode(dockspace_);
    ImGui::DockBuilderAddNode(dockspace_);
    ImGui::DockBuilderSetNodeSize(dockspace_, ImVec2(1600, 900));
    ImGuiID main = dockspace_;
    ImGuiID bottom = ImGui::DockBuilderSplitNode(main, ImGuiDir_Down, 0.22f, nullptr, &main);
    ImGui::DockBuilderDockWindow("###scene_view3d", main);
    ImGui::DockBuilderDockWindow("###console", bottom);
    ImGui::DockBuilderDockWindow("###python", bottom);
    ImGui::DockBuilderDockWindow("###scene_bundle", bottom);
    ImGui::DockBuilderGetNode(bottom)->SelectedTabId = ImHashStr("###console");
    ImGui::DockBuilderFinish(dockspace_);

    ASSERT_EQ(Dock("###asset_browser"), nullptr);
    EXPECT_TRUE(gobot::EnsureEditorPanelDockedWithPeers(
            "###asset_browser", {"###console", "###scene_bundle", "###python"}, 3));
    ASSERT_NE(Dock("###asset_browser"), nullptr);
    EXPECT_EQ(Dock("###asset_browser"), Dock("###console"));
    EXPECT_EQ(ImGui::FindWindowSettingsByID(ImHashStr("###asset_browser"))->DockOrder, 3);
    EXPECT_EQ(Dock("###console")->SelectedTabId, ImHashStr("###console"));

    // Subsequent calls respect saved settings (will not override if the user moves Asset Browser elsewhere).
    ImGui::DockBuilderDockWindow("###asset_browser", Dock("###scene_view3d")->ID);
    EXPECT_FALSE(gobot::EnsureEditorPanelDockedWithPeers(
            "###asset_browser", {"###console", "###scene_bundle", "###python"}, 3));
    EXPECT_EQ(Dock("###asset_browser"), Dock("###scene_view3d"));
}

} // namespace
