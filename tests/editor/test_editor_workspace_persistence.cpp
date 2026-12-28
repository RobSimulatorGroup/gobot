/* SPDX-License-Identifier: Apache-2.0 */

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifndef _WIN32
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/os/input.hpp"
#include "gobot/editor/editor.hpp"
#include "gobot/editor/imgui/default_dock_layout.hpp"
#include "gobot/editor/imgui/editor_workspace_manager.hpp"
#include "gobot/editor/imgui/imgui_manager.hpp"
#include "gobot/editor/imgui/python_panel.hpp"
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

std::atomic<std::uint64_t> g_test_dir_counter{1};

class ScopedTempDir {
public:
    explicit ScopedTempDir(const std::string& prefix) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const auto id = g_test_dir_counter.fetch_add(1, std::memory_order_relaxed);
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

void WriteText(const std::filesystem::path& path, const std::string& content) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ofs << content;
}

std::filesystem::path ResolvePersistedIniPath(const std::filesystem::path& config_dir,
                                              const std::string& workspace_id) {
    gobot::EditorWorkspaceManager reader;
    if (!reader.Initialize(config_dir)) {
        return {};
    }
    const auto* rec = reader.FindWorkspace(workspace_id);
    if (rec == nullptr || rec->ini_filename.empty()) {
        return {};
    }
    return config_dir / "layouts" / rec->ini_filename;
}

std::string ReadPersistedIniText(const std::filesystem::path& config_dir,
                                 const std::string& workspace_id) {
    const auto path = ResolvePersistedIniPath(config_dir, workspace_id);
    if (path.empty() || !std::filesystem::exists(path)) {
        return {};
    }
    return ReadText(path);
}

std::string MakeValidTestIni(int viewport_width) {
    return "[Window][scene_view3d]\nPos=0,28\nSize=" + std::to_string(viewport_width) +
           ",600\nDockId=0x00000001,0\n\n"
           "[Docking][Data]\n"
           "DockSpace ID=0x3CF1C18D Pos=0,28 Size=1600,872 Split=X\n"
           "  DockNode ID=0x00000001 Parent=0x3CF1C18D SizeRef=1200,872 CentralNode=1\n"
           "  DockNode ID=0x00000002 Parent=0x3CF1C18D SizeRef=400,872\n";
}

#ifndef _WIN32
class ScopedDirPermissions {
public:
    ScopedDirPermissions(const std::filesystem::path& dir, mode_t mode) : dir_(dir) {
        struct stat st{};
        if (::stat(dir_.c_str(), &st) == 0) {
            orig_mode_ = st.st_mode & 07777;
            has_orig_ = true;
        }
        applied_ = (::chmod(dir_.c_str(), mode) == 0);
    }

    ~ScopedDirPermissions() { Restore(); }

    void Restore() {
        if (applied_ && has_orig_) {
            ::chmod(dir_.c_str(), orig_mode_);
            applied_ = false;
        }
    }

    bool Applied() const { return applied_; }

private:
    std::filesystem::path dir_;
    mode_t orig_mode_{0755};
    bool has_orig_{false};
    bool applied_{false};
};
#endif

struct PersistentEditorFixture {
    gobot::ProjectSettings project_settings;
    gobot::Input input;
    gobot::RenderServer render_server;
    gobot::SimulationServer simulation;
    gobot::SceneTree* tree{nullptr};
    gobot::Editor* editor{nullptr};

    explicit PersistentEditorFixture(const std::filesystem::path& config_dir,
                                     ImVec2 display_size = ImVec2(1600.0f, 1000.0f),
                                     const std::string& initial_workspace = {}) {
        tree = gobot::Object::New<gobot::SceneTree>();
        tree->Initialize();
        editor = gobot::Object::New<gobot::Editor>();
        tree->GetRoot()->AddChild(editor);
        ImGui::GetIO().DisplaySize = display_size;
        if (!config_dir.empty()) {
            EXPECT_TRUE(editor->EnableWorkspacePersistenceForTesting(config_dir));
        }
        if (!initial_workspace.empty()) {
            editor->RequestInitialWorkspace(initial_workspace);
        }
    }

    ~PersistentEditorFixture() { Shutdown(); }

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

std::string MakeBloatedLegacyIni() {
    std::string raw =
            "[Window][scene_view3d]\n"
            "Pos=280,28\n"
            "Size=920,620\n"
            "Collapsed=0\n"
            "DockId=0x00000001,0\n\n"
            "[Window][inspector]\n"
            "Pos=1200,28\n"
            "Size=400,872\n"
            "Collapsed=0\n"
            "DockId=0x00000002,0\n\n"
            "[Window][console]\n"
            "Pos=0,650\n"
            "Size=1200,250\n"
            "Collapsed=0\n"
            "DockId=0x00000003,0\n\n"
            "[Window][Import Robot##filebrowser_9991234]\n"
            "Pos=100,100\n"
            "Size=700,480\n\n"
            "[Window][Create New Node]\n"
            "Pos=120,120\n"
            "Size=640,480\n\n";
    for (int i = 0; i < 80; ++i) {
        raw += "[Table][0x00AA" + std::to_string(1000 + i) + ",2]\n"
               "Column 0  Weight=0.5500\n"
               "Column 1  Weight=1.0000\n\n";
    }
    raw += "[Docking][Data]\n"
           "DockSpace   ID=0x3CF1C18D Pos=0,28 Size=1600,872 Split=X\n"
           "  DockNode  ID=0x00000004 Parent=0x3CF1C18D SizeRef=1200,872 Split=Y\n"
           "    DockNode ID=0x00000001 Parent=0x00000004 SizeRef=1200,622 CentralNode=1\n"
           "    DockNode ID=0x00000003 Parent=0x00000004 SizeRef=1200,250\n"
           "  DockNode  ID=0x00000002 Parent=0x3CF1C18D SizeRef=400,872\n";
    return raw;
}

TEST(TestEditorWorkspacePersistence, LegacyIniMigratesRecoverablyWithoutTouchingOriginal) {
    ScopedTempDir cfg("gobot_s247b_legacy_mig");
    const std::filesystem::path legacy_ini = cfg.Path() / "imgui.ini";
    const std::string legacy_raw = MakeBloatedLegacyIni();
    WriteText(legacy_ini, legacy_raw);

    gobot::EditorWorkspaceManager mgr;
    ASSERT_TRUE(mgr.Initialize(cfg.Path()));

    // Original imgui.ini is untouched byte-for-byte, and atomic backup imgui.ini.bak matches it.
    EXPECT_EQ(ReadText(legacy_ini), legacy_raw);
    const std::filesystem::path backup_ini = cfg.Path() / "imgui.ini.bak";
    ASSERT_TRUE(std::filesystem::exists(backup_ini));
    EXPECT_EQ(ReadText(backup_ini), legacy_raw);

    const auto& mig = mgr.GetMigrationReport();
    EXPECT_TRUE(mig.attempted);
    EXPECT_TRUE(mig.succeeded);
    EXPECT_TRUE(mig.backup_created);
    EXPECT_TRUE(mig.migrated_preset_created);
    EXPECT_EQ(mig.migrated_workspace_id, "migrated_previous");

    // Starts cleanly in Default while exposing 'Migrated Previous' as a recoverable custom preset.
    EXPECT_EQ(mgr.GetActiveWorkspaceId(), "default");
    const auto* migrated = mgr.FindWorkspace("migrated_previous");
    ASSERT_NE(migrated, nullptr);
    EXPECT_EQ(migrated->display_name, "Migrated Previous");
    EXPECT_FALSE(migrated->is_builtin);
    EXPECT_TRUE(migrated->is_migrated);

    std::string loaded_ini;
    std::string err;
    ASSERT_TRUE(mgr.LoadWorkspaceIni("migrated_previous", &loaded_ini, &err)) << err;
    EXPECT_NE(loaded_ini.find("[Docking][Data]"), std::string::npos);
    EXPECT_NE(loaded_ini.find("[Window][inspector]"), std::string::npos);
    EXPECT_EQ(loaded_ini.find("[Table]"), std::string::npos);
    EXPECT_EQ(loaded_ini.find("filebrowser_"), std::string::npos);
    EXPECT_EQ(loaded_ini.find("Create New Node"), std::string::npos);

    // Negative case: completely corrupt legacy imgui.ini keeps backup & original and starts cleanly in Default.
    ScopedTempDir bad_cfg("gobot_s247b_bad_legacy");
    const std::string garbage = "not an ini file at all @@@###$$$\n";
    WriteText(bad_cfg.Path() / "imgui.ini", garbage);
    gobot::EditorWorkspaceManager bad_mgr;
    ASSERT_TRUE(bad_mgr.Initialize(bad_cfg.Path()));
    EXPECT_EQ(ReadText(bad_cfg.Path() / "imgui.ini"), garbage);
    EXPECT_EQ(ReadText(bad_cfg.Path() / "imgui.ini.bak"), garbage);
    EXPECT_TRUE(bad_mgr.GetMigrationReport().attempted);
    EXPECT_FALSE(bad_mgr.GetMigrationReport().succeeded);
    EXPECT_EQ(bad_mgr.FindWorkspace("migrated_previous"), nullptr);
    EXPECT_EQ(bad_mgr.GetActiveWorkspaceId(), "default");
}

TEST(TestEditorWorkspacePersistence, IndependentWorkspacePersistenceSurvivesSwitchAndRestart) {
    ScopedTempDir cfg("gobot_s247b_restart");

    // Session 1: customize Default and Simulation independently, then shut down Editor.
    {
        PersistentEditorFixture f(cfg.Path());
        f.StepFrames(4);
        ASSERT_EQ(f.editor->GetActiveWorkspaceId(), "default");
        EXPECT_FALSE(f.editor->IsActiveWorkspaceModified());

        // Customize Default: close Asset Browser, open Python, select Physics tab on right column.
        ASSERT_TRUE(f.editor->SetEditorPanelOpen("###asset_browser", false));
        ASSERT_TRUE(f.editor->SetEditorPanelOpen("###python", true));
        ImGuiDockNode* right_node = f.DockFor("###inspector");
        ASSERT_NE(right_node, nullptr);
        gobot::detail::SetDockNodeSelectedTab(right_node->ID, "###physics");
        f.StepFrames(3);
        EXPECT_TRUE(f.editor->IsActiveWorkspaceModified());

        // Switch to Simulation and customize it independently: close Tactile, select Python tab on bottom.
        ASSERT_TRUE(f.editor->SwitchWorkspace("simulation"));
        f.StepFrames(4);
        ASSERT_EQ(f.editor->GetActiveWorkspaceId(), "simulation");
        EXPECT_TRUE(f.editor->IsEditorPanelOpen("###physics"));
        EXPECT_TRUE(f.editor->IsEditorPanelOpen("###tactile"));
        ASSERT_TRUE(f.editor->SetEditorPanelOpen("###tactile", false));
        ImGuiDockNode* sim_bottom = f.DockFor("###console");
        ASSERT_NE(sim_bottom, nullptr);
        gobot::detail::SetDockNodeSelectedTab(sim_bottom->ID, "###python");
        f.StepFrames(3);

        // Switch back to Default and confirm Default's customizations were preserved independently.
        ASSERT_TRUE(f.editor->SwitchWorkspace("default"));
        f.StepFrames(4);
        EXPECT_EQ(f.editor->GetActiveWorkspaceId(), "default");
        EXPECT_FALSE(f.editor->IsEditorPanelOpen("###asset_browser"));
        EXPECT_TRUE(f.editor->IsEditorPanelOpen("###python"));
        ASSERT_NE(f.DockFor("###inspector"), nullptr);
        EXPECT_EQ(f.DockFor("###inspector")->SelectedTabId,
                  gobot::detail::ComputeEditorPanelTabId("###physics"));

        // Close Editor -> AutoShutdown persists active workspace state cleanly.
        f.Shutdown();
    }

    ASSERT_TRUE(std::filesystem::exists(cfg.Path() / "workspace_state.json"));
    ASSERT_TRUE(std::filesystem::exists(ResolvePersistedIniPath(cfg.Path(), "default")));
    ASSERT_TRUE(std::filesystem::exists(ResolvePersistedIniPath(cfg.Path(), "simulation")));

    // Session 2: reopen Editor -> restores Default AND Simulation customizations across restart!
    {
        PersistentEditorFixture f(cfg.Path());
        f.StepFrames(4);
        EXPECT_EQ(f.editor->GetActiveWorkspaceId(), "default");
        EXPECT_FALSE(f.editor->IsEditorPanelOpen("###asset_browser"));
        EXPECT_TRUE(f.editor->IsEditorPanelOpen("###python"));
        EXPECT_TRUE(f.editor->IsEditorPanelOpen("###scene_view3d"));
        ASSERT_NE(f.DockFor("###inspector"), nullptr);
        EXPECT_EQ(f.DockFor("###inspector")->SelectedTabId,
                  gobot::detail::ComputeEditorPanelTabId("###physics"));

        // Switch to Simulation -> restores Tactile closed + bottom Python active tab.
        ASSERT_TRUE(f.editor->SwitchWorkspace("simulation"));
        f.StepFrames(4);
        EXPECT_EQ(f.editor->GetActiveWorkspaceId(), "simulation");
        EXPECT_FALSE(f.editor->IsEditorPanelOpen("###tactile"));
        EXPECT_TRUE(f.editor->IsEditorPanelOpen("###physics"));
        ASSERT_NE(f.DockFor("###console"), nullptr);
        EXPECT_EQ(f.DockFor("###console")->SelectedTabId,
                  gobot::detail::ComputeEditorPanelTabId("###python"));

        // Reset Current Layout resets ONLY Simulation, leaving Default customizations intact!
        f.editor->ResetCurrentLayout();
        f.StepFrames(4);
        EXPECT_TRUE(f.editor->IsEditorPanelOpen("###tactile"));
        EXPECT_FALSE(f.editor->IsActiveWorkspaceModified());
        ASSERT_NE(f.DockFor("###console"), nullptr);
        EXPECT_EQ(f.DockFor("###console")->SelectedTabId,
                  gobot::detail::ComputeEditorPanelTabId("###console"));

        ASSERT_TRUE(f.editor->SwitchWorkspace("default"));
        f.StepFrames(4);
        EXPECT_FALSE(f.editor->IsEditorPanelOpen("###asset_browser"));
        EXPECT_TRUE(f.editor->IsEditorPanelOpen("###python"));
    }
}

TEST(TestEditorWorkspacePersistence, CustomWorkspaceCrudAndRestoreFactoryPreservesCustomPresets) {
    ScopedTempDir cfg("gobot_s247b_custom_crud");
    PersistentEditorFixture f(cfg.Path());
    f.StepFrames(4);

    // Customize layout and save as a new custom preset.
    ASSERT_TRUE(f.editor->SetEditorPanelOpen("###tactile", true));
    ASSERT_TRUE(f.editor->SetEditorPanelOpen("###asset_browser", false));
    f.StepFrames(2);

    std::string custom_id;
    std::string err;
    ASSERT_TRUE(f.editor->SaveCurrentLayoutAs("Dual Arm Lab", &custom_id, &err)) << err;
    EXPECT_FALSE(custom_id.empty());
    EXPECT_EQ(f.editor->GetActiveWorkspaceId(), custom_id);
    EXPECT_TRUE(f.editor->IsActiveWorkspaceCustom());

    // Reject duplicate and built-in name collisions.
    EXPECT_FALSE(f.editor->SaveCurrentLayoutAs("dual arm lab", nullptr, &err));
    EXPECT_FALSE(f.editor->SaveCurrentLayoutAs("Default", nullptr, &err));
    EXPECT_FALSE(f.editor->SaveCurrentLayoutAs("Simulation", nullptr, &err));

    // Rename custom workspace.
    ASSERT_TRUE(f.editor->RenameCustomWorkspace(custom_id, "Dual Arm QA", &err)) << err;
    EXPECT_EQ(f.editor->GetActiveWorkspaceDisplayName(), "Dual Arm QA");

    // Lock layout and modify Default, then RestoreFactoryLayout -> custom preset MUST survive (P1-3)!
    ASSERT_TRUE(f.editor->SwitchWorkspace("default"));
    f.StepFrames(3);
    f.editor->SetDockLayoutLocked(true);
    ASSERT_TRUE(f.editor->SetEditorPanelOpen("###console", false));
    f.StepFrames(2);

    f.editor->RestoreFactoryLayout();
    f.StepFrames(4);
    EXPECT_EQ(f.editor->GetActiveWorkspaceId(), "default");
    EXPECT_FALSE(f.editor->IsDockLayoutLocked());
    EXPECT_TRUE(f.editor->IsEditorPanelOpen("###console"));
    EXPECT_TRUE(f.editor->IsEditorPanelOpen("###asset_browser"));

    // Custom workspace is still present and loadable after Restore Factory Layout!
    ASSERT_NE(f.editor->GetWorkspaceManager()->FindWorkspace(custom_id), nullptr);
    ASSERT_TRUE(f.editor->SwitchWorkspace(custom_id));
    f.StepFrames(4);
    EXPECT_EQ(f.editor->GetActiveWorkspaceId(), custom_id);
    EXPECT_TRUE(f.editor->IsEditorPanelOpen("###tactile"));
    EXPECT_FALSE(f.editor->IsEditorPanelOpen("###asset_browser"));

    // Built-in presets cannot be deleted; deleting active custom workspace falls back cleanly to Default.
    EXPECT_FALSE(f.editor->DeleteCustomWorkspace("default", &err));
    ASSERT_TRUE(f.editor->DeleteCustomWorkspace(custom_id, &err)) << err;
    f.StepFrames(3);
    EXPECT_EQ(f.editor->GetActiveWorkspaceId(), "default");
    EXPECT_EQ(f.editor->GetWorkspaceManager()->FindWorkspace(custom_id), nullptr);
}

TEST(TestEditorWorkspacePersistence, MultiInstanceConflictRefusesSilentOverwriteAndMergesDisjointEdits) {
    ScopedTempDir cfg("gobot_s247b_multi_instance");

    const std::string ini_v1 =
            "[Window][scene_view3d]\nPos=0,28\nSize=900,600\nDockId=0x00000001,0\n\n"
            "[Docking][Data]\nDockSpace ID=0x3CF1C18D Pos=0,28 Size=1600,872\n";
    const std::string ini_b_default =
            "[Window][scene_view3d]\nPos=0,28\nSize=1000,600\nDockId=0x00000001,0\n\n"
            "[Docking][Data]\nDockSpace ID=0x3CF1C18D Pos=0,28 Size=1600,872\n";
    const std::string ini_a_default =
            "[Window][scene_view3d]\nPos=0,28\nSize=760,600\nDockId=0x00000001,0\n\n"
            "[Docking][Data]\nDockSpace ID=0x3CF1C18D Pos=0,28 Size=1600,872\n";
    const std::string ini_b_custom =
            "[Window][scene_view3d]\nPos=0,28\nSize=850,600\nDockId=0x00000001,0\n\n"
            "[Docking][Data]\nDockSpace ID=0x3CF1C18D Pos=0,28 Size=1600,872\n";

    // Seed revision 1 on disk.
    {
        gobot::EditorWorkspaceManager init_mgr;
        ASSERT_TRUE(init_mgr.Initialize(cfg.Path()));
        auto open_default = gobot::EditorWorkspaceManager::MakeFactoryPanelOpenMap(
                gobot::EditorWorkspacePreset::Default);
        const auto res = init_mgr.SaveWorkspaceState(
                "default", ini_v1, open_default, 1600.0f, 872.0f, 1.0f, true,
                gobot::EditorWorkspaceSaveReason::ExplicitUserSave);
        ASSERT_TRUE(res.ok);
    }

    // Open two concurrent Editor instances A and B at revision 1.
    gobot::EditorWorkspaceManager inst_a;
    gobot::EditorWorkspaceManager inst_b;
    ASSERT_TRUE(inst_a.Initialize(cfg.Path()));
    ASSERT_TRUE(inst_b.Initialize(cfg.Path()));
    ASSERT_EQ(inst_a.GetLoadedRevision(), 1u);
    ASSERT_EQ(inst_b.GetLoadedRevision(), 1u);

    // Case 1: Same-workspace conflict -> Instance B edits Default and saves rev 2;
    //         stale Instance A closing later must NOT clobber B's Default!
    auto open_b = gobot::EditorWorkspaceManager::MakeFactoryPanelOpenMap(
            gobot::EditorWorkspacePreset::Default);
    open_b["asset_browser"] = false;
    const auto res_b = inst_b.SaveWorkspaceState(
            "default", ini_b_default, open_b, 1600.0f, 872.0f, 1.0f, true,
            gobot::EditorWorkspaceSaveReason::AutoShutdown);
    ASSERT_TRUE(res_b.ok);
    EXPECT_EQ(inst_b.GetLoadedRevision(), 2u);

    auto open_a = gobot::EditorWorkspaceManager::MakeFactoryPanelOpenMap(
            gobot::EditorWorkspacePreset::Default);
    open_a["console"] = false;
    const auto res_a_conflict = inst_a.SaveWorkspaceState(
            "default", ini_a_default, open_a, 1600.0f, 872.0f, 1.0f, true,
            gobot::EditorWorkspaceSaveReason::AutoShutdown);
    EXPECT_FALSE(res_a_conflict.ok);
    EXPECT_TRUE(res_a_conflict.conflict_detected);
    EXPECT_EQ(res_a_conflict.conflict.local_revision, 1u);
    EXPECT_EQ(res_a_conflict.conflict.disk_revision, 2u);
    EXPECT_EQ(res_a_conflict.conflict.conflicting_workspace_id, "default");

    // Verify disk still has Instance B's exact Default layout & panel state!
    EXPECT_EQ(ReadPersistedIniText(cfg.Path(), "default"), ini_b_default);
    gobot::EditorWorkspaceManager verifier;
    ASSERT_TRUE(verifier.Initialize(cfg.Path()));
    EXPECT_EQ(verifier.GetLoadedRevision(), 2u);
    EXPECT_FALSE(verifier.FindWorkspace("default")->panel_open.at("asset_browser"));
    EXPECT_TRUE(verifier.FindWorkspace("default")->panel_open.at("console"));

    // ReloadFromDisk resolves conflict on Instance A and picks up rev 2.
    ASSERT_TRUE(inst_a.ReloadFromDisk());
    EXPECT_FALSE(inst_a.GetLastConflict().detected);
    EXPECT_EQ(inst_a.GetLoadedRevision(), 2u);

    // Case 2: Disjoint edits -> Instance B creates custom workspace "LabB" (rev 3) without touching
    //         Simulation; Instance A saves Simulation (AutoShutdown) -> lossless 3-way merge (rev 4)!
    std::string lab_b_id;
    const auto res_b_custom = inst_b.SaveCurrentLayoutAs(
            "LabB", ini_b_custom, open_b, 1600.0f, 872.0f, 1.0f, &lab_b_id);
    ASSERT_TRUE(res_b_custom.ok) << res_b_custom.error;
    EXPECT_EQ(inst_b.GetLoadedRevision(), 3u);

    auto open_sim = gobot::EditorWorkspaceManager::MakeFactoryPanelOpenMap(
            gobot::EditorWorkspacePreset::Simulation);
    open_sim["python"] = false;
    const auto res_a_merge = inst_a.SaveWorkspaceState(
            "simulation", ini_a_default, open_sim, 1600.0f, 872.0f, 1.0f, true,
            gobot::EditorWorkspaceSaveReason::AutoShutdown);
    EXPECT_TRUE(res_a_merge.ok) << res_a_merge.error;
    EXPECT_TRUE(res_a_merge.merged_external_changes);
    EXPECT_FALSE(res_a_merge.conflict_detected);

    // Both Instance B's custom preset "LabB" + active workspace AND Instance A's Simulation survived!
    gobot::EditorWorkspaceManager verifier2;
    ASSERT_TRUE(verifier2.Initialize(cfg.Path()));
    EXPECT_EQ(verifier2.GetLoadedRevision(), 4u);
    EXPECT_NE(verifier2.FindWorkspace(lab_b_id), nullptr);
    EXPECT_EQ(verifier2.GetActiveWorkspaceId(), lab_b_id);
    EXPECT_FALSE(verifier2.FindWorkspace("simulation")->panel_open.at("python"));
}

TEST(TestEditorWorkspacePersistence,
     GlobalPreferencesAndSiblingMetadataOpsNeverBypassConflictProtection) {
    ScopedTempDir cfg("gobot_s247b_p1_1_prefs_conflict");

    const std::string ini_700 =
            "[Window][scene_view3d]\nPos=0,28\nSize=700,600\nDockId=0x00000001,0\n\n"
            "[Docking][Data]\nDockSpace ID=0x3CF1C18D Pos=0,28 Size=1600,872\n";
    const std::string ini_800 =
            "[Window][scene_view3d]\nPos=0,28\nSize=800,600\nDockId=0x00000001,0\n\n"
            "[Docking][Data]\nDockSpace ID=0x3CF1C18D Pos=0,28 Size=1600,872\n";
    const std::string ini_750 =
            "[Window][scene_view3d]\nPos=0,28\nSize=750,600\nDockId=0x00000001,0\n\n"
            "[Docking][Data]\nDockSpace ID=0x3CF1C18D Pos=0,28 Size=1600,872\n";
    const std::string ini_custom =
            "[Window][scene_view3d]\nPos=0,28\nSize=880,600\nDockId=0x00000001,0\n\n"
            "[Docking][Data]\nDockSpace ID=0x3CF1C18D Pos=0,28 Size=1600,872\n";

    auto open_default = gobot::EditorWorkspaceManager::MakeFactoryPanelOpenMap(
            gobot::EditorWorkspacePreset::Default);

    // Seed Default at width 700 + one custom workspace SharedCustom.
    std::string shared_custom_id;
    {
        gobot::EditorWorkspaceManager seed;
        ASSERT_TRUE(seed.Initialize(cfg.Path()));
        ASSERT_TRUE(seed.SaveWorkspaceState(
                            "default", ini_700, open_default, 1600.0f, 872.0f, 1.0f, true,
                            gobot::EditorWorkspaceSaveReason::ExplicitUserSave)
                            .ok);
        ASSERT_TRUE(seed.SaveCurrentLayoutAs(
                            "SharedCustom", ini_custom, open_default, 1600.0f, 872.0f, 1.0f,
                            &shared_custom_id)
                            .ok);
        ASSERT_TRUE(seed.SetActiveWorkspace("default", true).ok);
    }

    gobot::EditorWorkspaceManager inst_a;
    gobot::EditorWorkspaceManager inst_b;
    ASSERT_TRUE(inst_a.Initialize(cfg.Path()));
    ASSERT_TRUE(inst_b.Initialize(cfg.Path()));
    const std::uint64_t initial_rev = inst_a.GetLoadedRevision();

    // Instance B updates Default to width 800 and saves.
    ASSERT_TRUE(inst_b.SaveWorkspaceState(
                        "default", ini_800, open_default, 1600.0f, 872.0f, 1.0f, true,
                        gobot::EditorWorkspaceSaveReason::ExplicitUserSave)
                        .ok);

    // 1) Instance A toggles Lock Dock Layout (SetGlobalPreferences) -> must NOT refresh A's
    //    unreloaded Default layout baseline!
    const auto pref_res = inst_a.SetGlobalPreferences(
            true, false, gobot::EditorWorkspaceSaveReason::ExplicitUserSave);
    ASSERT_TRUE(pref_res.ok) << pref_res.error;
    EXPECT_TRUE(pref_res.merged_external_changes);

    // A attempts AutoShutdown save of stale Default (width 750) -> MUST detect conflict and keep 800!
    const auto conflict_after_prefs = inst_a.SaveWorkspaceState(
            "default", ini_750, open_default, 1600.0f, 872.0f, 1.0f, true,
            gobot::EditorWorkspaceSaveReason::AutoShutdown);
    EXPECT_FALSE(conflict_after_prefs.ok);
    EXPECT_TRUE(conflict_after_prefs.conflict_detected);
    EXPECT_EQ(conflict_after_prefs.conflict.local_revision, initial_rev);
    EXPECT_EQ(conflict_after_prefs.conflict.conflicting_workspace_id, "default");
    EXPECT_EQ(ReadPersistedIniText(cfg.Path(), "default"), ini_800);

    // 2) Sibling baseline-mutating entries on A must ALSO NOT clear conflict protection for Default:
    //    SetActiveWorkspace, RenameCustomWorkspace, SaveCurrentLayoutAs, ResetBuiltinWorkspaceToFactory,
    //    and DeleteCustomWorkspace.
    ASSERT_TRUE(inst_a.SetActiveWorkspace("simulation", true).ok);
    EXPECT_TRUE(inst_a.SaveWorkspaceState(
                              "default", ini_750, open_default, 1600.0f, 872.0f, 1.0f, true,
                              gobot::EditorWorkspaceSaveReason::AutoShutdown)
                        .conflict_detected);

    ASSERT_TRUE(inst_a.RenameCustomWorkspace(shared_custom_id, "SharedCustomRenamed").ok);
    EXPECT_TRUE(inst_a.SaveWorkspaceState(
                              "default", ini_750, open_default, 1600.0f, 872.0f, 1.0f, true,
                              gobot::EditorWorkspaceSaveReason::AutoShutdown)
                        .conflict_detected);

    std::string lab_a_id;
    ASSERT_TRUE(inst_a.SaveCurrentLayoutAs(
                        "LabA", ini_custom, open_default, 1600.0f, 872.0f, 1.0f, &lab_a_id)
                        .ok);
    EXPECT_TRUE(inst_a.SaveWorkspaceState(
                              "default", ini_750, open_default, 1600.0f, 872.0f, 1.0f, true,
                              gobot::EditorWorkspaceSaveReason::AutoShutdown)
                        .conflict_detected);

    ASSERT_TRUE(inst_a.ResetBuiltinWorkspaceToFactory("simulation").ok);
    EXPECT_TRUE(inst_a.SaveWorkspaceState(
                              "default", ini_750, open_default, 1600.0f, 872.0f, 1.0f, true,
                              gobot::EditorWorkspaceSaveReason::AutoShutdown)
                        .conflict_detected);

    ASSERT_TRUE(inst_a.DeleteCustomWorkspace(lab_a_id).ok);
    EXPECT_TRUE(inst_a.SaveWorkspaceState(
                              "default", ini_750, open_default, 1600.0f, 872.0f, 1.0f, true,
                              gobot::EditorWorkspaceSaveReason::AutoShutdown)
                        .conflict_detected);

    // Disk STILL has B's width 800 and A's lock preference!
    EXPECT_EQ(ReadPersistedIniText(cfg.Path(), "default"), ini_800);
    gobot::EditorWorkspaceManager verify1;
    ASSERT_TRUE(verify1.Initialize(cfg.Path()));
    EXPECT_TRUE(verify1.IsLayoutLocked());

    // 3) Metadata-only external change (panel_open changed without INI change) + SetGlobalPreferences:
    gobot::EditorWorkspaceManager inst_c;
    gobot::EditorWorkspaceManager inst_d;
    ASSERT_TRUE(inst_c.Initialize(cfg.Path()));
    ASSERT_TRUE(inst_d.Initialize(cfg.Path()));

    auto open_d = open_default;
    open_d["asset_browser"] = false;
    ASSERT_TRUE(inst_d.SaveWorkspaceState(
                        "default", "", open_d, 1600.0f, 872.0f, 1.0f, true,
                        gobot::EditorWorkspaceSaveReason::ExplicitUserSave)
                        .ok);

    ASSERT_TRUE(inst_c.SetGlobalPreferences(
                        false, true, gobot::EditorWorkspaceSaveReason::ExplicitUserSave)
                        .ok);

    auto open_c = open_default;
    open_c["console"] = false;
    const auto meta_conflict = inst_c.SaveWorkspaceState(
            "default", "", open_c, 1600.0f, 872.0f, 1.0f, true,
            gobot::EditorWorkspaceSaveReason::AutoShutdown);
    EXPECT_FALSE(meta_conflict.ok);
    EXPECT_TRUE(meta_conflict.conflict_detected);

    gobot::EditorWorkspaceManager verify2;
    ASSERT_TRUE(verify2.Initialize(cfg.Path()));
    EXPECT_FALSE(verify2.FindWorkspace("default")->panel_open.at("asset_browser"));
    EXPECT_TRUE(verify2.FindWorkspace("default")->panel_open.at("console"));
    EXPECT_TRUE(verify2.IsOsFloatingViewportsEnabled());
}

TEST(TestEditorWorkspacePersistence,
     ForceOverwriteScopesToTargetWorkspaceAndPreservesExternalCustomWorkspacesAndPrefs) {
    ScopedTempDir cfg("gobot_s247b_p1_2_force_overwrite");

    const std::string ini_700 = MakeValidTestIni(700);
    const std::string ini_800 = MakeValidTestIni(800);
    const std::string ini_750 = MakeValidTestIni(750);
    const std::string ini_lab_b = MakeValidTestIni(920);
    const std::string ini_sim_b = MakeValidTestIni(840);

    auto open_default = gobot::EditorWorkspaceManager::MakeFactoryPanelOpenMap(
            gobot::EditorWorkspacePreset::Default);

    // Seed initial state on disk.
    {
        gobot::EditorWorkspaceManager seed;
        ASSERT_TRUE(seed.Initialize(cfg.Path()));
        ASSERT_TRUE(seed.SaveWorkspaceState(
                            "default", ini_700, open_default, 1600.0f, 872.0f, 1.0f, true,
                            gobot::EditorWorkspaceSaveReason::ExplicitUserSave)
                            .ok);
    }

    // Open instances A and B at rev 1.
    gobot::EditorWorkspaceManager inst_a;
    gobot::EditorWorkspaceManager inst_b;
    ASSERT_TRUE(inst_a.Initialize(cfg.Path()));
    ASSERT_TRUE(inst_b.Initialize(cfg.Path()));

    // B edits Default (rev 2).
    auto open_b_default = open_default;
    open_b_default["asset_browser"] = false;
    ASSERT_TRUE(inst_b.SaveWorkspaceState(
                        "default", ini_800, open_b_default, 1600.0f, 872.0f, 1.0f, true,
                        gobot::EditorWorkspaceSaveReason::ExplicitUserSave)
                        .ok);

    // A attempts to save old Default -> conflict detected.
    auto open_a_default = open_default;
    open_a_default["console"] = false;
    const auto conflict_res = inst_a.SaveWorkspaceState(
            "default", ini_750, open_a_default, 1600.0f, 872.0f, 1.0f, true,
            gobot::EditorWorkspaceSaveReason::AutoShutdown);
    ASSERT_FALSE(conflict_res.ok);
    ASSERT_TRUE(conflict_res.conflict_detected);

    // Before A resolves the conflict, B creates custom layout "LabB", edits Simulation,
    // and updates global preferences.
    std::string lab_b_id;
    auto open_lab_b = open_default;
    open_lab_b["tactile"] = true;
    ASSERT_TRUE(inst_b.SaveCurrentLayoutAs(
                        "LabB", ini_lab_b, open_lab_b, 1600.0f, 872.0f, 1.0f, &lab_b_id)
                        .ok);
    auto open_sim_b = gobot::EditorWorkspaceManager::MakeFactoryPanelOpenMap(
            gobot::EditorWorkspacePreset::Simulation);
    open_sim_b["tactile"] = false;
    ASSERT_TRUE(inst_b.SaveWorkspaceState(
                        "simulation", ini_sim_b, open_sim_b, 1600.0f, 872.0f, 1.0f, true,
                        gobot::EditorWorkspaceSaveReason::ExplicitUserSave)
                        .ok);
    ASSERT_TRUE(inst_b.SetGlobalPreferences(
                        true, true, gobot::EditorWorkspaceSaveReason::ExplicitUserSave)
                        .ok);

    // A chooses explicit "Overwrite Disk With Current" (ForceOverwrite) for Default.
    const auto force_res = inst_a.SaveWorkspaceState(
            "default", ini_750, open_a_default, 1600.0f, 872.0f, 1.0f, true,
            gobot::EditorWorkspaceSaveReason::ForceOverwrite);
    ASSERT_TRUE(force_res.ok) << force_res.error;
    EXPECT_TRUE(force_res.merged_external_changes);
    EXPECT_FALSE(inst_a.GetLastConflict().detected);

    // Fresh instance reads disk: ONLY Default was overwritten; LabB registration, LabB INI,
    // Simulation edits, active workspace, and global preferences from B are 100% preserved!
    gobot::EditorWorkspaceManager verifier;
    ASSERT_TRUE(verifier.Initialize(cfg.Path()));
    EXPECT_EQ(ReadPersistedIniText(cfg.Path(), "default"), ini_750);
    EXPECT_FALSE(verifier.FindWorkspace("default")->panel_open.at("console"));
    EXPECT_TRUE(verifier.FindWorkspace("default")->panel_open.at("asset_browser"));

    ASSERT_EQ(verifier.ListCustomWorkspaces().size(), 1u);
    const auto* lab_b = verifier.FindWorkspace(lab_b_id);
    ASSERT_NE(lab_b, nullptr);
    EXPECT_EQ(lab_b->display_name, "LabB");
    EXPECT_TRUE(lab_b->panel_open.at("tactile"));
    std::string loaded_lab_b_ini;
    std::string load_err;
    ASSERT_TRUE(verifier.LoadWorkspaceIni(lab_b_id, &loaded_lab_b_ini, &load_err)) << load_err;
    EXPECT_EQ(loaded_lab_b_ini, ini_lab_b);

    EXPECT_EQ(ReadPersistedIniText(cfg.Path(), "simulation"), ini_sim_b);
    EXPECT_FALSE(verifier.FindWorkspace("simulation")->panel_open.at("tactile"));
    EXPECT_TRUE(verifier.IsLayoutLocked());
    EXPECT_TRUE(verifier.IsOsFloatingViewportsEnabled());
    EXPECT_EQ(verifier.GetActiveWorkspaceId(), lab_b_id);

    // ForceOverwrite on Default must NOT silently refresh A's baseline for unreloaded Simulation!
    auto open_sim_a = gobot::EditorWorkspaceManager::MakeFactoryPanelOpenMap(
            gobot::EditorWorkspacePreset::Simulation);
    open_sim_a["python"] = false;
    const auto sim_conflict = inst_a.SaveWorkspaceState(
            "simulation", ini_750, open_sim_a, 1600.0f, 872.0f, 1.0f, true,
            gobot::EditorWorkspaceSaveReason::AutoShutdown);
    EXPECT_FALSE(sim_conflict.ok);
    EXPECT_TRUE(sim_conflict.conflict_detected);
    EXPECT_EQ(ReadPersistedIniText(cfg.Path(), "simulation"), ini_sim_b);
}

TEST(TestEditorWorkspacePersistence, CorruptJsonAndCorruptWorkspaceIniRecoverCleanly) {
    ScopedTempDir cfg("gobot_s247b_corrupt");
    WriteText(cfg.Path() / "workspace_state.json", "{ broken json !!!");

    {
        PersistentEditorFixture f(cfg.Path());
        f.StepFrames(4);
        EXPECT_TRUE(f.editor->GetWorkspaceManager()->LoadedFromCorruptFallback());
        EXPECT_TRUE(std::filesystem::exists(cfg.Path() / "workspace_state.json.corrupt"));
        EXPECT_EQ(f.editor->GetActiveWorkspaceId(), "default");
        EXPECT_TRUE(f.editor->IsEditorPanelOpen("###scene_view3d"));
        EXPECT_TRUE(f.editor->IsEditorPanelOpen("###asset_browser"));

        // Corrupt a specific per-workspace INI file and switch into it -> clean fallback to factory!
        WriteText(cfg.Path() / "layouts" / "builtin_simulation.ini", "corrupt_non_ini_data");
        ASSERT_TRUE(f.editor->SwitchWorkspace("simulation"));
        f.StepFrames(4);
        EXPECT_EQ(f.editor->GetActiveWorkspaceId(), "simulation");
        EXPECT_TRUE(f.editor->IsEditorPanelOpen("###physics"));
        EXPECT_TRUE(f.editor->IsEditorPanelOpen("###scene_view3d"));
        ASSERT_NE(f.DockFor("###physics"), nullptr);
    }
}

TEST(TestEditorWorkspacePersistence, TopBarResponsiveCollapseShortcutsCliOverrideAndLivePlaySwitch) {
    ScopedTempDir cfg("gobot_s247b_topbar_cli");

    // 1. CLI --workspace override starts directly in requested workspace without touching disk default.
    {
        PersistentEditorFixture f(cfg.Path(), ImVec2(1600.0f, 1000.0f), "motion_planning");
        f.StepFrames(4);
        EXPECT_EQ(f.editor->GetActiveWorkspaceId(), "motion_planning");
        EXPECT_TRUE(f.editor->IsEditorPanelOpen("###motion_planning"));

        // Wide screen (1600px): full workspace pills centered, Play toolbar right-aligned, ZERO overlap!
        const auto m_wide = f.editor->GetLastTopBarMetrics();
        EXPECT_FALSE(m_wide.collapsed_to_dropdown);
        EXPECT_LT(m_wide.left_menu_end_x, m_wide.workspace_start_x);
        EXPECT_LT(m_wide.workspace_end_x, m_wide.play_toolbar_start_x);
        EXPECT_LE(m_wide.play_toolbar_end_x, m_wide.window_width + 1.0f);

        // Narrow screen (620px): auto-collapses to compact dropdown, STILL zero overlap!
        ImGui::GetIO().DisplaySize = ImVec2(620.0f, 640.0f);
        f.StepFrames(2);
        const auto m_narrow = f.editor->GetLastTopBarMetrics();
        EXPECT_TRUE(m_narrow.collapsed_to_dropdown);
        EXPECT_LT(m_narrow.left_menu_end_x, m_narrow.workspace_start_x);
        EXPECT_LT(m_narrow.workspace_end_x, m_narrow.play_toolbar_start_x);
        EXPECT_LE(m_narrow.play_toolbar_end_x, m_narrow.window_width + 1.0f);

        // Restore wide display for shortcut + Play tests.
        ImGui::GetIO().DisplaySize = ImVec2(1600.0f, 1000.0f);
        f.StepFrames(2);

        // Alt+5 switches to Scripting when not typing in a text input.
        ImGui::GetIO().AddKeyEvent(ImGuiMod_Alt, true);
        ImGui::GetIO().AddKeyEvent(ImGuiKey_5, true);
        f.StepFrames(2);
        ImGui::GetIO().AddKeyEvent(ImGuiKey_5, false);
        ImGui::GetIO().AddKeyEvent(ImGuiMod_Alt, false);
        f.StepFrames(2);
        EXPECT_EQ(f.editor->GetActiveWorkspaceId(), "scripting");

        // While Play Mode is running, switching workspaces with persistence enabled preserves
        // live simulation, scene epoch, selection, camera, and Python buffer (P1-1).
        ASSERT_TRUE(f.editor->AddGroundToEditedScene());
        auto* root = f.editor->GetEditedSceneRoot();
        auto* robot = gobot::Object::New<gobot::Robot3D>();
        robot->SetName("PersistenceProbeRobot");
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
        py->SetEditorTextForTesting("# live session draft\nval = 99\n");
        const std::string draft_before = py->GetEditorTextForTesting();

        const auto epoch_before = f.editor->GetEngineContext()->GetSceneEpoch();
        ASSERT_TRUE(f.editor->PlayScene()) << f.editor->GetScenePlaySessionLastError();
        f.editor->AdvancePlayPhysics(0.02);
        const auto* world_before = f.simulation.GetWorld().Get();
        ASSERT_NE(world_before, nullptr);
        const gobot::Node* selected_before = f.editor->GetSelected();
        ASSERT_NE(selected_before, nullptr);

        ASSERT_TRUE(f.editor->SwitchWorkspace("default"));
        f.StepFrames(4);
        EXPECT_EQ(f.editor->GetActiveWorkspaceId(), "default");
        EXPECT_TRUE(f.editor->IsScenePlaySessionRunning());
        EXPECT_EQ(f.editor->GetEngineContext()->GetSceneEpoch(), epoch_before);
        EXPECT_EQ(f.simulation.GetWorld().Get(), world_before);
        EXPECT_EQ(f.editor->GetSelected(), selected_before);
        EXPECT_EQ(py->GetEditorTextForTesting(), draft_before);

        f.editor->StopScene();
    }
}

TEST(TestEditorWorkspacePersistence,
     WorkspaceSwitchConflictPausesSwitchBindsWorkspaceAndRepromptsOnDiskChange) {
    ScopedTempDir cfg("gobot_s247b_p1_1_cross_ws_conflict");

    const std::string ini_700 = MakeValidTestIni(700);
    const std::string ini_800 = MakeValidTestIni(800);
    const std::string ini_850 = MakeValidTestIni(850);
    const std::string ini_750 = MakeValidTestIni(750);
    const std::string ini_900 = MakeValidTestIni(900);
    const std::string ini_720 = MakeValidTestIni(720);

    auto open_default = gobot::EditorWorkspaceManager::MakeFactoryPanelOpenMap(
            gobot::EditorWorkspacePreset::Default);
    auto open_sim = gobot::EditorWorkspaceManager::MakeFactoryPanelOpenMap(
            gobot::EditorWorkspacePreset::Simulation);

    // Part A: Low-level manager binds conflict overwrite strictly to conflicting workspace ID
    // and rejects stale confirmations if disk changes again during confirmation.
    {
        gobot::EditorWorkspaceManager seed;
        ASSERT_TRUE(seed.Initialize(cfg.Path()));
        ASSERT_TRUE(seed.SaveWorkspaceState(
                            "default", ini_700, open_default, 1600.0f, 872.0f, 1.0f, true,
                            gobot::EditorWorkspaceSaveReason::ExplicitUserSave)
                            .ok);
    }

    gobot::EditorWorkspaceManager inst_a;
    gobot::EditorWorkspaceManager inst_b;
    ASSERT_TRUE(inst_a.Initialize(cfg.Path()));
    ASSERT_TRUE(inst_b.Initialize(cfg.Path()));

    // B saves Default width 800; A attempts to save stale Default width 750 -> conflict on "default".
    ASSERT_TRUE(inst_b.SaveWorkspaceState(
                        "default", ini_800, open_default, 1600.0f, 872.0f, 1.0f, true,
                        gobot::EditorWorkspaceSaveReason::ExplicitUserSave)
                        .ok);
    const auto conflict_default = inst_a.SaveWorkspaceState(
            "default", ini_750, open_default, 1600.0f, 872.0f, 1.0f, true,
            gobot::EditorWorkspaceSaveReason::WorkspaceSwitch);
    ASSERT_FALSE(conflict_default.ok);
    ASSERT_TRUE(conflict_default.conflict_detected);
    EXPECT_EQ(conflict_default.conflict.conflicting_workspace_id, "default");
    EXPECT_FALSE(conflict_default.conflict.observed_disk_state_sha256.empty());
    EXPECT_FALSE(conflict_default.conflict.observed_disk_ini_sha256.empty());

    // B saves Simulation width 900.
    ASSERT_TRUE(inst_b.SaveWorkspaceState(
                        "simulation", ini_900, open_sim, 1600.0f, 872.0f, 1.0f, true,
                        gobot::EditorWorkspaceSaveReason::ExplicitUserSave)
                        .ok);

    // Attempting ForceOverwrite on "simulation" while conflict is bound to "default" MUST FAIL!
    const auto wrong_ws_save = inst_a.SaveWorkspaceState(
            "simulation", ini_720, open_sim, 1600.0f, 872.0f, 1.0f, true,
            gobot::EditorWorkspaceSaveReason::ForceOverwrite);
    EXPECT_FALSE(wrong_ws_save.ok);
    EXPECT_TRUE(wrong_ws_save.conflict_detected);
    EXPECT_EQ(wrong_ws_save.conflict.conflicting_workspace_id, "default");
    EXPECT_EQ(ReadPersistedIniText(cfg.Path(), "simulation"), ini_900);

    const auto wrong_ws_bound = inst_a.ForceOverwriteConflictingWorkspace(
            "simulation", conflict_default.conflict, ini_720, open_sim, 1600.0f, 872.0f, 1.0f, true);
    EXPECT_FALSE(wrong_ws_bound.ok);
    EXPECT_EQ(ReadPersistedIniText(cfg.Path(), "simulation"), ini_900);

    // B updates Default AGAIN (800 -> 850) while A is confirming -> stale conflict confirmation MUST re-prompt!
    ASSERT_TRUE(inst_b.SaveWorkspaceState(
                        "default", ini_850, open_default, 1600.0f, 872.0f, 1.0f, true,
                        gobot::EditorWorkspaceSaveReason::ExplicitUserSave)
                        .ok);
    const auto stale_confirm = inst_a.ForceOverwriteConflictingWorkspace(
            "default", conflict_default.conflict, ini_750, open_default, 1600.0f, 872.0f, 1.0f, true);
    EXPECT_FALSE(stale_confirm.ok);
    EXPECT_TRUE(stale_confirm.conflict_detected);
    EXPECT_GT(stale_confirm.conflict.disk_revision, conflict_default.conflict.disk_revision);
    EXPECT_EQ(ReadPersistedIniText(cfg.Path(), "default"), ini_850);

    // Confirming with the refreshed conflict succeeds cleanly and preserves Simulation 900.
    const auto fresh_confirm = inst_a.ForceOverwriteConflictingWorkspace(
            "default", stale_confirm.conflict, ini_750, open_default, 1600.0f, 872.0f, 1.0f, true);
    ASSERT_TRUE(fresh_confirm.ok) << fresh_confirm.error;
    EXPECT_EQ(ReadPersistedIniText(cfg.Path(), "default"), ini_750);
    EXPECT_EQ(ReadPersistedIniText(cfg.Path(), "simulation"), ini_900);

    // Part B: Full Editor workflow — workspace switch pauses on conflict and supports all 4 actions:
    // Cancel, Save As New Preset, Explicit Overwrite (with re-prompt on concurrent disk change), Reload.
    ScopedTempDir editor_cfg("gobot_s247b_p1_1_editor_flow");
    {
        PersistentEditorFixture f(editor_cfg.Path());
        f.StepFrames(4);
        ASSERT_TRUE(f.editor->SetEditorPanelOpen("###python", true));
        f.StepFrames(2);
        ASSERT_TRUE(f.editor->FlushWorkspacePersistenceNow(
                gobot::EditorWorkspaceSaveReason::ExplicitUserSave));

        // External instance B edits Default on disk.
        gobot::EditorWorkspaceManager ext_b;
        ASSERT_TRUE(ext_b.Initialize(editor_cfg.Path()));
        auto open_ext = open_default;
        open_ext["asset_browser"] = false;
        ASSERT_TRUE(ext_b.SaveWorkspaceState(
                            "default", ini_800, open_ext, 1600.0f, 872.0f, 1.0f, true,
                            gobot::EditorWorkspaceSaveReason::ExplicitUserSave)
                            .ok);

        // Editor A modifies Default locally and requests switch to Simulation -> MUST PAUSE on Default!
        ASSERT_TRUE(f.editor->SetEditorPanelOpen("###console", false));
        f.StepFrames(1);
        ASSERT_TRUE(f.editor->SwitchWorkspace("simulation"));
        f.StepFrames(3);
        EXPECT_EQ(f.editor->GetActiveWorkspaceId(), "default");
        EXPECT_TRUE(f.editor->HasPendingWorkspaceConflict());
        EXPECT_EQ(f.editor->GetPendingConflictSwitchTargetId(), "simulation");
        EXPECT_EQ(f.editor->GetActiveWorkspaceConflict().conflicting_workspace_id, "default");
        // Disk still preserves B's Default!
        EXPECT_EQ(ReadPersistedIniText(editor_cfg.Path(), "default"), ini_800);

        // Action 1: Cancel -> aborts pending switch, stays on Default with local edits intact.
        f.editor->ResolveWorkspaceConflictCancel();
        EXPECT_EQ(f.editor->GetActiveWorkspaceId(), "default");
        EXPECT_TRUE(f.editor->GetPendingConflictSwitchTargetId().empty());
        EXPECT_FALSE(f.editor->IsEditorPanelOpen("###console"));

        // Action 2: Save As New Preset -> preserves local edits in custom preset, keeps B's Default intact!
        ASSERT_TRUE(f.editor->SwitchWorkspace("simulation"));
        f.StepFrames(3);
        ASSERT_EQ(f.editor->GetActiveWorkspaceId(), "default");
        ASSERT_EQ(f.editor->GetPendingConflictSwitchTargetId(), "simulation");
        std::string saved_copy_id;
        std::string err;
        ASSERT_TRUE(f.editor->ResolveWorkspaceConflictSaveAs("Saved Conflict Copy", &saved_copy_id, &err))
                << err;
        EXPECT_EQ(f.editor->GetActiveWorkspaceId(), saved_copy_id);
        EXPECT_FALSE(f.editor->HasPendingWorkspaceConflict());
        EXPECT_EQ(ReadPersistedIniText(editor_cfg.Path(), "default"), ini_800);

        // Switch back to Default (clean reload of B's Default), then create another conflict for Overwrite test.
        ASSERT_TRUE(f.editor->SwitchWorkspace("default"));
        f.StepFrames(4);
        ASSERT_EQ(f.editor->GetActiveWorkspaceId(), "default");

        // External B edits Default again (width 850).
        ASSERT_TRUE(ext_b.ReloadFromDisk());
        ASSERT_TRUE(ext_b.SaveWorkspaceState(
                            "default", ini_850, open_ext, 1600.0f, 872.0f, 1.0f, true,
                            gobot::EditorWorkspaceSaveReason::ExplicitUserSave)
                            .ok);

        // Editor A modifies Default and requests switch to Simulation -> paused again!
        ASSERT_TRUE(f.editor->SetEditorPanelOpen("###console", false));
        f.StepFrames(1);
        ASSERT_TRUE(f.editor->SwitchWorkspace("simulation"));
        f.StepFrames(3);
        ASSERT_EQ(f.editor->GetActiveWorkspaceId(), "default");
        const auto observed_rev = f.editor->GetActiveWorkspaceConflict().disk_revision;

        // While confirmation is pending, external B saves Default AGAIN (width 900) -> Overwrite MUST re-prompt!
        ASSERT_TRUE(ext_b.SaveWorkspaceState(
                            "default", ini_900, open_ext, 1600.0f, 872.0f, 1.0f, true,
                            gobot::EditorWorkspaceSaveReason::ExplicitUserSave)
                            .ok);
        EXPECT_FALSE(f.editor->ResolveWorkspaceConflictOverwrite(&err));
        EXPECT_EQ(f.editor->GetActiveWorkspaceId(), "default");
        EXPECT_GT(f.editor->GetActiveWorkspaceConflict().disk_revision, observed_rev);
        EXPECT_EQ(ReadPersistedIniText(editor_cfg.Path(), "default"), ini_900);

        // Action 3: Confirm Overwrite again against fresh rev -> succeeds & completes paused switch to Simulation!
        ASSERT_TRUE(f.editor->ResolveWorkspaceConflictOverwrite(&err)) << err;
        f.StepFrames(4);
        EXPECT_EQ(f.editor->GetActiveWorkspaceId(), "simulation");
        EXPECT_FALSE(f.editor->HasPendingWorkspaceConflict());
        gobot::EditorWorkspaceManager check_overwrite;
        ASSERT_TRUE(check_overwrite.Initialize(editor_cfg.Path()));
        EXPECT_FALSE(check_overwrite.FindWorkspace("default")->panel_open.at("console"));

        // Action 4: Reload From Disk on conflict during switch -> reloads disk cleanly & completes switch!
        ASSERT_TRUE(ext_b.ReloadFromDisk());
        auto open_sim_ext = open_sim;
        open_sim_ext["tactile"] = false;
        ASSERT_TRUE(ext_b.SaveWorkspaceState(
                            "simulation", ini_900, open_sim_ext, 1600.0f, 872.0f, 1.0f, true,
                            gobot::EditorWorkspaceSaveReason::ExplicitUserSave)
                            .ok);
        ASSERT_TRUE(f.editor->SetEditorPanelOpen("###python", false));
        f.StepFrames(1);
        ASSERT_TRUE(f.editor->SwitchWorkspace("default"));
        f.StepFrames(3);
        ASSERT_EQ(f.editor->GetActiveWorkspaceId(), "simulation");
        ASSERT_TRUE(f.editor->HasPendingWorkspaceConflict());

        ASSERT_TRUE(f.editor->ResolveWorkspaceConflictReload(&err)) << err;
        f.StepFrames(4);
        EXPECT_EQ(f.editor->GetActiveWorkspaceId(), "default");
        EXPECT_FALSE(f.editor->HasPendingWorkspaceConflict());
        // External B's Simulation layout survived untouched!
        EXPECT_EQ(ReadPersistedIniText(editor_cfg.Path(), "simulation"), ini_900);
    }
}

TEST(TestEditorWorkspacePersistence,
     VersionedIniAtomicIndexCommitPreventsTornStateOnDiskFailuresAndCrash) {
    ScopedTempDir cfg("gobot_s247b_p1_2_atomic_commit");

    const std::string ini_700 = MakeValidTestIni(700);
    const std::string ini_800 = MakeValidTestIni(800);
    const std::string ini_custom = MakeValidTestIni(910);

    gobot::EditorWorkspaceManager mgr;
    ASSERT_TRUE(mgr.Initialize(cfg.Path()));

    auto open_insp_on = gobot::EditorWorkspaceManager::MakeFactoryPanelOpenMap(
            gobot::EditorWorkspacePreset::Default);
    open_insp_on["inspector"] = true;
    ASSERT_TRUE(mgr.SaveWorkspaceState(
                        "default", ini_700, open_insp_on, 1600.0f, 872.0f, 1.0f, true,
                        gobot::EditorWorkspaceSaveReason::ExplicitUserSave)
                        .ok);

    std::string custom_id;
    ASSERT_TRUE(mgr.SaveCurrentLayoutAs(
                        "KeepCustom", ini_custom, open_insp_on, 1600.0f, 872.0f, 1.0f, &custom_id)
                        .ok);
    ASSERT_TRUE(mgr.SetActiveWorkspace("default", true).ok);

    const std::filesystem::path default_ini_v1 = ResolvePersistedIniPath(cfg.Path(), "default");
    const std::filesystem::path custom_ini_v1 = ResolvePersistedIniPath(cfg.Path(), custom_id);
    const std::string json_v1 = ReadText(cfg.Path() / "workspace_state.json");
    ASSERT_TRUE(std::filesystem::exists(default_ini_v1));
    ASSERT_TRUE(std::filesystem::exists(custom_ini_v1));
    ASSERT_EQ(ReadText(default_ini_v1), ini_700);

#ifndef _WIN32
    if (::geteuid() != 0) {
        // Keep layouts/ writable while making config root read-only (0555) so INI write succeeds
        // but workspace_state.json atomic rename fails with Permission denied.
        ScopedDirPermissions ro_root(cfg.Path(), 0555);
        ASSERT_TRUE(ro_root.Applied());

        auto open_insp_off = open_insp_on;
        open_insp_off["inspector"] = false;
        const auto fail_save = mgr.SaveWorkspaceState(
                "default", ini_800, open_insp_off, 1600.0f, 872.0f, 1.0f, true,
                gobot::EditorWorkspaceSaveReason::ExplicitUserSave);
        EXPECT_FALSE(fail_save.ok);
        EXPECT_FALSE(fail_save.conflict_detected);
        EXPECT_FALSE(fail_save.error.empty());

        // Original JSON and original versioned INI remain 100% consistent and untouched!
        EXPECT_EQ(ReadText(cfg.Path() / "workspace_state.json"), json_v1);
        EXPECT_TRUE(std::filesystem::exists(default_ini_v1));
        EXPECT_EQ(ReadText(default_ini_v1), ini_700);

        // ResetBuiltinWorkspaceToFactory, RestoreFactoryBuiltins, and DeleteCustomWorkspace must
        // ALSO leave all existing INI files intact when workspace_state.json commit fails!
        EXPECT_FALSE(mgr.ResetBuiltinWorkspaceToFactory("default").ok);
        EXPECT_TRUE(std::filesystem::exists(default_ini_v1));
        EXPECT_EQ(ReadText(default_ini_v1), ini_700);

        EXPECT_FALSE(mgr.RestoreFactoryBuiltins().ok);
        EXPECT_TRUE(std::filesystem::exists(default_ini_v1));
        EXPECT_TRUE(std::filesystem::exists(custom_ini_v1));

        EXPECT_FALSE(mgr.DeleteCustomWorkspace(custom_id).ok);
        EXPECT_TRUE(std::filesystem::exists(custom_ini_v1));
        EXPECT_EQ(ReadText(custom_ini_v1), ini_custom);

        ro_root.Restore();

        // Fresh launch after failed save loads 100% consistent v1 (width 700 + inspector=true),
        // NEVER mixed new INI + old JSON!
        {
            gobot::EditorWorkspaceManager fresh;
            ASSERT_TRUE(fresh.Initialize(cfg.Path()));
            EXPECT_TRUE(fresh.FindWorkspace("default")->panel_open.at("inspector"));
            std::string loaded;
            ASSERT_TRUE(fresh.LoadWorkspaceIni("default", &loaded));
            EXPECT_EQ(loaded, ini_700);
        }

        // Retrying save on the original instance succeeds cleanly with ZERO false conflict!
        const auto retry_save = mgr.SaveWorkspaceState(
                "default", ini_800, open_insp_off, 1600.0f, 872.0f, 1.0f, true,
                gobot::EditorWorkspaceSaveReason::ExplicitUserSave);
        ASSERT_TRUE(retry_save.ok) << retry_save.error;
        EXPECT_FALSE(retry_save.conflict_detected);

        // Old versioned INI was cleaned up AFTER JSON commit succeeded; new versioned INI has 800.
        const std::filesystem::path default_ini_v2 = ResolvePersistedIniPath(cfg.Path(), "default");
        EXPECT_NE(default_ini_v2, default_ini_v1);
        EXPECT_FALSE(std::filesystem::exists(default_ini_v1));
        EXPECT_EQ(ReadText(default_ini_v2), ini_800);
        EXPECT_FALSE(mgr.FindWorkspace("default")->panel_open.at("inspector"));
    }
#endif

    // Simulated abrupt process crash leaving an unreferenced orphan versioned INI in layouts/:
    // restart must load the committed state cleanly, sweep the orphan versioned INI, and NEVER
    // touch unrelated user files in layouts/.
    const std::filesystem::path orphan_ini =
            cfg.Path() / "layouts" / "builtin_default.r999_deadbeef0123.ini";
    const std::filesystem::path foreign_file = cfg.Path() / "layouts" / "user_notes.txt";
    WriteText(orphan_ini, ini_700);
    WriteText(foreign_file, "keep me");

    gobot::EditorWorkspaceManager restart_mgr;
    ASSERT_TRUE(restart_mgr.Initialize(cfg.Path()));
    EXPECT_FALSE(std::filesystem::exists(orphan_ini));
    EXPECT_TRUE(std::filesystem::exists(foreign_file));
    EXPECT_EQ(ReadText(foreign_file), "keep me");
    std::string restarted_ini;
    ASSERT_TRUE(restart_mgr.LoadWorkspaceIni("default", &restarted_ini));
    EXPECT_EQ(restarted_ini, ini_800);
}

TEST(TestEditorWorkspacePersistence,
     WorkspaceSwitchSaveErrorPausesSwitchAndSupportsRetryCancelAndDiscard) {
#ifdef _WIN32
    GTEST_SKIP() << "POSIX directory chmod 0555 permission failure test is Linux/macOS only.";
#else
    if (::geteuid() == 0) {
        GTEST_SKIP() << "Root user bypasses POSIX 0555 directory permissions.";
    }
    ScopedTempDir cfg("gobot_s247b_p1_io_switch_guard");
    const std::string ini_850 = MakeValidTestIni(850);
    auto open_default = gobot::EditorWorkspaceManager::MakeFactoryPanelOpenMap(
            gobot::EditorWorkspacePreset::Default);

    PersistentEditorFixture f(cfg.Path());
    f.StepFrames(4);
    ASSERT_EQ(f.editor->GetActiveWorkspaceId(), "default");

    // Persist an initial clean baseline for Default and Simulation.
    ASSERT_TRUE(f.editor->FlushWorkspacePersistenceNow(
            gobot::EditorWorkspaceSaveReason::ExplicitUserSave));
    ASSERT_TRUE(f.editor->SwitchWorkspace("simulation"));
    f.StepFrames(4);
    ASSERT_EQ(f.editor->GetActiveWorkspaceId(), "simulation");
    ASSERT_TRUE(f.editor->IsEditorPanelOpen("###tactile"));
    ASSERT_TRUE(f.editor->FlushWorkspacePersistenceNow(
            gobot::EditorWorkspaceSaveReason::ExplicitUserSave));
    ASSERT_TRUE(f.editor->SwitchWorkspace("default"));
    f.StepFrames(4);
    ASSERT_EQ(f.editor->GetActiveWorkspaceId(), "default");

    // Make unsaved layout changes on Default.
    ASSERT_TRUE(f.editor->SetEditorPanelOpen("###console", false));
    ASSERT_TRUE(f.editor->SetEditorPanelOpen("###python", true));
    f.StepFrames(2);
    ASSERT_TRUE(f.editor->IsActiveWorkspaceModified());

    // Make config root read-only so workspace_state.json atomic commit fails with Permission denied.
    ScopedDirPermissions ro_root(cfg.Path(), 0555);
    ASSERT_TRUE(ro_root.Applied());

    ASSERT_TRUE(f.editor->SwitchWorkspace("simulation"));
    f.StepFrames(3);

    // P1: Switch MUST pause on Default with unsaved changes 100% preserved!
    EXPECT_EQ(f.editor->GetActiveWorkspaceId(), "default");
    EXPECT_TRUE(f.editor->HasPendingWorkspaceSaveError());
    EXPECT_FALSE(f.editor->HasPendingWorkspaceConflict());
    EXPECT_EQ(f.editor->GetPendingSaveErrorSwitchTargetId(), "simulation");
    EXPECT_FALSE(f.editor->GetWorkspaceSaveErrorMessage().empty());
    EXPECT_FALSE(f.editor->IsEditorPanelOpen("###console"));
    EXPECT_TRUE(f.editor->IsEditorPanelOpen("###python"));
    EXPECT_TRUE(f.editor->IsActiveWorkspaceModified());
    EXPECT_TRUE(f.editor->GetAuthoringStatusNotice().is_error);

    // Action 1: Retry while still read-only fails cleanly, stays paused on Default with unsaved state.
    std::string retry_err;
    EXPECT_FALSE(f.editor->ResolveWorkspaceSaveErrorRetry(&retry_err));
    EXPECT_FALSE(retry_err.empty());
    EXPECT_EQ(f.editor->GetActiveWorkspaceId(), "default");
    EXPECT_TRUE(f.editor->HasPendingWorkspaceSaveError());
    EXPECT_EQ(f.editor->GetPendingSaveErrorSwitchTargetId(), "simulation");
    EXPECT_FALSE(f.editor->IsEditorPanelOpen("###console"));
    EXPECT_TRUE(f.editor->IsEditorPanelOpen("###python"));

    // Action 2: Cancel aborts the switch while preserving Default's unsaved layout edits.
    f.editor->ResolveWorkspaceSaveErrorCancel();
    EXPECT_EQ(f.editor->GetActiveWorkspaceId(), "default");
    EXPECT_FALSE(f.editor->HasPendingWorkspaceSaveError());
    EXPECT_TRUE(f.editor->GetPendingSaveErrorSwitchTargetId().empty());
    EXPECT_FALSE(f.editor->IsEditorPanelOpen("###console"));
    EXPECT_TRUE(f.editor->IsEditorPanelOpen("###python"));

    // Trigger switch pause again, restore permissions, then Action 3 (Retry) saves & completes switch!
    ASSERT_TRUE(f.editor->SwitchWorkspace("simulation"));
    f.StepFrames(3);
    ASSERT_EQ(f.editor->GetActiveWorkspaceId(), "default");
    ASSERT_TRUE(f.editor->HasPendingWorkspaceSaveError());

    ro_root.Restore();
    retry_err.clear();
    ASSERT_TRUE(f.editor->ResolveWorkspaceSaveErrorRetry(&retry_err)) << retry_err;
    f.StepFrames(4);
    EXPECT_EQ(f.editor->GetActiveWorkspaceId(), "simulation");
    EXPECT_FALSE(f.editor->HasPendingWorkspaceSaveError());

    {
        gobot::EditorWorkspaceManager verify_retry;
        ASSERT_TRUE(verify_retry.Initialize(cfg.Path()));
        EXPECT_FALSE(verify_retry.FindWorkspace("default")->panel_open.at("console"));
        EXPECT_TRUE(verify_retry.FindWorkspace("default")->panel_open.at("python"));
    }

    // Action 4: Discard Changes & Switch while still read-only explicitly drops Simulation edits
    // and completes the switch without corrupting committed Simulation state on disk.
    ASSERT_TRUE(f.editor->SetEditorPanelOpen("###tactile", false));
    f.StepFrames(1);
    ScopedDirPermissions ro_root_discard(cfg.Path(), 0555);
    ASSERT_TRUE(ro_root_discard.Applied());

    ASSERT_TRUE(f.editor->SwitchWorkspace("default"));
    f.StepFrames(3);
    ASSERT_EQ(f.editor->GetActiveWorkspaceId(), "simulation");
    ASSERT_TRUE(f.editor->HasPendingWorkspaceSaveError());
    ASSERT_FALSE(f.editor->IsEditorPanelOpen("###tactile"));

    ASSERT_TRUE(f.editor->ResolveWorkspaceSaveErrorDiscardAndSwitch());
    f.StepFrames(4);
    EXPECT_EQ(f.editor->GetActiveWorkspaceId(), "default");
    EXPECT_FALSE(f.editor->HasPendingWorkspaceSaveError());
    ro_root_discard.Restore();

    {
        gobot::EditorWorkspaceManager verify_discard;
        ASSERT_TRUE(verify_discard.Initialize(cfg.Path()));
        EXPECT_TRUE(verify_discard.FindWorkspace("simulation")->panel_open.at("tactile"));
    }

    // Action 5: If another instance modifies Default while permissions were being fixed, Retry
    // transitions cleanly from Save Error into Conflict resolution without losing either layout.
    ASSERT_TRUE(f.editor->SetEditorPanelOpen("###console", true));
    f.StepFrames(1);
    ScopedDirPermissions ro_root_conflict(cfg.Path(), 0555);
    ASSERT_TRUE(ro_root_conflict.Applied());

    ASSERT_TRUE(f.editor->SwitchWorkspace("simulation"));
    f.StepFrames(3);
    ASSERT_EQ(f.editor->GetActiveWorkspaceId(), "default");
    ASSERT_TRUE(f.editor->HasPendingWorkspaceSaveError());

    ro_root_conflict.Restore();
    gobot::EditorWorkspaceManager ext_b;
    ASSERT_TRUE(ext_b.Initialize(cfg.Path()));
    ASSERT_TRUE(ext_b.SaveWorkspaceState(
                        "default", ini_850, open_default, 1600.0f, 872.0f, 1.0f, true,
                        gobot::EditorWorkspaceSaveReason::ExplicitUserSave)
                        .ok);

    retry_err.clear();
    EXPECT_FALSE(f.editor->ResolveWorkspaceSaveErrorRetry(&retry_err));
    EXPECT_FALSE(f.editor->HasPendingWorkspaceSaveError());
    EXPECT_TRUE(f.editor->HasPendingWorkspaceConflict());
    EXPECT_EQ(f.editor->GetPendingConflictSwitchTargetId(), "simulation");
    EXPECT_EQ(f.editor->GetActiveWorkspaceId(), "default");
    EXPECT_EQ(ReadPersistedIniText(cfg.Path(), "default"), ini_850);
#endif
}

TEST(TestEditorWorkspacePersistence,
     VersionedIniSha256MismatchPreservesFileReportsErrorAndFallsBackCleanly) {
    ScopedTempDir cfg("gobot_s247b_p2_ini_sha256");

    const std::string ini_810 = MakeValidTestIni(810);
    const std::string ini_999 = MakeValidTestIni(999);
    auto open_default = gobot::EditorWorkspaceManager::MakeFactoryPanelOpenMap(
            gobot::EditorWorkspacePreset::Default);

    // 1. Save a valid versioned INI (width 810).
    {
        gobot::EditorWorkspaceManager seed;
        ASSERT_TRUE(seed.Initialize(cfg.Path()));
        ASSERT_TRUE(seed.SaveWorkspaceState(
                            "default", ini_810, open_default, 1600.0f, 872.0f, 1.0f, true,
                            gobot::EditorWorkspaceSaveReason::ExplicitUserSave)
                            .ok);
    }

    const std::filesystem::path state_path = cfg.Path() / "workspace_state.json";
    const std::filesystem::path versioned_ini_path = ResolvePersistedIniPath(cfg.Path(), "default");
    const std::string original_json = ReadText(state_path);
    ASSERT_TRUE(std::filesystem::exists(versioned_ini_path));
    ASSERT_EQ(ReadText(versioned_ini_path), ini_810);

    // 2. Externally tamper with the versioned INI to width 999 while keeping workspace_state.json intact.
    WriteText(versioned_ini_path, ini_999);

    // 3. Fresh manager MUST reject the mismatched INI, report a clear SHA-256 error, preserve
    //    both the tampered file and JSON, and refuse silent overwrite on AutoShutdown!
    {
        gobot::EditorWorkspaceManager inst2;
        ASSERT_TRUE(inst2.Initialize(cfg.Path()));
        std::string loaded_ini;
        std::string load_err;
        EXPECT_FALSE(inst2.LoadWorkspaceIni("default", &loaded_ini, &load_err));
        EXPECT_TRUE(loaded_ini.empty());
        EXPECT_NE(load_err.find("SHA-256"), std::string::npos) << load_err;
        EXPECT_TRUE(std::filesystem::exists(versioned_ini_path));
        EXPECT_EQ(ReadText(versioned_ini_path), ini_999);
        EXPECT_EQ(ReadText(state_path), original_json);

        // Subsequent non-force save must NOT silently overwrite or delete the preserved file.
        const auto auto_res = inst2.SaveWorkspaceState(
                "default", ini_810, open_default, 1600.0f, 872.0f, 1.0f, true,
                gobot::EditorWorkspaceSaveReason::AutoShutdown);
        EXPECT_FALSE(auto_res.ok);
        EXPECT_TRUE(auto_res.conflict_detected);
        EXPECT_TRUE(std::filesystem::exists(versioned_ini_path));
        EXPECT_EQ(ReadText(versioned_ini_path), ini_999);
        EXPECT_EQ(ReadText(state_path), original_json);
    }

    // 4. Full Editor startup on the tampered config alerts the user, falls back cleanly to safe
    //    factory layout, and preserves the original tampered file and JSON even after shutdown!
    {
        PersistentEditorFixture f(cfg.Path());
        f.StepFrames(4);
        EXPECT_EQ(f.editor->GetActiveWorkspaceId(), "default");
        EXPECT_TRUE(f.editor->GetAuthoringStatusNotice().is_error);
        EXPECT_NE(f.editor->GetAuthoringStatusNotice().message.find("integrity"), std::string::npos)
                << f.editor->GetAuthoringStatusNotice().message;
        EXPECT_TRUE(f.editor->IsEditorPanelOpen("###scene_view3d"));
        EXPECT_TRUE(f.editor->IsEditorPanelOpen("###inspector"));
        EXPECT_TRUE(f.editor->IsEditorPanelOpen("###asset_browser"));
        ASSERT_NE(f.DockFor("###scene_view3d"), nullptr);
    }
    EXPECT_TRUE(std::filesystem::exists(versioned_ini_path));
    EXPECT_EQ(ReadText(versioned_ini_path), ini_999);
    EXPECT_EQ(ReadText(state_path), original_json);

    // 5. Even if ini_sha256 is stripped from JSON for a versioned filename, filename hash prefix
    //    verification still rejects tampered content and preserves the file.
    {
        ScopedTempDir stripped_cfg("gobot_s247b_p2_stripped_hash");
        {
            gobot::EditorWorkspaceManager seed;
            ASSERT_TRUE(seed.Initialize(stripped_cfg.Path()));
            ASSERT_TRUE(seed.SaveWorkspaceState(
                                "default", ini_810, open_default, 1600.0f, 872.0f, 1.0f, true,
                                gobot::EditorWorkspaceSaveReason::ExplicitUserSave)
                                .ok);
        }
        const std::filesystem::path stripped_state = stripped_cfg.Path() / "workspace_state.json";
        const std::filesystem::path stripped_ini =
                ResolvePersistedIniPath(stripped_cfg.Path(), "default");
        nlohmann::json parsed = nlohmann::json::parse(ReadText(stripped_state));
        parsed["workspaces"]["default"]["ini_sha256"] = "";
        WriteText(stripped_state, parsed.dump(2));
        WriteText(stripped_ini, ini_999);

        gobot::EditorWorkspaceManager inst_stripped;
        ASSERT_TRUE(inst_stripped.Initialize(stripped_cfg.Path()));
        std::string loaded;
        std::string err;
        EXPECT_FALSE(inst_stripped.LoadWorkspaceIni("default", &loaded, &err));
        EXPECT_TRUE(loaded.empty());
        EXPECT_NE(err.find("hash prefix"), std::string::npos) << err;
        EXPECT_EQ(ReadText(stripped_ini), ini_999);
    }

    // 6. Missing referenced versioned INI reports a clear error instead of silent empty fallback.
    {
        ScopedTempDir missing_cfg("gobot_s247b_p2_missing_ini");
        {
            gobot::EditorWorkspaceManager seed;
            ASSERT_TRUE(seed.Initialize(missing_cfg.Path()));
            ASSERT_TRUE(seed.SaveWorkspaceState(
                                "default", ini_810, open_default, 1600.0f, 872.0f, 1.0f, true,
                                gobot::EditorWorkspaceSaveReason::ExplicitUserSave)
                                .ok);
        }
        const std::filesystem::path missing_ini =
                ResolvePersistedIniPath(missing_cfg.Path(), "default");
        ASSERT_TRUE(std::filesystem::remove(missing_ini));

        gobot::EditorWorkspaceManager inst_missing;
        ASSERT_TRUE(inst_missing.Initialize(missing_cfg.Path()));
        std::string loaded;
        std::string err;
        EXPECT_FALSE(inst_missing.LoadWorkspaceIni("default", &loaded, &err));
        EXPECT_TRUE(loaded.empty());
        EXPECT_NE(err.find("missing"), std::string::npos) << err;
    }
}

TEST(TestEditorWorkspacePersistence, DisablingOsFloatingViewportsPreservesMainViewportPlatformHandle) {
    gobot::ImGuiManager manager(nullptr);
    ImGuiViewport* main_viewport = ImGui::GetMainViewport();
    ASSERT_NE(main_viewport, nullptr);

    static int destroy_main_calls = 0;
    destroy_main_calls = 0;
    int fake_platform_user_data = 42;
    void* const fake_window_id = reinterpret_cast<void*>(static_cast<std::uintptr_t>(7));

    main_viewport->PlatformHandle = fake_window_id;
    main_viewport->PlatformUserData = &fake_platform_user_data;

    ImGuiPlatformIO& platform_io = ImGui::GetPlatformIO();
    auto* prev_destroy = platform_io.Platform_DestroyWindow;
    auto* prev_get_pos = platform_io.Platform_GetWindowPos;
    platform_io.Platform_DestroyWindow = [](ImGuiViewport* vp) {
        if (vp == ImGui::GetMainViewport()) {
            ++destroy_main_calls;
        }
        vp->PlatformUserData = nullptr;
        vp->PlatformHandle = nullptr;
    };
    platform_io.Platform_GetWindowPos = [](ImGuiViewport*) { return ImVec2(100.0f, 80.0f); };

    // Startup default path: disabling OS floating viewports must NOT tear down the main viewport.
    gobot::ImGuiManager::ApplyOsFloatingViewportsConfig(false);
    EXPECT_EQ(ImGui::GetIO().ConfigFlags & ImGuiConfigFlags_ViewportsEnable, 0);
    EXPECT_EQ(destroy_main_calls, 0);
    EXPECT_EQ(main_viewport->PlatformHandle, fake_window_id);
    EXPECT_EQ(main_viewport->PlatformUserData, &fake_platform_user_data);
    EXPECT_EQ(ImGui::FindViewportByPlatformHandle(fake_window_id), main_viewport);

    // Runtime toggle cycle: false -> true -> false -> true must preserve main viewport handles.
    gobot::ImGuiManager::ApplyOsFloatingViewportsConfig(true);
    EXPECT_NE(ImGui::GetIO().ConfigFlags & ImGuiConfigFlags_ViewportsEnable, 0);
    EXPECT_EQ(main_viewport->PlatformHandle, fake_window_id);
    EXPECT_EQ(main_viewport->PlatformUserData, &fake_platform_user_data);

    gobot::ImGuiManager::ApplyOsFloatingViewportsConfig(false);
    EXPECT_EQ(ImGui::GetIO().ConfigFlags & ImGuiConfigFlags_ViewportsEnable, 0);
    EXPECT_EQ(destroy_main_calls, 0);
    EXPECT_EQ(main_viewport->PlatformHandle, fake_window_id);
    EXPECT_EQ(main_viewport->PlatformUserData, &fake_platform_user_data);
    EXPECT_EQ(ImGui::FindViewportByPlatformHandle(fake_window_id), main_viewport);

    // Restore simulated platform hooks/handles cleanly before ImGuiManager teardown.
    platform_io.Platform_DestroyWindow = prev_destroy;
    platform_io.Platform_GetWindowPos = prev_get_pos;
    main_viewport->PlatformHandle = nullptr;
    main_viewport->PlatformUserData = nullptr;
}

} // namespace
