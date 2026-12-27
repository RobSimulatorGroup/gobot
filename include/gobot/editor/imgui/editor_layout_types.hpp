/* SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace gobot {

enum class EditorPanelCategory {
    Core,
    Simulation,
    Tools,
};

enum class EditorDockSlot {
    CenterViewport,
    LeftPrimary,
    RightPrimary,
    RightSecondary,
    BottomPrimary,
    CenterPrimary,
    CenterSecondary,
};

enum class EditorWorkspacePreset {
    Default,
    AssetAuthoring,
    Simulation,
    MotionPlanning,
    Scripting,
};

enum class EditorDockSanitizeMode {
    // Auto-docks both missing (newly added) and accidental orphan floating panels.
    Default,
    // Same recovery as Default, while locking dock undocking in the host DockSpace.
    Locked,
    // Preserves intentional in-bounds user floating windows; still recovers missing/invalid-dock
    // panels and clamps off-screen floating windows back into the visible work area.
    Custom,
};

struct EditorDockSanitizeReport {
    bool rebuilt_dockspace{false};
    std::size_t recovered_missing_count{0};
    std::size_t recovered_orphan_count{0};
    std::size_t clamped_floating_count{0};
    std::vector<std::string> recovered_panels;
};

struct EditorIniSanitizeStats {
    std::size_t kept_window_sections{0};
    std::size_t kept_docking_sections{0};
    std::size_t removed_table_sections{0};
    std::size_t removed_window_sections{0};
    std::size_t removed_other_sections{0};
};

struct EditorWorkspaceRecord {
    std::string id;
    std::string display_name;
    bool is_builtin{false};
    bool is_migrated{false};
    EditorWorkspacePreset fallback_preset{EditorWorkspacePreset::Default};
    std::string ini_filename;
    std::string ini_sha256;
    bool modified_from_factory{false};
    std::map<std::string, bool> panel_open;
};

enum class EditorWorkspaceSaveReason {
    AutoPeriodic,
    WorkspaceSwitch,
    AutoShutdown,
    ExplicitUserSave,
    ForceOverwrite,
};

struct EditorWorkspaceConflictInfo {
    bool detected{false};
    std::string message;
    std::uint64_t local_revision{0};
    std::uint64_t disk_revision{0};
    std::string disk_writer_instance_id;
    std::string conflicting_workspace_id;
    std::string observed_disk_state_sha256;
    std::string observed_disk_ini_sha256;
};

struct EditorWorkspaceMigrationReport {
    bool attempted{false};
    bool succeeded{false};
    bool backup_created{false};
    bool migrated_preset_created{false};
    std::string backup_path;
    std::string migrated_workspace_id;
    std::string error;
};

struct EditorWorkspaceSaveResult {
    bool ok{false};
    bool merged_external_changes{false};
    bool conflict_detected{false};
    EditorWorkspaceConflictInfo conflict;
    std::string error;
};

struct EditorWorkspaceTopBarMetrics {
    bool collapsed_to_dropdown{false};
    float window_width{0.0f};
    float left_menu_end_x{0.0f};
    float workspace_start_x{0.0f};
    float workspace_end_x{0.0f};
    float play_toolbar_start_x{0.0f};
    float play_toolbar_end_x{0.0f};
};

struct EditorStatusBarMetrics {
    bool visible{false};
    float height{0.0f};
    float width{0.0f};
    float left_end_x{0.0f};
    float right_start_x{0.0f};
};

struct EditorDockRescaleReport {
    bool rescaled{false};
    bool viewport_floor_enforced{false};
    std::size_t scaled_node_count{0};
    std::size_t clamped_floating_count{0};
    float scale_x{1.0f};
    float scale_y{1.0f};
};

enum class AssetBrowserResponsiveTier {
    Wide,     // >= 1000dp: 3-pane (Categories/Dirs + Grid/List + Details Drawer)
    Medium,   // 650..1000dp: 2-pane (Categories/Dirs + Grid/List, collapsible Details)
    Compact,  // < 650dp: Grid-first single pane (Category/Folder dropdown + collapsible Details)
};

} // namespace gobot
