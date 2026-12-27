/* SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include <cstddef>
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

} // namespace gobot
