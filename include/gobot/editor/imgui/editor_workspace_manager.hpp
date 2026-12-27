/* SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "gobot/editor/imgui/editor_layout_types.hpp"

namespace gobot {

// Structured, atomic, multi-instance-safe workspace layout persistence under <config_dir>:
//   <config_dir>/workspace_state.json
//   <config_dir>/layouts/builtin_<id>.ini
//   <config_dir>/layouts/custom_<slug>.ini
//   <config_dir>/imgui.ini.bak  (non-destructive first-upgrade backup of legacy imgui.ini)
class EditorWorkspaceManager {
public:
    static constexpr int kSchemaVersion = 3;

    EditorWorkspaceManager();
    ~EditorWorkspaceManager() = default;

    // Initialize against config_dir, loading workspace_state.json or running recoverable
    // first-upgrade migration from legacy <config_dir>/imgui.ini.
    bool Initialize(const std::filesystem::path& config_dir);

    [[nodiscard]] bool IsInitialized() const { return initialized_; }

    [[nodiscard]] const std::filesystem::path& GetConfigDirectory() const { return config_dir_; }

    [[nodiscard]] const std::filesystem::path& GetStateFilePath() const { return state_path_; }

    [[nodiscard]] const std::filesystem::path& GetLayoutsDirectory() const { return layouts_dir_; }

    [[nodiscard]] const std::string& GetInstanceId() const { return instance_id_; }

    [[nodiscard]] std::uint64_t GetLoadedRevision() const { return loaded_revision_; }

    [[nodiscard]] bool LoadedFromCorruptFallback() const { return loaded_from_corrupt_fallback_; }

    [[nodiscard]] const EditorWorkspaceMigrationReport& GetMigrationReport() const {
        return migration_report_;
    }

    [[nodiscard]] const EditorWorkspaceConflictInfo& GetLastConflict() const {
        return last_conflict_;
    }

    void ClearLastConflict() { last_conflict_ = {}; }

    // Workspace lookup & listing
    [[nodiscard]] const std::string& GetActiveWorkspaceId() const { return active_workspace_id_; }

    [[nodiscard]] const EditorWorkspaceRecord* FindWorkspace(std::string_view workspace_id) const;

    [[nodiscard]] const EditorWorkspaceRecord& GetActiveWorkspace() const;

    [[nodiscard]] std::optional<std::string> ResolveWorkspaceId(std::string_view id_or_name) const;

    [[nodiscard]] std::vector<EditorWorkspaceRecord> ListBuiltinWorkspaces() const;

    [[nodiscard]] std::vector<EditorWorkspaceRecord> ListCustomWorkspaces() const;

    // Global preferences persisted in workspace_state.json
    [[nodiscard]] bool IsLayoutLocked() const { return lock_layout_; }

    [[nodiscard]] bool IsOsFloatingViewportsEnabled() const { return allow_os_floating_viewports_; }

    [[nodiscard]] std::pair<float, float> GetLastDockSize() const {
        return {last_dock_width_, last_dock_height_};
    }

    [[nodiscard]] float GetLastUIScale() const { return last_ui_scale_; }

    // Load sanitized per-workspace ImGui INI content from layouts/<ini_filename>.
    // Returns false with empty out_error if file does not exist yet (use factory layout);
    // returns false with non-empty out_error if the file exists but is corrupt/invalid.
    bool LoadWorkspaceIni(std::string_view workspace_id,
                          std::string* out_sanitized_ini,
                          std::string* out_error = nullptr);

    // Refresh a specific workspace record from the latest workspace_state.json on disk without
    // losing local state of other workspaces.
    bool RefreshWorkspaceFromDisk(std::string_view workspace_id);

    // Save workspace layout (versioned sanitized INI + atomic workspace_state.json index switch)
    // with multi-instance external-modification conflict protection.
    EditorWorkspaceSaveResult SaveWorkspaceState(
            std::string_view workspace_id,
            std::string_view sanitized_ini,
            const std::map<std::string, bool>& panel_open,
            float dock_width,
            float dock_height,
            float ui_scale,
            bool modified_from_factory,
            EditorWorkspaceSaveReason reason);

    // Strictly conflict-bound overwrite: refuses if expected_workspace_id does not match the
    // unresolved conflict's workspace ID, and re-prompts if the disk state changed again after
    // expected_conflict was observed.
    EditorWorkspaceSaveResult ForceOverwriteConflictingWorkspace(
            std::string_view expected_workspace_id,
            const EditorWorkspaceConflictInfo& expected_conflict,
            std::string_view sanitized_ini,
            const std::map<std::string, bool>& panel_open,
            float dock_width,
            float dock_height,
            float ui_scale,
            bool modified_from_factory);

    // Update active_workspace_id in memory and optionally persist to workspace_state.json.
    EditorWorkspaceSaveResult SetActiveWorkspace(std::string_view workspace_id,
                                                 bool persist,
                                                 EditorWorkspaceSaveReason reason = EditorWorkspaceSaveReason::WorkspaceSwitch);

    EditorWorkspaceSaveResult SetGlobalPreferences(
            bool lock_layout,
            bool allow_os_floating_viewports,
            EditorWorkspaceSaveReason reason = EditorWorkspaceSaveReason::ExplicitUserSave);

    // Custom workspace CRUD
    EditorWorkspaceSaveResult SaveCurrentLayoutAs(
            std::string_view display_name,
            std::string_view sanitized_ini,
            const std::map<std::string, bool>& panel_open,
            float dock_width,
            float dock_height,
            float ui_scale,
            std::string* out_workspace_id = nullptr);

    EditorWorkspaceSaveResult RenameCustomWorkspace(std::string_view workspace_id,
                                                    std::string_view new_display_name);

    EditorWorkspaceSaveResult DeleteCustomWorkspace(std::string_view workspace_id);

    // Reset a single built-in workspace back to factory defaults (deletes its custom INI override,
    // does NOT touch other workspaces or custom presets).
    EditorWorkspaceSaveResult ResetBuiltinWorkspaceToFactory(std::string_view workspace_id);

    // Restore all 5 built-in presets + unlock layout + activate Default.
    // Preserves ALL user custom workspaces (P1-3).
    EditorWorkspaceSaveResult RestoreFactoryBuiltins();

    // Reload entire workspace_state.json from disk, clearing any multi-instance conflict state.
    bool ReloadFromDisk(std::string* out_error = nullptr);

    // Helpers exposed for unit testing and Editor UI
    static std::map<std::string, bool> MakeFactoryPanelOpenMap(EditorWorkspacePreset preset);
    static bool IsSafeLayoutFilename(std::string_view filename);
    static bool ValidateSanitizedLayoutIni(std::string_view sanitized_ini, std::string* out_error = nullptr);

private:
    struct DiskSnapshot {
        bool exists{false};
        bool valid_json{false};
        std::string raw_bytes;
        std::string sha256;
        std::uint64_t revision{0};
        std::string last_writer_instance_id;
        std::string active_workspace_id{"default"};
        bool lock_layout{false};
        bool allow_os_floating_viewports{false};
        float last_dock_width{0.0f};
        float last_dock_height{0.0f};
        float last_ui_scale{1.0f};
        bool legacy_migration_done{false};
        std::string legacy_backup_path;
        std::map<std::string, EditorWorkspaceRecord> workspaces;
        std::vector<std::string> custom_order;
    };

    void ResetToFactoryInMemory();
    void ApplyFullDiskReloadToInMemory(const DiskSnapshot& snap);
    void SyncDiskViewPreservingBaselines(const DiskSnapshot& snap);
    DiskSnapshot BuildSnapshotFromInMemory() const;
    bool ReadDiskSnapshotUnlocked(DiskSnapshot* out_snapshot, std::string* out_error = nullptr) const;
    bool WriteStateSnapshotUnlocked(const DiskSnapshot& snap,
                                    std::string* out_written_sha256,
                                    std::string* out_error = nullptr) const;
    EditorWorkspaceSaveResult CommitWorkspaceStateUnlocked(
            const std::string& ws_key,
            const EditorWorkspaceRecord& local_record_copy,
            const std::string& clean_ini,
            const std::string& clean_ini_sha,
            const std::map<std::string, bool>& normalized_open,
            float dock_width,
            float dock_height,
            float ui_scale,
            bool modified_from_factory,
            bool initialized_fresh_disk_snapshot,
            bool merged_external_changes,
            const std::string& old_ini_filename,
            bool existing_ini_ok,
            const std::string& disk_ini_sha,
            DiskSnapshot& target_snap);
    void SweepOrphanVersionedInisUnlocked(const DiskSnapshot& committed_snap) const;
    bool RunLegacyMigrationUnlocked();
    void RefreshAllIniBaselineHashesUnlocked();
    std::uint64_t GetBaselineRevisionForWorkspace(std::string_view workspace_id) const;
    std::string GenerateUniqueCustomId(std::string_view display_name,
                                       const std::map<std::string, EditorWorkspaceRecord>& existing) const;
    static bool HasDisplayNameCollision(std::string_view candidate,
                                        std::string_view ignore_workspace_id,
                                        const std::map<std::string, EditorWorkspaceRecord>& existing);
    static std::string TrimDisplayName(std::string_view raw);

    bool initialized_{false};
    std::filesystem::path config_dir_;
    std::filesystem::path layouts_dir_;
    std::filesystem::path state_path_;
    std::filesystem::path lock_path_;
    std::filesystem::path legacy_ini_path_;
    std::filesystem::path legacy_backup_path_;

    std::string instance_id_;
    std::uint64_t loaded_revision_{0};
    std::string loaded_state_sha256_;
    bool loaded_from_corrupt_fallback_{false};

    std::string active_workspace_id_{"default"};
    bool lock_layout_{false};
    bool allow_os_floating_viewports_{false};
    float last_dock_width_{0.0f};
    float last_dock_height_{0.0f};
    float last_ui_scale_{1.0f};
    bool legacy_migration_done_{false};
    std::string legacy_backup_rel_;

    std::map<std::string, EditorWorkspaceRecord> workspaces_;
    std::vector<std::string> custom_order_;

    // Baselines captured at last explicit load/reload or write of each workspace.
    // Never refreshed for unreloaded workspaces when merging external disk updates.
    std::string baseline_active_workspace_id_{"default"};
    bool baseline_lock_layout_{false};
    bool baseline_os_viewports_{false};
    std::map<std::string, EditorWorkspaceRecord> baseline_workspaces_;
    std::unordered_map<std::string, std::string> loaded_ini_sha256_;
    std::unordered_map<std::string, std::uint64_t> baseline_workspace_revision_;

    EditorWorkspaceMigrationReport migration_report_;
    EditorWorkspaceConflictInfo last_conflict_;
};

} // namespace gobot
