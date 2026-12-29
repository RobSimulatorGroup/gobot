/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "gobot/editor/imgui/editor_layout_types.hpp"
#include "gobot/rendering/asset_thumbnail_service.hpp"
#include "gobot/scene/asset_index.hpp"
#include "gobot/scene/imgui_window.hpp"
#include "gobot_export.h"

namespace gobot {

class Editor;

struct GOBOT_EXPORT AssetBrowserTickTimingStats {
    std::size_t sample_count{0};
    double p50_ms{0.0};
    double p95_ms{0.0};
    double p99_ms{0.0};
    double max_ms{0.0};
};

// Wide dockable robotics-first Asset Browser panel (###asset_browser) combining headless
// ProjectAssetIndexWorker metadata/semantic search, frame-budgeted AssetThumbnailService previews,
// selection-aware mount/replace compatibility filtering, and drag-and-drop assembly payloads.
class GOBOT_EXPORT AssetBrowserPanel : public ImGuiWindow {
    GOBCLASS(AssetBrowserPanel, ImGuiWindow)

public:
    enum class ViewMode : std::uint8_t {
        Grid = 0,
        List = 1,
    };

    AssetBrowserPanel();
    ~AssetBrowserPanel() override;

    void NotificationCallBack(NotificationType notification);
    void OnImGuiContent() override;

    // Project & asset lifecycle notifications from Editor.
    void NotifyProjectChanged(const std::string& project_root);
    void RefreshIndex(bool force_reparse = false);
    void NotifyAssetModified(const std::string& res_path);

    // Filter, category, view, and selection accessors (UI & automated tests).
    void SetSearchText(std::string text);
    [[nodiscard]] const std::string& GetSearchText() const noexcept { return query_.search_text; }

    void SetCategoryFilter(RoboticsAssetCategory category);
    [[nodiscard]] RoboticsAssetCategory GetCategoryFilter() const noexcept { return query_.category; }

    void SetDirectoryFilter(std::string directory_res_path);
    [[nodiscard]] const std::string& GetDirectoryFilter() const noexcept { return query_.directory_prefix; }

    void SetOnlyCompatibleWithSelection(bool enable);
    [[nodiscard]] bool IsOnlyCompatibleWithSelection() const noexcept {
        return query_.only_compatible_with_selection;
    }

    void SetShowInternalSidecars(bool show);
    [[nodiscard]] bool IsShowInternalSidecars() const noexcept { return query_.include_internal_sidecars; }

    void SetToolMechanismMask(std::uint32_t mask);
    [[nodiscard]] std::uint32_t GetToolMechanismMask() const noexcept {
        return query_.required_tool_mechanism_mask;
    }

    void SetSensorMask(std::uint32_t mask);
    [[nodiscard]] std::uint32_t GetSensorMask() const noexcept { return query_.required_sensor_mask; }

    void SetOnlyMountableTools(bool enable);
    [[nodiscard]] bool IsOnlyMountableTools() const noexcept { return query_.only_mountable_tools; }

    void SetFavoritesOnly(bool enable);
    [[nodiscard]] bool IsFavoritesOnly() const noexcept { return favorites_only_; }
    void SetFavorite(const std::string& res_path, bool favorite);
    void ToggleFavorite(const std::string& res_path);
    [[nodiscard]] bool IsFavorite(std::string_view res_path) const;

    void SetViewMode(ViewMode mode) noexcept { view_mode_ = mode; }
    [[nodiscard]] ViewMode GetViewMode() const noexcept { return view_mode_; }

    void SetSortField(AssetSortField sort_field);
    [[nodiscard]] AssetSortField GetSortField() const noexcept { return query_.sort_field; }

    void SetTileSize(float size_px) noexcept;
    [[nodiscard]] float GetTileSize() const noexcept { return tile_size_; }

    void SetShowDetailsDrawer(bool show) noexcept {
        show_details_drawer_ = show;
        narrow_details_drawer_open_ = show;
    }
    [[nodiscard]] bool IsShowDetailsDrawer() const noexcept { return show_details_drawer_; }

    [[nodiscard]] AssetBrowserResponsiveTier GetLastResponsiveTier() const noexcept {
        return last_responsive_tier_;
    }
    [[nodiscard]] bool IsEffectiveDetailsDrawerVisible() const noexcept {
        return last_effective_details_visible_;
    }
    [[nodiscard]] bool IsEffectiveLeftPaneVisible() const noexcept {
        return last_effective_left_pane_visible_;
    }
    [[nodiscard]] int GetLastListColumnCount() const noexcept {
        return last_list_column_count_;
    }
    [[nodiscard]] float GetLastListTypeColumnWidth() const noexcept {
        return last_list_type_col_width_;
    }
    [[nodiscard]] float GetLastToolbarOverflowX() const noexcept {
        return last_toolbar_overflow_x_;
    }

    void SetSelectedAssetPath(const std::string& res_path);
    [[nodiscard]] const std::string& GetSelectedAssetPath() const noexcept { return selected_res_path_; }

    [[nodiscard]] std::shared_ptr<const AssetIndexSnapshot> GetSnapshot() const noexcept { return snapshot_; }
    [[nodiscard]] const std::vector<std::size_t>& GetFilteredEntryIndices() const noexcept {
        return filtered_indices_;
    }
    [[nodiscard]] const AssetSelectionContext& GetCurrentSelectionContext() const noexcept {
        return selection_context_;
    }

    [[nodiscard]] AssetThumbnailService& GetThumbnailService() noexcept { return *thumbnail_service_; }
    [[nodiscard]] const AssetThumbnailService& GetThumbnailService() const noexcept {
        return *thumbnail_service_;
    }

    // Rebuilds thumbnail service against an isolated cache root (for deterministic tests / acceptance).
    void ReconfigureThumbnailService(AssetThumbnailServiceOptions options);

    // Polls completed background index snapshots (safe to invoke programmatically in tests).
    bool PollIndexSnapshot();
    bool WaitForIndexIdleForTesting(std::chrono::milliseconds timeout = std::chrono::milliseconds(15000));
    bool WaitForThumbnailsIdleForTesting(
            std::chrono::milliseconds timeout = std::chrono::milliseconds(15000));

    // Returns the last rendered screen rect of a visible grid card or list row for mouse drag tests.
    bool TryGetLastRenderedItemRect(const std::string& res_path,
                                    float* out_min_x,
                                    float* out_min_y,
                                    float* out_max_x,
                                    float* out_max_y) const;

    // Returns observed main-thread thumbnail TickMainThread() latency percentiles.
    [[nodiscard]] AssetBrowserTickTimingStats GetMainThreadTickTimingStats() const;
    void ResetMainThreadTickTimingStats();

    // Shared drag-and-drop payload and thumbnail capability contract helpers (aligned across
    // AssetBrowserPanel, SceneEditorPanel, SceneView3DPanel, and InspectorPanel).
    static bool CanRequestThumbnail(const AssetMetadataEntry& entry);
    static const char* DragDropPayloadTypeForEntry(const AssetMetadataEntry& entry) noexcept;
    static bool IsAssetDragSupported(const AssetMetadataEntry& entry, std::string* out_disabled_reason = nullptr);
    static AssetSelectionContext BuildSelectionContextFromEditor(const Editor* editor);

private:
    struct ItemRect {
        float min_x{0.0f};
        float min_y{0.0f};
        float max_x{0.0f};
        float max_y{0.0f};
    };

    void SyncProjectRootFromSettings();
    void RefreshSelectionContextAndQuery();
    void RebuildFilteredEntries();
    void DrawToolbar(AssetBrowserResponsiveTier tier, bool effective_details_open);
    void DrawCategoryAndDirectoryPane(float pane_width);
    void DrawDirectoryNodeRecursive(const AssetIndexSnapshot& snap, int dir_index);
    void DrawAssetContentPane(float pane_width);
    void DrawGridView();
    void DrawListView();
    void DrawDetailsDrawer(float pane_width);
    void EmitAssetDragSource(const AssetMetadataEntry& entry, const AssetThumbnailView& thumb);
    void DrawAssetContextMenu(const AssetMetadataEntry& entry);
    void ExecuteDefaultOpenAction(const AssetMetadataEntry& entry);
    void ExecutePrimaryInsertOrMountAction(const AssetMetadataEntry& entry);
    void ExecuteReplaceSelectedAction(const AssetMetadataEntry& entry);
    void RecordTickDurationMs(double duration_ms);

    ProjectAssetIndexWorker index_worker_;
    std::unique_ptr<AssetThumbnailService> thumbnail_service_;
    std::shared_ptr<const AssetIndexSnapshot> snapshot_;

    std::string active_project_root_;
    AssetIndexQuery query_;
    std::string search_buffer_;
    bool favorites_only_{false};
    std::unordered_set<std::string> favorite_paths_;

    ViewMode view_mode_{ViewMode::Grid};
    float tile_size_{80.0f};
    bool show_details_drawer_{true};
    bool narrow_details_drawer_open_{false};
    AssetBrowserResponsiveTier last_responsive_tier_{AssetBrowserResponsiveTier::Wide};
    bool last_effective_details_visible_{true};
    bool last_effective_left_pane_visible_{true};
    std::string selected_res_path_;

    AssetSelectionContext selection_context_;
    std::uint64_t cached_snapshot_generation_{0};
    std::uint64_t cached_selection_signature_{0};
    bool filter_dirty_{true};
    std::vector<std::size_t> filtered_indices_;

    std::uint64_t viewport_scroll_epoch_{1};
    std::size_t last_visible_first_{0};
    std::size_t last_visible_last_{0};
    bool force_epoch_refresh_{true};

    std::unordered_map<std::string, ItemRect> last_rendered_item_rects_;
    std::vector<double> tick_duration_samples_ms_;
    int last_list_column_count_{0};
    float last_list_type_col_width_{0.0f};
    float last_toolbar_overflow_x_{0.0f};
};

} // namespace gobot
