/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/editor/imgui/asset_browser_panel.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <sstream>
#include <utility>

#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/io/resource_format_mjcf.hpp"
#include "gobot/core/registration.hpp"
#include "gobot/editor/editor.hpp"
#include "gobot/editor/scene_authoring.hpp"
#include "gobot/main/engine_context.hpp"
#include "gobot/scene/joint_3d.hpp"
#include "gobot/scene/link_3d.hpp"
#include "gobot/scene/node.hpp"
#include "gobot/scene/robot_3d.hpp"
#include "imgui.h"
#include "imgui_internal.h"
#include "imgui_stdlib.h"
#include "imgui_extension/icon_fonts/icons_material_design_icons.h"

namespace gobot {
namespace {

std::uint64_t HashCombine64(std::uint64_t seed, std::uint64_t value) noexcept {
    seed ^= value + 0x9e3779b97f4a7c15ULL + (seed << 6U) + (seed >> 2U);
    return seed;
}

std::uint64_t HashString64(std::string_view s) noexcept {
    std::uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= static_cast<std::uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

std::uint64_t ComputeSelectionSignature(const AssetSelectionContext& ctx) noexcept {
    std::uint64_t h = 0x517cc1b727220a95ULL;
    h = HashCombine64(h, ctx.has_selection ? 1ULL : 0ULL);
    h = HashCombine64(h, HashString64(ctx.owner_scene_path));
    h = HashCombine64(h, ctx.selected_is_mount_joint ? 1ULL : 0ULL);
    h = HashCombine64(h, ctx.selected_joint_has_mounted_robot ? 1ULL : 0ULL);
    h = HashCombine64(h, ctx.selected_is_mounted_tool_instance ? 1ULL : 0ULL);
    h = HashCombine64(h, ctx.selected_is_scene_instance ? 1ULL : 0ULL);
    h = HashCombine64(h, HashString64(ctx.selected_instance_source_scene));
    for (const std::string& tag : ctx.required_mount_interface_tags) {
        h = HashCombine64(h, HashString64(tag));
    }
    for (const std::string& enc : ctx.enclosing_scene_paths) {
        h = HashCombine64(h, HashString64(enc));
    }
    return h;
}

void ExtractMountInterfaceTagsFromGroups(const std::vector<std::string>& groups,
                                         std::vector<std::string>* out_tags) {
    if (out_tags == nullptr) return;
    for (const std::string& raw : groups) {
        std::string lower = raw;
        std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        constexpr std::string_view kPrefix1 = "mount:";
        constexpr std::string_view kPrefix2 = "gobot:mount:";
        std::string tag;
        if (lower.rfind(kPrefix2, 0) == 0 && lower.size() > kPrefix2.size()) {
            tag = lower.substr(kPrefix2.size());
        } else if (lower.rfind(kPrefix1, 0) == 0 && lower.size() > kPrefix1.size()) {
            tag = lower.substr(kPrefix1.size());
        }
        if (!tag.empty() && std::find(out_tags->begin(), out_tags->end(), tag) == out_tags->end()) {
            out_tags->push_back(std::move(tag));
        }
    }
    std::sort(out_tags->begin(), out_tags->end());
}

bool IsTerminalMountJointNode(const Joint3D* joint, bool* out_has_mounted_robot) {
    if (out_has_mounted_robot != nullptr) {
        *out_has_mounted_robot = false;
    }
    if (joint == nullptr || Robot3D::FindOwningRobot(joint) == nullptr) {
        return false;
    }
    for (std::size_t i = 0; i < joint->GetChildCount(); ++i) {
        const Node* child = joint->GetChild(static_cast<int>(i));
        if (child == nullptr || child->IsDeletedInUndo()) continue;
        if (Object::PointerCastTo<Link3D>(child) != nullptr ||
            Object::PointerCastTo<Joint3D>(child) != nullptr) {
            return false;
        }
        if (Object::PointerCastTo<Robot3D>(child) != nullptr && out_has_mounted_robot != nullptr) {
            *out_has_mounted_robot = true;
        }
    }
    return true;
}

const char* CategoryDisplayName(RoboticsAssetCategory cat) noexcept {
    switch (cat) {
        case RoboticsAssetCategory::All: return "All Assets";
        case RoboticsAssetCategory::Robot: return "Robots";
        case RoboticsAssetCategory::EndEffectorTool: return "Tools";
        case RoboticsAssetCategory::SensorAssembly: return "Sensors";
        case RoboticsAssetCategory::WorkstationScene: return "Workstations";
        case RoboticsAssetCategory::WorkpieceOrProp: return "Props";
        case RoboticsAssetCategory::Material: return "Materials";
        case RoboticsAssetCategory::Mesh: return "Meshes";
        case RoboticsAssetCategory::RobotModelSource: return "URDF / MJCF";
        case RoboticsAssetCategory::Script: return "Scripts";
        case RoboticsAssetCategory::Other: return "Other";
    }
    return "Other";
}

const char* CategoryIcon(RoboticsAssetCategory cat) noexcept {
    switch (cat) {
        case RoboticsAssetCategory::All: return ICON_MDI_VIEW_GRID;
        case RoboticsAssetCategory::Robot: return ICON_MDI_ROBOT;
        case RoboticsAssetCategory::EndEffectorTool: return ICON_MDI_WRENCH;
        case RoboticsAssetCategory::SensorAssembly: return ICON_MDI_CAMERA;
        case RoboticsAssetCategory::WorkstationScene: return ICON_MDI_PACKAGE_VARIANT;
        case RoboticsAssetCategory::WorkpieceOrProp: return ICON_MDI_CUBE_OUTLINE;
        case RoboticsAssetCategory::Material: return ICON_MDI_PALETTE;
        case RoboticsAssetCategory::Mesh: return ICON_MDI_CUBE;
        case RoboticsAssetCategory::RobotModelSource: return ICON_MDI_LINK_VARIANT;
        case RoboticsAssetCategory::Script: return ICON_MDI_LANGUAGE_PYTHON;
        case RoboticsAssetCategory::Other: return ICON_MDI_FILE_OUTLINE;
    }
    return ICON_MDI_FILE_OUTLINE;
}

const char* CategoryShortTag(const AssetMetadataEntry& e) noexcept {
    if (!e.parse_ok) {
        return "ERR";
    }
    switch (e.category) {
        case RoboticsAssetCategory::Robot: return "ROBOT";
        case RoboticsAssetCategory::EndEffectorTool: return "TOOL";
        case RoboticsAssetCategory::SensorAssembly: return "SENSOR";
        case RoboticsAssetCategory::WorkstationScene: return "CELL";
        case RoboticsAssetCategory::WorkpieceOrProp: return "PROP";
        case RoboticsAssetCategory::Material: return "MAT";
        case RoboticsAssetCategory::Mesh: return "MESH";
        case RoboticsAssetCategory::RobotModelSource:
            return e.file_kind == AssetFileKind::MjcfModel ? "MJCF" : "URDF";
        case RoboticsAssetCategory::Script: return "PY";
        case RoboticsAssetCategory::All:
        case RoboticsAssetCategory::Other:
            return "FILE";
    }
    return "FILE";
}

ImU32 CategoryAccentColorU32(RoboticsAssetCategory cat) noexcept {
    switch (cat) {
        case RoboticsAssetCategory::Robot: return IM_COL32(62, 168, 245, 255);
        case RoboticsAssetCategory::EndEffectorTool: return IM_COL32(52, 204, 146, 255);
        case RoboticsAssetCategory::SensorAssembly: return IM_COL32(176, 118, 246, 255);
        case RoboticsAssetCategory::WorkstationScene: return IM_COL32(242, 168, 56, 255);
        case RoboticsAssetCategory::WorkpieceOrProp: return IM_COL32(138, 178, 212, 255);
        case RoboticsAssetCategory::Material: return IM_COL32(236, 112, 164, 255);
        case RoboticsAssetCategory::Mesh: return IM_COL32(126, 198, 214, 255);
        case RoboticsAssetCategory::RobotModelSource: return IM_COL32(228, 142, 74, 255);
        case RoboticsAssetCategory::Script: return IM_COL32(232, 208, 78, 255);
        case RoboticsAssetCategory::All:
        case RoboticsAssetCategory::Other:
            return IM_COL32(148, 156, 168, 255);
    }
    return IM_COL32(148, 156, 168, 255);
}

const char* EntryIcon(const AssetMetadataEntry& e) noexcept {
    return e.parse_ok ? CategoryIcon(e.category) : ICON_MDI_ALERT_CIRCLE;
}

ImU32 EntryAccentColorU32(const AssetMetadataEntry& e) noexcept {
    return e.parse_ok ? CategoryAccentColorU32(e.category) : IM_COL32(236, 92, 86, 255);
}

std::string FormatByteSize(std::uint64_t bytes) {
    char buf[64];
    if (bytes < 1024u) {
        std::snprintf(buf, sizeof(buf), "%llu B", static_cast<unsigned long long>(bytes));
    } else if (bytes < 1024u * 1024u) {
        std::snprintf(buf, sizeof(buf), "%.1f KB", static_cast<double>(bytes) / 1024.0);
    } else {
        std::snprintf(buf, sizeof(buf), "%.2f MB", static_cast<double>(bytes) / (1024.0 * 1024.0));
    }
    return buf;
}

std::string BuildCardSubtitle(const AssetMetadataEntry& e) {
    if (!e.parse_ok) {
        return "Parse error";
    }
    std::ostringstream oss;
    if (e.category == RoboticsAssetCategory::Robot) {
        oss << e.actuated_dof_count << " DOF";
        if (!e.open_mount_socket_names.empty()) {
            oss << " · " << e.open_mount_socket_names.size() << " sock";
        }
    } else if (e.category == RoboticsAssetCategory::EndEffectorTool) {
        if ((e.tool_mechanism_flags & ToolMechanism_Hybrid) != 0u) {
            oss << "Hybrid";
        } else if ((e.tool_mechanism_flags & ToolMechanism_Vacuum) != 0u) {
            oss << "Vacuum";
        } else if ((e.tool_mechanism_flags & ToolMechanism_Magnetic) != 0u) {
            oss << "Magnetic";
        } else if ((e.tool_mechanism_flags & ToolMechanism_JawGripper) != 0u) {
            oss << "Jaw";
        } else {
            oss << "Tool";
        }
        if (e.attachment_pad_count > 0) {
            oss << " · " << e.attachment_pad_count << " pad";
        }
    } else if (e.category == RoboticsAssetCategory::SensorAssembly) {
        if ((e.sensor_flags & SensorCapability_StereoCamera) != 0u) {
            oss << "Stereo Cam";
        } else if ((e.sensor_flags & SensorCapability_MonoCamera) != 0u) {
            oss << "Camera";
        } else if ((e.sensor_flags & SensorCapability_TactileSensor) != 0u) {
            oss << "Tactile";
        } else {
            oss << "Sensor";
        }
    } else if (e.category == RoboticsAssetCategory::WorkstationScene) {
        oss << e.sub_scene_instance_count << " inst · " << e.robot_count << " bot";
    } else if (e.category == RoboticsAssetCategory::WorkpieceOrProp) {
        if (e.rigid_body_count > 0) {
            oss << "Rigid · " << e.collision_shape_count << " col";
        } else {
            oss << e.mesh_instance_count << " mesh";
        }
    } else {
        oss << FormatByteSize(e.file_size_bytes);
    }
    return oss.str();
}

std::string BuildToolMechanismSummary(std::uint32_t flags) {
    std::vector<const char*> parts;
    if ((flags & ToolMechanism_Hybrid) != 0u) parts.push_back("Hybrid");
    if ((flags & ToolMechanism_Vacuum) != 0u) parts.push_back("Vacuum");
    if ((flags & ToolMechanism_Magnetic) != 0u) parts.push_back("Magnetic");
    if ((flags & ToolMechanism_JawGripper) != 0u) parts.push_back("Jaw Gripper");
    if ((flags & ToolMechanism_Custom) != 0u) parts.push_back("Custom");
    std::string out;
    for (std::size_t i = 0; i < parts.size(); ++i) {
        if (i > 0) out += ", ";
        out += parts[i];
    }
    return out.empty() ? "None" : out;
}

std::string BuildSensorSummary(std::uint32_t flags) {
    std::vector<const char*> parts;
    if ((flags & SensorCapability_StereoCamera) != 0u) parts.push_back("Stereo Camera");
    if ((flags & SensorCapability_MonoCamera) != 0u) parts.push_back("Mono Camera");
    if ((flags & SensorCapability_AttachmentPad) != 0u) parts.push_back("AttachmentPad");
    if ((flags & SensorCapability_TactileSensor) != 0u) parts.push_back("Tactile");
    if ((flags & SensorCapability_OtherSensor) != 0u) parts.push_back("Sensor");
    std::string out;
    for (std::size_t i = 0; i < parts.size(); ++i) {
        if (i > 0) out += ", ";
        out += parts[i];
    }
    return out.empty() ? "None" : out;
}

std::string TruncateLabelForWidth(const std::string& text, float max_width) {
    if (max_width <= 8.0f || text.empty()) {
        return text;
    }
    if (ImGui::CalcTextSize(text.c_str()).x <= max_width) {
        return text;
    }
    const char* ellipsis = "...";
    const float ellipsis_w = ImGui::CalcTextSize(ellipsis).x;
    if (max_width <= ellipsis_w) {
        return ellipsis;
    }
    std::size_t lo = 0;
    std::size_t hi = text.size();
    while (lo < hi) {
        const std::size_t mid = lo + (hi - lo + 1u) / 2u;
        const float w = ImGui::CalcTextSize(text.c_str(), text.c_str() + mid).x;
        if (w + ellipsis_w <= max_width) {
            lo = mid;
        } else {
            hi = mid - 1u;
        }
    }
    return text.substr(0, lo) + ellipsis;
}

} // namespace

AssetBrowserPanel::AssetBrowserPanel()
        : thumbnail_service_(std::make_unique<AssetThumbnailService>()) {
    SetName("AssetBrowserPanel");
    SetImGuiWindow(ICON_MDI_VIEW_GRID " Asset Browser", "asset_browser");
    SetImGuiWindowSize(Vector2f(920, 320), ImGuiCond_FirstUseEver);
    // Prioritize visual robotics assets (robots, tools, scenes, meshes) on the first screen
    // while keeping scripts and config files fully accessible (S2.4.7e e2).
    query_.sort_field = AssetSortField::VisualFirst;
    SyncProjectRootFromSettings();
}

AssetBrowserPanel::~AssetBrowserPanel() {
    index_worker_.InvalidatePendingResults();
    if (thumbnail_service_) {
        thumbnail_service_->ReleaseGpuResources();
        thumbnail_service_.reset();
    }
}

void AssetBrowserPanel::NotificationCallBack(NotificationType notification) {
    if (notification == NotificationType::PreDelete) {
        index_worker_.InvalidatePendingResults();
        if (thumbnail_service_) {
            thumbnail_service_->ReleaseGpuResources();
            thumbnail_service_.reset();
        }
    }
}

void AssetBrowserPanel::ReconfigureThumbnailService(AssetThumbnailServiceOptions options) {
    if (thumbnail_service_) {
        thumbnail_service_->ReleaseGpuResources();
    }
    thumbnail_service_ = std::make_unique<AssetThumbnailService>(std::move(options));
    if (!active_project_root_.empty()) {
        thumbnail_service_->SetProjectRoot(active_project_root_);
    }
    force_epoch_refresh_ = true;
}

void AssetBrowserPanel::SyncProjectRootFromSettings() {
    if (!ProjectSettings::HasInstance()) {
        return;
    }
    auto* settings = ProjectSettings::GetInstance();
    if (settings == nullptr) {
        return;
    }
    const std::string proj = settings->GetProjectPath();
    if (!proj.empty() && proj != active_project_root_) {
        NotifyProjectChanged(proj);
    }
}

void AssetBrowserPanel::NotifyProjectChanged(const std::string& project_root) {
    active_project_root_ = project_root;
    query_.directory_prefix.clear();
    selected_res_path_.clear();
    snapshot_.reset();
    filtered_indices_.clear();
    last_rendered_item_rects_.clear();
    cached_snapshot_generation_ = 0;
    filter_dirty_ = true;
    force_epoch_refresh_ = true;

    if (thumbnail_service_) {
        thumbnail_service_->SetProjectRoot(active_project_root_);
    }
    if (!active_project_root_.empty()) {
        AssetIndexScanOptions opts;
        opts.include_hidden_files = query_.include_hidden;
        index_worker_.RequestScan(active_project_root_, std::move(opts), nullptr);
    } else {
        index_worker_.CancelActiveScan();
    }
}

void AssetBrowserPanel::RefreshIndex(bool force_reparse) {
    SyncProjectRootFromSettings();
    if (active_project_root_.empty()) {
        return;
    }
    AssetIndexScanOptions opts;
    opts.include_hidden_files = query_.include_hidden;
    opts.force_reparse = force_reparse;
    index_worker_.RequestScan(active_project_root_, std::move(opts), snapshot_);
}

void AssetBrowserPanel::NotifyAssetModified(const std::string& res_path) {
    const std::string norm = ProjectAssetIndex::NormalizeResPath(res_path);
    if (!norm.empty()) {
        SceneAuthoring::InvalidateAssetCache();
        if (thumbnail_service_) {
            thumbnail_service_->InvalidateAsset(norm);
            // Recursively invalidate transitive reverse dependents (e.g. Mesh -> Tool -> Robot -> Workstation)
            // so studio thumbnails reflect updated sub-assemblies at every nesting depth.
            if (snapshot_) {
                for (const std::string& rev : snapshot_->GetTransitiveReverseAssetReferences(norm)) {
                    thumbnail_service_->InvalidateAsset(rev);
                }
            }
        }
    }
    RefreshIndex(/*force_reparse=*/false);
}

void AssetBrowserPanel::SetSearchText(std::string text) {
    if (query_.search_text == text) return;
    query_.search_text = std::move(text);
    search_buffer_ = query_.search_text;
    filter_dirty_ = true;
    force_epoch_refresh_ = true;
}

void AssetBrowserPanel::SetCategoryFilter(RoboticsAssetCategory category) {
    if (query_.category == category && !favorites_only_) return;
    query_.category = category;
    favorites_only_ = false;
    filter_dirty_ = true;
    force_epoch_refresh_ = true;
}

void AssetBrowserPanel::SetSortField(AssetSortField sort_field) {
    if (query_.sort_field == sort_field) return;
    query_.sort_field = sort_field;
    filter_dirty_ = true;
    force_epoch_refresh_ = true;
}

void AssetBrowserPanel::SetDirectoryFilter(std::string directory_res_path) {
    std::string norm = directory_res_path.empty()
            ? std::string()
            : ProjectAssetIndex::NormalizeResPath(directory_res_path);
    if (norm == "res://") {
        norm.clear();
    }
    if (query_.directory_prefix == norm) return;
    query_.directory_prefix = std::move(norm);
    filter_dirty_ = true;
    force_epoch_refresh_ = true;
}

void AssetBrowserPanel::SetOnlyCompatibleWithSelection(bool enable) {
    if (query_.only_compatible_with_selection == enable) return;
    query_.only_compatible_with_selection = enable;
    filter_dirty_ = true;
    force_epoch_refresh_ = true;
}

void AssetBrowserPanel::SetShowInternalSidecars(bool show) {
    if (query_.include_internal_sidecars == show) return;
    query_.include_internal_sidecars = show;
    filter_dirty_ = true;
    force_epoch_refresh_ = true;
}

void AssetBrowserPanel::SetToolMechanismMask(std::uint32_t mask) {
    if (query_.required_tool_mechanism_mask == mask) return;
    query_.required_tool_mechanism_mask = mask;
    filter_dirty_ = true;
    force_epoch_refresh_ = true;
}

void AssetBrowserPanel::SetSensorMask(std::uint32_t mask) {
    if (query_.required_sensor_mask == mask) return;
    query_.required_sensor_mask = mask;
    filter_dirty_ = true;
    force_epoch_refresh_ = true;
}

void AssetBrowserPanel::SetOnlyMountableTools(bool enable) {
    if (query_.only_mountable_tools == enable) return;
    query_.only_mountable_tools = enable;
    filter_dirty_ = true;
    force_epoch_refresh_ = true;
}

void AssetBrowserPanel::SetFavoritesOnly(bool enable) {
    if (favorites_only_ == enable) return;
    favorites_only_ = enable;
    if (favorites_only_) {
        query_.category = RoboticsAssetCategory::All;
    }
    filter_dirty_ = true;
    force_epoch_refresh_ = true;
}

void AssetBrowserPanel::SetFavorite(const std::string& res_path, bool favorite) {
    const std::string norm = ProjectAssetIndex::NormalizeResPath(res_path);
    if (norm.empty()) return;
    if (favorite) {
        favorite_paths_.insert(norm);
    } else {
        favorite_paths_.erase(norm);
    }
    if (favorites_only_) {
        filter_dirty_ = true;
        force_epoch_refresh_ = true;
    }
}

void AssetBrowserPanel::ToggleFavorite(const std::string& res_path) {
    const std::string norm = ProjectAssetIndex::NormalizeResPath(res_path);
    if (norm.empty()) return;
    if (favorite_paths_.count(norm) > 0u) {
        favorite_paths_.erase(norm);
    } else {
        favorite_paths_.insert(norm);
    }
    if (favorites_only_) {
        filter_dirty_ = true;
        force_epoch_refresh_ = true;
    }
}

bool AssetBrowserPanel::IsFavorite(std::string_view res_path) const {
    return favorite_paths_.count(ProjectAssetIndex::NormalizeResPath(res_path)) > 0u;
}

void AssetBrowserPanel::SetTileSize(float size_px) noexcept {
    tile_size_ = std::clamp(size_px, 64.0f, 160.0f);
}

void AssetBrowserPanel::SetSelectedAssetPath(const std::string& res_path) {
    selected_res_path_ = ProjectAssetIndex::NormalizeResPath(res_path);
}

bool AssetBrowserPanel::PollIndexSnapshot() {
    auto completed = index_worker_.PollCompletedSnapshot();
    if (!completed.has_value()) {
        return false;
    }
    const auto prev_snapshot = snapshot_;
    snapshot_ = std::move(*completed);
    cached_snapshot_generation_ = snapshot_ ? snapshot_->generation : 0;
    filter_dirty_ = true;
    force_epoch_refresh_ = true;

    if (prev_snapshot && prev_snapshot->ok &&
        snapshot_ && snapshot_->ok &&
        prev_snapshot->project_root == snapshot_->project_root) {
        const AssetIndexDiff diff =
                ProjectAssetIndex::DiffSnapshots(prev_snapshot.get(), snapshot_.get());
        if (!diff.affected_paths.empty() || snapshot_->forced_reparse) {
            SceneAuthoring::InvalidateAssetCache();
        }
        if (thumbnail_service_) {
            if (snapshot_->forced_reparse) {
                std::unordered_set<std::string> to_invalidate(
                        diff.affected_paths.begin(), diff.affected_paths.end());
                for (const auto& entry : snapshot_->entries) {
                    to_invalidate.insert(entry.res_path);
                }
                for (const std::string& path : to_invalidate) {
                    thumbnail_service_->InvalidateAsset(path);
                }
            } else if (!diff.affected_paths.empty()) {
                for (const std::string& path : diff.affected_paths) {
                    thumbnail_service_->InvalidateAsset(path);
                }
            }
        }
    }
    return true;
}

bool AssetBrowserPanel::WaitForIndexIdleForTesting(std::chrono::milliseconds timeout) {
    const bool idle = index_worker_.WaitForIdleForTesting(timeout);
    PollIndexSnapshot();
    RefreshSelectionContextAndQuery();
    return idle;
}

bool AssetBrowserPanel::WaitForThumbnailsIdleForTesting(std::chrono::milliseconds timeout) {
    return thumbnail_service_ ? thumbnail_service_->WaitForWorkerIdleForTesting(timeout) : true;
}

bool AssetBrowserPanel::TryGetLastRenderedItemRect(const std::string& res_path,
                                                   float* out_min_x,
                                                   float* out_min_y,
                                                   float* out_max_x,
                                                   float* out_max_y) const {
    const std::string norm = ProjectAssetIndex::NormalizeResPath(res_path);
    const auto it = last_rendered_item_rects_.find(norm);
    if (it == last_rendered_item_rects_.end()) {
        return false;
    }
    if (out_min_x != nullptr) *out_min_x = it->second.min_x;
    if (out_min_y != nullptr) *out_min_y = it->second.min_y;
    if (out_max_x != nullptr) *out_max_x = it->second.max_x;
    if (out_max_y != nullptr) *out_max_y = it->second.max_y;
    return true;
}

void AssetBrowserPanel::RecordTickDurationMs(double duration_ms) {
    constexpr std::size_t kMaxSamples = 2048u;
    if (tick_duration_samples_ms_.size() >= kMaxSamples) {
        tick_duration_samples_ms_.erase(tick_duration_samples_ms_.begin());
    }
    tick_duration_samples_ms_.push_back(duration_ms);
}

AssetBrowserTickTimingStats AssetBrowserPanel::GetMainThreadTickTimingStats() const {
    AssetBrowserTickTimingStats st;
    if (tick_duration_samples_ms_.empty()) {
        return st;
    }
    std::vector<double> sorted = tick_duration_samples_ms_;
    std::sort(sorted.begin(), sorted.end());
    st.sample_count = sorted.size();
    auto pct = [&](double p) -> double {
        const std::size_t idx = std::min(
                sorted.size() - 1u,
                static_cast<std::size_t>(std::ceil(p * static_cast<double>(sorted.size())) - 1.0));
        return sorted[idx];
    };
    st.p50_ms = pct(0.50);
    st.p95_ms = pct(0.95);
    st.p99_ms = pct(0.99);
    st.max_ms = sorted.back();
    return st;
}

void AssetBrowserPanel::ResetMainThreadTickTimingStats() {
    tick_duration_samples_ms_.clear();
}

bool AssetBrowserPanel::CanRequestThumbnail(const AssetMetadataEntry& entry) {
    if (!entry.parse_ok) {
        return false;
    }
    switch (entry.file_kind) {
        case AssetFileKind::SceneJscn:
        case AssetFileKind::UrdfModel:
        case AssetFileKind::MjcfModel:
        case AssetFileKind::Mesh:
        case AssetFileKind::ImageTexture:
            return true;
        case AssetFileKind::ResourceJres:
            return ProjectAssetIndex::IsMaterialResourceType(entry.root_type);
        case AssetFileKind::Unknown:
        case AssetFileKind::PythonScript:
        case AssetFileKind::Shader:
        case AssetFileKind::Other:
            return false;
    }
    return false;
}

const char* AssetBrowserPanel::DragDropPayloadTypeForEntry(const AssetMetadataEntry& entry) noexcept {
    if (!entry.parse_ok) {
        return "AssetFile";
    }
    switch (entry.file_kind) {
        case AssetFileKind::SceneJscn:
            return "GobotSceneResource";
        case AssetFileKind::Mesh:
            return "GobotMeshResource";
        case AssetFileKind::ResourceJres:
            if (entry.default_drop_behavior == AssetDropBehavior::ApplyMaterialResource) {
                return "GobotMaterialResource";
            }
            return "AssetFile";
        case AssetFileKind::UrdfModel:
        case AssetFileKind::MjcfModel:
            return "GobotRobotModelResource";
        case AssetFileKind::PythonScript:
            return "GobotPythonScriptResource";
        case AssetFileKind::ImageTexture:
        case AssetFileKind::Shader:
        case AssetFileKind::Other:
        case AssetFileKind::Unknown:
            return "AssetFile";
    }
    return "AssetFile";
}

bool AssetBrowserPanel::IsAssetDragSupported(const AssetMetadataEntry& entry,
                                             std::string* out_disabled_reason) {
    if (!entry.parse_ok) {
        if (out_disabled_reason != nullptr) {
            *out_disabled_reason = entry.parse_error.empty()
                    ? "This asset failed to parse and cannot be used."
                    : ("Invalid asset: " + entry.parse_error);
        }
        return false;
    }
    if (entry.file_kind == AssetFileKind::MjcfModel &&
        !ResourceFormatLoaderMJCF::IsMuJoCoAvailable()) {
        if (out_disabled_reason != nullptr) {
            *out_disabled_reason =
                    "MJCF import is unavailable (reconfigure with -DGOB_BUILD_MUJOCO=ON).";
        }
        return false;
    }
    if (entry.default_drop_behavior == AssetDropBehavior::None &&
        entry.file_kind != AssetFileKind::PythonScript) {
        if (out_disabled_reason != nullptr) {
            *out_disabled_reason = "This asset type does not support scene drag-and-drop.";
        }
        return false;
    }
    return true;
}

AssetSelectionContext AssetBrowserPanel::BuildSelectionContextFromEditor(const Editor* editor) {
    AssetSelectionContext ctx;
    if (editor == nullptr) {
        return ctx;
    }
    ctx.owner_scene_path =
            (editor->GetEngineContext() != nullptr && !editor->GetEngineContext()->GetSceneSourcePath().empty())
                    ? editor->GetEngineContext()->GetSceneSourcePath()
                    : editor->GetCurrentScenePath();
    ctx.owner_scene_path = ProjectAssetIndex::NormalizeResPath(ctx.owner_scene_path);

    const Node* sel = editor->GetSelected();
    const Node* root = editor->GetEditedSceneRoot();
    if (sel == nullptr || root == nullptr || sel->IsDeletedInUndo()) {
        return ctx;
    }
    ctx.has_selection = true;

    for (const Node* anc = sel->GetParent(); anc != nullptr; anc = anc->GetParent()) {
        if (anc->GetSceneInstance().IsValid()) {
            const std::string p = ProjectAssetIndex::NormalizeResPath(anc->GetSceneInstance()->GetPath());
            if (!p.empty() && std::find(ctx.enclosing_scene_paths.begin(),
                                        ctx.enclosing_scene_paths.end(), p) == ctx.enclosing_scene_paths.end()) {
                ctx.enclosing_scene_paths.push_back(p);
            }
        }
        if (anc == root) break;
    }

    if (const auto* joint = Object::PointerCastTo<Joint3D>(sel)) {
        bool has_mounted = false;
        if (IsTerminalMountJointNode(joint, &has_mounted)) {
            ctx.selected_is_mount_joint = true;
            ctx.selected_joint_has_mounted_robot = has_mounted;
            ExtractMountInterfaceTagsFromGroups(joint->GetGroups(), &ctx.required_mount_interface_tags);
        }
    }

    if (sel->GetSceneInstance().IsValid() && !Node::IsInheritedSceneInstanceNode(sel, root)) {
        ctx.selected_is_scene_instance = true;
        ctx.selected_instance_source_scene =
                ProjectAssetIndex::NormalizeResPath(sel->GetSceneInstance()->GetPath());
        if (Object::PointerCastTo<Robot3D>(sel) != nullptr) {
            if (const auto* parent_joint = Object::PointerCastTo<Joint3D>(sel->GetParent())) {
                ctx.selected_is_mounted_tool_instance = true;
                ExtractMountInterfaceTagsFromGroups(
                        parent_joint->GetGroups(), &ctx.required_mount_interface_tags);
            }
        }
    }

    return ctx;
}

void AssetBrowserPanel::RefreshSelectionContextAndQuery() {
    selection_context_ = BuildSelectionContextFromEditor(Editor::GetInstanceOrNull());
    const std::uint64_t sig = ComputeSelectionSignature(selection_context_);
    if (sig != cached_selection_signature_) {
        cached_selection_signature_ = sig;
        query_.selection_context = selection_context_;
        if (query_.only_compatible_with_selection) {
            filter_dirty_ = true;
            force_epoch_refresh_ = true;
        }
    }
    if (filter_dirty_) {
        RebuildFilteredEntries();
    }
}

void AssetBrowserPanel::RebuildFilteredEntries() {
    filter_dirty_ = false;
    filtered_indices_.clear();
    if (!snapshot_) {
        return;
    }
    query_.selection_context = selection_context_;
    std::vector<std::size_t> matched = snapshot_->Query(query_);
    if (favorites_only_) {
        filtered_indices_.reserve(matched.size());
        for (std::size_t idx : matched) {
            if (favorite_paths_.count(snapshot_->entries[idx].res_path) > 0u) {
                filtered_indices_.push_back(idx);
            }
        }
    } else {
        filtered_indices_ = std::move(matched);
    }
}

void AssetBrowserPanel::DrawToolbar(AssetBrowserResponsiveTier tier, bool effective_details_open) {
    const auto worker_status = index_worker_.GetStatus();
    const Editor* editor = Editor::GetInstanceOrNull();
    const float ui_scale = editor != nullptr
                                   ? editor->GetEffectiveUIScale()
                                   : std::clamp(ImGui::GetFontSize() / 18.0f, 0.75f, 4.0f);
    const ImGuiStyle& style = ImGui::GetStyle();
    const float avail_row_w = std::max(1.0f, ImGui::GetContentRegionAvail().x);
    const float row_start_x = ImGui::GetCursorScreenPos().x;
    const float row_right_x = row_start_x + avail_row_w;
    last_toolbar_overflow_x_ = 0.0f;
    auto record_toolbar_overflow = [&]() {
        const float overflow = ImGui::GetItemRectMax().x - row_right_x;
        if (overflow > last_toolbar_overflow_x_) {
            last_toolbar_overflow_x_ = overflow;
        }
    };
    auto calc_btn_w = [&](const char* label) -> float {
        return ImGui::CalcTextSize(label, nullptr, true).x + style.FramePadding.x * 2.0f;
    };
    auto calc_chk_w = [&](const char* label) -> float {
        return ImGui::GetFrameHeight() + style.ItemInnerSpacing.x + ImGui::CalcTextSize(label, nullptr, true).x;
    };
    auto same_line_or_wrap = [&](float next_item_w) {
        const float spacing_x = style.ItemSpacing.x;
        const float cur_right = ImGui::GetItemRectMax().x;
        if (cur_right > row_start_x && cur_right + spacing_x + next_item_w <= row_right_x) {
            ImGui::SameLine();
        }
    };

    float leading_w = 0.0f;
    if (tier == AssetBrowserResponsiveTier::Compact) {
        const char* folders_label = ICON_MDI_FOLDER_OUTLINE " Folders##CompactFoldersBtn";
        if (ImGui::Button(folders_label)) {
            ImGui::OpenPopup("##CompactFoldersPopup");
        }
        record_toolbar_overflow();
        leading_w += calc_btn_w(folders_label) + style.ItemSpacing.x;
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Browse asset categories and project folders");
        }
        if (ImGui::BeginPopup("##CompactFoldersPopup")) {
            ImGui::BeginChild("##CompactFoldersPopupChild",
                              ImVec2(230.0f * ui_scale, 300.0f * ui_scale),
                              false);
            DrawCategoryAndDirectoryPane(220.0f * ui_scale);
            ImGui::EndChild();
            ImGui::EndPopup();
        }
        ImGui::SameLine();
    }

    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(ICON_MDI_MAGNIFY);
    ImGui::SameLine(0.0f, 4.0f * ui_scale);
    const float icon_reserve = leading_w + ImGui::CalcTextSize(ICON_MDI_MAGNIFY).x + 6.0f * ui_scale +
                               (!search_buffer_.empty() ? (calc_btn_w(ICON_MDI_CLOSE) + 4.0f * ui_scale) : 0.0f);
    const float max_search_w = std::max(72.0f, avail_row_w - icon_reserve);
    const float search_w = (tier == AssetBrowserResponsiveTier::Compact)
                                   ? std::clamp(avail_row_w * 0.16f, std::min(76.0f * ui_scale, max_search_w),
                                                std::min(104.0f * ui_scale, max_search_w))
                                   : std::clamp(avail_row_w * 0.26f, std::min(120.0f * ui_scale, max_search_w),
                                                std::min(240.0f * ui_scale, max_search_w));
    ImGui::SetNextItemWidth(search_w);
    const char* search_hint = (search_w >= 215.0f * ui_scale)
            ? "Search name, label, group, tag..."
            : "Search assets...";
    if (ImGui::InputTextWithHint("##AssetSearch", search_hint, &search_buffer_)) {
        if (query_.search_text != search_buffer_) {
            query_.search_text = search_buffer_;
            filter_dirty_ = true;
            force_epoch_refresh_ = true;
        }
    }
    record_toolbar_overflow();
    if (!search_buffer_.empty()) {
        ImGui::SameLine(0.0f, 2.0f * ui_scale);
        if (ImGui::SmallButton(ICON_MDI_CLOSE "##ClearAssetSearch")) {
            SetSearchText({});
        }
        record_toolbar_overflow();
    }

    const char* type_filter_label = ICON_MDI_FILTER " Type##AssetTypeFilterBtn";
    same_line_or_wrap(calc_btn_w(type_filter_label));
    const bool has_advanced_filter =
            query_.required_tool_mechanism_mask != ToolMechanism_None ||
            query_.required_sensor_mask != SensorCapability_None ||
            query_.only_mountable_tools ||
            query_.only_with_open_mount_sockets ||
            query_.include_internal_sidecars;
    if (has_advanced_filter) {
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.44f, 0.72f, 1.0f));
    }
    if (ImGui::Button(type_filter_label)) {
        ImGui::OpenPopup("##AssetTypeFilterPopup");
    }
    record_toolbar_overflow();
    if (has_advanced_filter) {
        ImGui::PopStyleColor();
    }

    if (ImGui::BeginPopup("##AssetTypeFilterPopup")) {
        ImGui::TextDisabled("Tool Mechanism");
        auto mech_flag = [&](const char* label, std::uint32_t bit) {
            bool on = (query_.required_tool_mechanism_mask & bit) != 0u;
            if (ImGui::Checkbox(label, &on)) {
                if (on) query_.required_tool_mechanism_mask |= bit;
                else query_.required_tool_mechanism_mask &= ~bit;
                filter_dirty_ = true;
                force_epoch_refresh_ = true;
            }
        };
        mech_flag("Vacuum Pad", ToolMechanism_Vacuum);
        mech_flag("Magnetic Pad", ToolMechanism_Magnetic);
        mech_flag("Jaw Gripper", ToolMechanism_JawGripper);
        mech_flag("Hybrid (Pad + Jaw)", ToolMechanism_Hybrid);

        ImGui::Separator();
        ImGui::TextDisabled("Sensors");
        auto sensor_flag = [&](const char* label, std::uint32_t bit) {
            bool on = (query_.required_sensor_mask & bit) != 0u;
            if (ImGui::Checkbox(label, &on)) {
                if (on) query_.required_sensor_mask |= bit;
                else query_.required_sensor_mask &= ~bit;
                filter_dirty_ = true;
                force_epoch_refresh_ = true;
            }
        };
        sensor_flag("Mono Camera", SensorCapability_MonoCamera);
        sensor_flag("Stereo Camera", SensorCapability_StereoCamera);
        sensor_flag("AttachmentPad", SensorCapability_AttachmentPad);
        sensor_flag("Tactile Sensor", SensorCapability_TactileSensor);

        ImGui::Separator();
        ImGui::TextDisabled("Mount & Visibility");
        bool mountable = query_.only_mountable_tools;
        if (ImGui::Checkbox("Mountable Tools Only", &mountable)) {
            SetOnlyMountableTools(mountable);
        }
        bool open_socks = query_.only_with_open_mount_sockets;
        if (ImGui::Checkbox("Has Open Mount Sockets", &open_socks)) {
            query_.only_with_open_mount_sockets = open_socks;
            filter_dirty_ = true;
            force_epoch_refresh_ = true;
        }
        bool sidecars = query_.include_internal_sidecars;
        if (ImGui::Checkbox("Show Internal Sidecars (*.meshes)", &sidecars)) {
            SetShowInternalSidecars(sidecars);
        }

        ImGui::Separator();
        ImGui::TextDisabled("Sort Order");
        static constexpr const char* kSortLabels[] = {
                "Visual Assets First",
                "Name (A-Z)",
                "Name (Z-A)",
                "Category",
                "Size",
                "Modified",
        };
        static constexpr AssetSortField kSortValues[] = {
                AssetSortField::VisualFirst,
                AssetSortField::NameAsc,
                AssetSortField::NameDesc,
                AssetSortField::CategoryAsc,
                AssetSortField::SizeDesc,
                AssetSortField::ModifiedDesc,
        };
        int sort_idx = 0;
        for (int si = 0; si < 6; ++si) {
            if (kSortValues[si] == query_.sort_field) {
                sort_idx = si;
                break;
            }
        }
        ImGui::SetNextItemWidth(175.0f * ui_scale);
        if (ImGui::Combo("##AssetSort", &sort_idx, kSortLabels, 6)) {
            SetSortField(kSortValues[std::clamp(sort_idx, 0, 5)]);
        }

        ImGui::Separator();
        if (ImGui::Button("Reset Filters")) {
            query_.required_tool_mechanism_mask = ToolMechanism_None;
            query_.required_sensor_mask = SensorCapability_None;
            query_.only_mountable_tools = false;
            query_.only_with_open_mount_sockets = false;
            query_.include_internal_sidecars = false;
            query_.sort_field = AssetSortField::VisualFirst;
            filter_dirty_ = true;
            force_epoch_refresh_ = true;
        }
        ImGui::EndPopup();
    }

    same_line_or_wrap(calc_chk_w("Compatible"));
    bool compat = query_.only_compatible_with_selection;
    if (ImGui::Checkbox("Compatible", &compat)) {
        SetOnlyCompatibleWithSelection(compat);
    }
    record_toolbar_overflow();
    if (ImGui::IsItemHovered()) {
        if (selection_context_.selected_is_mount_joint) {
            ImGui::SetTooltip("Filter tools mountable on the selected terminal Joint3D.");
        } else if (selection_context_.selected_is_mounted_tool_instance) {
            ImGui::SetTooltip("Filter tools that can replace the selected mounted tool instance.");
        } else if (selection_context_.selected_is_scene_instance) {
            ImGui::SetTooltip("Filter scenes that can replace the selected scene instance.");
        } else {
            ImGui::SetTooltip("Select a terminal mount Joint3D or scene instance in SceneTree to filter compatible assets.");
        }
    }

    const char* view_toggle_label = view_mode_ == ViewMode::Grid
                                            ? (ICON_MDI_VIEW_GRID " Grid##AssetViewToggle")
                                            : (ICON_MDI_VIEW_LIST " List##AssetViewToggle");
    same_line_or_wrap(calc_btn_w(view_toggle_label));
    if (ImGui::Button(view_toggle_label)) {
        view_mode_ = (view_mode_ == ViewMode::Grid) ? ViewMode::List : ViewMode::Grid;
    }
    record_toolbar_overflow();

    if (view_mode_ == ViewMode::Grid && tier != AssetBrowserResponsiveTier::Compact) {
        const float slider_w = std::clamp(76.0f * ui_scale, 76.0f, 132.0f);
        same_line_or_wrap(slider_w);
        ImGui::SetNextItemWidth(slider_w);
        ImGui::SliderFloat("##AssetTileSize", &tile_size_, 64.0f, 160.0f, "%.0fpx");
        record_toolbar_overflow();
    }

    const char* refresh_label = ICON_MDI_REFRESH "##AssetRefreshBtn";
    same_line_or_wrap(calc_btn_w(refresh_label));
    if (ImGui::Button(refresh_label)) {
        RefreshIndex(/*force_reparse=*/ImGui::GetIO().KeyShift);
    }
    record_toolbar_overflow();
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Refresh project asset index & invalidate changed thumbnails\n(Shift+Click to force full reparse)");
    }

    const char* details_label =
            (tier == AssetBrowserResponsiveTier::Compact)
                    ? (effective_details_open ? (ICON_MDI_CHEVRON_RIGHT "##ToggleDetails")
                                              : (ICON_MDI_CHEVRON_LEFT "##ToggleDetails"))
                    : (effective_details_open ? (ICON_MDI_CHEVRON_RIGHT " Details##ToggleDetails")
                                              : (ICON_MDI_CHEVRON_LEFT " Details##ToggleDetails"));
    same_line_or_wrap(calc_btn_w(details_label));
    if (ImGui::Button(details_label)) {
        if (tier == AssetBrowserResponsiveTier::Wide) {
            show_details_drawer_ = !show_details_drawer_;
        } else {
            narrow_details_drawer_open_ = !narrow_details_drawer_open_;
        }
    }
    record_toolbar_overflow();
    if (tier == AssetBrowserResponsiveTier::Compact && ImGui::IsItemHovered()) {
        ImGui::SetTooltip(effective_details_open ? "Hide Asset Details drawer"
                                                 : "Show Asset Details drawer");
    }

    char status_buf[64] = {};
    if (worker_status.running) {
        std::snprintf(status_buf, sizeof(status_buf), "Indexing %zu/%zu...",
                      worker_status.scanned_count, worker_status.total_count);
    } else if (snapshot_) {
        std::snprintf(status_buf, sizeof(status_buf), "%zu / %zu",
                      filtered_indices_.size(), snapshot_->entries.size());
    }
    if (status_buf[0] != '\0') {
        same_line_or_wrap(ImGui::CalcTextSize(status_buf).x);
        ImGui::TextDisabled("%s", status_buf);
        record_toolbar_overflow();
    }
}

void AssetBrowserPanel::DrawCategoryAndDirectoryPane(float pane_width) {
    ImGui::BeginChild("##AssetBrowserLeftPane", ImVec2(pane_width, 0.0f), true);
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(4.0f, 2.0f));

    std::unordered_map<RoboticsAssetCategory, std::size_t> counts;
    std::size_t total_visible = 0;
    std::size_t fav_visible = 0;
    if (snapshot_) {
        for (const auto& e : snapshot_->entries) {
            if (!query_.include_hidden && e.is_hidden) continue;
            if (!query_.include_internal_sidecars && e.is_internal_sidecar) continue;
            ++total_visible;
            ++counts[e.category];
            if (favorite_paths_.count(e.res_path) > 0u) {
                ++fav_visible;
            }
        }
    }

    const RoboticsAssetCategory kSidebarCategories[] = {
            RoboticsAssetCategory::All,
            RoboticsAssetCategory::Robot,
            RoboticsAssetCategory::EndEffectorTool,
            RoboticsAssetCategory::SensorAssembly,
            RoboticsAssetCategory::WorkstationScene,
            RoboticsAssetCategory::WorkpieceOrProp,
            RoboticsAssetCategory::Material,
            RoboticsAssetCategory::Mesh,
            RoboticsAssetCategory::RobotModelSource,
    };

    for (RoboticsAssetCategory cat : kSidebarCategories) {
        const bool selected = (!favorites_only_ && query_.category == cat);
        const std::size_t n = (cat == RoboticsAssetCategory::All) ? total_visible : counts[cat];
        char label[128];
        std::snprintf(label, sizeof(label), "%s %s (%zu)##Cat_%d",
                      CategoryIcon(cat), CategoryDisplayName(cat), n, static_cast<int>(cat));
        if (ImGui::Selectable(label, selected)) {
            SetCategoryFilter(cat);
        }
    }

    {
        char fav_label[128];
        std::snprintf(fav_label, sizeof(fav_label), "%s Favorites (%zu)##Cat_Favorites",
                      ICON_MDI_STAR, fav_visible);
        if (ImGui::Selectable(fav_label, favorites_only_)) {
            SetFavoritesOnly(true);
        }
    }

    ImGui::Separator();
    ImGui::TextDisabled("Folders");
    if (snapshot_ && !snapshot_->directories.empty()) {
        DrawDirectoryNodeRecursive(*snapshot_, 0);
    } else {
        ImGui::TextDisabled("(No project)");
    }

    ImGui::PopStyleVar();
    ImGui::EndChild();
}

void AssetBrowserPanel::DrawDirectoryNodeRecursive(const AssetIndexSnapshot& snap, int dir_index) {
    if (dir_index < 0 || static_cast<std::size_t>(dir_index) >= snap.directories.size()) {
        return;
    }
    const AssetDirectoryNode& dir = snap.directories[static_cast<std::size_t>(dir_index)];
    if (dir_index != 0) {
        if (!query_.include_hidden && dir.is_hidden) return;
        if (!query_.include_internal_sidecars && dir.is_internal_sidecar_dir) return;
    }

    const std::string active_dir = query_.directory_prefix.empty() ? "res://" : query_.directory_prefix;
    const bool is_selected = (dir.res_path == active_dir);

    std::vector<int> visible_children;
    for (int child_idx : dir.child_dir_indices) {
        const auto& child = snap.directories[static_cast<std::size_t>(child_idx)];
        if (!query_.include_hidden && child.is_hidden) continue;
        if (!query_.include_internal_sidecars && child.is_internal_sidecar_dir) continue;
        visible_children.push_back(child_idx);
    }

    ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_OpenOnArrow | ImGuiTreeNodeFlags_SpanAvailWidth;
    if (is_selected) flags |= ImGuiTreeNodeFlags_Selected;
    if (visible_children.empty()) flags |= ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen;
    if (dir_index == 0) flags |= ImGuiTreeNodeFlags_DefaultOpen;

    ImGui::PushID(dir_index);
    const std::size_t shown_count = query_.include_internal_sidecars
            ? dir.recursive_asset_count
            : dir.recursive_visible_asset_count;
    char label[256];
    std::snprintf(label, sizeof(label), "%s %s (%zu)",
                  is_selected ? ICON_MDI_FOLDER_OPEN : ICON_MDI_FOLDER,
                  dir.name.c_str(),
                  shown_count);
    const bool open = ImGui::TreeNodeEx("##DirNode", flags, "%s", label);
    if (ImGui::IsItemClicked() && !ImGui::IsItemToggledOpen()) {
        SetDirectoryFilter(dir.res_path);
    }
    if (open && !visible_children.empty()) {
        for (int child_idx : visible_children) {
            DrawDirectoryNodeRecursive(snap, child_idx);
        }
        ImGui::TreePop();
    }
    ImGui::PopID();
}

void AssetBrowserPanel::EmitAssetDragSource(const AssetMetadataEntry& entry,
                                            const AssetThumbnailView& thumb) {
    std::string disabled_reason;
    if (!IsAssetDragSupported(entry, &disabled_reason)) {
        return;
    }
    const char* payload_type = DragDropPayloadTypeForEntry(entry);
    if (ImGui::BeginDragDropSource(ImGuiDragDropFlags_SourceAllowNullID)) {
        ImGui::SetDragDropPayload(payload_type, entry.res_path.c_str(), entry.res_path.size() + 1u);
        if (thumb.HasGpuTexture()) {
            const auto tex_id =
                    static_cast<ImTextureID>(reinterpret_cast<std::uintptr_t>(thumb.native_handle));
            ImGui::Image(tex_id, ImVec2(48.0f, 48.0f), ImVec2(0.0f, 0.0f), ImVec2(1.0f, 1.0f));
            ImGui::SameLine();
        }
        ImGui::BeginGroup();
        ImGui::Text("%s %s", CategoryIcon(entry.category), entry.file_name.c_str());
        ImGui::TextDisabled("%s (%s)", CategoryDisplayName(entry.category), ToString(entry.default_drop_behavior));
        ImGui::EndGroup();
        ImGui::EndDragDropSource();
    }
}

void AssetBrowserPanel::DrawAssetContextMenu(const AssetMetadataEntry& entry) {
    if (!ImGui::BeginPopupContextItem("##AssetCardCtx")) {
        return;
    }
    auto* editor = Editor::GetInstanceOrNull();
    const bool read_only = (editor == nullptr || editor->IsSceneTreeReadOnly());

    if (entry.file_kind == AssetFileKind::SceneJscn) {
        const bool can_scene_open = entry.parse_ok;
        const bool can_scene_edit = !read_only && entry.parse_ok;
        if (ImGui::MenuItem(ICON_MDI_OPEN_IN_NEW " Open Scene", nullptr, false, can_scene_open)) {
            ExecuteDefaultOpenAction(entry);
        }
        if (ImGui::MenuItem(ICON_MDI_PLUS " Add / Mount into Scene", nullptr, false, can_scene_edit)) {
            ExecutePrimaryInsertOrMountAction(entry);
        }
        if (selection_context_.selected_is_scene_instance) {
            if (ImGui::MenuItem(ICON_MDI_SWAP_HORIZONTAL " Replace Selected Instance",
                                nullptr, false, can_scene_edit)) {
                ExecuteReplaceSelectedAction(entry);
            }
        }
        if (ImGui::MenuItem(ICON_MDI_FILE_FIND " Find References...") && editor != nullptr) {
            editor->RequestShowSceneReferences(entry.res_path);
        }
    } else if (entry.file_kind == AssetFileKind::PythonScript) {
        if (ImGui::MenuItem(ICON_MDI_OPEN_IN_NEW " Open Script")) {
            ExecuteDefaultOpenAction(entry);
        }
    } else {
        std::string disabled_reason;
        const bool can_drop = IsAssetDragSupported(entry, &disabled_reason) && !read_only;
        if (ImGui::MenuItem(ICON_MDI_PLUS " Add / Apply to Scene", nullptr, false, can_drop)) {
            ExecutePrimaryInsertOrMountAction(entry);
        }
    }

    ImGui::Separator();
    const bool is_fav = IsFavorite(entry.res_path);
    if (ImGui::MenuItem(is_fav ? (ICON_MDI_STAR_OUTLINE " Remove from Favorites")
                               : (ICON_MDI_STAR " Add to Favorites"))) {
        ToggleFavorite(entry.res_path);
    }
    if (thumbnail_service_ && CanRequestThumbnail(entry)) {
        if (ImGui::MenuItem(ICON_MDI_REFRESH " Rebuild Thumbnail")) {
            thumbnail_service_->InvalidateAsset(entry.res_path);
        }
    }
    ImGui::EndPopup();
}

void AssetBrowserPanel::DrawAssetContentPane(float pane_width) {
    ImGui::BeginChild("##AssetBrowserCenterPane", ImVec2(pane_width, 0.0f), true);

    // Selection-aware compatibility banner when filtering or when a mount/instance target is active.
    if (selection_context_.selected_is_mount_joint || selection_context_.selected_is_mounted_tool_instance) {
        const ImVec4 tint = selection_context_.selected_is_mount_joint
                ? ImVec4(0.28f, 0.88f, 0.62f, 1.0f)
                : ImVec4(0.36f, 0.78f, 0.96f, 1.0f);
        ImGui::PushTextWrapPos(0.0f);
        if (selection_context_.selected_is_mount_joint) {
            ImGui::TextColored(tint, "%s Mount Socket selected%s",
                               ICON_MDI_LINK_VARIANT,
                               selection_context_.selected_joint_has_mounted_robot
                                       ? " (occupied — select mounted tool to replace)."
                                       : " — drag or click Mount on a compatible tool.");
        } else {
            ImGui::TextColored(tint, "%s Mounted Tool selected — drag a tool or click Replace.",
                               ICON_MDI_SWAP_HORIZONTAL);
        }
        ImGui::PopTextWrapPos();
        ImGui::Separator();
    }

    last_rendered_item_rects_.clear();

    if (!snapshot_) {
        ImGui::TextDisabled("Indexing project assets...");
        ImGui::EndChild();
        return;
    }

    if (filtered_indices_.empty()) {
        ImGui::Spacing();
        ImGui::TextDisabled("No assets match the current filter.");
        if (query_.only_compatible_with_selection || !query_.search_text.empty() ||
            query_.category != RoboticsAssetCategory::All || favorites_only_ ||
            !query_.directory_prefix.empty()) {
            if (ImGui::Button("Show All Assets")) {
                SetSearchText({});
                SetCategoryFilter(RoboticsAssetCategory::All);
                SetDirectoryFilter({});
                SetOnlyCompatibleWithSelection(false);
            }
        }
        ImGui::EndChild();
        return;
    }

    if (view_mode_ == ViewMode::Grid) {
        DrawGridView();
    } else {
        DrawListView();
    }

    ImGui::EndChild();
}

void AssetBrowserPanel::DrawGridView() {
    const Editor* editor = Editor::GetInstanceOrNull();
    const float ui_scale = editor != nullptr
                                   ? editor->GetEffectiveUIScale()
                                   : std::clamp(ImGui::GetFontSize() / 18.0f, 0.75f, 4.0f);
    const float avail_w = std::max(1.0f, ImGui::GetContentRegionAvail().x);
    const float spacing = 8.0f * std::min(ui_scale, 1.5f);
    const float desired_card_w = std::max(tile_size_ + 28.0f * ui_scale,
                                          136.0f * std::min(ui_scale, 1.4f));
    const float card_w = std::min(desired_card_w, std::max(110.0f, avail_w - 4.0f));
    const float label_h = ImGui::GetTextLineHeight() * 2.0f + 12.0f;
    const float card_h = tile_size_ + label_h;
    const float row_stride = card_h + spacing;
    const int cols = std::max(1, static_cast<int>(std::floor((avail_w + spacing) / (card_w + spacing))));
    const int total_items = static_cast<int>(filtered_indices_.size());
    const int total_rows = (total_items + cols - 1) / cols;

    // Determine visible span in O(1) before submitting cards so newly visible cards receive
    // the fresh epoch while offscreen cards from the prior scroll span are cancelled immediately.
    const float scroll_y = ImGui::GetScrollY();
    const float win_h = std::max(1.0f, ImGui::GetWindowHeight());
    const int est_start_row = std::max(0, static_cast<int>(std::floor(scroll_y / row_stride)));
    const int est_end_row =
            std::min(total_rows, static_cast<int>(std::ceil((scroll_y + win_h) / row_stride)) + 1);
    const std::size_t vis_first = static_cast<std::size_t>(est_start_row * cols);
    const std::size_t vis_last = std::min<std::size_t>(
            static_cast<std::size_t>(total_items), static_cast<std::size_t>(est_end_row * cols));

    if (thumbnail_service_ &&
        (force_epoch_refresh_ || vis_first != last_visible_first_ || vis_last != last_visible_last_)) {
        ++viewport_scroll_epoch_;
        thumbnail_service_->SetActiveEpoch(viewport_scroll_epoch_);
        thumbnail_service_->CancelOffscreenRequests(viewport_scroll_epoch_);
        last_visible_first_ = vis_first;
        last_visible_last_ = vis_last;
        force_epoch_refresh_ = false;
    }

    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(spacing, spacing));
    ImGuiListClipper clipper;
    clipper.Begin(total_rows, row_stride);
    ImDrawList* draw_list = ImGui::GetWindowDrawList();

    while (clipper.Step()) {
        for (int row = clipper.DisplayStart; row < clipper.DisplayEnd; ++row) {
            for (int col = 0; col < cols; ++col) {
                const int item_idx = row * cols + col;
                if (item_idx >= total_items) break;

                const AssetMetadataEntry& entry = snapshot_->entries[filtered_indices_[static_cast<std::size_t>(item_idx)]];
                if (col > 0) {
                    ImGui::SameLine(0.0f, spacing);
                }

                ImGui::PushID(item_idx);
                const ImVec2 card_min = ImGui::GetCursorScreenPos();
                const ImVec2 card_max(card_min.x + card_w, card_min.y + card_h);

                ImGui::InvisibleButton("##AssetCardHit", ImVec2(card_w, card_h));
                const bool hovered = ImGui::IsItemHovered();
                const bool clicked = ImGui::IsItemClicked(ImGuiMouseButton_Left);
                const bool double_clicked = hovered && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left);
                const bool is_selected = (entry.res_path == selected_res_path_);

                last_rendered_item_rects_[entry.res_path] =
                        ItemRect{card_min.x, card_min.y, card_max.x, card_max.y};

                AssetThumbnailView thumb;
                if (thumbnail_service_ && CanRequestThumbnail(entry)) {
                    thumb = thumbnail_service_->RequestOrGet(
                            entry.res_path, entry.file_kind, ThumbnailPriority::Visible);
                }

                EmitAssetDragSource(entry, thumb);
                DrawAssetContextMenu(entry);

                if (clicked) {
                    selected_res_path_ = entry.res_path;
                }
                if (double_clicked) {
                    selected_res_path_ = entry.res_path;
                    ExecuteDefaultOpenAction(entry);
                }

                const AssetCompatibilityResult compat =
                        ProjectAssetIndex::EvaluateCompatibility(entry, selection_context_);

                // Card background & border
                const ImU32 bg_col = is_selected
                        ? IM_COL32(44, 68, 102, 255)
                        : (hovered ? IM_COL32(42, 48, 58, 255) : IM_COL32(30, 34, 42, 255));
                ImU32 border_col = is_selected
                        ? IM_COL32(82, 162, 252, 255)
                        : IM_COL32(58, 64, 76, 255);
                if (!is_selected && selection_context_.has_selection &&
                    (selection_context_.selected_is_mount_joint ||
                     selection_context_.selected_is_mounted_tool_instance)) {
                    if (compat.compatible) {
                        border_col = IM_COL32(52, 206, 138, 220);
                    }
                }
                draw_list->AddRectFilled(card_min, card_max, bg_col, 5.0f);
                draw_list->AddRect(card_min, card_max, border_col, 5.0f, 0, is_selected ? 2.0f : 1.0f);

                // Thumbnail preview box (horizontally centered inside card for wider label clearance)
                const float thumb_x = card_min.x + std::floor((card_w - tile_size_) * 0.5f);
                const ImVec2 thumb_min(thumb_x, card_min.y + 6.0f);
                const ImVec2 thumb_max(thumb_min.x + tile_size_, thumb_min.y + tile_size_);
                draw_list->AddRectFilled(thumb_min, thumb_max, IM_COL32(22, 25, 31, 255), 4.0f);

                const ImU32 accent = EntryAccentColorU32(entry);
                if (thumb.HasGpuTexture()) {
                    const auto tex_id =
                            static_cast<ImTextureID>(reinterpret_cast<std::uintptr_t>(thumb.native_handle));
                    draw_list->AddImageRounded(
                            tex_id, thumb_min, thumb_max, ImVec2(0.0f, 0.0f), ImVec2(1.0f, 1.0f),
                            IM_COL32_WHITE, 4.0f);
                } else {
                    const char* icon = EntryIcon(entry);
                    const ImVec2 icon_sz = ImGui::CalcTextSize(icon);
                    const ImVec2 center((thumb_min.x + thumb_max.x - icon_sz.x) * 0.5f,
                                        (thumb_min.y + thumb_max.y - icon_sz.y) * 0.5f - 4.0f);
                    draw_list->AddText(center, accent, icon);
                    if (thumb.state == AssetThumbnailState::Pending) {
                        const char* wait_txt = "...";
                        const ImVec2 wsz = ImGui::CalcTextSize(wait_txt);
                        draw_list->AddText(
                                ImVec2((thumb_min.x + thumb_max.x - wsz.x) * 0.5f,
                                       thumb_max.y - wsz.y - 4.0f),
                                IM_COL32(150, 158, 170, 200), wait_txt);
                    }
                }

                // Category badge pill (top-left of thumbnail), clamped clear of top-right star /
                // compatibility dot so HiDPI scaled badge text never collides on compact cards.
                const bool is_favorite = IsFavorite(entry.res_path);
                const bool has_compat_dot =
                        !is_favorite && compat.compatible &&
                        (compat.kind == AssetMountCompatibilityKind::MountableOnJoint ||
                         compat.kind == AssetMountCompatibilityKind::ReplaceExistingInstance);
                const float right_corner_reserve = is_favorite
                        ? (ImGui::CalcTextSize(ICON_MDI_STAR).x + 8.0f)
                        : (has_compat_dot ? 17.0f : 4.0f);
                const char* tag = CategoryShortTag(entry);
                const float max_pill_w = std::max(
                        0.0f, (thumb_max.x - right_corner_reserve) - (thumb_min.x + 4.0f));
                if (max_pill_w >= 16.0f) {
                    const std::string fitted_tag =
                            TruncateLabelForWidth(tag, std::max(0.0f, max_pill_w - 8.0f));
                    if (!fitted_tag.empty()) {
                        const ImVec2 tag_sz = ImGui::CalcTextSize(fitted_tag.c_str());
                        const ImVec2 pill_min(thumb_min.x + 4.0f, thumb_min.y + 4.0f);
                        const ImVec2 pill_max(
                                std::min(pill_min.x + tag_sz.x + 8.0f,
                                         thumb_max.x - right_corner_reserve),
                                pill_min.y + tag_sz.y + 2.0f);
                        draw_list->AddRectFilled(pill_min, pill_max, IM_COL32(14, 18, 24, 210), 3.0f);
                        draw_list->AddText(
                                ImVec2(pill_min.x + 4.0f, pill_min.y + 1.0f),
                                accent, fitted_tag.c_str());
                    }
                }

                // Favorite star / compatibility indicator (top-right of thumbnail)
                if (is_favorite) {
                    const ImVec2 ssz = ImGui::CalcTextSize(ICON_MDI_STAR);
                    draw_list->AddText(
                            ImVec2(thumb_max.x - ssz.x - 4.0f, thumb_min.y + 3.0f),
                            IM_COL32(250, 204, 58, 255), ICON_MDI_STAR);
                } else if (has_compat_dot) {
                    draw_list->AddCircleFilled(
                            ImVec2(thumb_max.x - 8.0f, thumb_min.y + 8.0f),
                            4.5f, IM_COL32(52, 224, 148, 255));
                }

                // Filename & compact metadata subtitle
                const float text_max_w = card_w - 12.0f;
                const std::string display_name = TruncateLabelForWidth(entry.stem, text_max_w);
                const std::string subtitle = TruncateLabelForWidth(BuildCardSubtitle(entry), text_max_w);
                draw_list->AddText(
                        ImVec2(card_min.x + 6.0f, thumb_max.y + 4.0f),
                        IM_COL32(236, 240, 246, 255),
                        display_name.c_str());
                draw_list->AddText(
                        ImVec2(card_min.x + 6.0f, thumb_max.y + 4.0f + ImGui::GetTextLineHeight()),
                        IM_COL32(152, 162, 178, 255),
                        subtitle.c_str());

                if (hovered && ImGui::GetDragDropPayload() == nullptr) {
                    ImGui::BeginTooltip();
                    ImGui::Text("%s %s", EntryIcon(entry), entry.file_name.c_str());
                    ImGui::TextDisabled("%s", entry.res_path.c_str());
                    ImGui::Text("Category: %s | %s",
                                CategoryDisplayName(entry.category),
                                BuildCardSubtitle(entry).c_str());
                    if (!entry.semantic_label.empty()) {
                        ImGui::Text("Label: %s", entry.semantic_label.c_str());
                    }
                    if (compat.kind != AssetMountCompatibilityKind::NotApplicable) {
                        ImGui::TextColored(
                                compat.compatible ? ImVec4(0.35f, 0.92f, 0.58f, 1.0f)
                                                  : ImVec4(0.95f, 0.62f, 0.28f, 1.0f),
                                "%s", compat.reason.c_str());
                    }
                    std::string disabled_reason;
                    if (!IsAssetDragSupported(entry, &disabled_reason)) {
                        ImGui::TextColored(ImVec4(0.96f, 0.42f, 0.38f, 1.0f), "%s", disabled_reason.c_str());
                    }
                    ImGui::EndTooltip();
                }

                ImGui::PopID();
            }
        }
    }
    ImGui::PopStyleVar();

    // Prefetch 1 row above and below the visible range with lower priority.
    if (thumbnail_service_ && vis_first < vis_last) {
        const std::size_t prefetch_start = (vis_first > static_cast<std::size_t>(cols))
                ? (vis_first - static_cast<std::size_t>(cols))
                : 0u;
        const std::size_t prefetch_end = std::min<std::size_t>(
                static_cast<std::size_t>(total_items), vis_last + static_cast<std::size_t>(cols));
        for (std::size_t i = prefetch_start; i < prefetch_end; ++i) {
            if (i >= vis_first && i < vis_last) continue;
            const auto& e = snapshot_->entries[filtered_indices_[i]];
            if (CanRequestThumbnail(e)) {
                thumbnail_service_->RequestOrGet(e.res_path, e.file_kind, ThumbnailPriority::Prefetch);
            }
        }
    }
}

void AssetBrowserPanel::DrawListView() {
    const Editor* editor = Editor::GetInstanceOrNull();
    const float ui_scale = editor != nullptr
                                   ? editor->GetEffectiveUIScale()
                                   : std::clamp(ImGui::GetFontSize() / 18.0f, 0.75f, 4.0f);
    const float avail_w = std::max(1.0f, ImGui::GetContentRegionAvail().x);
    const float center_dp_w = avail_w / std::max(0.75f, ui_scale);

    const float cell_pad_x = ImGui::GetStyle().CellPadding.x * 2.0f;
    const float type_col_w = std::max(
            92.0f * ui_scale,
            ImGui::CalcTextSize("End-Effector").x + cell_pad_x + 8.0f * ui_scale);
    const float size_col_w = std::max(
            72.0f * ui_scale,
            ImGui::CalcTextSize("999.9 MB").x + cell_pad_x + 6.0f * ui_scale);

    const bool show_size_and_path = (center_dp_w >= 620.0f);
    const bool show_summary = (center_dp_w >= 360.0f);
    const int col_count = show_size_and_path ? 5 : (show_summary ? 3 : 2);
    const char* table_id = (col_count == 5)
                                   ? "##AssetBrowserListTable_5"
                                   : ((col_count == 3) ? "##AssetBrowserListTable_3"
                                                       : "##AssetBrowserListTable_2");
    last_list_column_count_ = col_count;
    last_list_type_col_width_ = type_col_w;

    const ImGuiTableFlags table_flags =
            ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_RowBg |
            ImGuiTableFlags_Resizable | ImGuiTableFlags_ScrollY |
            ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_NoSavedSettings;
    if (!ImGui::BeginTable(table_id, col_count, table_flags)) {
        return;
    }
    ImGui::TableSetupScrollFreeze(0, 1);
    ImGui::TableSetupColumn("Asset", ImGuiTableColumnFlags_WidthStretch, show_size_and_path ? 2.2f : 2.6f);
    ImGui::TableSetupColumn("Type", ImGuiTableColumnFlags_WidthFixed, type_col_w);
    if (show_summary) {
        ImGui::TableSetupColumn("Robotics Summary", ImGuiTableColumnFlags_WidthStretch, 1.6f);
    }
    if (show_size_and_path) {
        ImGui::TableSetupColumn("Size", ImGuiTableColumnFlags_WidthFixed, size_col_w);
        ImGui::TableSetupColumn("Path", ImGuiTableColumnFlags_WidthStretch, 2.0f);
    }
    ImGui::TableHeadersRow();

    const int total_items = static_cast<int>(filtered_indices_.size());
    ImGuiListClipper clipper;
    clipper.Begin(total_items);
    while (clipper.Step()) {
        for (int row = clipper.DisplayStart; row < clipper.DisplayEnd; ++row) {
            const AssetMetadataEntry& entry = snapshot_->entries[filtered_indices_[static_cast<std::size_t>(row)]];
            const bool is_selected = (entry.res_path == selected_res_path_);
            ImGui::TableNextRow();
            ImGui::PushID(row);

            ImGui::TableSetColumnIndex(0);
            char row_label[256];
            std::snprintf(row_label, sizeof(row_label), "%s %s%s##AssetListRow",
                          EntryIcon(entry),
                          IsFavorite(entry.res_path) ? (ICON_MDI_STAR " ") : "",
                          entry.file_name.c_str());
            if (ImGui::Selectable(row_label, is_selected,
                                  ImGuiSelectableFlags_SpanAllColumns | ImGuiSelectableFlags_AllowDoubleClick)) {
                selected_res_path_ = entry.res_path;
                if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                    ExecuteDefaultOpenAction(entry);
                }
            }
            const bool row_hovered = ImGui::IsItemHovered();
            const ImVec2 rmin = ImGui::GetItemRectMin();
            const ImVec2 rmax = ImGui::GetItemRectMax();
            last_rendered_item_rects_[entry.res_path] = ItemRect{rmin.x, rmin.y, rmax.x, rmax.y};

            AssetThumbnailView thumb;
            if (thumbnail_service_ && CanRequestThumbnail(entry)) {
                thumb = thumbnail_service_->RequestOrGet(
                        entry.res_path, entry.file_kind, ThumbnailPriority::Visible);
            }
            EmitAssetDragSource(entry, thumb);
            DrawAssetContextMenu(entry);

            if (row_hovered && ImGui::GetDragDropPayload() == nullptr) {
                ImGui::BeginTooltip();
                ImGui::Text("%s %s", EntryIcon(entry), entry.file_name.c_str());
                ImGui::TextDisabled("%s", entry.res_path.c_str());
                ImGui::Text("Type: %s | %s | %s",
                            CategoryDisplayName(entry.category),
                            BuildCardSubtitle(entry).c_str(),
                            FormatByteSize(entry.file_size_bytes).c_str());
                ImGui::EndTooltip();
            }

            ImGui::TableSetColumnIndex(1);
            ImGui::TextUnformatted(CategoryDisplayName(entry.category));

            int next_col = 2;
            if (show_summary) {
                ImGui::TableSetColumnIndex(next_col++);
                ImGui::TextUnformatted(BuildCardSubtitle(entry).c_str());
            }
            if (show_size_and_path) {
                ImGui::TableSetColumnIndex(next_col++);
                ImGui::TextUnformatted(FormatByteSize(entry.file_size_bytes).c_str());

                ImGui::TableSetColumnIndex(next_col++);
                ImGui::TextDisabled("%s", entry.directory_path.c_str());
            }

            ImGui::PopID();
        }
    }
    ImGui::EndTable();
}

void AssetBrowserPanel::DrawDetailsDrawer(float pane_width) {
    ImGui::BeginChild("##AssetBrowserDetailsPane", ImVec2(pane_width, 0.0f), true);

    const AssetMetadataEntry* entry =
            (snapshot_ && !selected_res_path_.empty())
                    ? snapshot_->FindByResPath(selected_res_path_)
                    : nullptr;

    if (entry == nullptr) {
        ImGui::TextDisabled("Asset Details");
        ImGui::Separator();
        ImGui::TextWrapped("Select an asset to inspect its preview, robotics structure, mount compatibility, and scene references.");
        ImGui::EndChild();
        return;
    }

    // Compact horizontal header: square studio thumbnail beside title, path, type & key counts
    // so Preview, Type, Mount, Action Buttons, Dependencies, and Used By stay visible above the fold.
    const Editor* scale_editor = Editor::GetInstanceOrNull();
    const float ui_scale = scale_editor != nullptr
                                   ? scale_editor->GetEffectiveUIScale()
                                   : std::clamp(ImGui::GetFontSize() / 18.0f, 0.75f, 4.0f);
    const float preview_px = std::clamp(56.0f * ui_scale, 56.0f, 84.0f);
    AssetThumbnailView thumb;
    if (thumbnail_service_ && CanRequestThumbnail(*entry)) {
        thumb = thumbnail_service_->RequestOrGet(
                entry->res_path, entry->file_kind, ThumbnailPriority::Visible);
    }
    const ImVec2 pmin = ImGui::GetCursorScreenPos();
    const ImVec2 pmax(pmin.x + preview_px, pmin.y + preview_px);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(pmin, pmax, IM_COL32(22, 25, 31, 255), 5.0f);
    if (thumb.HasGpuTexture()) {
        const auto tex_id =
                static_cast<ImTextureID>(reinterpret_cast<std::uintptr_t>(thumb.native_handle));
        dl->AddImageRounded(tex_id, pmin, pmax, ImVec2(0.0f, 0.0f), ImVec2(1.0f, 1.0f),
                            IM_COL32_WHITE, 5.0f);
    } else {
        const char* icon = EntryIcon(*entry);
        const ImVec2 isz = ImGui::CalcTextSize(icon);
        dl->AddText(ImVec2((pmin.x + pmax.x - isz.x) * 0.5f, (pmin.y + pmax.y - isz.y) * 0.5f),
                    EntryAccentColorU32(*entry), icon);
    }
    dl->AddRect(pmin, pmax, IM_COL32(66, 74, 88, 255), 5.0f);
    ImGui::Dummy(ImVec2(preview_px, preview_px));

    ImGui::SameLine(0.0f, 8.0f);
    ImGui::BeginGroup();
    const float header_text_w = std::max(60.0f, ImGui::GetContentRegionAvail().x - 28.0f);
    const std::string header_name = TruncateLabelForWidth(entry->file_name, header_text_w);
    ImGui::Text("%s %s", EntryIcon(*entry), header_name.c_str());
    if (ImGui::IsItemHovered() && header_name != entry->file_name) {
        ImGui::SetTooltip("%s", entry->file_name.c_str());
    }
    ImGui::SameLine();
    const bool is_fav = IsFavorite(entry->res_path);
    if (ImGui::SmallButton(is_fav ? (ICON_MDI_STAR "##FavToggle") : (ICON_MDI_STAR_OUTLINE "##FavToggle"))) {
        ToggleFavorite(entry->res_path);
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip(is_fav ? "Remove from Favorites" : "Add to Favorites");
    }
    const std::string compact_path =
            TruncateLabelForWidth(entry->res_path, std::max(60.0f, ImGui::GetContentRegionAvail().x));
    ImGui::TextDisabled("%s", compact_path.c_str());
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("%s", entry->res_path.c_str());
    }
    ImGui::Text("Type: %s", CategoryDisplayName(entry->category));
    if (entry->file_kind == AssetFileKind::SceneJscn) {
        if (entry->attachment_pad_count > 0 || entry->camera_count > 0 || entry->sensor_count > 0) {
            ImGui::TextDisabled("%uL · %uJ (%u DOF) · %u pad",
                                entry->link_count, entry->joint_count, entry->actuated_dof_count,
                                entry->attachment_pad_count);
        } else {
            ImGui::TextDisabled("%u nodes · %uL · %uJ (%u DOF)",
                                entry->node_count, entry->link_count, entry->joint_count,
                                entry->actuated_dof_count);
        }
    } else {
        ImGui::TextDisabled("%s · %s",
                            ToString(entry->file_kind),
                            FormatByteSize(entry->file_size_bytes).c_str());
    }
    ImGui::EndGroup();

    const AssetCompatibilityResult compat =
            ProjectAssetIndex::EvaluateCompatibility(*entry, selection_context_);

    // Primary action buttons immediately below header so Add / Mount / Replace stay above the fold.
    auto* editor = Editor::GetInstanceOrNull();
    const bool read_only = (editor == nullptr || editor->IsSceneTreeReadOnly());
    std::string drag_disabled_reason;
    const bool drag_supported = IsAssetDragSupported(*entry, &drag_disabled_reason);

    if (!drag_supported && !drag_disabled_reason.empty()) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(ImVec4(0.96f, 0.56f, 0.28f, 1.0f), "%s", drag_disabled_reason.c_str());
        ImGui::PopTextWrapPos();
    }

    const float details_action_start_x = ImGui::GetCursorScreenPos().x;
    const float details_action_right_x = details_action_start_x + std::max(1.0f, ImGui::GetContentRegionAvail().x);
    const float action_btn_gap = 4.0f * ui_scale;
    auto calc_small_btn_w = [&](const char* label) -> float {
        return ImGui::CalcTextSize(label, nullptr, true).x + ImGui::GetStyle().FramePadding.x * 2.0f;
    };
    auto details_same_line_or_wrap = [&](const char* label) {
        const float cur_right = ImGui::GetItemRectMax().x;
        if (cur_right > details_action_start_x &&
            cur_right + action_btn_gap + calc_small_btn_w(label) <= details_action_right_x) {
            ImGui::SameLine(0.0f, action_btn_gap);
        }
    };

    if (entry->file_kind == AssetFileKind::SceneJscn) {
        const char* primary_label =
                (compat.compatible && compat.kind == AssetMountCompatibilityKind::MountableOnJoint)
                        ? (ICON_MDI_LINK_VARIANT " Mount")
                        : (ICON_MDI_PLUS " Add");
        const bool can_scene_edit = !read_only && entry->parse_ok;
        if (!can_scene_edit) ImGui::BeginDisabled();
        if (ImGui::SmallButton(primary_label)) {
            ExecutePrimaryInsertOrMountAction(*entry);
        }
        if (selection_context_.selected_is_scene_instance) {
            const char* replace_label = ICON_MDI_SWAP_HORIZONTAL " Replace";
            details_same_line_or_wrap(replace_label);
            if (ImGui::SmallButton(replace_label)) {
                ExecuteReplaceSelectedAction(*entry);
            }
        }
        if (!can_scene_edit) ImGui::EndDisabled();

        const char* open_label = ICON_MDI_OPEN_IN_NEW " Open";
        details_same_line_or_wrap(open_label);
        if (!entry->parse_ok) ImGui::BeginDisabled();
        if (ImGui::SmallButton(open_label)) {
            ExecuteDefaultOpenAction(*entry);
        }
        if (!entry->parse_ok) ImGui::EndDisabled();
        if (thumbnail_service_ && CanRequestThumbnail(*entry)) {
            const char* rebuild_label = ICON_MDI_REFRESH "##RebuildThumb";
            details_same_line_or_wrap(rebuild_label);
            if (ImGui::SmallButton(rebuild_label)) {
                thumbnail_service_->InvalidateAsset(entry->res_path);
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Rebuild Thumbnail");
            }
        }
    } else if (entry->file_kind == AssetFileKind::PythonScript) {
        if (ImGui::SmallButton(ICON_MDI_OPEN_IN_NEW " Open Script")) {
            ExecuteDefaultOpenAction(*entry);
        }
    } else {
        const bool can_exec = !read_only && drag_supported;
        if (!can_exec) ImGui::BeginDisabled();
        const char* action_label = "Add";
        if (entry->file_kind == AssetFileKind::Mesh) action_label = ICON_MDI_CUBE " Add Mesh";
        else if (entry->file_kind == AssetFileKind::ResourceJres &&
                 ProjectAssetIndex::IsMaterialResourceType(entry->root_type)) action_label = ICON_MDI_PALETTE " Apply";
        else if (entry->file_kind == AssetFileKind::UrdfModel ||
                 entry->file_kind == AssetFileKind::MjcfModel) action_label = ICON_MDI_ROBOT " Import";
        if (ImGui::SmallButton(action_label)) {
            ExecutePrimaryInsertOrMountAction(*entry);
        }
        if (!can_exec) ImGui::EndDisabled();
        if (thumbnail_service_ && CanRequestThumbnail(*entry)) {
            const char* rebuild_label = ICON_MDI_REFRESH "##RebuildThumb";
            details_same_line_or_wrap(rebuild_label);
            if (ImGui::SmallButton(rebuild_label)) {
                thumbnail_service_->InvalidateAsset(entry->res_path);
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Rebuild Thumbnail");
            }
        }
    }

    ImGui::Separator();

    // Compact Mount & Compatibility + Dependencies / Used By summary (visible above fold)
    ImGui::PushTextWrapPos(0.0f);
    if (entry->is_mountable_tool_candidate) {
        ImGui::TextColored(ImVec4(0.35f, 0.92f, 0.58f, 1.0f),
                           "%s Mount: Joint3D (root: %s)",
                           ICON_MDI_CHECK_CIRCLE,
                           entry->single_root_link_name.c_str());
    } else if (!entry->open_mount_socket_names.empty()) {
        std::string socks;
        for (std::size_t i = 0; i < entry->open_mount_socket_names.size(); ++i) {
            if (i > 0) socks += ", ";
            socks += entry->open_mount_socket_names[i];
        }
        ImGui::Text("Mount Sockets (%zu): %s", entry->open_mount_socket_names.size(), socks.c_str());
    } else {
        ImGui::TextDisabled("Mount: %s", ToString(entry->default_drop_behavior));
    }

    if (compat.kind != AssetMountCompatibilityKind::NotApplicable) {
        const ImVec4 col = compat.compatible
                ? ImVec4(0.35f, 0.92f, 0.58f, 1.0f)
                : ImVec4(0.96f, 0.42f, 0.36f, 1.0f);
        ImGui::TextColored(col, "%s %s",
                           compat.compatible ? ICON_MDI_CHECK_CIRCLE : ICON_MDI_ALERT_CIRCLE,
                           compat.reason.c_str());
    }

    const std::size_t total_deps =
            entry->referenced_scene_paths.size() + entry->referenced_resource_paths.size();
    const std::vector<std::string> rev_refs = snapshot_->GetReverseAssetReferences(entry->res_path);
    ImGui::Text("Dependencies: %zu  |  Used By: %zu", total_deps, rev_refs.size());
    if (entry->file_kind == AssetFileKind::SceneJscn && editor != nullptr) {
        ImGui::SameLine(0.0f, 6.0f);
        if (ImGui::SmallButton(ICON_MDI_FILE_FIND " Refs")) {
            editor->RequestShowSceneReferences(entry->res_path);
        }
    }
    if (entry->tool_mechanism_flags != ToolMechanism_None) {
        ImGui::TextDisabled("Mechanism: %s", BuildToolMechanismSummary(entry->tool_mechanism_flags).c_str());
    }
    if (!entry->semantic_label.empty()) {
        ImGui::TextDisabled("Semantic: %s", entry->semantic_label.c_str());
    }
    if (!entry->stable_id.empty()) {
        ImGui::TextDisabled("Stable ID: %s", entry->stable_id.c_str());
    }
    if (!entry->mount_interface_tags.empty()) {
        std::string tags;
        for (std::size_t i = 0; i < entry->mount_interface_tags.size(); ++i) {
            if (i > 0) tags += ", ";
            tags += entry->mount_interface_tags[i];
        }
        ImGui::TextDisabled("Mount Tags: %s", tags.c_str());
    }
    if (entry->sensor_flags != SensorCapability_None) {
        ImGui::TextDisabled("Sensors: %s", BuildSensorSummary(entry->sensor_flags).c_str());
    }
    for (std::size_t i = 0; i < std::min<std::size_t>(rev_refs.size(), 4u); ++i) {
        ImGui::PushID(static_cast<int>(i));
        const std::string compact_ref =
                TruncateLabelForWidth(rev_refs[i], std::max(60.0f, ImGui::GetContentRegionAvail().x - 30.0f));
        ImGui::BulletText("%s", compact_ref.c_str());
        const AssetMetadataEntry* rev_entry = snapshot_->FindByResPath(rev_refs[i]);
        if (editor != nullptr && rev_entry != nullptr && rev_entry->file_kind == AssetFileKind::SceneJscn) {
            ImGui::SameLine();
            if (ImGui::SmallButton(ICON_MDI_OPEN_IN_NEW "##OpenReferrer")) {
                editor->RequestOpenSceneFromPath(rev_refs[i]);
            }
        }
        ImGui::PopID();
    }
    if (total_deps > 0) {
        std::size_t shown = 0;
        for (const std::string& p : entry->referenced_scene_paths) {
            if (shown++ >= 4u) break;
            ImGui::TextDisabled("  -> %s", p.c_str());
        }
        for (const std::string& p : entry->referenced_resource_paths) {
            if (shown++ >= 4u) break;
            ImGui::TextDisabled("  -> %s", p.c_str());
        }
        if (total_deps > 4u) {
            ImGui::TextDisabled("  ... +%zu more", total_deps - 4u);
        }
    }
    ImGui::PopTextWrapPos();

    ImGui::EndChild();
}

void AssetBrowserPanel::ExecuteDefaultOpenAction(const AssetMetadataEntry& entry) {
    auto* editor = Editor::GetInstanceOrNull();
    if (editor == nullptr || !entry.parse_ok) return;
    if (entry.file_kind == AssetFileKind::SceneJscn) {
        editor->RequestOpenSceneFromPath(entry.res_path);
    } else if (entry.file_kind == AssetFileKind::PythonScript) {
        editor->OpenPythonScriptFromPath(entry.res_path);
    }
}

void AssetBrowserPanel::ExecutePrimaryInsertOrMountAction(const AssetMetadataEntry& entry) {
    auto* editor = Editor::GetInstanceOrNull();
    if (editor == nullptr || editor->IsSceneTreeReadOnly() || !entry.parse_ok) return;

    if (entry.file_kind == AssetFileKind::SceneJscn) {
        Node* parent = editor->GetEditedSceneRoot();
        if (selection_context_.selected_is_mount_joint &&
            !selection_context_.selected_joint_has_mounted_robot &&
            entry.is_mountable_tool_candidate) {
            parent = editor->GetSelected();
        }
        editor->AddSceneToEditedScene(entry.res_path, parent);
    } else if (entry.file_kind == AssetFileKind::Mesh) {
        editor->AddMeshToEditedSceneAtTransform(
                entry.res_path, editor->GetEditedSceneRoot(), Affine3::Identity(), false);
    } else if (entry.file_kind == AssetFileKind::ResourceJres &&
               ProjectAssetIndex::IsMaterialResourceType(entry.root_type)) {
        editor->ApplyMaterialToNode(editor->GetSelected(), entry.res_path);
    } else if (entry.file_kind == AssetFileKind::UrdfModel ||
               entry.file_kind == AssetFileKind::MjcfModel) {
        editor->ImportRobotModelToEditedSceneAtTransform(
                entry.res_path, editor->GetEditedSceneRoot(), Affine3::Identity(), false);
    }
}

void AssetBrowserPanel::ExecuteReplaceSelectedAction(const AssetMetadataEntry& entry) {
    auto* editor = Editor::GetInstanceOrNull();
    if (editor == nullptr || editor->IsSceneTreeReadOnly() || !entry.parse_ok) return;
    if (entry.file_kind != AssetFileKind::SceneJscn) return;
    Node* sel = editor->GetSelected();
    if (sel == nullptr) return;
    editor->RequestReplaceSceneInstance(sel, entry.res_path);
}

void AssetBrowserPanel::OnImGuiContent() {
    SyncProjectRootFromSettings();
    PollIndexSnapshot();
    RefreshSelectionContextAndQuery();

    const float total_w = std::max(1.0f, ImGui::GetContentRegionAvail().x);
    const Editor* editor = Editor::GetInstanceOrNull();
    const float ui_scale = editor != nullptr
                                   ? editor->GetEffectiveUIScale()
                                   : std::clamp(ImGui::GetFontSize() / 18.0f, 0.75f, 4.0f);
    const float dp_w = total_w / std::max(0.75f, ui_scale);

    // P2-2 responsive 3-tier layout:
    //   Wide   (>=1000dp): 3-pane (Categories/Dirs + Grid/List + Details Drawer)
    //   Medium (650..1000dp): 2-pane (Categories/Dirs + Grid/List; Details collapses to toggle)
    //   Compact (<650dp): Grid-first single pane (Folders popup + toggleable Details drawer)
    AssetBrowserResponsiveTier tier = AssetBrowserResponsiveTier::Wide;
    if (dp_w < 650.0f) {
        tier = AssetBrowserResponsiveTier::Compact;
    } else if (dp_w < 1000.0f) {
        tier = AssetBrowserResponsiveTier::Medium;
    }

    const bool show_left = (tier != AssetBrowserResponsiveTier::Compact);
    const bool show_details = (tier == AssetBrowserResponsiveTier::Wide)
                                      ? show_details_drawer_
                                      : narrow_details_drawer_open_;
    last_responsive_tier_ = tier;
    last_effective_left_pane_visible_ = show_left;
    last_effective_details_visible_ = show_details;

    DrawToolbar(tier, show_details);
    ImGui::Separator();

    const float content_w = std::max(1.0f, ImGui::GetContentRegionAvail().x);
    const float spacing = ImGui::GetStyle().ItemSpacing.x;
    const float left_w = show_left
                                 ? (tier == AssetBrowserResponsiveTier::Wide
                                            ? std::clamp(content_w * 0.17f, 140.0f * ui_scale, 195.0f * ui_scale)
                                            : std::clamp(content_w * 0.22f, 128.0f * ui_scale, 172.0f * ui_scale))
                                 : 0.0f;
    const float details_w = show_details
                                    ? (tier == AssetBrowserResponsiveTier::Wide
                                               ? std::clamp(content_w * 0.30f, 220.0f * ui_scale, 320.0f * ui_scale)
                                               : std::clamp(content_w * 0.36f, 180.0f * ui_scale, 260.0f * ui_scale))
                                    : 0.0f;
    const float used_extra = (show_left ? (left_w + spacing) : 0.0f) +
                             (show_details ? (details_w + spacing) : 0.0f);
    const float center_w = std::max(120.0f, content_w - used_extra);

    if (show_left) {
        DrawCategoryAndDirectoryPane(left_w);
        ImGui::SameLine();
    }
    DrawAssetContentPane(center_w);
    if (show_details) {
        ImGui::SameLine();
        DrawDetailsDrawer(details_w);
    }

    if (thumbnail_service_) {
        thumbnail_service_->TickMainThread();
        RecordTickDurationMs(thumbnail_service_->GetStats().last_tick_duration_ms);
    }
}

} // namespace gobot

GOBOT_REGISTRATION {
    gobot::Class_<gobot::AssetBrowserPanel>("AssetBrowserPanel")
            .constructor()(gobot::CtorAsRawPtr);
};
