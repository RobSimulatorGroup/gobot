/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#include "gobot_export.h"

namespace gobot {

enum class AssetFileKind : std::uint8_t {
    Unknown = 0,
    SceneJscn = 1,
    ResourceJres = 2,
    UrdfModel = 3,
    MjcfModel = 4,
    Mesh = 5,
    ImageTexture = 6,
    PythonScript = 7,
    Shader = 8,
    Other = 9,
};

enum class RoboticsAssetCategory : std::uint8_t {
    All = 0,               // Query wildcard only; entries never carry All
    WorkstationScene = 1,  // Composed .jscn scene instancing robots / props / tools
    Robot = 2,             // Full robot or multi-DOF articulated sub-assembly (.jscn)
    EndEffectorTool = 3,   // Gripper, suction/magnetic pad, or mountable end-effector (.jscn)
    SensorAssembly = 4,    // Mono/stereo camera or sensor assembly (.jscn)
    WorkpieceOrProp = 5,   // Workpiece, container, table, pallet, conveyor, fixture, terrain (.jscn)
    RobotModelSource = 6,  // URDF / MJCF source description files
    Mesh = 7,              // OBJ / STL / PLY / GLB / GLTF / DAE / FBX geometry
    Material = 8,          // Material / shader / texture .jres resources
    Script = 9,            // Python scripts
    Other = 10,
};

// Explicitly distinguishes scene-reference instantiation, mount/replace, in-memory import,
// mesh node creation, and material assignment so drag-and-drop never silently expands shared scenes.
enum class AssetDropBehavior : std::uint8_t {
    None = 0,
    InstantiateSceneReference = 1,  // .jscn: preserve source scene reference on instantiation
    MountOrReplaceTool = 2,         // Mountable tool .jscn: validate compatibility then mount/replace
    ImportInMemory = 3,             // URDF / MJCF: in-memory undoable import (no implicit disk write)
    CreateMeshNode = 4,             // Mesh: create MeshInstance3D referencing res:// mesh
    ApplyMaterialResource = 5,      // Material .jres: assign material resource override
};

enum ToolMechanismFlags : std::uint32_t {
    ToolMechanism_None = 0u,
    ToolMechanism_Vacuum = 1u << 0u,
    ToolMechanism_Magnetic = 1u << 1u,
    ToolMechanism_JawGripper = 1u << 2u,
    ToolMechanism_Hybrid = 1u << 3u,
    ToolMechanism_Custom = 1u << 4u,
};

enum SensorCapabilityFlags : std::uint32_t {
    SensorCapability_None = 0u,
    SensorCapability_MonoCamera = 1u << 0u,
    SensorCapability_StereoCamera = 1u << 1u,
    SensorCapability_AttachmentPad = 1u << 2u,
    SensorCapability_TactileSensor = 1u << 3u,
    SensorCapability_OtherSensor = 1u << 4u,
};

enum class AssetMountCompatibilityKind : std::uint8_t {
    NotApplicable = 0,
    MountableOnJoint = 1,
    ReplaceExistingInstance = 2,
    Incompatible = 3,
};

enum class AssetSortField : std::uint8_t {
    NameAsc = 0,
    NameDesc = 1,
    CategoryAsc = 2,
    SizeDesc = 3,
    ModifiedDesc = 4,
    VisualFirst = 5,
};

GOBOT_EXPORT const char* ToString(AssetFileKind kind) noexcept;
GOBOT_EXPORT const char* ToString(RoboticsAssetCategory category) noexcept;
GOBOT_EXPORT const char* ToString(AssetDropBehavior behavior) noexcept;
GOBOT_EXPORT const char* ToString(AssetMountCompatibilityKind kind) noexcept;

struct GOBOT_EXPORT AssetMetadataEntry {
    // Identity & filesystem metadata
    std::string res_path;        // Normalized "res://..."
    std::string relative_path;   // Project-relative POSIX path (without "res://")
    std::string directory_path;  // Parent directory "res://" or "res://foo/bar"
    std::string file_name;
    std::string stem;
    std::string extension_lower;
    std::uint64_t file_size_bytes{0};
    std::int64_t mtime_ns{0};
    bool is_hidden{false};
    bool is_internal_sidecar{false};  // e.g. generated "<stem>.meshes/*" sidecars next to "<stem>.jscn"

    // Classification & drop semantics
    AssetFileKind file_kind{AssetFileKind::Unknown};
    RoboticsAssetCategory category{RoboticsAssetCategory::Other};
    AssetDropBehavior default_drop_behavior{AssetDropBehavior::None};
    std::uint32_t tool_mechanism_flags{ToolMechanism_None};
    std::uint32_t sensor_flags{SensorCapability_None};
    bool parse_ok{true};
    std::string parse_error;

    // Headless robotics metadata (parsed without RenderServer / GPU / PackedScene instantiation)
    std::string root_type;
    std::string root_name;
    std::string semantic_label;
    std::string stable_id;
    std::vector<std::string> groups;
    std::vector<std::string> mount_interface_tags;  // Parsed from "mount:<id>" / "gobot:mount:<id>" groups

    std::uint32_t node_count{0};
    std::uint32_t robot_count{0};
    std::uint32_t link_count{0};
    std::uint32_t joint_count{0};
    std::uint32_t actuated_dof_count{0};
    std::uint32_t attachment_pad_count{0};
    std::uint32_t camera_count{0};
    std::uint32_t sensor_count{0};
    std::uint32_t mesh_instance_count{0};
    std::uint32_t collision_shape_count{0};
    std::uint32_t rigid_body_count{0};
    std::uint32_t sub_scene_instance_count{0};

    // Mount topology (aligned with S2.2/S2.4 terminal Joint3D mounting; no ArticulationMount3D)
    bool is_mountable_tool_candidate{false};
    std::uint32_t root_physical_link_count{0};
    std::string single_root_link_name;
    std::vector<std::string> open_mount_socket_names;

    // Direct external dependencies (sorted, deduplicated res:// or normalized relative paths)
    std::vector<std::string> referenced_scene_paths;
    std::vector<std::string> referenced_resource_paths;

    // Pre-lowercased concatenated search text for fast multi-token filtering over 10k+ entries.
    std::string search_haystack_lower;

    [[nodiscard]] bool HasOpenMountSockets() const noexcept { return !open_mount_socket_names.empty(); }
};

struct GOBOT_EXPORT AssetDirectoryNode {
    std::string res_path;  // "res://" or "res://subdir"
    std::string name;      // "res://" for root, folder basename otherwise
    int parent_index{-1};
    bool is_hidden{false};
    bool is_internal_sidecar_dir{false};
    std::vector<int> child_dir_indices;
    std::size_t direct_asset_count{0};
    std::size_t recursive_asset_count{0};
    std::size_t recursive_visible_asset_count{0};  // Excluding hidden & internal sidecars
};

// Context describing the currently selected node in an Editor/CLI workflow for compatibility filtering.
struct GOBOT_EXPORT AssetSelectionContext {
    bool has_selection{false};
    std::string owner_scene_path;
    std::vector<std::string> enclosing_scene_paths;
    bool selected_is_mount_joint{false};
    bool selected_joint_has_mounted_robot{false};
    bool selected_is_mounted_tool_instance{false};
    bool selected_is_scene_instance{false};
    std::string selected_instance_source_scene;
    std::vector<std::string> required_mount_interface_tags;
};

struct GOBOT_EXPORT AssetCompatibilityResult {
    AssetMountCompatibilityKind kind{AssetMountCompatibilityKind::NotApplicable};
    bool compatible{false};
    std::string reason;
};

struct GOBOT_EXPORT AssetIndexQuery {
    std::string search_text;
    std::string directory_prefix;  // Empty or "res://" matches all
    bool include_subdirectories{true};
    RoboticsAssetCategory category{RoboticsAssetCategory::All};
    std::optional<AssetFileKind> file_kind;
    std::uint32_t required_tool_mechanism_mask{ToolMechanism_None};
    std::uint32_t required_sensor_mask{SensorCapability_None};
    bool only_mountable_tools{false};
    bool only_with_open_mount_sockets{false};
    std::string required_mount_interface_tag;
    bool include_hidden{false};
    bool include_internal_sidecars{false};
    bool only_compatible_with_selection{false};
    AssetSelectionContext selection_context;
    AssetSortField sort_field{AssetSortField::NameAsc};
};

struct GOBOT_EXPORT AssetIndexScanOptions {
    bool include_hidden_files{false};
    bool force_reparse{false};
    std::function<void(std::size_t scanned, std::size_t total)> progress_callback;
    std::function<bool()> is_cancelled;
};

struct GOBOT_EXPORT AssetIndexDiff {
    std::vector<std::string> added_paths;     // Present in current, absent in previous (includes recreated files)
    std::vector<std::string> removed_paths;   // Present in previous, absent in current
    std::vector<std::string> modified_paths;  // Present in both with metadata/content/dependency changes
    std::vector<std::string> affected_paths;  // Direct changes + transitive reverse dependents across prev & current

    [[nodiscard]] bool Empty() const noexcept {
        return added_paths.empty() && removed_paths.empty() && modified_paths.empty();
    }
};

struct GOBOT_EXPORT AssetIndexSnapshot {
    std::string project_root;
    std::uint64_t generation{0};
    bool ok{false};
    bool cancelled{false};
    bool forced_reparse{false};
    std::string error;
    std::size_t reparsed_count{0};
    std::size_t reused_from_cache_count{0};
    std::vector<AssetMetadataEntry> entries;
    std::unordered_map<std::string, std::size_t> index_by_res_path;
    std::unordered_map<std::string, std::vector<std::string>> reverse_scene_references;
    std::unordered_map<std::string, std::vector<std::string>> reverse_asset_references;
    std::vector<AssetDirectoryNode> directories;

    [[nodiscard]] const AssetMetadataEntry* FindByResPath(std::string_view res_path) const;
    [[nodiscard]] std::vector<std::string> GetReverseReferences(std::string_view scene_res_path) const;
    [[nodiscard]] std::vector<std::string> GetReverseAssetReferences(std::string_view asset_res_path) const;
    [[nodiscard]] std::vector<std::string> GetTransitiveReverseAssetReferences(std::string_view asset_res_path) const;
    [[nodiscard]] std::vector<std::size_t> Query(const AssetIndexQuery& query) const;

    // Rebuilds index_by_res_path, reverse_scene_references, reverse_asset_references, directories,
    // and search_haystack_lower from entries (also useful for synthetic benchmark / unit-test construction).
    void RebuildDerivedTables();
};

// Pure-CPU headless robotics asset indexer. Has zero GPU, RenderServer, or ImGui dependencies so
// CLI tools, Python bindings, CI validators, and Editor can all reuse it directly.
class GOBOT_EXPORT ProjectAssetIndex {
public:
    static std::string NormalizeResPath(std::string_view path);

    // Returns true iff type_name is Material or a reflected subtype derived from Material
    // (excluding non-render resources such as PhysicsMaterial3D, Texture, Shader, TerrainGeneratorConfig).
    static bool IsMaterialResourceType(std::string_view type_name);

    static AssetCompatibilityResult EvaluateCompatibility(
            const AssetMetadataEntry& entry,
            const AssetSelectionContext& selection);

    static AssetIndexDiff DiffSnapshots(
            const AssetIndexSnapshot* previous_snapshot,
            const AssetIndexSnapshot* current_snapshot);

    static AssetMetadataEntry BuildSyntheticEntryForTesting(AssetMetadataEntry entry);

    static AssetIndexSnapshot ScanProjectSync(
            const std::string& project_root,
            const AssetIndexScanOptions& options = {},
            const AssetIndexSnapshot* previous_snapshot = nullptr);
};

struct GOBOT_EXPORT AssetIndexWorkerStatus {
    bool running{false};
    std::uint64_t active_job_id{0};
    std::size_t scanned_count{0};
    std::size_t total_count{0};
};

// Asynchronous background worker wrapping ProjectAssetIndex::ScanProjectSync with cancellation,
// latest-wins coalescing, and incremental cache reuse from the previous completed snapshot.
class GOBOT_EXPORT ProjectAssetIndexWorker {
public:
    ProjectAssetIndexWorker();
    ~ProjectAssetIndexWorker();

    ProjectAssetIndexWorker(const ProjectAssetIndexWorker&) = delete;
    ProjectAssetIndexWorker& operator=(const ProjectAssetIndexWorker&) = delete;

    std::uint64_t RequestScan(std::string project_root,
                              AssetIndexScanOptions options = {},
                              std::shared_ptr<const AssetIndexSnapshot> previous_snapshot = nullptr);
    void CancelActiveScan();
    void InvalidatePendingResults();

    [[nodiscard]] AssetIndexWorkerStatus GetStatus() const;
    std::optional<std::shared_ptr<AssetIndexSnapshot>> PollCompletedSnapshot();
    bool WaitForIdleForTesting(std::chrono::milliseconds timeout = std::chrono::milliseconds(15000));

private:
    struct PendingScanJob {
        std::uint64_t job_id{0};
        std::string project_root;
        AssetIndexScanOptions options;
        std::shared_ptr<const AssetIndexSnapshot> previous_snapshot;
        std::shared_ptr<std::atomic<bool>> cancel_flag;
    };

    void WorkerLoop();

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::condition_variable idle_cv_;
    bool stop_{false};
    bool worker_busy_{false};
    std::uint64_t next_job_id_{1};
    std::uint64_t min_accepted_job_id_{1};
    std::uint64_t active_job_id_{0};
    std::size_t active_scanned_{0};
    std::size_t active_total_{0};
    std::shared_ptr<std::atomic<bool>> active_cancel_flag_;
    std::optional<PendingScanJob> pending_job_;
    std::optional<std::shared_ptr<AssetIndexSnapshot>> completed_snapshot_;
    std::thread worker_;
};

} // namespace gobot
