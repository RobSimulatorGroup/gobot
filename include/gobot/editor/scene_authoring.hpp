/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "gobot/core/math/geometry.hpp"
#include "gobot/core/object_id.hpp"
#include "gobot/core/ref_counted.hpp"
#include "gobot/rendering/renderer_debug_draw.hpp"
#include "gobot/rendering/scene_render_items.hpp"
#include "gobot/scene/scene_identity.hpp"
#include "gobot_export.h"

struct ImVec2;

namespace gobot {

class Camera3D;
class EditorViewportRenderer;
class Joint3D;
class Node;
class PackedScene;
class Robot3D;

struct GOBOT_EXPORT SceneAssetSummary {
    bool valid{false};
    std::string normalized_path;
    std::string file_name;
    std::string root_name;
    std::string root_type_name;
    bool root_is_node3d{false};
    bool root_is_robot3d{false};
    bool has_articulated_joints{false};
    std::size_t link_count{0};
    std::size_t joint_count{0};
    std::size_t root_physical_link_count{0};
    std::string single_root_link_name;
    Affine3 root_default_local_transform{Affine3::Identity()};
    bool has_local_bounds{false};
    Vector3 local_bounds_min{Vector3::Zero()};
    Vector3 local_bounds_max{Vector3::Zero()};
    std::vector<VisualMeshRenderItem> preview_meshes;
    std::string error_message;
};

enum class SceneDropActionKind {
    Invalid = 0,
    InstantiateUnderNode = 1,
    MountRobotOnJoint = 2,
    ReplaceMountedInstance = 3,
};

struct GOBOT_EXPORT SceneDropValidation {
    bool valid{false};
    SceneDropActionKind action_kind{SceneDropActionKind::Invalid};
    ObjectID target_parent_id{};
    std::string target_parent_name;
    ObjectID replace_target_node_id{};
    bool replace_requires_confirmation{false};
    std::string summary;
    std::string reason;
    std::string advisory_warning;
    bool update_mount_child_link{false};
    std::string resolved_mount_child_link;
};

struct GOBOT_EXPORT SceneMountCandidate {
    ObjectID joint_id{};
    std::string joint_name;
    std::string owning_robot_name;
    Vector3 world_position{Vector3::Zero()};
    Affine3 world_transform{Affine3::Identity()};
    bool occupied_by_mounted_robot{false};
    ObjectID mounted_robot_id{};
    std::string mounted_robot_name;
    bool motion_locked{false};
};

struct GOBOT_EXPORT ViewportSceneDropResult {
    SceneAssetSummary asset;
    SceneDropValidation validation;
    bool snapped_to_mount_joint{false};
    bool hit_surface{false};
    Vector3 placement_point{Vector3::Zero()};
    Affine3 ghost_world_transform{Affine3::Identity()};
    std::vector<SceneMountCandidate> mount_candidates;
};

struct GOBOT_EXPORT ReplaceSceneInstancePreview {
    bool valid{false};
    SceneAssetSummary replacement_asset;
    std::string old_scene_path;
    std::string new_scene_path;
    std::string reason;
    std::size_t compatible_override_count{0};
    std::vector<std::string> incompatible_overrides;
    std::size_t local_child_count{0};
    std::vector<std::string> local_child_paths;
    bool is_joint_mount_replacement{false};
    bool update_mount_child_link{false};
    std::string resolved_mount_child_link;

    [[nodiscard]] bool HasPotentialDataLoss() const {
        return !incompatible_overrides.empty() || local_child_count > 0;
    }
};

struct GOBOT_EXPORT SceneAssemblyDiagnostic {
    bool is_error{false};
    std::string node_path;
    std::string message;
};

struct GOBOT_EXPORT SceneAssemblyReport {
    bool compile_ok{true};
    std::size_t error_count{0};
    std::size_t warning_count{0};
    std::vector<SceneAssemblyDiagnostic> diagnostics;
};

struct GOBOT_EXPORT SaveBranchAsSceneOptions {
    bool normalize_root_transform{true};
    bool replace_with_instance{true};
    bool preserve_existing_identities{true};
    bool allow_overwrite{false};
    bool save_parent_scene{false};
};

struct GOBOT_EXPORT SaveBranchReferenceIssue {
    std::string source_node_path;
    std::string property_name;
    std::string target_description;
    std::string message;
};

struct GOBOT_EXPORT SaveBranchIdentityChange {
    std::string relative_node_path;
    std::string before_key;
    std::string after_key;
    std::uint64_t before_stable_id{0};
    std::uint64_t after_stable_id{0};
    StableIdentitySource before_source{StableIdentitySource::PathFallback};
    StableIdentitySource after_source{StableIdentitySource::PathFallback};
};

struct GOBOT_EXPORT SaveBranchAsScenePreview {
    bool valid{false};
    bool target_file_exists{false};
    bool requires_overwrite_confirmation{false};
    std::string normalized_target_path;
    std::string global_target_path;
    std::string branch_root_name;
    std::string branch_root_type;
    std::size_t node_count{0};
    bool is_mounted_robot_under_joint{false};
    std::string mount_joint_name;
    bool update_mount_child_link{false};
    std::string resolved_mount_child_link;
    std::size_t will_preserve_identity_override_count{0};
    std::string reason;
    std::vector<SaveBranchReferenceIssue> blocking_external_references;
    std::vector<SaveBranchReferenceIssue> incoming_external_references;
    std::vector<std::string> warnings;
};

struct GOBOT_EXPORT SaveBranchAsSceneReport {
    std::string saved_scene_path;
    bool replaced_with_instance{false};
    bool saved_parent_scene{false};
    ObjectID old_node_id{};
    ObjectID new_node_id{};
    std::size_t preserved_identity_override_count{0};
    std::size_t unchanged_identity_count{0};
    std::vector<SaveBranchIdentityChange> identity_changes;
    bool updated_mount_child_link{false};
    std::string resolved_mount_child_link;
    bool rollback_attempted{false};
    bool rollback_succeeded{true};
    std::vector<std::string> rollback_errors;
    std::vector<std::string> recovery_backup_paths;
};

struct GOBOT_EXPORT AssignStableIdEntry {
    ObjectID node_id{};
    std::string scene_path;
    std::string node_name;
    std::string node_type;
    std::string assigned_stable_id;
};

struct GOBOT_EXPORT AssignStableIdsPlan {
    std::vector<AssignStableIdEntry> assignments;
    std::size_t skipped_already_authored{0};
    std::size_t skipped_inherited_descendants{0};
};

struct GOBOT_EXPORT SceneReferenceOccurrence {
    std::string referrer_scene_path;
    std::string target_scene_path;
    std::string node_path;
    std::string node_name;
    std::string node_stable_id;
    bool is_direct{true};
    bool target_missing{false};
    std::vector<std::string> dependency_chain;
};

enum class SceneReferenceIssueKind {
    MissingReferencedScene = 0,
    UnreadableSceneFile = 1,
    InvalidSceneJson = 2,
    CyclicSceneReference = 3,
};

struct GOBOT_EXPORT SceneReferenceIssue {
    SceneReferenceIssueKind kind{SceneReferenceIssueKind::MissingReferencedScene};
    std::string scene_path;
    std::string referenced_path;
    std::string node_path;
    std::string message;
};

struct GOBOT_EXPORT SceneReferencesReport {
    std::string target_scene_path;
    bool target_exists{false};
    std::size_t scanned_scene_count{0};
    std::vector<SceneReferenceOccurrence> forward_direct;
    std::vector<SceneReferenceOccurrence> forward_transitive;
    std::vector<SceneReferenceOccurrence> reverse_direct;
    std::vector<SceneReferenceOccurrence> reverse_transitive;
    std::vector<SceneReferenceIssue> issues;
};

class GOBOT_EXPORT SceneAuthoring {
public:
    static constexpr float kViewportMountSnapRadiusPx = 28.0f;

    // Inspect a .jscn resource and cache lightweight asset metadata + local-space preview meshes.
    static SceneAssetSummary InspectSceneAsset(const std::string& scene_path);

    // Clear cached asset summaries (e.g. after saving/reloading scenes or project switch).
    static void InvalidateAssetCache();

    // Validate dropping a .jscn onto a specific target parent node in the edited scene.
    static SceneDropValidation InspectSceneResourceDrop(
            const std::string& scene_path,
            const Node* target_parent,
            const Node* edited_scene_root,
            const std::string& owner_scene_path,
            bool is_read_only);

    // Collect terminal mount Joint3D candidates (no direct Link3D child) across all robots in scene_root.
    static std::vector<SceneMountCandidate> CollectMountJointCandidates(const Node* scene_root);

    // Resolve dropping a .jscn at a 2D cursor position inside the 3D Viewport:
    // snaps to an eligible mount Joint3D when dragging a Robot3D near a flange socket,
    // otherwise places cleanly on the picked surface or z = 0 ground plane with bottom alignment.
    static ViewportSceneDropResult ResolveViewportSceneDrop(
            const std::string& scene_path,
            Node* scene_root,
            const Camera3D* camera,
            const ImVec2& viewport_position,
            const ImVec2& viewport_size,
            const ImVec2& mouse_position,
            const EditorViewportRenderer* viewport_renderer,
            const std::string& owner_scene_path,
            bool is_read_only);

    // Resolve a 3D world placement point (surface pick or z = 0 ground plane) from a viewport cursor.
    static bool ResolveViewportPlacementPoint(
            Node* scene_root,
            const Camera3D* camera,
            const ImVec2& viewport_position,
            const ImVec2& viewport_size,
            const ImVec2& mouse_position,
            const EditorViewportRenderer* viewport_renderer,
            Vector3* out_point,
            Node** out_hit_node = nullptr,
            bool* out_hit_surface = nullptr);

    // Build non-mutating translucent 3D ghost meshes and world-space axes/reticle primitives for a viewport drop.
    static void BuildDropPreviewOverlays(
            const ViewportSceneDropResult& drop,
            std::vector<VisualMeshRenderItem>* out_meshes,
            DebugPrimitivesData* out_primitives);

    // Inspect compatibility & constraints before replacing an editable scene instance root.
    static ReplaceSceneInstancePreview InspectReplaceSceneInstance(
            const Node* instance_root,
            const std::string& new_scene_path,
            const Node* edited_scene_root,
            const std::string& owner_scene_path,
            bool is_read_only);

    // Run PhysicsSceneCompiler + unresolved override/attachment diagnostics on the edited scene.
    static SceneAssemblyReport ValidateSceneAssembly(const Node* scene_root);

    // Discover all res:// .jscn files in the active project, sorted alphabetically.
    static std::vector<std::string> FindProjectSceneFiles();

    // Validate extracting a branch subtree into an independent reusable .jscn scene asset.
    static SaveBranchAsScenePreview InspectSaveBranchAsScene(
            const Node* branch_root,
            const std::string& target_scene_path,
            const Node* edited_scene_root,
            const std::string& owner_scene_path,
            bool is_read_only,
            const SaveBranchAsSceneOptions& options = {});

    // Pack a branch subtree into an in-memory PackedScene without mutating the live tree,
    // optionally normalizing the root Node3D local transform to identity.
    static bool PackBranchForSave(
            Node* branch_root,
            bool normalize_root_transform,
            Ref<PackedScene>* out_packed,
            std::string* out_error = nullptr);

    // Build a deterministic, non-destructive plan assigning readable stable_id slugs to
    // physical/semantic entities missing a stable_id under scope_root (never overwriting existing IDs).
    static AssignStableIdsPlan PlanAssignMissingStableIds(
            const Node* scope_root,
            const Node* edited_scene_root,
            bool include_inherited_descendants = false,
            bool include_attached_collision_shapes = false);

    // Pure read-only forward & reverse dependency scan for a .jscn scene across the active project,
    // including transitive chains, missing references, and cycle diagnostics.
    static SceneReferencesReport FindSceneReferences(const std::string& target_scene_path);

    // Scan all .jscn files in the active project for missing references, invalid JSON, or cycles.
    static std::vector<SceneReferenceIssue> ScanProjectSceneReferenceIssues();
};

} // namespace gobot
